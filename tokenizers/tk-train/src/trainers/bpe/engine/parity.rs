//! Parity-aware BPE (`ParityBpeTrainer`) on the BPE engine.
//!
//! Each language has one engine instance (fixed-slot corpus and pair index) for its
//! training words and one for its dev words; `global_merges` adds an instance over
//! the summed training counts for the first merges. Each step picks a language (the
//! one whose dev text has the most tokens, or the moving-window choice), takes that
//! instance's best pair and applies the merge in every instance: the selected one
//! consumes its queue winner, the others take the pair's state out of their index by
//! key. Ties between equal counts go to the larger (left, right) strings, as in the
//! reference trainer, and a merge that yields an existing token reuses its ID.
//!
//! Consecutive merges of the base variant are batched when they cannot interact,
//! and the instances apply a merge in parallel.
use super::{
    IdentityPolicy,
    corpus::{self, CorpusPlan, SlotStorage},
    execution::Execution,
    initial_pairs::InitialPairTable,
    merge,
    pair_index::{self, MergeCandidate, PairIndex},
    storage::AllocationArena,
    vocabulary::Vocabulary,
};
use crate::progress::TrainingProgress;
use crate::trainers::bpe::{BpeTrainer, word_counts::WordCounts};
use ahash::{AHashMap, AHashSet};
use compact_str::CompactString;
use log::{info, warn};
use std::cell::{Cell, UnsafeCell};
use std::cmp::Ordering;
use std::collections::VecDeque;
use std::sync::Mutex;
use tk_encode::Result;

/// Most consecutive base-variant merges applied as one batch.
const MAX_BATCH: usize = 64;
/// Fewest positions per prepare job.
const MIN_JOB_POSITIONS: usize = 256;

/// Token strings by ID for queue tie breaks. Appended only by the coordinator
/// between joined phases; read by queue comparisons inside them.
struct Names(UnsafeCell<Vec<CompactString>>);
// SAFETY: writes happen only on the coordinator while no pool phase runs.
unsafe impl Sync for Names {}
static NAMES: Names = Names(UnsafeCell::new(Vec::new()));
thread_local! {
    /// Set on the threads of a parity training's pool: their queue ties
    /// compare token strings. Other trainings keep the key order.
    static PARITY_THREAD: Cell<bool> = const { Cell::new(false) };
}
/// One parity training at a time, since the tie names are process-wide.
static RUNNING: Mutex<()> = Mutex::new(());

fn names() -> &'static [CompactString] {
    // SAFETY: see `Names`.
    unsafe { (*NAMES.0.get()).as_slice() }
}
fn push_name(name: &str) {
    // SAFETY: see `Names`.
    unsafe { (*NAMES.0.get()).push(CompactString::from(name)) }
}
fn reset_names(capacity: usize) {
    // SAFETY: see `Names`.
    unsafe {
        let names = &mut *NAMES.0.get();
        names.clear();
        names.shrink_to(capacity);
        names.reserve(capacity);
    }
}

/// Order of two pairs with equal counts. Parity training follows Python's
/// `max(stats, key=lambda x: (stats[x][lang], x))`: the larger (left, right)
/// strings win (UTF-8 byte order). Otherwise the smaller key wins.
#[inline]
pub(super) fn tie(a: u64, b: u64) -> Ordering {
    if !PARITY_THREAD.with(Cell::get) {
        return b.cmp(&a);
    }
    if a == b {
        return Ordering::Equal;
    }
    let n = names();
    let (al, ar) = pair_index::key_pair(a);
    let (bl, br) = pair_index::key_pair(b);
    n[al as usize]
        .as_bytes()
        .cmp(n[bl as usize].as_bytes())
        .then_with(|| n[ar as usize].as_bytes().cmp(n[br as usize].as_bytes()))
}

/// The parity trainer configuration the engine supports.
pub(crate) struct ParityRun<'a> {
    pub(crate) train: &'a [AHashMap<CompactString, u64>],
    pub(crate) dev: &'a [AHashMap<CompactString, u64>],
    /// Characters added to the alphabet even if absent from the words.
    pub(crate) initial_alphabet: &'a AHashSet<char>,
    pub(crate) merges: usize,
    pub(crate) min_frequency: u64,
    pub(crate) global_merges: usize,
    /// Moving-window variant: (window size, alpha).
    pub(crate) window: Option<(usize, f64)>,
}

type Entries = Vec<(CompactString, u64)>;

fn entries(map: &AHashMap<CompactString, u64>) -> Entries {
    map.iter().map(|(w, &c)| (w.clone(), c)).collect()
}

fn symbols(map: &AHashMap<CompactString, u64>) -> i64 {
    map.iter()
        .map(|(w, &c)| (w.chars().count() as u64 * c) as i64)
        .sum()
}

/// The moving-window choice of `ParityBpeTrainer::select_language_window`.
fn select_window(lengths: &[i64], hist: &VecDeque<usize>, threshold: f64, window: usize) -> usize {
    let mut mask = vec![true; lengths.len()];
    loop {
        let mut best = 0;
        let mut best_val = i64::MIN;
        for i in 0..lengths.len() {
            if mask[i] && lengths[i] > best_val {
                best_val = lengths[i];
                best = i;
            }
        }
        let count = hist.iter().filter(|&&x| x == best).count();
        if count as f64 / window as f64 <= threshold {
            return best;
        }
        mask[best] = false;
        if mask.iter().all(|&m| !m) {
            return best;
        }
    }
}

/// Train and return the merges in order. `on_merge` runs once per merge.
pub(crate) fn train(
    run: &ParityRun<'_>,
    on_merge: &mut (dyn FnMut() + Send),
) -> Result<Vec<(CompactString, CompactString)>> {
    let _running = RUNNING.lock().unwrap_or_else(|e| e.into_inner());
    let workers = rayon::current_num_threads().max(1);
    let mut execution =
        Execution::with_start_handler(workers, |_| PARITY_THREAD.with(|p| p.set(true)))?;
    let languages = run.train.len();
    execution.reserve_selected_slots(2 * languages + usize::from(run.global_merges > 0));
    let mut present = AHashSet::new();
    for map in run.train.iter().chain(run.dev) {
        for w in map.keys() {
            present.extend(w.chars());
        }
    }
    present.extend(run.initial_alphabet.iter().copied());
    let mut alphabet: Vec<char> = present.into_iter().collect();
    alphabet.sort_unstable();
    let alphabet: Entries = alphabet
        .into_iter()
        .map(|c| (CompactString::from(c.to_string()), 1))
        .collect();
    let ids = alphabet.len() + run.merges + 1;
    // The names live until the next parity training (`RUNNING` orders them).
    reset_names(ids);
    let execution = &execution;
    execution.pool.install(|| match corpus::slot_bits(ids) {
        16 => train_slots::<corpus::U16Slots>(run, alphabet, execution, on_merge),
        24 => train_slots::<corpus::PackedU24Slots>(run, alphabet, execution, on_merge),
        _ => train_slots::<corpus::U32Slots>(run, alphabet, execution, on_merge),
    })
}

struct Instance<'a, S: SlotStorage> {
    corpus: corpus::Corpus<S>,
    index: PairIndex<'a>,
    arena: &'a AllocationArena,
    births: merge::ContiguousBirthPolicy,
}

type Taken<'a> = Vec<Vec<(usize, MergeCandidate<'a>)>>;

fn train_slots<S: SlotStorage>(
    run: &ParityRun<'_>,
    alphabet: Entries,
    execution: &Execution,
    on_merge: &mut (dyn FnMut() + Send),
) -> Result<Vec<(CompactString, CompactString)>> {
    let nl = run.train.len();
    let workers = execution.workers();
    let trainer = BpeTrainer::builder()
        .vocab_size(alphabet.len() + run.merges)
        .min_frequency(1)
        .show_progress(false)
        .build();
    let progress = TrainingProgress::new(false, trainer.progress_format)?;
    let alphabet = WordCounts::from_entries(alphabet);
    let mut vocabulary =
        Vocabulary::initialize(&trainer, alphabet.view(), workers, &progress, &mut None)?;
    drop(alphabet);
    for id in 0..vocabulary.len() {
        push_name(vocabulary.token(id as u32));
    }
    let mut lengths: Vec<i64> = run.dev.iter().map(symbols).collect();
    // Instances: training 0..nl, [summed training], dev di..di + nl.
    let has_global = run.global_merges > 0;
    let gi = nl;
    let di = nl + usize::from(has_global);
    let mut counts: Vec<WordCounts> = run
        .train
        .iter()
        .map(|m| WordCounts::from_entries(entries(m)))
        .collect();
    if has_global {
        let mut sum: AHashMap<CompactString, u64> = AHashMap::new();
        for map in run.train {
            for (w, &c) in map {
                *sum.entry(w.clone()).or_insert(0) += c;
            }
        }
        counts.push(WordCounts::from_map(sum));
    }
    counts.extend(run.dev.iter().map(|m| WordCounts::from_entries(entries(m))));
    let policy = IdentityPolicy::FirstActivationOnly;
    let plans = counts
        .iter()
        .map(|c| CorpusPlan::build(c.view(), &mut vocabulary, policy, false, &progress))
        .collect::<Result<Vec<_>>>()?;
    let arenas: Vec<AllocationArena> = plans
        .iter()
        .map(|p| AllocationArena::new(workers, p.initial_edges()))
        .collect();
    execution.expect_id_domain(vocabulary.len() + run.merges);
    let mut inst: Vec<Option<Instance<'_, S>>> = Vec::with_capacity(plans.len());
    for (plan, arena) in plans.into_iter().zip(&arenas) {
        let initial = InitialPairTable::build(&plan, 1, execution, arena, &progress)?;
        let corpus = plan.materialize::<S>(workers, policy, &progress)?;
        let index = PairIndex::from_initial_pairs(initial, policy, 1)?;
        inst.push(Some(Instance {
            corpus,
            index,
            arena,
            births: Default::default(),
        }));
    }
    info!(
        "parity-aware BPE: {nl} languages, {} instances, {} symbols, {workers} threads",
        inst.len(),
        vocabulary.len()
    );

    let threshold = run.window.map_or(0.0, |w| w.1) / nl as f64;
    let mut hist: VecDeque<usize> = VecDeque::new();
    let mut exhausted = vec![false; nl];
    let mut merges: Vec<(CompactString, CompactString)> = Vec::with_capacity(run.merges);
    let batching = run.window.is_none() && !has_global;
    let mut emit = |merges: &mut Vec<_>, pair: (u32, u32)| {
        let n = names();
        merges.push((n[pair.0 as usize].clone(), n[pair.1 as usize].clone()));
        on_merge();
    };
    while merges.len() < run.merges {
        if exhausted.iter().all(|&e| e) {
            warn!(
                "All {nl} languages exhausted after {} merges (requested {})",
                merges.len(),
                run.merges
            );
            break;
        }
        if batching {
            // Rules are taken in selection order, each from the language the dev
            // lengths would pick after the earlier ones (a rule shortens each dev
            // text by that pair's dev count), and applied together. A rule joins
            // only if it cannot interact with the earlier ones: no crossed
            // head/tail, not (A, A), a fresh token, and a count above every other
            // count queued in its language (a pair born in the batch has at most
            // that count, so it can neither outrank nor tie it).
            let mut rules: Vec<merge::MergeRule> = Vec::new();
            let mut taken: Taken<'_> = (0..inst.len()).map(|_| Vec::new()).collect();
            let mut heads = AHashSet::new();
            let mut tails = AHashSet::new();
            let mut predicted = lengths.clone();
            let mut exact = true;
            while merges.len() < run.merges && rules.len() < MAX_BATCH {
                let mut col = usize::MAX;
                for i in 0..nl {
                    if !exhausted[i] && (col == usize::MAX || predicted[i] > predicted[col]) {
                        col = i;
                    }
                }
                let x = inst[col].as_mut().expect("the selected language is live");
                x.index.begin_selection();
                let p = match x.index.best() {
                    Some(p) if p.priority_count >= run.min_frequency => p,
                    _ => {
                        x.index.end_selection();
                        break;
                    }
                };
                let pair = pair_index::key_pair(p.key);
                let token = vocabulary.merge_token(pair);
                let reserved = token.existing_id.is_some();
                if !rules.is_empty()
                    && (pair.0 == pair.1
                        || tails.contains(&pair.0)
                        || heads.contains(&pair.1)
                        || reserved)
                {
                    x.index.end_selection();
                    break;
                }
                let candidate = x.index.take_best();
                if !rules.is_empty() {
                    let second = x.index.best().map_or(0, |q| q.priority_count);
                    if second >= p.priority_count {
                        x.index.end_selection();
                        x.index.put_back(candidate);
                        break;
                    }
                }
                x.index.end_selection();
                let identity = vocabulary.resolve_merge(token)?;
                if identity.id as usize == names().len() {
                    push_name(vocabulary.token(identity.id));
                }
                emit(&mut merges, pair);
                let r = rules.len();
                taken[col].push((r, candidate));
                for (i, slot) in inst.iter_mut().enumerate() {
                    if i == col {
                        continue;
                    }
                    let Some(y) = slot.as_mut() else { continue };
                    if let Some(c) = y.index.take_key(p.key) {
                        if i >= di {
                            predicted[i - di] -= c.priority.priority_count as i64;
                        }
                        taken[i].push((r, c));
                    }
                }
                rules.push(merge::MergeRule {
                    pair,
                    replacement: identity.id,
                });
                heads.insert(pair.0);
                tails.insert(pair.1);
                if pair.0 == pair.1 || reserved {
                    // (A, A) and reused tokens shorten the text by less than the pair count
                    exact = false;
                    break;
                }
            }
            if !rules.is_empty() {
                let ids = vocabulary.len();
                let shortened = apply_all(&mut inst, taken, &rules, ids, di, policy, execution)?;
                for l in 0..nl {
                    lengths[l] -= shortened[di + l] as i64;
                }
                if exact && lengths != predicted {
                    return Err(format!(
                        "batch dev lengths {lengths:?} differ from the predicted {predicted:?}"
                    )
                    .into());
                }
                continue;
            }
            // Nothing to batch: the single step below marks the exhausted language.
        }
        let done = merges.len();
        if has_global && done == run.global_merges {
            inst[gi] = None;
        }
        let global = done < run.global_merges;
        let col = if global {
            gi
        } else if let Some((window, _)) = run.window {
            let effective: Vec<i64> = (0..nl)
                .map(|l| if exhausted[l] { i64::MIN } else { lengths[l] })
                .collect();
            let c = select_window(&effective, &hist, threshold, window);
            hist.push_back(c);
            if hist.len() > window {
                hist.pop_front();
            }
            c
        } else {
            let mut b = 0;
            let mut best = i64::MIN;
            for l in 0..nl {
                if !exhausted[l] && lengths[l] > best {
                    best = lengths[l];
                    b = l;
                }
            }
            b
        };
        let selected = inst[col].as_mut().expect("the selected language is live");
        selected.index.begin_selection();
        let priority = match selected.index.best() {
            Some(p) if p.priority_count >= run.min_frequency => p,
            _ => {
                selected.index.end_selection();
                if global {
                    warn!(
                        "Global-merge mode exhausted after {done} merges: no valid pairs across any language"
                    );
                    break;
                }
                info!("Language {col} exhausted at merge {done}, skipping");
                exhausted[col] = true;
                continue;
            }
        };
        let mut winner = Some(selected.index.take_best());
        selected.index.end_selection();
        let pair = pair_index::key_pair(priority.key);
        let token = vocabulary.merge_token(pair);
        let identity = vocabulary.resolve_merge(token)?;
        if identity.id as usize == names().len() {
            push_name(vocabulary.token(identity.id));
        }
        emit(&mut merges, pair);
        let rule = merge::MergeRule {
            pair,
            replacement: identity.id,
        };
        let mut taken: Taken<'_> = Vec::with_capacity(inst.len());
        for (i, slot) in inst.iter_mut().enumerate() {
            let mut list = Vec::new();
            if let Some(x) = slot.as_mut() {
                let c = if i == col {
                    winner.take()
                } else {
                    x.index.take_key(priority.key)
                };
                if let Some(c) = c {
                    list.push((0, c));
                }
            }
            taken.push(list);
        }
        let ids = vocabulary.len();
        let shortened = apply_all(
            &mut inst,
            taken,
            std::slice::from_ref(&rule),
            ids,
            di,
            policy,
            execution,
        )?;
        for l in 0..nl {
            lengths[l] -= shortened[di + l] as i64;
        }
    }
    drop(inst);
    drop(arenas);
    execution.release_scratch();
    Ok(merges)
}

/// Apply `rules` in every instance, the instances in parallel, each with its own
/// selected-rule index. `taken[i]` holds instance i's (rule, candidate) pairs.
/// Returns each dev instance's applied weight (its token-count reduction), 0 elsewhere.
fn apply_all<'a, S: SlotStorage>(
    inst: &mut [Option<Instance<'a, S>>],
    taken: Taken<'a>,
    rules: &[merge::MergeRule],
    ids: usize,
    di: usize,
    policy: IdentityPolicy,
    execution: &Execution,
) -> Result<Vec<u64>> {
    use rayon::prelude::*;
    inst.par_iter_mut()
        .zip(taken.into_par_iter())
        .enumerate()
        .map(|(i, (slot, list))| -> Result<u64> {
            let Some(x) = slot.as_mut() else { return Ok(0) };
            for r in rules {
                x.corpus.prepare_spans(r.pair, r.replacement, false);
            }
            if list.is_empty() {
                return Ok(0);
            }
            let (rs, cs): (Vec<merge::MergeRule>, Vec<_>) =
                list.into_iter().map(|(r, c)| (rules[r], c)).unzip();
            let options = merge::MergeOptions {
                selected_slot: i + 1,
                min_job_positions: MIN_JOB_POSITIONS,
                ..x.births.options(merge::MergeOptions::default())
            };
            let (prepared, births) = merge::prepare_merges_with_births(
                &x.corpus,
                &rs,
                &cs,
                policy,
                ids,
                usize::MAX,
                execution,
                x.arena,
                1,
                options,
            )?;
            drop(cs);
            let weight = if i >= di {
                prepared.applied_weight(&x.corpus)
            } else {
                0
            };
            let shape = prepared.birth_shape;
            let events = prepared.apply(&mut x.corpus);
            x.index
                .commit_merges_with_prepared(&events, ids, execution, x.arena, births)?;
            x.births.observe(shape);
            Ok(weight)
        })
        .collect()
}
