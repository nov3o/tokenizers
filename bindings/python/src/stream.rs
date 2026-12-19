//! `Tokenizer.encode_file`: toki's streaming encode driver behind a Python iterator.
//!
//! Worker threads cut the file into ~`chunk` byte pieces where encoding restarts identically (`stream_cut`: before
//! a `\n` with an ASCII letter or digit on both sides, or before a space for a splitting `Metaspace`), read each piece with pread and encode it with
//! `encode_into` (no `Encoding`). Finished pieces wait in a reorder buffer; the iterator hands them out in file
//! order, one `IdsArray` each (a `uint32` DLPack tensor: `numpy.from_dlpack`, `torch.from_dlpack`). Workers run at most `window` pieces ahead of the
//! consumer, so memory stays bounded whatever the file size, and the GIL is released while Python waits.
use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use pyo3::exceptions::{PyBufferError, PyValueError};
use pyo3::prelude::*;
use tk::pipeline::{EncodeOptions, Tokenizer as Pipeline};

/// The token ids of one piece of a file, for array libraries to read through DLPack.
///
/// `numpy.from_dlpack` and `torch.from_dlpack` each get their own `uint32` copy.
#[pyclass(frozen, module = "tokenizers")]
pub struct IdsArray {
    ids: Vec<u32>,
}

#[pymethods]
impl IdsArray {
    #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<&Bound<'py, PyAny>>,
        max_version: Option<(u32, u32)>,
        dl_device: Option<(u32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let request = dlpark::python::ExportRequest::parse(stream, max_version, dl_device, copy)?;
        if request.copy() == Some(false) {
            return Err(PyBufferError::new_err(
                "copy=False is not supported: the ids are always exported as a new array.",
            ));
        }
        if request
            .device()
            .is_some_and(|device| device != crate::dlpack::DEVICE)
        {
            return Err(PyBufferError::new_err(
                "dl_device is not supported: the ids are always exported to CPU memory.",
            ));
        }
        let capsule = match request.abi() {
            dlpark::python::ExportAbi::Versioned => {
                crate::dlpack::u32_tensor::<dlpark::ffi::DLManagedTensorVersioned>(&self.ids)?
                    .into_pyobject(py)?
            }
            dlpark::python::ExportAbi::Legacy => {
                crate::dlpack::u32_tensor::<dlpark::ffi::DLManagedTensor>(&self.ids)?
                    .into_pyobject(py)?
            }
        };
        Ok(capsule.unbind())
    }

    fn __dlpack_device__(&self) -> (u32, i32) {
        let device = crate::dlpack::DEVICE;
        (device.device_type.0, device.device_id)
    }

    fn __len__(&self) -> usize {
        self.ids.len()
    }

    /// The ids as a list of ints.
    fn tolist(&self) -> Vec<u32> {
        self.ids.clone()
    }
}

struct State {
    claimed: usize,                   // next piece a worker takes
    consumed: usize,                  // next piece the iterator hands out
    ready: BTreeMap<usize, Vec<u32>>, // finished pieces not yet handed out
    error: Option<String>,
}

struct Shared {
    state: Mutex<State>,
    cv: Condvar,
}

/// Iterator over the token ids of a file, one `IdsArray` per piece, in file order.
#[pyclass(module = "tokenizers")]
pub struct EncodeStream {
    shared: Arc<Shared>,
    n_pieces: usize,
    workers: Vec<JoinHandle<()>>,
}

/// First cut >= x (or the end), read forward in 64 KiB steps: before a `\n` with an ASCII letter or digit on both
/// sides, or before a space.
fn cut(
    f: &File,
    size: usize,
    x: usize,
    sep: Option<u8>,
    scratch: &mut Vec<u8>,
) -> std::io::Result<usize> {
    if x == 0 {
        return Ok(0);
    }
    let Some(sep) = sep.filter(|_| x < size) else {
        return Ok(size);
    };
    let mut from = x - 1;
    loop {
        let n = (64usize << 10).min(size - from);
        scratch.resize(n, 0);
        f.read_exact_at(scratch, from as u64)?;
        for c in from + 1..from + n - 1 {
            let b = &scratch[c - from - 1..c - from + 2];
            if b[1] == sep
                && (sep == b' ' || (b[0].is_ascii_alphanumeric() && b[2].is_ascii_alphanumeric()))
            {
                return Ok(c);
            }
        }
        if from + n >= size {
            return Ok(size);
        }
        from += n - 2;
    }
}

impl EncodeStream {
    pub fn start(
        pipeline: &Pipeline,
        path: &str,
        options: EncodeOptions,
        threads: usize,
        chunk: usize,
        window: usize,
    ) -> PyResult<Self> {
        let f =
            Arc::new(File::open(path).map_err(|e| PyValueError::new_err(format!("{path}: {e}")))?);
        let size = f
            .metadata()
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .len() as usize;
        let sep = pipeline.stream_cut();
        let n_pieces = if sep.is_some() {
            size.div_ceil(chunk).max(1)
        } else {
            1
        };
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                claimed: 0,
                consumed: 0,
                ready: BTreeMap::new(),
                error: None,
            }),
            cv: Condvar::new(),
        });
        let options = Arc::new(options);
        let workers = (0..threads.clamp(1, n_pieces))
            .map(|_| {
                let (shared, f, pipeline, options) =
                    (shared.clone(), f.clone(), pipeline.clone(), options.clone());
                std::thread::spawn(move || {
                    let (mut data, mut scratch, mut toks) = (Vec::new(), Vec::new(), Vec::new());
                    loop {
                        let i = {
                            let mut st = shared.state.lock().unwrap();
                            while st.claimed < n_pieces
                                && st.claimed >= st.consumed + window
                                && st.error.is_none()
                            {
                                st = shared.cv.wait(st).unwrap();
                            }
                            if st.claimed >= n_pieces || st.error.is_some() {
                                return;
                            }
                            st.claimed += 1;
                            st.claimed - 1
                        };
                        let piece = (|| -> Result<Vec<u32>, String> {
                            let lo = cut(&f, size, i * chunk, sep, &mut scratch)
                                .map_err(|e| e.to_string())?;
                            let hi = if i + 1 == n_pieces {
                                size
                            } else {
                                cut(&f, size, (i + 1) * chunk, sep, &mut scratch)
                                    .map_err(|e| e.to_string())?
                            };
                            toks.clear();
                            if hi > lo {
                                data.resize(hi - lo, 0);
                                f.read_exact_at(&mut data, lo as u64)
                                    .map_err(|e| e.to_string())?;
                                pipeline
                                    .encode_into(
                                        &String::from_utf8_lossy(&data),
                                        &options,
                                        &mut toks,
                                    )
                                    .map_err(|e| e.to_string())?;
                            }
                            Ok(toks.iter().map(|t| t.id()).collect())
                        })();
                        let mut st = shared.state.lock().unwrap();
                        match piece {
                            Ok(ids) => {
                                st.ready.insert(i, ids);
                            }
                            Err(e) => st.error = Some(e),
                        }
                        shared.cv.notify_all();
                    }
                })
            })
            .collect();
        Ok(EncodeStream {
            shared,
            n_pieces,
            workers,
        })
    }
}

#[pymethods]
impl EncodeStream {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<IdsArray>> {
        let (shared, n) = (self.shared.clone(), self.n_pieces);
        let ids = py.detach(move || {
            let mut st = shared.state.lock().unwrap();
            loop {
                if let Some(e) = st.error.take() {
                    return Err(e);
                }
                if st.consumed >= n {
                    return Ok(None);
                }
                let k = st.consumed;
                if let Some(ids) = st.ready.remove(&k) {
                    st.consumed += 1;
                    shared.cv.notify_all();
                    return Ok(Some(ids));
                }
                st = shared.cv.wait(st).unwrap();
            }
        });
        match ids.map_err(PyValueError::new_err)? {
            Some(ids) => Ok(Some(IdsArray { ids })),
            None => {
                for w in self.workers.drain(..) {
                    let _ = w.join();
                }
                Ok(None)
            }
        }
    }
}

impl Drop for EncodeStream {
    fn drop(&mut self) {
        // an abandoned iterator: stop the workers (they exit at their next claim)
        self.shared
            .state
            .lock()
            .unwrap()
            .error
            .get_or_insert_with(|| "dropped".into());
        self.shared.cv.notify_all();
    }
}
