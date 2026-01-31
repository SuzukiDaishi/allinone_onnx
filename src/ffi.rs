use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::path::PathBuf;

use ndarray::{Array1, Array2, ArrayD};

use crate::app;

thread_local! {
    static LAST_ERROR: RefCell<Option<String>> = RefCell::new(None);
}

fn set_last_error(msg: impl Into<String>) {
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = Some(msg.into());
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = None;
    });
}

#[repr(C)]
pub struct AllinoneConfigHandle {
    cfg: app::Config,
}

#[unsafe(no_mangle)]
pub extern "C" fn allinone_last_error() -> *mut c_char {
    let msg = LAST_ERROR.with(|cell| cell.borrow_mut().take())
        .unwrap_or_else(|| "unknown error".to_string());
    match CString::new(msg) {
        Ok(s) => s.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn allinone_free_string(ptr: *mut c_char) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        let _ = CString::from_raw(ptr);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn allinone_free_f32(ptr: *mut f32, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    unsafe {
        let _ = Vec::from_raw_parts(ptr, len, len);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn allinone_free_config(handle: *mut AllinoneConfigHandle) {
    if handle.is_null() {
        return;
    }
    unsafe {
        let _ = Box::from_raw(handle);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn allinone_load_config_json(path: *const c_char) -> *mut AllinoneConfigHandle {
    clear_last_error();
    if path.is_null() {
        set_last_error("path is null");
        return std::ptr::null_mut();
    }
    let c_str = unsafe { CStr::from_ptr(path) };
    let path_str = match c_str.to_str() {
        Ok(s) => s,
        Err(_) => {
            set_last_error("path is not valid utf-8");
            return std::ptr::null_mut();
        }
    };
    let data = match std::fs::read_to_string(path_str) {
        Ok(s) => s,
        Err(err) => {
            set_last_error(format!("failed to read config: {err}"));
            return std::ptr::null_mut();
        }
    };
    let cfg: app::Config = match serde_json::from_str(&data) {
        Ok(cfg) => cfg,
        Err(err) => {
            set_last_error(format!("failed to parse config: {err}"));
            return std::ptr::null_mut();
        }
    };
    let handle = Box::new(AllinoneConfigHandle { cfg });
    Box::into_raw(handle)
}

#[unsafe(no_mangle)]
pub extern "C" fn allinone_read_wav_mono(
    path: *const c_char,
    out_ptr: *mut *mut f32,
    out_len: *mut usize,
    out_sr: *mut u32,
) -> i32 {
    clear_last_error();
    if path.is_null() || out_ptr.is_null() || out_len.is_null() || out_sr.is_null() {
        set_last_error("null pointer passed");
        return -1;
    }
    let c_str = unsafe { CStr::from_ptr(path) };
    let path_str = match c_str.to_str() {
        Ok(s) => s,
        Err(_) => {
            set_last_error("path is not valid utf-8");
            return -2;
        }
    };
    let result = app::dsp::read_wav_mono(PathBuf::from(path_str).as_path(), None);
    let (samples, sr) = match result {
        Ok(v) => v,
        Err(err) => {
            set_last_error(format!("read_wav_mono failed: {err}"));
            return -3;
        }
    };

    let mut data = samples;
    let len = data.len();
    let ptr = data.as_mut_ptr();
    std::mem::forget(data);
    unsafe {
        *out_ptr = ptr;
        *out_len = len;
        *out_sr = sr;
    }
    0
}

fn temp_spec_path() -> PathBuf {
    let mut path = std::env::temp_dir();
    let nonce = rand::random::<u64>();
    path.push(format!("allinone_spec_{nonce}.npy"));
    path
}

#[unsafe(no_mangle)]
pub extern "C" fn allinone_extract_spectrogram_from_stems(
    stems_dir: *const c_char,
    config: *const AllinoneConfigHandle,
    out_ptr: *mut *mut f32,
    out_channels: *mut usize,
    out_frames: *mut usize,
    out_bins: *mut usize,
) -> i32 {
    clear_last_error();
    if stems_dir.is_null()
        || config.is_null()
        || out_ptr.is_null()
        || out_channels.is_null()
        || out_frames.is_null()
        || out_bins.is_null()
    {
        set_last_error("null pointer passed");
        return -1;
    }
    let c_str = unsafe { CStr::from_ptr(stems_dir) };
    let dir_str = match c_str.to_str() {
        Ok(s) => s,
        Err(_) => {
            set_last_error("stems_dir is not valid utf-8");
            return -2;
        }
    };
    let cfg = unsafe { &(*config).cfg };
    let spec_path = temp_spec_path();
    let result = app::extract_spectrogram(
        PathBuf::from(dir_str).as_path(),
        &spec_path,
        cfg,
        None,
        false,
    );
    let spec = match result {
        Ok(v) => v,
        Err(err) => {
            set_last_error(format!("extract_spectrogram failed: {err}"));
            let _ = std::fs::remove_file(&spec_path);
            return -3;
        }
    };
    let _ = std::fs::remove_file(&spec_path);

    let shape = spec.dim();
    let (mut data, offset) = spec.into_raw_vec_and_offset();
    if let Some(offset) = offset {
        if offset != 0 {
            data.rotate_left(offset);
        }
    }
    let ptr = data.as_mut_ptr();
    std::mem::forget(data);
    unsafe {
        *out_ptr = ptr;
        *out_channels = shape.0;
        *out_frames = shape.1;
        *out_bins = shape.2;
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn allinone_postprocess_logits(
    config: *const AllinoneConfigHandle,
    logits_beat: *const f32,
    logits_downbeat: *const f32,
    logits_section: *const f32,
    logits_function: *const f32,
    frames: usize,
    num_labels: usize,
    out_json: *mut *mut c_char,
    out_json_len: *mut usize,
) -> i32 {
    clear_last_error();
    if config.is_null()
        || logits_beat.is_null()
        || logits_downbeat.is_null()
        || logits_section.is_null()
        || logits_function.is_null()
        || out_json.is_null()
        || out_json_len.is_null()
    {
        set_last_error("null pointer passed");
        return -1;
    }
    if frames == 0 || num_labels == 0 {
        set_last_error("frames/num_labels must be > 0");
        return -2;
    }
    let cfg = unsafe { &(*config).cfg };

    let beat = unsafe { std::slice::from_raw_parts(logits_beat, frames) }.to_vec();
    let downbeat = unsafe { std::slice::from_raw_parts(logits_downbeat, frames) }.to_vec();
    let section = unsafe { std::slice::from_raw_parts(logits_section, frames) }.to_vec();
    let function_len = num_labels * frames;
    let function = unsafe { std::slice::from_raw_parts(logits_function, function_len) }.to_vec();

    let mut logits: HashMap<String, ArrayD<f32>> = HashMap::new();
    logits.insert("logits_beat".to_string(), Array1::from(beat).into_dyn());
    logits.insert(
        "logits_downbeat".to_string(),
        Array1::from(downbeat).into_dyn(),
    );
    logits.insert(
        "logits_section".to_string(),
        Array1::from(section).into_dyn(),
    );
    match Array2::from_shape_vec((num_labels, frames), function) {
        Ok(arr) => {
            logits.insert("logits_function".to_string(), arr.into_dyn());
        }
        Err(err) => {
            set_last_error(format!("logits_function shape error: {err}"));
            return -3;
        }
    }

    let analysis = match app::postprocess(&logits, cfg) {
        Ok(v) => v,
        Err(err) => {
            set_last_error(format!("postprocess failed: {err}"));
            return -4;
        }
    };

    let json = match serde_json::to_string_pretty(&analysis) {
        Ok(v) => v,
        Err(err) => {
            set_last_error(format!("failed to serialize analysis: {err}"));
            return -5;
        }
    };
    let c_json = match CString::new(json) {
        Ok(v) => v,
        Err(_) => {
            set_last_error("analysis json contained null byte");
            return -6;
        }
    };
    let len = c_json.as_bytes().len();
    let ptr = c_json.into_raw();
    unsafe {
        *out_json = ptr;
        *out_json_len = len;
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn allinone_version() -> *mut c_char {
    let s = CString::new("allinone_onnx ffi 0.1.0").unwrap_or_else(|_| CString::new("allinone_onnx ffi").unwrap());
    s.into_raw()
}
