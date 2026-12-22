//! One Metal command buffer per decoded prefix. Only the 524 scores return to the CPU.

use std::ffi::{CStr, c_char, c_void};
use std::ptr::NonNull;

use ort::{Error, Result};

#[repr(C)]
struct Weight {
    name: *const u8,
    name_len: usize,
    bytes: *const u8,
    len: usize,
}

unsafe extern "C" {
    fn t2m_metal_load(
        table: *const Weight,
        count: usize,
        source: *const u8,
        message: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn t2m_metal_release(handle: *mut c_void);
    fn t2m_metal_run(
        handle: *mut c_void,
        ids: *const i64,
        rows: usize,
        n: usize,
        kv: *const f32,
        words: usize,
        out: *mut f32,
    ) -> f64;
}

pub struct Metal {
    decoder: NonNull<c_void>,
    pub seconds: f64,
}

// SAFETY: the decoder exclusively owns its resources, has no thread affinity,
// and waits for GPU completion before each mutable call returns.
unsafe impl Send for Metal {}

impl Metal {
    pub fn load(checkpoint: &[u8]) -> Result<Self> {
        let table: Vec<_> = crate::graph::decoder_weights(checkpoint)
            .map(|(name, data)| Weight {
                name: name.as_ptr(),
                name_len: name.len(),
                bytes: data.as_ptr(),
                len: data.len(),
            })
            .collect();
        let source = concat!(include_str!("../native/kernels.metal"), "\0");
        let mut message = [0; 1024];
        // SAFETY: all slices are live while native code copies the fixed table.
        // The shader is a NUL-terminated constant. snprintf bounds diagnostics.
        let ptr = unsafe {
            t2m_metal_load(
                table.as_ptr(),
                table.len(),
                source.as_ptr(),
                message.as_mut_ptr(),
                message.len(),
            )
        };
        let decoder = NonNull::new(ptr).ok_or_else(|| {
            // SAFETY: message is zero-initialized and the native side writes a C string.
            let detail = unsafe { CStr::from_ptr(message.as_ptr()) }.to_string_lossy();
            Error::new(format!("Cannot initialize Metal. Try CPU. {detail}"))
        })?;
        Ok(Self {
            decoder,
            seconds: 0.0,
        })
    }

    pub fn logits(&mut self, tokens: &[i64], n: usize, memory: &[f32]) -> Result<[f32; 524]> {
        const ROW: usize = 18 * 1536;
        let words = memory.len() / ROW;
        if !(1..=2000).contains(&n)
            || !(1..=n).contains(&tokens.len())
            || !(tokens.len() * 8).is_multiple_of(n)
            || tokens.iter().any(|id| !(0..524).contains(id))
            || !(1..=512).contains(&words)
            || words * ROW != memory.len()
        {
            return Err(Error::new("Invalid Metal decoder input"));
        }
        let mut out = [0.0; 524];
        // SAFETY: the validated prefix and caption cover the required dimensions.
        // The synchronous call writes exactly 524 floats on success.
        let elapsed = unsafe {
            t2m_metal_run(
                self.decoder.as_ptr(),
                tokens.as_ptr(),
                tokens.len(),
                n,
                memory.as_ptr(),
                words,
                out.as_mut_ptr(),
            )
        };
        if !elapsed.is_finite() || elapsed < 0.0 {
            return Err(Error::new("Metal command failed. Try CPU"));
        }
        self.seconds += elapsed;
        Ok(out)
    }
}

impl Drop for Metal {
    fn drop(&mut self) {
        // SAFETY: this is the unique owner of the native decoder.
        unsafe { t2m_metal_release(self.decoder.as_ptr()) };
    }
}
