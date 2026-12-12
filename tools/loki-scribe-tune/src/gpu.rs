//! The CUDA device with loki-scribe-tune's kernels loaded next to loki-scribe's, pinned host buffers, and the
//! GPU lock shared by every GPU job on this machine (see voice-lora/NATIVE_TRAINER_PLAN.md).
use anyhow::{anyhow, ensure, Context, Result};
use cudarc::driver::sys;
use loki_scribe::cuda::Device;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const FATBINS: &[(&str, &[u8])] = &[
    ("ce", include_bytes!(concat!(env!("OUT_DIR"), "/ce.fatbin"))),
    // P3a: sequence-mixer backward (bwd_attn.rs, bwd_gdn.rs)
    ("attn_bwd", include_bytes!(concat!(env!("OUT_DIR"), "/attn_bwd.fatbin"))),
    ("gdn_bwd", include_bytes!(concat!(env!("OUT_DIR"), "/gdn_bwd.fatbin"))),
    // P3b: backward of everything but the sequence mixers (bwd_linear/lora/hc/moe/ple/head.rs, optim.rs)
    ("linear_bwd", include_bytes!(concat!(env!("OUT_DIR"), "/linear_bwd.fatbin"))),
    ("hc_bwd", include_bytes!(concat!(env!("OUT_DIR"), "/hc_bwd.fatbin"))),
    ("moe_bwd", include_bytes!(concat!(env!("OUT_DIR"), "/moe_bwd.fatbin"))),
    ("misc_bwd", include_bytes!(concat!(env!("OUT_DIR"), "/misc_bwd.fatbin"))),
];

pub fn device() -> Result<Arc<Device>> {
    let dev = Device::with_modules(0, FATBINS)?;
    loki_scribe::ops::init(&dev)?;
    Ok(dev)
}

/// Page-locked host memory (so device -> host copies of the saved block inputs run asynchronously on the stream).
pub struct Pinned {
    ptr: *mut u8,
    pub len: usize,
    dev: Arc<Device>,
}
unsafe impl Send for Pinned {}

impl Pinned {
    pub fn new(dev: &Arc<Device>, bytes: usize) -> Result<Pinned> {
        let bytes = bytes.max(256);
        let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
        unsafe {
            dev.ctx.bind_to_thread()?;
            let r = sys::cuMemAllocHost_v2(&mut p, bytes);
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "pinned host allocation of {} MB failed: {r:?}", bytes >> 20);
        }
        Ok(Pinned { ptr: p as *mut u8, len: bytes, dev: dev.clone() })
    }
    /// Enqueue a copy of `bytes` from device address `src` to byte offset `off` (stream order; `dev.sync()` before
    /// reading it on the host).
    pub fn dtoh_async(&mut self, off: usize, src: u64, bytes: usize) -> Result<()> {
        ensure!(off + bytes <= self.len, "pinned copy out of range");
        unsafe {
            let r = sys::cuMemcpyDtoHAsync_v2(self.ptr.add(off) as *mut _, src, bytes, self.dev.stream.cu_stream());
            if r != sys::CUresult::CUDA_SUCCESS {
                return Err(anyhow!("cuMemcpyDtoHAsync failed: {r:?}"));
            }
        }
        Ok(())
    }
    /// Enqueue a copy from byte offset `off` back to the device (P4 restores a block's input this way).
    pub fn htod_async(&self, off: usize, dst: u64, bytes: usize) -> Result<()> {
        ensure!(off + bytes <= self.len, "pinned copy out of range");
        unsafe {
            let r = sys::cuMemcpyHtoDAsync_v2(dst, self.ptr.add(off) as *const _, bytes, self.dev.stream.cu_stream());
            if r != sys::CUresult::CUDA_SUCCESS {
                return Err(anyhow!("cuMemcpyHtoDAsync failed: {r:?}"));
            }
        }
        Ok(())
    }
    pub fn f32s(&self, off_elems: usize, n: usize) -> &[f32] {
        assert!((off_elems + n) * 4 <= self.len);
        unsafe { std::slice::from_raw_parts((self.ptr as *const f32).add(off_elems), n) }
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        unsafe {
            let _ = self.dev.stream.synchronize();
            let _ = sys::cuMemFreeHost(self.ptr as *mut _);
        }
    }
}

/// Bytes of device memory in use on the whole card (driver view: total - free, other processes included).
pub fn used_bytes(dev: &Device) -> usize {
    dev.total_mem.saturating_sub(dev.free_mem().unwrap_or(0))
}

fn pool(dev: &Device) -> Option<sys::CUmemoryPool> {
    unsafe {
        let _ = dev.ctx.bind_to_thread();
        let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
        (sys::cuDeviceGetDefaultMemPool(&mut pool, dev.ctx.cu_device()) == sys::CUresult::CUDA_SUCCESS).then_some(pool)
    }
}

/// This process's device allocations (every loki-scribe buffer comes from the stream-ordered default pool):
/// (bytes allocated now, high-water mark of allocated bytes since the last `pool_reset_high`).
pub fn pool_used(dev: &Device) -> (usize, usize) {
    let Some(p) = pool(dev) else { return (0, 0) };
    let get = |a: sys::CUmemPool_attribute| -> usize {
        let mut v: u64 = 0;
        unsafe { sys::cuMemPoolGetAttribute(p, a, &mut v as *mut u64 as *mut std::ffi::c_void) };
        v as usize
    };
    let _ = dev.sync();
    (get(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT), get(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH))
}

pub fn pool_reset_high(dev: &Device) {
    if let Some(p) = pool(dev) {
        let _ = dev.sync();
        let mut z: u64 = 0;
        unsafe { sys::cuMemPoolSetAttribute(p, sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH, &mut z as *mut u64 as *mut std::ffi::c_void) };
    }
}

/// The one-GPU-job-at-a-time lock (`D:\llm-training\gpu.lock`, holding the owner's name): wait while another job
/// holds it, delete it when dropped.
pub struct GpuLock {
    path: PathBuf,
}

impl GpuLock {
    pub fn take(path: &Path, owner: &str) -> Result<GpuLock> {
        let mut said = false;
        loop {
            match std::fs::OpenOptions::new().write(true).create_new(true).open(path) {
                Ok(mut f) => {
                    use std::io::Write;
                    f.write_all(owner.as_bytes())?;
                    return Ok(GpuLock { path: path.to_path_buf() });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    if !said {
                        let who = std::fs::read_to_string(path).unwrap_or_default();
                        eprintln!("waiting for the GPU lock {} (held by {:?})", path.display(), who.trim());
                        said = true;
                    }
                    std::thread::sleep(std::time::Duration::from_secs(60));
                }
                Err(e) => return Err(e).with_context(|| format!("creating {}", path.display())),
            }
        }
    }
}

impl Drop for GpuLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}
