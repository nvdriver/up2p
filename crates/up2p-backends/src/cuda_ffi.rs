//! Minimal zero-dependency CUDA Driver API (`libcuda.so.1`) and `nvdriver` UVM `dma-buf`
//! export bindings loaded dynamically via `dlopen`.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::fs;
use std::io;
use std::os::fd::{FromRawFd, OwnedFd};
use std::os::unix::fs::FileTypeExt;
use std::path::Path;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUdeviceptr = u64;
pub type CUexternalMemory = *mut c_void;

pub const CUDA_SUCCESS: CUresult = 0;

/// `CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED` (verified against `/usr/include/cuda.h`).
pub const CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED: c_int = 124;
/// `CU_POINTER_ATTRIBUTE_SYNC_MEMOPS` (ensures DMA-BUF/P2P memory coherence).
pub const CU_POINTER_ATTRIBUTE_SYNC_MEMOPS: c_int = 6;
/// `CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD` (CUDA 11.7+).
pub const CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD: c_int = 1;
/// `CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD`.
pub const CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD: c_int = 1;

/// `nvdriver` (`nvidia_rs.ko`) UVM `dma-buf` export ioctl (`tools/nv_rs_dmabuf.h`).
pub const NV_RS_UVM_EXPORT_DMABUF: u64 = 0x4e52_0001;
pub const NV_RS_DMABUF_ALLOW_MMAP: u32 = 0x1;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NvRsUvmExportDmabufParams {
    pub va: u64,
    pub size: u64,
    pub flags: u32,
    pub fd: i32,
    pub status: u32,
    pub rm_fd: i32,
}

/// Exact ABI layout of `CUDA_EXTERNAL_MEMORY_HANDLE_DESC` (104 bytes on 64-bit Linux).
#[repr(C)]
pub struct CudaExternalMemoryHandleDesc {
    pub handle_type: c_int,
    pub _pad0: c_int,
    pub fd: c_int,
    pub _handle_pad: [u8; 12],
    pub size: u64,
    pub flags: c_uint,
    pub reserved: [c_uint; 16],
    pub _tail_pad: c_uint,
}

/// Exact ABI layout of `CUDA_EXTERNAL_MEMORY_BUFFER_DESC` (88 bytes on 64-bit Linux).
#[repr(C)]
pub struct CudaExternalMemoryBufferDesc {
    pub offset: u64,
    pub size: u64,
    pub flags: c_uint,
    pub reserved: [c_uint; 16],
    pub _tail_pad: c_uint,
}

pub type PFN_cuInit = unsafe extern "C" fn(flags: c_uint) -> CUresult;
pub type PFN_cuDeviceGetCount = unsafe extern "C" fn(count: *mut c_int) -> CUresult;
pub type PFN_cuDeviceGet = unsafe extern "C" fn(device: *mut CUdevice, ordinal: c_int) -> CUresult;
pub type PFN_cuDeviceGetPCIBusId =
    unsafe extern "C" fn(pciBusId: *mut c_char, len: c_int, dev: CUdevice) -> CUresult;
pub type PFN_cuDeviceGetAttribute =
    unsafe extern "C" fn(pi: *mut c_int, attrib: c_int, dev: CUdevice) -> CUresult;
pub type PFN_cuDevicePrimaryCtxRetain =
    unsafe extern "C" fn(pctx: *mut CUcontext, dev: CUdevice) -> CUresult;
pub type PFN_cuDevicePrimaryCtxRelease = unsafe extern "C" fn(dev: CUdevice) -> CUresult;
pub type PFN_cuCtxSetCurrent = unsafe extern "C" fn(ctx: CUcontext) -> CUresult;
pub type PFN_cuCtxSynchronize = unsafe extern "C" fn() -> CUresult;
pub type PFN_cuMemAlloc = unsafe extern "C" fn(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult;
pub type PFN_cuMemFree = unsafe extern "C" fn(dptr: CUdeviceptr) -> CUresult;
pub type PFN_cuMemcpyHtoD = unsafe extern "C" fn(
    dstDevice: CUdeviceptr,
    srcHost: *const c_void,
    byteCount: usize,
) -> CUresult;
pub type PFN_cuMemcpyDtoH = unsafe extern "C" fn(
    dstHost: *mut c_void,
    srcDevice: CUdeviceptr,
    byteCount: usize,
) -> CUresult;
pub type PFN_cuMemcpyDtoD = unsafe extern "C" fn(
    dstDevice: CUdeviceptr,
    srcDevice: CUdeviceptr,
    byteCount: usize,
) -> CUresult;
pub type PFN_cuPointerSetAttribute =
    unsafe extern "C" fn(value: *const c_void, attribute: c_int, ptr: CUdeviceptr) -> CUresult;
pub type PFN_cuMemGetHandleForAddressRange = unsafe extern "C" fn(
    handle: *mut c_void,
    dptr: CUdeviceptr,
    size: usize,
    handleType: c_int,
    flags: u64,
) -> CUresult;
pub type PFN_cuImportExternalMemory = unsafe extern "C" fn(
    extMem_out: *mut CUexternalMemory,
    memHandleDesc: *const CudaExternalMemoryHandleDesc,
) -> CUresult;
pub type PFN_cuExternalMemoryGetMappedBuffer = unsafe extern "C" fn(
    devPtr: *mut CUdeviceptr,
    extMem: CUexternalMemory,
    bufferDesc: *const CudaExternalMemoryBufferDesc,
) -> CUresult;
pub type PFN_cuDestroyExternalMemory = unsafe extern "C" fn(extMem: CUexternalMemory) -> CUresult;

pub struct CudaLibrary {
    handle: *mut c_void,
    pub cu_init: PFN_cuInit,
    pub cu_device_get_count: PFN_cuDeviceGetCount,
    pub cu_device_get: PFN_cuDeviceGet,
    pub cu_device_get_pci_bus_id: PFN_cuDeviceGetPCIBusId,
    pub cu_device_get_attribute: PFN_cuDeviceGetAttribute,
    pub cu_device_primary_ctx_retain: PFN_cuDevicePrimaryCtxRetain,
    pub cu_device_primary_ctx_release: PFN_cuDevicePrimaryCtxRelease,
    pub cu_ctx_set_current: PFN_cuCtxSetCurrent,
    pub cu_ctx_synchronize: PFN_cuCtxSynchronize,
    pub cu_mem_alloc: PFN_cuMemAlloc,
    pub cu_mem_free: PFN_cuMemFree,
    pub cu_memcpy_htod: PFN_cuMemcpyHtoD,
    pub cu_memcpy_dtoh: PFN_cuMemcpyDtoH,
    pub cu_memcpy_dtod: PFN_cuMemcpyDtoD,
    pub cu_pointer_set_attribute: PFN_cuPointerSetAttribute,
    pub cu_mem_get_handle_for_address_range: Option<PFN_cuMemGetHandleForAddressRange>,
    pub cu_import_external_memory: Option<PFN_cuImportExternalMemory>,
    pub cu_external_memory_get_mapped_buffer: Option<PFN_cuExternalMemoryGetMappedBuffer>,
    pub cu_destroy_external_memory: Option<PFN_cuDestroyExternalMemory>,
}

// SAFETY: Dynamic library handle and resolved CUDA driver function pointers are thread-safe.
unsafe impl Send for CudaLibrary {}
unsafe impl Sync for CudaLibrary {}

#[cfg(target_os = "linux")]
const RTLD_NOW: i32 = 2;
#[cfg(target_os = "linux")]
const RTLD_LOCAL: i32 = 0;

#[cfg(target_os = "linux")]
extern "C" {
    fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
    fn ioctl(fd: i32, request: usize, ...) -> i32;
}

impl CudaLibrary {
    #[cfg(target_os = "linux")]
    pub fn load() -> Option<Self> {
        let candidates = [c"libcuda.so.1", c"libcuda.so"];
        for name in candidates {
            let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                continue;
            }
            let loaded = unsafe { Self::resolve_all(handle) };
            if let Some(lib) = loaded {
                return Some(lib);
            }
            unsafe {
                dlclose(handle);
            }
        }
        None
    }

    #[cfg(not(target_os = "linux"))]
    pub fn load() -> Option<Self> {
        None
    }

    #[cfg(target_os = "linux")]
    unsafe fn resolve_sym<T: Copy>(handle: *mut c_void, name: &CStr) -> Option<T> {
        let sym = unsafe { dlsym(handle, name.as_ptr()) };
        if sym.is_null() {
            return None;
        }
        Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&sym) })
    }

    #[cfg(target_os = "linux")]
    unsafe fn resolve_all(handle: *mut c_void) -> Option<Self> {
        macro_rules! req {
            ($name:literal) => {
                unsafe {
                    Self::resolve_sym(
                        handle,
                        CStr::from_bytes_with_nul_unchecked(concat!($name, "\0").as_bytes()),
                    )
                }?
            };
        }
        macro_rules! opt {
            ($name:literal) => {
                unsafe {
                    Self::resolve_sym(
                        handle,
                        CStr::from_bytes_with_nul_unchecked(concat!($name, "\0").as_bytes()),
                    )
                }
            };
        }

        Some(Self {
            handle,
            cu_init: req!("cuInit"),
            cu_device_get_count: req!("cuDeviceGetCount"),
            cu_device_get: req!("cuDeviceGet"),
            cu_device_get_pci_bus_id: req!("cuDeviceGetPCIBusId"),
            cu_device_get_attribute: req!("cuDeviceGetAttribute"),
            cu_device_primary_ctx_retain: req!("cuDevicePrimaryCtxRetain"),
            cu_device_primary_ctx_release: opt!("cuDevicePrimaryCtxRelease_v2")
                .or_else(|| opt!("cuDevicePrimaryCtxRelease"))?,
            cu_ctx_set_current: req!("cuCtxSetCurrent"),
            cu_ctx_synchronize: req!("cuCtxSynchronize"),
            cu_mem_alloc: opt!("cuMemAlloc_v2").or_else(|| opt!("cuMemAlloc"))?,
            cu_mem_free: opt!("cuMemFree_v2").or_else(|| opt!("cuMemFree"))?,
            cu_memcpy_htod: opt!("cuMemcpyHtoD_v2").or_else(|| opt!("cuMemcpyHtoD"))?,
            cu_memcpy_dtoh: opt!("cuMemcpyDtoH_v2").or_else(|| opt!("cuMemcpyDtoH"))?,
            cu_memcpy_dtod: opt!("cuMemcpyDtoD_v2").or_else(|| opt!("cuMemcpyDtoD"))?,
            cu_pointer_set_attribute: req!("cuPointerSetAttribute"),
            cu_mem_get_handle_for_address_range: opt!("cuMemGetHandleForAddressRange"),
            cu_import_external_memory: opt!("cuImportExternalMemory"),
            cu_external_memory_get_mapped_buffer: opt!("cuExternalMemoryGetMappedBuffer"),
            cu_destroy_external_memory: opt!("cuDestroyExternalMemory"),
        })
    }
}

impl Drop for CudaLibrary {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
    }
}

/// Attempts `nvdriver`'s `NV_RS_UVM_EXPORT_DMABUF` (`0x4e520001`) ioctl over the process's
/// open `/dev/nvidia-uvm` and `/dev/nvidiactl` character device fds (clean-room Rust port
/// of `nvdriver/tools/nv_rs_dmabuf.h`).
///
/// Returns `Ok(Some(fd))` on success, `Ok(None)` if not running on `nvidia_rs.ko`, or
/// `Err` if `nvidia_rs.ko` accepted the ioctl and reported an explicit error.
#[cfg(target_os = "linux")]
pub fn try_nvdriver_uvm_export_dmabuf(
    va: u64,
    size: u64,
    allow_mmap: bool,
) -> Result<Option<OwnedFd>, String> {
    let uvm_fds = find_char_dev_fds(&["nvidia-uvm", "nvidia-rs-uvm"]);
    let rm_fds = find_char_dev_fds(&["nvidiactl", "nvidia-rs-rmapi-ctl"]);
    if uvm_fds.is_empty() || rm_fds.is_empty() {
        return Ok(None);
    }

    let flags = if allow_mmap {
        NV_RS_DMABUF_ALLOW_MMAP
    } else {
        0
    };
    let mut accepted = false;
    let mut last_status = 0u32;

    for &uvm_fd in &uvm_fds {
        for &rm_fd in &rm_fds {
            let mut params = NvRsUvmExportDmabufParams {
                va,
                size,
                flags,
                fd: -1,
                status: 0,
                rm_fd,
            };
            // SAFETY: Valid `NvRsUvmExportDmabufParams` struct passed to `NV_RS_UVM_EXPORT_DMABUF`.
            let rc = unsafe { ioctl(uvm_fd, NV_RS_UVM_EXPORT_DMABUF as usize, &mut params) };
            if rc != 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    return Err("NV_RS_UVM_EXPORT_DMABUF interrupted (EINTR)".to_string());
                }
                break; // Not `nvidia_rs` (ENOTTY) or not a VA-space fd -> try next UVM fd.
            }
            accepted = true;
            if params.status == 0 && params.fd >= 0 {
                // SAFETY: `nvidia_rs` allocated and installed `params.fd` for the caller.
                let owned = unsafe { OwnedFd::from_raw_fd(params.fd) };
                return Ok(Some(owned));
            }
            last_status = params.status;
        }
    }

    if accepted {
        Err(format!(
            "NV_RS_UVM_EXPORT_DMABUF failed with NV_STATUS 0x{last_status:08x}"
        ))
    } else {
        Ok(None)
    }
}

#[cfg(not(target_os = "linux"))]
pub fn try_nvdriver_uvm_export_dmabuf(
    _va: u64,
    _size: u64,
    _allow_mmap: bool,
) -> Result<Option<OwnedFd>, String> {
    Ok(None)
}

#[cfg(target_os = "linux")]
fn find_char_dev_fds(names: &[&str]) -> Vec<i32> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir("/proc/self/fd") else {
        return out;
    };
    for entry in entries.flatten() {
        let fname = entry.file_name();
        let Some(fd_str) = fname.to_str() else {
            continue;
        };
        let Ok(fd) = fd_str.parse::<i32>() else {
            continue;
        };
        let link_path = Path::new("/proc/self/fd").join(fd_str);
        let Ok(target) = fs::read_link(&link_path) else {
            continue;
        };
        let Some(base) = target.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !names.contains(&base) {
            continue;
        }
        if let Ok(meta) = fs::metadata(&link_path) {
            if meta.file_type().is_char_device() {
                out.push(fd);
                if out.len() >= 32 {
                    break;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_struct_layouts_match_cuda_h() {
        assert_eq!(std::mem::size_of::<CudaExternalMemoryHandleDesc>(), 104);
        assert_eq!(std::mem::size_of::<CudaExternalMemoryBufferDesc>(), 88);
        assert_eq!(std::mem::size_of::<NvRsUvmExportDmabufParams>(), 32);
        assert_eq!(std::mem::offset_of!(CudaExternalMemoryHandleDesc, fd), 8);
        assert_eq!(std::mem::offset_of!(CudaExternalMemoryHandleDesc, size), 24);
        assert_eq!(
            std::mem::offset_of!(CudaExternalMemoryHandleDesc, flags),
            32
        );
        assert_eq!(std::mem::offset_of!(CudaExternalMemoryBufferDesc, size), 8);
        assert_eq!(
            std::mem::offset_of!(CudaExternalMemoryBufferDesc, flags),
            16
        );
    }
}
