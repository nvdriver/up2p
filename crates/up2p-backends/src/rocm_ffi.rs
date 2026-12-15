//! Minimal zero-dependency AMD ROCm HIP (`libamdhip64.so`) and HSA (`libhsa-runtime64.so.1`)
//! dynamic bindings loaded via `dlopen`.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_void, CStr};

pub type hipError_t = c_int;
pub type hipExternalMemory_t = *mut c_void;
pub type hsa_status_t = u32;

pub const HIP_SUCCESS: hipError_t = 0;
pub const HSA_STATUS_SUCCESS: hsa_status_t = 0;

pub const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

pub const HIP_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD: c_int = 1;

/// Exact ABI layout of `hipExternalMemoryHandleDesc` (104 bytes on 64-bit Linux).
#[repr(C)]
pub struct HipExternalMemoryHandleDesc {
    pub handle_type: c_int,
    pub _pad0: c_int,
    pub fd: c_int,
    pub _handle_pad: [u8; 12],
    pub size: u64,
    pub flags: c_uint,
    pub reserved: [c_uint; 16],
    pub _tail_pad: c_uint,
}

/// Exact ABI layout of `hipExternalMemoryBufferDesc` (88 bytes on 64-bit Linux).
#[repr(C)]
pub struct HipExternalMemoryBufferDesc {
    pub offset: u64,
    pub size: u64,
    pub flags: c_uint,
    pub reserved: [c_uint; 16],
    pub _tail_pad: c_uint,
}

pub type PFN_hipGetDeviceCount = unsafe extern "C" fn(count: *mut c_int) -> hipError_t;
pub type PFN_hipSetDevice = unsafe extern "C" fn(deviceId: c_int) -> hipError_t;
pub type PFN_hipDeviceGetPCIBusId =
    unsafe extern "C" fn(pciBusId: *mut c_char, len: c_int, device: c_int) -> hipError_t;
pub type PFN_hipMalloc = unsafe extern "C" fn(ptr: *mut *mut c_void, size: usize) -> hipError_t;
pub type PFN_hipFree = unsafe extern "C" fn(ptr: *mut c_void) -> hipError_t;
pub type PFN_hipMemcpy = unsafe extern "C" fn(
    dst: *mut c_void,
    src: *const c_void,
    sizeBytes: usize,
    kind: c_int,
) -> hipError_t;
pub type PFN_hipDeviceSynchronize = unsafe extern "C" fn() -> hipError_t;
pub type PFN_hipImportExternalMemory = unsafe extern "C" fn(
    extMem_out: *mut hipExternalMemory_t,
    memHandleDesc: *const HipExternalMemoryHandleDesc,
) -> hipError_t;
pub type PFN_hipExternalMemoryGetMappedBuffer = unsafe extern "C" fn(
    devPtr: *mut *mut c_void,
    extMem: hipExternalMemory_t,
    bufferDesc: *const HipExternalMemoryBufferDesc,
) -> hipError_t;
pub type PFN_hipDestroyExternalMemory =
    unsafe extern "C" fn(extMem: hipExternalMemory_t) -> hipError_t;

/// Official ROCm HSA/KFD VRAM `dma-buf` exporter (`libhsa-runtime64.so.1`).
pub type PFN_hsa_amd_portable_export_dmabuf = unsafe extern "C" fn(
    ptr: *const c_void,
    size: usize,
    dmabuf: *mut c_int,
    offset: *mut u64,
) -> hsa_status_t;

pub struct RocmLibrary {
    hip_handle: *mut c_void,
    hsa_handle: *mut c_void,
    pub hip_get_device_count: PFN_hipGetDeviceCount,
    pub hip_set_device: PFN_hipSetDevice,
    pub hip_device_get_pci_bus_id: PFN_hipDeviceGetPCIBusId,
    pub hip_malloc: PFN_hipMalloc,
    pub hip_free: PFN_hipFree,
    pub hip_memcpy: PFN_hipMemcpy,
    pub hip_device_synchronize: PFN_hipDeviceSynchronize,
    pub hip_import_external_memory: Option<PFN_hipImportExternalMemory>,
    pub hip_external_memory_get_mapped_buffer: Option<PFN_hipExternalMemoryGetMappedBuffer>,
    pub hip_destroy_external_memory: Option<PFN_hipDestroyExternalMemory>,
    pub hsa_amd_portable_export_dmabuf: Option<PFN_hsa_amd_portable_export_dmabuf>,
}

// SAFETY: Dynamic library handles and resolved function pointers are thread-safe.
unsafe impl Send for RocmLibrary {}
unsafe impl Sync for RocmLibrary {}

#[cfg(target_os = "linux")]
const RTLD_NOW: i32 = 2;
#[cfg(target_os = "linux")]
const RTLD_LOCAL: i32 = 0;

#[cfg(target_os = "linux")]
extern "C" {
    fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}

impl RocmLibrary {
    #[cfg(target_os = "linux")]
    pub fn load() -> Option<Self> {
        let hip_candidates = [
            c"libamdhip64.so",
            c"/opt/rocm/lib/libamdhip64.so",
            c"libamdhip64.so.6",
            c"libamdhip64.so.5",
        ];
        let mut hip_handle: *mut c_void = std::ptr::null_mut();
        for name in hip_candidates {
            hip_handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if !hip_handle.is_null() {
                break;
            }
        }
        if hip_handle.is_null() {
            return None;
        }

        let hsa_candidates = [
            c"libhsa-runtime64.so.1",
            c"/opt/rocm/lib/libhsa-runtime64.so.1",
            c"libhsa-runtime64.so",
        ];
        let mut hsa_handle: *mut c_void = std::ptr::null_mut();
        for name in hsa_candidates {
            hsa_handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if !hsa_handle.is_null() {
                break;
            }
        }

        let resolved = unsafe { Self::resolve_all(hip_handle, hsa_handle) };
        if let Some(lib) = resolved {
            return Some(lib);
        }
        unsafe {
            if !hsa_handle.is_null() {
                dlclose(hsa_handle);
            }
            dlclose(hip_handle);
        }
        None
    }

    #[cfg(not(target_os = "linux"))]
    pub fn load() -> Option<Self> {
        None
    }

    #[cfg(target_os = "linux")]
    unsafe fn resolve_sym<T: Copy>(handle: *mut c_void, name: &CStr) -> Option<T> {
        if handle.is_null() {
            return None;
        }
        let sym = unsafe { dlsym(handle, name.as_ptr()) };
        if sym.is_null() {
            return None;
        }
        Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&sym) })
    }

    #[cfg(target_os = "linux")]
    unsafe fn resolve_all(hip_handle: *mut c_void, hsa_handle: *mut c_void) -> Option<Self> {
        macro_rules! req {
            ($name:literal) => {
                unsafe {
                    Self::resolve_sym(
                        hip_handle,
                        CStr::from_bytes_with_nul_unchecked(concat!($name, "\0").as_bytes()),
                    )
                }?
            };
        }
        macro_rules! opt {
            ($h:expr, $name:literal) => {
                unsafe {
                    Self::resolve_sym(
                        $h,
                        CStr::from_bytes_with_nul_unchecked(concat!($name, "\0").as_bytes()),
                    )
                }
            };
        }

        Some(Self {
            hip_handle,
            hsa_handle,
            hip_get_device_count: req!("hipGetDeviceCount"),
            hip_set_device: req!("hipSetDevice"),
            hip_device_get_pci_bus_id: req!("hipDeviceGetPCIBusId"),
            hip_malloc: req!("hipMalloc"),
            hip_free: req!("hipFree"),
            hip_memcpy: req!("hipMemcpy"),
            hip_device_synchronize: req!("hipDeviceSynchronize"),
            hip_import_external_memory: opt!(hip_handle, "hipImportExternalMemory"),
            hip_external_memory_get_mapped_buffer: opt!(
                hip_handle,
                "hipExternalMemoryGetMappedBuffer"
            ),
            hip_destroy_external_memory: opt!(hip_handle, "hipDestroyExternalMemory"),
            hsa_amd_portable_export_dmabuf: opt!(hsa_handle, "hsa_amd_portable_export_dmabuf"),
        })
    }
}

impl Drop for RocmLibrary {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            if !self.hsa_handle.is_null() {
                dlclose(self.hsa_handle);
            }
            if !self.hip_handle.is_null() {
                dlclose(self.hip_handle);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hip_external_memory_struct_layouts_match_rocm_abi() {
        assert_eq!(std::mem::size_of::<HipExternalMemoryHandleDesc>(), 104);
        assert_eq!(std::mem::size_of::<HipExternalMemoryBufferDesc>(), 88);
        assert_eq!(std::mem::offset_of!(HipExternalMemoryHandleDesc, fd), 8);
        assert_eq!(std::mem::offset_of!(HipExternalMemoryHandleDesc, size), 24);
        assert_eq!(std::mem::offset_of!(HipExternalMemoryHandleDesc, flags), 32);
    }
}
