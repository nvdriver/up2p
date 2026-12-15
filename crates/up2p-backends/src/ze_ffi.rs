//! Minimal zero-dependency Intel oneAPI Level Zero (`libze_loader.so.1`) bindings
//! loaded dynamically via `dlopen`.
//!
//! All structure types and layouts are verified directly against `oneapi-src/level-zero/include/ze_api.h`.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_int, c_void, CStr};

pub type ze_result_t = u32;
pub type ze_structure_type_t = u32;
pub type ze_driver_handle_t = *mut c_void;
pub type ze_device_handle_t = *mut c_void;
pub type ze_context_handle_t = *mut c_void;
pub type ze_command_list_handle_t = *mut c_void;
pub type ze_event_handle_t = *mut c_void;

pub const ZE_RESULT_SUCCESS: ze_result_t = 0;

// Verified against official `oneapi-src/level-zero/include/ze_api.h`
pub const ZE_STRUCTURE_TYPE_CONTEXT_DESC: ze_structure_type_t = 0x0d;
pub const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC: ze_structure_type_t = 0x0e;
pub const ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC: ze_structure_type_t = 0x15;
pub const ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES: ze_structure_type_t = 0x17;
pub const ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC: ze_structure_type_t = 0x18;
pub const ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD: ze_structure_type_t = 0x19;
pub const ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD: ze_structure_type_t = 0x1a;
pub const ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES: ze_structure_type_t = 0x10008;

pub const ZE_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_FD: u32 = 1 << 0;
pub const ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF: u32 = 1 << 1;
pub const ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS: u32 = 1;

#[repr(C)]
pub struct ze_context_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub flags: u32,
}

#[repr(C)]
pub struct ze_command_queue_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub ordinal: u32,
    pub index: u32,
    pub flags: u32,
    pub mode: u32,
    pub priority: u32,
}

#[repr(C)]
pub struct ze_device_mem_alloc_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub flags: u32,
    pub ordinal: u32,
}

#[repr(C)]
pub struct ze_memory_allocation_properties_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
    pub mem_type: u32,
    pub id: u64,
    pub pageSize: u64,
}

#[repr(C)]
pub struct ze_external_memory_export_desc_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub flags: u32,
}

#[repr(C)]
pub struct ze_external_memory_export_fd_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
    pub flags: u32,
    pub fd: c_int,
}

#[repr(C)]
pub struct ze_external_memory_import_fd_t {
    pub stype: ze_structure_type_t,
    pub pNext: *const c_void,
    pub flags: u32,
    pub fd: c_int,
}

#[repr(C)]
#[derive(Default)]
pub struct ze_pci_address_ext_t {
    pub domain: u32,
    pub bus: u32,
    pub device: u32,
    pub function: u32,
}

#[repr(C)]
#[derive(Default)]
pub struct ze_pci_speed_ext_t {
    pub genVersion: i32,
    pub width: i32,
    pub maxBandwidth: i64,
}

#[repr(C)]
pub struct ze_pci_ext_properties_t {
    pub stype: ze_structure_type_t,
    pub pNext: *mut c_void,
    pub address: ze_pci_address_ext_t,
    pub maxSpeed: ze_pci_speed_ext_t,
}

pub type PFN_zeInit = unsafe extern "C" fn(flags: u32) -> ze_result_t;
pub type PFN_zeDriverGet =
    unsafe extern "C" fn(pCount: *mut u32, phDrivers: *mut ze_driver_handle_t) -> ze_result_t;
pub type PFN_zeDeviceGet = unsafe extern "C" fn(
    hDriver: ze_driver_handle_t,
    pCount: *mut u32,
    phDevices: *mut ze_device_handle_t,
) -> ze_result_t;
pub type PFN_zeDevicePciGetPropertiesExt = unsafe extern "C" fn(
    hDevice: ze_device_handle_t,
    pPciProperties: *mut ze_pci_ext_properties_t,
) -> ze_result_t;
pub type PFN_zeContextCreate = unsafe extern "C" fn(
    hDriver: ze_driver_handle_t,
    desc: *const ze_context_desc_t,
    phContext: *mut ze_context_handle_t,
) -> ze_result_t;
pub type PFN_zeContextDestroy = unsafe extern "C" fn(hContext: ze_context_handle_t) -> ze_result_t;
pub type PFN_zeCommandListCreateImmediate = unsafe extern "C" fn(
    hContext: ze_context_handle_t,
    hDevice: ze_device_handle_t,
    altdesc: *const ze_command_queue_desc_t,
    phCommandList: *mut ze_command_list_handle_t,
) -> ze_result_t;
pub type PFN_zeCommandListDestroy =
    unsafe extern "C" fn(hCommandList: ze_command_list_handle_t) -> ze_result_t;
pub type PFN_zeCommandListHostSynchronize =
    unsafe extern "C" fn(hCommandList: ze_command_list_handle_t, timeout: u64) -> ze_result_t;
pub type PFN_zeMemAllocDevice = unsafe extern "C" fn(
    hContext: ze_context_handle_t,
    device_desc: *const ze_device_mem_alloc_desc_t,
    size: usize,
    alignment: usize,
    hDevice: ze_device_handle_t,
    pptr: *mut *mut c_void,
) -> ze_result_t;
pub type PFN_zeMemFree =
    unsafe extern "C" fn(hContext: ze_context_handle_t, ptr: *mut c_void) -> ze_result_t;
pub type PFN_zeMemGetAllocProperties = unsafe extern "C" fn(
    hContext: ze_context_handle_t,
    ptr: *const c_void,
    pMemAllocProperties: *mut ze_memory_allocation_properties_t,
    phDevice: *mut ze_device_handle_t,
) -> ze_result_t;
pub type PFN_zeCommandListAppendMemoryCopy = unsafe extern "C" fn(
    hCommandList: ze_command_list_handle_t,
    dstptr: *mut c_void,
    srcptr: *const c_void,
    size: usize,
    hSignalEvent: ze_event_handle_t,
    numWaitEvents: u32,
    phWaitEvents: *mut ze_event_handle_t,
) -> ze_result_t;

pub struct ZeLibrary {
    handle: *mut c_void,
    pub ze_init: PFN_zeInit,
    pub ze_driver_get: PFN_zeDriverGet,
    pub ze_device_get: PFN_zeDeviceGet,
    pub ze_device_pci_get_properties_ext: Option<PFN_zeDevicePciGetPropertiesExt>,
    pub ze_context_create: PFN_zeContextCreate,
    pub ze_context_destroy: PFN_zeContextDestroy,
    pub ze_command_list_create_immediate: PFN_zeCommandListCreateImmediate,
    pub ze_command_list_destroy: PFN_zeCommandListDestroy,
    pub ze_command_list_host_synchronize: Option<PFN_zeCommandListHostSynchronize>,
    pub ze_mem_alloc_device: PFN_zeMemAllocDevice,
    pub ze_mem_free: PFN_zeMemFree,
    pub ze_mem_get_alloc_properties: PFN_zeMemGetAllocProperties,
    pub ze_command_list_append_memory_copy: PFN_zeCommandListAppendMemoryCopy,
}

// SAFETY: Dynamic library handle and Level Zero function pointers are thread-safe.
unsafe impl Send for ZeLibrary {}
unsafe impl Sync for ZeLibrary {}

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

impl ZeLibrary {
    #[cfg(target_os = "linux")]
    pub fn load() -> Option<Self> {
        let candidates = [c"libze_loader.so.1", c"libze_loader.so"];
        for name in candidates {
            let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                continue;
            }
            if let Some(lib) = unsafe { Self::resolve_all(handle) } {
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
            ze_init: req!("zeInit"),
            ze_driver_get: req!("zeDriverGet"),
            ze_device_get: req!("zeDeviceGet"),
            ze_device_pci_get_properties_ext: opt!("zeDevicePciGetPropertiesExt"),
            ze_context_create: req!("zeContextCreate"),
            ze_context_destroy: req!("zeContextDestroy"),
            ze_command_list_create_immediate: req!("zeCommandListCreateImmediate"),
            ze_command_list_destroy: req!("zeCommandListDestroy"),
            ze_command_list_host_synchronize: opt!("zeCommandListHostSynchronize"),
            ze_mem_alloc_device: req!("zeMemAllocDevice"),
            ze_mem_free: req!("zeMemFree"),
            ze_mem_get_alloc_properties: req!("zeMemGetAllocProperties"),
            ze_command_list_append_memory_copy: req!("zeCommandListAppendMemoryCopy"),
        })
    }
}

impl Drop for ZeLibrary {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_zero_struct_layouts_match_ze_api_h() {
        assert_eq!(std::mem::size_of::<ze_context_desc_t>(), 24);
        assert_eq!(std::mem::size_of::<ze_device_mem_alloc_desc_t>(), 24);
        assert_eq!(std::mem::size_of::<ze_external_memory_export_desc_t>(), 24);
        assert_eq!(std::mem::size_of::<ze_external_memory_export_fd_t>(), 24);
        assert_eq!(std::mem::size_of::<ze_external_memory_import_fd_t>(), 24);
        assert_eq!(std::mem::size_of::<ze_memory_allocation_properties_t>(), 40);
        assert_eq!(std::mem::size_of::<ze_pci_ext_properties_t>(), 48);
    }
}
