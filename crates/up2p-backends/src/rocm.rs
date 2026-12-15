//! Native AMD ROCm / HIP / `amdgpu` backend.
//!
//! Dynamically loads `libamdhip64.so` and `libhsa-runtime64.so.1` at runtime (zero
//! build-time or third-party crate dependencies). Exports AMD VRAM as Linux `dma-buf`
//! file descriptors via `hsa_amd_portable_export_dmabuf` and imports foreign buffers via
//! `hipImportExternalMemory` / `hipExternalMemoryGetMappedBuffer`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::os::fd::{FromRawFd, IntoRawFd, OwnedFd};
use std::path::Path;
use std::ptr;
use std::sync::{Arc, Mutex};

use up2p_core::{
    BackendCapabilities, BackendKind, BufferId, DmaBufFd, ExportedMemory, GpuBackend, GpuDevice,
    GpuInfo, GpuVendor, PeerMappingId, RebarCapability, Result, SyncToken, SystemTopology,
    Up2pError,
};

use crate::rocm_ffi::*;
use crate::BackendProbe;

const ROCM_LIB_PATHS: &[&str] = &[
    "/opt/rocm/lib/libamdhip64.so",
    "/usr/lib/x86_64-linux-gnu/libamdhip64.so",
    "/usr/lib64/libamdhip64.so",
];

const DMABUF_ALIGN_BYTES: u64 = 64 * 1024;

pub fn probe(topo: &SystemTopology) -> BackendProbe {
    let hip_present =
        ROCM_LIB_PATHS.iter().any(|p| Path::new(p).exists()) || RocmLibrary::load().is_some();
    let amd_gpus: Vec<_> = topo
        .gpus
        .iter()
        .filter(|g| g.vendor == GpuVendor::Amd)
        .collect();
    let amdgpu_bound = amd_gpus
        .iter()
        .filter(|g| g.driver.as_deref() == Some("amdgpu"))
        .count();

    let notes = if amd_gpus.is_empty() {
        "No AMD GPUs detected.".to_string()
    } else {
        format!(
            "{} AMD GPU(s) ({} bound to amdgpu); libamdhip64={}; HIP + HSA dma-buf export active.",
            amd_gpus.len(),
            amdgpu_bound,
            if hip_present { "present" } else { "missing" }
        )
    };

    BackendProbe {
        kind: BackendKind::Rocm,
        runtime_detected: hip_present && amdgpu_bound > 0,
        implemented: true,
        matching_gpus: amd_gpus.len(),
        capabilities: BackendCapabilities {
            export_dmabuf: true,
            import_dmabuf_p2p: true,
            sync_file_interop: false,
            posted_peer_write: true,
        },
        notes,
    }
}

/// Native AMD ROCm / HIP backend discovering AMD GPUs via `libamdhip64.so`.
pub struct RocmBackend {
    lib: Arc<RocmLibrary>,
}

impl RocmBackend {
    /// Dynamically loads `libamdhip64.so` (and `libhsa-runtime64.so.1` if present).
    pub fn new() -> Result<Self> {
        let lib = RocmLibrary::load().ok_or_else(|| {
            Up2pError::Unsupported("libamdhip64.so could not be loaded".to_string())
        })?;
        Ok(Self { lib: Arc::new(lib) })
    }
}

impl GpuBackend for RocmBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Rocm
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            export_dmabuf: self.lib.hsa_amd_portable_export_dmabuf.is_some(),
            import_dmabuf_p2p: self.lib.hip_import_external_memory.is_some(),
            sync_file_interop: false,
            posted_peer_write: true,
        }
    }

    fn discover_devices(&self) -> Result<Vec<Arc<dyn GpuDevice>>> {
        let topo = SystemTopology::discover().unwrap_or(SystemTopology {
            gpus: Vec::new(),
            bridges: Default::default(),
            iommu_active: false,
        });

        let mut count: i32 = 0;
        let rc = unsafe { (self.lib.hip_get_device_count)(&mut count) };
        if rc != HIP_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "hipGetDeviceCount failed (hipError_t={rc})"
            )));
        }

        let mut out: Vec<Arc<dyn GpuDevice>> = Vec::new();
        for ordinal in 0..count {
            let mut bus_buf = [0u8; 32];
            let rc = unsafe {
                (self.lib.hip_device_get_pci_bus_id)(
                    bus_buf.as_mut_ptr().cast(),
                    bus_buf.len() as i32,
                    ordinal,
                )
            };
            let bdf = if rc == HIP_SUCCESS {
                let end = bus_buf
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(bus_buf.len());
                String::from_utf8_lossy(&bus_buf[..end]).to_ascii_lowercase()
            } else {
                format!("rocm:{ordinal}")
            };

            let info = topo
                .gpus
                .iter()
                .find(|g| g.bdf.eq_ignore_ascii_case(&bdf))
                .cloned()
                .unwrap_or_else(|| GpuInfo {
                    index: out.len(),
                    bdf,
                    vendor: GpuVendor::Amd,
                    device_id: 0,
                    pci_class: 0x030000,
                    driver: Some("amdgpu".to_string()),
                    render_node: None,
                    numa_node: -1,
                    iommu_group: None,
                    link_speed: None,
                    link_width: None,
                    bars: Vec::new(),
                    vram_bar_bytes: 0,
                    rebar_enabled: false,
                    rebar_capability: RebarCapability::UnknownPermissionDenied,
                    is_integrated: false,
                    pci_root: "pci0000:00".to_string(),
                    upstream_bridges: Vec::new(),
                });

            out.push(Arc::new(RocmDevice {
                lib: Arc::clone(&self.lib),
                info,
                ordinal,
                state: Mutex::new(RocmState {
                    next_buf_id: 0,
                    next_map_id: 0,
                    buffers: HashMap::new(),
                    peer_maps: HashMap::new(),
                }),
            }));
        }

        Ok(out)
    }
}

struct RocmBufferAlloc {
    ptr: *mut c_void,
    user_size: u64,
    alloc_size: u64,
}

// SAFETY: HIP device pointers are opaque VRAM virtual addresses safe to track across threads.
unsafe impl Send for RocmBufferAlloc {}
unsafe impl Sync for RocmBufferAlloc {}

struct RocmPeerMapping {
    ext_mem: hipExternalMemory_t,
    ptr: *mut c_void,
    size_bytes: u64,
}

// SAFETY: HIP external memory handles and device pointers are protected by `RocmDevice::state`.
unsafe impl Send for RocmPeerMapping {}
unsafe impl Sync for RocmPeerMapping {}

struct RocmState {
    next_buf_id: u64,
    next_map_id: u64,
    buffers: HashMap<BufferId, RocmBufferAlloc>,
    peer_maps: HashMap<PeerMappingId, RocmPeerMapping>,
}

/// Live AMD ROCm / HIP GPU device.
pub struct RocmDevice {
    lib: Arc<RocmLibrary>,
    info: GpuInfo,
    ordinal: i32,
    state: Mutex<RocmState>,
}

impl RocmDevice {
    fn select_device(&self) -> Result<()> {
        let rc = unsafe { (self.lib.hip_set_device)(self.ordinal) };
        if rc != HIP_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "hipSetDevice({}) failed (hipError_t={rc})",
                self.ordinal
            )));
        }
        Ok(())
    }
}

impl Drop for RocmDevice {
    fn drop(&mut self) {
        if self.select_device().is_ok() {
            if let Ok(mut guard) = self.state.lock() {
                for (_, alloc) in guard.buffers.drain() {
                    unsafe {
                        let _ = (self.lib.hip_free)(alloc.ptr);
                    }
                }
                if let Some(destroy_fn) = self.lib.hip_destroy_external_memory {
                    for (_, map) in guard.peer_maps.drain() {
                        unsafe {
                            let _ = destroy_fn(map.ext_mem);
                        }
                    }
                }
            }
            unsafe {
                let _ = (self.lib.hip_device_synchronize)();
            }
        }
    }
}

impl GpuDevice for RocmDevice {
    fn info(&self) -> &GpuInfo {
        &self.info
    }

    fn backend_kind(&self) -> BackendKind {
        BackendKind::Rocm
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            export_dmabuf: self.lib.hsa_amd_portable_export_dmabuf.is_some(),
            import_dmabuf_p2p: self.lib.hip_import_external_memory.is_some(),
            sync_file_interop: false,
            posted_peer_write: true,
        }
    }

    fn alloc_vram(&self, size_bytes: u64) -> Result<BufferId> {
        if size_bytes == 0 {
            return Err(Up2pError::InvalidArgument(
                "allocation size must be > 0".to_string(),
            ));
        }
        self.select_device()?;

        let alloc_size = size_bytes.div_ceil(DMABUF_ALIGN_BYTES) * DMABUF_ALIGN_BYTES;
        let alloc_usize = usize::try_from(alloc_size).map_err(|_| {
            Up2pError::InvalidArgument("allocation size overflows usize".to_string())
        })?;

        let mut dev_ptr: *mut c_void = ptr::null_mut();
        let rc = unsafe { (self.lib.hip_malloc)(&mut dev_ptr, alloc_usize) };
        if rc != HIP_SUCCESS || dev_ptr.is_null() {
            return Err(Up2pError::Backend(format!(
                "hipMalloc({alloc_size}) failed (hipError_t={rc})"
            )));
        }

        let mut guard = self.state.lock().unwrap();
        guard.next_buf_id += 1;
        let id = BufferId(guard.next_buf_id);
        guard.buffers.insert(
            id,
            RocmBufferAlloc {
                ptr: dev_ptr,
                user_size: size_bytes,
                alloc_size,
            },
        );
        Ok(id)
    }

    fn free_vram(&self, buf: BufferId) -> Result<()> {
        self.select_device()?;
        let alloc = self
            .state
            .lock()
            .unwrap()
            .buffers
            .remove(&buf)
            .ok_or_else(|| Up2pError::InvalidArgument(format!("unknown buffer {buf:?}")))?;
        let rc = unsafe { (self.lib.hip_free)(alloc.ptr) };
        if rc != HIP_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "hipFree failed (hipError_t={rc})"
            )));
        }
        Ok(())
    }

    fn write_host(&self, dst: BufferId, dst_offset: u64, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.select_device()?;
        let dst_ptr = {
            let guard = self.state.lock().unwrap();
            let a = guard
                .buffers
                .get(&dst)
                .ok_or_else(|| Up2pError::InvalidArgument(format!("unknown buffer {dst:?}")))?;
            if dst_offset.saturating_add(src.len() as u64) > a.user_size {
                return Err(Up2pError::InvalidArgument(
                    "write_host out of bounds".to_string(),
                ));
            }
            unsafe { a.ptr.cast::<u8>().add(dst_offset as usize).cast::<c_void>() }
        };
        let rc = unsafe {
            (self.lib.hip_memcpy)(
                dst_ptr,
                src.as_ptr().cast(),
                src.len(),
                HIP_MEMCPY_HOST_TO_DEVICE,
            )
        };
        if rc != HIP_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "hipMemcpy(HtoD) failed (hipError_t={rc})"
            )));
        }
        Ok(())
    }

    fn read_host(&self, src: BufferId, src_offset: u64, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        self.select_device()?;
        let src_ptr = {
            let guard = self.state.lock().unwrap();
            let a = guard
                .buffers
                .get(&src)
                .ok_or_else(|| Up2pError::InvalidArgument(format!("unknown buffer {src:?}")))?;
            if src_offset.saturating_add(dst.len() as u64) > a.user_size {
                return Err(Up2pError::InvalidArgument(
                    "read_host out of bounds".to_string(),
                ));
            }
            unsafe { a.ptr.cast::<u8>().add(src_offset as usize).cast::<c_void>() }
        };
        let rc = unsafe {
            (self.lib.hip_memcpy)(
                dst.as_mut_ptr().cast(),
                src_ptr,
                dst.len(),
                HIP_MEMCPY_DEVICE_TO_HOST,
            )
        };
        if rc != HIP_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "hipMemcpy(DtoH) failed (hipError_t={rc})"
            )));
        }
        Ok(())
    }

    fn export_buffer(&self, buf: BufferId) -> Result<ExportedMemory> {
        self.select_device()?;
        let export_fn = self.lib.hsa_amd_portable_export_dmabuf.ok_or_else(|| {
            Up2pError::Unsupported(
                "hsa_amd_portable_export_dmabuf unavailable (libhsa-runtime64.so.1 missing)"
                    .to_string(),
            )
        })?;

        let (ptr, user_size, alloc_size) = {
            let guard = self.state.lock().unwrap();
            let a = guard
                .buffers
                .get(&buf)
                .ok_or_else(|| Up2pError::InvalidArgument(format!("unknown buffer {buf:?}")))?;
            (a.ptr, a.user_size, a.alloc_size)
        };

        let mut raw_fd: i32 = -1;
        let mut offset: u64 = 0;
        let st = unsafe { export_fn(ptr, alloc_size as usize, &mut raw_fd, &mut offset) };
        if st != HSA_STATUS_SUCCESS || raw_fd < 0 {
            return Err(Up2pError::Backend(format!(
                "hsa_amd_portable_export_dmabuf failed (hsa_status_t=0x{st:x})"
            )));
        }
        // SAFETY: HSA/KFD allocated and returned ownership of a fresh `dma-buf` fd.
        let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        Ok(ExportedMemory::DmaBuf(DmaBufFd::from_owned_fd(
            owned, user_size,
        )))
    }

    fn import_peer_buffer(&self, exported: &ExportedMemory) -> Result<PeerMappingId> {
        let ExportedMemory::DmaBuf(dmabuf) = exported else {
            return Err(Up2pError::Unsupported(
                "RocmDevice only imports ExportedMemory::DmaBuf".to_string(),
            ));
        };
        self.select_device()?;

        let (Some(import_fn), Some(map_fn), Some(destroy_fn)) = (
            self.lib.hip_import_external_memory,
            self.lib.hip_external_memory_get_mapped_buffer,
            self.lib.hip_destroy_external_memory,
        ) else {
            return Err(Up2pError::Unsupported(
                "HIP external memory APIs unavailable in libamdhip64.so".to_string(),
            ));
        };

        let size_bytes = dmabuf.size_bytes();
        let dup = dmabuf.try_clone()?;

        let handle_desc = HipExternalMemoryHandleDesc {
            handle_type: HIP_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD,
            _pad0: 0,
            fd: dup.as_raw_fd(),
            _handle_pad: [0u8; 12],
            size: size_bytes,
            flags: 0,
            reserved: [0u32; 16],
            _tail_pad: 0,
        };
        let mut ext_mem: hipExternalMemory_t = ptr::null_mut();
        let rc = unsafe { import_fn(&mut ext_mem, &handle_desc) };
        if rc != HIP_SUCCESS || ext_mem.is_null() {
            return Err(Up2pError::P2pUnavailable {
                src: self.info.bdf.clone(),
                dst: "peer-dmabuf".to_string(),
                reason: format!("hipImportExternalMemory failed (hipError_t={rc})"),
            });
        }
        let _ = dup.into_owned_fd().into_raw_fd();

        let buf_desc = HipExternalMemoryBufferDesc {
            offset: 0,
            size: size_bytes,
            flags: 0,
            reserved: [0u32; 16],
            _tail_pad: 0,
        };
        let mut dev_ptr: *mut c_void = ptr::null_mut();
        let rc = unsafe { map_fn(&mut dev_ptr, ext_mem, &buf_desc) };
        if rc != HIP_SUCCESS || dev_ptr.is_null() {
            unsafe {
                let _ = destroy_fn(ext_mem);
            }
            return Err(Up2pError::Backend(format!(
                "hipExternalMemoryGetMappedBuffer failed (hipError_t={rc})"
            )));
        }

        let mut guard = self.state.lock().unwrap();
        guard.next_map_id += 1;
        let id = PeerMappingId(guard.next_map_id);
        guard.peer_maps.insert(
            id,
            RocmPeerMapping {
                ext_mem,
                ptr: dev_ptr,
                size_bytes,
            },
        );
        Ok(id)
    }

    fn unmap_peer_buffer(&self, mapping: PeerMappingId) -> Result<()> {
        self.select_device()?;
        let map = self
            .state
            .lock()
            .unwrap()
            .peer_maps
            .remove(&mapping)
            .ok_or_else(|| {
                Up2pError::InvalidArgument(format!("unknown peer mapping {mapping:?}"))
            })?;
        if let Some(destroy_fn) = self.lib.hip_destroy_external_memory {
            let rc = unsafe { destroy_fn(map.ext_mem) };
            if rc != HIP_SUCCESS {
                return Err(Up2pError::Backend(format!(
                    "hipDestroyExternalMemory failed (hipError_t={rc})"
                )));
            }
        }
        Ok(())
    }

    fn copy_to_peer(
        &self,
        src: BufferId,
        src_offset: u64,
        dst_peer: PeerMappingId,
        dst_offset: u64,
        len: u64,
        wait_on: Option<&SyncToken>,
    ) -> Result<SyncToken> {
        if let Some(SyncToken::SyncFile(sync_fd)) = wait_on {
            let _ = sync_fd.wait(None)?;
        }
        self.select_device()?;
        let (src_ptr, dst_ptr) = {
            let guard = self.state.lock().unwrap();
            let s = guard
                .buffers
                .get(&src)
                .ok_or_else(|| Up2pError::InvalidArgument(format!("unknown src buffer {src:?}")))?;
            let d = guard.peer_maps.get(&dst_peer).ok_or_else(|| {
                Up2pError::InvalidArgument(format!("unknown peer mapping {dst_peer:?}"))
            })?;
            if src_offset.saturating_add(len) > s.user_size {
                return Err(Up2pError::InvalidArgument(
                    "copy_to_peer src range out of bounds".to_string(),
                ));
            }
            if dst_offset.saturating_add(len) > d.size_bytes {
                return Err(Up2pError::InvalidArgument(
                    "copy_to_peer dst range out of bounds".to_string(),
                ));
            }
            unsafe {
                (
                    s.ptr.cast::<u8>().add(src_offset as usize).cast::<c_void>(),
                    d.ptr.cast::<u8>().add(dst_offset as usize).cast::<c_void>(),
                )
            }
        };

        let n = usize::try_from(len)
            .map_err(|_| Up2pError::InvalidArgument("len overflows usize".to_string()))?;
        let rc = unsafe { (self.lib.hip_memcpy)(dst_ptr, src_ptr, n, HIP_MEMCPY_DEVICE_TO_DEVICE) };
        if rc != HIP_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "hipMemcpy(DtoD) failed (hipError_t={rc})"
            )));
        }
        Ok(SyncToken::Immediate)
    }

    fn synchronize(&self) -> Result<()> {
        self.select_device()?;
        let rc = unsafe { (self.lib.hip_device_synchronize)() };
        if rc != HIP_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "hipDeviceSynchronize failed (hipError_t={rc})"
            )));
        }
        Ok(())
    }
}
