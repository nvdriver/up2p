//! Native Intel Level Zero (`libze_loader.so.1`) / `xe` DRM PRIME backend.
//!
//! Targets discrete Intel Arc and Data Center Max GPUs with native `dma-buf` export
//! (`ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF` via `zeMemAllocDevice` + `zeMemGetAllocProperties`)
//! and direct `dma-buf` peer import (`ze_external_memory_import_fd_t`).

use std::collections::HashMap;
use std::ffi::c_void;
use std::os::fd::{BorrowedFd, OwnedFd};
use std::path::Path;
use std::ptr;
use std::sync::{Arc, Mutex};

use up2p_core::{
    BackendCapabilities, BackendKind, BufferId, DmaBufFd, ExportedMemory, GpuBackend, GpuDevice,
    GpuInfo, GpuVendor, PeerMappingId, RebarCapability, Result, SyncToken, SystemTopology,
    Up2pError,
};

use crate::ze_ffi::*;
use crate::BackendProbe;

const ZE_LIB_PATHS: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu/libze_loader.so.1",
    "/usr/lib64/libze_loader.so.1",
    "/usr/lib/libze_loader.so.1",
];

const DMABUF_ALIGN_BYTES: u64 = 64 * 1024;

pub fn probe(topo: &SystemTopology) -> BackendProbe {
    let ze_present =
        ZE_LIB_PATHS.iter().any(|p| Path::new(p).exists()) || ZeLibrary::load().is_some();
    let intel_gpus: Vec<_> = topo
        .gpus
        .iter()
        .filter(|g| g.vendor == GpuVendor::Intel)
        .collect();
    let xe_bound = intel_gpus
        .iter()
        .filter(|g| g.driver.as_deref() == Some("xe"))
        .count();

    let notes = if intel_gpus.is_empty() {
        "No Intel GPUs detected.".to_string()
    } else {
        format!(
            "{} Intel GPU(s) ({} bound to xe); libze_loader={}; Level Zero DMA-BUF export/import active.",
            intel_gpus.len(),
            xe_bound,
            if ze_present { "present" } else { "missing" }
        )
    };

    BackendProbe {
        kind: BackendKind::LevelZero,
        runtime_detected: ze_present && !intel_gpus.is_empty(),
        implemented: true,
        matching_gpus: intel_gpus.len(),
        capabilities: BackendCapabilities {
            export_dmabuf: true,
            import_dmabuf_p2p: true,
            sync_file_interop: false,
            posted_peer_write: true,
        },
        notes,
    }
}

/// Native Intel Level Zero backend discovering Intel GPUs via `libze_loader.so.1`.
pub struct LevelZeroBackend {
    lib: Arc<ZeLibrary>,
}

impl LevelZeroBackend {
    /// Dynamically loads `libze_loader.so.1` and initializes Level Zero (`zeInit(0)`).
    pub fn new() -> Result<Self> {
        let lib = ZeLibrary::load().ok_or_else(|| {
            Up2pError::Unsupported("libze_loader.so.1 could not be loaded".to_string())
        })?;
        let rc = unsafe { (lib.ze_init)(0) };
        if rc != ZE_RESULT_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "zeInit(0) failed (ze_result_t=0x{rc:x})"
            )));
        }
        Ok(Self { lib: Arc::new(lib) })
    }
}

impl GpuBackend for LevelZeroBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::LevelZero
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            export_dmabuf: true,
            import_dmabuf_p2p: true,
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

        let mut drv_count: u32 = 0;
        let rc = unsafe { (self.lib.ze_driver_get)(&mut drv_count, ptr::null_mut()) };
        if rc != ZE_RESULT_SUCCESS || drv_count == 0 {
            return Ok(Vec::new());
        }
        let mut drivers = vec![ptr::null_mut(); drv_count as usize];
        let rc = unsafe { (self.lib.ze_driver_get)(&mut drv_count, drivers.as_mut_ptr()) };
        if rc != ZE_RESULT_SUCCESS {
            return Err(Up2pError::Backend(format!("zeDriverGet failed (0x{rc:x})")));
        }

        let mut out: Vec<Arc<dyn GpuDevice>> = Vec::new();
        for driver in drivers.into_iter().take(drv_count as usize) {
            let mut dev_count: u32 = 0;
            let rc = unsafe { (self.lib.ze_device_get)(driver, &mut dev_count, ptr::null_mut()) };
            if rc != ZE_RESULT_SUCCESS || dev_count == 0 {
                continue;
            }
            let mut devs = vec![ptr::null_mut(); dev_count as usize];
            let rc = unsafe { (self.lib.ze_device_get)(driver, &mut dev_count, devs.as_mut_ptr()) };
            if rc != ZE_RESULT_SUCCESS {
                continue;
            }

            let ctx_desc = ze_context_desc_t {
                stype: ZE_STRUCTURE_TYPE_CONTEXT_DESC,
                pNext: ptr::null(),
                flags: 0,
            };
            let mut context: ze_context_handle_t = ptr::null_mut();
            let rc = unsafe { (self.lib.ze_context_create)(driver, &ctx_desc, &mut context) };
            if rc != ZE_RESULT_SUCCESS || context.is_null() {
                continue;
            }
            let shared_ctx = Arc::new(ZeContext {
                lib: Arc::clone(&self.lib),
                handle: context,
            });

            for (idx, h_dev) in devs.into_iter().take(dev_count as usize).enumerate() {
                let bdf = query_pci_bdf(&self.lib, h_dev).unwrap_or_else(|| format!("ze:{idx}"));
                let info = topo
                    .gpus
                    .iter()
                    .find(|g| g.bdf.eq_ignore_ascii_case(&bdf))
                    .cloned()
                    .unwrap_or_else(|| GpuInfo {
                        index: out.len(),
                        bdf,
                        vendor: GpuVendor::Intel,
                        device_id: 0,
                        pci_class: 0x030000,
                        driver: Some("xe".to_string()),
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

                let q_desc = ze_command_queue_desc_t {
                    stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
                    pNext: ptr::null(),
                    ordinal: 0,
                    index: 0,
                    flags: 0,
                    mode: ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS,
                    priority: 0,
                };
                let mut cmd_list: ze_command_list_handle_t = ptr::null_mut();
                let rc = unsafe {
                    (self.lib.ze_command_list_create_immediate)(
                        shared_ctx.handle,
                        h_dev,
                        &q_desc,
                        &mut cmd_list,
                    )
                };
                if rc != ZE_RESULT_SUCCESS || cmd_list.is_null() {
                    continue;
                }

                out.push(Arc::new(LevelZeroDevice {
                    lib: Arc::clone(&self.lib),
                    ctx: Arc::clone(&shared_ctx),
                    info,
                    device: h_dev,
                    cmd_list,
                    state: Mutex::new(ZeState {
                        next_buf_id: 0,
                        next_map_id: 0,
                        buffers: HashMap::new(),
                        peer_maps: HashMap::new(),
                    }),
                    cmd_lock: Mutex::new(()),
                }));
            }
        }

        Ok(out)
    }
}

struct ZeContext {
    lib: Arc<ZeLibrary>,
    handle: ze_context_handle_t,
}

unsafe impl Send for ZeContext {}
unsafe impl Sync for ZeContext {}

impl Drop for ZeContext {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = (self.lib.ze_context_destroy)(self.handle);
            }
        }
    }
}

struct ZeAlloc {
    ptr: *mut c_void,
    user_size: u64,
    _keep_fd: Option<OwnedFd>,
}

unsafe impl Send for ZeAlloc {}
unsafe impl Sync for ZeAlloc {}

struct ZeState {
    next_buf_id: u64,
    next_map_id: u64,
    buffers: HashMap<BufferId, ZeAlloc>,
    peer_maps: HashMap<PeerMappingId, ZeAlloc>,
}

/// Live Intel Level Zero GPU device with native Linux `dma-buf` export/import.
pub struct LevelZeroDevice {
    lib: Arc<ZeLibrary>,
    ctx: Arc<ZeContext>,
    info: GpuInfo,
    device: ze_device_handle_t,
    cmd_list: ze_command_list_handle_t,
    state: Mutex<ZeState>,
    cmd_lock: Mutex<()>,
}

unsafe impl Send for LevelZeroDevice {}
unsafe impl Sync for LevelZeroDevice {}

impl Drop for LevelZeroDevice {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.state.lock() {
            for (_, a) in guard.buffers.drain() {
                unsafe {
                    let _ = (self.lib.ze_mem_free)(self.ctx.handle, a.ptr);
                }
            }
            for (_, a) in guard.peer_maps.drain() {
                unsafe {
                    let _ = (self.lib.ze_mem_free)(self.ctx.handle, a.ptr);
                }
            }
        }
        if !self.cmd_list.is_null() {
            unsafe {
                let _ = (self.lib.ze_command_list_destroy)(self.cmd_list);
            }
        }
    }
}

impl GpuDevice for LevelZeroDevice {
    fn info(&self) -> &GpuInfo {
        &self.info
    }

    fn backend_kind(&self) -> BackendKind {
        BackendKind::LevelZero
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            export_dmabuf: true,
            import_dmabuf_p2p: true,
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
        let alloc_size = size_bytes.div_ceil(DMABUF_ALIGN_BYTES) * DMABUF_ALIGN_BYTES;
        let alloc_usize = usize::try_from(alloc_size).map_err(|_| {
            Up2pError::InvalidArgument("allocation size overflows usize".to_string())
        })?;

        let export_desc = ze_external_memory_export_desc_t {
            stype: ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC,
            pNext: ptr::null(),
            flags: ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF,
        };
        let alloc_desc = ze_device_mem_alloc_desc_t {
            stype: ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
            pNext: (&export_desc as *const ze_external_memory_export_desc_t).cast(),
            flags: 0,
            ordinal: 0,
        };
        let mut ptr_out: *mut c_void = ptr::null_mut();
        let rc = unsafe {
            (self.lib.ze_mem_alloc_device)(
                self.ctx.handle,
                &alloc_desc,
                alloc_usize,
                DMABUF_ALIGN_BYTES as usize,
                self.device,
                &mut ptr_out,
            )
        };
        if rc != ZE_RESULT_SUCCESS || ptr_out.is_null() {
            return Err(Up2pError::Backend(format!(
                "zeMemAllocDevice(DMA_BUF export) failed (0x{rc:x})"
            )));
        }

        let mut guard = self.state.lock().unwrap();
        guard.next_buf_id += 1;
        let id = BufferId(guard.next_buf_id);
        guard.buffers.insert(
            id,
            ZeAlloc {
                ptr: ptr_out,
                user_size: size_bytes,
                _keep_fd: None,
            },
        );
        Ok(id)
    }

    fn free_vram(&self, buf: BufferId) -> Result<()> {
        let alloc = self
            .state
            .lock()
            .unwrap()
            .buffers
            .remove(&buf)
            .ok_or_else(|| Up2pError::InvalidArgument(format!("unknown buffer {buf:?}")))?;
        let rc = unsafe { (self.lib.ze_mem_free)(self.ctx.handle, alloc.ptr) };
        if rc != ZE_RESULT_SUCCESS {
            return Err(Up2pError::Backend(format!("zeMemFree failed (0x{rc:x})")));
        }
        Ok(())
    }

    fn write_host(&self, dst: BufferId, dst_offset: u64, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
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
        let _cguard = self.cmd_lock.lock().unwrap();
        let rc = unsafe {
            (self.lib.ze_command_list_append_memory_copy)(
                self.cmd_list,
                dst_ptr,
                src.as_ptr().cast(),
                src.len(),
                ptr::null_mut(),
                0,
                ptr::null_mut(),
            )
        };
        if rc != ZE_RESULT_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "zeCommandListAppendMemoryCopy(HtoD) failed (0x{rc:x})"
            )));
        }
        Ok(())
    }

    fn read_host(&self, src: BufferId, src_offset: u64, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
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
        let _cguard = self.cmd_lock.lock().unwrap();
        let rc = unsafe {
            (self.lib.ze_command_list_append_memory_copy)(
                self.cmd_list,
                dst.as_mut_ptr().cast(),
                src_ptr,
                dst.len(),
                ptr::null_mut(),
                0,
                ptr::null_mut(),
            )
        };
        if rc != ZE_RESULT_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "zeCommandListAppendMemoryCopy(DtoH) failed (0x{rc:x})"
            )));
        }
        Ok(())
    }

    fn export_buffer(&self, buf: BufferId) -> Result<ExportedMemory> {
        let (ptr, user_size) = {
            let guard = self.state.lock().unwrap();
            let a = guard
                .buffers
                .get(&buf)
                .ok_or_else(|| Up2pError::InvalidArgument(format!("unknown buffer {buf:?}")))?;
            (a.ptr, a.user_size)
        };

        let mut export_fd = ze_external_memory_export_fd_t {
            stype: ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD,
            pNext: ptr::null_mut(),
            flags: ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF,
            fd: -1,
        };
        let mut props = ze_memory_allocation_properties_t {
            stype: ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES,
            pNext: (&mut export_fd as *mut ze_external_memory_export_fd_t).cast(),
            mem_type: 0,
            id: 0,
            pageSize: 0,
        };
        let rc = unsafe {
            (self.lib.ze_mem_get_alloc_properties)(
                self.ctx.handle,
                ptr,
                &mut props,
                ptr::null_mut(),
            )
        };
        if rc != ZE_RESULT_SUCCESS || export_fd.fd < 0 {
            return Err(Up2pError::Backend(format!(
                "zeMemGetAllocProperties(DMA_BUF export) failed (0x{rc:x})"
            )));
        }

        // Per Level Zero spec, `export_fd.fd` is owned by the driver and must NOT be closed
        // directly; duplicate it via `BorrowedFd::try_clone_to_owned()` (F_DUPFD_CLOEXEC).
        let borrowed = unsafe { BorrowedFd::borrow_raw(export_fd.fd) };
        let dup = borrowed.try_clone_to_owned()?;
        Ok(ExportedMemory::DmaBuf(DmaBufFd::from_owned_fd(
            dup, user_size,
        )))
    }

    fn import_peer_buffer(&self, exported: &ExportedMemory) -> Result<PeerMappingId> {
        let ExportedMemory::DmaBuf(dmabuf) = exported else {
            return Err(Up2pError::Unsupported(
                "LevelZeroDevice only imports ExportedMemory::DmaBuf".to_string(),
            ));
        };
        let size_bytes = dmabuf.size_bytes();
        let dup = dmabuf.try_clone()?;

        let import_fd = ze_external_memory_import_fd_t {
            stype: ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD,
            pNext: ptr::null(),
            flags: ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF,
            fd: dup.as_raw_fd(),
        };
        let alloc_desc = ze_device_mem_alloc_desc_t {
            stype: ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
            pNext: (&import_fd as *const ze_external_memory_import_fd_t).cast(),
            flags: 0,
            ordinal: 0,
        };
        let mut ptr_out: *mut c_void = ptr::null_mut();
        let rc = unsafe {
            (self.lib.ze_mem_alloc_device)(
                self.ctx.handle,
                &alloc_desc,
                size_bytes as usize,
                DMABUF_ALIGN_BYTES as usize,
                self.device,
                &mut ptr_out,
            )
        };
        if rc != ZE_RESULT_SUCCESS || ptr_out.is_null() {
            return Err(Up2pError::P2pUnavailable {
                src: self.info.bdf.clone(),
                dst: "peer-dmabuf".to_string(),
                reason: format!("zeMemAllocDevice(DMA_BUF import) failed (0x{rc:x})"),
            });
        }

        let mut guard = self.state.lock().unwrap();
        guard.next_map_id += 1;
        let id = PeerMappingId(guard.next_map_id);
        guard.peer_maps.insert(
            id,
            ZeAlloc {
                ptr: ptr_out,
                user_size: size_bytes,
                _keep_fd: Some(dup.into_owned_fd()),
            },
        );
        Ok(id)
    }

    fn unmap_peer_buffer(&self, mapping: PeerMappingId) -> Result<()> {
        let alloc = self
            .state
            .lock()
            .unwrap()
            .peer_maps
            .remove(&mapping)
            .ok_or_else(|| {
                Up2pError::InvalidArgument(format!("unknown peer mapping {mapping:?}"))
            })?;
        let rc = unsafe { (self.lib.ze_mem_free)(self.ctx.handle, alloc.ptr) };
        if rc != ZE_RESULT_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "zeMemFree(peer) failed (0x{rc:x})"
            )));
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
            if dst_offset.saturating_add(len) > d.user_size {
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

        let _cguard = self.cmd_lock.lock().unwrap();
        let rc = unsafe {
            (self.lib.ze_command_list_append_memory_copy)(
                self.cmd_list,
                dst_ptr,
                src_ptr,
                len as usize,
                ptr::null_mut(),
                0,
                ptr::null_mut(),
            )
        };
        if rc != ZE_RESULT_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "zeCommandListAppendMemoryCopy(DtoD) failed (0x{rc:x})"
            )));
        }
        Ok(SyncToken::Immediate)
    }

    fn synchronize(&self) -> Result<()> {
        if let Some(sync_fn) = self.lib.ze_command_list_host_synchronize {
            let _cguard = self.cmd_lock.lock().unwrap();
            let rc = unsafe { sync_fn(self.cmd_list, u64::MAX) };
            if rc != ZE_RESULT_SUCCESS {
                return Err(Up2pError::Backend(format!(
                    "zeCommandListHostSynchronize failed (0x{rc:x})"
                )));
            }
        }
        Ok(())
    }
}

fn query_pci_bdf(lib: &ZeLibrary, device: ze_device_handle_t) -> Option<String> {
    let f = lib.ze_device_pci_get_properties_ext?;
    let mut props = ze_pci_ext_properties_t {
        stype: ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES,
        pNext: ptr::null_mut(),
        address: ze_pci_address_ext_t::default(),
        maxSpeed: ze_pci_speed_ext_t::default(),
    };
    let rc = unsafe { f(device, &mut props) };
    if rc == ZE_RESULT_SUCCESS {
        Some(format!(
            "{:04x}:{:02x}:{:02x}.{:x}",
            props.address.domain, props.address.bus, props.address.device, props.address.function
        ))
    } else {
        None
    }
}
