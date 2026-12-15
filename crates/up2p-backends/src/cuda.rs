//! Native NVIDIA CUDA / `nvdriver` backend.
//!
//! Dynamically loads `libcuda.so.1` at runtime (zero build-time or third-party dependencies).
//! Exports CUDA VRAM buffers as Linux `dma-buf` file descriptors via:
//! 1. `nvdriver`'s `NV_RS_UVM_EXPORT_DMABUF` (`0x4e520001`) ioctl (works on all GPUs
//!    including GeForce SKUs where `libcuda` reports `DMA_BUF_SUPPORTED=0`), with
//! 2. automatic fallback to `cuMemGetHandleForAddressRange(CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD)`
//!    on stock NVIDIA drivers.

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

use crate::cuda_ffi::*;
use crate::BackendProbe;

const CUDA_LIB_PATHS: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
    "/usr/lib64/libcuda.so.1",
    "/usr/lib/libcuda.so.1",
    "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
];

/// GPUDirect / DMA-BUF alignment granularity (64 KiB).
const DMABUF_ALIGN_BYTES: u64 = 64 * 1024;

pub fn probe(topo: &SystemTopology) -> BackendProbe {
    let libcuda_present =
        CUDA_LIB_PATHS.iter().any(|p| Path::new(p).exists()) || CudaLibrary::load().is_some();
    let nv_gpus: Vec<_> = topo
        .gpus
        .iter()
        .filter(|g| g.vendor == GpuVendor::Nvidia)
        .collect();
    let nvdriver_count = nv_gpus
        .iter()
        .filter(|g| g.driver.as_deref() == Some("nvidia_rs"))
        .count();

    let notes = if nv_gpus.is_empty() {
        "No NVIDIA GPUs detected.".to_string()
    } else {
        format!(
            "{} NVIDIA GPU(s) ({} on nvdriver/nvidia_rs); libcuda={}; NV_RS_UVM_EXPORT_DMABUF + CUDA Driver API active.",
            nv_gpus.len(),
            nvdriver_count,
            if libcuda_present { "present" } else { "missing" }
        )
    };

    BackendProbe {
        kind: BackendKind::Cuda,
        runtime_detected: libcuda_present && !nv_gpus.is_empty(),
        implemented: true,
        matching_gpus: nv_gpus.len(),
        capabilities: BackendCapabilities {
            export_dmabuf: true,
            import_dmabuf_p2p: true,
            sync_file_interop: false,
            posted_peer_write: true,
        },
        notes,
    }
}

/// Native CUDA / `nvdriver` backend discovering NVIDIA GPUs via `libcuda.so.1`.
pub struct CudaBackend {
    lib: Arc<CudaLibrary>,
}

impl CudaBackend {
    /// Dynamically loads `libcuda.so.1` and initializes the CUDA driver (`cuInit(0)`).
    pub fn new() -> Result<Self> {
        let lib = CudaLibrary::load().ok_or_else(|| {
            Up2pError::Unsupported("libcuda.so.1 could not be loaded".to_string())
        })?;
        // SAFETY: `cuInit(0)` initializes the CUDA driver API.
        let rc = unsafe { (lib.cu_init)(0) };
        if rc != CUDA_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "cuInit(0) failed (CUresult={rc})"
            )));
        }
        Ok(Self { lib: Arc::new(lib) })
    }
}

impl GpuBackend for CudaBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cuda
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

        let mut count: i32 = 0;
        let rc = unsafe { (self.lib.cu_device_get_count)(&mut count) };
        if rc != CUDA_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "cuDeviceGetCount failed (CUresult={rc})"
            )));
        }

        let mut out: Vec<Arc<dyn GpuDevice>> = Vec::new();
        for ordinal in 0..count {
            let mut cu_dev: CUdevice = 0;
            let rc = unsafe { (self.lib.cu_device_get)(&mut cu_dev, ordinal) };
            if rc != CUDA_SUCCESS {
                return Err(Up2pError::Backend(format!(
                    "cuDeviceGet({ordinal}) failed (CUresult={rc})"
                )));
            }

            let mut bus_buf = [0u8; 32];
            let rc = unsafe {
                (self.lib.cu_device_get_pci_bus_id)(
                    bus_buf.as_mut_ptr().cast(),
                    bus_buf.len() as i32,
                    cu_dev,
                )
            };
            let bdf = if rc == CUDA_SUCCESS {
                let end = bus_buf
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(bus_buf.len());
                String::from_utf8_lossy(&bus_buf[..end]).to_ascii_lowercase()
            } else {
                format!("cuda:{ordinal}")
            };

            let mut dmabuf_attr: i32 = 0;
            let _ = unsafe {
                (self.lib.cu_device_get_attribute)(
                    &mut dmabuf_attr,
                    CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED,
                    cu_dev,
                )
            };

            let mut ctx: CUcontext = ptr::null_mut();
            let rc = unsafe { (self.lib.cu_device_primary_ctx_retain)(&mut ctx, cu_dev) };
            if rc != CUDA_SUCCESS || ctx.is_null() {
                return Err(Up2pError::Backend(format!(
                    "cuDevicePrimaryCtxRetain({bdf}) failed (CUresult={rc})"
                )));
            }

            let info = topo
                .gpus
                .iter()
                .find(|g| g.bdf.eq_ignore_ascii_case(&bdf))
                .cloned()
                .unwrap_or_else(|| GpuInfo {
                    index: out.len(),
                    bdf,
                    vendor: GpuVendor::Nvidia,
                    device_id: 0,
                    pci_class: 0x030000,
                    driver: Some("nvidia".to_string()),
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

            out.push(Arc::new(CudaDevice {
                lib: Arc::clone(&self.lib),
                info,
                cu_dev,
                ctx,
                stock_dmabuf_supported: dmabuf_attr != 0,
                state: Mutex::new(CudaState {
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

struct CudaBufferAlloc {
    dptr: CUdeviceptr,
    user_size: u64,
    alloc_size: u64,
}

struct CudaPeerMapping {
    ext_mem: CUexternalMemory,
    dptr: CUdeviceptr,
    size_bytes: u64,
}

struct CudaState {
    next_buf_id: u64,
    next_map_id: u64,
    buffers: HashMap<BufferId, CudaBufferAlloc>,
    peer_maps: HashMap<PeerMappingId, CudaPeerMapping>,
}

/// Live NVIDIA CUDA / `nvdriver` GPU device.
pub struct CudaDevice {
    lib: Arc<CudaLibrary>,
    info: GpuInfo,
    cu_dev: CUdevice,
    ctx: CUcontext,
    stock_dmabuf_supported: bool,
    state: Mutex<CudaState>,
}

// SAFETY: CUDA primary contexts are bound with `cuCtxSetCurrent` before each call, and
// resource tables are guarded by `self.state`.
unsafe impl Send for CudaDevice {}
unsafe impl Sync for CudaDevice {}

impl CudaDevice {
    fn bind_ctx(&self) -> Result<()> {
        let rc = unsafe { (self.lib.cu_ctx_set_current)(self.ctx) };
        if rc != CUDA_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "cuCtxSetCurrent({}) failed (CUresult={rc})",
                self.info.bdf
            )));
        }
        Ok(())
    }

    /// Returns whether `libcuda` reports `CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED=1`.
    pub fn stock_dmabuf_supported(&self) -> bool {
        self.stock_dmabuf_supported
    }
}

impl Drop for CudaDevice {
    fn drop(&mut self) {
        if self.bind_ctx().is_ok() {
            if let Ok(mut guard) = self.state.lock() {
                for (_, alloc) in guard.buffers.drain() {
                    unsafe {
                        let _ = (self.lib.cu_mem_free)(alloc.dptr);
                    }
                }
                if let Some(destroy_fn) = self.lib.cu_destroy_external_memory {
                    for (_, map) in guard.peer_maps.drain() {
                        unsafe {
                            let _ = destroy_fn(map.ext_mem);
                        }
                    }
                }
            }
            unsafe {
                let _ = (self.lib.cu_ctx_synchronize)();
            }
        }
        unsafe {
            let _ = (self.lib.cu_device_primary_ctx_release)(self.cu_dev);
        }
    }
}

impl GpuDevice for CudaDevice {
    fn info(&self) -> &GpuInfo {
        &self.info
    }

    fn backend_kind(&self) -> BackendKind {
        BackendKind::Cuda
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            export_dmabuf: self.stock_dmabuf_supported
                || self.info.driver.as_deref() == Some("nvidia_rs"),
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
        self.bind_ctx()?;

        let alloc_size = align_up(size_bytes, DMABUF_ALIGN_BYTES);
        let alloc_usize = usize::try_from(alloc_size).map_err(|_| {
            Up2pError::InvalidArgument("allocation size overflows usize".to_string())
        })?;

        let mut dptr: CUdeviceptr = 0;
        let rc = unsafe { (self.lib.cu_mem_alloc)(&mut dptr, alloc_usize) };
        if rc != CUDA_SUCCESS || dptr == 0 {
            return Err(Up2pError::Backend(format!(
                "cuMemAlloc_v2({alloc_size}) failed (CUresult={rc})"
            )));
        }

        // Enable synchronous memops for P2P / DMA-BUF coherence (best-effort).
        let sync_flag: u32 = 1;
        let _ = unsafe {
            (self.lib.cu_pointer_set_attribute)(
                (&sync_flag as *const u32).cast::<c_void>(),
                CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,
                dptr,
            )
        };

        let mut guard = self.state.lock().unwrap();
        guard.next_buf_id += 1;
        let id = BufferId(guard.next_buf_id);
        guard.buffers.insert(
            id,
            CudaBufferAlloc {
                dptr,
                user_size: size_bytes,
                alloc_size,
            },
        );
        Ok(id)
    }

    fn free_vram(&self, buf: BufferId) -> Result<()> {
        self.bind_ctx()?;
        let alloc = self
            .state
            .lock()
            .unwrap()
            .buffers
            .remove(&buf)
            .ok_or_else(|| Up2pError::InvalidArgument(format!("unknown buffer {buf:?}")))?;
        let rc = unsafe { (self.lib.cu_mem_free)(alloc.dptr) };
        if rc != CUDA_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "cuMemFree_v2 failed (CUresult={rc})"
            )));
        }
        Ok(())
    }

    fn write_host(&self, dst: BufferId, dst_offset: u64, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.bind_ctx()?;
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
            a.dptr + dst_offset
        };
        let rc = unsafe { (self.lib.cu_memcpy_htod)(dst_ptr, src.as_ptr().cast(), src.len()) };
        if rc != CUDA_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "cuMemcpyHtoD_v2 failed (CUresult={rc})"
            )));
        }
        Ok(())
    }

    fn read_host(&self, src: BufferId, src_offset: u64, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        self.bind_ctx()?;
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
            a.dptr + src_offset
        };
        let rc = unsafe { (self.lib.cu_memcpy_dtoh)(dst.as_mut_ptr().cast(), src_ptr, dst.len()) };
        if rc != CUDA_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "cuMemcpyDtoH_v2 failed (CUresult={rc})"
            )));
        }
        Ok(())
    }

    fn export_buffer(&self, buf: BufferId) -> Result<ExportedMemory> {
        self.bind_ctx()?;
        let (dptr, user_size, alloc_size) = {
            let guard = self.state.lock().unwrap();
            let a = guard
                .buffers
                .get(&buf)
                .ok_or_else(|| Up2pError::InvalidArgument(format!("unknown buffer {buf:?}")))?;
            (a.dptr, a.user_size, a.alloc_size)
        };

        // Path 1: `nvdriver` (`nvidia_rs.ko`) UVM dma-buf export ioctl (works on all GPUs).
        match try_nvdriver_uvm_export_dmabuf(dptr, alloc_size, true) {
            Ok(Some(owned)) => {
                return Ok(ExportedMemory::DmaBuf(DmaBufFd::from_owned_fd(
                    owned, user_size,
                )));
            }
            Ok(None) => {}
            Err(reason) => {
                // Fall through to stock CUDA API if available; preserve reason if that also fails.
                if let Some(get_handle) = self.lib.cu_mem_get_handle_for_address_range {
                    let mut raw_fd: i32 = -1;
                    let rc = unsafe {
                        get_handle(
                            (&mut raw_fd as *mut i32).cast(),
                            dptr,
                            alloc_size as usize,
                            CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                            0,
                        )
                    };
                    if rc == CUDA_SUCCESS && raw_fd >= 0 {
                        let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
                        return Ok(ExportedMemory::DmaBuf(DmaBufFd::from_owned_fd(
                            owned, user_size,
                        )));
                    }
                }
                return Err(Up2pError::Backend(reason));
            }
        }

        // Path 2: Stock CUDA 11.7+ `cuMemGetHandleForAddressRange(DMA_BUF_FD)`.
        let get_handle = self
            .lib
            .cu_mem_get_handle_for_address_range
            .ok_or_else(|| {
                Up2pError::Unsupported(
                    "cuMemGetHandleForAddressRange not exported by libcuda.so.1".to_string(),
                )
            })?;

        let mut raw_fd: i32 = -1;
        let rc = unsafe {
            get_handle(
                (&mut raw_fd as *mut i32).cast(),
                dptr,
                alloc_size as usize,
                CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                0,
            )
        };
        if rc != CUDA_SUCCESS || raw_fd < 0 {
            return Err(Up2pError::P2pUnavailable {
                src: self.info.bdf.clone(),
                dst: "dmabuf-export".to_string(),
                reason: format!(
                    "cuMemGetHandleForAddressRange(DMA_BUF_FD) returned CUresult={rc} (DMA_BUF_SUPPORTED={}; use nvdriver or Vulkan backend on consumer SKUs)",
                    u8::from(self.stock_dmabuf_supported)
                ),
            });
        }
        // SAFETY: CUDA returned ownership of a fresh `dma-buf` file descriptor.
        let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        Ok(ExportedMemory::DmaBuf(DmaBufFd::from_owned_fd(
            owned, user_size,
        )))
    }

    fn import_peer_buffer(&self, exported: &ExportedMemory) -> Result<PeerMappingId> {
        let ExportedMemory::DmaBuf(dmabuf) = exported else {
            return Err(Up2pError::Unsupported(
                "CudaDevice only imports ExportedMemory::DmaBuf".to_string(),
            ));
        };
        self.bind_ctx()?;

        let (Some(import_fn), Some(map_fn), Some(destroy_fn)) = (
            self.lib.cu_import_external_memory,
            self.lib.cu_external_memory_get_mapped_buffer,
            self.lib.cu_destroy_external_memory,
        ) else {
            return Err(Up2pError::Unsupported(
                "CUDA external memory APIs unavailable in libcuda.so.1".to_string(),
            ));
        };

        let size_bytes = dmabuf.size_bytes();
        let dup = dmabuf.try_clone()?;

        let handle_desc = CudaExternalMemoryHandleDesc {
            handle_type: CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD,
            _pad0: 0,
            fd: dup.as_raw_fd(),
            _handle_pad: [0u8; 12],
            size: size_bytes,
            flags: 0,
            reserved: [0u32; 16],
            _tail_pad: 0,
        };
        let mut ext_mem: CUexternalMemory = ptr::null_mut();
        let rc = unsafe { import_fn(&mut ext_mem, &handle_desc) };
        if rc != CUDA_SUCCESS || ext_mem.is_null() {
            return Err(Up2pError::P2pUnavailable {
                src: self.info.bdf.clone(),
                dst: "peer-dmabuf".to_string(),
                reason: format!(
                    "cuImportExternalMemory(OPAQUE_FD) failed (CUresult={rc}); stock libcuda rejects raw dma-buf fds — use Vulkan backend for cross-vendor dma-buf import"
                ),
            });
        }
        // CUDA takes ownership of `dup` only on CUDA_SUCCESS.
        let _ = dup.into_owned_fd().into_raw_fd();

        let buf_desc = CudaExternalMemoryBufferDesc {
            offset: 0,
            size: size_bytes,
            flags: 0,
            reserved: [0u32; 16],
            _tail_pad: 0,
        };
        let mut dptr: CUdeviceptr = 0;
        let rc = unsafe { map_fn(&mut dptr, ext_mem, &buf_desc) };
        if rc != CUDA_SUCCESS || dptr == 0 {
            unsafe {
                let _ = destroy_fn(ext_mem);
            }
            return Err(Up2pError::Backend(format!(
                "cuExternalMemoryGetMappedBuffer failed (CUresult={rc})"
            )));
        }

        let mut guard = self.state.lock().unwrap();
        guard.next_map_id += 1;
        let id = PeerMappingId(guard.next_map_id);
        guard.peer_maps.insert(
            id,
            CudaPeerMapping {
                ext_mem,
                dptr,
                size_bytes,
            },
        );
        Ok(id)
    }

    fn unmap_peer_buffer(&self, mapping: PeerMappingId) -> Result<()> {
        self.bind_ctx()?;
        let map = self
            .state
            .lock()
            .unwrap()
            .peer_maps
            .remove(&mapping)
            .ok_or_else(|| {
                Up2pError::InvalidArgument(format!("unknown peer mapping {mapping:?}"))
            })?;
        if let Some(destroy_fn) = self.lib.cu_destroy_external_memory {
            let rc = unsafe { destroy_fn(map.ext_mem) };
            if rc != CUDA_SUCCESS {
                return Err(Up2pError::Backend(format!(
                    "cuDestroyExternalMemory failed (CUresult={rc})"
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
        self.bind_ctx()?;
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
            (s.dptr + src_offset, d.dptr + dst_offset)
        };

        let n = usize::try_from(len)
            .map_err(|_| Up2pError::InvalidArgument("len overflows usize".to_string()))?;
        let rc = unsafe { (self.lib.cu_memcpy_dtod)(dst_ptr, src_ptr, n) };
        if rc != CUDA_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "cuMemcpyDtoD_v2 failed (CUresult={rc})"
            )));
        }
        Ok(SyncToken::Immediate)
    }

    fn synchronize(&self) -> Result<()> {
        self.bind_ctx()?;
        let rc = unsafe { (self.lib.cu_ctx_synchronize)() };
        if rc != CUDA_SUCCESS {
            return Err(Up2pError::Backend(format!(
                "cuCtxSynchronize failed (CUresult={rc})"
            )));
        }
        Ok(())
    }
}

fn align_up(val: u64, align: u64) -> u64 {
    val.div_ceil(align) * align
}
