//! In-memory multi-vendor mock backend for offline testing, CI, and collective verification.
//!
//! Simulates a heterogeneous PCIe fabric (e.g. NVIDIA + AMD + Intel GPUs) with
//! isolated per-GPU VRAM buffers, explicit export/import handle tracking, posted
//! peer-to-peer writes, and transfer telemetry counters.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use up2p_core::{
    BackendCapabilities, BackendKind, BufferId, DataType, ExportedMemory, GpuBackend, GpuDevice,
    GpuInfo, GpuVendor, PeerMappingId, RebarCapability, ReduceOp, ReduceParams, Result, SyncToken,
    Up2pError,
};

#[derive(Default)]
struct MockFabricInner {
    buffers: HashMap<(String, BufferId), Vec<u8>>,
    next_buf_id: u64,
    next_map_id: u64,
}

/// Shared simulated PCIe P2P fabric connecting multiple [`MockDevice`] GPUs.
#[derive(Default)]
pub struct MockFabric {
    inner: Mutex<MockFabricInner>,
    p2p_writes: AtomicU64,
    p2p_bytes: AtomicU64,
    gpu_reduces: AtomicU64,
}

impl MockFabric {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn p2p_write_count(&self) -> u64 {
        self.p2p_writes.load(Ordering::Relaxed)
    }

    pub fn p2p_bytes_transferred(&self) -> u64 {
        self.p2p_bytes.load(Ordering::Relaxed)
    }

    pub fn gpu_reduce_count(&self) -> u64 {
        self.gpu_reduces.load(Ordering::Relaxed)
    }

    pub fn reset_counters(&self) {
        self.p2p_writes.store(0, Ordering::Relaxed);
        self.p2p_bytes.store(0, Ordering::Relaxed);
        self.gpu_reduces.store(0, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone)]
struct ImportedTarget {
    owner_bdf: String,
    buffer_id: BufferId,
    size_bytes: u64,
}

/// Simulated GPU device attached to a [`MockFabric`].
pub struct MockDevice {
    info: GpuInfo,
    fabric: Arc<MockFabric>,
    imports: Mutex<HashMap<PeerMappingId, ImportedTarget>>,
}

impl MockDevice {
    pub fn new(info: GpuInfo, fabric: Arc<MockFabric>) -> Self {
        Self {
            info,
            fabric,
            imports: Mutex::new(HashMap::new()),
        }
    }
}

impl GpuDevice for MockDevice {
    fn info(&self) -> &GpuInfo {
        &self.info
    }

    fn backend_kind(&self) -> BackendKind {
        BackendKind::Mock
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            export_dmabuf: true,
            import_dmabuf_p2p: true,
            sync_file_interop: true,
            posted_peer_write: true,
        }
    }

    fn alloc_vram(&self, size_bytes: u64) -> Result<BufferId> {
        if size_bytes == 0 {
            return Err(Up2pError::InvalidArgument(
                "allocation size must be > 0".to_string(),
            ));
        }
        let len = usize::try_from(size_bytes).map_err(|_| {
            Up2pError::InvalidArgument("allocation size overflows usize".to_string())
        })?;
        let mut guard = self.fabric.inner.lock().unwrap();
        guard.next_buf_id += 1;
        let id = BufferId(guard.next_buf_id);
        guard
            .buffers
            .insert((self.info.bdf.clone(), id), vec![0u8; len]);
        Ok(id)
    }

    fn free_vram(&self, buf: BufferId) -> Result<()> {
        let mut guard = self.fabric.inner.lock().unwrap();
        guard
            .buffers
            .remove(&(self.info.bdf.clone(), buf))
            .ok_or_else(|| Up2pError::InvalidArgument(format!("unknown buffer {buf:?}")))?;
        Ok(())
    }

    fn write_host(&self, dst: BufferId, dst_offset: u64, src: &[u8]) -> Result<()> {
        let mut guard = self.fabric.inner.lock().unwrap();
        let data = guard
            .buffers
            .get_mut(&(self.info.bdf.clone(), dst))
            .ok_or_else(|| Up2pError::InvalidArgument(format!("unknown buffer {dst:?}")))?;
        let off = usize::try_from(dst_offset)
            .map_err(|_| Up2pError::InvalidArgument("offset overflow".to_string()))?;
        let end = off
            .checked_add(src.len())
            .ok_or_else(|| Up2pError::InvalidArgument("range overflow".to_string()))?;
        if end > data.len() {
            return Err(Up2pError::InvalidArgument(format!(
                "write_host out of bounds: {end} > {}",
                data.len()
            )));
        }
        data[off..end].copy_from_slice(src);
        Ok(())
    }

    fn read_host(&self, src: BufferId, src_offset: u64, dst: &mut [u8]) -> Result<()> {
        let guard = self.fabric.inner.lock().unwrap();
        let data = guard
            .buffers
            .get(&(self.info.bdf.clone(), src))
            .ok_or_else(|| Up2pError::InvalidArgument(format!("unknown buffer {src:?}")))?;
        let off = usize::try_from(src_offset)
            .map_err(|_| Up2pError::InvalidArgument("offset overflow".to_string()))?;
        let end = off
            .checked_add(dst.len())
            .ok_or_else(|| Up2pError::InvalidArgument("range overflow".to_string()))?;
        if end > data.len() {
            return Err(Up2pError::InvalidArgument(format!(
                "read_host out of bounds: {end} > {}",
                data.len()
            )));
        }
        dst.copy_from_slice(&data[off..end]);
        Ok(())
    }

    fn export_buffer(&self, buf: BufferId) -> Result<ExportedMemory> {
        let guard = self.fabric.inner.lock().unwrap();
        let data = guard
            .buffers
            .get(&(self.info.bdf.clone(), buf))
            .ok_or_else(|| Up2pError::InvalidArgument(format!("unknown buffer {buf:?}")))?;
        Ok(ExportedMemory::MockHandle {
            owner_bdf: self.info.bdf.clone(),
            buffer_id: buf,
            size_bytes: data.len() as u64,
        })
    }

    fn import_peer_buffer(&self, exported: &ExportedMemory) -> Result<PeerMappingId> {
        let ExportedMemory::MockHandle {
            owner_bdf,
            buffer_id,
            size_bytes,
        } = exported
        else {
            return Err(Up2pError::Unsupported(
                "MockDevice only imports ExportedMemory::MockHandle".to_string(),
            ));
        };
        let mut fabric_guard = self.fabric.inner.lock().unwrap();
        if !fabric_guard
            .buffers
            .contains_key(&(owner_bdf.clone(), *buffer_id))
        {
            return Err(Up2pError::InvalidArgument(format!(
                "exported buffer {owner_bdf}/{buffer_id:?} no longer exists"
            )));
        }
        fabric_guard.next_map_id += 1;
        let map_id = PeerMappingId(fabric_guard.next_map_id);
        drop(fabric_guard);

        self.imports.lock().unwrap().insert(
            map_id,
            ImportedTarget {
                owner_bdf: owner_bdf.clone(),
                buffer_id: *buffer_id,
                size_bytes: *size_bytes,
            },
        );
        Ok(map_id)
    }

    fn unmap_peer_buffer(&self, mapping: PeerMappingId) -> Result<()> {
        self.imports
            .lock()
            .unwrap()
            .remove(&mapping)
            .ok_or_else(|| {
                Up2pError::InvalidArgument(format!("unknown peer mapping {mapping:?}"))
            })?;
        Ok(())
    }

    fn copy_to_peer(
        &self,
        src: BufferId,
        src_offset: u64,
        dst_peer: PeerMappingId,
        dst_offset: u64,
        len: u64,
        _wait_on: Option<&SyncToken>,
    ) -> Result<SyncToken> {
        let target = self
            .imports
            .lock()
            .unwrap()
            .get(&dst_peer)
            .cloned()
            .ok_or_else(|| {
                Up2pError::InvalidArgument(format!("unknown peer mapping {dst_peer:?}"))
            })?;

        let src_off = usize::try_from(src_offset)
            .map_err(|_| Up2pError::InvalidArgument("src_offset overflow".to_string()))?;
        let dst_off = usize::try_from(dst_offset)
            .map_err(|_| Up2pError::InvalidArgument("dst_offset overflow".to_string()))?;
        let n = usize::try_from(len)
            .map_err(|_| Up2pError::InvalidArgument("len overflow".to_string()))?;

        if dst_offset.saturating_add(len) > target.size_bytes {
            return Err(Up2pError::InvalidArgument(
                "copy_to_peer exceeds imported peer buffer size".to_string(),
            ));
        }

        let mut guard = self.fabric.inner.lock().unwrap();
        let payload = {
            let src_buf = guard
                .buffers
                .get(&(self.info.bdf.clone(), src))
                .ok_or_else(|| Up2pError::InvalidArgument(format!("unknown src buffer {src:?}")))?;
            let src_end = src_off
                .checked_add(n)
                .ok_or_else(|| Up2pError::InvalidArgument("src range overflow".to_string()))?;
            if src_end > src_buf.len() {
                return Err(Up2pError::InvalidArgument(
                    "copy_to_peer src range out of bounds".to_string(),
                ));
            }
            src_buf[src_off..src_end].to_vec()
        };

        let dst_buf = guard
            .buffers
            .get_mut(&(target.owner_bdf.clone(), target.buffer_id))
            .ok_or_else(|| {
                Up2pError::InvalidArgument("destination peer buffer was freed".to_string())
            })?;
        let dst_end = dst_off
            .checked_add(n)
            .ok_or_else(|| Up2pError::InvalidArgument("dst range overflow".to_string()))?;
        if dst_end > dst_buf.len() {
            return Err(Up2pError::InvalidArgument(
                "copy_to_peer dst range out of bounds".to_string(),
            ));
        }
        dst_buf[dst_off..dst_end].copy_from_slice(&payload);

        self.fabric.p2p_writes.fetch_add(1, Ordering::Relaxed);
        self.fabric.p2p_bytes.fetch_add(len, Ordering::Relaxed);
        Ok(SyncToken::Immediate)
    }

    fn reduce_in_place(
        &self,
        params: ReduceParams,
        _wait_on: Option<&SyncToken>,
    ) -> Result<Option<SyncToken>> {
        let byte_len = params.num_elements * params.dtype.elem_size();
        if byte_len == 0 {
            return Ok(Some(SyncToken::Immediate));
        }
        let dst_off = usize::try_from(params.dst_offset)
            .map_err(|_| Up2pError::InvalidArgument("dst_offset overflow".to_string()))?;
        let src_off = usize::try_from(params.src_offset)
            .map_err(|_| Up2pError::InvalidArgument("src_offset overflow".to_string()))?;

        let mut guard = self.fabric.inner.lock().unwrap();
        let src_copy = {
            let src_buf = guard
                .buffers
                .get(&(self.info.bdf.clone(), params.src))
                .ok_or_else(|| {
                    Up2pError::InvalidArgument(format!("unknown src buffer {:?}", params.src))
                })?;
            let src_end = src_off
                .checked_add(byte_len)
                .ok_or_else(|| Up2pError::InvalidArgument("src range overflow".to_string()))?;
            if src_end > src_buf.len() {
                return Err(Up2pError::InvalidArgument(
                    "reduce src range out of bounds".to_string(),
                ));
            }
            src_buf[src_off..src_end].to_vec()
        };

        let dst_buf = guard
            .buffers
            .get_mut(&(self.info.bdf.clone(), params.dst))
            .ok_or_else(|| {
                Up2pError::InvalidArgument(format!("unknown dst buffer {:?}", params.dst))
            })?;
        let dst_end = dst_off
            .checked_add(byte_len)
            .ok_or_else(|| Up2pError::InvalidArgument("dst range overflow".to_string()))?;
        if dst_end > dst_buf.len() {
            return Err(Up2pError::InvalidArgument(
                "reduce dst range out of bounds".to_string(),
            ));
        }

        let dst_slice = &mut dst_buf[dst_off..dst_end];
        match params.dtype {
            DataType::F32 => {
                let (d_chunks, _) = dst_slice.as_chunks_mut::<4>();
                let (s_chunks, _) = src_copy.as_chunks::<4>();
                for (d, s) in d_chunks.iter_mut().zip(s_chunks.iter()) {
                    let a = f32::from_le_bytes(*d);
                    let b = f32::from_le_bytes(*s);
                    let out = match params.op {
                        ReduceOp::Sum => a + b,
                        ReduceOp::Min => a.min(b),
                        ReduceOp::Max => a.max(b),
                    };
                    *d = out.to_le_bytes();
                }
            }
            DataType::F64 => {
                let (d_chunks, _) = dst_slice.as_chunks_mut::<8>();
                let (s_chunks, _) = src_copy.as_chunks::<8>();
                for (d, s) in d_chunks.iter_mut().zip(s_chunks.iter()) {
                    let a = f64::from_le_bytes(*d);
                    let b = f64::from_le_bytes(*s);
                    let out = match params.op {
                        ReduceOp::Sum => a + b,
                        ReduceOp::Min => a.min(b),
                        ReduceOp::Max => a.max(b),
                    };
                    *d = out.to_le_bytes();
                }
            }
            DataType::I32 => {
                let (d_chunks, _) = dst_slice.as_chunks_mut::<4>();
                let (s_chunks, _) = src_copy.as_chunks::<4>();
                for (d, s) in d_chunks.iter_mut().zip(s_chunks.iter()) {
                    let a = i32::from_le_bytes(*d);
                    let b = i32::from_le_bytes(*s);
                    let out = match params.op {
                        ReduceOp::Sum => a.wrapping_add(b),
                        ReduceOp::Min => a.min(b),
                        ReduceOp::Max => a.max(b),
                    };
                    *d = out.to_le_bytes();
                }
            }
            DataType::U8 => {
                for (d, &s) in dst_slice.iter_mut().zip(src_copy.iter()) {
                    *d = match params.op {
                        ReduceOp::Sum => d.wrapping_add(s),
                        ReduceOp::Min => (*d).min(s),
                        ReduceOp::Max => (*d).max(s),
                    };
                }
            }
        }

        self.fabric.gpu_reduces.fetch_add(1, Ordering::Relaxed);
        Ok(Some(SyncToken::Immediate))
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }
}

/// Backend spawning a configurable set of heterogeneous simulated GPUs (NVIDIA, AMD, Intel).
pub struct MockBackend {
    fabric: Arc<MockFabric>,
    specs: Vec<GpuInfo>,
}

impl MockBackend {
    /// Creates a mock backend with `count` GPUs cycling across NVIDIA, AMD, and Intel.
    pub fn heterogeneous(count: usize) -> Self {
        let vendors = [GpuVendor::Nvidia, GpuVendor::Amd, GpuVendor::Intel];
        let drivers = ["nvidia_rs", "amdgpu", "xe"];
        let specs = (0..count)
            .map(|i| {
                let v_idx = i % vendors.len();
                GpuInfo {
                    index: i,
                    bdf: format!("0000:{:02x}:00.0", 0x10 + i),
                    vendor: vendors[v_idx],
                    device_id: 0x2000 + i as u16,
                    pci_class: 0x030000,
                    driver: Some(drivers[v_idx].to_string()),
                    render_node: Some(format!("/dev/dri/renderD{}", 128 + i)),
                    numa_node: 0,
                    iommu_group: Some(40 + i as u32),
                    link_speed: Some("16.0 GT/s PCIe".to_string()),
                    link_width: Some(16),
                    bars: Vec::new(),
                    vram_bar_bytes: 16 * 1024 * 1024 * 1024,
                    rebar_enabled: true,
                    rebar_capability: RebarCapability::Present,
                    is_integrated: false,
                    pci_root: "pci0000:00".to_string(),
                    upstream_bridges: vec!["0000:00:01.0".to_string(), "0000:01:00.0".to_string()],
                }
            })
            .collect();
        Self {
            fabric: MockFabric::new(),
            specs,
        }
    }

    pub fn fabric(&self) -> &Arc<MockFabric> {
        &self.fabric
    }
}

impl GpuBackend for MockBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Mock
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            export_dmabuf: true,
            import_dmabuf_p2p: true,
            sync_file_interop: true,
            posted_peer_write: true,
        }
    }

    fn discover_devices(&self) -> Result<Vec<Arc<dyn GpuDevice>>> {
        Ok(self
            .specs
            .iter()
            .cloned()
            .map(|info| {
                Arc::new(MockDevice::new(info, Arc::clone(&self.fabric))) as Arc<dyn GpuDevice>
            })
            .collect())
    }
}
