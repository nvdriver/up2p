//! Vendor-neutral GPU backend and buffer traits for `up2p`.

use std::fmt;
use std::sync::Arc;

use crate::dmabuf::DmaBufFd;
use crate::error::Result;
use crate::sync::SyncFileFd;
use crate::topology::GpuInfo;

/// Runtime backend implementation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendKind {
    /// Cross-vendor Vulkan (`VK_EXT_external_memory_dma_buf`).
    Vulkan,
    /// NVIDIA CUDA (`nvdriver` `NV_ESC_EXPORT_TO_DMABUF_FD` or stock NVIDIA).
    Cuda,
    /// AMD ROCm / HIP / `amdgpu` DRM PRIME.
    Rocm,
    /// Intel Level Zero / `xe` DRM PRIME.
    LevelZero,
    /// In-memory zero-copy mock backend for offline testing & CI.
    Mock,
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vulkan => write!(f, "vulkan"),
            Self::Cuda => write!(f, "cuda"),
            Self::Rocm => write!(f, "rocm"),
            Self::LevelZero => write!(f, "level-zero"),
            Self::Mock => write!(f, "mock"),
        }
    }
}

/// Capabilities advertised by a GPU backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendCapabilities {
    /// Can export device VRAM as a Linux `dma-buf` fd.
    pub export_dmabuf: bool,
    /// Can import a foreign `dma-buf` fd into this GPU's page tables for direct PCIe P2P.
    pub import_dmabuf_p2p: bool,
    /// Supports hardware-accelerated `sync_file` / `dma_fence` interop.
    pub sync_file_interop: bool,
    /// Supports direct GPU-initiated posted writes to imported peer BAR mappings.
    pub posted_peer_write: bool,
}

/// Opaque handle representing a device-side VRAM allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferId(pub u64);

/// Opaque handle representing a foreign buffer mapped into a peer GPU's address space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PeerMappingId(pub u64);

/// Exported handle passed between two `GpuDevice` instances (possibly of different vendors).
#[derive(Debug)]
pub enum ExportedMemory {
    /// Real Linux `dma-buf` file descriptor.
    DmaBuf(DmaBufFd),
    /// In-process shared handle used by the `Mock` backend for offline/unit testing.
    MockHandle {
        owner_bdf: String,
        buffer_id: BufferId,
        size_bytes: u64,
    },
}

impl ExportedMemory {
    pub fn size_bytes(&self) -> u64 {
        match self {
            Self::DmaBuf(fd) => fd.size_bytes(),
            Self::MockHandle { size_bytes, .. } => *size_bytes,
        }
    }
}

/// Element scalar type for GPU-resident and fallback reduction collectives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DataType {
    F32,
    F64,
    I32,
    U8,
}

impl DataType {
    pub fn elem_size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F64 => 8,
            Self::U8 => 1,
        }
    }
}

/// Element-wise reduction operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Sum,
    Min,
    Max,
}

/// Parameters for an in-place GPU-resident reduction:
/// `dst[dst_offset..] = op(dst[dst_offset..], src[src_offset..])`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReduceParams {
    pub dst: BufferId,
    pub dst_offset: u64,
    pub src: BufferId,
    pub src_offset: u64,
    pub num_elements: usize,
    pub dtype: DataType,
    pub op: ReduceOp,
}

/// Cross-device synchronization token.
#[derive(Debug)]
pub enum SyncToken {
    /// Real Linux `sync_file` wrapping one or more kernel `dma_fence` objects.
    SyncFile(SyncFileFd),
    /// Immediately-signaled token (used by synchronous transfers and mock testing).
    Immediate,
}

/// Vendor-neutral GPU device capable of allocating VRAM, exporting/importing P2P memory,
/// and executing DMA copies.
pub trait GpuDevice: Send + Sync {
    /// Hardware and PCIe topology metadata for this GPU.
    fn info(&self) -> &GpuInfo;

    /// Backend driving this device.
    fn backend_kind(&self) -> BackendKind;

    /// Backend feature flags.
    fn capabilities(&self) -> BackendCapabilities;

    /// Allocates `size_bytes` of exportable VRAM (BAR-mappable when P2P is active).
    fn alloc_vram(&self, size_bytes: u64) -> Result<BufferId>;

    /// Frees a VRAM allocation previously returned by [`Self::alloc_vram`].
    fn free_vram(&self, buf: BufferId) -> Result<()>;

    /// Copies bytes from host RAM into a local VRAM buffer.
    fn write_host(&self, dst: BufferId, dst_offset: u64, src: &[u8]) -> Result<()>;

    /// Copies bytes from a local VRAM buffer into host RAM.
    fn read_host(&self, src: BufferId, src_offset: u64, dst: &mut [u8]) -> Result<()>;

    /// Exports a local VRAM buffer as a shareable handle (`dma-buf` fd on Linux hardware).
    fn export_buffer(&self, buf: BufferId) -> Result<ExportedMemory>;

    /// Imports another GPU's exported buffer into this GPU's virtual address space for P2P.
    fn import_peer_buffer(&self, exported: &ExportedMemory) -> Result<PeerMappingId>;

    /// Releases a previously imported peer mapping.
    fn unmap_peer_buffer(&self, mapping: PeerMappingId) -> Result<()>;

    /// Performs a **posted P2P write** from this GPU's local `src` VRAM directly into
    /// a foreign GPU's imported `dst_peer` mapping.
    ///
    /// On PCIe, posted writes (`Push`) avoid round-trip read stalls and consistently
    /// achieve near-wire bandwidth compared to non-posted peer reads.
    fn copy_to_peer(
        &self,
        src: BufferId,
        src_offset: u64,
        dst_peer: PeerMappingId,
        dst_offset: u64,
        len: u64,
        wait_on: Option<&SyncToken>,
    ) -> Result<SyncToken>;

    /// Performs an in-place GPU-resident element-wise reduction on local VRAM buffers:
    /// `dst[dst_offset..] = op(dst[dst_offset..], src[src_offset..])`.
    ///
    /// Returns `Ok(Some(token))` when executed natively on the GPU (zero host round-trips),
    /// or `Ok(None)` when this backend/dtype has no native GPU reduction kernel and the
    /// caller should fall back to host-staged reduction.
    fn reduce_in_place(
        &self,
        _params: ReduceParams,
        _wait_on: Option<&SyncToken>,
    ) -> Result<Option<SyncToken>> {
        Ok(None)
    }

    /// Waits for all pending transfers on this device to complete.
    fn synchronize(&self) -> Result<()>;
}

/// Factory for discovering and opening GPUs through a specific backend.
pub trait GpuBackend: Send + Sync {
    fn kind(&self) -> BackendKind;
    fn capabilities(&self) -> BackendCapabilities;
    fn discover_devices(&self) -> Result<Vec<Arc<dyn GpuDevice>>>;
}
