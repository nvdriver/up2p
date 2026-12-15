//! `up2p-core`: Clean-room Rust core for Universal Cross-Vendor GPU P2P.
//!
//! Provides:
//! - Read-only Linux `sysfs` PCIe topology, BAR/ReBAR, IOMMU, NUMA, and ACS discovery ([`topology`])
//! - Pairwise P2P transfer planning and locality-aware ring construction ([`planner`])
//! - Safe `OwnedFd` wrappers for Linux `dma-buf` ([`dmabuf`]) and `sync_file` ([`sync`])
//! - Vendor-neutral GPU device and backend traits ([`backend`])

pub mod backend;
pub mod dmabuf;
pub mod error;
pub mod planner;
pub mod sync;
pub mod topology;

pub use backend::{
    BackendCapabilities, BackendKind, BufferId, DataType, ExportedMemory, GpuBackend, GpuDevice,
    PeerMappingId, ReduceOp, ReduceParams, SyncToken,
};
pub use dmabuf::{DmaBufAccess, DmaBufFd};
pub use error::{Result, Up2pError};
pub use planner::{PairTransferPlan, TransferPlan, TransportMode};
pub use sync::{FenceInfo, SyncFileFd, SyncFileInfo};
pub use topology::{
    AcsState, GpuInfo, GpuVendor, PciBar, PciBridgeInfo, PcieProximity, RebarCapability,
    SystemTopology,
};
