//! `up2p-backends`: Vendor runtime adapters and hardware availability probes.

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "cuda")]
mod cuda_ffi;
#[cfg(feature = "level-zero")]
pub mod level_zero;
#[cfg(feature = "mock")]
pub mod mock;
#[cfg(feature = "rocm")]
pub mod rocm;
#[cfg(feature = "rocm")]
mod rocm_ffi;
#[cfg(feature = "vulkan")]
mod vk_ffi;
#[cfg(feature = "vulkan")]
mod vk_spirv;
#[cfg(feature = "vulkan")]
pub mod vulkan;
#[cfg(feature = "level-zero")]
mod ze_ffi;

use up2p_core::{BackendCapabilities, BackendKind, SystemTopology};

/// Runtime detection summary for a backend on the current host.
#[derive(Debug, Clone)]
pub struct BackendProbe {
    pub kind: BackendKind,
    pub runtime_detected: bool,
    pub implemented: bool,
    pub matching_gpus: usize,
    pub capabilities: BackendCapabilities,
    pub notes: String,
}

/// Probes all known backends against a discovered [`SystemTopology`].
pub fn probe_all(topo: &SystemTopology) -> Vec<BackendProbe> {
    vec![
        #[cfg(feature = "vulkan")]
        vulkan::probe(topo),
        #[cfg(feature = "cuda")]
        cuda::probe(topo),
        #[cfg(feature = "rocm")]
        rocm::probe(topo),
        #[cfg(feature = "level-zero")]
        level_zero::probe(topo),
        #[cfg(feature = "mock")]
        BackendProbe {
            kind: BackendKind::Mock,
            runtime_detected: true,
            implemented: true,
            matching_gpus: 0,
            capabilities: BackendCapabilities {
                export_dmabuf: true,
                import_dmabuf_p2p: true,
                sync_file_interop: true,
                posted_peer_write: true,
            },
            notes:
                "In-memory multi-vendor simulated fabric ready for offline testing & benchmarks."
                    .to_string(),
        },
    ]
}
