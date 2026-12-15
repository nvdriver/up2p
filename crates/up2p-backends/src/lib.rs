//! `up2p-backends`: Vendor runtime adapters and hardware availability probes.

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "cuda")]
mod cuda_ffi;
pub mod level_zero;
#[cfg(feature = "mock")]
pub mod mock;
pub mod rocm;
#[cfg(feature = "vulkan")]
mod vk_ffi;
#[cfg(feature = "vulkan")]
mod vk_spirv;
#[cfg(feature = "vulkan")]
pub mod vulkan;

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
    let mut probes = Vec::new();
    #[cfg(feature = "vulkan")]
    probes.push(vulkan::probe(topo));
    #[cfg(feature = "cuda")]
    probes.push(cuda::probe(topo));
    probes.extend([rocm::probe(topo), level_zero::probe(topo)]);

    #[cfg(feature = "mock")]
    probes.push(BackendProbe {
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
        notes: "In-memory multi-vendor simulated fabric ready for offline testing & benchmarks."
            .to_string(),
    });

    probes
}
