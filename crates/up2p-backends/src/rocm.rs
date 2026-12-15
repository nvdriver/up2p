//! Phase 2 AMD ROCm / HIP / `amdgpu` backend probe.
//!
//! Uses upstream `amdgpu` dynamic TTM `dma-buf` P2P (`allow_peer2peer` + `move_notify`)
//! paired with HIP external memory or HSA/KFD `dma-buf` import/export.

use std::path::Path;

use up2p_core::{BackendCapabilities, BackendKind, GpuVendor, SystemTopology};

use crate::BackendProbe;

const ROCM_LIB_PATHS: &[&str] = &[
    "/opt/rocm/lib/libamdhip64.so",
    "/usr/lib/x86_64-linux-gnu/libamdhip64.so",
    "/usr/lib64/libamdhip64.so",
];

pub fn probe(topo: &SystemTopology) -> BackendProbe {
    let hip_present = ROCM_LIB_PATHS.iter().any(|p| Path::new(p).exists());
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
            "{} AMD GPU(s) ({} bound to amdgpu); libamdhip64={}; Phase 2 ROCm/dmabuf wiring planned.",
            amd_gpus.len(),
            amdgpu_bound,
            if hip_present { "present" } else { "missing" }
        )
    };

    BackendProbe {
        kind: BackendKind::Rocm,
        runtime_detected: hip_present && amdgpu_bound > 0,
        implemented: false,
        matching_gpus: amd_gpus.len(),
        capabilities: BackendCapabilities {
            export_dmabuf: true,
            import_dmabuf_p2p: true,
            sync_file_interop: true,
            posted_peer_write: true,
        },
        notes,
    }
}
