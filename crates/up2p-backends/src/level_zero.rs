//! Phase 2 Intel Level Zero / `xe` DRM PRIME backend probe.
//!
//! Targets discrete Intel Arc and Data Center Max GPUs running the modern Linux `xe`
//! driver with dynamic TTM `dma-buf` P2P (`ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF`).

use std::path::Path;

use up2p_core::{BackendCapabilities, BackendKind, GpuVendor, SystemTopology};

use crate::BackendProbe;

const ZE_LIB_PATHS: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu/libze_loader.so.1",
    "/usr/lib64/libze_loader.so.1",
    "/usr/lib/libze_loader.so.1",
];

pub fn probe(topo: &SystemTopology) -> BackendProbe {
    let ze_present = ZE_LIB_PATHS.iter().any(|p| Path::new(p).exists());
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
            "{} Intel GPU(s) ({} bound to xe); libze_loader={}; Phase 2 Level Zero/dmabuf wiring planned.",
            intel_gpus.len(),
            xe_bound,
            if ze_present { "present" } else { "missing" }
        )
    };

    BackendProbe {
        kind: BackendKind::LevelZero,
        runtime_detected: ze_present && !intel_gpus.is_empty(),
        implemented: false,
        matching_gpus: intel_gpus.len(),
        capabilities: BackendCapabilities {
            export_dmabuf: true,
            import_dmabuf_p2p: true,
            sync_file_interop: true,
            posted_peer_write: true,
        },
        notes,
    }
}
