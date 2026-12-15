//! Phase 2 NVIDIA CUDA / `nvdriver` backend probe.
//!
//! Targets both clean-room `nvdriver` (`nvidia_rs.ko`, which natively exports BAR1
//! `dma-buf` fds via `NV_ESC_EXPORT_TO_DMABUF_FD` and unlocks ReBAR by default) and
//! stock NVIDIA drivers (`cuMemExportToShareableHandle` / `cuImportExternalMemory`).

use std::path::Path;

use up2p_core::{BackendCapabilities, BackendKind, GpuVendor, SystemTopology};

use crate::BackendProbe;

const CUDA_LIB_PATHS: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
    "/usr/lib64/libcuda.so.1",
    "/usr/lib/libcuda.so.1",
    "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
];

pub fn probe(topo: &SystemTopology) -> BackendProbe {
    let libcuda_present = CUDA_LIB_PATHS.iter().any(|p| Path::new(p).exists());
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
            "{} NVIDIA GPU(s) ({} on nvdriver/nvidia_rs); libcuda={}; Phase 2 CUDA/dmabuf wiring planned.",
            nv_gpus.len(),
            nvdriver_count,
            if libcuda_present { "present" } else { "missing" }
        )
    };

    BackendProbe {
        kind: BackendKind::Cuda,
        runtime_detected: libcuda_present && !nv_gpus.is_empty(),
        implemented: false,
        matching_gpus: nv_gpus.len(),
        capabilities: BackendCapabilities {
            export_dmabuf: true,
            import_dmabuf_p2p: true,
            sync_file_interop: true,
            posted_peer_write: true,
        },
        notes,
    }
}
