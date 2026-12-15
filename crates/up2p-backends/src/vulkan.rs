//! Phase 2 Vulkan cross-vendor backend probe (`VK_EXT_external_memory_dma_buf` +
//! `VK_KHR_external_semaphore_fd`).
//!
//! Vulkan is the primary Phase 2 bring-up backend because one implementation works
//! uniformly across NVIDIA (`nvdriver` / stock), AMD (`RADV` / `amdgpu`), and Intel
//! (`ANV` / `xe`).

use std::path::Path;

use up2p_core::{BackendCapabilities, BackendKind, SystemTopology};

use crate::BackendProbe;

const VULKAN_LIB_PATHS: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
    "/usr/lib64/libvulkan.so.1",
    "/usr/lib/libvulkan.so.1",
    "/usr/lib/aarch64-linux-gnu/libvulkan.so.1",
];

pub fn probe(topo: &SystemTopology) -> BackendProbe {
    let loader_present = VULKAN_LIB_PATHS.iter().any(|p| Path::new(p).exists());
    let matching_gpus = topo.gpus.iter().filter(|g| g.render_node.is_some()).count();
    let notes = if loader_present {
        format!(
            "Vulkan loader detected ({matching_gpus} DRM render node(s)); Phase 2 VK_EXT_external_memory_dma_buf wiring planned."
        )
    } else {
        "libvulkan.so.1 not found in standard system paths.".to_string()
    };

    BackendProbe {
        kind: BackendKind::Vulkan,
        runtime_detected: loader_present,
        implemented: false,
        matching_gpus,
        capabilities: BackendCapabilities {
            export_dmabuf: true,
            import_dmabuf_p2p: true,
            sync_file_interop: true,
            posted_peer_write: true,
        },
        notes,
    }
}
