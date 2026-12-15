//! P2P transfer planner: link classification, posted-write selection, BAR window chunking,
//! diagnostic advisories, and optimal multi-vendor ring construction.

use std::fmt;

use crate::topology::{GpuInfo, GpuVendor, PcieProximity, RebarCapability, SystemTopology};

/// Default chunk size (16 MiB) when streaming through a constrained 256 MiB BAR aperture.
pub const DEFAULT_WINDOWED_CHUNK_BYTES: u64 = 16 * 1024 * 1024;
/// Default chunk size (64 MiB) when full Resizable BAR is available on the destination GPU.
pub const DEFAULT_DIRECT_CHUNK_BYTES: u64 = 64 * 1024 * 1024;

/// Planned transport mechanism for a directed `(src -> dst)` transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransportMode {
    /// Local device-to-device copy (`src == dst`).
    LocalCopy,
    /// Direct PCIe P2P posted write (`src` DMA writes directly into `dst`'s full ReBAR VRAM).
    DirectP2pPostedWrite,
    /// Direct PCIe P2P posted write streamed through a bounded BAR-visible ring window
    /// (used when `dst` has a 256 MiB non-ReBAR aperture).
    WindowedBarP2pWrite,
    /// Fallback via pinned host RAM staging (used when ACS/topology/driver blocks direct P2P).
    HostStagedFallback,
}

impl fmt::Display for TransportMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LocalCopy => write!(f, "LOCAL"),
            Self::DirectP2pPostedWrite => write!(f, "P2P_PUSH (direct ReBAR)"),
            Self::WindowedBarP2pWrite => write!(f, "P2P_PUSH (windowed BAR)"),
            Self::HostStagedFallback => write!(f, "HOST_STAGED (fallback)"),
        }
    }
}

/// Directed transfer plan for `src -> dst`.
#[derive(Debug, Clone, PartialEq)]
pub struct PairTransferPlan {
    pub src_index: usize,
    pub dst_index: usize,
    pub src_bdf: String,
    pub dst_bdf: String,
    pub cross_vendor: bool,
    pub proximity: PcieProximity,
    pub mode: TransportMode,
    /// Recommended transfer chunk/window size in bytes.
    pub chunk_bytes: u64,
    /// Estimated achievable bandwidth in GB/s.
    pub estimated_gbps: f64,
    /// Human-readable diagnostic advisories (ACS, ReBAR, driver notes).
    pub advisories: Vec<String>,
}

/// Multi-GPU transfer plan matrix and optimal collective ring order.
#[derive(Debug, Clone)]
pub struct TransferPlan {
    pub pairs: Vec<PairTransferPlan>,
    /// Ordered GPU indices forming a locality-aware ring (`ring[i] -> ring[(i+1) % n]`).
    pub ring_order: Vec<usize>,
    /// System-wide advisories to improve P2P performance.
    pub system_advisories: Vec<String>,
}

impl TransferPlan {
    /// Builds a complete pairwise transfer plan and locality-aware ring from [`SystemTopology`].
    pub fn build(topo: &SystemTopology) -> Self {
        let mut pairs = Vec::with_capacity(topo.gpus.len() * topo.gpus.len());
        let mut system_advisories = Vec::new();

        for g in &topo.gpus {
            if g.is_integrated {
                system_advisories.push(format!(
                    "GPU {} ({} {}): integrated GPU (shared system RAM); excluded from discrete PCIe P2P ring (uses host memory).",
                    g.index, g.vendor, g.bdf
                ));
                continue;
            }
            if !g.rebar_enabled && g.vram_bar_bytes > 0 {
                let bar_mib = g.vram_bar_bytes / (1024 * 1024);
                let msg = match g.rebar_capability {
                    RebarCapability::Present => format!(
                        "GPU {} ({} {}): BAR aperture is {bar_mib} MiB (Physical Resizable BAR capability present) — enable Resizable BAR in BIOS/driver for full-VRAM direct P2P.",
                        g.index, g.vendor, g.bdf
                    ),
                    RebarCapability::Absent => format!(
                        "GPU {} ({} {}): BAR aperture is {bar_mib} MiB — Physical Resizable BAR capability absent on this GPU (windowed BAR P2P will be used).",
                        g.index, g.vendor, g.bdf
                    ),
                    RebarCapability::UnknownPermissionDenied => format!(
                        "GPU {} ({} {}): BAR aperture is {bar_mib} MiB (ReBAR capability unreadable without root) — if supported, enable Resizable BAR in BIOS/driver for full-VRAM direct P2P.",
                        g.index, g.vendor, g.bdf
                    ),
                };
                system_advisories.push(msg);
            }
            if g.vendor == GpuVendor::Intel && g.driver.as_deref() == Some("i915") {
                system_advisories.push(format!(
                    "GPU {} ({}): legacy `i915` driver detected; consider the modern `xe` driver for dynamic dma-buf P2P.",
                    g.index, g.bdf
                ));
            }
            if g.vendor == GpuVendor::Nvidia && g.driver.as_deref() == Some("nvidia") {
                system_advisories.push(format!(
                    "GPU {} ({}): stock `nvidia` driver detected; `nvdriver` (`nvidia_rs`) enables ReBAR by default and unlocks P2P without chipset/brand restrictions.",
                    g.index, g.bdf
                ));
            }
        }

        for src in &topo.gpus {
            for dst in &topo.gpus {
                pairs.push(plan_pair(topo, src, dst));
            }
        }

        let ring_order = build_locality_ring(topo);

        Self {
            pairs,
            ring_order,
            system_advisories,
        }
    }

    /// Looks up the directed plan from `src_index` to `dst_index`.
    pub fn pair(&self, src_index: usize, dst_index: usize) -> Option<&PairTransferPlan> {
        self.pairs
            .iter()
            .find(|p| p.src_index == src_index && p.dst_index == dst_index)
    }
}

fn plan_pair(topo: &SystemTopology, src: &GpuInfo, dst: &GpuInfo) -> PairTransferPlan {
    let proximity = topo.proximity(src, dst);
    let cross_vendor = src.vendor != dst.vendor;
    let mut advisories = Vec::new();

    if src.index == dst.index {
        return PairTransferPlan {
            src_index: src.index,
            dst_index: dst.index,
            src_bdf: src.bdf.clone(),
            dst_bdf: dst.bdf.clone(),
            cross_vendor: false,
            proximity,
            mode: TransportMode::LocalCopy,
            chunk_bytes: DEFAULT_DIRECT_CHUNK_BYTES,
            estimated_gbps: 0.0,
            advisories,
        };
    }

    let acs_blockers = topo.acs_blocking_bridges(src, dst);
    if !acs_blockers.is_empty() {
        advisories.push(format!(
            "ACS P2P redirect active on bridge(s) {}; disabling ACS improves direct switch P2P.",
            acs_blockers.join(", ")
        ));
    }

    // Estimate raw wire ceiling as the slower of the two PCIe links (defaulting to Gen3 x16 ~11.5 GB/s).
    let wire_gbps = match (src.estimated_pcie_gbps(), dst.estimated_pcie_gbps()) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => 11.5,
    };

    let (mode, chunk_bytes, eff_factor) = if src.is_integrated || dst.is_integrated {
        advisories.push(format!(
            "Transfer between GPU {} ({}) and GPU {} ({}) involves an integrated GPU (system RAM); using host-memory path.",
            src.index, src.bdf, dst.index, dst.bdf
        ));
        (
            TransportMode::HostStagedFallback,
            DEFAULT_WINDOWED_CHUNK_BYTES,
            0.50,
        )
    } else if dst.vram_bar_bytes == 0 {
        advisories.push(format!(
            "Destination GPU {} ({}) has no visible VRAM BAR; using host-staged fallback.",
            dst.index, dst.bdf
        ));
        (
            TransportMode::HostStagedFallback,
            DEFAULT_WINDOWED_CHUNK_BYTES,
            0.45,
        )
    } else if proximity == PcieProximity::SamePcieSwitch && !acs_blockers.is_empty() {
        // ACS redirects traffic up to the root complex; still workable via IOMMU/root complex,
        // or falls back if the host bridge rejects P2P.
        let (m, chunk) = if dst.rebar_enabled {
            (
                TransportMode::DirectP2pPostedWrite,
                DEFAULT_DIRECT_CHUNK_BYTES,
            )
        } else {
            (
                TransportMode::WindowedBarP2pWrite,
                DEFAULT_WINDOWED_CHUNK_BYTES
                    .min(dst.vram_bar_bytes / 4)
                    .max(4 * 1024 * 1024),
            )
        };
        (m, chunk, 0.70)
    } else if dst.rebar_enabled {
        let factor = match proximity {
            PcieProximity::SamePcieSwitch => 0.94,
            PcieProximity::SameRootComplex => 0.88,
            PcieProximity::CrossRootComplexSameNuma => 0.76,
            PcieProximity::CrossNuma => 0.60,
            PcieProximity::SelfDevice => 1.0,
        };
        (
            TransportMode::DirectP2pPostedWrite,
            DEFAULT_DIRECT_CHUNK_BYTES,
            factor,
        )
    } else {
        advisories.push(format!(
            "Destination GPU {} has {} MiB BAR; using windowed BAR ring-buffer transfers.",
            dst.index,
            dst.vram_bar_bytes / (1024 * 1024)
        ));
        let window = DEFAULT_WINDOWED_CHUNK_BYTES
            .min(dst.vram_bar_bytes / 4)
            .max(4 * 1024 * 1024);
        let factor = match proximity {
            PcieProximity::SamePcieSwitch => 0.88,
            PcieProximity::SameRootComplex => 0.84,
            PcieProximity::CrossRootComplexSameNuma => 0.72,
            PcieProximity::CrossNuma => 0.56,
            PcieProximity::SelfDevice => 1.0,
        };
        (TransportMode::WindowedBarP2pWrite, window, factor)
    };

    PairTransferPlan {
        src_index: src.index,
        dst_index: dst.index,
        src_bdf: src.bdf.clone(),
        dst_bdf: dst.bdf.clone(),
        cross_vendor,
        proximity,
        mode,
        chunk_bytes,
        estimated_gbps: wire_gbps * eff_factor,
        advisories,
    }
}

/// Orders GPUs to maximize PCIe locality along the collective ring
/// (grouping by NUMA node, then PCIe root complex, then upstream switch prefix).
/// Integrated GPUs are excluded from the P2P ring whenever discrete GPUs are present.
fn build_locality_ring(topo: &SystemTopology) -> Vec<usize> {
    let discrete: Vec<usize> = topo
        .gpus
        .iter()
        .filter(|g| !g.is_integrated)
        .map(|g| g.index)
        .collect();
    let mut indices: Vec<usize> = if !discrete.is_empty() {
        discrete
    } else {
        topo.gpus.iter().map(|g| g.index).collect()
    };
    indices.sort_by(|&a, &b| {
        let ga = &topo.gpus[a];
        let gb = &topo.gpus[b];
        (ga.numa_node, &ga.pci_root, &ga.upstream_bridges, &ga.bdf).cmp(&(
            gb.numa_node,
            &gb.pci_root,
            &gb.upstream_bridges,
            &gb.bdf,
        ))
    });
    indices
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::topology::{AcsState, PciBridgeInfo};

    fn fake_gpu(
        index: usize,
        bdf: &str,
        vendor: GpuVendor,
        rebar: bool,
        numa: i32,
        pci_root: &str,
        bridges: &[&str],
    ) -> GpuInfo {
        GpuInfo {
            index,
            bdf: bdf.to_string(),
            vendor,
            device_id: 0x1234,
            pci_class: 0x030000,
            driver: Some(match vendor {
                GpuVendor::Nvidia => "nvidia_rs".to_string(),
                GpuVendor::Amd => "amdgpu".to_string(),
                GpuVendor::Intel => "xe".to_string(),
                GpuVendor::Other(_) => "unknown".to_string(),
            }),
            render_node: Some(format!("/dev/dri/renderD{}", 128 + index)),
            numa_node: numa,
            iommu_group: Some(40 + index as u32),
            link_speed: Some("16.0 GT/s PCIe".to_string()),
            link_width: Some(16),
            bars: Vec::new(),
            vram_bar_bytes: if rebar {
                16 * 1024 * 1024 * 1024
            } else {
                256 * 1024 * 1024
            },
            rebar_enabled: rebar,
            rebar_capability: RebarCapability::Present,
            is_integrated: false,
            pci_root: pci_root.to_string(),
            upstream_bridges: bridges.iter().map(|s| (*s).to_string()).collect(),
        }
    }

    #[test]
    fn mixed_vendor_plan_prefers_direct_push_and_windowed_bar() {
        let mut bridges = BTreeMap::new();
        bridges.insert(
            "0000:00:01.0".to_string(),
            PciBridgeInfo {
                bdf: "0000:00:01.0".to_string(),
                acs: AcsState::Disabled { acs_ctrl: 0 },
            },
        );
        let topo = SystemTopology {
            gpus: vec![
                fake_gpu(
                    0,
                    "0000:01:00.0",
                    GpuVendor::Nvidia,
                    true,
                    0,
                    "pci0000:00",
                    &["0000:00:01.0", "0000:01:00.0"],
                ),
                fake_gpu(
                    1,
                    "0000:02:00.0",
                    GpuVendor::Amd,
                    false,
                    0,
                    "pci0000:00",
                    &["0000:00:01.0", "0000:02:00.0"],
                ),
                fake_gpu(
                    2,
                    "0000:81:00.0",
                    GpuVendor::Intel,
                    true,
                    1,
                    "pci0000:80",
                    &["0000:80:01.0"],
                ),
            ],
            bridges,
            iommu_active: true,
        };

        let plan = TransferPlan::build(&topo);
        let nv_to_amd = plan.pair(0, 1).unwrap();
        assert!(nv_to_amd.cross_vendor);
        assert_eq!(nv_to_amd.proximity, PcieProximity::SamePcieSwitch);
        assert_eq!(nv_to_amd.mode, TransportMode::WindowedBarP2pWrite);

        let amd_to_nv = plan.pair(1, 0).unwrap();
        assert_eq!(amd_to_nv.mode, TransportMode::DirectP2pPostedWrite);

        let nv_to_intel = plan.pair(0, 2).unwrap();
        assert_eq!(nv_to_intel.proximity, PcieProximity::CrossNuma);
        assert_eq!(plan.ring_order, vec![0, 1, 2]);
    }

    #[test]
    fn excludes_igpu_from_ring_and_checks_pascal_rebar_capability() {
        let igpu = GpuInfo {
            index: 0,
            bdf: "0000:00:02.0".to_string(),
            vendor: GpuVendor::Intel,
            device_id: 0x3e98,
            pci_class: 0x030000,
            driver: Some("i915".to_string()),
            render_node: Some("/dev/dri/renderD128".to_string()),
            numa_node: -1,
            iommu_group: Some(0),
            link_speed: Some("Unknown".to_string()),
            link_width: Some(0),
            bars: Vec::new(),
            vram_bar_bytes: 256 * 1024 * 1024,
            rebar_enabled: false,
            rebar_capability: RebarCapability::Absent,
            is_integrated: true,
            pci_root: "pci0000:00".to_string(),
            upstream_bridges: Vec::new(),
        };
        let mut pascal_a = fake_gpu(
            1,
            "0000:01:00.0",
            GpuVendor::Nvidia,
            false,
            -1,
            "pci0000:00",
            &["0000:00:01.0"],
        );
        pascal_a.link_speed = Some("8.0 GT/s PCIe".to_string());
        pascal_a.link_width = Some(8);
        pascal_a.rebar_capability = RebarCapability::Absent;

        let mut pascal_b = fake_gpu(
            2,
            "0000:02:00.0",
            GpuVendor::Nvidia,
            false,
            -1,
            "pci0000:00",
            &["0000:00:01.1"],
        );
        pascal_b.link_speed = Some("8.0 GT/s PCIe".to_string());
        pascal_b.link_width = Some(8);
        pascal_b.rebar_capability = RebarCapability::Absent;

        let topo = SystemTopology {
            gpus: vec![igpu, pascal_a, pascal_b],
            bridges: BTreeMap::new(),
            iommu_active: true,
        };
        let plan = TransferPlan::build(&topo);

        // Ring must contain only the two discrete Pascal GPUs, not the Intel iGPU.
        assert_eq!(plan.ring_order, vec![1, 2]);

        // Pairs involving the iGPU must be classified as host-staged, not discrete P2P.
        assert_eq!(
            plan.pair(0, 1).unwrap().mode,
            TransportMode::HostStagedFallback
        );
        assert_eq!(
            plan.pair(1, 0).unwrap().mode,
            TransportMode::HostStagedFallback
        );

        // Discrete Pascal pair uses windowed BAR P2P with ~6.1 GB/s Gen3 x8 estimate.
        let p2p = plan.pair(1, 2).unwrap();
        assert_eq!(p2p.mode, TransportMode::WindowedBarP2pWrite);
        assert!(p2p.estimated_gbps > 5.9 && p2p.estimated_gbps < 6.4);

        // Advisories: Pascal reports capability absent (not "enable Resizable BAR in BIOS"),
        // and the Intel iGPU does not receive a ReBAR or `xe` driver suggestion.
        assert!(plan
            .system_advisories
            .iter()
            .any(|a| a.contains("GPU 1") && a.contains("capability absent")));
        assert!(!plan
            .system_advisories
            .iter()
            .any(|a| a.contains("enable Resizable BAR")));
        assert!(!plan
            .system_advisories
            .iter()
            .any(|a| a.contains("consider the modern `xe`")));
    }
}
