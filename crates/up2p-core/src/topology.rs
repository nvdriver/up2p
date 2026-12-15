//! Linux `sysfs` PCIe topology, BAR/ReBAR, IOMMU, NUMA, and ACS discovery.
//!
//! This module reads only read-only `sysfs` metadata (`/sys/bus/pci/devices`). It never
//! opens `/dev/nvidia*`, `/dev/dri/*`, or writes to PCI configuration registers.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use crate::error::Result;

/// Standard PCI vendor IDs.
pub const PCI_VENDOR_NVIDIA: u16 = 0x10de;
pub const PCI_VENDOR_AMD: u16 = 0x1002;
pub const PCI_VENDOR_INTEL: u16 = 0x8086;

/// PCIe Extended Capability ID for Access Control Services (ACS).
const PCI_EXT_CAP_ID_ACS: u16 = 0x000d;
/// PCIe Extended Capability ID for Physical Resizable BAR.
const PCI_EXT_CAP_ID_REBAR: u16 = 0x0015;
/// ACS Control bits that redirect P2P traffic upstream (`RR | CR | UF | EC`).
pub const PCI_ACS_P2P_REDIRECT_MASK: u16 = 0x003c;

/// Linux `IORESOURCE_*` flags from `<linux/ioport.h>` as printed in `sysfs` `resource`.
const IORESOURCE_MEM: u64 = 0x0000_0200;
const IORESOURCE_PREFETCH: u64 = 0x0000_2000;
const IORESOURCE_MEM_64: u64 = 0x0010_0000;

/// GPU hardware vendor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Other(u16),
}

impl GpuVendor {
    pub fn from_pci_id(vendor_id: u16) -> Self {
        match vendor_id {
            PCI_VENDOR_NVIDIA => Self::Nvidia,
            PCI_VENDOR_AMD => Self::Amd,
            PCI_VENDOR_INTEL => Self::Intel,
            other => Self::Other(other),
        }
    }

    pub fn pci_id(self) -> u16 {
        match self {
            Self::Nvidia => PCI_VENDOR_NVIDIA,
            Self::Amd => PCI_VENDOR_AMD,
            Self::Intel => PCI_VENDOR_INTEL,
            Self::Other(id) => id,
        }
    }
}

impl fmt::Display for GpuVendor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nvidia => write!(f, "NVIDIA"),
            Self::Amd => write!(f, "AMD"),
            Self::Intel => write!(f, "Intel"),
            Self::Other(id) => write!(f, "0x{id:04x}"),
        }
    }
}

/// One decoded PCI Base Address Register (BAR) entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PciBar {
    pub index: u8,
    pub start: u64,
    pub end: u64,
    pub flags: u64,
}

impl PciBar {
    pub fn size_bytes(&self) -> u64 {
        if self.end >= self.start && self.start != 0 {
            (self.end - self.start).saturating_add(1)
        } else {
            0
        }
    }

    pub fn is_mem(&self) -> bool {
        (self.flags & IORESOURCE_MEM) != 0
    }

    pub fn is_prefetchable(&self) -> bool {
        (self.flags & IORESOURCE_PREFETCH) != 0
    }

    pub fn is_64bit(&self) -> bool {
        (self.flags & IORESOURCE_MEM_64) != 0
    }
}

/// Access Control Services (ACS) state of a PCIe bridge/switch port.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcsState {
    /// ACS extended capability is absent on this bridge.
    NotPresent,
    /// ACS is present and P2P redirect bits (`RR|CR|UF|EC`) are all cleared.
    Disabled { acs_ctrl: u16 },
    /// ACS has one or more P2P redirect bits enabled (forces P2P upstream).
    Redirecting { acs_ctrl: u16 },
    /// Extended config space (`>= 0x100`) could not be read (typically needs root).
    UnknownPermissionDenied,
}

impl AcsState {
    pub fn blocks_direct_p2p(self) -> bool {
        matches!(self, Self::Redirecting { .. })
    }
}

/// Physical Resizable BAR PCIe Extended Capability (`0x0015`) presence on a GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RebarCapability {
    /// Device does not advertise the Physical Resizable BAR extended capability (e.g. Pascal).
    Absent,
    /// Device advertises the Physical Resizable BAR extended capability.
    Present,
    /// Extended config space (`>= 0x100`) could not be read (typically requires root).
    UnknownPermissionDenied,
}

impl RebarCapability {
    pub fn as_json_str(self) -> &'static str {
        match self {
            Self::Absent => "absent",
            Self::Present => "present",
            Self::UnknownPermissionDenied => "unknown",
        }
    }
}

/// One upstream PCIe bridge/root-port along a GPU's sysfs ancestry chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PciBridgeInfo {
    pub bdf: String,
    pub acs: AcsState,
}

/// Discovered GPU device metadata from Linux `sysfs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    /// Logical index assigned during discovery.
    pub index: usize,
    /// PCI Bus/Device/Function address (e.g., `0000:01:00.0`).
    pub bdf: String,
    pub vendor: GpuVendor,
    pub device_id: u16,
    /// PCI class code (e.g., `0x030000` VGA, `0x030200` 3D controller).
    pub pci_class: u32,
    /// Bound Linux kernel driver (`nvidia_rs`, `nvidia`, `amdgpu`, `xe`, `i915`, `vfio-pci`, ...).
    pub driver: Option<String>,
    /// DRM render node path if present (e.g., `/dev/dri/renderD128`).
    pub render_node: Option<String>,
    /// NUMA node (`-1` when single-node or unspecified).
    pub numa_node: i32,
    /// Linux IOMMU group number if IOMMU is enabled.
    pub iommu_group: Option<u32>,
    /// Current negotiated PCIe link speed string (e.g., `16.0 GT/s PCIe`).
    pub link_speed: Option<String>,
    /// Current negotiated PCIe link width (e.g., `16`).
    pub link_width: Option<u8>,
    /// All active memory BARs parsed from `resource`.
    pub bars: Vec<PciBar>,
    /// Largest prefetchable VRAM BAR size in bytes (e.g., BAR1 on NVIDIA, BAR0 on AMD, BAR2 on Intel).
    pub vram_bar_bytes: u64,
    /// Whether Resizable BAR appears active (`vram_bar_bytes > 256 MiB`).
    pub rebar_enabled: bool,
    /// Whether the GPU advertises the PCIe Physical Resizable BAR extended capability (`0x0015`).
    pub rebar_capability: RebarCapability,
    /// Whether this GPU is a root-complex integrated GPU backed by shared system RAM (not discrete VRAM).
    pub is_integrated: bool,
    /// PCI host bridge root identifier (e.g., `pci0000:00`).
    pub pci_root: String,
    /// Ordered list of ancestor PCIe bridges from root port down to direct parent bridge.
    pub upstream_bridges: Vec<String>,
}

impl GpuInfo {
    /// Estimated unidirectional PCIe payload bandwidth in GB/s from link speed and width.
    pub fn estimated_pcie_gbps(&self) -> Option<f64> {
        let raw_width = self.link_width?;
        if raw_width == 0 {
            return None;
        }
        let width = f64::from(raw_width);
        let speed_str = self.link_speed.as_deref()?;
        let gt_per_sec: f64 = speed_str.split_whitespace().next()?.parse().ok()?;
        // Account for encoding overhead (8b/10b for Gen1/2, 128b/130b for Gen3-5, ~Flit for Gen6).
        let efficiency = if gt_per_sec <= 5.0 {
            0.80
        } else {
            128.0 / 130.0
        };
        // Payload efficiency (~92% after TLP header overhead).
        Some((gt_per_sec * width / 8.0) * efficiency * 0.92)
    }
}

/// Physical PCIe relationship between two GPUs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PcieProximity {
    /// Same GPU (loopback).
    SelfDevice,
    /// Directly behind the same PCIe switch (shared downstream/upstream switch bridge).
    SamePcieSwitch,
    /// Behind the same PCIe root complex (host bridge), different root ports.
    SameRootComplex,
    /// Different PCIe root complexes on the same CPU/NUMA socket.
    CrossRootComplexSameNuma,
    /// Different CPU sockets / NUMA nodes (UPI / xGMI / Infinity Fabric hop).
    CrossNuma,
}

impl fmt::Display for PcieProximity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SelfDevice => write!(f, "SELF"),
            Self::SamePcieSwitch => write!(f, "PIX/PXB (same PCIe switch)"),
            Self::SameRootComplex => write!(f, "PHB (same root complex)"),
            Self::CrossRootComplexSameNuma => write!(f, "NODE (cross root complex, same NUMA)"),
            Self::CrossNuma => write!(f, "SYS (cross NUMA/socket)"),
        }
    }
}

/// Complete snapshot of GPU and PCIe bridge topology on a Linux host.
#[derive(Debug, Clone)]
pub struct SystemTopology {
    pub gpus: Vec<GpuInfo>,
    pub bridges: BTreeMap<String, PciBridgeInfo>,
    pub iommu_active: bool,
}

impl SystemTopology {
    /// Discovers all GPUs and their PCIe ancestry from `/sys/bus/pci/devices`.
    pub fn discover() -> Result<Self> {
        Self::discover_from(Path::new("/sys/bus/pci/devices"))
    }

    /// Discovers GPUs from a custom sysfs PCI devices root (also used in unit tests).
    pub fn discover_from(pci_devices_dir: &Path) -> Result<Self> {
        let mut gpus = Vec::new();
        let mut bridges = BTreeMap::new();
        let mut iommu_active = false;

        if !pci_devices_dir.exists() {
            return Ok(Self {
                gpus,
                bridges,
                iommu_active,
            });
        }

        let mut entries: Vec<PathBuf> = fs::read_dir(pci_devices_dir)?
            .filter_map(|e| e.ok().map(|entry| entry.path()))
            .collect();
        entries.sort();

        for dev_path in entries {
            let Some(class_raw) = read_hex_u32(&dev_path.join("class")) else {
                continue;
            };
            // PCI base class 0x03 = Display controller (VGA 0x0300, 3D 0x0302, Other 0x0380).
            if (class_raw >> 16) != 0x03 {
                continue;
            }
            let Some(vendor_id) = read_hex_u16(&dev_path.join("vendor")) else {
                continue;
            };
            let device_id = read_hex_u16(&dev_path.join("device")).unwrap_or(0);
            let bdf = dev_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string();

            let driver = fs::read_link(dev_path.join("driver"))
                .ok()
                .and_then(|p| p.file_name().map(|s| s.to_string_lossy().into_owned()));

            let render_node = find_render_node(&dev_path);
            let numa_node = read_trimmed(&dev_path.join("numa_node"))
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(-1);

            let iommu_group = fs::read_link(dev_path.join("iommu_group"))
                .ok()
                .and_then(|p| p.file_name().and_then(|s| s.to_str()?.parse::<u32>().ok()));
            if iommu_group.is_some() {
                iommu_active = true;
            }

            let link_speed = read_trimmed(&dev_path.join("current_link_speed"));
            let link_width = read_trimmed(&dev_path.join("current_link_width"))
                .and_then(|s| s.parse::<u8>().ok());

            let resource_text = fs::read_to_string(dev_path.join("resource")).unwrap_or_default();
            let bars = parse_pci_resource_file(&resource_text);
            let vram_bar_bytes = largest_prefetchable_bar_bytes(&bars);
            let rebar_enabled = vram_bar_bytes > 256 * 1024 * 1024;
            let rebar_capability = match probe_rebar_capability(&dev_path.join("config")) {
                RebarCapability::UnknownPermissionDenied if rebar_enabled => {
                    RebarCapability::Present
                }
                other => other,
            };

            let canonical = fs::canonicalize(&dev_path).unwrap_or_else(|_| dev_path.clone());
            let (pci_root, upstream_bridges) = parse_sysfs_ancestry(&canonical, &bdf);
            let is_integrated =
                is_integrated_gpu(&upstream_bridges, link_width, link_speed.as_deref());

            for bridge_bdf in &upstream_bridges {
                bridges.entry(bridge_bdf.clone()).or_insert_with(|| {
                    let config_path = pci_devices_dir.join(bridge_bdf).join("config");
                    let acs = probe_acs_state(&config_path);
                    PciBridgeInfo {
                        bdf: bridge_bdf.clone(),
                        acs,
                    }
                });
            }

            let index = gpus.len();
            gpus.push(GpuInfo {
                index,
                bdf,
                vendor: GpuVendor::from_pci_id(vendor_id),
                device_id,
                pci_class: class_raw,
                driver,
                render_node,
                numa_node,
                iommu_group,
                link_speed,
                link_width,
                bars,
                vram_bar_bytes,
                rebar_enabled,
                rebar_capability,
                is_integrated,
                pci_root,
                upstream_bridges,
            });
        }

        Ok(Self {
            gpus,
            bridges,
            iommu_active,
        })
    }

    /// Computes PCIe proximity between two GPUs in this topology.
    pub fn proximity(&self, a: &GpuInfo, b: &GpuInfo) -> PcieProximity {
        if a.bdf == b.bdf {
            return PcieProximity::SelfDevice;
        }
        if a.pci_root == b.pci_root {
            let shared_bridges = shared_bridge_prefix(&a.upstream_bridges, &b.upstream_bridges);
            if shared_bridges > 0 {
                return PcieProximity::SamePcieSwitch;
            }
            return PcieProximity::SameRootComplex;
        }
        if a.numa_node >= 0 && b.numa_node >= 0 && a.numa_node != b.numa_node {
            PcieProximity::CrossNuma
        } else {
            PcieProximity::CrossRootComplexSameNuma
        }
    }

    /// Lists bridges between `a` and `b` whose ACS control register actively redirects P2P upstream.
    pub fn acs_blocking_bridges(&self, a: &GpuInfo, b: &GpuInfo) -> Vec<String> {
        if a.bdf == b.bdf {
            return Vec::new();
        }
        let shared = if a.pci_root == b.pci_root {
            shared_bridge_prefix(&a.upstream_bridges, &b.upstream_bridges)
        } else {
            0
        };
        let mut blockers = Vec::new();
        for bridge_bdf in a
            .upstream_bridges
            .iter()
            .skip(shared)
            .chain(b.upstream_bridges.iter().skip(shared))
        {
            if let Some(info) = self.bridges.get(bridge_bdf) {
                if info.acs.blocks_direct_p2p() && !blockers.contains(bridge_bdf) {
                    blockers.push(bridge_bdf.clone());
                }
            }
        }
        blockers
    }

    /// Serializes the topology snapshot to deterministic JSON without external dependencies.
    pub fn to_json(&self) -> String {
        let mut out = String::from("{\n");
        out.push_str(&format!("  \"iommu_active\": {},\n", self.iommu_active));
        out.push_str("  \"gpus\": [\n");
        for (i, g) in self.gpus.iter().enumerate() {
            out.push_str("    {\n");
            out.push_str(&format!("      \"index\": {},\n", g.index));
            out.push_str(&format!("      \"bdf\": \"{}\",\n", json_escape(&g.bdf)));
            out.push_str(&format!("      \"vendor\": \"{}\",\n", g.vendor));
            out.push_str(&format!(
                "      \"vendor_id\": \"0x{:04x}\",\n",
                g.vendor.pci_id()
            ));
            out.push_str(&format!(
                "      \"device_id\": \"0x{:04x}\",\n",
                g.device_id
            ));
            out.push_str(&format!(
                "      \"driver\": {},\n",
                json_opt_str(g.driver.as_deref())
            ));
            out.push_str(&format!(
                "      \"render_node\": {},\n",
                json_opt_str(g.render_node.as_deref())
            ));
            out.push_str(&format!("      \"numa_node\": {},\n", g.numa_node));
            match g.iommu_group {
                Some(grp) => out.push_str(&format!("      \"iommu_group\": {grp},\n")),
                None => out.push_str("      \"iommu_group\": null,\n"),
            }
            out.push_str(&format!(
                "      \"link_speed\": {},\n",
                json_opt_str(g.link_speed.as_deref())
            ));
            match g.link_width {
                Some(w) => out.push_str(&format!("      \"link_width\": {w},\n")),
                None => out.push_str("      \"link_width\": null,\n"),
            }
            out.push_str(&format!(
                "      \"vram_bar_bytes\": {},\n",
                g.vram_bar_bytes
            ));
            out.push_str(&format!("      \"rebar_enabled\": {},\n", g.rebar_enabled));
            out.push_str(&format!(
                "      \"rebar_capability\": \"{}\",\n",
                g.rebar_capability.as_json_str()
            ));
            out.push_str(&format!("      \"is_integrated\": {},\n", g.is_integrated));
            out.push_str(&format!(
                "      \"pci_root\": \"{}\",\n",
                json_escape(&g.pci_root)
            ));
            out.push_str("      \"upstream_bridges\": [");
            for (bi, b) in g.upstream_bridges.iter().enumerate() {
                if bi > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format!("\"{}\"", json_escape(b)));
            }
            out.push_str("]\n    }");
            if i + 1 < self.gpus.len() {
                out.push(',');
            }
            out.push('\n');
        }
        out.push_str("  ]\n}\n");
        out
    }
}

/// Parses Linux `sysfs` `resource` text into [`PciBar`] entries (BAR0..BAR5).
pub fn parse_pci_resource_file(contents: &str) -> Vec<PciBar> {
    let mut bars = Vec::new();
    for (idx, line) in contents.lines().take(6).enumerate() {
        let mut parts = line.split_whitespace();
        let (Some(s), Some(e), Some(f)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        let (Ok(start), Ok(end), Ok(flags)) =
            (parse_hex_u64(s), parse_hex_u64(e), parse_hex_u64(f))
        else {
            continue;
        };
        let bar = PciBar {
            index: idx as u8,
            start,
            end,
            flags,
        };
        if bar.size_bytes() > 0 && bar.is_mem() {
            bars.push(bar);
        }
    }
    bars
}

/// Selects the largest prefetchable memory BAR (falling back to the largest memory BAR).
pub fn largest_prefetchable_bar_bytes(bars: &[PciBar]) -> u64 {
    bars.iter()
        .filter(|b| b.is_prefetchable())
        .map(PciBar::size_bytes)
        .max()
        .or_else(|| bars.iter().map(PciBar::size_bytes).max())
        .unwrap_or(0)
}

/// Extracts `(pci_root, upstream_bridges)` from a canonicalized Linux sysfs device path.
///
/// Example input:
/// `/sys/devices/pci0000:80/0000:80:01.0/0000:81:00.0/0000:82:08.0/0000:84:00.0`
/// returns `("pci0000:80", ["0000:80:01.0", "0000:81:00.0", "0000:82:08.0"])`.
pub fn parse_sysfs_ancestry(canonical_path: &Path, endpoint_bdf: &str) -> (String, Vec<String>) {
    let mut pci_root = String::from("pci0000:00");
    let mut bridges = Vec::new();

    for comp in canonical_path.components() {
        let s = comp.as_os_str().to_string_lossy();
        if s.starts_with("pci") && s.contains(':') {
            pci_root = s.into_owned();
        } else if looks_like_bdf(&s) && s != endpoint_bdf {
            bridges.push(s.into_owned());
        }
    }
    (pci_root, bridges)
}

enum ExtCapLookup {
    Found(usize),
    NotPresent,
    Unreadable,
}

fn find_pci_ext_cap(config: &[u8], target_cap_id: u16, min_cap_bytes: usize) -> ExtCapLookup {
    if config.len() < 0x100 + min_cap_bytes {
        return ExtCapLookup::Unreadable;
    }
    let mut offset: usize = 0x100;
    let mut visited = 0usize;
    while offset >= 0x100 && offset + 4 <= config.len() && visited < 48 {
        visited += 1;
        let hdr = u32::from_le_bytes([
            config[offset],
            config[offset + 1],
            config[offset + 2],
            config[offset + 3],
        ]);
        if hdr == 0 || hdr == u32::MAX {
            break;
        }
        let cap_id = (hdr & 0xffff) as u16;
        let next = ((hdr >> 20) & 0x0ffc) as usize;
        if cap_id == target_cap_id {
            if offset + min_cap_bytes <= config.len() {
                return ExtCapLookup::Found(offset);
            }
            return ExtCapLookup::Unreadable;
        }
        if next == 0 || next == offset {
            break;
        }
        offset = next;
    }
    ExtCapLookup::NotPresent
}

/// Parses a raw 4096-byte PCIe configuration space buffer for the ACS Extended Capability.
pub fn parse_acs_from_config_space(config: &[u8]) -> AcsState {
    match find_pci_ext_cap(config, PCI_EXT_CAP_ID_ACS, 8) {
        ExtCapLookup::Found(offset) => {
            let acs_ctrl = u16::from_le_bytes([config[offset + 6], config[offset + 7]]);
            if (acs_ctrl & PCI_ACS_P2P_REDIRECT_MASK) != 0 {
                AcsState::Redirecting { acs_ctrl }
            } else {
                AcsState::Disabled { acs_ctrl }
            }
        }
        ExtCapLookup::NotPresent => AcsState::NotPresent,
        ExtCapLookup::Unreadable => AcsState::UnknownPermissionDenied,
    }
}

/// Parses a raw 4096-byte PCIe configuration space buffer for the Physical Resizable BAR capability.
pub fn parse_rebar_cap_from_config_space(config: &[u8]) -> RebarCapability {
    match find_pci_ext_cap(config, PCI_EXT_CAP_ID_REBAR, 4) {
        ExtCapLookup::Found(_) => RebarCapability::Present,
        ExtCapLookup::NotPresent => RebarCapability::Absent,
        ExtCapLookup::Unreadable => RebarCapability::UnknownPermissionDenied,
    }
}

/// Detects whether a GPU is a root-complex integrated GPU (shared system RAM, no PCIe link).
pub fn is_integrated_gpu(
    upstream_bridges: &[String],
    link_width: Option<u8>,
    link_speed: Option<&str>,
) -> bool {
    upstream_bridges.is_empty()
        && (link_width == Some(0) || link_speed.is_some_and(|s| s.eq_ignore_ascii_case("Unknown")))
}

fn probe_acs_state(config_path: &Path) -> AcsState {
    match fs::read(config_path) {
        Ok(bytes) => parse_acs_from_config_space(&bytes),
        Err(_) => AcsState::UnknownPermissionDenied,
    }
}

fn probe_rebar_capability(config_path: &Path) -> RebarCapability {
    match fs::read(config_path) {
        Ok(bytes) => parse_rebar_cap_from_config_space(&bytes),
        Err(_) => RebarCapability::UnknownPermissionDenied,
    }
}

fn shared_bridge_prefix(a: &[String], b: &[String]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn looks_like_bdf(s: &str) -> bool {
    // Standard format: DDDD:BB:DD.F (12 chars, e.g. 0000:b3:00.0)
    let bytes = s.as_bytes();
    bytes.len() == 12
        && bytes[4] == b':'
        && bytes[7] == b':'
        && bytes[10] == b'.'
        && bytes[0..4].iter().all(u8::is_ascii_hexdigit)
        && bytes[5..7].iter().all(u8::is_ascii_hexdigit)
        && bytes[8..10].iter().all(u8::is_ascii_hexdigit)
        && bytes[11].is_ascii_hexdigit()
}

fn find_render_node(dev_path: &Path) -> Option<String> {
    let drm_dir = dev_path.join("drm");
    let entries = fs::read_dir(drm_dir).ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("renderD") {
            return Some(format!("/dev/dri/{name}"));
        }
    }
    None
}

fn read_trimmed(path: &Path) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

fn read_hex_u16(path: &Path) -> Option<u16> {
    let s = read_trimmed(path)?;
    u16::from_str_radix(s.trim_start_matches("0x"), 16).ok()
}

fn read_hex_u32(path: &Path) -> Option<u32> {
    let s = read_trimmed(path)?;
    u32::from_str_radix(s.trim_start_matches("0x"), 16).ok()
}

fn parse_hex_u64(s: &str) -> std::result::Result<u64, std::num::ParseIntError> {
    u64::from_str_radix(s.trim_start_matches("0x"), 16)
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn json_opt_str(v: Option<&str>) -> String {
    match v {
        Some(s) => format!("\"{}\"", json_escape(s)),
        None => String::from("null"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pci_resource_and_detects_rebar() {
        let resource = "\
0x00000000f6000000 0x00000000f6ffffff 0x0000000000040200
0x0000003800000000 0x0000003bffffffff 0x000000000014220c
0x0000000000000000 0x0000000000000000 0x0000000000000000
0x0000003c00000000 0x0000003c01ffffff 0x000000000014220c
";
        let bars = parse_pci_resource_file(resource);
        assert_eq!(bars.len(), 3);
        let vram = largest_prefetchable_bar_bytes(&bars);
        assert_eq!(vram, 16 * 1024 * 1024 * 1024); // 16 GiB ReBAR
    }

    #[test]
    fn parses_sysfs_ancestry_and_switch_proximity() {
        let p_a = Path::new(
            "/sys/devices/pci0000:80/0000:80:01.0/0000:81:00.0/0000:82:08.0/0000:84:00.0",
        );
        let p_b = Path::new(
            "/sys/devices/pci0000:80/0000:80:01.0/0000:81:00.0/0000:82:10.0/0000:85:00.0",
        );
        let (root_a, bridges_a) = parse_sysfs_ancestry(p_a, "0000:84:00.0");
        let (root_b, bridges_b) = parse_sysfs_ancestry(p_b, "0000:85:00.0");
        assert_eq!(root_a, "pci0000:80");
        assert_eq!(root_b, "pci0000:80");
        assert_eq!(shared_bridge_prefix(&bridges_a, &bridges_b), 2);
    }

    #[test]
    fn parses_acs_extended_capability() {
        let mut cfg = vec![0u8; 4096];
        // First ext cap at 0x100: cap_id = 0x0001 (AER), next = 0x140
        let hdr0: u32 = 0x0001 | (1 << 16) | (0x140 << 20);
        cfg[0x100..0x104].copy_from_slice(&hdr0.to_le_bytes());
        // Second ext cap at 0x140: cap_id = 0x000D (ACS), next = 0
        let hdr1: u32 = u32::from(PCI_EXT_CAP_ID_ACS) | (1 << 16);
        cfg[0x140..0x144].copy_from_slice(&hdr1.to_le_bytes());
        // acs_ctrl at 0x146: RR | CR | UF = 0x001c
        cfg[0x146..0x148].copy_from_slice(&0x001cu16.to_le_bytes());

        assert_eq!(
            parse_acs_from_config_space(&cfg),
            AcsState::Redirecting { acs_ctrl: 0x001c }
        );

        // Clear P2P redirect bits -> Disabled
        cfg[0x146..0x148].copy_from_slice(&0x0000u16.to_le_bytes());
        assert_eq!(
            parse_acs_from_config_space(&cfg),
            AcsState::Disabled { acs_ctrl: 0x0000 }
        );
    }

    #[test]
    fn parses_rebar_extended_capability() {
        // Short buffer (non-root 256-byte read) -> UnknownPermissionDenied
        assert_eq!(
            parse_rebar_cap_from_config_space(&[0u8; 256]),
            RebarCapability::UnknownPermissionDenied
        );

        // Extended config space with only AER (0x0001), no ReBAR (0x0015) -> Absent (e.g. Pascal)
        let mut cfg = vec![0u8; 4096];
        let hdr0: u32 = 0x0001 | (1 << 16);
        cfg[0x100..0x104].copy_from_slice(&hdr0.to_le_bytes());
        assert_eq!(
            parse_rebar_cap_from_config_space(&cfg),
            RebarCapability::Absent
        );

        // Chain Physical Resizable BAR (0x0015) at 0x200 -> Present
        let hdr0_chained: u32 = 0x0001 | (1 << 16) | (0x200 << 20);
        cfg[0x100..0x104].copy_from_slice(&hdr0_chained.to_le_bytes());
        let hdr1: u32 = u32::from(PCI_EXT_CAP_ID_REBAR) | (1 << 16);
        cfg[0x200..0x204].copy_from_slice(&hdr1.to_le_bytes());
        assert_eq!(
            parse_rebar_cap_from_config_space(&cfg),
            RebarCapability::Present
        );
    }

    #[test]
    fn detects_integrated_vs_discrete_gpus() {
        assert!(is_integrated_gpu(&[], Some(0), Some("Unknown")));
        assert!(!is_integrated_gpu(
            &["0000:00:01.0".to_string()],
            Some(8),
            Some("8.0 GT/s PCIe")
        ));
        assert!(!is_integrated_gpu(&[], None, None));
    }
}
