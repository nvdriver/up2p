# `up2p` Architecture & Design RFC

## 1. Goal

Provide a clean-room, vendor-neutral Rust stack enabling direct GPU-to-GPU VRAM sharing and collective communication across **NVIDIA**, **AMD**, and **Intel** GPUs on Linux without routing tensor transfers through host system RAM.

## 2. Core Technical Principle: Mainline Linux `dma-buf` + PCIe P2PDMA

Vendor-proprietary peer-to-peer protocols (NVIDIA `NV50_P2P` / NVLink, AMD xGMI, Intel Xe Link) do not interoperate across vendors. However, every discrete PCIe GPU exposes its VRAM via PCIe Base Address Registers (BARs) and can issue PCIe Memory Write / Read TLPs targeting another device's BAR bus addresses.

Linux already provides the vendor-neutral kernel substrate for this:

1. **Buffer Sharing (`dma-buf`):**
   - The **exporter** pins VRAM and exports a `dma-buf` file descriptor whose `map_dma_buf` callback fills an `sg_table` with PCIe BAR bus addresses (`dma_map_resource()` / `pci_p2pdma_map_sg()`).
   - The **importer** attaches with `allow_peer2peer = true` and a dynamic `move_notify` callback, then maps the resulting PCIe bus addresses directly into its own GPU MMU page tables.
2. **Synchronization (`dma_fence` / `sync_file`):**
   - Rather than spinning on the CPU, `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` and `DMA_BUF_IOCTL_IMPORT_SYNC_FILE` (plus `SYNC_IOC_MERGE`) pass kernel `dma_fence` objects across drivers so GPU B's copy/compute engine waits directly on GPU A's completion fence.
3. **Posted Writes Over Non-Posted Reads:**
   - On PCIe, **posted writes** (`GPU A` DMA-writing into `GPU B`'s mapped BAR) pipeline cleanly at near-wire rate, whereas non-posted peer reads suffer full round-trip PCIe latency stalls.
   - Therefore, every collective primitive in `up2p-collectives` (`send_recv`, `broadcast`, `all_gather`, Ring `all_reduce`) expresses transfers as **exporter = destination, importer = sender pushing via posted writes**.

## 3. Kernel Driver Interoperability Matrix

| Vendor | Linux Driver | Dynamic `dma-buf` P2P Status | Notes |
|---|---|---|---|
| **NVIDIA** | [`nvdriver`](https://github.com/nvdriver/nvdriver) (`nvidia_rs.ko`) | BAR1 ReBAR default-on + `NV_ESC_EXPORT_TO_DMABUF_FD` + external `sg_table` PTE mapping already present; dynamic `allow_peer2peer` + `move_notify` symmetry planned as standalone `nvdriver` PRs | Zero chipset/brand/VFIO P2P denylists |
| **NVIDIA** | Stock `nvidia-open` / `nvidia-drm` | Opt-in `dma-buf` export (`NVreg_EnableResizableBar` needed for full BAR1) | Stock drivers restrict P2P on consumer SKUs & chipsets |
| **AMD** | Upstream `amdgpu` | Dynamic TTM `dma-buf` P2P (`allow_peer2peer`, `move_notify`, `pci_p2pdma_distance`) | Requires exporter/importer to follow dynamic `dma-buf` contract |
| **Intel** | Upstream `xe` (Arc / Data Center Max) | Dynamic TTM `dma-buf` P2P | Preferred over legacy `i915`, which frequently migrates exports to system `TT` memory |

## 4. Layer Architecture

```text
+-----------------------------------------------------------------------+
|  ML / Inference Adapters (Phase 3)                                    |
|  - PyTorch c10d::Backend (ProcessGroup plugin)                        |
|  - llama.cpp / GGML cross-backend tensor copy hook                    |
+-----------------------------------------------------------------------+
|  up2p-collectives                                                     |
|  - Send/Recv, Broadcast, AllGather, Ring ReduceScatter + AllGather    |
|  - Posted-write-only peer transfers + locality-aware ring ordering    |
+-----------------------------------------------------------------------+
|  up2p-backends                                                        |
|  - Vulkan (VK_EXT_external_memory_dma_buf) — Phase 2 cross-vendor MVP |
|  - CUDA / nvdriver  |  ROCm / HIP  |  Intel Level Zero  |  Mock       |
+-----------------------------------------------------------------------+
|  up2p-core                                                            |
|  - sysfs PCIe topology, BAR/ReBAR, IOMMU, NUMA, ACS config parser     |
|  - TransferPlanner (Direct ReBAR vs Windowed BAR vs Host Staging)     |
|  - Linux dma-buf & sync_file OwnedFd wrappers (zero external deps)    |
+-----------------------------------------------------------------------+
|  Linux Kernel: dma-buf / pci-p2pdma / dma_fence / sync_file           |
+-----------------------------------------------------------------------+
```

## 5. Handling Real-World Hardware Constraints

- **Constrained 256 MiB BARs (ReBAR Disabled):** `TransferPlan` detects `vram_bar_bytes <= 256 MiB` and selects `TransportMode::WindowedBarP2pWrite` with bounded chunk sizes (4–16 MiB ring windows) so arbitrarily large tensors still transfer via direct P2P without exhausting the BAR aperture.
- **PCIe ACS (Access Control Services):** `topology.rs` walks the PCIe Extended Config Space (`0x100..0xfff`, Cap ID `0x000D`) on upstream bridges to detect `RR | CR | UF | EC` (`0x003c`) redirection and surfaces actionable diagnostics in `up2p inspect` and `up2p plan`.
- **Host-Staged Fallback:** If a motherboard root complex or IOMMU policy blocks direct P2P between two slots, `TransferPlan` classifies the pair for pinned host staging so heterogeneous training/inference continues reliably.

## 6. Roadmap

1. **Phase 1 — Foundation (Current):**
   - `up2p-core` (`sysfs` PCIe/ReBAR/ACS discovery, transfer planner, `dma-buf` + `sync_file` uAPI wrappers, traits)
   - `up2p-collectives` (Ring AllReduce, AllGather, Broadcast, Send/Recv verified across heterogeneous mock topologies)
   - `up2p-bench` (`up2p inspect / plan / backends / bench`)
2. **Phase 2 — Live Hardware Backends:**
   - Companion PRs in `nvdriver` for dynamic `dma-buf` P2P (`allow_peer2peer` + `move_notify` + `dma_resv` sync)
   - Vulkan cross-vendor backend (`VK_EXT_external_memory_dma_buf` + `VK_KHR_external_semaphore_fd`)
   - Native CUDA (`nvdriver`), ROCm/HIP (`amdgpu`), and Level Zero (`xe`) backends
   - Live multi-vendor PCIe bandwidth & correctness benchmarks
3. **Phase 3 — Framework Integration:**
   - PyTorch `c10d::Backend` Python/Rust extension (`torch.distributed` across mixed `cuda` + `rocm` + `xpu` ranks)
   - `llama.cpp` / GGML cross-backend buffer copy plugin
