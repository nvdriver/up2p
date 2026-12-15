<p align="center">
  <img src="docs/assets/up2p-hero.jpg" alt="up2p — Universal Cross-Vendor GPU P2P over Linux dma-buf" width="100%" />
</p>

# up2p — Clean-Room Rust Universal Cross-Vendor GPU P2P

`up2p` is a clean-room, vendor-neutral Rust runtime and collective communication library for **direct GPU-to-GPU VRAM sharing and peer-to-peer transfers across NVIDIA, AMD, and Intel GPUs on Linux** — built on mainline Linux **`dma-buf`**, **`pci-p2pdma`**, and **`sync_file` (`dma_fence`)**.

Instead of bouncing tensors through host system RAM (`GPU A -> Host RAM -> GPU B`) or relying on vendor-locked P2P silos, `up2p` enables direct posted PCIe BAR writes across mixed-vendor and mixed-generation GPUs (e.g., NVIDIA via [`nvdriver`](https://github.com/nvdriver/nvdriver) + AMD via `amdgpu` + Intel Arc/Max via `xe`).

## Workspace Layout

| Crate | Purpose |
|---|---|
| [`crates/up2p-core`](crates/up2p-core) | Zero-dependency Rust core: read-only Linux `sysfs` PCIe topology scanner (BAR/ReBAR, IOMMU, NUMA, switch proximity, PCIe Extended Config Space ACS check), P2P transfer planner, safe `OwnedFd` Linux `dma-buf` & `sync_file` wrappers, and vendor-neutral device/backend traits. |
| [`crates/up2p-backends`](crates/up2p-backends) | Vendor runtime adapters & probes (`vulkan`, `cuda` / `nvdriver`, `rocm` / `amdgpu`, `level-zero` / `xe`) plus a full in-memory multi-vendor `mock` fabric for offline testing & CI. |
| [`crates/up2p-collectives`](crates/up2p-collectives) | Clean-room Rust multi-vendor collectives (`send_recv`, `broadcast`, `all_gather`, GPU-resident Ring `all_reduce`) using posted P2P writes and locality-aware ring ordering. |
| [`crates/up2p-ffi`](crates/up2p-ffi) | C ABI shared/static library (`libup2p.so` / `libup2p.a`) + [`include/up2p.h`](include/up2p.h) for C/C++, Python/PyTorch ([`python/up2p_torch`](python/up2p_torch)), and `llama.cpp`/GGML ([`adapters/ggml/up2p_ggml.h`](adapters/ggml/up2p_ggml.h)). |
| [`crates/up2p-bench`](crates/up2p-bench) | The `up2p` CLI (`inspect`, `plan`, `backends`, `bench --mock/--vulkan/--cuda/--rocm/--level-zero`) for auditing PCIe topology/ReBAR/ACS and benchmarking cross-vendor P2P collectives. |

## Quick Start

```sh
cargo build --release
./target/release/up2p inspect
./target/release/up2p plan
./target/release/up2p backends
./target/release/up2p bench --mock --gpus 3 --bytes 4194304 --iters 10
```

Run the full test suite:

```sh
cargo test --workspace
```

## Architecture & Roadmap

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full design RFC, including:

- **Phase 1 (Implemented):** `up2p-core` PCIe/BAR/ReBAR/IOMMU/NUMA/ACS discovery, transfer planner, Linux `dma-buf` + `sync_file` uAPI wrappers, multi-vendor Ring collectives, `mock` fabric, and `up2p` CLI.
- **Phase 2 (Implemented):**
  - Cross-vendor **Vulkan** (`VK_EXT_external_memory_dma_buf` + `VK_KHR_external_semaphore_fd` + embedded clean-room **SPIR-V 1.0 compute shaders** for 100% GPU-resident Ring AllReduce) (`up2p bench --vulkan`).
  - Native **CUDA / `nvdriver`** (`libcuda.so.1` + `NV_RS_UVM_EXPORT_DMABUF` + `cuMemGetHandleForAddressRange`) (`up2p bench --cuda`).
  - Native **AMD ROCm / HIP** (`libamdhip64.so` + `hsa_amd_portable_export_dmabuf`) (`up2p bench --rocm`).
  - Native **Intel Level Zero / `xe`** (`libze_loader.so.1` + `ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF`) (`up2p bench --level-zero`).
- **Phase 3 (Implemented):**
  - C ABI shared/static library (`libup2p.so` + [`include/up2p.h`](include/up2p.h)).
  - Python / PyTorch adapter ([`python/up2p_torch`](python/up2p_torch)) with `Up2pCommunicator` and `Up2pProcessGroup`.
  - `llama.cpp` / GGML header-only cross-backend tensor copy & AllReduce adapter ([`adapters/ggml/up2p_ggml.h`](adapters/ggml/up2p_ggml.h)).

## Companion Kernel Work (`nvdriver`)

Upstream Linux `amdgpu` and Intel `xe` already support dynamic TTM `dma-buf` P2P (`allow_peer2peer` + `move_notify`). On the NVIDIA side, [`nvdriver/nvdriver`](https://github.com/nvdriver/nvdriver) already provides unlocked Resizable BAR1 by default, native BAR1 `dma-buf` export (`NV_ESC_EXPORT_TO_DMABUF_FD`), and external `sg_table` → GPU MMU PTE ingestion (`0x0071`). Tracking dynamic `allow_peer2peer` + `move_notify` symmetry in `nvdriver` lets all three vendors interoperate over standard Linux `dma-buf` with zero out-of-tree patches to `amdgpu` or `xe`.

## License

MIT — see [`LICENSE`](LICENSE).
