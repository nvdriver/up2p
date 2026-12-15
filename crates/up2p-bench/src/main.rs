//! `up2p`: CLI topology inspector, P2P transfer planner, and cross-vendor GPU benchmark.

use std::env;
use std::process::ExitCode;
use std::time::Instant;

use up2p_backends::cuda::CudaBackend;
use up2p_backends::level_zero::LevelZeroBackend;
use up2p_backends::mock::MockBackend;
use up2p_backends::rocm::RocmBackend;
use up2p_backends::vulkan::VulkanBackend;
use up2p_collectives::{Communicator, DataType, ReduceOp};
use up2p_core::{GpuBackend, RebarCapability, ReduceParams, SystemTopology, TransferPlan};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("help");

    let res = match cmd {
        "inspect" => cmd_inspect(&args[1..]),
        "plan" => cmd_plan(),
        "backends" => cmd_backends(),
        "bench" => cmd_bench(&args[1..]),
        "help" | "-h" | "--help" => {
            print_usage();
            Ok(())
        }
        other => {
            eprintln!("Unknown subcommand: {other}\n");
            print_usage();
            return ExitCode::FAILURE;
        }
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn print_usage() {
    println!(
        "\
up2p - Clean-room Rust Universal Cross-Vendor GPU P2P Tool

USAGE:
    up2p <COMMAND> [OPTIONS]

COMMANDS:
    inspect [--json]      Discover all NVIDIA/AMD/Intel GPUs, BAR/ReBAR, IOMMU, NUMA, and ACS
    plan                  Compute pairwise P2P transfer modes, chunk sizes, and optimal ring order
    backends              Probe available Vulkan, CUDA/nvdriver, ROCm, Level Zero, and Mock backends
    bench [OPTIONS]       Run cross-vendor Ring AllReduce & P2P benchmark
        --mock            Use the in-memory multi-vendor simulated fabric (default)
        --vulkan          Use live Vulkan VK_EXT_external_memory_dma_buf + SPIR-V reduce GPUs
        --cuda            Use live CUDA / nvdriver backend (+ CUDA->Vulkan dma-buf interop test)
        --rocm            Use live AMD ROCm / HIP + HSA dma-buf backend
        --level-zero      Use live Intel Level Zero / xe dma-buf backend
        --gpus <N>        Number of simulated GPUs in --mock mode (default: 3)
        --bytes <SIZE>    Tensor size in bytes (default: 4194304 = 4 MiB)
        --iters <N>       Benchmark iterations (default: 10)
        --include-igpu    Include integrated GPUs in --vulkan multi-GPU runs (skipped by default)
    help                  Show this message"
    );
}

fn cmd_inspect(args: &[String]) -> up2p_core::Result<()> {
    let json = args.iter().any(|a| a == "--json");
    let topo = SystemTopology::discover()?;

    if json {
        print!("{}", topo.to_json());
        return Ok(());
    }

    println!(
        "up2p PCIe GPU Topology (IOMMU: {})",
        if topo.iommu_active {
            "active"
        } else {
            "inactive/unknown"
        }
    );
    println!("{}", "=".repeat(96));

    if topo.gpus.is_empty() {
        println!("No PCI display/3D controller GPUs found under /sys/bus/pci/devices.");
        return Ok(());
    }

    println!(
        "{:<4} {:<13} {:<8} {:<12} {:<18} {:<14} {:<6} {:<7} {:<16}",
        "IDX", "BDF", "VENDOR", "DRIVER", "LINK", "VRAM BAR", "ReBAR", "NUMA", "RENDER NODE"
    );
    println!("{}", "-".repeat(96));

    for g in &topo.gpus {
        let link = match (&g.link_speed, g.link_width) {
            (Some(spd), Some(w)) => format!("{} x{w}", spd.replace(" PCIe", "")),
            (Some(spd), None) => spd.clone(),
            _ => "-".to_string(),
        };
        let bar_str = format_bytes(g.vram_bar_bytes);
        let rebar_str = if g.is_integrated {
            "igpu"
        } else if g.rebar_enabled {
            "yes"
        } else if g.rebar_capability == RebarCapability::Absent {
            "n/a"
        } else {
            "no"
        };
        println!(
            "{:<4} {:<13} {:<8} {:<12} {:<18} {:<14} {:<6} {:<7} {:<16}",
            g.index,
            g.bdf,
            g.vendor.to_string(),
            g.driver.as_deref().unwrap_or("-"),
            link,
            bar_str,
            rebar_str,
            g.numa_node,
            g.render_node.as_deref().unwrap_or("-")
        );
    }

    if topo.gpus.len() > 1 {
        println!("\nPairwise PCIe Proximity & ACS Status:");
        for i in 0..topo.gpus.len() {
            for j in (i + 1)..topo.gpus.len() {
                let a = &topo.gpus[i];
                let b = &topo.gpus[j];
                if a.is_integrated || b.is_integrated {
                    println!(
                        "  GPU {} ({} {}) <-> GPU {} ({} {}): host memory [integrated GPU]",
                        a.index, a.vendor, a.bdf, b.index, b.vendor, b.bdf
                    );
                    continue;
                }
                let prox = topo.proximity(a, b);
                let blockers = topo.acs_blocking_bridges(a, b);
                let acs_note = if blockers.is_empty() {
                    "ACS ok/unrestricted".to_string()
                } else {
                    format!("ACS redirect on {}", blockers.join(", "))
                };
                println!(
                    "  GPU {} ({} {}) <-> GPU {} ({} {}): {} [{}]",
                    a.index, a.vendor, a.bdf, b.index, b.vendor, b.bdf, prox, acs_note
                );
            }
        }
    }

    Ok(())
}

fn cmd_plan() -> up2p_core::Result<()> {
    let topo = SystemTopology::discover()?;
    let plan = TransferPlan::build(&topo);

    if topo.gpus.is_empty() {
        println!("No GPUs detected to plan transfers for.");
        return Ok(());
    }

    let ring_labels: Vec<String> = plan
        .ring_order
        .iter()
        .map(|&idx| {
            let g = &topo.gpus[idx];
            format!("GPU{idx}({}:{})", g.vendor, g.bdf)
        })
        .collect();
    println!(
        "Recommended Locality Ring:\n  {}\n",
        ring_labels.join(" -> ")
    );

    println!(
        "{:<10} {:<12} {:<26} {:<12} {:<10}",
        "PAIR", "CROSS-VEND", "TRANSPORT MODE", "CHUNK", "EST GB/s"
    );
    println!("{}", "-".repeat(76));
    for p in &plan.pairs {
        if p.src_index == p.dst_index {
            continue;
        }
        println!(
            "{:<10} {:<12} {:<26} {:<12} {:<10.2}",
            format!("{} -> {}", p.src_index, p.dst_index),
            if p.cross_vendor { "yes" } else { "no" },
            p.mode.to_string(),
            format_bytes(p.chunk_bytes),
            p.estimated_gbps
        );
    }

    if !plan.system_advisories.is_empty() {
        println!("\nAdvisories:");
        for adv in &plan.system_advisories {
            println!("  - {adv}");
        }
    }
    Ok(())
}

fn cmd_backends() -> up2p_core::Result<()> {
    let topo = SystemTopology::discover()?;
    let probes = up2p_backends::probe_all(&topo);

    println!(
        "{:<12} {:<10} {:<12} {:<6} NOTES",
        "BACKEND", "DETECTED", "IMPLEMENTED", "GPUS"
    );
    println!("{}", "-".repeat(88));
    for p in probes {
        println!(
            "{:<12} {:<10} {:<12} {:<6} {}",
            p.kind.to_string(),
            if p.runtime_detected { "yes" } else { "no" },
            if p.implemented { "yes" } else { "planned" },
            p.matching_gpus,
            p.notes
        );
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BenchMode {
    Mock,
    Vulkan,
    Cuda,
    Rocm,
    LevelZero,
}

fn cmd_bench(args: &[String]) -> up2p_core::Result<()> {
    let mut gpus: usize = 3;
    let mut bytes: usize = 4 * 1024 * 1024;
    let mut iters: usize = 10;
    let mut include_igpu = false;
    let mut mode = BenchMode::Mock;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mock" => mode = BenchMode::Mock,
            "--vulkan" => mode = BenchMode::Vulkan,
            "--cuda" => mode = BenchMode::Cuda,
            "--rocm" => mode = BenchMode::Rocm,
            "--level-zero" => mode = BenchMode::LevelZero,
            "--include-igpu" => include_igpu = true,
            "--gpus" => {
                i += 1;
                gpus = args
                    .get(i)
                    .ok_or_else(|| {
                        up2p_core::Up2pError::InvalidArgument("--gpus needs a value".into())
                    })?
                    .parse()
                    .map_err(|_| {
                        up2p_core::Up2pError::InvalidArgument("invalid --gpus value".into())
                    })?;
            }
            "--bytes" => {
                i += 1;
                bytes = args
                    .get(i)
                    .ok_or_else(|| {
                        up2p_core::Up2pError::InvalidArgument("--bytes needs a value".into())
                    })?
                    .parse()
                    .map_err(|_| {
                        up2p_core::Up2pError::InvalidArgument("invalid --bytes value".into())
                    })?;
            }
            "--iters" => {
                i += 1;
                iters = args
                    .get(i)
                    .ok_or_else(|| {
                        up2p_core::Up2pError::InvalidArgument("--iters needs a value".into())
                    })?
                    .parse()
                    .map_err(|_| {
                        up2p_core::Up2pError::InvalidArgument("invalid --iters value".into())
                    })?;
            }
            other => {
                return Err(up2p_core::Up2pError::InvalidArgument(format!(
                    "unknown bench flag: {other}"
                )));
            }
        }
        i += 1;
    }

    if bytes < 4 || iters == 0 || (mode == BenchMode::Mock && gpus == 0) {
        return Err(up2p_core::Up2pError::InvalidArgument(
            "--gpus >= 1, --bytes >= 4, --iters >= 1 required".to_string(),
        ));
    }

    let num_elems = bytes / 4;
    let aligned_bytes = (num_elems * 4) as u64;

    match mode {
        BenchMode::Vulkan => {
            return run_vulkan_bench(num_elems, aligned_bytes, iters, include_igpu)
        }
        BenchMode::Cuda => return run_cuda_bench(num_elems, aligned_bytes, iters),
        BenchMode::Rocm => {
            let backend = RocmBackend::new()?;
            return run_native_backend_smoke(
                "ROCm / HIP",
                &backend,
                num_elems,
                aligned_bytes,
                iters,
            );
        }
        BenchMode::LevelZero => {
            let backend = LevelZeroBackend::new()?;
            return run_native_backend_smoke(
                "Intel Level Zero",
                &backend,
                num_elems,
                aligned_bytes,
                iters,
            );
        }
        BenchMode::Mock => {}
    }

    let backend = MockBackend::heterogeneous(gpus);
    let devices = backend.discover_devices()?;
    let comm = Communicator::new(devices.clone())?;

    let mut bufs = Vec::with_capacity(gpus);
    for (rank, dev) in devices.iter().enumerate() {
        let buf = dev.alloc_vram(aligned_bytes)?;
        let val = ((rank + 1) as f32).to_le_bytes();
        let mut init = Vec::with_capacity(aligned_bytes as usize);
        for _ in 0..num_elems {
            init.extend_from_slice(&val);
        }
        dev.write_host(buf, 0, &init)?;
        bufs.push(buf);
    }

    // Warmup iteration
    comm.all_reduce(&bufs, num_elems, DataType::F32, ReduceOp::Sum)?;
    backend.fabric().reset_counters();

    let t0 = Instant::now();
    for _ in 0..iters {
        comm.all_reduce(&bufs, num_elems, DataType::F32, ReduceOp::Sum)?;
    }
    let elapsed = t0.elapsed();

    let secs = elapsed.as_secs_f64().max(1e-9);
    let alg_bw = (aligned_bytes as f64 * iters as f64) / secs / 1e9;
    let bus_factor = if gpus > 1 {
        2.0 * (gpus as f64 - 1.0) / (gpus as f64)
    } else {
        0.0
    };
    let bus_bw = alg_bw * bus_factor;

    let vendors: Vec<String> = devices
        .iter()
        .map(|d| {
            format!(
                "{}({})",
                d.info().vendor,
                d.info().driver.as_deref().unwrap_or("-")
            )
        })
        .collect();

    println!("up2p Ring AllReduce Benchmark (mock fabric)");
    println!("  Ring       : {}", vendors.join(" -> "));
    println!(
        "  Tensor     : {} ({} f32 elements)",
        format_bytes(aligned_bytes),
        num_elems
    );
    println!("  Iterations : {iters}");
    println!(
        "  Elapsed    : {:.2} ms ({:.2} ms/iter)",
        secs * 1e3,
        secs * 1e3 / iters as f64
    );
    println!("  AlgBW      : {:.2} GB/s", alg_bw);
    println!("  BusBW      : {:.2} GB/s", bus_bw);
    println!(
        "  P2P Ops    : {} posted writes ({} transferred)",
        backend.fabric().p2p_write_count(),
        format_bytes(backend.fabric().p2p_bytes_transferred())
    );

    Ok(())
}

fn run_vulkan_bench(
    num_elems: usize,
    aligned_bytes: u64,
    iters: usize,
    include_igpu: bool,
) -> up2p_core::Result<()> {
    let backend = VulkanBackend::new()?;
    let mut devices = backend.discover_devices()?;
    if devices.is_empty() {
        return Err(up2p_core::Up2pError::Unsupported(
            "No Vulkan GPUs advertising VK_EXT_external_memory_dma_buf found.".to_string(),
        ));
    }

    if !include_igpu && devices.iter().any(|d| !d.info().is_integrated) {
        let skipped: Vec<String> = devices
            .iter()
            .filter(|d| d.info().is_integrated)
            .map(|d| format!("{}({})", d.info().vendor, d.info().bdf))
            .collect();
        if !skipped.is_empty() {
            println!(
                "Skipping integrated GPU(s): {} (pass --include-igpu to include)",
                skipped.join(", ")
            );
            devices.retain(|d| !d.info().is_integrated);
        }
    }

    let gpus = devices.len();
    let comm = Communicator::new(devices.clone())?;
    let mut bufs = Vec::with_capacity(gpus);
    for (rank, dev) in devices.iter().enumerate() {
        let buf = dev.alloc_vram(aligned_bytes)?;
        let val = ((rank + 1) as f32).to_le_bytes();
        let mut init = Vec::with_capacity(aligned_bytes as usize);
        for _ in 0..num_elems {
            init.extend_from_slice(&val);
        }
        dev.write_host(buf, 0, &init)?;
        bufs.push(buf);
    }

    let vendors: Vec<String> = devices
        .iter()
        .map(|d| format!("{}({})", d.info().vendor, d.info().bdf))
        .collect();

    if gpus == 1 {
        // Single-GPU smoke: verify real dma-buf export -> peer import -> posted copy + GPU SPIR-V reduce.
        let dst = devices[0].alloc_vram(aligned_bytes)?;
        let exported = devices[0].export_buffer(dst)?;
        let peer_map = devices[0].import_peer_buffer(&exported)?;
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = devices[0].copy_to_peer(bufs[0], 0, peer_map, 0, aligned_bytes, None)?;
        }
        devices[0].synchronize()?;
        let elapsed = t0.elapsed();

        let mut check = vec![0u8; aligned_bytes as usize];
        devices[0].read_host(dst, 0, &mut check)?;
        let expected = 1.0f32.to_le_bytes();
        let copy_verified = check.as_chunks::<4>().0.iter().all(|c| *c == expected);

        // Now verify GPU-resident SPIR-V compute reduction (`dst += bufs[0]` -> 2.0f32) at a non-zero offset!
        let slice_elems = num_elems.min(4096);
        let offset_elems = usize::from(num_elems > slice_elems);
        let reduce_tok = devices[0].reduce_in_place(
            ReduceParams {
                dst,
                dst_offset: (offset_elems * 4) as u64,
                src: bufs[0],
                src_offset: (offset_elems * 4) as u64,
                num_elements: slice_elems,
                dtype: DataType::F32,
                op: ReduceOp::Sum,
            },
            None,
        )?;
        devices[0].synchronize()?;
        let mut rcheck = vec![0u8; slice_elems * 4];
        devices[0].read_host(dst, (offset_elems * 4) as u64, &mut rcheck)?;
        let exp2 = 2.0f32.to_le_bytes();
        let reduce_verified =
            reduce_tok.is_some() && rcheck.as_chunks::<4>().0.iter().all(|c| *c == exp2);

        devices[0].unmap_peer_buffer(peer_map)?;
        devices[0].free_vram(dst)?;
        devices[0].free_vram(bufs[0])?;

        if !copy_verified {
            return Err(up2p_core::Up2pError::Backend(
                "Vulkan dma-buf loopback verification mismatch".to_string(),
            ));
        }
        if !reduce_verified {
            return Err(up2p_core::Up2pError::Backend(
                "Vulkan SPIR-V GPU reduce_in_place verification mismatch".to_string(),
            ));
        }

        let secs = elapsed.as_secs_f64().max(1e-9);
        let bw = (aligned_bytes as f64 * iters as f64) / secs / 1e9;
        println!("up2p Vulkan dma-buf + SPIR-V Compute Smoke Benchmark (1 GPU)");
        println!("  Device     : {}", vendors[0]);
        println!("  Buffer     : {}", format_bytes(aligned_bytes));
        println!("  Iterations : {iters}");
        println!(
            "  Elapsed    : {:.2} ms ({:.2} ms/iter)",
            secs * 1e3,
            secs * 1e3 / iters as f64
        );
        println!("  Bandwidth  : {:.2} GB/s", bw);
        println!("  DMA-BUF    : PASS (byte-exact)");
        println!("  SPIR-V Sum : PASS (GPU-resident, offset={offset_elems}, count={slice_elems})");
        return Ok(());
    }

    // Multi-GPU Ring AllReduce over live Vulkan dma-buf P2P.
    comm.all_reduce(&bufs, num_elems, DataType::F32, ReduceOp::Sum)?;
    let t0 = Instant::now();
    for _ in 0..iters {
        comm.all_reduce(&bufs, num_elems, DataType::F32, ReduceOp::Sum)?;
    }
    let elapsed = t0.elapsed();

    for (dev, &buf) in devices.iter().zip(bufs.iter()) {
        let _ = dev.free_vram(buf);
    }

    let secs = elapsed.as_secs_f64().max(1e-9);
    let alg_bw = (aligned_bytes as f64 * iters as f64) / secs / 1e9;
    let bus_bw = alg_bw * (2.0 * (gpus as f64 - 1.0) / (gpus as f64));

    println!("up2p Ring AllReduce Benchmark (Vulkan dma-buf P2P)");
    println!("  Ring       : {}", vendors.join(" -> "));
    println!(
        "  Tensor     : {} ({} f32 elements)",
        format_bytes(aligned_bytes),
        num_elems
    );
    println!("  Iterations : {iters}");
    println!(
        "  Elapsed    : {:.2} ms ({:.2} ms/iter)",
        secs * 1e3,
        secs * 1e3 / iters as f64
    );
    println!("  AlgBW      : {:.2} GB/s", alg_bw);
    println!("  BusBW      : {:.2} GB/s", bus_bw);
    Ok(())
}

fn run_cuda_bench(num_elems: usize, aligned_bytes: u64, iters: usize) -> up2p_core::Result<()> {
    let backend = CudaBackend::new()?;
    let devices = backend.discover_devices()?;
    if devices.is_empty() {
        return Err(up2p_core::Up2pError::Unsupported(
            "No CUDA GPUs found via libcuda.so.1.".to_string(),
        ));
    }

    let dev = &devices[0];
    let buf = dev.alloc_vram(aligned_bytes)?;
    let pattern: Vec<u8> = (0..aligned_bytes as usize)
        .map(|i| ((i * 131 + 7) & 0xff) as u8)
        .collect();

    let t0 = Instant::now();
    for _ in 0..iters {
        dev.write_host(buf, 0, &pattern)?;
    }
    dev.synchronize()?;
    let htod_elapsed = t0.elapsed();

    let mut readback = vec![0u8; aligned_bytes as usize];
    dev.read_host(buf, 0, &mut readback)?;
    if readback != pattern {
        let _ = dev.free_vram(buf);
        return Err(up2p_core::Up2pError::Backend(
            "CUDA HtoD/DtoH readback verification mismatch".to_string(),
        ));
    }

    let htod_gbps =
        (aligned_bytes as f64 * iters as f64) / htod_elapsed.as_secs_f64().max(1e-9) / 1e9;
    println!("up2p CUDA / nvdriver Smoke Benchmark");
    println!(
        "  Device     : {}({}, driver={})",
        dev.info().vendor,
        dev.info().bdf,
        dev.info().driver.as_deref().unwrap_or("-")
    );
    println!(
        "  Buffer     : {} ({} f32 elements)",
        format_bytes(aligned_bytes),
        num_elems
    );
    println!(
        "  HtoD BW    : {:.2} GB/s ({iters} iters, readback PASS)",
        htod_gbps
    );

    // Attempt live dma-buf export (NV_RS_UVM_EXPORT_DMABUF on nvdriver, or cuMemGetHandleForAddressRange on stock).
    match dev.export_buffer(buf) {
        Ok(exported) => {
            println!("  DMA-BUF Exp: PASS (fd exported from CUDA VRAM)");
            // If Vulkan is available, verify cross-API CUDA -> Vulkan dma-buf import!
            if let Ok(vk_backend) = VulkanBackend::new() {
                if let Ok(vk_devs) = vk_backend.discover_devices() {
                    if let Some(vk_dev) = vk_devs.first() {
                        match vk_dev.import_peer_buffer(&exported) {
                            Ok(peer_map) => {
                                let vk_src = vk_dev.alloc_vram(aligned_bytes)?;
                                let _ = vk_dev.copy_to_peer(
                                    vk_src,
                                    0,
                                    peer_map,
                                    0,
                                    aligned_bytes,
                                    None,
                                )?;
                                vk_dev.synchronize()?;
                                vk_dev.unmap_peer_buffer(peer_map)?;
                                vk_dev.free_vram(vk_src)?;
                                println!(
                                    "  CUDA->VK   : PASS (zero-copy dma-buf import & posted write)"
                                );
                            }
                            Err(e) => {
                                println!("  CUDA->VK   : skipped ({e})");
                            }
                        }
                    }
                }
            }
        }
        Err(e) => {
            println!("  DMA-BUF Exp: unavailable on current driver ({e})");
        }
    }

    dev.free_vram(buf)?;
    Ok(())
}

fn run_native_backend_smoke(
    label: &str,
    backend: &dyn GpuBackend,
    num_elems: usize,
    aligned_bytes: u64,
    iters: usize,
) -> up2p_core::Result<()> {
    let devices = backend.discover_devices()?;
    if devices.is_empty() {
        return Err(up2p_core::Up2pError::Unsupported(format!(
            "No {label} devices discovered."
        )));
    }
    let dev = &devices[0];
    let buf = dev.alloc_vram(aligned_bytes)?;
    let pattern: Vec<u8> = (0..aligned_bytes as usize)
        .map(|i| ((i * 73 + 11) & 0xff) as u8)
        .collect();

    let t0 = Instant::now();
    for _ in 0..iters {
        dev.write_host(buf, 0, &pattern)?;
    }
    dev.synchronize()?;
    let htod_elapsed = t0.elapsed();

    let mut readback = vec![0u8; aligned_bytes as usize];
    dev.read_host(buf, 0, &mut readback)?;
    if readback != pattern {
        let _ = dev.free_vram(buf);
        return Err(up2p_core::Up2pError::Backend(format!(
            "{label} HtoD/DtoH readback verification mismatch"
        )));
    }
    let htod_gbps =
        (aligned_bytes as f64 * iters as f64) / htod_elapsed.as_secs_f64().max(1e-9) / 1e9;
    println!("up2p {label} Smoke Benchmark");
    println!(
        "  Device     : {}({}, driver={})",
        dev.info().vendor,
        dev.info().bdf,
        dev.info().driver.as_deref().unwrap_or("-")
    );
    println!(
        "  Buffer     : {} ({} f32 elements)",
        format_bytes(aligned_bytes),
        num_elems
    );
    println!(
        "  HtoD BW    : {:.2} GB/s ({iters} iters, readback PASS)",
        htod_gbps
    );
    match dev.export_buffer(buf) {
        Ok(_) => println!("  DMA-BUF Exp: PASS"),
        Err(e) => println!("  DMA-BUF Exp: unavailable ({e})"),
    }
    dev.free_vram(buf)?;
    Ok(())
}

fn format_bytes(bytes: u64) -> String {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;
    const KIB: u64 = 1024;
    if bytes >= GIB {
        format!("{:.1} GiB", bytes as f64 / GIB as f64)
    } else if bytes >= MIB {
        format!("{:.1} MiB", bytes as f64 / MIB as f64)
    } else if bytes >= KIB {
        format!("{:.1} KiB", bytes as f64 / KIB as f64)
    } else {
        format!("{bytes} B")
    }
}
