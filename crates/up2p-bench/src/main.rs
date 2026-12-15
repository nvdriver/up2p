//! `up2p`: CLI topology inspector, P2P transfer planner, and cross-vendor GPU benchmark.

use std::env;
use std::process::ExitCode;
use std::time::Instant;

use up2p_backends::mock::MockBackend;
use up2p_collectives::{Communicator, DataType, ReduceOp};
use up2p_core::{GpuBackend, SystemTopology, TransferPlan};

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
    bench [OPTIONS]       Run cross-vendor Ring AllReduce benchmark
        --mock            Use the in-memory multi-vendor simulated fabric (default in Phase 1)
        --gpus <N>        Number of simulated GPUs (default: 3 -> NVIDIA + AMD + Intel)
        --bytes <SIZE>    Tensor size in bytes (default: 4194304 = 4 MiB)
        --iters <N>       Benchmark iterations (default: 10)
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
        println!(
            "{:<4} {:<13} {:<8} {:<12} {:<18} {:<14} {:<6} {:<7} {:<16}",
            g.index,
            g.bdf,
            g.vendor.to_string(),
            g.driver.as_deref().unwrap_or("-"),
            link,
            bar_str,
            if g.rebar_enabled { "yes" } else { "no" },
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

fn cmd_bench(args: &[String]) -> up2p_core::Result<()> {
    let mut gpus: usize = 3;
    let mut bytes: usize = 4 * 1024 * 1024;
    let mut iters: usize = 10;
    let mut use_mock = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mock" => use_mock = true,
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

    if !use_mock {
        return Err(up2p_core::Up2pError::Unsupported(
            "Hardware backends (Vulkan/CUDA/ROCm/Level Zero) are scheduled for Phase 2; pass --mock."
                .to_string(),
        ));
    }
    if gpus == 0 || bytes < 4 || iters == 0 {
        return Err(up2p_core::Up2pError::InvalidArgument(
            "--gpus >= 1, --bytes >= 4, --iters >= 1 required".to_string(),
        ));
    }

    let num_elems = bytes / 4;
    let aligned_bytes = (num_elems * 4) as u64;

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
