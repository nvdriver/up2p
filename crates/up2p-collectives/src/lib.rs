//! Clean-room Rust multi-vendor GPU collective communication primitives.
//!
//! All peer transfers use **posted P2P writes** (`GpuDevice::copy_to_peer`) over
//! exported/imported buffers (`dma-buf` on Linux hardware, shared handles in mock mode),
//! allowing heterogeneous NVIDIA + AMD + Intel GPU groups to participate in the same
//! [`Communicator`].

use std::sync::Arc;

use up2p_core::{
    BufferId, ExportedMemory, GpuDevice, PeerMappingId, ReduceParams, Result, SyncToken, Up2pError,
};
pub use up2p_core::{DataType, ReduceOp};

/// A `(rank, buffer, byte_offset)` endpoint for point-to-point transfers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransferEndpoint {
    pub rank: usize,
    pub buf: BufferId,
    pub offset: u64,
}

/// Multi-vendor GPU collective communicator arranged in a logical ring.
pub struct Communicator {
    devices: Vec<Arc<dyn GpuDevice>>,
    chunk_bytes: u64,
}

impl Communicator {
    /// Creates a communicator over an ordered list of heterogeneous GPU devices.
    ///
    /// Pass devices ordered by [`up2p_core::TransferPlan::ring_order`] for best PCIe locality.
    pub fn new(devices: Vec<Arc<dyn GpuDevice>>) -> Result<Self> {
        if devices.is_empty() {
            return Err(Up2pError::InvalidArgument(
                "communicator requires at least one GPU device".to_string(),
            ));
        }
        Ok(Self {
            devices,
            chunk_bytes: up2p_core::planner::DEFAULT_DIRECT_CHUNK_BYTES,
        })
    }

    /// Overrides the maximum bytes per single `copy_to_peer` call (e.g. for windowed BAR cards).
    pub fn with_chunk_bytes(mut self, chunk_bytes: u64) -> Result<Self> {
        if chunk_bytes == 0 {
            return Err(Up2pError::InvalidArgument(
                "chunk_bytes must be > 0".to_string(),
            ));
        }
        self.chunk_bytes = chunk_bytes;
        Ok(self)
    }

    pub fn world_size(&self) -> usize {
        self.devices.len()
    }

    pub fn device(&self, rank: usize) -> Result<&Arc<dyn GpuDevice>> {
        self.devices.get(rank).ok_or_else(|| {
            Up2pError::InvalidArgument(format!(
                "rank {rank} out of bounds for world_size {}",
                self.devices.len()
            ))
        })
    }

    /// Direct point-to-point posted P2P write from `src` to `dst`.
    pub fn send_recv(&self, src: TransferEndpoint, dst: TransferEndpoint, len: u64) -> Result<()> {
        let src_dev = self.device(src.rank)?;
        let dst_dev = self.device(dst.rank)?;
        if len == 0 {
            return Ok(());
        }
        if src.rank == dst.rank {
            let mut tmp = vec![
                0u8;
                usize::try_from(len).map_err(|_| {
                    Up2pError::InvalidArgument("local copy length overflows usize".to_string())
                })?
            ];
            src_dev.read_host(src.buf, src.offset, &mut tmp)?;
            dst_dev.write_host(dst.buf, dst.offset, &tmp)?;
            return Ok(());
        }

        let exported = dst_dev.export_buffer(dst.buf)?;
        let peer_map = src_dev.import_peer_buffer(&exported)?;
        let copy_res = chunked_copy_to_peer(
            src_dev.as_ref(),
            src.buf,
            src.offset,
            peer_map,
            dst.offset,
            len,
            self.chunk_bytes,
            None,
        );
        let unmap_res = src_dev.unmap_peer_buffer(peer_map);
        copy_res?;
        unmap_res?;
        src_dev.synchronize()?;
        Ok(())
    }

    /// Pipelined ring broadcast of `len` bytes from `root_rank` to every rank in the communicator.
    pub fn broadcast(&self, root_rank: usize, bufs: &[BufferId], len: u64) -> Result<()> {
        self.validate_buf_slice(bufs)?;
        let _ = self.device(root_rank)?;
        let n = self.world_size();
        if n == 1 || len == 0 {
            return Ok(());
        }

        let ring_maps = RingPeerMappings::attach(&self.devices, bufs)?;

        // Forward around the ring starting at root_rank for (n - 1) hops.
        for step in 0..(n - 1) {
            let sender = (root_rank + step) % n;
            let _token = chunked_copy_to_peer(
                self.devices[sender].as_ref(),
                bufs[sender],
                0,
                ring_maps.next_peer_map[sender],
                0,
                len,
                self.chunk_bytes,
                None,
            )?;
            self.devices[sender].synchronize()?;
        }

        ring_maps.detach()?;
        Ok(())
    }

    /// Ring AllGather: each rank `r` starts with its own shard populated in `bufs[r]` at
    /// `chunk_byte_range(r, total_bytes, N)` and ends with all `N` shards identical across ranks.
    pub fn all_gather(&self, bufs: &[BufferId], total_bytes: u64) -> Result<()> {
        self.validate_buf_slice(bufs)?;
        let n = self.world_size();
        if n == 1 || total_bytes == 0 {
            return Ok(());
        }

        let total = usize::try_from(total_bytes)
            .map_err(|_| Up2pError::InvalidArgument("total_bytes overflows usize".to_string()))?;
        let ring_maps = RingPeerMappings::attach(&self.devices, bufs)?;

        for step in 0..(n - 1) {
            for (sender, &src_buf) in bufs.iter().enumerate() {
                let chunk_idx = (sender + n - step) % n;
                let (off, chunk_len) = partition_range(chunk_idx, total, n);
                if chunk_len == 0 {
                    continue;
                }
                chunked_copy_to_peer(
                    self.devices[sender].as_ref(),
                    src_buf,
                    off as u64,
                    ring_maps.next_peer_map[sender],
                    off as u64,
                    chunk_len as u64,
                    self.chunk_bytes,
                    None,
                )?;
            }
            for dev in &self.devices {
                dev.synchronize()?;
            }
        }

        ring_maps.detach()?;
        Ok(())
    }

    /// Bandwidth-optimal Ring ReduceScatter + Ring AllGather (`2 * (N - 1) / N` volume per rank).
    ///
    /// Reduces `num_elements` of type `dtype` in-place across all `bufs[0..N]` so every rank
    /// finishes with the identical globally reduced tensor.
    pub fn all_reduce(
        &self,
        bufs: &[BufferId],
        num_elements: usize,
        dtype: DataType,
        op: ReduceOp,
    ) -> Result<()> {
        self.validate_buf_slice(bufs)?;
        let n = self.world_size();
        if n == 1 || num_elements == 0 {
            return Ok(());
        }

        let elem_size = dtype.elem_size();
        let max_chunk_elems = num_elements.div_ceil(n);
        let scratch_bytes = (max_chunk_elems * elem_size) as u64;

        // Allocate one scratch receive buffer per rank for incoming reduce-scatter chunks.
        let mut scratch_bufs = Vec::with_capacity(n);
        for dev in &self.devices {
            scratch_bufs.push(dev.alloc_vram(scratch_bytes)?);
        }

        let run_res = self.run_ring_all_reduce(bufs, &scratch_bufs, num_elements, dtype, op);

        // Always free scratch buffers regardless of error.
        for (dev, &sb) in self.devices.iter().zip(scratch_bufs.iter()) {
            let _ = dev.free_vram(sb);
        }

        run_res
    }

    fn run_ring_all_reduce(
        &self,
        bufs: &[BufferId],
        scratch_bufs: &[BufferId],
        num_elements: usize,
        dtype: DataType,
        op: ReduceOp,
    ) -> Result<()> {
        let n = self.world_size();
        let elem_size = dtype.elem_size();

        let scratch_ring = RingPeerMappings::attach(&self.devices, scratch_bufs)?;
        let dst_ring = RingPeerMappings::attach(&self.devices, bufs)?;

        let mut incoming_host: Vec<u8> = Vec::new();
        let mut local_host: Vec<u8> = Vec::new();
        let mut ready_tokens: Vec<Option<SyncToken>> = (0..n).map(|_| None).collect();

        // Phase 1: Ring ReduceScatter (N - 1 steps).
        // After step (N - 2), rank `r` holds the fully reduced chunk `(r + 1) % n`.
        for step in 0..(n - 1) {
            let mut transfer_tokens: Vec<Option<SyncToken>> = (0..n).map(|_| None).collect();

            for (sender, &src_buf) in bufs.iter().enumerate() {
                let chunk_idx = (sender + n - step) % n;
                let (elem_off, elem_len) = partition_range(chunk_idx, num_elements, n);
                if elem_len == 0 {
                    continue;
                }
                let byte_off = (elem_off * elem_size) as u64;
                let byte_len = (elem_len * elem_size) as u64;
                let tok = chunked_copy_to_peer(
                    self.devices[sender].as_ref(),
                    src_buf,
                    byte_off,
                    scratch_ring.next_peer_map[sender],
                    0,
                    byte_len,
                    self.chunk_bytes,
                    ready_tokens[sender].take(),
                )?;
                let receiver = (sender + 1) % n;
                transfer_tokens[receiver] = Some(tok);
            }

            // Each receiver reduces its incoming scratch buffer into its own chunk in VRAM
            // (zero host round-trips when the backend implements `reduce_in_place`).
            for sender in 0..n {
                let receiver = (sender + 1) % n;
                let chunk_idx = (sender + n - step) % n;
                let (elem_off, elem_len) = partition_range(chunk_idx, num_elements, n);
                if elem_len == 0 {
                    continue;
                }
                let byte_off = (elem_off * elem_size) as u64;
                let byte_len = elem_len * elem_size;
                let recv_dev = &self.devices[receiver];

                let params = ReduceParams {
                    dst: bufs[receiver],
                    dst_offset: byte_off,
                    src: scratch_bufs[receiver],
                    src_offset: 0,
                    num_elements: elem_len,
                    dtype,
                    op,
                };
                if let Some(tok) =
                    recv_dev.reduce_in_place(params, transfer_tokens[receiver].as_ref())?
                {
                    ready_tokens[receiver] = Some(tok);
                } else {
                    // Fallback: synchronize sender + receiver and reduce via host staging.
                    self.devices[sender].synchronize()?;
                    recv_dev.synchronize()?;
                    if incoming_host.len() < byte_len {
                        incoming_host.resize(byte_len, 0);
                        local_host.resize(byte_len, 0);
                    }
                    recv_dev.read_host(
                        scratch_bufs[receiver],
                        0,
                        &mut incoming_host[..byte_len],
                    )?;
                    recv_dev.read_host(bufs[receiver], byte_off, &mut local_host[..byte_len])?;
                    reduce_in_place_host(
                        &mut local_host[..byte_len],
                        &incoming_host[..byte_len],
                        dtype,
                        op,
                    );
                    recv_dev.write_host(bufs[receiver], byte_off, &local_host[..byte_len])?;
                    ready_tokens[receiver] = Some(SyncToken::Immediate);
                }
            }
        }

        // Phase 2: Ring AllGather (N - 1 steps), pipelining SyncTokens along the ring.
        // Rank `r` starts holding fully reduced chunk `(r + 1) % n`.
        for step in 0..(n - 1) {
            let mut next_tokens: Vec<Option<SyncToken>> = (0..n).map(|_| None).collect();
            for (sender, &src_buf) in bufs.iter().enumerate() {
                let chunk_idx = (sender + 1 + n - step) % n;
                let (elem_off, elem_len) = partition_range(chunk_idx, num_elements, n);
                if elem_len == 0 {
                    continue;
                }
                let byte_off = (elem_off * elem_size) as u64;
                let byte_len = (elem_len * elem_size) as u64;
                let tok = chunked_copy_to_peer(
                    self.devices[sender].as_ref(),
                    src_buf,
                    byte_off,
                    dst_ring.next_peer_map[sender],
                    byte_off,
                    byte_len,
                    self.chunk_bytes,
                    ready_tokens[sender].take(),
                )?;
                let receiver = (sender + 1) % n;
                next_tokens[receiver] = Some(tok);
            }
            ready_tokens = next_tokens;
        }

        for dev in &self.devices {
            dev.synchronize()?;
        }

        scratch_ring.detach()?;
        dst_ring.detach()?;
        Ok(())
    }

    fn validate_buf_slice(&self, bufs: &[BufferId]) -> Result<()> {
        if bufs.len() != self.devices.len() {
            return Err(Up2pError::InvalidArgument(format!(
                "expected {} buffers (one per rank), got {}",
                self.devices.len(),
                bufs.len()
            )));
        }
        Ok(())
    }
}

/// Pre-exported / pre-imported ring peer mappings where rank `i` writes into rank `(i + 1) % n`.
struct RingPeerMappings<'a> {
    devices: &'a [Arc<dyn GpuDevice>],
    _exports: Vec<ExportedMemory>,
    next_peer_map: Vec<PeerMappingId>,
}

impl<'a> RingPeerMappings<'a> {
    fn attach(devices: &'a [Arc<dyn GpuDevice>], bufs: &[BufferId]) -> Result<Self> {
        let n = devices.len();
        let mut exports = Vec::with_capacity(n);
        for (dev, &buf) in devices.iter().zip(bufs.iter()) {
            exports.push(dev.export_buffer(buf)?);
        }
        let mut next_peer_map = Vec::with_capacity(n);
        for sender in 0..n {
            let next = (sender + 1) % n;
            match devices[sender].import_peer_buffer(&exports[next]) {
                Ok(m) => next_peer_map.push(m),
                Err(e) => {
                    for (idx, m) in next_peer_map.into_iter().enumerate() {
                        let _ = devices[idx].unmap_peer_buffer(m);
                    }
                    return Err(e);
                }
            }
        }
        Ok(Self {
            devices,
            _exports: exports,
            next_peer_map,
        })
    }

    fn detach(self) -> Result<()> {
        let mut first_err = None;
        for (sender, mapping) in self.next_peer_map.into_iter().enumerate() {
            if let Err(e) = self.devices[sender].unmap_peer_buffer(mapping) {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
        if let Some(err) = first_err {
            Err(err)
        } else {
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn chunked_copy_to_peer(
    src_dev: &dyn GpuDevice,
    src_buf: BufferId,
    src_offset: u64,
    dst_peer: PeerMappingId,
    dst_offset: u64,
    total_len: u64,
    chunk_bytes: u64,
    mut wait_on: Option<SyncToken>,
) -> Result<SyncToken> {
    let mut copied = 0u64;
    let mut last_token = SyncToken::Immediate;
    while copied < total_len {
        let step = (total_len - copied).min(chunk_bytes);
        last_token = src_dev.copy_to_peer(
            src_buf,
            src_offset + copied,
            dst_peer,
            dst_offset + copied,
            step,
            wait_on.as_ref(),
        )?;
        wait_on = None;
        copied += step;
    }
    Ok(last_token)
}

/// Balanced partitioning of `total` items into `n` contiguous slices.
pub fn partition_range(chunk_idx: usize, total: usize, n: usize) -> (usize, usize) {
    let base = total / n;
    let rem = total % n;
    let start = chunk_idx * base + chunk_idx.min(rem);
    let len = base + usize::from(chunk_idx < rem);
    (start, len)
}

fn reduce_in_place_host(dst: &mut [u8], src: &[u8], dtype: DataType, op: ReduceOp) {
    match dtype {
        DataType::F32 => {
            let (dst_chunks, _) = dst.as_chunks_mut::<4>();
            let (src_chunks, _) = src.as_chunks::<4>();
            for (d, s) in dst_chunks.iter_mut().zip(src_chunks.iter()) {
                let a = f32::from_le_bytes(*d);
                let b = f32::from_le_bytes(*s);
                let out = match op {
                    ReduceOp::Sum => a + b,
                    ReduceOp::Min => a.min(b),
                    ReduceOp::Max => a.max(b),
                };
                *d = out.to_le_bytes();
            }
        }
        DataType::F64 => {
            let (dst_chunks, _) = dst.as_chunks_mut::<8>();
            let (src_chunks, _) = src.as_chunks::<8>();
            for (d, s) in dst_chunks.iter_mut().zip(src_chunks.iter()) {
                let a = f64::from_le_bytes(*d);
                let b = f64::from_le_bytes(*s);
                let out = match op {
                    ReduceOp::Sum => a + b,
                    ReduceOp::Min => a.min(b),
                    ReduceOp::Max => a.max(b),
                };
                *d = out.to_le_bytes();
            }
        }
        DataType::I32 => {
            let (dst_chunks, _) = dst.as_chunks_mut::<4>();
            let (src_chunks, _) = src.as_chunks::<4>();
            for (d, s) in dst_chunks.iter_mut().zip(src_chunks.iter()) {
                let a = i32::from_le_bytes(*d);
                let b = i32::from_le_bytes(*s);
                let out = match op {
                    ReduceOp::Sum => a.wrapping_add(b),
                    ReduceOp::Min => a.min(b),
                    ReduceOp::Max => a.max(b),
                };
                *d = out.to_le_bytes();
            }
        }
        DataType::U8 => {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = match op {
                    ReduceOp::Sum => d.wrapping_add(s),
                    ReduceOp::Min => (*d).min(s),
                    ReduceOp::Max => (*d).max(s),
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use up2p_backends::mock::MockBackend;
    use up2p_core::{GpuBackend, GpuVendor};

    #[test]
    fn mixed_vendor_ring_all_reduce_f32_non_divisible() {
        // 3 GPUs: NVIDIA + AMD + Intel!
        let backend = MockBackend::heterogeneous(3);
        let devices = backend.discover_devices().unwrap();
        assert_eq!(devices[0].info().vendor, GpuVendor::Nvidia);
        assert_eq!(devices[1].info().vendor, GpuVendor::Amd);
        assert_eq!(devices[2].info().vendor, GpuVendor::Intel);

        let comm = Communicator::new(devices.clone())
            .unwrap()
            .with_chunk_bytes(1024)
            .unwrap();

        let num_elems = 1025; // Intentionally non-divisible by 3
        let byte_len = (num_elems * 4) as u64;
        let mut bufs = Vec::new();
        for (rank, dev) in devices.iter().enumerate() {
            let buf = dev.alloc_vram(byte_len).unwrap();
            let mut host = Vec::with_capacity(byte_len as usize);
            for i in 0..num_elems {
                let val = (i as f32) + ((rank + 1) as f32) * 10.0;
                host.extend_from_slice(&val.to_le_bytes());
            }
            dev.write_host(buf, 0, &host).unwrap();
            bufs.push(buf);
        }

        comm.all_reduce(&bufs, num_elems, DataType::F32, ReduceOp::Sum)
            .unwrap();

        assert!(backend.fabric().p2p_write_count() > 0);
        assert!(backend.fabric().gpu_reduce_count() > 0);
        // Verify all 3 vendors hold the exact same globally reduced tensor:
        // (i + 10) + (i + 20) + (i + 30) = 3*i + 60
        for (dev, &buf) in devices.iter().zip(bufs.iter()) {
            let mut out = vec![0u8; byte_len as usize];
            dev.read_host(buf, 0, &mut out).unwrap();
            for (i, chunk) in out.as_chunks::<4>().0.iter().enumerate() {
                let got = f32::from_le_bytes(*chunk);
                let expected = 3.0 * (i as f32) + 60.0;
                assert!(
                    (got - expected).abs() < 1e-4,
                    "mismatch at {i}: {got} != {expected}"
                );
            }
        }
    }

    #[test]
    fn mixed_vendor_broadcast_and_all_gather() {
        let backend = MockBackend::heterogeneous(4);
        let devices = backend.discover_devices().unwrap();
        let comm = Communicator::new(devices.clone()).unwrap();

        let len = 4096u64;
        let bufs: Vec<_> = devices.iter().map(|d| d.alloc_vram(len).unwrap()).collect();

        // Broadcast from rank 2 (Intel) to NVIDIA/AMD/NVIDIA.
        let pattern: Vec<u8> = (0..len as usize).map(|i| (i * 37 % 251) as u8).collect();
        devices[2].write_host(bufs[2], 0, &pattern).unwrap();
        comm.broadcast(2, &bufs, len).unwrap();

        for (dev, &buf) in devices.iter().zip(bufs.iter()) {
            let mut out = vec![0u8; len as usize];
            dev.read_host(buf, 0, &mut out).unwrap();
            assert_eq!(out, pattern);
        }

        // AllGather distinct shards across all 4 GPUs.
        for (rank, (dev, &buf)) in devices.iter().zip(bufs.iter()).enumerate() {
            let (off, shard_len) = partition_range(rank, len as usize, 4);
            let shard = vec![(rank + 1) as u8; shard_len];
            dev.write_host(buf, off as u64, &shard).unwrap();
        }
        comm.all_gather(&bufs, len).unwrap();

        let mut expected = Vec::with_capacity(len as usize);
        for rank in 0..4 {
            let (_, shard_len) = partition_range(rank, len as usize, 4);
            expected.extend(std::iter::repeat_n((rank + 1) as u8, shard_len));
        }
        for (dev, &buf) in devices.iter().zip(bufs.iter()) {
            let mut out = vec![0u8; len as usize];
            dev.read_host(buf, 0, &mut out).unwrap();
            assert_eq!(out, expected);
        }
    }
}
