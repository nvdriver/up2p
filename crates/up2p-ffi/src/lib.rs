//! C ABI (`libup2p.so` / `libup2p.a`) exposing `up2p` cross-vendor GPU P2P and
//! collectives to C, C++, Python/PyTorch, and `llama.cpp`/GGML.

use std::cell::RefCell;
use std::ffi::{c_char, c_void, CString};
use std::ptr;
use std::slice;
use std::sync::Arc;

use up2p_backends::cuda::CudaBackend;
use up2p_backends::level_zero::LevelZeroBackend;
use up2p_backends::mock::MockBackend;
use up2p_backends::rocm::RocmBackend;
use up2p_backends::vulkan::VulkanBackend;
use up2p_collectives::{Communicator, DataType, ReduceOp, TransferEndpoint};
use up2p_core::{BufferId, GpuBackend, GpuDevice, SystemTopology, Up2pError};

pub const UP2P_OK: i32 = 0;
pub const UP2P_ERR_INVALID_ARG: i32 = -1;
pub const UP2P_ERR_UNSUPPORTED: i32 = -2;
pub const UP2P_ERR_P2P_UNAVAILABLE: i32 = -3;
pub const UP2P_ERR_IO: i32 = -4;
pub const UP2P_ERR_BACKEND: i32 = -5;
pub const UP2P_ERR_TIMEOUT: i32 = -6;

pub const UP2P_BACKEND_AUTO: u32 = 0;
pub const UP2P_BACKEND_VULKAN: u32 = 1;
pub const UP2P_BACKEND_CUDA: u32 = 2;
pub const UP2P_BACKEND_ROCM: u32 = 3;
pub const UP2P_BACKEND_LEVEL_ZERO: u32 = 4;
pub const UP2P_BACKEND_MOCK: u32 = 5;

pub const UP2P_DTYPE_F32: u32 = 0;
pub const UP2P_DTYPE_F64: u32 = 1;
pub const UP2P_DTYPE_I32: u32 = 2;
pub const UP2P_DTYPE_U8: u32 = 3;

pub const UP2P_OP_SUM: u32 = 0;
pub const UP2P_OP_MIN: u32 = 1;
pub const UP2P_OP_MAX: u32 = 2;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(msg: &str) {
    let clean = msg.replace('\0', " ");
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = CString::new(clean).unwrap_or_else(|_| CString::new("error").unwrap());
    });
}

fn map_err(err: Up2pError) -> i32 {
    set_last_error(&err.to_string());
    match err {
        Up2pError::InvalidArgument(_) => UP2P_ERR_INVALID_ARG,
        Up2pError::Unsupported(_) => UP2P_ERR_UNSUPPORTED,
        Up2pError::P2pUnavailable { .. } => UP2P_ERR_P2P_UNAVAILABLE,
        Up2pError::Io(_) => UP2P_ERR_IO,
        Up2pError::Backend(_) => UP2P_ERR_BACKEND,
        Up2pError::Timeout(_) => UP2P_ERR_TIMEOUT,
    }
}

/// Opaque C handle to a multi-vendor `up2p` communicator.
pub struct Up2pComm {
    comm: Communicator,
    _keep_mock: Option<MockBackend>,
}

/// C-compatible device metadata struct (`include/up2p.h`).
#[repr(C)]
pub struct Up2pDeviceInfo {
    pub index: u32,
    pub vendor_id: u16,
    pub device_id: u16,
    pub numa_node: i32,
    pub rebar_enabled: u8,
    pub _pad: [u8; 3],
    pub vram_bar_bytes: u64,
    pub bdf: [u8; 32],
    pub driver: [u8; 32],
}

/// Returns a thread-local NUL-terminated string describing the most recent error.
#[no_mangle]
pub extern "C" fn up2p_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

/// Creates a communicator using the selected backend (`UP2P_BACKEND_*`).
///
/// For `UP2P_BACKEND_MOCK`, `mock_gpu_count` specifies how many heterogeneous simulated
/// GPUs (cycling NVIDIA/AMD/Intel) to spawn (defaults to 3 when `0`).
///
/// # Safety
/// `out_comm` must be a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn up2p_comm_create(
    backend_kind: u32,
    mock_gpu_count: usize,
    out_comm: *mut *mut Up2pComm,
) -> i32 {
    if out_comm.is_null() {
        set_last_error("out_comm must not be NULL");
        return UP2P_ERR_INVALID_ARG;
    }

    let (devices, keep_mock): (Vec<Arc<dyn GpuDevice>>, Option<MockBackend>) = match backend_kind {
        UP2P_BACKEND_AUTO | UP2P_BACKEND_VULKAN => {
            match VulkanBackend::new().and_then(|b| b.discover_devices()) {
                Ok(devs) => (devs, None),
                Err(e) => return map_err(e),
            }
        }
        UP2P_BACKEND_CUDA => match CudaBackend::new().and_then(|b| b.discover_devices()) {
            Ok(devs) => (devs, None),
            Err(e) => return map_err(e),
        },
        UP2P_BACKEND_ROCM => match RocmBackend::new().and_then(|b| b.discover_devices()) {
            Ok(devs) => (devs, None),
            Err(e) => return map_err(e),
        },
        UP2P_BACKEND_LEVEL_ZERO => match LevelZeroBackend::new().and_then(|b| b.discover_devices())
        {
            Ok(devs) => (devs, None),
            Err(e) => return map_err(e),
        },
        UP2P_BACKEND_MOCK => {
            let count = if mock_gpu_count == 0 {
                3
            } else {
                mock_gpu_count
            };
            let mock = MockBackend::heterogeneous(count);
            match mock.discover_devices() {
                Ok(devs) => (devs, Some(mock)),
                Err(e) => return map_err(e),
            }
        }
        _ => {
            set_last_error("unknown backend_kind");
            return UP2P_ERR_INVALID_ARG;
        }
    };

    let comm = match Communicator::new(devices) {
        Ok(c) => c,
        Err(e) => return map_err(e),
    };

    let boxed = Box::new(Up2pComm {
        comm,
        _keep_mock: keep_mock,
    });
    // SAFETY: Caller guaranteed `out_comm` is valid and writable.
    unsafe {
        *out_comm = Box::into_raw(boxed);
    }
    UP2P_OK
}

/// Destroys a communicator created by [`up2p_comm_create`].
///
/// # Safety
/// `comm` must be NULL or a live pointer returned by [`up2p_comm_create`].
#[no_mangle]
pub unsafe extern "C" fn up2p_comm_destroy(comm: *mut Up2pComm) {
    if !comm.is_null() {
        // SAFETY: `comm` was allocated via `Box::into_raw` in `up2p_comm_create`.
        unsafe {
            drop(Box::from_raw(comm));
        }
    }
}

/// Returns the number of GPUs (ranks) in `comm`, or `0` if `comm` is NULL.
///
/// # Safety
/// `comm` must be NULL or a valid `Up2pComm` pointer.
#[no_mangle]
pub unsafe extern "C" fn up2p_comm_world_size(comm: *const Up2pComm) -> usize {
    if comm.is_null() {
        return 0;
    }
    unsafe { (*comm).comm.world_size() }
}

/// Populates `out_info` with hardware metadata for `rank`.
///
/// # Safety
/// `comm` and `out_info` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn up2p_comm_device_info(
    comm: *const Up2pComm,
    rank: usize,
    out_info: *mut Up2pDeviceInfo,
) -> i32 {
    if comm.is_null() || out_info.is_null() {
        set_last_error("comm and out_info must not be NULL");
        return UP2P_ERR_INVALID_ARG;
    }
    let handle = unsafe { &*comm };
    let dev = match handle.comm.device(rank) {
        Ok(d) => d,
        Err(e) => return map_err(e),
    };
    let info = dev.info();
    let mut bdf = [0u8; 32];
    copy_cstr(&mut bdf, &info.bdf);
    let mut driver = [0u8; 32];
    copy_cstr(&mut driver, info.driver.as_deref().unwrap_or(""));

    unsafe {
        *out_info = Up2pDeviceInfo {
            index: info.index as u32,
            vendor_id: info.vendor.pci_id(),
            device_id: info.device_id,
            numa_node: info.numa_node,
            rebar_enabled: u8::from(info.rebar_enabled),
            _pad: [0; 3],
            vram_bar_bytes: info.vram_bar_bytes,
            bdf,
            driver,
        };
    }
    UP2P_OK
}

/// Allocates `size_bytes` of P2P-exportable VRAM on `rank`.
///
/// # Safety
/// `comm` and `out_buf_id` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn up2p_alloc_vram(
    comm: *mut Up2pComm,
    rank: usize,
    size_bytes: u64,
    out_buf_id: *mut u64,
) -> i32 {
    if comm.is_null() || out_buf_id.is_null() {
        set_last_error("comm and out_buf_id must not be NULL");
        return UP2P_ERR_INVALID_ARG;
    }
    let handle = unsafe { &*comm };
    let dev = match handle.comm.device(rank) {
        Ok(d) => d,
        Err(e) => return map_err(e),
    };
    match dev.alloc_vram(size_bytes) {
        Ok(id) => {
            unsafe { *out_buf_id = id.0 };
            UP2P_OK
        }
        Err(e) => map_err(e),
    }
}

/// Frees a VRAM allocation on `rank`.
///
/// # Safety
/// `comm` must be a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn up2p_free_vram(comm: *mut Up2pComm, rank: usize, buf_id: u64) -> i32 {
    if comm.is_null() {
        set_last_error("comm must not be NULL");
        return UP2P_ERR_INVALID_ARG;
    }
    let handle = unsafe { &*comm };
    let dev = match handle.comm.device(rank) {
        Ok(d) => d,
        Err(e) => return map_err(e),
    };
    match dev.free_vram(BufferId(buf_id)) {
        Ok(()) => UP2P_OK,
        Err(e) => map_err(e),
    }
}

/// Copies `len` bytes from host memory `src` into `rank`'s VRAM buffer `buf_id`.
///
/// # Safety
/// `comm` must be valid and `src` must point to at least `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn up2p_write_host(
    comm: *mut Up2pComm,
    rank: usize,
    buf_id: u64,
    offset: u64,
    src: *const c_void,
    len: usize,
) -> i32 {
    if comm.is_null() || (len > 0 && src.is_null()) {
        set_last_error("invalid NULL pointer in up2p_write_host");
        return UP2P_ERR_INVALID_ARG;
    }
    let handle = unsafe { &*comm };
    let dev = match handle.comm.device(rank) {
        Ok(d) => d,
        Err(e) => return map_err(e),
    };
    let bytes = if len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(src.cast::<u8>(), len) }
    };
    match dev.write_host(BufferId(buf_id), offset, bytes) {
        Ok(()) => UP2P_OK,
        Err(e) => map_err(e),
    }
}

/// Copies `len` bytes from `rank`'s VRAM buffer `buf_id` into host memory `dst`.
///
/// # Safety
/// `comm` must be valid and `dst` must point to at least `len` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn up2p_read_host(
    comm: *mut Up2pComm,
    rank: usize,
    buf_id: u64,
    offset: u64,
    dst: *mut c_void,
    len: usize,
) -> i32 {
    if comm.is_null() || (len > 0 && dst.is_null()) {
        set_last_error("invalid NULL pointer in up2p_read_host");
        return UP2P_ERR_INVALID_ARG;
    }
    let handle = unsafe { &*comm };
    let dev = match handle.comm.device(rank) {
        Ok(d) => d,
        Err(e) => return map_err(e),
    };
    let bytes = if len == 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(dst.cast::<u8>(), len) }
    };
    match dev.read_host(BufferId(buf_id), offset, bytes) {
        Ok(()) => UP2P_OK,
        Err(e) => map_err(e),
    }
}

/// Direct posted P2P write from `src_rank` to `dst_rank`.
///
/// # Safety
/// `comm` must be a valid pointer.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn up2p_send_recv(
    comm: *mut Up2pComm,
    src_rank: usize,
    src_buf: u64,
    src_off: u64,
    dst_rank: usize,
    dst_buf: u64,
    dst_off: u64,
    len: u64,
) -> i32 {
    if comm.is_null() {
        set_last_error("comm must not be NULL");
        return UP2P_ERR_INVALID_ARG;
    }
    let handle = unsafe { &*comm };
    match handle.comm.send_recv(
        TransferEndpoint {
            rank: src_rank,
            buf: BufferId(src_buf),
            offset: src_off,
        },
        TransferEndpoint {
            rank: dst_rank,
            buf: BufferId(dst_buf),
            offset: dst_off,
        },
        len,
    ) {
        Ok(()) => UP2P_OK,
        Err(e) => map_err(e),
    }
}

/// Pipelined ring broadcast of `len` bytes from `root_rank` to every rank in `comm`.
///
/// # Safety
/// `comm` must be valid and `buf_ids` must point to `num_ranks` elements.
#[no_mangle]
pub unsafe extern "C" fn up2p_broadcast(
    comm: *mut Up2pComm,
    root_rank: usize,
    buf_ids: *const u64,
    num_ranks: usize,
    len: u64,
) -> i32 {
    if comm.is_null() || buf_ids.is_null() {
        set_last_error("comm and buf_ids must not be NULL");
        return UP2P_ERR_INVALID_ARG;
    }
    let handle = unsafe { &*comm };
    let bufs: Vec<BufferId> = unsafe { slice::from_raw_parts(buf_ids, num_ranks) }
        .iter()
        .map(|&id| BufferId(id))
        .collect();
    match handle.comm.broadcast(root_rank, &bufs, len) {
        Ok(()) => UP2P_OK,
        Err(e) => map_err(e),
    }
}

/// Ring AllGather over `buf_ids[0..num_ranks]`.
///
/// # Safety
/// `comm` must be valid and `buf_ids` must point to `num_ranks` elements.
#[no_mangle]
pub unsafe extern "C" fn up2p_all_gather(
    comm: *mut Up2pComm,
    buf_ids: *const u64,
    num_ranks: usize,
    total_bytes: u64,
) -> i32 {
    if comm.is_null() || buf_ids.is_null() {
        set_last_error("comm and buf_ids must not be NULL");
        return UP2P_ERR_INVALID_ARG;
    }
    let handle = unsafe { &*comm };
    let bufs: Vec<BufferId> = unsafe { slice::from_raw_parts(buf_ids, num_ranks) }
        .iter()
        .map(|&id| BufferId(id))
        .collect();
    match handle.comm.all_gather(&bufs, total_bytes) {
        Ok(()) => UP2P_OK,
        Err(e) => map_err(e),
    }
}

/// Bandwidth-optimal GPU-resident Ring AllReduce across all ranks in `comm`.
///
/// # Safety
/// `comm` must be valid and `buf_ids` must point to `num_ranks` elements.
#[no_mangle]
pub unsafe extern "C" fn up2p_all_reduce(
    comm: *mut Up2pComm,
    buf_ids: *const u64,
    num_ranks: usize,
    num_elements: usize,
    dtype: u32,
    op: u32,
) -> i32 {
    if comm.is_null() || buf_ids.is_null() {
        set_last_error("comm and buf_ids must not be NULL");
        return UP2P_ERR_INVALID_ARG;
    }
    let dt = match dtype {
        UP2P_DTYPE_F32 => DataType::F32,
        UP2P_DTYPE_F64 => DataType::F64,
        UP2P_DTYPE_I32 => DataType::I32,
        UP2P_DTYPE_U8 => DataType::U8,
        _ => {
            set_last_error("invalid dtype");
            return UP2P_ERR_INVALID_ARG;
        }
    };
    let rop = match op {
        UP2P_OP_SUM => ReduceOp::Sum,
        UP2P_OP_MIN => ReduceOp::Min,
        UP2P_OP_MAX => ReduceOp::Max,
        _ => {
            set_last_error("invalid reduce op");
            return UP2P_ERR_INVALID_ARG;
        }
    };
    let handle = unsafe { &*comm };
    let bufs: Vec<BufferId> = unsafe { slice::from_raw_parts(buf_ids, num_ranks) }
        .iter()
        .map(|&id| BufferId(id))
        .collect();
    match handle.comm.all_reduce(&bufs, num_elements, dt, rop) {
        Ok(()) => UP2P_OK,
        Err(e) => map_err(e),
    }
}

/// Writes the discovered Linux PCIe GPU topology JSON into `buf` (NUL-terminated).
///
/// If `buf` is NULL or too small, sets `*out_required` to the required byte count (including NUL)
/// and returns `UP2P_ERR_INVALID_ARG`.
///
/// # Safety
/// `buf` (if non-null) must be writable for `buf_len` bytes; `out_required` (if non-null) must be writable.
#[no_mangle]
pub unsafe extern "C" fn up2p_topology_json(
    buf: *mut c_char,
    buf_len: usize,
    out_required: *mut usize,
) -> i32 {
    let topo = match SystemTopology::discover() {
        Ok(t) => t,
        Err(e) => return map_err(e),
    };
    let json = topo.to_json();
    let needed = json.len() + 1;
    if !out_required.is_null() {
        unsafe { *out_required = needed };
    }
    if buf.is_null() || buf_len < needed {
        set_last_error("buffer too small for topology JSON");
        return UP2P_ERR_INVALID_ARG;
    }
    unsafe {
        ptr::copy_nonoverlapping(json.as_ptr(), buf.cast::<u8>(), json.len());
        *buf.add(json.len()) = 0;
    }
    UP2P_OK
}

fn copy_cstr(dst: &mut [u8], src: &str) {
    let bytes = src.as_bytes();
    let len = bytes.len().min(dst.len().saturating_sub(1));
    dst[..len].copy_from_slice(&bytes[..len]);
    if !dst.is_empty() {
        dst[len] = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_abi_mock_all_reduce_roundtrip() {
        let mut comm: *mut Up2pComm = ptr::null_mut();
        assert_eq!(
            unsafe { up2p_comm_create(UP2P_BACKEND_MOCK, 3, &mut comm) },
            UP2P_OK
        );
        assert_eq!(unsafe { up2p_comm_world_size(comm) }, 3);

        let mut bufs = [0u64; 3];
        let elems = 64usize;
        let bytes = (elems * 4) as u64;
        for (rank, slot) in bufs.iter_mut().enumerate() {
            assert_eq!(unsafe { up2p_alloc_vram(comm, rank, bytes, slot) }, UP2P_OK);
            let vals = vec![(rank + 1) as f32; elems];
            assert_eq!(
                unsafe { up2p_write_host(comm, rank, *slot, 0, vals.as_ptr().cast(), elems * 4,) },
                UP2P_OK
            );
        }

        assert_eq!(
            unsafe { up2p_all_reduce(comm, bufs.as_ptr(), 3, elems, UP2P_DTYPE_F32, UP2P_OP_SUM,) },
            UP2P_OK
        );

        let mut out = vec![0.0f32; elems];
        for (rank, &buf) in bufs.iter().enumerate() {
            assert_eq!(
                unsafe { up2p_read_host(comm, rank, buf, 0, out.as_mut_ptr().cast(), elems * 4) },
                UP2P_OK
            );
            assert!(out.iter().all(|&v| (v - 6.0).abs() < 1e-5));
            assert_eq!(unsafe { up2p_free_vram(comm, rank, buf) }, UP2P_OK);
        }

        unsafe { up2p_comm_destroy(comm) };
    }
}
