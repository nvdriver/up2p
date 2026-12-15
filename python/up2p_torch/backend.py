"""ctypes bindings to libup2p.so and a PyTorch-compatible multi-vendor ProcessGroup helper."""

from __future__ import annotations

import array
import ctypes
import json
import os
from pathlib import Path
from typing import Any, Sequence

UP2P_OK = 0

BACKEND_AUTO = 0
BACKEND_VULKAN = 1
BACKEND_CUDA = 2
BACKEND_ROCM = 3
BACKEND_LEVEL_ZERO = 4
BACKEND_MOCK = 5

DTYPE_F32 = 0
DTYPE_F64 = 1
DTYPE_I32 = 2
DTYPE_U8 = 3

OP_SUM = 0
OP_MIN = 1
OP_MAX = 2


class Up2pError(RuntimeError):
    """Error raised when a libup2p C ABI call fails."""


class _Up2pDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_uint32),
        ("vendor_id", ctypes.c_uint16),
        ("device_id", ctypes.c_uint16),
        ("numa_node", ctypes.c_int32),
        ("rebar_enabled", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
        ("vram_bar_bytes", ctypes.c_uint64),
        ("bdf", ctypes.c_char * 32),
        ("driver", ctypes.c_char * 32),
    ]


def _default_lib_candidates() -> list[Path]:
    env_path = os.environ.get("UP2P_LIB_PATH")
    candidates: list[Path] = []
    if env_path:
        candidates.append(Path(env_path))
    repo_root = Path(__file__).resolve().parents[2]
    candidates.extend(
        [
            repo_root / "target" / "release" / "libup2p.so",
            repo_root / "target" / "debug" / "libup2p.so",
            Path("/usr/local/lib/libup2p.so"),
            Path("/usr/lib/libup2p.so"),
        ]
    )
    return candidates


def load_libup2p(lib_path: str | os.PathLike[str] | None = None) -> ctypes.CDLL:
    """Loads libup2p.so and configures ctypes function signatures."""
    if lib_path is not None:
        lib = ctypes.CDLL(str(lib_path))
    else:
        lib = None
        for cand in _default_lib_candidates():
            if cand.exists():
                lib = ctypes.CDLL(str(cand))
                break
        if lib is None:
            lib = ctypes.CDLL("libup2p.so")

    lib.up2p_last_error.restype = ctypes.c_char_p
    lib.up2p_last_error.argtypes = []

    lib.up2p_comm_create.restype = ctypes.c_int32
    lib.up2p_comm_create.argtypes = [
        ctypes.c_uint32,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
    ]

    lib.up2p_comm_destroy.restype = None
    lib.up2p_comm_destroy.argtypes = [ctypes.c_void_p]

    lib.up2p_comm_world_size.restype = ctypes.c_size_t
    lib.up2p_comm_world_size.argtypes = [ctypes.c_void_p]

    lib.up2p_comm_device_info.restype = ctypes.c_int32
    lib.up2p_comm_device_info.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_Up2pDeviceInfo),
    ]

    lib.up2p_alloc_vram.restype = ctypes.c_int32
    lib.up2p_alloc_vram.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
    ]

    lib.up2p_free_vram.restype = ctypes.c_int32
    lib.up2p_free_vram.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64]

    lib.up2p_write_host.restype = ctypes.c_int32
    lib.up2p_write_host.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]

    lib.up2p_read_host.restype = ctypes.c_int32
    lib.up2p_read_host.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]

    lib.up2p_send_recv.restype = ctypes.c_int32
    lib.up2p_send_recv.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]

    lib.up2p_broadcast.restype = ctypes.c_int32
    lib.up2p_broadcast.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.c_uint64,
    ]

    lib.up2p_all_gather.restype = ctypes.c_int32
    lib.up2p_all_gather.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.c_uint64,
    ]

    lib.up2p_all_reduce.restype = ctypes.c_int32
    lib.up2p_all_reduce.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]

    lib.up2p_topology_json.restype = ctypes.c_int32
    lib.up2p_topology_json.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    return lib


def topology_json(lib_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Returns the live Linux PCIe GPU topology discovered by libup2p."""
    lib = load_libup2p(lib_path)
    req = ctypes.c_size_t(0)
    lib.up2p_topology_json(None, 0, ctypes.byref(req))
    buf = ctypes.create_string_buffer(max(req.value, 1))
    rc = lib.up2p_topology_json(buf, len(buf), ctypes.byref(req))
    if rc != UP2P_OK:
        msg = (lib.up2p_last_error() or b"unknown error").decode("utf-8", errors="replace")
        raise Up2pError(f"up2p_topology_json failed ({rc}): {msg}")
    return json.loads(buf.value.decode("utf-8"))


class Up2pCommunicator:
    """High-level Python wrapper over an opaque `Up2pComm*` handle."""

    def __init__(
        self,
        backend: int = BACKEND_AUTO,
        mock_gpu_count: int = 3,
        lib_path: str | os.PathLike[str] | None = None,
    ) -> None:
        self._lib = load_libup2p(lib_path)
        self._handle = ctypes.c_void_p()
        rc = self._lib.up2p_comm_create(backend, mock_gpu_count, ctypes.byref(self._handle))
        self._check(rc, "up2p_comm_create")

    def _check(self, rc: int, fn: str) -> None:
        if rc != UP2P_OK:
            msg = (self._lib.up2p_last_error() or b"unknown error").decode("utf-8", errors="replace")
            raise Up2pError(f"{fn} failed ({rc}): {msg}")

    @property
    def world_size(self) -> int:
        return int(self._lib.up2p_comm_world_size(self._handle))

    def device_info(self, rank: int) -> dict[str, Any]:
        info = _Up2pDeviceInfo()
        self._check(self._lib.up2p_comm_device_info(self._handle, rank, ctypes.byref(info)), "device_info")
        return {
            "index": info.index,
            "vendor_id": f"0x{info.vendor_id:04x}",
            "device_id": f"0x{info.device_id:04x}",
            "numa_node": info.numa_node,
            "rebar_enabled": bool(info.rebar_enabled),
            "vram_bar_bytes": info.vram_bar_bytes,
            "bdf": info.bdf.decode("utf-8", errors="replace"),
            "driver": info.driver.decode("utf-8", errors="replace"),
        }

    def alloc_vram(self, rank: int, size_bytes: int) -> int:
        buf_id = ctypes.c_uint64(0)
        self._check(self._lib.up2p_alloc_vram(self._handle, rank, size_bytes, ctypes.byref(buf_id)), "alloc_vram")
        return int(buf_id.value)

    def free_vram(self, rank: int, buf_id: int) -> None:
        self._check(self._lib.up2p_free_vram(self._handle, rank, buf_id), "free_vram")

    def write_host(self, rank: int, buf_id: int, data: bytes | bytearray | memoryview, offset: int = 0) -> None:
        raw = bytes(data)
        self._check(self._lib.up2p_write_host(self._handle, rank, buf_id, offset, raw, len(raw)), "write_host")

    def read_host(self, rank: int, buf_id: int, length: int, offset: int = 0) -> bytes:
        out = ctypes.create_string_buffer(length)
        self._check(self._lib.up2p_read_host(self._handle, rank, buf_id, offset, out, length), "read_host")
        return out.raw

    def broadcast(self, root_rank: int, buf_ids: Sequence[int], length: int) -> None:
        arr = (ctypes.c_uint64 * len(buf_ids))(*buf_ids)
        self._check(self._lib.up2p_broadcast(self._handle, root_rank, arr, len(buf_ids), length), "broadcast")

    def all_reduce(self, buf_ids: Sequence[int], num_elements: int, dtype: int = DTYPE_F32, op: int = OP_SUM) -> None:
        arr = (ctypes.c_uint64 * len(buf_ids))(*buf_ids)
        self._check(
            self._lib.up2p_all_reduce(self._handle, arr, len(buf_ids), num_elements, dtype, op),
            "all_reduce",
        )

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.up2p_comm_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> "Up2pCommunicator":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Up2pProcessGroup:
    """Drop-in mixed-vendor collective runner for PyTorch tensors (and array.array/bytes in tests).

    Accepts a sequence of tensors (one per GPU rank — e.g. mixed NVIDIA CUDA + AMD ROCm +
    Intel XPU tensors) and executes GPU-resident Ring AllReduce / Broadcast via `libup2p.so`.
    """

    def __init__(self, comm: Up2pCommunicator) -> None:
        self.comm = comm

    def all_reduce_f32_arrays(self, shards: Sequence[array.array], op: int = OP_SUM) -> list[array.array]:
        """Executes Ring AllReduce over `array.array('f')` shards (zero PyTorch dependency for CI)."""
        n = len(shards)
        if n != self.comm.world_size:
            raise ValueError(f"expected {self.comm.world_size} shards, got {n}")
        num_elems = len(shards[0])
        byte_len = num_elems * 4
        bufs = [self.comm.alloc_vram(r, byte_len) for r in range(n)]
        try:
            for r, arr in enumerate(shards):
                self.comm.write_host(r, bufs[r], arr.tobytes())
            self.comm.all_reduce(bufs, num_elems, DTYPE_F32, op)
            results = []
            for r in range(n):
                out = array.array("f")
                out.frombytes(self.comm.read_host(r, bufs[r], byte_len))
                results.append(out)
            return results
        finally:
            for r, b in enumerate(bufs):
                self.comm.free_vram(r, b)

    def all_reduce_tensors(self, tensors: Sequence[Any], op: int = OP_SUM) -> None:
        """In-place Ring AllReduce across a list of PyTorch `torch.Tensor` objects (mixed vendors)."""
        import torch  # Imported lazily so pure-Python environments work without torch.

        n = len(tensors)
        if n != self.comm.world_size:
            raise ValueError(f"expected {self.comm.world_size} tensors, got {n}")
        dtype_map = {
            torch.float32: (DTYPE_F32, 4),
            torch.float64: (DTYPE_F64, 8),
            torch.int32: (DTYPE_I32, 4),
            torch.uint8: (DTYPE_U8, 1),
        }
        dt_key = tensors[0].dtype
        if dt_key not in dtype_map:
            raise ValueError(f"unsupported tensor dtype for up2p: {dt_key}")
        up2p_dtype, elem_bytes = dtype_map[dt_key]
        num_elems = tensors[0].numel()
        byte_len = num_elems * elem_bytes

        bufs = [self.comm.alloc_vram(r, byte_len) for r in range(n)]
        try:
            for r, t in enumerate(tensors):
                cpu_bytes = t.detach().contiguous().cpu().numpy().tobytes()
                self.comm.write_host(r, bufs[r], cpu_bytes)
            self.comm.all_reduce(bufs, num_elems, up2p_dtype, op)
            for r, t in enumerate(tensors):
                raw = self.comm.read_host(r, bufs[r], byte_len)
                updated = torch.frombuffer(bytearray(raw), dtype=dt_key).reshape(t.shape)
                t.copy_(updated.to(t.device))
        finally:
            for r, b in enumerate(bufs):
                self.comm.free_vram(r, b)
