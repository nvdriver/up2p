//! Safe wrappers around Linux `sync_file` (`<linux/sync_file.h>`) file descriptors.
//!
//! `sync_file` wraps one or more kernel `dma_fence` objects and is the vendor-neutral
//! synchronization primitive shared by Vulkan (`VK_KHR_external_semaphore_fd`), DRM/KMS,
//! `dma-buf` (`DMA_BUF_IOCTL_EXPORT_SYNC_FILE` / `IMPORT_SYNC_FILE`), `nvdriver`,
//! `amdgpu`, and Intel `xe`.

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::time::Duration;

use crate::error::{Result, Up2pError};

const SYNC_IOC_MAGIC: u32 = b'>' as u32;

const fn ioc(dir: u32, ty: u32, nr: u32, size: usize) -> u64 {
    ((dir as u64) << 30) | (((size as u64) & 0x3fff) << 16) | ((ty as u64) << 8) | (nr as u64)
}

const fn iow(ty: u32, nr: u32, size: usize) -> u64 {
    ioc(1, ty, nr, size)
}

const fn iowr(ty: u32, nr: u32, size: usize) -> u64 {
    ioc(3, ty, nr, size)
}

/// `SYNC_IOC_MERGE` (`_IOWR('>', 3, struct sync_merge_data)`).
pub const SYNC_IOC_MERGE: u64 = iowr(SYNC_IOC_MAGIC, 3, std::mem::size_of::<SyncMergeData>());
/// `SYNC_IOC_FILE_INFO` (`_IOWR('>', 4, struct sync_file_info)`).
pub const SYNC_IOC_FILE_INFO: u64 = iowr(SYNC_IOC_MAGIC, 4, std::mem::size_of::<SyncFileInfoRaw>());
/// `SYNC_IOC_SET_DEADLINE` (`_IOW('>', 5, struct sync_set_deadline)`).
pub const SYNC_IOC_SET_DEADLINE: u64 =
    iow(SYNC_IOC_MAGIC, 5, std::mem::size_of::<SyncSetDeadline>());

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct SyncMergeData {
    name: [u8; 32],
    fd2: i32,
    fence: i32,
    flags: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct SyncFenceInfoRaw {
    obj_name: [u8; 32],
    driver_name: [u8; 32],
    status: i32,
    flags: u32,
    timestamp_ns: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct SyncFileInfoRaw {
    name: [u8; 32],
    status: i32,
    flags: u32,
    num_fences: u32,
    pad: u32,
    sync_fence_info: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct SyncSetDeadline {
    deadline_ns: u64,
    pad: u64,
}

/// Decoded metadata for one fence inside a `sync_file`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FenceInfo {
    pub obj_name: String,
    pub driver_name: String,
    /// `0` = active, `1` = signaled, `< 0` = error errno.
    pub status: i32,
    pub flags: u32,
    pub timestamp_ns: u64,
}

/// Decoded metadata for a Linux `sync_file`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyncFileInfo {
    pub name: String,
    /// `0` = active, `1` = signaled, `< 0` = error errno.
    pub status: i32,
    pub flags: u32,
    pub fences: Vec<FenceInfo>,
}

/// Owned Linux `sync_file` descriptor wrapping one or more kernel `dma_fence` objects.
#[derive(Debug)]
pub struct SyncFileFd {
    fd: OwnedFd,
}

impl SyncFileFd {
    /// Wraps an already-open `sync_file` descriptor.
    pub fn from_owned_fd(fd: OwnedFd) -> Self {
        Self { fd }
    }

    /// Returns the underlying raw file descriptor.
    pub fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    /// Consumes the wrapper and returns the inner `OwnedFd`.
    pub fn into_owned_fd(self) -> OwnedFd {
        self.fd
    }

    /// Duplicates the underlying descriptor (`F_DUPFD_CLOEXEC`).
    pub fn try_clone(&self) -> Result<Self> {
        Ok(Self {
            fd: self.fd.try_clone()?,
        })
    }

    /// Waits on the CPU until all fences in this `sync_file` signal, or until `timeout` elapses.
    ///
    /// Pass `None` to wait indefinitely. Returns `Ok(true)` if signaled, `Ok(false)` on timeout.
    #[cfg(target_os = "linux")]
    pub fn wait(&self, timeout: Option<Duration>) -> Result<bool> {
        let timeout_ms: i32 = match timeout {
            None => -1,
            Some(d) => i32::try_from(d.as_millis()).unwrap_or(i32::MAX),
        };
        let mut pfd = PollFd {
            fd: self.fd.as_raw_fd(),
            events: POLLIN,
            revents: 0,
        };
        loop {
            // SAFETY: `pfd` points to a valid single-element `pollfd` struct.
            let rc = unsafe { poll(&mut pfd as *mut PollFd, 1, timeout_ms) };
            if rc > 0 {
                if (pfd.revents & POLLERR) != 0 || (pfd.revents & POLLNVAL) != 0 {
                    return Err(Up2pError::Io(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "sync_file poll returned POLLERR/POLLNVAL",
                    )));
                }
                return Ok(true);
            }
            if rc == 0 {
                return Ok(false);
            }
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(Up2pError::Io(err));
        }
    }

    /// Non-Linux stub.
    #[cfg(not(target_os = "linux"))]
    pub fn wait(&self, _timeout: Option<Duration>) -> Result<bool> {
        Err(Up2pError::Unsupported(
            "sync_file requires Linux".to_string(),
        ))
    }

    /// Merges `self` and `other` into a new `sync_file` that signals once both complete.
    #[cfg(target_os = "linux")]
    pub fn merge(&self, name: &str, other: &SyncFileFd) -> Result<SyncFileFd> {
        let mut req = SyncMergeData {
            name: encode_c_name(name),
            fd2: other.as_raw_fd(),
            fence: -1,
            flags: 0,
            pad: 0,
        };
        // SAFETY: `SYNC_IOC_MERGE` takes a pointer to `SyncMergeData` and returns a new owned fd in `req.fence`.
        let rc = unsafe { ioctl(self.as_raw_fd(), SYNC_IOC_MERGE as usize, &mut req) };
        if rc < 0 {
            return Err(Up2pError::Io(io::Error::last_os_error()));
        }
        if req.fence < 0 {
            return Err(Up2pError::Io(io::Error::other(
                "SYNC_IOC_MERGE returned invalid fd",
            )));
        }
        // SAFETY: The kernel just allocated and returned ownership of `req.fence`.
        let owned = unsafe { OwnedFd::from_raw_fd(req.fence) };
        Ok(SyncFileFd::from_owned_fd(owned))
    }

    /// Queries fence status and driver metadata via `SYNC_IOC_FILE_INFO`.
    #[cfg(target_os = "linux")]
    pub fn info(&self) -> Result<SyncFileInfo> {
        let mut raw = SyncFileInfoRaw {
            name: [0u8; 32],
            status: 0,
            flags: 0,
            num_fences: 0,
            pad: 0,
            sync_fence_info: 0,
        };
        // SAFETY: First call with `num_fences = 0` queries the fence count.
        let rc = unsafe { ioctl(self.as_raw_fd(), SYNC_IOC_FILE_INFO as usize, &mut raw) };
        if rc < 0 {
            return Err(Up2pError::Io(io::Error::last_os_error()));
        }

        let count = raw.num_fences as usize;
        let mut fences_raw = vec![
            SyncFenceInfoRaw {
                obj_name: [0u8; 32],
                driver_name: [0u8; 32],
                status: 0,
                flags: 0,
                timestamp_ns: 0,
            };
            count
        ];

        if count > 0 {
            raw.sync_fence_info = fences_raw.as_mut_ptr() as u64;
            // SAFETY: `fences_raw` holds `raw.num_fences` elements for the duration of the ioctl.
            let rc2 = unsafe { ioctl(self.as_raw_fd(), SYNC_IOC_FILE_INFO as usize, &mut raw) };
            if rc2 < 0 {
                return Err(Up2pError::Io(io::Error::last_os_error()));
            }
        }

        let fences = fences_raw
            .into_iter()
            .take(raw.num_fences as usize)
            .map(|f| FenceInfo {
                obj_name: decode_c_name(&f.obj_name),
                driver_name: decode_c_name(&f.driver_name),
                status: f.status,
                flags: f.flags,
                timestamp_ns: f.timestamp_ns,
            })
            .collect();

        Ok(SyncFileInfo {
            name: decode_c_name(&raw.name),
            status: raw.status,
            flags: raw.flags,
            fences,
        })
    }

    /// Sets a `CLOCK_MONOTONIC` deadline hint on the underlying `dma_fence` (Linux 6.4+).
    #[cfg(target_os = "linux")]
    pub fn set_deadline_ns(&self, deadline_ns: u64) -> Result<()> {
        let req = SyncSetDeadline {
            deadline_ns,
            pad: 0,
        };
        // SAFETY: `SYNC_IOC_SET_DEADLINE` reads `SyncSetDeadline`.
        let rc = unsafe { ioctl(self.as_raw_fd(), SYNC_IOC_SET_DEADLINE as usize, &req) };
        if rc < 0 {
            return Err(Up2pError::Io(io::Error::last_os_error()));
        }
        Ok(())
    }
}

fn encode_c_name(name: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    let bytes = name.as_bytes();
    let len = bytes.len().min(31);
    out[..len].copy_from_slice(&bytes[..len]);
    out
}

fn decode_c_name(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

#[cfg(target_os = "linux")]
const POLLIN: i16 = 0x0001;
#[cfg(target_os = "linux")]
const POLLERR: i16 = 0x0008;
#[cfg(target_os = "linux")]
const POLLNVAL: i16 = 0x0020;

#[cfg(target_os = "linux")]
#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

#[cfg(target_os = "linux")]
extern "C" {
    fn ioctl(fd: i32, request: usize, ...) -> i32;
    fn poll(fds: *mut PollFd, nfds: u64, timeout: i32) -> i32;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_sync_ioctl_numbers_match_uapi() {
        assert_eq!(std::mem::size_of::<SyncMergeData>(), 48);
        assert_eq!(std::mem::size_of::<SyncFileInfoRaw>(), 56);
        assert_eq!(std::mem::size_of::<SyncSetDeadline>(), 16);
        assert_eq!(SYNC_IOC_MERGE, 0xC030_3E03);
        assert_eq!(SYNC_IOC_FILE_INFO, 0xC038_3E04);
        assert_eq!(SYNC_IOC_SET_DEADLINE, 0x4010_3E05);
    }

    #[test]
    fn c_name_roundtrip_truncates_safely() {
        let encoded = encode_c_name("this-is-a-very-long-fence-name-exceeding-32-bytes");
        assert_eq!(encoded[31], 0);
        let decoded = decode_c_name(&encoded);
        assert_eq!(decoded.len(), 31);
    }
}
