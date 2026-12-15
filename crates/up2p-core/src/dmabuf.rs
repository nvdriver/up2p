//! Safe wrappers around Linux `dma-buf` (`<linux/dma-buf.h>`) file descriptors.
//!
//! `dma-buf` is the vendor-neutral Linux kernel abstraction for sharing GPU VRAM
//! allocations across `nvdriver` / `nvidia-drm`, `amdgpu`, and Intel `xe` / `i915`.

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::time::Duration;

use crate::error::{Result, Up2pError};
use crate::sync::SyncFileFd;

const DMA_BUF_BASE: u32 = b'b' as u32;

const fn ioc(dir: u32, ty: u32, nr: u32, size: usize) -> u64 {
    ((dir as u64) << 30) | (((size as u64) & 0x3fff) << 16) | ((ty as u64) << 8) | (nr as u64)
}

const fn iow(ty: u32, nr: u32, size: usize) -> u64 {
    ioc(1, ty, nr, size)
}

const fn iowr(ty: u32, nr: u32, size: usize) -> u64 {
    ioc(3, ty, nr, size)
}

/// `DMA_BUF_SYNC_READ`
pub const DMA_BUF_SYNC_READ: u64 = 1;
/// `DMA_BUF_SYNC_WRITE`
pub const DMA_BUF_SYNC_WRITE: u64 = 2;
/// `DMA_BUF_SYNC_RW`
pub const DMA_BUF_SYNC_RW: u64 = DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE;
/// `DMA_BUF_SYNC_START`
pub const DMA_BUF_SYNC_START: u64 = 0;
/// `DMA_BUF_SYNC_END`
pub const DMA_BUF_SYNC_END: u64 = 1 << 2;

/// `DMA_BUF_IOCTL_SYNC` (`_IOW('b', 0, struct dma_buf_sync)`).
pub const DMA_BUF_IOCTL_SYNC: u64 = iow(DMA_BUF_BASE, 0, std::mem::size_of::<DmaBufSync>());
/// `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` (`_IOWR('b', 2, struct dma_buf_export_sync_file)`).
pub const DMA_BUF_IOCTL_EXPORT_SYNC_FILE: u64 =
    iowr(DMA_BUF_BASE, 2, std::mem::size_of::<DmaBufExportSyncFile>());
/// `DMA_BUF_IOCTL_IMPORT_SYNC_FILE` (`_IOW('b', 3, struct dma_buf_import_sync_file)`).
pub const DMA_BUF_IOCTL_IMPORT_SYNC_FILE: u64 =
    iow(DMA_BUF_BASE, 3, std::mem::size_of::<DmaBufImportSyncFile>());

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct DmaBufSync {
    flags: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct DmaBufExportSyncFile {
    flags: u32,
    fd: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct DmaBufImportSyncFile {
    flags: u32,
    fd: i32,
}

/// Access direction for `dma-buf` synchronization operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmaBufAccess {
    Read,
    Write,
    ReadWrite,
}

impl DmaBufAccess {
    fn as_sync_flags(self) -> u64 {
        match self {
            Self::Read => DMA_BUF_SYNC_READ,
            Self::Write => DMA_BUF_SYNC_WRITE,
            Self::ReadWrite => DMA_BUF_SYNC_RW,
        }
    }
}

/// Owned Linux `dma-buf` file descriptor representing a shareable GPU buffer.
#[derive(Debug)]
pub struct DmaBufFd {
    fd: OwnedFd,
    size_bytes: u64,
}

impl DmaBufFd {
    /// Wraps an already-open `dma-buf` file descriptor with a known byte size.
    pub fn from_owned_fd(fd: OwnedFd, size_bytes: u64) -> Self {
        Self { fd, size_bytes }
    }

    /// Queries the byte length of a `dma-buf` via `lseek(fd, 0, SEEK_END)` and wraps it.
    #[cfg(target_os = "linux")]
    pub fn from_owned_fd_probe_size(fd: OwnedFd) -> Result<Self> {
        // SAFETY: `lseek` on a valid open fd with `SEEK_END` returns the dma-buf size.
        let end = unsafe { lseek(fd.as_raw_fd(), 0, SEEK_END) };
        if end < 0 {
            return Err(Up2pError::Io(io::Error::last_os_error()));
        }
        // Reset file offset to 0 cleanly.
        let _ = unsafe { lseek(fd.as_raw_fd(), 0, SEEK_SET) };
        Ok(Self {
            fd,
            size_bytes: end as u64,
        })
    }

    /// Returns the raw file descriptor.
    pub fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    /// Returns the byte length of the exported buffer.
    pub fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    /// Consumes the wrapper and returns the inner `OwnedFd`.
    pub fn into_owned_fd(self) -> OwnedFd {
        self.fd
    }

    /// Duplicates the underlying `dma-buf` file descriptor.
    pub fn try_clone(&self) -> Result<Self> {
        Ok(Self {
            fd: self.fd.try_clone()?,
            size_bytes: self.size_bytes,
        })
    }

    /// Brackets CPU access to a `mmap`'d `dma-buf` (`DMA_BUF_IOCTL_SYNC`).
    #[cfg(target_os = "linux")]
    pub fn cpu_sync(&self, start: bool, access: DmaBufAccess) -> Result<()> {
        let phase = if start {
            DMA_BUF_SYNC_START
        } else {
            DMA_BUF_SYNC_END
        };
        let req = DmaBufSync {
            flags: phase | access.as_sync_flags(),
        };
        // SAFETY: `DMA_BUF_IOCTL_SYNC` reads `DmaBufSync`.
        let rc = unsafe { ioctl(self.as_raw_fd(), DMA_BUF_IOCTL_SYNC as usize, &req) };
        if rc < 0 {
            return Err(Up2pError::Io(io::Error::last_os_error()));
        }
        Ok(())
    }

    /// Snapshots the current `dma_resv` fences on this `dma-buf` as a `sync_file`
    /// (`DMA_BUF_IOCTL_EXPORT_SYNC_FILE`, Linux 6.0+).
    #[cfg(target_os = "linux")]
    pub fn export_sync_file(&self, access: DmaBufAccess) -> Result<SyncFileFd> {
        let mut req = DmaBufExportSyncFile {
            flags: access.as_sync_flags() as u32,
            fd: -1,
        };
        // SAFETY: Kernel populates `req.fd` with a newly created `sync_file` descriptor.
        let rc = unsafe {
            ioctl(
                self.as_raw_fd(),
                DMA_BUF_IOCTL_EXPORT_SYNC_FILE as usize,
                &mut req,
            )
        };
        if rc < 0 {
            return Err(Up2pError::Io(io::Error::last_os_error()));
        }
        if req.fd < 0 {
            return Err(Up2pError::Io(io::Error::other(
                "DMA_BUF_IOCTL_EXPORT_SYNC_FILE returned invalid fd",
            )));
        }
        // SAFETY: The kernel just created and transferred ownership of `req.fd`.
        let owned = unsafe { OwnedFd::from_raw_fd(req.fd) };
        Ok(SyncFileFd::from_owned_fd(owned))
    }

    /// Inserts an explicit `sync_file` fence into this `dma-buf`'s `dma_resv`
    /// (`DMA_BUF_IOCTL_IMPORT_SYNC_FILE`, Linux 6.0+).
    #[cfg(target_os = "linux")]
    pub fn import_sync_file(&self, sync_file: &SyncFileFd, access: DmaBufAccess) -> Result<()> {
        let req = DmaBufImportSyncFile {
            flags: access.as_sync_flags() as u32,
            fd: sync_file.as_raw_fd(),
        };
        // SAFETY: Kernel reads `req` and takes a reference on `sync_file`'s fence.
        let rc = unsafe {
            ioctl(
                self.as_raw_fd(),
                DMA_BUF_IOCTL_IMPORT_SYNC_FILE as usize,
                &req,
            )
        };
        if rc < 0 {
            return Err(Up2pError::Io(io::Error::last_os_error()));
        }
        Ok(())
    }

    /// Waits via `poll(2)` on implicit `dma_resv` fences attached to this `dma-buf`.
    ///
    /// - `DmaBufAccess::Read` waits for writers (`POLLIN`).
    /// - `DmaBufAccess::Write` / `ReadWrite` waits for all readers and writers (`POLLOUT`).
    #[cfg(target_os = "linux")]
    pub fn wait_implicit(&self, access: DmaBufAccess, timeout: Option<Duration>) -> Result<bool> {
        let events = match access {
            DmaBufAccess::Read => POLLIN,
            DmaBufAccess::Write | DmaBufAccess::ReadWrite => POLLOUT,
        };
        let timeout_ms: i32 = match timeout {
            None => -1,
            Some(d) => i32::try_from(d.as_millis()).unwrap_or(i32::MAX),
        };
        let mut pfd = PollFd {
            fd: self.as_raw_fd(),
            events,
            revents: 0,
        };
        loop {
            // SAFETY: `pfd` points to a valid `pollfd` struct.
            let rc = unsafe { poll(&mut pfd as *mut PollFd, 1, timeout_ms) };
            if rc > 0 {
                if (pfd.revents & POLLERR) != 0 || (pfd.revents & POLLNVAL) != 0 {
                    return Err(Up2pError::Io(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "dma-buf poll returned POLLERR/POLLNVAL",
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
}

#[cfg(target_os = "linux")]
const SEEK_SET: i32 = 0;
#[cfg(target_os = "linux")]
const SEEK_END: i32 = 2;
#[cfg(target_os = "linux")]
const POLLIN: i16 = 0x0001;
#[cfg(target_os = "linux")]
const POLLOUT: i16 = 0x0004;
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
    fn lseek(fd: i32, offset: i64, whence: i32) -> i64;
    fn poll(fds: *mut PollFd, nfds: u64, timeout: i32) -> i32;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_dmabuf_ioctl_numbers_match_uapi() {
        assert_eq!(std::mem::size_of::<DmaBufSync>(), 8);
        assert_eq!(std::mem::size_of::<DmaBufExportSyncFile>(), 8);
        assert_eq!(std::mem::size_of::<DmaBufImportSyncFile>(), 8);
        assert_eq!(DMA_BUF_IOCTL_SYNC, 0x4008_6200);
        assert_eq!(DMA_BUF_IOCTL_EXPORT_SYNC_FILE, 0xC008_6202);
        assert_eq!(DMA_BUF_IOCTL_IMPORT_SYNC_FILE, 0x4008_6203);
    }
}
