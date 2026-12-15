use std::fmt;
use std::io;

/// Unified error type across `up2p` crates.
#[derive(Debug)]
pub enum Up2pError {
    /// Underlying OS or ioctl failure.
    Io(io::Error),
    /// Requested operation or backend is not supported on this platform/device.
    Unsupported(String),
    /// Invalid argument, alignment, or size mismatch.
    InvalidArgument(String),
    /// Peer-to-peer path is unavailable or blocked between devices.
    P2pUnavailable {
        src: String,
        dst: String,
        reason: String,
    },
    /// Timed out waiting on a `dma_fence` / `sync_file` or transfer completion.
    Timeout(String),
    /// Backend-specific runtime error.
    Backend(String),
}

pub type Result<T> = std::result::Result<T, Up2pError>;

impl fmt::Display for Up2pError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Unsupported(msg) => write!(f, "unsupported: {msg}"),
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::P2pUnavailable { src, dst, reason } => {
                write!(f, "P2P unavailable ({src} -> {dst}): {reason}")
            }
            Self::Timeout(msg) => write!(f, "timeout: {msg}"),
            Self::Backend(msg) => write!(f, "backend error: {msg}"),
        }
    }
}

impl std::error::Error for Up2pError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for Up2pError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}
