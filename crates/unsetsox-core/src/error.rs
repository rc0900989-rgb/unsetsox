use std::fmt;

/// Crate-wide result type for `unsetsox-core`.
pub type Result<T> = std::result::Result<T, CoreError>;

/// Typed errors for I/O, format validation, processing, and resource bounds.
#[derive(Debug)]
pub enum CoreError {
    /// Underlying filesystem or stream I/O failure.
    Io(std::io::Error),
    /// Input data is malformed, truncated, or violates format invariants.
    InvalidInput(String),
    /// Requested feature, format, or effect is outside the v0.1 scope.
    Unsupported(String),
    /// Declared header size or working set exceeds safe memory bounds.
    LimitExceeded(String),
    /// Milestone feature not yet implemented.
    NotImplemented(String),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported: {msg}"),
            Self::LimitExceeded(msg) => write!(f, "resource limit exceeded: {msg}"),
            Self::NotImplemented(msg) => write!(f, "not yet implemented: {msg}"),
        }
    }
}

impl std::error::Error for CoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::InvalidInput(_)
            | Self::Unsupported(_)
            | Self::LimitExceeded(_)
            | Self::NotImplemented(_) => None,
        }
    }
}

impl From<std::io::Error> for CoreError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}
