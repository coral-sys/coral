//! **How a refused opening is told**: by the driver's own words where it was the driver that
//! refused. Nothing is decided by them.
use crate::device::{lease_words, DeviceOpenRefusal, MatrixLibraryRefusal};

/// The driver's own words where it refused, else what is wrong with the GPU lease.
impl std::fmt::Display for DeviceOpenRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DeviceOpenRefusal::Ffi(why) => write!(f, "{why}"),
            why => write!(f, "{}", lease_words(why).unwrap_or_default()),
        }
    }
}

/// The driver's own words where it refused, else the refusal's name and numbers.
impl std::fmt::Display for MatrixLibraryRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MatrixLibraryRefusal::Ffi(why) => write!(f, "{why}"),
            why => write!(f, "{why:?}"),
        }
    }
}
