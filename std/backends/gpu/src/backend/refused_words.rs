//! **How a refused opening is told**: what is wrong with the GPU lease in words, and any other
//! refusal by its name and numbers. Nothing is decided by them.
use crate::device::{lease_words, DeviceOpenRefusal};

impl std::fmt::Display for DeviceOpenRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match lease_words(self) {
            Some(words) => write!(f, "{words}"),
            None => write!(f, "{self:?}"),
        }
    }
}
