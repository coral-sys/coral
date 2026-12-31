//! Plain Rust beside the verified handle: a diagnostic that no proof needs (counted in the trusted
//! code, rule tcb-inventory).
use super::{VendorDriver, SimtCore};

impl<V: VendorDriver> SimtCore<V> {
    /// **The last capture's read-back** on this handle's device (nodes and edges as the vendor
    /// listed them), whether its check passed or refused; `None` before the first capture.
    pub fn last_read_back(&self) -> Option<&crate::capture::order::GraphRead> {
        self.dev.last_read_back()
    }
}
