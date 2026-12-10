//! Audited HTTP and accelerator FFI trusted computing base (TCB) shells for Coral.

#![deny(missing_docs)]

/// Reason a served request ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EndReason {
    /// Reached a stop token.
    Stop,
    /// Reached `max_tokens`.
    Length,
    /// Reached model context length.
    Context,
    /// Refused at admission.
    Refused,
    /// Cancelled by client or deadline.
    Cancel,
    /// Server shutting down.
    Shutdown,
    /// Device or runtime fault (fail-stop).
    Fail,
}
