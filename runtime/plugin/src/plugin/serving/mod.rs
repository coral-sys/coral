//! **What stands between an engine and its clients**: the gate that every token passes, what the
//! gate asks to see, and the stream that a client reads. An engine of any kind serves through these
//! and nothing else.
pub mod gate;
pub mod seal;
pub mod seen;
pub mod stream;
