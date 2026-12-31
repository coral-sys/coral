//! One real contract, written with the words of this crate, and proved whole: what
//! [`crate::contract::Builder::finish`] gives for its text is what the text means, in the words of
//! the core. No server runs it; it shows that the promises of the words reach from the first buffer
//! to the finished contract.
pub mod kv_write;
pub mod pool_rows;
pub mod slots_of;
