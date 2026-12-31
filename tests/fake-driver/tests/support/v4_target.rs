//! **The target of DeepSeek-V4 cut to one GPU of four**, which nobody serves: the file of the
//! plans' tests, by its own source. The programs take it from here, so that the path into the other
//! crate stands once (the lint rule `cross-crate-paths`).
#[path = "../../../plans/tests/v4_start/target.rs"]
mod source;
pub use source::*;
