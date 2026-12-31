//! **The H100's root for Qwen3.6 on its FP8 weights, by its own source**, compiled into the program
//! that takes this file in: so the root names that program's stand-ins, or the real crates where it
//! has none. A dependency would give it the real ones alone. The programs take it from here, so
//! that the path into the other crate stands once (the lint rule `cross-crate-paths`).
#[path = "../../../../engines/qwen36/h100-fp8-session/src/lib.rs"]
#[allow(unused_imports, reason = "a program names some of what a root shows")]
mod source;
pub use source::*;
