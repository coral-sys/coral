//! **The H100's root for DeepSeek-V4, by its own source**, compiled into the program that takes
//! this file in, so that the root names that program's stand-ins. The programs take it from here,
//! so that the path into the other crate stands once (the lint rule `cross-crate-paths`).
#[path = "../../../../engines/deepseek4/h100-session/src/lib.rs"]
#[allow(unused_imports, reason = "a program names some of what a root shows")]
mod source;
pub use source::*;
