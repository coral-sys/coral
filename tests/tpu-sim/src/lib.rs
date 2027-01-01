//! **The whole server of the TPU mesh with a small model, on simulated chips** (see `README.md`). A
//! start of `coral serve` with real files, the mesh's checked startup, the backend over compiled
//! programs and the server's own loop; the chips evaluate the emitter's texts on the CPU.
//!
//! **A test, and no claim.** Llama's sizes are nowhere in it, nor the served table, the chips or
//! their library.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::missing_panics_doc,
    reason = "a crate of tests: what goes wrong fails the test loudly"
)]

pub mod chips;
pub mod client;
pub mod deepseek;
pub mod gemma;
pub mod llama;
pub mod merged;
pub mod model;
pub mod otherwise;
pub mod picture_chats;
pub mod pictures;
pub mod published;
pub mod root;
pub mod server;
pub mod small;
pub mod sure;
pub mod table;
pub mod telling;
pub mod texts;
