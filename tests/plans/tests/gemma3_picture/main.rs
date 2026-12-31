//! **Chats with pictures on the CPU, from the request to the tokens**: the tiny Gemma 3 with its
//! picture part, in the session that a server runs, driven by the server's own scheduler. A record
//! of its own computes a picture's rows, and the records after it read them. The right tokens are
//! the published code's ([`chats`]).
//!
//! **A test run, not verified**: the declarations of its kernels are made up.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    reason = "a test: it fails loudly, and its counts are read"
)]

mod cases;
mod chats;
#[path = "../support/cpu_open.rs"]
#[allow(dead_code, reason = "a refusal's words")]
mod cpu_open;
use cpu_open as cpu_kernels;
#[path = "../support/cpu_server.rs"]
mod cpu_server;
#[path = "../support/cpu_swapped.rs"]
mod cpu_swapped;
mod first;
mod planted;
#[path = "../support/seen.rs"]
mod seen;
mod served;
#[path = "../support/server.rs"]
mod server;
