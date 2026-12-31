//! Qwen3.6 at tiny sizes: its experts' matrices, each a tensor of its own in one of two files,
//! through the engine's loader into the graph.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

// The walk of the graph and the authors' forward are the model crate's own file, which names these
// two by `crate`.
use coral_model_qwen36::{config, graph};
mod experts_apart;
mod experts_fp8;
#[path = "../../../../std/models/qwen36/src/reference.rs"]
mod reference;
