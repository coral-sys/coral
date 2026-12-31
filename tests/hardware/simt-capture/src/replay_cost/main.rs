//! **What the launch of a captured graph costs on two MI210s** (a measurement, evidence for no
//! trust assumption), through `coral-backend-gpu`'s [`HipGpu`](coral_backend_hip::HipGpu): graphs
//! of RMS norms and all-reduces, as many as in a step of the served two-GPU plans, captured and
//! replayed as the backend does. No weights, no server.
//!
//! 1. Each launch by itself, GPU 0's call first and GPU 1's first.
//! 2. The same without the collectives, with a few of them, the collectives alone, and one GPU
//!    alone.
//! 3. A step sent while the one before it runs: do both GPUs then go on without a pause? The period
//!    says it, not the events alone (`cost.rs`). A cell counts only if the step before still ran
//!    after the last call: the line's last number.
//!
//! Before every second step the host works 200 us more: in steps sent alone the gap must grow by
//! that, in steps sent ahead it must not.
//!
//! Inputs: `--repo`, `--objects`, `--rocm-root`, `--rccl`, `--rccl-sha256`, `--tuner`. `--rows N`
//! (32) rows of each operand, `--steps N` (200) counted steps of a cell, `--rounds N` (2) times
//! that everything runs, `--limit S` (480) the longest the process may take. `--dry-run` checks
//! every file against its pin and opens no device. Exit: 0 measured, 2 an error, 4 refused (no
//! lease). It needs a build with `--cfg coral_event_times`, which no served build has: the
//! backend's call for the time between two events.
#[path = "../common.rs"]
#[allow(
    dead_code,
    reason = "the probes share it, and this one uses part of it"
)]
mod common;
#[cfg(coral_event_times)]
mod cost;
#[cfg(coral_event_times)]
mod real;

fn main() {
    #[cfg(coral_event_times)]
    let code = real::run(std::env::args().skip(1).collect());
    #[cfg(not(coral_event_times))]
    let code = {
        eprintln!("replay_cost: this build has no event times; build it with RUSTFLAGS=\"--cfg coral_event_times\"");
        2
    };
    std::process::exit(code);
}
