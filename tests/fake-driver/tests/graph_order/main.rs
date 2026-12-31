//! **A captured whole-step graph against the same launches one at a time**, with the plans that
//! `coral serve mi210` runs, on an MI210. A hardware test, for trust assumption
//! `graph-faithful-replay`; `README.md` beside this file says what it compares and how to run it.
//! Evidence for no kernel and no word of a client.
//!
//! The card is named in [`card`] alone, and the target with its model in [`model`]. It is the
//! server's own boot order, its startup and its running session ([`drive`]). In the place of the
//! serving loop the session takes a step of each size, once each for two sets of requests; what it
//! asked each GPU for is then asked again ([`probe`]). Nothing is ever served.
//!
//! The hook that it needs is in the SIMT backend under `--cfg coral_graph_probe` alone. In every
//! other build the comparison only says how to build it, and the check of a graph's calls against
//! its plan ([`guard`]) is tested by itself (tests/graph_guard.rs).
//!
//! It opens the card as the server does, so its process has one thread then: the file has a `main`
//! of its own (`harness = false`).
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]

#[cfg(coral_graph_probe)]
mod card;
#[cfg(coral_graph_probe)]
mod drive;
#[cfg(coral_graph_probe)]
mod engine;
#[cfg(all(coral_graph_probe, coral_fake_driver))]
mod fake;
#[cfg(coral_graph_probe)]
mod fills;
#[cfg(coral_graph_probe)]
mod guard;
#[cfg(coral_graph_probe)]
mod home;
#[cfg(coral_graph_probe)]
mod items;
#[cfg(coral_graph_probe)]
mod model;
#[cfg(coral_graph_probe)]
mod neighbours;
#[cfg(coral_graph_probe)]
mod probe;
#[cfg(coral_graph_probe)]
mod qualify;
#[cfg(coral_graph_probe)]
#[cfg_attr(
    coral_fake_driver,
    allow(
        dead_code,
        reason = "compiled on the fake too: no job builds the card's own variant"
    )
)]
mod real;
mod run;
#[cfg(coral_graph_probe)]
mod shared;
#[cfg(coral_graph_probe)]
mod units;
#[cfg(coral_graph_probe)]
mod watched;

#[cfg(all(coral_graph_probe, coral_fake_driver))]
use fake as gpu;
#[cfg(all(coral_graph_probe, not(coral_fake_driver)))]
use real as gpu;

#[cfg(coral_graph_probe)]
use run::say;

fn main() -> std::process::ExitCode {
    run::main("an MI210")
}
