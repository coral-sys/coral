//! **The same comparison for DeepSeek-V4-Flash with its own drafter on four H100s**, or on the fake
//! NVIDIA driver with one layer of each make and the drafter: `tests/graph_order_h100` with another
//! model ([`model`]), whose steps take a request's last token and its draft tokens, and whose
//! drafter keeps rows in regions of its own of the store that keeps every page. What it compares,
//! how it is run and what it cannot say: `tests/graph_order/README.md`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]

#[cfg(coral_graph_probe)]
#[path = "../graph_order_h100/card.rs"]
mod card;
#[cfg(coral_graph_probe)]
#[path = "../graph_order/drive.rs"]
mod drive;
#[cfg(coral_graph_probe)]
#[path = "../graph_order/engine/mod.rs"]
mod engine;
#[cfg(all(coral_graph_probe, coral_fake_driver))]
#[path = "../graph_order_h100/fake.rs"]
mod fake;
#[cfg(coral_graph_probe)]
#[path = "../graph_order/fills.rs"]
mod fills;
#[cfg(coral_graph_probe)]
#[path = "../graph_order/guard.rs"]
mod guard;
#[cfg(coral_graph_probe)]
#[path = "../graph_order/home.rs"]
mod home;
#[cfg(coral_graph_probe)]
mod model;
#[cfg(coral_graph_probe)]
#[path = "../graph_order/items.rs"]
mod items;
#[cfg(coral_graph_probe)]
#[path = "../graph_order/neighbours.rs"]
mod neighbours;
#[cfg(coral_graph_probe)]
#[path = "../graph_order/probe.rs"]
mod probe;
#[cfg(coral_graph_probe)]
#[path = "../graph_order/qualify/mod.rs"]
mod qualify;
#[cfg(coral_graph_probe)]
#[cfg_attr(
    coral_fake_driver,
    allow(
        dead_code,
        reason = "compiled on the fake too: no job builds the card's own variant"
    )
)]
#[path = "../graph_order/real.rs"]
mod real;
#[path = "../graph_order/run.rs"]
mod run;
#[cfg(coral_graph_probe)]
#[path = "../graph_order/shared.rs"]
mod shared;
#[cfg(coral_graph_probe)]
#[path = "../graph_order/units.rs"]
mod units;
#[cfg(coral_graph_probe)]
#[path = "../graph_order/watched.rs"]
mod watched;

#[cfg(all(coral_graph_probe, coral_fake_driver))]
use fake as gpu;
#[cfg(all(coral_graph_probe, not(coral_fake_driver)))]
use real as gpu;

#[cfg(coral_graph_probe)]
use run::say;

fn main() -> std::process::ExitCode {
    run::main("four H100s")
}
