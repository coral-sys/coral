//! **Each program of `qualify` on an H100 opens the card with the pins of the lists that its own
//! target opens** (`graph_order_h100*/model.rs`). A target on FP8 weights has lists of its own, and
//! with the dense models' pins its start is refused on a card. The fake GPU opens without these
//! pins, so no dry run shows it.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_device_h100::pins;
use coral_backend_gpu_init::Pins;
use coral_server_startup::{Application, Files};
use coral_tcb::digest::sha256;

#[path = "graph_order_h100/model.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "a program's own file: its target and its pins are asked here"
)]
mod llama;
#[path = "graph_order_h100_deepseek/model.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "a program's own file: its target and its pins are asked here"
)]
mod deepseek;
#[path = "graph_order_h100_deepseek_head/model.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "a program's own file: its target and its pins are asked here"
)]
mod deepseek_head;
#[path = "graph_order_h100_deepseek4/model.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "a program's own file: its target and its pins are asked here"
)]
mod deepseek4;
#[path = "graph_order_h100_deepseek4_four/model.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "a program's own file: its target and its pins are asked here"
)]
mod deepseek4_four;
#[path = "graph_order_h100_qwen36/model.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "a program's own file: its target and its pins are asked here"
)]
mod qwen36;
#[path = "graph_order_h100_qwen36_fp8/model.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "a program's own file: its target and its pins are asked here"
)]
mod qwen36_fp8;

/// Each program, its target and its pins.
fn programs() -> [(&'static str, &'static Application, Pins); 7] {
    [
        ("graph_order_h100", &llama::CARD, llama::PINS),
        ("graph_order_h100_deepseek", &deepseek::CARD, deepseek::PINS),
        (
            "graph_order_h100_deepseek_head",
            &deepseek_head::CARD,
            deepseek_head::PINS,
        ),
        (
            "graph_order_h100_deepseek4",
            &deepseek4::CARD,
            deepseek4::PINS,
        ),
        (
            "graph_order_h100_deepseek4_four",
            &deepseek4_four::CARD,
            deepseek4_four::PINS,
        ),
        ("graph_order_h100_qwen36", &qwen36::CARD, qwen36::PINS),
        (
            "graph_order_h100_qwen36_fp8",
            &qwen36_fp8::CARD,
            qwen36_fp8::PINS,
        ),
    ]
}

/// The digest by which a startup knows the manifests that `target` lists: a line
/// `<entry>.manifest <sha256>` for each, as the list has them.
fn listed(target: &Application) -> [u8; 32] {
    let Files::CommittedList(text) = &target.card.kernels.manifests else {
        panic!("{}: no list of paths", target.name)
    };
    let line = |l: &str| {
        let mut words = l.split(' ');
        let (entry, _, sha) = (words.next(), words.next(), words.next());
        format!(
            "{}.manifest {}\n",
            entry.expect("an entry"),
            sha.expect("its SHA-256")
        )
    };
    let lines: String = text
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(line)
        .collect();
    sha256(lines.as_bytes())
}

/// Planted: the target on FP8 weights with the dense models' pins, which a start on a card refuses.
#[test]
fn each_program_has_the_pins_of_its_targets_own_lists() {
    for (name, target, pins) in programs() {
        assert_eq!(
            pins.kernel_manifests,
            listed(target),
            "{name}: the pins are of other lists"
        );
    }
    assert_ne!(pins::H100.kernel_manifests, listed(&qwen36_fp8::CARD));
}
