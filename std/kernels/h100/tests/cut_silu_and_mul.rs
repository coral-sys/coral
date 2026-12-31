//! The activation of DeepSeek-V4-Flash's shared expert: its launch and value, written here by hand
//! from `activation_kernels.cu`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#[path = "hand/given.rs"]
mod given;
mod hand;

use coral_kernel_h100::contracts::rows::cut_silu_and_mul::cut_silu_and_mul;
use coral_plan_schema::data::*;
use given::{given, Given};
use hand::*;

#[test]
fn a_gate_is_cut_at_ten() {
    for rows in [1usize, 32, 2048] {
        let of = given!(cut_silu_and_mul, 0, rows).expect("a contract");
        let launch = format!(
            "vllm034_silu_and_mul_clamp_bf16_v8_b64 [{rows}, 1, 1] after []: out=y input=gate_up d=512 limit={} alpha={}",
            10f32.to_bits(),
            1f32.to_bits()
        );
        assert_eq!(of.launches(), [launch]);
        assert_eq!(of.touches(0), [vec!["gate_up"], vec!["y"]]);
        assert_eq!(
            of.values(),
            ["y = coral/cut-gated-silu[512 10 1 0](gate_up, gate_up+1024)"]
        );
        // The gates are the first half of a row, the values they scale the second.
        let first = |n: usize| of.contract.inputs[n].view.cells[0].offset.linear.constant;
        assert_eq!([first(0), first(1)], [0, 2 * 512]);
    }
}

/// Planted, one at a time: another limit, no limit at all, half of the row, the result over the
/// input.
#[test]
fn a_launch_changed_in_one_place_is_named() {
    let good = given!(cut_silu_and_mul, 0, 8).expect("a contract");
    let faults: [(&str, ArgWire); 4] = [
        ("limit", int(i64::from(6f32.to_bits()))),
        ("limit", int(0)),
        ("d", int(256)),
        ("out", pointer(good.buffer("gate_up"), 0)),
    ];
    for (name, arg) in faults {
        let mut bad: Given = good.clone();
        let at = bad.builds[0]
            .params
            .iter()
            .position(|p| p.name == name)
            .expect("a slot of the build");
        bad.contract.events[0].launches[0].args[at] = arg;
        assert_ne!(bad.launches(), good.launches(), "{name}");
    }
}
