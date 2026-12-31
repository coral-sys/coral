//! The rounding with powers of two as scales: its launch, its value, and that it stores codes and
//! scales where the rounding of the other FP8 models does, whose products read them; written here
//! by hand from `per_token_group_quant.cu`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#[path = "hand/given.rs"]
mod given;
mod hand;

use coral_kernel_h100::contracts::rows::{
    quantize::quantize_by_group, quantize_mx::quantize_mx_by_group,
};
use coral_plan_schema::data::*;
use given::{given, Given};
use hand::*;

/// The inputs' widths of the contract's first four rows, in their order. The fifth, the drafter's
/// 12,288, is not asked here.
const WIDTHS: [usize; 4] = [4096, 1024, 2048, 512];

#[test]
fn each_group_gets_a_power_of_two() {
    for (nth, k) in WIDTHS.into_iter().enumerate() {
        for rows in [1usize, 6, 32] {
            let of = given!(quantize_mx_by_group, nth, rows).expect("a contract");
            let launch = format!(
                "act8_mn_bf16_e4m3_g128_ue8m0 [{}, 1, 1] after []: input=x output_q=codes output_s=scales num_groups={} eps={} min_8bit={} max_8bit={} scale_num_rows={} \
                 scale_stride={}",
                (rows * k).div_ceil(4096),
                rows * k / 128,
                1e-10f32.to_bits(),
                (-448f32).to_bits(),
                448f32.to_bits(),
                k / 128,
                rows.div_ceil(4) * 4,
            );
            assert_eq!(of.launches(), [launch]);
            assert_eq!(of.touches(0), [vec!["x"], vec!["codes", "scales"]]);
            assert_eq!(
                of.values(),
                [format!("codes = coral/quant-mx[{k} 128 8 33](x)")]
            );
        }
    }
}

/// Codes and scales lie as the other rounding lays them, cell for cell, so a product reads both by
/// the same view. Planted: two widths' views differ.
#[test]
fn it_stores_what_the_products_read() {
    let place = |of: &Given| -> ViewWire { of.contract.outputs[0].view.clone() };
    for (mine, theirs) in [(0, 1), (2, 0)] {
        let (mx, plain) = (
            given!(quantize_mx_by_group, mine, 6),
            given!(quantize_by_group, theirs, 6),
        );
        let (mx, plain) = (mx.expect("a contract"), plain.expect("a contract"));
        assert_eq!(place(&mx), place(&plain));
        assert_eq!(
            mx.contract.events[0].writes,
            plain.contract.events[0].writes
        );
    }
    let two = [0, 1].map(|nth| place(&given!(quantize_mx_by_group, nth, 6).expect("a contract")));
    assert_ne!(two[0], two[1]);
}

/// Planted, one at a time: the scales' stride of unpadded rows, the numbers of another width, codes
/// for scales.
#[test]
fn a_launch_changed_in_one_place_is_named() {
    let good = given!(quantize_mx_by_group, 1, 6).expect("a contract");
    let faults: [(&str, ArgWire); 3] = [
        ("scale_stride", int(6)),
        ("scale_num_rows", int(32)),
        ("output_s", pointer(good.buffer("codes"), 0)),
    ];
    for (name, arg) in faults {
        let mut bad = good.clone();
        let at = bad.builds[0]
            .params
            .iter()
            .position(|p| p.name == name)
            .expect("a slot of the build");
        bad.contract.events[0].launches[0].args[at] = arg;
        assert_ne!(bad.launches(), good.launches(), "{name}");
    }
}
