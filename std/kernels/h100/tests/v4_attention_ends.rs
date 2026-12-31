//! Before and behind DeepSeek-V4-Flash's attention: the two norms of the short rows, the result
//! turned back and rounded, and its product in groups. Launches, values and places are written here
//! by hand from vLLM's `fused_qk_rmsnorm.py` and `fused_inv_rope_fp8_quant.py` and DeepGEMM's
//! `sm90_fp8_gemm_1d2d.cuh`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#[path = "hand/given.rs"]
mod given;
mod hand;

use coral_kernel_h100::contracts::products::fp8_groups::fp8_groups;
use coral_kernel_h100::contracts::rows::short_rows::{short_norms, unturn_and_round};
use coral_plan_schema::data::*;
use given::{blocked_point, given, offset, Given};
use hand::*;

/// The numbers of one of two groups: 8 heads of 512.
const GROUP: usize = 4096;

/// Item `t`'s element `e` in `view`: the byte of its code and that of its scale.
fn place(view: &ViewWire, t: usize, e: usize) -> [i64; 2] {
    let mut at = blocked_point(view, e as i64);
    at[0] = t as i64;
    let [code, scale] = &view.cells[..] else {
        panic!("a code and its scale: {} cells", view.cells.len())
    };
    [offset(&code.offset, &at), offset(&scale.offset, &at)]
}

/// Codes: group after group, `rows` rows in each. Scales: a place for each 128 numbers of a row,
/// `rows` filled up to a multiple of 4 in each.
fn by_hand(rows: usize, t: usize, e: usize) -> [i64; 2] {
    let (group, inside) = (e / GROUP, e % GROUP);
    [
        ((group * rows + t) * GROUP + inside) as i64,
        (4 * ((group * 32 + inside / 128) * rows.div_ceil(4) * 4 + t)) as i64,
    ]
}

/// Launch 0 of `good` with one argument changed is another launch.
fn each_is_named(good: &Given, faults: &[(&str, ArgWire)]) {
    for (name, arg) in faults {
        let mut bad = good.clone();
        let at = bad.builds[0]
            .params
            .iter()
            .position(|p| p.name == *name)
            .expect("a slot of the build");
        bad.contract.events[0].launches[0].args[at] = arg.clone();
        assert_ne!(bad.launches(), good.launches(), "{name}");
    }
}

#[test]
fn both_norms_come_from_one_row() {
    for rows in [1usize, 31, 512] {
        let of = given!(short_norms, 0, rows).expect("a contract");
        let launch = format!(
            "v4_two_norms_bf16_q1024_kv512 [{rows}, 2, 1] after []: q_ptr=x q_out_ptr=left_y q_weight_ptr=left_w q_in_stride=1536 q_out_stride=1024 kv_ptr=x+2048 \
             kv_out_ptr=right_y kv_weight_ptr=right_w kv_in_stride=1536 kv_out_stride=512 eps={}",
            1e-6f32.to_bits()
        );
        assert_eq!(of.launches(), [launch]);
        assert_eq!(
            of.touches(0),
            [vec!["left_w", "right_w", "x"], vec!["left_y", "right_y"]]
        );
        assert_eq!(
            of.values(),
            [
                "left_y = coral/rms-norm[1 1024 1 1000000 0](x, left_w)",
                "right_y = coral/rms-norm[1 512 1 1000000 0](x+2048, right_w)"
            ]
        );
    }
    let good = given!(short_norms, 0, 8).expect("a contract");
    let (x, right) = (good.buffer("x"), good.buffer("right_w"));
    each_is_named(
        &good,
        &[
            ("kv_ptr", pointer(x, 1024)),
            ("q_weight_ptr", pointer(right, 0)),
            ("eps", int(0)),
            ("kv_in_stride", int(512)),
        ],
    );
}

#[test]
fn the_result_is_turned_back_and_then_rounded() {
    for rows in [1usize, 6, 512] {
        let of = given!(unturn_and_round, 0, rows).expect("a contract");
        let filled = rows.div_ceil(4) * 4;
        let launch = format!(
            "v4_unturn_quant_h8_d512 [{filled}, 4, 1] after []: o_ptr=x positions_ptr=pos cos_sin_cache_ptr=turns out_ptr=codes scale_ptr=scales num_tokens={rows} o_stride_token=32768 \
             o_stride_head=512 cache_stride_pos=64 out_stride_group={} out_stride_token=4096 scale_stride_group={} scale_stride_k={filled}",
            rows * GROUP,
            32 * filled
        );
        assert_eq!(of.launches(), [launch]);
        assert_eq!(
            of.touches(0),
            [vec!["pos", "turns", "x"], vec!["codes", "scales"]]
        );
        let [cos, sin] = [0, 32].map(|first| {
            format!("coral/slice[1 64 {first} 32](coral/lookup[1 524288 64](pos, turns))")
        });
        let back =
            format!("coral/unrotate-pairs[16 64 0](coral/slice[16 512 448 64](x), {cos}, {sin})");
        let whole = format!("coral/concat[16 448 64](coral/slice[16 512 0 448](x), {back})");
        assert_eq!(
            of.values(),
            [format!("codes = coral/quant-mx[8192 128 8 42]({whole})")]
        );
        // 16 heads of the 64 are read, of rows that are 64 heads apart; the scales of the rows that
        // fill up are written too.
        assert_eq!(
            of.bytes(0, false, "x"),
            [
                0,
                2 * (((rows - 1) * 64 + 16) * 512) as i64,
                2 * (rows * 16 * 512) as i64
            ]
        );
        assert_eq!(of.bytes(0, true, "scales")[1], (4 * 64 * filled) as i64);
        // Every captured row's position lies in the table, whether the row is live or not.
        assert_eq!(
            of.asks(0).iter().filter(|f| f.contains("WordWire")).count(),
            2
        );
    }
    let good = given!(unturn_and_round, 0, 6).expect("a contract");
    let faults = [
        ("o_stride_token", int(16 * 512)),
        ("scale_stride_k", int(6)),
        ("out_stride_group", int(4096)),
        ("positions_ptr", ArgWire::Null),
        ("num_tokens", int(8)),
    ];
    each_is_named(&good, &faults);
}

#[test]
fn each_group_has_a_weight_of_its_own() {
    for (nth, tile) in [
        "b16x16_s16",
        "b32x16_s16",
        "b64x16_s16",
        "b64x128_s8",
        "b256x128_s3",
    ]
    .into_iter()
    .enumerate()
    {
        for rows in [1usize, 6, 512] {
            let of = given!(fp8_groups, nth, rows).expect("a contract");
            let launch = format!(
                "dg1d2d_g2_n1024_k4096_{tile}_c1 [132, 1, 1] after []: sfb=w_scale shape_m={rows} shape_n=1024 shape_k=4096 tensor_map_a=a tensor_map_b=w tensor_map_d=d tensor_map_sfa=a_scale"
            );
            assert_eq!(of.launches(), [launch]);
            assert_eq!(
                of.touches(0),
                [vec!["a", "a_scale", "w", "w_scale"], vec!["d"]]
            );
            assert_eq!(
                of.values(),
                ["d = coral/grouped-matmul[2 1024 4096 0](a * a_scale, w * w_scale)"]
            );
            // A row's two results stand side by side, and are said twice: as the result, and as the
            // box that the kernel writes them through.
            let all = (rows * 2 * 1024 * 2) as i64;
            assert_eq!(of.bytes(0, true, "d"), [0, all, 2 * all]);
        }
    }
}

/// What the rounding writes is what the product reads, code for code and scale for scale, at both
/// ends of a group, of a block and of the rows.
#[test]
fn the_product_reads_what_the_rounding_wrote() {
    for rows in [1usize, 6, 32] {
        let (wrote, read) = (
            given!(unturn_and_round, 0, rows).expect("a contract"),
            given!(fp8_groups, 0, rows).expect("a contract"),
        );
        let (codes, a) = (
            &wrote.contract.outputs[0].view,
            &read.contract.inputs[0].view,
        );
        for (t, e) in [0, rows - 1]
            .into_iter()
            .flat_map(|t| [0, 127, 128, 4095, 4096, 4224, 8191].map(|e| (t, e)))
        {
            assert_eq!(
                place(codes, t, e),
                by_hand(rows, t, e),
                "written: row {t} of {rows}, number {e}"
            );
            assert_eq!(
                place(a, t, e),
                by_hand(rows, t, e),
                "read: row {t} of {rows}, number {e}"
            );
        }
        assert_eq!(
            (&codes.bounds, &codes.guards, codes.codec),
            (&a.bounds, &a.guards, a.codec),
            "a plan finds the value by the view alone"
        );
    }
}
