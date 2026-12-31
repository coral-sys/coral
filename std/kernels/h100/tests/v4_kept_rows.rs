//! DeepSeek-V4-Flash's queries and the row that every head reads, made and written into its page by
//! one launch: the launch, the values and every byte written here by hand from
//! `fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu`, and the page as FlashMLA reads it
//! (`splitkv_mla.cuh:554-555`).
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#[path = "hand/given.rs"]
mod given;
mod hand;

use coral_kernel_h100::contracts::paged::kept_rows::query_and_kept_row;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;
use given::{given, offset, Given};
use hand::*;

/// Bytes from a page to the next: 128 rows of 448 codes and 64 floats, then 8 bytes of scales for
/// each.
const PAGE: i64 = 128 * 584;

fn of(rows: usize) -> Given {
    given!(
        query_and_kept_row,
        0,
        rows,
        ParamIxWire(1),
        32,
        ParamIxWire(2),
        9,
        ParamIxWire(3)
    )
    .expect("a contract")
}

/// The three views of the pages: the codes', the scales', the floats'. Their elements say which is
/// which.
fn kept(of: &Given) -> [&ViewWire; 3] {
    let views = || {
        of.contract
            .outputs
            .iter()
            .map(|o| &o.view)
            .filter(|v| of.name(v.cells[0].buffer.0) == "pool")
    };
    assert_eq!(views().count(), 3);
    [448, 7, 64].map(|len| {
        views()
            .find(|v| v.bounds[2].constant == len)
            .expect("a kept value")
    })
}

#[test]
fn one_launch_makes_the_queries_and_the_kept_row() {
    for rows in [1usize, 31, 512] {
        let of = of(rows);
        let launch = format!(
            "v4_query_and_row_bf16_h64 [{}, 1, 1] after []: q_in=q q_out=query kv_in=row k_cache=pool slot_mapping=slots position_ids=pos cos_sin_cache=turns eps={} \
             num_tokens_full={rows} num_tokens_insert={rows} num_heads_q=16 cache_block_size=128 kv_block_stride=74752 apply_q_rope=1",
            (rows * 65).div_ceil(8),
            1e-6f32.to_bits()
        );
        assert_eq!(of.launches(), [launch]);
        assert_eq!(
            of.touches(0),
            [
                vec!["pos", "q", "row", "slots", "turns"],
                vec!["pool", "query"]
            ]
        );
        let [cos, sin] = [0, 32]
            .map(|at| format!("coral/slice[1 64 {at} 32](coral/lookup[1 524288 64](pos, turns))"));
        let normed = "coral/rms-scale[16 512 1 1000000 0](q)";
        let turned = format!(
            "coral/rotate-pairs[1 16 64 0](coral/slice[16 512 448 64]({normed}), {cos}, {sin})"
        );
        assert_eq!(
            of.values(),
            [
                "pool = coral/mx-codes[448 64 8 22](coral/slice[1 512 0 448](row))".to_string(),
                "pool = coral/mx-scales[448 64 8 22](coral/slice[1 512 0 448](row))".to_string(),
                format!("pool = coral/rotate-pairs[1 1 64 0](coral/slice[1 512 448 64](row), {cos}, {sin})"),
                format!("query = coral/concat[16 448 64](coral/slice[16 512 0 448]({normed}), {turned})"),
            ]
        );
        // The kernel fills the queries up to 64 heads.
        assert_eq!(
            of.bytes(0, true, "query"),
            [
                0,
                (rows * 64 * 512 * 2) as i64,
                (rows * 64 * 512 * 2) as i64
            ]
        );
    }
}

/// Row `i` of page `p`: code `e` at `576 i + e`, the scale of 64 codes behind the 128 rows of the
/// page at `8 i + g`, float `f` at `576 i + 448 + 2 f`.
#[test]
fn a_kept_row_lies_as_flashmla_reads_it() {
    let of = of(6);
    let views = kept(&of);
    assert_eq!(
        views.map(|v| v.cells.iter().map(|c| c.width).collect::<Vec<_>>()),
        [[1], [1], [2]]
    );
    let byte = |v: &ViewWire, e: i64, p: i64, i: i64| offset(&v.cells[0].offset, &[0, 0, e, p, i]);
    for (p, i) in [(0, 0), (0, 127), (3, 1), (8, 127)] {
        for e in [0, 447] {
            assert_eq!(byte(views[0], e, p, i), PAGE * p + 576 * i + e);
        }
        for g in [0, 6] {
            assert_eq!(byte(views[1], g, p, i), PAGE * p + 576 * 128 + 8 * i + g);
        }
        for f in [0, 63] {
            assert_eq!(byte(views[2], f, p, i), PAGE * p + 576 * i + 448 + 2 * f);
        }
    }
    // The event writes each row whole, value by value as they are shown, with the byte that no
    // scale uses, and nothing else of a page.
    let written: Vec<_> = of.contract.events[0]
        .writes
        .iter()
        .filter(|v| of.name(v.cells[0].buffer.0) == "pool")
        .collect();
    let size = |v: &ViewWire| v.bounds[2].constant * v.cells[0].width as i64;
    assert_eq!(
        written.iter().map(|v| size(v)).collect::<Vec<_>>(),
        [448, 7, 128, 1]
    );
    for (write, shown) in written.iter().zip(views) {
        assert_eq!(
            (&write.cells, &write.bounds, &write.guards),
            (&shown.cells, &shown.bounds, &shown.guards)
        );
    }
    assert_eq!(byte(written[3], 0, 3, 5), PAGE * 3 + 576 * 128 + 8 * 5 + 7);
}

/// Planted, one at a time: scales of another page length, another page stride, the norm without its
/// epsilon, queries that are not turned, all heads read.
#[test]
fn a_launch_changed_in_one_place_is_named() {
    let good = of(8);
    let faults: [(&str, ArgWire); 6] = [
        ("cache_block_size", int(64)),
        ("kv_block_stride", int(PAGE + 16)),
        ("eps", int(0)),
        ("apply_q_rope", ArgWire::Null),
        ("num_heads_q", int(64)),
        ("position_ids", pointer(good.buffer("slots"), 0)),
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
