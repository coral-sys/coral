//! The five products of a layer's own row in DeepSeek-V4-Flash as one of the library, and the
//! kernels that read its row: where each part lies, written here by hand from the readers' places
//! alone.
//!
//! Not held: what the library computes.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#[path = "hand/given.rs"]
mod given;
mod hand;

use coral_kernel_h100::contracts::paged::entry_rows::keep_raw_rows;
use coral_kernel_h100::contracts::paged::index_choice::index_choice;
use coral_kernel_h100::contracts::products::matmul::matmul5_f32;
use coral_kernel_h100::pools::V4_INDEX_PAGES;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;
use given::{given, offset, Given};
use hand::*;

/// The numbers of the parts of a row, one behind the other: the values and the gates of the entries
/// of 4, those of the index's, and a weight for each of the index's heads.
const PARTS: [i64; 5] = [1024, 1024, 256, 256, 64];
const ROW: i64 = 2624;
const F32: i64 = 4;

fn of(rows: usize) -> Given {
    given!(matmul5_f32, 0, rows).expect("a contract")
}

fn kept(nth: usize) -> Given {
    given!(
        keep_raw_rows,
        nth,
        8,
        ParamIxWire(1),
        32,
        ParamIxWire(2),
        9,
        ParamIxWire(3)
    )
    .expect("a contract")
}

/// The first byte of number `e` of row `t` in each view of `name`, by the place of the view in the
/// row.
fn at(views: &[&ViewWire], of: &Given, name: &str, t: i64, e: i64) -> Vec<i64> {
    let mut all: Vec<i64> = views
        .iter()
        .filter(|v| of.name(v.cells[0].buffer.0) == name)
        .map(|v| offset(&v.cells[0].offset, &[t, 0, e]))
        .collect();
    all.sort_unstable();
    all
}

fn read(of: &Given) -> Vec<&ViewWire> {
    of.contract.inputs.iter().map(|i| &i.view).collect()
}

#[test]
fn a_row_has_the_parts_of_three_products_one_behind_the_other() {
    for rows in [1usize, 2, 3, 8, 12, 32, 48, 4096] {
        let of = of(rows);
        let given: Vec<&ViewWire> = of.contract.outputs.iter().map(|o| &o.view).collect();
        for (t, e) in [(0, 0), (rows as i64 - 1, 63)] {
            let starts = PARTS.iter().scan(0, |at, n| {
                *at += n;
                Some(*at - n)
            });
            let hand: Vec<i64> = starts.map(|s| F32 * (ROW * t + s + e)).collect();
            assert_eq!(at(&given, &of, "d", t, e), hand, "{rows} rows, {t}, {e}");
        }
    }
}

/// The two compressors' weights hold values and gates, so each product takes a half; the last
/// weight is whole. **Its result is asked in bf16 (0) and stands in f32 (1), as the others are
/// asked.**
#[test]
fn each_part_is_a_product_of_the_same_row() {
    let half = |w: &str, out: i64, at: i64| {
        let one = out * 4096;
        format!(
            "coral/matmul[1 {out} 4096 1](x, coral/slice[1 {} {at} {one}]({w}))",
            2 * one
        )
    };
    let of = of(8);
    let hand = [
        format!("d = {}", half("w", 1024, 0)),
        format!("d = {}", half("w", 1024, 1024 * 4096)),
        format!("d = {}", half("w+16777216", 256, 0)),
        format!("d = {}", half("w+16777216", 256, 256 * 4096)),
        "d = coral/matmul[1 64 4096 0](x, w+20971520)".to_string(),
    ];
    assert_eq!(of.values(), hand);
}

/// Each reader finds its numbers where the product put them, once its buffer begins at its part.
#[test]
fn the_readers_step_by_the_whole_row() {
    let rows_of = |nth: usize, half: i64| {
        let of = kept(nth);
        for (t, e) in [(0, 0), (7, half - 1)] {
            let hand = [0, half].map(|s| F32 * (ROW * t + s + e));
            assert_eq!(at(&read(&of), &of, "made", t, e), hand);
        }
        of.launches()[0].clone()
    };
    for (nth, half) in [(3, 1024), (2, 256)] {
        let launch = rows_of(nth, half);
        let hand = format!(
            "v4_partial_rows_r4_h{half} [8, 1, 1] after []: kv_ptr=made kv_stride={ROW} score_ptr=made+{} score_stride={ROW} ",
            F32 * half
        );
        assert!(launch.starts_with(&hand), "{launch}");
    }
    let choice = given!(
        index_choice,
        0,
        8,
        ParamIxWire(1),
        32,
        ParamIxWire(2),
        V4_INDEX_PAGES,
        ParamIxWire(3)
    )
    .expect("a contract");
    for (t, e) in [(0, 0), (7, 63)] {
        assert_eq!(
            at(&read(&choice), &choice, "weight", t, e),
            [F32 * (ROW * t + e)]
        );
    }
}
