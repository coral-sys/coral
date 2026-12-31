//! What a contract over a build that masks has to say, each refusal by its own words, beside the
//! honest texts.
use crate::boxes::le;
use crate::buffer::{dim, live_rows, word, Buf, OnGpu};
use crate::contract::{seen, slot, written, AskedSizes, BuildParam, Builder, LaunchBuild, ParamTakes};
use crate::formats::f32;
use crate::num::{num, WhyNot};
use crate::table::BuildTable;
use coral_plan_ir::ids::ParamIx;

/// A build of two pointers; `masks`: a block of it loads positions that it does not use.
fn build(masks: bool) -> LaunchBuild {
    let param = |name| BuildParam {
        name,
        takes: ParamTakes::Pointer(None),
        range32: false,
        multiple_of: 1,
        field: None,
    };
    LaunchBuild {
        entry: "twice",
        block: Some((1, 1, 1)),
        params: vec![param("x"), param("y")],
        unread: vec![],
        masks,
        together: false,
        waits: false,
        table: BuildTable {
            consts: &[],
            tune: &[],
            texts: &[],
            picks: &[],
        },
        chosen: false,
    }
}

/// What a text masks.
#[derive(Clone, Copy, PartialEq)]
enum Masked {
    /// It says nothing.
    Silent,
    /// Cells of the operand, under a condition that the input has not.
    Some,
    /// The operand as the input shows it.
    Operand,
}

/// Why the contract of one launch of `build(masks)` is refused, whose text masks `cells` and, with
/// `none`, says that there are none.
fn refusal(masks: bool, cells: Masked, none: bool) -> Option<WhyNot> {
    let asked = AskedSizes {
        sizes: vec![8],
        params: vec![ParamIx(0)],
    };
    let mut b = Builder::new(asked, OnGpu { this: 0, of: 1 });
    let n = b.live("n", "ROWS", 1);
    let x = Buf::input(&mut b, "x", f32, vec![dim(n), dim(4usize)]);
    let y = Buf::output(&mut b, "y", f32, vec![dim(n), dim(4usize)]);
    b.launch(
        vec![num(1usize)],
        &build(masks),
        vec![slot("x", seen(x)), slot("y", written(y))],
    );
    b.in_ranges();
    b.items(n);
    match cells {
        Masked::Silent => {}
        Masked::Some => b.masked(live_rows(x).only(le(5usize, n))),
        Masked::Operand => b.masked(live_rows(x)),
    }
    if none {
        b.masked_none();
    }
    let v = b.port(live_rows(x));
    let w = b.op("test/times", vec![word(2usize)], vec![v], 4usize);
    b.gives(live_rows(y), w);
    b.finish().err()
}

#[test]
fn a_build_that_masks_asks_what_it_masks() {
    // A build that masks nothing asks nothing.
    assert_eq!(refusal(false, Masked::Silent, false), None);
    // One that masks is content with cells, or with the word that there are none.
    assert_eq!(refusal(true, Masked::Some, false), None);
    assert_eq!(refusal(true, Masked::Silent, true), None);
    let silent = "a build that masks is launched, and nothing says which cells it loads and masks: `masked![..]`";
    assert_eq!(refusal(true, Masked::Silent, false), Some(silent));
}

#[test]
fn none_and_some_are_not_said_together() {
    let both = "`masked![none]` stands beside cells that a launch masks";
    assert_eq!(refusal(true, Masked::Some, true), Some(both));
}

#[test]
fn a_mask_hides_no_operand() {
    let whole = "a mask covers cells that an input shows: `masked![..]` names those that count for nothing, under a condition that the input has not";
    assert_eq!(refusal(true, Masked::Operand, false), Some(whole));
}
