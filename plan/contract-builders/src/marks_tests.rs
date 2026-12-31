//! Each mark of a view is taken where it says something, and refused by its name where it does not.
use super::*;
use crate::boxes::{bounds, le, ViewOf};
use crate::buffer::{dim, live_rows, Buf, OnGpu};
use crate::contract::{AskedSizes, Builder};
use crate::formats::f32;
use crate::key::position;
use coral_plan_ir::ids::ParamIx;

/// A buffer of 8 rows of 4 numbers.
fn rows() -> Buf {
    let asked = AskedSizes {
        sizes: vec![4],
        params: vec![ParamIx(0)],
    };
    let mut b = Builder::new(asked, OnGpu { this: 0, of: 1 });
    Buf::input(&mut b, "x", f32, vec![dim(8usize), dim(4usize)])
}

/// A view that memory pins.
fn pinned() -> ViewOf {
    let mut q = bounds();
    let _item = q.below(8usize);
    let _member = q.below(1usize);
    let k = q.below(4usize);
    let r = q.below(8usize);
    q.view(rows().byte(k)).pin(r, le(r, 3usize))
}

/// A view that says nothing of its item.
fn bare() -> ViewOf {
    let mut q = bounds();
    let k = q.below(4usize);
    q.view(rows().byte(k))
}

/// What is said of `v` at each place: read, written, an input, an output.
fn told(v: &ViewOf) -> [Option<WhyNot>; 4] {
    [
        ViewPlace::Read,
        ViewPlace::Written,
        ViewPlace::Port,
        ViewPlace::Output,
    ]
    .map(|at| v.why_at(at))
}

#[test]
fn each_mark_stands_where_it_says_something() {
    assert_eq!(told(&live_rows(rows())), [None; 4]);
    assert_eq!(told(&bare()), [None; 4]);
    assert_eq!(told(&bare().members(1usize)), [None; 4]);
    let pin = Some("`pin` belongs to an input or an output");
    assert_eq!(told(&pinned()), [pin, pin, None, None]);
    let key = Some("`key` belongs to an input");
    assert_eq!(told(&bare().key(position(0usize))), [key, key, None, key]);
    let live = Some("`live` belongs to what is written");
    assert_eq!(
        told(&bare().live(le(0usize, 1usize))),
        [live, None, live, None]
    );
    let many = Some("`members` and `when` belong to an input");
    for v in [bare().members(2usize), bare().when(2usize)] {
        assert_eq!(told(&v), [many, many, None, many]);
    }
}

#[test]
fn a_mark_out_of_place_among_others_is_found() {
    let marked = || live_rows(rows()).key(position(0usize));
    let key = Some("`key` belongs to an input");
    let views = vec![live_rows(rows()), marked()];
    assert_eq!(why_all_at(&views, ViewPlace::Read), key);
    assert_eq!(why_all_at(&views, ViewPlace::Port), None);
}
