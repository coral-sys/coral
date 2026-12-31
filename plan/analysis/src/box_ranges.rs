//! The ranges of a box's coordinates (`find_box_ranges`), and the first bytes of a buffer in which
//! a cell lies over the whole box (`lies_in`).
//!
//! Sound, not exact: a bound that reads a coordinate gives no range.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::ranges::*;
use crate::room::*;
use coral_plan_ir::data::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// **Cell `c` of a view with the bounds `bs` lies in the first `end` bytes of its buffer where the
/// words of its offset add nothing**: at every point of the box, whatever the guards say, the rest
/// of the offset is a place there.
#[verifier::opaque]
pub open spec fn lies_in(f: FrameData, bs: Seq<Linear>, c: CellData, end: int) -> bool {
    forall|args: Args, p: Point|
        #![trigger eval_linear(args, p, c.offset.linear.den()), params_in(args, f.params@)]
        params_in(args, f.params@) && at_box(args, p, bs) ==> (eval_linear(
            args,
            p,
            c.offset.linear.den(),
        ) matches Some(o) && 0 <= o && o + c.width <= end)
}

// ---------------------------------------------------------------- Executable
/// Every variable of `l` is a parameter.
spec fn reads_no_point(l: Linear) -> bool {
    l.stride_terms.len() == 0 && forall|t: int|
        0 <= t < l.terms.len() ==> (#[trigger] l.terms[t]).1 is Param
}

/// Such a sum has one value at every point.
proof fn lemma_no_point(args: Args, pt: Point, l: Linear, n: nat)
    requires
        reads_no_point(l) && n <= l.terms.len(),
    ensures
        sum_terms(args, pt, l.terms, n) == sum_terms(args, Seq::empty(), l.terms, n),
    decreases n,
{
    reveal_with_fuel(sum_terms, 1);
    if n > 0 {
        lemma_no_point(args, pt, l, (n - 1) as nat);
        assert(l.terms[n - 1].1 is Param);
    }
}

/// A bound `l` is at most `r.1 + 1` for every value of the parameters, and `r` begins at 0: what a
/// coordinate below it may be.
#[verifier::opaque]
spec fn topped(ps: Seq<Ivl>, l: Linear, r: Ivl) -> bool {
    r.0 == 0 && forall|args: Args, pt: Point|
        #![trigger eval_linear(args, pt, l), params_in(args, ps)]
        params_in(args, ps) ==> (eval_linear(args, pt, l) matches Some(n) && n <= r.1 + 1)
}

/// The range of a coordinate below the bound `l`, where `l` reads parameters alone.
fn find_coordinate_range(ps: &Vec<Ivl>, l: &LinearData) -> (r: Option<Ivl>)
    ensures
        r matches Some(s) ==> topped(ps@, l.den(), s),
{
    if !l.stride_terms.is_empty() {
        return None;
    }
    let mut t: usize = 0;
    while t < l.terms.len()
        invariant
            t <= l.terms@.len(),
            forall|j: int| 0 <= j < t ==> (#[trigger] l.den().terms[j]).1 is Param,
        decreases l.terms@.len() - t,
    {
        match l.terms[t].1 {
            VarData::Param(_) => {},
            _ => return None,
        }
        assert(l.den().terms[t as int] == (
            l.terms@[t as int].0 as int,
            l.terms@[t as int].1.den(),
        ));
        t += 1;
    }
    let none: Vec<Ivl> = Vec::new();
    let s = linear_range(l, ps, &none)?;
    if s.1 < 1 {
        return None;
    }
    proof {
        let d = l.den();
        assert(reads_no_point(d));
        assert forall|args: Args, pt: Point|
            #![trigger eval_linear(args, pt, d), params_in(args, ps@)]
            params_in(args, ps@) implies (eval_linear(args, pt, d) matches Some(n) && n <= (s.1 - 1)
            + 1) by {
            assert(in_ranges(args, Seq::empty(), ps@, none@)) by {
                reveal(in_ranges);
            }
            lemma_no_point(args, pt, d, d.terms.len());
            reveal_with_fuel(sum_strides, 1);
            assert(val_in(eval_linear(args, Seq::empty(), d), s));
        }
        reveal(topped);
    }
    Some((0, s.1 - 1))
}

/// `ds` are ranges of the coordinates of every point of the box `bs`.
#[verifier::opaque]
pub open spec fn box_in(f: FrameData, bs: Seq<Linear>, ds: Seq<Ivl>) -> bool {
    forall|args: Args, pt: Point|
        params_in(args, f.params@) && #[trigger] at_box(args, pt, bs) ==> in_ranges(
            args,
            pt,
            f.params@,
            ds,
        )
}

/// The ranges of a view's coordinates.
pub fn find_box_ranges(f: &FrameData, bs: &Vec<LinearData>) -> (r: Option<Vec<Ivl>>)
    ensures
        r matches Some(ds) ==> box_in(*f, linears_den(bs@), ds@),
{
    let mut ds: Vec<Ivl> = Vec::new();
    let mut k: usize = 0;
    while k < bs.len()
        invariant
            k <= bs@.len() && ds@.len() == k,
            forall|j: int| 0 <= j < k ==> topped(f.params@, bs@[j].den(), #[trigger] ds@[j]),
        decreases bs@.len() - k,
    {
        let r = find_coordinate_range(&f.params, &bs[k])?;
        ds.push(r);
        k += 1;
    }
    proof {
        let ls = linears_den(bs@);
        assert forall|args: Args, pt: Point|
            params_in(args, f.params@) && #[trigger] at_box(args, pt, ls) implies in_ranges(
            args,
            pt,
            f.params@,
            ds@,
        ) by {
            assert forall|j: int| 0 <= j < ds@.len() implies within(#[trigger] pt[j], ds@[j]) by {
                assert(topped(f.params@, bs@[j].den(), ds@[j]) && ls[j] == bs@[j].den());
                reveal(topped);
                assert(eval_linear(args, pt, ls[j]) is Some);
            }
            reveal(in_ranges);
        }
        reveal(box_in);
    }
    Some(ds)
}

/// `lies_in`, soundly, by the range of the offset.
pub fn check_cell_in_prefix(f: &FrameData, bs: &Vec<LinearData>, c: &CellData, end: i128) -> (ok:
    bool)
    ensures
        ok ==> lies_in(*f, linears_den(bs@), *c, end as int),
{
    let Some(ds) = find_box_ranges(f, bs) else { return false };
    let Some(r) = linear_range(&c.offset.linear, &f.params, &ds) else { return false };
    if r.0 < 0 || r.1 as i128 + c.width as i128 > end {
        return false;
    }
    proof {
        let (ls, k) = (linears_den(bs@), c.offset.linear.den());
        assert forall|args: Args, p: Point|
            #![trigger eval_linear(args, p, k), params_in(args, f.params@)]
            params_in(args, f.params@) && at_box(args, p, ls) implies (eval_linear(
            args,
            p,
            k,
        ) matches Some(o) && 0 <= o && o + c.width <= end) by {
            assert(in_ranges(args, p, f.params@, ds@)) by {
                reveal(box_in);
            }
            assert(val_in(eval_linear(args, p, k), r));
        }
        reveal(lies_in);
    }
    true
}

} // verus!
