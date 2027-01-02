//! **When a coordinate sent from one view to another stays in the other's box** (`bound_in`), for
//! `read.rs`: the bound there is a number that it does not reach, or the very bound that it
//! had here.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#[cfg(verus_keep_ghost)]
use super::read::lemma_params_alike;
use super::read::top;
use coral_plan_analysis::ranges::Ivl;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::params_in as args_in;
use coral_plan_ir::data::{LinearData, VarData, ViewData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::linears_den;
use coral_plan_ir::terms::linear_eq;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

/// The bound `b` is a number, and the coordinate that comes from `from` stays below it: `one` place
/// of a coordinate that is 0, or as many as the bound there has.
#[verifier::opaque]
pub(super) closed spec fn bound_in(
    b: LinearData,
    from: Option<u64>,
    bounds: Seq<LinearData>,
    ps: Seq<Ivl>,
) -> bool {
    ||| same_bound(b, from, bounds)
    ||| b.terms@.len() == 0 && b.stride_terms@.len() == 0 && match from {
        Some(i) => i < bounds.len() && forall|args: Args, pt: Point|
            args_in(args, ps) ==> (#[trigger] eval_linear(
                args,
                pt,
                bounds[i as int].den(),
            ) matches Some(x) && x <= b.constant),
        None => 1 <= b.constant,
    }
}

/// The bound `b` goes by parameters alone, and is that of the coordinate `from`.
spec fn same_bound(b: LinearData, from: Option<u64>, bounds: Seq<LinearData>) -> bool {
    &&& from matches Some(i) && i < bounds.len() && b.den() == bounds[i as int].den()
    &&& b.stride_terms@.len() == 0 && forall|i: int|
        0 <= i < b.terms@.len() ==> (#[trigger] b.terms@[i]).1 is Param
}

fn check_same_bound(b: &LinearData, from: Option<u64>, bounds: &Vec<LinearData>) -> (r: bool)
    ensures
        r ==> same_bound(*b, from, bounds@),
{
    let mut i: usize = 0;
    while i < b.terms.len()
        invariant
            i <= b.terms@.len(),
            forall|x: int| 0 <= x < i ==> (#[trigger] b.terms@[x]).1 is Param,
        decreases b.terms@.len() - i,
    {
        if !matches!(b.terms[i].1, VarData::Param(_)) {
            return false;
        }
        i += 1;
    }
    match from {
        Some(i) => i < bounds.len() as u64 && b.stride_terms.is_empty() && linear_eq(
            b,
            &bounds[i as usize],
        ),
        None => false,
    }
}

pub(super) fn check_bound(
    b: &LinearData,
    from: Option<u64>,
    bounds: &Vec<LinearData>,
    ps: &Vec<Ivl>,
) -> (r: bool)
    ensures
        r ==> bound_in(*b, from, bounds@, ps@),
{
    reveal(bound_in);
    if check_same_bound(b, from, bounds) {
        return true;
    }
    if !b.terms.is_empty() || !b.stride_terms.is_empty() {
        return false;
    }
    match from {
        None => 1 <= b.constant,
        Some(i) => {
            if i >= bounds.len() as u64 {
                return false;
            }
            let at = i as usize;
            assert(at as int == i as int);
            match top(&bounds[at], ps) {
                Some(t) => t <= b.constant,
                None => false,
            }
        },
    }
}

/// A coordinate sent lies below its bound.
pub(super) proof fn lemma_bound_in(
    b: LinearData,
    from: Option<u64>,
    v: ViewData,
    ps: Seq<Ivl>,
    args: Args,
    pt: Point,
    q: Point,
)
    requires
        bound_in(b, from, v.bounds@, ps),
        args_in(args, ps),
        in_box(args, pt, v.rank as nat, linears_den(v.bounds@)),
    ensures
        eval_linear(args, q, b.den()) matches Some(n) && 0 <= (match from {
            Some(i) => pt[i as int],
            None => 0,
        }) < n,
{
    reveal(bound_in);
    if same_bound(b, from, v.bounds@) {
        let i = from->0;
        lemma_params_alike(args, b, q, pt, b.terms@.len());
        assert(linears_den(v.bounds@)[i as int] == v.bounds@[i as int].den());
        assert(sum_strides(args, q, b.den().stride_terms, 0) == Some(0int));
        assert(sum_strides(args, pt, b.den().stride_terms, 0) == Some(0int));
        assert(eval_linear(args, q, b.den()) == eval_linear(args, pt, b.den()));
        return;
    }
    assert(sum_terms(args, q, b.den().terms, 0) == Some(0int));
    assert(sum_strides(args, q, b.den().stride_terms, 0) == Some(0int));
    if let Some(i) = from {
        assert(linears_den(v.bounds@)[i as int] == v.bounds@[i as int].den());
        assert(eval_linear(args, pt, linears_den(v.bounds@)[i as int]) is Some);
    }
}

} // verus!
