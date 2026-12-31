//! Kept values in one request's part of a buffer: **every plan passes them on, whole and under the
//! names that a later record reads them by.**
//!
//! A plan of one-request records (`by_request`) may keep something of the request in a part of a
//! buffer that a parameter names, the request's buffer part: the rows of its input, or the row of
//! its last step. `param_parts` says that no plan writes another request's part. `kept_stated` says
//! that a plan which writes the buffer states the value at its exit, in the same cells, but not
//! that this exit fact covers and names what a later entry fact reads. For these values this check
//! does.
//!
//! An entry fact of this kind is about one of two things ([`KeyParts`] has the parameters):
//!
//! - the request's input, key `(0, j)`, as many rows as the parameter `past.count` counts;
//! - the row of the step before, key `(-3, 0)`, or nothing where the parameter `back.count`, the
//!   number of steps before, is 0.
//!
//! Each plan of one-request records then states the value at its exit, with a box that covers the
//! entry fact's and under the same key, or, for the row of its last step, under `(-2, 0)`, its own
//! step (`follows`); or it leaves the allocation alone. It may not leave alone what is its own to
//! give: a plan that takes the input in states the input, and a plan that computes a step states
//! that step's row. Any other plan leaves the allocation alone.
//!
//! So the engine finds, for each such entry fact, the last record of the buffer part that stated
//! the value. That the buffer part was the request's all that time is the engine's own fact.
//!
//! A plan with no such value passes at no cost. It is a limit of the proof: a refused form is a
//! reason to widen the check, not to change a plan.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
#![allow(
    clippy::vec_init_then_push,
    reason = "Verus reads a push, not the vec macro"
)]
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
use crate::kept_stated::{check_fact_cells_unwritten, same_cells_x, written_allocs};
#[cfg(verus_keep_ghost)]
use crate::kept_stated::{leaves, marked, same_cells};
#[cfg(verus_keep_ghost)]
use crate::kv_terms::lemma_params_only;
use crate::page_copies::by_param_x;
#[cfg(verus_keep_ghost)]
use crate::page_copies::by_param;
use crate::param_parts::part_of_x;
#[cfg(verus_keep_ghost)]
use crate::param_parts::part_of;
use crate::request_plans::{does_compute, runs_last_step};
#[cfg(verus_keep_ghost)]
use crate::request_plans::{by_request, computes};
#[cfg(verus_keep_ghost)]
use crate::values_kv::params_only;
use crate::values_kv_x::check_params_only;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::ParamIx;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
use coral_plan_ir::terms::linear_eq;
use coral_plan_analysis::inside::check_view_fits;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::view_fits;
use coral_plan_analysis::ranges::linear_range;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::{in_ranges, lemma_params_ints, params_in, val_in};
use coral_plan_units::key_forms::{check_is_constant, check_is_variable, KeyParts};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{is_const, is_var};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Refused: an entry fact about a value in a request's part has a place, a box or a plan that the
/// check does not know (`values` = the entry fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_BUFFER_PART_FORM: &'static str =
    "an entry fact about a value in a request's part of a buffer reads another parameter, a word or a guard, leaves its buffer, or is of a plan that runs no step of one request";

/// Refused: such a fact names neither the request's input rows nor the step before, each with its
/// count (`values` = the entry fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_BUFFER_PART_NAME: &'static str =
    "an entry fact about a value in a request's part of a buffer names neither the request's input rows nor the row of the step before";

/// Refused: a plan does not pass the value on (`values` = the entry fact's index, the plan).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_BUFFER_PART_LOST: &'static str =
    "a plan writes, or should give, a value in a request's part of a buffer, and no exit fact of it covers and names what a later entry fact reads";

// ---------------------------------------------------------------- One term
/// `l` is at most `n` wherever the parameters lie in `ps`.
#[verifier::opaque]
pub open spec fn at_most(ps: Seq<(i64, i64)>, l: Linear, n: int) -> bool {
    forall|args: Args, pt: Point|
        #![trigger eval_linear(args, pt, l), params_in(args, ps)]
        params_in(args, ps) ==> (eval_linear(args, pt, l) matches Some(v) && v <= n)
}

/// `l` is at least `n` wherever the parameters lie in `ps`.
#[verifier::opaque]
pub open spec fn at_least(ps: Seq<(i64, i64)>, l: Linear, n: int) -> bool {
    forall|args: Args, pt: Point|
        #![trigger eval_linear(args, pt, l), params_in(args, ps)]
        params_in(args, ps) ==> (eval_linear(args, pt, l) matches Some(v) && n <= v)
}

/// The term is parameter `p`.
pub closed spec fn is_count(l: Linear, p: u64) -> bool {
    l == Linear {
        constant: 0,
        terms: seq![(1int, Var::Param(ParamId(p as nat)))],
        stride_terms: seq![],
    }
}

/// `l` reads coordinates and parameter `p` only.
#[verifier::opaque]
pub open spec fn reads_only_param(l: Linear, p: u64) -> bool {
    &&& l.stride_terms.len() == 0
    &&& forall|t: int|
        0 <= t < l.terms.len() ==> (#[trigger] l.terms[t]).1 is Dim || l.terms[t].1 == Var::Param(
            ParamId(p as nat),
        )
}

/// The value of such a count.
pub proof fn lemma_count(l: Linear, p: u64, args: Args, pt: Point)
    requires
        is_count(l, p),
        args.ints.contains_key(ParamId(p as nat)),
    ensures
        eval_linear(args, pt, l) == Some(args.ints[ParamId(p as nat)]),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    assert(l.terms[0] == (1int, Var::Param(ParamId(p as nat))));
}

/// A term of parameters only that lies in an interval where the point has no coordinate lies in it
/// at every point.
proof fn lemma_range(ps: Seq<(i64, i64)>, l: Linear, s: (i64, i64))
    requires
        params_only(l),
        forall|args: Args, pt: Point| #[trigger]
            in_ranges(args, pt, ps, Seq::<(i64, i64)>::empty()) ==> val_in(
                eval_linear(args, pt, l),
                s,
            ),
    ensures
        at_least(ps, l, s.0 as int),
        at_most(ps, l, s.1 as int),
{
    reveal(at_least);
    reveal(at_most);
    assert forall|args: Args, pt: Point| params_in(args, ps) implies val_in(
        #[trigger] eval_linear(args, pt, l),
        s,
    ) by {
        let e: Point = Seq::empty();
        assert(in_ranges(args, e, ps, Seq::<(i64, i64)>::empty())) by {
            reveal(in_ranges);
        }
        lemma_params_only(args, e, pt, l);
    }
}

/// The least and the greatest value of a term over the parameters' ranges; it reads no coordinate.
fn range_of(ps: &Vec<(i64, i64)>, l: &LinearData) -> (r: Option<(i64, i64)>)
    ensures
        r matches Some(s) ==> at_least(ps@, l.den(), s.0 as int) && at_most(
            ps@,
            l.den(),
            s.1 as int,
        ),
{
    if !check_params_only(l) {
        return None;
    }
    let none: Vec<(i64, i64)> = Vec::new();
    let r = linear_range(l, ps, &none);
    proof {
        if let Some(s) = r {
            lemma_range(ps@, l.den(), s);
        }
    }
    r
}

/// `is_count`, computed.
fn check_is_count(l: &LinearData, p: u64) -> (r: bool)
    ensures
        r == is_count(l.den(), p),
{
    let mut ts: Vec<(i64, VarData)> = Vec::new();
    ts.push((1, VarData::Param(ParamIx(p))));
    let c = LinearData { constant: 0, terms: ts, stride_terms: Vec::new() };
    proof {
        let e = Linear {
            constant: 0,
            terms: seq![(1int, Var::Param(ParamId(p as nat)))],
            stride_terms: seq![],
        };
        assert(c.den().terms =~= e.terms && c.den().stride_terms =~= e.stride_terms);
    }
    linear_eq(l, &c)
}

/// `reads_only_param`, soundly.
fn check_reads_only(l: &LinearData, p: u64) -> (r: bool)
    ensures
        r ==> reads_only_param(l.den(), p),
{
    let mut t: usize = 0;
    while t < l.terms.len()
        invariant
            t <= l.terms@.len(),
            forall|i: int|
                0 <= i < t ==> (#[trigger] l.den().terms[i]).1 is Dim || l.den().terms[i].1
                    == Var::Param(ParamId(p as nat)),
        decreases l.terms@.len() - t,
    {
        let ok = match &l.terms[t].1 {
            VarData::Dim(_) => true,
            VarData::Param(q) => q.0 == p,
            _ => false,
        };
        if !ok {
            return false;
        }
        assert(l.den().terms[t as int] == (
            l.terms@[t as int].0 as int,
            l.terms@[t as int].1.den(),
        ));
        t += 1;
    }
    proof {
        reveal(reads_only_param);
    }
    l.stride_terms.len() == 0
}

// ---------------------------------------------------------------- The entry fact
/// The cell loads no word, and a parameter names its part.
// verus-lint: allow(no-new-open-spec): the test of one cell, as `cell_part_kept` makes it
pub open spec fn cell_parted(c: CellData) -> bool {
    c.offset.words@.len() == 0 && part_of(c.offset.linear.terms@) is Some
}

/// The fact is about a value in a part of a buffer that a parameter names. (Not one of a copy,
/// whose row a parameter names too: `page_copies`.)
#[verifier::opaque]
pub open spec fn in_a_part(a: AssertData) -> bool {
    !by_param(a) && (a matches AssertData::Stores { view, .. } && exists|c: int|
        0 <= c < view.cells@.len() && cell_parted(#[trigger] view.cells@[c]))
}

/// The parameter that names the part, the request's buffer part: the first cell's.
// verus-lint: allow(no-new-open-spec): a field; the engine compares it with the parameter that it sets
pub open spec fn buffer_part_param(a: AssertData) -> u64 {
    part_of(a->Stores_view.cells@[0].offset.linear.terms@)->0.param
}

/// Every cell of `v` lies in the part that parameter `s` names, and is found by coordinates and
/// that parameter.
#[verifier::opaque]
pub open spec fn cells_in_buffer_part(v: ViewData, s: u64) -> bool {
    v.cells@.len() > 0 && forall|c: int|
        0 <= c < v.cells@.len() ==> cell_parted(#[trigger] v.cells@[c]) && part_of(
            v.cells@[c].offset.linear.terms@,
        )->0.param == s && reads_only_param(v.cells@[c].offset.linear.den(), s)
}

/// The fact names the rows of the request's input: row `j` under key `(0, j)`, below their count.
// verus-lint: allow(no-new-open-spec): the names of the engine's record are read off it
pub open spec fn names_input(n: KeyParts, a: MemAssert) -> bool {
    a matches MemAssert::Stores { view, target } && is_const(target.group, 0) && is_var(
        target.index,
        Var::Dim(DimId(1)),
    ) && view.bounds.len() > 1 && is_count(view.bounds[1], n.past.count)
}

/// The fact names the row of the step before, key `(-3, 0)`: at most one item, and no point where
/// there is no such step.
// verus-lint: allow(no-new-open-spec): the names of the engine's record are read off it
pub open spec fn names_before(n: KeyParts, ps: Seq<(i64, i64)>, a: MemAssert) -> bool {
    a matches MemAssert::Stores { view, target } && is_const(target.group, -3) && is_var(
        target.index,
        Var::Dim(DimId(0)),
    ) && view.bounds.len() > 1 && at_most(ps, view.bounds[0], 1) && is_count(
        view.bounds[1],
        n.back.count,
    )
}

/// **Entry fact `a` of plan `q` is of the form that the check knows**: its cells and lane are found
/// by coordinates and the buffer part alone, its element is coordinate 2, it has no guard, it stays
/// in its buffers, it names the input's rows or the step before, and its plan runs a step of one
/// request.
#[verifier::opaque]
pub open spec fn buffer_part_form(d: DeploymentData, n: KeyParts, q: int, a: AssertData) -> bool {
    a matches AssertData::Stores { view, target } && {
        let s = buffer_part_param(a);
        &&& s < d.plans@[q].frame.params@.len() && cells_in_buffer_part(view, s)
            && reads_only_param(view.lane.den(), s)
        &&& is_var(target.element.den(), Var::Dim(DimId(2))) && view.bounds@.len() > 2
        &&& view.guards@.len() == 0 && view.rank == view.bounds@.len() && view_fits(
            d.plans@[q].frame,
            view,
        )
        &&& names_input(n, a.den()) || names_before(n, d.plans@[q].frame.params@, a.den())
        &&& by_request(d.plans@[q]) && computes(d.plans@[q])
    }
}

// ---------------------------------------------------------------- The exit fact
/// **Bound `b0` of a record whose parameters lie in `ps0` admits what bound `b1` admits of a later
/// one, in `ps1`**: both are the count `p`, which the engine sets to one number in all records of a
/// request (its input's rows); or some number is at least `b1`'s greatest value and at most `b0`'s
/// least.
#[verifier::opaque]
pub open spec fn bound_covers(
    p: u64,
    ps1: Seq<(i64, i64)>,
    b1: Linear,
    ps0: Seq<(i64, i64)>,
    b0: Linear,
) -> bool {
    (is_count(b1, p) && is_count(b0, p) && p < ps0.len()) || exists|m: int| #[trigger]
        at_most(ps1, b1, m) && at_least(ps0, b0, m)
}

/// Exit fact `a0` names what entry fact `a1` names: the same key for the input's rows, and for the
/// step before its writer's own step, key `(-2, 0)`.
// verus-lint: allow(no-new-open-spec): the names of the two records are read off it
pub open spec fn names_follow(a1: MemAssert, a0: MemAssert) -> bool {
    match (a1, a0) {
        (MemAssert::Stores { target: t1, .. }, MemAssert::Stores { target: t0, .. }) => {
            ||| is_const(t1.group, 0) && is_const(t0.group, 0) && is_var(
                t0.index,
                Var::Dim(DimId(1)),
            )
            ||| is_const(t1.group, -3) && is_const(t0.group, -2) && is_var(
                t0.index,
                Var::Dim(DimId(0)),
            )
        },
        _ => false,
    }
}

/// **Exit fact `a0` passes on what entry fact `a1` reads**, for parameters in `ps0` and in `ps1`:
/// the same value in the same cells, with no guard, a box that covers `a1`'s, and a name that
/// follows. At its points past `a1`'s box nothing is asked: `a1` reads none of them.
#[verifier::opaque]
pub open spec fn follows(
    n: KeyParts,
    ps1: Seq<(i64, i64)>,
    ps0: Seq<(i64, i64)>,
    a1: MemAssert,
    a0: MemAssert,
) -> bool {
    match (a1, a0) {
        (MemAssert::Stores { view: v1, .. }, MemAssert::Stores { view: v0, .. }) => {
            &&& same_cells(a1, a0) && names_follow(a1, a0)
            &&& v0.guards.len() == 0 && v0.rank == v1.rank && v0.bounds.len() == v1.bounds.len()
            &&& forall|c: int|
                0 <= c < v1.bounds.len() ==> bound_covers(
                    n.past.count,
                    ps1,
                    #[trigger] v1.bounds[c],
                    ps0,
                    v0.bounds[c],
                )
        },
        _ => false,
    }
}

/// Some exit fact of plan `p`, which has the buffer part's parameter, passes on entry fact `a` of
/// plan `q`.
#[verifier::opaque]
pub open spec fn passed_on(d: DeploymentData, n: KeyParts, q: int, a: AssertData, p: int) -> bool {
    buffer_part_param(a) < d.plans@[p].frame.params@.len() && exists|y: int|
        0 <= y < d.plans@[p].exit@.len() && follows(
            n,
            d.plans@[q].frame.params@,
            d.plans@[p].frame.params@,
            a.den(),
            #[trigger] d.plans@[p].exit@[y].den(),
        )
}

/// The value of `a` is plan `p`'s own to give: the input's rows, for a plan that only takes the
/// input in; the step's row, for a plan of one-request records that computes a step.
// verus-lint: allow(no-new-open-spec): the engine picks the writer by it
pub open spec fn gives(d: DeploymentData, a: AssertData, p: int) -> bool {
    by_request(d.plans@[p]) && (names_step(a) <==> computes(d.plans@[p]))
}

/// `a` is about the row of the step before, not about the input's rows.
// verus-lint: allow(no-new-open-spec): one constant
pub open spec fn names_step(a: AssertData) -> bool {
    a.den() matches MemAssert::Stores { target, .. } && is_const(target.group, -3)
}

/// Plan `p` against entry fact `a` of plan `q`: a plan of one-request records that passes it on, or
/// one that leaves its allocation alone and need not give it.
// verus-lint: allow(no-new-open-spec): the statement for one fact and one plan
pub open spec fn buffer_part_kept_by(
    d: DeploymentData,
    n: KeyParts,
    q: int,
    a: AssertData,
    p: int,
) -> bool {
    ||| by_request(d.plans@[p]) && passed_on(d, n, q, a, p)
    ||| leaves(d, p, a) && !gives(d, a, p)
}

/// Entry fact `x` of plan `q` against every plan, if it is about a value in a request's part.
#[verifier::opaque]
pub open spec fn buffer_part_followed(d: DeploymentData, n: KeyParts, q: int, x: int) -> bool {
    let a = d.plans@[q].entry@[x];
    in_a_part(a) ==> buffer_part_form(d, n, q, a) && forall|p: int|
        0 <= p < d.plans@.len() ==> #[trigger] buffer_part_kept_by(d, n, q, a, p)
}

/// **Every value in a request's part of a buffer is passed on by every plan**, whole and under the
/// names a later record reads it by.
#[verifier::opaque]
pub open spec fn buffer_parts_followed(d: DeploymentData, n: KeyParts) -> bool {
    forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len()
            ==> #[trigger] buffer_part_followed(d, n, q, x)
}

// ---------------------------------------------------------------- What it gives
/// **A point that the entry fact reads is a point of the exit fact that passes the value on**, in
/// the box and with no guard to meet, if both records have one count of the request's input rows.
pub proof fn lemma_follows_point(
    n: KeyParts,
    ps: (Seq<(i64, i64)>, Seq<(i64, i64)>),
    a1: MemAssert,
    a0: MemAssert,
    r1: Args,
    r0: (Mem, Args),
    pt: Point,
)
    requires
        follows(n, ps.0, ps.1, a1, a0),
        params_in(r1, ps.0) && params_in(r0.1, ps.1),
        r1.ints.contains_key(ParamId(n.past.count as nat)) && r0.1.ints.contains_key(
            ParamId(n.past.count as nat),
        ) ==> r1.ints[ParamId(n.past.count as nat)] == r0.1.ints[ParamId(n.past.count as nat)],
        a1 matches MemAssert::Stores { view, .. } && in_box(r1, pt, view.rank, view.bounds),
    ensures
        a0 matches MemAssert::Stores { view, .. } && point_ok(r0.0, r0.1, view, pt),
{
    reveal(follows);
    if let (MemAssert::Stores { view: v1, .. }, MemAssert::Stores { view: v0, .. }) = (a1, a0) {
        assert forall|c: int| 0 <= c < v0.rank implies match #[trigger] eval_linear(
            r0.1,
            pt,
            v0.bounds[c],
        ) {
            Some(b) => 0 <= pt[c] < b,
            None => false,
        } by {
            assert(bound_covers(n.past.count, ps.0, v1.bounds[c], ps.1, v0.bounds[c]));
            assert(eval_linear(r1, pt, v1.bounds[c]) matches Some(b) && 0 <= pt[c] < b);
            lemma_bound_covers(n.past.count, ps, v1.bounds[c], v0.bounds[c], r1, r0.1, pt);
        }
    }
}

/// One bound of `lemma_follows_point`.
proof fn lemma_bound_covers(
    p: u64,
    ps: (Seq<(i64, i64)>, Seq<(i64, i64)>),
    b1: Linear,
    b0: Linear,
    r1: Args,
    r0: Args,
    pt: Point,
)
    requires
        bound_covers(p, ps.0, b1, ps.1, b0),
        params_in(r1, ps.0) && params_in(r0, ps.1),
        r1.ints.contains_key(ParamId(p as nat)) && r0.ints.contains_key(ParamId(p as nat))
            ==> r1.ints[ParamId(p as nat)] == r0.ints[ParamId(p as nat)],
        eval_linear(r1, pt, b1) is Some,
    ensures
        eval_linear(r0, pt, b0) is Some && eval_linear(r1, pt, b1)->Some_0 <= eval_linear(
            r0,
            pt,
            b0,
        )->Some_0,
{
    reveal(bound_covers);
    if is_count(b1, p) && is_count(b0, p) && p < ps.1.len() {
        lemma_params_ints(r0, ps.1);
        lemma_count_read(b1, p, r1, pt);
        lemma_count(b0, p, r0, pt);
    } else {
        let m = choose|m: int| #[trigger] at_most(ps.0, b1, m) && at_least(ps.1, b0, m);
        reveal(at_most);
        reveal(at_least);
    }
}

/// A count that has a value has the parameter's.
pub proof fn lemma_count_read(l: Linear, p: u64, args: Args, pt: Point)
    requires
        is_count(l, p),
        eval_linear(args, pt, l) is Some,
    ensures
        args.ints.contains_key(ParamId(p as nat)) && eval_linear(args, pt, l) == Some(
            args.ints[ParamId(p as nat)],
        ),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    assert(l.terms[0] == (1int, Var::Param(ParamId(p as nat))));
}

/// The part that a term names has a size above 0.
pub proof fn lemma_part_size(ts: Seq<(i64, VarData)>)
    ensures
        part_of(ts) matches Some(a) ==> a.size > 0,
    decreases ts.len(),
{
    reveal(part_of);
    if ts.len() > 0 {
        lemma_part_size(ts.drop_first());
    }
}

// ---------------------------------------------------------------- The check
/// `in_a_part`, computed; the cells of `view`.
fn check_in_a_part(view: &ViewData, steps: &mut u64) -> (r: bool)
    ensures
        r == exists|c: int| 0 <= c < view.cells@.len() && cell_parted(#[trigger] view.cells@[c]),
{
    count(steps, view.cells.len() as u64);
    let mut c: usize = 0;
    while c < view.cells.len()
        invariant
            c <= view.cells@.len(),
            forall|i: int| 0 <= i < c ==> !cell_parted(#[trigger] view.cells@[i]),
        decreases view.cells@.len() - c,
    {
        let k = &view.cells[c];
        if k.offset.words.len() == 0 && part_of_x(&k.offset.linear.terms).is_some() {
            assert(cell_parted(view.cells@[c as int]));
            return true;
        }
        c += 1;
    }
    false
}

/// `in_a_part`, exactly, of a whole fact.
pub(crate) fn check_in_a_part_of_fact(a: &AssertData, steps: &mut u64) -> (r: bool)
    ensures
        r == in_a_part(*a),
{
    proof {
        reveal(in_a_part);
    }
    match a {
        AssertData::Stores { view, .. } => !by_param_x(a) && check_in_a_part(view, steps),
        _ => false,
    }
}

/// `cells_in_buffer_part`, soundly.
fn check_cells_in_buffer_part(view: &ViewData, s: u64) -> (r: bool)
    ensures
        r ==> cells_in_buffer_part(*view, s),
{
    let mut c: usize = 0;
    while c < view.cells.len()
        invariant
            c <= view.cells@.len(),
            forall|i: int|
                0 <= i < c ==> cell_parted(#[trigger] view.cells@[i]) && part_of(
                    view.cells@[i].offset.linear.terms@,
                )->0.param == s && reads_only_param(view.cells@[i].offset.linear.den(), s),
        decreases view.cells@.len() - c,
    {
        let k = &view.cells[c];
        let Some(part) = part_of_x(&k.offset.linear.terms) else {
            return false;
        };
        if k.offset.words.len() != 0 || part.param != s || !check_reads_only(&k.offset.linear, s) {
            return false;
        }
        c += 1;
    }
    proof {
        reveal(cells_in_buffer_part);
    }
    view.cells.len() > 0
}

/// `names_input` or `names_before`, soundly.
fn check_named_before(n: &KeyParts, ps: &Vec<(i64, i64)>, a: &AssertData) -> (r: bool)
    ensures
        r ==> names_input(*n, a.den()) || names_before(*n, ps@, a.den()),
{
    let (view, target) = match a {
        AssertData::Stores { view, target } => (view, target),
        _ => {
            return false;
        },
    };
    if view.bounds.len() < 2 {
        return false;
    }
    proof {
        reveal(AssertData::den);
        reveal(ViewData::den);
        assert(view.den().bounds[0] == view.bounds@[0].den() && view.den().bounds[1]
            == view.bounds@[1].den());
    }
    if check_is_constant(&target.group, 0) {
        return check_is_variable(&target.index, &VarData::Dim(1)) && check_is_count(
            &view.bounds[1],
            n.past.count,
        );
    }
    let one = match range_of(ps, &view.bounds[0]) {
        Some(r) => r.1 <= 1,
        None => false,
    };
    proof {
        reveal(at_most);
    }
    one && check_is_constant(&target.group, -3) && check_is_variable(
        &target.index,
        &VarData::Dim(0),
    ) && check_is_count(&view.bounds[1], n.back.count)
}

/// `bound_covers`, soundly.
fn check_bound_covers(
    p: u64,
    ps1: &Vec<(i64, i64)>,
    b1: &LinearData,
    ps0: &Vec<(i64, i64)>,
    b0: &LinearData,
) -> (r: bool)
    ensures
        r ==> bound_covers(p, ps1@, b1.den(), ps0@, b0.den()),
{
    proof {
        reveal(bound_covers);
    }
    if check_is_count(b1, p) && check_is_count(b0, p) && p < ps0.len() as u64 {
        return true;
    }
    match (range_of(ps1, b1), range_of(ps0, b0)) {
        (Some(r1), Some(r0)) => {
            let fits = r1.1 <= r0.0;
            proof {
                if fits {
                    lemma_at_least_down(ps0@, b0.den(), r0.0 as int, r1.1 as int);
                }
            }
            fits
        },
        _ => false,
    }
}

/// A term at least `m` is at least anything below.
proof fn lemma_at_least_down(ps: Seq<(i64, i64)>, l: Linear, m: int, n: int)
    requires
        at_least(ps, l, m),
        n <= m,
    ensures
        at_least(ps, l, n),
{
    reveal(at_least);
}

/// `follows`, soundly.
fn check_follows(
    n: &KeyParts,
    ps1: &Vec<(i64, i64)>,
    ps0: &Vec<(i64, i64)>,
    a1: &AssertData,
    a0: &AssertData,
    steps: &mut u64,
) -> (r: bool)
    ensures
        r ==> follows(*n, ps1@, ps0@, a1.den(), a0.den()),
{
    count(steps, 1);
    if !same_cells_x(a1, a0) {
        return false;
    }
    let (AssertData::Stores { view: v1, target: t1 }, AssertData::Stores { view: v0, target: t0 }) =
        (a1, a0) else {
        return false;
    };
    let input = check_is_constant(&t1.group, 0) && check_is_constant(&t0.group, 0)
        && check_is_variable(&t0.index, &VarData::Dim(1));
    let step = check_is_constant(&t1.group, -3) && check_is_constant(&t0.group, -2)
        && check_is_variable(&t0.index, &VarData::Dim(0));
    if !(input || step) || v0.guards.len() != 0 || v0.rank != v1.rank || v0.bounds.len()
        != v1.bounds.len() {
        return false;
    }
    count(steps, v1.bounds.len() as u64);
    let mut c: usize = 0;
    while c < v1.bounds.len()
        invariant
            c <= v1.bounds@.len() == v0.bounds@.len(),
            forall|i: int|
                0 <= i < c ==> bound_covers(
                    n.past.count,
                    ps1@,
                    (#[trigger] v1.bounds@[i]).den(),
                    ps0@,
                    v0.bounds@[i].den(),
                ),
        decreases v1.bounds@.len() - c,
    {
        if !check_bound_covers(n.past.count, ps1, &v1.bounds[c], ps0, &v0.bounds[c]) {
            return false;
        }
        c += 1;
    }
    proof {
        reveal(follows);
        reveal(AssertData::den);
        reveal(ViewData::den);
        assert forall|i: int| 0 <= i < v1.den().bounds.len() implies bound_covers(
            n.past.count,
            ps1@,
            #[trigger] v1.den().bounds[i],
            ps0@,
            v0.den().bounds[i],
        ) by {
            assert(v1.den().bounds[i] == v1.bounds@[i].den() && v0.den().bounds[i]
                == v0.bounds@[i].den());
        }
    }
    true
}

/// `passed_on`, soundly.
fn check_passed_on(
    d: &DeploymentData,
    n: &KeyParts,
    q: usize,
    a: &AssertData,
    p: usize,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len(),
        p < d.plans@.len(),
    ensures
        r ==> passed_on(*d, *n, q as int, *a, p as int),
{
    let view = match a {
        AssertData::Stores { view, .. } => view,
        _ => {
            return false;
        },
    };
    if view.cells.len() == 0 {
        return false;
    }
    match part_of_x(&view.cells[0].offset.linear.terms) {
        Some(part) if part.param < d.plans[p].frame.params.len() as u64 => {},
        _ => return false,
    }
    let xs = &d.plans[p].exit;
    let mut y: usize = 0;
    while y < xs.len()
        invariant
            q < d.plans@.len(),
            p < d.plans@.len(),
            *xs == d.plans@[p as int].exit,
            buffer_part_param(*a) < d.plans@[p as int].frame.params@.len(),
        decreases xs@.len() - y,
    {
        if check_follows(n, &d.plans[q].frame.params, &d.plans[p].frame.params, a, &xs[y], steps) {
            proof {
                reveal(passed_on);
                assert(xs@[y as int] == d.plans@[p as int].exit@[y as int]);
            }
            return true;
        }
        y += 1;
    }
    false
}

/// `buffer_part_kept_by`, soundly.
fn check_buffer_part_kept_by(
    d: &DeploymentData,
    n: &KeyParts,
    q: usize,
    a: &AssertData,
    p: usize,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len(),
        p < d.plans@.len(),
    ensures
        r ==> buffer_part_kept_by(*d, *n, q as int, *a, p as int),
{
    let one = match runs_last_step(&d.plans[p]) {
        Some(b) => b,
        None => {
            return false;
        },
    };
    if one && check_passed_on(d, n, q, a, p, steps) {
        return true;
    }
    let target = match a {
        AssertData::Stores { target, .. } => target,
        _ => {
            return false;
        },
    };
    let own = one && check_is_constant(&target.group, -3) == does_compute(&d.plans[p]);
    proof {
        reveal(AssertData::den);
    }
    match written_allocs(d, p, steps) {
        Some(w) => check_fact_cells_unwritten(d, p, a, &w, steps) && !own,
        None => false,
    }
}

fn refuse_buffer_part(q: usize, cause: &'static str, values: Vec<i64>) -> (r: Refusal) {
    Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site: Site {
            plan: Some(q as u64),
            unit: None,
            contract: None,
            buffer: None,
            port: None,
            node: None,
        },
        values,
    }
}

/// `buffer_part_form`, or the cause it is refused for.
fn find_buffer_part_fault(
    d: &DeploymentData,
    n: &KeyParts,
    q: usize,
    a: &AssertData,
    steps: &mut u64,
) -> (r: Option<&'static str>)
    requires
        q < d.plans@.len(),
    ensures
        r is None ==> buffer_part_form(*d, *n, q as int, *a),
{
    let (view, target) = match a {
        AssertData::Stores { view, target } => (view, target),
        _ => {
            return Some(CAUSE_BUFFER_PART_FORM);
        },
    };
    if view.cells.len() == 0 {
        return Some(CAUSE_BUFFER_PART_FORM);
    }
    let Some(part) = part_of_x(&view.cells[0].offset.linear.terms) else {
        return Some(CAUSE_BUFFER_PART_FORM);
    };
    let s = part.param;
    let pl = &d.plans[q];
    let one = matches!(runs_last_step(pl), Some(true));
    let found = s < pl.frame.params.len() as u64 && check_cells_in_buffer_part(view, s)
        && check_reads_only(&view.lane, s) && check_is_variable(&target.element, &VarData::Dim(2));
    if !found || view.bounds.len() < 3 || view.guards.len() != 0 || view.rank
        != view.bounds.len() as u64 || !check_view_fits(&pl.frame, view, steps) || !one
        || !does_compute(pl) {
        return Some(CAUSE_BUFFER_PART_FORM);
    }
    if !check_named_before(n, &pl.frame.params, a) {
        return Some(CAUSE_BUFFER_PART_NAME);
    }
    proof {
        reveal(buffer_part_form);
    }
    None
}

/// Entry fact `x` of plan `q` against every plan.
fn check_buffer_part_fact(
    d: &DeploymentData,
    n: &KeyParts,
    q: usize,
    x: usize,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        x < d.plans@[q as int].entry@.len(),
    ensures
        r is Ok ==> buffer_part_followed(*d, *n, q as int, x as int),
{
    proof {
        reveal(buffer_part_followed);
        reveal(in_a_part);
    }
    let a = &d.plans[q].entry[x];
    let view = match a {
        AssertData::Stores { view, .. } => view,
        _ => {
            return Ok(());
        },
    };
    if by_param_x(a) || !check_in_a_part(view, steps) {
        return Ok(());
    }
    if let Some(cause) = find_buffer_part_fault(d, n, q, a, steps) {
        return Err(refuse_buffer_part(q, cause, vec![x as i64]));
    }
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            q < d.plans@.len(),
            p <= d.plans@.len(),
            forall|i: int| 0 <= i < p ==> #[trigger] buffer_part_kept_by(*d, *n, q as int, *a, i),
        decreases d.plans@.len() - p,
    {
        if !check_buffer_part_kept_by(d, n, q, a, p, steps) {
            return Err(refuse_buffer_part(q, CAUSE_BUFFER_PART_LOST, vec![x as i64, p as i64]));
        }
        p += 1;
    }
    Ok(())
}

/// **Kept values in a request's part of a buffer**: `buffer_parts_followed` for the parameters `n`,
/// or the refusal naming the plan and fact that need it and the plan that does not pass the value
/// on.
pub fn check_kept_buffer_parts(d: &DeploymentData, n: &KeyParts, steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    ensures
        r is Ok ==> buffer_parts_followed(*d, *n),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|i: int, x: int|
                0 <= i < q && 0 <= x < d.plans@[i].entry@.len() ==> #[trigger] buffer_part_followed(
                    *d,
                    *n,
                    i,
                    x,
                ),
        decreases d.plans@.len() - q,
    {
        let es = &d.plans[q].entry;
        let mut x: usize = 0;
        while x < es.len()
            invariant
                q < d.plans@.len(),
                *es == d.plans@[q as int].entry,
                x <= es@.len(),
                forall|i: int| 0 <= i < x ==> #[trigger] buffer_part_followed(*d, *n, q as int, i),
            decreases es@.len() - x,
        {
            check_buffer_part_fact(d, n, q, x, steps)?;
            x += 1;
        }
        q += 1;
    }
    proof {
        reveal(buffer_parts_followed);
    }
    Ok(())
}

} // verus!
