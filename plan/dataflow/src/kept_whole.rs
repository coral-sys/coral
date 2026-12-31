//! Values that no request changes: **a plan that states such a value at its exit says all that any
//! plan's entry says of it.**
//!
//! `kept_stated` gives, for each stored value of an entry fact, that every plan states the value in
//! the same cells or leaves its allocations alone. It does not compare box, guards or the name of
//! the step. For a value that lasts from the load on (a weight on a device) they must be equal too,
//! or a later record would read rows, or a name, that no earlier record vouches for.
//!
//! **Which values** (`lasting`): the fact names the load step, by the key `(-1, 0)`, reads no word,
//! and every variable in it is read off the point or is a parameter that has one value in every
//! plan. So it says the same thing in every record. A plan for one request a record may write its
//! count of requests as a bound where the load plan writes 1 (`one_bound`).
//!
//! Three statements, each with its check:
//! - `lasting_stated`: a plan that states a lasting value of any plan's entry has an exit fact that
//!   says the same (`says_same`);
//! - `lasting_fits`: a lasting entry fact speaks of bytes inside the buffers it names;
//! - `load_states`: the plan that loads states every lasting entry fact of every plan that has no
//!   cell in host memory. A value that every plan leaves alone and none states has no source.
//!   `verify_plan` does not know which plan loads, so verified startup calls this one, with the
//!   number of the plan that the first record runs.
//!
//! **What is left to the engine**: record by record, the fact that the last plan before stated is
//! the later entry fact's source.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
use crate::exits_by_node::ExitsByNode;
use crate::kept_stated::{check_on_host, same_cells_x};
#[cfg(verus_keep_ghost)]
use crate::kept_stated::{kept_stated, on_host, same_cells, states};
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::each_part::all_answered;
use coral_plan_ir::each_part::{CheckExecutor, PerPartCheck, Sequential};
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
use coral_plan_ir::terms::{affine_eq, affines_eq, linear_eq, target_eq, view_eq};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::view_fits;
use coral_plan_analysis::inside::check_view_fits;
use coral_plan_analysis::int_params::param_is_fixed;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::param_fixed;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Refused: a plan states a lasting value of an entry fact with another box, guards or name
/// (`values` = the entry fact's index, the plan that states it).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_NOT_WHOLE: &'static str =
    "a plan states a value that lasts from the load on, but no exit fact of it has the box, the guards and the name of the entry fact";

/// Refused: a lasting entry fact may speak of bytes outside a buffer it names (`values` = the entry
/// fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_PAST_BUFFER: &'static str =
    "an entry fact about a value that lasts from the load on may name bytes outside its buffer";

/// Refused: the plan that loads does not state a lasting value of an entry fact (`values` = the
/// entry fact's index, the plan that loads).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_NOT_LOADED: &'static str =
    "the plan that loads has no exit fact that says what an entry fact says of a value that lasts from the load on";

/// Refused: the deployment has no plan of the number given as the one that loads (`values` = that
/// number).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_NO_LOAD_PLAN: &'static str = "no plan has the number given as the plan that loads";

// ---------------------------------------------------------------- What the plans say
/// Variable `v` has one value in every record at a point of `dims` coordinates: it is read off the
/// point, or is a parameter that has one value in every plan.
// verus-lint: allow(no-new-open-spec): one case each
pub open spec fn of_point(d: Deployment, v: Var, dims: nat) -> bool {
    match v {
        Var::Dim(x) => x.0 < dims,
        Var::Param(p) => param_fixed(d, p),
        Var::ItemDiv(m) | Var::ItemMod(m) => dims >= 1 && m > 0,
    }
}

/// Every variable of `l` has one value in every record.
#[verifier::opaque]
pub open spec fn linear_of_point(d: Deployment, l: Linear, dims: nat) -> bool {
    l.stride_terms.len() == 0 && forall|t: int|
        0 <= t < l.terms.len() ==> of_point(d, (#[trigger] l.terms[t]).1, dims)
}

/// `a` reads no word, and every variable of it has one value in every record.
// verus-lint: allow(no-new-open-spec): a length and `linear_of_point`
pub open spec fn term_of_point(d: Deployment, a: Affine, dims: nat) -> bool {
    a.words.len() == 0 && linear_of_point(d, a.linear, dims)
}

/// `a` is the constant `c`.
// verus-lint: allow(no-new-open-spec): three lengths and one equation
pub open spec fn constant_term(a: Affine, c: int) -> bool {
    a.words.len() == 0 && a.linear.terms.len() == 0 && a.linear.stride_terms.len() == 0
        && a.linear.constant == c
}

/// **A fact that says the same thing in every record**: it stores a value of the load step (its key
/// is `(-1, 0)`), and its box, guards, cells, lane and element have one value at a point, in every
/// record.
#[verifier::opaque]
pub open spec fn lasting(d: Deployment, a: MemAssert) -> bool {
    a matches MemAssert::Stores { view, target } && {
        &&& constant_term(target.group, -1) && constant_term(target.index, 0) && term_of_point(
            d,
            target.element,
            view.rank,
        )
        &&& linear_of_point(d, view.lane, view.rank)
        &&& forall|i: int|
            0 <= i < view.bounds.len() ==> linear_of_point(d, #[trigger] view.bounds[i], view.rank)
        &&& forall|i: int|
            0 <= i < view.guards.len() ==> term_of_point(d, #[trigger] view.guards[i], view.rank)
        &&& forall|i: int|
            0 <= i < view.cells.len() ==> term_of_point(
                d,
                (#[trigger] view.cells[i]).offset,
                view.rank,
            )
    }
}

/// Every term of `l` is a parameter that has one value in every plan.
#[verifier::opaque]
pub open spec fn of_params(d: Deployment, l: Linear) -> bool {
    l.stride_terms.len() == 0 && forall|t: int|
        0 <= t < l.terms.len() ==> (#[trigger] l.terms[t]).1 is Param && param_fixed(
            d,
            l.terms[t].1->Param_0,
        )
}

/// The parameters at their least values in plan 0: a parameter with one value in every plan has
/// that value.
// verus-lint: allow(no-new-open-spec): one map
pub open spec fn least_args(d: Deployment) -> Args {
    Args {
        ints: IMap::new(|p: ParamId| param_fixed(d, p), |p: ParamId| d.plans[0].frame.params[p].lo),
        base: IMap::empty(),
    }
}

/// The two bounds are one number in every record, as text or by the parameters' values.
#[verifier::opaque]
pub open spec fn one_bound(d: Deployment, l1: Linear, l0: Linear) -> bool {
    l1 == l0 || of_params(d, l1) && of_params(d, l0) && eval_linear(least_args(d), Seq::empty(), l1)
        == eval_linear(least_args(d), Seq::empty(), l0)
}

/// The two facts say one thing: the same cells (`same_cells`), box, guards and name.
#[verifier::opaque]
pub open spec fn says_same(d: Deployment, a1: MemAssert, a0: MemAssert) -> bool {
    same_cells(a1, a0) && match (a1, a0) {
        (
            MemAssert::Stores { view: v1, target: t1 },
            MemAssert::Stores { view: v0, target: t0 },
        ) => v1.rank == v0.rank && v1.bounds.len() == v0.bounds.len() && (forall|i: int|
            0 <= i < v1.bounds.len() ==> one_bound(d, #[trigger] v1.bounds[i], v0.bounds[i]))
            && v1.guards == v0.guards && t1.group == t0.group && t1.index == t0.index,
        _ => false,
    }
}

/// Plan `p`'s exit states `a` whole.
#[verifier::opaque]
pub open spec fn states_whole(d: DeploymentData, p: int, a: AssertData) -> bool {
    exists|y: int|
        0 <= y < d.plans@[p].exit@.len() && says_same(
            d.den(),
            a.den(),
            #[trigger] d.plans@[p].exit@[y].den(),
        )
}

/// **A plan that states a lasting entry fact of any plan states it whole.**
#[verifier::opaque]
pub open spec fn lasting_stated(d: DeploymentData) -> bool {
    forall|q: int, x: int, p: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && 0 <= p < d.plans@.len()
            && lasting(d.den(), d.plans@[q].entry@[x].den()) && #[trigger] states(
            d,
            p,
            d.plans@[q].entry@[x],
        ) ==> states_whole(d, p, d.plans@[q].entry@[x])
}

/// **A lasting entry fact speaks of bytes inside its buffers.**
#[verifier::opaque]
pub open spec fn lasting_fits(d: DeploymentData) -> bool {
    forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && lasting(
            d.den(),
            #[trigger] d.plans@[q].entry@[x].den(),
        ) ==> view_fits(d.plans@[q].frame, d.plans@[q].entry@[x]->Stores_view)
}

/// No cell of entry fact `a` of plan `q` lies in host memory.
#[verifier::opaque]
pub open spec fn off_host(d: DeploymentData, q: int, a: AssertData) -> bool {
    a matches AssertData::Stores { view, .. } && view.cells@.len() > 0 && forall|c: int|
        0 <= c < view.cells@.len() ==> !on_host(d, q, (#[trigger] view.cells@[c]).buffer.0)
}

/// **Plan `load` states whole every lasting entry fact of every plan**, but the weights' files,
/// which it reads.
#[verifier::opaque]
pub open spec fn load_states(d: DeploymentData, load: int) -> bool {
    forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && lasting(
            d.den(),
            (#[trigger] d.plans@[q].entry@[x]).den(),
        ) && off_host(d, q, d.plans@[q].entry@[x]) ==> states_whole(d, load, d.plans@[q].entry@[x])
}

/// The three checks about lasting facts, for a session whose first record runs plan `load`.
// verus-lint: allow(no-new-open-spec): a conjunction of opaque parts
pub open spec fn lasting_checked(d: DeploymentData, load: int) -> bool {
    kept_stated(d) && lasting_stated(d) && lasting_fits(d) && load_states(d, load)
}

// ---------------------------------------------------------------- Terms
/// Parameter `p`'s one value, exactly when it has one in every plan.
fn find_fixed_value(d: &DeploymentData, p: u64) -> (r: Option<i64>)
    ensures
        r is Some == param_fixed(d.den(), ParamId(p as nat)),
        r matches Some(v) ==> least_args(d.den()).ints.contains_key(ParamId(p as nat))
            && least_args(d.den()).ints[ParamId(p as nat)] == v,
{
    if !param_is_fixed(d, p) {
        return None;
    }
    proof {
        lemma_first_param(*d, p);
    }
    let ps = &d.plans[0].frame.params;
    if p >= ps.len() as u64 {
        return None;
    }
    Some(ps[p as usize].0)
}

/// A parameter of one value has a range in plan 0's data, whose least is the core's.
proof fn lemma_first_param(d: DeploymentData, p: u64)
    requires
        param_fixed(d.den(), ParamId(p as nat)),
    ensures
        d.plans@.len() > 0,
        p < d.plans@[0].frame.params@.len(),
        least_args(d.den()).ints.contains_key(ParamId(p as nat)),
        least_args(d.den()).ints[ParamId(p as nat)] == d.plans@[0].frame.params@[p as int].0,
{
    reveal(param_fixed);
    reveal(PlanData::den);
    reveal(FrameData::den);
    let g = d.den();
    assert(g.plans.len() == d.plans@.len());
    assert(g.plans[0] == d.plans@[0].den());
    assert(g.plans[0].frame.params.contains_key(ParamId(p as nat)));
    assert(g.plans[0].frame.params[ParamId(p as nat)].lo == d.plans@[0].frame.params@[p as int].0);
}

/// The value of `l` in every record, when it names only parameters of one value and the value fits
/// a machine word.
fn find_one_value(d: &DeploymentData, l: &LinearData, steps: &mut u64) -> (r: Option<i64>)
    ensures
        r matches Some(v) ==> of_params(d.den(), l.den()) && eval_linear(
            least_args(d.den()),
            Seq::empty(),
            l.den(),
        ) == Some(v as int),
{
    if l.stride_terms.len() != 0 {
        return None;
    }
    let ghost (g, ts) = (d.den(), l.den().terms);
    let mut sum: i64 = 0;
    let mut t: usize = 0;
    while t < l.terms.len()
        invariant
            t <= l.terms@.len(),
            g == d.den(),
            ts == l.den().terms,
            sum_terms(least_args(g), Seq::empty(), ts, t as nat) == Some(sum as int),
            forall|i: int|
                0 <= i < t ==> (#[trigger] ts[i]).1 is Param && param_fixed(g, ts[i].1->Param_0),
        decreases l.terms@.len() - t,
    {
        count(steps, d.plans.len() as u64);
        let v = match &l.terms[t].1 {
            VarData::Param(p) => find_fixed_value(d, p.0)?,
            _ => return None,
        };
        assert(ts[t as int] == (l.terms@[t as int].0 as int, l.terms@[t as int].1.den()));
        sum = sum.checked_add(l.terms[t].0.checked_mul(v)?)?;
        t += 1;
    }
    proof {
        reveal(of_params);
        assert(l.den().stride_terms.len() == 0);
        assert(sum_strides(least_args(g), Seq::empty(), l.den().stride_terms, 0) == Some(0int));
    }
    l.constant.checked_add(sum)
}

/// `of_point`, exactly.
fn check_of_point(d: &DeploymentData, v: &VarData, dims: u64, steps: &mut u64) -> (r: bool)
    ensures
        r == of_point(d.den(), v.den(), dims as nat),
{
    match v {
        VarData::Dim(x) => *x < dims,
        VarData::Param(p) => {
            count(steps, d.plans.len() as u64);
            param_is_fixed(d, p.0)
        },
        VarData::ItemDiv(m) | VarData::ItemMod(m) => dims >= 1 && *m > 0,
    }
}

/// `linear_of_point`, exactly.
pub(crate) fn check_linear_of_point(
    d: &DeploymentData,
    l: &LinearData,
    dims: u64,
    steps: &mut u64,
) -> (r: bool)
    ensures
        r == linear_of_point(d.den(), l.den(), dims as nat),
{
    proof {
        reveal(linear_of_point);
    }
    if l.stride_terms.len() != 0 {
        assert(l.den().stride_terms.len() != 0);
        return false;
    }
    let ghost ts = l.den().terms;
    let mut t: usize = 0;
    while t < l.terms.len()
        invariant
            t <= l.terms@.len(),
            ts == l.den().terms,
            forall|i: int| 0 <= i < t ==> of_point(d.den(), (#[trigger] ts[i]).1, dims as nat),
        decreases l.terms@.len() - t,
    {
        assert(ts[t as int].1 == l.terms@[t as int].1.den());
        if !check_of_point(d, &l.terms[t].1, dims, steps) {
            proof {
                reveal(linear_of_point);
                assert(!of_point(d.den(), l.den().terms[t as int].1, dims as nat));
            }
            return false;
        }
        t += 1;
    }
    true
}

/// `term_of_point`, exactly.
pub(crate) fn check_term_of_point(
    d: &DeploymentData,
    a: &AffineData,
    dims: u64,
    steps: &mut u64,
) -> (r: bool)
    ensures
        r == term_of_point(d.den(), a.den(), dims as nat),
{
    a.words.len() == 0 && check_linear_of_point(d, &a.linear, dims, steps)
}

/// `constant_term`, exactly.
fn check_constant_term(a: &AffineData, c: i64) -> (r: bool)
    ensures
        r == constant_term(a.den(), c as int),
{
    a.words.len() == 0 && a.linear.terms.len() == 0 && a.linear.stride_terms.len() == 0
        && a.linear.constant == c
}

// ---------------------------------------------------------------- A lasting fact
/// Every bound has one value at a point, in every record.
spec fn bounds_last(d: Deployment, bs: Seq<Linear>, dims: nat) -> bool {
    forall|i: int| 0 <= i < bs.len() ==> linear_of_point(d, #[trigger] bs[i], dims)
}

/// So has every guard.
spec fn guards_last(d: Deployment, gs: Seq<Affine>, dims: nat) -> bool {
    forall|i: int| 0 <= i < gs.len() ==> term_of_point(d, #[trigger] gs[i], dims)
}

/// So has every cell's offset.
spec fn cells_last(d: Deployment, cs: Seq<Cell>, dims: nat) -> bool {
    forall|i: int| 0 <= i < cs.len() ==> term_of_point(d, (#[trigger] cs[i]).offset, dims)
}

/// `lasting`, list by list.
proof fn lemma_lasting_parts(d: Deployment, v: coral_spec::execution::memory::View, t: TargetName)
    ensures
        lasting(d, MemAssert::Stores { view: v, target: t }) == (constant_term(t.group, -1)
            && constant_term(t.index, 0) && term_of_point(d, t.element, v.rank) && linear_of_point(
            d,
            v.lane,
            v.rank,
        ) && bounds_last(d, v.bounds, v.rank) && guards_last(d, v.guards, v.rank) && cells_last(
            d,
            v.cells,
            v.rank,
        )),
{
    reveal(lasting);
}

/// `bounds_last`, exactly.
fn check_bounds_last(d: &DeploymentData, bs: &Vec<LinearData>, dims: u64, steps: &mut u64) -> (r:
    bool)
    ensures
        r == bounds_last(d.den(), linears_den(bs@), dims as nat),
{
    let ghost all = linears_den(bs@);
    let mut k: usize = 0;
    while k < bs.len()
        invariant
            k <= bs@.len(),
            all == linears_den(bs@),
            forall|i: int| 0 <= i < k ==> linear_of_point(d.den(), #[trigger] all[i], dims as nat),
        decreases bs@.len() - k,
    {
        assert(all[k as int] == bs@[k as int].den());
        if !check_linear_of_point(d, &bs[k], dims, steps) {
            return false;
        }
        k += 1;
    }
    true
}

/// `guards_last`, exactly.
fn check_guards_last(d: &DeploymentData, gs: &Vec<AffineData>, dims: u64, steps: &mut u64) -> (r:
    bool)
    ensures
        r == guards_last(d.den(), affines_den(gs@), dims as nat),
{
    let ghost all = affines_den(gs@);
    let mut k: usize = 0;
    while k < gs.len()
        invariant
            k <= gs@.len(),
            all == affines_den(gs@),
            forall|i: int| 0 <= i < k ==> term_of_point(d.den(), #[trigger] all[i], dims as nat),
        decreases gs@.len() - k,
    {
        assert(all[k as int] == gs@[k as int].den());
        if !check_term_of_point(d, &gs[k], dims, steps) {
            return false;
        }
        k += 1;
    }
    true
}

/// `cells_last`, exactly.
fn check_cells_last(d: &DeploymentData, cs: &Vec<CellData>, dims: u64, steps: &mut u64) -> (r: bool)
    ensures
        r == cells_last(d.den(), cells_den(cs@), dims as nat),
{
    let ghost all = cells_den(cs@);
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            k <= cs@.len(),
            all == cells_den(cs@),
            forall|i: int|
                0 <= i < k ==> term_of_point(d.den(), (#[trigger] all[i]).offset, dims as nat),
        decreases cs@.len() - k,
    {
        assert(all[k as int] == cs@[k as int].den());
        if !check_term_of_point(d, &cs[k].offset, dims, steps) {
            return false;
        }
        k += 1;
    }
    true
}

/// `lasting`, exactly: the checks skip every other fact, so they need its false too.
pub fn lasting_x(d: &DeploymentData, a: &AssertData, steps: &mut u64) -> (r: bool)
    ensures
        r == lasting(d.den(), a.den()),
{
    count(steps, 1);
    proof {
        reveal(AssertData::den);
        reveal(ViewData::den);
    }
    match a {
        AssertData::Stores { view, target } => {
            proof {
                lemma_lasting_parts(d.den(), view.den(), target.den());
            }
            let n = view.rank;
            check_constant_term(&target.group, -1) && check_constant_term(&target.index, 0)
                && check_term_of_point(d, &target.element, n, steps) && check_linear_of_point(
                d,
                &view.lane,
                n,
                steps,
            ) && check_bounds_last(d, &view.bounds, n, steps) && check_guards_last(
                d,
                &view.guards,
                n,
                steps,
            ) && check_cells_last(d, &view.cells, n, steps)
        },
        _ => {
            proof {
                reveal(lasting);
            }
            false
        },
    }
}

/// `off_host`, exactly.
pub fn off_host_x(d: &DeploymentData, q: usize, a: &AssertData, steps: &mut u64) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r == off_host(*d, q as int, *a),
{
    proof {
        reveal(off_host);
    }
    match a {
        AssertData::Stores { view, .. } => {
            count(steps, view.cells.len() as u64);
            let mut c: usize = 0;
            while c < view.cells.len()
                invariant
                    q < d.plans@.len(),
                    a is Stores && a->Stores_view == *view,
                    c <= view.cells@.len(),
                    forall|i: int|
                        0 <= i < c ==> !on_host(*d, q as int, (#[trigger] view.cells@[i]).buffer.0),
                decreases view.cells@.len() - c,
            {
                if check_on_host(d, q, view.cells[c].buffer.0) {
                    proof {
                        reveal(off_host);
                        assert(on_host(*d, q as int, view.cells@[c as int].buffer.0));
                    }
                    return false;
                }
                c += 1;
            }
            c > 0
        },
        _ => false,
    }
}

/// `off_host_x` for a caller that Verus does not check. `None`: `d` has no plan `q`.
pub fn off_host_at(d: &DeploymentData, q: usize, a: &AssertData, steps: &mut u64) -> (r: Option<
    bool,
>)
    ensures
        r is None <==> q >= d.plans@.len(),
        r matches Some(off) ==> off == off_host(*d, q as int, *a),
{
    if q < d.plans.len() {
        Some(off_host_x(d, q, a, steps))
    } else {
        None
    }
}

// ---------------------------------------------------------------- Two facts
/// `one_bound`, soundly.
fn check_equal_bounds(d: &DeploymentData, l1: &LinearData, l0: &LinearData, steps: &mut u64) -> (r:
    bool)
    ensures
        r ==> one_bound(d.den(), l1.den(), l0.den()),
{
    proof {
        reveal(one_bound);
    }
    if linear_eq(l1, l0) {
        return true;
    }
    match (find_one_value(d, l1, steps), find_one_value(d, l0, steps)) {
        (Some(v), Some(w)) => v == w,
        _ => false,
    }
}

/// The two boxes are one in every record.
fn check_same_bounds(
    d: &DeploymentData,
    b1: &Vec<LinearData>,
    b0: &Vec<LinearData>,
    steps: &mut u64,
) -> (r: bool)
    ensures
        r ==> b1@.len() == b0@.len() && forall|i: int|
            0 <= i < b1@.len() ==> one_bound(
                d.den(),
                #[trigger] linears_den(b1@)[i],
                linears_den(b0@)[i],
            ),
{
    if b1.len() != b0.len() {
        return false;
    }
    let mut k: usize = 0;
    while k < b1.len()
        invariant
            k <= b1@.len(),
            b1@.len() == b0@.len(),
            forall|i: int|
                0 <= i < k ==> one_bound(
                    d.den(),
                    #[trigger] linears_den(b1@)[i],
                    linears_den(b0@)[i],
                ),
        decreases b1@.len() - k,
    {
        assert(linears_den(b1@)[k as int] == b1@[k as int].den() && linears_den(b0@)[k as int]
            == b0@[k as int].den());
        if !check_equal_bounds(d, &b1[k], &b0[k], steps) {
            return false;
        }
        k += 1;
    }
    true
}

/// `says_same`, soundly, of two facts in the same cells.
fn check_says_same(d: &DeploymentData, a1: &AssertData, a0: &AssertData, steps: &mut u64) -> (r:
    bool)
    requires
        same_cells(a1.den(), a0.den()),
    ensures
        r ==> says_same(d.den(), a1.den(), a0.den()),
{
    proof {
        reveal(says_same);
        reveal(AssertData::den);
        reveal(ViewData::den);
    }
    match (a1, a0) {
        (
            AssertData::Stores { view: v1, target: t1 },
            AssertData::Stores { view: v0, target: t0 },
        ) => {
            let one_box = check_same_bounds(d, &v1.bounds, &v0.bounds, steps);
            one_box && v1.rank == v0.rank && affines_eq(&v1.guards, &v0.guards) && affine_eq(
                &t1.group,
                &t0.group,
            ) && affine_eq(&t1.index, &t0.index)
        },
        _ => false,
    }
}

/// What a plan's exit facts say of an entry fact.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HowStated {
    /// Some exit fact says what it says (`states_whole`).
    Whole,
    /// An exit fact lies in the same cells and none says the same.
    Partly,
    /// No exit fact lies in the same cells.
    Not,
}

/// Plan `p` does not state `a` where `ys` has every exit fact in its cells and none of them is.
proof fn lemma_none_near(d: DeploymentData, p: int, a: AssertData, ys: Seq<usize>)
    requires
        forall|y: int|
            0 <= y < d.plans@[p].exit@.len() && same_cells(
                a.den(),
                #[trigger] d.plans@[p].exit@[y].den(),
            ) ==> ys.contains(y as usize),
        forall|j: int|
            0 <= j < ys.len() && #[trigger] ys[j] < d.plans@[p].exit@.len() ==> !same_cells(
                a.den(),
                d.plans@[p].exit@[ys[j] as int].den(),
            ),
        d.plans@[p].exit@.len() <= usize::MAX,
    ensures
        !states(d, p, a),
{
    reveal(states);
    let xs = d.plans@[p].exit@;
    assert forall|y: int| 0 <= y < xs.len() implies !same_cells(
        a.den(),
        #[trigger] xs[y].den(),
    ) by {
        if same_cells(a.den(), xs[y].den()) {
            let j = choose|j: int| 0 <= j < ys.len() && ys[j] == y as usize;
            assert(ys[j] < xs.len());
        }
    }
}

/// How plan `p` states `a`, by the exit facts that `exits` has near it.
fn how_stated(
    d: &DeploymentData,
    p: usize,
    a: &AssertData,
    exits: &ExitsByNode,
    steps: &mut u64,
) -> (r: HowStated)
    requires
        p < d.plans@.len(),
        exits.lists_all(d.plans@[p as int].exit@),
    ensures
        r is Whole ==> states_whole(*d, p as int, *a),
        r is Not ==> !states(*d, p as int, *a),
{
    let xs = &d.plans[p].exit;
    let ys = exits.near(a, Ghost(xs@));
    count(steps, 1);
    count(steps, ys.len() as u64);
    let mut met = false;
    let mut i: usize = 0;
    while i < ys.len()
        invariant
            p < d.plans@.len(),
            *xs == d.plans@[p as int].exit,
            i <= ys@.len(),
            !met ==> forall|j: int|
                0 <= j < i && #[trigger] ys@[j] < xs@.len() ==> !same_cells(
                    a.den(),
                    xs@[ys@[j] as int].den(),
                ),
        decreases ys@.len() - i,
    {
        let y = ys[i];
        if y < xs.len() && same_cells_x(a, &xs[y]) {
            if check_says_same(d, a, &xs[y], steps) {
                proof {
                    reveal(states_whole);
                    assert(says_same(d.den(), a.den(), d.plans@[p as int].exit@[y as int].den()));
                }
                return HowStated::Whole;
            }
            met = true;
        }
        i += 1;
    }
    if met {
        HowStated::Partly
    } else {
        proof {
            assert(xs.len() == xs@.len());
            lemma_none_near(*d, p as int, *a, ys@);
        }
        HowStated::Not
    }
}

/// `exits` has the exit facts of each plan.
spec fn all_exits_listed(d: DeploymentData, exits: Seq<ExitsByNode>) -> bool {
    exits.len() == d.plans@.len() && forall|p: int|
        0 <= p < exits.len() ==> (#[trigger] exits[p]).lists_all(d.plans@[p].exit@)
}

/// The exit facts of a plan, by their nodes, asked of every plan.
struct PlanExits<'a> {
    d: &'a DeploymentData,
}

impl PerPartCheck for PlanExits<'_> {
    type Output = ExitsByNode;

    type Error = Refusal;

    closed spec fn askable(&self) -> bool {
        true
    }

    closed spec fn parts(&self) -> int {
        self.d.plans@.len() as int
    }

    closed spec fn answered(&self, p: int, yes: ExitsByNode) -> bool {
        yes.lists_all(self.d.plans@[p].exit@)
    }

    fn ask(&self, p: usize, steps: &mut u64) -> (r: Result<ExitsByNode, Refusal>) {
        Ok(ExitsByNode::of(self.d.plans[p].exit.as_slice(), steps))
    }
}

/// The exit facts of every plan, by their nodes.
fn list_all_exits<'a, H: CheckExecutor<'a>>(
    d: &'a DeploymentData,
    hands: &H,
    steps: &mut u64,
) -> (r: Result<Vec<ExitsByNode>, Refusal>)
    ensures
        r matches Ok(x) ==> all_exits_listed(*d, x@),
{
    let question = PlanExits { d };
    let ghost asked = question;
    let all = hands.every(question, d.plans.len(), steps)?;
    proof {
        reveal(all_answered);
        assert forall|p: int| 0 <= p < all@.len() implies (#[trigger] all@[p]).lists_all(
            d.plans@[p].exit@,
        ) by {
            assert(asked.answered(p, all@[p]));
        }
    }
    Ok(all)
}

/// `how_stated` for a caller that Verus does not check, who asks many facts of one deployment.
pub struct StatedBy<'a> {
    d: &'a DeploymentData,
    exits: Vec<ExitsByNode>,
}

impl<'a> StatedBy<'a> {
    #[verifier::type_invariant]
    spec fn listed(self) -> bool {
        all_exits_listed(*self.d, self.exits@)
    }

    /// The deployment that is asked.
    pub closed spec fn of(self) -> DeploymentData {
        *self.d
    }

    /// Lists the exit facts of `d`.
    ///
    /// # Errors
    /// None: a list of exit facts refuses nothing.
    pub fn plans(d: &'a DeploymentData, steps: &mut u64) -> (r: Result<StatedBy<'a>, Refusal>)
        ensures
            r matches Ok(x) ==> x.of() == *d,
    {
        Ok(StatedBy { d, exits: list_all_exits(d, &Sequential, steps)? })
    }

    /// How plan `p` states `a`. `None`: there is no plan `p`.
    pub fn at(&self, p: usize, a: &AssertData, steps: &mut u64) -> (r: Option<HowStated>)
        ensures
            r is None <==> p >= self.of().plans@.len(),
            r == Some(HowStated::Whole) ==> states_whole(self.of(), p as int, *a),
            r == Some(HowStated::Not) ==> !states(self.of(), p as int, *a),
    {
        proof {
            use_type_invariant(self);
        }
        if p < self.d.plans.len() {
            Some(how_stated(self.d, p, a, &self.exits[p], steps))
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------- The checks
fn refuse_lasting(q: usize, values: Vec<i64>, cause: &'static str) -> (r: Refusal) {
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

/// Entry fact `x` of plan `q`, if it is lasting, fits its buffers, and every plan that states it
/// states it whole.
spec fn fact_kept(d: DeploymentData, q: int, x: int) -> bool {
    let a = d.plans@[q].entry@[x];
    lasting(d.den(), a.den()) ==> view_fits(d.plans@[q].frame, a->Stores_view) && forall|p: int|
        0 <= p < d.plans@.len() && #[trigger] states(d, p, a) ==> states_whole(d, p, a)
}

/// The plan before `q` has entry fact `x` too, word for word. What the plans state of it was asked
/// there.
fn asked_before(d: &DeploymentData, q: usize, x: usize) -> (r: bool)
    requires
        q < d.plans@.len(),
        x < d.plans@[q as int].entry@.len(),
    ensures
        r ==> q > 0 && x < d.plans@[q - 1].entry@.len() && d.plans@[q - 1].entry@[x as int].den()
            == d.plans@[q as int].entry@[x as int].den(),
{
    if q == 0 || x >= d.plans[q - 1].entry.len() {
        return false;
    }
    proof {
        reveal(AssertData::den);
    }
    match (&d.plans[q - 1].entry[x], &d.plans[q].entry[x]) {
        (
            AssertData::Stores { view: v0, target: t0 },
            AssertData::Stores { view: v1, target: t1 },
        ) => target_eq(t0, t1) && view_eq(v0, v1),
        _ => false,
    }
}

/// Entry fact `x` of plan `q` is kept if the plan before has a fact at the same place and that one
/// is, or if it has none there. What the plans state of a fact that both have is asked in the plan
/// before, so each plan can be asked by itself (`lemma_kept_plan_by_plan`).
spec fn kept_after(d: DeploymentData, q: int, x: int) -> bool {
    (q > 0 && x < d.plans@[q - 1].entry@.len() ==> fact_kept(d, q - 1, x)) ==> fact_kept(d, q, x)
}

/// `kept_after`, soundly.
fn check_fact(
    d: &DeploymentData,
    q: usize,
    x: usize,
    exits: &Vec<ExitsByNode>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        x < d.plans@[q as int].entry@.len(),
        all_exits_listed(*d, exits@),
    ensures
        r is Ok ==> kept_after(*d, q as int, x as int),
{
    let a = &d.plans[q].entry[x];
    if !lasting_x(d, a, steps) {
        return Ok(());
    }
    let fits = match a {
        AssertData::Stores { view, .. } => check_view_fits(&d.plans[q].frame, view, steps),
        _ => false,
    };
    if !fits {
        return Err(refuse_lasting(q, vec![x as i64], CAUSE_PAST_BUFFER));
    }
    count(steps, 1);
    if asked_before(d, q, x) {
        proof {
            let b = d.plans@[q - 1].entry@[x as int];
            if fact_kept(*d, q - 1, x as int) {
                assert forall|p: int|
                    0 <= p < d.plans@.len() && #[trigger] states(*d, p, *a) implies states_whole(
                    *d,
                    p,
                    *a,
                ) by {
                    reveal(states);
                    reveal(states_whole);
                    assert(states(*d, p, b));
                    assert(states_whole(*d, p, b));
                }
            }
        }
        return Ok(());
    }
    let n = d.plans.len();
    let mut p: usize = 0;
    while p < n
        invariant
            n == d.plans@.len(),
            p <= n,
            q < n,
            x < d.plans@[q as int].entry@.len(),
            *a == d.plans@[q as int].entry@[x as int],
            all_exits_listed(*d, exits@),
            forall|i: int| 0 <= i < p && #[trigger] states(*d, i, *a) ==> states_whole(*d, i, *a),
        decreases n - p,
    {
        if matches!(how_stated(d, p, a, &exits[p], steps), HowStated::Partly) {
            return Err(refuse_lasting(q, vec![x as i64, p as i64], CAUSE_NOT_WHOLE));
        }
        p += 1;
    }
    Ok(())
}

/// `kept_after`, asked of each plan's entry facts.
struct PlanLasting<'a> {
    d: &'a DeploymentData,
    exits: Vec<ExitsByNode>,
}

impl PerPartCheck for PlanLasting<'_> {
    type Output = ();

    type Error = Refusal;

    closed spec fn askable(&self) -> bool {
        all_exits_listed(*self.d, self.exits@)
    }

    closed spec fn parts(&self) -> int {
        self.d.plans@.len() as int
    }

    closed spec fn answered(&self, q: int, yes: ()) -> bool {
        forall|x: int|
            0 <= x < self.d.plans@[q].entry@.len() ==> #[trigger] kept_after(*self.d, q, x)
    }

    fn ask(&self, q: usize, steps: &mut u64) -> (r: Result<(), Refusal>) {
        let m = self.d.plans[q].entry.len();
        let mut x: usize = 0;
        while x < m
            invariant
                q < self.d.plans@.len() && all_exits_listed(*self.d, self.exits@),
                m == self.d.plans@[q as int].entry@.len(),
                x <= m,
                forall|i: int| 0 <= i < x ==> #[trigger] kept_after(*self.d, q as int, i),
            decreases m - x,
        {
            check_fact(self.d, q, x, &self.exits, steps)?;
            x += 1;
        }
        Ok(())
    }
}

/// Where each plan's facts are kept after those of the plan before, all are: the first plan has
/// none before it.
proof fn lemma_kept_plan_by_plan(all: PlanLasting<'_>, yeses: Seq<()>, q: int)
    requires
        all_answered(all, yeses) && 0 <= q < all.d.plans@.len(),
    ensures
        forall|x: int| 0 <= x < all.d.plans@[q].entry@.len() ==> #[trigger] fact_kept(*all.d, q, x),
    decreases q,
{
    reveal(all_answered);
    if q > 0 {
        lemma_kept_plan_by_plan(all, yeses, q - 1);
    }
    assert(all.answered(q, yeses[q]));
    assert forall|x: int| 0 <= x < all.d.plans@[q].entry@.len() implies #[trigger] fact_kept(
        *all.d,
        q,
        x,
    ) by {
        assert(kept_after(*all.d, q, x));
    }
}

/// **Whoever states a value that lasts from the load on says all of it, and it lies inside its
/// buffers**: `lasting_stated` and `lasting_fits`, or the refusal naming the first entry fact and
/// the plan that states less. `hands` ask it of the plans.
pub fn check_kept_whole<'a, H: CheckExecutor<'a>>(
    d: &'a DeploymentData,
    hands: &H,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> lasting_stated(*d) && lasting_fits(*d),
{
    let question = PlanLasting { d, exits: list_all_exits(d, hands, steps)? };
    let ghost asked = question;
    let _yeses = hands.every(question, d.plans.len(), steps)?;
    proof {
        assert forall|i: int, x: int|
            0 <= i < d.plans@.len() && 0 <= x
                < d.plans@[i].entry@.len() implies #[trigger] fact_kept(*d, i, x) by {
            lemma_kept_plan_by_plan(asked, _yeses@, i);
        }
        lemma_facts_kept(*d);
    }
    Ok(())
}

/// Fact by fact, the two statements.
proof fn lemma_facts_kept(d: DeploymentData)
    requires
        forall|i: int, x: int|
            0 <= i < d.plans@.len() && 0 <= x < d.plans@[i].entry@.len() ==> #[trigger] fact_kept(
                d,
                i,
                x,
            ),
    ensures
        lasting_stated(d) && lasting_fits(d),
{
    assert(lasting_stated(d)) by {
        reveal(lasting_stated);
        assert forall|q: int, x: int, p: int|
            0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && 0 <= p < d.plans@.len()
                && lasting(d.den(), d.plans@[q].entry@[x].den()) && #[trigger] states(
                d,
                p,
                d.plans@[q].entry@[x],
            ) implies states_whole(d, p, d.plans@[q].entry@[x]) by {
            assert(fact_kept(d, q, x));
        }
    }
    assert(lasting_fits(d)) by {
        reveal(lasting_fits);
        assert forall|q: int, x: int|
            0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && lasting(
                d.den(),
                (#[trigger] d.plans@[q].entry@[x]).den(),
            ) implies view_fits(d.plans@[q].frame, d.plans@[q].entry@[x]->Stores_view) by {
            assert(fact_kept(d, q, x));
        }
    }
}

/// Entry fact `x` of plan `q`, if it is lasting and has no cell in host memory, is stated whole by
/// plan `load`.
spec fn fact_loaded(d: DeploymentData, load: int, q: int, x: int) -> bool {
    let a = d.plans@[q].entry@[x];
    lasting(d.den(), a.den()) && off_host(d, q, a) ==> states_whole(d, load, a)
}

/// **The plan that loads states every value that lasts from the load on**: `load_states` of plan
/// `load`, or the refusal naming the entry fact it does not state. Verified startup calls it with
/// the number of the plan that the first record runs.
pub fn check_load_states(d: &DeploymentData, load: usize, steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    ensures
        r is Ok ==> load < d.plans@.len() && load_states(*d, load as int),
{
    let n = d.plans.len();
    if load >= n {
        return Err(
            Refusal::Failed {
                rule: Rule::ReachingDefs,
                cause: CAUSE_NO_LOAD_PLAN,
                site: Site {
                    plan: None,
                    unit: None,
                    contract: None,
                    buffer: None,
                    port: None,
                    node: None,
                },
                values: vec![load as i64],
            },
        );
    }
    let exits = ExitsByNode::of(d.plans[load].exit.as_slice(), steps);
    let mut q: usize = 0;
    while q < n
        invariant
            n == d.plans@.len(),
            load < n && exits.lists_all(d.plans@[load as int].exit@),
            q <= n,
            forall|i: int, x: int|
                0 <= i < q && 0 <= x < d.plans@[i].entry@.len() ==> #[trigger] fact_loaded(
                    *d,
                    load as int,
                    i,
                    x,
                ),
        decreases n - q,
    {
        let es = &d.plans[q].entry;
        let mut x: usize = 0;
        while x < es.len()
            invariant
                n == d.plans@.len(),
                load < n && exits.lists_all(d.plans@[load as int].exit@),
                q < n,
                *es == d.plans@[q as int].entry,
                x <= es@.len(),
                forall|i: int| 0 <= i < x ==> #[trigger] fact_loaded(*d, load as int, q as int, i),
            decreases es@.len() - x,
        {
            let a = &es[x];
            if lasting_x(d, a, steps) && off_host_x(d, q, a, steps)
                && !matches!(how_stated(d, load, a, &exits, steps), HowStated::Whole) {
                return Err(refuse_lasting(q, vec![x as i64, load as i64], CAUSE_NOT_LOADED));
            }
            x += 1;
        }
        q += 1;
    }
    proof {
        reveal(load_states);
        assert forall|q: int, x: int|
            0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && lasting(
                d.den(),
                (#[trigger] d.plans@[q].entry@[x]).den(),
            ) && off_host(*d, q, d.plans@[q].entry@[x]) implies states_whole(
            *d,
            load as int,
            d.plans@[q].entry@[x],
        ) by {
            assert(fact_loaded(*d, load as int, q, x));
        }
    }
    Ok(())
}

} // verus!
