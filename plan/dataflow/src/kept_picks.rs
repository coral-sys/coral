//! Outputs kept in place from one record to the next (key group -4: entry `i` is pick `i` of the
//! last record that sampled): **every plan that computes such an output leaves it where a later
//! record reads it.**
//!
//! A step may read the output of the step before on the device, in the buffer the sampler wrote.
//! The record that reads it says so in an entry fact, and the output comes from the record before.
//! `kept_stated` lets a plan that does not write the buffer leave it alone. That is right for a
//! plan that computes no output, and wrong for one that computes it and leaves it somewhere else:
//! on two GPUs, a plan that samples on the first and never sends the picks to the second, where the
//! next record's step reads them. So a plan that computes the output leaves it there, and any other
//! plan writes nothing there (`picks_followed`): under the name of a pick it could only leave
//! another step's word.
//!
//! The exit fact is in the same cells, has no guard, and has the entry fact's bounds but for the
//! first. That one is the value of a parameter in both: in the exit fact the one that counts the
//! record's own picks, in the entry fact another one, the same in all plans, which counts what the
//! last record left (`KeyParts::prev`). Picks that a table names are counted by `KeyParts::picks`.
//! Without a table every row of the record gives an output, and `KeyParts::rows` counts them. The
//! exit fact names a pick by its writer's own step, group -2, and neither name has a pinned
//! coordinate, which would name one step of several.
//!
//! What this does not say, since it speaks of no record: that a record's count of picks is the next
//! one's count of kept outputs, and that entry `i` is the output of pick `i`. An exit fact may name
//! its rows by a table's words, and which table that is no check here asks. Both are the engine's
//! own facts about the records it sends.
//!
//! Some plan computes the output, so the statement never speaks of nothing.
//!
//! **A limit, meant so**: a plan that takes a request's input in, or that names its step by the
//! request's buffer part, has no exit fact of group -2. So beside a plan that reads a kept output
//! it is refused if it computes that output: its record would leave entries that no later record
//! has a name for. No plan builder of ours makes such a plan.
//!
//! A deployment may keep more than one output, or one on each device. A plan computes all of them
//! or none (`computes_all_kept_or_none`), so one flag a plan says whether its record gives the
//! entries new names (`keeps_outputs`): else one buffer would hold an older record's words under
//! the names of this one.
//!
//! The entry fact names entry `i` by the point's first coordinate, on a device, and nothing else in
//! it depends on the record: its cells, lane, element and other bounds read no word and no
//! parameter that differs between records (`pick_form`). So the place that the writer's record left
//! and the place that the reader's record reads are one. Every entry lies in the fact's own buffer,
//! whatever the parameters are: one past its end would be another allocation's bytes, which any
//! plan may write.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
#[cfg(verus_keep_ghost)]
use crate::kept_stated::{leaves, marked, same_cells};
use crate::kept_stated::{check_fact_cells_unwritten, same_cells_x, written_allocs};
#[cfg(verus_keep_ghost)]
use crate::kept_whole::{linear_of_point, off_host, term_of_point};
use crate::kept_whole::{check_linear_of_point, off_host_x, check_term_of_point};
use coral_plan_ir::data::*;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
use coral_plan_ir::terms::linear_eq;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::view_fits;
use coral_plan_analysis::inside::check_view_fits;
use coral_plan_units::bindings::node_eq;
use coral_plan_units::key_forms::{check_is_constant, token_word_x, check_is_variable, KeyParts};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{is_const, is_var, token_word};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Refused: a plan computes a kept output and does not leave it where an entry fact reads it
/// (`values` = the entry fact's index, the plan).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_PICKS_LEFT: &'static str =
    "a plan computes an output that a later record reads in place, and no exit fact of it says that the output is where the entry fact reads it, for as many picks as the record has";

/// Refused: no plan computes the output that an entry fact reads in place (`values` = the entry
/// fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_NO_PICKS: &'static str =
    "an entry fact reads an output of the last record in place, and no plan computes that output";

/// Refused: a plan that does not compute a kept output writes where an entry fact reads it, or
/// lacks the buffer (`values` = the entry fact's index, the plan).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_PICKS_OVER: &'static str =
    "a plan that does not compute an output kept in place writes into the allocation where an entry fact reads it, or has no such buffer";

/// Refused: an entry fact about a kept output is of another form (`values` = the entry fact's
/// index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_PICKS_FORM: &'static str =
    "an entry fact about an output kept in place does not name entry i by its first coordinate, does not count its entries by the one parameter that counts what the last record left, has a guard or a pin, lies in host memory, or reads a place that differs between records";

/// Refused: an entry fact about a kept output reaches past the end of its buffer (`values` = the
/// entry fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_PICKS_FIT: &'static str =
    "an entry fact about an output kept in place may name an entry that is not in its buffer";

/// Refused: a plan computes an output that entry facts read in place, and not another one that they
/// read (`values` = the plan of the entry fact that is not computed, the fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_PICKS_SPLIT: &'static str =
    "a plan computes one of the outputs kept in place for later records and not another";

// ---------------------------------------------------------------- The statement
/// The fact is about an output kept in place: its key's group is the number -4.
// verus-lint: allow(no-new-open-spec): one constant, which the engine's proof reads
pub open spec fn kept_pick(a: MemAssert) -> bool {
    a matches MemAssert::Stores { target, .. } && is_const(target.group, -4)
}

/// Every bound but the first has one value in every record.
#[verifier::opaque]
pub open spec fn bounds_fixed(d: Deployment, bs: Seq<Linear>, dims: nat) -> bool {
    forall|i: int| 1 <= i < bs.len() ==> linear_of_point(d, #[trigger] bs[i], dims)
}

/// Every cell lies at one place in every record.
#[verifier::opaque]
pub open spec fn cells_fixed(d: Deployment, cs: Seq<Cell>, dims: nat) -> bool {
    forall|c: int| 0 <= c < cs.len() ==> term_of_point(d, (#[trigger] cs[c]).offset, dims)
}

/// The two boxes have the same bounds, but for the first.
#[verifier::opaque]
pub open spec fn same_bounds_after_first(b1: Seq<Linear>, b0: Seq<Linear>) -> bool {
    b1.len() == b0.len() && forall|c: int| 1 <= c < b1.len() ==> #[trigger] b1[c] == b0[c]
}

/// **Fact `a` of plan `q` reads entry `i` of one place on a device, the same in every record**, for
/// each `i` below the parameter `n.prev`, which counts neither the record's rows nor its picks.
#[verifier::opaque]
pub open spec fn pick_form(d: DeploymentData, n: KeyParts, q: int, a: AssertData) -> bool {
    off_host(d, q, a) && (a.den() matches MemAssert::Stores { view, target } && {
        &&& is_var(target.index, Var::Dim(DimId(0))) && target.pin.get() is None
            && view.guards.len() == 0
        &&& view.rank == view.bounds.len() && view.bounds.len() > 0 && counts_param(
            view.bounds[0],
            n.prev as nat,
            d.plans@[q].frame.params@.len(),
        )
        &&& n.prev != n.token_count_param && n.prev != n.picks
        &&& linear_of_point(d.den(), view.lane, view.rank) && term_of_point(
            d.den(),
            target.element,
            view.rank,
        )
        &&& bounds_fixed(d.den(), view.bounds, view.rank) && cells_fixed(
            d.den(),
            view.cells,
            view.rank,
        )
    })
}

/// Some unit of plan `p` computes the value that `a` is about.
#[verifier::opaque]
pub open spec fn computes_value(d: DeploymentData, p: int, a: AssertData) -> bool {
    a matches AssertData::Stores { target, .. } && exists|u: int, b: int|
        0 <= u < d.plans@[p].units@.len() && 0 <= b
            < d.plans@[p].units@[u].binding.body_nodes@.len() && (
        #[trigger] d.plans@[p].units@[u].binding.body_nodes@[b]).den() == target.node.den()
}

/// The bound is the value of parameter `p`, one of a plan's `n`. One past them has no value, and a
/// box with such a bound no point.
// verus-lint: allow(no-new-open-spec): one term, which the engine's proof evaluates
pub open spec fn counts_param(b: Linear, p: nat, n: nat) -> bool {
    b.constant == 0 && b.stride_terms.len() == 0 && b.terms.len() == 1 && b.terms[0] == (
        1int,
        Var::Param(ParamId(p)),
    ) && p < n
}

/// **Exit fact `a0` of a plan with `n` parameters leaves what entry fact `a1` reads**: the same
/// value in the same cells, no guard and no pin, `a1`'s other bounds, and its writer's own step for
/// the name: row `i` of the record, for as many as it has rows, or the row that entry `i` of a
/// table names, for as many as it has picks.
#[verifier::opaque]
pub open spec fn leaves_pick(a1: MemAssert, a0: MemAssert, n: KeyParts, params: nat) -> bool {
    match (a1, a0) {
        (MemAssert::Stores { view: v1, .. }, MemAssert::Stores { view: v0, target: t0 }) => {
            &&& same_cells(a1, a0) && is_const(t0.group, -2)
            &&& t0.pin.get() is None && v0.guards.len() == 0
            &&& v0.rank == v1.rank && v0.bounds.len() > 0 && same_bounds_after_first(
                v1.bounds,
                v0.bounds,
            )
            &&& is_var(t0.index, Var::Dim(DimId(0))) && counts_param(
                v0.bounds[0],
                n.token_count_param as nat,
                params,
            ) || token_word(t0.index) && counts_param(v0.bounds[0], n.picks as nat, params)
        },
        _ => false,
    }
}

/// Some exit fact of plan `p` leaves what `a` reads.
#[verifier::opaque]
pub open spec fn pick_left(d: DeploymentData, n: KeyParts, p: int, a: AssertData) -> bool {
    exists|y: int|
        0 <= y < d.plans@[p].exit@.len() && leaves_pick(
            a.den(),
            #[trigger] d.plans@[p].exit@[y].den(),
            n,
            d.plans@[p].frame.params@.len(),
        )
}

/// Plan `p` against a fact `a` about an output kept in place: it computes the output and leaves it
/// there, or it writes nothing there.
#[verifier::opaque]
pub open spec fn pick_kept_by(d: DeploymentData, n: KeyParts, p: int, a: AssertData) -> bool {
    if computes_value(d, p, a) {
        pick_left(d, n, p, a)
    } else {
        leaves(d, p, a)
    }
}

/// Entry fact `x` of plan `q`, if it is about an output kept in place: it reads one place in every
/// record, inside its buffer, some plan computes the output, and every plan keeps it.
#[verifier::opaque]
pub open spec fn pick_followed(d: DeploymentData, n: KeyParts, q: int, x: int) -> bool {
    let a = d.plans@[q].entry@[x];
    kept_pick(a.den()) ==> {
        &&& pick_form(d, n, q, a)
        &&& (a matches AssertData::Stores { view, .. } && view_fits(d.plans@[q].frame, view))
        &&& exists|p: int| 0 <= p < d.plans@.len() && #[trigger] computes_value(d, p, a)
        &&& forall|p: int| 0 <= p < d.plans@.len() ==> #[trigger] pick_kept_by(d, n, p, a)
    }
}

/// Entry fact `x` of plan `q` is about an output kept in place.
#[verifier::opaque]
pub open spec fn kept_at(d: DeploymentData, q: int, x: int) -> bool {
    0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && kept_pick(
        d.plans@[q].entry@[x].den(),
    )
}

/// **Plan `p` computes an output that is kept in place**: after its record the entries are that
/// record's.
#[verifier::opaque]
pub open spec fn keeps_outputs(d: DeploymentData, p: int) -> bool {
    exists|q: int, x: int| #[trigger]
        kept_at(d, q, x) && computes_value(d, p, d.plans@[q].entry@[x])
}

/// Plan `p` computes every output that is kept in place, or none.
#[verifier::opaque]
pub open spec fn computes_all_kept_or_none(d: DeploymentData, p: int) -> bool {
    keeps_outputs(d, p) ==> forall|q: int, x: int| #[trigger]
        kept_at(d, q, x) ==> computes_value(d, p, d.plans@[q].entry@[x])
}

/// **Every output that some record reads in place is computed by some plan, left there by each plan
/// that computes it, and written over by none; and a plan that computes one of them computes them
/// all.** `n`: what the plans' keys count with.
#[verifier::opaque]
pub open spec fn picks_followed(d: DeploymentData, n: KeyParts) -> bool {
    &&& forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() ==> #[trigger] pick_followed(
            d,
            n,
            q,
            x,
        )
    &&& forall|p: int| 0 <= p < d.plans@.len() ==> #[trigger] computes_all_kept_or_none(d, p)
}

// ---------------------------------------------------------------- The check
/// `computes_value`, decided.
fn check_computes_value(d: &DeploymentData, p: usize, a: &AssertData, steps: &mut u64) -> (r: bool)
    requires
        p < d.plans@.len(),
    ensures
        r == computes_value(*d, p as int, *a),
{
    proof {
        reveal(computes_value);
    }
    let node = match a {
        AssertData::Stores { target, .. } => &target.node,
        _ => return false,
    };
    let us = &d.plans[p].units;
    count(steps, us.len() as u64);
    let mut u: usize = 0;
    while u < us.len()
        invariant
            p < d.plans@.len(),
            *us == d.plans@[p as int].units,
            u <= us@.len(),
            *a matches AssertData::Stores { target, .. } && target.node == *node,
            forall|i: int, b: int|
                0 <= i < u && 0 <= b < us@[i].binding.body_nodes@.len() ==> (
                #[trigger] us@[i].binding.body_nodes@[b]).den() != node.den(),
        decreases us@.len() - u,
    {
        let ns = &us[u].binding.body_nodes;
        let mut b: usize = 0;
        while b < ns.len()
            invariant
                p < d.plans@.len(),
                *us == d.plans@[p as int].units,
                u < us@.len(),
                *ns == us@[u as int].binding.body_nodes,
                b <= ns@.len(),
                *a matches AssertData::Stores { target, .. } && target.node == *node,
                forall|i: int| 0 <= i < b ==> (#[trigger] ns@[i]).den() != node.den(),
            decreases ns@.len() - b,
        {
            if node_eq(&ns[b], node) {
                proof {
                    reveal(computes_value);
                    assert(d.plans@[p as int].units@[u as int].binding.body_nodes@[b as int].den()
                        == node.den());
                }
                return true;
            }
            b += 1;
        }
        u += 1;
    }
    false
}

/// The parameter whose value the bound is, if it is one of a plan's `n`.
fn find_count_param_of_bound(b: &LinearData, n: usize) -> (r: Option<u64>)
    ensures
        r matches Some(p) ==> counts_param(b.den(), p as nat, n as nat),
{
    assert(b.den().terms.len() == b.terms@.len() && b.den().stride_terms.len()
        == b.stride_terms@.len());
    if b.constant != 0 || b.stride_terms.len() != 0 || b.terms.len() != 1 {
        return None;
    }
    assert(b.den().terms[0] == (b.terms@[0].0 as int, b.terms@[0].1.den()));
    match &b.terms[0].1 {
        VarData::Param(p) if b.terms[0].0 == 1 && p.0 < n as u64 => Some(p.0),
        _ => None,
    }
}

/// `bounds_fixed`, soundly.
fn check_bounds_fixed(d: &DeploymentData, bs: &Vec<LinearData>, n: u64, steps: &mut u64) -> (r:
    bool)
    ensures
        r ==> bounds_fixed(d.den(), linears_den(bs@), n as nat),
{
    let mut i: usize = 1;
    while i < bs.len()
        invariant
            1 <= i,
            forall|j: int|
                1 <= j < i && j < bs@.len() ==> linear_of_point(
                    d.den(),
                    #[trigger] linears_den(bs@)[j],
                    n as nat,
                ),
        decreases bs@.len() - i,
    {
        if !check_linear_of_point(d, &bs[i], n, steps) {
            return false;
        }
        assert(linears_den(bs@)[i as int] == bs@[i as int].den());
        i += 1;
    }
    proof {
        reveal(bounds_fixed);
    }
    true
}

/// `cells_fixed`, soundly.
fn check_cells_fixed(d: &DeploymentData, cs: &Vec<CellData>, n: u64, steps: &mut u64) -> (r: bool)
    ensures
        r ==> cells_fixed(d.den(), cells_den(cs@), n as nat),
{
    let mut c: usize = 0;
    while c < cs.len()
        invariant
            c <= cs@.len(),
            forall|j: int|
                0 <= j < c ==> term_of_point(
                    d.den(),
                    (#[trigger] cells_den(cs@)[j]).offset,
                    n as nat,
                ),
        decreases cs@.len() - c,
    {
        if !check_term_of_point(d, &cs[c].offset, n, steps) {
            return false;
        }
        assert(cells_den(cs@)[c as int] == cs@[c as int].den());
        c += 1;
    }
    proof {
        reveal(cells_fixed);
    }
    true
}

/// `same_bounds_after_first`, soundly.
fn check_rest_same(b1: &Vec<LinearData>, b0: &Vec<LinearData>, steps: &mut u64) -> (r: bool)
    ensures
        r ==> same_bounds_after_first(linears_den(b1@), linears_den(b0@)),
{
    if b1.len() != b0.len() {
        return false;
    }
    count(steps, b1.len() as u64);
    let mut c: usize = 1;
    while c < b1.len()
        invariant
            1 <= c,
            b1@.len() == b0@.len(),
            forall|i: int|
                1 <= i < c && i < b1@.len() ==> #[trigger] linears_den(b1@)[i] == linears_den(
                    b0@,
                )[i],
        decreases b1@.len() - c,
    {
        if !linear_eq(&b1[c], &b0[c]) {
            return false;
        }
        assert(linears_den(b1@)[c as int] == b1@[c as int].den() && linears_den(b0@)[c as int]
            == b0@[c as int].den());
        c += 1;
    }
    proof {
        reveal(same_bounds_after_first);
    }
    true
}

/// `pick_form`, from what the check finds of the fact's data.
proof fn lemma_pick_form(
    d: DeploymentData,
    n: KeyParts,
    q: int,
    a: AssertData,
    v: ViewData,
    t: TargetData,
)
    requires
        a == (AssertData::Stores { view: v, target: t }),
        is_var(t.index.den(), Var::Dim(DimId(0))) && t.pin is None,
        v.guards@.len() == 0 && v.rank == v.bounds@.len() && v.bounds@.len() > 0,
        counts_param(v.bounds@[0].den(), n.prev as nat, d.plans@[q].frame.params@.len()) && n.prev
            != n.token_count_param && n.prev != n.picks,
        linear_of_point(d.den(), v.lane.den(), v.rank as nat) && term_of_point(
            d.den(),
            t.element.den(),
            v.rank as nat,
        ),
        bounds_fixed(d.den(), linears_den(v.bounds@), v.rank as nat) && cells_fixed(
            d.den(),
            cells_den(v.cells@),
            v.rank as nat,
        ),
        off_host(d, q, a),
    ensures
        pick_form(d, n, q, a),
{
    reveal(pick_form);
    reveal(AssertData::den);
    reveal(ViewData::den);
    lemma_no_pin();
    assert(linears_den(v.bounds@)[0] == v.bounds@[0].den());
}

/// `pick_form`, soundly.
fn check_pick_form(
    d: &DeploymentData,
    n: &KeyParts,
    q: usize,
    a: &AssertData,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> pick_form(*d, *n, q as int, *a),
{
    let AssertData::Stores { view: v, target: t } = a else {
        return false;
    };
    let dims = v.rank;
    if !check_is_variable(&t.index, &VarData::Dim(0)) || t.pin.is_some() || v.guards.len() != 0
        || v.bounds.len() == 0 || dims != v.bounds.len() as u64 {
        return false;
    }
    let counted = find_count_param_of_bound(&v.bounds[0], d.plans[q].frame.params.len());
    let last = counted == Some(n.prev) && n.prev != n.token_count_param && n.prev != n.picks;
    if !last || !check_linear_of_point(d, &v.lane, dims, steps) || !check_term_of_point(
        d,
        &t.element,
        dims,
        steps,
    ) {
        return false;
    }
    if !check_bounds_fixed(d, &v.bounds, dims, steps) || !check_cells_fixed(
        d,
        &v.cells,
        dims,
        steps,
    ) || !off_host_x(d, q, a, steps) {
        return false;
    }
    proof {
        lemma_pick_form(*d, *n, q as int, *a, *v, *t);
    }
    true
}

/// `leaves_pick`, soundly.
fn check_leaves_pick(
    a1: &AssertData,
    a0: &AssertData,
    n: &KeyParts,
    params: usize,
    steps: &mut u64,
) -> (r: bool)
    ensures
        r ==> leaves_pick(a1.den(), a0.den(), *n, params as nat),
{
    count(steps, 1);
    if !same_cells_x(a1, a0) {
        return false;
    }
    let (AssertData::Stores { view: v1, .. }, AssertData::Stores { view: v0, target: t0 }) = (
        a1,
        a0,
    ) else {
        return false;
    };
    let own = check_is_constant(&t0.group, -2);
    if !own || t0.pin.is_some() {
        return false;
    }
    let picks = if check_is_variable(&t0.index, &VarData::Dim(0)) {
        n.token_count_param
    } else if token_word_x(&t0.index) {
        n.picks
    } else {
        return false;
    };
    if v0.guards.len() != 0 || v0.rank != v1.rank || v0.bounds.len() == 0 || !check_rest_same(
        &v1.bounds,
        &v0.bounds,
        steps,
    ) {
        return false;
    }
    let counted = find_count_param_of_bound(&v0.bounds[0], params);
    let own = counted == Some(picks);
    if !own {
        return false;
    }
    proof {
        reveal(leaves_pick);
        reveal(AssertData::den);
        reveal(ViewData::den);
        lemma_no_pin();
        assert(linears_den(v0.bounds@)[0] == v0.bounds@[0].den());
    }
    true
}

/// `pick_left`, soundly.
fn check_pick_left(
    d: &DeploymentData,
    n: &KeyParts,
    p: usize,
    a: &AssertData,
    steps: &mut u64,
) -> (r: bool)
    requires
        p < d.plans@.len(),
    ensures
        r ==> pick_left(*d, *n, p as int, *a),
{
    let xs = &d.plans[p].exit;
    let mut y: usize = 0;
    while y < xs.len()
        invariant
            p < d.plans@.len(),
            *xs == d.plans@[p as int].exit,
        decreases xs@.len() - y,
    {
        if check_leaves_pick(a, &xs[y], n, d.plans[p].frame.params.len(), steps) {
            proof {
                reveal(pick_left);
                assert(leaves_pick(
                    a.den(),
                    d.plans@[p as int].exit@[y as int].den(),
                    *n,
                    d.plans@[p as int].frame.params@.len(),
                ));
            }
            return true;
        }
        y += 1;
    }
    false
}

/// `leaves`, soundly.
fn check_pick_unwritten(d: &DeploymentData, p: usize, a: &AssertData, steps: &mut u64) -> (r: bool)
    requires
        p < d.plans@.len(),
    ensures
        r ==> leaves(*d, p as int, *a),
{
    match written_allocs(d, p, steps) {
        Some(w) => check_fact_cells_unwritten(d, p, a, &w, steps),
        None => false,
    }
}

fn refuse_pick(q: usize, cause: &'static str, values: Vec<i64>) -> (r: Refusal) {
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

/// `pick_followed` of one fact.
fn check_pick(d: &DeploymentData, n: &KeyParts, q: usize, x: usize, steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    requires
        q < d.plans@.len(),
        x < d.plans@[q as int].entry@.len(),
    ensures
        r is Ok ==> pick_followed(*d, *n, q as int, x as int),
{
    let a = &d.plans[q].entry[x];
    proof {
        reveal(pick_followed);
        reveal(AssertData::den);
    }
    count(steps, 1);
    match a {
        AssertData::Stores { target, .. } if check_is_constant(&target.group, -4) => {},
        _ => return Ok(()),
    }
    if !check_pick_form(d, n, q, a, steps) {
        return Err(refuse_pick(q, CAUSE_PICKS_FORM, vec![x as i64]));
    }
    let AssertData::Stores { view: v, .. } = a else {
        return Ok(());
    };
    if !check_view_fits(&d.plans[q].frame, v, steps) {
        return Err(refuse_pick(q, CAUSE_PICKS_FIT, vec![x as i64]));
    }
    let mut found = false;
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            q < d.plans@.len(),
            x < d.plans@[q as int].entry@.len(),
            *a == d.plans@[q as int].entry@[x as int],
            *a matches AssertData::Stores { view, .. } && *v == view,
            p <= d.plans@.len(),
            found ==> exists|i: int| 0 <= i < p && #[trigger] computes_value(*d, i, *a),
            forall|i: int| 0 <= i < p ==> #[trigger] pick_kept_by(*d, *n, i, *a),
        decreases d.plans@.len() - p,
    {
        if check_computes_value(d, p, a, steps) {
            found = true;
            if !check_pick_left(d, n, p, a, steps) {
                return Err(refuse_pick(q, CAUSE_PICKS_LEFT, vec![x as i64, p as i64]));
            }
        } else {
            if !check_pick_unwritten(d, p, a, steps) {
                return Err(refuse_pick(q, CAUSE_PICKS_OVER, vec![x as i64, p as i64]));
            }
        }
        proof {
            reveal(pick_kept_by);
        }
        p += 1;
    }
    if !found {
        return Err(refuse_pick(q, CAUSE_NO_PICKS, vec![x as i64]));
    }
    Ok(())
}

/// A fact about a kept output is one of the deployment's.
proof fn lemma_kept_at(d: DeploymentData)
    ensures
        forall|q: int, x: int| #[trigger]
            kept_at(d, q, x) ==> 0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len(),
{
    reveal(kept_at);
}

/// Whether plan `p` computes an output kept in place (`keeps_outputs`), and the first one that it
/// does not compute: the plan of the entry fact, and the fact.
fn find_uncomputed_output(d: &DeploymentData, p: usize, steps: &mut u64) -> (r: (
    bool,
    Option<(usize, usize)>,
))
    requires
        p < d.plans@.len(),
    ensures
        r.0 == keeps_outputs(*d, p as int),
        r.1 is None ==> forall|q: int, x: int| #[trigger]
            kept_at(*d, q, x) ==> computes_value(*d, p as int, d.plans@[q].entry@[x]),
{
    let mut some = false;
    let mut not: Option<(usize, usize)> = None;
    let mut q: usize = 0;
    proof {
        lemma_kept_at(*d);
    }
    while q < d.plans.len()
        invariant
            p < d.plans@.len(),
            q <= d.plans@.len(),
            some ==> keeps_outputs(*d, p as int),
            forall|i: int, x: int|
                i < q && #[trigger] kept_at(*d, i, x) && computes_value(
                    *d,
                    p as int,
                    d.plans@[i].entry@[x],
                ) ==> some,
            not is None ==> forall|i: int, x: int|
                i < q && #[trigger] kept_at(*d, i, x) ==> computes_value(
                    *d,
                    p as int,
                    d.plans@[i].entry@[x],
                ),
        decreases d.plans@.len() - q,
    {
        let es = &d.plans[q].entry;
        count(steps, es.len() as u64);
        let mut x: usize = 0;
        proof {
            lemma_kept_at(*d);
        }
        while x < es.len()
            invariant
                p < d.plans@.len(),
                q < d.plans@.len(),
                *es == d.plans@[q as int].entry,
                x <= es@.len(),
                some ==> keeps_outputs(*d, p as int),
                forall|i: int, y: int|
                    (i < q || i == q && y < x) && #[trigger] kept_at(*d, i, y) && computes_value(
                        *d,
                        p as int,
                        d.plans@[i].entry@[y],
                    ) ==> some,
                not is None ==> forall|i: int, y: int|
                    (i < q || i == q && y < x) && #[trigger] kept_at(*d, i, y) ==> computes_value(
                        *d,
                        p as int,
                        d.plans@[i].entry@[y],
                    ),
            decreases es@.len() - x,
        {
            let kept = match &es[x] {
                AssertData::Stores { target, .. } => check_is_constant(&target.group, -4),
                _ => false,
            };
            proof {
                reveal(kept_at);
                reveal(AssertData::den);
                assert(kept == kept_at(*d, q as int, x as int));
            }
            if kept {
                if check_computes_value(d, p, &es[x], steps) {
                    some = true;
                    proof {
                        reveal(keeps_outputs);
                    }
                } else if not.is_none() {
                    not = Some((q, x));
                }
            }
            x += 1;
        }
        proof {
            lemma_kept_at(*d);
        }
        q += 1;
    }
    proof {
        lemma_kept_at(*d);
        if keeps_outputs(*d, p as int) {
            reveal(keeps_outputs);
        }
    }
    (some, not)
}

/// **Whether a record of plan `p` leaves outputs in place for later records**: `keeps_outputs`,
/// decided. The session asks it once a plan, when it opens.
pub fn plan_keeps_outputs(d: &DeploymentData, p: usize, steps: &mut u64) -> (r: bool)
    requires
        p < d.plans@.len(),
    ensures
        r == keeps_outputs(*d, p as int),
{
    find_uncomputed_output(d, p, steps).0
}

/// `computes_all_kept_or_none` of every plan, or the refusal naming the plan and the output that it
/// does not compute.
fn check_together(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> forall|p: int|
            0 <= p < d.plans@.len() ==> #[trigger] computes_all_kept_or_none(*d, p),
{
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            p <= d.plans@.len(),
            forall|i: int| 0 <= i < p ==> #[trigger] computes_all_kept_or_none(*d, i),
        decreases d.plans@.len() - p,
    {
        let (some, not) = find_uncomputed_output(d, p, steps);
        if let (true, Some((q, x))) = (some, not) {
            return Err(refuse_pick(p, CAUSE_PICKS_SPLIT, vec![q as i64, x as i64]));
        }
        proof {
            reveal(computes_all_kept_or_none);
        }
        p += 1;
    }
    Ok(())
}

/// **Every output that some record reads in place is left there by the plans that compute it and by
/// no other**: `picks_followed`, or the refusal naming the plan that reads, the fact, and the plan
/// that does not keep it.
pub fn check_kept_picks(d: &DeploymentData, n: &KeyParts, steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    ensures
        r is Ok ==> picks_followed(*d, *n),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|i: int, x: int|
                0 <= i < q && 0 <= x < d.plans@[i].entry@.len() ==> #[trigger] pick_followed(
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
                forall|i: int| 0 <= i < x ==> #[trigger] pick_followed(*d, *n, q as int, i),
            decreases es@.len() - x,
        {
            check_pick(d, n, q, x, steps)?;
            x += 1;
        }
        q += 1;
    }
    check_together(d, steps)?;
    proof {
        reveal(picks_followed);
    }
    Ok(())
}

} // verus!
