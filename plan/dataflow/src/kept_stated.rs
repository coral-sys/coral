//! Stored values across plans: **whoever writes a kept buffer says at its end what it holds.** For
//! every value on a device that some plan's entry says is stored, every plan has the same buffers
//! for its cells. If the value lies in a page, or at a place that no word names, every plan either
//! states that node's value at its own exit, in the same cells, or writes nothing in the
//! allocations those cells lie in. A value that another word finds is kept as its own kind of state
//! says (`stores::StoreSpec`).
//!
//! An engine runs one plan after another on one memory. A later record's entry fact speaks of rows
//! that earlier records wrote, each perhaps of another plan and for another batch. With this check,
//! a plan that wrote into a kept allocation has an exit fact about the same cells.
//!
//! **What is compared**: the node, the element, the cells, the codec and the lane, term by term
//! (`same_cells`); and for each cell's buffer its number, its allocation's number, device and
//! tiles, and its place there (`same_buffer`).
//!
//! **What is not compared**: the box, the guards, and the terms that name the step (group and
//! index). An entry speaks of the rows before a record and an exit of all rows after it, so their
//! lengths differ; and what one plan leaves as its own row, a block-diffusion round reads as the
//! row before. So for each use the engine's session has to show two facts: at the actual words, the
//! earlier exit fact covers the row that the later entry fact reads; and the two names are one
//! value.
//!
//! Three sorts of entry fact are no kept values. A request's words in host memory (`request_word`)
//! are put there for each record: client ingress says so. A weight's file in host memory
//! (`weight_file`) is read by the plan that loads it: that plan must not write the file's
//! allocation, and no other plan need have a buffer there. A value that a copy finds in host memory
//! (`host_cache_value`) lies in a buffer that no other plan has under that number.
//!
//! **What this check cannot see**: it compares allocation numbers, and where an allocation lies is
//! fixed at verified startup, for each plan apart (coral-runtime-execution's `session/homes.rs`).
//! Without a check there, a plan could write the cached positions through an allocation of another
//! number. `check_kept_allocation_ranges` (`session/homes/kept.rs`) is that check: every plan that
//! has the buffer of a kept value puts its allocation in one home, and no plan puts another
//! allocation in that home or in the home of a weight's file. The homes themselves lie apart
//! (`check_ranges`). A fault is refused by name when the session opens.
//!
//! It is the stored half of `int_carry` (integer facts, word for word).
//!
//! Cost: a value that many plans keep is asked of each plan once, for the first fact about it
//! (`list_asked`), and looked for in that plan from where the one before it was found
//! (`check_states_value`), compared first by node. Only a value that stands out of order is looked
//! for in all of them.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#[cfg(verus_keep_ghost)]
use crate::kept_covers::paged;
#[cfg(verus_keep_ghost)]
use crate::kept_covers::lemma_same_paged;
use crate::kept_covers::paged_x;
use coral_plan_units::bindings::node_eq;
#[cfg(verus_keep_ghost)]
use crate::page_copies::{by_param, position_by_param_only};
use crate::page_copies::{by_param_x, position_by_param_only_x};
#[cfg(verus_keep_ghost)]
use crate::restored_unit::by_number;
use crate::restored_unit_check::check_by_number;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::each_part::all_answered;
use coral_plan_ir::each_part::{CheckExecutor, PerPartCheck};
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
use coral_plan_ir::terms::{affine_eq, linear_eq};
use coral_plan_ir::terms::{cells_eq, linears_eq};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Refused: a plan writes where another plan's entry says a value is kept, and does not state that
/// value at its exit (`values` = the entry fact's index, the plan that writes).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_NOT_STATED: &'static str =
    "a plan writes into an allocation that keeps a value of an entry fact, and no exit fact of it states the value";

/// Refused: a plan has another buffer, or none, under the number of a kept value's cell (`values` =
/// the entry fact's index, the plan).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_NOT_ALIKE: &'static str =
    "a plan has another buffer, or none, under the number of a cell that keeps a value of an entry fact, or of a word an integer entry fact reads";

/// Refused: a plan writes into the allocation of a weight's file that its entry reads (`values` =
/// the entry fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_FILE_WRITTEN: &'static str =
    "a plan writes into the host allocation of a weight's file that its entry fact reads";

/// Refused: a unit names a contract, or a write a buffer, that does not exist.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_KEPT_INDEX: &'static str =
    "a unit names a missing contract, or a write a missing buffer";

// ---------------------------------------------------------------- The statement
/// The two facts store one node's value in the same cells, element for element. They may differ in
/// box and guards, and in how they name the step: a row that one record leaves under its own step's
/// name, the next may read as the step before.
// verus-lint: allow(no-new-open-spec): the engine compares an entry fact with an earlier exit fact by it
pub open spec fn same_cells(a1: MemAssert, a0: MemAssert) -> bool {
    match (a1, a0) {
        (
            MemAssert::Stores { view: v1, target: t1 },
            MemAssert::Stores { view: v0, target: t0 },
        ) => v1.codec == v0.codec && v1.lane == v0.lane && v1.cells == v0.cells && t1.node
            == t0.node && t1.element == t0.element,
        _ => false,
    }
}

/// Plan `p`'s exit states the value of `a`, in the same cells.
#[verifier::opaque]
pub open spec fn states(d: DeploymentData, p: int, a: AssertData) -> bool {
    exists|y: int|
        0 <= y < d.plans@[p].exit@.len() && same_cells(
            a.den(),
            #[trigger] d.plans@[p].exit@[y].den(),
        )
}

/// The buffer of cell `at.3` of write view `at.2` of event `at.1` of unit `at.0` of plan `p`.
// verus-lint: allow(no-new-open-spec): names one written cell for the statement
pub open spec fn written_buffer(d: DeploymentData, p: int, at: (int, int, int, int)) -> u64 {
    let k = d.contracts@[d.plans@[p].units@[at.0].contract.0 as int];
    k.events@[at.1].writes@[at.2].write_units@[at.3].buffer.0
}

/// `at` names a written cell of plan `p`.
// verus-lint: allow(no-new-open-spec): the range of `written_buffer`'s argument
pub open spec fn is_write(d: DeploymentData, p: int, at: (int, int, int, int)) -> bool {
    &&& 0 <= at.0 < d.plans@[p].units@.len() && d.plans@[p].units@[at.0].contract.0
        < d.contracts@.len()
    &&& {
        let k = d.contracts@[d.plans@[p].units@[at.0].contract.0 as int];
        &&& 0 <= at.1 < k.events@.len() && 0 <= at.2 < k.events@[at.1].writes@.len()
        &&& 0 <= at.3 < k.events@[at.1].writes@[at.2].write_units@.len()
    }
}

/// Some unit of plan `p` writes into allocation `al`.
#[verifier::opaque]
pub open spec fn writes_in(d: DeploymentData, p: int, al: u64) -> bool {
    exists|at: (int, int, int, int)|
        is_write(d, p, at) && d.plans@[p].frame.buffers@[#[trigger] written_buffer(
            d,
            p,
            at,
        ) as int].alloc == al
}

/// Plan `p` has the buffers of `a`'s cells, and no unit of it writes into an allocation they lie
/// in.
#[verifier::opaque]
pub open spec fn leaves(d: DeploymentData, p: int, a: AssertData) -> bool {
    a matches AssertData::Stores { view, target } && forall|c: int|
        0 <= c < view.cells@.len() ==> (#[trigger] view.cells@[c]).buffer.0
            < d.plans@[p].frame.buffers@.len() && !writes_in(
            d,
            p,
            d.plans@[p].frame.buffers@[view.cells@[c].buffer.0 as int].alloc,
        )
}

/// The kind of the reference graph's node that copy 0 of `n` is.
// verus-lint: allow(no-new-open-spec): part of `request_word` and `weight_file`
pub open spec fn kind_at(d: DeploymentData, n: NodeIdData) -> Option<OpKindData> {
    if n.sub == 0 && n.base.0 < d.reference_graph.nodes@.len()
        && d.reference_graph.nodes@[n.base.0 as int].op < d.reference_graph.kinds@.len() {
        Some(d.reference_graph.kinds@[d.reference_graph.nodes@[n.base.0 as int].op as int])
    } else {
        None
    }
}

/// Buffer `b` of plan `q` lies on a host row.
// verus-lint: allow(no-new-open-spec): part of `cells_on_host`
pub open spec fn on_host(d: DeploymentData, q: int, b: u64) -> bool {
    let f = d.plans@[q].frame;
    &&& b < f.buffers@.len() && f.buffers@[b as int].alloc < f.allocs@.len()
    &&& f.allocs@[f.buffers@[b as int].alloc as int].device < d.devices@.len()
        && d.devices@[f.allocs@[f.buffers@[b as int].alloc as int].device as int].kind is Host
}

/// Every cell of `a`, an entry fact of plan `q`, lies in host memory.
#[verifier::opaque]
pub open spec fn cells_on_host(d: DeploymentData, q: int, a: AssertData) -> bool {
    a matches AssertData::Stores { view, .. } && forall|c: int|
        0 <= c < view.cells@.len() ==> on_host(d, q, (#[trigger] view.cells@[c]).buffer.0)
}

/// Entry fact `a` of plan `q` stores a request's words in host memory: the host puts them there for
/// each record.
// verus-lint: allow(no-new-open-spec): the facts the statement leaves out
pub open spec fn request_word(d: DeploymentData, q: int, a: AssertData) -> bool {
    a matches AssertData::Stores { target, .. } && kind_at(d, target.node) == Some(
        OpKindData::ClientInput,
    ) && cells_on_host(d, q, a)
}

/// Entry fact `a` of plan `q` stores a weight's file in host memory: verified startup reads it
/// there, once.
// verus-lint: allow(no-new-open-spec): the facts the statement asks less of
pub open spec fn weight_file(d: DeploymentData, q: int, a: AssertData) -> bool {
    a matches AssertData::Stores { target, .. } && kind_at(d, target.node) == Some(
        OpKindData::Weight,
    ) && cells_on_host(d, q, a)
}

/// Entry fact `a` of plan `q` is about a value that a copy finds in the host's memory
/// (`page_copies::position_by_param_only`), and it lies there. Its buffer is a slot, which each
/// record has where its own piece lies: so no other plan has it under the same number. Which record
/// left the value is the session's to say, and that a plan of the store leaves it,
/// `host_copies::copies_whole`'s.
// verus-lint: allow(no-new-open-spec): the facts the statement leaves out
pub open spec fn host_cache_value(d: DeploymentData, q: int, a: AssertData) -> bool {
    by_param(a) && position_by_param_only(a) && cells_on_host(d, q, a)
}

/// Plans `q` and `p` have one buffer under number `b`: its allocation has one number, device and
/// tiles in both, and it takes the same tiles of it.
// verus-lint: allow(no-new-open-spec): a case of the statement, which the engine's proof reads
pub open spec fn same_buffer(d: DeploymentData, q: int, p: int, b: u64) -> bool {
    let (f, g) = (d.plans@[q].frame, d.plans@[p].frame);
    &&& b < f.buffers@.len() && b < g.buffers@.len() && f.buffers@[b as int] == g.buffers@[b as int]
    &&& {
        let al = f.buffers@[b as int].alloc;
        al < f.allocs@.len() && al < g.allocs@.len() && f.allocs@[al as int].den()
            == g.allocs@[al as int].den()
    }
}

/// Plan `p` has the buffers that `a`'s cells, in plan `q`, lie in.
#[verifier::opaque]
pub open spec fn same_buffers(d: DeploymentData, q: int, p: int, a: AssertData) -> bool {
    a matches AssertData::Stores { view, .. } && forall|c: int|
        0 <= c < view.cells@.len() ==> same_buffer(d, q, p, (#[trigger] view.cells@[c]).buffer.0)
}

/// A word of term `a` lies in buffer `b`.
#[verifier::opaque]
pub open spec fn affine_word_in(a: AffineData, b: u64) -> bool {
    exists|w: int| 0 <= w < a.words@.len() && (#[trigger] a.words@[w]).1.buffer.0 == b
}

/// A word of a guarded term (its guards or its value) lies in buffer `b`.
#[verifier::opaque]
pub open spec fn guarded_word_in(gs: Seq<AffineData>, v: AffineData, b: u64) -> bool {
    affine_word_in(v, b) || exists|k: int| 0 <= k < gs.len() && affine_word_in(#[trigger] gs[k], b)
}

/// An integer fact (not `Stores`) reads a word of buffer `b`: in a guard or the conclusion, the
/// value, or a family of an `Apart`.
// verus-lint: allow(no-new-open-spec): one case each, over guarded_word_in
pub open spec fn fact_word_in(a: AssertData, b: u64) -> bool {
    match a {
        AssertData::Stores { .. } => false,
        AssertData::AllHold { guards, conclusion, .. } => guarded_word_in(guards@, conclusion, b),
        AssertData::Distinct { guards, value, .. } => guarded_word_in(guards@, value, b),
        AssertData::Apart { left, right } => guarded_word_in(left.guards@, left.value, b)
            || guarded_word_in(right.guards@, right.value, b),
    }
}

/// Plan `p` has the buffers whose words integer fact `a` of plan `q` reads (the page tables a
/// record carries to the next).
#[verifier::opaque]
pub open spec fn words_alike(d: DeploymentData, q: int, p: int, a: AssertData) -> bool {
    forall|b: u64| #[trigger] fact_word_in(a, b) ==> same_buffer(d, q, p, b)
}

/// No word says where the fact's cells lie.
#[verifier::opaque]
pub open spec fn place_plain(a: AssertData) -> bool {
    a matches AssertData::Stores { view, .. } && forall|c: int|
        0 <= c < view.cells@.len() ==> (#[trigger] view.cells@[c]).offset.words@.len() == 0
}

/// Plan `p` says by its record's numbers what it leaves in the buffer of the value's first cell: it
/// copies a page back, and says so in a form of its own. That it is a page of this very value is
/// `kept_cells_kind::plan_restores`.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn says_by_number(d: DeploymentData, p: int, a: AssertData) -> bool {
    a matches AssertData::Stores { view, .. } && view.cells@.len() > 0 && by_number(
        d,
        p,
        view.cells@[0].buffer.0 as nat,
    )
}

/// Plan `p` against entry fact `x` of plan `q`. A request's words: nothing. A weight's file: the
/// plan that reads it leaves it alone. Of any other stored value plan `p` has the buffers. A value
/// in a page, or at a place that no word names, plan `p` states or leaves alone, or it restores a
/// page of it (`says_by_number`); one that another word finds is kept as its own kind of state says
/// (`stores::StoreSpec`). An integer fact: plan `p` has the buffers whose words it reads, so every
/// record gives them their one address (`persistent_kept`). A value that a copy finds by its
/// record's numbers is one that other plans state in their own form, so its own kind says who keeps
/// it (`page_copies`). One that it finds in the host's memory: nothing (`host_cache_value`).
// verus-lint: allow(no-new-open-spec): the statement for one fact and one plan
pub open spec fn stated_by(d: DeploymentData, q: int, x: int, p: int) -> bool {
    let a = d.plans@[q].entry@[x];
    &&& a is Stores ==> {
        ||| request_word(d, q, a) || host_cache_value(d, q, a)
        ||| weight_file(d, q, a) && (p == q ==> leaves(d, q, a))
        ||| same_buffers(d, q, p, a) && (paged(a) || place_plain(a) && !by_param(a) ==> states(
            d,
            p,
            a,
        ) || leaves(d, p, a) || paged(a) && says_by_number(d, p, a))
    }
    &&& words_alike(d, q, p, a)
}

/// **Every plan states, or leaves alone, every value in a page or at a place without a word that an
/// entry fact of any plan says is kept.**
#[verifier::opaque]
pub open spec fn kept_stated(d: DeploymentData) -> bool {
    forall|q: int, x: int, p: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && 0 <= p < d.plans@.len()
            ==> #[trigger] stated_by(d, q, x, p)
}

// ---------------------------------------------------------------- One fact
pub(crate) fn same_cells_x(a: &AssertData, b: &AssertData) -> (r: bool)
    ensures
        r == same_cells(a.den(), b.den()),
{
    proof {
        reveal(AssertData::den);
        reveal(ViewData::den);
    }
    match (a, b) {
        (
            AssertData::Stores { view: v, target: t },
            AssertData::Stores { view: w, target: s },
        ) => node_eq(&t.node, &s.node) && v.codec == w.codec && linear_eq(&v.lane, &w.lane)
            && cells_eq(&v.cells, &w.cells) && affine_eq(&t.element, &s.element),
        _ => false,
    }
}

/// An exit fact of plan `p` states the value of `a`. Fact `hint` is tried first, then those from
/// `near` on, all round: where the last value was found the next one stands behind it, for two
/// plans name the values of a layer or of a GPU in one order, though not these in one order. `near`
/// is a guess, and every fact is looked at before a no.
fn check_states_value(
    d: &DeploymentData,
    p: usize,
    a: &AssertData,
    hint: usize,
    near: &mut usize,
    steps: &mut u64,
) -> (r: bool)
    requires
        p < d.plans@.len(),
    ensures
        r ==> states(*d, p as int, *a),
{
    proof {
        reveal(states);
    }
    let xs = &d.plans[p].exit;
    count(steps, 1);
    if hint < xs.len() && same_cells_x(a, &xs[hint]) {
        assert(same_cells(a.den(), d.plans@[p as int].exit@[hint as int].den()));
        *near = hint + 1;
        return true;
    }
    let mut y: usize = if *near < xs.len() {
        *near
    } else {
        0
    };
    let mut seen: usize = 0;
    while seen < xs.len()
        invariant
            p < d.plans@.len(),
            *xs == d.plans@[p as int].exit,
            seen <= xs@.len(),
            xs@.len() > 0 ==> y < xs@.len(),
        decreases xs@.len() - seen,
    {
        count(steps, 1);
        if same_cells_x(a, &xs[y]) {
            proof {
                reveal(states);
                assert(same_cells(a.den(), d.plans@[p as int].exit@[y as int].den()));
            }
            *near = y + 1;
            return true;
        }
        y += 1;
        if y == xs.len() {
            y = 0;
        }
        seen += 1;
    }
    false
}

// ---------------------------------------------------------------- What a plan writes
/// `w` marks every allocation that the first `n` units of plan `p` write into.
#[verifier::opaque]
pub(crate) closed spec fn marked(d: DeploymentData, p: int, w: Seq<bool>, n: int) -> bool {
    &&& w.len() == d.plans@[p].frame.allocs@.len()
    &&& forall|at: (int, int, int, int)|
        is_write(d, p, at) && at.0 < n ==> {
            let b = #[trigger] written_buffer(d, p, at);
            b < d.plans@[p].frame.buffers@.len() && d.plans@[p].frame.buffers@[b as int].alloc
                < w.len() && w[d.plans@[p].frame.buffers@[b as int].alloc as int]
        }
}

/// `w` marks every allocation that a cell of these views is written in.
spec fn views_marked(f: FrameData, vs: Seq<ViewData>, w: Seq<bool>) -> bool {
    forall|v: int, c: int|
        0 <= v < vs.len() && 0 <= c < vs[v].write_units@.len() ==> {
            let b = (#[trigger] vs[v].write_units@[c]).buffer.0;
            b < f.buffers@.len() && f.buffers@[b as int].alloc < w.len()
                && w[f.buffers@[b as int].alloc as int]
        }
}

/// Marks what one event's write views write into; false when a buffer or an allocation is missing.
fn mark_views(f: &FrameData, vs: &Vec<ViewData>, w: &mut Vec<bool>, steps: &mut u64) -> (r: bool)
    ensures
        r ==> final(w)@.len() == old(w)@.len() && views_marked(*f, vs@, final(w)@),
        r ==> forall|i: int| 0 <= i < old(w)@.len() && old(w)@[i] ==> #[trigger] final(w)@[i],
{
    let ghost w0 = w@;
    let mut v: usize = 0;
    while v < vs.len()
        invariant
            v <= vs@.len(),
            w@.len() == w0.len(),
            forall|i: int| 0 <= i < w0.len() && w0[i] ==> #[trigger] w@[i],
            views_marked(*f, vs@.take(v as int), w@),
        decreases vs@.len() - v,
    {
        let cs = &vs[v].write_units;
        count(steps, add_steps(cs.len() as u64, 1));
        let ghost w1 = w@;
        let mut c: usize = 0;
        while c < cs.len()
            invariant
                v < vs@.len(),
                *cs == vs@[v as int].write_units,
                c <= cs@.len(),
                w@.len() == w0.len(),
                w1.len() == w0.len(),
                forall|i: int| 0 <= i < w0.len() && w0[i] ==> #[trigger] w@[i],
                forall|i: int| 0 <= i < w0.len() && w1[i] ==> #[trigger] w@[i],
                views_marked(*f, vs@.take(v as int), w1),
                forall|k: int|
                    0 <= k < c ==> {
                        let b = (#[trigger] cs@[k]).buffer.0;
                        b < f.buffers@.len() && f.buffers@[b as int].alloc < w@.len()
                            && w@[f.buffers@[b as int].alloc as int]
                    },
            decreases cs@.len() - c,
        {
            let b = cs[c].buffer.0;
            if b >= f.buffers.len() as u64 {
                return false;
            }
            let al = f.buffers[b as usize].alloc;
            if al >= w.len() as u64 {
                return false;
            }
            w.set(al as usize, true);
            c += 1;
        }
        proof {
            assert(vs@.take(v + 1) =~= vs@.take(v as int).push(vs@[v as int]));
            assert forall|x: int, k: int|
                0 <= x < v + 1 && 0 <= k < vs@.take(v + 1)[x].write_units@.len() implies {
                let b = (#[trigger] vs@.take(v + 1)[x].write_units@[k]).buffer.0;
                b < f.buffers@.len() && f.buffers@[b as int].alloc < w@.len()
                    && w@[f.buffers@[b as int].alloc as int]
            } by {
                if x < v {
                    assert(vs@.take(v as int)[x].write_units@[k] == vs@[x].write_units@[k]);
                } else {
                    assert(cs@[k] == vs@[x].write_units@[k]);
                }
            }
        }
        v += 1;
    }
    assert(vs@.take(vs@.len() as int) =~= vs@);
    true
}

/// The allocations that plan `p` writes into.
pub(crate) fn written_allocs(d: &DeploymentData, p: usize, steps: &mut u64) -> (r: Option<
    Vec<bool>,
>)
    requires
        p < d.plans@.len(),
    ensures
        r matches Some(w) ==> marked(*d, p as int, w@, d.plans@[p as int].units@.len() as int),
{
    let pl = &d.plans[p];
    let mut w: Vec<bool> = Vec::new();
    let mut i: usize = 0;
    while i < pl.frame.allocs.len()
        invariant
            i <= pl.frame.allocs@.len(),
            w@.len() == i,
        decreases pl.frame.allocs@.len() - i,
    {
        w.push(false);
        i += 1;
    }
    count(steps, w.len() as u64);
    let mut u: usize = 0;
    proof {
        reveal(marked);
    }
    while u < pl.units.len()
        invariant
            p < d.plans@.len(),
            *pl == d.plans@[p as int],
            u <= pl.units@.len(),
            marked(*d, p as int, w@, u as int),
        decreases pl.units@.len() - u,
    {
        let k = pl.units[u].contract.0;
        if k >= d.contracts.len() as u64 {
            return None;
        }
        let es = &d.contracts[k as usize].events;
        let ghost w0 = w@;
        proof {
            reveal(marked);
        }
        let mut e: usize = 0;
        while e < es.len()
            invariant
                p < d.plans@.len(),
                *pl == d.plans@[p as int],
                u < pl.units@.len(),
                k == pl.units@[u as int].contract.0,
                k < d.contracts@.len(),
                *es == d.contracts@[k as int].events,
                e <= es@.len(),
                marked(*d, p as int, w0, u as int),
                w@.len() == w0.len(),
                forall|i: int| 0 <= i < w0.len() && w0[i] ==> #[trigger] w@[i],
                forall|x: int|
                    0 <= x < e ==> views_marked(pl.frame, (#[trigger] es@[x]).writes@, w@),
            decreases es@.len() - e,
        {
            let ghost w1 = w@;
            if !mark_views(&pl.frame, &es[e].writes, &mut w, steps) {
                return None;
            }
            proof {
                assert forall|x: int| 0 <= x < e + 1 implies views_marked(
                    pl.frame,
                    (#[trigger] es@[x]).writes@,
                    w@,
                ) by {
                    if x < e {
                        assert(views_marked(pl.frame, es@[x].writes@, w1));
                    }
                }
            }
            e += 1;
        }
        proof {
            reveal(marked);
            assert forall|at: (int, int, int, int)|
                is_write(*d, p as int, at) && at.0 < u + 1 implies {
                let b = #[trigger] written_buffer(*d, p as int, at);
                b < pl.frame.buffers@.len() && pl.frame.buffers@[b as int].alloc < w@.len()
                    && w@[pl.frame.buffers@[b as int].alloc as int]
            } by {
                if at.0 == u {
                    assert(views_marked(pl.frame, es@[at.1].writes@, w@));
                    assert(es@[at.1].writes@[at.2].write_units@[at.3].buffer.0 == written_buffer(
                        *d,
                        p as int,
                        at,
                    ));
                }
            }
        }
        u += 1;
    }
    Some(w)
}

/// Plan `p` has buffer `b`, and by the marks `w` no unit of it writes into the allocation that `b`
/// lies in.
pub(crate) fn check_buffer_unwritten(d: &DeploymentData, p: usize, b: u64, w: &Vec<bool>) -> (r:
    bool)
    requires
        p < d.plans@.len(),
        marked(*d, p as int, w@, d.plans@[p as int].units@.len() as int),
    ensures
        r ==> b < d.plans@[p as int].frame.buffers@.len() && !writes_in(
            *d,
            p as int,
            d.plans@[p as int].frame.buffers@[b as int].alloc,
        ),
{
    let bs = &d.plans[p].frame.buffers;
    if b >= bs.len() as u64 {
        return false;
    }
    let al = bs[b as usize].alloc;
    if al >= w.len() as u64 || w[al as usize] {
        return false;
    }
    proof {
        reveal(marked);
        reveal(writes_in);
    }
    true
}

/// No unit of plan `p` writes into an allocation of `a`'s cells, by the marks `w`.
pub(crate) fn check_fact_cells_unwritten(
    d: &DeploymentData,
    p: usize,
    a: &AssertData,
    w: &Vec<bool>,
    steps: &mut u64,
) -> (r: bool)
    requires
        p < d.plans@.len(),
        marked(*d, p as int, w@, d.plans@[p as int].units@.len() as int),
    ensures
        r ==> leaves(*d, p as int, *a),
{
    proof {
        reveal(leaves);
    }
    match a {
        AssertData::Stores { view, .. } => {
            let ghost bs = d.plans@[p as int].frame.buffers;
            count(steps, view.cells.len() as u64);
            let mut c: usize = 0;
            while c < view.cells.len()
                invariant
                    p < d.plans@.len(),
                    bs == d.plans@[p as int].frame.buffers,
                    c <= view.cells@.len(),
                    marked(*d, p as int, w@, d.plans@[p as int].units@.len() as int),
                    forall|i: int|
                        0 <= i < c ==> (#[trigger] view.cells@[i]).buffer.0 < bs@.len()
                            && !writes_in(*d, p as int, bs@[view.cells@[i].buffer.0 as int].alloc),
                decreases view.cells@.len() - c,
            {
                if !check_buffer_unwritten(d, p, view.cells[c].buffer.0, w) {
                    return false;
                }
                c += 1;
            }
            true
        },
        _ => false,
    }
}

// ---------------------------------------------------------------- All plans
fn refuse_kept(q: usize, x: usize, p: usize, cause: &'static str) -> (r: Refusal) {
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
        values: vec![x as i64, p as i64],
    }
}

pub(crate) fn find_kind_at<'a>(d: &'a DeploymentData, n: &NodeIdData) -> (r: Option<&'a OpKindData>)
    ensures
        r matches Some(k) ==> kind_at(*d, *n) == Some(*k),
        r is None ==> kind_at(*d, *n) is None,
{
    if n.sub != 0 || n.base.0 >= d.reference_graph.nodes.len() as u64 {
        return None;
    }
    let op = d.reference_graph.nodes[n.base.0 as usize].op;
    if op < d.reference_graph.kinds.len() as u64 {
        Some(&d.reference_graph.kinds[op as usize])
    } else {
        None
    }
}

pub(crate) fn check_on_host(d: &DeploymentData, q: usize, b: u64) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r == on_host(*d, q as int, b),
{
    let f = &d.plans[q].frame;
    if b >= f.buffers.len() as u64 || f.buffers[b as usize].alloc >= f.allocs.len() as u64 {
        return false;
    }
    let dev = f.allocs[f.buffers[b as usize].alloc as usize].device;
    dev < d.devices.len() as u64 && matches!(d.devices[dev as usize].kind, DeviceKindData::Host)
}

fn check_cells_on_host(d: &DeploymentData, q: usize, a: &AssertData, steps: &mut u64) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r == cells_on_host(*d, q as int, *a),
{
    proof {
        reveal(cells_on_host);
    }
    match a {
        AssertData::Stores { view, .. } => {
            count(steps, view.cells.len() as u64);
            let mut c: usize = 0;
            while c < view.cells.len()
                invariant
                    q < d.plans@.len(),
                    c <= view.cells@.len(),
                    *a matches AssertData::Stores { view: v, .. } && v == *view,
                    forall|i: int|
                        0 <= i < c ==> on_host(*d, q as int, (#[trigger] view.cells@[i]).buffer.0),
                decreases view.cells@.len() - c,
            {
                if !check_on_host(d, q, view.cells[c].buffer.0) {
                    proof {
                        reveal(cells_on_host);
                        assert(!on_host(*d, q as int, view.cells@[c as int].buffer.0));
                    }
                    return false;
                }
                c += 1;
            }
            true
        },
        _ => false,
    }
}

/// A request's words (`request_word`), soundly.
pub fn request_word_x(d: &DeploymentData, q: usize, a: &AssertData, steps: &mut u64) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> request_word(*d, q as int, *a),
{
    match a {
        AssertData::Stores {
            target,
            ..
        } => matches!(
            find_kind_at(d, &target.node),
            Some(OpKindData::ClientInput),
        )
            && check_cells_on_host(d, q, a, steps),
        _ => false,
    }
}

/// `host_cache_value`, exactly.
pub fn host_cache_value_x(d: &DeploymentData, q: usize, a: &AssertData, steps: &mut u64) -> (r:
    bool)
    requires
        q < d.plans@.len(),
    ensures
        r == host_cache_value(*d, q as int, *a),
{
    by_param_x(a) && position_by_param_only_x(a) && check_cells_on_host(d, q, a, steps)
}

/// A weight's file (`weight_file`), exactly: the session's check of the homes asks one thing of a
/// file and another of the rest.
pub fn weight_file_x(d: &DeploymentData, q: usize, a: &AssertData, steps: &mut u64) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r == weight_file(*d, q as int, *a),
{
    match a {
        AssertData::Stores {
            target,
            ..
        } => matches!(find_kind_at(d, &target.node), Some(OpKindData::Weight))
            && check_cells_on_host(d, q, a, steps),
        _ => false,
    }
}

/// `same_buffer`, exactly: the session's check of the homes needs its false too.
pub fn same_buffer_x(d: &DeploymentData, q: usize, p: usize, b: u64) -> (r: bool)
    requires
        q < d.plans@.len(),
        p < d.plans@.len(),
    ensures
        r == same_buffer(*d, q as int, p as int, b),
{
    let (f, g) = (&d.plans[q].frame, &d.plans[p].frame);
    if b >= f.buffers.len() as u64 || b >= g.buffers.len() as u64 {
        return false;
    }
    let (x, y) = (&f.buffers[b as usize], &g.buffers[b as usize]);
    if x.alloc != y.alloc || x.first != y.first || x.count != y.count || x.alloc
        >= f.allocs.len() as u64 || x.alloc >= g.allocs.len() as u64 {
        return false;
    }
    let (s, t) = (&f.allocs[x.alloc as usize], &g.allocs[x.alloc as usize]);
    let r = s.device == t.device && linears_eq(&s.tiles, &t.tiles);
    proof {
        if !r && s.device != t.device {
            assert(s.den().device != t.den().device);
        }
    }
    r
}

/// Plan `p` has the buffer of every word of `a` (in plan `q`).
fn check_affine_buffers_alike(
    d: &DeploymentData,
    q: usize,
    p: usize,
    a: &AffineData,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len(),
        p < d.plans@.len(),
    ensures
        r ==> forall|b: u64| #[trigger]
            affine_word_in(*a, b) ==> same_buffer(*d, q as int, p as int, b),
{
    proof {
        reveal(affine_word_in);
    }
    count(steps, a.words.len() as u64);
    let mut w: usize = 0;
    while w < a.words.len()
        invariant
            q < d.plans@.len(),
            p < d.plans@.len(),
            w <= a.words@.len(),
            forall|i: int|
                0 <= i < w ==> same_buffer(
                    *d,
                    q as int,
                    p as int,
                    (#[trigger] a.words@[i]).1.buffer.0,
                ),
        decreases a.words@.len() - w,
    {
        if !same_buffer_x(d, q, p, a.words[w].1.buffer.0) {
            return false;
        }
        w += 1;
    }
    true
}

/// Plan `p` has the buffer of every word of a guarded term.
fn check_guard_buffers_alike(
    d: &DeploymentData,
    q: usize,
    p: usize,
    gs: &[AffineData],
    v: &AffineData,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len(),
        p < d.plans@.len(),
    ensures
        r ==> forall|b: u64| #[trigger]
            guarded_word_in(gs@, *v, b) ==> same_buffer(*d, q as int, p as int, b),
{
    proof {
        reveal(guarded_word_in);
    }
    if !check_affine_buffers_alike(d, q, p, v, steps) {
        return false;
    }
    let mut k: usize = 0;
    while k < gs.len()
        invariant
            q < d.plans@.len(),
            p < d.plans@.len(),
            k <= gs@.len(),
            forall|i: int, b: u64|
                0 <= i < k && #[trigger] affine_word_in(gs@[i], b) ==> same_buffer(
                    *d,
                    q as int,
                    p as int,
                    b,
                ),
        decreases gs@.len() - k,
    {
        if !check_affine_buffers_alike(d, q, p, &gs[k], steps) {
            return false;
        }
        k += 1;
    }
    true
}

/// `words_alike`: plan `p` has the buffer of every word integer fact `a` reads.
fn check_words_alike(d: &DeploymentData, q: usize, p: usize, a: &AssertData, steps: &mut u64) -> (r:
    bool)
    requires
        q < d.plans@.len(),
        p < d.plans@.len(),
    ensures
        r ==> words_alike(*d, q as int, p as int, *a),
{
    let r = match a {
        AssertData::Stores { .. } => true,
        AssertData::AllHold { guards, conclusion, .. } => check_guard_buffers_alike(
            d,
            q,
            p,
            guards,
            conclusion,
            steps,
        ),
        AssertData::Distinct { guards, value, .. } => check_guard_buffers_alike(
            d,
            q,
            p,
            guards,
            value,
            steps,
        ),
        AssertData::Apart { left, right } => check_guard_buffers_alike(
            d,
            q,
            p,
            &left.guards,
            &left.value,
            steps,
        ) && check_guard_buffers_alike(d, q, p, &right.guards, &right.value, steps),
    };
    proof {
        reveal(words_alike);
    }
    r
}

pub(crate) fn check_same_buffers(
    d: &DeploymentData,
    q: usize,
    p: usize,
    a: &AssertData,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len(),
        p < d.plans@.len(),
    ensures
        r ==> same_buffers(*d, q as int, p as int, *a),
{
    proof {
        reveal(same_buffers);
    }
    match a {
        AssertData::Stores { view, .. } => {
            count(steps, view.cells.len() as u64);
            let mut c: usize = 0;
            while c < view.cells.len()
                invariant
                    q < d.plans@.len(),
                    p < d.plans@.len(),
                    c <= view.cells@.len(),
                    forall|i: int|
                        0 <= i < c ==> same_buffer(
                            *d,
                            q as int,
                            p as int,
                            (#[trigger] view.cells@[i]).buffer.0,
                        ),
                decreases view.cells@.len() - c,
            {
                if !same_buffer_x(d, q, p, view.cells[c].buffer.0) {
                    return false;
                }
                c += 1;
            }
            true
        },
        _ => false,
    }
}

/// Where `s` says yes, plans `q` and `p` have one allocation under the number.
#[verifier::opaque]
pub(crate) closed spec fn same_allocs(d: DeploymentData, q: int, p: int, s: Seq<bool>) -> bool {
    let (f, g) = (d.plans@[q].frame, d.plans@[p].frame);
    forall|al: int|
        0 <= al < s.len() && #[trigger] s[al] ==> al < f.allocs@.len() && al < g.allocs@.len()
            && f.allocs@[al].den() == g.allocs@[al].den()
}

/// Which allocations two plans have alike: looked at once for the two plans, not once for each
/// fact.
pub(crate) fn list_same_allocs(d: &DeploymentData, q: usize, p: usize, steps: &mut u64) -> (r: Vec<
    bool,
>)
    requires
        q < d.plans@.len(),
        p < d.plans@.len(),
    ensures
        same_allocs(*d, q as int, p as int, r@),
{
    let (f, g) = (&d.plans[q].frame, &d.plans[p].frame);
    count(steps, f.allocs.len() as u64);
    let mut same: Vec<bool> = Vec::new();
    let mut al: usize = 0;
    while al < f.allocs.len() && al < g.allocs.len()
        invariant
            *f == d.plans@[q as int].frame && *g == d.plans@[p as int].frame,
            same@.len() == al && al <= f.allocs@.len() && al <= g.allocs@.len(),
            forall|i: int|
                0 <= i < al && #[trigger] same@[i] ==> f.allocs@[i].den() == g.allocs@[i].den(),
        decreases f.allocs@.len() - al,
    {
        let (s, t) = (&f.allocs[al], &g.allocs[al]);
        same.push(s.device == t.device && linears_eq(&s.tiles, &t.tiles));
        al += 1;
    }
    proof {
        reveal(same_allocs);
    }
    same
}

/// `check_same_buffers`, by the list of the two plans' allocations.
pub(crate) fn check_same_buffers_among(
    d: &DeploymentData,
    (q, p, same): (usize, usize, &Vec<bool>),
    a: &AssertData,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len(),
        p < d.plans@.len(),
        same_allocs(*d, q as int, p as int, same@),
    ensures
        r ==> same_buffers(*d, q as int, p as int, *a),
{
    proof {
        reveal(same_buffers);
        reveal(same_allocs);
    }
    let (f, g) = (&d.plans[q].frame, &d.plans[p].frame);
    match a {
        AssertData::Stores { view, .. } => {
            count(steps, view.cells.len() as u64);
            let mut c: usize = 0;
            while c < view.cells.len()
                invariant
                    *f == d.plans@[q as int].frame && *g == d.plans@[p as int].frame,
                    same_allocs(*d, q as int, p as int, same@),
                    c <= view.cells@.len(),
                    forall|i: int|
                        0 <= i < c ==> same_buffer(
                            *d,
                            q as int,
                            p as int,
                            (#[trigger] view.cells@[i]).buffer.0,
                        ),
                decreases view.cells@.len() - c,
            {
                let b = view.cells[c].buffer.0;
                if b >= f.buffers.len() as u64 || b >= g.buffers.len() as u64 {
                    return false;
                }
                let (x, y) = (&f.buffers[b as usize], &g.buffers[b as usize]);
                if x.alloc != y.alloc || x.first != y.first || x.count != y.count || x.alloc
                    >= same.len() as u64 || !same[x.alloc as usize] {
                    return false;
                }
                proof {
                    reveal(same_allocs);
                    assert(same@[x.alloc as int]);
                }
                c += 1;
            }
            true
        },
        _ => false,
    }
}

/// Whether no word says where the fact's cells lie.
pub(crate) fn check_place_plain(a: &AssertData) -> (r: bool)
    ensures
        r == place_plain(*a),
{
    let cs = match a {
        AssertData::Stores { view, .. } => &view.cells,
        _ => {
            proof {
                reveal(place_plain);
            }
            return false;
        },
    };
    let mut c: usize = 0;
    while c < cs.len()
        invariant
            a matches AssertData::Stores { view, .. } && *cs == view.cells,
            c <= cs@.len(),
            forall|i: int| 0 <= i < c ==> (#[trigger] cs@[i]).offset.words@.len() == 0,
        decreases cs@.len() - c,
    {
        if !cs[c].offset.words.is_empty() {
            proof {
                reveal(place_plain);
                assert(cs@[c as int].offset.words@.len() != 0);
            }
            return false;
        }
        c += 1;
    }
    proof {
        reveal(place_plain);
    }
    true
}

/// `says_by_number`, exactly.
fn check_says_by_number(d: &DeploymentData, p: usize, a: &AssertData, steps: &mut u64) -> (r: bool)
    requires
        p < d.plans@.len(),
    ensures
        r == says_by_number(*d, p as int, *a),
{
    match a {
        AssertData::Stores { view, .. } => !view.cells.is_empty() && check_by_number(
            d,
            p,
            view.cells[0].buffer.0,
            steps,
        ),
        _ => false,
    }
}

/// Entry fact `x` of plan `q` against plan `p`, whose written allocations `w` marks: the cause it
/// is refused for, if any. `near`: where in the exits of `p` the next value may stand.
fn against(
    d: &DeploymentData,
    (q, x): (usize, usize),
    (p, same): (usize, &Vec<bool>),
    w: &Vec<bool>,
    near: &mut usize,
    steps: &mut u64,
) -> (r: Option<&'static str>)
    requires
        same_allocs(*d, q as int, p as int, same@),
        q < d.plans@.len(),
        x < d.plans@[q as int].entry@.len(),
        p < d.plans@.len(),
        marked(*d, p as int, w@, d.plans@[p as int].units@.len() as int),
    ensures
        r is None ==> stated_by(*d, q as int, x as int, p as int),
{
    let a = &d.plans[q].entry[x];
    if !check_words_alike(d, q, p, a, steps) {
        return Some(CAUSE_NOT_ALIKE);
    }
    let kind = match a {
        AssertData::Stores { target, .. } => find_kind_at(d, &target.node),
        _ => {
            return None;
        },
    };
    if request_word_x(d, q, a, steps) || host_cache_value_x(d, q, a, steps) {
        return None;
    }
    if matches!(kind, Some(OpKindData::Weight)) && check_cells_on_host(d, q, a, steps) {
        return if p != q || check_fact_cells_unwritten(d, q, a, w, steps) {
            None
        } else {
            Some(CAUSE_FILE_WRITTEN)
        };
    }
    if !check_same_buffers_among(d, (q, p, same), a, steps) {
        return Some(CAUSE_NOT_ALIKE);
    }
    let paged = paged_x(a);
    if !paged && (!check_place_plain(a) || by_param_x(a)) || check_fact_cells_unwritten(
        d,
        p,
        a,
        w,
        steps,
    ) || check_states_value(d, p, a, x, near, steps) || paged && check_says_by_number(
        d,
        p,
        a,
        steps,
    ) {
        None
    } else {
        Some(CAUSE_NOT_STATED)
    }
}

// ---------------------------------------------------------------- A value once
/// An entry fact, by its plan and its place there.
type EntryAt = (usize, usize);

/// The facts of `l` are there.
#[verifier::opaque]
spec fn facts_there(d: DeploymentData, l: Seq<EntryAt>) -> bool {
    forall|i: int|
        0 <= i < l.len() ==> (#[trigger] l[i]).0 < d.plans@.len() && l[i].1
            < d.plans@[l[i].0 as int].entry@.len()
}

/// **Entry fact `f` stands for entry fact `x`**: each plan that passes against the one passes
/// against the other.
#[verifier::opaque]
spec fn stands_for(d: DeploymentData, f: EntryAt, x: (int, int)) -> bool {
    forall|p: int|
        0 <= p < d.plans@.len() && #[trigger] stated_by(d, f.0 as int, f.1 as int, p) ==> stated_by(
            d,
            x.0,
            x.1,
            p,
        )
}

/// One of `l` stands for entry fact `x` of plan `q`.
#[verifier::opaque]
spec fn is_asked(d: DeploymentData, l: Seq<EntryAt>, q: int, x: int) -> bool {
    exists|i: int| 0 <= i < l.len() && #[trigger] stands_for(d, l[i], (q, x))
}

/// It is one that stands for it.
proof fn lemma_is_asked(d: DeploymentData, l: Seq<EntryAt>, i: int, x: (int, int))
    requires
        0 <= i < l.len() && stands_for(d, l[i], x),
    ensures
        is_asked(d, l, x.0, x.1),
{
    reveal(is_asked);
    assert(stands_for(d, l[i], (x.0, x.1)));
}

/// Facts in the same cells have the same buffers, cell by cell, and as many words in each place.
proof fn lemma_cells_alike(a: AssertData, b: AssertData)
    requires
        same_cells(a.den(), b.den()),
    ensures
        match (a, b) {
            (AssertData::Stores { view: v, .. }, AssertData::Stores { view: w, .. }) => {
                &&& v.cells@.len() == w.cells@.len()
                &&& forall|c: int|
                    0 <= c < v.cells@.len() ==> (#[trigger] v.cells@[c]).buffer.0
                        == w.cells@[c].buffer.0 && v.cells@[c].offset.words@.len()
                        == w.cells@[c].offset.words@.len()
            },
            _ => false,
        },
{
    reveal(AssertData::den);
    reveal(ViewData::den);
    if let (AssertData::Stores { view: v, .. }, AssertData::Stores { view: w, .. }) = (a, b) {
        assert(v.den().cells.len() == v.cells@.len() && w.den().cells.len() == w.cells@.len());
        assert forall|c: int| 0 <= c < v.cells@.len() implies (#[trigger] v.cells@[c]).buffer.0
            == w.cells@[c].buffer.0 && v.cells@[c].offset.words@.len()
            == w.cells@[c].offset.words@.len() by {
            assert(v.den().cells[c] == v.cells@[c].den() && w.den().cells[c] == w.cells@[c].den());
            assert(v.cells@[c].den().offset.words.len() == v.cells@[c].offset.words@.len());
            assert(w.cells@[c].den().offset.words.len() == w.cells@[c].offset.words@.len());
        }
    }
}

/// Facts in the same cells are found alike: by a page's word both, or by no word both.
proof fn lemma_found_alike(a: AssertData, b: AssertData)
    requires
        same_cells(a.den(), b.den()),
    ensures
        paged(a) == paged(b) && place_plain(a) == place_plain(b),
{
    lemma_cells_alike(a, b);
    if paged(a) {
        lemma_same_paged(a, b);
    }
    if paged(b) {
        lemma_same_paged(b, a);
    }
    reveal(place_plain);
    if let (AssertData::Stores { view: v, .. }, AssertData::Stores { view: w, .. }) = (a, b) {
        if place_plain(a) {
            assert forall|c: int| 0 <= c < w.cells@.len() implies (
            #[trigger] w.cells@[c]).offset.words@.len() == 0 by {
                assert(v.cells@[c].offset.words@.len() == 0);
            }
        }
        if place_plain(b) {
            assert forall|c: int| 0 <= c < v.cells@.len() implies (
            #[trigger] v.cells@[c]).offset.words@.len() == 0 by {
                assert(w.cells@[c].offset.words@.len() == 0);
            }
        }
    }
}

/// What a plan says of the cells of `b` it says of those of `a`, where they are the same.
proof fn lemma_kept_alike(d: DeploymentData, p: int, a: AssertData, b: AssertData)
    requires
        same_cells(a.den(), b.den()),
    ensures
        states(d, p, b) ==> states(d, p, a),
        leaves(d, p, b) ==> leaves(d, p, a),
        says_by_number(d, p, b) == says_by_number(d, p, a),
{
    lemma_cells_alike(a, b);
    if states(d, p, b) {
        reveal(states);
        let y = choose|y: int|
            0 <= y < d.plans@[p].exit@.len() && same_cells(
                b.den(),
                #[trigger] d.plans@[p].exit@[y].den(),
            );
        assert(same_cells(a.den(), d.plans@[p].exit@[y].den()));
    }
    reveal(leaves);
}

/// A fact on devices stands for one in the same cells whose plan has the same buffers.
proof fn lemma_stands_for(d: DeploymentData, f: EntryAt, x: (int, int))
    requires
        f.0 < d.plans@.len() && 0 <= x.0 < d.plans@.len(),
        ({
            let (a, b) = (d.plans@[x.0].entry@[x.1], d.plans@[f.0 as int].entry@[f.1 as int]);
            &&& same_cells(a.den(), b.den()) && by_param(a) == by_param(b)
            &&& !cells_on_host(d, f.0 as int, b) && same_buffers(d, x.0, f.0 as int, a)
        }),
    ensures
        stands_for(d, f, x),
{
    let (q, q0) = (x.0, f.0 as int);
    let (a, b) = (d.plans@[q].entry@[x.1], d.plans@[q0].entry@[f.1 as int]);
    lemma_cells_alike(a, b);
    assert forall|p: int|
        0 <= p < d.plans@.len() && #[trigger] stated_by(d, q0, f.1 as int, p) implies stated_by(
        d,
        q,
        x.1,
        p,
    ) by {
        lemma_kept_alike(d, p, a, b);
        lemma_found_alike(a, b);
        assert(same_buffers(d, q0, p, b));
        assert(same_buffers(d, q, p, a)) by {
            reveal(same_buffers);
            if let (AssertData::Stores { view: v, .. }, AssertData::Stores { view: w, .. }) = (
                a,
                b,
            ) {
                assert forall|c: int| 0 <= c < v.cells@.len() implies same_buffer(
                    d,
                    q,
                    p,
                    (#[trigger] v.cells@[c]).buffer.0,
                ) by {
                    assert(same_buffer(d, q, q0, v.cells@[c].buffer.0));
                    assert(same_buffer(d, q0, p, w.cells@[c].buffer.0));
                }
            }
        }
        assert(words_alike(d, q, p, a)) by {
            reveal(words_alike);
        }
    }
    reveal(stands_for);
}

/// Whether entry fact `f` stands for fact `x`, a stored value: it is about the same cells, on a
/// device, and `same` says which allocations the two plans have alike.
fn check_stands_for(
    d: &DeploymentData,
    f: EntryAt,
    x: EntryAt,
    same: &Vec<bool>,
    steps: &mut u64,
) -> (r: bool)
    requires
        f.0 < d.plans@.len() && f.1 < d.plans@[f.0 as int].entry@.len(),
        x.0 < d.plans@.len() && x.1 < d.plans@[x.0 as int].entry@.len(),
        same_allocs(*d, x.0 as int, f.0 as int, same@),
    ensures
        r ==> stands_for(*d, f, (x.0 as int, x.1 as int)),
{
    let (a, b) = (&d.plans[x.0].entry[x.1], &d.plans[f.0].entry[f.1]);
    let r = by_param_x(a) == by_param_x(b) && check_same_buffers_among(
        d,
        (x.0, f.0, same),
        a,
        steps,
    ) && !check_cells_on_host(d, f.0, b, steps) && same_cells_x(a, b);
    proof {
        if r {
            lemma_stands_for(*d, f, (x.0 as int, x.1 as int));
        }
    }
    r
}

/// The facts of `l` that are about stored values: each a place in `l`. The plans before the one
/// that is listed have them.
spec fn are_places(ats: Seq<usize>, l: Seq<EntryAt>) -> bool {
    forall|k: int| 0 <= k < ats.len() ==> (#[trigger] ats[k]) < l.len()
}

/// The allocations that a plan has as another one has them, for the last such other that was asked.
struct SameAs {
    /// The other plan.
    plan: usize,
    /// Which are alike.
    same: Vec<bool>,
}

/// Looks for a fact of `l` that stands for `x`, among those at `ats`, from `near` on and all round.
fn find_asked(
    d: &DeploymentData,
    l: &Vec<EntryAt>,
    ats: &Vec<usize>,
    x: EntryAt,
    near: &mut usize,
    as_in: &mut SameAs,
    steps: &mut u64,
) -> (r: bool)
    requires
        facts_there(*d, l@) && are_places(ats@, l@),
        x.0 < d.plans@.len() && x.1 < d.plans@[x.0 as int].entry@.len(),
        old(as_in).plan < d.plans@.len(),
        same_allocs(*d, x.0 as int, old(as_in).plan as int, old(as_in).same@),
    ensures
        r ==> is_asked(*d, l@, x.0 as int, x.1 as int),
        final(as_in).plan < d.plans@.len(),
        same_allocs(*d, x.0 as int, final(as_in).plan as int, final(as_in).same@),
{
    let a = &d.plans[x.0].entry[x.1];
    let mut k: usize = if *near < ats.len() {
        *near
    } else {
        0
    };
    let mut seen: usize = 0;
    while seen < ats.len()
        invariant
            facts_there(*d, l@) && are_places(ats@, l@),
            x.0 < d.plans@.len() && x.1 < d.plans@[x.0 as int].entry@.len(),
            *a == d.plans@[x.0 as int].entry@[x.1 as int],
            as_in.plan < d.plans@.len(),
            same_allocs(*d, x.0 as int, as_in.plan as int, as_in.same@),
            seen <= ats@.len(),
            ats@.len() > 0 ==> k < ats@.len(),
        decreases ats@.len() - seen,
    {
        count(steps, 1);
        let i = ats[k];
        proof {
            reveal(facts_there);
            assert(ats@[k as int] < l@.len());
        }
        let f = l[i];
        k += 1;
        if k == ats.len() {
            k = 0;
        }
        if same_cells_x(a, &d.plans[f.0].entry[f.1]) {
            if as_in.plan != f.0 {
                *as_in = SameAs { plan: f.0, same: list_same_allocs(d, x.0, f.0, steps) };
            }
            if check_stands_for(d, f, x, &as_in.same, steps) {
                proof {
                    lemma_is_asked(*d, l@, i as int, (x.0 as int, x.1 as int));
                }
                *near = k;
                return true;
            }
        }
        seen += 1;
    }
    false
}

/// A list that grew asks what it asked.
proof fn lemma_asked_grows(d: DeploymentData, l: Seq<EntryAt>, m: Seq<EntryAt>, q: int, x: int)
    requires
        is_asked(d, l, q, x) && l.is_prefix_of(m),
    ensures
        is_asked(d, m, q, x),
{
    reveal(is_asked);
    let i = choose|i: int| 0 <= i < l.len() && #[trigger] stands_for(d, l[i], (q, x));
    assert(m[i] == l[i]);
}

/// The list with one fact more, which stands for itself.
proof fn lemma_asked_itself(d: DeploymentData, l: Seq<EntryAt>, x: EntryAt)
    requires
        facts_there(d, l),
        x.0 < d.plans@.len() && x.1 < d.plans@[x.0 as int].entry@.len(),
    ensures
        facts_there(d, l.push(x)),
        is_asked(d, l.push(x), x.0 as int, x.1 as int),
{
    reveal(facts_there);
    reveal(is_asked);
    reveal(stands_for);
    let m = l.push(x);
    assert(m[l.len() as int] == x && stands_for(d, m[l.len() as int], (x.0 as int, x.1 as int)));
}

/// The entry facts of plan `q`, on the list: a stored value that a fact of a plan before stands for
/// is asked already.
fn list_plan(
    d: &DeploymentData,
    q: usize,
    l: &mut Vec<EntryAt>,
    ats: &mut Vec<usize>,
    steps: &mut u64,
)
    requires
        q < d.plans@.len(),
        facts_there(*d, old(l)@) && are_places(old(ats)@, old(l)@),
    ensures
        facts_there(*d, final(l)@) && are_places(final(ats)@, final(l)@),
        old(l)@.is_prefix_of(final(l)@),
        forall|x: int|
            0 <= x < d.plans@[q as int].entry@.len() ==> #[trigger] is_asked(
                *d,
                final(l)@,
                q as int,
                x,
            ),
{
    let ghost start = l@;
    let es = &d.plans[q].entry;
    let mut more: Vec<usize> = Vec::new();
    let mut as_in = SameAs { plan: q, same: list_same_allocs(d, q, q, steps) };
    let mut near: usize = 0;
    let mut x: usize = 0;
    while x < es.len()
        invariant
            q < d.plans@.len(),
            *es == d.plans@[q as int].entry,
            x <= es@.len(),
            facts_there(*d, l@) && are_places(ats@, l@) && are_places(more@, l@),
            start == old(l)@ && start.is_prefix_of(l@),
            as_in.plan < d.plans@.len(),
            same_allocs(*d, q as int, as_in.plan as int, as_in.same@),
            forall|y: int| 0 <= y < x ==> #[trigger] is_asked(*d, l@, q as int, y),
        decreases es@.len() - x,
    {
        let stored = matches!(&es[x], AssertData::Stores { .. });
        if !stored || !find_asked(d, l, ats, (q, x), &mut near, &mut as_in, steps) {
            let ghost before = l@;
            if stored {
                more.push(l.len());
            }
            l.push((q, x));
            proof {
                lemma_asked_itself(*d, before, (q, x));
                assert forall|y: int| 0 <= y < x implies #[trigger] is_asked(
                    *d,
                    l@,
                    q as int,
                    y,
                ) by {
                    lemma_asked_grows(*d, before, l@, q as int, y);
                }
            }
        }
        x += 1;
    }
    let mut k: usize = 0;
    while k < more.len()
        invariant
            k <= more@.len(),
            are_places(ats@, l@) && are_places(more@, l@),
        decreases more@.len() - k,
    {
        ats.push(more[k]);
        k += 1;
    }
}

/// **The entry facts to ask of every plan**: one of them stands for each entry fact of any plan,
/// the first one about a value for all others.
fn list_asked(d: &DeploymentData, steps: &mut u64) -> (l: Vec<EntryAt>)
    ensures
        facts_there(*d, l@),
        forall|q: int, x: int|
            0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() ==> #[trigger] is_asked(
                *d,
                l@,
                q,
                x,
            ),
{
    let mut l: Vec<EntryAt> = Vec::new();
    let mut ats: Vec<usize> = Vec::new();
    proof {
        reveal(facts_there);
    }
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            facts_there(*d, l@) && are_places(ats@, l@),
            forall|i: int, x: int|
                0 <= i < q && 0 <= x < d.plans@[i].entry@.len() ==> #[trigger] is_asked(
                    *d,
                    l@,
                    i,
                    x,
                ),
        decreases d.plans@.len() - q,
    {
        let ghost before = l@;
        list_plan(d, q, &mut l, &mut ats, steps);
        proof {
            assert forall|i: int, x: int|
                0 <= i < q + 1 && 0 <= x < d.plans@[i].entry@.len() implies #[trigger] is_asked(
                *d,
                l@,
                i,
                x,
            ) by {
                if i < q {
                    lemma_asked_grows(*d, before, l@, i, x);
                }
            }
        }
        q += 1;
    }
    l
}

// ---------------------------------------------------------------- The check
/// Plan `p` passes against each fact of `l`.
#[verifier::opaque]
spec fn passes_all(d: DeploymentData, l: Seq<EntryAt>, p: int) -> bool {
    forall|i: int| 0 <= i < l.len() ==> stated_by(d, (#[trigger] l[i]).0 as int, l[i].1 as int, p)
}

/// `passes_all`, or the refusal naming the plan and fact that need it and the plan that writes.
fn check_passes_all(d: &DeploymentData, l: &Vec<EntryAt>, p: usize, steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    requires
        p < d.plans@.len() && facts_there(*d, l@),
    ensures
        r is Ok ==> passes_all(*d, l@, p as int),
{
    let w = match written_allocs(d, p, steps) {
        Some(w) => w,
        None => {
            return Err(
                Refusal::Failed {
                    rule: Rule::ReachingDefs,
                    cause: CAUSE_KEPT_INDEX,
                    site: Site {
                        plan: Some(p as u64),
                        unit: None,
                        contract: None,
                        buffer: None,
                        port: None,
                        node: None,
                    },
                    values: vec![],
                },
            );
        },
    };
    let mut as_in = SameAs { plan: p, same: list_same_allocs(d, p, p, steps) };
    let mut near: usize = 0;
    let mut i: usize = 0;
    while i < l.len()
        invariant
            p < d.plans@.len() && facts_there(*d, l@),
            i <= l@.len(),
            marked(*d, p as int, w@, d.plans@[p as int].units@.len() as int),
            as_in.plan < d.plans@.len(),
            same_allocs(*d, as_in.plan as int, p as int, as_in.same@),
            forall|k: int|
                0 <= k < i ==> stated_by(*d, (#[trigger] l@[k]).0 as int, l@[k].1 as int, p as int),
        decreases l@.len() - i,
    {
        proof {
            reveal(facts_there);
        }
        let (q, x) = l[i];
        if as_in.plan != q {
            as_in = SameAs { plan: q, same: list_same_allocs(d, q, p, steps) };
            near = 0;
        }
        if let Some(cause) = against(d, (q, x), (p, &as_in.same), &w, &mut near, steps) {
            return Err(refuse_kept(q, x, p, cause));
        }
        i += 1;
    }
    proof {
        reveal(passes_all);
    }
    Ok(())
}

/// `passes_all`, asked of each plan as the one that writes.
struct PlanStates<'a> {
    d: &'a DeploymentData,
    /// The facts that are asked.
    l: Vec<EntryAt>,
}

impl PerPartCheck for PlanStates<'_> {
    type Output = ();

    type Error = Refusal;

    closed spec fn askable(&self) -> bool {
        facts_there(*self.d, self.l@)
    }

    closed spec fn parts(&self) -> int {
        self.d.plans@.len() as int
    }

    closed spec fn answered(&self, p: int, yes: ()) -> bool {
        passes_all(*self.d, self.l@, p)
    }

    fn ask(&self, p: usize, steps: &mut u64) -> (r: Result<(), Refusal>) {
        check_passes_all(self.d, &self.l, p, steps)
    }
}

/// Every plan's yes, with every entry fact asked, is `kept_stated`.
proof fn lemma_all_stated(all: PlanStates<'_>, yeses: Seq<()>)
    requires
        all_answered(all, yeses),
        forall|q: int, x: int|
            0 <= q < all.d.plans@.len() && 0 <= x < all.d.plans@[q].entry@.len()
                ==> #[trigger] is_asked(*all.d, all.l@, q, x),
    ensures
        kept_stated(*all.d),
{
    reveal(all_answered);
    reveal(kept_stated);
    let (d, l) = (*all.d, all.l@);
    assert forall|q: int, x: int, p: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && 0 <= p
            < d.plans@.len() implies #[trigger] stated_by(d, q, x, p) by {
        assert(all.answered(p, yeses[p]));
        assert(is_asked(d, l, q, x));
        reveal(is_asked);
        reveal(stands_for);
        reveal(passes_all);
        let i = choose|i: int| 0 <= i < l.len() && #[trigger] stands_for(d, l[i], (q, x));
        assert(stated_by(d, l[i].0 as int, l[i].1 as int, p));
    }
}

/// **Whoever writes a kept buffer says at its end what it holds**: `kept_stated`, or the refusal
/// naming the plan and fact that need it and the first plan that writes without saying it. `hands`
/// ask it of the plans.
pub fn check_kept_stated<'a, H: CheckExecutor<'a>>(
    d: &'a DeploymentData,
    hands: &H,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> kept_stated(*d),
{
    let question = PlanStates { d, l: list_asked(d, steps) };
    let ghost asked = question;
    let _yeses = hands.every(question, d.plans.len(), steps)?;
    proof {
        lemma_all_stated(asked, _yeses@);
    }
    Ok(())
}

} // verus!
