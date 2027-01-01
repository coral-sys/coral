//! **One decision that several devices make each for itself.** An operator that decides, such as a
//! router that takes experts, may be run by one kernel launch on each device, and each device keeps
//! its own copy of what it took. Two different choices may both be acceptable (of two equal scores
//! either may be taken), so that each device's choice is right does not say that they are one. If
//! they are not, the devices compute parts of two different answers and add them.
//! `emitted_decisions_match` says that no output is emitted after devices decided differently.
//!
//! One case is left out (`one_right_answer`): an operator that accepts one result alone, of which
//! each device reads an exact copy of the inputs and nothing else. There two right kernels agree.
//! If one gives a wrong number, or an input is no number, the devices part and nothing here sees
//! it: the claim says nothing of an output that depends on a wrong number of a kernel.
//!
//! What it compares is what the devices stored (`decisions_match`). So a device whose output rests
//! on a decision stores that decision too (`decisions_stored`): one that computed with a choice of
//! its own and kept it nowhere would leave nothing to compare.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "specs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::{
    buffer_device, cells_in, contract_of, optimized_graph, view_loads,
};
use crate::execution::plan_verifier::{ArgFrame, Deployment, PlanInvocation};
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::{EventId, Operand, exit};
use crate::execution::kernel_contract::{KernelContract, UnitEvent};
#[cfg(verus_keep_ghost)]
use crate::model::eval::Tensor;
use crate::model::eval::Sem;
#[cfg(verus_keep_ghost)]
use crate::model::graph::{OpKind, kind_of};
use crate::model::graph::{OperatorGraph, OpId};
#[cfg(verus_keep_ghost)]
use crate::execution::memory::{Mem, ParamId, Point, eval_affine, point_ok, view_scalar};
use crate::execution::memory::{Args, BufferId, DeviceId, View};
#[cfg(verus_keep_ghost)]
use crate::serving::session::read_run;
use crate::execution::session::SessionTrace;
use crate::serving::request::Served;
use vstd::prelude::*;

verus! {

/// Operator `op` leaves nothing open: whatever inputs it accepts a result for, it has an exact
/// value there.
#[verifier::opaque]
pub open spec fn leaves_nothing_open(sem: Sem, op: OpId) -> bool {
    forall|ins: Seq<Seq<Tensor>>, x: Tensor| #[trigger]
        (sem.policy.rel)(op, ins, x) ==> (sem.policy.exact)(op, ins) is Some
}

/// View `v` lies in buffer `x` alone: what is read of it, and what a writer of it owns.
#[verifier::opaque]
pub open spec fn lies_in(v: View, x: BufferId) -> bool {
    &&& v.cells.len() > 0 && forall|c: int|
        0 <= c < v.cells.len() ==> (#[trigger] v.cells[c]).buffer == x
    &&& v.write_units.len() > 0 && forall|c: int|
        0 <= c < v.write_units.len() ==> (#[trigger] v.write_units[c]).buffer == x
}

/// Some of view `v` lies in buffer `x`.
pub open spec fn touches(v: View, x: BufferId) -> bool {
    cells_in(v.cells, x) || cells_in(v.write_units, x)
}

/// No place of view `v` depends on a word in memory.
#[verifier::opaque]
pub open spec fn view_loads_no_word(v: View) -> bool {
    forall|x: BufferId| !#[trigger] view_loads(v, x)
}

/// The parameters `args` are in the ranges that the plan's frame gives them.
#[verifier::opaque]
pub open spec fn params_in_range(f: ArgFrame, args: Args) -> bool {
    forall|p: ParamId| #[trigger]
        f.params.contains_key(p) ==> args.ints.contains_key(p) && f.params[p].lo <= args.ints[p]
            <= f.params[p].hi
}

/// Whatever the arguments of the plan are, each place of view `a` is one of view `b`.
#[verifier::opaque]
pub open spec fn places_within(f: ArgFrame, a: View, b: View) -> bool {
    forall|m: Mem, args: Args, p: Point|
        params_in_range(f, args) && #[trigger] point_ok(m, args, a, p) ==> point_ok(m, args, b, p)
}

/// Event `j` of contract `k` may write in buffer `x`.
#[verifier::opaque]
pub open spec fn event_writes(k: KernelContract, j: int, x: BufferId) -> bool {
    0 <= j < k.events.len() && exists|v: int|
        0 <= v < k.events[j].writes.len() && cells_in(
            (#[trigger] k.events[j].writes[v]).write_units,
            x,
        )
}

/// **Output `c` is an exact copy, in buffer `x`, of a whole operand of body node `b`**: of an input
/// port that is no copy of another. It has the port's places, which no word in memory moves between
/// the time when the port was read and the end of the unit, and every item stores it.
pub open spec fn copies_operand(k: KernelContract, b: int, a: int, c: int, x: BufferId) -> bool {
    &&& 0 <= a < k.body[b].args.len() && 0 <= c < k.outputs.len()
    &&& k.body[b].args[a] matches Operand::Input(p) && k.outputs[c].source == Operand::Input(p) && {
        let (from, to) = (k.inputs[p as int], k.outputs[c]);
        &&& p < k.inputs.len() && from.mirror is None && from.zero.len() == 0 && to.live.len() == 0
        &&& to.view.rank == from.view.rank && to.view.bounds == from.view.bounds && to.view.guards
            == from.view.guards
        &&& view_loads_no_word(from.view) && view_loads_no_word(to.view) && lies_in(to.view, x)
    }
}

/// Whatever the arguments of the plan are, each place of view `r` is one of view `b`, or it is at
/// an item number past the unit's item count, which is a matter of the parameters alone: a captured
/// launch reads every item of its class, also those that no step has.
#[verifier::opaque]
pub open spec fn places_within_or_idle(f: ArgFrame, k: KernelContract, r: View, b: View) -> bool {
    forall|m: Mem, args: Args, p: Point|
        params_in_range(f, args) && #[trigger] point_ok(m, args, r, p) ==> point_ok(m, args, b, p)
            || p.len() > 0 && k.items.words.len() == 0 && (eval_affine(
            m,
            args,
            Seq::empty(),
            k.items,
        ) matches Some(n) && p[0] >= n)
}

/// View `r` has the guards of view `b` and its box, but for how many items there are.
#[verifier::opaque]
pub open spec fn same_box_but_items(r: View, b: View) -> bool {
    r.rank == b.rank && r.guards == b.guards && r.bounds.len() == b.bounds.len() && forall|d: int|
        1 <= d < b.bounds.len() ==> #[trigger] r.bounds[d] == b.bounds[d]
}

/// View `r` reads nothing but places of a copy of an operand of body node `b`, and the same places
/// at item numbers that the unit does not have.
#[verifier::opaque]
pub open spec fn reads_a_copy(f: ArgFrame, k: KernelContract, b: int, r: View) -> bool {
    view_loads_no_word(r) && exists|a: int, c: int, x: BufferId| #[trigger]
        copies_operand(k, b, a, c, x) && r.cells == k.outputs[c].view.cells && same_box_but_items(
            r,
            k.outputs[c].view,
        ) && places_within_or_idle(f, k, r, k.outputs[c].view)
}

/// Operand `a` of body node `b` has a whole copy on the device of buffer `x`.
#[verifier::opaque]
pub open spec fn copied_beside(
    f: ArgFrame,
    k: KernelContract,
    b: int,
    a: int,
    x: BufferId,
) -> bool {
    exists|c: int, z: BufferId| #[trigger]
        copies_operand(k, b, a, c, z) && buffer_device(f, z) == buffer_device(f, x)
}

/// **Event `j` makes the value of body node `b` on the device of buffer `x` from what every device
/// has.** Every operand of `b` has a whole copy on that device; the event reads places of such
/// copies and nothing else; and whoever writes in a buffer with such a copy on that device does it
/// before the event.
#[verifier::opaque]
pub open spec fn reads_copies_alone(
    f: ArgFrame,
    k: KernelContract,
    b: int,
    j: int,
    x: BufferId,
) -> bool {
    &&& forall|a: int| 0 <= a < k.body[b].args.len() ==> #[trigger] copied_beside(f, k, b, a, x)
    &&& forall|v: int|
        0 <= v < k.events[j].reads.len() ==> reads_a_copy(f, k, b, #[trigger] k.events[j].reads[v])
    &&& forall|v: int|
        0 <= v < k.events[j].writes.len() ==> view_loads_no_word(#[trigger] k.events[j].writes[v])
    &&& forall|a: int, c: int, z: BufferId, w: int| #[trigger]
        copies_operand(k, b, a, c, z) && buffer_device(f, z) == buffer_device(f, x)
            && #[trigger] event_writes(k, w, z) ==> k.events[j].preds.contains(EventId(w as nat))
}

/// Event `j` writes every place of the output `o`.
#[verifier::opaque]
pub open spec fn writes_whole(f: ArgFrame, k: KernelContract, j: int, o: int) -> bool {
    0 <= j < k.events.len() && exists|v: int|
        0 <= v < k.events[j].writes.len() && (#[trigger] k.events[j].writes[v]).write_units
            == k.outputs[o].view.write_units && places_within(
            f,
            k.outputs[o].view,
            k.events[j].writes[v],
        )
}

/// Output `o`, which stores body node `b`, is made from what every device has: some event writes
/// the whole of it, and every event that writes in its buffer reads the copies alone.
#[verifier::opaque]
pub open spec fn made_from_copies(f: ArgFrame, k: KernelContract, b: int, o: int) -> bool {
    exists|x: BufferId| #[trigger]
        lies_in(k.outputs[o].view, x) && (exists|j: int| #[trigger] writes_whole(f, k, j, o))
            && forall|j: int| #[trigger] event_writes(k, j, x) ==> reads_copies_alone(f, k, b, j, x)
}

/// **Body node `b` has one right answer on all devices**: its operator leaves nothing open, and
/// each output that stores it is made from the same numbers.
#[verifier::opaque]
pub open spec fn one_right_answer(sem: Sem, f: ArgFrame, k: KernelContract, b: int) -> bool {
    &&& leaves_nothing_open(sem, k.body[b].op)
    &&& forall|o: int|
        0 <= o < k.outputs.len() && (#[trigger] k.outputs[o]).source == Operand::Body(b as nat)
            ==> made_from_copies(f, k, b, o)
}

/// Outputs `o` and `o2` of contract `k` store the value of one and the same body node, which
/// decides (its operator is `Discrete`), and they store it on two devices, and it may have more
/// than one right answer there (`one_right_answer`).
#[verifier::opaque]
pub open spec fn one_decision_on_two(
    sem: Sem,
    f: ArgFrame,
    g: OperatorGraph,
    k: KernelContract,
    o: int,
    o2: int,
) -> bool {
    &&& k.outputs[o].source == k.outputs[o2].source
    &&& k.outputs[o].source matches Operand::Body(b) && b < k.body.len() && kind_of(
        g,
        k.body[b as int].op,
    ) == Some(OpKind::Discrete) && !one_right_answer(sem, f, k, b as int)
    &&& exists|x: BufferId, y: BufferId| #[trigger]
        touches(k.outputs[o].view, x) && #[trigger] touches(k.outputs[o2].view, y) && buffer_device(
            f,
            x,
        ) != buffer_device(f, y)
}

/// **The devices' copies of the decisions of item `i` hold the same numbers**, place by place, when
/// the unit ends. A unit that decides on one device alone has none to compare, and so has one that
/// decides nothing. An item that faulted is not excused: a choice is always a number, so devices
/// that part after a NaN count too. Compared is a place that both store. That the two have places
/// for the same items and elements is asked by `decisions_stored`, but for what their guards leave
/// out.
#[verifier::opaque]
pub open spec fn decisions_match(
    sem: Sem,
    f: ArgFrame,
    g: OperatorGraph,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
) -> bool {
    forall|o: int, o2: int, p: Point, p2: Point|
        0 <= o < k.outputs.len() && 0 <= o2 < k.outputs.len() && one_decision_on_two(
            sem,
            f,
            g,
            k,
            o,
            o2,
        ) && #[trigger] point_ok(exit(ev), ev.args, k.outputs[o].view, p) && #[trigger] point_ok(
            exit(ev),
            ev.args,
            k.outputs[o2].view,
            p2,
        ) && p.len() >= 3 && p2.len() >= 3 && p[0] == i && p2[0] == i && p[1] == p2[1] && p[2]
            == p2[2] ==> view_scalar(sem.codecs, exit(ev), ev.args, k.outputs[o].view, p)
            == view_scalar(sem.codecs, exit(ev), ev.args, k.outputs[o2].view, p2)
}

/// Body node `c` is body node `b`, or one of its operands is an earlier node that rests on `b`. A
/// node that takes a value of another item (`Operand::Carry`, `Operand::Extended`) counts as
/// resting on every node, for what it takes over is not followed.
#[verifier::opaque]
pub open spec fn rests_on(k: KernelContract, c: int, b: int) -> bool
    decreases c,
{
    0 <= c < k.body.len() && (c == b || exists|a: int|
        0 <= a < k.body[c].args.len() && match #[trigger] k.body[c].args[a] {
            Operand::Body(e) => e < c && rests_on(k, e as int, b),
            Operand::Carry { .. } | Operand::Extended { .. } => true,
            Operand::Input(_) => false,
        })
}

/// Output `o` stores in buffer `x` a value that was computed from the decision of body node `b`, or
/// that decision.
pub open spec fn stores_from(
    g: OperatorGraph,
    k: KernelContract,
    o: int,
    b: int,
    x: BufferId,
) -> bool {
    &&& 0 <= o < k.outputs.len() && 0 <= b < k.body.len() && kind_of(g, k.body[b].op) == Some(
        OpKind::Discrete,
    )
    &&& k.outputs[o].source matches Operand::Body(c) && rests_on(k, c as int, b)
    &&& touches(k.outputs[o].view, x)
}

/// Some output of `k` stores the value of body node `b` itself on device `dev`.
#[verifier::opaque]
pub open spec fn stores_node_on(f: ArgFrame, k: KernelContract, b: int, dev: DeviceId) -> bool {
    exists|o: int, x: BufferId|
        0 <= o < k.outputs.len() && k.outputs[o].source == Operand::Body(b as nat)
            && #[trigger] touches(k.outputs[o].view, x) && buffer_device(f, x) == dev
}

/// **Each device keeps the decision that it computed with, whole**: where outputs on two devices
/// rest on one decision of the contract's body, each of the two devices stores that decision, and
/// the outputs that store one decision on two devices have one box of places and lie in one buffer
/// each. It is read off the contract and the plan's frame, and says nothing of a run.
#[verifier::opaque]
pub open spec fn decisions_stored(
    sem: Sem,
    f: ArgFrame,
    g: OperatorGraph,
    k: KernelContract,
) -> bool {
    &&& forall|o: int, o2: int, b: int, x: BufferId, y: BufferId| #[trigger]
        stores_from(g, k, o, b, x) && #[trigger] stores_from(g, k, o2, b, y) && buffer_device(f, x)
            != buffer_device(f, y) ==> stores_node_on(f, k, b, buffer_device(f, x))
    &&& forall|o: int, o2: int|
        0 <= o < k.outputs.len() && 0 <= o2 < k.outputs.len() && #[trigger] one_decision_on_two(
            sem,
            f,
            g,
            k,
            o,
            o2,
        ) ==> k.outputs[o].view.rank == k.outputs[o2].view.rank && k.outputs[o].view.bounds
            == k.outputs[o2].view.bounds && (exists|x: BufferId| #[trigger]
            lies_in(k.outputs[o].view, x)) && exists|y: BufferId| #[trigger]
            lies_in(k.outputs[o2].view, y)
}

/// Each unit of invocation `r` keeps its decisions on each device (`decisions_stored`), and
/// `decisions_match` of each of its items.
#[verifier::opaque]
pub open spec fn invocation_decisions_match(sem: Sem, d: Deployment, r: PlanInvocation) -> bool {
    &&& forall|u: int|
        0 <= u < r.units.len() ==> decisions_stored(
            sem,
            d.plans[r.plan as int].frame,
            optimized_graph(d),
            #[trigger] contract_of(d, r.plan, u),
        )
    &&& forall|u: int, i: int|
        0 <= u < r.units.len() ==> #[trigger] decisions_match(
            sem,
            d.plans[r.plan as int].frame,
            optimized_graph(d),
            contract_of(d, r.plan, u),
            r.units[u],
            i,
        )
}

/// **No output is emitted after devices decided differently**: in the invocation of each emitted
/// output, and in every invocation before it, the devices' copies of each decision hold the same
/// numbers. The invocations before it count too, since their cached positions may stand in a cache
/// that this one reads. Of an invocation after which nothing was emitted it says nothing.
#[verifier::opaque]
pub open spec fn emitted_decisions_match(t: SessionTrace, w: Served) -> bool {
    let r = read_run(t, w).r;
    forall|e: int, k: int|
        0 <= e < r.emitted.len() && 0 <= k <= (#[trigger] r.emitted[e]).invocation && k
            < r.invocations.len() ==> #[trigger] invocation_decisions_match(
            t.opened.sem,
            t.opened.d,
            r.invocations[k],
        )
}

} // verus!
