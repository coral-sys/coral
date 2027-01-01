//! **A miss that can be read as one number**, and one that cannot. A kernel result over its bound
//! is a miss (`execution::kernel_contract::item_missed`). Where the item stored every element of
//! its values as one finite number, the claim about values can go on with that number: it is a
//! readable miss. Any other miss is lost, as a fault is.
//!
//! What a place holds is read off memory and the arguments (`CallMemory`), never off the kernel's
//! inner values. Whether an item missed at all does depend on those
//! (`execution::kernel_contract::item_ok` reads them), so a claim about a run is asked for every
//! choice of them.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::inputs_hold;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::item_takes_from;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::known::*;
use vstd::prelude::*;

verus! {

/// What memory shows of a call: no `body_values`, so what reads only this cannot use the kernel's
/// witness.
pub ghost struct CallMemory {
    /// Memory before the call.
    pub m0: Mem,
    /// Memory after it.
    pub m1: Mem,
    /// The arguments.
    pub args: Args,
}

/// What memory shows of `ev`.
// verus-lint: allow(no-new-open-spec-theorems): a name for three fields of a call
pub open spec fn seen(ev: UnitEvent) -> CallMemory {
    CallMemory { m0: entry(ev), m1: exit(ev), args: ev.args }
}

/// Output `x.0` stores element `e` of body value `bi` of item `i` at its point `x.1`.
// verus-lint: allow(no-new-open-spec-theorems): a word of the statement, read as it stands; it goes to core/spec with the claim that reads it
pub open spec fn stored_here(
    k: KernelContract,
    at: CallMemory,
    i: int,
    bi: int,
    e: int,
    x: (int, Point),
) -> bool {
    &&& stores_body(k, x.0, bi)
    &&& point_ok(at.m1, at.args, k.outputs[x.0].view, x.1)
    &&& is_element(x.1, i, e)
}

/// Output `o` stores body value `bi`.
// verus-lint: allow(no-new-open-spec-theorems): a word of the statement, read as it stands; it goes to core/spec with the claim that reads it
pub open spec fn stores_body(k: KernelContract, o: int, bi: int) -> bool {
    0 <= o < k.outputs.len() && k.outputs[o].source is Body && k.outputs[o].source->Body_0 == bi
}

/// Point `pt` is element `e` of item `i`'s one member.
// verus-lint: allow(no-new-open-spec-theorems): a word of the statement, read as it stands; it goes to core/spec with the claim that reads it
pub open spec fn is_element(pt: Point, i: int, e: int) -> bool {
    pt.len() >= 3 && pt[0] == i && pt[1] == 0 && pt[2] == e
}

/// Some output stores that element.
#[verifier::opaque]
pub open spec fn stored_some(k: KernelContract, at: CallMemory, i: int, bi: int, e: int) -> bool {
    exists|x: (int, Point)| #[trigger] stored_here(k, at, i, bi, e, x)
}

/// How many elements body value `bi` of item `i` has, by the contract.
// verus-lint: allow(no-new-open-spec-theorems): a word of the statement, read as it stands; it goes to core/spec with the claim that reads it
pub open spec fn value_len(k: KernelContract, at: CallMemory, i: int, bi: int) -> nat {
    match body_len(at.m0, at.args, k, i, bi) {
        Some(n) => if n >= 0 {
            n as nat
        } else {
            0
        },
        None => 0,
    }
}

/// **Every element of every value of item `i` is stored.** So a value inside a fused kernel that no
/// output stores, an output that is not live and an element that a view leaves out each make a miss
/// unreadable: nothing of a readable miss is without a number. A length that the contract leaves
/// open (none, or below zero) is no length of zero: it makes the miss unreadable too.
#[verifier::opaque]
pub open spec fn stored_whole(k: KernelContract, at: CallMemory, i: int) -> bool {
    &&& forall|bi: int|
        0 <= bi < k.body.len() ==> (#[trigger] body_len(at.m0, at.args, k, i, bi) matches Some(n)
            && n >= 0)
    &&& forall|bi: int, e: int|
        0 <= bi < k.body.len() && 0 <= e < value_len(k, at, i, bi) ==> #[trigger] stored_some(
            k,
            at,
            i,
            bi,
            e,
        )
}

/// What the exit memory holds at that point.
// verus-lint: allow(no-new-open-spec-theorems): a name for one element of a view
pub open spec fn stored_scalar(
    cx: CodecEnv,
    k: KernelContract,
    at: CallMemory,
    x: (int, Point),
) -> Option<Scalar> {
    view_scalar(cx, at.m1, at.args, k.outputs[x.0].view, x.1)
}

/// **Item `i` left one finite number for each element it stores**: every stored element decodes to
/// a finite number, and all the places that store the same element hold the same number. It reads
/// memory only, never `body_values`. An output that copies a port is not looked at: `copies_exact`
/// in `meets_frame` says that of it, and no miss excuses it.
#[verifier::opaque]
pub open spec fn one_number(cx: CodecEnv, k: KernelContract, at: CallMemory, i: int) -> bool {
    forall|bi: int, e: int, x: (int, Point), y: (int, Point)|
        #![trigger stored_here(k, at, i, bi, e, x), stored_here(k, at, i, bi, e, y)]
        stored_here(k, at, i, bi, e, x) && stored_here(k, at, i, bi, e, y) ==> stored_scalar(
            cx,
            k,
            at,
            x,
        ) == stored_scalar(cx, k, at, y) && (stored_scalar(cx, k, at, x) matches Some(
            Scalar::Finite(_),
        ))
}

/// Element `e` of body value `bi` as the exit memory holds it; `None` when no output stores it.
// verus-lint: allow(no-new-open-spec-theorems): a proof's witness, unfolded by `lemma_stored_num` alone
pub open spec fn stored_num(
    cx: CodecEnv,
    k: KernelContract,
    at: CallMemory,
    i: int,
    bi: int,
    e: int,
) -> Option<Scalar> {
    if stored_some(k, at, i, bi, e) {
        stored_scalar(cx, k, at, choose|x: (int, Point)| #[trigger] stored_here(k, at, i, bi, e, x))
    } else {
        None
    }
}

/// The value of body node `bi` of a missed item: the stored numbers, as many as the contract says.
#[verifier::opaque]
pub open spec fn stored_value(
    cx: CodecEnv,
    k: KernelContract,
    at: CallMemory,
    i: int,
    bi: int,
) -> Tensor {
    Seq::new(value_len(k, at, i, bi), |e: int| finite_val(stored_num(cx, k, at, i, bi, e)))
}

/// **A later item takes a value from item `i`**: it was judged on what the kernel had inside for
/// item `i`, which need not be what item `i` stored.
#[verifier::opaque]
pub open spec fn carried_on(k: KernelContract, at: CallMemory, i: int) -> bool {
    exists|h: int|
        h < item_count(at.m0, at.args, k) && #[trigger] item_takes_from(k, at.args, at.m0, h, i)
}

/// **A miss of item `i` can be read as one number**: every element of its values is stored, as one
/// finite number, and no later item of the call takes a value from it. Never a part of
/// `item_faulted`: that is what `meets` excuses.
///
/// **It is asked of the item, not of one value.** So where a unit has a body value that no output
/// stores, no miss of an item in it can be read (`lemma_unstored_is_lost`), also one that shows in
/// what the item did store. And where a later item takes a value from item `i`, as an extended
/// operand does, no miss of item `i` can be read, whatever is stored
/// (`lemma_carried_miss_is_lost`). A unit that is a whole step has inner values that nobody stores,
/// so none of its misses can be read: the keys and values that the missed item stored are finite
/// numbers in memory, and still each value of the item is `Fault` in the valuation, and so is each
/// one computed from it.
///
/// **What that takes from the claim.** It matters by a measure that refuses a number which a kernel
/// gave, as the served library's may, or any other that fits
/// (`coral_spec::serving::any_relation::fits`). By the run's own measure (`run_accepts`) a call
/// that stored what it computed misses nothing. By a measure that refuses one, the tokens computed
/// from any value of that item fall out: the item's own token, and each later token of the request
/// that attends to its stored keys and values. `named_serve_holds` then says nothing of them, where
/// for a readable miss it still gives each its valuation, with the miss as an exception by name.
/// The release claim says nothing of a token computed from a miss of either kind (`clean_outputs`).
/// Other requests' tokens keep what is said of them.
// verus-lint: allow(no-new-open-spec-theorems): a word of the statement, read as it stands; it goes to core/spec with the claim that reads it
pub open spec fn readable(cx: CodecEnv, k: KernelContract, at: CallMemory, i: int) -> bool {
    &&& one_number(cx, k, at, i)
    &&& stored_whole(k, at, i)
    &&& !carried_on(k, at, i)
}

/// **A readable miss**: the item missed, and what it stored can be read as one number (`readable`,
/// which says when none can). No item of a unit that is a whole step has one.
#[verifier::opaque]
pub open spec fn item_readable_miss(sem: Sem, k: KernelContract, ev: UnitEvent, i: int) -> bool {
    item_missed(sem, k, ev, i) && readable(sem.codecs, k, seen(ev), i)
}

/// Item `i` leaves no number to go on with: it faulted, or its miss is unreadable.
#[verifier::opaque]
pub open spec fn item_lost(sem: Sem, k: KernelContract, ev: UnitEvent, i: int) -> bool {
    item_faulted(sem.codecs, k, ev, i) || (item_missed(sem, k, ev, i) && !readable(
        sem.codecs,
        k,
        seen(ev),
        i,
    ))
}

/// The values of the unit's readable misses.
#[verifier::opaque]
pub open spec fn unit_readable_misses(
    sem: Sem,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
) -> ISet<ValueId> {
    ISet::new(
        |id: ValueId|
            exists|ib: (int, int)|
                0 <= ib.0 < item_count(entry(ev), ev.args, k) && 0 <= ib.1 < k.body.len()
                    && item_readable_miss(sem, k, ev, ib.0) && #[trigger] body_value_id(
                    entry(ev),
                    ev.args,
                    names,
                    b,
                    ib.0,
                    ib.1,
                ) == Some(id),
    )
}

/// The values of the unit's lost items.
#[verifier::opaque]
pub open spec fn unit_lost(
    sem: Sem,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
) -> ISet<ValueId> {
    ISet::new(
        |id: ValueId|
            exists|ib: (int, int)|
                0 <= ib.0 < item_count(entry(ev), ev.args, k) && 0 <= ib.1 < k.body.len()
                    && item_lost(sem, k, ev, ib.0) && #[trigger] body_value_id(
                    entry(ev),
                    ev.args,
                    names,
                    b,
                    ib.0,
                    ib.1,
                ) == Some(id),
    )
}

// ---------------------------------------------------------------- One call
/// One call of a run.
pub ghost struct RanUnit {
    /// The unit.
    pub u: Unit,
    /// Its contract.
    pub k: KernelContract,
    /// What it did.
    pub ev: UnitEvent,
    /// The names of its items.
    pub names: Names,
}

/// `unit_lost` of a call.
// verus-lint: allow(no-new-open-spec-theorems): a name for one set of a call
pub open spec fn lost_in(sem: Sem, x: RanUnit) -> ISet<ValueId> {
    unit_lost(sem, x.k, x.u.binding, x.ev, x.names)
}

/// `unit_readable_misses` of a call.
// verus-lint: allow(no-new-open-spec-theorems): a name for one set of a call
pub open spec fn misses_in(sem: Sem, x: RanUnit) -> ISet<ValueId> {
    unit_readable_misses(sem, x.k, x.u.binding, x.ev, x.names)
}

/// What call `x` was given is what `env` says of the values that the graph names for it.
// verus-lint: allow(no-new-open-spec-theorems): `inputs_hold` of a call
pub open spec fn given_as(cx: CodecEnv, x: RanUnit, env: Env) -> bool {
    inputs_hold(cx, entry(x.ev), x.ev.args, x.names, x.k, x.u.binding, env)
}

/// What call `x` stored is what `env` says.
// verus-lint: allow(no-new-open-spec-theorems): `outputs_hold` of a call
pub open spec fn stored_as(cx: CodecEnv, x: RanUnit, env: Env) -> bool {
    outputs_hold(cx, exit(x.ev), x.ev.args, x.names, x.k, x.u.binding, env)
}

/// Item `ib.0`'s body value `ib.1` of call `x` is `id`.
// verus-lint: allow(no-new-open-spec-theorems): a word of the statement, read as it stands; it goes to core/spec with the claim that reads it
pub open spec fn judges(x: RanUnit, ib: (int, int), id: ValueId) -> bool {
    &&& 0 <= ib.0 < item_count(entry(x.ev), x.ev.args, x.k)
    &&& 0 <= ib.1 < x.k.body.len()
    &&& body_value_id(entry(x.ev), x.ev.args, x.names, x.u.binding, ib.0, ib.1) == Some(id)
}

// ---------------------------------------------------------------- A valuation that names misses
/// What a valuation is checked against when a run's readable misses are named
/// (`crate::execution::miss`).
pub ghost struct Marks {
    /// What may be `Fault` though its inputs are `Ok`: the values of the items that faulted, or
    /// whose miss cannot be read as one number.
    pub faults: ISet<ValueId>,
    /// What may be `Ok` though it is no acceptable result: the run's readable misses.
    pub misses: ISet<ValueId>,
}

/// A computed value whose inputs are all `Ok`, and that is `Ok` with its length. Nothing is said of
/// how good it is.
#[verifier::opaque]
pub open spec fn has_a_number(w: EvaluationContext, env: Env, id: ValueId) -> bool {
    let n = w.operator_graph.nodes[id.node];
    let ids = input_ids(w.operator_graph, w.step_graph, id);
    &&& instantiated(w.operator_graph, w.step_graph, id) && !is_pad(
        w.operator_graph,
        w.step_graph,
        id.step,
    )
    &&& w.operator_graph.kinds.contains_key(n.op) && (w.operator_graph.kinds[n.op] is Continuous
        || w.operator_graph.kinds[n.op] is Discrete)
    &&& forall|i: int, j: int|
        0 <= i < ids.len() && 0 <= j < ids[i].len() ==> env.contains_key(#[trigger] ids[i][j])
    &&& all_ok(env, ids)
    &&& env.contains_key(id) && env[id] is Ok && ok_value(env[id]).len() == (w.operator_graph.lens)(
        id,
    )
}

/// Local validity with the readable misses named: `node_ok`, or a named miss that has a number.
// verus-lint: allow(no-new-open-spec-theorems): a word of the statement, read as it stands; it goes to core/spec with the claim that reads it
pub open spec fn node_ok_named(w: EvaluationContext, mk: Marks, env: Env, id: ValueId) -> bool {
    node_ok(w, mk.faults, env, id) || (mk.misses.contains(id) && has_a_number(w, env, id))
}

/// `explains`, with the readable misses named. Without any it is `explains`.
#[verifier::opaque]
pub open spec fn explains_named(w: EvaluationContext, mk: Marks, env: Env) -> bool {
    forall|id: ValueId| #[trigger] env.contains_key(id) ==> node_ok_named(w, mk, env, id)
}

// ---------------------------------------------------------------- the values before a unit
/// A valuation that explains itself is known.
pub proof fn lemma_explained_known(w: EvaluationContext, mk: Marks, env: Env)
    requires
        explains_named(w, mk, env),
    ensures
        known(w, env),
{
    reveal(explains_named);
    reveal(has_a_number);
    reveal(known);
    assert forall|id: ValueId| #[trigger] env.contains_key(id) implies value_known(w, env, id) by {
        assert(node_ok_named(w, mk, env, id));
    }
}

} // verus!
