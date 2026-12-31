//! **What the server's own part of a miss is: nothing** (`calls_ran`). `serve_holds` excuses each
//! value that was computed from a miss. This says which values can be one: those of a declared
//! contract, in a call that ran and read what its invocation says was there.
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::{
    contract_of, optimized_graph, plan_unit, writes_disjoint_from_fact,
};
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::{
    KernelContract, entry, item_count, item_inputs, member_count, member_id, members_exact,
    mirrors_ok, copied_values_exact, numbers_stay, ports_used, unit_misses, unit_taint,
};
#[cfg(verus_keep_ghost)]
use crate::model::eval::clean;
#[cfg(verus_keep_ghost)]
use crate::model::eval::{Sem, no_codecs};
#[cfg(verus_keep_ghost)]
use crate::model::graph::ValueId;
#[cfg(verus_keep_ghost)]
use crate::execution::memory::{Args, Mem, MemAssert, holds};
#[cfg(verus_keep_ghost)]
use crate::execution::run::device_assumptions::unit_ops_agree;
#[cfg(verus_keep_ghost)]
use crate::execution::run::Run;
#[cfg(verus_keep_ghost)]
use crate::execution::run::{unit_engine_built, unit_finished, evaluation_context_of};
use vstd::prelude::*;

verus! {

/// Integer fact `a` of event `e` speaks of the memory that the call starts from: no event before
/// `e` writes a byte that it reads, from whatever memory that event may start. It hangs on the
/// contract and the arguments alone. A fact about a word that an earlier event makes is no such
/// fact: when the call starts, the place may hold anything.
#[verifier::opaque]
pub open spec fn entry_fact(c: KernelContract, args: Args, e: int, a: MemAssert) -> bool {
    forall|j: int| 0 <= j < e ==> writes_disjoint_from_fact(#[trigger] c.events[j], args, a)
}

/// **Each integer fact that contract `c` asks of the memory which the call starts from holds in
/// `m`** (`entry_fact`), whichever of its events asks it.
#[verifier::opaque]
pub open spec fn entry_int_pre_holds(c: KernelContract, args: Args, m: Mem) -> bool {
    forall|e: int, x: int|
        #![trigger c.events[e].int_pre[x]]
        0 <= e < c.events.len() && 0 <= x < c.events[e].int_pre.len() && entry_fact(
            c,
            args,
            e,
            c.events[e].int_pre[x],
        ) ==> !(c.events[e].int_pre[x] is Stores) && holds(
            no_codecs(),
            m,
            args,
            IMap::empty(),
            c.events[e].int_pre[x],
            IMap::empty(),
        )
}

/// **What the call computed from is what the graph says**: each value that a body node of item `i`
/// reads at a port is, in order, the one that the graph gives that node as its input
/// (`members_exact`). Every port has a reader, a body node or an output that copies it, or it is a
/// mirror (`ports_used`); and a mirror names what the port that it copies names (`mirrors_ok`). So
/// the invocation's names cannot put another value in the place of an input. Of a port that is only
/// copied, the names alone say what it holds.
#[verifier::opaque]
pub open spec fn inputs_named(sem: Sem, d: Deployment, r: Run, k: int, u: int) -> bool {
    let (st, ev) = (r.invocations[k], r.invocations[k].units[u]);
    let (c, b) = (contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding);
    &&& ports_used(c) && mirrors_ok(optimized_graph(d).nodes, optimized_graph(d).kinds, c, b)
    &&& forall|i: int, bi: int, a: int|
        0 <= i < item_count(entry(ev), ev.args, c) && 0 <= bi < c.body.len() && 0 <= a
            < c.body[bi].args.len() ==> #[trigger] members_exact(
            evaluation_context_of(sem, d, r),
            c,
            b,
            ev.args,
            st.names,
            entry(ev),
            i,
            bi,
            a,
        )
}

/// The values that unit `u` of invocation `k` lost: those of its items that faulted or missed.
#[verifier::opaque]
pub open spec fn tainted_by(sem: Sem, d: Deployment, r: Run, k: int, u: int) -> ISet<ValueId> {
    let st = r.invocations[k];
    unit_taint(
        sem,
        contract_of(d, st.plan, u),
        plan_unit(d, st.plan, u).binding,
        st.units[u],
        st.names,
    )
}

/// Call `a` stands before call `b`: in an earlier invocation, or in the same one at an earlier
/// unit.
pub open spec fn comes_first(a: (int, int), b: (int, int)) -> bool {
    a.0 < b.0 || a.0 == b.0 && a.1 < b.1
}

/// **What was lost before the call** of unit `u` of invocation `k`, by any call that stands before
/// it.
#[verifier::opaque]
pub open spec fn tainted_before(sem: Sem, d: Deployment, r: Run, k: int, u: int) -> ISet<ValueId> {
    ISet::new(
        |id: ValueId|
            exists|k2: int, u2: int|
                0 <= k2 && 0 <= u2 < d.plans[r.invocations[k2].plan as int].units.len()
                    && comes_first((k2, u2), (k, u)) && #[trigger] tainted_by(
                    sem,
                    d,
                    r,
                    k2,
                    u2,
                ).contains(id),
    )
}

/// Some value that a port of the unit names for item `i` rests on one that was lost before the
/// call.
#[verifier::opaque]
pub open spec fn reads_tainted_value(
    sem: Sem,
    d: Deployment,
    r: Run,
    k: int,
    u: int,
    i: int,
) -> bool {
    let (st, ev) = (r.invocations[k], r.invocations[k].units[u]);
    let (c, b) = (contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding);
    exists|p: int, j: int|
        0 <= p < c.inputs.len() && 0 <= j < member_count(entry(ev), ev.args, c.inputs[p], i) && (
        #[trigger] member_id(entry(ev), ev.args, st.names, b.inputs[p], i, j) matches Some(x)
            && !clean(evaluation_context_of(sem, d, r), tainted_before(sem, d, r, k, u), x))
}

/// **No item found an input missing without a cause**: if a number that item `i` reads is not
/// there, or is not finite, then a value that its ports name rests on one that an earlier call
/// lost. No item excuses itself by its own loss, and no two calls excuse each other. So a server
/// that hands a kernel bytes which nobody wrote, while all that they stand for was computed well,
/// does not have this.
#[verifier::opaque]
pub open spec fn missing_inputs_explained(sem: Sem, d: Deployment, r: Run, k: int, u: int) -> bool {
    let ev = r.invocations[k].units[u];
    let c = contract_of(d, r.invocations[k].plan, u);
    forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, c) && #[trigger] item_inputs(
            sem.codecs,
            entry(ev),
            ev.args,
            c,
            i,
        ) is None ==> reads_tainted_value(sem, d, r, k, u, i)
}

/// **The call of unit `u` of invocation `k` ran, and a miss in it is not the server's.** Its
/// invocation has every event of the unit's contract, each of them ended on its device, read the
/// bytes that the invocation says were there, and stored what the invocation says it stored. If the
/// bytes are the server's own (a table that the host built, or an upload of bytes that the host
/// wrote), what it makes from good inputs is right: no value of the unit is a miss; what it
/// computes from finite inputs is finite (`numbers_stay`); and each finite number that it copies
/// arrives as it was (`copied_values_exact`), so no upload hands a NaN on in its place. If they are
/// a kernel's or a copy's, its contract is a declared one: the claim says that once, of every unit
/// (`contracts_declared`). The memory that it started from had the integer facts that its contract
/// asks of it there (`entry_int_pre_holds`). And it computed from what the graph says
/// (`inputs_named`), and found an input missing or not finite only where it comes from a value that
/// an earlier call lost (`missing_inputs_explained`). What follows from these lines is proved
/// beside the claim (`theorem_first_loss`, core/theorems): nothing is lost in a run before a
/// declared kernel stored a wrong result, or one that is not finite, from inputs that were there.
///
/// Not said: that this first loss is one that this very output was computed from. An input that is
/// only copied, and that no body node reads, names its value by the invocation's names alone, so an
/// earlier loss of another request may be named there.
#[verifier::opaque]
pub open spec fn call_ran(sem: Sem, d: Deployment, r: Run, k: int, u: int) -> bool {
    let st = r.invocations[k];
    let c = contract_of(d, st.plan, u);
    &&& u < st.units.len() && st.units[u].events.len() == c.events.len()
    &&& unit_finished(r, k, u) && unit_ops_agree(r, k, u)
    &&& entry_int_pre_holds(c, st.units[u].args, entry(st.units[u]))
    &&& inputs_named(sem, d, r, k, u)
    &&& missing_inputs_explained(sem, d, r, k, u)
    &&& unit_engine_built(d, r, k, u) ==> {
        &&& unit_misses(sem, c, plan_unit(d, st.plan, u).binding, st.units[u], st.names) == ISet::<
            ValueId,
        >::empty()
        &&& numbers_stay(sem, c, st.units[u])
        &&& copied_values_exact(sem.codecs, c, st.units[u])
    }
}

/// **Every call of every invocation ran**, each unit of the invocation's plan counted: so a miss is
/// a declared contract's, and never a call that was left out, a call that read other bytes than its
/// invocation says, or a table that the host built wrong.
///
/// Not said here: whose value a missed item is. The invocation's names tell it, and they are the
/// server's word. Of them `computed_items_listed` says: an item that computes names, if any, a step
/// that its invocation lists; an item whose key reads no word of memory names the step at its own
/// place; one whose key is a word, the step at that word's place, and no step if the word points
/// past them. That the word is the right one is not said.
#[verifier::opaque]
pub open spec fn calls_ran(sem: Sem, d: Deployment, r: Run) -> bool {
    forall|k: int, u: int|
        0 <= k < r.invocations.len() && 0 <= u < d.plans[r.invocations[k].plan as int].units.len()
            ==> #[trigger] call_ran(sem, d, r, k, u)
}

} // verus!
