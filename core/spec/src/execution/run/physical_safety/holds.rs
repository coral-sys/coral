//! **What physical safety is** (`physical_safety_holds`): the conclusion of
//! `theorem_physical_safety`, by name.
#![allow(unused_imports)]
use crate::execution::plan_verifier::*;
use crate::execution::kernel_contract::*;
use crate::execution::memory::*;
use crate::execution::run::*;
use vstd::prelude::*;
verus! {

/// `theorem_physical_safety`'s conclusion, named: every executed device operation had its integer
/// precondition and defined index words, stayed inside its plan's buffer bytes and left untouched
/// memory alone, and no two conflicting accesses were unordered.
#[verifier::opaque]
pub open spec fn physical_safety_holds(d: Deployment, r: Run) -> bool {
    &&& forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() ==> {
            let o = r.trace.ops[i];
            let se = o.event;
            let ae = contract_of(d, o.plan, o.unit as int).events[o.local as int];
            let args = r.invocations[o.step as int].args;
            &&& ints_hold(ae.int_pre, se.m0, args)
            &&& views_defined(se.m0, args, ae.reads)
            &&& views_defined(se.m0, args, ae.writes)
            &&& se.loads.subset_of(frame_bytes(d, o.plan, args))
            &&& se.stores.subset_of(frame_bytes(d, o.plan, args))
            &&& same_outside(se.m0, se.m1, se.stores)
        }
    &&& race_free(d, run_fences(r), r.trace)
}

/// The integer precondition of trace op `i` holds at its trace memory.
pub open spec fn op_entry_facts_hold(d: Deployment, r: Run, i: int) -> bool {
    let o = r.trace.ops[i];
    ints_hold(
        contract_of(d, o.plan, o.unit as int).events[o.local as int].int_pre,
        o.event.m0,
        r.invocations[o.step as int].args,
    )
}

} // verus!
