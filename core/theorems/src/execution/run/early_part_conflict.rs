//! **What `early_parts_apart` says of one early part**, of any run: refused with an op whose
//! contract names a byte it will write, when nothing joins the two
//! (`lemma_unordered_early_write_refused`); kept when it is the only one and is joined to all that
//! it meets (`lemma_early_joined`). A control opens the rule through one of the two, so its own
//! run's invocations and logs do not stand beside the rule's quantifiers.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// A part `e` that runs early will write byte `x`, which the contract of op `i` of another
/// invocation names, and no wait joins it with `i`'s part `a`: refused.
pub proof fn lemma_unordered_early_write_refused(
    d: Deployment,
    r: Run,
    a: Part,
    e: Part,
    i: int,
    x: Addr,
)
    requires
        0 <= i < r.trace.ops.len() && op_ref(r.trace.ops[i]) == a.0 && r.trace.ops[i].step
            != e.0.step,
        part_logged(r.logs, a) && part_logged(r.logs, e),
        is_event(d, r, e.0) && runs_early(d, event_of(d, r, e.0)) && !op_present(r, e.0),
        event_write_bytes(d, r, e.0).contains(x) && contract_consults(d, r, i).contains(x),
        parts(d, r, a.0).contains(a.1) && order_meet(d, r, a, e),
        !part_path(r.logs, a, e) && !part_path(r.logs, e, a),
    ensures
        !early_parts_apart(d, r),
{
    reveal(early_parts_apart);
    assert(!event_write_bytes(d, r, e.0).disjoint(contract_consults(d, r, i)));
    assert(a == (op_ref(r.trace.ops[i]), a.1) && e == (e.0, e.1));
    assert(part_logged(r.logs, (e.0, e.1)) && order_meet(
        d,
        r,
        (op_ref(r.trace.ops[i]), a.1),
        (e.0, e.1),
    ));
}

/// `e` is the only part in a log whose op the trace does not name, and of the ops that the rule
/// compares it with, each part that meets it is joined with it: kept.
pub proof fn lemma_early_joined(d: Deployment, r: Run, e: Part)
    requires
        forall|e2: EventRef, x: DeviceId| #[trigger]
            part_logged(r.logs, (e2, x)) && !op_present(r, e2) ==> (e2, x) == e,
        forall|i: int, y: DeviceId|
            0 <= i < r.trace.ops.len() && (r.trace.ops[i].step == e.0.step ==> plan_ordered(
                d,
                r,
                e.0,
                op_ref(r.trace.ops[i]),
            )) && parts(d, r, op_ref(r.trace.ops[i])).contains(y) && #[trigger] order_meet(
                d,
                r,
                (op_ref(r.trace.ops[i]), y),
                e,
            ) ==> part_path(r.logs, (op_ref(r.trace.ops[i]), y), e),
    ensures
        early_parts_apart(d, r),
{
    reveal(early_parts_apart);
}

} // verus!
