//! **What host work did in the trace's memory, it did on its own past**: one proof, for the
//! session's serial run and for each run that a test makes up. The trusted row
//! `host_memory_truthful` speaks of each host op on its own past; what ran speaks of the trace's
//! memory.
use super::*;
#[cfg(verus_keep_ghost)]
use crate::plugin::backend::lemma_holds_agree;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{host_works_in_views, source_contract_unwritten, work_in_views};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{past_run::*, physical_safety::*, *};

verus! {

/// What host op `i`, whose entry is `k`, did in the trace's memory.
// verus-lint: allow(no-new-open-spec): one call at its arguments
pub open spec fn did_in_device_trace(
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k: (DeviceId, int),
    i: int,
) -> bool {
    host_work_did(
        ran[k],
        r.trace.ops[i],
        names_honest(ran) && source_unwritten(r, ran[k], i) && sources_apart(ran),
    )
}

/// **Host op `i`, whose entry is `k`, did its work on its own past too**, given that this past
/// agrees with the trace's memory where the op's contract reads, and that no op before it in the
/// trace comes after it. The caller's lemma about the past gives both.
pub proof fn lemma_host_work_on_past(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k: (DeviceId, int),
    i: int,
)
    requires
        host_works_in_views(d, r, ran),
        is_host(d.devices, k.0) && 0 <= i < r.trace.ops.len(),
        event_partial_ok(
            ev_of(d, r, i),
            r.invocations[r.trace.ops[i].step as int].args,
            r.trace.ops[i].event,
        ),
        op_entry_facts_hold(d, past_run(d, r), i),
        agree_on(
            past_mem(d, r, i),
            r.trace.ops[i].event.m0,
            contract_consults(d, past_run(d, r), i),
        ),
        forall|j: int| 0 <= j < i ==> !#[trigger] hb(d, run_fences(r), r.trace, i, j),
        forall|j: int|
            0 <= j < i ==> #[trigger] op_writes(d, r, j).subset_of(
                contract_writes(d, past_run(d, r), j),
            ),
        logged(r.logs, k.0, k.1, op_ref(r.trace.ops[i])),
        ran.contains_key(k),
        did_in_device_trace(r, ran, k, i),
    ensures
        host_work_did(
            ran[k],
            past_run(d, r).trace.ops[i],
            names_honest(ran) && source_contract_unwritten(d, r, ran[k], i) && sources_apart(ran),
        ),
{
    let (p, w, o) = (past_run(d, r), ran[k], r.trace.ops[i]);
    let (e, args, pm) = (
        contract_of(d, o.plan, o.unit as int).events[o.local as int],
        r.invocations[o.step as int].args,
        past_mem(d, r, i),
    );
    assert(p.trace.ops[i] == past_op(d, r, i));
    assert(ran.contains_key((k.0, k.1)));
    assert(work_in_views(w, e, args, pm)) by {
        reveal(host_works_in_views);
    }
    assert(ints_hold(e.int_pre, pm, args));
    reveal(work_in_views);
    reveal(host_work_did);
    let named = names_honest(ran) && source_contract_unwritten(d, r, w, i) && sources_apart(ran);
    match w {
        HostWorkEntry::Unit { src, from, dst, after } => {
            assert(same_outside(pm, apply(pm, o.event), o.event.stores));
            if finished(o) {
                assert(agree_on(apply(pm, o.event), o.event.m1, dst.addrs()));
                lemma_holds_agree(o.event.m1, apply(pm, o.event), dst, after);
                if named {
                    assert(source_unwritten(r, w, i)) by {
                        reveal(source_unwritten);
                        reveal(source_contract_unwritten);
                        assert forall|j: int, a: Addr|
                            0 <= j < i && #[trigger] source_byte(w, a) is Some implies !(
                        #[trigger] r.trace.ops[j].event.stores.contains(a)) by {
                            assert(!hb(d, run_fences(r), r.trace, i, j));
                            assert(!contract_writes(d, p, j).contains(a));
                            assert(op_writes(d, r, j).subset_of(contract_writes(d, p, j)));
                        }
                    }
                    assert forall|x: Addr| #[trigger]
                        src.addrs().contains(x) implies contract_consults(d, p, i).contains(x) by {}
                    lemma_holds_agree(o.event.m0, pm, src, from);
                }
            }
        },
        HostWorkEntry::Read { src, bytes } => {
            assert(apply(pm, o.event).bytes =~= pm.bytes);
            if finished(o) {
                assert forall|x: Addr| #[trigger] src.addrs().contains(x) implies contract_consults(
                    d,
                    p,
                    i,
                ).contains(x) by {}
                lemma_holds_agree(o.event.m0, pm, src, bytes);
            }
        },
        HostWorkEntry::Saw => {},
    }
}

} // verus!
