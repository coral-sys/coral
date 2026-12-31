//! Control for `contracts_apart`: the small two-GPU run with no submission log at all, so no wait
//! between its records. Its two readbacks (unit 5 of each record) write the one readback buffer,
//! and nothing orders them, so `contracts_apart` is false. The order across records is the engine's
//! to give; without it the ownership proof's premise fails, as it must.
#[cfg(verus_keep_ghost)]
use crate::small_plan::*;
#[cfg(verus_keep_ghost)]
use crate::small_plan_facts::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// No log, so no wait of any kind.
pub(crate) open spec fn no_logs() -> IMap<DeviceId, SubmitLog> {
    IMap::empty()
}

/// The run with no logs.
pub(crate) open spec fn bare_run() -> Run {
    small_run(no_logs(), IMap::empty())
}

/// No part waits on another when no log holds a part.
proof fn lemma_no_waits(a: Part, b: Part)
    ensures
        !waits_for(no_logs(), a, b),
{
    reveal(waits_for);
    reveal(wait_kind);
    reveal(stream_wait);
    reveal(captured_wait);
    reveal(device_wait);
    reveal(host_seen_wait);
}

/// The bare run has no fence.
proof fn lemma_no_fences(e1: EventRef, e2: EventRef)
    ensures
        !run_fences(bare_run()).contains((e1, e2)),
{
    reveal(run_fences);
    reveal(submitted_waits);
    assert forall|x: DeviceId, y: DeviceId| !waits_for(no_logs(), (e1, x), (e2, y)) by {
        lemma_no_waits((e1, x), (e2, y));
    }
}

/// With no fence, every step of a happens-before path stays in its first op's record.
proof fn lemma_path_one_record(path: Seq<int>, q: int)
    requires
        path.len() >= 2,
        forall|k: int| 0 <= k < path.len() ==> 0 <= #[trigger] path[k] < bare_run().trace.ops.len(),
        forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(
                small_deployment(),
                run_fences(bare_run()),
                bare_run().trace.ops[path[k]],
                bare_run().trace.ops[path[k + 1]],
            ),
        0 <= q < path.len(),
    ensures
        bare_run().trace.ops[path[q]].step == bare_run().trace.ops[path[0]].step,
    decreases q,
{
    if q > 0 {
        lemma_path_one_record(path, q - 1);
        let a = bare_run().trace.ops[path[q - 1]];
        let b = bare_run().trace.ops[path[q]];
        assert(hb_edge(small_deployment(), run_fences(bare_run()), a, b));
        lemma_no_fences(op_ref(a), op_ref(b));
    }
}

/// Ops of different records of the bare run are not joined by happens-before.
proof fn lemma_no_cross_hb(i: int, i2: int)
    requires
        0 <= i < 14,
        0 <= i2 < 14,
        bare_run().trace.ops[i].step != bare_run().trace.ops[i2].step,
    ensures
        !hb(small_deployment(), run_fences(bare_run()), bare_run().trace, i, i2),
{
    let d = small_deployment();
    let r = bare_run();
    assert(r.trace.ops.len() == 14);
    if hb(d, run_fences(r), r.trace, i, i2) {
        let path = choose|path: Seq<int>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
                0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len()) && (forall|
                k: int,
            |
                #![trigger path[k]]
                0 <= k < path.len() - 1 ==> hb_edge(
                    d,
                    run_fences(r),
                    r.trace.ops[path[k]],
                    r.trace.ops[path[k + 1]],
                ));
        lemma_path_one_record(path, path.len() - 1);
    }
}

/// The two readbacks are of different records and nothing orders them.
proof fn lemma_readbacks_unordered()
    ensures
        unordered(small_deployment(), bare_run(), 5, 12),
{
    assert(bare_run().trace.ops.len() == 14);
    assert(bare_run().trace.ops[5] == small_op(5) && bare_run().trace.ops[12] == small_op(12));
    assert(small_op(5).step == 0 && small_op(12).step == 1);
    lemma_no_cross_hb(5, 12);
    lemma_no_cross_hb(12, 5);
}

/// Readback `i`'s write view covers the readback buffer's first byte.
proof fn lemma_readback_writes(i: nat)
    requires
        i == 5 || i == 12,
    ensures
        views_write_bytes(
            small_op(i).event.m0,
            small_args(small_record_of(i)),
            small_writes(5),
        ).contains(Addr { device: DeviceId(3), offset: small_buffer_base(3) }),
{
    let x = Addr { device: DeviceId(3), offset: small_buffer_base(3) };
    let k = small_record_of(i);
    lemma_whole_bytes(k, small_op(i).event.m0, 3, true);
    assert(small_bytes(3, small_buffer_bytes()).contains(x));
    assert(small_writes(5) == seq![small_whole_view(3, true)]);
    assert(view_write_bytes(small_op(i).event.m0, small_args(k), small_writes(5)[0]).contains(x));
}

/// Both readbacks' contracts name that byte, one writing it.
proof fn lemma_readbacks_share()
    ensures
        contract_writes(small_deployment(), bare_run(), 5).contains(
            Addr { device: DeviceId(3), offset: small_buffer_base(3) },
        ),
        contract_consults(small_deployment(), bare_run(), 12).contains(
            Addr { device: DeviceId(3), offset: small_buffer_base(3) },
        ),
{
    let r = bare_run();
    assert(r.trace.ops[5] == small_op(5) && r.trace.ops[12] == small_op(12));
    assert(r.invocations[0] == small_invocation(0) && r.invocations[1] == small_invocation(1));
    assert(small_record_of(5) == 0 && small_record_of(12) == 1);
    lemma_contract_of(5);
    lemma_readback_writes(5);
    lemma_readback_writes(12);
}

/// **Control: two records' readbacks write one outbox with no wait between them, and
/// `contracts_apart` is false.**
pub(crate) proof fn control_outbox_without_wait()
    ensures
        !contracts_apart(small_deployment(), bare_run()),
{
    lemma_readbacks_unordered();
    lemma_readbacks_share();
    assert(bare_run().trace.ops.len() == 14);
    assert(ops_unordered(small_deployment(), bare_run(), 5, 12));
    reveal(contracts_apart);
}

} // verus!
