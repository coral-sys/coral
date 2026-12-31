//! Small runs that meet what some controls of `submit_controls` assume. A control that starts from
//! an assumption shows nothing if no run meets it; each lemma here names its control and gives such
//! a run. None is a run that is accepted.
#[cfg(verus_keep_ghost)]
use crate::control_fixture::*;
#[cfg(verus_keep_ghost)]
use crate::submit_controls::*;
#[cfg(verus_keep_ghost)]
use crate::submit_order_controls::*;
#[cfg(verus_keep_ghost)]
use crate::run_prefix_controls::{cut_call, cut_launches};
#[cfg(verus_keep_ghost)]
use crate::vendor_assumption_controls::bare_call;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// `control_done_of_one_part`: unit 0 of `joint_run` is a joint event of GPUs 1 and 2.
proof fn witness_joint_parts()
    ensures
        ({
            let r = Run { invocations: joint_run().invocations, ..run_of(IMap::empty()) };
            parts(joint_deployment(), r, at(0, 0)).contains(dev(1)) && parts(
                joint_deployment(),
                r,
                at(0, 0),
            ).contains(dev(2))
        }),
{
    let d = joint_deployment();
    let r = Run { invocations: joint_run().invocations, ..run_of(IMap::empty()) };
    assert(d.contracts.contains_key(ContractId(0)));
    assert(event_of(d, r, at(0, 0)).launches[0].device == dev(1));
    assert(event_of(d, r, at(0, 0)).launches[1].device == dev(2));
}

/// The plan of `copy_deployment` with its one unit run by the host itself.
spec fn host_deployment() -> Deployment {
    Deployment {
        contracts: IMap::new(
            |c: ContractId| c.0 == 0,
            |c: ContractId|
                ex_contract(seq![ex_launch(0, None)], Seq::empty(), seq![ex_view(0, true)]),
        ),
        ..copy_deployment(0, seq![1])
    }
}

/// `control_wait_on_host_without_done` and `control_host_writes_outside`: unit 0 of this plan is
/// host work, and an event can change a byte it does not store.
proof fn witness_host_work()
    ensures
        ({
            let empty = Mem { bytes: IMap::empty() };
            let one = Mem { bytes: IMap::empty().insert(Addr { device: dev(0), offset: 0 }, 1u8) };
            let e = EventExecution {
                m0: empty,
                m1: one,
                loads: ISet::empty(),
                stores: ISet::empty(),
            };
            &&& parts(
                host_deployment(),
                Run { invocations: copy_run(Seq::empty()).invocations, ..run_of(IMap::empty()) },
                at(0, 0),
            ).contains(dev(0))
            &&& op_on_host(host_deployment(), ran(0, e))
            &&& !same_outside(e.m0, e.m1, e.stores)
        }),
{
    reveal(op_on_host);
    let d = host_deployment();
    let r = Run { invocations: copy_run(Seq::empty()).invocations, ..run_of(IMap::empty()) };
    assert(r.invocations[0] == copy_invocation());
    assert(d.contracts.contains_key(ContractId(0)));
    assert(contract_of(d, 0, 0).events[0].launches[0].device == dev(0));
    assert(event_of(d, r, at(0, 0)).launches[0].device == dev(0));
    assert(is_host(d.devices, dev(0)));
    let x = Addr { device: dev(0), offset: 0 };
    let e = EventExecution {
        m0: Mem { bytes: IMap::empty() },
        m1: Mem { bytes: IMap::empty().insert(x, 1u8) },
        loads: ISet::empty(),
        stores: ISet::empty(),
    };
    assert(e.stores.complement().contains(x));
    assert(!e.stores.contains(x) && !e.m0.bytes.contains_key(x) && e.m1.bytes.contains_key(x));
    assert(is_host(
        d.devices,
        contract_of(d, ran(0, e).plan, ran(0, e).unit as int).events[ran(
            0,
            e,
        ).local as int].launches[0].device,
    ));
}

/// `control_slot_rewritten_before_done`: the uploads of records 1 and 2 of `copy_run` read the same
/// host bytes, and the first is an upload.
proof fn witness_host_bytes_overlap()
    ensures
        ({
            let (d, r) = (
                copy_deployment(0, seq![1]),
                Run { invocations: copy_run(Seq::empty()).invocations, ..run_of(IMap::empty()) },
            );
            is_upload(d, r, at(1, 0)) && !host_bytes(d, r, at(1, 0)).disjoint(
                host_bytes(d, r, at(2, 0)),
            )
        }),
{
    let (d, r) = (
        copy_deployment(0, seq![1]),
        Run { invocations: copy_run(Seq::empty()).invocations, ..run_of(IMap::empty()) },
    );
    let x = Addr { device: dev(0), offset: 0 };
    lemma_reads_host_byte(r, 1);
    lemma_reads_host_byte(r, 2);
    lemma_is_upload(0, seq![1], Seq::empty(), 1, 0);
    assert(is_upload(d, r, at(1, 0))) by {
        reveal(is_upload);
    }
    assert(host_bytes(d, r, at(1, 0)).contains(x) && host_bytes(d, r, at(2, 0)).contains(x));
}

/// The upload of record `k` reads byte 0 of the host.
proof fn lemma_reads_host_byte(r: Run, k: nat)
    requires
        k < 3,
        r.invocations == copy_run(Seq::empty()).invocations,
    ensures
        host_bytes(copy_deployment(0, seq![1]), r, at(k, 0)).contains(
            Addr { device: dev(0), offset: 0 },
        ),
{
    reveal(host_bytes);
    let (d, b, args, tiles) = (
        copy_deployment(0, seq![1]),
        BufferId(0),
        copy_args(),
        seq![ex_linear(4)],
    );
    assert(r.invocations[k as int] == copy_invocation());
    assert(d.contracts.contains_key(ContractId(0)));
    let e = event_of(d, r, at(k, 0));
    assert(e.reads[0].cells[0].buffer == b);
    assert(cells_touch(e.reads[0].cells, b));
    assert(view_touches(e.reads[0], b));
    assert(event_touches(e, b));
    assert(eval_linear(args, Seq::empty(), ex_linear(4)) == Some(4int));
    reveal_with_fuel(tile_offset, 3);
    assert(tile_offset(args, tiles, 0) == Some(0int));
    assert(tile_offset(args, tiles, 1) == Some(4int));
    assert(copy_frame().allocs[AllocId(0)].tiles == tiles);
    assert(buffer_bytes(args, copy_frame(), b) == byte_range(args.base[b], 4));
    assert(is_host(d.devices, dev(0)));
}

/// `control_host_work_writes_slot` (`k == 2`) and `control_slot_still_being_written` (`k == 0`):
/// record `k`'s event can store into the host byte that record 1's upload reads.
proof fn witness_host_store_overlaps(k: nat, event: EventExecution)
    requires
        k == 0 || k == 2,
        event.stores == only(Addr { device: dev(0), offset: 0 }),
    ensures
        ({
            let unit = UnitEvent {
                args: copy_args(),
                events: seq![event],
                body_values: IMap::empty(),
            };
            let steps = seq![copy_invocation(), copy_invocation(), copy_invocation()].update(
                k as int,
                PlanInvocation { units: seq![unit], ..copy_invocation() },
            );
            let r = Run { invocations: steps, ..run_of(IMap::empty()) };
            is_event(copy_deployment(0, seq![1]), r, at(k, 0))
                && !steps[k as int].units[0].events[0].stores.disjoint(
                host_bytes(copy_deployment(0, seq![1]), r, at(1, 0)),
            )
        }),
{
    reveal(host_bytes);
    let unit = UnitEvent { args: copy_args(), events: seq![event], body_values: IMap::empty() };
    let steps = seq![copy_invocation(), copy_invocation(), copy_invocation()].update(
        k as int,
        PlanInvocation { units: seq![unit], ..copy_invocation() },
    );
    let (d, r) = (copy_deployment(0, seq![1]), Run { invocations: steps, ..run_of(IMap::empty()) });
    let r0 = Run { invocations: copy_run(Seq::empty()).invocations, ..run_of(IMap::empty()) };
    let x = Addr { device: dev(0), offset: 0 };
    lemma_reads_host_byte(r0, 1);
    assert(r.invocations[1] == r0.invocations[1]);
    assert(d.contracts.contains_key(ContractId(0)));
    assert(r.invocations[k as int].units[0].events[0] == event);
    assert(host_bytes(d, r, at(1, 0)) =~= host_bytes(d, r0, at(1, 0)));
    assert(event.stores.contains(x) && host_bytes(d, r, at(1, 0)).contains(x));
}

/// `control_wrong_call`: a call can carry another code than its launch.
proof fn witness_wrong_code()
    ensures
        (Sent { code: seq![1u8], ..bare_call() }).code != event_of(
            copy_deployment(0, seq![1]),
            copy_run(Seq::empty()),
            at(0, 0),
        ).launches[0].digest,
{
    lemma_copy_event(0, seq![1], Seq::empty(), 0);
    assert(seq![1u8].len() == 1);
}

/// `control_wrong_call`: a call can run on the communicator its launch names, at another rank: GPU
/// 1's half of the all-reduce on a GPU that joined at rank 1.
proof fn witness_wrong_rank()
    ensures
        ({
            let ls = cut_launches(0);
            let joined = CommMembership {
                comm: CommId(0),
                rank: RankId(1),
                world: launch_count_on(ls, CommId(0)),
            };
            &&& ls[0].comm == Some(CommId(0))
            &&& (Sent { comm: Some(joined), ..cut_call(0, 1) }).comm != comm_at(ls, 0)
        }),
{
    assert(cut_launches(0)[0].rank == RankId(0));
}

/// `control_wrong_call`: a call can run on a communicator where its launch names none.
proof fn witness_wrong_comm()
    ensures
        (Sent {
            comm: Some(CommMembership { comm: CommId(0), rank: RankId(0), world: 1 }),
            ..bare_call()
        }).comm != comm_at(
            event_of(copy_deployment(0, seq![1]), copy_run(Seq::empty()), at(0, 0)).launches,
            0,
        ),
{
    lemma_copy_event(0, seq![1], Seq::empty(), 0);
}

} // verus!
