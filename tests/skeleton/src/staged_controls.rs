//! Controls for `only_upload_writes`, the plan check that `lemma_staged_at` (the staged bytes at a
//! unit's entry) rests on: a table that a second event of the plan also writes is refused, and its
//! twin without that event is accepted.
#[cfg(verus_keep_ghost)]
use crate::run_prefix_controls::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::staged_tables::*;
use vstd::prelude::*;

verus! {

/// A record of the cut plan at its arguments (for `lemma_cut_record_args`).
spec fn cut_args_invocation() -> PlanInvocation {
    PlanInvocation {
        steps: Seq::empty(),
        plan: 0,
        args: cut_args(),
        names: IMap::empty(),
        units: Seq::new(
            3,
            |u: int|
                UnitEvent {
                    args: cut_args(),
                    events: seq![arbitrary()],
                    body_values: IMap::empty(),
                },
        ),
    }
}

/// The cut plan's arguments fit its frame.
proof fn lemma_cut_args_ok()
    ensures
        args_ok(cut_deployment(), 0, cut_args()),
{
    let st = cut_args_invocation();
    assert forall|u: int| 0 <= u < 3 implies (#[trigger] st.units[u]).events.len() == 1 by {}
    lemma_cut_record_args(st);
}

/// **A second writer of the table: refused.** In the cut plan unit 2's all-reduce writes buffer 0
/// as unit 0's does, so unit 0 is not the buffer's only writer: a reader after unit 2 would see
/// unit 2's bytes, not unit 0's.
proof fn control_second_writer_of_table()
    ensures
        !only_upload_writes(cut_deployment(), 0, 0, 0, BufferId(0)),
{
    reveal(only_upload_writes);
    let (d, args, m) = (cut_deployment(), cut_args(), Mem { bytes: IMap::empty() });
    lemma_cut_units();
    lemma_cut_args_ok();
    lemma_cut_page(m);
    lemma_cut_buffer(args, 0);
    let (e0, e2) = (cut_contract(0).events[0], cut_contract(2).events[0]);
    assert(e2.writes == e0.writes && e2.int_pre == e0.int_pre);
    assert(contract_of(d, 0, 2) == cut_contract(2));
    assert(plan_event(d, 0, 2, 0));
    assert(ints_hold(e2.int_pre, m, args));
    assert(view_write_bytes(m, args, e2.writes[0]).contains(cut_base(0)));
    assert(views_write_bytes(m, args, e2.writes).contains(cut_base(0)));
    assert(buffer_bytes(args, d.plans[0].frame, BufferId(0)).contains(cut_base(0)));
}

/// The cut plan without its second all-reduce: the all-reduce and the kernel.
spec fn one_writer_deployment() -> Deployment {
    Deployment {
        plans: seq![
            ExecutionPlan {
                units: cut_deployment().plans[0].units.take(2),
                sync: ISet::empty(),
                ..cut_deployment().plans[0]
            },
        ],
        ..cut_deployment()
    }
}

/// **The twin: accepted.** Without the second all-reduce, the kernel writes nothing, so unit 0 is
/// buffer 0's only writer.
proof fn example_only_upload_writes_table()
    ensures
        only_upload_writes(one_writer_deployment(), 0, 0, 0, BufferId(0)),
{
    reveal(only_upload_writes);
    let d = one_writer_deployment();
    lemma_cut_units();
    assert forall|u3: int, j3: int, args: Args, m: Mem|
        plan_event(d, 0, u3, j3) && !(u3 == 0 && j3 == 0) && args_ok(d, 0, args) && ints_hold(
            contract_of(d, 0, u3).events[j3].int_pre,
            m,
            args,
        ) implies (#[trigger] views_write_bytes(
        m,
        args,
        contract_of(d, 0, u3).events[j3].writes,
    )).disjoint(buffer_bytes(args, d.plans[0].frame, BufferId(0))) by {
        assert(d.plans[0].units[u3] == cut_deployment().plans[0].units[u3]);
        assert(contract_of(d, 0, u3) == cut_contract(u3 as nat));
        assert(u3 == 1 && j3 == 0);
        assert(args_ok(cut_deployment(), 0, args));
        lemma_cut_unit(args, m, 1);
    }
}

} // verus!
