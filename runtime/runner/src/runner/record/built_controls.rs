//! Controls of what `replays_match` and `plan_edges_joined` are proved from: a record with items of
//! several kinds can meet `run_is_built`; a slice whose graph has a wrong call does not match; a
//! host read at the entry of another read, or after another readback than its plan's, is refused.
#[cfg(verus_keep_ghost)]
use super::edges_logged::{read_case, reads_wait_named};
#[cfg(verus_keep_ghost)]
use super::kept::LoggedHostRead;
#[cfg(verus_keep_ghost)]
use super::listed::host_reads_logged;
#[cfg(verus_keep_ghost)]
use super::replayed::{
    event_launches, lemma_event_launches, lemma_replay_matches, lemma_slice_built, run_is_built,
};
use super::*;
#[cfg(verus_keep_ghost)]
use crate::host_units::PlanRead;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, Deployment, ExecutionPlan, PlanInvocation};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{AtomicEvent, ContractId, KernelContract, Launch, Unit};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{event_of, is_event, replay_ok, replays_match, sent_matches, Run};

verus! {

/// A deployment of one plan, one unit of one event an item of record `rec`, and a run of it: a
/// launch item's event has the item's launches, every other item's event has the one launch
/// `other`. Device `dev` logged the replay `s` of graph `g`.
spec fn made_of(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    dev: DeviceId,
    s: Submission,
    g: RecordedGraph,
    other: Launch,
) -> (Deployment, Run) {
    let ls = |u: int|
        if 0 <= u < rec.2.len() && rec.2[u].work is Launch {
            event_launches(rec, u)
        } else {
            seq![other]
        };
    let d = Deployment {
        contracts: IMap::new(
            |c: ContractId| true,
            |c: ContractId|
                KernelContract {
                    events: seq![AtomicEvent { launches: ls(c.0 as int), ..arbitrary() }],
                    ..arbitrary()
                },
        ),
        plans: seq![
            ExecutionPlan {
                units: Seq::new(
                    rec.2.len(),
                    |u: int| Unit { contract: ContractId(u as nat), ..arbitrary() },
                ),
                ..arbitrary()
            },
        ],
        ..arbitrary()
    };
    let r = Run {
        invocations: Seq::new(
            rec.0 + 1,
            |k: int| PlanInvocation { plan: 0, args: frame_args(rec.1), ..arbitrary() },
        ),
        logs: IMap::<DeviceId, SubmitLog>::empty().insert(dev, seq![s]),
        captured: IMap::<(DeviceId, nat), RecordedGraph>::empty().insert((dev, s->Replay_graph), g),
        ..arbitrary()
    };
    (d, r)
}

/// **A record with a fill, an upload, a slice of two launches and a readback was built from its
/// plan, and its replay matches**, though the fill's event has a launch that no item lists:
/// `run_is_built` does not ask it. Without that guard no such record would meet it.
proof fn control_mixed_record(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    run: (Seq<RunEvent>, ISet<(int, int)>),
    dev: DeviceId,
    s: Submission,
    caps: IMap<nat, RecordedGraph>,
    held: Seq<HeldSets>,
    other: Launch,
)
    requires
        rec.2.len() == 5,
        rec.2[0].work is Host && rec.2[1].work is Upload && rec.2[2].work is Launch
            && rec.2[3].work is Launch && rec.2[4].work is Read,
        forall|i: int| 0 <= i < 5 ==> (#[trigger] rec.2[i]).unit == i && rec.2[i].local == 0,
        events_in_order(rec.0, rec.2),
        run.0.len() == 2,
        run_of_record(rec, 2, run.0, dev),
        replay_of(rec, (2int, run.0, run.1), s, caps, held),
    ensures
        ({
            let (d, r) = made_of(rec, dev, s, caps[s->Replay_graph], other);
            &&& run_is_built(d, r, rec, 0, rec.2.len())
            &&& event_of(d, r, occurrence(rec.0, rec.2[0])).launches.len() == 1 && event_launches(
                rec,
                0,
            ).len() == 0
            &&& replays_match(d, r)
        }),
{
    let g = caps[s->Replay_graph];
    let (d, r) = made_of(rec, dev, s, g, other);
    assert forall|i: int| 0 <= i < 5 implies event_of(
        d,
        r,
        #[trigger] occurrence(rec.0, rec.2[i]),
    ).launches == if rec.2[i].work is Launch {
        event_launches(rec, i)
    } else {
        seq![other]
    } by {
        assert(contract_of(d, 0, i) == d.contracts[ContractId(i as nat)]);
    }
    assert(run_is_built(d, r, rec, 0, rec.2.len())) by {
        reveal(run_is_built);
    }
    lemma_event_launches(rec, 0);
    lemma_slice_built(d, r, rec, 2, 2);
    lemma_replay_matches((d, r), rec, (2int, run.0, run.1), dev, s, caps, held);
    assert(r.logs[dev] == seq![s]);
    assert forall|x: DeviceId, n: int|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() implies replay_ok(
        d,
        r,
        x,
        #[trigger] r.logs[x][n],
    ) by {
        assert(x == dev && n == 0);
    }
    reveal(replays_match);
}

/// **A host read whose entry is of another occurrence is refused** by the list
/// (`host_reads_logged`).
proof fn control_other_entry<B: Backend>(s: Sides<B>, reads: Seq<LoggedHostRead>, q: int)
    requires
        0 <= q < reads.len(),
        s.hosts()[reads[q].j as int].log()[reads[q].n as int]->Op_at != reads[q].at,
    ensures
        !host_reads_logged(s, reads),
{
    reveal(host_reads_logged);
}

/// **A host read that waits on another readback than its plan's is refused** (`reads_wait_named`):
/// `e1` is the plan's readback for it.
proof fn control_other_readback(
    dx: DeploymentData,
    r: Run,
    reads: Seq<LoggedHostRead>,
    xs: spec_fn(int) -> Seq<PlanRead>,
    q: int,
    e1: EventRef,
    h: u64,
)
    requires
        0 <= q < reads.len(),
        is_event(dx.den(), r, e1) && e1.step == reads[q].at.step,
        read_case(
            dx,
            r.invocations[e1.step as int].plan as int,
            xs(r.invocations[e1.step as int].plan as int),
            (e1.unit as int, e1.local as int),
            (reads[q].at.unit as int, reads[q].at.local as int),
            h,
        ),
        reads[q].rb.0 != e1,
    ensures
        !reads_wait_named(dx, r, reads, xs),
{
    reveal(reads_wait_named);
}

/// **A slice with a wrong call does not match**: if the graph has, for launch `j` of the entry, the
/// call of another kernel than the plan's launch names, `replays_match` is false.
proof fn control_wrong_call(d: Deployment, r: Run, x: DeviceId, n: int, j: int)
    requires
        r.logs.contains_key(x),
        0 <= n < r.logs[x].len(),
        r.logs[x][n] is Replay,
        0 <= j < r.logs[x][n]->Replay_launches.len(),
        ({
            let ent = r.logs[x][n];
            let (e, l) = ent->Replay_launches[j];
            r.captured[(x, ent->Replay_graph)].nodes[ent->Replay_node_of[j] as int].code
                != event_of(d, r, e).launches[l as int].digest
        }),
    ensures
        !replays_match(d, r),
{
    reveal(replays_match);
    reveal(replay_ok);
    reveal(sent_matches);
    if replays_match(d, r) {
        let ent = r.logs[x][n];
        assert(ent->Replay_launches[j].0 == ent->Replay_launches[j].0);
    }
}

} // verus!
