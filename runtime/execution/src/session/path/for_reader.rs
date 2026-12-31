//! **What the path's state says, for a proof in another crate**, which cannot reveal a group: about
//! its devices and its records, what the entry of a host unit says that the unit did, and what
//! makes a run one of the path's. The one-GPU example uses these lemmas.
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_runner::runner::record::{log_of, occurrence, owner_in, Doing},
    coral_runtime_runner::runner::record::sent_replayed::{
        lemma_replay_sent, replays_sent, slices_within,
    },
    coral_runtime_runner::runner::record::kept::{LoggedHostRead, InvocationSubmission},
    coral_runtime_runner::runner::record::last_use::slot_uses_knew_earlier,
    coral_runtime_runner::runner::record::listed::listed,
    coral_runtime_runner::runner::sides::Sides,
    coral_plan_ir::data::DeploymentData,
    coral_runtime_plugin::plugin::backend::{
        base_of, frame_args, Backend, HostKernel, InvocationFrame,
    },
    coral_spec::execution::plan_verifier::{contract_of, is_host, Deployment},
    coral_spec::execution::memory::{Addr, Args, BufferId, DeviceId},
    coral_spec::execution::run::written::{plans_run, BodyValues},
    coral_spec::execution::run::Run,
    crate::session::control::planned::{
        lemma_planned_at, lemma_runs_subs, runs_subs, works_planned,
    },
    crate::session::opened_ok::{lemma_copy_off_hosts, opened_ok},
    crate::session::producer::{captures_are, given_of, steps_written},
    crate::session::session_run::records_are,
    super::groups::{
        first_waiting, hosts_ran, landed_right, lemma_state, lists_right, is_run_of_path,
        path_state, places_kept, read_back, read_of, sent_whole, slots_right, run_with_records,
        unit_ran, was_read,
    },
    super::graphs::{record_replayed, records_replayed},
    super::look::{lemma_shown, matches_plan_replay, GhostPlanReplay},
    super::prepare::lemma_place_listed,
    super::view::PathView,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;
use vstd::prelude::*;

verus! {

/// **The path's sides are well formed, its logs hold its records and reads, and each record is its
/// plan's.**
pub proof fn lemma_state_for_reader<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        p.sides.inv() && listed(p.host, p.sides, p.lists, d),
        works_planned(d, p.sides, p.host, p.opened.0, (p.lists.0, p.lists.2)),
        hosts_ran(p.sides, p.lists.0, p.lists.1),
{
    lemma_state(p, d);
}

/// **A plan that launches something on a host is not a plan that only copies.** `at` is such a
/// launch.
pub proof fn lemma_host_code_no_copy<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
    at: (int, int, int),
)
    requires
        path_state(p, d),
        0 <= q < d.plans.len() && 0 <= at.0 < d.plans[q].units.len() && 0 <= at.1 < contract_of(
            d,
            q as nat,
            at.0,
        ).events.len(),
        0 <= at.2 < contract_of(d, q as nat, at.0).events[at.1].launches.len(),
        is_host(d.devices, contract_of(d, q as nat, at.0).events[at.1].launches[at.2].device),
    ensures
        !(p.opened.0.spec_plans()[q].spec_plan_invocation_kind() is Copies),
{
    let (o, c) = (p.opened.0, p.opened.1);
    assert(c.deployment == d && opened_ok::<B, K>(o, c, p.host.0)) by {
        reveal(path_state);
        reveal(lists_right);
    }
    assert(o.spec_plans().len() == d.plans.len()) by {
        reveal(opened_ok);
        reveal(DeploymentData::den);
    }
    if o.spec_plans()[q].spec_plan_invocation_kind() is Copies {
        lemma_copy_off_hosts::<B, K>(o, c, p.host.0, q, at);
    }
}

/// **What the host unit that is item `i` of record `q` did**, as its host keeps it: it read
/// its source and left its bytes in its slot.
pub proof fn lemma_unit_ran_for_reader<'a, B: Backend>(
    sides: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    q: int,
    i: int,
)
    requires
        hosts_ran(sides, recs, reads),
        0 <= q < recs.len() && 0 <= i < recs[q].placed.len(),
        recs[q].ws[i].work is Host,
    ensures
        ({
            let (x, w) = (recs[q], recs[q].ws[i].work);
            let (j, n) = (x.placed[i].0->Host_0 as int, x.placed[i].1 as int);
            &&& x.placed[i].0 is Host && j < sides.hosts().len() && n < sides.hosts()[j].ran().len()
            &&& sides.hosts()[j].ran()[n] == (HostWorkEntry::Unit {
                src: w->Host_from.range()@,
                from: w->Host_from@,
                dst: w->Host_dst@,
                after: x.left.get(i),
            })
        }),
{
    reveal(hosts_ran);
    assert(unit_ran(sides, recs[q], i));
    reveal(unit_ran);
}

/// **What host read `x` returned**, as its host keeps it.
// verus-lint: allow(bytes): the outbox's host bytes, as `HostWorkEntry` holds them
pub proof fn lemma_read_back_for_reader<B: Backend>(
    sides: Sides<B>,
    x: LoggedHostRead,
    bytes: Seq<u8>,
)
    requires
        read_back(sides, x, bytes),
    ensures
        x.j < sides.hosts().len() && x.n < sides.hosts()[x.j as int].ran().len(),
        sides.hosts()[x.j as int].ran()[x.n as int] == (HostWorkEntry::Read { src: x.src@, bytes }),
{
}

/// The converse: a host read returned the bytes that its host keeps of its source.
pub proof fn lemma_read_back_from<B: Backend>(sides: Sides<B>, x: LoggedHostRead, bytes: Seq<u8>)
    requires
        x.j < sides.hosts().len() && x.n < sides.hosts()[x.j as int].ran().len(),
        sides.hosts()[x.j as int].ran()[x.n as int] == (HostWorkEntry::Read { src: x.src@, bytes }),
    ensures
        read_back(sides, x, bytes),
{
}

/// **For a path whose outboxes were all read**: each host read returned some bytes, each use of a
/// slot knew the uses before it and the reads of a host are listed in the order of its log
/// (`slot_uses_knew_earlier`), and every outbox of a record that was seen finished has its read.
pub proof fn lemma_reads_for_reader<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
        p.sides.live() && p.landed.len() == 0,
    ensures
        slot_uses_knew_earlier(p.sides, (p.lists.0, p.lists.1)),
        p.next == p.lists.0.len(),
        forall|q: int|
            #![trigger p.lists.1[q]]
            0 <= q < p.lists.1.len() ==> read_back(
                p.sides,
                p.lists.1[q],
                p.sides.hosts()[p.lists.1[q].j as int].ran()[p.lists.1[q].n as int]->Read_bytes,
            ),
        forall|k: int, i: int|
            #![trigger p.lists.0[k].ws[i]]
            0 <= k < p.finished_records && 0 <= i < p.lists.0[k].ws.len()
                && p.lists.0[k].ws[i].work is Read ==> exists|q: int|
                0 <= q < p.lists.1.len() && (#[trigger] p.lists.1[q]).rb.0 == occurrence(
                    k as nat,
                    p.lists.0[k].ws[i],
                ),
{
    lemma_state(p, d);
    assert forall|q: int| #![trigger p.lists.1[q]] 0 <= q < p.lists.1.len() implies read_back(
        p.sides,
        p.lists.1[q],
        p.sides.hosts()[p.lists.1[q].j as int].ran()[p.lists.1[q].n as int]->Read_bytes,
    ) by {
        assert(was_read(p.sides, p.lists.1[q])) by {
            reveal(hosts_ran);
        }
        reveal(was_read);
        let bytes = choose|bytes: Seq<u8>| #[trigger] read_back(p.sides, p.lists.1[q], bytes);
        assert(read_back(p.sides, p.lists.1[q], bytes));
    }
    assert(landed_right(p.sides, p.lists, p.landed, first_waiting(p.in_flight, p.next))) by {
        reveal(path_state);
        reveal(slots_right);
    }
    assert forall|k: int, i: int|
        #![trigger p.lists.0[k].ws[i]]
        0 <= k < p.finished_records && 0 <= i < p.lists.0[k].ws.len()
            && p.lists.0[k].ws[i].work is Read implies exists|q: int|
        0 <= q < p.lists.1.len() && (#[trigger] p.lists.1[q]).rb.0 == occurrence(
            k as nat,
            p.lists.0[k].ws[i],
        ) by {
        reveal(landed_right);
        let q = choose|q: int| #[trigger] read_of(p.lists, k, i, q);
        assert(p.lists.1[q].rb.0 == occurrence(k as nat, p.lists.0[k].ws[i]));
    }
}

/// `args` has each buffer of `places` at the address given there.
#[verifier::opaque]
pub open spec fn places_at(places: Seq<(u64, u64, u64)>, args: Args) -> bool {
    forall|j: int|
        0 <= j < places.len() ==> args.base.contains_key(BufferId((#[trigger] places[j]).0 as nat))
            && args.base[BufferId(places[j].0 as nat)] == (Addr {
            device: DeviceId(places[j].1 as nat),
            offset: places[j].2 as int,
        })
}

/// **Slice `n` of record `q` was submitted as one replay.** `v` is what a look showed of the
/// record's plan, and the record's arguments have every buffer where the capture had it. The slice
/// has an event, all its events have one place in the log, and the entry there is a replay. This
/// says nothing if `v` has no slices, if a buffer of the record is elsewhere, or if the record
/// failed part way and so is at or above `next`.
pub proof fn lemma_slice_for_reader<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
    v: GhostPlanReplay,
    n: int,
)
    requires
        path_state(p, d),
        0 <= q < p.next && q < p.lists.0.len(),
        matches_plan_replay(p.replays[p.lists.2[q].plan as int], v),
        places_at(v.places@, p.lists.2[q].args),
        0 <= n < v.slices@.len(),
    ensures
        ({
            let (x, (lo, hi)) = (p.lists.0[q], v.slices@[n]);
            let at = x.placed[lo as int];
            &&& lo < hi <= x.ws.len() && x.placed.len() == x.ws.len()
            &&& forall|i: int| lo <= i < hi ==> #[trigger] x.placed[i] == at
            &&& owner_in(p.sides, at.0) && at.1 < log_of(p.sides, at.0).len() && log_of(
                p.sides,
                at.0,
            )[at.1 as int] is Replay
        }),
{
    let (x, plan) = (p.lists.0[q], p.lists.2[q].plan as int);
    let runs = p.replays[plan];
    lemma_state(p, d);
    lemma_shown(runs, v);
    assert(0 <= plan < p.opened.1.raw.plans@.len() && p.lists.2[q].args == frame_args(x.frame)) by {
        lemma_record_args(p, d, q);
    }
    assert(places_kept(runs.places@, x.frame.bases@)) by {
        lemma_places_at(v.places@, x.frame);
    }
    assert(replays_sent(p.sides, x.placed, runs.slices@) && slices_within(
        runs.slices@,
        x.placed.len() as int,
    ) && sent_whole(p.lists.0, q)) by {
        reveal(path_state);
        reveal(lists_right);
        reveal(records_replayed);
        reveal(record_replayed);
    }
    let (lo, hi) = v.slices@[n];
    assert(lo < hi <= x.placed.len()) by {
        reveal(slices_within);
        assert(runs.slices@[n].lo < runs.slices@[n].hi);
    }
    lemma_replay_sent(p.sides, x.placed, runs.slices@, n, lo as int);
    assert forall|i: int| lo <= i < hi implies #[trigger] x.placed[i] == x.placed[lo as int] by {
        lemma_replay_sent(p.sides, x.placed, runs.slices@, n, i);
    }
}

/// A listed record's arguments are those of its frame, and its plan is one of the deployment's.
proof fn lemma_record_args<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, q: int)
    requires
        path_state(p, d),
        0 <= q < p.lists.0.len(),
    ensures
        p.lists.2[q].args == frame_args(p.lists.0[q].frame),
        p.lists.2[q].plan < p.opened.1.raw.plans@.len(),
{
    let r = run_with_records(d, p.lists.2);
    lemma_state(p, d);
    assert(plans_run(d, p.lists.2) && p.opened.1.deployment == d && opened_ok::<B, K>(
        p.opened.0,
        p.opened.1,
        p.host.0,
    ) && p.lists.2.len() == p.lists.0.len()) by {
        reveal(path_state);
        reveal(lists_right);
        reveal(records_replayed);
    }
    lemma_runs_subs(d, r, p.lists.2, arbitrary::<BodyValues>());
    lemma_planned_at(d, r, p.sides, p.host, p.opened.0, p.lists, q);
    assert(r.invocations[q].args == p.lists.2[q].args) by {
        reveal(runs_subs);
        assert(p.lists.2[q] == p.lists.2[q]);
    }
    assert(p.lists.2[q].plan < d.plans.len()) by {
        reveal(plans_run);
    }
    reveal(opened_ok);
    reveal(DeploymentData::den);
}

/// If the arguments of a frame have every buffer of `places` at its address there, the frame kept
/// the places.
proof fn lemma_places_at(places: Seq<(u64, u64, u64)>, f: InvocationFrame)
    requires
        places_at(places, frame_args(f)),
    ensures
        places_kept(places, f.bases@),
{
    reveal(places_kept);
    reveal(places_at);
    assert forall|b: nat| (#[trigger] base_of(places, b)) is Some implies base_of(f.bases@, b)
        == base_of(places, b) by {
        let j = lemma_place_listed(places, b);
        assert(frame_args(f).base.contains_key(BufferId(places[j].0 as nat)));
        assert(frame_args(f).base[BufferId(b)] == base_of(f.bases@, b)->0);
    }
}

/// **`r` is a run of the path** if it has the path's session number, logs, memory, captured graphs
/// and records, each record written whole.
pub proof fn lemma_path_run_for_reader<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
)
    requires
        r.sid == p.sides.sid() && p.sides.logs_are(r.logs),
        r.given == given_of(&p.sides) && captures_are(&p.sides, r),
        records_are(p.lists.2, r) && steps_written(d, r),
    ensures
        is_run_of_path(p, d, r),
{
    reveal(is_run_of_path);
}

} // verus!
