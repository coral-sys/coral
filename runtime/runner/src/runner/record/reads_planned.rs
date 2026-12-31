//! **Every listed host read is its record's planned read** (`reads_planned`, one conjunct of
//! `listed`): its unit reads an outbox of the record's plan on the read's own host, its event is
//! that unit's one event, and its code is the digest of that event's one launch. The log says only
//! that an entry is an `Op` of an occurrence with a code (`read_entry`), and `reads_named` ties a
//! read to its record by number; this ties it to the plan.
//!
//! It names the record's plan and the read's host, no log and no argument, so it stays when the
//! logs grow and the lists gain items (`lemma_reads_planned_grows`). A new read brings its own
//! (`read_planned`): the session takes the unit and the code from the plan's opened host units. A
//! reader takes `lemma_read_planned_terms` (the plan's words) or `lemma_read_planned_run` (a run's:
//! the read has one part, and its call is what the plan's launch says).
//!
//! It builds the submitter's rules (rows 1, 13 and 31 read it), so it names none of the six facts
//! that rest on them (`device_respects_waits`, `completion_reports_truthful`,
//! `device_ran_logged_calls`, `device_trace_wf_ok`, `device_safe`, `device_ok`).
use super::*;
#[cfg(verus_keep_ghost)]
use super::kept::LoggedHostRead;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_reads::host_read_unit;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::packs;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::read_sent;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, launched_on, plan_unit, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::Launch;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View as ExitView;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::SubmittedInvocation;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    comm_at, event_of, launches_on, parts, received, slot_words_valid, Run, SlotWord,
};

verus! {

/// Unit `u` of plan `p` is the read, on host `h`, of one block that a copy brought there
/// (`host_read_unit`, of some view). It says nothing of what the bytes mean: the block may hold an
/// exit fact, or words of a plan that only proposes.
// verus-lint: allow(no-new-open-spec): opaque: one existential over the plan verifier's statement (`host_read_unit`); a giver shows it
#[verifier::opaque]
pub open spec fn unit_reads_copied_block(d: Deployment, p: nat, u: int, h: DeviceId) -> bool {
    let read = exists|v: ExitView| #[trigger] host_read_unit(d, p, u, h, v);
    read
}

/// **Host read `x` is the read its record's plan has**: the one event of a unit that reads an
/// outbox on `x`'s host, with the digest of that event's launch as its code; the plan and the
/// unit's contract are the deployment's. `subs` are the session's submitted records.
// verus-lint: allow(no-new-open-spec): opaque: the read step's caller shows it, a reader takes the terms lemmas
#[verifier::opaque]
pub open spec fn read_planned<B: Backend>(
    d: Deployment,
    s: Sides<B>,
    subs: Seq<SubmittedInvocation>,
    x: LoggedHostRead,
) -> bool {
    let p = subs[x.at.step as int].plan;
    &&& x.at.step < subs.len() && x.j < s.hosts().len()
    &&& p < d.plans.len() && d.contracts.contains_key(plan_unit(d, p, x.at.unit as int).contract)
    &&& x.at.local == 0 && unit_reads_copied_block(
        d,
        p,
        x.at.unit as int,
        s.hosts()[x.j as int].host(),
    )
    &&& x.code == contract_of(d, p, x.at.unit as int).events[0].launches[0].digest
}

/// **Every host read of the list is its record's planned read.**
// verus-lint: allow(no-new-open-spec): opaque: one quantifier; a proof reveals it
#[verifier::opaque]
pub open spec fn reads_planned<B: Backend>(
    d: Deployment,
    s: Sides<B>,
    subs: Seq<SubmittedInvocation>,
    reads: Seq<LoggedHostRead>,
) -> bool {
    forall|q: int| 0 <= q < reads.len() ==> #[trigger] read_planned(d, s, subs, reads[q])
}

/// One host read of the list is planned.
pub proof fn lemma_reads_planned_at<B: Backend>(
    d: Deployment,
    s: Sides<B>,
    subs: Seq<SubmittedInvocation>,
    reads: Seq<LoggedHostRead>,
    q: int,
)
    requires
        reads_planned(d, s, subs, reads),
        0 <= q < reads.len(),
    ensures
        read_planned(d, s, subs, reads[q]),
{
    reveal(reads_planned);
}

/// No read: planned.
pub proof fn lemma_reads_planned_empty<B: Backend>(
    d: Deployment,
    s: Sides<B>,
    subs: Seq<SubmittedInvocation>,
)
    ensures
        reads_planned(d, s, subs, Seq::empty()),
{
    reveal(reads_planned);
}

/// **It stays** when the hosts keep their ids and the list of records only gains items.
pub proof fn lemma_reads_planned_grows<B: Backend>(
    d: Deployment,
    s: (Sides<B>, Sides<B>),
    subs0: Seq<SubmittedInvocation>,
    subs1: Seq<SubmittedInvocation>,
    reads: Seq<LoggedHostRead>,
)
    requires
        reads_planned(d, s.0, subs0, reads),
        subs0.is_prefix_of(subs1),
        s.1.hosts().len() == s.0.hosts().len(),
        forall|j: int|
            0 <= j < s.0.hosts().len() ==> (#[trigger] s.1.hosts()[j]).host()
                == s.0.hosts()[j].host(),
    ensures
        reads_planned(d, s.1, subs1, reads),
{
    reveal(reads_planned);
    assert forall|q: int| 0 <= q < reads.len() implies #[trigger] read_planned(
        d,
        s.1,
        subs1,
        reads[q],
    ) by {
        let x = reads[q];
        assert(read_planned(d, s.0, subs0, x));
        reveal(read_planned);
        assert(subs1[x.at.step as int] == subs0[x.at.step as int]);
        assert(s.1.hosts()[x.j as int].host() == s.0.hosts()[x.j as int].host());
    }
}

/// It stays when only the logs moved.
pub proof fn lemma_reads_planned_same<B: Backend>(
    d: Deployment,
    s: (Sides<B>, Sides<B>),
    subs: Seq<SubmittedInvocation>,
    reads: Seq<LoggedHostRead>,
)
    requires
        reads_planned(d, s.0, subs, reads),
        s.1.hosts().len() == s.0.hosts().len(),
        forall|j: int|
            0 <= j < s.0.hosts().len() ==> (#[trigger] s.1.hosts()[j]).host()
                == s.0.hosts()[j].host(),
    ensures
        reads_planned(d, s.1, subs, reads),
{
    assert(subs.is_prefix_of(subs)) by {
        assert(subs.subrange(0, subs.len() as int) =~= subs);
    }
    lemma_reads_planned_grows(d, s, subs, subs, reads);
}

/// **One more planned read** keeps it.
pub proof fn lemma_reads_planned_push<B: Backend>(
    d: Deployment,
    s: Sides<B>,
    subs: Seq<SubmittedInvocation>,
    reads: Seq<LoggedHostRead>,
    x: LoggedHostRead,
)
    requires
        reads_planned(d, s, subs, reads),
        read_planned(d, s, subs, x),
    ensures
        reads_planned(d, s, subs, reads.push(x)),
{
    reveal(reads_planned);
    assert forall|q: int| 0 <= q < reads.push(x).len() implies #[trigger] read_planned(
        d,
        s,
        subs,
        reads.push(x)[q],
    ) by {
        if q < reads.len() {
            assert(reads.push(x)[q] == reads[q]);
        }
    }
}

// ---------------------------------------------------------------- What a reader takes
/// **What a planned read is, in the plan's words**: its unit has one event, whose one launch is on
/// the read's own host and has the read's code; the event writes nothing and states nothing at its
/// end (`host_read_unit`, the open check's).
pub proof fn lemma_read_planned_terms<B: Backend>(
    d: Deployment,
    s: Sides<B>,
    subs: Seq<SubmittedInvocation>,
    x: LoggedHostRead,
)
    requires
        read_planned(d, s, subs, x),
    ensures
        x.at.step < subs.len(),
        x.j < s.hosts().len(),
        x.at.local == 0,
        subs[x.at.step as int].plan < d.plans.len(),
        d.contracts.contains_key(
            plan_unit(d, subs[x.at.step as int].plan, x.at.unit as int).contract,
        ),
        x.at.unit < d.plans[subs[x.at.step as int].plan as int].units.len(),
        unit_reads_copied_block(
            d,
            subs[x.at.step as int].plan,
            x.at.unit as int,
            s.hosts()[x.j as int].host(),
        ),
        ({
            let (c, h) = (
                contract_of(d, subs[x.at.step as int].plan, x.at.unit as int),
                s.hosts()[x.j as int].host(),
            );
            &&& c.events.len() == 1 && c.events[0].launches.len() == 1 && c.events[0].writes.len()
                == 0 && c.events[0].int_post.len() == 0
            &&& c.events[0].launches[0].device == h && c.events[0].launches[0].digest == x.code
            &&& forall|y: DeviceId| #[trigger] launched_on(c.events[0], y) <==> y == h
        }),
{
    reveal(read_planned);
    reveal(unit_reads_copied_block);
    let (p, u, h) = (subs[x.at.step as int].plan, x.at.unit as int, s.hosts()[x.j as int].host());
    reveal(host_read_unit);
    let e = contract_of(d, p, u).events[0];
    assert forall|y: DeviceId| #[trigger] launched_on(e, y) <==> y == h by {
        assert(e.launches[0].device == h);
    }
}

/// The one launch of a list of one, on its device.
proof fn lemma_one_launch(ls: Seq<Launch>, h: DeviceId)
    requires
        ls.len() == 1,
        ls[0].device == h,
    ensures
        launches_on(ls, h) == seq![0int],
{
    let s = Seq::new(ls.len(), |i: int| i);
    let on = |i: int| ls[i].device == h;
    reveal_with_fuel(Seq::filter, 2);
    assert(s.drop_last() =~= Seq::<int>::empty());
    assert(s.last() == 0 && on(0));
    assert(s.filter(on) =~= seq![0int]);
}

/// **What a planned read is in a run** whose record has the listed plan: an occurrence with one
/// part, the read's host, and the call the log's entry holds (`read_sent`) is what the plan's
/// launch says there, at every memory and whatever the record's arguments.
pub proof fn lemma_read_planned_run<B: Backend>(
    d: Deployment,
    s: Sides<B>,
    subs: Seq<SubmittedInvocation>,
    x: LoggedHostRead,
    r: Run,
)
    requires
        read_planned(d, s, subs, x),
        r.invocations[x.at.step as int].plan == subs[x.at.step as int].plan,
    ensures
        forall|y: DeviceId| #[trigger]
            parts(d, r, x.at).contains(y) <==> y == s.hosts()[x.j as int].host(),
        forall|args: Args, m: Mem| #[trigger]
            packs(
                event_of(d, r, x.at).launches,
                s.hosts()[x.j as int].host(),
                args,
                m,
                read_sent(x.code),
            ),
{
    lemma_read_planned_terms(d, s, subs, x);
    let (p, u, h) = (subs[x.at.step as int].plan, x.at.unit as int, s.hosts()[x.j as int].host());
    let ls = event_of(d, r, x.at).launches;
    assert forall|y: DeviceId| #[trigger] parts(d, r, x.at).contains(y) <==> y == h by {
        assert(parts(d, r, x.at).contains(y) == launched_on(event_of(d, r, x.at), y));
    }
    assert(ls[0].slots.len() == 0 && ls[0].grid.len() == 0 && ls[0].block.len() == 0
        && ls[0].comm is None) by {
        reveal(unit_reads_copied_block);
        reveal(host_read_unit);
    }
    lemma_one_launch(ls, h);
    assert forall|args: Args, m: Mem| #[trigger] packs(ls, h, args, m, read_sent(x.code)) by {
        reveal(packs);
        reveal(received);
        reveal(slot_words_valid);
        let c = read_sent(x.code)[0];
        assert(received(ls[0], args, m) =~= Seq::<SlotWord>::empty());
        assert(launches_on(ls, h)[0] == 0 && c.code == ls[0].digest && c.comm == comm_at(ls, 0));
    }
}

// ---------------------------------------------------------------- What it refuses
/// **Refused: a read under the name of a unit that writes**, as the record's fill units do.
pub proof fn lemma_writer_refused<B: Backend>(
    d: Deployment,
    s: Sides<B>,
    subs: Seq<SubmittedInvocation>,
    x: LoggedHostRead,
)
    requires
        contract_of(d, subs[x.at.step as int].plan, x.at.unit as int).events[0].writes.len() > 0,
    ensures
        !read_planned(d, s, subs, x),
{
    reveal(read_planned);
    reveal(unit_reads_copied_block);
    reveal(host_read_unit);
}

/// **Refused: a read with another code** than the plan's launch.
pub proof fn lemma_other_code_refused<B: Backend>(
    d: Deployment,
    s: Sides<B>,
    subs: Seq<SubmittedInvocation>,
    x: LoggedHostRead,
)
    requires
        x.code != contract_of(
            d,
            subs[x.at.step as int].plan,
            x.at.unit as int,
        ).events[0].launches[0].digest,
    ensures
        !read_planned(d, s, subs, x),
{
    reveal(read_planned);
}

} // verus!
