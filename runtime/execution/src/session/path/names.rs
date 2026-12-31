//! **`groups::names_right` holds after every call**: the names do not overlap and are above all
//! memory, every host unit read a part of one, what each unit left is as long as its slot, and a
//! unit of the load record read every weight.
//!
//! `lemma_names_sent` proves it for a record, whether it was submitted whole, in part, or refused
//! before the runner. `lemma_names_later` proves it for the calls that submit none: `wait_oldest`
//! and `read_outbox`.
//!
//! The names: naming only adds to them, and changes neither where they start nor the arena
//! (`names_give`).
//!
//! What the host units read: each new entry of a host is a unit of this record
//! (`lemma_units_ran`), and it reads bytes that were given for one buffer (`works_give`), which
//! have a name (`frame_gives`). The same holds, before the record is submitted, for each item, and
//! so for the units that never ran.
//!
//! The weights: a load that was placed whole gave each of them to a unit (`weights_taken`). A load
//! that stopped before such a unit has no whole first record (`lemma_stopped_load_keeps`). Later
//! records only add to the logs.
#[cfg(verus_keep_ghost)]
use {
    crate::session::block_stays::part_given,
    crate::session::control::built::{built, built_item},
    crate::session::control::inbox_given::{host_item_given, hosts_given, part_item, part_taken},
    crate::session::control::planned::{record_planned, runs_as},
    crate::session::control::record_works,
    crate::session::control::record_works::{first_given, given_at},
    crate::session::homes::opened::{SessionAllocations, given_named, names_grew},
    crate::session::path::groups::*,
    crate::session::path::lists::lemma_plans_sent,
    crate::session::path::send::{
        GhostInvocationRequest, SubmittedInvocationStep, ask_right, frame_gives, names_give,
        names_moved, send_preserves_names, placed_said, refused, runner_said, sent_one, sub_of,
        all_weights_given, weights_taken, submitted_record_applied, whole_taken, works_give,
    },
    crate::session::path::view::{PathLists, PathView},
    crate::session::pinned_ingress::{
        LoadedWeights, fact_given, facts_given, first_kept, lemma_fact_given, lemma_fact_kept,
        lemma_facts_given, lemma_facts_none, lemma_facts_same, lemma_stopped_load_keeps,
    },
    coral_runtime_table_checks::staged_facts::record_check::InboxPart,
    coral_runtime_runner::runner::held::logs_extended,
    coral_runtime_runner::runner::plan_events::sources::HostSource,
    coral_runtime_runner::runner::record::between::{
        grew, lemma_grew_facts, lemma_no_record_no_event, lemma_unit_not_placed, lemma_units_ran,
        placed_unit,
    },
    coral_runtime_runner::runner::record::kept::{LoggedHostRead, InvocationSubmission},
    coral_runtime_runner::runner::record::listed::owners::lemma_listed_number,
    coral_runtime_runner::runner::record::{
        Doing, EventWork, LogOwner, lemma_item_parts, lemma_placed_len, occurrence, owner_id,
    },
    coral_runtime_runner::runner::sides::Sides,
    coral_plan_ir::data::DeploymentData,
    coral_runtime_plugin::plugin::backend::{
        Backend, DevRange, HostKernel, InvocationFrame, frame_args,
    },
    coral_runtime_plugin::plugin::host_sources::{
        HostAddresses, LiveHostSlice, gave, names_ok, part_of,
    },
    coral_spec::execution::plan_verifier::{Deployment, contract_of, is_host, invocation_shape_ok},
    coral_spec::execution::memory::{BufferId, DeviceId, MemRange},
    coral_spec::execution::run::written::{BodyValues, SubmittedInvocation, plans_run},
    coral_spec::execution::run::{Run, logged, parts},
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::lemma_written_shape;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The names go on
/// Names were only added: the old ones come first, and the names start where they started.
#[verifier::opaque]
spec fn names_on(
    h0: (SessionAllocations, HostAddresses),
    h1: (SessionAllocations, HostAddresses),
) -> bool {
    &&& h1.1.wf() && h1.1.sid() == h0.1.sid() && h1.0.follows(h1.1) && h1.1.start() == h0.1.start()
    &&& h0.1.names().is_prefix_of(h1.1.names()) && (h0.1.loaded() ==> h1.1.loaded())
}

/// Naming the bytes of a record gives `names_on`.
proof fn lemma_names_on(
    d: DeploymentData,
    load: bool,
    h0: (SessionAllocations, HostAddresses),
    h1: (SessionAllocations, HostAddresses),
)
    requires
        h0.0.follows(h0.1),
        names_give(d, load, h0, h1),
    ensures
        names_on(h0, h1),
        h1.1.loaded() == (load || h0.1.loaded()),
{
    reveal(names_give);
    reveal(names_grew);
    reveal(names_on);
    h0.0.lemma_follows(h0.1);
    h1.0.lemma_follows(h1.1);
}

/// The names stay above the memory that was given.
proof fn lemma_above_on(
    h0: (SessionAllocations, HostAddresses),
    h1: (SessionAllocations, HostAddresses),
    given: Seq<DevRange>,
)
    requires
        names_above(h0.1, given),
        names_on(h0, h1),
    ensures
        names_above(h1.1, given),
{
    reveal(names_on);
    reveal(names_above);
    h1.1.lemma_names();
}

/// A part of a name is still one when names are added.
proof fn lemma_gave_more(
    l0: Seq<(DevRange, Seq<u8>)>,
    l1: Seq<(DevRange, Seq<u8>)>,
    r: MemRange,
    b: Seq<u8>,
)
    requires
        gave(l0, r, b),
        l0.is_prefix_of(l1),
    ensures
        gave(l1, r, b),
{
    reveal(gave);
    let n = choose|n: int| 0 <= n < l0.len() && part_of(#[trigger] l0[n], r, b);
    assert(l1.subrange(0, l0.len() as int)[n] == l1[n]);
    assert(part_of(l1[n], r, b));
}

/// What the host units of the listed records were given is still named when names are added.
proof fn lemma_items_on(recs: Seq<InvocationSubmission>, n0: HostAddresses, n1: HostAddresses)
    requires
        items_named(recs, n0),
        n0.names().is_prefix_of(n1.names()),
    ensures
        items_named(recs, n1),
{
    reveal(items_named);
    assert forall|q: int, i: int|
        0 <= q < recs.len() && 0 <= i < recs[q].ws.len() implies item_named(
        #[trigger] recs[q].ws[i],
        n1,
    ) by {
        let w = recs[q].ws[i];
        assert(item_named(w, n0));
        if w.work is Host {
            lemma_gave_more(n0.names(), n1.names(), w.work->Host_from.range()@, w.work->Host_from@);
        }
    }
}

/// `items_named` for one record more, each of whose host units was given named bytes.
proof fn lemma_items_push(
    recs: Seq<InvocationSubmission<'static>>,
    x: InvocationSubmission<'static>,
    names: HostAddresses,
)
    requires
        items_named(recs, names),
        forall|i: int| 0 <= i < x.ws.len() ==> item_named(#[trigger] x.ws[i], names),
    ensures
        items_named(recs.push(x), names),
{
    reveal(items_named);
    let l = recs.push(x);
    assert forall|q: int, i: int| 0 <= q < l.len() && 0 <= i < l[q].ws.len() implies item_named(
        #[trigger] l[q].ws[i],
        names,
    ) by {
        if q < recs.len() {
            assert(l[q] == recs[q]);
            assert(item_named(recs[q].ws[i], names));
        } else {
            assert(l[q] == x);
        }
    }
}

// ---------------------------------------------------------------- What the hosts did
/// Every host keeps what it ran, and each unit that it ran since then read a part of a name.
#[verifier::opaque]
spec fn hosts_ran_more<B: Backend>(s0: Sides<B>, s1: Sides<B>, names: HostAddresses) -> bool {
    &&& s0.inv() && s1.inv() && s1.hosts().len() == s0.hosts().len()
    &&& forall|j: int|
        0 <= j < s0.hosts().len() ==> (#[trigger] s1.hosts()[j]).host() == s0.hosts()[j].host()
            && s0.hosts()[j].ran().is_prefix_of(s1.hosts()[j].ran())
    &&& forall|j: int, n: int|
        0 <= j < s0.hosts().len() && s0.hosts()[j].ran().len() <= n < s1.hosts()[j].ran().len()
            ==> unit_reads_name(#[trigger] s1.hosts()[j].ran()[n], names)
}

/// If `w` is a unit's work, its source is a part of a name.
spec fn unit_reads_name(w: HostWorkEntry, names: HostAddresses) -> bool {
    w is Unit ==> gave(names.names(), w->Unit_src, w->Unit_from)
}

/// What the hosts ran before is among what they have run after.
proof fn lemma_ran_more<B: Backend>(s0: Sides<B>, s1: Sides<B>, names: HostAddresses)
    requires
        hosts_ran_more(s0, s1, names),
    ensures
        s0.ran().submap_of(s1.ran()),
{
    reveal(hosts_ran_more);
    s0.lemma_ran_lens();
    s1.lemma_ran_lens();
    assert forall|x: (DeviceId, int)| #[trigger]
        s0.ran().contains_key(x) implies s1.ran().contains_key(x) && s1.ran()[x] == s0.ran()[x] by {
        let j = s0.lemma_ran_only(x);
        let (a, b) = (s0.hosts()[j].ran(), s1.hosts()[j].ran());
        assert(s1.hosts()[j].host() == s0.hosts()[j].host());
        assert(b.subrange(0, a.len() as int)[x.1] == b[x.1]);
        s1.lemma_ran_at(j, x.1);
    }
}

/// Every host unit read named bytes, the new ones too.
proof fn lemma_units_on<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    n0: HostAddresses,
    n1: HostAddresses,
)
    requires
        units_named(s0.ran(), n0),
        n0.names().is_prefix_of(n1.names()),
        hosts_ran_more(s0, s1, n1),
    ensures
        units_named(s1.ran(), n1),
{
    lemma_ran_more(s0, s1, n1);
    reveal(hosts_ran_more);
    s0.lemma_ran_lens();
    reveal(units_named);
    assert forall|x: (DeviceId, int)| #[trigger]
        s1.ran().contains_key(x) && s1.ran()[x] is Unit implies gave(
        n1.names(),
        s1.ran()[x]->Unit_src,
        s1.ran()[x]->Unit_from,
    ) by {
        let j = s1.lemma_ran_only(x);
        if x.1 < s0.hosts()[j].ran().len() {
            assert(s1.hosts()[j].host() == s0.hosts()[j].host());
            s0.lemma_ran_at(j, x.1);
            assert(s0.ran().contains_key(x));
            lemma_gave_more(n0.names(), n1.names(), s1.ran()[x]->Unit_src, s1.ran()[x]->Unit_from);
        } else {
            s1.lemma_owner_ran_len(j);
            assert(unit_reads_name(s1.hosts()[j].ran()[x.1], n1));
        }
    }
}

/// `hosts_ran` still holds after the hosts ran more.
proof fn lemma_hosts_ran_on<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    names: HostAddresses,
    recs: Seq<InvocationSubmission>,
    reads: Seq<LoggedHostRead>,
)
    requires
        hosts_ran(s0, recs, reads),
        hosts_ran_more(s0, s1, names),
        s1.live() ==> s0.live(),
    ensures
        hosts_ran(s1, recs, reads),
{
    reveal(hosts_ran);
    reveal(hosts_ran_more);
    assert forall|q: int, i: int|
        0 <= q < recs.len() && 0 <= i < recs[q].placed.len()
            && recs[q].ws[i].work is Host implies #[trigger] unit_ran(s1, recs[q], i) by {
        assert(unit_ran(s0, recs[q], i));
        reveal(unit_ran);
        let (j, n) = (recs[q].placed[i].0->Host_0 as int, recs[q].placed[i].1 as int);
        let (a, b) = (s0.hosts()[j].ran(), s1.hosts()[j].ran());
        assert(s1.hosts()[j].host() == s0.hosts()[j].host());
        assert(b.subrange(0, a.len() as int)[n] == b[n]);
    }
    assert forall|q: int| 0 <= q < reads.len() implies #[trigger] was_read(s1, reads[q]) by {
        assert(was_read(s0, reads[q]));
        reveal(was_read);
        let bytes = choose|bytes: Seq<u8>| #[trigger]
            read_back(s0, reads[q], bytes) && (s0.live() ==> bytes.len() == reads[q].src.len());
        let (j, n) = (reads[q].j as int, reads[q].n as int);
        let (a, b) = (s0.hosts()[j].ran(), s1.hosts()[j].ran());
        assert(s1.hosts()[j].host() == s0.hosts()[j].host());
        assert(b.subrange(0, a.len() as int)[n] == b[n]);
        assert(read_back(s1, reads[q], bytes));
    }
}

/// `hosts_ran` for one record more, whose placed host units ran.
proof fn lemma_hosts_ran_push<B: Backend>(
    s1: Sides<B>,
    recs: Seq<InvocationSubmission<'static>>,
    reads: Seq<LoggedHostRead>,
    x: InvocationSubmission<'static>,
)
    requires
        hosts_ran(s1, recs, reads),
        x.placed.len() <= x.left.len(),
        forall|i: int|
            0 <= i < x.placed.len() && x.ws[i].work is Host ==> #[trigger] placed_unit(s1, x, i),
    ensures
        hosts_ran(s1, recs.push(x), reads),
{
    reveal(hosts_ran);
    let l = recs.push(x);
    assert forall|q: int, i: int|
        0 <= q < l.len() && 0 <= i < l[q].placed.len()
            && l[q].ws[i].work is Host implies #[trigger] unit_ran(s1, l[q], i) by {
        if q < recs.len() {
            assert(l[q] == recs[q]);
            assert(unit_ran(s1, recs[q], i));
        } else {
            assert(l[q] == x && placed_unit(s1, x, i));
            reveal(placed_unit);
            reveal(unit_ran);
        }
    }
}

// ---------------------------------------------------------------- The runs of the path
/// Record `q` of the path's run is submitted record `q`, with the units and events of its plan.
proof fn lemma_step_at<B: Backend>(
    d: Deployment,
    sides: Sides<B>,
    records: Seq<SubmittedInvocation>,
    q: int,
)
    requires
        plans_run(d, records),
        0 <= q < records.len(),
    ensures
        ({
            let r = run_of(d, sides, records);
            let st = r.invocations[q];
            &&& r.invocations.len() == records.len() && st.plan == records[q].plan && st.args
                == records[q].args
            &&& st.plan < d.plans.len() && st.units.len() == d.plans[st.plan as int].units.len()
            &&& forall|u: int|
                0 <= u < st.units.len() ==> (#[trigger] st.units[u]).events.len() == contract_of(
                    d,
                    st.plan,
                    u,
                ).events.len()
        }),
{
    let r = run_of(d, sides, records);
    lemma_written_shape(d, records, r.trace, arbitrary::<BodyValues>());
    assert(invocation_shape_ok(d, r.invocations[q]));
}

/// The runs of a path before and after a call start with the same record.
proof fn lemma_first_kept<B: Backend>(
    d: Deployment,
    s: (Sides<B>, Sides<B>),
    l: (Seq<SubmittedInvocation>, Seq<SubmittedInvocation>),
)
    requires
        plans_run(d, l.0) && plans_run(d, l.1),
        l.0.len() > 0 && l.1.len() > 0 && l.1[0] == l.0[0],
    ensures
        first_kept(run_of(d, s.0, l.0), run_of(d, s.1, l.1)),
{
    lemma_step_at(d, s.0, l.0, 0);
    lemma_step_at(d, s.1, l.1, 0);
    let (r0, r1) = (run_of(d, s.0, l.0), run_of(d, s.1, l.1));
    assert(first_kept(r0, r1)) by {
        reveal(first_kept);
        assert forall|u: int| 0 <= u < r0.invocations[0].units.len() implies (
        #[trigger] r1.invocations[0].units[u]).events.len()
            == r0.invocations[0].units[u].events.len() by {
            assert(r0.invocations[0].units[u].events.len() == contract_of(
                d,
                r0.invocations[0].plan,
                u,
            ).events.len());
        }
    }
}

/// The weights stay given as the logs grow.
proof fn lemma_weights_on<B: Backend>(
    d: Deployment,
    s: (Sides<B>, Sides<B>),
    l: (Seq<SubmittedInvocation>, Seq<SubmittedInvocation>),
    names: HostAddresses,
    load: LoadedWeights,
)
    requires
        load_weights_read(d, run_of(d, s.0, l.0), s.0.ran(), load),
        plans_run(d, l.0) && plans_run(d, l.1),
        l.0.len() > 0 && l.1.len() > 0 && l.1[0] == l.0[0],
        grew(s.0, s.1) && hosts_ran_more(s.0, s.1, names),
    ensures
        load_weights_read(d, run_of(d, s.1, l.1), s.1.ran(), load),
        facts_given(d, run_of(d, s.1, l.1), s.1.ran(), load),
{
    let r = (run_of(d, s.0, l.0), run_of(d, s.1, l.1));
    lemma_first_kept(d, s, l);
    lemma_step_at(d, s.1, l.1, 0);
    lemma_grew_facts(s.0, s.1);
    lemma_ran_more(s.0, s.1, names);
    reveal(load_weights_read);
    assert forall|x: int| 0 <= x < load.facts.len() implies #[trigger] fact_given(
        d,
        r.1,
        s.1.ran(),
        load.facts[x],
    ) by {
        assert(fact_given(d, r.0, s.0.ran(), load.facts[x]));
        lemma_fact_kept(d, r, (s.0.ran(), s.1.ran()), load.facts[x]);
    }
    lemma_facts_given(d, r.1, s.1.ran(), load);
}

// ---------------------------------------------------------------- A record that reached the
// runner: what its units read
/// Each host unit of the work list reads a part of a name: bytes that were given for one buffer,
/// under the name of that buffer's bytes.
proof fn lemma_source_named(
    d: DeploymentData,
    a: GhostInvocationRequest,
    h: ((SessionAllocations, HostAddresses), (SessionAllocations, HostAddresses)),
    frames: (InvocationFrame, InvocationFrame),
    named: Seq<(u64, LiveHostSlice)>,
    li: (Seq<EventWork>, Seq<HostSource>),
    i: int,
)
    requires
        frame_gives(d, a, h.0, h.1, frames.0, named),
        hosts_given(li.1, named, frames.1, li.0),
        0 <= i < li.0.len() && li.0[i].work is Host,
        h.1.1.wf(),
    ensures
        gave(h.1.1.names(), li.0[i].work->Host_from.range()@, li.0[i].work->Host_from@),
{
    let (ws, of) = li;
    let (names, r, b) = (h.1.1.names(), ws[i].work->Host_from.range(), ws[i].work->Host_from@);
    assert(host_item_given(of, named, frames.1, ws, i)) by {
        reveal(hosts_given);
    }
    reveal(host_item_given);
    let buffer = of[i]->Host_buffer;
    assert(given_at(named, buffer, frames.1, r, b));
    reveal(given_at);
    let n = choose|n: int| #[trigger]
        first_given(named, buffer, n) && record_works::part_of(frames.1, buffer, named[n].1@, r, b)
            && named[n].1.range().addr() == frame_args(frames.1).base[BufferId(buffer as nat)];
    assert(0 <= n < named.len()) by {
        reveal(first_given);
    }
    assert(names.contains((named[n].1.range(), named[n].1@))) by {
        reveal(frame_gives);
        reveal(given_named);
        assert(named[n] == (named[n].0, named[n].1));
    }
    let m = choose|m: int| 0 <= m < names.len() && names[m] == (named[n].1.range(), named[n].1@);
    h.1.1.lemma_names();
    assert(names[m].1.len() == names[m].0.len()) by {
        reveal(names_ok);
    }
    reveal(record_works::part_of);
    assert(part_of(names[m], r@, b));
    reveal(gave);
}

/// What `submitted_record_applied` says about the fields that `names_right` reads: the lists, that
/// names were only added, and what the record's host units ran.
proof fn lemma_out_ran<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_state(p0, d),
        submitted_record_applied(p0, p1, d, w),
    ensures
        grew(p0.sides, p1.sides) && hosts_ran_more(p0.sides, p1.sides, p1.names),
        w.runner_call.record.placed.len() <= w.runner_call.record.left.len()
            && w.runner_call.record.placed.len() <= w.runner_call.record.ws.len(),
        forall|i: int|
            0 <= i < w.runner_call.record.placed.len() && w.runner_call.record.ws[i].work is Host
                ==> #[trigger] placed_unit(p1.sides, w.runner_call.record, i),
        forall|i: int|
            0 <= i < w.runner_call.record.ws.len() ==> item_named(
                #[trigger] w.runner_call.record.ws[i],
                p1.names,
            ),
{
    let (s, x) = (w.runner_call.sides, w.runner_call.record);
    reveal(submitted_record_applied);
    assert(grew(s.0, s.1) && placed_said(w.runner_call)) by {
        reveal(runner_said);
    }
    assert(p1.names.wf()) by {
        reveal(names_give);
    }
    reveal(works_give);
    let of = choose|of: Seq<HostSource>| #[trigger] hosts_given(of, w.framed.1, x.frame, x.ws);
    let h = ((p0.homes, p0.names), (p1.homes, p1.names));
    assert forall|i: int| 0 <= i < x.ws.len() implies item_named(#[trigger] x.ws[i], p1.names) by {
        if x.ws[i].work is Host {
            lemma_source_named(
                p0.opened.1.raw,
                w.request,
                h,
                (w.framed.0, x.frame),
                w.framed.1,
                (x.ws, of),
                i,
            );
        }
    }
    lemma_grew_facts(s.0, s.1);
    reveal(placed_said);
    lemma_units_ran::<B, K>(w.runner_call.host, s, x, w.runner_call.placed_count);
    s.0.lemma_counts();
    assert forall|j: int, n: int|
        0 <= j < s.0.hosts().len() && s.0.hosts()[j].ran().len() <= n
            < s.1.hosts()[j].ran().len() implies unit_reads_name(
        #[trigger] s.1.hosts()[j].ran()[n],
        p1.names,
    ) by {
        let did = s.1.hosts()[j].ran()[n];
        assert(did is Unit);
        let i = choose|i: int|
            0 <= i < w.runner_call.placed_count && x.ws[i].work is Host && #[trigger] x.placed[i]
                == (LogOwner::Host(j as usize), n as nat);
        assert(placed_unit(s.1, x, i));
        reveal(placed_unit);
        assert(item_named(x.ws[i], p1.names));
    }
    reveal(hosts_ran_more);
}

// ---------------------------------------------------------------- The load
/// Item `i` of the list reads the whole of the entry fact `im`: its buffer from the first byte, and
/// all its bytes.
// verus-lint: allow(bytes): a weight file's bytes, as the core memory model's Mem.bytes holds them
#[verifier::opaque]
spec fn item_reads_weight(
    frame: InvocationFrame,
    ws: Seq<EventWork>,
    im: (BufferId, Seq<u8>),
    i: int,
) -> bool {
    exists|p: InboxPart|
        BufferId(p.buffer.0 as nat) == im.0 && p.start == 0 && p.end == im.1.len()
            && #[trigger] part_item(frame, ws, p, im.1, i)
}

/// Each entry fact has an item that reads the whole of it: its bytes were given, and a weight that
/// is given is read whole.
proof fn lemma_fact_read(
    d: DeploymentData,
    a: GhostInvocationRequest,
    h: ((SessionAllocations, HostAddresses), (SessionAllocations, HostAddresses)),
    frames: (InvocationFrame, InvocationFrame),
    named: Seq<(u64, LiveHostSlice)>,
    ws: Seq<EventWork>,
    lx: (LoadedWeights, int),
) -> (i: int)
    requires
        all_weights_given(lx.0, a.given),
        frame_gives(d, a, h.0, h.1, frames.0, named),
        weights_taken(lx.0, named, frames.1, ws),
        0 <= lx.1 < lx.0.facts.len(),
    ensures
        0 <= i < ws.len() && ws[i].work is Host,
        item_reads_weight(frames.1, ws, lx.0.facts[lx.1], i),
{
    let im = lx.0.facts[lx.1];
    let n = choose|n: int|
        0 <= n < a.given.len() && (#[trigger] a.given[n]).0 == im.0.0 && a.given[n].1@ == im.1;
    assert(0 <= n < a.given.len() && a.given[n].0 == im.0.0 && a.given[n].1@ == im.1) by {
        reveal(all_weights_given);
    }
    assert(named.len() == a.given.len() && named[n].0 == a.given[n].0 && named[n].1@
        == a.given[n].1@) by {
        reveal(frame_gives);
        reveal(given_named);
        assert(named[n] == (named[n].0, named[n].1));
    }
    assert(whole_taken(frames.1, ws, named[n])) by {
        reveal(weights_taken);
    }
    reveal(whole_taken);
    let p = choose|p: InboxPart|
        p.buffer.0 == named[n].0 && p.start == 0 && p.end == named[n].1@.len()
            && #[trigger] part_taken(frames.1, ws, p, named[n].1@);
    reveal(part_taken);
    let i = choose|i: int| #[trigger] part_item(frames.1, ws, p, named[n].1@, i);
    reveal(part_item);
    reveal(item_reads_weight);
    i
}

/// Item `i` of a record's list is an event of the record in any run that has it, with a part on the
/// item's device.
proof fn lemma_item_event<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    sub: SubmittedInvocation,
    ws: Seq<EventWork>,
    r: Run,
    i: int,
)
    requires
        record_planned(d, p.sides, p.host, p.opened.0, p.next, sub, ws),
        runs_as(r, p.next, sub),
        0 <= i < ws.len(),
    ensures
        ({
            let e = occurrence(p.next, ws[i]);
            &&& e.step == p.next && e.unit < d.plans[sub.plan as int].units.len() && e.local
                < contract_of(d, sub.plan, e.unit as int).events.len()
            &&& parts(d, r, e).contains(owner_id(p.sides, ws[i].owner))
        }),
{
    assert(built::<B, K>(d, r, p.sides, p.host, p.next, ws)) by {
        reveal(record_planned);
    }
    assert(built_item::<B, K>(d, r, p.sides, p.host, p.next, ws, i)) by {
        reveal(built);
    }
    reveal(built_item);
    lemma_item_parts(p.sides, p.next, ws[i]);
}

/// A placed unit of the load gave its fact.
proof fn lemma_unit_gives<B: Backend>(
    d: Deployment,
    s1: Sides<B>,
    r: Run,
    x: InvocationSubmission,
    im: (BufferId, Seq<u8>),
    i: int,
)
    requires
        s1.inv() && s1.logs() == r.logs,
        forall|j: int|
            0 <= j < s1.hosts().len() ==> is_host(d.devices, (#[trigger] s1.hosts()[j]).host()),
        r.invocations.len() > 0 && r.invocations[0].args == frame_args(x.frame),
        x.ws[i].unit < r.invocations[0].units.len() && x.ws[i].local
            < r.invocations[0].units[x.ws[i].unit as int].events.len(),
        x.k == 0 && x.ws[i].work is Host && placed_unit(s1, x, i),
        item_reads_weight(x.frame, x.ws, im, i),
    ensures
        fact_given(d, r, s1.ran(), im),
{
    reveal(item_reads_weight);
    let p = choose|p: InboxPart|
        BufferId(p.buffer.0 as nat) == im.0 && p.start == 0 && p.end == im.1.len()
            && #[trigger] part_item(x.frame, x.ws, p, im.1, i);
    reveal(placed_unit);
    let (j, n) = (x.placed[i].0->Host_0 as int, x.placed[i].1 as int);
    let e = occurrence(x.k, x.ws[i]);
    let h = s1.hosts()[j].host();
    lemma_item_parts(s1, x.k, x.ws[i]);
    s1.lemma_ran_at(j, n);
    s1.lemma_logs_are_logs(s1.logs());
    assert(logged(r.logs, h, n, e)) by {
        reveal(Sides::logs_are);
    }
    assert(part_given(d, r, s1.ran(), 0, p, im.1, (h, n, e))) by {
        reveal(part_given);
        reveal(part_item);
    }
    lemma_fact_given(d, r, s1.ran(), im, p, (h, n, e));
}

/// If a unit of the load was not placed, the load stopped, and `facts_given` holds since it
/// requires nothing of a load that is not whole.
proof fn lemma_load_stopped<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
    r: Run,
    i: int,
)
    requires
        path_state(p0, d) && p0.next == 0 && p0.lists.0.len() == 0,
        submitted_record_applied(p0, p1, d, w),
        r.logs == p1.sides.logs() && r.invocations.len() > 0,
        w.runner_call.record.placed.len() <= i < w.runner_call.record.ws.len()
            && w.runner_call.record.ws[i].work is Host,
        ({
            let e = occurrence(0, w.runner_call.record.ws[i]);
            &&& e.step == 0 && e.unit < r.invocations[0].units.len() && e.local
                < r.invocations[0].units[e.unit as int].events.len()
            &&& parts(d, r, e).contains(owner_id(p0.sides, w.runner_call.record.ws[i].owner))
        }),
    ensures
        facts_given(d, r, p1.sides.ran(), p1.load),
{
    let (s, x) = (w.runner_call.sides, w.runner_call.record);
    let (h, e) = (owner_id(s.0, x.ws[i].owner), occurrence(0, x.ws[i]));
    lemma_state(p0, d);
    assert(s == (p0.sides, p1.sides) && w.runner_call.host == p0.host && x.k == 0 && placed_said(
        w.runner_call,
    )) by {
        reveal(submitted_record_applied);
        reveal(runner_said);
    }
    assert forall|m: int| !#[trigger] logged(s.0.logs(), h, m, e) by {
        lemma_no_record_no_event(p0.host, p0.sides, p0.lists, d, h, m, e);
    }
    assert forall|m: int| !#[trigger] logged(r.logs, h, m, e) by {
        assert(r.logs == s.1.logs());
        reveal(placed_said);
        lemma_placed_len(s, x.k, x.ws, x.placed, w.runner_call.placed_count);
        lemma_unit_not_placed::<B, K>(w.runner_call.host, s, x, w.runner_call.placed_count, i);
    }
    lemma_stopped_load_keeps(d, r, p1.sides.ran(), p1.load, e, h);
}

/// **After the load**: if it was placed whole, every weight was given. If not, nothing is required.
proof fn lemma_load_gives<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_state(p0, d) && p0.next == 0 && p0.lists.0.len() == 0,
        submitted_record_applied(p0, p1, d, w),
        plans_run(d, p1.lists.2),
    ensures
        facts_given(d, run_of(d, p1.sides, p1.lists.2), p1.sides.ran(), p1.load),
        sent_whole(p1.lists.0, 0) ==> load_weights_read(
            d,
            run_of(d, p1.sides, p1.lists.2),
            p1.sides.ran(),
            p1.load,
        ),
{
    let (x, sub, r) = (
        w.runner_call.record,
        sub_of(w.request, w.runner_call.record.frame),
        run_of(d, p1.sides, p1.lists.2),
    );
    let (load, n) = (p1.load, x.placed.len());
    lemma_state(p0, d);
    lemma_listed_number(p0.host, p0.sides, p0.lists, d);
    lemma_out_ran(p0, p1, d, w);
    lemma_grew_facts(p0.sides, p1.sides);
    reveal(submitted_record_applied);
    assert(p1.lists.0[0] == x && p1.lists.2[0] == sub);
    lemma_step_at(d, p1.sides, p1.lists.2, 0);
    assert(w.request.is_load && all_weights_given(load, w.request.given)) by {
        reveal(ask_right);
    }
    assert(record_planned(d, p0.sides, p0.host, p0.opened.0, 0, sub, x.ws) && weights_taken(
        load,
        w.framed.1,
        x.frame,
        x.ws,
    )) by {
        reveal(works_give);
    }
    let h = ((p0.homes, p0.names), (p1.homes, p1.names));
    if exists|i: int| n <= i < x.ws.len() && #[trigger] x.ws[i].work is Host {
        let i = choose|i: int| n <= i < x.ws.len() && #[trigger] x.ws[i].work is Host;
        lemma_item_event(p0, d, sub, x.ws, r, i);
        lemma_load_stopped(p0, p1, d, w, r, i);
        assert(!sent_whole(p1.lists.0, 0));
    } else {
        assert forall|j: int| 0 <= j < p1.sides.hosts().len() implies is_host(
            d.devices,
            (#[trigger] p1.sides.hosts()[j]).host(),
        ) by {
            assert(p1.sides.hosts()[j].host() == p0.sides.hosts()[j].host());
        }
        assert forall|y: int| 0 <= y < load.facts.len() implies #[trigger] fact_given(
            d,
            r,
            p1.sides.ran(),
            load.facts[y],
        ) by {
            let i = lemma_fact_read(
                p0.opened.1.raw,
                w.request,
                h,
                (w.framed.0, x.frame),
                w.framed.1,
                x.ws,
                (load, y),
            );
            assert(i < n && placed_unit(p1.sides, x, i));
            lemma_item_event(p0, d, sub, x.ws, r, i);
            lemma_item_parts(p0.sides, 0, x.ws[i]);
            lemma_unit_gives(d, p1.sides, r, x, load.facts[y], i);
        }
        lemma_facts_given(d, r, p1.sides.ran(), load);
        reveal(load_weights_read);
    }
}

// ---------------------------------------------------------------- The group, opened and put
// together
/// The clauses of `names_right` for a path, one by one.
proof fn lemma_names_of<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        p.names.wf() && p.names.sid() == p.sides.sid() && p.homes.follows(p.names),
        names_above(p.names, p.sides.arena().given()) && units_named(p.sides.ran(), p.names)
            && items_named(p.lists.0, p.names),
        p.next >= 1 ==> p.names.loaded(),
        hosts_ran(p.sides, p.lists.0, p.lists.1),
        facts_given(d, run_of(d, p.sides, p.lists.2), p.sides.ran(), p.load),
        sent_whole(p.lists.0, 0) ==> load_weights_read(
            d,
            run_of(d, p.sides, p.lists.2),
            p.sides.ran(),
            p.load,
        ),
{
    reveal(path_state);
    reveal(names_right);
}

/// The clauses about the weights after a call on a path whose load was submitted whole.
proof fn lemma_weights_after<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p0, d) && p0.next >= 1,
        grew(p0.sides, p1.sides) && hosts_ran_more(p0.sides, p1.sides, p1.names),
        plans_run(d, p1.lists.2) && p0.lists.2.is_prefix_of(p1.lists.2) && p1.load == p0.load,
    ensures
        facts_given(d, run_of(d, p1.sides, p1.lists.2), p1.sides.ran(), p1.load),
        load_weights_read(d, run_of(d, p1.sides, p1.lists.2), p1.sides.ran(), p1.load),
{
    lemma_state(p0, d);
    lemma_names_of(p0, d);
    lemma_listed_number(p0.host, p0.sides, p0.lists, d);
    assert(sent_whole(p0.lists.0, 0));
    let (l0, l1) = (p0.lists.2, p1.lists.2);
    assert(l1.subrange(0, l0.len() as int)[0] == l1[0]);
    lemma_weights_on(d, (p0.sides, p1.sides), (l0, l1), p1.names, p1.load);
}

// ---------------------------------------------------------------- After a record
/// `names_right` after a record that reached the runner: all of its events are in the logs, or the
/// first of them.
proof fn lemma_names_after_submitted_record<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_state(p0, d),
        submitted_record_applied(p0, p1, d, w),
        plans_run(d, p1.lists.2),
    ensures
        names_right(d, p1.names, p1.sides, p1.lists, p1.next, p1.load, p1.homes),
{
    let (h0, h1) = ((p0.homes, p0.names), (p1.homes, p1.names));
    let (s0, s1, x) = (p0.sides, p1.sides, w.runner_call.record);
    lemma_state(p0, d);
    lemma_names_of(p0, d);
    lemma_out_ran(p0, p1, d, w);
    lemma_grew_facts(s0, s1);
    assert(names_give(p0.opened.1.raw, w.request.is_load, h0, h1) && p1.load == p0.load && p1.next
        <= p0.next + 1 && p1.lists == (
        p0.lists.0.push(x),
        p0.lists.1,
        p0.lists.2.push(sub_of(w.request, x.frame)),
    )) by {
        reveal(submitted_record_applied);
    }
    assert(w.request.is_load == (p0.next == 0) && p0.next == p0.lists.0.len() && s0.live()) by {
        reveal(submitted_record_applied);
        reveal(ask_right);
    }
    lemma_names_on(p0.opened.1.raw, w.request.is_load, h0, h1);
    lemma_above_on(h0, h1, s0.arena().given());
    assert(h1.1.wf() && h1.1.sid() == h0.1.sid() && h1.0.follows(h1.1) && h0.1.names().is_prefix_of(
        h1.1.names(),
    )) by {
        reveal(names_on);
    }
    lemma_units_on(s0, s1, p0.names, p1.names);
    lemma_hosts_ran_on(s0, s1, p1.names, p0.lists.0, p0.lists.1);
    lemma_hosts_ran_push(s1, p0.lists.0, p0.lists.1, x);
    lemma_items_on(p0.lists.0, p0.names, p1.names);
    lemma_items_push(p0.lists.0, x, p1.names);
    if p0.next == 0 {
        lemma_load_gives(p0, p1, d, w);
    } else {
        assert(p0.lists.2.is_prefix_of(p1.lists.2)) by {
            assert(p1.lists.2.subrange(0, p0.lists.2.len() as int) =~= p0.lists.2);
        }
        lemma_weights_after(p0, p1, d);
    }
    reveal(names_right);
}

/// If only the path's end was recorded, the logs and what the hosts ran are unchanged.
proof fn lemma_ended_rows<B: Backend>(s0: Sides<B>, s1: Sides<B>, names: HostAddresses)
    requires
        s0.inv() && s1.inv(),
        s1.devices() == s0.devices() && s1.hosts() == s0.hosts(),
    ensures
        s1.logs() == s0.logs() && hosts_ran_more(s0, s1, names) && s1.ran() == s0.ran(),
{
    s0.lemma_logs_are_logs(s0.logs());
    assert(s1.logs_are(s0.logs())) by {
        reveal(Sides::logs_are);
    }
    s1.lemma_logs_are_logs(s0.logs());
    assert(hosts_ran_more(s0, s1, names) && hosts_ran_more(s1, s0, names)) by {
        reveal(hosts_ran_more);
        assert forall|j: int| 0 <= j < s0.hosts().len() implies (
        #[trigger] s0.hosts()[j]).ran().is_prefix_of(s0.hosts()[j].ran()) by {
            let a = s0.hosts()[j].ran();
            assert(a.subrange(0, a.len() as int) =~= a);
        }
    }
    lemma_ran_more(s0, s1, names);
    lemma_ran_more(s1, s0, names);
    s1.ran().lemma_submap_eq_iff(s0.ran());
}

/// `names_right` after a record that was refused before the runner: no log changed, and names may
/// have been added.
proof fn lemma_names_refused<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p0, d),
        refused(p0, p1),
    ensures
        names_right(d, p1.names, p1.sides, p1.lists, p1.next, p1.load, p1.homes),
{
    let (h0, h1) = ((p0.homes, p0.names), (p1.homes, p1.names));
    let (s0, s1, l) = (p0.sides, p1.sides, p0.lists);
    lemma_state(p0, d);
    lemma_names_of(p0, d);
    lemma_listed_number(p0.host, s0, l, d);
    reveal(refused);
    lemma_ended_rows(s0, s1, p1.names);
    assert(names_on(h0, h1)) by {
        if h1 == h0 {
            reveal(names_on);
            assert(p0.names.names().subrange(0, p0.names.names().len() as int)
                =~= p0.names.names());
        } else {
            reveal(names_moved);
            let load = choose|load: bool| #[trigger] names_give(p0.opened.1.raw, load, h0, h1);
            lemma_names_on(p0.opened.1.raw, load, h0, h1);
        }
    }
    lemma_above_on(h0, h1, s0.arena().given());
    assert(h1.1.wf() && h1.1.sid() == h0.1.sid() && h1.0.follows(h1.1) && h0.1.names().is_prefix_of(
        h1.1.names(),
    ) && (h0.1.loaded() ==> h1.1.loaded())) by {
        reveal(names_on);
    }
    lemma_units_on(s0, s1, p0.names, p1.names);
    lemma_hosts_ran_on(s0, s1, p1.names, l.0, l.1);
    lemma_items_on(l.0, p0.names, p1.names);
    lemma_ended_weights(d, (s0, s1), l.2, p0.load);
    reveal(names_right);
}

/// The clauses about the weights read only the logs and what ran, so they still hold if neither
/// changed.
proof fn lemma_ended_weights<B: Backend>(
    d: Deployment,
    s: (Sides<B>, Sides<B>),
    l: Seq<SubmittedInvocation>,
    load: LoadedWeights,
)
    requires
        plans_run(d, l),
        s.1.logs() == s.0.logs() && s.1.ran() == s.0.ran(),
        facts_given(d, run_of(d, s.0, l), s.0.ran(), load),
    ensures
        facts_given(d, run_of(d, s.1, l), s.1.ran(), load),
        l.len() > 0 && load_weights_read(d, run_of(d, s.0, l), s.0.ran(), load)
            ==> load_weights_read(d, run_of(d, s.1, l), s.1.ran(), load),
{
    let r = (run_of(d, s.0, l), run_of(d, s.1, l));
    if l.len() == 0 {
        lemma_written_shape(d, l, r.1.trace, arbitrary::<BodyValues>());
        lemma_facts_none(d, r.1, s.1.ran(), load);
    } else {
        lemma_first_kept(d, s, (l, l));
        lemma_step_at(d, s.1, l, 0);
        lemma_facts_same(d, r, s.0.ran(), load);
        if load_weights_read(d, r.0, s.0.ran(), load) {
            reveal(load_weights_read);
            assert(logs_extended(r.0.logs, r.1.logs)) by {
                reveal(logs_extended);
                assert forall|x: DeviceId| #[trigger]
                    r.0.logs.contains_key(x) implies r.0.logs[x].is_prefix_of(r.1.logs[x]) by {
                    assert(r.0.logs[x].subrange(0, r.0.logs[x].len() as int) =~= r.0.logs[x]);
                }
            }
            assert forall|x: int| 0 <= x < load.facts.len() implies #[trigger] fact_given(
                d,
                r.1,
                s.1.ran(),
                load.facts[x],
            ) by {
                assert(fact_given(d, r.0, s.0.ran(), load.facts[x]));
                lemma_fact_kept(d, r, (s.0.ran(), s.1.ran()), load.facts[x]);
            }
        }
    }
}

/// **`names_right` holds after every record**, submitted whole, submitted in part or refused.
pub(super) proof fn lemma_names_sent<B: Backend, K: HostKernel<B>>()
    ensures
        send_preserves_names::<B, K>(),
{
    reveal(send_preserves_names);
    assert forall|
        p0: PathView<B, K>,
        p1: PathView<B, K>,
        d: Deployment,
        w: Option<SubmittedInvocationStep<B, K>>,
    |
        path_state(p0, d) && #[trigger] sent_one(p0, p1, d, w) implies names_right(
        d,
        p1.names,
        p1.sides,
        p1.lists,
        p1.next,
        p1.load,
        p1.homes,
    ) by {
        lemma_plans_sent(p0, p1, d, w);
        reveal(sent_one);
        match w {
            Some(w) => lemma_names_after_submitted_record(p0, p1, d, w),
            None => lemma_names_refused(p0, p1, d),
        }
    }
}

// ---------------------------------------------------------------- After a wait and after a read
/// **`names_right` holds after a call that submits no record**, after Ok and after Err: it names
/// nothing, no unit ran, the list got at most the host read `x`, and a path that had ended is
/// unchanged.
pub(super) proof fn lemma_names_later<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    x: Option<LoggedHostRead>,
)
    requires
        path_state(p0, d),
        grew(p0.sides, p1.sides) && (!p0.sides.live() ==> p1.sides == p0.sides),
        p1.names == p0.names && p1.homes == p0.homes && p1.load == p0.load && p1.next == p0.next,
        p1.lists.0 == p0.lists.0 && p1.lists.2 == p0.lists.2,
        match x {
            None => p1.lists.1 == p0.lists.1,
            Some(y) => p1.lists.1 == p0.lists.1.push(y) && was_read(p1.sides, y),
        },
        forall|j: int|
            0 <= j < p0.sides.hosts().len() ==> (#[trigger] p0.sides.hosts()[j]).ran().is_prefix_of(
                p1.sides.hosts()[j].ran(),
            ),
        forall|j: int, n: int|
            0 <= j < p0.sides.hosts().len() && p0.sides.hosts()[j].ran().len() <= n
                < p1.sides.hosts()[j].ran().len() ==> !((
            #[trigger] p1.sides.hosts()[j].ran()[n]) is Unit),
    ensures
        names_right(d, p1.names, p1.sides, p1.lists, p1.next, p1.load, p1.homes),
{
    let (s0, s1, l) = (p0.sides, p1.sides, p0.lists);
    lemma_state(p0, d);
    lemma_names_of(p0, d);
    lemma_grew_facts(s0, s1);
    assert(hosts_ran_more(s0, s1, p1.names)) by {
        reveal(hosts_ran_more);
        assert forall|j: int| 0 <= j < s0.hosts().len() implies (#[trigger] s1.hosts()[j]).host()
            == s0.hosts()[j].host() && s0.hosts()[j].ran().is_prefix_of(s1.hosts()[j].ran()) by {
            assert(s0.hosts()[j].ran().is_prefix_of(s1.hosts()[j].ran()));
        }
    }
    assert(p0.names.names().is_prefix_of(p0.names.names())) by {
        assert(p0.names.names().subrange(0, p0.names.names().len() as int) =~= p0.names.names());
    }
    lemma_units_on(s0, s1, p0.names, p1.names);
    lemma_hosts_ran_on(s0, s1, p1.names, l.0, l.1);
    assert(hosts_ran(s1, p1.lists.0, p1.lists.1)) by {
        reveal(hosts_ran);
        assert forall|q: int| 0 <= q < p1.lists.1.len() implies #[trigger] was_read(
            s1,
            p1.lists.1[q],
        ) by {
            if q < l.1.len() {
                assert(p1.lists.1[q] == l.1[q]);
            }
        }
    }
    if p0.next >= 1 {
        assert(l.2.is_prefix_of(l.2)) by {
            assert(l.2.subrange(0, l.2.len() as int) =~= l.2);
        }
        lemma_weights_after(p0, p1, d);
    } else if p0.sides.live() {
        let r = run_of(d, s1, l.2);
        lemma_listed_number(p0.host, p0.sides, l, d);
        lemma_written_shape(d, l.2, r.trace, arbitrary::<BodyValues>());
        lemma_facts_none(d, r, s1.ran(), p1.load);
    }
    reveal(names_right);
}

// ---------------------------------------------------------------- Planted false cases
/// Control: a host unit that read bytes under no name of the session is refused.
proof fn lemma_unnamed_source_refused<B: Backend>(
    d: Deployment,
    names: HostAddresses,
    sides: Sides<B>,
    lists: PathLists,
    next: nat,
    of: (LoadedWeights, SessionAllocations),
    x: (DeviceId, int),
)
    requires
        sides.ran().contains_key(x) && sides.ran()[x] is Unit,
        !gave(names.names(), sides.ran()[x]->Unit_src, sides.ran()[x]->Unit_from),
    ensures
        !names_right(d, names, sides, lists, next, of.0, of.1),
{
    reveal(names_right);
    reveal(units_named);
}

/// Control: a record that failed after the first GPU's fill and upload is refused if the second
/// GPU's fill, item `i`, was to read other bytes than the session named, although that fill never
/// ran and `units_named` holds.
proof fn lemma_unplaced_source_refused<B: Backend>(
    d: Deployment,
    names: HostAddresses,
    sides: Sides<B>,
    lists: PathLists,
    next: nat,
    of: (LoadedWeights, SessionAllocations),
    i: int,
)
    requires
        lists.0.len() > 0 && lists.0.last().placed.len() <= i < lists.0.last().ws.len()
            && units_named(sides.ran(), names),
        lists.0.last().ws[i].work matches Doing::Host { from, .. } && !gave(
            names.names(),
            from.range()@,
            from@,
        ),
    ensures
        !names_right(d, names, sides, lists, next, of.0, of.1),
{
    reveal(names_right);
    reveal(items_named);
    let q = lists.0.len() - 1;
    if names_right(d, names, sides, lists, next, of.0, of.1) {
        assert(item_named(lists.0[q].ws[i], names));
    }
}

/// Control: a load that was submitted whole without giving weight `x` to a unit is refused, also
/// while one of its host reads has still to run.
proof fn lemma_weight_not_given_refused<B: Backend>(
    d: Deployment,
    names: HostAddresses,
    sides: Sides<B>,
    lists: PathLists,
    next: nat,
    of: (LoadedWeights, SessionAllocations),
    x: int,
)
    requires
        sent_whole(lists.0, 0) && 0 <= x < of.0.facts.len(),
        !fact_given(d, run_of(d, sides, lists.2), sides.ran(), of.0.facts[x]),
    ensures
        !names_right(d, names, sides, lists, next, of.0, of.1),
{
    reveal(names_right);
    reveal(load_weights_read);
}

} // verus!
