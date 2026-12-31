//! **The session's list** (`listed`): what the session keeps of every record that it submitted and
//! every host read, against the sides' logs. `Running` carries this one fact. It says:
//!
//! - every entry of every log is a listed record's placed event, a listed host read or an empty
//!   `Saw`, and says what that event holds (`entries_placed`);
//! - record `q` of the list is record `q` (`submissions_numbered`);
//! - every placed event stays at its place (`submissions_logged`);
//! - every record's device events held the latest host unit's `Done` (`submissions_held`);
//! - every host read's entry is the `Op` of that read (`host_reads_logged`) and holds the `Done` of
//!   the readback whose bytes it reads, a placed readback of its own record into its source range,
//!   and nothing else (`reads_named`);
//! - every host read is the read that its record's plan has, with that launch's code
//!   (`reads_planned`);
//! - every `Done` that a record's call held is of a placed event, of a launch only where the sides
//!   have one device, or of a host read, and it held no ticket (`held_named`);
//! - every record's events are in submission order and fit the sides, all host units on one filling
//!   host (`records_fit`);
//! - every record but the last placed all its events (`all_but_last_placed`): a submission that
//!   failed joins the list with what it placed, and nothing is submitted after it; one that queued
//!   nothing does not join.
//!
//! Beside each record the list keeps what the run's plan invocations are written from
//! (`SubmittedInvocation`, the `steps_written` list): its arguments are the record's frame's and
//! its plan is one of the deployment's (`subs_fit`).
//!
//! There is one lemma for each step: the empty list (`lemma_listed_empty`), a record submitted that
//! placed its first `n` events (`lemma_listed_record`: all of them when the submit returned Ok, a
//! prefix, the entry in flight included, when it failed), a host read (`lemma_listed_read`), an
//! empty `Saw` (`lemma_listed_saw`: the ghost entry that a device's or a host's last call
//! finished), and a call that moved no log (`lemma_listed_same`). With the run's steps one to one
//! with the list, `records_done` follows (`lemma_listed_done`), which row 32 reads.
//!
//! It reads only where the records' events went: it names none of the six facts that rest on the
//! submitter's rules (`device_respects_waits`, `completion_reports_truthful`,
//! `device_ran_logged_calls`, `device_trace_wf_ok`, `device_safe`, `device_ok`).
use super::*;
#[cfg(verus_keep_ghost)]
use super::kept::*;
#[cfg(verus_keep_ghost)]
use super::logged_all::records_done;
#[cfg(verus_keep_ghost)]
use super::reads_planned::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::same_handle;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::read_sent;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::frame_args;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::SubmittedInvocation;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;

pub mod edges;
pub mod one_owner;
pub mod owners;

verus! {

/// Every record of `recs` has its events in submission order and fits the sides `s` (one filling
/// host; `n` host units).
pub closed spec fn records_fit<'a, B: Backend>(
    recs: Seq<InvocationSubmission<'a>>,
    n: nat,
    s: Sides<B>,
) -> bool {
    forall|q: int|
        0 <= q < recs.len() ==> events_in_order((#[trigger] recs[q]).k, recs[q].ws) && works_fit(
            recs[q].ws,
            n,
            s,
        )
}

/// Every record of `recs` but the last placed all its events.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier, the list's own fact; a proof reveals it
#[verifier::opaque]
pub open spec fn all_but_last_placed<'a>(recs: Seq<InvocationSubmission<'a>>) -> bool {
    forall|q: int|
        0 <= q && q + 1 < recs.len() ==> (#[trigger] recs[q]).placed.len() == recs[q].ws.len()
}

/// **The session's list**: records `l.0`, host reads `l.1` and the records the steps are written
/// from `l.2`, against the logs of `s` and the deployment `d` (see the module text).
// verus-lint: allow(no-new-open-spec): opaque: Running's one line; a proof reveals it
#[verifier::opaque]
pub open spec fn listed<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
) -> bool {
    &&& entries_placed(k, s, l.0, l.1)
    &&& host_reads_logged(s, l.1)
    &&& reads_named(s, l.0, l.1)
    &&& reads_planned(d, s, l.2, l.1)
    &&& held_named(s, l.0, l.1)
    &&& subs_fit(l.0, l.2, d)
    &&& submissions_numbered(l.0)
    &&& submissions_logged(s, l.0)
    &&& submissions_held(s, l.0)
    &&& records_fit(l.0, k.1.len() as nat, s)
    &&& all_but_last_placed(l.0)
}

/// Every host read's entry is an `Op` of its occurrence, at its place.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier; a proof reveals it
#[verifier::opaque]
pub open spec fn host_reads_logged<B: Backend>(s: Sides<B>, reads: Seq<LoggedHostRead>) -> bool {
    forall|q: int|
        0 <= q < reads.len() ==> (#[trigger] reads[q]).j < s.hosts().len() && reads[q].n
            < s.hosts()[reads[q].j as int].log().len()
            && s.hosts()[reads[q].j as int].log()[reads[q].n as int] is Op
            && s.hosts()[reads[q].j as int].log()[reads[q].n as int]->Op_at == reads[q].at
}

/// The host reads' entries stay at their places when the logs grow.
proof fn lemma_reads_at_grows<B: Backend>(s: (Sides<B>, Sides<B>), reads: Seq<LoggedHostRead>)
    requires
        same_sides_logs_extended(s.0, s.1),
        host_reads_logged(s.0, reads),
    ensures
        host_reads_logged(s.1, reads),
{
    reveal(host_reads_logged);
    assert forall|q: int| 0 <= q < reads.len() implies (#[trigger] reads[q]).j < s.1.hosts().len()
        && reads[q].n < s.1.hosts()[reads[q].j as int].log().len()
        && s.1.hosts()[reads[q].j as int].log()[reads[q].n as int]
        == s.0.hosts()[reads[q].j as int].log()[reads[q].n as int] by {
        lemma_grew_host(s.0, s.1, reads[q].j, reads[q].n as int);
    }
}

/// Record `rec`'s event `i` is the readback whose bytes host read `x` reads: a readback into `x`'s
/// source range, of the read's own record, at `x.rb`; that record placed all its events (a record
/// is read only after its submit returned Ok); and the read held exactly that readback's `Done`.
pub closed spec fn readback_of<'a, B: Backend>(
    s: Sides<B>,
    rec: InvocationSubmission<'a>,
    i: int,
    x: LoggedHostRead,
) -> bool {
    &&& rec.ws[i].work matches Doing::Read { dst, .. } && dst == x.src
    &&& occurrence(rec.k, rec.ws[i]) == x.rb.0 && owner_id(s, rec.ws[i].owner) == x.rb.1
        && x.at.step == rec.k
    &&& rec.placed.len() == rec.ws.len()
    &&& entry_waits(s.hosts()[x.j as int].log()[x.n as int]).contains(
        Wait::HostObserved(x.rb.0, x.rb.1),
    )
    &&& entry_known(s.hosts()[x.j as int].log()[x.n as int]) == entry_dones(
        s.sid(),
        x.rb.1,
        log_of(s, rec.ws[i].owner)[rec.placed[i].1 as int],
    )
}

/// **Every host read holds the `Done` of the readback whose bytes it reads**, a placed readback of
/// a listed record of the read's own number into the read's source range, and holds nothing else.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier; a proof reveals it
#[verifier::opaque]
pub open spec fn reads_named<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
) -> bool {
    forall|q: int| 0 <= q < reads.len() ==> #[trigger] read_listed(s, recs, reads[q])
}

/// Host read `x` holds the `Done` of a placed readback of a record of `recs` (see `readback_of`).
// verus-lint: allow(no-new-open-spec): opaque: one existential over a closed part; the read step's caller shows it
#[verifier::opaque]
pub open spec fn read_listed<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    x: LoggedHostRead,
) -> bool {
    x.j < s.hosts().len() && x.n < s.hosts()[x.j as int].log().len() && exists|p: int, i: int|
        0 <= p < recs.len() && 0 <= i < recs[p].placed.len() && #[trigger] readback_of(
            s,
            recs[p],
            i,
            x,
        )
}

/// Every `Done` record `x`'s calls held is of a listed event or host read, and they held no ticket.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier, held_named for one record; the record step's caller shows it
#[verifier::opaque]
pub open spec fn held_listed<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    x: InvocationSubmission<'a>,
) -> bool {
    forall|i: int|
        0 <= i < x.held.len() ==> (#[trigger] x.held[i]).0.len() == 0 && forall|t: int|
            0 <= t < x.held[i].1.len() ==> done_listed(s, recs, reads, #[trigger] x.held[i].1[t])
}

/// Token set `ts` is the `Done` of the entry of event `i` of record `rec`, on the event's own
/// device or host. It is one of a launch only where the sides have one device: on two, a launch may
/// be one part of a collective, and the end of one part is not the end of the event.
pub closed spec fn done_of_event<'a, B: Backend>(
    s: Sides<B>,
    rec: InvocationSubmission<'a>,
    i: int,
    ts: ISet<Know>,
) -> bool {
    &&& rec.ws[i].work is Launch ==> s.devices().len() == 1
    &&& ts == entry_dones(
        s.sid(),
        owner_id(s, rec.ws[i].owner),
        log_of(s, rec.ws[i].owner)[rec.placed[i].1 as int],
    )
}

/// Token set `ts` is the `Done` of host read `x`'s entry, on its host.
pub closed spec fn is_done_of_read<B: Backend>(
    s: Sides<B>,
    x: LoggedHostRead,
    ts: ISet<Know>,
) -> bool {
    ts == entry_dones(
        s.sid(),
        s.hosts()[x.j as int].host(),
        s.hosts()[x.j as int].log()[x.n as int],
    )
}

/// Token set `ts` is the `Done` of a placed event of a listed record (`done_of_event`), or of a
/// listed host read.
// verus-lint: allow(no-new-open-spec): opaque: two existentials over closed parts; the steps' callers show it per set
#[verifier::opaque]
pub open spec fn done_listed<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    ts: ISet<Know>,
) -> bool {
    ||| exists|p: int, i: int|
        0 <= p < recs.len() && 0 <= i < recs[p].placed.len() && #[trigger] done_of_event(
            s,
            recs[p],
            i,
            ts,
        )
    ||| exists|q: int| 0 <= q < reads.len() && #[trigger] is_done_of_read(s, reads[q], ts)
}

/// **Every `Done` a listed record's call held is of a placed event or of a host read** (each of one
/// part, on its own owner: `done_of_event` names a launch only where there is one device), and the
/// call held no ticket: nothing else.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier; a proof reveals it
#[verifier::opaque]
pub open spec fn held_named<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
) -> bool {
    forall|p: int| 0 <= p < recs.len() ==> #[trigger] held_listed(s, recs, reads, recs[p])
}

/// `readback_of`, introduced from its parts, for a prover outside this module.
pub proof fn lemma_readback_intro<'a, B: Backend>(
    s: Sides<B>,
    rec: InvocationSubmission<'a>,
    i: int,
    x: LoggedHostRead,
)
    requires
        rec.ws[i].work is Read && rec.ws[i].work->Read_dst == x.src,
        occurrence(rec.k, rec.ws[i]) == x.rb.0 && owner_id(s, rec.ws[i].owner) == x.rb.1
            && x.at.step == rec.k,
        rec.placed.len() == rec.ws.len(),
        entry_waits(s.hosts()[x.j as int].log()[x.n as int]).contains(
            Wait::HostObserved(x.rb.0, x.rb.1),
        ),
        entry_known(s.hosts()[x.j as int].log()[x.n as int]) == entry_dones(
            s.sid(),
            x.rb.1,
            log_of(s, rec.ws[i].owner)[rec.placed[i].1 as int],
        ),
    ensures
        readback_of(s, rec, i, x),
{
}

/// `read_listed`, introduced from one readback, for a prover outside this module.
pub proof fn lemma_read_listed_intro<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    x: LoggedHostRead,
    p: int,
    i: int,
)
    requires
        x.j < s.hosts().len() && x.n < s.hosts()[x.j as int].log().len(),
        0 <= p < recs.len() && 0 <= i < recs[p].placed.len(),
        readback_of(s, recs[p], i, x),
    ensures
        read_listed(s, recs, x),
{
    reveal(read_listed);
}

/// What `listed` says of the list's records: numbered, and each placed event at its place.
pub proof fn lemma_listed_logged<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
)
    requires
        listed(k, s, l, d),
    ensures
        submissions_logged(s, l.0),
        submissions_numbered(l.0),
{
    reveal(listed);
}

/// What `listed` says of record `q`'s work list: it fits the sides.
pub proof fn lemma_listed_fit<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    q: int,
)
    requires
        listed(k, s, l, d),
        0 <= q < l.0.len(),
    ensures
        works_fit(l.0[q].ws, k.1.len() as nat, s),
{
    reveal(listed);
}

/// A `Done` of the list stays one of the list when a record is submitted (the logs grew by its
/// entries).
pub proof fn lemma_done_listed_record<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    x: InvocationSubmission<'a>,
    ts: ISet<Know>,
)
    requires
        listed(k, s.0, l, d),
        placed_ok(s, x.k, x.ws, x.placed, x.placed.len() as int),
        same_owners(s.0, s.1),
        done_listed(s.0, l.0, l.1, ts),
    ensures
        done_listed(s.1, l.0.push(x), l.1, ts),
{
    reveal(listed);
    lemma_grew_placed(s, x, x.placed.len() as int);
    lemma_placed_in(s.0, l.0);
    assert(l.0.is_prefix_of(l.0.push(x))) by {
        assert(l.0.push(x).subrange(0, l.0.len() as int) =~= l.0);
    }
    assert(l.1.is_prefix_of(l.1)) by {
        assert(l.1.subrange(0, l.1.len() as int) =~= l.1);
    }
    lemma_done_grows(s, l.0, l.0.push(x), l.1, l.1, ts);
}

/// A `Done` of the list stays one when no log moved.
pub proof fn lemma_done_listed_same<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    ts: ISet<Know>,
)
    requires
        listed(k, s.0, l, d),
        same_owners(s.0, s.1),
        logs_kept(s.0, s.1),
        done_listed(s.0, l.0, l.1, ts),
    ensures
        done_listed(s.1, l.0, l.1, ts),
{
    reveal(listed);
    lemma_grew_same(s.0, s.1);
    lemma_placed_in(s.0, l.0);
    assert(l.0.is_prefix_of(l.0)) by {
        assert(l.0.subrange(0, l.0.len() as int) =~= l.0);
    }
    assert(l.1.is_prefix_of(l.1)) by {
        assert(l.1.subrange(0, l.1.len() as int) =~= l.1);
    }
    lemma_done_grows(s, l.0, l.0, l.1, l.1, ts);
}

/// A `Done` of the list stays one after a host read, which joins the reads.
pub proof fn lemma_done_listed_read<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    y: LoggedHostRead,
    ts: ISet<Know>,
)
    requires
        listed(k, s.0, l, d),
        same_owners(s.0, s.1),
        y.j < s.0.hosts().len(),
        s.1.devices() == s.0.devices(),
        s.1.hosts()[y.j as int].log() == s.0.hosts()[y.j as int].log().push(
            s.1.hosts()[y.j as int].log().last(),
        ),
        forall|j2: int|
            0 <= j2 < s.0.hosts().len() && j2 != y.j ==> #[trigger] s.1.hosts()[j2]
                == s.0.hosts()[j2],
        done_listed(s.0, l.0, l.1, ts),
    ensures
        done_listed(s.1, l.0, l.1.push(y), ts),
{
    reveal(listed);
    lemma_grew_read(s, y.j);
    lemma_placed_in(s.0, l.0);
    assert(l.0.is_prefix_of(l.0)) by {
        assert(l.0.subrange(0, l.0.len() as int) =~= l.0);
    }
    assert(l.1.is_prefix_of(l.1.push(y))) by {
        assert(l.1.push(y).subrange(0, l.1.len() as int) =~= l.1);
    }
    lemma_done_grows(s, l.0, l.0, l.1, l.1.push(y), ts);
}

/// A `Done` of the list stays one after one `Saw` on log `owner`.
pub proof fn lemma_done_listed_saw<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    owner: LogOwner,
    ts: ISet<Know>,
)
    requires
        listed(k, s.0, l, d),
        same_owners(s.0, s.1),
        owner_in(s.0, owner),
        log_of(s.1, owner) == log_of(s.0, owner).push(log_of(s.1, owner).last()),
        forall|r2: LogOwner| #[trigger]
            owner_in(s.0, r2) && r2 != owner ==> log_of(s.1, r2) == log_of(s.0, r2),
        done_listed(s.0, l.0, l.1, ts),
    ensures
        done_listed(s.1, l.0, l.1, ts),
{
    reveal(listed);
    lemma_grew_one(s.0, s.1, owner);
    lemma_placed_in(s.0, l.0);
    assert(l.0.is_prefix_of(l.0)) by {
        assert(l.0.subrange(0, l.0.len() as int) =~= l.0);
    }
    assert(l.1.is_prefix_of(l.1)) by {
        assert(l.1.subrange(0, l.1.len() as int) =~= l.1);
    }
    lemma_done_grows(s, l.0, l.0, l.1, l.1, ts);
}

/// The `Done` of a placed event of a listed record is of the list, a launch's where the sides have
/// one device.
pub proof fn lemma_done_listed_event<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    p: int,
    i: int,
    ts: ISet<Know>,
)
    requires
        0 <= p < recs.len() && 0 <= i < recs[p].placed.len(),
        recs[p].ws[i].work is Launch ==> s.devices().len() == 1,
        ts == entry_dones(
            s.sid(),
            owner_id(s, recs[p].ws[i].owner),
            log_of(s, recs[p].ws[i].owner)[recs[p].placed[i].1 as int],
        ),
    ensures
        done_listed(s, recs, reads, ts),
{
    reveal(done_listed);
    assert(done_of_event(s, recs[p], i, ts));
}

/// **The `Done` of a device's call that staged bytes is of the list**: the list placed its entry,
/// and only an upload's stages (`entry_matches_event`).
pub proof fn lemma_done_listed_entry<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    at: (usize, int),
    ts: ISet<Know>,
)
    requires
        listed(k, s, l, d),
        (at.0 as int) < s.devices().len() && 0 <= at.1 < run_log(
            s.devices()[at.0 as int].view(),
        ).len(),
        run_log(s.devices()[at.0 as int].view())[at.1] is Op,
        run_log(s.devices()[at.0 as int].view())[at.1]->Op_staged is Some,
        ts == entry_dones(
            s.sid(),
            s.devices()[at.0 as int].view().device,
            run_log(s.devices()[at.0 as int].view())[at.1],
        ),
    ensures
        done_listed(s, l.0, l.1, ts),
{
    reveal(listed);
    let owner = LogOwner::Device(at.0);
    let n = at.1;
    let recs = l.0;
    assert(owner_in(s, owner) && log_of(s, owner) == run_log(s.devices()[at.0 as int].view()));
    lemma_logged_entry(k, s, recs, l.1, owner, n);
    let (r, i) = choose|r: int, i: int|
        #![trigger recs[r].placed[i]]
        0 <= r < recs.len() && 0 <= i < recs[r].placed.len() && i < recs[r].held.len() && i
            < recs[r].ws.len() && recs[r].placed[i] == (owner, n as nat) && recs[r].ws[i].owner
            == owner && entry_matches_event(
            k,
            (recs[r].k, recs[r].frame, recs[r].ws),
            i,
            (s.sid(), owner_id(s, owner), s.uses_copy_stream()),
            log_of(s, owner)[n],
            recs[r].held[i],
            recs[r].left,
        );
    assert(recs[r].ws[i].work is Upload || recs[r].ws[i].work is RestoreCopy) by {
        reveal(entry_matches_event);
        assert(works_fit(recs[r].ws, k.1.len() as nat, s));
    }
    lemma_done_listed_event(s, recs, l.1, r, i, ts);
}

/// Refused by name: **on two devices the `Done` of a launch is no event's**, for it may be one part
/// of a collective.
proof fn control_launch_end_on_two<'a, B: Backend>(
    s: Sides<B>,
    rec: InvocationSubmission<'a>,
    i: int,
    ts: ISet<Know>,
)
    requires
        rec.ws[i].work is Launch,
        s.devices().len() == 2,
    ensures
        !done_of_event(s, rec, i, ts),
{
}

/// The `Done` of a listed host read's entry is of the list.
pub proof fn lemma_done_listed_host_read<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    q: int,
    ts: ISet<Know>,
)
    requires
        0 <= q < reads.len(),
        ts == entry_dones(
            s.sid(),
            s.hosts()[reads[q].j as int].host(),
            s.hosts()[reads[q].j as int].log()[reads[q].n as int],
        ),
    ensures
        done_listed(s, recs, reads, ts),
{
    reveal(done_listed);
    assert(is_done_of_read(s, reads[q], ts));
}

/// `held_listed`, introduced from its body, for a prover outside this module.
pub proof fn lemma_held_listed_intro<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    x: InvocationSubmission<'a>,
)
    requires
        forall|i: int|
            0 <= i < x.held.len() ==> (#[trigger] x.held[i]).0.len() == 0 && forall|t: int|
                0 <= t < x.held[i].1.len() ==> done_listed(
                    s,
                    recs,
                    reads,
                    #[trigger] x.held[i].1[t],
                ),
    ensures
        held_listed(s, recs, reads, x),
{
    reveal(held_listed);
}

/// **What `read_listed` says of one host read**, in open terms for a reader outside this module.
pub proof fn lemma_read_listed_terms<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    x: LoggedHostRead,
) -> (pi: (int, int))
    requires
        read_listed(s, recs, x),
    ensures
        x.j < s.hosts().len(),
        x.n < s.hosts()[x.j as int].log().len(),
        0 <= pi.0 < recs.len(),
        0 <= pi.1 < recs[pi.0].placed.len(),
        recs[pi.0].placed.len() == recs[pi.0].ws.len(),
        recs[pi.0].ws[pi.1].work is Read,
        recs[pi.0].ws[pi.1].work->Read_dst == x.src,
        occurrence(recs[pi.0].k, recs[pi.0].ws[pi.1]) == x.rb.0,
        owner_id(s, recs[pi.0].ws[pi.1].owner) == x.rb.1,
        x.at.step == recs[pi.0].k,
        entry_waits(s.hosts()[x.j as int].log()[x.n as int]).contains(
            Wait::HostObserved(x.rb.0, x.rb.1),
        ),
        entry_known(s.hosts()[x.j as int].log()[x.n as int]) == entry_dones(
            s.sid(),
            x.rb.1,
            log_of(s, recs[pi.0].ws[pi.1].owner)[recs[pi.0].placed[pi.1].1 as int],
        ),
{
    reveal(read_listed);
    let (p, i) = choose|p: int, i: int|
        0 <= p < recs.len() && 0 <= i < recs[p].placed.len() && #[trigger] readback_of(
            s,
            recs[p],
            i,
            x,
        );
    (p, i)
}

/// **One host read of the list is named** (`read_listed`), for a reader outside this module.
pub proof fn lemma_reads_named_at<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    q: int,
)
    requires
        reads_named(s, recs, reads),
        0 <= q < reads.len(),
    ensures
        read_listed(s, recs, reads[q]),
{
    reveal(reads_named);
}

/// There is one submitted record for each listed one: its arguments are those of the listed
/// record's frame, and its plan is one of `d`'s.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier; a proof reveals it
#[verifier::opaque]
pub open spec fn subs_fit<'a>(
    recs: Seq<InvocationSubmission<'a>>,
    subs: Seq<SubmittedInvocation>,
    d: Deployment,
) -> bool {
    &&& subs.len() == recs.len()
    &&& forall|q: int|
        0 <= q < subs.len() ==> (#[trigger] subs[q]).args == frame_args(recs[q].frame)
            && subs[q].plan < d.plans.len()
}

/// The last record of `recs`, if any, placed all its events: the session goes on only after a
/// submit that returned Ok.
// verus-lint: allow(no-new-open-spec): one implication, read as is by lemma_listed_record's caller
pub open spec fn last_record_placed<'a>(recs: Seq<InvocationSubmission<'a>>) -> bool {
    let ok = recs.len() > 0 ==> recs.last().placed.len() == recs.last().ws.len();
    ok
}

/// Every device and host of `s0` is one of `s1` with the same id, and its log only grew (the old
/// entries are kept), in one session.
pub closed spec fn same_sides_logs_extended<B: Backend>(s0: Sides<B>, s1: Sides<B>) -> bool {
    &&& s1.sid() == s0.sid() && s1.uses_copy_stream() == s0.uses_copy_stream()
    &&& s1.devices().len() == s0.devices().len() && s1.hosts().len() == s0.hosts().len()
    &&& forall|j: int|
        0 <= j < s0.hosts().len() ==> (#[trigger] s1.hosts()[j]).host() == s0.hosts()[j].host()
    &&& forall|owner: LogOwner| #[trigger]
        owner_in(s0, owner) ==> owner_in(s1, owner) && owner_id(s1, owner) == owner_id(s0, owner)
            && log_of(s0, owner).len() <= log_of(s1, owner).len() && log_of(s1, owner).subrange(
            0,
            log_of(s0, owner).len() as int,
        ) == log_of(s0, owner)
}

/// An old entry is the same in the grown log.
proof fn lemma_grew_at<B: Backend>(s0: Sides<B>, s1: Sides<B>, owner: LogOwner, n: int)
    requires
        same_sides_logs_extended(s0, s1),
        owner_in(s0, owner),
        0 <= n < log_of(s0, owner).len(),
    ensures
        owner_in(s1, owner),
        owner_id(s1, owner) == owner_id(s0, owner),
        n < log_of(s1, owner).len(),
        log_of(s1, owner)[n] == log_of(s0, owner)[n],
{
    assert(log_of(s1, owner).subrange(0, log_of(s0, owner).len() as int)[n] == log_of(
        s1,
        owner,
    )[n]);
}

/// A host's entry of a grown log is the old one.
proof fn lemma_grew_host<B: Backend>(s0: Sides<B>, s1: Sides<B>, j: usize, n: int)
    requires
        same_sides_logs_extended(s0, s1),
        j < s0.hosts().len(),
        0 <= n < s0.hosts()[j as int].log().len(),
    ensures
        n < s1.hosts()[j as int].log().len(),
        s1.hosts()[j as int].log()[n] == s0.hosts()[j as int].log()[n],
        s1.hosts()[j as int].host() == s0.hosts()[j as int].host(),
{
    lemma_grew_at(s0, s1, LogOwner::Host(j), n);
}

/// A record's submission grows the logs.
proof fn lemma_grew_placed<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    x: InvocationSubmission<'a>,
    n: int,
)
    requires
        placed_ok(s, x.k, x.ws, x.placed, n),
        same_owners(s.0, s.1),
    ensures
        same_sides_logs_extended(s.0, s.1),
{
    let (s0, s1) = s;
    assert forall|owner: LogOwner| #[trigger] owner_in(s0, owner) implies owner_in(s1, owner)
        && owner_id(s1, owner) == owner_id(s0, owner) && log_of(s0, owner).len() <= log_of(
        s1,
        owner,
    ).len() && log_of(s1, owner).subrange(0, log_of(s0, owner).len() as int) == log_of(
        s0,
        owner,
    ) by {
        match owner {
            LogOwner::Device(d) => {
                assert(grew_by(s, LogOwner::Device(d as int as usize), x.placed, n));
                reveal(same_handle);
                assert(same_handle(s0.devices()[d as int].view(), s1.devices()[d as int].view()));
            },
            LogOwner::Host(j) => {
                assert(grew_by(s, LogOwner::Host(j as int as usize), x.placed, n));
            },
        }
    }
}

/// A host read grows its host's log; the others stay as they were.
proof fn lemma_grew_read<B: Backend>(s: (Sides<B>, Sides<B>), j: usize)
    requires
        same_owners(s.0, s.1),
        j < s.0.hosts().len(),
        s.1.devices() == s.0.devices(),
        s.1.hosts()[j as int].log() == s.0.hosts()[j as int].log().push(
            s.1.hosts()[j as int].log().last(),
        ),
        forall|j2: int|
            0 <= j2 < s.0.hosts().len() && j2 != j ==> #[trigger] s.1.hosts()[j2]
                == s.0.hosts()[j2],
    ensures
        same_sides_logs_extended(s.0, s.1),
{
    let (s0, s1) = s;
    assert forall|owner: LogOwner| #[trigger] owner_in(s0, owner) implies owner_in(s1, owner)
        && owner_id(s1, owner) == owner_id(s0, owner) && log_of(s0, owner).len() <= log_of(
        s1,
        owner,
    ).len() && log_of(s1, owner).subrange(0, log_of(s0, owner).len() as int) == log_of(
        s0,
        owner,
    ) by {
        match owner {
            LogOwner::Device(d) => {},
            LogOwner::Host(j2) => {
                if j2 == j {
                    assert(log_of(s1, owner).subrange(0, log_of(s0, owner).len() as int) =~= log_of(
                        s0,
                        owner,
                    ));
                } else {
                    assert(s1.hosts()[j2 as int] == s0.hosts()[j2 as int]);
                }
            },
        }
    }
}

/// With one more entry on log `owner`, every other log as it was and the same devices and hosts,
/// the logs grew.
proof fn lemma_grew_one<B: Backend>(s0: Sides<B>, s1: Sides<B>, owner: LogOwner)
    requires
        same_owners(s0, s1),
        owner_in(s0, owner),
        log_of(s1, owner) == log_of(s0, owner).push(log_of(s1, owner).last()),
        forall|r2: LogOwner| #[trigger]
            owner_in(s0, r2) && r2 != owner ==> log_of(s1, r2) == log_of(s0, r2),
    ensures
        same_sides_logs_extended(s0, s1),
{
    assert forall|r2: LogOwner| #[trigger] owner_in(s0, r2) implies owner_in(s1, r2) && owner_id(
        s1,
        r2,
    ) == owner_id(s0, r2) && log_of(s0, r2).len() <= log_of(s1, r2).len() && log_of(
        s1,
        r2,
    ).subrange(0, log_of(s0, r2).len() as int) == log_of(s0, r2) by {
        match r2 {
            LogOwner::Device(d) => {
                reveal(same_handle);
                assert(same_handle(s0.devices()[d as int].view(), s1.devices()[d as int].view()));
            },
            LogOwner::Host(j) => {},
        }
        assert(log_of(s1, r2).subrange(0, log_of(s0, r2).len() as int) =~= log_of(s0, r2));
    }
}

/// No log moved: the logs grew by nothing.
proof fn lemma_grew_same<B: Backend>(s0: Sides<B>, s1: Sides<B>)
    requires
        same_owners(s0, s1),
        logs_kept(s0, s1),
    ensures
        same_sides_logs_extended(s0, s1),
{
    assert forall|owner: LogOwner| #[trigger] owner_in(s0, owner) implies owner_in(s1, owner)
        && owner_id(s1, owner) == owner_id(s0, owner) && log_of(s0, owner).len() <= log_of(
        s1,
        owner,
    ).len() && log_of(s1, owner).subrange(0, log_of(s0, owner).len() as int) == log_of(
        s0,
        owner,
    ) by {
        match owner {
            LogOwner::Device(d) => {
                reveal(same_handle);
                assert(same_handle(s0.devices()[d as int].view(), s1.devices()[d as int].view()));
                assert(run_log(s1.devices()[d as int].view()) == run_log(
                    s0.devices()[d as int].view(),
                ));
            },
            LogOwner::Host(j) => {
                assert(s1.hosts()[j as int].log() == s0.hosts()[j as int].log());
            },
        }
        assert(log_of(s1, owner).subrange(0, log_of(s0, owner).len() as int) =~= log_of(s0, owner));
    }
}

/// Every placed event of every listed record is on a device or host of `s`, at a place inside its
/// log.
proof fn lemma_placed_in<'a, B: Backend>(s: Sides<B>, recs: Seq<InvocationSubmission<'a>>)
    requires
        submissions_logged(s, recs),
    ensures
        forall|p: int, i: int|
            0 <= p < recs.len() && 0 <= i < recs[p].placed.len() ==> owner_in(
                s,
                (#[trigger] recs[p].ws[i]).owner,
            ) && recs[p].placed[i].1 < log_of(s, recs[p].ws[i].owner).len(),
{
    assert forall|p: int, i: int|
        0 <= p < recs.len() && 0 <= i < recs[p].placed.len() implies owner_in(
        s,
        (#[trigger] recs[p].ws[i]).owner,
    ) && recs[p].placed[i].1 < log_of(s, recs[p].ws[i].owner).len() by {
        lemma_submission_logged(s, recs, p, i);
    }
}

/// A host read stays named when the logs grow and the list of records only gains items.
proof fn lemma_read_grows<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    recs0: Seq<InvocationSubmission<'a>>,
    recs1: Seq<InvocationSubmission<'a>>,
    x: LoggedHostRead,
)
    requires
        same_sides_logs_extended(s.0, s.1),
        recs0.is_prefix_of(recs1),
        read_listed(s.0, recs0, x),
        forall|p: int, i: int|
            0 <= p < recs0.len() && 0 <= i < recs0[p].placed.len() ==> owner_in(
                s.0,
                (#[trigger] recs0[p].ws[i]).owner,
            ) && recs0[p].placed[i].1 < log_of(s.0, recs0[p].ws[i].owner).len(),
    ensures
        read_listed(s.1, recs1, x),
{
    let (s0, s1) = s;
    reveal(read_listed);
    let (p, i) = choose|p: int, i: int|
        0 <= p < recs0.len() && 0 <= i < recs0[p].placed.len() && #[trigger] readback_of(
            s0,
            recs0[p],
            i,
            x,
        );
    lemma_grew_host(s0, s1, x.j, x.n as int);
    let rec = recs0[p];
    assert(recs1[p] == rec);
    lemma_grew_at(s0, s1, rec.ws[i].owner, rec.placed[i].1 as int);
    assert(readback_of(s1, recs1[p], i, x));
}

/// A held `Done` set stays named when the logs grow and the lists only gain items.
proof fn lemma_done_grows<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    recs0: Seq<InvocationSubmission<'a>>,
    recs1: Seq<InvocationSubmission<'a>>,
    reads0: Seq<LoggedHostRead>,
    reads1: Seq<LoggedHostRead>,
    ts: ISet<Know>,
)
    requires
        same_sides_logs_extended(s.0, s.1),
        recs0.is_prefix_of(recs1),
        reads0.is_prefix_of(reads1),
        reads_named(s.0, recs0, reads0),
        done_listed(s.0, recs0, reads0, ts),
        forall|p: int, i: int|
            0 <= p < recs0.len() && 0 <= i < recs0[p].placed.len() ==> owner_in(
                s.0,
                (#[trigger] recs0[p].ws[i]).owner,
            ) && recs0[p].placed[i].1 < log_of(s.0, recs0[p].ws[i].owner).len(),
    ensures
        done_listed(s.1, recs1, reads1, ts),
{
    let (s0, s1) = s;
    reveal(done_listed);
    if exists|p2: int, i2: int|
        0 <= p2 < recs0.len() && 0 <= i2 < recs0[p2].placed.len() && #[trigger] done_of_event(
            s0,
            recs0[p2],
            i2,
            ts,
        ) {
        let (p2, i2) = choose|p2: int, i2: int|
            0 <= p2 < recs0.len() && 0 <= i2 < recs0[p2].placed.len() && #[trigger] done_of_event(
                s0,
                recs0[p2],
                i2,
                ts,
            );
        let rec = recs0[p2];
        assert(recs1[p2] == rec);
        lemma_grew_at(s0, s1, rec.ws[i2].owner, rec.placed[i2].1 as int);
        assert(done_of_event(s1, recs1[p2], i2, ts));
    } else {
        let q = choose|q: int|
            0 <= q < reads0.len() && #[trigger] is_done_of_read(s0, reads0[q], ts);
        let x = reads0[q];
        reveal(reads_named);
        assert(read_listed(s0, recs0, x));
        reveal(read_listed);
        lemma_grew_host(s0, s1, x.j, x.n as int);
        assert(reads1[q] == x);
        assert(is_done_of_read(s1, reads1[q], ts));
    }
}

/// What one record's calls held stays named when the logs grow and the lists only gain items.
proof fn lemma_held_grows<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    recs0: Seq<InvocationSubmission<'a>>,
    recs1: Seq<InvocationSubmission<'a>>,
    reads0: Seq<LoggedHostRead>,
    reads1: Seq<LoggedHostRead>,
    x: InvocationSubmission<'a>,
)
    requires
        same_sides_logs_extended(s.0, s.1),
        recs0.is_prefix_of(recs1),
        reads0.is_prefix_of(reads1),
        reads_named(s.0, recs0, reads0),
        held_listed(s.0, recs0, reads0, x),
        forall|p: int, i: int|
            0 <= p < recs0.len() && 0 <= i < recs0[p].placed.len() ==> owner_in(
                s.0,
                (#[trigger] recs0[p].ws[i]).owner,
            ) && recs0[p].placed[i].1 < log_of(s.0, recs0[p].ws[i].owner).len(),
    ensures
        held_listed(s.1, recs1, reads1, x),
{
    reveal(held_listed);
    assert forall|i: int| 0 <= i < x.held.len() implies (#[trigger] x.held[i]).0.len() == 0
        && forall|t: int|
        0 <= t < x.held[i].1.len() ==> done_listed(
            s.1,
            recs1,
            reads1,
            #[trigger] x.held[i].1[t],
        ) by {
        assert forall|t: int| 0 <= t < x.held[i].1.len() implies done_listed(
            s.1,
            recs1,
            reads1,
            #[trigger] x.held[i].1[t],
        ) by {
            lemma_done_grows(s, recs0, recs1, reads0, reads1, x.held[i].1[t]);
        }
    }
}

/// The named facts of the list stay when the logs grow and the lists only gain items: every old
/// read and every old record is still named.
proof fn lemma_named_grows<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    recs0: Seq<InvocationSubmission<'a>>,
    recs1: Seq<InvocationSubmission<'a>>,
    reads0: Seq<LoggedHostRead>,
    reads1: Seq<LoggedHostRead>,
)
    requires
        same_sides_logs_extended(s.0, s.1),
        recs0.is_prefix_of(recs1),
        reads0.is_prefix_of(reads1),
        reads_named(s.0, recs0, reads0),
        held_named(s.0, recs0, reads0),
        forall|p: int, i: int|
            0 <= p < recs0.len() && 0 <= i < recs0[p].placed.len() ==> owner_in(
                s.0,
                (#[trigger] recs0[p].ws[i]).owner,
            ) && recs0[p].placed[i].1 < log_of(s.0, recs0[p].ws[i].owner).len(),
    ensures
        forall|q: int| 0 <= q < reads0.len() ==> #[trigger] read_listed(s.1, recs1, reads0[q]),
        forall|p: int|
            0 <= p < recs0.len() ==> #[trigger] held_listed(s.1, recs1, reads1, recs0[p]),
{
    assert forall|q: int| 0 <= q < reads0.len() implies #[trigger] read_listed(
        s.1,
        recs1,
        reads0[q],
    ) by {
        reveal(reads_named);
        assert(read_listed(s.0, recs0, reads0[q]));
        lemma_read_grows(s, recs0, recs1, reads0[q]);
    }
    assert forall|p: int| 0 <= p < recs0.len() implies #[trigger] held_listed(
        s.1,
        recs1,
        reads1,
        recs0[p],
    ) by {
        reveal(held_named);
        assert(held_listed(s.0, recs0, reads0, recs0[p]));
        lemma_held_grows(s, recs0, recs1, reads0, reads1, recs0[p]);
    }
}

/// A record that fits one state of the sides fits every state with the same devices and hosts.
proof fn lemma_works_fit_owners<'a, B: Backend>(
    ws: Seq<EventWork<'a>>,
    n: nat,
    s0: Sides<B>,
    s1: Sides<B>,
)
    requires
        works_fit(ws, n, s0),
        same_owners(s0, s1),
    ensures
        works_fit(ws, n, s1),
{
    reveal(same_handle);
    assert forall|d: int| 0 <= d < s0.devices().len() implies (
    #[trigger] s1.devices()[d]).view().host == s0.devices()[d].view().host
        && s1.devices()[d].view().device == s0.devices()[d].view().device by {
        assert(same_handle(s0.devices()[d].view(), s1.devices()[d].view()));
    }
}

/// Records that fit one state of the sides fit every state with the same devices and hosts.
proof fn lemma_records_fit_owners<'a, B: Backend>(
    recs: Seq<InvocationSubmission<'a>>,
    n: nat,
    s0: Sides<B>,
    s1: Sides<B>,
)
    requires
        records_fit(recs, n, s0),
        same_owners(s0, s1),
    ensures
        records_fit(recs, n, s1),
{
    assert forall|q: int| 0 <= q < recs.len() implies events_in_order(
        (#[trigger] recs[q]).k,
        recs[q].ws,
    ) && works_fit(recs[q].ws, n, s1) by {
        lemma_works_fit_owners(recs[q].ws, n, s0, s1);
    }
}

/// **A fresh session**: empty logs, an empty list.
pub proof fn lemma_listed_empty<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    d: Deployment,
)
    requires
        forall|owner: LogOwner| owner_in(s, owner) ==> #[trigger] log_of(s, owner).len() == 0,
    ensures
        listed(
            k,
            s,
            (
                Seq::<InvocationSubmission<'a>>::empty(),
                Seq::<LoggedHostRead>::empty(),
                Seq::<SubmittedInvocation>::empty(),
            ),
            d,
        ),
{
    reveal(listed);
    reveal(subs_fit);
    reveal(host_reads_logged);
    reveal(reads_named);
    reveal(held_named);
    reveal(all_but_last_placed);
    reveal(submissions_numbered);
    lemma_entries_placed_empty(k, s);
    lemma_reads_planned_empty(d, s, Seq::empty());
    lemma_submissions_logged_empty(s);
    lemma_submissions_held_empty(s);
}

/// **One record submitted**: its first `n` events were placed (all of them when the submit returned
/// Ok; a prefix, the entry in flight included, when it failed; none when it queued nothing), each
/// says what it holds, the devices and hosts stay the same, the run gained its step, and the record
/// before ran to its end.
pub proof fn lemma_listed_record<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    xs: (InvocationSubmission<'a>, SubmittedInvocation),
    n: int,
)
    requires
        listed(k, s.0, l, d),
        xs.1.args == frame_args(xs.0.frame) && xs.1.plan < d.plans.len(),
        placed_ok(s, xs.0.k, xs.0.ws, xs.0.placed, n),
        entries_match_events(
            k,
            (xs.0.k, xs.0.frame, xs.0.ws),
            s.1,
            xs.0.placed,
            (xs.0.held, xs.0.left),
        ),
        xs.0.held.len() == xs.0.placed.len(),
        host_done_held(s.1, xs.0.ws, xs.0.placed, xs.0.held),
        same_owners(s.0, s.1),
        xs.0.k == l.0.len(),
        events_in_order(xs.0.k, xs.0.ws),
        works_fit(xs.0.ws, k.1.len() as nat, s.0),
        last_record_placed(l.0),
        held_listed(s.1, l.0.push(xs.0), l.1, xs.0),
    ensures
        listed(k, s.1, (l.0.push(xs.0), l.1, l.2.push(xs.1)), d),
{
    let x = xs.0;
    let (recs, reads, subs) = l;
    let recs2 = recs.push(x);
    let subs2 = subs.push(xs.1);
    reveal(listed);
    reveal(subs_fit);
    lemma_grew_placed(s, x, n);
    lemma_placed_in(s.0, recs);
    assert(recs.is_prefix_of(recs2)) by {
        assert(recs2.subrange(0, recs.len() as int) =~= recs);
    }
    assert(reads.is_prefix_of(reads)) by {
        assert(reads.subrange(0, reads.len() as int) =~= reads);
    }
    lemma_reads_at_grows(s, reads);
    lemma_named_grows(s, recs, recs2, reads, reads);
    assert(subs.is_prefix_of(subs2)) by {
        assert(subs2.subrange(0, subs.len() as int) =~= subs);
    }
    lemma_reads_planned_grows(d, s, subs, subs2, reads);
    reveal(reads_named);
    reveal(held_named);
    assert forall|p: int| 0 <= p < recs2.len() implies #[trigger] held_listed(
        s.1,
        recs2,
        reads,
        recs2[p],
    ) by {
        if p < recs.len() {
            assert(recs2[p] == recs[p]);
        } else {
            assert(recs2[p] == x);
        }
    }
    assert forall|q: int| 0 <= q < subs2.len() implies (#[trigger] subs2[q]).args == frame_args(
        recs2[q].frame,
    ) && subs2[q].plan < d.plans.len() by {
        if q < subs.len() {
            assert(subs2[q] == subs[q] && recs2[q] == recs[q]);
        }
    }
    lemma_entries_placed_step(k, s, recs, reads, x, n);
    lemma_numbered_push(recs, x);
    assert forall|i: int| 0 <= i < x.placed.len() implies entry_stream(
        log_of(s.1, (#[trigger] x.placed[i]).0)[x.placed[i].1 as int],
    ) == Some(queue_of(s.1.uses_copy_stream(), x.ws[i].work)) by {
        reveal(entry_matches_event);
        assert(x.placed[i] == x.placed[i]);
    }
    lemma_submissions_logged_step(s, recs, x, n);
    lemma_submissions_held_step(s, recs, x, n);
    reveal(all_but_last_placed);
    assert forall|q: int| 0 <= q && q + 1 < recs2.len() implies (#[trigger] recs2[q]).placed.len()
        == recs2[q].ws.len() by {
        assert(recs2[q] == recs[q]);
        if q + 1 == recs.len() {
            assert(recs[q] == recs.last());
        }
    }
    lemma_records_fit_owners(recs, k.1.len() as nat, s.0, s.1);
    lemma_works_fit_owners(x.ws, k.1.len() as nat, s.0, s.1);
    assert forall|q: int| 0 <= q < recs2.len() implies events_in_order(
        (#[trigger] recs2[q]).k,
        recs2[q].ws,
    ) && works_fit(recs2[q].ws, k.1.len() as nat, s.1) by {
        if q < recs.len() {
            assert(recs2[q] == recs[q]);
        }
    }
}

/// **One host read**: host `x.j`'s log gained one entry, an `Op` of `x.at` with code `x.code`;
/// every other log, the devices and the hosts are as they were; the run's steps are the same.
pub proof fn lemma_listed_read<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    x: LoggedHostRead,
)
    requires
        listed(k, s.0, l, d),
        x.j < s.0.hosts().len(),
        x.n == s.0.hosts()[x.j as int].log().len(),
        same_owners(s.0, s.1),
        s.1.devices() == s.0.devices(),
        s.1.hosts()[x.j as int].log() == s.0.hosts()[x.j as int].log().push(
            s.1.hosts()[x.j as int].log().last(),
        ),
        s.1.hosts()[x.j as int].log().last() is Op,
        s.1.hosts()[x.j as int].log().last()->Op_at == x.at,
        s.1.hosts()[x.j as int].log().last()->Op_sent == read_sent(x.code),
        forall|j: int|
            0 <= j < s.0.hosts().len() && j != x.j ==> #[trigger] s.1.hosts()[j] == s.0.hosts()[j],
        read_listed(s.1, l.0, x),
        read_planned(d, s.1, l.2, x),
    ensures
        listed(k, s.1, (l.0, l.1.push(x), l.2), d),
{
    let (recs, reads, subs) = l;
    let reads2 = reads.push(x);
    reveal(listed);
    lemma_grew_read(s, x.j);
    lemma_placed_in(s.0, recs);
    assert(recs.is_prefix_of(recs)) by {
        assert(recs.subrange(0, recs.len() as int) =~= recs);
    }
    assert(reads.is_prefix_of(reads2)) by {
        assert(reads2.subrange(0, reads.len() as int) =~= reads);
    }
    lemma_reads_at_grows(s, reads);
    assert(host_reads_logged(s.1, reads2)) by {
        reveal(host_reads_logged);
    }
    lemma_named_grows(s, recs, recs, reads, reads2);
    lemma_reads_planned_same(d, s, subs, reads);
    lemma_reads_planned_push(d, s.1, subs, reads, x);
    reveal(reads_named);
    reveal(held_named);
    assert forall|q: int| 0 <= q < reads2.len() implies #[trigger] read_listed(
        s.1,
        recs,
        reads2[q],
    ) by {
        if q < reads.len() {
            assert(reads2[q] == reads[q]);
        } else {
            assert(reads2[q] == x);
        }
    }
    lemma_entries_placed_read(k, s, recs, reads, x);
    lemma_submissions_logged_read(s, recs, x.j);
    lemma_submissions_held_read(s, recs, x.j);
    lemma_records_fit_owners(recs, k.1.len() as nat, s.0, s.1);
}

/// **A call that moved no log** (one that queued nothing, an observe, a release): the list stays.
pub proof fn lemma_listed_same<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
)
    requires
        listed(k, s.0, l, d),
        same_owners(s.0, s.1),
        logs_kept(s.0, s.1),
    ensures
        listed(k, s.1, l, d),
{
    reveal(listed);
    lemma_grew_same(s.0, s.1);
    lemma_placed_in(s.0, l.0);
    assert(l.0.is_prefix_of(l.0)) by {
        assert(l.0.subrange(0, l.0.len() as int) =~= l.0);
    }
    assert(l.1.is_prefix_of(l.1)) by {
        assert(l.1.subrange(0, l.1.len() as int) =~= l.1);
    }
    lemma_reads_at_grows(s, l.1);
    lemma_named_grows(s, l.0, l.0, l.1, l.1);
    lemma_reads_planned_same(d, s, l.2, l.1);
    reveal(reads_named);
    reveal(held_named);
    lemma_entries_placed_same(k, s.0, s.1, l.0, l.1);
    lemma_submissions_logged_same(s.0, s.1, l.0);
    lemma_submissions_held_same(s.0, s.1, l.0);
    lemma_records_fit_owners(l.0, k.1.len() as nat, s.0, s.1);
}

/// **One empty `Saw`** (the session's ghost entry that a device's or a host's last call finished):
/// log `owner` gained a `Saw` that lists nothing and knows only `Done`s of earlier entries of that
/// log; every other log is as it was, and the devices and hosts are the same.
pub proof fn lemma_listed_saw<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    owner: LogOwner,
)
    requires
        listed(k, s.0, l, d),
        same_owners(s.0, s.1),
        owner_in(s.0, owner),
        log_of(s.1, owner) == log_of(s.0, owner).push(log_of(s.1, owner).last()),
        forall|r2: LogOwner| #[trigger]
            owner_in(s.0, r2) && r2 != owner ==> log_of(s.1, r2) == log_of(s.0, r2),
        empty_saw(s.1, owner, log_of(s.0, owner).len() as int),
    ensures
        listed(k, s.1, l, d),
{
    reveal(listed);
    lemma_grew_one(s.0, s.1, owner);
    lemma_placed_in(s.0, l.0);
    assert(l.0.is_prefix_of(l.0)) by {
        assert(l.0.subrange(0, l.0.len() as int) =~= l.0);
    }
    assert(l.1.is_prefix_of(l.1)) by {
        assert(l.1.subrange(0, l.1.len() as int) =~= l.1);
    }
    lemma_reads_at_grows(s, l.1);
    lemma_named_grows(s, l.0, l.0, l.1, l.1);
    lemma_reads_planned_same(d, s, l.2, l.1);
    reveal(reads_named);
    reveal(held_named);
    lemma_entries_placed_saw(k, s, l.0, l.1, owner);
    lemma_submissions_logged_saw(s, l.0, owner);
    lemma_submissions_held_saw(s, l.0, owner);
    lemma_records_fit_owners(l.0, k.1.len() as nat, s.0, s.1);
}

/// **What `log_of`, `owner_in` and `owner_id` are**, in open terms for a caller outside the record
/// module.
pub proof fn lemma_log_of_owners<B: Backend>(s: Sides<B>)
    ensures
        forall|d: usize|
            d < s.devices().len() ==> #[trigger] owner_in(s, LogOwner::Device(d)) && log_of(
                s,
                LogOwner::Device(d),
            ) == run_log(s.devices()[d as int].view()) && owner_id(s, LogOwner::Device(d))
                == s.devices()[d as int].view().device,
        forall|j: usize|
            j < s.hosts().len() ==> #[trigger] owner_in(s, LogOwner::Host(j)) && log_of(
                s,
                LogOwner::Host(j),
            ) == s.hosts()[j as int].log() && owner_id(s, LogOwner::Host(j))
                == s.hosts()[j as int].host(),
{
}

/// **The run's steps one to one with the list give `records_done`** (row 32's premise): every
/// record but the last of the run placed all its events.
pub proof fn lemma_listed_done<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    r: Run,
)
    requires
        listed(k, s, l, d),
        l.0.len() == r.invocations.len(),
    ensures
        records_done(r, l.0),
{
    reveal(listed);
    reveal(all_but_last_placed);
    reveal(records_done);
}

/// **What the list says of its entries and of each work list**, for a reader outside this module:
/// every log entry is one of the list's (`entries_placed`), and every record's events are in
/// submission order.
pub proof fn lemma_listed_entries<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
)
    requires
        listed(k, s, l, d),
    ensures
        entries_placed(k, s, l.0, l.1),
        forall|q: int| 0 <= q < l.0.len() ==> events_in_order((#[trigger] l.0[q]).k, l.0[q].ws),
{
    reveal(listed);
}

/// **Where item `i` of the listed record `q` runs**, for a reader outside this module: a host unit
/// on the host of its source and of the device whose slot it fills, every other item on a device;
/// an upload comes after its fill, a host unit; a readback's outbox is as long as its source.
pub proof fn lemma_listed_item<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    q: int,
    i: int,
)
    requires
        listed(k, s, l, d),
        0 <= q < l.0.len(),
        0 <= i < l.0[q].ws.len(),
    ensures
        match l.0[q].ws[i].work {
            Doing::Host { dev, from, .. } => l.0[q].ws[i].owner matches LogOwner::Host(j) && j
                < s.hosts().len() && from.range().device() == s.hosts()[j as int].host() && dev
                < s.devices().len() && s.devices()[dev as int].view().host
                == s.hosts()[j as int].host(),
            Doing::Upload { fill, .. } => l.0[q].ws[i].owner matches LogOwner::Device(x) && x
                < s.devices().len() && fill < i && l.0[q].ws[fill as int].work is Host && ref_lt(
                occurrence(l.0[q].k, l.0[q].ws[fill as int]),
                occurrence(l.0[q].k, l.0[q].ws[i]),
            ),
            Doing::Read { src, dst } => l.0[q].ws[i].owner matches LogOwner::Device(x) && x
                < s.devices().len() && dst.len() == src.len(),
            _ => l.0[q].ws[i].owner matches LogOwner::Device(x) && x < s.devices().len(),
        },
{
    reveal(listed);
    let (n, ws) = (l.0[q].k, l.0[q].ws);
    assert(works_fit(ws, k.1.len() as nat, s) && events_in_order(n, ws));
    if let Doing::Upload { fill, .. } = ws[i].work {
        // The fill is on a host, so its place before the upload means that its occurrence is
        // earlier.
        assert(ws[fill as int].work is Host && ws[fill as int].owner is Host);
        assert(ref_lt(occurrence(n, ws[fill as int]), occurrence(n, ws[i])));
    }
}

} // verus!
