//! **What the host units of a record ran**, in open terms for the path, since
//! `host_units_ran_from`, `placed_ok` and `works_fit` are closed. It also holds of a submission
//! that failed half way, as far as its events were placed.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports))]
use super::*;
#[cfg(verus_keep_ghost)]
use super::kept::{lemma_logged_entry, lemma_new_entry_placed};
#[cfg(verus_keep_ghost)]
use super::listed::{lemma_listed_entries, reads_named};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::logged;

verus! {

/// Event `i` of record `x`, a host unit that was placed, is on its host's log and in the list of
/// what that host ran: the unit that its item names, with as many bytes left as its slot has.
#[verifier::opaque]
pub open spec fn placed_unit<'a, B: Backend>(
    s: Sides<B>,
    x: InvocationSubmission<'a>,
    i: int,
) -> bool {
    let (j, n) = (x.placed[i].0->Host_0 as int, x.placed[i].1 as int);
    &&& x.placed[i].0 is Host && x.placed[i].0 == x.ws[i].owner && j < s.hosts().len() && n
        < s.hosts()[j].log().len()
    &&& s.hosts()[j].ran().len() == s.hosts()[j].log().len() && entry_has(
        s.hosts()[j].log()[n],
        occurrence(x.k, x.ws[i]),
    )
    &&& x.left.get(i).len() == x.ws[i].work->Host_dst.len()
    &&& s.hosts()[j].ran()[n] == (HostWorkEntry::Unit {
        src: x.ws[i].work->Host_from.range()@,
        from: x.ws[i].work->Host_from@,
        dst: x.ws[i].work->Host_dst@,
        after: x.left.get(i),
    })
}

/// **What each host unit of a record ran, and that nothing else ran**: of the `n` events that were
/// placed, each host unit is where the record says (`placed_unit`); every host's record of what ran
/// only grew; and each new entry of it is such a unit.
pub proof fn lemma_units_ran<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    x: InvocationSubmission<'a>,
    n: int,
)
    requires
        s.0.inv() && s.1.inv() && same_owners(s.0, s.1),
        placed_ok(s, x.k, x.ws, x.placed, n) && works_fit(x.ws, k.1.len(), s.0),
        entries_match_events(k, (x.k, x.frame, x.ws), s.1, x.placed, (x.held, x.left)),
        host_units_ran_from::<B>(s.0, s.1, x.ws, x.placed, x.left),
    ensures
        x.placed.len() == n && n <= x.ws.len() && x.left.len() == n,
        s.1.hosts().len() == s.0.hosts().len(),
        forall|j: int|
            0 <= j < s.0.hosts().len() ==> (#[trigger] s.0.hosts()[j]).ran().is_prefix_of(
                s.1.hosts()[j].ran(),
            ),
        forall|i: int| 0 <= i < n && x.ws[i].work is Host ==> #[trigger] placed_unit(s.1, x, i),
        forall|j: int, p: int|
            0 <= j < s.0.hosts().len() && s.0.hosts()[j].ran().len() <= p
                < s.1.hosts()[j].ran().len() ==> (#[trigger] s.1.hosts()[j].ran()[p]) is Unit
                && exists|i: int|
                0 <= i < n && x.ws[i].work is Host && #[trigger] x.placed[i] == (
                    LogOwner::Host(j as usize),
                    p as nat,
                ),
{
    let (s0, s1) = s;
    s0.lemma_counts();
    s0.lemma_ran_lens();
    s1.lemma_ran_lens();
    assert forall|i: int| 0 <= i < n && x.ws[i].work is Host implies #[trigger] placed_unit(
        s1,
        x,
        i,
    ) by {
        let (j, m) = (x.placed[i].0->Host_0 as int, x.placed[i].1 as int);
        assert(x.placed[i].0 == x.ws[i].owner);
        s1.lemma_owner_filled(j, m);
        reveal(placed_unit);
    }
    assert forall|j: int, p: int|
        0 <= j < s0.hosts().len() && s0.hosts()[j].ran().len() <= p
            < s1.hosts()[j].ran().len() implies (#[trigger] s1.hosts()[j].ran()[p]) is Unit
        && exists|i: int|
        0 <= i < n && x.ws[i].work is Host && #[trigger] x.placed[i] == (
            LogOwner::Host(j as usize),
            p as nat,
        ) by {
        let owner = LogOwner::Host(j as usize);
        lemma_new_entry_placed(s, x.k, x.ws, x.placed, owner, p as nat, n);
        let i = choose|i: int| 0 <= i < n && #[trigger] x.placed[i] == (owner, p as nat);
        assert(x.ws[i].owner == owner);
        assert(x.ws[i].work is Host);
        assert(placed_unit(s1, x, i));
        reveal(placed_unit);
    }
}

/// A new entry of a host is that of an earlier unit, not of unit `i`, which was not placed.
proof fn lemma_new_entry_other<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    x: InvocationSubmission<'a>,
    n: int,
    i: int,
    m: int,
)
    requires
        placed_ok(s, x.k, x.ws, x.placed, n) && events_in_order(x.k, x.ws),
        entries_match_events(k, (x.k, x.frame, x.ws), s.1, x.placed, (x.held, x.left)),
        n <= i < x.ws.len() && x.ws[i].owner is Host && owner_in(s.0, x.ws[i].owner),
        log_of(s.0, x.ws[i].owner).len() <= m < log_of(s.1, x.ws[i].owner).len(),
    ensures
        !entry_has(log_of(s.1, x.ws[i].owner)[m], occurrence(x.k, x.ws[i])),
{
    let owner = x.ws[i].owner;
    lemma_new_entry_placed(s, x.k, x.ws, x.placed, owner, m as nat, n);
    let j = choose|j: int| 0 <= j < n && #[trigger] x.placed[j] == (owner, m as nat);
    lemma_host_entry_one(k, s.1, x, j);
    assert(ref_lt(occurrence(x.k, x.ws[j]), occurrence(x.k, x.ws[i])));
    reveal(entry_has);
}

/// **A host unit that was not placed is on no log**: the submission stopped before it, and the logs
/// before the record held nothing of the record's number.
pub proof fn lemma_unit_not_placed<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    x: InvocationSubmission<'a>,
    n: int,
    i: int,
)
    requires
        s.0.inv() && s.1.inv() && same_owners(s.0, s.1),
        placed_ok(s, x.k, x.ws, x.placed, n) && works_fit(x.ws, k.1.len(), s.0) && events_in_order(
            x.k,
            x.ws,
        ),
        entries_match_events(k, (x.k, x.frame, x.ws), s.1, x.placed, (x.held, x.left)),
        n <= i < x.ws.len() && x.ws[i].work is Host,
        forall|m: int|
            !#[trigger] logged(
                s.0.logs(),
                owner_id(s.0, x.ws[i].owner),
                m,
                occurrence(x.k, x.ws[i]),
            ),
    ensures
        forall|m: int|
            !#[trigger] logged(
                s.1.logs(),
                owner_id(s.0, x.ws[i].owner),
                m,
                occurrence(x.k, x.ws[i]),
            ),
{
    let (s0, s1) = s;
    let (owner, e) = (x.ws[i].owner, occurrence(x.k, x.ws[i]));
    let j = owner->Host_0 as int;
    let h = owner_id(s0, owner);
    assert(owner is Host && j < s0.hosts().len() && owner == LogOwner::Host(j as usize));
    s0.lemma_logs_are_logs(s0.logs());
    s1.lemma_logs_are_logs(s1.logs());
    assert(s0.logs()[h] == s0.hosts()[j].log() && s0.logs().contains_key(h) && s1.logs()[h]
        == s1.hosts()[j].log()) by {
        reveal(Sides::logs_are);
        assert(s1.hosts()[j].host() == s0.hosts()[j].host());
    }
    lemma_grew_placed(s0, s1, x.k, x.ws, x.placed, n);
    assert(s0.hosts()[j].log().is_prefix_of(s1.hosts()[j].log())) by {
        reveal(grew);
    }
    assert forall|m: int| !#[trigger] logged(s1.logs(), h, m, e) by {
        if logged(s1.logs(), h, m, e) {
            let (l0, l1) = (s0.hosts()[j].log(), s1.hosts()[j].log());
            assert(l0.is_prefix_of(l1));
            if m < l0.len() {
                assert(l1.subrange(0, l0.len() as int)[m] == l1[m]);
                assert(logged(s0.logs(), h, m, e));
            } else {
                lemma_new_entry_other(k, s, x, n, i, m);
            }
        }
    }
}

/// A placed host unit's entry is an `Op`, which holds its occurrence alone: a replay is a device's.
proof fn lemma_host_entry_one<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s1: Sides<B>,
    x: InvocationSubmission<'a>,
    i: int,
)
    requires
        entries_match_events(k, (x.k, x.frame, x.ws), s1, x.placed, (x.held, x.left)),
        0 <= i < x.placed.len() && x.placed[i].0 == x.ws[i].owner && x.ws[i].owner is Host,
    ensures
        log_of(s1, x.ws[i].owner)[x.placed[i].1 as int] is Op,
        log_of(s1, x.ws[i].owner)[x.placed[i].1 as int]->Op_at == occurrence(x.k, x.ws[i]),
{
    let rec = (x.k, x.frame, x.ws);
    let s = log_of(s1, x.placed[i].0)[x.placed[i].1 as int];
    assert(entry_has(s, occurrence(x.k, x.ws[i]))) by {
        reveal(entry_matches_event);
    }
    reveal(entry_has);
    if s is Replay {
        reveal(replay_covers_event);
        let fr = choose|fr: (int, Seq<RunEvent>, ISet<(int, int)>)|
            run_of_record(rec, fr.0, fr.1, owner_id(s1, x.ws[i].owner)) && fr.0 <= i < fr.0
                + fr.1.len() && #[trigger] replay_of(
                rec,
                fr,
                s,
                captures_of(s1, x.placed[i].0),
                x.held,
            );
        let (first, run) = (fr.0, fr.1);
        reveal(run_of_record);
        let q = i - first;
        assert(run[q].ix.len() >= 0);
        assert(rec.2[first + q].owner is Device);
    }
}

/// **A session that submitted no record has no event on a log.**
pub proof fn lemma_no_record_no_event<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    x: DeviceId,
    m: int,
    e: EventRef,
)
    requires
        s.inv() && listed(k, s, l, d) && l.0.len() == 0,
    ensures
        !logged(s.logs(), x, m, e),
{
    if logged(s.logs(), x, m, e) {
        s.lemma_logs_are_logs(s.logs());
        s.lemma_counts();
        lemma_listed_entries(k, s, l, d);
        let owner = if exists|t: int|
            0 <= t < s.devices().len() && #[trigger] s.devices()[t].view().device == x {
            LogOwner::Device(
                (choose|t: int|
                    0 <= t < s.devices().len() && #[trigger] s.devices()[t].view().device
                        == x) as usize,
            )
        } else {
            LogOwner::Host(
                (choose|t: int|
                    0 <= t < s.hosts().len() && #[trigger] s.hosts()[t].host() == x) as usize,
            )
        };
        assert(owner_in(s, owner) && log_of(s, owner) == s.logs()[x]) by {
            reveal(Sides::logs_are);
        }
        lemma_logged_entry(k, s, l.0, l.1, owner, m);
        if l.1.len() > 0 {
            reveal(listed);
            reveal(reads_named);
            assert(read_listed(s, l.0, l.1[0]));
            reveal(read_listed);
        }
        let entry = log_of(s, owner)[m];
        assert(entry_has(entry, e));
        assert(entry is Saw);
        reveal(entry_has);
    }
}

} // verus!
