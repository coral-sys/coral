//! The steps of a record's loop: what an earlier event's entry, ticket and evidence keep while
//! later events run, and that the devices and hosts, the fit of the events and their readiness stay
//! along the record (`submit_record` reads them).
use super::*;

verus! {

/// No log moved after the first `i` events were placed: they are still placed.
pub(super) proof fn lemma_placed_kept<B: Backend>(
    s: (Sides<B>, Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    i: int,
)
    requires
        placed_ok((s.0, s.1), k, ws, placed, i),
        logs_kept(s.1, s.2),
    ensures
        placed_ok((s.0, s.2), k, ws, placed, i),
{
    assert forall|owner: LogOwner| #[trigger] owner_in(s.0, owner) implies log_of(s.2, owner)
        == log_of(s.1, owner) by {
        match owner {
            LogOwner::Device(d) => {
                assert(run_log(s.2.devices()[d as int].view()) == run_log(
                    s.1.devices()[d as int].view(),
                ));
            },
            LogOwner::Host(j) => {
                assert(s.2.hosts()[j as int].log() == s.1.hosts()[j as int].log());
            },
        }
    }
    assert forall|d: int| 0 <= d < s.0.devices().len() implies #[trigger] grew_by(
        (s.0, s.2),
        LogOwner::Device(d as usize),
        placed,
        i,
    ) by {
        assert(grew_by((s.0, s.1), LogOwner::Device(d as usize), placed, i));
        assert(owner_in(s.0, LogOwner::Device(d as usize)));
    }
    assert forall|j: int| 0 <= j < s.0.hosts().len() implies #[trigger] grew_by(
        (s.0, s.2),
        LogOwner::Host(j as usize),
        placed,
        i,
    ) by {
        assert(grew_by((s.0, s.1), LogOwner::Host(j as usize), placed, i));
        assert(owner_in(s.0, LogOwner::Host(j as usize)));
    }
}

/// What an entry says does not depend on what a later event leaves: `entry_matches_event` reads
/// `left` only below its own length.
pub(super) proof fn lemma_entry_says_left<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    i: int,
    who: (SessionId, DeviceId, bool),
    e: Submission,
    h: (Seq<ISet<Know>>, Seq<ISet<Know>>),
    lb: (SlotBytesLeft, Seq<u8>),
)
    requires
        0 <= i,
        entry_matches_event(k, rec, i, who, e, h, lb.0),
    ensures
        entry_matches_event(k, rec, i, who, e, h, lb.0.push(lb.1)),
{
    reveal(entry_matches_event);
    let (left, b) = lb;
    left.lemma_push(b);
    let w = rec.2[i];
    match w.work {
        Doing::Upload { fill, .. } => {
            let f = fill as int;
            if 0 <= f < left.len() {
                assert(left.push(b).get(f) == left.get(f));
            }
        },
        Doing::Host { unit, from, dst, .. } => {
            if e is Op && i < left.len() && unit < k.1.len() {
                assert(left.push(b).get(i) == left.get(i));
                let sv = choose|sv: SlotView|
                    sv.range == dst && sv.bytes == left.get(i) && #[trigger] k.0.runs(
                        k.1[unit as int],
                        from@,
                        from.range(),
                        sv,
                    );
                assert(sv.range == dst && sv.bytes == left.push(b).get(i) && k.0.runs(
                    k.1[unit as int],
                    from@,
                    from.range(),
                    sv,
                ));
            }
        },
        _ => {},
    }
}

/// Devices and hosts keep their ids along a record.
pub(super) proof fn lemma_owner_id_same<B: Backend>(s0: Sides<B>, s1: Sides<B>, owner: LogOwner)
    requires
        same_owners(s0, s1),
        owner_in(s0, owner),
    ensures
        owner_id(s1, owner) == owner_id(s0, owner),
{
    reveal(same_handle);
    match owner {
        LogOwner::Device(d) => {
            assert(same_handle(s0.devices()[d as int].view(), s1.devices()[d as int].view()));
        },
        LogOwner::Host(j) => {
            assert(s1.hosts()[j as int].host() == s0.hosts()[j as int].host());
        },
    }
}

/// A `Done` at `s0` of an entry at or after `placed[j]` in the log of event `j` is one at `s1` too.
pub(super) proof fn lemma_done_moves<B: Backend>(
    s: (Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    j: int,
    q: int,
    t: ISet<Know>,
)
    requires
        step_frame(s, ws, placed),
        0 <= j < placed.len(),
        placed[j].1 <= q < log_of(s.0, ws[j].owner).len(),
        t == entry_dones(s.0.sid(), owner_id(s.0, ws[j].owner), log_of(s.0, ws[j].owner)[q]),
    ensures
        placed[j].1 <= q < log_of(s.1, ws[j].owner).len(),
        t == entry_dones(s.1.sid(), owner_id(s.1, ws[j].owner), log_of(s.1, ws[j].owner)[q]),
{
    let rj = ws[j].owner;
    assert(owner_in(s.0, placed[j].0) && placed[j].0 == rj);
    lemma_log_grows(s, ws[placed.len() as int].owner, rj);
    assert(log_of(s.1, rj)[q] == log_of(s.0, rj)[q]);
}

/// **One more event, host_done_held and seen_latest kept**: a device event holds `seen` (the latest
/// host unit's `Done`); a host event's `Done` becomes `seen`; the logs only grow, so the earlier
/// pairs stay.
pub(super) proof fn lemma_host_done_push<B: Backend>(
    s: (Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    held: Seq<(Seq<ISet<Know>>, Seq<ISet<Know>>)>,
    seen: (Option<SeenEnd>, Option<SeenEnd>),
    h: (Seq<ISet<Know>>, Seq<ISet<Know>>),
)
    requires
        held.len() == placed.len(),
        step_frame(s, ws, placed),
        host_done_held(s.0, ws, placed, held),
        seen_latest(s.0, ws, placed, placed.len() as int, seen.0),
        ws[placed.len() as int].owner is Device ==> !(ws[placed.len() as int].work is Host),
        ws[placed.len() as int].work is Host ==> (seen.1 matches Some(dn) && dn.tokens()
            == entry_dones(
            s.1.sid(),
            owner_id(s.1, ws[placed.len() as int].owner),
            log_of(s.1, ws[placed.len() as int].owner).last(),
        )),
        !(ws[placed.len() as int].work is Host) ==> seen.1 == seen.0 && (seen.0 matches Some(dn)
            ==> exists|t: int| 0 <= t < h.1.len() && h.1[t] == dn.tokens()),
    ensures
        host_done_held(
            s.1,
            ws,
            placed.push(
                (ws[placed.len() as int].owner, log_of(s.0, ws[placed.len() as int].owner).len()),
            ),
            held.push(h),
        ),
        seen_latest(
            s.1,
            ws,
            placed.push(
                (ws[placed.len() as int].owner, log_of(s.0, ws[placed.len() as int].owner).len()),
            ),
            placed.len() as int + 1,
            seen.1,
        ),
{
    lemma_host_done_pairs(s, ws, placed, held, seen, h);
    lemma_seen_moves(s, ws, placed, seen);
}

/// `host_done_held` from its pairs.
pub(super) proof fn lemma_host_done_intro<B: Backend>(
    s1: Sides<B>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    held: Seq<(Seq<ISet<Know>>, Seq<ISet<Know>>)>,
)
    requires
        forall|i: int, j: int|
            #![trigger held[i], ws[j]]
            0 <= j < i < held.len() && ws[i].owner is Device && ws[j].work is Host
                && no_host_between(ws, j, i) ==> done_pair(s1, ws, placed, held, i, j),
    ensures
        host_done_held(s1, ws, placed, held),
{
    if !host_done_held(s1, ws, placed, held) {
        let (i, j) = choose|i: int, j: int|
            !(0 <= j < i < held.len() && ws[i].owner is Device && ws[j].work is Host && (forall|
                j2: int,
            |
                j < j2 < i ==> !(#[trigger] ws[j2].work is Host)) ==> exists|t: int, n: int|
                #![trigger held[i].1[t], log_of(s1, ws[j].owner)[n]]
                0 <= t < held[i].1.len() && placed[j].1 <= n < log_of(s1, ws[j].owner).len()
                    && held[i].1[t] == entry_dones(
                    s1.sid(),
                    owner_id(s1, ws[j].owner),
                    log_of(s1, ws[j].owner)[n],
                ));
        assert(no_host_between(ws, j, i));
        assert(held[i] == held[i] && ws[j] == ws[j]);
        assert(done_pair(s1, ws, placed, held, i, j));
        let (t, n) = choose|t: int, n: int|
            #![trigger held[i].1[t], log_of(s1, ws[j].owner)[n]]
            0 <= t < held[i].1.len() && placed[j].1 <= n < log_of(s1, ws[j].owner).len()
                && held[i].1[t] == entry_dones(
                s1.sid(),
                owner_id(s1, ws[j].owner),
                log_of(s1, ws[j].owner)[n],
            );
        assert(false);
    }
}

/// One pair `(i, j)` after the step: device event `i` holds a `Done` of host unit `j`'s entry or a
/// later one.
pub(super) proof fn lemma_host_done_pair<B: Backend>(
    s: (Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    held: Seq<(Seq<ISet<Know>>, Seq<ISet<Know>>)>,
    seen: (Option<SeenEnd>, Option<SeenEnd>),
    h: (Seq<ISet<Know>>, Seq<ISet<Know>>),
    ij: (int, int),
)
    requires
        held.len() == placed.len(),
        step_frame(s, ws, placed),
        host_done_held(s.0, ws, placed, held),
        seen_latest(s.0, ws, placed, placed.len() as int, seen.0),
        ws[placed.len() as int].owner is Device ==> !(ws[placed.len() as int].work is Host),
        !(ws[placed.len() as int].work is Host) ==> seen.1 == seen.0 && (seen.0 matches Some(dn)
            ==> exists|t: int| 0 <= t < h.1.len() && h.1[t] == dn.tokens()),
        0 <= ij.1 < ij.0 < placed.len() + 1,
        ws[ij.0].owner is Device && ws[ij.1].work is Host && no_host_between(ws, ij.1, ij.0),
    ensures
        done_pair(
            s.1,
            ws,
            placed.push(
                (ws[placed.len() as int].owner, log_of(s.0, ws[placed.len() as int].owner).len()),
            ),
            held.push(h),
            ij.0,
            ij.1,
        ),
{
    let (s0, s1) = s;
    let (i, j) = ij;
    let n = placed.len() as int;
    let x = (ws[n].owner, log_of(s0, ws[n].owner).len());
    let p2 = placed.push(x);
    let h2 = held.push(h);
    assert(p2[j] == placed[j]);
    if i < n {
        assert(h2[i] == held[i]);
        assert(held[i] == held[i] && ws[j] == ws[j]);
        assert(forall|j2: int| j < j2 < i ==> !(#[trigger] ws[j2].work is Host));
        let (t, q) = choose|t: int, q: int|
            #![trigger held[i].1[t], log_of(s0, ws[j].owner)[q]]
            0 <= t < held[i].1.len() && placed[j].1 <= q < log_of(s0, ws[j].owner).len()
                && held[i].1[t] == entry_dones(
                s0.sid(),
                owner_id(s0, ws[j].owner),
                log_of(s0, ws[j].owner)[q],
            );
        lemma_done_moves(s, ws, placed, j, q, held[i].1[t]);
        assert(h2[i].1[t] == held[i].1[t]);
    } else {
        assert(ws[j] == ws[j]);
        assert(forall|j2: int| j < j2 < n ==> !(#[trigger] ws[j2].work is Host));
        let dn = seen.0->Some_0;
        let q = choose|q: int|
            #![trigger log_of(s0, ws[j].owner)[q]]
            placed[j].1 <= q < log_of(s0, ws[j].owner).len() && dn.tokens() == entry_dones(
                s0.sid(),
                owner_id(s0, ws[j].owner),
                log_of(s0, ws[j].owner)[q],
            );
        let t = choose|t: int| 0 <= t < h.1.len() && h.1[t] == dn.tokens();
        assert(h2[i] == h);
        lemma_done_moves(s, ws, placed, j, q, dn.tokens());
        assert(h2[i].1[t] == dn.tokens());
    }
}

/// The pairs half of `lemma_host_done_push`, by contradiction on one pair.
pub(super) proof fn lemma_host_done_pairs<B: Backend>(
    s: (Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    held: Seq<(Seq<ISet<Know>>, Seq<ISet<Know>>)>,
    seen: (Option<SeenEnd>, Option<SeenEnd>),
    h: (Seq<ISet<Know>>, Seq<ISet<Know>>),
)
    requires
        held.len() == placed.len(),
        step_frame(s, ws, placed),
        host_done_held(s.0, ws, placed, held),
        seen_latest(s.0, ws, placed, placed.len() as int, seen.0),
        ws[placed.len() as int].owner is Device ==> !(ws[placed.len() as int].work is Host),
        !(ws[placed.len() as int].work is Host) ==> seen.1 == seen.0 && (seen.0 matches Some(dn)
            ==> exists|t: int| 0 <= t < h.1.len() && h.1[t] == dn.tokens()),
    ensures
        host_done_held(
            s.1,
            ws,
            placed.push(
                (ws[placed.len() as int].owner, log_of(s.0, ws[placed.len() as int].owner).len()),
            ),
            held.push(h),
        ),
{
    let (s0, s1) = s;
    let n = placed.len() as int;
    let p2 = placed.push((ws[n].owner, log_of(s0, ws[n].owner).len()));
    let h2 = held.push(h);
    if !host_done_held(s1, ws, p2, h2) {
        let (i, j) = choose|i: int, j: int|
            !(0 <= j < i < h2.len() && ws[i].owner is Device && ws[j].work is Host && (forall|
                j2: int,
            |
                j < j2 < i ==> !(#[trigger] ws[j2].work is Host)) ==> exists|t: int, q: int|
                #![trigger h2[i].1[t], log_of(s1, ws[j].owner)[q]]
                0 <= t < h2[i].1.len() && p2[j].1 <= q < log_of(s1, ws[j].owner).len() && h2[i].1[t]
                    == entry_dones(
                    s1.sid(),
                    owner_id(s1, ws[j].owner),
                    log_of(s1, ws[j].owner)[q],
                ));
        assert(no_host_between(ws, j, i));
        lemma_host_done_pair(s, ws, placed, held, seen, h, (i, j));
        assert(h2[i] == h2[i] && ws[j] == ws[j]);
        let (t, q) = choose|t: int, q: int|
            #![trigger h2[i].1[t], log_of(s1, ws[j].owner)[q]]
            0 <= t < h2[i].1.len() && p2[j].1 <= q < log_of(s1, ws[j].owner).len() && h2[i].1[t]
                == entry_dones(s1.sid(), owner_id(s1, ws[j].owner), log_of(s1, ws[j].owner)[q]);
        assert(false);
    }
}

/// The half of `lemma_host_done_push` about `seen`.
pub(super) proof fn lemma_seen_moves<B: Backend>(
    s: (Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    seen: (Option<SeenEnd>, Option<SeenEnd>),
)
    requires
        step_frame(s, ws, placed),
        seen_latest(s.0, ws, placed, placed.len() as int, seen.0),
        ws[placed.len() as int].work is Host ==> (seen.1 matches Some(dn) && dn.tokens()
            == entry_dones(
            s.1.sid(),
            owner_id(s.1, ws[placed.len() as int].owner),
            log_of(s.1, ws[placed.len() as int].owner).last(),
        )),
        !(ws[placed.len() as int].work is Host) ==> seen.1 == seen.0,
    ensures
        seen_latest(
            s.1,
            ws,
            placed.push(
                (ws[placed.len() as int].owner, log_of(s.0, ws[placed.len() as int].owner).len()),
            ),
            placed.len() as int + 1,
            seen.1,
        ),
{
    let (s0, s1) = s;
    let n = placed.len() as int;
    let owner = ws[n].owner;
    let x = (owner, log_of(s0, owner).len());
    let p2 = placed.push(x);
    assert(p2[n] == x);
    assert forall|j: int|
        #![trigger ws[j]]
        0 <= j < n + 1 && ws[j].work is Host && (forall|j2: int|
            j < j2 < n + 1 ==> !(#[trigger] ws[j2].work is Host)) implies (seen.1 matches Some(dn)
        && exists|q: int|
        #![trigger log_of(s1, ws[j].owner)[q]]
        p2[j].1 <= q < log_of(s1, ws[j].owner).len() && dn.tokens() == entry_dones(
            s1.sid(),
            owner_id(s1, ws[j].owner),
            log_of(s1, ws[j].owner)[q],
        )) by {
        if ws[n].work is Host {
            assert(j == n);
            let q = log_of(s0, owner).len() as int;
            assert(log_of(s1, owner)[q] == log_of(s1, owner).last());
        } else {
            assert(j < n);
            assert(p2[j] == placed[j]);
            assert(forall|j2: int| j < j2 < n ==> !(#[trigger] ws[j2].work is Host));
            let dn = seen.0->Some_0;
            let q = choose|q: int|
                #![trigger log_of(s0, ws[j].owner)[q]]
                placed[j].1 <= q < log_of(s0, ws[j].owner).len() && dn.tokens() == entry_dones(
                    s0.sid(),
                    owner_id(s0, ws[j].owner),
                    log_of(s0, ws[j].owner)[q],
                );
            lemma_done_moves(s, ws, placed, j, q, dn.tokens());
        }
    }
}

/// **Tickets across a step**: a ticket of an earlier event still names its entry, the logs keeping
/// their old entries and the devices their ids.
pub(super) proof fn lemma_tickets_frame<B: Backend>(
    s: (Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    ts: Seq<B::Ticket>,
    ats: Seq<nat>,
)
    requires
        step_frame(s, ws, placed),
        tickets_named(s.0, ws, placed, ts, ats),
    ensures
        tickets_named(
            s.1,
            ws,
            placed.push(
                (ws[placed.len() as int].owner, log_of(s.0, ws[placed.len() as int].owner).len()),
            ),
            ts,
            ats,
        ),
{
    let (s0, s1) = s;
    let n = placed.len() as int;
    let p2 = placed.push((ws[n].owner, log_of(s0, ws[n].owner).len()));
    reveal(same_handle);
    assert forall|j: int| #![trigger ts[j]] 0 <= j < ts.len() implies {
        let i = ats[j] as int;
        &&& i < p2.len()
        &&& ws[i].owner matches LogOwner::Device(d) && d < s1.devices().len() && tokens(&ts[j])
            == entry_tokens(
            s1.sid(),
            s1.devices()[d as int].view().device,
            log_of(s1, ws[i].owner)[p2[i].1 as int],
        ) && B::ticket_on(&ts[j]) == (
            s1.sid(),
            s1.devices()[d as int].view().device,
            s1.devices()[d as int].view().number,
        )
    } by {
        let i = ats[j] as int;
        lemma_ticket_at(s0, ws, placed, ts, ats, j);
        assert(p2[i] == placed[i]);
        let r = placed[i].0;
        assert(owner_in(s0, r) && r == ws[i].owner);
        lemma_log_grows(s, ws[n].owner, r);
        assert(log_of(s1, r)[placed[i].1 as int] == log_of(s0, r)[placed[i].1 as int]);
        if let LogOwner::Device(d) = r {
            assert(same_handle(s0.devices()[d as int].view(), s1.devices()[d as int].view()));
        }
    }
}

/// What `tickets_named` says of ticket `j`.
pub(super) proof fn lemma_ticket_at<B: Backend>(
    s1: Sides<B>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    ts: Seq<B::Ticket>,
    ats: Seq<nat>,
    j: int,
)
    requires
        tickets_named(s1, ws, placed, ts, ats),
        0 <= j < ts.len(),
    ensures
        ats.len() == ts.len(),
        ats[j] < placed.len(),
        ws[ats[j] as int].owner matches LogOwner::Device(d) && d < s1.devices().len() && tokens(
            &ts[j],
        ) == entry_tokens(
            s1.sid(),
            s1.devices()[d as int].view().device,
            log_of(s1, ws[ats[j] as int].owner)[placed[ats[j] as int].1 as int],
        ) && B::ticket_on(&ts[j]) == (
            s1.sid(),
            s1.devices()[d as int].view().device,
            s1.devices()[d as int].view().number,
        ),
{
    assert(ats[j] == ats[j]);
}

/// **One more ticket**: a ticket of event `i`, whose tokens are those of `i`'s entry, joins the
/// named ones.
pub(super) proof fn lemma_tickets_one<B: Backend>(
    s1: Sides<B>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    ts: Seq<B::Ticket>,
    ats: Seq<nat>,
    t: B::Ticket,
    i: nat,
)
    requires
        tickets_named(s1, ws, placed, ts, ats),
        i < placed.len(),
        ws[i as int].owner matches LogOwner::Device(d) && d < s1.devices().len() && tokens(&t)
            == entry_tokens(
            s1.sid(),
            s1.devices()[d as int].view().device,
            log_of(s1, ws[i as int].owner)[placed[i as int].1 as int],
        ) && B::ticket_on(&t) == (
            s1.sid(),
            s1.devices()[d as int].view().device,
            s1.devices()[d as int].view().number,
        ),
    ensures
        tickets_named(s1, ws, placed, ts.push(t), ats.push(i)),
{
    let (ts2, ats2) = (ts.push(t), ats.push(i));
    assert forall|j: int| #![trigger ts2[j]] 0 <= j < ts2.len() implies {
        let i2 = ats2[j] as int;
        &&& i2 < placed.len()
        &&& ws[i2].owner matches LogOwner::Device(d) && d < s1.devices().len() && tokens(&ts2[j])
            == entry_tokens(
            s1.sid(),
            s1.devices()[d as int].view().device,
            log_of(s1, ws[i2].owner)[placed[i2].1 as int],
        ) && B::ticket_on(&ts2[j]) == (
            s1.sid(),
            s1.devices()[d as int].view().device,
            s1.devices()[d as int].view().number,
        )
    } by {
        if j < ts.len() {
            assert(ts2[j] == ts[j] && ats2[j] == ats[j]);
            assert(ts[j] == ts[j]);
        } else {
            assert(ts2[j] == t && ats2[j] == i);
        }
    }
}

/// A log after one event's step extends the same log before it, under the same id.
pub(super) proof fn lemma_log_grows<B: Backend>(
    s: (Sides<B>, Sides<B>),
    owner: LogOwner,
    r: LogOwner,
)
    requires
        same_owners(s.0, s.1),
        owner_in(s.0, r),
        log_of(s.1, owner) == log_of(s.0, owner).push(log_of(s.1, owner).last()),
        forall|r2: LogOwner|
            owner_in(s.0, r2) && r2 != owner ==> #[trigger] log_of(s.1, r2) == log_of(s.0, r2),
    ensures
        log_of(s.0, r).is_prefix_of(log_of(s.1, r)),
        owner_id(s.1, r) == owner_id(s.0, r),
{
    lemma_owner_id_same(s.0, s.1, r);
    if r != owner {
        assert(log_of(s.1, r) == log_of(s.0, r));
    }
}

/// A step leaves every other log as it was.
pub(super) proof fn lemma_stepped_other<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    at: EventRef,
    owner: LogOwner,
    r: LogOwner,
)
    requires
        stepped(s0, s1, at, owner),
        owner_in(s0, r),
        r != owner,
    ensures
        log_of(s1, r) == log_of(s0, r),
{
    match r {
        LogOwner::Device(d) => {
            assert(run_log(s1.devices()[d as int].view()) == run_log(
                s0.devices()[d as int].view(),
            ));
        },
        LogOwner::Host(j) => {
            assert(s1.hosts()[j as int].log() == s0.hosts()[j as int].log());
        },
    }
}

/// Events that fit name devices and hosts of the state.
pub(super) proof fn lemma_works_fit_owners<B: Backend>(ws: Seq<EventWork>, n: nat, s: Sides<B>)
    requires
        works_fit(ws, n, s),
    ensures
        owners_in(s, ws),
{
    assert forall|i: int| 0 <= i < ws.len() implies owner_in(s, (#[trigger] ws[i]).owner) by {
        match ws[i].work {
            Doing::Host { .. } => {},
            _ => {},
        }
    }
}

/// The fit of events reads only the devices and hosts: in two states with the same ones, the same
/// events fit.
pub(super) proof fn lemma_works_fit_same<B: Backend>(
    ws: Seq<EventWork>,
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
    assert forall|i: int| 0 <= i < ws.len() implies match (#[trigger] ws[i]).work {
        Doing::Host { dev, unit, from, .. } => ws[i].owner matches LogOwner::Host(j) && j
            < s1.hosts().len() && dev < s1.devices().len() && s1.hosts()[j as int].host()
            == s1.devices()[dev as int].view().host && unit < n && from.sid() == s1.sid()
            && from.range().device() == s1.devices()[dev as int].view().host,
        _ => ws[i].owner matches LogOwner::Device(d) && d < s1.devices().len() && match ws[i].work {
            Doing::Upload { dst, fill } => dst.device() == s1.devices()[d as int].view().device
                && fill_ok(ws, i, d, fill as int),
            Doing::Read { src, dst } => src.device() == s1.devices()[d as int].view().device
                && dst.len() == src.len(),
            _ => true,
        },
    } by {
        match ws[i].work {
            Doing::Host { dev, .. } => {
                if let LogOwner::Host(j) = ws[i].owner {
                    if (j as int) < s0.hosts().len() && (dev as int) < s0.devices().len() {
                        assert(same_handle(
                            s0.devices()[dev as int].view(),
                            s1.devices()[dev as int].view(),
                        ));
                        assert(s1.hosts()[j as int].host() == s0.hosts()[j as int].host());
                    }
                }
            },
            _ => {
                if let LogOwner::Device(d) = ws[i].owner {
                    if (d as int) < s0.devices().len() {
                        assert(same_handle(
                            s0.devices()[d as int].view(),
                            s1.devices()[d as int].view(),
                        ));
                    }
                }
            },
        }
    }
}

/// Before a record's first event every event may come next on its own log: every log holds only
/// occurrences before the first, and the first is at or before every other.
pub(super) proof fn lemma_ready_first<B: Backend>(s: Sides<B>, k: nat, ws: Seq<EventWork>)
    requires
        ws.len() > 0,
        events_in_order(k, ws),
        owners_in(s, ws),
        all_before(s, record_start(k)),
    ensures
        ready_from(s, k, ws, 0),
{
    let e0 = record_start(k);
    assert forall|i2: int| 0 <= i2 < ws.len() implies match (#[trigger] ws[i2]).owner {
        LogOwner::Device(d) => s.next_on_device(d as int, occurrence(k, ws[i2])),
        LogOwner::Host(j) => s.next_on_host(j as int, occurrence(k, ws[i2])),
    } by {
        let e = occurrence(k, ws[i2]);
        assert(owner_in(s, ws[i2].owner));
        if i2 > 0 {
            assert(e0 == e || ref_lt(e0, e));
        }
        match ws[i2].owner {
            LogOwner::Device(d) => {
                if (d as int) < s.devices().len() {
                    assert(s.next_on_device(d as int, e0));
                    lemma_before_later(run_log(s.devices()[d as int].view()), e0, e);
                }
            },
            LogOwner::Host(j) => {
                if (j as int) < s.hosts().len() {
                    assert(s.next_on_host(j as int, e0));
                    lemma_before_later(s.hosts()[j as int].log(), e0, e);
                }
            },
        }
    }
}

/// After event `i` stepped onto its own log, every later event may still come next on its log: the
/// only new entry is `i`'s, and a later event on the same log has a later occurrence.
pub(super) proof fn lemma_ready_step<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    k: nat,
    ws: Seq<EventWork>,
    i: int,
)
    requires
        0 <= i < ws.len(),
        events_in_order(k, ws),
        ready_from(s0, k, ws, i),
        stepped(s0, s1, occurrence(k, ws[i]), ws[i].owner),
    ensures
        ready_from(s1, k, ws, i + 1),
{
    let ei = occurrence(k, ws[i]);
    assert forall|i2: int| i + 1 <= i2 < ws.len() implies match (#[trigger] ws[i2]).owner {
        LogOwner::Device(d) => s1.next_on_device(d as int, occurrence(k, ws[i2])),
        LogOwner::Host(j) => s1.next_on_host(j as int, occurrence(k, ws[i2])),
    } by {
        let e = occurrence(k, ws[i2]);
        assert(ref_lt(ei, e) || (ws[i].owner is Device && ws[i2].owner is Device && ws[i].owner
            != ws[i2].owner));
        let l0 = log_of(s0, ws[i2].owner);
        let l1 = log_of(s1, ws[i2].owner);
        match ws[i2].owner {
            LogOwner::Device(d) => {
                assert(s0.next_on_device(d as int, e));
                if ws[i].owner == ws[i2].owner {
                    lemma_op_before(l1.last(), e);
                    lemma_before_push(l0, l1.last(), e);
                    assert(l1 == l0.push(l1.last()));
                } else {
                    assert(run_log(s1.devices()[d as int].view()) == run_log(
                        s0.devices()[d as int].view(),
                    ));
                }
            },
            LogOwner::Host(j) => {
                assert(s0.next_on_host(j as int, e));
                if ws[i].owner == ws[i2].owner {
                    lemma_op_before(l1.last(), e);
                    lemma_before_push(l0, l1.last(), e);
                    assert(l1 == l0.push(l1.last()));
                } else {
                    assert(s1.hosts()[j as int].log() == s0.hosts()[j as int].log());
                }
            },
        }
    }
}

/// **One more entry said**: at `sa` the entries of the first `n` events say what they hold. Event
/// `n` stepped to `sb`, and its entry, the last of its log, says what it holds with `h` and
/// `left.push(l)`. Then the entries of the first `n + 1` do so at `sb`.
pub(super) proof fn lemma_entries_say_push<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    s: (Sides<B>, Sides<B>),
    placed: Seq<(LogOwner, nat)>,
    held: (Seq<(Seq<ISet<Know>>, Seq<ISet<Know>>)>, SlotBytesLeft),
    hl: ((Seq<ISet<Know>>, Seq<ISet<Know>>), Seq<u8>),
)
    requires
        entries_match_events(k, rec, s.0, placed, held),
        forall|j: int|
            0 <= j < placed.len() ==> owner_in(s.0, (#[trigger] placed[j]).0) && placed[j].0
                == rec.2[j].owner && placed[j].1 < log_of(s.0, placed[j].0).len(),
        placed.len() < rec.2.len(),
        same_owners(s.0, s.1),
        stepped(
            s.0,
            s.1,
            occurrence(rec.0, rec.2[placed.len() as int]),
            rec.2[placed.len() as int].owner,
        ),
        entry_matches_event(
            k,
            rec,
            placed.len() as int,
            (s.1.sid(), owner_id(s.1, rec.2[placed.len() as int].owner), s.1.uses_copy_stream()),
            log_of(s.1, rec.2[placed.len() as int].owner).last(),
            hl.0,
            held.1.push(hl.1),
        ),
    ensures
        entries_match_events(
            k,
            rec,
            s.1,
            placed.push(
                (
                    rec.2[placed.len() as int].owner,
                    log_of(s.0, rec.2[placed.len() as int].owner).len(),
                ),
            ),
            (held.0.push(hl.0), held.1.push(hl.1)),
        ),
{
    let (s0, s1) = s;
    let n = placed.len() as int;
    let owner = rec.2[n].owner;
    let x = (owner, log_of(s0, owner).len());
    let p2 = placed.push(x);
    let left2 = held.1.push(hl.1);
    assert forall|j: int| 0 <= j < p2.len() implies entry_matches_event(
        k,
        rec,
        j,
        (s1.sid(), owner_id(s1, rec.2[j].owner), s1.uses_copy_stream()),
        log_of(s1, (#[trigger] p2[j]).0)[p2[j].1 as int],
        held.0.push(hl.0)[j],
        left2,
    ) && (log_of(s1, p2[j].0)[p2[j].1 as int] is Replay ==> replay_covers_event(
        rec,
        j,
        owner_id(s1, rec.2[j].owner),
        log_of(s1, p2[j].0)[p2[j].1 as int],
        captures_of(s1, p2[j].0),
        held.0.push(hl.0),
    )) by {
        if j < n {
            assert(p2[j] == placed[j]);
            let r = placed[j].0;
            assert(entry_matches_event(
                k,
                rec,
                j,
                (s0.sid(), owner_id(s0, rec.2[j].owner), s0.uses_copy_stream()),
                log_of(s0, r)[placed[j].1 as int],
                held.0[j],
                held.1,
            ));
            lemma_owner_id_same(s0, s1, r);
            assert(log_of(s1, r)[placed[j].1 as int] == log_of(s0, r)[placed[j].1 as int]) by {
                if r != owner {
                    assert(log_of(s1, r) == log_of(s0, r)) by {
                        lemma_stepped_other(s0, s1, occurrence(rec.0, rec.2[n]), owner, r);
                    }
                } else {
                    assert(log_of(s1, r) == log_of(s0, r).push(log_of(s1, r).last()));
                }
            }
            assert(held.0.push(hl.0)[j] == held.0[j]);
            lemma_entry_says_left(
                k,
                rec,
                j,
                (s1.sid(), owner_id(s1, rec.2[j].owner), s1.uses_copy_stream()),
                log_of(s1, r)[placed[j].1 as int],
                held.0[j],
                (held.1, hl.1),
            );
            // An old replay entry keeps its run: the same entry, the same captures (same handles),
            // one held set more.
            let e = log_of(s1, r)[placed[j].1 as int];
            if e is Replay {
                assert(captures_of(s1, r) == captures_of(s0, r)) by {
                    reveal(same_handle);
                    if let LogOwner::Device(d) = r {
                        assert(same_handle(
                            s0.devices()[d as int].view(),
                            s1.devices()[d as int].view(),
                        ));
                    }
                }
                lemma_owner_id_same(s0, s1, rec.2[j].owner);
                lemma_replay_says_push(
                    rec,
                    j,
                    owner_id(s1, rec.2[j].owner),
                    e,
                    captures_of(s1, r),
                    held.0,
                    hl.0,
                );
            }
        } else {
            assert(p2[j] == x);
            assert(log_of(s1, owner)[x.1 as int] == log_of(s1, owner).last()) by {
                assert(log_of(s1, owner) == log_of(s0, owner).push(log_of(s1, owner).last()));
            }
            assert(held.0.push(hl.0)[j] == hl.0);
        }
    }
}

/// No event placed yet: every host's record of what ran is as it was.
pub(super) proof fn lemma_ran_from_empty<B: Backend>(
    s: Sides<B>,
    ws: Seq<EventWork>,
    left: SlotBytesLeft,
)
    ensures
        host_units_ran_from::<B>(s, s, ws, Seq::<(LogOwner, nat)>::empty(), left),
{
    assert forall|j: int| 0 <= j < s.hosts().len() implies (
    #[trigger] s.hosts()[j]).ran().is_prefix_of(s.hosts()[j].ran()) by {
        assert(s.hosts()[j].ran().subrange(0, s.hosts()[j].ran().len() as int)
            =~= s.hosts()[j].ran());
    }
}

/// **One more event, what ran**: the first `i` events' host units ran as `host_units_ran_from` says
/// up to `sa`; event `i` went from `sa` to `sb` and was placed at `x`, leaving `b`. If it is a host
/// unit, its host's list of what ran gained exactly that unit at its old length
/// (`host_event_carried`), and every other host's stayed; any other event left every host as it
/// was. Then the first `i + 1` ran as `host_units_ran_from` says up to `sb`.
pub(super) proof fn lemma_ran_from_step<B: Backend>(
    s: (Sides<B>, Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    i: int,
    placed: (Seq<(LogOwner, nat)>, (LogOwner, nat)),
    left: (SlotBytesLeft, Seq<u8>),
)
    requires
        host_units_ran_from::<B>(s.0, s.1, ws, placed.0, left.0),
        0 <= i < ws.len(),
        placed.0.len() == i,
        left.0.len() == i,
        ws[i].work is Host ==> (placed.1.0 matches LogOwner::Host(owner) && owner
            < s.1.hosts().len() && placed.1.1 == s.1.hosts()[owner as int].log().len()
            && s.1.hosts()[owner as int].ran().len() == s.1.hosts()[owner as int].log().len()
            && s.2.hosts().len() == s.1.hosts().len() && (forall|j: int|
            0 <= j < s.1.hosts().len() && j != owner ==> #[trigger] s.2.hosts()[j]
                == s.1.hosts()[j]) && s.2.hosts()[owner as int].ran()
            == s.1.hosts()[owner as int].ran().push(
            HostWorkEntry::Unit {
                src: ws[i].work->Host_from.range()@,
                from: ws[i].work->Host_from@,
                dst: ws[i].work->Host_dst@,
                after: left.1,
            },
        )),
        !(ws[i].work is Host) ==> s.2.hosts() == s.1.hosts(),
    ensures
        host_units_ran_from::<B>(s.0, s.2, ws, placed.0.push(placed.1), left.0.push(left.1)),
{
    let p0 = placed.0;
    let x = placed.1;
    let p1 = p0.push(x);
    let l1 = left.0.push(left.1);
    left.0.lemma_push(left.1);
    let s0 = s.0;
    let sa = s.1;
    let sb = s.2;
    assert forall|j: int| 0 <= j < s0.hosts().len() implies (
    #[trigger] s0.hosts()[j]).ran().is_prefix_of(sb.hosts()[j].ran()) by {
        assert(s0.hosts()[j].ran().is_prefix_of(sa.hosts()[j].ran()));
        if ws[i].work is Host && (x.0 matches LogOwner::Host(r) && r as int == j) {
            let ra = sa.hosts()[j].ran();
            assert(sb.hosts()[j].ran() == ra.push(sb.hosts()[j].ran().last()));
            assert(sb.hosts()[j].ran().subrange(0, s0.hosts()[j].ran().len() as int)
                =~= ra.subrange(0, s0.hosts()[j].ran().len() as int));
        } else {
            assert(sb.hosts()[j] == sa.hosts()[j]);
        }
    }
    assert forall|i2: int| #![trigger p1[i2]] 0 <= i2 < p1.len() && ws[i2].work is Host implies (
    p1[i2].0 matches LogOwner::Host(j) && j < sb.hosts().len() && p1[i2].1
        < sb.hosts()[j as int].ran().len() && sb.hosts()[j as int].ran()[p1[i2].1 as int] == (
    HostWorkEntry::Unit {
        src: ws[i2].work->Host_from.range()@,
        from: ws[i2].work->Host_from@,
        dst: ws[i2].work->Host_dst@,
        after: l1.get(i2),
    })) by {
        if i2 < i {
            assert(p1[i2] == p0[i2]);
            assert(l1.get(i2) == left.0.get(i2));
            let j = p0[i2].0->Host_0 as int;
            assert(sa.hosts()[j].ran()[p0[i2].1 as int] == sb.hosts()[j].ran()[p0[i2].1 as int])
                by {
                if ws[i].work is Host && (x.0 matches LogOwner::Host(r) && r as int == j) {
                } else {
                    assert(sb.hosts()[j] == sa.hosts()[j]);
                }
            }
        } else {
            assert(p1[i2] == x);
            assert(l1.get(i2) == left.1);
        }
    }
}

} // verus!
