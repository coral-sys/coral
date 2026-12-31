//! **The evidence that a session keeps is of its list**: what a staging slot, an outbox or the end
//! seen last holds is the `Done` of a listed event or host read (`evidence_listed`), at every step
//! of the path. So what a record's calls held is too.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports))]
use super::*;

verus! {

/// A staging slot's evidence, if any, is the `Done` of a listed event or host read.
// verus-lint: allow(no-new-open-spec): one implication, read as is by the path's steps
pub open spec fn stage_listed<'a, B: Backend>(
    s: Sides<B>,
    x: StagingSlot<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
) -> bool {
    x.last@ matches Some(c) ==> done_listed(s, recs, reads, c.done().tokens())
}

/// An outbox's evidence, if any, is the `Done` of a listed event or host read.
// verus-lint: allow(no-new-open-spec): one implication, read as is by the path's steps
pub open spec fn box_listed<'a, B: Backend>(
    s: Sides<B>,
    x: Outbox<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
) -> bool {
    x.last@ matches Some(dd) ==> done_listed(s, recs, reads, dd.tokens())
}

/// The latest host `Done`, if any, is of a listed event.
// verus-lint: allow(no-new-open-spec): one implication, read as is by the path's steps
pub open spec fn seen_listed<'a, B: Backend>(
    s: Sides<B>,
    seen: Option<SeenEnd>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
) -> bool {
    seen matches Some(dd) ==> done_listed(s, recs, reads, dd.tokens())
}

/// **Every evidence the slots keep is the `Done` of a listed event or host read**: a staging
/// slot's last upload's, an outbox's last host read's.
// verus-lint: allow(no-new-open-spec): opaque: two quantifiers over one-line parts; a proof reveals it
#[verifier::opaque]
pub open spec fn evidence_listed<'a, B: Backend>(
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
) -> bool {
    &&& forall|d: int, jj: int|
        0 <= d < sl.len() && 0 <= jj < sl[d].stage@.len() ==> #[trigger] stage_listed(
            s,
            sl[d].stage@[jj],
            recs,
            reads,
        )
    &&& forall|d: int, jj: int|
        0 <= d < sl.len() && 0 <= jj < sl[d].reads@.len() ==> #[trigger] box_listed(
            s,
            sl[d].reads@[jj],
            recs,
            reads,
        )
}

/// Without a slot there is no evidence, so `evidence_listed` holds.
pub proof fn lemma_evidence_none<'a, B: Backend>(
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
)
    requires
        forall|d: int|
            0 <= d < sl.len() ==> (#[trigger] sl[d]).stage@.len() == 0 && sl[d].reads@.len() == 0,
    ensures
        evidence_listed(s, sl, recs, reads),
{
    reveal(evidence_listed);
}

/// One device's lists are replaced by lists whose slots were there already or carry evidence of the
/// list.
pub proof fn lemma_evidence_set<'a, B: Backend>(
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    d: int,
    x: TransferSlots<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
)
    requires
        evidence_listed(s, sl, recs, reads),
        0 <= d < sl.len(),
        forall|j: int|
            0 <= j < x.stage@.len() ==> sl[d].stage@.contains(#[trigger] x.stage@[j])
                || stage_listed(s, x.stage@[j], recs, reads),
        forall|j: int|
            0 <= j < x.reads@.len() ==> sl[d].reads@.contains(#[trigger] x.reads@[j]) || box_listed(
                s,
                x.reads@[j],
                recs,
                reads,
            ),
    ensures
        evidence_listed(s, sl.update(d, x), recs, reads),
{
    reveal(evidence_listed);
    let s2 = sl.update(d, x);
    assert forall|d2: int, j: int|
        0 <= d2 < s2.len() && 0 <= j < s2[d2].stage@.len() implies #[trigger] stage_listed(
        s,
        s2[d2].stage@[j],
        recs,
        reads,
    ) by {
        if d2 != d {
            assert(stage_listed(s, sl[d2].stage@[j], recs, reads));
        } else if sl[d].stage@.contains(x.stage@[j]) {
            let i = choose|i: int| 0 <= i < sl[d].stage@.len() && sl[d].stage@[i] == x.stage@[j];
            assert(stage_listed(s, sl[d].stage@[i], recs, reads));
        }
    }
    assert forall|d2: int, j: int|
        0 <= d2 < s2.len() && 0 <= j < s2[d2].reads@.len() implies #[trigger] box_listed(
        s,
        s2[d2].reads@[j],
        recs,
        reads,
    ) by {
        if d2 != d {
            assert(box_listed(s, sl[d2].reads@[j], recs, reads));
        } else if sl[d].reads@.contains(x.reads@[j]) {
            let i = choose|i: int| 0 <= i < sl[d].reads@.len() && sl[d].reads@[i] == x.reads@[j];
            assert(box_listed(s, sl[d].reads@[i], recs, reads));
        }
    }
}

/// The evidence stays of the list when no log moved.
pub proof fn lemma_evidence_same<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    sl: Seq<TransferSlots<B>>,
    seen: Option<SeenEnd>,
)
    requires
        listed(k, s.0, l, d),
        same_owners(s.0, s.1),
        logs_kept(s.0, s.1),
        evidence_listed(s.0, sl, l.0, l.1),
        seen_listed(s.0, seen, l.0, l.1),
    ensures
        evidence_listed(s.1, sl, l.0, l.1),
        seen_listed(s.1, seen, l.0, l.1),
{
    reveal(evidence_listed);
    assert forall|dv: int, jj: int|
        0 <= dv < sl.len() && 0 <= jj < sl[dv].stage@.len() implies #[trigger] stage_listed(
        s.1,
        sl[dv].stage@[jj],
        l.0,
        l.1,
    ) by {
        assert(stage_listed(s.0, sl[dv].stage@[jj], l.0, l.1));
        match sl[dv].stage@[jj].last@ {
            Some(c) => lemma_done_listed_same(k, s, l, d, c.done().tokens()),
            None => {},
        }
    }
    assert forall|dv: int, jj: int|
        0 <= dv < sl.len() && 0 <= jj < sl[dv].reads@.len() implies #[trigger] box_listed(
        s.1,
        sl[dv].reads@[jj],
        l.0,
        l.1,
    ) by {
        assert(box_listed(s.0, sl[dv].reads@[jj], l.0, l.1));
        match sl[dv].reads@[jj].last@ {
            Some(dd) => lemma_done_listed_same(k, s, l, d, dd.tokens()),
            None => {},
        }
    }
    match seen {
        Some(dd) => lemma_done_listed_same(k, s, l, d, dd.tokens()),
        None => {},
    }
}

/// The evidence stays of the list across a call that moved no log (the path's quiet calls).
pub proof fn lemma_evidence_quiet<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s0: Sides<B>,
    s1: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    sl: Seq<TransferSlots<B>>,
    seen: Option<SeenEnd>,
)
    requires
        listed(k, s0, l, d),
        grew(s0, s1) && same_logs(s0, s1),
        evidence_listed(s0, sl, l.0, l.1),
        seen_listed(s0, seen, l.0, l.1),
    ensures
        evidence_listed(s1, sl, l.0, l.1),
        seen_listed(s1, seen, l.0, l.1),
{
    reveal(grew);
    lemma_evidence_same(k, (s0, s1), l, d, sl, seen);
}

/// The evidence stays of the list across a host read, which joins the reads.
pub proof fn lemma_evidence_read<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    y: LoggedHostRead,
    sl: Seq<TransferSlots<B>>,
    seen: Option<SeenEnd>,
)
    requires
        listed(k, s.0, l, d),
        grew(s.0, s.1),
        y.j < s.0.hosts().len(),
        s.1.devices() == s.0.devices(),
        s.1.hosts()[y.j as int].log() == s.0.hosts()[y.j as int].log().push(
            s.1.hosts()[y.j as int].log().last(),
        ),
        forall|j2: int|
            0 <= j2 < s.0.hosts().len() && j2 != y.j ==> #[trigger] s.1.hosts()[j2]
                == s.0.hosts()[j2],
        evidence_listed(s.0, sl, l.0, l.1),
        seen_listed(s.0, seen, l.0, l.1),
    ensures
        evidence_listed(s.1, sl, l.0, l.1.push(y)),
        seen_listed(s.1, seen, l.0, l.1.push(y)),
{
    reveal(grew);
    reveal(evidence_listed);
    let reads2 = l.1.push(y);
    assert forall|dv: int, jj: int|
        0 <= dv < sl.len() && 0 <= jj < sl[dv].stage@.len() implies #[trigger] stage_listed(
        s.1,
        sl[dv].stage@[jj],
        l.0,
        reads2,
    ) by {
        assert(stage_listed(s.0, sl[dv].stage@[jj], l.0, l.1));
        match sl[dv].stage@[jj].last@ {
            Some(c) => lemma_done_listed_read(k, s, l, d, y, c.done().tokens()),
            None => {},
        }
    }
    assert forall|dv: int, jj: int|
        0 <= dv < sl.len() && 0 <= jj < sl[dv].reads@.len() implies #[trigger] box_listed(
        s.1,
        sl[dv].reads@[jj],
        l.0,
        reads2,
    ) by {
        assert(box_listed(s.0, sl[dv].reads@[jj], l.0, l.1));
        match sl[dv].reads@[jj].last@ {
            Some(dd) => lemma_done_listed_read(k, s, l, d, y, dd.tokens()),
            None => {},
        }
    }
    match seen {
        Some(dd) => lemma_done_listed_read(k, s, l, d, y, dd.tokens()),
        None => {},
    }
}

/// **A record's held `Done`s are of the list** (`held_listed`), from where each came
/// (`held_tokens_have_origin`) and the evidence the path kept before it.
pub proof fn lemma_held_listed_from<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    x: (InvocationSubmission<'a>, int),
    given: (Seq<TransferSlots<B>>, Option<SeenEnd>),
)
    requires
        listed(k, s.0, l, d),
        placed_ok(s, x.0.k, x.0.ws, x.0.placed, x.1),
        same_owners(s.0, s.1),
        held_tokens_have_origin(given.0, given.1, x.0.ws, x.0.placed, x.0.held, s.1),
        evidence_listed(s.0, given.0, l.0, l.1),
        seen_listed(s.0, given.1, l.0, l.1),
        all_host_cache_evidence_listed(s.0, given.0, l.0, l.1),
    ensures
        held_listed(s.1, l.0.push(x.0), l.1, x.0),
{
    let (sl0, seen_in) = given;
    let n = x.1;
    let x = x.0;
    assert(x.placed.len() == n);
    let recs2 = l.0.push(x);
    reveal(evidence_listed);
    assert forall|i: int| 0 <= i < x.held.len() implies (#[trigger] x.held[i]).0.len() == 0
        && forall|t: int|
        0 <= t < x.held[i].1.len() ==> done_listed(s.1, recs2, l.1, #[trigger] x.held[i].1[t]) by {
        lemma_held_came_from(given, x.ws, x.placed, x.held, s.1, (i, 0));
        assert forall|t: int| 0 <= t < x.held[i].1.len() implies done_listed(
            s.1,
            recs2,
            l.1,
            #[trigger] x.held[i].1[t],
        ) by {
            let ts = x.held[i].1[t];
            lemma_held_came_from(given, x.ws, x.placed, x.held, s.1, (i, t));
            if seen_in matches Some(dd) && ts == dd.tokens() {
                lemma_done_listed_record(k, s, l, d, x, ts);
            } else if exists|dv: int, jj: int|
                #![trigger sl0[dv].stage@[jj]]
                0 <= dv < sl0.len() && 0 <= jj < sl0[dv].stage@.len() && (
                sl0[dv].stage@[jj].last@ matches Some(c) && ts == c.done().tokens()) {
                let (dv, jj) = choose|dv: int, jj: int|
                    #![trigger sl0[dv].stage@[jj]]
                    0 <= dv < sl0.len() && 0 <= jj < sl0[dv].stage@.len() && (
                    sl0[dv].stage@[jj].last@ matches Some(c) && ts == c.done().tokens());
                assert(stage_listed(s.0, sl0[dv].stage@[jj], l.0, l.1));
                lemma_done_listed_record(k, s, l, d, x, ts);
            } else if exists|dv: int, jj: int|
                #![trigger sl0[dv].reads@[jj]]
                0 <= dv < sl0.len() && 0 <= jj < sl0[dv].reads@.len() && (
                sl0[dv].reads@[jj].last@ matches Some(dd) && ts == dd.tokens()) {
                let (dv, jj) = choose|dv: int, jj: int|
                    #![trigger sl0[dv].reads@[jj]]
                    0 <= dv < sl0.len() && 0 <= jj < sl0[dv].reads@.len() && (
                    sl0[dv].reads@[jj].last@ matches Some(dd) && ts == dd.tokens());
                assert(box_listed(s.0, sl0[dv].reads@[jj], l.0, l.1));
                lemma_done_listed_record(k, s, l, d, x, ts);
            } else if exists|dv: int, jj: int|
                #![trigger sl0[dv].kept@[jj]]
                0 <= dv < sl0.len() && 0 <= jj < sl0[dv].kept@.len() && kept_sets(
                    sl0[dv].kept@[jj],
                ).contains(ts) {
                reveal(all_host_cache_evidence_listed);
                let (dv, jj) = choose|dv: int, jj: int|
                    #![trigger sl0[dv].kept@[jj]]
                    0 <= dv < sl0.len() && 0 <= jj < sl0[dv].kept@.len() && kept_sets(
                        sl0[dv].kept@[jj],
                    ).contains(ts);
                assert(one_listed(s.0, sl0[dv].kept@[jj], l.0, l.1));
                lemma_done_listed_record(k, s, l, d, x, ts);
            } else {
                let j = choose|j: int|
                    #![trigger x.ws[j]]
                    0 <= j < i && j < x.placed.len() && x.ws[j].work is Host && ts == entry_dones(
                        s.1.sid(),
                        owner_id(s.1, x.ws[j].owner),
                        log_of(s.1, x.ws[j].owner)[x.placed[j].1 as int],
                    );
                assert(recs2[l.0.len() as int] == x);
                lemma_done_listed_event(s.1, recs2, l.1, l.0.len() as int, j, ts);
            }
        }
    }
    lemma_held_listed_intro(s.1, recs2, l.1, x);
}

/// **The evidence after a record is of the list with it**: the record's slots `sl.1` kept each
/// staging slot's evidence and dropped outboxes off the end (`staging_slots_preserved`, prefixes);
/// the free slots `sl.2` are as they were; the new `seen` is the given one or the `Done` of a host
/// unit the record placed (`latest_end_origin`).
pub proof fn lemma_evidence_sent<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    x: InvocationSubmission<'a>,
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    seen: (Option<SeenEnd>, Option<SeenEnd>),
)
    requires
        listed(k, s.0, l, d),
        placed_ok(s, x.k, x.ws, x.placed, x.placed.len() as int),
        same_owners(s.0, s.1),
        evidence_listed(s.0, sl.0, l.0, l.1),
        evidence_listed(s.0, sl.2, l.0, l.1),
        seen_listed(s.0, seen.0, l.0, l.1),
        sl.1.len() == sl.0.len(),
        forall|dv: int|
            0 <= dv < sl.0.len() ==> staging_slots_preserved::<B>(#[trigger] sl.0[dv], sl.1[dv])
                && sl.1[dv].reads@.is_prefix_of(sl.0[dv].reads@),
        latest_end_origin(seen.0, x.ws, x.placed, s.1, x.placed.len() as int, seen.1),
    ensures
        evidence_listed(s.1, sl.1, l.0.push(x), l.1),
        evidence_listed(s.1, sl.2, l.0.push(x), l.1),
        seen_listed(s.1, seen.1, l.0.push(x), l.1),
{
    let recs2 = l.0.push(x);
    reveal(evidence_listed);
    assert forall|dv: int, jj: int|
        0 <= dv < sl.1.len() && 0 <= jj < sl.1[dv].stage@.len() implies #[trigger] stage_listed(
        s.1,
        sl.1[dv].stage@[jj],
        recs2,
        l.1,
    ) by {
        assert(staging_slots_preserved::<B>(sl.0[dv], sl.1[dv]));
        lemma_stage_came_from(sl.0[dv], sl.1[dv], jj);
        assert(stage_listed(s.0, sl.0[dv].stage@[jj], l.0, l.1));
        match sl.0[dv].stage@[jj].last@ {
            Some(c) => lemma_done_listed_record(k, s, l, d, x, c.done().tokens()),
            None => {},
        }
    }
    assert forall|dv: int, jj: int|
        0 <= dv < sl.1.len() && 0 <= jj < sl.1[dv].reads@.len() implies #[trigger] box_listed(
        s.1,
        sl.1[dv].reads@[jj],
        recs2,
        l.1,
    ) by {
        assert(sl.1[dv].reads@.is_prefix_of(sl.0[dv].reads@));
        assert(sl.1[dv].reads@[jj] == sl.0[dv].reads@[jj]);
        assert(box_listed(s.0, sl.0[dv].reads@[jj], l.0, l.1));
        match sl.0[dv].reads@[jj].last@ {
            Some(dd) => lemma_done_listed_record(k, s, l, d, x, dd.tokens()),
            None => {},
        }
    }
    assert forall|dv: int, jj: int|
        0 <= dv < sl.2.len() && 0 <= jj < sl.2[dv].stage@.len() implies #[trigger] stage_listed(
        s.1,
        sl.2[dv].stage@[jj],
        recs2,
        l.1,
    ) by {
        assert(stage_listed(s.0, sl.2[dv].stage@[jj], l.0, l.1));
        match sl.2[dv].stage@[jj].last@ {
            Some(c) => lemma_done_listed_record(k, s, l, d, x, c.done().tokens()),
            None => {},
        }
    }
    assert forall|dv: int, jj: int|
        0 <= dv < sl.2.len() && 0 <= jj < sl.2[dv].reads@.len() implies #[trigger] box_listed(
        s.1,
        sl.2[dv].reads@[jj],
        recs2,
        l.1,
    ) by {
        assert(box_listed(s.0, sl.2[dv].reads@[jj], l.0, l.1));
        match sl.2[dv].reads@[jj].last@ {
            Some(dd) => lemma_done_listed_record(k, s, l, d, x, dd.tokens()),
            None => {},
        }
    }
    lemma_seen_came_from(seen.0, x.ws, x.placed, s.1, x.placed.len() as int, seen.1);
    match seen.1 {
        Some(dn) => {
            if seen.1 == seen.0 {
                lemma_done_listed_record(k, s, l, d, x, dn.tokens());
            } else {
                let j = choose|j: int|
                    #![trigger x.ws[j]]
                    0 <= j < x.placed.len() && x.ws[j].work is Host && dn.tokens() == entry_dones(
                        s.1.sid(),
                        owner_id(s.1, x.ws[j].owner),
                        log_of(s.1, x.ws[j].owner)[x.placed[j].1 as int],
                    );
                assert(recs2[l.0.len() as int] == x);
                lemma_done_listed_event(s.1, recs2, l.1, l.0.len() as int, j, dn.tokens());
            }
        },
        None => {},
    }
}

/// **The `Done` of an upload's ticket is of the list.**
pub proof fn lemma_done_listed_ticket<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    t: (usize, B::Ticket),
    r: nat,
    ds: ISet<Know>,
)
    requires
        listed(k, s, l, d),
        of_upload(s, r, t),
        dones_of(tokens(&t.1), ds),
    ensures
        done_listed(s, l.0, l.1, ds),
{
    let v = s.devices()[t.0 as int].view();
    let n = lemma_of_upload(s, r, t);
    lemma_dones_of_entry(s.sid(), v.device, run_log(v)[n], ds);
    lemma_done_listed_entry(k, s, l, d, (t.0, n), ds);
}

} // verus!
