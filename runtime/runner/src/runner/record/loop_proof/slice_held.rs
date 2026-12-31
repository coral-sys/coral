//! **The loop's held sets and evidence after a replayed slice** (`lemma_slice_held`):
//! `held_tokens_have_origin`, `evidence_held` and `host_done_held` over events `lo..hi`, launches
//! of one device sent as one replay. The entry has one set of waits, so every event of the slice
//! holds what the first one holds: the latest host unit's `Done` the record has (`seen`).
use super::*;
#[cfg(verus_keep_ghost)]
use super::replay_slice::{held_sets_after_slice, with_slice};

verus! {

/// A source of a held set stays one over the slice's entry: an earlier host unit's `Done` is at its
/// place still.
proof fn lemma_slice_source<B: Backend>(
    given: (Seq<TransferSlots<B>>, Option<SeenEnd>),
    ws: Seq<EventWork>,
    placed: (Seq<(LogOwner, nat)>, Seq<(LogOwner, nat)>),
    s: (Sides<B>, Sides<B>),
    i: (int, int),
    x: ISet<Know>,
)
    requires
        step_frame(s, ws, placed.0),
        placed.0.len() <= placed.1.len(),
        forall|j: int| 0 <= j < placed.0.len() ==> #[trigger] placed.1[j] == placed.0[j],
        i.0 <= i.1 && (is_host_cache_copy(ws[i.0].work) ==> is_host_cache_copy(ws[i.1].work)),
        set_from(given.0, given.1, ws, placed.0, s.0, i.0, x),
    ensures
        set_from(given.0, given.1, ws, placed.1, s.1, i.1, x),
{
    if exists|j: int|
        #![trigger host_done_of(s.0, ws, placed.0, j)]
        0 <= j < i.0 && j < placed.0.len() && ws[j].work is Host && x == host_done_of(
            s.0,
            ws,
            placed.0,
            j,
        ) {
        let j = choose|j: int|
            #![trigger host_done_of(s.0, ws, placed.0, j)]
            0 <= j < i.0 && j < placed.0.len() && ws[j].work is Host && x == host_done_of(
                s.0,
                ws,
                placed.0,
                j,
            );
        assert(placed.1[j] == placed.0[j] && owner_in(s.0, placed.0[j].0));
        lemma_done_moves(s, ws, placed.0, j, placed.0[j].1 as int, x);
        assert(host_done_of(s.1, ws, placed.1, j) == x);
    }
}

/// **`held_tokens_have_origin` over a slice**: earlier events keep their sources; each event of the
/// slice held no ticket and only the `Done` the record has, whose source `latest_end_origin` names.
/// Here and below `c` is the slice's one call: the sets it held, and how many events it sent.
proof fn lemma_slice_held_from<B: Backend>(
    given: (Seq<TransferSlots<B>>, Option<SeenEnd>),
    s: (Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    e: (Seq<HeldSets>, Option<SeenEnd>),
    c: (HeldSets, nat),
)
    requires
        step_frame(s, ws, placed),
        e.0.len() == placed.len(),
        held_tokens_have_origin(given.0, given.1, ws, placed, e.0, s.0),
        latest_end_origin(given.1, ws, placed, s.0, placed.len() as int, e.1),
        c.0.0.len() == 0 && c.0.1 == seen_sets(e.1),
        forall|i: int| placed.len() <= i < placed.len() + c.1 ==> (#[trigger] ws[i]).work is Launch,
    ensures
        ({
            let owner = ws[placed.len() as int].owner;
            held_tokens_have_origin(
                given.0,
                given.1,
                ws,
                with_slice(placed, owner, log_of(s.0, owner).len(), c.1),
                held_sets_after_slice(e.0, c.0, c.1),
                s.1,
            )
        }),
{
    let lo = placed.len() as int;
    let owner = ws[lo].owner;
    let p2 = with_slice(placed, owner, log_of(s.0, owner).len(), c.1);
    let h2 = held_sets_after_slice(e.0, c.0, c.1);
    assert forall|j: int| 0 <= j < lo implies #[trigger] p2[j] == placed[j] by {}
    assert forall|i: int| 0 <= i < h2.len() implies #[trigger] held_from_at(
        given.0,
        given.1,
        ws,
        p2,
        h2,
        s.1,
        i,
    ) by {
        if i < lo {
            assert(held_from_at(given.0, given.1, ws, placed, e.0, s.0, i) && h2[i] == e.0[i]);
            assert forall|t: int| 0 <= t < h2[i].1.len() implies #[trigger] set_from(
                given.0,
                given.1,
                ws,
                p2,
                s.1,
                i,
                h2[i].1[t],
            ) by {
                assert(set_from(given.0, given.1, ws, placed, s.0, i, e.0[i].1[t]));
                lemma_slice_source(given, ws, (placed, p2), s, (i, i), e.0[i].1[t]);
            }
        } else {
            assert(h2[i] == c.0);
            lemma_given_first(given.1, ws, placed, s.0, e.1, (h2[i], i));
            assert forall|t: int| 0 <= t < h2[i].1.len() implies #[trigger] set_from(
                given.0,
                given.1,
                ws,
                p2,
                s.1,
                i,
                h2[i].1[t],
            ) by {
                let dn = e.1->Some_0;
                assert(h2[i].1[t] == dn.tokens());
                assert(ws[lo].work is Launch);
                assert(set_from(given.0, given.1, ws, placed, s.0, lo, dn.tokens()));
                lemma_slice_source(given, ws, (placed, p2), s, (lo, i), dn.tokens());
            }
        }
    }
}

/// **`evidence_held` over a slice**: a launch uses no slot, and no fill of an earlier upload is in
/// the slice.
proof fn lemma_slice_evidence<B: Backend>(
    slots: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    held: Seq<HeldSets>,
    c: (HeldSets, nat),
)
    requires
        evidence_held(slots, ws, held),
        forall|i: int| held.len() <= i < held.len() + c.1 ==> (#[trigger] ws[i]).work is Launch,
    ensures
        evidence_held(slots, ws, held_sets_after_slice(held, c.0, c.1)),
{
    let h2 = held_sets_after_slice(held, c.0, c.1);
    assert forall|j: int| 0 <= j < h2.len() implies #[trigger] event_holds_evidence(
        slots,
        ws,
        h2,
        j,
    ) by {
        if j < held.len() {
            assert(event_holds_evidence(slots, ws, held, j) && h2[j] == held[j]);
            if ws[j].work is Upload {
                let fill = ws[j].work->Upload_fill as int;
                assert(ws[fill].work is Host);
                if fill < held.len() {
                    assert(h2[fill] == held[fill]);
                }
            }
        } else {
            assert(ws[j].work is Launch);
        }
    }
}

/// `host_done_held` under an opaque name. Each case of it speaks of the host units between two
/// events, so with its text in view the solver goes from one host unit to the next without end:
/// `lemma_done_pair_of` alone opens it, for one pair.
#[verifier::opaque]
spec fn opaque_host_done_held<B: Backend>(
    s: Sides<B>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    held: Seq<HeldSets>,
) -> bool {
    host_done_held(s, ws, placed, held)
}

/// `seen_latest` under an opaque name, for the same reason: `lemma_seen_pair` alone opens it.
#[verifier::opaque]
spec fn opaque_end_is_latest<B: Backend>(
    s: Sides<B>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    n: int,
    seen: Option<SeenEnd>,
) -> bool {
    seen_latest(s, ws, placed, n, seen)
}

/// One pair of `host_done_held`.
proof fn lemma_done_pair_of<B: Backend>(
    s: Sides<B>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    held: Seq<HeldSets>,
    i: int,
    j: int,
)
    requires
        opaque_host_done_held(s, ws, placed, held),
        0 <= j < i < held.len(),
        ws[i].owner is Device && ws[j].work is Host && no_host_between(ws, j, i),
    ensures
        done_pair(s, ws, placed, held, i, j),
{
    reveal(opaque_host_done_held);
    assert(held[i] == held[i] && ws[j] == ws[j]);
}

/// A pair stays one over the slice's entry: the event's sets and the host unit's place are the
/// same, the log only grew.
proof fn lemma_done_pair_moves<B: Backend>(
    s: (Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: (Seq<(LogOwner, nat)>, Seq<(LogOwner, nat)>),
    held: (Seq<HeldSets>, Seq<HeldSets>),
    i: int,
    j: int,
)
    requires
        step_frame(s, ws, placed.0),
        done_pair(s.0, ws, placed.0, held.0, i, j),
        0 <= j < placed.0.len() && placed.1[j] == placed.0[j],
        held.1[i] == held.0[i],
    ensures
        done_pair(s.1, ws, placed.1, held.1, i, j),
{
    let r = ws[j].owner;
    let (t, q) = choose|t: int, q: int|
        #![trigger held.0[i].1[t], log_of(s.0, r)[q]]
        0 <= t < held.0[i].1.len() && placed.0[j].1 <= q < log_of(s.0, r).len() && held.0[i].1[t]
            == entry_dones(s.0.sid(), owner_id(s.0, r), log_of(s.0, r)[q]);
    lemma_done_moves(s, ws, placed.0, j, q, held.0[i].1[t]);
    assert(held.1[i].1[t] == held.0[i].1[t]);
}

/// An event that holds the record's latest `Done` holds one of host unit `j`, the last host unit
/// before the slice.
proof fn lemma_seen_pair<B: Backend>(
    s: (Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: (Seq<(LogOwner, nat)>, Seq<(LogOwner, nat)>),
    held: Seq<HeldSets>,
    seen: Option<SeenEnd>,
    i: int,
    j: int,
)
    requires
        step_frame(s, ws, placed.0),
        opaque_end_is_latest(s.0, ws, placed.0, placed.0.len() as int, seen),
        0 <= j < placed.0.len() && placed.1[j] == placed.0[j],
        ws[j].work is Host && no_host_between(ws, j, placed.0.len() as int),
        held[i].1 == seen_sets(seen),
    ensures
        done_pair(s.1, ws, placed.1, held, i, j),
{
    let r = ws[j].owner;
    assert(seen matches Some(dn) && exists|q: int|
        #![trigger log_of(s.0, r)[q]]
        placed.0[j].1 <= q < log_of(s.0, r).len() && dn.tokens() == entry_dones(
            s.0.sid(),
            owner_id(s.0, r),
            log_of(s.0, r)[q],
        )) by {
        reveal(opaque_end_is_latest);
        assert(ws[j] == ws[j]);
    }
    let dn = seen->Some_0;
    let q = choose|q: int|
        #![trigger log_of(s.0, r)[q]]
        placed.0[j].1 <= q < log_of(s.0, r).len() && dn.tokens() == entry_dones(
            s.0.sid(),
            owner_id(s.0, r),
            log_of(s.0, r)[q],
        );
    lemma_done_moves(s, ws, placed.0, j, q, dn.tokens());
    assert(held[i].1[0] == dn.tokens());
}

/// `host_done_held` over a slice, from the two clauses under their opaque names: an earlier event
/// keeps its pair; an event of the slice holds the record's latest `Done`, and no host unit is
/// between that one's and it, for none is in the slice.
proof fn lemma_slice_pairs<B: Backend>(
    s: (Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: (Seq<(LogOwner, nat)>, Seq<(LogOwner, nat)>),
    held: (Seq<HeldSets>, Seq<HeldSets>),
    seen: Option<SeenEnd>,
)
    requires
        step_frame(s, ws, placed.0),
        held.0.len() == placed.0.len() && held.0.len() <= held.1.len(),
        forall|j: int| 0 <= j < placed.0.len() ==> #[trigger] placed.1[j] == placed.0[j],
        forall|i: int| 0 <= i < held.0.len() ==> #[trigger] held.1[i] == held.0[i],
        forall|i: int|
            held.0.len() <= i < held.1.len() ==> (#[trigger] held.1[i]).1 == seen_sets(seen)
                && ws[i].work is Launch,
        opaque_host_done_held(s.0, ws, placed.0, held.0),
        opaque_end_is_latest(s.0, ws, placed.0, placed.0.len() as int, seen),
    ensures
        host_done_held(s.1, ws, placed.1, held.1),
{
    let lo = placed.0.len() as int;
    assert forall|i: int, j: int|
        #![trigger done_pair(s.1, ws, placed.1, held.1, i, j)]
        0 <= j < i < held.1.len() && ws[i].owner is Device && ws[j].work is Host && no_host_between(
            ws,
            j,
            i,
        ) implies done_pair(s.1, ws, placed.1, held.1, i, j) by {
        if j >= lo {
            assert(held.1[j].1 == seen_sets(seen));
        }
        if i < lo {
            lemma_done_pair_of(s.0, ws, placed.0, held.0, i, j);
            lemma_done_pair_moves(s, ws, placed, held, i, j);
        } else {
            lemma_seen_pair(s, ws, placed, held.1, seen, i, j);
        }
    }
    lemma_host_done_intro(s.1, ws, placed.1, held.1);
}

/// **`host_done_held` over a slice**: each of its events waits for the host work that it reads,
/// because the one call held the record's latest `Done` and no host unit is in the slice.
proof fn lemma_slice_host_done<B: Backend>(
    s: (Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    e: (Seq<HeldSets>, Option<SeenEnd>),
    c: (HeldSets, nat),
)
    requires
        step_frame(s, ws, placed),
        e.0.len() == placed.len(),
        forall|i: int| placed.len() <= i < placed.len() + c.1 ==> (#[trigger] ws[i]).work is Launch,
        host_done_held(s.0, ws, placed, e.0),
        seen_latest(s.0, ws, placed, placed.len() as int, e.1),
        c.0.1 == seen_sets(e.1),
    ensures
        ({
            let owner = ws[placed.len() as int].owner;
            host_done_held(
                s.1,
                ws,
                with_slice(placed, owner, log_of(s.0, owner).len(), c.1),
                held_sets_after_slice(e.0, c.0, c.1),
            )
        }),
{
    let owner = ws[placed.len() as int].owner;
    let p2 = with_slice(placed, owner, log_of(s.0, owner).len(), c.1);
    let h2 = held_sets_after_slice(e.0, c.0, c.1);
    assert(opaque_host_done_held(s.0, ws, placed, e.0)) by {
        reveal(opaque_host_done_held);
    }
    assert(opaque_end_is_latest(s.0, ws, placed, placed.len() as int, e.1)) by {
        reveal(opaque_end_is_latest);
    }
    assert forall|i: int| e.0.len() <= i < h2.len() implies (#[trigger] h2[i]).1 == seen_sets(e.1)
        && ws[i].work is Launch by {
        assert(ws[i].work is Launch);
    }
    lemma_slice_pairs(s, ws, (placed, p2), (e.0, h2), e.1);
}

/// **The held sets and the evidence after a replayed slice**: `run`, the events of record `rec`
/// from `placed.len()` on, went to device `run.1` in one entry, whose call held no ticket and the
/// latest host `Done` the record has (`e.1`). The three clauses hold of the longer list, in the
/// terms of `lemma_slice_replayed`. `given` is what the record was given: its slots and its `Done`;
/// `s` the sides before and after the call (`step_frame` from `lemma_slice_frame`). It asks for the
/// entry in the run log, not for success, so a replay that failed in flight has it too.
pub proof fn lemma_slice_held<B: Backend>(
    given: (Seq<TransferSlots<B>>, Option<SeenEnd>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    s: (Sides<B>, Sides<B>),
    placed: Seq<(LogOwner, nat)>,
    e: (Seq<HeldSets>, Option<SeenEnd>),
    run: (Seq<RunEvent>, DeviceId),
    h: HeldSets,
)
    requires
        run_of_record(rec, placed.len() as int, run.0, run.1),
        step_frame(s, rec.2, placed),
        e.0.len() == placed.len(),
        held_tokens_have_origin(given.0, given.1, rec.2, placed, e.0, s.0),
        evidence_held(given.0, rec.2, e.0),
        host_done_held(s.0, rec.2, placed, e.0),
        latest_end_origin(given.1, rec.2, placed, s.0, placed.len() as int, e.1),
        seen_latest(s.0, rec.2, placed, placed.len() as int, e.1),
        h.0.len() == 0 && h.1 == seen_sets(e.1),
    ensures
        ({
            let owner = rec.2[placed.len() as int].owner;
            let p2 = with_slice(placed, owner, log_of(s.0, owner).len(), run.0.len());
            let h2 = held_sets_after_slice(e.0, h, run.0.len());
            &&& held_tokens_have_origin(given.0, given.1, rec.2, p2, h2, s.1)
            &&& evidence_held(given.0, rec.2, h2)
            &&& host_done_held(s.1, rec.2, p2, h2)
        }),
{
    let lo = placed.len() as int;
    let c = (h, run.0.len());
    assert forall|i: int| lo <= i < lo + c.1 implies (#[trigger] rec.2[i]).work is Launch by {
        reveal(run_of_record);
        assert(run.0[i - lo].ix == run.0[i - lo].ix);
    }
    lemma_slice_held_from(given, s, rec.2, placed, e, c);
    lemma_slice_evidence(given.0, rec.2, e.0, c);
    lemma_slice_host_done(s, rec.2, placed, e, c);
}

/// **A slice whose entry holds less than the record's `seen` is refused**: if its call held no
/// `Done` of host unit `j`'s entry or a later one (it held nothing, or an older `Done`), its event
/// `i` could start before the host work it reads.
proof fn control_slice_holds_less<B: Backend>(
    s1: Sides<B>,
    ws: Seq<EventWork>,
    p2: Seq<(LogOwner, nat)>,
    held: Seq<HeldSets>,
    c: (HeldSets, nat),
    ij: (int, int),
)
    requires
        0 <= ij.1 < ij.0 && held.len() <= ij.0 < held.len() + c.1,
        ws[ij.0].owner is Device && ws[ij.1].work is Host && no_host_between(ws, ij.1, ij.0),
        forall|t: int, n: int|
            0 <= t < c.0.1.len() && p2[ij.1].1 <= n < log_of(s1, ws[ij.1].owner).len()
                ==> #[trigger] c.0.1[t] != entry_dones(
                s1.sid(),
                owner_id(s1, ws[ij.1].owner),
                #[trigger] log_of(s1, ws[ij.1].owner)[n],
            ),
    ensures
        !host_done_held(s1, ws, p2, held_sets_after_slice(held, c.0, c.1)),
{
    let h2 = held_sets_after_slice(held, c.0, c.1);
    let (i, j) = ij;
    assert(h2[i] == c.0);
    if host_done_held(s1, ws, p2, h2) {
        assert(h2[i] == h2[i] && ws[j] == ws[j]);
        assert(forall|j2: int| j < j2 < i ==> !(#[trigger] ws[j2].work is Host));
        let (t, n) = choose|t: int, n: int|
            #![trigger h2[i].1[t], log_of(s1, ws[j].owner)[n]]
            0 <= t < h2[i].1.len() && p2[j].1 <= n < log_of(s1, ws[j].owner).len() && h2[i].1[t]
                == entry_dones(s1.sid(), owner_id(s1, ws[j].owner), log_of(s1, ws[j].owner)[n]);
        assert(c.0.1[t] == h2[i].1[t]);
        assert(false);
    }
}

/// **A slice whose call held more than the record can name is refused**: a ticket, or a set from
/// none of the sources of `set_from`.
proof fn control_slice_holds_unnamed<B: Backend>(
    given: (Seq<TransferSlots<B>>, Option<SeenEnd>),
    s1: Sides<B>,
    ws: Seq<EventWork>,
    p2: Seq<(LogOwner, nat)>,
    held: Seq<HeldSets>,
    c: (HeldSets, nat),
    t: int,
)
    requires
        c.1 > 0,
        c.0.0.len() > 0 || (0 <= t < c.0.1.len() && !set_from(
            given.0,
            given.1,
            ws,
            p2,
            s1,
            held.len() as int,
            c.0.1[t],
        )),
    ensures
        !held_tokens_have_origin(
            given.0,
            given.1,
            ws,
            p2,
            held_sets_after_slice(held, c.0, c.1),
            s1,
        ),
{
    let h2 = held_sets_after_slice(held, c.0, c.1);
    let lo = held.len() as int;
    assert(h2[lo] == c.0);
    if held_tokens_have_origin(given.0, given.1, ws, p2, h2, s1) {
        assert(held_from_at(given.0, given.1, ws, p2, h2, s1, lo));
        if c.0.0.len() == 0 {
            assert(set_from(given.0, given.1, ws, p2, s1, lo, h2[lo].1[t]));
        }
    }
}

/// **An upload is in no slice**: it must hold its staging slot's last evidence too, which the
/// slice's one set of waits lacks (`c.0.1` is empty, or ends in another set), so it could overwrite
/// bytes that a copy still reads.
proof fn control_upload_in_slice<B: Backend>(
    slots: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    held: Seq<HeldSets>,
    c: (HeldSets, nat),
    i: int,
    d: usize,
)
    requires
        held.len() <= i < held.len() + c.1,
        ws[i].work is Upload && ws[i].owner == LogOwner::Device(d) && d < slots.len(),
        ({
            let st = slots[d as int].stage@;
            let last = st[st.len() - 1 - transfers_on_device_before(ws, d, i, true)].last@;
            last is Some && (c.0.1.len() == 0 || c.0.1.last() != last_sets::<B>(last).last())
        }),
    ensures
        !evidence_held(slots, ws, held_sets_after_slice(held, c.0, c.1)),
{
    let h2 = held_sets_after_slice(held, c.0, c.1);
    assert(h2[i] == c.0);
    if evidence_held(slots, ws, h2) {
        assert(event_holds_evidence(slots, ws, h2, i));
    }
}

} // verus!
