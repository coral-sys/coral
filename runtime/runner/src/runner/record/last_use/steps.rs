//! The steps of `last_use`: how the evidence of the slots (`slots_last`) and what the list's uses
//! knew (`slot_uses_knew_earlier`) go through each call of a session. One lemma a call;
//! `lemma_last_record` is the record's, whole or stopped half way.
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::placed::lemma_prev_on;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::arena::offsets_apart;

verus! {

// ---------------------------------------------------------------- The steps
/// **A fresh session**: no record, no read, no slot used yet.
pub proof fn lemma_last_open<'a, B: Backend>(s: Sides<B>, sl: Seq<TransferSlots<B>>)
    requires
        forall|d: int, j: int|
            0 <= d < sl.len() && 0 <= j < sl[d].stage@.len() ==> (
            #[trigger] sl[d].stage@[j]).last@ is None,
        forall|d: int, j: int|
            0 <= d < sl.len() && 0 <= j < sl[d].reads@.len() ==> (
            #[trigger] sl[d].reads@[j]).last@ is None,
    ensures
        slot_uses_knew_earlier(
            s,
            (Seq::<InvocationSubmission<'a>>::empty(), Seq::<LoggedHostRead>::empty()),
        ),
        slots_last(
            s,
            (Seq::<InvocationSubmission<'a>>::empty(), Seq::<LoggedHostRead>::empty()),
            sl,
        ),
{
    reveal(slot_uses_knew_earlier);
    reveal(slots_last);
    reveal(stage_last);
    reveal(box_last);
}

/// Two ranges that hold a byte each and share no offset do not have the same addresses.
proof fn lemma_offsets_differ(a: DevRange, b: DevRange)
    requires
        offsets_apart(a, b) && a.len() > 0 && b.len() > 0,
    ensures
        a.addrs() != b.addrs(),
{
    if a.addrs() == b.addrs() {
        assert(a.addrs().contains(a.addr()));
        assert(b.addrs().contains(b.addr()));
        assert(b.addrs().contains(a.addr()) && a.addrs().contains(b.addr()));
    }
}

/// **Slots that share no offset hold no range twice** (`slots_apart`): what the arena gives of
/// every slot that it made.
pub proof fn lemma_apart_ranges<B: Backend>(sl: Seq<TransferSlots<B>>)
    requires
        forall|d: int, j: int|
            0 <= d < sl.len() && 0 <= j < sl[d].stage@.len() ==> B::slot(
                &(#[trigger] sl[d].stage@[j]).slot,
            ).range.len() > 0,
        forall|d: int, j: int|
            0 <= d < sl.len() && 0 <= j < sl[d].reads@.len() ==> B::slot(
                &(#[trigger] sl[d].reads@[j]).slot,
            ).range.len() > 0,
        forall|d: int, j: int, d2: int, j2: int|
            0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].stage@.len() && 0 <= j2
                < sl[d2].stage@.len() && (d != d2 || j != j2) ==> offsets_apart(
                B::slot(&(#[trigger] sl[d].stage@[j]).slot).range,
                B::slot(&(#[trigger] sl[d2].stage@[j2]).slot).range,
            ),
        forall|d: int, j: int, d2: int, j2: int|
            0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].reads@.len() && 0 <= j2
                < sl[d2].reads@.len() && (d != d2 || j != j2) ==> offsets_apart(
                B::slot(&(#[trigger] sl[d].reads@[j]).slot).range,
                B::slot(&(#[trigger] sl[d2].reads@[j2]).slot).range,
            ),
        forall|d: int, j: int, d2: int, j2: int|
            0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].stage@.len() && 0 <= j2
                < sl[d2].reads@.len() ==> offsets_apart(
                B::slot(&(#[trigger] sl[d].stage@[j]).slot).range,
                B::slot(&(#[trigger] sl[d2].reads@[j2]).slot).range,
            ),
    ensures
        slots_apart(sl),
{
    reveal(slots_apart);
    assert forall|d: int, j: int, d2: int, j2: int|
        0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].stage@.len() && 0 <= j2
            < sl[d2].stage@.len() && B::slot(&(#[trigger] sl[d].stage@[j]).slot).range.addrs()
            == B::slot(&(#[trigger] sl[d2].stage@[j2]).slot).range.addrs() implies d == d2 && j
        == j2 by {
        if d != d2 || j != j2 {
            lemma_offsets_differ(
                B::slot(&sl[d].stage@[j].slot).range,
                B::slot(&sl[d2].stage@[j2].slot).range,
            );
        }
    }
    assert forall|d: int, j: int, d2: int, j2: int|
        0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].reads@.len() && 0 <= j2
            < sl[d2].reads@.len() && B::slot(&(#[trigger] sl[d].reads@[j]).slot).range.addrs()
            == B::slot(&(#[trigger] sl[d2].reads@[j2]).slot).range.addrs() implies d == d2 && j
        == j2 by {
        if d != d2 || j != j2 {
            lemma_offsets_differ(
                B::slot(&sl[d].reads@[j].slot).range,
                B::slot(&sl[d2].reads@[j2].slot).range,
            );
        }
    }
    assert forall|d: int, j: int, d2: int, j2: int|
        0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].stage@.len() && 0 <= j2
            < sl[d2].reads@.len() implies B::slot(&(#[trigger] sl[d].stage@[j]).slot).range.addrs()
        != B::slot(&(#[trigger] sl[d2].reads@[j2]).slot).range.addrs() by {
        lemma_offsets_differ(
            B::slot(&sl[d].stage@[j].slot).range,
            B::slot(&sl[d2].reads@[j2].slot).range,
        );
    }
}

/// **A new slot** at a range that no listed event or host read used starts without evidence.
pub proof fn lemma_new_last<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    d: usize,
)
    requires
        forall|u: (int, int)| !(#[trigger] uses(l.0, at, u)),
        forall|q: int| 0 <= q < l.1.len() ==> (#[trigger] l.1[q]).src.addrs() != at,
    ensures
        forall|x: StagingSlot<B>|
            B::slot(&x.slot).range.addrs() == at && x.last@ is None ==> #[trigger] stage_last(
                s,
                l.0,
                x,
                d,
            ),
        forall|x: Outbox<B>|
            B::slot(&x.slot).range.addrs() == at && x.last@ is None ==> #[trigger] box_last(
                s,
                l,
                x,
                d,
            ),
{
    reveal(stage_last);
    reveal(box_last);
}

/// **A call that added no use** (it waited, released, logged a `Saw` or made a slot; no log lost an
/// entry): the list and the slots' evidence stay as they were.
pub proof fn lemma_last_kept<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    sl: Seq<TransferSlots<B>>,
)
    requires
        slot_uses_knew_earlier(s.0, l),
        slots_last(s.0, l, sl),
        entries_stay(s.0, s.1),
        sl.len() <= usize::MAX,
    ensures
        slot_uses_knew_earlier(s.1, l),
        slots_last(s.1, l, sl),
{
    lemma_list_same(l);
    assert(slot_uses_knew_earlier(s.1, l)) by {
        reveal(slot_uses_knew_earlier);
        assert forall|at: ISet<Addr>, u: (int, int)| #[trigger] uses(l.0, at, u) implies use_knew(
            s.1,
            l,
            at,
            u,
        ) by {
            lemma_use_grows(s, l, l, at, u);
        }
        assert forall|q: int| 0 <= q < l.1.len() implies read_knew(s.1, l.0, #[trigger] l.1[q]) by {
            lemma_read_grows(s, l.0, l.0, l.1, l.1[q]);
        }
    }
    reveal(slots_last);
    assert forall|d: usize, j: int|
        d < sl.len() && 0 <= j < sl[d as int].stage@.len() implies stage_last(
        s.1,
        l.0,
        #[trigger] sl[d as int].stage@[j],
        d,
    ) by {
        lemma_stage_grows(s, l, l.0, sl[d as int].stage@[j], d);
    }
    assert forall|d: usize, j: int|
        d < sl.len() && 0 <= j < sl[d as int].reads@.len() implies box_last(
        s.1,
        l,
        #[trigger] sl[d as int].reads@[j],
        d,
    ) by {
        lemma_box_grows(s, l, l, sl[d as int].reads@[j], d);
    }
}

/// A list grew by nothing.
proof fn lemma_list_same<'a>(l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>))
    ensures
        list_grew(l, l),
{
    assert(l.0.subrange(0, l.0.len() as int) =~= l.0);
    assert(l.1.subrange(0, l.1.len() as int) =~= l.1);
}

/// **A staging slot back from its ticket**: the upload `u` that it carried is still its last use
/// (`upload_is_last_use`), so the upload's completion is the evidence of the slot's last use.
pub proof fn lemma_stage_back<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    x: StagingSlot<B>,
    u: (int, int),
    d: usize,
)
    requires
        upload_is_last_use(recs, B::slot(&x.slot).range.addrs(), u),
        log_owner_of(recs, u) == LogOwner::Device(d),
        x.last@ matches Some(c) && c.done().tokens() == done_of(s, recs, u),
    ensures
        stage_last(s, recs, x, d),
{
    reveal(upload_is_last_use);
    reveal(stage_last);
}

// ---------------------------------------------------------------- One record
/// The slots left: device by device, no more staging slots than the uploads placed left, no more
/// outboxes than the readbacks placed left, each at its old place with its range and evidence.
pub closed spec fn slots_left<B: Backend>(
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    ws: Seq<EventWork>,
    n: int,
) -> bool {
    &&& sl.1.len() == sl.0.len()
    &&& forall|d: usize|
        #![trigger sl.1[d as int]]
        d < sl.0.len() ==> {
            &&& sl.1[d as int].stage@.len() + transfers_on_device_before(ws, d, n, true)
                <= sl.0[d as int].stage@.len()
            &&& sl.1[d as int].reads@.len() + transfers_on_device_before(ws, d, n, false)
                <= sl.0[d as int].reads@.len()
            &&& forall|j: int|
                0 <= j < sl.1[d as int].stage@.len() ==> B::slot(
                    &(#[trigger] sl.1[d as int].stage@[j]).slot,
                ).range == B::slot(&sl.0[d as int].stage@[j].slot).range
                    && sl.1[d as int].stage@[j].last == sl.0[d as int].stage@[j].last
            &&& forall|j: int|
                0 <= j < sl.1[d as int].reads@.len() ==> B::slot(
                    &(#[trigger] sl.1[d as int].reads@[j]).slot,
                ).range == B::slot(&sl.0[d as int].reads@[j].slot).range
                    && sl.1[d as int].reads@[j].last == sl.0[d as int].reads@[j].last
        }
}

/// `slots_left` after a whole record, from what the runner says of the slots.
pub proof fn lemma_left_whole<B: Backend>(
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    ws: Seq<EventWork>,
)
    requires
        sl.1.len() == sl.0.len(),
        forall|d: int|
            0 <= d < sl.0.len() ==> staging_slots_preserved::<B>(sl.0[d], #[trigger] sl.1[d])
                && sl.1[d].reads@.is_prefix_of(sl.0[d].reads@),
        forall|d: usize|
            d < sl.0.len() ==> #[trigger] slots_used::<B>(sl.0[d as int], sl.1[d as int], ws, d),
    ensures
        slots_left(sl, ws, ws.len() as int),
{
    assert forall|d: usize| #![trigger sl.1[d as int]] d < sl.0.len() implies ({
        let (s0, s1) = (sl.0[d as int], sl.1[d as int]);
        &&& s1.stage@.len() + transfers_on_device_before(ws, d, ws.len() as int, true)
            <= s0.stage@.len()
        &&& s1.reads@.len() + transfers_on_device_before(ws, d, ws.len() as int, false)
            <= s0.reads@.len()
        &&& forall|j: int|
            0 <= j < s1.stage@.len() ==> B::slot(&(#[trigger] s1.stage@[j]).slot).range == B::slot(
                &s0.stage@[j].slot,
            ).range && s1.stage@[j].last == s0.stage@[j].last
        &&& forall|j: int| 0 <= j < s1.reads@.len() ==> #[trigger] s1.reads@[j] == s0.reads@[j]
    }) by {
        let (s0, s1) = (sl.0[d as int], sl.1[d as int]);
        assert(slots_used::<B>(s0, s1, ws, d) && staging_slots_preserved::<B>(s0, s1));
        lemma_used_terms(s0, s1, ws, d);
        assert forall|j: int| 0 <= j < s1.stage@.len() implies (#[trigger] s1.stage@[j]).last
            == s0.stage@[j].last by {
            lemma_stage_came_from(s0, s1, j);
        }
        assert forall|j: int| 0 <= j < s1.reads@.len() implies #[trigger] s1.reads@[j]
            == s0.reads@[j] by {
            assert(s1.reads@.is_prefix_of(s0.reads@));
        }
    }
}

/// More events have no fewer uploads (or readbacks) of a device, and at least one more if event `i`
/// is one.
proof fn lemma_count_mono(ws: Seq<EventWork>, d: usize, i: int, i2: int, upload: bool)
    requires
        0 <= i <= i2 <= ws.len(),
    ensures
        transfers_on_device_before(ws, d, i, upload) <= transfers_on_device_before(
            ws,
            d,
            i2,
            upload,
        ),
        i < i2 && ws[i].owner == LogOwner::Device(d) && (if upload {
            ws[i].work is Upload
        } else {
            ws[i].work is Read
        }) ==> transfers_on_device_before(ws, d, i, upload) < transfers_on_device_before(
            ws,
            d,
            i2,
            upload,
        ),
    decreases i2 - i,
{
    if i < i2 {
        lemma_count_mono(ws, d, i, i2 - 1, upload);
        if i == i2 - 1 {
            assert(transfers_on_device_before(ws, d, i2, upload) == transfers_on_device_before(
                ws,
                d,
                i2 - 1,
                upload,
            ) + 1 || !(ws[i].owner == LogOwner::Device(d) && (if upload {
                ws[i].work is Upload
            } else {
                ws[i].work is Read
            })));
        }
    }
}

/// The device whose slot event `i` of `ws` uses.
pub closed spec fn slot_dev(ws: Seq<EventWork>, i: int) -> usize {
    match ws[i].work {
        Doing::Host { dev, .. } => dev,
        _ => ws[i].owner->Device_0,
    }
}

/// Where the slot that event `i` uses stands among its device's: the number of slots of its kind
/// that the events before took.
pub closed spec fn slot_index_from_top(ws: Seq<EventWork>, i: int) -> int {
    transfers_on_device_before(ws, slot_dev(ws, i), i, !(ws[i].work is Read)) as int
}

/// What the runner's contract says of one slot use of a record: the slot it used among the given
/// ones, and that its call held that slot's evidence.
proof fn lemma_given_slot<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    held: Seq<HeldSets>,
    i: int,
    at: ISet<Addr>,
)
    requires
        evidence_held(sl, ws, held),
        0 <= i < held.len(),
        event_uses_slot(ws, i, at),
        ws[i].work is Host || ws[i].owner is Device,
        !is_host_cache_copy(ws[i].work),
    ensures
        slot_dev(ws, i) < sl.len(),
        slot_index_from_top(ws, i) >= 0,
        !(ws[i].work is Read) ==> ({
            let st = sl[slot_dev(ws, i) as int].stage@;
            let x = st[st.len() - 1 - slot_index_from_top(ws, i)];
            &&& slot_index_from_top(ws, i) < st.len() && B::slot(&x.slot).range.addrs() == at
            &&& x.last@ matches Some(c) ==> held[i].1.contains(c.done().tokens())
        }),
        ws[i].work is Read ==> ({
            let rs = sl[slot_dev(ws, i) as int].reads@;
            let x = rs[rs.len() - 1 - slot_index_from_top(ws, i)];
            &&& slot_index_from_top(ws, i) < rs.len() && B::slot(&x.slot).range.addrs() == at
            &&& x.last@ matches Some(dn) ==> held[i].1.contains(dn.tokens())
        }),
{
    assert(event_holds_evidence(sl, ws, held, i));
    lemma_event_evidence_terms(sl, ws, held, i);
    let h = held[i].1;
    match ws[i].work {
        Doing::Host { dev, dst, .. } => {
            let st = sl[dev as int].stage@;
            let x = st[st.len() - 1 - slot_index_from_top(ws, i)];
            if let Some(c) = x.last@ {
                assert(last_sets::<B>(x.last@).last() == c.done().tokens());
                assert(h[h.len() - 1] == c.done().tokens());
            }
        },
        Doing::Upload { fill, .. } => {
            let st = sl[slot_dev(ws, i) as int].stage@;
            let x = st[st.len() - 1 - slot_index_from_top(ws, i)];
            if let Some(c) = x.last@ {
                assert(last_sets::<B>(x.last@).last() == c.done().tokens());
                assert(h[h.len() - 1] == c.done().tokens());
            }
        },
        Doing::Read { dst, .. } => {
            let rs = sl[slot_dev(ws, i) as int].reads@;
            let x = rs[rs.len() - 1 - slot_index_from_top(ws, i)];
            if let Some(dn) = x.last@ {
                assert(box_sets(x.last@).last() == dn.tokens());
                assert(h[h.len() - 1] == dn.tokens());
            }
        },
        _ => {},
    }
}

/// The facts one record's step reads: the state before it, the slots it was given, and what its
/// submission did.
#[verifier::opaque]
pub closed spec fn record_facts<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: Seq<TransferSlots<B>>,
) -> bool {
    &&& slot_uses_knew_earlier(s.0, l) && slots_last(s.0, l, sl) && slots_apart(sl) && slots_fit(
        sl,
        s.0,
    ) && sl.len() <= usize::MAX
    &&& same_owners(s.0, s.1) && placed_ok(s, x.k, x.ws, x.placed, x.placed.len() as int)
    &&& entries_match_events(k, (x.k, x.frame, x.ws), s.1, x.placed, (x.held, x.left))
    &&& works_fit(x.ws, k.1.len() as nat, s.0)
    &&& evidence_held(sl, x.ws, x.held) && host_done_held(s.1, x.ws, x.placed, x.held)
    &&& host_cache_evidences_are_last(s.0, l, sl) && kept_apart(sl) && kept_held(
        sl,
        x.ws,
        x.held,
        x.left,
    ) && backs_filled(sl, x.ws, x.placed.len() as int)
}

/// `record_facts` from its parts: the session's state before the record, and what `submit_record`
/// gives on `Ok`, or on `Err` of the events it placed.
pub proof fn lemma_record_facts<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: Seq<TransferSlots<B>>,
)
    requires
        slot_uses_knew_earlier(s.0, l) && slots_last(s.0, l, sl) && slots_apart(sl) && slots_fit(
            sl,
            s.0,
        ) && sl.len() <= usize::MAX,
        same_owners(s.0, s.1) && placed_ok(s, x.k, x.ws, x.placed, x.placed.len() as int),
        entries_match_events(k, (x.k, x.frame, x.ws), s.1, x.placed, (x.held, x.left)),
        works_fit(x.ws, k.1.len() as nat, s.0),
        evidence_held(sl, x.ws, x.held) && host_done_held(s.1, x.ws, x.placed, x.held),
        // The kept slots: their evidence before the record, each at a range of its own, what each
        // copy held, and none sent that no copy filled.
        host_cache_evidences_are_last(s.0, l, sl) && kept_apart(sl) && kept_held(
            sl,
            x.ws,
            x.held,
            x.left,
        ) && backs_filled(sl, x.ws, x.placed.len() as int),
    ensures
        record_facts(k, s, l, x, sl),
{
    reveal(record_facts);
}

/// What the steps about kept slots read of `record_facts`.
pub(super) proof fn lemma_facts_kept<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: Seq<TransferSlots<B>>,
)
    requires
        record_facts(k, s, l, x, sl),
    ensures
        slot_uses_knew_earlier(s.0, l) && host_cache_evidences_are_last(s.0, l, sl) && kept_apart(
            sl,
        ) && entries_stay(s.0, s.1) && x.placed.len() <= x.ws.len(),
{
    reveal(record_facts);
    lemma_placed_stay(s, x, x.placed.len() as int);
}

/// One slot use `i` of the new record: where its slot lies, and the device or host that it runs on.
pub(super) proof fn lemma_new_use<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: Seq<TransferSlots<B>>,
    i: int,
    at: ISet<Addr>,
)
    requires
        record_facts(k, s, l, x, sl),
        0 <= i < x.placed.len(),
        event_uses_slot(x.ws, i, at),
    ensures
        i < x.ws.len() && x.held.len() == x.placed.len(),
        x.ws[i].work is Host || x.ws[i].work is Upload || x.ws[i].work is Read
            || is_host_cache_copy(x.ws[i].work),
        x.ws[i].work is Host ==> x.ws[i].owner is Host && on_host_owner(
            at,
            owner_id(s.0, x.ws[i].owner),
        ),
        !(x.ws[i].work is Host) ==> x.ws[i].owner == LogOwner::Device(slot_dev(x.ws, i)),
        x.ws[i].work matches Doing::Upload { fill, .. } ==> 0 <= fill < i
            && x.ws[fill as int].work is Host,
        exists|a: Addr| #[trigger] at.contains(a),
        slot_dev(x.ws, i) < sl.len() && slot_index_from_top(x.ws, i) >= 0,
        x.ws[i].work is Host || x.ws[i].work is Upload ==> ({
            let st = sl[slot_dev(x.ws, i) as int].stage@;
            let y = st[st.len() - 1 - slot_index_from_top(x.ws, i)];
            &&& slot_index_from_top(x.ws, i) < st.len() && B::slot(&y.slot).range.addrs() == at
                && stage_last(s.0, l.0, y, slot_dev(x.ws, i))
            &&& y.last@ matches Some(c) ==> x.held[i].1.contains(c.done().tokens())
        }),
        x.ws[i].work is Read ==> ({
            let rs = sl[slot_dev(x.ws, i) as int].reads@;
            let y = rs[rs.len() - 1 - slot_index_from_top(x.ws, i)];
            &&& slot_index_from_top(x.ws, i) < rs.len() && B::slot(&y.slot).range.addrs() == at
                && box_last(s.0, l, y, slot_dev(x.ws, i))
            &&& y.last@ matches Some(dn) ==> x.held[i].1.contains(dn.tokens())
        }),
        is_host_cache_copy(x.ws[i].work) ==> kept_last::new_kept_use(s.0, l, x, sl, i, at),
{
    reveal(record_facts);
    assert(x.ws[i].work is Host || x.ws[i].owner is Device);
    let d = slot_dev(x.ws, i);
    if is_host_cache_copy(x.ws[i].work) {
        kept_last::lemma_new_kept_use(s.0, l, x, sl, i, at);
        return;
    }
    lemma_given_slot(sl, x.ws, x.held, i, at);
    reveal(slots_last);
    reveal(slots_apart);
    if x.ws[i].work is Read {
        let rs = sl[d as int].reads@;
        assert(box_last(s.0, l, rs[rs.len() - 1 - slot_index_from_top(x.ws, i)], d));
        lemma_first_byte(B::slot(&rs[rs.len() - 1 - slot_index_from_top(x.ws, i)].slot).range);
    } else {
        let st = sl[d as int].stage@;
        assert(stage_last(s.0, l.0, st[st.len() - 1 - slot_index_from_top(x.ws, i)], d));
        lemma_first_byte(B::slot(&st[st.len() - 1 - slot_index_from_top(x.ws, i)].slot).range);
        reveal(slots_fit);
        assert(staged_for::<B>(
            st,
            (s.0.devices()[d as int].view().device, s.0.devices()[d as int].view().number),
            s.0.devices()[d as int].view().host,
            s.0.sid(),
        ));
        assert(B::slot(&st[st.len() - 1 - slot_index_from_top(x.ws, i)].slot).device
            == s.0.devices()[d as int].view().device);
    }
}

/// A kept slot is used once by a record, and no other kind of item uses it.
proof fn lemma_kept_once<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: Seq<TransferSlots<B>>,
    ii: (int, int),
    at: ISet<Addr>,
)
    requires
        record_facts(k, s, l, x, sl) && kept_apart(sl),
        0 <= ii.0 < ii.1 < x.placed.len(),
        event_uses_slot(x.ws, ii.0, at) && event_uses_slot(x.ws, ii.1, at),
        is_host_cache_copy(x.ws[ii.0].work) || is_host_cache_copy(x.ws[ii.1].work),
    ensures
        false,
{
    let (i, i2) = ii;
    lemma_new_use(k, s, l, x, sl, i, at);
    lemma_new_use(k, s, l, x, sl, i2, at);
    let (d, d2) = (slot_dev(x.ws, i), slot_dev(x.ws, i2));
    reveal(kept_apart);
    if is_host_cache_copy(x.ws[i].work) && is_host_cache_copy(x.ws[i2].work) {
        let (ks, ks2) = (sl[d as int].kept@, sl[d2 as int].kept@);
        let (j, j2) = (
            ks.len() - 1 - host_cache_copies_before(x.ws, d, i),
            ks2.len() - 1 - host_cache_copies_before(x.ws, d2, i2),
        );
        assert(B::slot(&ks[j].slot).range.addrs() == B::slot(&ks2[j2].slot).range.addrs());
        assert(d == d2 && j == j2);
        kept_last::lemma_taken_mono(x.ws, d, i, i2);
    } else {
        let (a, b) = if is_host_cache_copy(x.ws[i].work) {
            (i, i2)
        } else {
            (i2, i)
        };
        let (da, db) = (slot_dev(x.ws, a), slot_dev(x.ws, b));
        let ks = sl[da as int].kept@;
        let j = ks.len() - 1 - host_cache_copies_before(x.ws, da, a);
        if x.ws[b].work is Read {
            let rs = sl[db as int].reads@;
            assert(B::slot(&ks[j].slot).range.addrs() != B::slot(
                &rs[rs.len() - 1 - slot_index_from_top(x.ws, b)].slot,
            ).range.addrs());
        } else {
            let st = sl[db as int].stage@;
            assert(B::slot(&ks[j].slot).range.addrs() != B::slot(
                &st[st.len() - 1 - slot_index_from_top(x.ws, b)].slot,
            ).range.addrs());
        }
    }
}

/// Two uses of one slot in the new record: neither is a readback, and the earlier is a host unit.
proof fn lemma_new_pair<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: Seq<TransferSlots<B>>,
    ii: (int, int),
    at: ISet<Addr>,
)
    requires
        record_facts(k, s, l, x, sl),
        0 <= ii.0 < ii.1 < x.placed.len(),
        event_uses_slot(x.ws, ii.0, at),
        event_uses_slot(x.ws, ii.1, at),
    ensures
        x.ws[ii.0].work is Host,
        !(x.ws[ii.1].work is Read) && !is_host_cache_copy(x.ws[ii.1].work),
{
    let (i, i2) = ii;
    lemma_new_use(k, s, l, x, sl, i, at);
    lemma_new_use(k, s, l, x, sl, i2, at);
    if is_host_cache_copy(x.ws[i].work) || is_host_cache_copy(x.ws[i2].work) {
        assert(kept_apart(sl)) by {
            reveal(record_facts);
        }
        lemma_kept_once(k, s, l, x, sl, ii, at);
        return;
    }
    let (d, d2) = (slot_dev(x.ws, i), slot_dev(x.ws, i2));
    let up = !(x.ws[i].work is Read);
    assert(slots_apart(sl)) by {
        reveal(record_facts);
    }
    reveal(slots_apart);
    let (st, rs, st2, rs2) = (
        sl[d as int].stage@,
        sl[d as int].reads@,
        sl[d2 as int].stage@,
        sl[d2 as int].reads@,
    );
    let (a, a2) = (slot_index_from_top(x.ws, i), slot_index_from_top(x.ws, i2));
    if x.ws[i].work is Read {
        if x.ws[i2].work is Read {
            assert(rs[rs.len() - 1 - a] == rs[rs.len() - 1 - a] && rs2[rs2.len() - 1 - a2]
                == rs2[rs2.len() - 1 - a2]);
            assert(d == d2 && a == a2);
        } else {
            assert(B::slot(&st2[st2.len() - 1 - a2].slot).range.addrs() != B::slot(
                &rs[rs.len() - 1 - a].slot,
            ).range.addrs());
        }
    } else if x.ws[i2].work is Read {
        assert(B::slot(&st[st.len() - 1 - a].slot).range.addrs() != B::slot(
            &rs2[rs2.len() - 1 - a2].slot,
        ).range.addrs());
    } else {
        assert(st[st.len() - 1 - a] == st[st.len() - 1 - a] && st2[st2.len() - 1 - a2]
            == st2[st2.len() - 1 - a2]);
        assert(d == d2 && a == a2);
    }
    lemma_count_mono(x.ws, d, i, i2, up);
}

/// What a fill or an upload of the new record knew of the uploads before its record: its slot's
/// evidence covers them.
proof fn lemma_stage_knew<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    recs2: Seq<InvocationSubmission<'a>>,
    y: StagingSlot<B>,
    d: usize,
    ts: Seq<ISet<Know>>,
)
    requires
        slot_uses_knew_earlier(s.0, l),
        entries_stay(s.0, s.1),
        l.0.is_prefix_of(recs2),
        stage_last(s.0, l.0, y, d),
        y.last@ matches Some(c) ==> ts.contains(c.done().tokens()),
    ensures
        knew_uploads(s.1, recs2, B::slot(&y.slot).range.addrs(), l.0.len() as int, ts),
{
    let at = B::slot(&y.slot).range.addrs();
    let recs = l.0;
    reveal(stage_last);
    reveal(knew_uploads);
    let p = recs.len() as int;
    assert forall|u: (int, int)| #[trigger]
        uses(recs2, at, u) && listed_action(recs2, u) is Upload && u.0 < p implies exists|
        w: (int, int),
    | #[trigger]
        upload_since(s.1, recs2, at, (u, p), w, ts) by {
        lemma_uses_grow(s, recs, recs2, at, u);
        assert(uses(recs, at, u) && listed_action(recs, u) is Upload);
        let c = y.last@->Some_0;
        let w = choose|w: (int, int)| #[trigger]
            last_upload(recs, at, w) && log_owner_of(recs, w) == LogOwner::Device(d)
                && c.done().tokens() == done_of(s.0, recs, w);
        lemma_uses_grow(s, recs, recs2, at, w);
        lemma_knew_at(s.0, l, at, w);
        reveal(upload_since);
        assert(upload_since(s.1, recs2, at, (u, p), w, ts));
    }
}

/// What a readback of the new record knew of the host reads so far: its outbox's evidence covers
/// them.
proof fn lemma_box_knew<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    y: Outbox<B>,
    d: usize,
    ts: Seq<ISet<Know>>,
)
    requires
        slot_uses_knew_earlier(s.0, l),
        entries_stay(s.0, s.1),
        box_last(s.0, l, y, d),
        y.last@ matches Some(dn) ==> ts.contains(dn.tokens()),
    ensures
        knew_reads(s.1, l.1, B::slot(&y.slot).range.addrs(), l.0.len() as int, ts),
{
    let at = B::slot(&y.slot).range.addrs();
    reveal(box_last);
    reveal(knew_reads);
    assert forall|q: int|
        0 <= q < l.1.len() && (#[trigger] l.1[q]).src.addrs() == at && l.1[q].at.step
            < l.0.len() implies exists|q2: int| #[trigger] read_since(s.1, l.1, at, q, q2, ts) by {
        let dn = y.last@->Some_0;
        let q2 = choose|q2: int| #[trigger]
            is_last_read_at(l.1, at, q2) && dn.tokens() == read_done(s.0, l.1[q2]);
        lemma_read_knew_at(s.0, l, q2);
        lemma_read_done_stays(s, l.1[q2]);
        reveal(read_since);
        assert(read_since(s.1, l.1, at, q, q2, ts));
    }
}

/// The latest host unit of `ws` before event `i`, no earlier than host unit `f`.
proof fn lemma_latest_host(ws: Seq<EventWork>, f: int, i: int) -> (j: int)
    requires
        0 <= f < i <= ws.len(),
        ws[f].work is Host,
    ensures
        f <= j < i,
        ws[j].work is Host,
        forall|j2: int| j < j2 < i ==> !(#[trigger] ws[j2].work is Host),
    decreases i,
{
    if ws[i - 1].work is Host {
        i - 1
    } else {
        lemma_latest_host(ws, f, i - 1)
    }
}

/// An upload of the new record held the `Done` of its fill or of a later host unit of the record:
/// the runner holds the latest host unit's, and every entry of that host's log from the fill on is
/// this record's.
proof fn lemma_fill_knew<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: Seq<TransferSlots<B>>,
    i: int,
    at: ISet<Addr>,
)
    requires
        record_facts(k, s, l, x, sl),
        0 <= i < x.placed.len(),
        event_uses_slot(x.ws, i, at),
        x.ws[i].work is Upload,
    ensures
        knew_fill(s.1, x, i, x.held[i].1),
{
    lemma_new_use(k, s, l, x, sl, i, at);
    reveal(record_facts);
    let f = x.ws[i].work->Upload_fill as int;
    let j = lemma_latest_host(x.ws, f, i);
    assert(x.ws[i].owner is Device);
    assert(x.held[i] == x.held[i] && x.ws[j].work is Host);
    let (t, n) = choose|t: int, n: int|
        #![trigger x.held[i].1[t], log_of(s.1, x.ws[j].owner)[n]]
        0 <= t < x.held[i].1.len() && x.placed[j].1 <= n < log_of(s.1, x.ws[j].owner).len()
            && x.held[i].1[t] == entry_dones(
            s.1.sid(),
            owner_id(s.1, x.ws[j].owner),
            log_of(s.1, x.ws[j].owner)[n],
        );
    let owner = x.ws[j].owner;
    assert(x.placed[j].0 == owner && owner_in(s.0, owner));
    lemma_placed_after(s, x, j);
    lemma_new_entry_placed(s, x.k, x.ws, x.placed, owner, n as nat, x.placed.len() as int);
    let j2 = choose|j2: int|
        0 <= j2 < x.placed.len() && #[trigger] x.placed[j2] == (owner, n as nat);
    assert(x.placed[j2].0 == x.ws[j2].owner);
    assert(x.ws[f].owner == owner);
    assert(owner is Host);
    assert(x.ws[j2].work is Host);
    assert(x.held[i].1.contains(x.held[i].1[t]));
    reveal(fill_since);
    reveal(knew_fill);
    assert(fill_since(s.1, x, i, (j, j2), x.held[i].1));
}

/// A record's entries stand after the entries its logs had.
pub(in crate::runner::record) proof fn lemma_placed_after<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    x: InvocationSubmission<'a>,
    i: int,
)
    requires
        placed_ok(s, x.k, x.ws, x.placed, x.placed.len() as int),
        0 <= i < x.placed.len(),
    ensures
        log_of(s.0, x.ws[i].owner).len() <= x.placed[i].1 < log_of(s.1, x.ws[i].owner).len(),
    decreases i,
{
    reveal(starts_entry);
    assert(x.placed[i].0 == x.ws[i].owner);
    if !starts_entry(x.placed, i) {
        lemma_prev_on(x.placed, x.placed[i].0, i);
        let j = prev_on(x.placed, x.placed[i].0, i);
        lemma_placed_after(s, x, j);
        assert(x.placed[j].0 == x.ws[j].owner);
    }
}

/// A replay's entry holds launches only.
pub(in crate::runner::record) proof fn lemma_replayed_launch<'a>(
    rec: (nat, InvocationFrame, Seq<EventWork<'a>>),
    i: int,
    dev: DeviceId,
    e: Submission,
    caps: IMap<nat, RecordedGraph>,
    held: Seq<HeldSets>,
)
    requires
        replay_covers_event(rec, i, dev, e, caps, held),
    ensures
        rec.2[i].work is Launch,
{
    reveal(replay_covers_event);
    reveal(run_of_record);
    let fr = choose|fr: (int, Seq<RunEvent>, ISet<(int, int)>)|
        run_of_record(rec, fr.0, fr.1, dev) && fr.0 <= i < fr.0 + fr.1.len()
            && #[trigger] replay_of(rec, fr, e, caps, held);
    let (first, run) = (fr.0, fr.1);
    let q = i - first;
    assert(run[q].ix == run[q].ix);
    assert(rec.2[first + q].work is Launch);
    assert(first + q == i);
}

/// What `entry_matches_event` gives of an entry that is no replay: an `Op` of the event's
/// occurrence, with what its call held.
proof fn lemma_says_op<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork<'a>>),
    i: int,
    who: (SessionId, DeviceId, bool),
    e: Submission,
    held: HeldSets,
    left: SlotBytesLeft,
)
    requires
        entry_matches_event(k, rec, i, who, e, held, left),
        !(e is Replay),
    ensures
        e is Op && e->Op_at == occurrence(rec.0, rec.2[i]) && entry_waits(e) == waits_of(
            who.0,
            held.0,
            held.1,
        ) && entry_known(e) == known_of(held.0, held.1),
{
    reveal(entry_matches_event);
    reveal(entry_has);
}

/// A placed slot use of the new record is an `Op` that waits on and knows what its call held.
proof fn lemma_new_entry<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: Seq<TransferSlots<B>>,
    i: int,
)
    requires
        record_facts(k, s, l, x, sl),
        0 <= i < x.placed.len(),
        !(x.ws[i].work is Launch),
    ensures
        ({
            let e = log_of(s.1, x.ws[i].owner)[x.placed[i].1 as int];
            &&& owner_in(s.1, x.ws[i].owner) && x.placed[i].1 < log_of(s.1, x.ws[i].owner).len()
            &&& e is Op && e->Op_at == occurrence(x.k, x.ws[i]) && entry_waits(e) == waits_of(
                s.1.sid(),
                x.held[i].0,
                x.held[i].1,
            ) && entry_known(e) == known_of(x.held[i].0, x.held[i].1)
            &&& entry_stream(e) == Some(queue_of(s.1.uses_copy_stream(), x.ws[i].work))
        }),
{
    reveal(record_facts);
    lemma_placed_stay(s, x, x.placed.len() as int);
    assert(x.placed[i].0 == x.ws[i].owner);
    assert(owner_in(s.0, x.ws[i].owner));
    let e = log_of(s.1, x.placed[i].0)[x.placed[i].1 as int];
    let rec = (x.k, x.frame, x.ws);
    let dev = owner_id(s.1, x.ws[i].owner);
    if e is Replay {
        lemma_replayed_launch(rec, i, dev, e, captures_of(s.1, x.placed[i].0), x.held);
    }
    lemma_says_op(k, rec, i, (s.1.sid(), dev, s.1.uses_copy_stream()), e, x.held[i], x.left);
    reveal(entry_matches_event);
}

/// One slot use of the new record knew the uses before it.
proof fn lemma_new_knew<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: Seq<TransferSlots<B>>,
    i: int,
    at: ISet<Addr>,
)
    requires
        record_facts(k, s, l, x, sl),
        0 <= i < x.placed.len(),
        event_uses_slot(x.ws, i, at),
    ensures
        use_knew(s.1, (l.0.push(x), l.1), at, (l.0.len() as int, i)),
{
    let recs2 = l.0.push(x);
    let u = (l.0.len() as int, i);
    assert(recs2[u.0] == x);
    assert(recs2.subrange(0, l.0.len() as int) =~= l.0);
    lemma_new_use(k, s, l, x, sl, i, at);
    lemma_new_entry(k, s, l, x, sl, i);
    assert(slot_uses_knew_earlier(s.0, l) && entries_stay(s.0, s.1) && owner_in(s.0, x.ws[i].owner))
        by {
        reveal(record_facts);
        lemma_placed_stay(s, x, x.placed.len() as int);
        assert(x.placed[i].0 == x.ws[i].owner);
    }
    let d = slot_dev(x.ws, i);
    if x.ws[i].work is Read {
        let rs = sl[d as int].reads@;
        lemma_box_knew(s, l, rs[rs.len() - 1 - slot_index_from_top(x.ws, i)], d, x.held[i].1);
    } else if is_host_cache_copy(x.ws[i].work) {
        lemma_kept_knew(s, l, recs2, host_cache_slot_of_event(sl, x.ws, i), d, x.held[i].1);
        reveal(refill_knew);
        reveal(sent_back_knew);
    } else {
        let st = sl[d as int].stage@;
        lemma_stage_knew(
            s,
            l,
            recs2,
            st[st.len() - 1 - slot_index_from_top(x.ws, i)],
            d,
            x.held[i].1,
        );
        if x.ws[i].work is Upload {
            lemma_fill_knew(k, s, l, x, sl, i, at);
        }
    }
    reveal(use_knew);
}

/// A slot use of the new record and an older use of the same slot agree.
proof fn lemma_new_old<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: Seq<TransferSlots<B>>,
    iv: (int, (int, int)),
    at: ISet<Addr>,
)
    requires
        record_facts(k, s, l, x, sl),
        0 <= iv.0 < x.placed.len(),
        event_uses_slot(x.ws, iv.0, at),
        uses(l.0, at, iv.1),
    ensures
        (listed_action(l.0, iv.1) is Read) == (x.ws[iv.0].work is Read),
        !(listed_action(l.0, iv.1) is Host) && !(x.ws[iv.0].work is Host) ==> log_owner_of(
            l.0,
            iv.1,
        ) == x.ws[iv.0].owner,
        is_host_cache_copy(listed_action(l.0, iv.1)) == is_host_cache_copy(x.ws[iv.0].work),
{
    let (i, v) = iv;
    lemma_new_use(k, s, l, x, sl, i, at);
    let d = slot_dev(x.ws, i);
    assert(use_knew(s.0, l, at, v)) by {
        reveal(record_facts);
        reveal(slot_uses_knew_earlier);
    }
    reveal(use_knew);
    reveal(stage_last);
    reveal(box_last);
    if is_host_cache_copy(x.ws[i].work) {
        reveal(kept_last);
        assert(kept_of(l, at, d));
    } else if x.ws[i].work is Read {
        let rs = sl[d as int].reads@;
        assert(slot_only_outbox_of(l.0, at, d));
    } else {
        let st = sl[d as int].stage@;
        let y = st[st.len() - 1 - slot_index_from_top(x.ws, i)];
        assert(no_box(l.0, at));
        if listed_action(l.0, v) is Upload {
            let c = y.last@->Some_0;
            let w = choose|w: (int, int)| #[trigger]
                last_upload(l.0, at, w) && log_owner_of(l.0, w) == LogOwner::Device(d)
                    && c.done().tokens() == done_of(s.0, l.0, w);
            assert(uses(l.0, at, v));
        }
    }
}

/// Every pair of uses of one slot in the longer list agrees.
pub(super) proof fn lemma_agree_record<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: Seq<TransferSlots<B>>,
    at: ISet<Addr>,
    uv: ((int, int), (int, int)),
)
    requires
        record_facts(k, s, l, x, sl),
        uses(l.0.push(x), at, uv.0),
        uses(l.0.push(x), at, uv.1),
    ensures
        uses_agree(l.0.push(x), uv.0, uv.1),
{
    let (u, v) = uv;
    let recs2 = l.0.push(x);
    let p = l.0.len() as int;
    assert(recs2[p] == x);
    assert(recs2.subrange(0, p) =~= l.0);
    reveal(uses_agree);
    if u.0 < p {
        lemma_uses_grow(s, l.0, recs2, at, u);
    }
    if v.0 < p {
        lemma_uses_grow(s, l.0, recs2, at, v);
    }
    if u.0 < p && v.0 < p {
        assert(uses_agree(l.0, u, v)) by {
            reveal(record_facts);
            reveal(slot_uses_knew_earlier);
        }
    } else if v.0 < p {
        lemma_new_old(k, s, l, x, sl, (u.1, v), at);
    } else if u.0 < p {
        lemma_new_old(k, s, l, x, sl, (v.1, u), at);
    } else {
        lemma_new_use(k, s, l, x, sl, u.1, at);
        lemma_new_use(k, s, l, x, sl, v.1, at);
        if u.1 < v.1 {
            lemma_new_pair(k, s, l, x, sl, (u.1, v.1), at);
        } else if v.1 < u.1 {
            lemma_new_pair(k, s, l, x, sl, (v.1, u.1), at);
        }
    }
}

/// **One record submitted, whole or stopped half way**: every use of a slot in the list, the
/// record's own too, knew the uses before it.
pub proof fn lemma_last_record<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: Seq<TransferSlots<B>>,
)
    requires
        record_facts(k, s, l, x, sl),
    ensures
        slot_uses_knew_earlier(s.1, (l.0.push(x), l.1)),
{
    let recs2 = l.0.push(x);
    let l2 = (recs2, l.1);
    let p = l.0.len() as int;
    assert(recs2[p] == x);
    assert(recs2.subrange(0, p) =~= l.0);
    lemma_list_same(l);
    assert(slot_uses_knew_earlier(s.0, l) && entries_stay(s.0, s.1)) by {
        reveal(record_facts);
        lemma_placed_stay(s, x, x.placed.len() as int);
    }
    assert forall|at: ISet<Addr>, u: (int, int)| #[trigger] uses(recs2, at, u) implies use_knew(
        s.1,
        l2,
        at,
        u,
    ) by {
        if u.0 < p {
            lemma_uses_grow(s, l.0, recs2, at, u);
            lemma_use_grows(s, l, l2, at, u);
        } else {
            lemma_new_knew(k, s, l, x, sl, u.1, at);
        }
    }
    assert forall|at: ISet<Addr>, u: (int, int), v: (int, int)| #[trigger]
        uses(recs2, at, u) && #[trigger] uses(recs2, at, v) implies uses_agree(recs2, u, v) by {
        lemma_agree_record(k, s, l, x, sl, at, (u, v));
    }
    assert forall|q: int| 0 <= q < l.1.len() implies read_knew(s.1, recs2, #[trigger] l.1[q]) by {
        reveal(slot_uses_knew_earlier);
        lemma_read_grows(s, l.0, recs2, l.1, l.1[q]);
    }
    reveal(slot_uses_knew_earlier);
}

/// **The slots that a record left still carry the evidence of their last use**: the record's
/// uploads and readbacks used the others.
pub proof fn lemma_last_left<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
)
    requires
        record_facts(k, s, l, x, sl.0),
        slots_left(sl, x.ws, x.placed.len() as int),
    ensures
        slots_last(s.1, (l.0.push(x), l.1), sl.1),
{
    let recs2 = l.0.push(x);
    let l2 = (recs2, l.1);
    let p = l.0.len() as int;
    let n = x.placed.len() as int;
    assert(recs2[p] == x);
    assert(recs2.subrange(0, p) =~= l.0);
    assert(l.1.subrange(0, l.1.len() as int) =~= l.1);
    assert(slot_uses_knew_earlier(s.0, l) && slots_last(s.0, l, sl.0) && slots_apart(sl.0)
        && entries_stay(s.0, s.1) && n <= x.ws.len()) by {
        reveal(record_facts);
        lemma_placed_stay(s, x, n);
    }
    reveal(slots_last);
    assert forall|d: usize, j: int|
        d < sl.1.len() && 0 <= j < sl.1[d as int].stage@.len() implies stage_last(
        s.1,
        recs2,
        #[trigger] sl.1[d as int].stage@[j],
        d,
    ) by {
        let y = sl.0[d as int].stage@[j];
        let at = B::slot(&y.slot).range.addrs();
        assert(stage_last(s.0, l.0, y, d));
        assert forall|v: (int, int)| #[trigger]
            uses(recs2, at, v) && v.0 >= p implies listed_action(recs2, v) is Host by {
            lemma_new_use(k, s, l, x, sl.0, v.1, at);
            let d2 = slot_dev(x.ws, v.1);
            let a2 = slot_index_from_top(x.ws, v.1);
            reveal(slots_apart);
            let (st2, rs2) = (sl.0[d2 as int].stage@, sl.0[d2 as int].reads@);
            if is_host_cache_copy(x.ws[v.1].work) {
                assert(kept_apart(sl.0)) by {
                    reveal(record_facts);
                }
                reveal(kept_apart);
                let ks2 = sl.0[d2 as int].kept@;
                assert(B::slot(
                    &ks2[ks2.len() - 1 - host_cache_copies_before(x.ws, d2, v.1)].slot,
                ).range.addrs() != B::slot(&sl.0[d as int].stage@[j].slot).range.addrs());
            } else if x.ws[v.1].work is Read {
                assert(B::slot(&sl.0[d as int].stage@[j].slot).range.addrs() != B::slot(
                    &rs2[rs2.len() - 1 - a2].slot,
                ).range.addrs());
            } else if x.ws[v.1].work is Upload {
                assert(st2[st2.len() - 1 - a2] == st2[st2.len() - 1 - a2]
                    && sl.0[d as int].stage@[j] == y);
                assert(d2 == d && st2.len() - 1 - a2 == j);
                lemma_count_mono(x.ws, d, v.1, n, true);
            }
        }
        lemma_stage_grows(s, l, recs2, y, d);
        lemma_stage_same(s.1, recs2, y, sl.1[d as int].stage@[j], d);
    }
    assert forall|d: usize, j: int|
        d < sl.1.len() && 0 <= j < sl.1[d as int].reads@.len() implies box_last(
        s.1,
        l2,
        #[trigger] sl.1[d as int].reads@[j],
        d,
    ) by {
        let y = sl.0[d as int].reads@[j];
        let at = B::slot(&y.slot).range.addrs();
        assert(box_last(s.0, l, y, d));
        assert forall|v: (int, int)| #[trigger] uses(recs2, at, v) implies v.0 < p by {
            if v.0 >= p {
                lemma_new_use(k, s, l, x, sl.0, v.1, at);
                let d2 = slot_dev(x.ws, v.1);
                let a2 = slot_index_from_top(x.ws, v.1);
                reveal(slots_apart);
                let (st2, rs2) = (sl.0[d2 as int].stage@, sl.0[d2 as int].reads@);
                if x.ws[v.1].work is Read {
                    assert(rs2[rs2.len() - 1 - a2] == rs2[rs2.len() - 1 - a2]
                        && sl.0[d as int].reads@[j] == y);
                    assert(d2 == d && rs2.len() - 1 - a2 == j);
                    lemma_count_mono(x.ws, d, v.1, n, false);
                } else if is_host_cache_copy(x.ws[v.1].work) {
                    assert(kept_apart(sl.0)) by {
                        reveal(record_facts);
                    }
                    reveal(kept_apart);
                    let ks2 = sl.0[d2 as int].kept@;
                    assert(B::slot(
                        &ks2[ks2.len() - 1 - host_cache_copies_before(x.ws, d2, v.1)].slot,
                    ).range.addrs() != B::slot(&sl.0[d as int].reads@[j].slot).range.addrs());
                } else {
                    assert(B::slot(&st2[st2.len() - 1 - a2].slot).range.addrs() != B::slot(
                        &sl.0[d as int].reads@[j].slot,
                    ).range.addrs());
                }
            }
        }
        lemma_box_grows(s, l, l2, y, d);
        lemma_box_same(s.1, l2, y, sl.1[d as int].reads@[j], d);
    }
}

/// `stage_last` reads a slot's range and evidence only.
proof fn lemma_stage_same<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    y: StagingSlot<B>,
    y2: StagingSlot<B>,
    d: usize,
)
    requires
        stage_last(s, recs, y, d),
        B::slot(&y2.slot).range == B::slot(&y.slot).range,
        y2.last == y.last,
    ensures
        stage_last(s, recs, y2, d),
{
    reveal(stage_last);
}

/// `box_last` reads an outbox's range and evidence only.
proof fn lemma_box_same<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    y: Outbox<B>,
    y2: Outbox<B>,
    d: usize,
)
    requires
        box_last(s, l, y, d),
        B::slot(&y2.slot).range == B::slot(&y.slot).range,
        y2.last == y.last,
    ensures
        box_last(s, l, y2, d),
{
    reveal(box_last);
}

/// **Slots that no event of the new record used** (the free ones) still carry the evidence of their
/// last use.
pub proof fn lemma_last_unused<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    free: Seq<TransferSlots<B>>,
)
    requires
        slot_uses_knew_earlier(s.0, l),
        slots_last(s.0, l, free),
        entries_stay(s.0, s.1),
        forall|d: int, j: int|
            0 <= d < free.len() && 0 <= j < free[d].stage@.len() ==> slot_unused_by_record(
                x,
                B::slot(&(#[trigger] free[d].stage@[j]).slot).range.addrs(),
            ),
        forall|d: int, j: int|
            0 <= d < free.len() && 0 <= j < free[d].reads@.len() ==> slot_unused_by_record(
                x,
                B::slot(&(#[trigger] free[d].reads@[j]).slot).range.addrs(),
            ),
    ensures
        slots_last(s.1, (l.0.push(x), l.1), free),
{
    let recs2 = l.0.push(x);
    assert(recs2.subrange(0, l.0.len() as int) =~= l.0);
    assert(l.1.subrange(0, l.1.len() as int) =~= l.1);
    assert(recs2[l.0.len() as int] == x);
    reveal(slots_last);
    assert forall|d: usize, j: int|
        d < free.len() && 0 <= j < free[d as int].stage@.len() implies stage_last(
        s.1,
        recs2,
        #[trigger] free[d as int].stage@[j],
        d,
    ) by {
        assert(slot_unused_by_record(x, B::slot(&free[d as int].stage@[j].slot).range.addrs()));
        lemma_stage_grows(s, l, recs2, free[d as int].stage@[j], d);
    }
    assert forall|d: usize, j: int|
        d < free.len() && 0 <= j < free[d as int].reads@.len() implies box_last(
        s.1,
        (recs2, l.1),
        #[trigger] free[d as int].reads@[j],
        d,
    ) by {
        assert(slot_unused_by_record(x, B::slot(&free[d as int].reads@[j].slot).range.addrs()));
        lemma_box_grows(s, l, (recs2, l.1), free[d as int].reads@[j], d);
    }
}

/// No placed event of record `x` uses the slot at `at`.
pub closed spec fn slot_unused_by_record<'a>(x: InvocationSubmission<'a>, at: ISet<Addr>) -> bool {
    forall|i: int|
        0 <= i < x.placed.len() && i < x.ws.len() ==> !(#[trigger] event_uses_slot(x.ws, i, at))
}

/// `slot_unused_by_record`, from what it says of each placed event.
pub(super) proof fn lemma_no_use<'a>(x: InvocationSubmission<'a>, at: ISet<Addr>)
    requires
        forall|i: int|
            0 <= i < x.placed.len() && i < x.ws.len() ==> !(#[trigger] event_uses_slot(
                x.ws,
                i,
                at,
            )),
    ensures
        slot_unused_by_record(x, at),
{
}

/// What `slot_unused_by_record` says of one event.
pub(super) proof fn lemma_no_use_at<'a>(x: InvocationSubmission<'a>, at: ISet<Addr>, i: int)
    requires
        slot_unused_by_record(x, at),
        0 <= i < x.placed.len() && i < x.ws.len(),
    ensures
        !event_uses_slot(x.ws, i, at),
{
}

/// **A slot in flight stays so** when the new record does not use it.
pub proof fn lemma_unused_slot_in_flight<'a>(
    recs: Seq<InvocationSubmission<'a>>,
    x: InvocationSubmission<'a>,
    at: ISet<Addr>,
    u: (int, int),
)
    requires
        slot_unused_by_record(x, at),
    ensures
        upload_is_last_use(recs, at, u) ==> upload_is_last_use(recs.push(x), at, u),
        readback_is_last_use(recs, at, u) ==> readback_is_last_use(recs.push(x), at, u),
{
    reveal(upload_is_last_use);
    reveal(readback_is_last_use);
    let recs2 = recs.push(x);
    assert(recs2[recs.len() as int] == x);
    assert forall|v: (int, int)| #[trigger] uses(recs2, at, v) implies uses(recs, at, v)
        && recs2[v.0] == recs[v.0] by {
        if v.0 < recs.len() {
            assert(recs2[v.0] == recs[v.0]);
        }
    }
    if uses(recs, at, u) {
        assert(recs2[u.0] == recs[u.0]);
        assert(uses(recs2, at, u));
    }
}

/// **The new record's own uploads and readbacks are the last uses of their slots**: what their
/// tickets carry.
pub proof fn lemma_new_uses_are_last<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: Seq<TransferSlots<B>>,
    i: int,
    at: ISet<Addr>,
)
    requires
        record_facts(k, s, l, x, sl),
        0 <= i < x.placed.len(),
        event_uses_slot(x.ws, i, at),
    ensures
        x.ws[i].work is Upload ==> upload_is_last_use(l.0.push(x), at, (l.0.len() as int, i)),
        x.ws[i].work is Read ==> readback_is_last_use(l.0.push(x), at, (l.0.len() as int, i)),
{
    let recs2 = l.0.push(x);
    let p = l.0.len() as int;
    let u = (p, i);
    assert(recs2[p] == x);
    lemma_new_use(k, s, l, x, sl, i, at);
    assert(uses(recs2, at, u));
    assert forall|v: (int, int)| #[trigger] uses(recs2, at, v) && !(x.ws[i].work is Host) implies {
        &&& (listed_action(recs2, v) is Read) == (x.ws[i].work is Read) && is_host_cache_copy(
            listed_action(recs2, v),
        ) == is_host_cache_copy(x.ws[i].work)
        &&& !(listed_action(recs2, v) is Host) ==> log_owner_of(recs2, v) == x.ws[i].owner
            && no_later(v, u)
    } by {
        lemma_agree_record(k, s, l, x, sl, at, (u, v));
        lemma_agree_record(k, s, l, x, sl, at, (v, u));
        reveal(uses_agree);
    }
    reveal(upload_is_last_use);
    reveal(readback_is_last_use);
}

// ---------------------------------------------------------------- One host read
/// **One host read** of the readback `v`, the last use of the outbox that it read
/// (`readback_is_last_use`): every use in the list still knows the uses before it.
pub proof fn lemma_last_read<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: LoggedHostRead,
    v: (int, int),
)
    requires
        slot_uses_knew_earlier(s.0, l),
        entries_stay(s.0, s.1),
        readback_is_last_use(l.0, x.src.addrs(), v),
        v.0 == x.at.step,
        read_knew(s.1, l.0, x),
        x.j < s.0.hosts().len() && x.n == s.0.hosts()[x.j as int].log().len(),
    ensures
        slot_uses_knew_earlier(s.1, (l.0, l.1.push(x))),
{
    let l2 = (l.0, l.1.push(x));
    let m = l.1.len() as int;
    assert(l2.1[m] == x);
    assert(l2.1.subrange(0, m) =~= l.1);
    assert(l.0.subrange(0, l.0.len() as int) =~= l.0);
    reveal(readback_is_last_use);
    assert forall|at: ISet<Addr>, u: (int, int)| #[trigger] uses(l2.0, at, u) implies use_knew(
        s.1,
        l2,
        at,
        u,
    ) by {
        assert forall|q: int|
            m <= q < l2.1.len() && (#[trigger] l2.1[q]).src.addrs() == at implies l2.1[q].at.step
            >= u.0 by {
            assert(uses(l.0, at, u));
        }
        lemma_use_grows(s, l, l2, at, u);
    }
    assert forall|q: int| 0 <= q < l2.1.len() implies read_knew(s.1, l2.0, #[trigger] l2.1[q]) by {
        if q < m {
            assert(l2.1[q] == l.1[q]);
            assert(read_knew(s.0, l.0, l.1[q])) by {
                reveal(slot_uses_knew_earlier);
            }
            lemma_read_grows(s, l.0, l.0, l.1, l.1[q]);
        }
    }
    assert(reads_in_order(l2.1)) by {
        reveal(slot_uses_knew_earlier);
        assert forall|q: int, q2: int|
            0 <= q < q2 < l2.1.len() && (#[trigger] l2.1[q]).j == (
            #[trigger] l2.1[q2]).j implies l2.1[q].n < l2.1[q2].n by {
            assert(l2.1[q] == l.1[q]);
            assert(read_knew(s.0, l.0, l.1[q]));
            reveal(read_knew);
            if q2 < m {
                assert(l2.1[q2] == l.1[q2]);
            }
        }
    }
    reveal(slot_uses_knew_earlier);
}

/// **The outbox after its host read** carries that read's `Done`, the evidence of its last use.
pub proof fn lemma_box_back<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: LoggedHostRead,
    v: (int, int),
    y: Outbox<B>,
    d: usize,
)
    requires
        readback_is_last_use(l.0, x.src.addrs(), v),
        log_owner_of(l.0, v) == LogOwner::Device(d),
        B::slot(&y.slot).range.addrs() == x.src.addrs(),
        y.last@ matches Some(dn) && dn.tokens() == read_done(s, x),
    ensures
        box_last(s, (l.0, l.1.push(x)), y, d),
{
    reveal(readback_is_last_use);
    reveal(box_last);
    let reads2 = l.1.push(x);
    let m = l.1.len() as int;
    let at = B::slot(&y.slot).range.addrs();
    assert(reads2[m] == x);
    assert(is_last_read_at(reads2, at, m));
    assert(slot_only_outbox_of(l.0, at, d));
    let dn = y.last@->Some_0;
    assert(dn.tokens() == read_done(s, reads2[m]));
    let l2 = (l.0, reads2);
    assert(is_last_read_at(l2.1, at, m) && dn.tokens() == read_done(s, l2.1[m]));
}

/// **The other slots after a host read** still carry the evidence of their last use.
pub proof fn lemma_last_unread<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: LoggedHostRead,
    sl: Seq<TransferSlots<B>>,
)
    requires
        slot_uses_knew_earlier(s.0, l),
        slots_last(s.0, l, sl),
        entries_stay(s.0, s.1),
        forall|d: int, j: int|
            0 <= d < sl.len() && 0 <= j < sl[d].reads@.len() ==> B::slot(
                &(#[trigger] sl[d].reads@[j]).slot,
            ).range.addrs() != x.src.addrs(),
    ensures
        slots_last(s.1, (l.0, l.1.push(x)), sl),
{
    let l2 = (l.0, l.1.push(x));
    assert(l2.1.subrange(0, l.1.len() as int) =~= l.1);
    assert(l.0.subrange(0, l.0.len() as int) =~= l.0);
    reveal(slots_last);
    assert forall|d: usize, j: int|
        d < sl.len() && 0 <= j < sl[d as int].stage@.len() implies stage_last(
        s.1,
        l.0,
        #[trigger] sl[d as int].stage@[j],
        d,
    ) by {
        lemma_stage_grows(s, l, l.0, sl[d as int].stage@[j], d);
    }
    assert forall|d: usize, j: int|
        d < sl.len() && 0 <= j < sl[d as int].reads@.len() implies box_last(
        s.1,
        l2,
        #[trigger] sl[d as int].reads@[j],
        d,
    ) by {
        assert(B::slot(&sl[d as int].reads@[j].slot).range.addrs() != x.src.addrs());
        lemma_box_grows(s, l, l2, sl[d as int].reads@[j], d);
    }
}

} // verus!
