//! Controls of `kept_last`: what the statements on a kept slot refuse, one planted fault each, and
//! an honest run that they take.
//!
//! The list has the slot at `at` filled by a copy, sent back by copies, or used by somebody else. A
//! fault is a call that did not hold what it had to hold, or evidence of the wrong use. Each
//! control names the statement that refuses its fault.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports))]
use super::kept_last::*;
use super::*;
#[cfg(verus_keep_ghost)]
use super::is_host_cache_copy;

verus! {

/// The call of event `u` held the `Done` of event `v`.
spec fn call_held<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    u: (int, int),
    v: (int, int),
) -> bool {
    recs[u.0].held[u.1].1.contains(done_of(s, recs, v))
}

/// Fault 1: **the slot is sent back before the end of the copy that filled it was seen**.
/// `sent_back_knew` refuses it.
proof fn control_sent_before_the_fill_ended<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    u: (int, int),
)
    requires
        uses(l.0, at, u) && listed_action(l.0, u) is RestoreCopy,
        forall|v: (int, int)| #[trigger]
            uses(l.0, at, v) && listed_action(l.0, v) is Keep && v.0 < u.0 ==> !call_held(
                s,
                l.0,
                u,
                v,
            ),
    ensures
        !slot_uses_knew_earlier(s, l),
{
    if slot_uses_knew_earlier(s, l) {
        let v = lemma_back_knew(s, l, at, u);
        assert(!call_held(s, l.0, u, v));
    }
}

/// Fault 2: **the slot is written while a copy out of it runs**: the call of the new fill held
/// neither the `Done` of that copy nor that of a later copy out. `refill_knew` refuses it.
proof fn control_refilled_while_sent<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    u: (int, int),
    v: (int, int),
)
    requires
        uses(l.0, at, u) && listed_action(l.0, u) is RestoreCopy,
        uses(l.0, at, v) && listed_action(l.0, v) is Keep && u.0 < v.0,
        forall|w: (int, int)| #[trigger]
            uses(l.0, at, w) && no_later(u, w) && w.0 < v.0 ==> !call_held(s, l.0, v, w),
    ensures
        !slot_uses_knew_earlier(s, l),
{
    if slot_uses_knew_earlier(s, l) {
        let w = lemma_refill_knew(s, l, at, u, v);
        assert(!call_held(s, l.0, v, w));
    }
}

/// Fault 3: **the slot is passed on after the first of two copies out of it ended**: the evidence
/// is that of the first copy, the last use is the second. `back_is` refuses it.
proof fn control_given_on_after_the_first<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: TrackedHostCacheSlot<B>,
    d: usize,
    u: ((int, int), (int, int)),
)
    requires
        ({
            let at = B::slot(&x.slot).range.addrs();
            &&& last_back(l.0, at, l.0.len() as int, u.1) && no_later(u.0, u.1)
            &&& x.sent@ matches Some(c) && c.done().tokens() == done_of(s, l.0, u.0)
            &&& done_of(s, l.0, u.0) != done_of(s, l.0, u.1)
        }),
    ensures
        !kept_last(s, l, x, d),
{
    reveal(kept_last);
    let at = B::slot(&x.slot).range.addrs();
    let p = l.0.len() as int;
    if kept_last(s, l, x, d) {
        let w = choose|w: (int, int)| #[trigger]
            last_back(l.0, at, p, w) && x.sent@->Some_0.done().tokens() == done_of(s, l.0, w);
        assert(w == u.1);
    }
}

/// Fault 3 again, with no evidence of any copy out of the slot: since a copy did go out, the
/// missing evidence is refused.
proof fn control_reused_without_evidence<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: TrackedHostCacheSlot<B>,
    d: usize,
    u: (int, int),
)
    requires
        last_back(l.0, B::slot(&x.slot).range.addrs(), l.0.len() as int, u),
        x.sent@ is None,
    ensures
        !kept_last(s, l, x, d),
{
    reveal(kept_last);
    assert(uses(l.0, B::slot(&x.slot).range.addrs(), u));
}

/// Fault 7: **the last fill's evidence is lost when a copy out of the slot ends**, so the slot
/// could be sent back only once. `fill_is` refuses it.
proof fn control_fill_forgotten<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: TrackedHostCacheSlot<B>,
    d: usize,
    v: (int, int),
)
    requires
        is_last_offload(l.0, B::slot(&x.slot).range.addrs(), l.0.len() as int, v),
        x.filled@ is None,
    ensures
        !kept_last(s, l, x, d),
{
    reveal(kept_last);
    assert(uses(l.0, B::slot(&x.slot).range.addrs(), v));
}

/// Fault 4: **a host read of the slot, used as its evidence**: a kept slot that a host read took
/// carries no evidence at all, whatever the slot says. `kept_of` refuses it.
proof fn control_host_read_for_evidence<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: TrackedHostCacheSlot<B>,
    d: usize,
    q: int,
)
    requires
        0 <= q < l.1.len() && l.1[q].src.addrs() == B::slot(&x.slot).range.addrs(),
    ensures
        !kept_last(s, l, x, d),
{
    reveal(kept_last);
}

/// Fault 5: **a slot that host code filled, sent back as a kept one**. `uses_agree` refuses the
/// pair of uses, `kept_of` the evidence.
proof fn control_host_filled<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: TrackedHostCacheSlot<B>,
    d: usize,
    at: ISet<Addr>,
    h: (int, int),
    u: (int, int),
)
    requires
        uses(l.0, at, h) && listed_action(l.0, h) is Host,
        uses(l.0, at, u) && listed_action(l.0, u) is RestoreCopy,
    ensures
        !slot_uses_knew_earlier(s, l),
        at == B::slot(&x.slot).range.addrs() ==> !kept_last(s, l, x, d),
{
    reveal(kept_last);
    if slot_uses_knew_earlier(s, l) {
        lemma_agree_at(s, l, at, h, u);
        reveal(uses_agree);
    }
}

/// Fault 6: **a second copy out of the slot before the end of the first was seen**. Core's
/// `slots_kept` refuses it; here `sent_back_knew` does.
proof fn control_two_on_their_way<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    u: (int, int),
    u2: (int, int),
)
    requires
        uses(l.0, at, u) && listed_action(l.0, u) is RestoreCopy,
        uses(l.0, at, u2) && listed_action(l.0, u2) is RestoreCopy && u.0 < u2.0,
        forall|w: (int, int)| #[trigger]
            uses(l.0, at, w) && no_later(u, w) && w.0 < u2.0 ==> !call_held(s, l.0, u2, w),
    ensures
        !slot_uses_knew_earlier(s, l),
{
    if slot_uses_knew_earlier(s, l) {
        let w = lemma_refill_knew(s, l, at, u, u2);
        assert(!call_held(s, l.0, u2, w));
    }
}

/// The evidence of a slot, by what the two completions are.
spec fn evidence_is<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    x: TrackedHostCacheSlot<B>,
    f: (int, int),
    c: Option<(int, int)>,
) -> bool {
    &&& x.filled@ matches Some(a) && a.done().tokens() == done_of(s, recs, f)
    &&& match c {
        None => x.sent@ is None,
        Some(u) => x.sent@ matches Some(b) && b.done().tokens() == done_of(s, recs, u),
    }
}

/// The honest list: four records of one copy each on device `d`. The first copies into the slot at
/// `at`, the next two out of it, the last into it again.
spec fn four_copies<'a>(recs: Seq<InvocationSubmission<'a>>, at: ISet<Addr>, d: usize) -> bool {
    &&& recs.len() == 4 && forall|r: int|
        0 <= r < 4 ==> (#[trigger] recs[r]).ws.len() == 1 && recs[r].placed.len() == 1
            && recs[r].held.len() == 1 && recs[r].ws[0].owner == LogOwner::Device(d)
    &&& recs[0].ws[0].work matches Doing::Keep { dst, .. } && dst.addrs() == at
    &&& recs[1].ws[0].work matches Doing::RestoreCopy { src, .. } && src.addrs() == at
    &&& recs[2].ws[0].work matches Doing::RestoreCopy { src, .. } && src.addrs() == at
    &&& recs[3].ws[0].work matches Doing::Keep { dst, .. } && dst.addrs() == at
}

/// Each entry of the list stands in its log, as an `Op` with what its call held.
spec fn all_stand<'a, B: Backend>(s: Sides<B>, recs: Seq<InvocationSubmission<'a>>) -> bool {
    forall|r: int|
        0 <= r < 4 ==> {
            let (x, e) = (#[trigger] recs[r], entry_of(s, recs, (r, 0)));
            &&& owner_in(s, x.ws[0].owner) && x.placed[0].1 < log_of(s, x.ws[0].owner).len()
            &&& e is Op && e->Op_at == occurrence(x.k, x.ws[0]) && entry_waits(e) == waits_of(
                s.sid(),
                x.held[0].0,
                x.held[0].1,
            ) && entry_known(e) == known_of(x.held[0].0, x.held[0].1)
            &&& entry_stream(e) == Some(queue_of(s.uses_copy_stream(), x.ws[0].work))
        }
}

/// The honest run: the four copies, each with its entry in its log, and what each call held. The
/// first copy out held the end of the fill, the second the ends of the fill and of the first copy
/// out, and the new fill the end of the second copy out.
#[verifier::opaque]
spec fn honest<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    d: usize,
    at: ISet<Addr>,
) -> bool {
    &&& four_copies(recs, at, d) && all_stand(s, recs) && exists|a: Addr| #[trigger] at.contains(a)
    &&& call_held(s, recs, (1, 0), (0, 0)) && call_held(s, recs, (2, 0), (0, 0)) && call_held(
        s,
        recs,
        (2, 0),
        (1, 0),
    ) && call_held(s, recs, (3, 0), (2, 0))
}

/// The four copies are the only uses of a slot, and which fill and which copy out are the last ones
/// before each record.
proof fn lemma_four_uses<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    d: usize,
    at: ISet<Addr>,
)
    requires
        honest(s, recs, d, at),
    ensures
        uses(recs, at, (0, 0)) && uses(recs, at, (1, 0)) && uses(recs, at, (2, 0)) && uses(
            recs,
            at,
            (3, 0),
        ),
        forall|t: ISet<Addr>, u: (int, int)| #[trigger]
            uses(recs, t, u) ==> t == at && u.1 == 0 && 0 <= u.0 < 4,
        is_last_offload(recs, at, 1, (0, 0)) && is_last_offload(recs, at, 2, (0, 0))
            && is_last_offload(recs, at, 4, (3, 0)),
        last_back(recs, at, 4, (2, 0)),
{
    reveal(honest);
    let (f, a, b, g) = ((0int, 0int), (1int, 0int), (2int, 0int), (3int, 0int));
    assert(recs[0].ws.len() == 1 && recs[1].ws.len() == 1 && recs[2].ws.len() == 1
        && recs[3].ws.len() == 1);
    assert(uses(recs, at, f) && uses(recs, at, a) && uses(recs, at, b) && uses(recs, at, g));
    assert forall|t: ISet<Addr>, u: (int, int)| #[trigger] uses(recs, t, u) implies t == at && u.1
        == 0 && 0 <= u.0 < 4 by {
        assert(recs[u.0].ws.len() == 1);
    }
}

/// The first fill knew all that it had to: nothing.
proof fn lemma_honest_fill<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    d: usize,
    at: ISet<Addr>,
)
    requires
        honest(s, recs, d, at),
    ensures
        use_knew(s, (recs, Seq::<LoggedHostRead>::empty()), at, (0, 0)),
{
    lemma_four_uses(s, recs, d, at);
    reveal(honest);
    reveal(use_knew);
    reveal(refill_knew);
    reveal(knew_backs);
    assert(recs[0].ws[0].owner == LogOwner::Device(d));
}

/// The first copy out knew the end of the fill.
proof fn lemma_honest_restore<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    d: usize,
    at: ISet<Addr>,
)
    requires
        honest(s, recs, d, at),
    ensures
        use_knew(s, (recs, Seq::<LoggedHostRead>::empty()), at, (1, 0)),
{
    lemma_four_uses(s, recs, d, at);
    reveal(honest);
    reveal(use_knew);
    reveal(sent_back_knew);
    reveal(knew_backs);
    reveal(fill_seen);
    assert(recs[1].ws[0].owner == LogOwner::Device(d));
    assert(fill_seen(s, recs, at, (1, log_owner_of(recs, (1, 0))), (0, 0), recs[1].held[0].1));
}

/// The second copy out knew the ends of the fill and of the first copy out.
proof fn lemma_honest_back_again<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    d: usize,
    at: ISet<Addr>,
)
    requires
        honest(s, recs, d, at),
    ensures
        use_knew(s, (recs, Seq::<LoggedHostRead>::empty()), at, (2, 0)),
{
    lemma_four_uses(s, recs, d, at);
    reveal(honest);
    reveal(use_knew);
    reveal(sent_back_knew);
    reveal(knew_backs);
    reveal(back_since);
    reveal(fill_seen);
    assert(recs[2].ws[0].owner == LogOwner::Device(d));
    assert(fill_seen(s, recs, at, (2, log_owner_of(recs, (2, 0))), (0, 0), recs[2].held[0].1));
    assert(back_since(s, recs, at, ((1, 0), 2), (1, 0), recs[2].held[0].1));
}

/// The new fill knew the end of the last copy out, which stands for the end of the first one too.
proof fn lemma_honest_refill<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    d: usize,
    at: ISet<Addr>,
)
    requires
        honest(s, recs, d, at),
    ensures
        use_knew(s, (recs, Seq::<LoggedHostRead>::empty()), at, (3, 0)),
{
    lemma_four_uses(s, recs, d, at);
    reveal(honest);
    reveal(use_knew);
    reveal(refill_knew);
    reveal(knew_backs);
    reveal(back_since);
    assert(recs[3].ws[0].owner == LogOwner::Device(d) && recs[1].ws[0].owner == LogOwner::Device(d)
        && recs[2].ws[0].owner == LogOwner::Device(d));
    assert(back_since(s, recs, at, ((1, 0), 3), (2, 0), recs[3].held[0].1));
    assert(back_since(s, recs, at, ((2, 0), 3), (2, 0), recs[3].held[0].1));
}

/// **The honest run: the slot is filled once and sent twice, the second time after the first copy
/// ended, and is filled again after the last copy out ended.** Its list meets
/// `slot_uses_knew_earlier`, and the slot after the last end meets `kept_last` and `kept_holds`. So
/// the statements above refuse the faults and not every run.
proof fn control_filled_sent_twice_filled_again<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    x: TrackedHostCacheSlot<B>,
    d: usize,
    at: ISet<Addr>,
)
    requires
        four_copies(recs, at, d) && all_stand(s, recs),
        at == B::slot(&x.slot).range.addrs() && at.contains(B::slot(&x.slot).range.addr()),
        // What each call held, as in `honest`.
        call_held(s, recs, (1, 0), (0, 0)),
        call_held(s, recs, (2, 0), (0, 0)) && call_held(s, recs, (2, 0), (1, 0)),
        call_held(s, recs, (3, 0), (2, 0)),
        evidence_is(s, recs, x, (3, 0), Some((2, 0))),
        B::slot(&x.slot).holds == Some(occurrence(recs[3].k, recs[3].ws[0])),
    ensures
        slot_uses_knew_earlier(s, (recs, Seq::<LoggedHostRead>::empty())),
        kept_last(s, (recs, Seq::<LoggedHostRead>::empty()), x, d) && kept_holds(recs, x),
{
    let l = (recs, Seq::<LoggedHostRead>::empty());
    assert(honest(s, recs, d, at)) by {
        assert(at.contains(B::slot(&x.slot).range.addr()));
        reveal(honest);
    }
    lemma_four_uses(s, recs, d, at);
    lemma_honest_fill(s, recs, d, at);
    lemma_honest_restore(s, recs, d, at);
    lemma_honest_back_again(s, recs, d, at);
    lemma_honest_refill(s, recs, d, at);
    assert forall|t: ISet<Addr>, u: (int, int)| #[trigger] uses(recs, t, u) implies t == at && (u
        == (0int, 0int) || u == (1int, 0int) || u == (2int, 0int) || u == (3int, 0int)) by {}
    assert(slot_uses_knew_earlier(s, l)) by {
        reveal(slot_uses_knew_earlier);
        reveal(uses_agree);
    }
    reveal(kept_last);
    reveal(kept_holds);
    assert(fill_is(s, recs, at, 4, x.filled@) && back_is(s, recs, at, 4, x.sent@));
}

} // verus!
