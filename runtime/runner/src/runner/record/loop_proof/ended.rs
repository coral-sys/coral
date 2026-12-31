//! What a record that failed left in the logs, once the session is over: `Sides::end` moves no log
//! and no owner, so all of it still holds.
use super::*;

verus! {

/// What the submission says of a record that failed holds of the sides once the session is over: it
/// speaks of the logs and the owners, and ending the session (`s.0` to `s.1`) moves neither.
pub proof fn lemma_ended_said<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s0: Sides<B>,
    s: (Sides<B>, Sides<B>),
)
    requires
        s.1.devices() == s.0.devices() && s.1.hosts() == s.0.hosts(),
        s.1.sid() == s.0.sid() && s.1.arena() == s.0.arena(),
        same_owners(s0, s.0),
        exists|m: int, pl: Seq<(LogOwner, nat)>, hl: (Seq<HeldSets>, SlotBytesLeft)|
            0 <= m <= g.rec.2.len() && #[trigger] placed_ok((s0, s.0), g.rec.0, g.rec.2, pl, m)
                && #[trigger] entries_match_events(g.k, g.rec, s.0, pl, hl) && evidence_held::<B>(
                g.sl,
                g.rec.2,
                hl.0,
            ) && host_done_held::<B>(s.0, g.rec.2, pl, hl.0) && held_tokens_have_origin::<B>(
                g.sl,
                g.seen,
                g.rec.2,
                pl,
                hl.0,
                s.0,
            ) && host_units_ran_from::<B>(s0, s.0, g.rec.2, pl, hl.1) && kept_held::<B>(
                g.sl,
                g.rec.2,
                hl.0,
                hl.1,
            ),
    ensures
        same_owners(s0, s.1),
        all_before(s.0, record_start(g.rec.0 + 1)) ==> all_before(s.1, record_start(g.rec.0 + 1)),
        exists|m: int, pl: Seq<(LogOwner, nat)>, hl: (Seq<HeldSets>, SlotBytesLeft)|
            0 <= m <= g.rec.2.len() && #[trigger] placed_ok((s0, s.1), g.rec.0, g.rec.2, pl, m)
                && #[trigger] entries_match_events(g.k, g.rec, s.1, pl, hl) && evidence_held::<B>(
                g.sl,
                g.rec.2,
                hl.0,
            ) && host_done_held::<B>(s.1, g.rec.2, pl, hl.0) && held_tokens_have_origin::<B>(
                g.sl,
                g.seen,
                g.rec.2,
                pl,
                hl.0,
                s.1,
            ) && host_units_ran_from::<B>(s0, s.1, g.rec.2, pl, hl.1) && kept_held::<B>(
                g.sl,
                g.rec.2,
                hl.0,
                hl.1,
            ),
{
    let ws = g.rec.2;
    let (m, pl, hl) = choose|m: int, pl: Seq<(LogOwner, nat)>, hl: (Seq<HeldSets>, SlotBytesLeft)|
        0 <= m <= ws.len() && #[trigger] placed_ok((s0, s.0), g.rec.0, ws, pl, m)
            && #[trigger] entries_match_events(g.k, g.rec, s.0, pl, hl) && evidence_held::<B>(
            g.sl,
            ws,
            hl.0,
        ) && host_done_held::<B>(s.0, ws, pl, hl.0) && held_tokens_have_origin::<B>(
            g.sl,
            g.seen,
            ws,
            pl,
            hl.0,
            s.0,
        ) && host_units_ran_from::<B>(s0, s.0, ws, pl, hl.1) && kept_held::<B>(
            g.sl,
            ws,
            hl.0,
            hl.1,
        );
    let e = record_start(g.rec.0 + 1);
    if all_before(s.0, e) {
        assert forall|d: int| 0 <= d < s.1.devices().len() implies s.1.next_on_device(d, e) by {
            assert(s.0.next_on_device(d, e));
        }
        assert forall|j: int| 0 <= j < s.1.hosts().len() implies s.1.next_on_host(j, e) by {
            assert(s.0.next_on_host(j, e));
        }
    }
    lemma_ended_logs(g, (s0, s.0, s.1), m, pl, hl.0);
    assert(entries_match_events(g.k, g.rec, s.1, pl, hl));
    assert(host_units_ran_from::<B>(s0, s.1, ws, pl, hl.1));
}

/// The parts of `lemma_ended_said` that read the logs: the places, the host units' `Done`s and
/// where each held set is from.
proof fn lemma_ended_logs<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    m: int,
    pl: Seq<(LogOwner, nat)>,
    held: Seq<HeldSets>,
)
    requires
        s.2.devices() == s.1.devices() && s.2.hosts() == s.1.hosts() && s.2.sid() == s.1.sid()
            && s.2.uses_copy_stream() == s.1.uses_copy_stream(),
        placed_ok((s.0, s.1), g.rec.0, g.rec.2, pl, m),
        host_done_held::<B>(s.1, g.rec.2, pl, held),
        held_tokens_have_origin::<B>(g.sl, g.seen, g.rec.2, pl, held, s.1),
        held.len() == pl.len(),
    ensures
        placed_ok((s.0, s.2), g.rec.0, g.rec.2, pl, m),
        host_done_held::<B>(s.2, g.rec.2, pl, held),
        held_tokens_have_origin::<B>(g.sl, g.seen, g.rec.2, pl, held, s.2),
{
    let ws = g.rec.2;
    assert forall|d: int| 0 <= d < s.0.devices().len() implies #[trigger] grew_by(
        (s.0, s.2),
        LogOwner::Device(d as usize),
        pl,
        m,
    ) by {
        assert(grew_by((s.0, s.1), LogOwner::Device(d as usize), pl, m));
    }
    assert forall|j: int| 0 <= j < s.0.hosts().len() implies #[trigger] grew_by(
        (s.0, s.2),
        LogOwner::Host(j as usize),
        pl,
        m,
    ) by {
        assert(grew_by((s.0, s.1), LogOwner::Host(j as usize), pl, m));
    }
    assert forall|r: LogOwner| #[trigger]
        log_of(s.2, r) == log_of(s.1, r) && owner_id(s.2, r) == owner_id(s.1, r) by {}
    lemma_host_done_held_kept((s.1, s.2), ws, pl, held);
    assert forall|i: int| 0 <= i < held.len() implies #[trigger] held_from_at(
        g.sl,
        g.seen,
        ws,
        pl,
        held,
        s.2,
        i,
    ) by {
        assert(held_from_at(g.sl, g.seen, ws, pl, held, s.1, i));
        assert forall|t: int| 0 <= t < held[i].1.len() implies #[trigger] set_from(
            g.sl,
            g.seen,
            ws,
            pl,
            s.2,
            i,
            held[i].1[t],
        ) by {
            assert(set_from(g.sl, g.seen, ws, pl, s.1, i, held[i].1[t]));
            assert forall|j: int| #[trigger]
                host_done_of(s.1, ws, pl, j) == host_done_of(s.2, ws, pl, j) by {}
        }
    }
}

} // verus!
