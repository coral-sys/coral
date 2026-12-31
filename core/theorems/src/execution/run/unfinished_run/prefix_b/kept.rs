//! **The cut keeps the rule of kept sources** (`kept_uploads_ok`): an upload of invocations `0..=k`
//! sends what an earlier readback brought, which is of these invocations too.
use crate::execution::run::unfinished_run::prefix_b::*;
use vstd::prelude::*;

verus! {

/// One upload of the cut: it is one of `r`, and so is the readback that it sends from.
proof fn lemma_kept_in_cut(d: Deployment, r: Run, k: nat, dev: DeviceId, n: int, e: EventRef)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        kept_upload(d, cut(r, k), dev, n, e),
    ensures
        e.step <= k && logged(cut(r, k).logs, dev, n, e) && kept_upload(d, r, dev, n, e),
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && cut(r, k).logs[dev][n]
            == entry_through(r.logs[dev][n], k) && r.logs[dev][n] is Op,
{
    lemma_cut_parts(r, k);
    reveal(kept_upload);
    reveal(entry_through);
    lemma_cut_events(d, r, k, e);
    lemma_run_prefix_keeps_event(d, r, k, e);
    lemma_cut_logged(r, k, dev, n, e);
    lemma_cut_logs(r, k, dev);
}

/// The readback, in the cut as in `r`.
proof fn lemma_from_in_cut(
    d: Deployment,
    r: Run,
    k: nat,
    dev: DeviceId,
    at: (int, EventRef),
    from: (int, EventRef),
)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        at.1.step <= k && logged(cut(r, k).logs, dev, at.0, at.1) && r.logs.contains_key(dev) && 0
            <= at.0 < r.logs[dev].len() && r.logs[dev][at.0] is Op,
        cut(r, k).logs[dev][at.0] == entry_through(r.logs[dev][at.0], k),
        kept_from(d, r, dev, at, from),
    ensures
        kept_from(d, cut(r, k), dev, at, from),
{
    let c = cut(r, k);
    let ((n, e), (n0, e0)) = (at, from);
    lemma_cut_parts(r, k);
    reveal(kept_from);
    assert(filled_by(d, c, dev, at, from) && e0.step <= k) by {
        reveal(filled_by);
        reveal(is_readback);
        lemma_cut_events(d, r, k, e0);
        lemma_run_prefix_keeps_event(d, r, k, e);
        lemma_run_prefix_keeps_event(d, r, k, e0);
        lemma_logged_kept(d, r, k, dev, n0, e0);
        lemma_cut_logged(r, k, dev, n0, e0);
        lemma_cut_logs(r, k, dev);
        reveal(entry_through);
    }
    lemma_cut_knew_or_later(d, r, k, (dev, n), e, e0, dev);
    assert(sends_the_slot(d, c, c.logs[dev][n], e)) by {
        lemma_run_prefix_keeps_event(d, r, k, e);
        reveal(sends_the_slot);
        reveal(entry_through);
        let (s, t) = (r.logs[dev][n], c.logs[dev][n]);
        assert(t is Op && t->Op_sent == s->Op_sent && t->Op_staged == s->Op_staged);
        let q = choose|q: (Addr, Addr, nat)| #[trigger]
            one_copy(s->Op_sent[0], q) && byte_range(q.0, q.2) == host_bytes(d, r, e) && byte_range(
                q.1,
                q.2,
            ) == event_write_bytes(d, r, e);
        assert(one_copy(t->Op_sent[0], q));
    }
    assert(slot_untouched(d, c, dev, e, e0)) by {
        reveal(slot_untouched);
        lemma_run_prefix_keeps_event(d, r, k, e);
        assert forall|x: DeviceId, n2: int, e2: EventRef| #[trigger]
            logged(c.logs, x, n2, e2) && is_event(d, c, e2) && ref_lt(e0, e2) && !event_write_bytes(
                d,
                c,
                e2,
            ).disjoint(host_bytes(d, c, e)) implies ref_lt(e, e2) && knew_or_later(
            d,
            c,
            x,
            n2,
            e,
            dev,
        ) by {
            lemma_cut_events(d, r, k, e2);
            lemma_run_prefix_keeps_event(d, r, k, e2);
            lemma_cut_logged(r, k, x, n2, e2);
            lemma_cut_knew_or_later(d, r, k, (x, n2), e2, e, dev);
        }
    }
}

/// **The rule holds of the cut.**
pub(super) proof fn lemma_cut_kept(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
    ensures
        kept_uploads_ok(d, cut(r, k)),
{
    assert(kept_uploads_ok(d, r)) by {
        reveal(submission_prefix_rules);
    }
    reveal(kept_uploads_ok);
    assert forall|dev: DeviceId, n: int, e: EventRef| #[trigger]
        kept_upload(d, cut(r, k), dev, n, e) implies exists|from: (int, EventRef)| #[trigger]
        kept_from(d, cut(r, k), dev, (n, e), from) by {
        lemma_kept_in_cut(d, r, k, dev, n, e);
        let from = choose|from: (int, EventRef)| #[trigger] kept_from(d, r, dev, (n, e), from);
        lemma_from_in_cut(d, r, k, dev, (n, e), from);
    }
}

} // verus!
