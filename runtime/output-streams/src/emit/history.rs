//! Facts about the delivery history that emit's proofs use: what one more entry changes for each
//! request, and each request's chunks of the output log.
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ChunkV, ReqId};

verus! {

/// Some entry of `h` is of request `q`.
pub closed spec fn has_delivery<S>(h: Deliveries<S>, q: ReqId) -> bool {
    exists|i: int| 0 <= i < h.len() && (#[trigger] h[i]).req == q
}

/// A request with no entry: none of the entries is its.
pub proof fn lemma_no_delivery<S>(h: Deliveries<S>, q: ReqId)
    requires
        !has_delivery(h, q),
    ensures
        forall|i: int| 0 <= i < h.len() ==> (#[trigger] h[i]).req != q,
{
    reveal(has_delivery);
}

/// What one more entry `s` changes for request `p`. If `s` is not an entry of `p`, nothing. If it
/// is, `p` has an entry, `s` ends `p` if it ends or stops it, its steps are added to `p`'s count,
/// and the state after it is `p`'s state.
pub proof fn lemma_push<S>(h: Deliveries<S>, s: Delivered<S>, p: ReqId)
    ensures
        ended(h.push(s), p) == (ended(h, p) || (s.req == p && (s.cut.ending.ends()
            || s.stopped()))),
        has_delivery(h.push(s), p) == (has_delivery(h, p) || s.req == p),
        delivered_steps(h.push(s), p) == delivered_steps(h, p) + if s.req == p {
            s.commit.outs.len()
        } else {
            0
        },
        state_after(h.push(s), p) == if s.req == p {
            Some(s.after)
        } else {
            state_after(h, p)
        },
{
    reveal(has_delivery);
    lemma_entry_push(h, s, p);
    let h2 = h.push(s);
    assert(h2.drop_last() =~= h);
    assert forall|i: int| 0 <= i < h.len() implies #[trigger] h2[i] == h[i] by {}
    assert(h2[h.len() as int] == s);
    if has_delivery(h2, p) {
        let i = choose|i: int| 0 <= i < h2.len() && (#[trigger] h2[i]).req == p;
        if i < h.len() {
            assert(h[i] == h2[i]);
        }
    }
    if has_delivery(h, p) {
        let i = choose|i: int| 0 <= i < h.len() && (#[trigger] h[i]).req == p;
        assert(h2[i] == h[i]);
    }
}

/// A request with no entry has none of the history's facts: not ended, no steps, no state, no
/// chunks.
pub proof fn lemma_none<S>(h: Deliveries<S>, q: ReqId)
    requires
        forall|i: int| 0 <= i < h.len() ==> (#[trigger] h[i]).req != q,
    ensures
        !ended(h, q),
        !has_delivery(h, q),
        delivered_steps(h, q) == 0,
        state_after(h, q) is None,
        log_of(sent(h), q) == Seq::<ChunkV>::empty(),
        !done_in(h, q),
    decreases h.len(),
{
    reveal(has_delivery);
    reveal(log_of);
    reveal(ended::<()>);
    reveal(delivered_steps::<()>);
    reveal(done_in::<()>);
    if h.len() > 0 {
        let d = h.drop_last();
        assert forall|i: int| 0 <= i < d.len() implies (#[trigger] d[i]).req != q by {
            assert(d[i] == h[i]);
        }
        lemma_none(d, q);
        assert(h =~= d.push(h.last()));
        lemma_push(d, h.last(), q);
        lemma_log_push(d, h.last(), q);
    }
}

} // verus!
