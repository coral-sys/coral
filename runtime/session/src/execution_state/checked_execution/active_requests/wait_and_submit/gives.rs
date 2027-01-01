//! **Which call of the turn gives a client its tokens**: the second one. Each new entry of the
//! history is of a request that one of the batched requests ran for
//! (`lemma_delivered_entries_of_batched_requests`). The first call reads the tokens and sends the
//! next record, and says itself that it gives nobody anything
//! ([`CheckedExecution::wait_and_maybe_submit`]).
//!
//! **A request that is over after it is in its list**
//! (`lemma_delivered_batched_requests_have_ends`): if a request was served before the second call
//! and is not after it, a batched request of the list says how it ended.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
use coral_spec::serving::request::ReqId;

verus! {

/// Request `q` had the request slot of one of these batched requests at the launch.
#[verifier::opaque]
pub open spec fn of_a_row<W>(js: Seq<BatchedRequestResult<W>>, q: ReqId) -> bool {
    exists|i: int| 0 <= i < js.len() && ReqId((#[trigger] js[i]).who.number) == q
}

/// What the first `n` batched requests gave when they were delivered.
proof fn lemma_batched_requests_give<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>,
    js: Seq<BatchedRequestResult<W>>,
    ks: Seq<BatchedRequestResult<W>>,
    n: int,
)
    requires
        batched_requests_delivered(run, js, ks) && 0 <= n <= js.len(),
    ensures
        run[0].history().is_prefix_of(run[n].history()),
        forall|k: int|
            run[0].history().len() <= k < run[n].history().len() ==> of_a_row(
                js,
                (#[trigger] run[n].history()[k]).req,
            ),
    decreases n,
{
    if n > 0 {
        let i = n - 1;
        lemma_batched_requests_give(run, js, ks, i);
        let (a, b) = (run[i], run[i + 1]);
        assert(batched_request_delivered(a, b, js[i], ks[i]));
        reveal(batched_request_delivered);
        reveal(ExecutionState::deliver_right);
        b.lemma_grew(&a);
        let (h0, h1, h2) = (run[0].history(), a.history(), b.history());
        assert(h2.len() <= h1.len() + 1);
        assert(h0.is_prefix_of(h2)) by {
            assert forall|k: int| 0 <= k < h0.len() implies h0[k] == h2[k] by {
                assert(h0[k] == h1[k]);
            }
        }
        assert forall|k: int| h0.len() <= k < h2.len() implies of_a_row(
            js,
            (#[trigger] h2[k]).req,
        ) by {
            if k < h1.len() {
                assert(h2[k] == h1[k]);
            } else {
                assert(h2[k] == h2.last() && ReqId(js[i].who.number) == h2[k].req);
                reveal(of_a_row);
            }
        }
    }
}

/// **The delivery gives each token to the request that its batched request ran for**: every new
/// entry is of the request of a batched request that was read.
pub proof fn lemma_delivered_entries_of_batched_requests<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    a: ExecutionState<'a, P, L, R, F, B, K, W>,
    b: ExecutionState<'a, P, L, R, F, B, K, W>,
    s: ServedActiveRequests<W>,
    t: ServedActiveRequests<W>,
)
    requires
        deliver_completed_tokens_ensures(a, b, s, t),
    ensures
        a.history().is_prefix_of(b.history()),
        forall|k: int|
            a.history().len() <= k < b.history().len() ==> of_a_row(
                s.ghost_slot_table().returned_requests(),
                (#[trigger] b.history()[k]).req,
            ),
{
    reveal(deliver_completed_tokens_ensures);
    reveal(requests_after_delivery);
    reveal(steps_let_go);
    let js = s.ghost_slot_table().returned_requests();
    let run = choose|run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>| #[trigger]
        requests_after_delivery(run, s, t) && tokens_learned(a, run[0], js) && steps_let_go(
            run.last(),
            b,
        );
    lemma_tokens_learned(a, run[0], js);
    lemma_batched_requests_give(run, js, t.ghost_slot_table().returned_requests(), js.len() as int);
}

/// One of these batched requests was the last of request `q`, and says how `q` ended.
#[verifier::opaque]
pub open spec fn ends_one<W>(ks: Seq<BatchedRequestResult<W>>, q: ReqId) -> bool {
    exists|i: int|
        0 <= i < ks.len() && ReqId((#[trigger] ks[i]).who.number) == q && (
        ks[i].delivered matches Some(Ok(x)) && x.ended is Some)
}

/// If a request is over after the first `n` batched requests, one of them says so.
proof fn lemma_rows_end<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>,
    js: Seq<BatchedRequestResult<W>>,
    ks: Seq<BatchedRequestResult<W>>,
    n: int,
    q: ReqId,
)
    requires
        batched_requests_delivered(run, js, ks) && 0 <= n <= js.len(),
        run[0].live(q) && !run[n].live(q),
    ensures
        ends_one(ks, q),
    decreases n,
{
    if n > 0 {
        let i = n - 1;
        let (a, b) = (run[i], run[i + 1]);
        assert(batched_request_delivered(a, b, js[i], ks[i]));
        if a.live(q) {
            reveal(batched_request_delivered);
            reveal(ExecutionState::deliver_right);
            assert(b.live(q) != a.live(q));
            assert(ReqId(ks[i].who.number) == q);
            assert(ks[i].delivered matches Some(Ok(x)) && x.ended is Some);
            reveal(ends_one);
        } else {
            lemma_rows_end(run, js, ks, i, q);
        }
    }
}

/// **If a request is over after the second call, a batched request in its list says so**: a request
/// that was served before the call and is not after it was told its end, and the batched request
/// says which.
pub proof fn lemma_delivered_batched_requests_have_ends<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    a: ExecutionState<'a, P, L, R, F, B, K, W>,
    b: ExecutionState<'a, P, L, R, F, B, K, W>,
    s: ServedActiveRequests<W>,
    t: ServedActiveRequests<W>,
    q: ReqId,
)
    requires
        deliver_completed_tokens_ensures(a, b, s, t),
        a.live(q) && !b.live(q),
    ensures
        ends_one(t.ghost_slot_table().returned_requests(), q),
{
    reveal(deliver_completed_tokens_ensures);
    reveal(requests_after_delivery);
    reveal(steps_let_go);
    let js = s.ghost_slot_table().returned_requests();
    let run = choose|run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>| #[trigger]
        requests_after_delivery(run, s, t) && tokens_learned(a, run[0], js) && steps_let_go(
            run.last(),
            b,
        );
    lemma_tokens_learned(a, run[0], js);
    assert(run.last().live(q) == b.live(q));
    lemma_rows_end(run, js, t.ghost_slot_table().returned_requests(), js.len() as int, q);
}

} // verus!
