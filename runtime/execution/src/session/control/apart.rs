//! No two batched requests of one record take in the last input token of one request, since the
//! lineage links that token once. Each batched request is checked alone, against the session before
//! the record, so this is checked over all of them together. That no two of them write one cell
//! follows from their request slots: each has its own.
use super::rows::InvocationPart;
#[cfg(verus_keep_ghost)]
use super::rows::link_ready;
#[cfg(verus_keep_ghost)]
use super::Lineage;
use super::{EngineHandle, StepsToLink, OpList, StepRule, LinkInputs, CallRefusal};
use coral_spec::serving::request::ReqId;
use vstd::prelude::*;

verus! {

/// No two batched requests take in the last input token of one request.
#[verifier::opaque]
pub open spec fn last_input_tokens_once(d: Lineage, requests: Seq<InvocationPart>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < requests.len() && d.completed_input_request(
            (#[trigger] requests[i]).link,
        ) is Some ==> d.completed_input_request(requests[i].link) != d.completed_input_request(
            (#[trigger] requests[j]).link,
        )
}

/// `Lineage::completed_input_request`, computed.
fn request_of_last_input_token<O: OpList, R: StepRule<O>>(
    h: &EngineHandle<O, R>,
    l: &StepsToLink,
) -> (q: Option<ReqId>)
    requires
        h.inv(),
        link_ready(h.steps(), *l),
    ensures
        q == h.steps().completed_input_request(*l),
{
    proof {
        h.lemma_steps();
        h.steps().lemma_input_in(*l);
    }
    let (root, hi) = match &l.take {
        LinkInputs::Input { root, lo: _, hi } => (root, hi),
        _ => return None,
    };
    let width = h.step_input_bytes();
    let (token_ids, req) = (h.input_token_ids(root), h.request_of(root));
    let (Some(token_ids), Some(req)) = (token_ids, req) else {
        assert(false);
        return None;
    };
    assert(token_ids@ == h.steps().fact_of(**root).input && req == h.steps().fact_of(**root).req);
    let len = token_ids.len();
    assert(*hi * width <= len);
    if *hi as usize * width == len {
        Some(req)
    } else {
        None
    }
}

/// Checks `last_input_tokens_once`. The error is `InputCompletedTwice`.
pub(crate) fn check_last_input_tokens<O: OpList, R: StepRule<O>>(
    h: &EngineHandle<O, R>,
    requests: &[InvocationPart],
) -> (r: Result<(), CallRefusal>)
    requires
        h.inv(),
        forall|i: int|
            0 <= i < requests@.len() ==> link_ready(h.steps(), (#[trigger] requests@[i]).link),
    ensures
        r is Ok ==> last_input_tokens_once(h.steps(), requests@),
        r matches Err(why) ==> !(why is Faulted),
{
    // The requests whose last input token one of the batched requests checked so far takes in.
    let mut taken: Vec<ReqId> = Vec::new();
    let mut i: usize = 0;
    while i < requests.len()
        invariant
            h.inv(),
            i <= requests@.len(),
            forall|j: int|
                0 <= j < requests@.len() ==> link_ready(h.steps(), (#[trigger] requests@[j]).link),
            forall|j: int|
                0 <= j < i ==> (h.steps().completed_input_request(
                    (#[trigger] requests@[j]).link,
                ) matches Some(q) ==> taken@.contains(q)),
            forall|j: int, k: int|
                0 <= j < k < i && h.steps().completed_input_request(
                    (#[trigger] requests@[j]).link,
                ) is Some ==> h.steps().completed_input_request(requests@[j].link)
                    != h.steps().completed_input_request((#[trigger] requests@[k]).link),
        decreases requests@.len() - i,
    {
        if let Some(q) = request_of_last_input_token(h, &requests[i].link) {
            let mut x: usize = 0;
            while x < taken.len()
                invariant
                    x <= taken@.len(),
                    forall|y: int| 0 <= y < x ==> #[trigger] taken@[y] != q,
                decreases taken@.len() - x,
            {
                let same = taken[x].0 == q.0;
                if same {
                    return Err(CallRefusal::InputCompletedTwice);
                }
                x += 1;
            }
            let ghost before = taken@;
            taken.push(q);
            assert(taken@[before.len() as int] == q);
            assert forall|p: ReqId| before.contains(p) implies taken@.contains(p) by {
                let y = before.index_of(p);
                assert(taken@[y] == p);
            }
        }
        i += 1;
    }
    proof {
        reveal(last_input_tokens_once);
    }
    Ok(())
}

} // verus!
