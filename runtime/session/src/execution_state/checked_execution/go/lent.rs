//! **The batched requests of a record are lent to the submission**, in batch order, with the
//! request slot of each.
use super::*;

verus! {

/// **The batched requests of the first `p` places are lent**: those that run, in batch order, each
/// with its request slot in `on`. `places`: the place of each. `of`: the active requests, the order
/// and how many steps each place runs. The statement goes over the batched requests and not over
/// the places: a fact that names `running(takes, q)` for each `takes[q]` lets the solver unfold
/// that sum place by place, without end.
#[verifier::opaque]
spec fn lent_upto(
    lent: Seq<&NamedBatchedRequest>,
    on: Seq<u16>,
    places: Seq<int>,
    of: (Seq<ActiveRequest>, Seq<u16>, Seq<u32>),
    p: int,
) -> bool {
    let (xs, order, takes) = of;
    &&& on.len() == places.len() == lent.len() == running(takes, p)
    &&& forall|k: int|
        0 <= k < places.len() ==> {
            let q = #[trigger] places[k];
            0 <= q < p && takes[q] > 0 && running(takes, q) == k && on[k] == order[q] && *lent[k]
                == xs[order[q] as int].upcoming.row()
        }
}

/// One place further: the place `p` runs, and `x` is its batched request.
proof fn lemma_lent_next(
    lent: Seq<&NamedBatchedRequest>,
    on: Seq<u16>,
    places: Seq<int>,
    of: (Seq<ActiveRequest>, Seq<u16>, Seq<u32>),
    p: int,
    x: &NamedBatchedRequest,
)
    requires
        0 <= p < of.2.len() && lent_upto(lent, on, places, of, p) && of.2[p] > 0 && *x
            == of.0[of.1[p] as int].upcoming.row(),
    ensures
        lent_upto(lent.push(x), on.push(of.1[p]), places.push(p), of, p + 1),
{
    reveal(lent_upto);
    lemma_running_next(of.2, p);
}

/// One place further: the place `p` sits out.
proof fn lemma_lent_skips(
    lent: Seq<&NamedBatchedRequest>,
    on: Seq<u16>,
    places: Seq<int>,
    of: (Seq<ActiveRequest>, Seq<u16>, Seq<u32>),
    p: int,
)
    requires
        0 <= p < of.2.len() && lent_upto(lent, on, places, of, p) && of.2[p] == 0,
    ensures
        lent_upto(lent, on, places, of, p + 1),
{
    reveal(lent_upto);
    lemma_running_next(of.2, p);
}

/// The batched request of a place that runs is lent, at the number of those that run before it.
proof fn lemma_lent_at(
    lent: Seq<&NamedBatchedRequest>,
    on: Seq<u16>,
    places: Seq<int>,
    of: (Seq<ActiveRequest>, Seq<u16>, Seq<u32>),
    q: int,
)
    requires
        0 <= q < of.2.len() && of.2[q] > 0 && lent_upto(lent, on, places, of, of.2.len() as int),
    ensures
        0 <= running(of.2, q) < lent.len() && *lent[running(of.2, q)]
            == of.0[of.1[q] as int].upcoming.row() && on[running(of.2, q)] == of.1[q],
{
    reveal(lent_upto);
    let (takes, k) = (of.2, running(of.2, q));
    lemma_running(takes, q, takes.len() as int);
    let r = places[k];
    if r < q {
        lemma_running(takes, r, q);
    } else if q < r {
        lemma_running(takes, q, r);
    }
}

/// No request slot is lent twice, since the order has none twice.
proof fn lemma_lent_once(
    lent: Seq<&NamedBatchedRequest>,
    on: Seq<u16>,
    places: Seq<int>,
    of: (Seq<ActiveRequest>, Seq<u16>, Seq<u32>),
)
    requires
        lent_upto(lent, on, places, of, of.2.len() as int) && order_right(of.1, of.0.len())
            && of.2.len() == of.1.len(),
    ensures
        no_request_slot_twice(on),
{
    reveal(lent_upto);
    assert forall|j: int, k: int| 0 <= j < k < on.len() implies (#[trigger] on[j]) != (
    #[trigger] on[k]) by {
        let (a, b) = (places[j], places[k]);
        assert(a != b);
        assert(of.1[a] != of.1[b]);
    }
}

/// What `lent_upto` says once all places are done.
proof fn lemma_lent_all(
    lent: Seq<&NamedBatchedRequest>,
    on: Seq<u16>,
    places: Seq<int>,
    of: (Seq<ActiveRequest>, Seq<u16>, Seq<u32>),
)
    requires
        lent_upto(lent, on, places, of, of.2.len() as int) && order_right(of.1, of.0.len())
            && of.2.len() == of.1.len(),
    ensures
        no_request_slot_twice(on) && lent.len() == on.len() == running(of.2, of.2.len() as int)
            && on_stand(of.1, of.2, on),
        forall|p: int|
            0 <= p < of.2.len() && #[trigger] of.2[p] > 0 ==> {
                let k = running(of.2, p);
                0 <= k < lent.len() && *lent[k] == of.0[of.1[p] as int].upcoming.row()
            },
{
    lemma_lent_once(lent, on, places, of);
    assert(lent.len() == on.len() == running(of.2, of.2.len() as int)) by {
        reveal(lent_upto);
    }
    assert(on_stand(of.1, of.2, on)) by {
        reveal(on_stand);
        assert forall|p: int| 0 <= p < of.2.len() && #[trigger] of.2[p] > 0 implies on[running(
            of.2,
            p,
        )] == of.1[p] by {
            lemma_lent_at(lent, on, places, of, p);
        }
    }
    assert forall|p: int| 0 <= p < of.2.len() && #[trigger] of.2[p] > 0 implies {
        let k = running(of.2, p);
        0 <= k < lent.len() && *lent[k] == of.0[of.1[p] as int].upcoming.row()
    } by {
        lemma_lent_at(lent, on, places, of, p);
    }
}

/// Lends the batched requests that run, each by the request slot that has it, and puts these
/// request slots into `on`.
#[allow(clippy::ptr_arg, reason = "the active requests are a Vec, whose view the statements speak of")]
pub(super) fn lent_batched_requests<'s>(
    takes: &[u32],
    lines: &RequestSlotTable<()>,
    active_requests: &'s Vec<ActiveRequest>,
    on: &mut Vec<u16>,
) -> (lent: Vec<&'s NamedBatchedRequest>)
    requires
        order_right(lines.order(), active_requests@.len()) && takes@.len() == lines.order().len(),
    ensures
        no_request_slot_twice(final(on)@) && lent@.len() == final(on)@.len() == running(
            takes@,
            takes@.len() as int,
        ),
        forall|p: int|
            0 <= p < takes@.len() && #[trigger] takes@[p] > 0 ==> {
                let k = running(takes@, p);
                0 <= k < lent@.len() && *lent@[k]
                    == active_requests@[lines.order()[p] as int].upcoming.row()
            },
        on_stand(lines.order(), takes@, final(on)@),
{
    let order = lines.request_slots_in_order();
    let mut lent: Vec<&NamedBatchedRequest> = Vec::with_capacity(takes.len());
    on.clear();
    let ghost of = (active_requests@, order@, takes@);
    // The place in the order of each batched request that runs.
    let ghost mut places: Seq<int> = Seq::empty();
    let mut p: usize = 0;
    assert(lent_upto(lent@, on@, places, of, 0)) by {
        reveal(lent_upto);
        lemma_running_next(takes@, 0);
    }
    while p < takes.len()
        invariant
            p <= takes@.len() == order@.len() && order_right(order@, active_requests@.len())
                && order@ == lines.order() && of == (active_requests@, order@, takes@),
            lent_upto(lent@, on@, places, of, p as int),
        decreases takes@.len() - p,
    {
        if takes[p] > 0 {
            let request = active_requests[order[p] as usize].upcoming.lent();
            proof {
                lemma_lent_next(lent@, on@, places, of, p as int, request);
                places = places.push(p as int);
            }
            lent.push(request);
            on.push(order[p]);
        } else {
            proof {
                lemma_lent_skips(lent@, on@, places, of, p as int);
            }
        }
        p += 1;
    }
    proof {
        lemma_lent_all(lent@, on@, places, of);
    }
    lent
}

} // verus!
