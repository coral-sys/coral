//! **What went is written down**: an entry for each batched request that ran something, and in its
//! request slot the step that it goes on from.
use super::*;

verus! {

/// Each entry of `requests` is that of the request slot at place `of[k]` of the order, below `p`,
/// and these places rise.
#[verifier::opaque]
spec fn placed(
    requests: Seq<LaunchedBatchedRequest>,
    order: Seq<u16>,
    of: Seq<int>,
    p: int,
) -> bool {
    &&& of.len() == requests.len()
    &&& forall|k: int|
        0 <= k < of.len() ==> 0 <= #[trigger] of[k] < p && requests[k].batch_index == k
            && requests[k].request_slot == order[of[k]]
    &&& forall|k: int, m: int| 0 <= k < m < of.len() ==> #[trigger] of[k] < #[trigger] of[m]
}

/// One place further: the place `p` has an entry of its own, or none.
proof fn lemma_placed_next(
    requests: Seq<LaunchedBatchedRequest>,
    order: Seq<u16>,
    of: Seq<int>,
    p: int,
    w: LaunchedBatchedRequest,
)
    requires
        0 <= p && placed(requests, order, of, p),
    ensures
        placed(requests, order, of, p + 1),
        w.batch_index == requests.len() && w.request_slot == order[p] ==> placed(
            requests.push(w),
            order,
            of.push(p),
            p + 1,
        ),
{
    reveal(placed);
}

/// Entries that stand as `placed` says are of different request slots, each one of the order.
proof fn lemma_placed(
    requests: Seq<LaunchedBatchedRequest>,
    order: Seq<u16>,
    of: Seq<int>,
    request_slots: nat,
)
    requires
        placed(requests, order, of, order.len() as int) && order_right(order, request_slots),
    ensures
        distinct_request_slots_in_batch_order(requests, request_slots),
        forall|k: int|
            0 <= k < requests.len() ==> in_order(
                order,
                (#[trigger] requests[k]).request_slot as int,
            ),
{
    reveal(placed);
    reveal(distinct_request_slots_in_batch_order);
    assert forall|k: int| 0 <= k < requests.len() implies in_order(
        order,
        (#[trigger] requests[k]).request_slot as int,
    ) && requests[k].request_slot < request_slots by {
        assert(order[of[k]] < request_slots);
    }
    assert forall|k: int, m: int| 0 <= k < m < requests.len() implies (
    #[trigger] requests[k]).request_slot != (#[trigger] requests[m]).request_slot
        && requests[k].batch_index < requests[m].batch_index by {
        assert(of[k] < of[m]);
        assert(order[of[k]] != order[of[m]]);
    }
}

/// What the batched request at place `q` left stays when a later one is written down: its entry and
/// its active request are not touched. `l`: the active requests before the record, before that
/// later one, and after it.
proof fn lemma_went_kept(
    l: (Seq<ActiveRequest>, Seq<ActiveRequest>, Seq<ActiveRequest>),
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    x: SentInvocation,
    requests: Seq<LaunchedBatchedRequest>,
    w: LaunchedBatchedRequest,
    q: int,
)
    requires
        went_one(l.0, l.1, lines, takes, x, requests, q) && l.2[lines.order()[q] as int]
            == l.1[lines.order()[q] as int],
    ensures
        went_one(l.0, l.2, lines, takes, x, requests.push(w), q),
{
    reveal(went_one);
}

/// What the batched request at place `p` leaves, whose entry is the next one. `l` as in
/// `lemma_went_kept`.
proof fn lemma_went_now(
    l: (Seq<ActiveRequest>, Seq<ActiveRequest>, Seq<ActiveRequest>),
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    x: SentInvocation,
    requests: Seq<LaunchedBatchedRequest>,
    w: LaunchedBatchedRequest,
    p: int,
)
    requires
        running(takes, p) == requests.len(),
        ({
            let i = lines.order()[p] as int;
            same_active_request(l.0[i], l.1[i]) && moved(
                l.1[i],
                l.2[i],
                has_proposed_tokens(lines.row(i), takes[p]),
                x.steps@[requests.len() as int],
                ends_prompt(lines.row(i), takes[p], lines.form()),
                lines.form(),
            ) && w.request_slot == i && w.old == lines.row(i).old
        }),
        w.batch_index == requests.len() && w.steps == takes[p] && w.gives
            == x.steps@[requests.len() as int].reads@.len(),
    ensures
        went_one(l.0, l.2, lines, takes, x, requests.push(w), p),
{
    reveal(went_one);
}

/// What all batched requests left together.
proof fn lemma_went_all(
    s: Seq<ActiveRequest>,
    b: Seq<ActiveRequest>,
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    x: SentInvocation,
    requests: Seq<LaunchedBatchedRequest>,
)
    requires
        b.len() == s.len() && requests.len() == running(takes, takes.len() as int) && requests.len()
            == x.steps@.len(),
        forall|q: int|
            0 <= q < takes.len() && #[trigger] takes[q] > 0 ==> went_one(
                s,
                b,
                lines,
                takes,
                x,
                requests,
                q,
            ),
        forall|j: int|
            0 <= j < s.len() && !runs(lines.order(), takes, j) ==> same_active_request(
                s[j],
                #[trigger] b[j],
            ),
    ensures
        active_requests_advanced(s, b, lines, takes, x) && went_of(lines, takes, x, requests),
{
    reveal(went_one);
    reveal(active_requests_advanced);
    reveal(went_of);
}

/// **What the first `p` places left is written down** in the active requests `l.1` and the entries
/// `requests`: what each that ran left (`went_one`), and the request slots of the others are as
/// they were in `l.0`.
#[verifier::opaque]
spec fn noted_upto(
    l: (Seq<ActiveRequest>, Seq<ActiveRequest>),
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    x: SentInvocation,
    requests: Seq<LaunchedBatchedRequest>,
    p: int,
) -> bool {
    &&& l.1.len() == l.0.len()
    &&& forall|q: int|
        0 <= q < p && #[trigger] takes[q] > 0 ==> went_one(l.0, l.1, lines, takes, x, requests, q)
    &&& forall|j: int|
        0 <= j < l.0.len() && !runs(lines.order(), takes.take(p), j) ==> same_active_request(
            l.0[j],
            #[trigger] l.1[j],
        )
}

/// The request slot of the place `p`, which is not written down, is as it was.
proof fn lemma_noted_waits(
    l: (Seq<ActiveRequest>, Seq<ActiveRequest>),
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    x: SentInvocation,
    requests: Seq<LaunchedBatchedRequest>,
    p: int,
)
    requires
        0 <= p < takes.len() == lines.order().len() && order_right(lines.order(), l.0.len())
            && noted_upto(l, lines, takes, x, requests, p),
    ensures
        same_active_request(l.0[lines.order()[p] as int], l.1[lines.order()[p] as int]),
{
    reveal(noted_upto);
    lemma_not_yet(lines.order(), takes, p);
}

/// One place further: the entry `w` of the place `p` is the next one. `l`: the active requests
/// before the record, before this place, and after it.
proof fn lemma_noted_next(
    l: (Seq<ActiveRequest>, Seq<ActiveRequest>, Seq<ActiveRequest>),
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    x: SentInvocation,
    requests: Seq<LaunchedBatchedRequest>,
    w: LaunchedBatchedRequest,
    p: int,
)
    requires
        0 <= p < takes.len() == lines.order().len() && takes[p] > 0 && order_right(
            lines.order(),
            l.0.len(),
        ) && noted_upto((l.0, l.1), lines, takes, x, requests, p),
        running(takes, p) == requests.len() && w.batch_index == requests.len() && w.steps
            == takes[p] && w.gives == x.steps@[requests.len() as int].reads@.len(),
        l.2.len() == l.1.len() && forall|j: int|
            0 <= j < l.1.len() && j != lines.order()[p] ==> #[trigger] l.2[j] == l.1[j],
        ({
            let i = lines.order()[p] as int;
            moved(
                l.1[i],
                l.2[i],
                has_proposed_tokens(lines.row(i), takes[p]),
                x.steps@[requests.len() as int],
                ends_prompt(lines.row(i), takes[p], lines.form()),
                lines.form(),
            ) && w.request_slot == i && w.old == lines.row(i).old
        }),
    ensures
        noted_upto((l.0, l.2), lines, takes, x, requests.push(w), p + 1),
{
    lemma_noted_waits((l.0, l.1), lines, takes, x, requests, p);
    lemma_went_now(l, lines, takes, x, requests, w, p);
    lemma_runs_directly_after(lines.order(), takes, p);
    reveal(noted_upto);
    let o = lines.order();
    assert forall|q: int| 0 <= q < p + 1 && #[trigger] takes[q] > 0 implies went_one(
        l.0,
        l.2,
        lines,
        takes,
        x,
        requests.push(w),
        q,
    ) by {
        if q < p {
            assert(o[q] != o[p]);
            assert(l.2[o[q] as int] == l.1[o[q] as int]);
            lemma_went_kept(l, lines, takes, x, requests, w, q);
        }
    }
    assert forall|j: int|
        0 <= j < l.0.len() && !runs(o, takes.take(p + 1), j) implies same_active_request(
        l.0[j],
        #[trigger] l.2[j],
    ) by {
        assert(l.2[j] == l.1[j]);
    }
}

/// One place further: the place `p` sits out.
proof fn lemma_noted_skips(
    l: (Seq<ActiveRequest>, Seq<ActiveRequest>),
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    x: SentInvocation,
    requests: Seq<LaunchedBatchedRequest>,
    p: int,
)
    requires
        0 <= p < takes.len() == lines.order().len() && takes[p] == 0 && noted_upto(
            l,
            lines,
            takes,
            x,
            requests,
            p,
        ),
    ensures
        noted_upto(l, lines, takes, x, requests, p + 1),
{
    reveal(noted_upto);
    lemma_runs_directly_after(lines.order(), takes, p);
}

/// Writes down what went: an entry for each batched request that ran something, and in its request
/// slot the step that it goes on from.
#[allow(clippy::ptr_arg, reason = "the active requests are a Vec, whose view the statements speak of")]
pub(super) fn note_batched_requests(
    takes: &[u32],
    lines: &RequestSlotTable<()>,
    active_requests: &mut Vec<ActiveRequest>,
    x: &SentInvocation,
    room: &mut GoRoom,
    c: &StepEdges,
    Ghost(before): Ghost<Seq<ActiveRequest>>,
)
    requires
        order_right(lines.order(), old(active_requests)@.len()) && takes@.len()
            == lines.order().len() && lines.request_slots() == old(active_requests)@.len(),
        same_active_requests(before, old(active_requests)@) && old(room).requests@.len() == 0
            && c.page > 0 && c.form == lines.form(),
        all_may(before, *lines, takes@, takes@.len() as int),
        x.steps@.len() == running(takes@, takes@.len() as int),
        forall|i: int|
            0 <= i < x.steps@.len() ==> (#[trigger] x.steps@[i]).reads@.len() <= u16::MAX,
    ensures
        final(active_requests)@.len() == old(active_requests)@.len(),
        active_requests_advanced(before, final(active_requests)@, *lines, takes@, *x),
        went_of(*lines, takes@, *x, final(room).requests@),
        distinct_request_slots_in_batch_order(final(room).requests@, before.len()) && in_turn(
            final(room).requests@,
            0,
        ),
        c.form.apart ==> final(room).ends@.len() == 0,
        forall|k: int|
            0 <= k < final(room).requests@.len() ==> in_order(
                lines.order(),
                (#[trigger] final(room).requests@[k]).request_slot as int,
            ),
{
    let order = lines.request_slots_in_order();
    let ghost all = takes@.len() as int;
    // Whose entry each one is: its place among the request slots.
    let ghost mut of: Seq<int> = Seq::empty();
    let (mut p, mut i): (usize, usize) = (0, 0);
    let mut out: u32 = 0;
    room.ends.clear();
    room.gone.clear();
    assert(in_turn(room.requests@, 0) && placed(room.requests@, order@, of, 0)) by {
        reveal(in_turn);
        reveal(placed);
    }
    assert(noted_upto((before, active_requests@), *lines, takes@, *x, room.requests@, 0)) by {
        reveal(noted_upto);
    }
    proof {
        lemma_running_next(takes@, 0);
    }
    while p < takes.len()
        invariant
            p <= takes@.len() == order@.len() == all && c.page > 0 && c.form == lines.form() && (
            c.form.apart ==> room.ends@.len() == 0) && order_right(order@, before.len())
                && active_requests@.len() == before.len(),
            order@ == lines.order() && lines.request_slots() == before.len(),
            all_may(before, *lines, takes@, takes@.len() as int),
            x.steps@.len() == running(takes@, all) && i == running(takes@, p as int)
                && room.requests@.len() == i,
            forall|i: int|
                0 <= i < x.steps@.len() ==> (#[trigger] x.steps@[i]).reads@.len() <= u16::MAX,
            out <= p * 65535 && out == outputs_of_first(room.requests@, i as int) && in_turn(
                room.requests@,
                0,
            ),
            placed(room.requests@, order@, of, p as int),
            noted_upto((before, active_requests@), *lines, takes@, *x, room.requests@, p as int),
        decreases takes@.len() - p,
    {
        let n = takes[p];
        let ghost (a, r0) = (active_requests@, room.requests@);
        proof {
            lemma_running(takes@, p as int, all);
            lemma_running(takes@, p + 1, all);
            lemma_running_next(takes@, p as int);
        }
        if n > 0 {
            let s = order[p] as usize;
            proof {
                lemma_noted_waits((before, a), *lines, takes@, *x, r0, p as int);
            }
            let new = &x.steps[i];
            let gives = new.reads.as_slice().len() as u32;
            let line = lines.request_slot_entry(order[p]);
            let w = LaunchedBatchedRequest {
                request_slot: order[p],
                batch_index: i as u16,
                old: line.old,
                steps: n,
                gives,
                out,
            };
            room.requests.push(w);
            if c.form.words && line.old >= line.prompt && active_requests[s].last_token.is_none() {
                active_requests[s].by_gpu = true;
            }
            let ends = c.form.apart && line.old < line.prompt && line.prompt - line.old == n;
            note_one(
                &mut active_requests[s],
                new,
                &w,
                (n > 1 && line.old >= line.prompt, ends),
                c,
                &mut room.gone,
                &mut room.ends,
            );
            proof {
                lemma_placed_next(r0, order@, of, p as int, w);
                of = of.push(p as int);
                super::super::super::flights::lemma_one_more(r0, w);
                assert(room.requests@ == r0.push(w));
                lemma_noted_next(
                    (before, a, active_requests@),
                    *lines,
                    takes@,
                    *x,
                    r0,
                    w,
                    p as int,
                );
            }
            out += gives;
            i += 1;
        } else {
            proof {
                lemma_placed_next(
                    r0,
                    order@,
                    of,
                    p as int,
                    LaunchedBatchedRequest {
                        request_slot: 0,
                        batch_index: 0,
                        old: 0,
                        steps: 0,
                        gives: 0,
                        out: 0,
                    },
                );
                lemma_noted_skips((before, a), *lines, takes@, *x, r0, p as int);
            }
        }
        p += 1;
    }
    proof {
        assert(takes@.take(all) =~= takes@);
        reveal(noted_upto);
        lemma_went_all(before, active_requests@, *lines, takes@, *x, room.requests@);
        lemma_placed(room.requests@, order@, of, before.len());
    }
}

} // verus!
