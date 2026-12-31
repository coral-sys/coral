//! **The batched requests that a record asks for** are those of the active requests, in their
//! order.
use super::*;

verus! {

/// There is only one list that `on_stand` allows.
pub(super) proof fn lemma_on_same(order: Seq<u16>, takes: Seq<u32>, a: Seq<u16>, b: Seq<u16>)
    requires
        on_stand(order, takes, a) && on_stand(order, takes, b),
    ensures
        a == b,
{
    reveal(on_stand);
    assert forall|k: int| 0 <= k < a.len() implies a[k] == b[k] by {
        let p = lemma_running_onto(takes, k, takes.len() as int);
        assert(takes[p] > 0 && running(takes, p) == k);
    }
    assert(a =~= b);
}

/// Every batch index below the number of batched requests that run belongs to one of them.
proof fn lemma_running_onto(takes: Seq<u32>, k: int, n: int) -> (p: int)
    requires
        0 <= n <= takes.len() && 0 <= k < running(takes, n),
    ensures
        0 <= p < n && takes[p] > 0 && running(takes, p) == k,
    decreases n,
{
    reveal(running);
    if takes[n - 1] > 0 && running(takes, n - 1) == k {
        n - 1
    } else {
        lemma_running_onto(takes, k, n - 1)
    }
}

/// **Batched requests that were looked up still stand after requests took their tokens in**: no
/// batched request, step or proposed token changed, and none moved in the order.
pub(in crate::execution_state::checked_execution) proof fn lemma_batched_requests_stand(
    a: Seq<ActiveRequest>,
    al: RequestSlotTable<()>,
    b: Seq<ActiveRequest>,
    bl: RequestSlotTable<()>,
    takes: Seq<u32>,
    c: StepEdges,
    look: (Seq<NamedBatchedRequest>, Seq<bool>),
)
    requires
        batched_requests_stand(a, al, takes, c, look.0, look.1) && b.len() == a.len() && bl.order()
            == al.order() && order_right(al.order(), a.len()),
        all_wait(a, al, b, bl),
    ensures
        batched_requests_stand(b, bl, takes, c, look.0, look.1),
{
    reveal(batched_requests_stand);
    assert forall|p: int| 0 <= p < takes.len() && #[trigger] takes[p] > 0 implies {
        let (s, k) = (bl.order()[p] as int, running(takes, p));
        &&& b[s].upcoming.row() == look.0[k] && asks_but_token(
            b[s],
            bl.row(s),
            takes[p],
            k,
            c,
            look.0[k],
        )
        &&& look.1[k] == continues_from_token(bl, p)
    } by {
        let s = al.order()[p] as int;
        assert(waits_as_before(a[s], b[s]));
    }
}

/// One more batched request is written, the one at place `p`, and only its own request slot
/// changed.
pub(super) proof fn lemma_batched_request_written(
    late: bool,
    of: ActiveRequestsWritten,
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    c: StepEdges,
    p: int,
)
    requires
        order_right(lines.order(), of.was.len()) && takes.len() == lines.order().len() && 0 <= p
            < takes.len() && takes[p] > 0,
        same_active_requests(of.was, of.a) && all_written(late, of.was, lines, takes, c, of.a, p)
            && of.now.len() == of.a.len(),
        forall|j: int|
            0 <= j < of.a.len() && j != lines.order()[p] ==> #[trigger] of.now[j] == of.a[j],
        ({
            let s = lines.order()[p] as int;
            same_active_request(of.a[s], of.now[s]) && if late {
                asks_but_token(
                    of.a[s],
                    lines.row(s),
                    takes[p],
                    running(takes, p),
                    c,
                    of.now[s].upcoming.row(),
                )
            } else {
                asks(
                    of.a[s],
                    lines.row(s),
                    takes[p],
                    running(takes, p),
                    c,
                    of.now[s].upcoming.row(),
                )
            }
        }),
    ensures
        same_active_requests(of.was, of.now) && all_written(
            late,
            of.was,
            lines,
            takes,
            c,
            of.now,
            p + 1,
        ),
{
    let ActiveRequestsWritten { was, a, now } = of;
    assert forall|j: int| 0 <= j < was.len() implies same_active_request(
        was[j],
        #[trigger] now[j],
    ) by {
        assert(same_active_request(was[j], a[j]));
    }
    assert forall|q: int| 0 <= q < p + 1 && #[trigger] takes[q] > 0 implies {
        let s = lines.order()[q] as int;
        if late {
            asks_but_token(
                was[s],
                lines.row(s),
                takes[q],
                running(takes, q),
                c,
                now[s].upcoming.row(),
            )
        } else {
            asks(was[s], lines.row(s), takes[q], running(takes, q), c, now[s].upcoming.row())
        }
    } by {
        if q < p {
            assert(lines.order()[q] != lines.order()[p]);
            assert(now[lines.order()[q] as int] == a[lines.order()[q] as int]);
        } else {
            assert(same_active_request(was[lines.order()[p] as int], a[lines.order()[p] as int]));
        }
    }
}

/// No batched request of such a record gives more tokens than 16 bits count, so the total is below
/// 2^32.
pub(super) proof fn lemma_few_each(asked: Seq<NamedBatchedRequest>, x: Seq<AddedSteps>)
    requires
        forall|i: int|
            0 <= i < asked.len() ==> gives_right(#[trigger] asked[i], x[i].reads@.len() as int),
        forall|i: int| 0 <= i < asked.len() ==> few_tokens(#[trigger] asked[i]),
    ensures
        forall|i: int| 0 <= i < asked.len() ==> (#[trigger] x[i]).reads@.len() <= u16::MAX,
{
    assert forall|i: int| 0 <= i < asked.len() implies (#[trigger] x[i]).reads@.len()
        <= u16::MAX by {
        assert(gives_right(asked[i], x[i].reads@.len() as int));
    }
}

/// The batched requests that the active requests `now` lend are what the active requests `before`
/// ask for, and none takes in more than one token and its proposed tokens.
pub(super) proof fn lemma_batched_requests_asked(
    before: Seq<ActiveRequest>,
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    c: StepEdges,
    now: Seq<ActiveRequest>,
    asked: Seq<NamedBatchedRequest>,
)
    requires
        all_asked(before, lines, takes, c, now, takes.len() as int) && all_may(
            before,
            lines,
            takes,
            takes.len() as int,
        ),
        asked.len() == running(takes, takes.len() as int),
        forall|p: int|
            0 <= p < takes.len() && #[trigger] takes[p] > 0 ==> asked[running(takes, p)]
                == now[lines.order()[p] as int].upcoming.row(),
    ensures
        asked_of(before, lines, takes, c, asked),
        forall|k: int| 0 <= k < asked.len() ==> few_tokens(#[trigger] asked[k]),
{
    reveal(asked_of);
    assert forall|k: int| 0 <= k < asked.len() implies few_tokens(#[trigger] asked[k]) by {
        let p = lemma_running_onto(takes, k, takes.len() as int);
        assert(takes[p] > 0);
    }
}

/// The batched requests that the request slots `now` lend are those that were looked up, with their
/// tokens named (`name_tokens`).
pub(super) proof fn lemma_tokens_named(
    before: Seq<ActiveRequest>,
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    c: StepEdges,
    now: Seq<ActiveRequest>,
    of: (Seq<NamedBatchedRequest>, Seq<bool>),
    asked: Seq<NamedBatchedRequest>,
)
    requires
        batched_requests_stand(before, lines, takes, c, of.0, of.1),
        forall|p: int|
            0 <= p < takes.len() && #[trigger] takes[p] > 0 ==> {
                let (x, k) = (now[lines.order()[p] as int].upcoming.row(), running(takes, p));
                x == (NamedBatchedRequest { take: x.take, ..of.0[k] }) && (!of.1[k] ==> x
                    == of.0[k])
            },
        asked.len() == running(takes, takes.len() as int),
        forall|p: int|
            0 <= p < takes.len() && #[trigger] takes[p] > 0 ==> asked[running(takes, p)]
                == now[lines.order()[p] as int].upcoming.row(),
    ensures
        tokens_named(of.0, asked, of.1),
{
    reveal(batched_requests_stand);
    assert forall|k: int| 0 <= k < asked.len() implies #[trigger] asked[k] == (NamedBatchedRequest {
        take: asked[k].take,
        ..of.0[k]
    }) && (!of.1[k] ==> asked[k].take == of.0[k].take) by {
        let p = lemma_running_onto(takes, k, takes.len() as int);
        assert(takes[p] > 0);
    }
}

/// `fed_rows` has one answer for each batched request that runs something.
proof fn lemma_fed_rows(lines: RequestSlotTable<()>, takes: Seq<u32>, upto: int)
    requires
        0 <= upto <= takes.len(),
    ensures
        fed_rows(lines, takes, upto).len() == running(takes, upto),
    decreases upto,
{
    lemma_running_next(takes, upto - 1);
    if upto > 0 {
        lemma_fed_rows(lines, takes, upto - 1);
    }
}

/// The answer of `fed_rows` for the batched request at place `p`.
proof fn lemma_fed_batched_request(lines: RequestSlotTable<()>, takes: Seq<u32>, p: int, upto: int)
    requires
        0 <= p < upto <= takes.len() && takes[p] > 0,
    ensures
        0 <= running(takes, p) < fed_rows(lines, takes, upto).len() && fed_rows(
            lines,
            takes,
            upto,
        )[running(takes, p)] == continues_from_token(lines, p),
    decreases upto,
{
    if p < upto - 1 {
        lemma_fed_batched_request(lines, takes, p, upto - 1);
    } else {
        lemma_fed_rows(lines, takes, p);
        lemma_running(takes, p, p);
    }
}

/// The batched requests that the request slots `now` lend were written for the request slots as
/// they are, except for their tokens (`write_batched_requests`).
pub(super) proof fn lemma_batched_requests_looked(
    before: Seq<ActiveRequest>,
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    c: StepEdges,
    now: Seq<ActiveRequest>,
    asked: Seq<NamedBatchedRequest>,
    fed: Seq<bool>,
)
    requires
        same_active_requests(before, now) && order_right(lines.order(), before.len()) && takes.len()
            == lines.order().len(),
        all_written(true, before, lines, takes, c, now, takes.len() as int),
        asked.len() == running(takes, takes.len() as int) && fed == fed_rows(
            lines,
            takes,
            takes.len() as int,
        ),
        forall|p: int|
            0 <= p < takes.len() && #[trigger] takes[p] > 0 ==> asked[running(takes, p)]
                == now[lines.order()[p] as int].upcoming.row(),
    ensures
        batched_requests_stand(now, lines, takes, c, asked, fed),
{
    reveal(batched_requests_stand);
    lemma_fed_rows(lines, takes, takes.len() as int);
    assert forall|p: int| 0 <= p < takes.len() && #[trigger] takes[p] > 0 implies {
        let (s, k) = (lines.order()[p] as int, running(takes, p));
        &&& now[s].upcoming.row() == asked[k] && asks_but_token(
            now[s],
            lines.row(s),
            takes[p],
            k,
            c,
            asked[k],
        )
        &&& fed[k] == continues_from_token(lines, p)
    } by {
        let s = lines.order()[p] as int;
        lemma_fed_batched_request(lines, takes, p, takes.len() as int);
        assert(same_active_request(before[s], now[s]));
        assert(asks_but_token(
            before[s],
            lines.row(s),
            takes[p],
            running(takes, p),
            c,
            now[s].upcoming.row(),
        ));
    }
}

/// A request slot without a batched request in `order` has none in the record.
pub(super) proof fn lemma_batched_requests_in_order(
    requests: Seq<LaunchedBatchedRequest>,
    order: Seq<u16>,
)
    requires
        forall|k: int|
            0 <= k < requests.len() ==> in_order(
                order,
                (#[trigger] requests[k]).request_slot as int,
            ),
    ensures
        forall|s: int| !in_order(order, s) ==> !#[trigger] has_batched_request(requests, s),
{
    reveal(has_batched_request);
    assert forall|s: int| !in_order(order, s) implies !#[trigger] has_batched_request(
        requests,
        s,
    ) by {
        if has_batched_request(requests, s) {
            let k = choose|k: int|
                0 <= k < requests.len() && (#[trigger] requests[k]).request_slot == s;
            assert(in_order(order, requests[k].request_slot as int));
        }
    }
}

} // verus!
