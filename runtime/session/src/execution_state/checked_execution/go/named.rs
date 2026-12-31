//! **The tokens of batched requests that were written and looked up before their tokens were
//! there** are named (`CheckedExecution::look_rows`).
use super::*;

verus! {

/// **The tokens of the first `p` places are named** in the request slots `now`: these batched
/// requests are as their request slots ask for them, and each later one is as it was looked up.
/// `was`: the request slots before. `of`: the batched requests as they were looked up, and which of
/// them waited for a token.
#[verifier::opaque]
spec fn named_upto(
    l: (Seq<ActiveRequest>, Seq<ActiveRequest>),
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    c: StepEdges,
    of: (Seq<NamedBatchedRequest>, Seq<bool>),
    p: int,
) -> bool {
    let (was, now) = l;
    &&& same_active_requests(was, now)
    &&& forall|q: int|
        0 <= q < takes.len() && #[trigger] takes[q] > 0 ==> {
            let (s, k) = (lines.order()[q] as int, running(takes, q));
            let x = now[s].upcoming.row();
            &&& x == (NamedBatchedRequest { take: x.take, ..of.0[k] }) && (!of.1[k] ==> x
                == of.0[k])
            &&& if q < p {
                asks(was[s], lines.row(s), takes[q], k, c, x)
            } else {
                x == of.0[k]
            }
        }
}

/// At the start no token is named.
proof fn lemma_named_none(
    was: Seq<ActiveRequest>,
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    c: StepEdges,
    of: (Seq<NamedBatchedRequest>, Seq<bool>),
)
    requires
        batched_requests_stand(was, lines, takes, c, of.0, of.1),
    ensures
        named_upto((was, was), lines, takes, c, of, 0),
{
    reveal(named_upto);
    reveal(batched_requests_stand);
}

/// One place further: the place `p` runs. In its request slot the token is named, if its batched
/// request goes on from one, and no other request slot changed. `l`: the request slots before all,
/// before this one, and after it.
proof fn lemma_named_next(
    l: (Seq<ActiveRequest>, Seq<ActiveRequest>, Seq<ActiveRequest>),
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    c: StepEdges,
    of: (Seq<NamedBatchedRequest>, Seq<bool>),
    p: int,
)
    requires
        0 <= p < takes.len() == lines.order().len() && takes[p] > 0 && order_right(
            lines.order(),
            l.0.len(),
        ) && c.form == lines.form(),
        all_may(l.0, lines, takes, takes.len() as int) && last_tokens_known(
            l.0,
            lines,
            takes,
            takes.len() as int,
        ) && batched_requests_stand(l.0, lines, takes, c, of.0, of.1),
        named_upto((l.0, l.1), lines, takes, c, of, p),
        l.2.len() == l.1.len() && forall|j: int|
            0 <= j < l.1.len() && j != lines.order()[p] ==> #[trigger] l.2[j] == l.1[j],
        ({
            let (a, b) = (l.1[lines.order()[p] as int], l.2[lines.order()[p] as int]);
            same_active_request(a, b) && b.upcoming.row() == if continues_from_token(lines, p) {
                NamedBatchedRequest { take: take_from_last_token(a), ..a.upcoming.row() }
            } else {
                a.upcoming.row()
            }
        }),
    ensures
        named_upto((l.0, l.2), lines, takes, c, of, p + 1),
{
    reveal(named_upto);
    reveal(batched_requests_stand);
    let (was, a, now) = l;
    let (o, i) = (lines.order(), lines.order()[p] as int);
    assert(same_active_request(was[i], a[i]));
    assert forall|j: int| 0 <= j < was.len() implies same_active_request(
        was[j],
        #[trigger] now[j],
    ) by {
        assert(same_active_request(was[j], a[j]));
    }
    assert forall|q: int| 0 <= q < takes.len() && #[trigger] takes[q] > 0 implies {
        let (s, k) = (o[q] as int, running(takes, q));
        let x = now[s].upcoming.row();
        &&& x == (NamedBatchedRequest { take: x.take, ..of.0[k] }) && (!of.1[k] ==> x == of.0[k])
        &&& if q < p + 1 {
            asks(was[s], lines.row(s), takes[q], k, c, x)
        } else {
            x == of.0[k]
        }
    } by {
        if q != p {
            assert(o[q] != o[p]);
            assert(now[o[q] as int] == a[o[q] as int]);
        }
    }
}

/// One place further: the place `p` sits out.
proof fn lemma_named_skips(
    l: (Seq<ActiveRequest>, Seq<ActiveRequest>),
    lines: RequestSlotTable<()>,
    takes: Seq<u32>,
    c: StepEdges,
    of: (Seq<NamedBatchedRequest>, Seq<bool>),
    p: int,
)
    requires
        0 <= p < takes.len() && takes[p] == 0 && named_upto(l, lines, takes, c, of, p),
    ensures
        named_upto(l, lines, takes, c, of, p + 1),
{
    reveal(named_upto);
}

/// **Names the tokens of batched requests that were looked up early** (`batched_requests_stand`):
/// each that goes on from a token takes in the one that its request slot has by then, and nothing
/// else of any of them changes. `of`: the batched requests as they were looked up, and which of
/// them waited for a token.
#[allow(clippy::ptr_arg, reason = "the active requests are a Vec, whose view the statements speak of")]
pub(super) fn name_tokens(
    takes: &[u32],
    lines: &RequestSlotTable<()>,
    active_requests: &mut Vec<ActiveRequest>,
    Ghost(c): Ghost<StepEdges>,
    Ghost(of): Ghost<(Seq<NamedBatchedRequest>, Seq<bool>)>,
)
    requires
        order_right(lines.order(), old(active_requests)@.len()) && lines.request_slots() == old(
            active_requests,
        )@.len() && c.form == lines.form(),
        all_may(old(active_requests)@, *lines, takes@, takes@.len() as int) && last_tokens_known(
            old(active_requests)@,
            *lines,
            takes@,
            takes@.len() as int,
        ),
        batched_requests_stand(old(active_requests)@, *lines, takes@, c, of.0, of.1),
    ensures
        same_active_requests(old(active_requests)@, final(active_requests)@),
        all_asked(
            old(active_requests)@,
            *lines,
            takes@,
            c,
            final(active_requests)@,
            takes@.len() as int,
        ),
        forall|p: int|
            0 <= p < takes@.len() && #[trigger] takes@[p] > 0 ==> {
                let (x, k) = (
                    final(active_requests)@[lines.order()[p] as int].upcoming.row(),
                    running(takes@, p),
                );
                x == (NamedBatchedRequest { take: x.take, ..of.0[k] }) && (!of.1[k] ==> x
                    == of.0[k])
            },
{
    let order = lines.request_slots_in_order();
    let ghost was = active_requests@;
    proof {
        lemma_named_none(was, *lines, takes@, c, of);
        assert(takes@.len() == order@.len()) by {
            reveal(batched_requests_stand);
        }
    }
    let mut p: usize = 0;
    while p < takes.len()
        invariant
            p <= takes@.len() == order@.len() && order_right(order@, was.len()) && order@
                == lines.order() && lines.request_slots() == was.len() && c.form == lines.form()
                && active_requests@.len() == was.len(),
            all_may(was, *lines, takes@, takes@.len() as int) && last_tokens_known(
                was,
                *lines,
                takes@,
                takes@.len() as int,
            ) && batched_requests_stand(was, *lines, takes@, c, of.0, of.1),
            named_upto((was, active_requests@), *lines, takes@, c, of, p as int),
        decreases takes@.len() - p,
    {
        if takes[p] > 0 {
            let i = order[p] as usize;
            let ghost a = active_requests@;
            let line = lines.request_slot_entry(order[p]);
            if lines.step_form().words && line.old >= line.prompt {
                let last_token = active_requests[i].goes_on_from();
                active_requests[i].upcoming.set_input_source(last_token);
            }
            proof {
                lemma_named_next((was, a, active_requests@), *lines, takes@, c, of, p as int);
            }
        } else {
            proof {
                lemma_named_skips((was, active_requests@), *lines, takes@, c, of, p as int);
            }
        }
        p += 1;
    }
    proof {
        reveal(named_upto);
    }
}

} // verus!
