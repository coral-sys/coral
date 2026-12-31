//! **What a step notes keeps the requests right**: which went, which did not yet, and which run on.
use super::*;

verus! {

/// After a record the same requests are live, and none is over.
pub(super) proof fn lemma_still_right(
    was: RequestSlotTable<()>,
    now: RequestSlotTable<()>,
    takes: Seq<u32>,
)
    requires
        now.inv() && none_over(was) && lines_went(was, now, takes, takes.len() as int),
    ensures
        still_right(was, now),
{
    reveal(lines_went);
    reveal(still_right);
    assert(takes.take(takes.len() as int) =~= takes);
    assert forall|s: int| 0 <= s < was.request_slots() implies (#[trigger] now.row(s)).live
        == was.row(s).live && now.row(s).over == was.row(s).over by {
        if runs(was.order(), takes, s) {
            let p = choose|p: int|
                0 <= p < takes.len() && #[trigger] takes[p] > 0 && was.order()[p] == s;
            assert(stepped(
                was.row(was.order()[p] as int),
                now.row(was.order()[p] as int),
                takes[p],
            ));
        }
    }
}

/// One more place of the order: its request moved on, or sat the record out.
pub(super) proof fn lemma_stepped(
    was: RequestSlotTable<()>,
    a: RequestSlotTable<()>,
    b: RequestSlotTable<()>,
    takes: Seq<u32>,
    p: int,
)
    requires
        0 <= p < takes.len() == was.order().len() && order_right(was.order(), was.request_slots())
            && lines_went(was, a, takes, p),
        ({
            let s = was.order()[p] as int;
            if takes[p] > 0 {
                &&& a.row(s) == was.row(s) && stepped(was.row(s), b.row(s), takes[p])
                    && b.tokens_of_slot(s) == a.tokens_of_slot(s)
                &&& b.but(a, s) && b.order() == a.order() && b.free() == a.free()
            } else {
                b == a
            }
        }),
    ensures
        lines_went(was, b, takes, p + 1),
{
    reveal(lines_went);
    reveal(RequestSlotTable::but);
    let o = was.order();
    lemma_runs_directly_after(o, takes, p);
    assert forall|q: int| 0 <= q < p + 1 && #[trigger] takes[q] > 0 implies stepped(
        was.row(o[q] as int),
        b.row(o[q] as int),
        takes[q],
    ) by {
        if q < p {
            assert(o[q] != o[p]);
            assert(stepped(was.row(o[q] as int), a.row(o[q] as int), takes[q]));
        }
    }
    assert forall|s: int| 0 <= s < was.request_slots() implies #[trigger] b.tokens_of_slot(s)
        == was.tokens_of_slot(s) by {
        assert(a.tokens_of_slot(s) == was.tokens_of_slot(s));
        if takes[p] > 0 && s != o[p] {
            assert(b.row(s) == a.row(s));
        }
    }
    assert forall|s: int|
        0 <= s < was.request_slots() && !runs(o, takes.take(p + 1), s) implies #[trigger] b.row(s)
        == was.row(s) by {
        assert(a.row(s) == was.row(s));
    }
}

/// The request slot at place `p` ran nothing at an earlier place, since no request slot is in the
/// order twice.
pub(super) proof fn lemma_not_yet(order: Seq<u16>, takes: Seq<u32>, p: int)
    requires
        0 <= p < takes.len() == order.len(),
        forall|a: int, b: int|
            0 <= a < b < order.len() ==> (#[trigger] order[a]) != (#[trigger] order[b]),
    ensures
        !runs(order, takes.take(p), order[p] as int),
{
    let t = takes.take(p);
    if runs(order, t, order[p] as int) {
        let q = choose|q: int| 0 <= q < t.len() && #[trigger] t[q] > 0 && order[q] == order[p];
        assert(order[q] != order[p]);
    }
}

/// One more place: the request slots that run something are those before, and this one if it runs.
pub(super) proof fn lemma_runs_directly_after(order: Seq<u16>, takes: Seq<u32>, p: int)
    requires
        0 <= p < takes.len() == order.len(),
    ensures
        forall|s: int| #[trigger]
            runs(order, takes.take(p + 1), s) == (runs(order, takes.take(p), s) || takes[p] > 0
                && order[p] == s),
{
    let (a, b) = (takes.take(p), takes.take(p + 1));
    assert forall|s: int| #[trigger]
        runs(order, b, s) == (runs(order, a, s) || takes[p] > 0 && order[p] == s) by {
        if runs(order, a, s) {
            let q = choose|q: int| 0 <= q < a.len() && #[trigger] a[q] > 0 && order[q] == s;
            assert(b[q] == a[q]);
        }
        if takes[p] > 0 && order[p] == s {
            assert(b[p] == takes[p]);
        }
        if runs(order, b, s) && !(takes[p] > 0 && order[p] == s) {
            let q = choose|q: int| 0 <= q < b.len() && #[trigger] b[q] > 0 && order[q] == s;
            assert(a[q] == b[q]);
        }
    }
}

} // verus!
