//! **The full pages that wait to be offered to the prefix cache** ([`PageToOffer`]): a queue with
//! the page that got full first in front. When a request leaves, all marks of its request slot
//! leave the queue together.
use std::collections::VecDeque;
use vstd::prelude::*;

verus! {

/// **A full page that the prefix cache may have**, in all stores: its request holds it alone, and
/// every step on it is judged.
#[derive(Clone, Copy)]
pub struct PageToOffer {
    /// The request slot of its request.
    pub request_slot: usize,
    /// Its place in the request slot's list of each store.
    pub page_index: usize,
}

/// The marks that are not of request slot `q`, in their order.
#[verifier::opaque]
pub open spec fn marks_of_other_slots(marks: Seq<PageToOffer>, q: int) -> Seq<PageToOffer>
    decreases marks.len(),
{
    if marks.len() == 0 {
        marks
    } else {
        let before = marks_of_other_slots(marks.drop_last(), q);
        if marks.last().request_slot != q {
            before.push(marks.last())
        } else {
            before
        }
    }
}

/// **Each of them was there and is no mark of `q`, all others are there, and none twice.**
pub proof fn lemma_of_others(marks: Seq<PageToOffer>, q: int)
    ensures
        forall|k: int|
            0 <= k < marks_of_other_slots(marks, q).len() ==> (#[trigger] marks_of_other_slots(
                marks,
                q,
            )[k]).request_slot != q && marks.contains(marks_of_other_slots(marks, q)[k]),
        forall|m: PageToOffer|
            m.request_slot != q && #[trigger] marks.contains(m) ==> marks_of_other_slots(
                marks,
                q,
            ).contains(m),
        marks.no_duplicates() ==> marks_of_other_slots(marks, q).no_duplicates(),
    decreases marks.len(),
{
    reveal(marks_of_other_slots);
    if marks.len() > 0 {
        let (before, last, had) = (
            marks.drop_last(),
            marks.last(),
            marks_of_other_slots(marks.drop_last(), q),
        );
        lemma_of_others(before, q);
        let now = marks_of_other_slots(marks, q);
        assert forall|k: int| 0 <= k < now.len() implies (#[trigger] now[k]).request_slot != q
            && marks.contains(now[k]) by {
            if k < had.len() {
                assert(before.contains(had[k]));
                assert(marks[before.index_of(had[k])] == had[k]);
            } else {
                assert(marks[marks.len() - 1] == last);
            }
        }
        assert forall|m: PageToOffer|
            m.request_slot != q && #[trigger] marks.contains(m) implies now.contains(m) by {
            let j = marks.index_of(m);
            if j < before.len() {
                assert(before[j] == m);
                assert(before.contains(m));
                assert(marks_of_other_slots(before, q).contains(m));
                assert(had.contains(m));
                assert(now[had.index_of(m)] == m);
            } else {
                assert(now[now.len() - 1] == m);
            }
        }
        if marks.no_duplicates() && last.request_slot != q {
            assert(before.no_duplicates());
            assert(!had.contains(last)) by {
                if had.contains(last) {
                    let k = had.index_of(last);
                    assert(before.contains(had[k]));
                    assert(marks[before.index_of(last)] == marks[marks.len() - 1]);
                }
            }
        }
    }
}

/// The marks of request slot `q` leave the queue, and those of others stay in their order.
pub(super) fn drop_of(marks: &mut VecDeque<PageToOffer>, q: usize)
    ensures
        final(marks)@ == marks_of_other_slots(old(marks)@, q as int),
{
    let ghost was = marks@;
    let n = marks.len();
    let mut i: usize = 0;
    proof {
        reveal(marks_of_other_slots);
        assert(was.skip(0) + marks_of_other_slots(was.take(0), q as int) =~= was);
    }
    while i < n
        invariant
            i <= n && n == was.len() && marks@ == was.skip(i as int) + marks_of_other_slots(
                was.take(i as int),
                q as int,
            ),
        decreases n - i,
    {
        let ghost had = marks_of_other_slots(was.take(i as int), q as int);
        if let Some(m) = marks.pop_front() {
            proof {
                reveal(marks_of_other_slots);
                assert(m == was[i as int]);
                assert(was.take(i + 1).drop_last() =~= was.take(i as int));
                assert(marks@ =~= was.skip(i + 1) + had);
            }
            if m.request_slot != q {
                marks.push_back(m);
                assert(marks@ =~= was.skip(i + 1) + had.push(m));
            }
        }
        i += 1;
    }
    proof {
        assert(was.take(n as int) =~= was);
        assert(marks@ =~= marks_of_other_slots(was, q as int));
    }
}

} // verus!
