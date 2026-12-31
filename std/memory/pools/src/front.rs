//! **The first pages of a list leave** ([`leave_front`]). In a store of which steps read only the
//! last positions, a request lets go of the pages that none of its later steps reads, the oldest
//! first. A page that the prefix cache or another request holds too stays theirs. One that a record
//! in flight still reads waits for that record, like every page that is let go.
#[cfg(verus_keep_ghost)]
use crate::held::{
    lemma_holds, lemma_let_go, names, moves_on, rises, pass_positions_stay, holder_unaffected,
    holds_pages,
};
use crate::pool::PagePool;
use vstd::prelude::*;

verus! {

/// **The holder lets go of the first `k` pages of its list**, none of which is open. The others are
/// its list now, in the same order.
pub fn leave_front(
    pool: &mut PagePool,
    list: &mut Vec<u32>,
    k: usize,
    Ghost(holder): Ghost<int>,
    Ghost(open): Ghost<int>,
)
    requires
        old(pool).inv(),
        holder >= 0,
        holds_pages(*old(pool), holder, old(list)@, open),
        k <= old(list)@.len() && k <= open,
    ensures
        final(pool).inv(),
        final(list)@ == old(list)@.skip(k as int),
        holds_pages(*final(pool), holder, final(list)@, open - k),
        rises(*old(pool), *final(pool)) && final(pool).last_launched_invocation() == old(
            pool,
        ).last_launched_invocation() && final(pool).last_finished_invocation() == old(
            pool,
        ).last_finished_invocation(),
        forall|other: int|
            other != holder ==> #[trigger] holder_unaffected(*old(pool), *final(pool), other),
        forall|j: int|
            k <= j < old(list)@.len() ==> final(pool).owner(#[trigger] old(list)@[j] as int) == old(
                pool,
            ).owner(old(list)@[j] as int),
{
    proof {
        reveal(PagePool::unchanged_except);
        reveal(names);
        reveal(moves_on);
        reveal(pass_positions_stay);
        reveal(holder_unaffected);
    }
    let ghost (was, had) = (*pool, list@);
    let mut i: usize = 0;
    assert(had.skip(0) =~= had);
    while i < k
        invariant
            i <= k <= had.len() && k <= open,
            list@ == had,
            pool.inv(),
            holder >= 0,
            holds_pages(*pool, holder, had.skip(i as int), open - i),
            rises(was, *pool) && pool.last_launched_invocation() == was.last_launched_invocation()
                && pool.last_finished_invocation() == was.last_finished_invocation(),
            forall|other: int| other != holder ==> #[trigger] holder_unaffected(was, *pool, other),
            forall|j: int|
                i <= j < had.len() ==> pool.owner(#[trigger] had[j] as int) == was.owner(
                    had[j] as int,
                ),
        decreases k - i,
    {
        proof {
            reveal(PagePool::unchanged_except);
            reveal(names);
            reveal(moves_on);
            reveal(pass_positions_stay);
            reveal(holder_unaffected);
        }
        let ghost now = *pool;
        let p = list[i];
        proof {
            assert(had.skip(i as int)[0] == p);
            lemma_holds(now, holder, had.skip(i as int), open - i, 0);
        }
        pool.let_go(p, Ghost(holder));
        proof {
            lemma_let_go(now, *pool, p as int, holder);
            lemma_first_left(now, *pool, holder, had.skip(i as int), open - i);
            assert(had.skip(i as int).skip(1) =~= had.skip(i + 1));
            assert forall|j: int| i < j < had.len() implies pool.owner(#[trigger] had[j] as int)
                == was.owner(had[j] as int) by {
                assert(had.skip(i as int)[j - i] == had[j]);
                assert(now.owner(had[j] as int) == was.owner(had[j] as int));
                lemma_holds(now, holder, had.skip(i as int), open - i, j - i);
                assert(had[j] != p) by {
                    reveal(holds_pages);
                }
            }
            assert forall|other: int| other != holder implies #[trigger] holder_unaffected(
                was,
                *pool,
                other,
            ) by {
                assert(holder_unaffected(was, now, other) && holder_unaffected(now, *pool, other));
            }
        }
        i += 1;
    }
    drop_front(list, k);
}

/// Drops the first `k` words of the list. Its memory stays, so nothing is allocated.
fn drop_front(list: &mut Vec<u32>, k: usize)
    requires
        k <= old(list)@.len(),
    ensures
        final(list)@ == old(list)@.skip(k as int),
{
    proof {
        reveal(PagePool::unchanged_except);
        reveal(names);
        reveal(moves_on);
        reveal(pass_positions_stay);
    }
    let ghost had = list@;
    let all = list.len();
    let n = all - k;
    let mut j: usize = 0;
    while j < n
        invariant
            j <= n && n + k == all && all == had.len() && list@.len() == all,
            forall|x: int| 0 <= x < j ==> #[trigger] list@[x] == had[x + k],
            forall|x: int| j <= x < had.len() ==> #[trigger] list@[x] == had[x],
        decreases n - j,
    {
        proof {
            reveal(PagePool::unchanged_except);
            reveal(names);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let page = list[j + k];
        list.set(j, page);
        j += 1;
    }
    list.truncate(n);
    assert(list@ =~= had.skip(k as int));
}

/// The first page of the list was let go, and otherwise the pool is as it was.
proof fn lemma_first_left(a: PagePool, b: PagePool, holder: int, had: Seq<u32>, open: int)
    requires
        had.len() > 0 && open >= 1,
        holds_pages(a, holder, had, open),
        b.unchanged_except(a, had[0] as int),
        !b.owner(had[0] as int).holders().contains(holder),
    ensures
        holds_pages(b, holder, had.skip(1), open - 1),
{
    reveal(PagePool::unchanged_except);
    reveal(names);
    reveal(moves_on);
    reveal(pass_positions_stay);
    reveal(holds_pages);
    let list = had.skip(1);
    let p = had[0];
    assert forall|i: int| 0 <= i < list.len() implies list[i] == had[i + 1] && list[i] != p by {
        assert(had[i + 1] != had[0]);
    }
    assert forall|q: int|
        0 <= q < b.pages() && #[trigger] b.owner(q).holders().contains(holder) implies names(
        list,
        q,
    ) by {
        assert(q != p);
        assert(a.owner(q).holders().contains(holder));
        assert(names(had, q));
        let i = choose|i: int| 0 <= i < had.len() && #[trigger] had[i] == q;
        assert(list[i - 1] == q);
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::leave_front;
    use crate::held::take_page_for;
    use crate::pool::PagePool;
    use vstd::prelude::*;

    /// **A request of 4,000 pages holds at most five**: it takes one, and lets go of the one that
    /// its steps no longer read. A page that a record in flight may read is not free before that
    /// record is over.
    #[test]
    fn a_long_request_holds_a_window_of_pages() {
        let (mut pool, mut list) = (PagePool::new(8), Vec::new());
        let mut plain: Vec<u32> = Vec::new();
        for step in 1..=4_000u64 {
            assert!(
                take_page_for(
                    &mut pool,
                    &mut list,
                    Ghost::assume_new(),
                    Ghost::assume_new()
                ),
                "a page is free at step {step}"
            );
            plain.push(list[list.len() - 1]);
            pool.launch(step, Ghost::assume_new());
            if list.len() > 4 {
                leave_front(
                    &mut pool,
                    &mut list,
                    1,
                    Ghost::assume_new(),
                    Ghost::assume_new(),
                );
            }
            assert_eq!(
                list,
                plain[plain.len() - list.len()..],
                "the last pages, in their order"
            );
            assert!(list.len() <= 4);
            if step > 1 {
                pool.done_with(step - 1);
            }
        }
    }

    #[test]
    fn a_list_without_its_front_has_the_rest_in_order() {
        for (n, k) in [(0, 0), (1, 0), (1, 1), (7, 3), (7, 7), (64, 1)] {
            let mut list: Vec<u32> = (0..n).collect();
            super::drop_front(&mut list, k);
            assert_eq!(list, (k as u32..n).collect::<Vec<_>>());
        }
    }
}
