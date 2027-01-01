//! **The pages of one holder, as a list** (`holds_pages`): what a request reads and writes in one
//! store, first page first. The pool says who holds each page; this says that the list has exactly
//! the pages of the holder. A holder is a number that is given to a request once, not a request
//! slot: the next request in the same slot is another holder. So a request can write only its own
//! pages, and a holder that let go of its pages has none, whoever gets the slot next.
use crate::pool::PagePool;
#[cfg(verus_keep_ghost)]
use crate::pass_positions::{run_not_shrunk, none_noted};
#[cfg(verus_keep_ghost)]
use crate::pool::{cache_holder, PageOwner};
use vstd::prelude::*;

verus! {

/// Page `p` is in the list.
#[verifier::opaque]
pub open spec fn names(list: Seq<u32>, p: int) -> bool {
    exists|i: int| 0 <= i < list.len() && #[trigger] list[i] == p
}

/// **`list` are the pages that `holder` holds, each once, and those from place `open` on are its
/// own to write.** The ones before may lie in the prefix cache too.
#[verifier::opaque]
pub open spec fn holds_pages(pool: PagePool, holder: int, list: Seq<u32>, open: int) -> bool {
    &&& list.no_duplicates()
    &&& forall|i: int|
        0 <= i < list.len() ==> (#[trigger] list[i]) < pool.pages() && pool.owner(
            list[i] as int,
        ).holders().contains(holder)
    &&& forall|i: int|
        0 <= i < list.len() && open <= i ==> pool.owner(#[trigger] list[i] as int) == (
        PageOwner::SoleWriter { holder })
    &&& forall|p: int|
        0 <= p < pool.pages() && #[trigger] pool.owner(p).holders().contains(holder) ==> names(
            list,
            p,
        )
}

/// No page's last use or last writer is an earlier record than before, and the store has as many
/// pages, with as many reserved ones. **A page that is one holder's own now was that holder's own
/// before, or its last record is over**: a holder gets its own pages only from the free ones.
#[verifier::opaque]
pub open spec fn moves_on(a: PagePool, b: PagePool) -> bool {
    &&& b.pages() == a.pages() && b.reserved_pages() == a.reserved_pages()
    &&& forall|p: int| 0 <= p < a.pages() ==> a.used(p) <= #[trigger] b.used(p)
    &&& forall|p: int| 0 <= p < a.pages() ==> a.last_write_of(p) <= #[trigger] b.last_write_of(p)
    &&& a.last_finished_invocation() <= b.last_finished_invocation()
    &&& forall|p: int|
        0 <= p < a.pages() && #[trigger] b.owner(p) is SoleWriter ==> a.owner(p) == b.owner(p)
            || a.used(p) <= b.last_finished_invocation()
}

/// **No position of a pass counts that did not count before**: what is known of a page's positions
/// stays, or the page was given out or came back and nothing is known of it.
#[verifier::opaque]
pub open spec fn pass_positions_stay(a: PagePool, b: PagePool) -> bool {
    forall|p: int|
        0 <= p < a.pages() ==> (#[trigger] b.positions_of(p) == a.positions_of(p) || b.positions_of(
            p,
        ) == none_noted(b.positions_of(p).since))
}

/// `moves_on` and `pass_positions_stay` together: what every move of a pool does, except that of a
/// pass (`PagePool::note_pass`).
// verus-lint: allow(no-new-open-spec): the two opaque halves
pub open spec fn rises(a: PagePool, b: PagePool) -> bool {
    moves_on(a, b) && pass_positions_stay(a, b)
}

/// Where page `p` stands in the list.
pub(crate) proof fn lemma_place(list: Seq<u32>, p: int) -> (i: int)
    requires
        names(list, p),
    ensures
        0 <= i < list.len() && list[i] == p,
{
    reveal(names);
    choose|i: int| 0 <= i < list.len() && #[trigger] list[i] == p
}

/// Nothing changed that concerns `holder`: it holds the same pages, those that were its own still
/// are, and each position of a pass that counted there still counts.
#[verifier::opaque]
pub open spec fn holder_unaffected(a: PagePool, b: PagePool, holder: int) -> bool {
    &&& a.pages() == b.pages()
    &&& forall|p: int|
        0 <= p < a.pages() ==> #[trigger] b.owner(p).holders().contains(holder) == a.owner(
            p,
        ).holders().contains(holder)
    &&& forall|p: int|
        0 <= p < a.pages() && a.owner(p) == (PageOwner::SoleWriter { holder })
            ==> #[trigger] b.owner(p) == (PageOwner::SoleWriter {
            holder,
        })
        // The prefix cache does not read the positions of passes.
    &&& forall|p: int|
        0 <= p < a.pages() && holder >= 0 && a.owner(p).holders().contains(holder)
            ==> run_not_shrunk(a.positions_of(p), #[trigger] b.positions_of(p))
}

/// **What the others do leaves a holder's list right.**
pub proof fn lemma_others(a: PagePool, b: PagePool, holder: int, list: Seq<u32>, open: int)
    requires
        holds_pages(a, holder, list, open),
        holder_unaffected(a, b, holder),
    ensures
        holds_pages(b, holder, list, open),
{
    reveal(holds_no_pages);
    reveal(names);
    reveal(holder_unaffected);
    reveal(holds_pages);
    assert forall|i: int| 0 <= i < list.len() implies (#[trigger] list[i]) < b.pages() && b.owner(
        list[i] as int,
    ).holders().contains(holder) by {
        assert(a.owner(list[i] as int).holders().contains(holder));
    }
    assert forall|i: int| 0 <= i < list.len() && open <= i implies b.owner(
        #[trigger] list[i] as int,
    ) == (PageOwner::SoleWriter { holder }) by {
        assert(list[i] < a.pages());
        assert(a.owner(list[i] as int) == (PageOwner::SoleWriter { holder }));
    }
    assert forall|p: int|
        0 <= p < b.pages() && #[trigger] b.owner(p).holders().contains(holder) implies names(
        list,
        p,
    ) by {
        assert(a.owner(p).holders().contains(holder));
    }
}

/// The request's cursor moved on, so fewer pages are open.
pub proof fn lemma_fewer_open(pool: PagePool, holder: int, list: Seq<u32>, open: int, now: int)
    requires
        holds_pages(pool, holder, list, open),
        open <= now,
    ensures
        holds_pages(pool, holder, list, now),
{
    reveal(names);
    reveal(holds_pages);
}

/// **A request writes only its own pages**: page `i` of the list, from the open one on.
pub proof fn lemma_own(pool: PagePool, holder: int, list: Seq<u32>, open: int, i: int)
    requires
        holds_pages(pool, holder, list, open),
        0 <= i < list.len() && open <= i,
    ensures
        list[i] < pool.pages() && pool.owner(list[i] as int) == (PageOwner::SoleWriter { holder }),
{
    reveal(names);
    reveal(holds_pages);
}

/// The holder holds every page of the list, so a record that names them names pages that somebody
/// holds.
pub proof fn lemma_holds(pool: PagePool, holder: int, list: Seq<u32>, open: int, i: int)
    requires
        holds_pages(pool, holder, list, open),
        0 <= i < list.len(),
    ensures
        list[i] < pool.pages() && pool.owner(list[i] as int).holders().contains(holder),
{
    reveal(names);
    reveal(holds_pages);
}

/// A holder that got no page yet, or that let go of all.
#[verifier::opaque]
pub open spec fn holds_no_pages(pool: PagePool, holder: int) -> bool {
    forall|p: int| 0 <= p < pool.pages() ==> !#[trigger] pool.owner(p).holders().contains(holder)
}

/// Such a holder begins with an empty list.
pub proof fn lemma_begins(pool: PagePool, holder: int, open: int)
    requires
        holds_no_pages(pool, holder),
    ensures
        holds_pages(pool, holder, Seq::empty(), open),
{
    reveal(holds_no_pages);
    reveal(names);
    reveal(holds_pages);
}

/// Adds one page for the holder after those that it has. `false`: none is free, and nothing
/// changed.
pub fn take_page_for(
    pool: &mut PagePool,
    list: &mut Vec<u32>,
    Ghost(holder): Ghost<int>,
    Ghost(open): Ghost<int>,
) -> (ok: bool)
    requires
        old(pool).inv(),
        holder >= 0,
        holds_pages(*old(pool), holder, old(list)@, open),
    ensures
        final(pool).inv(),
        ok <==> old(pool).free_page_count() > 0,
        final(pool).free_page_count() == old(pool).free_page_count() - if ok {
            1int
        } else {
            0
        },
        !ok ==> *final(pool) == *old(pool) && final(list)@ == old(list)@,
        ok ==> old(list)@.is_prefix_of(final(list)@) && final(list)@.len() == old(list)@.len() + 1,
        holds_pages(*final(pool), holder, final(list)@, open),
        forall|other: int|
            other != holder ==> #[trigger] holder_unaffected(*old(pool), *final(pool), other),
        forall|p: int|
            0 <= p < old(pool).pages() && !(old(pool).owner(p) is Free)
                ==> #[trigger] final(pool).owner(p) == old(pool).owner(p),
        forall|p: int|
            0 <= p < old(pool).pages() && !(old(pool).owner(p) is Free)
                ==> #[trigger] final(pool).positions_of(p) == old(pool).positions_of(p),
        rises(*old(pool), *final(pool)) && final(pool).last_launched_invocation() == old(
            pool,
        ).last_launched_invocation() && final(pool).last_finished_invocation() == old(
            pool,
        ).last_finished_invocation(),
{
    proof {
        reveal(PagePool::unchanged_except);
        reveal(holds_no_pages);
        reveal(names);
        reveal(moves_on);
        reveal(pass_positions_stay);
        reveal(holder_unaffected);
    }
    let ghost (was, had) = (*pool, list@);
    let Some(p) = pool.take(Ghost(holder)) else {
        return false;
    };
    list.push(p);
    proof {
        reveal(holds_pages);
        // The page was free, so it is none of the list's.
        assert(was.owner(p as int).holders() =~= Set::empty());
        assert forall|i: int| 0 <= i < had.len() implies had[i] != p by {
            assert(was.owner(had[i] as int).holders().contains(holder));
        }
        assert forall|i: int| 0 <= i < list@.len() implies (#[trigger] list@[i]) < pool.pages()
            && pool.owner(list@[i] as int).holders().contains(holder) by {
            if i < had.len() {
                assert(list@[i] == had[i]);
            }
        }
        assert forall|i: int| 0 <= i < list@.len() && open <= i implies pool.owner(
            #[trigger] list@[i] as int,
        ) == (PageOwner::SoleWriter { holder }) by {
            if i < had.len() {
                assert(list@[i] == had[i]);
            }
        }
        assert forall|q: int|
            0 <= q < pool.pages() && #[trigger] pool.owner(q).holders().contains(
                holder,
            ) implies names(list@, q) by {
            if q == p {
                assert(list@[had.len() as int] == p);
            } else {
                assert(was.owner(q).holders().contains(holder));
                assert(names(had, q));
                let i = lemma_place(had, q);
                assert(list@[i] == q);
            }
        }
        assert forall|other: int| other != holder implies #[trigger] holder_unaffected(
            was,
            *pool,
            other,
        ) by {}
    }
    true
}

/// **A full page goes to the prefix cache too**: page `k` of the list, after which the request's
/// cursor stands. From here on nobody writes it, and the holder still holds it. `false`, and
/// nothing changed: the cache no longer has the page before it, for example after a fault took that
/// page out, so this one is not offered either. `needs_cached_parent`: whether that page is
/// checked. It is not in a store whose pages leave a request, where the page before may have left
/// normally.
pub fn keep_one(
    pool: &mut PagePool,
    list: &[u32],
    k: usize,
    needs_cached_parent: bool,
    Ghost(holder): Ghost<int>,
    Ghost(open): Ghost<int>,
) -> (ok: bool)
    requires
        old(pool).inv(),
        holder >= 0,
        holds_pages(*old(pool), holder, list@, open),
        k < list@.len() && k < open,
        old(pool).owner(list@[k as int] as int).has_holder() && old(pool).owner(
            list@[k as int] as int,
        ).holders() == set![holder],
    ensures
        final(pool).inv(),
        ok <==> (needs_cached_parent && k > 0 ==> old(pool).owner(
            list@[k - 1] as int,
        ).holders().contains(cache_holder())),
        !ok ==> *final(pool) == *old(pool),
        ok ==> final(pool).owner(list@[k as int] as int).holders().contains(cache_holder())
            && final(pool).unchanged_except(*old(pool), list@[k as int] as int),
        holds_pages(*final(pool), holder, list@, open),
        forall|other: int|
            other != holder && other >= 0 ==> #[trigger] holder_unaffected(
                *old(pool),
                *final(pool),
                other,
            ),
        forall|p: int|
            0 <= p < old(pool).pages() && p != list@[k as int] ==> #[trigger] final(pool).owner(p)
                == old(pool).owner(p),
        forall|p: int|
            0 <= p < old(pool).pages() ==> #[trigger] final(pool).positions_of(p) == old(
                pool,
            ).positions_of(p),
        rises(*old(pool), *final(pool)) && final(pool).last_launched_invocation() == old(
            pool,
        ).last_launched_invocation() && final(pool).last_finished_invocation() == old(
            pool,
        ).last_finished_invocation(),
{
    proof {
        reveal(PagePool::unchanged_except);
        reveal(holds_no_pages);
        reveal(names);
        reveal(moves_on);
        reveal(pass_positions_stay);
        reveal(holder_unaffected);
    }
    let ghost was = *pool;
    let p = list[k];
    proof {
        lemma_holds(*pool, holder, list@, open, k as int);
        if k > 0 {
            lemma_holds(*pool, holder, list@, open, k - 1);
        }
    }
    let before = if needs_cached_parent && k > 0 {
        Some(list[k - 1])
    } else {
        None
    };
    if !pool.keep(p, before, Ghost(holder)) {
        return false;
    }
    proof {
        assert(set![holder, cache_holder()].contains(holder)
            && set![holder, cache_holder()].contains(cache_holder()));
        assert forall|other: int|
            other != holder && other >= 0 implies #[trigger] holder_unaffected(
            was,
            *pool,
            other,
        ) by {}
        assert(holds_pages(*pool, holder, list@, open)) by {
            reveal(holds_pages);
            assert forall|i: int| 0 <= i < list@.len() && open <= i implies pool.owner(
                #[trigger] list@[i] as int,
            ) == (PageOwner::SoleWriter { holder }) by {
                assert(list@[i] != list@[k as int]);
            }
            assert forall|q: int|
                0 <= q < pool.pages() && #[trigger] pool.owner(q).holders().contains(
                    holder,
                ) implies names(list@, q) by {
                assert(was.owner(q).holders().contains(holder));
            }
        }
    }
    true
}

/// **A request begins after pages of the prefix cache**: adds one more of them, which others may
/// read too. The holder has no page of its own yet. `false`: too many hold the page.
pub fn share_cached_page(
    pool: &mut PagePool,
    list: &mut Vec<u32>,
    p: u32,
    Ghost(holder): Ghost<int>,
) -> (ok: bool)
    requires
        old(pool).inv(),
        holder >= 0,
        holds_pages(*old(pool), holder, old(list)@, old(list)@.len() as int),
        p < old(pool).pages(),
        old(pool).owner(p as int) is SharedPage && old(pool).owner(p as int).holders().contains(
            cache_holder(),
        ),
        !old(pool).owner(p as int).holders().contains(holder),
    ensures
        final(pool).inv(),
        ok == (old(pool).owner(p as int).holders().len() < u32::MAX),
        !ok ==> *final(pool) == *old(pool) && final(list)@ == old(list)@,
        ok ==> final(list)@ == old(list)@.push(p) && final(pool).owner(p as int).holders().contains(
            cache_holder(),
        ),
        holds_pages(*final(pool), holder, final(list)@, final(list)@.len() as int),
        forall|other: int|
            other != holder && other >= 0 ==> #[trigger] holder_unaffected(
                *old(pool),
                *final(pool),
                other,
            ),
        forall|x: int|
            0 <= x < old(pool).pages() && x != p ==> #[trigger] final(pool).owner(x) == old(
                pool,
            ).owner(x),
        forall|x: int|
            0 <= x < old(pool).pages() ==> #[trigger] final(pool).positions_of(x) == old(
                pool,
            ).positions_of(x),
        rises(*old(pool), *final(pool)) && final(pool).last_launched_invocation() == old(
            pool,
        ).last_launched_invocation() && final(pool).last_finished_invocation() == old(
            pool,
        ).last_finished_invocation(),
{
    proof {
        reveal(PagePool::unchanged_except);
        reveal(holds_no_pages);
        reveal(names);
        reveal(moves_on);
        reveal(pass_positions_stay);
        reveal(holder_unaffected);
    }
    let ghost (was, had) = (*pool, list@);
    if !pool.join(p, Ghost(holder)) {
        return false;
    }
    list.push(p);
    proof {
        assert forall|other: int|
            other != holder && other >= 0 implies #[trigger] holder_unaffected(
            was,
            *pool,
            other,
        ) by {}
        assert(holds_pages(*pool, holder, list@, list@.len() as int)) by {
            reveal(holds_pages);
            assert forall|i: int| 0 <= i < had.len() implies had[i] != p by {
                assert(was.owner(had[i] as int).holders().contains(holder));
            }
            assert forall|i: int| 0 <= i < list@.len() implies (#[trigger] list@[i]) < pool.pages()
                && pool.owner(list@[i] as int).holders().contains(holder) by {
                if i < had.len() {
                    assert(list@[i] == had[i]);
                }
            }
            assert forall|q: int|
                0 <= q < pool.pages() && #[trigger] pool.owner(q).holders().contains(
                    holder,
                ) implies names(list@, q) by {
                if q == p {
                    assert(list@[had.len() as int] == p);
                } else {
                    assert(was.owner(q).holders().contains(holder));
                    assert(names(had, q));
                    let i = lemma_place(had, q);
                    assert(list@[i] == q);
                }
            }
        }
    }
    true
}

/// The holder lets go of all its pages: it holds none, and its list is empty. The next request in
/// its slot begins without any of them.
pub fn release_all_pages(
    pool: &mut PagePool,
    list: &mut Vec<u32>,
    Ghost(holder): Ghost<int>,
    Ghost(open): Ghost<int>,
)
    requires
        old(pool).inv(),
        holder >= 0,
        holds_pages(*old(pool), holder, old(list)@, open),
    ensures
        final(pool).inv(),
        final(list)@.len() == 0,
        holds_no_pages(*final(pool), holder),
        rises(*old(pool), *final(pool)) && final(pool).last_launched_invocation() == old(
            pool,
        ).last_launched_invocation() && final(pool).last_finished_invocation() == old(
            pool,
        ).last_finished_invocation(),
        forall|other: int|
            other != holder ==> #[trigger] holder_unaffected(*old(pool), *final(pool), other),
{
    proof {
        reveal(PagePool::unchanged_except);
        reveal(holds_no_pages);
        reveal(names);
        reveal(moves_on);
        reveal(pass_positions_stay);
        reveal(holder_unaffected);
    }
    let ghost was = *pool;
    while !list.is_empty()
        invariant
            pool.inv(),
            holder >= 0,
            holds_pages(*pool, holder, list@, open),
            rises(was, *pool) && pool.last_launched_invocation() == was.last_launched_invocation()
                && pool.last_finished_invocation() == was.last_finished_invocation(),
            forall|other: int| other != holder ==> #[trigger] holder_unaffected(was, *pool, other),
        decreases list@.len(),
    {
        proof {
            reveal(PagePool::unchanged_except);
            reveal(holds_no_pages);
            reveal(names);
            reveal(moves_on);
            reveal(pass_positions_stay);
            reveal(holder_unaffected);
        }
        let ghost (now, had) = (*pool, list@);
        if let Some(p) = list.pop() {
            proof {
                lemma_holds(now, holder, had, open, had.len() - 1);
            }
            pool.let_go(p, Ghost(holder));
            proof {
                lemma_let_go(now, *pool, p as int, holder);
                lemma_one_left(now, *pool, holder, had, open);
                assert forall|other: int| other != holder implies #[trigger] holder_unaffected(
                    was,
                    *pool,
                    other,
                ) by {
                    assert(holder_unaffected(was, now, other) && holder_unaffected(
                        now,
                        *pool,
                        other,
                    ));
                }
            }
        }
    }
    proof {
        reveal(holds_pages);
    }
}

/// What it means for all others when a holder or the prefix cache lets a page go.
pub(crate) proof fn lemma_let_go(a: PagePool, b: PagePool, p: int, holder: int)
    requires
        0 <= p < a.pages(),
        a.owner(p).holders().contains(holder),
        b.holder_released_page(a, p, holder),
    ensures
        b.unchanged_except(a, p) && !b.owner(p).holders().contains(holder),
        forall|other: int| other != holder ==> #[trigger] holder_unaffected(a, b, other),
{
    reveal(PagePool::unchanged_except);
    reveal(moves_on);
    reveal(pass_positions_stay);
    reveal(holder_unaffected);
    let by = a.owner(p).holders().remove(holder);
    if by.len() == 0 {
        by.lemma_len0_is_empty();
    }
    assert forall|other: int| other != holder implies #[trigger] holder_unaffected(a, b, other) by {
        assert(by.contains(other) == a.owner(p).holders().contains(other));
    }
}

/// The last page of the list was let go, and otherwise the pool is as it was.
proof fn lemma_one_left(a: PagePool, b: PagePool, holder: int, had: Seq<u32>, open: int)
    requires
        had.len() > 0,
        holds_pages(a, holder, had, open),
        b.unchanged_except(a, had.last() as int),
        !b.owner(had.last() as int).holders().contains(holder),
    ensures
        holds_pages(b, holder, had.drop_last(), open),
{
    reveal(PagePool::unchanged_except);
    reveal(holds_no_pages);
    reveal(names);
    reveal(moves_on);
    reveal(pass_positions_stay);
    reveal(holds_pages);
    let list = had.drop_last();
    let p = had.last();
    assert forall|i: int| 0 <= i < list.len() implies list[i] == had[i] && list[i] != p by {
        assert(had[i] != had[had.len() - 1]);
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
        assert(i != had.len() - 1);
        assert(list[i] == q);
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{release_all_pages, take_page_for};
    use crate::pool::PagePool;
    use vstd::prelude::*;

    /// Two holders take pages in turn from a pool of eight: none is given twice, and a holder that
    /// let go has none.
    #[test]
    fn a_holder_that_let_go_has_no_page() {
        let mut pool = PagePool::new(8);
        let (mut a, mut b) = (vec![], vec![]);
        for _ in 0..4 {
            assert!(take_page_for(
                &mut pool,
                &mut a,
                Ghost::assume_new(),
                Ghost::assume_new()
            ));
            assert!(take_page_for(
                &mut pool,
                &mut b,
                Ghost::assume_new(),
                Ghost::assume_new()
            ));
        }
        assert!(!take_page_for(
            &mut pool,
            &mut a,
            Ghost::assume_new(),
            Ghost::assume_new()
        ));
        assert!(a.iter().all(|p| !b.contains(p)) && a.len() == 4 && b.len() == 4);
        release_all_pages(&mut pool, &mut a, Ghost::assume_new(), Ghost::assume_new());
        assert!(a.is_empty() && b.len() == 4);
    }

    /// A pool of four pages that reserves the first gives three, and never page 0, neither at first
    /// nor after the others came back.
    #[test]
    fn a_page_that_is_set_aside_is_never_given() {
        let mut pool = PagePool::with_reserved_pages(4, 1, 1);
        assert_eq!((pool.size(), pool.count_free_pages()), (4, 3));
        for _ in 0..2 {
            let mut a = vec![];
            while take_page_for(&mut pool, &mut a, Ghost::assume_new(), Ghost::assume_new()) {}
            a.sort_unstable();
            assert_eq!(a, [1, 2, 3]);
            release_all_pages(&mut pool, &mut a, Ghost::assume_new(), Ghost::assume_new());
        }
        assert_eq!(pool.count_free_pages(), 3);
    }

    /// The pages that a pool of `pages` gives until it has none, in their order.
    fn given(pages: u32, reserved_pages: u32, parts: u32) -> Vec<u32> {
        let mut pool = PagePool::with_reserved_pages(pages, reserved_pages, parts);
        let mut a = vec![];
        while take_page_for(&mut pool, &mut a, Ghost::assume_new(), Ghost::assume_new()) {}
        a
    }

    /// A pool in eight parts gives a page of each part, then the next of each. One part gives the
    /// order that a pool without parts has, and so does a number that does not divide the pages.
    #[test]
    fn pages_are_dealt_from_each_part_in_turn() {
        let dealt = given(24, 0, 8);
        let parts: Vec<Vec<u32>> = dealt
            .chunks(8)
            .map(|round| round.iter().map(|p| p / 3).collect())
            .collect();
        assert_eq!(parts, vec![(0..8).rev().collect::<Vec<u32>>(); 3]);
        assert_eq!(dealt[..8], [23, 20, 17, 14, 11, 8, 5, 2]);
        let plain: Vec<u32> = (0..24).rev().collect();
        for parts in [0, 1, 5, 7, 25] {
            assert_eq!(given(24, 0, parts), plain, "{parts} parts");
        }
    }

    /// In any number of parts each page is given once, and one that is set aside is not.
    #[test]
    fn each_page_is_given_once_in_any_number_of_parts() {
        for (reserved_pages, parts) in [(0, 2), (0, 8), (0, 64), (1, 8), (1, 1), (9, 8), (64, 8)] {
            let mut a = given(64, reserved_pages, parts);
            a.sort_unstable();
            assert_eq!(a, (reserved_pages..64).collect::<Vec<u32>>());
        }
    }
}
