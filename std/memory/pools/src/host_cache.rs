//! **Who holds each place in the host's memory** ([`HostCachePools`]): one [`PagePool`] for each
//! kind of value, that is one for the pages of each store and one for the states, whose places hold
//! one state each. No place is overwritten: a value comes into a free one, and stays as long as the
//! prefix cache wants it.
//!
//! No step reads or writes here, only copies out and back, which have numbers of their own. So a
//! place that is let go waits for the last of those copies and for nothing else.
#[cfg(verus_keep_ghost)]
use crate::pool::{cache_holder, PageOwner};
use crate::pool::PagePool;
use vstd::prelude::*;

verus! {

/// Who holds a place while a copy fills it.
// verus-lint: allow(no-new-open-spec): a number
pub open spec fn mover() -> int {
    0
}

/// The places in the host cache of a card, kind by kind.
pub struct HostCachePools {
    kinds: Vec<PagePool>,
}

impl HostCachePools {
    /// The places of each kind.
    pub closed spec fn kinds(self) -> Seq<PagePool> {
        self.kinds@
    }

    /// Each place is where its pool says.
    pub closed spec fn inv(self) -> bool {
        forall|k: int| 0 <= k < self.kinds().len() ==> (#[trigger] self.kinds()[k]).inv()
    }

    /// Place `p` of kind `k` is there.
    // verus-lint: allow(no-new-open-spec): two bounds
    pub open spec fn has(self, k: int, p: int) -> bool {
        0 <= k < self.kinds().len() && 0 <= p < self.kinds()[k].pages()
    }

    /// Kind `k` alone moved, and there place `p` alone.
    pub closed spec fn unchanged_except(self, was: HostCachePools, k: int, p: int) -> bool {
        &&& self.kinds().len() == was.kinds().len() && self.kinds()[k].unchanged_except(
            was.kinds()[k],
            p,
        )
        &&& forall|j: int|
            0 <= j < was.kinds().len() && j != k ==> #[trigger] self.kinds()[j] == was.kinds()[j]
    }

    /// What `unchanged_except` leaves alone: every other place has the holder it had, and no pool
    /// has other places or heard of another copy.
    pub proof fn lemma_but(self, was: HostCachePools, k: int, p: int)
        requires
            self.unchanged_except(was, k, p) && 0 <= k < was.kinds().len(),
        ensures
            self.kinds().len() == was.kinds().len(),
            forall|j: int|
                0 <= j < was.kinds().len() ==> (
                #[trigger] self.kinds()[j]).last_launched_invocation()
                    == was.kinds()[j].last_launched_invocation() && self.kinds()[j].pages()
                    == was.kinds()[j].pages(),
            forall|j: int, x: int|
                was.has(j, x) && !(j == k && x == p) ==> #[trigger] self.kinds()[j].owner(x)
                    == was.kinds()[j].owner(x),
    {
        reveal(PagePool::unchanged_except);
        assert forall|j: int| 0 <= j < was.kinds().len() implies (
        #[trigger] self.kinds()[j]).last_launched_invocation()
            == was.kinds()[j].last_launched_invocation() && self.kinds()[j].pages()
            == was.kinds()[j].pages() by {
            if j != k {
                assert(self.kinds()[j] == was.kinds()[j]);
            }
        }
        assert forall|j: int, x: int|
            was.has(j, x) && !(j == k && x == p) implies #[trigger] self.kinds()[j].owner(x)
            == was.kinds()[j].owner(x) by {
            if j != k {
                assert(self.kinds()[j] == was.kinds()[j]);
            }
        }
    }

    /// `places[k]` places of kind `k`, all free.
    pub fn new(places: &[u32]) -> (s: HostCachePools)
        ensures
            s.inv() && s.kinds().len() == places@.len(),
            forall|k: int|
                0 <= k < places@.len() ==> (#[trigger] s.kinds()[k]).pages() == places@[k]
                    && s.kinds()[k].free_page_count() == places@[k]
                    && s.kinds()[k].last_launched_invocation() == 0,
    {
        let mut kinds: Vec<PagePool> = Vec::with_capacity(places.len());
        while kinds.len() < places.len()
            invariant
                kinds@.len() <= places@.len(),
                forall|k: int|
                    0 <= k < kinds@.len() ==> (#[trigger] kinds@[k]).inv() && kinds@[k].pages()
                        == places@[k] && kinds@[k].free_page_count() == places@[k]
                        && kinds@[k].last_launched_invocation() == 0,
            decreases places@.len() - kinds@.len(),
        {
            kinds.push(PagePool::new(places[kinds.len()]));
        }
        HostCachePools { kinds }
    }

    /// How many kinds there are.
    pub fn count(&self) -> (n: usize)
        ensures
            n == self.kinds().len(),
    {
        self.kinds.len()
    }

    /// How many places of kind `k` are free now. 0: there is no such kind.
    pub fn free_count(&self, k: usize) -> (n: usize)
        ensures
            n == if k < self.kinds().len() {
                self.kinds()[k as int].free_page_count()
            } else {
                0
            },
    {
        if k < self.kinds.len() {
            self.kinds[k].count_free_pages()
        } else {
            0
        }
    }

    /// The kind of the states, for a model that keeps some: the last one, behind that of each store
    /// of pages.
    pub fn states(&self) -> (k: usize)
        ensures
            self.kinds().len() > 0 ==> k == self.kinds().len() - 1,
    {
        self.kinds.len().saturating_sub(1)
    }

    /// How many places kind `k` has. 0: there is no such kind.
    pub fn size(&self, k: usize) -> (n: usize) {
        if k < self.kinds.len() {
            self.kinds[k].size()
        } else {
            0
        }
    }

    /// How many more places of kind `k` have to be let go so that `want` are free once the copies
    /// on their way are over.
    pub fn lacks(&self, k: usize, want: usize) -> (n: usize)
        requires
            self.inv(),
    {
        if k < self.kinds.len() {
            assert(self.kinds()[k as int].inv());
            self.kinds[k].lacks(want)
        } else {
            want
        }
    }

    /// Whether a copy is on its way: a place that is let go now is not free at once.
    pub fn has_open_copy(&self) -> (b: bool) {
        !self.kinds.is_empty() && self.kinds[0].has_open_invocation()
    }

    /// Whether the prefix cache holds place `p` of kind `k`: a value lies there, and may be copied
    /// back.
    pub fn cache_holds(&self, k: usize, p: u32) -> (b: bool)
        requires
            self.inv(),
        ensures
            b == (self.has(k as int, p as int) && self.kinds()[k as int].owner(
                p as int,
            ).holders().contains(cache_holder())),
    {
        k < self.kinds.len() && (p as usize) < self.kinds[k].size() && self.kinds[k].in_cache(p)
    }

    /// A free place of kind `k`, for a copy out to fill. `None`: none is free, and nothing changed.
    pub fn take(&mut self, k: usize) -> (o: Option<u32>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            o is None ==> *final(self) == *old(self) && (k < old(self).kinds().len() ==> old(
                self,
            ).kinds()[k as int].free_page_count() == 0),
            o is Some ==> final(self).kinds()[k as int].free_page_count() == old(
                self,
            ).kinds()[k as int].free_page_count() - 1,
            final(self).kinds().len() == old(self).kinds().len() && forall|j: int|
                0 <= j < old(self).kinds().len() && j != k ==> #[trigger] final(self).kinds()[j]
                    == old(self).kinds()[j],
            o matches Some(p) ==> forall|j: int, x: int|
                old(self).has(j, x) && !(j == k && x == p)
                    ==> #[trigger] final(self).kinds()[j].owner(x) == old(self).kinds()[j].owner(x),
            forall|j: int|
                0 <= j < old(self).kinds().len() ==> (
                #[trigger] final(self).kinds()[j]).last_launched_invocation() == old(
                    self,
                ).kinds()[j].last_launched_invocation() && final(self).kinds()[j].pages() == old(
                    self,
                ).kinds()[j].pages(),
            o matches Some(p) ==> old(self).has(k as int, p as int) && final(self).unchanged_except(
                *old(self),
                k as int,
                p as int,
            ) && old(self).kinds()[k as int].owner(p as int) is Free
                && final(self).kinds()[k as int].owner(p as int) == (PageOwner::SoleWriter {
                holder: mover(),
            }) && old(self).kinds()[k as int].used(p as int) <= old(
                self,
            ).kinds()[k as int].last_finished_invocation(),
    {
        if k >= self.kinds.len() {
            return None;
        }
        if self.kinds[k].count_free_pages() == 0 {
            return None;
        }
        proof {
            reveal(PagePool::unchanged_except);
        }
        self.kinds[k].take(Ghost(mover()))
    }

    /// **The copy out that filled place `p` has ended well**: from now on the prefix cache alone
    /// holds the place. The answer is always yes, since the caller states that a copy out has this
    /// place.
    pub fn keep_filled_place(&mut self, k: usize, p: u32) -> (ok: bool)
        requires
            old(self).inv() && old(self).has(k as int, p as int) && old(
                self,
            ).kinds()[k as int].owner(p as int) == (PageOwner::SoleWriter { holder: mover() }),
        ensures
            final(self).inv() && ok && final(self).unchanged_except(*old(self), k as int, p as int)
                && final(self).kinds()[k as int].owner(p as int) == (PageOwner::SharedPage {
                holders: set![cache_holder()],
            }),
    {
        proof {
            reveal(PagePool::unchanged_except);
        }
        let ok = self.kinds[k].keep(p, None, Ghost(mover()));
        assert(set![mover(), cache_holder()].contains(mover()));
        self.kinds[k].let_go(p, Ghost(mover()));
        proof {
            assert(set![mover(), cache_holder()].remove(mover()) =~= set![cache_holder()]);
            assert(set![cache_holder()].len() == 1);
        }
        ok
    }

    /// The copy out that was to fill place `p` was called off or failed: nobody holds the place,
    /// and it is free once that copy is over.
    pub fn cancel_fill(&mut self, k: usize, p: u32)
        requires
            old(self).inv() && old(self).has(k as int, p as int) && old(
                self,
            ).kinds()[k as int].owner(p as int) == (PageOwner::SoleWriter { holder: mover() }),
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), k as int, p as int)
                && !final(self).kinds()[k as int].owner(p as int).has_holder(),
    {
        self.kinds[k].let_go(p, Ghost(mover()));
        proof {
            assert(set![mover()].remove(mover()) =~= Set::empty());
        }
    }

    /// **The prefix cache lets place `p` go.** It is free once no copy back reads it. `false`: the
    /// cache does not hold it, and nothing changed.
    pub fn release_place(&mut self, k: usize, p: u32) -> (there: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            there == (old(self).has(k as int, p as int) && old(self).kinds()[k as int].owner(
                p as int,
            ).holders().contains(cache_holder())),
            there ==> final(self).unchanged_except(*old(self), k as int, p as int)
                && final(self).kinds()[k as int].holder_released_page(
                old(self).kinds()[k as int],
                p as int,
                cache_holder(),
            ),
            !there ==> *final(self) == *old(self),
    {
        if !self.cache_holds(k, p) {
            return false;
        }
        self.kinds[k].uncache(p)
    }

    /// Pool `k` was told of copy `copy`, and nothing of it moved.
    spec fn launched_copy(self, was: HostCachePools, k: int, copy: u64) -> bool {
        let (a, b) = (was.kinds@[k], self.kinds@[k]);
        &&& b.inv() && b.last_launched_invocation() == copy && b.last_finished_invocation()
            == a.last_finished_invocation() && b.free_page_count() == a.free_page_count()
            && b.pages() == a.pages()
        &&& forall|p: int| 0 <= p < a.pages() ==> #[trigger] b.owner(p) == a.owner(p)
    }

    /// **Copy `copy` goes**, out or back. What is let go from now on waits for its end. The number
    /// belongs to the copies alone, each higher than the one before it. It is never a record's
    /// number: the ends of records say nothing of copies.
    pub fn launch_copy(&mut self, copy: u64)
        requires
            old(self).inv() && forall|k: int|
                0 <= k < old(self).kinds().len() ==> copy > (#[trigger] old(
                    self,
                ).kinds()[k]).last_launched_invocation(),
        ensures
            final(self).inv() && final(self).kinds().len() == old(self).kinds().len(),
            forall|k: int|
                0 <= k < old(self).kinds().len() ==> (
                #[trigger] final(self).kinds()[k]).last_launched_invocation() == copy
                    && final(self).kinds()[k].last_finished_invocation() == old(
                    self,
                ).kinds()[k].last_finished_invocation() && final(self).kinds()[k].free_page_count()
                    == old(self).kinds()[k].free_page_count() && final(self).kinds()[k].pages()
                    == old(self).kinds()[k].pages(),
            forall|k: int, p: int|
                old(self).has(k, p) ==> #[trigger] final(self).kinds()[k].owner(p) == old(
                    self,
                ).kinds()[k].owner(p),
    {
        let ghost was = *self;
        let n = self.kinds.len();
        let mut k: usize = 0;
        while k < n
            invariant
                k <= n && n == was.kinds@.len() && self.kinds@.len() == n && was.inv(),
                forall|j: int|
                    0 <= j < n ==> copy > (#[trigger] was.kinds()[j]).last_launched_invocation(),
                forall|j: int| 0 <= j < k ==> #[trigger] self.launched_copy(was, j, copy),
                forall|j: int| k <= j < n ==> #[trigger] self.kinds@[j] == was.kinds@[j],
            decreases n - k,
        {
            let ghost before = *self;
            assert(was.kinds()[k as int].inv() && self.kinds@[k as int] == was.kinds@[k as int]);
            // What it reads or fills is held by somebody, so no use has to be noted: only what is
            // let go waits.
            self.kinds[k].launch(copy, Ghost(Set::empty()));
            assert forall|j: int| 0 <= j < k + 1 implies #[trigger] self.launched_copy(
                was,
                j,
                copy,
            ) by {
                if j < k {
                    assert(before.launched_copy(was, j, copy));
                }
            }
            k += 1;
        }
        proof {
            assert forall|j: int| 0 <= j < n implies (#[trigger] self.kinds()[j]).inv()
                && self.kinds()[j].last_launched_invocation() == copy
                && self.kinds()[j].last_finished_invocation()
                == was.kinds()[j].last_finished_invocation() && self.kinds()[j].free_page_count()
                == was.kinds()[j].free_page_count() && self.kinds()[j].pages()
                == was.kinds()[j].pages() by {
                assert(self.launched_copy(was, j, copy));
            }
            assert forall|j: int, p: int| was.has(j, p) implies #[trigger] self.kinds()[j].owner(p)
                == was.kinds()[j].owner(p) by {
                assert(self.launched_copy(was, j, copy));
            }
        }
    }

    /// Pool `k` heard that the copies up to `copy` are over: only what waited for one of them
    /// moved.
    spec fn heard(self, was: HostCachePools, k: int, copy: u64) -> bool {
        let (a, b) = (was.kinds@[k], self.kinds@[k]);
        &&& b.inv() && b.last_launched_invocation() == a.last_launched_invocation()
            && b.last_finished_invocation() >= a.last_finished_invocation() && b.pages()
            == a.pages()
        &&& forall|p: int|
            0 <= p < a.pages() && !a.owner(p).waits_until(copy as nat) ==> #[trigger] b.owner(p)
                == a.owner(p)
    }

    /// **The host has seen the ends of ALL copies up to `copy`**: what waited for them is free.
    /// Copies may end in any order, and this pool does not know which have ended. So the caller
    /// names the last number up to which all are over, never that of a later copy that ended first:
    /// otherwise a place is given to somebody else while an earlier copy still reads it.
    pub fn finish_copies(&mut self, copy: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).kinds().len() == old(self).kinds().len(),
            forall|k: int|
                0 <= k < old(self).kinds().len() ==> (
                #[trigger] final(self).kinds()[k]).last_launched_invocation() == old(
                    self,
                ).kinds()[k].last_launched_invocation() && final(self).kinds()[k].pages() == old(
                    self,
                ).kinds()[k].pages(),
            forall|k: int, p: int|
                old(self).has(k, p) && !old(self).kinds()[k].owner(p).waits_until(copy as nat)
                    ==> #[trigger] final(self).kinds()[k].owner(p) == old(self).kinds()[k].owner(p),
    {
        let ghost was = *self;
        let n = self.kinds.len();
        let mut k: usize = 0;
        while k < n
            invariant
                k <= n && n == was.kinds@.len() && self.kinds@.len() == n && was.inv(),
                forall|j: int| 0 <= j < k ==> #[trigger] self.heard(was, j, copy),
                forall|j: int| k <= j < n ==> #[trigger] self.kinds@[j] == was.kinds@[j],
            decreases n - k,
        {
            let ghost before = *self;
            assert(was.kinds()[k as int].inv() && self.kinds@[k as int] == was.kinds@[k as int]);
            self.kinds[k].over_to(copy);
            assert forall|j: int| 0 <= j < k + 1 implies #[trigger] self.heard(was, j, copy) by {
                if j < k {
                    assert(before.heard(was, j, copy));
                }
            }
            k += 1;
        }
        proof {
            assert forall|j: int| 0 <= j < n implies (#[trigger] self.kinds()[j]).inv()
                && self.kinds()[j].last_launched_invocation()
                == was.kinds()[j].last_launched_invocation() && self.kinds()[j].pages()
                == was.kinds()[j].pages() by {
                assert(self.heard(was, j, copy));
            }
            assert forall|j: int, p: int|
                was.has(j, p) && !was.kinds()[j].owner(p).waits_until(
                    copy as nat,
                ) implies #[trigger] self.kinds()[j].owner(p) == was.kinds()[j].owner(p) by {
                assert(self.heard(was, j, copy));
            }
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::HostCachePools;

    /// A place that a copy back reads is not given to anybody else while that copy runs, though the
    /// cache lets it go. A place whose copy out was called off waits for that copy.
    #[test]
    fn a_host_place_waits_for_the_copies_alone() {
        let mut host_pools = HostCachePools::new(&[2, 1]);
        let (a, b) = (
            host_pools.take(0).expect("a place"),
            host_pools.take(0).expect("a second one"),
        );
        assert!(host_pools.take(0).is_none() && host_pools.take(2).is_none() && a != b);
        host_pools.launch_copy(1);
        assert!(!host_pools.cache_holds(0, a), "nothing lies there yet");
        host_pools.cancel_fill(0, b);
        assert_eq!(
            host_pools.free_count(0),
            0,
            "the copy that was called off still writes"
        );
        host_pools.finish_copies(1);
        assert!(
            host_pools.keep_filled_place(0, a)
                && host_pools.cache_holds(0, a)
                && host_pools.free_count(0) == 1
        );
        host_pools.launch_copy(2);
        assert!(
            host_pools.release_place(0, a)
                && !host_pools.release_place(0, a)
                && !host_pools.cache_holds(0, a)
        );
        host_pools.finish_copies(1);
        assert_eq!(host_pools.free_count(0), 1, "the copy back still reads");
        host_pools.finish_copies(2);
        assert_eq!(
            (
                host_pools.free_count(0),
                host_pools.free_count(1),
                host_pools.free_count(7)
            ),
            (2, 1, 0)
        );
        // With no copy on its way it is free at once.
        let c = host_pools.take(1).expect("a place");
        assert!(
            host_pools.keep_filled_place(1, c)
                && host_pools.release_place(1, c)
                && host_pools.free_count(1) == 1
        );
    }
}
