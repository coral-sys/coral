//! What the invariant of [`TieredMarks`] says of its tree: how a mark is linked, whose child it is,
//! and which way leads to it.
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use super::{NONE, lemma_way_is};
#[cfg(verus_keep_ghost)]
use super::super::super::marks::{
    parent_mark, entry_of, has_token_ids, is_way, lemma_way_to, way_of, way_to,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add_other_way,
};
use super::TieredMarks;
use super::super::super::marks::PrefixMarks;
use vstd::prelude::*;

verus! {

impl<C: PrefixMarks> TieredMarks<C> {
    /// The tables include `links` and `fronts`.
    pub(super) proof fn lemma_links(&self)
        requires
            self.tables(),
        ensures
            self.links(self.tree.cached(0)) && forall|n: int| #[trigger] self.fronts(n),
    {
        assert forall|n: int| #[trigger] self.holds(n, self.tree.cached(0)) by {
            assert(self.matches_tree(n));
            if self.used(n) {
                self.lemma_before(n);
            }
        }
        assert forall|n: int| #[trigger] self.fronts(n) by {
            assert(self.matches_tree(n));
        }
    }

    /// `links` and `fronts`, with the marks' steps, give the tables.
    pub(super) proof fn lemma_linked(&self)
        requires
            self.tree.inv() && self.tree.stores_per_mark() == 1 && self.links(self.tree.cached(0)),
            forall|n: int| #[trigger] self.fronts(n),
            (forall|n: int| #[trigger] self.named(n)) && self.steps_apart(),
        ensures
            self.tables(),
    {
        assert forall|n: int| #[trigger] self.matches_tree(n) by {
            assert(self.holds(n, self.tree.cached(0)) && self.fronts(n));
        }
    }

    /// If no mark is new and each has the same step, two marks still have different steps.
    pub(super) proof fn lemma_apart(&self, was: &Self)
        requires
            was.steps_apart() && forall|c: int| #[trigger]
                self.used(c) ==> was.used(c) && self.entries@[c].step == was.entries@[c].step,
        ensures
            self.steps_apart(),
    {
        assert forall|a: int, b: int| #[trigger]
            self.used(a) && #[trigger] self.used(b) && self.entries@[a].step
                == self.entries@[b].step implies a == b by {
            assert(was.used(a) && was.used(b));
        }
    }

    /// The tree's map of pages and its marks say the same, since a mark has one page there and is
    /// named by it.
    pub(super) proof fn lemma_tree(tree: C, n: int)
        requires
            tree.inv() && tree.stores_per_mark() == 1,
        ensures
            tree.cached(0).contains_key(n) == tree.marks_by_page().contains_key(n),
            tree.marks_by_page().contains_key(n) ==> {
                let m = tree.marks_by_page()[n];
                &&& tree.page_token_bytes() > 0 && m.pages == seq![n] && tree.cached(0)[n]
                    == entry_of(parent_mark(tree.marks_by_page(), n), m, 0) && tree.cached(
                    0,
                )[n].parent_page == m.before
                &&& m.before matches Some(b) ==> tree.marks_by_page().contains_key(b) && b != n
            },
    {
        if tree.cached(0).contains_key(n) {
            let k = tree.lemma_page_end(0, n);
            tree.lemma_end(k);
        }
        if tree.marks_by_page().contains_key(n) {
            tree.lemma_end(n);
            let m = tree.marks_by_page()[n];
            assert(m.pages =~= seq![n]);
            assert(tree.cached(0).contains_key(m.pages[0]));
            if m.before is Some {
                tree.lemma_end(m.before->0);
            }
        }
    }

    /// Mark `n` of the tree, and what the table says of the one before it.
    pub(super) proof fn lemma_mark(&self, n: int)
        requires
            self.tables() && self.tree.marks_by_page().contains_key(n),
        ensures
            self.tree.page_token_bytes() > 0 && self.used(n) && self.tree.marks_by_page()[n].pages
                == seq![n] && self.tree.marks_by_page()[n].before == self.before(n),
            self.tree.marks_by_page()[n].fact.step == Some(StepId(self.entries@[n].step as nat)),
            self.before(n) matches Some(b) ==> self.tree.marks_by_page().contains_key(b)
                && self.used(b) && b != n && (self.device_page(n) is Some ==> self.device_page(
                b,
            ) is Some),
    {
        Self::lemma_tree(self.tree, n);
        assert(self.matches_tree(n) && self.named(n));
        if self.before(n) is Some {
            Self::lemma_tree(self.tree, self.before(n)->0);
            assert(self.matches_tree(self.before(n)->0));
        }
    }

    /// A number is used exactly if it is a mark of the tree.
    pub(super) proof fn lemma_used(&self, n: int)
        requires
            self.tables(),
        ensures
            self.used(n) == self.tree.marks_by_page().contains_key(n),
    {
        Self::lemma_tree(self.tree, n);
        assert(self.matches_tree(n));
    }

    /// **What is on the GPU is a front**: with a mark, each one before it on its way.
    pub(super) proof fn lemma_front(&self, ns: Seq<int>, k: int, j: int)
        requires
            self.tables() && is_way(self.tree.marks_by_page(), ns) && 0 <= j <= k < ns.len(),
        ensures
            self.used(ns[j]) && self.used(ns[k]) && self.tree.marks_by_page().contains_key(ns[j]),
            self.device_page(ns[k]) is Some ==> self.device_page(ns[j]) is Some,
        decreases k - j,
    {
        reveal(is_way);
        self.lemma_mark(ns[k]);
        if j < k {
            assert(self.before(ns[k]) == Some(ns[k - 1]));
            self.lemma_front(ns, k - 1, j);
        }
    }

    /// **The way to a mark on the GPU, by GPU pages, is the tree's way by their pages.**
    pub(super) proof fn lemma_within(&self, p: int)
        requires
            self.has_host_cache && self.tables() && self.marks_by_page().contains_key(p),
        ensures
            ({
                let (device_way, all) = (
                    way_to(self.marks_by_page(), p),
                    way_to(self.tree.marks_by_page(), self.inner(Some(p))->0),
                );
                &&& is_way(self.tree.marks_by_page(), all) && all.len() > 0 && all.last()
                    == self.inner(Some(p))->0
                &&& device_way.len() == all.len() && forall|i: int|
                    0 <= i < all.len() ==> self.device_page(#[trigger] all[i]) == Some(
                        device_way[i],
                    )
            }),
    {
        self.lemma_device_page_has_mark(p);
        let n = self.mark_of_device_page@[p] as int;
        lemma_way_to(self.tree, n);
        let all = way_to(self.tree.marks_by_page(), n);
        let ns = Seq::new(all.len(), |i: int| self.device_page(all[i])->0);
        assert forall|i: int| 0 <= i < all.len() implies self.device_page(#[trigger] all[i])
            == Some(ns[i]) by {
            self.lemma_front(all, all.len() - 1, i);
        }
        assert(is_way(self.marks_by_page(), ns)) by {
            reveal(is_way);
            assert forall|i: int| 0 <= i < ns.len() implies self.marks_by_page().contains_key(
                #[trigger] ns[i],
            ) && self.marks_by_page()[ns[i]].before == (if i == 0 {
                None
            } else {
                Some(ns[i - 1])
            }) by {
                assert(self.device_page(all[i]) == Some(ns[i])
                    && self.tree.marks_by_page().contains_key(all[i]));
                self.lemma_device_mark_cached(all[i]);
                self.lemma_mark(all[i]);
                if i > 0 {
                    assert(self.device_page(all[i - 1]) == Some(ns[i - 1]));
                }
            }
        }
        assert(ns.last() == p);
        assert forall|i: int| 0 < i < ns.len() implies self.marks_by_page()[ns[i
            - 1]].fact.token_ids->0.len()
            < self.marks_by_page()[#[trigger] ns[i]].fact.token_ids->0.len() by {
            assert(self.device_page(all[i]) == Some(ns[i]) && self.device_page(all[i - 1]) == Some(
                ns[i - 1],
            ));
            self.lemma_device_mark_cached(all[i]);
            self.lemma_device_mark_cached(all[i - 1]);
            self.tree.lemma_end(all[i]);
            assert(self.tree.marks_by_page()[all[i]].before == Some(all[i - 1])) by {
                reveal(is_way);
            }
        }
        lemma_way_is(self.marks_by_page(), ns);
    }

    /// The way to a place, by GPU pages and by the tree's own numbers.
    pub(super) proof fn lemma_ways(&self, f: C::Place, n: Option<int>)
        requires
            self.inv() && self.at(f, n),
        ensures
            self.tree.at(f, self.inner(n)),
            ({
                let (device_way, all) = (
                    way_of(self.marks_by_page(), n),
                    way_of(self.tree.marks_by_page(), self.inner(n)),
                );
                &&& device_way.len() == all.len()
                &&& !self.has_host_cache ==> device_way == all
                &&& self.has_host_cache ==> is_way(self.tree.marks_by_page(), all) && forall|i: int|

                    0 <= i < all.len() ==> self.device_page(#[trigger] all[i]) == Some(
                        device_way[i],
                    )
                &&& n is Some && self.has_host_cache ==> all.len() > 0 && all.last() == self.inner(
                    n,
                )->0
            }),
    {
        reveal(is_way);
        if self.has_host_cache && n is Some {
            self.lemma_within(n->0);
        }
    }

    /// The mark before a mark is a mark, and a different one.
    pub(super) proof fn lemma_before(&self, n: int)
        requires
            self.tables() && self.used(n),
        ensures
            self.before(n) matches Some(b) ==> self.used(b) && b != n,
    {
        self.lemma_used(n);
        self.lemma_mark(n);
    }

    /// One more page after the mark `ahead` on the GPU, which is `before` in the table, for the
    /// token sequence `w`: how many pages precede it.
    pub(super) proof fn lemma_token_ids(&self, ahead: Option<int>, before: u32, w: Seq<u8>)
        requires
            self.has_host_cache && self.tables() && w.len() >= self.tree.page_token_bytes()
                && has_token_ids(
                self.marks_by_page(),
                ahead,
                w.subrange(0, w.len() - self.tree.page_token_bytes()),
            ),
            if before == NONE {
                ahead is None
            } else {
                self.device_page(before as int) is Some && self.device_page(before as int) == ahead
            },
        ensures
            self.tree.page_token_bytes() > 0,
            before == NONE ==> self.tree.page_token_bytes() == w.len(),
            before != NONE ==> self.used(before as int) && self.entries@[before as int].place + 1
                <= w.len() - self.tree.page_token_bytes() && (self.entries@[before as int].place
                + 2) * self.tree.page_token_bytes() == w.len() && has_token_ids(
                self.tree.marks_by_page(),
                Some(before as int),
                w.subrange(0, w.len() - self.tree.page_token_bytes()),
            ),
    {
        self.tree.lemma_page();
        let p = self.tree.page_token_bytes() as int;
        if before != NONE {
            let b = before as int;
            self.lemma_device_mark_cached(b);
            self.lemma_mark(b);
            assert(self.named(b));
            let k = self.entries@[b].place as int;
            lemma_mul_inequality(1, p, k + 1);
            lemma_mul_is_commutative(k + 1, p);
            lemma_mul_basics(k + 1);
            lemma_mul_is_distributive_add_other_way(p, k + 1, 1);
        }
    }
}

} // verus!
