//! **The pool** of an arena, for the proof: who has how many chunks, what others were promised, and
//! that what is free, or will be, is enough for it.
#[cfg(verus_keep_ghost)]
use super::{lemma_has, short, unmet, ChunkOwner, Region, NONE};
use super::{ChunkArena, MemoryBacking};
#[cfg(verus_keep_ghost)]
use vstd::set_lib::{lemma_int_range, set_int_range};
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_unmet_set(rs: Seq<Region>, i: int, x: Region)
    requires
        0 <= i < rs.len(),
    ensures
        unmet(rs.update(i, x)) == unmet(rs) - short(rs[i]) + short(x),
    decreases rs.len(),
{
    if i == rs.len() - 1 {
        assert(rs.update(i, x).drop_last() =~= rs.drop_last());
    } else {
        assert(rs.update(i, x).drop_last() =~= rs.drop_last().update(i, x));
        lemma_unmet_set(rs.drop_last(), i, x);
    }
}

pub(super) proof fn lemma_unmet_has(rs: Seq<Region>, i: int)
    requires
        0 <= i < rs.len(),
    ensures
        0 <= short(rs[i]) <= unmet(rs),
    decreases rs.len(),
{
    if rs.len() == 1 {
        assert(rs.drop_last().len() == 0);
        assert(unmet(rs.drop_last()) == 0);
    } else {
        lemma_unmet_has(
            rs.drop_last(),
            if i < rs.len() - 1 {
                i
            } else {
                0
            },
        );
    }
}

impl<B: MemoryBacking> ChunkArena<B> {
    pub(super) proof fn lemma_accounting_same(self, was: Self)
        requires
            was.accounted() && self.same_accounting(was) && self.launched >= was.launched,
        ensures
            self.accounted(),
    {
        reveal(ChunkArena::accounted);
        assert forall|r: int| 0 <= r < self.regions@.len() implies #[trigger] self.own_ok(r) by {
            assert(was.own_ok(r));
        }
        assert forall|r: int, c: int| 0 <= r < self.regions@.len() implies #[trigger] self.own_has(
            r,
            c,
        ) by {
            assert(was.own_has(r, c));
        }
        assert forall|c: int| #[trigger] self.back_has(c) by {
            assert(was.back_has(c));
        }
        assert forall|c: int|
            0 <= c < self.owner@.len()
                && #[trigger] self.owner@[c] is Reclaiming implies self.waits(c) by {
            assert(was.waits(c));
            let i = choose|i: int|
                0 <= i < was.going@.len() && #[trigger] was.going@[i] == (c as u32, was.until@[c]);
            assert(self.going@[i] == (c as u32, self.until@[c]));
        }
    }

    /// The pool with one region more, whose floor is left beside what the others lack.
    pub(super) proof fn lemma_accounting_added(self, new: Self)
        requires
            self.inv(),
            new.owner@ == self.owner@ && new.back@ == self.back@ && new.until@ == self.until@
                && new.going@ == self.going@ && new.reclaiming == self.reclaiming && new.free@.len()
                == self.free@.len() && new.launched == self.launched,
            new.regions@.len() == self.regions@.len() + 1 && new.regions@.drop_last()
                == self.regions@ && new.regions@.last().held == 0,
            new.own@ == self.own@.push(Set::empty()),
            new.promised == self.promised + new.regions@.last().floor <= self.free@.len()
                + self.reclaiming,
        ensures
            new.accounted(),
    {
        reveal(ChunkArena::accounted);
        reveal(ChunkArena::laid);
        assert forall|r: int| 0 <= r < new.regions@.len() implies #[trigger] new.own_ok(r) by {
            if r < self.regions@.len() {
                assert(new.regions@.drop_last()[r] == self.regions@[r]);
                assert(self.own_ok(r));
            }
        }
        assert forall|r: int, c: int| 0 <= r < new.regions@.len() implies #[trigger] new.own_has(
            r,
            c,
        ) by {
            if r < self.regions@.len() {
                assert(self.own_has(r, c));
            } else if 0 <= c < self.owner@.len() {
                assert(self.chunk_ok(c));
            }
        }
        assert forall|c: int| #[trigger] new.back_has(c) by {
            assert(self.back_has(c));
        }
        assert forall|c: int|
            0 <= c < new.owner@.len() && #[trigger] new.owner@[c] is Reclaiming implies new.waits(
            c,
        ) by {
            assert(self.owner@[c] is Reclaiming && self.waits(c));
            let i = choose|i: int|
                0 <= i < self.going@.len() && #[trigger] self.going@[i] == (
                    c as u32,
                    self.until@[c],
                );
            assert(new.going@[i] == (c as u32, new.until@[c]));
        }
    }

    /// The pool after chunk `c`, that was no region's, became one of region `r`.
    pub(super) proof fn lemma_accounting_taken(self, new: Self, c: int, r: int)
        requires
            self.accounted() && 0 <= r < self.regions@.len() && 0 <= c < self.owner@.len() && !(
            self.owner@[c] is Leased),
            new.owner@.len() == self.owner@.len() && new.owner@[c] == (ChunkOwner::Leased {
                region: r,
            }),
            forall|d: int|
                0 <= d < self.owner@.len() && d != c ==> #[trigger] new.owner@[d] == self.owner@[d]
                    || self.owner@[d] is Free && new.owner@[d] is Free,
            new.regions@ == self.regions@.update(
                r,
                Region { held: (self.regions@[r].held + 1) as u32, ..self.regions@[r] },
            ) && self.regions@[r].held < self.regions@[r].cap,
            new.own@ == self.own@.update(r, self.own@[r].insert(c)) && new.back@
                == self.back@.remove(c) && new.going@ == self.going@ && new.until@ == self.until@
                && new.launched == self.launched,
            new.reclaiming == self.reclaiming - (if self.owner@[c] is Reclaiming {
                1int
            } else {
                0
            }) && new.free@.len() == self.free@.len() - (if self.owner@[c] is Reclaiming {
                0int
            } else {
                1
            }),
            new.promised == self.promised - (if self.regions@[r].held < self.regions@[r].floor {
                1int
            } else {
                0
            }),
            self.regions@[r].held < self.regions@[r].floor || self.free@.len() + self.reclaiming
                > self.promised,
        ensures
            new.accounted(),
    {
        reveal(ChunkArena::accounted);
        assert(self.own_ok(r) && self.own_has(r, c) && self.back_has(c));
        lemma_unmet_set(self.regions@, r, new.regions@[r]);
        assert forall|q: int| 0 <= q < new.regions@.len() implies #[trigger] new.own_ok(q) by {
            assert(self.own_ok(q));
        }
        assert forall|q: int, d: int| 0 <= q < new.regions@.len() implies #[trigger] new.own_has(
            q,
            d,
        ) by {
            assert(self.own_has(q, d));
        }
        assert forall|d: int| #[trigger] new.back_has(d) by {
            assert(self.back_has(d));
        }
        assert forall|d: int|
            0 <= d < new.owner@.len() && #[trigger] new.owner@[d] is Reclaiming implies new.waits(
            d,
        ) by {
            assert(self.owner@[d] is Reclaiming && self.waits(d));
            let i = choose|i: int|
                0 <= i < self.going@.len() && #[trigger] self.going@[i] == (
                    d as u32,
                    self.until@[d],
                );
            assert(new.going@[i] == (d as u32, new.until@[d]));
        }
    }

    /// What the counts say before region `r` takes chunk `c`, which is nobody's.
    pub(super) proof fn lemma_may_take(self, r: int, c: int)
        requires
            self.accounted() && 0 <= r < self.regions@.len() && 0 <= c < self.owner@.len(),
        ensures
            self.own@.len() == self.regions@.len(),
            self.regions@[r].held < self.regions@[r].floor ==> self.promised > 0,
            self.owner@[c] is Reclaiming ==> self.reclaiming > 0,
    {
        reveal(ChunkArena::accounted);
        assert(self.back_has(c));
        lemma_unmet_has(self.regions@, r);
        if self.back@.contains(c) {
            lemma_has(self.back@, c);
        }
    }

    /// The pool after region `r` gave chunk `c` up: it is free, or waits for the launches in
    /// flight.
    pub(super) proof fn lemma_accounting_given(self, new: Self, c: int, r: int)
        requires
            self.accounted() && 0 <= r < self.regions@.len() && 0 <= c < self.owner@.len()
                && self.owner@[c] == (ChunkOwner::Leased { region: r }) && self.owner@.len() < NONE,
            new.owner@.len() == self.owner@.len() && !(new.owner@[c] is Leased),
            forall|d: int|
                0 <= d < self.owner@.len() && d != c ==> #[trigger] new.owner@[d] == self.owner@[d],
            new.regions@ == self.regions@.update(
                r,
                Region { held: (self.regions@[r].held - 1) as u32, ..self.regions@[r] },
            ),
            new.own@ == self.own@.update(r, self.own@[r].remove(c)) && new.launched
                == self.launched,
            new.promised == self.promised + (if self.regions@[r].held <= self.regions@[r].floor {
                1int
            } else {
                0
            }),
            new.owner@[c] is Reclaiming ==> new.back@ == self.back@.insert(c) && new.going@
                == self.going@.push((c as u32, self.launched)) && new.until@ == self.until@.update(
                c,
                self.launched,
            ) && new.reclaiming == self.reclaiming + 1 && new.free@.len() == self.free@.len(),
            new.owner@[c] is Free ==> new.back@ == self.back@ && new.going@ == self.going@
                && new.until@ == self.until@ && new.reclaiming == self.reclaiming && new.free@.len()
                == self.free@.len() + 1,
        ensures
            new.accounted(),
    {
        reveal(ChunkArena::accounted);
        assert(self.own_ok(r) && self.own_has(r, c) && self.back_has(c));
        lemma_has(self.own@[r], c);
        lemma_unmet_set(self.regions@, r, new.regions@[r]);
        assert forall|q: int| 0 <= q < new.regions@.len() implies #[trigger] new.own_ok(q) by {
            assert(self.own_ok(q));
        }
        assert forall|q: int, d: int| 0 <= q < new.regions@.len() implies #[trigger] new.own_has(
            q,
            d,
        ) by {
            assert(self.own_has(q, d));
        }
        assert forall|d: int| #[trigger] new.back_has(d) by {
            assert(self.back_has(d));
        }
        assert forall|d: int|
            0 <= d < new.owner@.len() && #[trigger] new.owner@[d] is Reclaiming implies new.waits(
            d,
        ) by {
            if d == c {
                assert(new.going@[self.going@.len() as int] == (d as u32, new.until@[d]));
            } else {
                assert(self.owner@[d] is Reclaiming && self.waits(d));
                let i = choose|i: int|
                    0 <= i < self.going@.len() && #[trigger] self.going@[i] == (
                        d as u32,
                        self.until@[d],
                    );
                assert(new.going@[i] == (d as u32, new.until@[d]));
            }
        }
    }

    /// The pool after the first one in `going` left it: it is free now, or its region had taken it
    /// back.
    pub(super) proof fn lemma_accounting_back(self, new: Self)
        requires
            self.accounted() && self.going@.len() > 0 && self.going@[0].0 < self.owner@.len()
                < NONE,
            new.going@ == self.going@.subrange(1, self.going@.len() as int) && new.until@
                == self.until@ && new.regions@ == self.regions@ && new.own@ == self.own@
                && new.promised == self.promised && new.launched == self.launched,
            ({
                let c = self.going@[0].0 as int;
                let freed = self.owner@[c] is Reclaiming && self.until@[c] == self.going@[0].1;
                &&& new.owner@.len() == self.owner@.len() && forall|d: int|
                    0 <= d < self.owner@.len() && d != c ==> #[trigger] new.owner@[d]
                        == self.owner@[d]
                &&& if freed {
                    new.owner@[c] is Free && new.back@ == self.back@.remove(c) && new.reclaiming
                        == self.reclaiming - 1 && new.free@.len() == self.free@.len() + 1
                } else {
                    new.owner@[c] == self.owner@[c] && new.back@ == self.back@ && new.reclaiming
                        == self.reclaiming && new.free@.len() == self.free@.len()
                }
            }),
        ensures
            new.accounted(),
    {
        reveal(ChunkArena::accounted);
        let c = self.going@[0].0 as int;
        assert(self.back_has(c));
        assert forall|q: int| 0 <= q < new.regions@.len() implies #[trigger] new.own_ok(q) by {
            assert(self.own_ok(q));
        }
        assert forall|q: int, d: int| 0 <= q < new.regions@.len() implies #[trigger] new.own_has(
            q,
            d,
        ) by {
            assert(self.own_has(q, d));
        }
        assert forall|d: int| #[trigger] new.back_has(d) by {
            assert(self.back_has(d));
        }
        assert forall|d: int|
            0 <= d < new.owner@.len() && #[trigger] new.owner@[d] is Reclaiming implies new.waits(
            d,
        ) by {
            assert(self.owner@[d] is Reclaiming && self.waits(d));
            let i = choose|i: int|
                0 <= i < self.going@.len() && #[trigger] self.going@[i] == (
                    d as u32,
                    self.until@[d],
                );
            assert(i > 0);
            assert(new.going@[i - 1] == (d as u32, new.until@[d]));
        }
        assert forall|i: int| 0 <= i < new.going@.len() implies (#[trigger] new.going@[i]).1
            <= new.launched by {
            assert(new.going@[i] == self.going@[i + 1]);
        }
    }

    /// **What was promised is there**: a region with less than its floor finds a chunk, now or once
    /// the launches in flight are over.
    pub proof fn lemma_floor(self, r: int)
        requires
            self.inv() && 0 <= r < self.regions() && self.held(r) < self.floor(r),
        ensures
            self.free() + self.reclaiming() > 0,
    {
        reveal(ChunkArena::accounted);
        lemma_unmet_has(self.regions@, r);
    }

    /// No region has more chunks than it may.
    pub proof fn lemma_cap(self, r: int)
        requires
            self.inv() && 0 <= r < self.regions(),
        ensures
            self.held(r) <= self.cap(r),
    {
        reveal(ChunkArena::accounted);
        assert(self.own_ok(r));
    }

    /// Fewer chunks wait than there are.
    pub(super) proof fn lemma_few_back(self)
        requires
            self.inv(),
        ensures
            self.reclaiming <= self.chunks() < NONE && self.promised <= self.free@.len()
                + self.reclaiming && self.free@.len() < NONE,
    {
        self.lemma_few_free();
        reveal(ChunkArena::laid);
        reveal(ChunkArena::accounted);
        let all = set_int_range(0, self.chunks() as int);
        lemma_int_range(0, self.chunks() as int);
        assert forall|c: int| #[trigger] self.back@.contains(c) implies all.contains(c) by {
            assert(self.back_has(c));
        }
        vstd::set_lib::lemma_len_subset(self.back@, all);
    }

    /// Fewer free chunks than a number of 32 bits can say.
    pub(super) proof fn lemma_few_free(self)
        requires
            self.inv(),
        ensures
            self.free@.len() <= self.chunks() < NONE,
    {
        reveal(ChunkArena::laid);
        let s = self.free@.map_values(|c: u32| c as int);
        assert forall|i: int, j: int| 0 <= i < s.len() && 0 <= j < s.len() && s[i] == s[j] implies i
            == j by {
            assert(self.free_ok(i) && self.free_ok(j));
        }
        s.unique_seq_to_set();
        let all = set_int_range(0, self.chunks() as int);
        lemma_int_range(0, self.chunks() as int);
        assert forall|x: int| #[trigger] s.to_set().contains(x) implies all.contains(x) by {
            let i = choose|i: int| 0 <= i < s.len() && s[i] == x;
            assert(self.free_ok(i));
        }
        vstd::set_lib::lemma_len_subset(s.to_set(), all);
    }
}

} // verus!
