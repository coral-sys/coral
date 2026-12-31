//! **How marks change in the table**: one is added, evicted from the GPU, evicted from the host's
//! memory, or left idle there; and that the table agrees with the tree after each of these.
use super::*;

verus! {

/// The entries after mark `n` was evicted from the GPU.
#[verifier::opaque]
spec fn off_card(at: Seq<MarkTableEntry>, n: int) -> Seq<MarkTableEntry> {
    let (one, b) = (at.update(n, MarkTableEntry { device_page: NONE, ..at[n] }), at[n].before);
    if b == NONE {
        one
    } else {
        one.update(
            b as int,
            MarkTableEntry {
                device_child_count: if one[b as int].device_child_count > 0 {
                    (one[b as int].device_child_count - 1) as u32
                } else {
                    0
                },
                ..one[b as int]
            },
        )
    }
}

/// Updates the entries to `off_card`. Returns whether `n` was the last mark on the device after the
/// one before it.
fn clear_device_entry(at: &mut Vec<MarkTableEntry>, n: usize) -> (ends: bool)
    requires
        n < old(at)@.len() && (old(at)@[n as int].before != NONE ==> old(at)@[n as int].before
            < old(at)@.len()),
    ensures
        final(at)@ == off_card(old(at)@, n as int) && final(at)@.len() == old(at)@.len(),
        ends ==> old(at)@[n as int].before < old(at)@.len(),
{
    proof {
        reveal(off_card);
    }
    let x = at[n];
    at.set(n, MarkTableEntry { device_page: NONE, ..x });
    if x.before == NONE {
        return false;
    }
    let b = at[x.before as usize];
    let count = if b.device_child_count > 0 {
        b.device_child_count - 1
    } else {
        0
    };
    at.set(x.before as usize, MarkTableEntry { device_child_count: count, ..b });
    count == 0
}

/// Entry `c` of `off_card`.
proof fn lemma_off_card(at: Seq<MarkTableEntry>, n: int, c: int)
    requires
        0 <= n < at.len() && 0 <= c < at.len() && (at[n].before != NONE ==> at[n].before
            < at.len()),
    ensures
        off_card(at, n).len() == at.len(),
        off_card(at, n)[c] == (MarkTableEntry {
            device_page: if c == n {
                NONE
            } else {
                at[c].device_page
            },
            device_child_count: if at[n].before != NONE && at[n].before == c
                && at[c].device_child_count > 0 {
                (at[c].device_child_count - 1) as u32
            } else {
                at[c].device_child_count
            },
            ..at[c]
        }),
{
    reveal(off_card);
}

impl<C: PrefixMarks> TieredMarks<C> {
    /// **After adding a mark `n`, on the device at `p` after `b`**, the tables are valid for the
    /// tree with it.
    pub(super) proof fn lemma_one_more(&self, was: &Self, n: int, p: int)
        requires
            was.tables() && !was.used(n) && 0 <= n < was.entries@.len() && 0 <= p
                < was.mark_of_device_page@.len() && was.mark_of_device_page@[p] == NONE && p
                != NONE,
            self.tree.inv() && self.tree.stores_per_mark() == 1 && self.tree.page_token_bytes()
                == was.tree.page_token_bytes(),
            !was.tree.marks_by_page().contains_key(n) && self.tree.marks_by_page().contains_key(n)
                && self.tree.marks_by_page() == was.tree.marks_by_page().insert(
                n,
                self.tree.marks_by_page()[n],
            ) && self.named(n),
            forall|c: int| #[trigger] was.used(c) ==> was.entries@[c].step != self.entries@[n].step,
            self.tree.cached(0) == was.tree.cached(0).insert(
                n,
                CachedPage { parent_page: self.before(n), state_step: None },
            ),
            self.entries@.len() == was.entries@.len() && self.mark_of_device_page@
                == was.mark_of_device_page@.update(p, n as u32) && self.mark_of_host_page@
                == was.mark_of_host_page@,
            self.entries@[n].used && self.entries@[n].device_page == p && self.entries@[n].host_page
                == NONE && self.entries@[n].device_child_count == 0,
            self.before(n) matches Some(b) ==> was.device_page(b) is Some && self.entries@[b] == (
            MarkTableEntry {
                device_child_count: (was.entries@[b].device_child_count + 1) as u32,
                ..was.entries@[b]
            }),
            forall|c: int|
                0 <= c < was.entries@.len() && c != n && self.before(n) != Some(c)
                    ==> #[trigger] self.entries@[c] == was.entries@[c],
            forall|i: int|
                0 <= i < self.free@.len() ==> #[trigger] self.free@[i] < self.entries@.len()
                    && self.free@[i] != n && !was.entries@[self.free@[i] as int].used,
            self.free@.no_duplicates(),
        ensures
            self.tables(),
            forall|c: int| c != n ==> #[trigger] self.device_page(c) == was.device_page(c),
    {
        let (t, o) = (self.tree.cached(0), was.tree.cached(0));
        assert(!o.contains_key(n)) by {
            assert(was.matches_tree(n));
        }
        assert forall|c: int| c != n implies #[trigger] self.device_page(c) == was.device_page(c)
            && self.used(c) == was.used(c) && (0 <= c < was.entries@.len() ==> self.before(c)
            == was.before(c)) by {
            if 0 <= c < was.entries@.len() && self.before(n) != Some(c) {
                assert(self.entries@[c] == was.entries@[c]);
            }
            if self.before(n) == Some(c) {
                assert(self.entries@[c] == (MarkTableEntry {
                    device_child_count: (was.entries@[c].device_child_count + 1) as u32,
                    ..was.entries@[c]
                }));
            }
        }
        assert forall|c: int| #[trigger] self.matches_tree(c) by {
            assert(was.matches_tree(c));
            if c != n && was.used(c) {
                was.lemma_before(c);
                assert(self.device_page(c) == was.device_page(c));
                if self.before(c) is Some {
                    assert(self.device_page(self.before(c)->0) == was.device_page(self.before(c)->0)
                        || self.before(c) == Some(n));
                }
                if was.device_page(c) is Some {
                    assert(was.entries@[c].device_page != p);
                }
            }
        }
        assert forall|q: int|
            0 <= q < self.mark_of_device_page@.len() implies #[trigger] self.whose(q) by {
            assert(was.whose(q));
            if q != p && was.mark_of_device_page@[q] != NONE {
                assert(self.device_page(was.mark_of_device_page@[q] as int) == was.device_page(
                    was.mark_of_device_page@[q] as int,
                ));
            }
        }
        assert forall|c: int| #[trigger] self.named(c) by {
            assert(was.named(c));
            if c != n && was.tree.marks_by_page().contains_key(c) {
                was.lemma_mark(c);
                assert(self.entries@[c].step == was.entries@[c].step && self.entries@[c].place
                    == was.entries@[c].place && self.before(c) == was.before(c));
            }
        }
        assert forall|a: int, b: int| #[trigger]
            self.used(a) && #[trigger] self.used(b) && self.entries@[a].step
                == self.entries@[b].step implies a == b by {
            assert(a != n ==> was.used(a) && self.entries@[a].step == was.entries@[a].step);
            assert(b != n ==> was.used(b) && self.entries@[b].step == was.entries@[b].step);
        }
        assert forall|c: int| #[trigger] self.counted(c) by {
            reveal(TieredMarks::device_children);
            assert(was.counted(c));
            vstd::set_lib::lemma_int_range(0, self.entries@.len() as int);
            if self.before(n) == Some(c) {
                assert(!was.device_children(c).contains(n));
                assert(self.device_children(c) =~= was.device_children(c).insert(n));
                was.lemma_device_children_bounded(c);
            } else if c == n {
                assert forall|x: int| !self.device_children(n).contains(x) by {
                    if self.device_children(n).contains(x) && x != n {
                        was.lemma_before(x);
                    }
                }
                assert(self.device_children(n) =~= Set::empty());
            } else {
                assert(self.device_children(c) =~= was.device_children(c));
            }
        }
        assert forall|i: int| 0 <= i < self.free@.len() implies #[trigger] self.free@[i]
            < self.entries@.len() && !self.entries@[self.free@[i] as int].used by {
            let c = self.free@[i] as int;
            if self.before(n) == Some(c) {
                assert(was.used(c));
            }
        }
    }

    /// After that, the marks shown are those from before and `n`, with its page.
    pub(super) proof fn lemma_put_shows(&self, was: &Self, n: int, p: int)
        requires
            self.has_host_cache && was.has_host_cache && self.tables() && was.tables() && !was.used(
                n,
            ) && self.device_page(n) == Some(p) && 0 <= p < was.mark_of_device_page@.len()
                && was.mark_of_device_page@[p] == NONE,
            self.tree.page_token_bytes() == was.tree.page_token_bytes() && self.mark_of_device_page@
                == was.mark_of_device_page@.update(p, n as u32),
            self.tree.marks_by_page().contains_key(n) && self.tree.marks_by_page()
                == was.tree.marks_by_page().insert(n, self.tree.marks_by_page()[n]),
            forall|c: int| c != n ==> #[trigger] self.device_page(c) == was.device_page(c),
            forall|c: int|
                was.used(c) ==> (#[trigger] self.entries@[c]).recurrent_state
                    == was.entries@[c].recurrent_state && self.entries@[c].step
                    == was.entries@[c].step && self.entries@[c].before == was.entries@[c].before,
        ensures
            !was.marks_by_page().contains_key(p) && self.marks_by_page()
                == was.marks_by_page().insert(p, self.shown(n, p)),
            self.cached(0) == was.cached(0).insert(p, self.shows(n)),
    {
        vstd::set_lib::lemma_int_range(0, was.mark_of_device_page@.len() as int);
        assert forall|q: int| #[trigger] was.cached(0).contains_key(q) implies self.cached(
            0,
        ).contains_key(q) && self.cached(0)[q] == was.cached(0)[q] && self.marks_by_page()[q]
            == was.marks_by_page()[q] && q != p by {
            was.lemma_device_page_has_mark(q);
            let c = was.mark_of_device_page@[q] as int;
            assert(c != n);
            assert(self.entries@[c].recurrent_state == was.entries@[c].recurrent_state);
            was.lemma_before(c);
            if self.before(c) is Some {
                let b = self.before(c)->0;
                assert(b != n);
                assert(self.device_page(b) == was.device_page(b));
            }
        }
        assert forall|q: int|
            was.marks_by_page().contains_key(q) == was.cached(0).contains_key(q)
                && self.marks_by_page().contains_key(q) == self.cached(0).contains_key(q) by {}
        assert(self.cached(0) =~= was.cached(0).insert(p, self.shows(n)));
        assert(self.marks_by_page() =~= was.marks_by_page().insert(p, self.shown(n, p)));
    }

    /// The tree has the new mark `n`; this adds it to the tables, as `x`. `parts`: token sequences
    /// diverge there.
    pub(super) fn set_in(&mut self, n: u32, x: MarkTableEntry, parts: bool, Ghost(was): Ghost<Self>)
        requires
            old(self).has_host_cache && was.has_host_cache && was.tables() && !was.used(n as int)
                && n < was.entries@.len() && x.device_page < was.mark_of_device_page@.len()
                && was.mark_of_device_page@[x.device_page as int] == NONE && x.device_page != NONE,
            old(self).entries@ == was.entries@ && old(self).mark_of_device_page@
                == was.mark_of_device_page@ && old(self).mark_of_host_page@
                == was.mark_of_host_page@,
            old(self).free@ == was.free@.drop_last() && was.free@.len() > 0 && was.free@.last()
                == n,
            x.used && x.host_page == NONE && x.device_child_count == 0 && (x.before != NONE
                ==> was.device_page(x.before as int) is Some),
            old(self).tree.inv() && old(self).tree.stores_per_mark() == 1 && old(
                self,
            ).tree.page_token_bytes() == was.tree.page_token_bytes(),
            ({
                let (m, b) = (
                    old(self).tree.marks_by_page()[n as int],
                    if x.before == NONE {
                        None
                    } else {
                        Some(x.before as int)
                    },
                );
                &&& !was.tree.marks_by_page().contains_key(n as int) && old(
                    self,
                ).tree.marks_by_page() == was.tree.marks_by_page().insert(n as int, m)
                &&& m.pages == seq![n as int] && !m.recurrent_state && m.fact.step == Some(
                    StepId(x.step as nat),
                ) && m.before == b && m.fact.token_ids is Some && (x.place + 1)
                    * was.tree.page_token_bytes() == m.fact.token_ids->0.len()
                &&& b matches Some(b) ==> was.tree.marks_by_page()[b].fact.chain.is_prefix_of(
                    m.fact.chain,
                )
            }),
            forall|c: int| #[trigger] was.used(c) ==> was.entries@[c].step != x.step,
            old(self).tree.cached(0) == was.tree.cached(0).insert(
                n as int,
                CachedPage {
                    parent_page: if x.before == NONE {
                        None
                    } else {
                        Some(x.before as int)
                    },
                    state_step: None,
                },
            ),
        ensures
            final(self).has_host_cache && final(self).tables() && final(self).tree == old(
                self,
            ).tree,
            !was.marks_by_page().contains_key(x.device_page as int),
            final(self).marks_by_page() == was.marks_by_page().insert(
                x.device_page as int,
                PrefixMarkFacts {
                    fact: old(self).tree.marks_by_page()[n as int].fact,
                    pages: seq![x.device_page as int],
                    recurrent_state: x.recurrent_state,
                    before: was.cached_page_of_entry(x).parent_page,
                },
            ),
            final(self).cached(0) == was.cached(0).insert(
                x.device_page as int,
                was.cached_page_of_entry(x),
            ),
    {
        let before = x.before;
        proof {
            was.lemma_links();
            if before != NONE {
                assert(was.counted(before as int));
                was.lemma_device_children_bounded(before as int);
            }
        }
        self.entries[n as usize] = x;
        self.mark_of_device_page[x.device_page as usize] = n;
        if before != NONE {
            self.entries[before as usize].device_child_count += 1;
        }
        self.both.update_evictability(self.entries.as_slice(), n);
        proof {
            assert forall|i: int| 0 <= i < self.free@.len() implies #[trigger] self.free@[i]
                < self.entries@.len() && self.free@[i] != n
                && !was.entries@[self.free@[i] as int].used by {
                assert(self.free@[i] == was.free@[i] && was.free@[i] != was.free@[was.free@.len()
                    - 1]);
            }
            assert(self.named(n as int));
            self.lemma_one_more(&was, n as int, x.device_page as int);
            self.lemma_put_shows(&was, n as int, x.device_page as int);
        }
        let ghost full = *self;
        self.order.insert_mark(&Seen { entries: &self.entries, tree: &self.tree }, n, parts);
        proof {
            self.tree.lemma_same_self();
            self.lemma_times(&full);
            self.lemma_shows_same(&full);
            if before != NONE {
                assert(full.device_page(before as int) == was.device_page(before as int));
            }
            assert(full.shows(n as int) == was.cached_page_of_entry(x));
        }
    }

    /// Changing only the lists that are advice changes nothing that is shown.
    pub(super) proof fn lemma_shows_same(&self, was: &Self)
        requires
            self.has_host_cache == was.has_host_cache && self.tree.same(&was.tree) && self.entries@
                == was.entries@ && self.mark_of_device_page@ == was.mark_of_device_page@
                && was.tables() && self.tables(),
        ensures
            self.marks_by_page() == was.marks_by_page(),
            self.cached(0) == was.cached(0),
    {
        self.tree.lemma_same(&was.tree);
        if self.has_host_cache {
            assert(self.cached(0) =~= was.cached(0));
            assert(self.marks_by_page() =~= was.marks_by_page());
        }
    }

    /// What the table says about a page of the GPU: which mark it belongs to, and that the tree has
    /// that mark.
    pub(super) proof fn lemma_device_page_has_mark(&self, p: int)
        requires
            self.has_host_cache && self.tables() && (self.marks_by_page().contains_key(p)
                || self.cached(0).contains_key(p)),
        ensures
            0 <= p < self.mark_of_device_page@.len() && self.device_page(
                self.mark_of_device_page@[p] as int,
            ) == Some(p) && self.mark_of_device_page@[p] != NONE,
            self.tree.marks_by_page().contains_key(self.mark_of_device_page@[p] as int)
                && self.tree.cached(0).contains_key(self.mark_of_device_page@[p] as int),
            self.marks_by_page().contains_key(p) && self.cached(0).contains_key(p),
    {
        vstd::set_lib::lemma_int_range(0, self.mark_of_device_page@.len() as int);
        assert(self.whose(p));
        assert(self.matches_tree(self.mark_of_device_page@[p] as int));
        self.lemma_used(self.mark_of_device_page@[p] as int);
    }

    /// The page of a mark on the device is one of the GPU's cached pages, and belongs to that mark.
    pub(super) proof fn lemma_device_mark_cached(&self, n: int)
        requires
            self.has_host_cache && self.tables() && self.device_page(n) is Some,
        ensures
            self.cached(0).contains_key(self.device_page(n)->0)
                && self.mark_of_device_page@[self.device_page(n)->0] == n,
            self.cached(0)[self.device_page(n)->0] == self.shows(n) && self.device_page(n)->0
                < self.mark_of_device_page@.len(),
            self.marks_by_page().contains_key(self.device_page(n)->0)
                && self.marks_by_page()[self.device_page(n)->0] == self.shown(
                n,
                self.device_page(n)->0,
            ),
            self.tree.marks_by_page().contains_key(n),
    {
        assert(self.matches_tree(n));
        self.lemma_used(n);
        vstd::set_lib::lemma_int_range(0, self.mark_of_device_page@.len() as int);
    }

    /// The mark that has page `p` of the GPU.
    pub(super) fn mark_at(&self, p: u32) -> (n: Option<u32>)
        requires
            self.has_host_cache && self.tables(),
        ensures
            n matches Some(n) ==> self.device_page(n as int) == Some(p as int) && p
                < self.mark_of_device_page@.len() && self.mark_of_device_page@[p as int] == n,
            n is None ==> !self.cached(0).contains_key(p as int),
    {
        proof {
            if self.cached(0).contains_key(p as int) {
                self.lemma_device_page_has_mark(p as int);
            }
        }
        if (p as usize) < self.mark_of_device_page.len() && self.mark_of_device_page[p as usize]
            != NONE {
            proof {
                assert(self.whose(p as int));
            }
            Some(self.mark_of_device_page[p as usize])
        } else {
            None
        }
    }

    /// Takes mark `n` off the device. Returns whether it was the last mark on the device after the
    /// one before it.
    pub(super) fn take_off(&mut self, n: usize, Ghost(t): Ghost<CachedPages>) -> (ends: bool)
        requires
            old(self).links(t) && old(self).device_page(n as int) is Some,
        ensures
            final(self).links(t) && final(self).same_except_evicted_mark(old(self), n as int)
                && final(self).device_page(n as int) is None && final(self).used(n as int),
            *final(self) == (TieredMarks {
                entries: final(self).entries,
                mark_of_device_page: final(self).mark_of_device_page,
                both: final(self).both,
                ..*old(self)
            }),
            ends ==> old(self).entries@[n as int].before < final(self).entries@.len(),
    {
        let ghost was = *self;
        proof {
            assert(was.holds(n as int, t));
        }
        let ends = self.clear_device_entries(n);
        proof {
            lemma_off_card(was.entries@, n as int, n as int);
            assert forall|c: int| 0 <= c < was.entries@.len() implies #[trigger] self.entries@[c]
                == (MarkTableEntry {
                device_page: if c == n {
                    NONE
                } else {
                    was.entries@[c].device_page
                },
                device_child_count: if was.before(n as int) == Some(c)
                    && was.entries@[c].device_child_count > 0 {
                    (was.entries@[c].device_child_count - 1) as u32
                } else {
                    was.entries@[c].device_child_count
                },
                ..was.entries@[c]
            }) by {
                lemma_off_card(was.entries@, n as int, c);
            }
            self.lemma_left_device(&was, n as int, t);
        }
        ends
    }

    /// Updates the table's entries for a mark taken off the GPU. It states only the entries, not
    /// what they mean.
    fn clear_device_entries(&mut self, n: usize) -> (ends: bool)
        requires
            n < old(self).entries@.len() && old(self).entries@[n as int].device_page < old(
                self,
            ).mark_of_device_page@.len(),
            old(self).entries@[n as int].before != NONE ==> old(self).entries@[n as int].before
                < old(self).entries@.len(),
        ensures
            *final(self) == (TieredMarks {
                entries: final(self).entries,
                mark_of_device_page: final(self).mark_of_device_page,
                both: final(self).both,
                ..*old(self)
            }),
            final(self).entries@ == off_card(old(self).entries@, n as int)
                && final(self).mark_of_device_page@ == old(self).mark_of_device_page@.update(
                old(self).entries@[n as int].device_page as int,
                NONE,
            ),
            ends ==> old(self).entries@[n as int].before < final(self).entries@.len(),
    {
        let device_page = self.entries[n].device_page;
        self.mark_of_device_page.set(device_page as usize, NONE);
        let ends = clear_device_entry(&mut self.entries, n);
        self.both.update_evictability(self.entries.as_slice(), n as u32);
        ends
    }

    /// After mark `n` was taken off the device, `links` still holds.
    pub(super) proof fn lemma_left_device(&self, was: &Self, n: int, t: CachedPages)
        requires
            was.links(t) && was.device_page(n) is Some,
            self.entries@.len() == was.entries@.len() && self.mark_of_device_page@
                == was.mark_of_device_page@.update(was.device_page(n)->0, NONE)
                && self.mark_of_host_page@ == was.mark_of_host_page@ && self.free@ == was.free@,
            forall|c: int|
                0 <= c < was.entries@.len() ==> #[trigger] self.entries@[c] == (MarkTableEntry {
                    device_page: if c == n {
                        NONE
                    } else {
                        was.entries@[c].device_page
                    },
                    device_child_count: if was.before(n) == Some(c)
                        && was.entries@[c].device_child_count > 0 {
                        (was.entries@[c].device_child_count - 1) as u32
                    } else {
                        was.entries@[c].device_child_count
                    },
                    ..was.entries@[c]
                }),
        ensures
            self.links(t) && self.same_except_evicted_mark(was, n) && self.device_page(n) is None,
    {
        let p = was.device_page(n)->0;
        assert(was.holds(n, t));
        assert forall|c: int| #[trigger]
            self.used(c) == was.used(c) && (0 <= c < was.entries@.len() ==> self.before(c)
                == was.before(c)) && (c != n ==> self.device_page(c) == was.device_page(c)) by {
            if 0 <= c < was.entries@.len() {
                assert(self.entries@[c].used == was.entries@[c].used);
            }
        }
        assert forall|c: int| #[trigger] self.holds(c, t) by {
            assert(was.holds(c, t) && self.used(c) == was.used(c));
        }
        assert forall|q: int|
            0 <= q < self.mark_of_device_page@.len() implies #[trigger] self.whose(q) by {
            assert(was.whose(q));
            if q != p && was.mark_of_device_page@[q] != NONE {
                assert(self.used(was.mark_of_device_page@[q] as int) == was.used(
                    was.mark_of_device_page@[q] as int,
                ));
            }
        }
        assert forall|c: int| #[trigger] self.counted(c) by {
            reveal(TieredMarks::device_children);
            assert(was.counted(c) && self.used(c) == was.used(c));
            vstd::set_lib::lemma_int_range(0, self.entries@.len() as int);
            assert forall|x: int| 0 <= x < self.entries@.len() implies self.device_page(x) == if x
                == n {
                None
            } else {
                was.device_page(x)
            } && self.before(x) == was.before(x) by {
                assert(self.used(x) == was.used(x));
            }
            if was.before(n) == Some(c) {
                assert(was.device_children(c).contains(n));
                assert(self.device_children(c) =~= was.device_children(c).remove(n));
            } else {
                assert(self.device_children(c) =~= was.device_children(c));
            }
        }
        assert forall|i: int| 0 <= i < self.free@.len() implies #[trigger] self.free@[i]
            < self.entries@.len() && !self.entries@[self.free@[i] as int].used by {
            assert(!was.entries@[was.free@[i] as int].used);
        }
    }

    /// After mark `n`, which is in neither memory, is removed and its number is free, `links` holds
    /// for the marks without it.
    pub(super) proof fn lemma_forgotten(&self, was: &Self, n: int, t: CachedPages)
        requires
            was.links(t) && was.used(n) && was.device_page(n) is None,
            self.entries@ == was.entries@.update(n, spec_unused_mark_entry())
                && self.mark_of_device_page@ == was.mark_of_device_page@ && self.mark_of_host_page@
                == was.mark_of_host_page@ && self.free@ == was.free@.push(n as u32),
        ensures
            self.links(t.remove(n)),
    {
        assert forall|c: int| #[trigger]
            self.used(c) == (was.used(c) && c != n) && self.device_page(c) == was.device_page(c)
                && (c != n ==> self.before(c) == was.before(c)) by {}
        assert forall|c: int| #[trigger] self.holds(c, t.remove(n)) by {
            assert(was.holds(c, t) && self.used(c) == (was.used(c) && c != n));
        }
        assert forall|q: int|
            0 <= q < self.mark_of_device_page@.len() implies #[trigger] self.whose(q) by {
            assert(was.whose(q));
            assert(self.used(was.mark_of_device_page@[q] as int) == (was.used(
                was.mark_of_device_page@[q] as int,
            ) && was.mark_of_device_page@[q] != n));
        }
        assert forall|c: int| #[trigger] self.counted(c) by {
            reveal(TieredMarks::device_children);
            assert(was.counted(c) && self.used(c) == (was.used(c) && c != n));
            assert forall|x: int| 0 <= x < self.entries@.len() implies self.device_page(x)
                == was.device_page(x) && (x != n ==> self.before(x) == was.before(x)) by {
                assert(self.used(x) == (was.used(x) && x != n));
            }
            assert(self.device_children(c) =~= was.device_children(c));
        }
        assert forall|i: int| 0 <= i < self.free@.len() implies #[trigger] self.free@[i]
            < self.entries@.len() && !self.entries@[self.free@[i] as int].used by {
            if i < was.free@.len() {
                assert(self.free@[i] == was.free@[i]);
            }
        }
        assert forall|i: int, j: int|
            0 <= i < self.free@.len() && 0 <= j < self.free@.len() && i != j implies self.free@[i]
            != self.free@[j] by {
            if i < was.free@.len() {
                assert(self.free@[i] == was.free@[i] && !was.entries@[was.free@[i] as int].used);
            }
            if j < was.free@.len() {
                assert(self.free@[j] == was.free@[j] && !was.entries@[was.free@[j] as int].used);
            }
        }
    }

    /// `links` depends only on these four lists.
    pub(super) proof fn lemma_links_alike(&self, was: &Self, t: CachedPages)
        requires
            was.links(t) && self.entries@ == was.entries@ && self.mark_of_device_page@
                == was.mark_of_device_page@ && self.mark_of_host_page@ == was.mark_of_host_page@
                && self.free@ == was.free@,
        ensures
            self.links(t),
    {
        assert forall|c: int| #[trigger] self.holds(c, t) by {
            assert(was.holds(c, t));
        }
        assert forall|q: int|
            0 <= q < self.mark_of_device_page@.len() implies #[trigger] self.whose(q) by {
            assert(was.whose(q));
        }
        assert forall|c: int| #[trigger] self.counted(c) by {
            reveal(TieredMarks::device_children);
            assert(was.counted(c));
            assert(self.device_children(c) =~= was.device_children(c));
        }
    }

    /// The index of the mark, if its number still belongs to it.
    pub(super) fn find_current_mark(&self, of: MarkId) -> (r: Option<usize>)
        ensures
            r matches Some(n) ==> n == of.mark && self.used(n as int)
                && self.entries@[n as int].step == of.step,
            r is None ==> !(self.used(of.mark as int) && self.entries@[of.mark as int].step
                == of.step),
    {
        let n = of.mark as usize;
        if n < self.entries.len() && self.entries[n].used && self.entries[n].step == of.step {
            Some(n)
        } else {
            None
        }
    }

    /// Evicts mark `n` from the GPU, if it is there.
    pub(super) fn leave_card(&mut self, n: usize, Ghost(t): Ghost<CachedPages>)
        requires
            old(self).links(t) && old(self).used(n as int),
        ensures
            final(self).links(t) && final(self).device_page(n as int) is None && final(self).used(
                n as int,
            ),
            final(self).tree == old(self).tree && final(self).has_host_cache == old(
                self,
            ).has_host_cache && final(self).free == old(self).free && final(self).mark_of_host_page
                == old(self).mark_of_host_page && final(self).host_evictions == old(
                self,
            ).host_evictions,
            final(self).same_except_evicted_mark(old(self), n as int),
            final(self).left@ == match old(self).device_page(n as int) {
                Some(p) => old(self).left@.push(old(self).evicted_from_gpu(n as int, p)),
                None => old(self).left@,
            },
    {
        let ghost was = *self;
        proof {
            assert(was.holds(n as int, t));
        }
        let device_page = self.entries[n].device_page;
        if device_page == NONE {
            return;
        }
        let recurrent_state = if self.entries[n].recurrent_state {
            Some(self.entries[n].step)
        } else {
            None
        };
        self.left.push(EvictedPage { page: device_page, state_step: recurrent_state });
        proof {
            self.lemma_links_alike(&was, t);
        }
        self.take_off(n, Ghost(t));
        let ghost mid = *self;
        self.order.left_card(&Seen { entries: &self.entries, tree: &self.tree }, n as u32);
        proof {
            self.lemma_links_alike(&mid, t);
        }
    }

    /// **The mark that the order names next**, if it fits: its page is on the GPU, `free` allows
    /// it, and it is of the kind that was asked for. Otherwise `None`.
    pub(super) fn next_of<F: Fn(u32) -> bool>(&mut self, asks: WhichPage, free: &F) -> (r: Option<
        (u32, StateOffload),
    >)
        requires
            old(self).has_host_cache && old(self).tables(),
            forall|p: u32|
                old(self).cached(0).contains_key(p as int) ==> #[trigger] free.requires((p,)),
        ensures
            *final(self) == (TieredMarks { order: final(self).order, ..*old(self) })
                && final(self).tables() && final(self).cached(0) == old(self).cached(0),
            r matches Some(g) ==> old(self).device_page(g.0 as int) is Some && match asks {
                WhichPage::Out | WhichPage::Begun => old(self).entries@[g.0 as int].host_page
                    == NONE,
                WhichPage::Off { copied } => old(self).entries@[g.0 as int].device_child_count == 0
                    && (copied ==> old(self).entries@[g.0 as int].host_page != NONE),
            },
    {
        // A value and no `let ghost`: this Verus loses a ghost local that a closure's contract
        // names (Verus issue 2981).
        let was: Ghost<Self> = Ghost(*self);
        let at = &self.entries;
        let tree = &self.tree;
        let may = |n: u32| -> (b: bool)
            requires
                was@.has_host_cache && was@.tables() && at@ == was@.entries@ && forall|p: u32|
                    was@.cached(0).contains_key(p as int) ==> #[trigger] free.requires((p,)),
            {
                if (n as usize) < at.len() && at[n as usize].used && at[n as usize].device_page
                    != NONE {
                    proof {
                        assert(was@.device_page(n as int) is Some);
                        was@.lemma_device_mark_cached(n as int);
                    }
                    free(at[n as usize].device_page)
                } else {
                    false
                }
            };
        let (named, recurrent_state) = match asks {
            WhichPage::Out => match self.order.next_out(&Seen { entries: at, tree }, &may) {
                Some((n, recurrent_state)) => (Some(n), recurrent_state),
                None => (None, StateOffload::NotOffloaded),
            },
            // No state is copied while a request still uses the page.
            WhichPage::Begun => (
                self.order.next_begun(&Seen { entries: at, tree }, &may),
                StateOffload::NotOffloaded,
            ),
            WhichPage::Off { copied } => (
                self.order.next_off(&Seen { entries: at, tree }, &may, copied),
                StateOffload::NotOffloaded,
            ),
        };
        proof {
            self.lemma_alike(&was@);
        }
        let n = named?;
        if n as usize >= self.entries.len() {
            return None;
        }
        let x = self.entries[n as usize];
        let fits = x.used && x.device_page != NONE && match asks {
            WhichPage::Out | WhichPage::Begun => x.host_page == NONE && !x.sent,
            WhichPage::Off { copied } => x.device_child_count == 0 && (!copied || x.host_page
                != NONE),
        };
        if !fits {
            return None;
        }
        proof {
            assert(was@.device_page(n as int) is Some);
            was@.lemma_device_mark_cached(n as int);
        }
        if free(x.device_page) {
            Some((n, recurrent_state))
        } else {
            None
        }
    }

    /// **Frees the copies of a token sequence on the GPU from the host's memory, while its pages
    /// stay**: the copy of mark `n`, and those of the marks before it up to where another token
    /// sequence on the GPU joins. The order decides which of these are freed with it.
    ///
    /// **A token sequence on the GPU frees only copies whose original is on the GPU. What is only
    /// in the host's memory is evicted with its whole token sequence or not at all.** `stays` tells
    /// for a step's number whether the GPU has the state after it. A mark whose copy has the only
    /// state keeps it, and its page's copy with it.
    pub(super) fn gives_copies<F: Fn(u64) -> bool>(
        &mut self,
        n: u32,
        stays: &F,
        Ghost(was): Ghost<Self>,
    )
        requires
            forall|s: u64| #[trigger] stays.requires((s,)),
            was.has_host_cache && was.tables() && was.used(n as int) && *old(self) == (TieredMarks {
                order: old(self).order,
                left: old(self).left,
                ..was
            }) && old(self).left@.len() == 0,
        ensures
            final(self).marks_removed_from(&was),
    {
        proof {
            reveal(crate::session::control::marks::marks_subset);
        }
        let ghost t = self.tree.cached(0);
        proof {
            was.lemma_links();
            self.lemma_links_alike(&was, t);
            assert forall|c: int|
                0 <= c < was.entries@.len() && (#[trigger] self.entries@[c]).used
                    && self.entries@[c].host_page != NONE implies self.entries@[c].host_page
                < self.mark_of_host_page@.len()
                && self.mark_of_host_page@[self.entries@[c].host_page as int] == c by {
                assert(was.matches_tree(c));
            }
        }
        proof {
            assert forall|x: int|
                0 <= x < was.entries@.len() && (
                #[trigger] self.entries@[x]).used implies self.entries@[x].device_page != NONE
                || self.entries@[x].host_page != NONE by {
                assert(was.matches_tree(x));
            }
        }
        let (mut c, mut most) = (n, self.entries.len());
        while most > 0 && (c as usize) < self.entries.len()
            invariant
                self.links(t) && t == was.tree.cached(0) && self.has_host_cache
                    && was.has_host_cache && was.tables() && self.tree == was.tree
                    && self.left@.len() == 0,
                self.entries@.len() == was.entries@.len() && self.mark_of_device_page@
                    == was.mark_of_device_page@ && self.mark_of_host_page@.len()
                    == was.mark_of_host_page@.len() && self.free@ == was.free@,
                forall|s: u64| #[trigger] stays.requires((s,)),
                forall|x: int|
                    0 <= x < was.entries@.len() ==> (#[trigger] self.entries@[x]) == (
                    MarkTableEntry {
                        host_page: self.entries@[x].host_page,
                        host_state: self.entries@[x].host_state,
                        sent: self.entries@[x].sent,
                        ..was.entries@[x]
                    }),
                forall|x: int|
                    0 <= x < was.entries@.len() && (#[trigger] self.entries@[x]).used
                        ==> self.entries@[x].device_page != NONE || self.entries@[x].host_page
                        != NONE,
                forall|x: int|
                    0 <= x < was.entries@.len() && (#[trigger] self.entries@[x]).used
                        && self.entries@[x].host_page != NONE ==> self.entries@[x].host_page
                        < self.mark_of_host_page@.len()
                        && self.mark_of_host_page@[self.entries@[x].host_page as int] == x,
            decreases most,
        {
            proof {
                reveal(crate::session::control::marks::marks_subset);
            }
            most -= 1;
            let x = self.entries[c as usize];
            if !x.used || x.device_page == NONE || x.host_page == NONE || (c != n
                && !self.order.gives_too(&Seen { entries: &self.entries, tree: &self.tree }, c)) {
                break;
            }
            if x.host_state != NONE && !stays(x.step) {
                let ghost there = *self;
                self.order.gave(&Seen { entries: &self.entries, tree: &self.tree }, c, true);
                proof {
                    self.lemma_links_alike(&there, t);
                }
                c = x.before;
                continue;
            }
            let ghost mid = *self;
            self.leave_host(c as usize, Ghost(t));
            let ghost bare = *self;
            self.entries[c as usize].sent = false;
            self.order.gave(&Seen { entries: &self.entries, tree: &self.tree }, c, false);
            proof {
                assert forall|y: int|
                    0 <= y < was.entries@.len() && (#[trigger] self.entries@[y]).used
                        && self.entries@[y].host_page != NONE implies self.entries@[y].host_page
                    < self.mark_of_host_page@.len()
                    && self.mark_of_host_page@[self.entries@[y].host_page as int] == y by {
                    assert(y != c && self.entries@[y] == mid.entries@[y]);
                    assert(mid.mark_of_host_page@[mid.entries@[y].host_page as int] == y
                        && mid.mark_of_host_page@[mid.entries@[c as int].host_page as int] == c);
                }
                self.lemma_links_sent(&bare, c as int, t);
            }
            c = x.before;
        }
        self.order.gave_all(&Seen { entries: &self.entries, tree: &self.tree }, n);
        proof {
            self.lemma_only_host_places_changed(&was);
            self.lemma_all_stay(&was);
        }
    }

    /// If the marks are on the GPU alike in two tables, the counts of the marks after each one are
    /// right in one if they are in the other.
    proof fn lemma_counts_alike(&self, bare: &Self)
        requires
            self.entries@.len() == bare.entries@.len() && forall|c: int| #[trigger] bare.counted(c),
            forall|x: int|
                0 <= x < bare.entries@.len() ==> {
                    let (a, b) = (#[trigger] self.entries@[x], bare.entries@[x]);
                    a.used == b.used && a.device_page == b.device_page && a.before == b.before
                        && a.device_child_count == b.device_child_count
                },
        ensures
            forall|c: int| #[trigger] self.counted(c),
    {
        assert forall|c: int| #[trigger] self.counted(c) by {
            reveal(TieredMarks::device_children);
            assert(bare.counted(c) && self.used(c) == bare.used(c));
            assert forall|x: int| 0 <= x < self.entries@.len() implies self.device_page(x)
                == bare.device_page(x) && self.before(x) == bare.before(x) by {
                assert(self.used(x) == bare.used(x));
            }
            assert(self.device_children(c) =~= bare.device_children(c));
        }
    }

    /// After mark `n` gives up its place in the host's memory, `links` still holds.
    proof fn lemma_links_left(&self, was: &Self, n: int, t: CachedPages)
        requires
            was.links(t) && was.used(n) && self.entries@ == was.entries@.update(
                n,
                MarkTableEntry { host_page: NONE, host_state: NONE, ..was.entries@[n] },
            ),
            self.tree == was.tree && self.has_host_cache == was.has_host_cache && self.free
                == was.free && self.mark_of_device_page == was.mark_of_device_page,
            self.mark_of_host_page@ == (if was.entries@[n].host_page != NONE {
                was.mark_of_host_page@.update(was.entries@[n].host_page as int, NONE)
            } else {
                was.mark_of_host_page@
            }),
        ensures
            self.links(t),
    {
        assert(was.holds(n, t));
        assert forall|c: int| #[trigger]
            self.used(c) == was.used(c) && self.device_page(c) == was.device_page(c) && self.before(
                c,
            ) == was.before(c) by {}
        assert forall|c: int| #[trigger] self.holds(c, t) by {
            assert(was.holds(c, t) && self.used(c) == was.used(c));
        }
        assert forall|q: int|
            0 <= q < self.mark_of_device_page@.len() implies #[trigger] self.whose(q) by {
            assert(was.whose(q));
            assert(self.used(was.mark_of_device_page@[q] as int) == was.used(
                was.mark_of_device_page@[q] as int,
            ));
        }
        self.lemma_counts_alike(was);
        assert forall|i: int| 0 <= i < self.free@.len() implies #[trigger] self.free@[i]
            < self.entries@.len() && !self.entries@[self.free@[i] as int].used by {
            assert(!was.entries@[was.free@[i] as int].used);
        }
    }

    /// `links` does not depend on whether a mark was handed out for a copy.
    proof fn lemma_links_sent(&self, bare: &Self, n: int, t: CachedPages)
        requires
            bare.links(t) && 0 <= n < bare.entries@.len() && self.entries@ == bare.entries@.update(
                n,
                MarkTableEntry { sent: false, ..bare.entries@[n] },
            ),
            self.tree == bare.tree && self.has_host_cache == bare.has_host_cache && self.free
                == bare.free && self.mark_of_device_page == bare.mark_of_device_page
                && self.mark_of_host_page == bare.mark_of_host_page,
        ensures
            self.links(t),
    {
        assert forall|c: int| #[trigger]
            self.used(c) == bare.used(c) && self.device_page(c) == bare.device_page(c)
                && self.before(c) == bare.before(c) by {}
        assert forall|c: int| #[trigger] self.holds(c, t) by {
            assert(bare.holds(c, t) && self.used(c) == bare.used(c));
        }
        assert forall|q: int|
            0 <= q < self.mark_of_device_page@.len() implies #[trigger] self.whose(q) by {
            assert(bare.whose(q));
            assert(self.used(bare.mark_of_device_page@[q] as int) == bare.used(
                bare.mark_of_device_page@[q] as int,
            ));
        }
        self.lemma_counts_alike(bare);
        assert forall|i: int| 0 <= i < self.free@.len() implies #[trigger] self.free@[i]
            < self.entries@.len() && !self.entries@[self.free@[i] as int].used by {
            assert(!bare.entries@[bare.free@[i] as int].used);
        }
    }

    /// Evicts mark `n` from the host's memory, if it is there.
    pub(super) fn leave_host(&mut self, n: usize, Ghost(t): Ghost<CachedPages>)
        requires
            old(self).links(t) && old(self).used(n as int),
        ensures
            final(self).links(t) && final(self).used(n as int) && final(self).device_page(n as int)
                == old(self).device_page(n as int) && final(self).entries@[n as int].host_page
                == NONE,
            final(self).tree == old(self).tree && final(self).has_host_cache == old(
                self,
            ).has_host_cache && final(self).free == old(self).free && final(self).left == old(
                self,
            ).left && final(self).mark_of_device_page == old(self).mark_of_device_page,
            final(self).entries@ == old(self).entries@.update(
                n as int,
                MarkTableEntry {
                    host_page: NONE,
                    host_state: NONE,
                    ..old(self).entries@[n as int]
                },
            ),
            final(self).mark_of_host_page@ == (if old(self).entries@[n as int].host_page != NONE {
                old(self).mark_of_host_page@.update(
                    old(self).entries@[n as int].host_page as int,
                    NONE,
                )
            } else {
                old(self).mark_of_host_page@
            }),
    {
        let ghost was = *self;
        proof {
            assert(was.holds(n as int, t));
        }
        let (host_page, host_state) = (self.entries[n].host_page, self.entries[n].host_state);
        if host_page != NONE {
            self.mark_of_host_page[host_page as usize] = NONE;
            self.host_evictions.push(
                HostCachePlaces {
                    page: host_page,
                    recurrent_state: if host_state == NONE {
                        None
                    } else {
                        Some(host_state)
                    },
                    window: None,
                },
            );
        }
        self.evict_window_page(n as u32);
        self.entries[n].host_page = NONE;
        self.entries[n].host_state = NONE;
        self.both.update_evictability(self.entries.as_slice(), n as u32);
        proof {
            assert(self.entries@ =~= was.entries@.update(
                n as int,
                MarkTableEntry { host_page: NONE, host_state: NONE, ..was.entries@[n as int] },
            ));
            self.lemma_links_left(&was, n as int, t);
        }
    }

    /// Removes from the tables the marks that the tree has just evicted, with their places on the
    /// device and in the host cache.
    pub(super) fn drain(&mut self, Ghost(was): Ghost<Self>)
        requires
            old(self).has_host_cache && was.has_host_cache && was.tables() && old(
                self,
            ).tree.marks_removed_from(&was.tree) && old(self).tree.stores_per_mark() == 1,
            old(self).entries@ == was.entries@ && old(self).mark_of_device_page@
                == was.mark_of_device_page@ && old(self).mark_of_host_page@
                == was.mark_of_host_page@ && old(self).free@ == was.free@ && old(self).left@.len()
                == 0,
        ensures
            final(self).marks_removed_from(&was) && final(self).tree == old(self).tree
                && final(self).has_host_cache && final(self).tables(),
            forall|c: int| #[trigger] final(self).used(c) ==> final(self).stayed(&was, c),
    {
        proof {
            reveal(crate::session::control::marks::marks_subset);
        }
        let mut gone: Vec<EvictedPage> = Vec::new();
        self.tree.gone(0, &mut gone, Ghost(was.tree));
        let ghost (t0, t1, g) = (was.tree.cached(0), self.tree.cached(0), gone@);
        // The mark of each entry of `left`.
        let ghost mut of: Seq<int> = Seq::empty();
        proof {
            was.lemma_links();
            self.lemma_links_alike(&was, t0);
            reveal(cache_after_eviction);
            reveal(is_subset_unchanged);
            reveal(is_evicted);
        }
        let mut i: usize = 0;
        while i < gone.len()
            invariant
                i <= gone@.len() && gone@ == g && self.has_host_cache && self.tree == old(self).tree
                    && was.tables() && was.links(t0) && t0 == was.tree.cached(0),
                self.links(less(t0, g, i as int)) && self.entries@.len() == was.entries@.len()
                    && self.mark_of_device_page@.len() == was.mark_of_device_page@.len(),
                forall|a: int| 0 <= a < g.len() ==> t0.contains_key((#[trigger] g[a]).page as int),
                forall|a: int, b: int|
                    0 <= a < b < g.len() ==> (#[trigger] g[a]).page != (#[trigger] g[b]).page,
                forall|c: int| #[trigger] self.used(c) ==> self.stayed(&was, c),
                self.left_of(&was, of, g, i as int),
            decreases gone@.len() - i,
        {
            proof {
                reveal(crate::session::control::marks::marks_subset);
            }
            let n = gone[i].page as usize;
            let ghost (t, before) = (less(t0, g, i as int), *self);
            proof {
                lemma_less(t0, g, i as int);
                assert(t.contains_key(g[i as int].page as int));
                assert(self.holds(n as int, t));
                assert(self.stayed(&was, n as int));
            }
            self.leave_card(n, Ghost(t));
            let ghost mid = *self;
            self.leave_host(n, Ghost(t));
            let ghost bare = *self;
            let ahead = self.entries[n].before;
            self.entries[n] = nobody();
            self.order.gone(&Seen { entries: &self.entries, tree: &self.tree }, n as u32, ahead);
            self.free.push(n as u32);
            proof {
                self.lemma_forgotten(&bare, n as int, t);
                assert(less(t0, g, i + 1) == t.remove(n as int));
                assert forall|c: int| #[trigger] self.used(c) implies self.stayed(&was, c) by {
                    assert(c != n && before.used(c));
                    assert(before.stayed(&was, c));
                    assert(mid.entries@[c].used == before.entries@[c].used);
                }
                assert(before.evicted_from_gpu(n as int, was.device_page(n as int)->0)
                    == was.evicted_from_gpu(n as int, was.device_page(n as int)->0));
                assert(self.left@ == mid.left@);
                self.lemma_left_more(&before, &was, of, g, i as int);
                if was.device_page(n as int) is Some {
                    of = of.push(n as int);
                }
            }
            i += 1;
        }
        proof {
            lemma_less(t0, g, g.len() as int);
            let t = less(t0, g, g.len() as int);
            assert(t =~= t1) by {
                assert forall|c: int| t.contains_key(c) == t1.contains_key(c) by {}
            }
            self.lemma_drained(&was, of, g);
        }
    }

    /// After one more mark of `g` is removed, `left` has its page too if it was on the GPU.
    pub(super) proof fn lemma_left_more(
        &self,
        before: &Self,
        was: &Self,
        of: Seq<int>,
        g: Seq<EvictedPage>,
        i: int,
    )
        requires
            before.left_of(was, of, g, i) && 0 <= i < g.len() && was.used(g[i].page as int),
            forall|a: int, b: int|
                0 <= a < b < g.len() ==> (#[trigger] g[a]).page != (#[trigger] g[b]).page,
            self.left@ == match was.device_page(g[i].page as int) {
                Some(p) => before.left@.push(was.evicted_from_gpu(g[i].page as int, p)),
                None => before.left@,
            },
        ensures
            self.left_of(
                was,
                if was.device_page(g[i].page as int) is Some {
                    of.push(g[i].page as int)
                } else {
                    of
                },
                g,
                i + 1,
            ),
    {
        let n = g[i].page as int;
        let of2 = if was.device_page(n) is Some {
            of.push(n)
        } else {
            of
        };
        assert forall|k: int| 0 <= k < of2.len() implies was.used(#[trigger] of2[k])
            && was.device_page(of2[k]) is Some && self.left@[k] == was.evicted_from_gpu(
            of2[k],
            was.device_page(of2[k])->0,
        ) && exists|j: int| 0 <= j < i + 1 && (#[trigger] g[j]).page == of2[k] by {
            if k < of.len() {
                assert(of2[k] == of[k] && self.left@[k] == before.left@[k]);
                let j = choose|j: int| 0 <= j < i && (#[trigger] g[j]).page == of[k];
                assert(g[j].page == of2[k]);
            } else {
                assert(g[i].page == of2[k]);
            }
        }
        assert forall|j: int|
            0 <= j < i + 1 && was.device_page(
                (#[trigger] g[j]).page as int,
            ) is Some implies of2.contains(g[j].page as int) by {
            if j < i {
                let k = of.index_of(g[j].page as int);
                assert(of2[k] == of[k]);
            } else {
                assert(of2[of.len() as int] == n);
            }
        }
        assert forall|a: int, b: int|
            0 <= a < of2.len() && 0 <= b < of2.len() && a != b implies of2[a] != of2[b] by {
            if a == of.len() || b == of.len() {
                let k = if a == of.len() {
                    b
                } else {
                    a
                };
                assert(of2[k] == of[k]);
                let j = choose|j: int| 0 <= j < i && (#[trigger] g[j]).page == of[k];
                assert(g[j].page != g[i].page);
            }
        }
    }

    /// **After all are removed**, the marks on the device are still closed under the mark before
    /// each, since the tree keeps no mark without the one before it, and `left` has exactly what
    /// was evicted from the GPU.
    pub(super) proof fn lemma_drained(&self, was: &Self, of: Seq<int>, g: Seq<EvictedPage>)
        requires
            self.has_host_cache && was.has_host_cache && was.tables()
                && self.tree.marks_removed_from(&was.tree) && self.tree.stores_per_mark() == 1,
            cache_after_eviction(was.tree.cached(0), self.tree.cached(0), g) && self.links(
                self.tree.cached(0),
            ) && self.entries@.len() == was.entries@.len(),
            forall|c: int| #[trigger] self.used(c) ==> self.stayed(was, c),
            self.left_of(was, of, g, g.len() as int),
            self.mark_of_device_page@.len() == was.mark_of_device_page@.len(),
        ensures
            self.marks_removed_from(was) && self.tables(),
    {
        reveal(crate::session::control::marks::marks_subset);
        let (t0, t1) = (was.tree.cached(0), self.tree.cached(0));
        reveal(cache_after_eviction);
        reveal(rooted);
        reveal(is_subset_unchanged);
        reveal(is_evicted);
        self.tree.lemma_left(&was.tree);
        was.lemma_links();
        assert forall|c: int| #[trigger] self.fronts(c) by {
            assert(self.holds(c, t1) && was.fronts(c));
            if self.used(c) {
                assert(self.stayed(was, c));
            }
            if self.used(c) && self.before(c) is Some {
                let b = self.before(c)->0;
                assert(self.stayed(was, c));
                assert(t1.contains_key(c) && t1.contains_key(b));
                assert(self.holds(b, t1));
                assert(self.stayed(was, b));
            }
        }
        assert forall|c: int| #[trigger] self.named(c) by {
            if self.tree.marks_by_page().contains_key(c) {
                assert(self.tree.marks_by_page()[c] == was.tree.marks_by_page()[c] && was.named(c));
                Self::lemma_tree(self.tree, c);
                assert(self.holds(c, t1));
                assert(self.stayed(was, c));
                if self.before(c) is Some {
                    assert(self.tree.marks_by_page()[self.before(c)->0]
                        == was.tree.marks_by_page()[self.before(c)->0]);
                }
            }
        }
        assert forall|c: int| #[trigger] self.used(c) implies was.used(c) && self.entries@[c].step
            == was.entries@[c].step by {
            assert(self.stayed(was, c));
        }
        self.lemma_apart(was);
        self.lemma_linked();
        assert forall|p: int| #[trigger]
            self.marks_by_page().contains_key(p) implies was.marks_by_page().contains_key(p)
            && self.marks_by_page()[p] == was.marks_by_page()[p] by {
            self.lemma_device_page_has_mark(p);
            let c = self.mark_of_device_page@[p] as int;
            assert(self.stayed(was, c));
            was.lemma_device_mark_cached(c);
            self.lemma_device_mark_cached(c);
            self.lemma_before(c);
            if self.before(c) is Some {
                assert(self.stayed(was, self.before(c)->0));
            }
        }
        let (a, b) = (was.cached(0), self.cached(0));
        assert forall|p: int| #[trigger] b.contains_key(p) implies a.contains_key(p) && b[p] == a[p]
            && was.mark_of_device_page@[p] == self.mark_of_device_page@[p] && (
        b[p].parent_page matches Some(q) ==> b.contains_key(q)) by {
            self.lemma_device_page_has_mark(p);
            let c = self.mark_of_device_page@[p] as int;
            assert(self.stayed(was, c));
            was.lemma_device_mark_cached(c);
            self.lemma_device_mark_cached(c);
            self.lemma_before(c);
            assert(self.matches_tree(c));
            if self.before(c) is Some {
                let x = self.before(c)->0;
                assert(self.stayed(was, x));
                self.lemma_device_mark_cached(x);
            }
        }
        assert forall|k: int| 0 <= k < self.left@.len() implies eviction_entry_ok(
            a,
            #[trigger] self.left@[k],
        ) && !b.contains_key(self.left@[k].page as int) by {
            let c = of[k];
            was.lemma_device_mark_cached(c);
            assert(was.matches_tree(c));
            if b.contains_key(self.left@[k].page as int) {
                self.lemma_device_page_has_mark(self.left@[k].page as int);
                assert(self.holds(c, t1));
                let j = choose|j: int| 0 <= j < g.len() && (#[trigger] g[j]).page == c;
                assert(!t1.contains_key(g[j].page as int));
            }
        }
        assert forall|i: int, j: int| 0 <= i < j < self.left@.len() implies (
        #[trigger] self.left@[i]).page != (#[trigger] self.left@[j]).page by {
            assert(of[i] != of[j]);
            assert(was.matches_tree(of[i]) && was.matches_tree(of[j]));
        }
        assert forall|p: int| #[trigger] a.contains_key(p) && !b.contains_key(p) implies is_evicted(
            self.left@,
            p,
        ) by {
            was.lemma_device_page_has_mark(p);
            let c = was.mark_of_device_page@[p] as int;
            assert(self.holds(c, t1));
            if self.used(c) {
                assert(self.stayed(was, c));
                self.lemma_device_mark_cached(c);
            }
            assert(is_evicted(g, c));
            let j = choose|j: int| 0 <= j < g.len() && (#[trigger] g[j]).page == c;
            assert(of.contains(g[j].page as int));
            let k = of.index_of(c);
            assert(self.left@[k].page == p);
        }
    }

    /// Evicts from the GPU the last page of a token sequence that has a copy in the host's memory.
    /// `false`: there is none that `free` allows.
    pub(super) fn evict_offloaded_end<F: Fn(u32) -> bool>(&mut self, free: &F) -> (ok: bool)
        requires
            old(self).has_host_cache && old(self).tables() && old(self).left@.len() == 0,
            forall|p: u32|
                old(self).cached(0).contains_key(p as int) ==> #[trigger] free.requires((p,)),
        ensures
            final(self).has_host_cache && final(self).tree == old(self).tree,
            ok ==> final(self).marks_removed_from(old(self)),
            !ok ==> *final(self) == (TieredMarks { order: final(self).order, ..*old(self) })
                && final(self).tables() && final(self).cached(0) == old(self).cached(0),
    {
        proof {
            reveal(crate::session::control::marks::marks_subset);
        }
        let ghost (was, t) = (*self, self.tree.cached(0));
        proof {
            was.lemma_links();
        }
        let Some((n, _)) = self.next_of(WhichPage::Off { copied: true }, free) else {
            return false;
        };
        proof {
            was.lemma_device_mark_cached(n as int);
            assert(was.matches_tree(n as int));
            self.lemma_links_alike(&was, t);
        }
        let ghost before = *self;
        // The page before it is now the end of the token sequence on the GPU, and is next.
        self.leave_card(n as usize, Ghost(t));
        proof {
            assert(before.evicted_from_gpu(n as int, was.device_page(n as int)->0)
                == was.evicted_from_gpu(n as int, was.device_page(n as int)->0));
            assert(self.left@ =~= seq![
                was.evicted_from_gpu(n as int, was.device_page(n as int)->0),
            ]);
            assert(was.counted(n as int));
            self.lemma_rested(&was, n as int);
        }
        true
    }

    /// Evicts mark `n` and all marks after it, from the device and from the host cache.
    pub(super) fn evict_with_descendants(&mut self, n: u32, Ghost(was): Ghost<Self>)
        requires
            n < was.entries@.len() && was.has_host_cache && was.tables() && was.tree.evicted_count()
                == 0 && *old(self) == (TieredMarks {
                order: old(self).order,
                left: old(self).left,
                ..was
            }) && old(self).left@.len() == 0,
        ensures
            final(self).marks_removed_from(&was),
    {
        proof {
            reveal(crate::session::control::marks::marks_subset);
        }
        if !self.tree.remove_leaf_mark(n) {
            // Some marks follow it. The whole tree is searched for them, once for a token sequence
            // that was partly copied.
            let one = [n];
            self.tree.invalidate(&one);
        }
        proof {
            self.tree.lemma_left(&was.tree);
        }
        self.drain(Ghost(was));
    }

    /// If only the order changed, nothing was evicted.
    pub(super) proof fn lemma_none_left(&self, was: &Self)
        requires
            was.has_host_cache && was.tables() && *self == (TieredMarks {
                order: self.order,
                left: self.left,
                ..*was
            }) && self.left@.len() == 0,
        ensures
            self.marks_removed_from(was),
    {
        reveal(crate::session::control::marks::marks_subset);
        self.lemma_alike(was);
        self.lemma_all_stay(was);
    }

    /// If the coordinator reads the same as before, nothing was evicted.
    pub(super) proof fn lemma_all_stay(&self, was: &Self)
        requires
            was.has_host_cache && was.tables() && self.has_host_cache && self.tables() && self.run()
                == was.run() && self.page_token_bytes() == was.page_token_bytes()
                && self.left@.len() == 0,
            self.cached(0) == was.cached(0) && self.tree == was.tree && self.marks_by_page()
                == was.marks_by_page(),
        ensures
            self.marks_removed_from(was),
    {
        reveal(crate::session::control::marks::marks_subset);
        reveal(cache_after_eviction);
        reveal(rooted);
        reveal(is_subset_unchanged);
        reveal(is_evicted);
        self.tree.lemma_same_self();
        self.tree.lemma_same(&was.tree);
        assert forall|p: int| #[trigger] self.cached(0).contains_key(p) implies (self.cached(
            0,
        )[p].parent_page matches Some(q) ==> self.cached(0).contains_key(q)) by {
            self.lemma_device_page_has_mark(p);
            let c = self.mark_of_device_page@[p] as int;
            self.lemma_device_mark_cached(c);
            assert(self.matches_tree(c));
            if self.before(c) is Some {
                self.lemma_device_mark_cached(self.before(c)->0);
            }
        }
    }

    /// **After a mark with no mark on the device after it is evicted from the device but stays in
    /// the tree**, the marks on the device are still closed under the mark before each, and the
    /// coordinator reads one end fewer.
    pub(super) proof fn lemma_rested(&self, was: &Self, n: int)
        requires
            self.has_host_cache && was.has_host_cache && was.tables() && self.tree == was.tree
                && self.links(was.tree.cached(0)) && self.same_except_evicted_mark(was, n)
                && self.device_page(n) is None,
            was.device_page(n) is Some && was.entries@[n].host_page != NONE && was.device_children(
                n,
            ).len() == 0 && self.left@ == seq![was.evicted_from_gpu(n, was.device_page(n)->0)],
        ensures
            self.marks_removed_from(was),
    {
        reveal(crate::session::control::marks::marks_subset);
        let (t, p) = (was.tree.cached(0), was.device_page(n)->0);
        reveal(cache_after_eviction);
        reveal(rooted);
        reveal(is_subset_unchanged);
        reveal(is_evicted);
        was.lemma_links();
        assert forall|c: int| #[trigger]
            self.used(c) == was.used(c) && (0 <= c < was.entries@.len() ==> self.before(c)
                == was.before(c)) && (c != n ==> self.device_page(c) == was.device_page(c)) by {
            if 0 <= c < was.entries@.len() {
                assert(self.entries@[c].used == was.entries@[c].used);
            }
        }
        assert forall|c: int| self.device_page(c) is Some implies self.before(c) != Some(n) by {
            assert(self.used(c) == was.used(c));
            if self.before(c) == Some(n) {
                reveal(TieredMarks::device_children);
                vstd::set_lib::lemma_int_range(0, was.entries@.len() as int);
                assert(was.device_children(n).contains(c));
                assert(was.device_children(n) =~= Set::empty());
            }
        }
        assert forall|c: int| #[trigger] self.fronts(c) by {
            assert(was.fronts(c) && self.used(c) == was.used(c));
            if self.device_page(c) is Some && self.before(c) is Some {
                assert(self.used(self.before(c)->0) == was.used(self.before(c)->0));
            }
        }
        assert forall|c: int| #[trigger] self.named(c) by {
            assert(was.named(c));
            if was.tree.marks_by_page().contains_key(c) {
                was.lemma_mark(c);
                assert(self.entries@[c].step == was.entries@[c].step && self.entries@[c].place
                    == was.entries@[c].place && self.before(c) == was.before(c));
            }
        }
        assert forall|c: int| #[trigger] self.used(c) implies was.used(c) && self.entries@[c].step
            == was.entries@[c].step by {}
        self.lemma_apart(was);
        self.lemma_linked();
        self.tree.lemma_same_self();
        self.tree.lemma_same(&was.tree);
        let (a, b) = (was.cached(0), self.cached(0));
        was.lemma_device_mark_cached(n);
        assert forall|q: int| #[trigger] b.contains_key(q) implies q != p && a.contains_key(q)
            && b[q] == a[q] && (b[q].parent_page matches Some(x) ==> b.contains_key(x)) by {
            self.lemma_device_page_has_mark(q);
            let c = self.mark_of_device_page@[q] as int;
            assert(self.used(c) == was.used(c));
            was.lemma_device_mark_cached(c);
            self.lemma_device_mark_cached(c);
            self.lemma_before(c);
            assert(self.matches_tree(c) && was.matches_tree(c));
            assert(self.entries@[c].recurrent_state == was.entries@[c].recurrent_state
                && self.entries@[c].step == was.entries@[c].step);
            if self.before(c) is Some {
                let x = self.before(c)->0;
                assert(self.used(x) == was.used(x));
                self.lemma_device_mark_cached(x);
            }
        }
        assert forall|q: int| #[trigger]
            self.marks_by_page().contains_key(q) implies was.marks_by_page().contains_key(q)
            && self.marks_by_page()[q] == was.marks_by_page()[q] by {
            self.lemma_device_page_has_mark(q);
            let c = self.mark_of_device_page@[q] as int;
            assert(self.used(c) == was.used(c));
            self.lemma_device_mark_cached(c);
            was.lemma_device_mark_cached(c);
            self.lemma_before(c);
            assert(self.matches_tree(c) && self.entries@[c].recurrent_state
                == was.entries@[c].recurrent_state);
        }
        assert(eviction_entry_ok(a, self.left@[0]) && self.left@[0].page == p);
        assert forall|q: int| #[trigger] a.contains_key(q) && !b.contains_key(q) implies is_evicted(
            self.left@,
            q,
        ) by {
            was.lemma_device_page_has_mark(q);
            let c = was.mark_of_device_page@[q] as int;
            assert(self.used(c) == was.used(c));
            if c != n {
                self.lemma_device_mark_cached(c);
            }
            assert(self.left@[0].page == q);
        }
    }

    /// **If only the places in the host cache changed, and which marks were handed out**, the
    /// coordinator reads the same as before.
    pub(super) proof fn lemma_only_host_places_changed(&self, was: &Self)
        requires
            was.has_host_cache && self.has_host_cache && was.tables() && self.tree == was.tree
                && self.entries@.len() == was.entries@.len() && self.mark_of_device_page@
                == was.mark_of_device_page@ && self.mark_of_host_page@.len()
                == was.mark_of_host_page@.len() && self.free@ == was.free@,
            forall|c: int|
                0 <= c < was.entries@.len() ==> (#[trigger] self.entries@[c]) == (MarkTableEntry {
                    host_page: self.entries@[c].host_page,
                    host_state: self.entries@[c].host_state,
                    sent: self.entries@[c].sent,
                    ..was.entries@[c]
                }),
            forall|c: int|
                0 <= c < was.entries@.len() && (#[trigger] self.entries@[c]).used
                    && self.entries@[c].host_page != NONE ==> self.entries@[c].host_page
                    < self.mark_of_host_page@.len()
                    && self.mark_of_host_page@[self.entries@[c].host_page as int] == c,
            forall|c: int|
                0 <= c < was.entries@.len() && (#[trigger] self.entries@[c]).used
                    ==> self.entries@[c].device_page != NONE || self.entries@[c].host_page != NONE,
        ensures
            self.inv() && self.stores_per_mark() == was.stores_per_mark() && self.page_token_bytes()
                == was.page_token_bytes() && self.run() == was.run() && self.evicted_count()
                == was.evicted_count(),
            self.tables() && self.cached(0) == was.cached(0) && self.marks_by_page()
                == was.marks_by_page(),
            self.same(was),
    {
        let t = self.tree.cached(0);
        self.tree.lemma_same_self();
        was.lemma_links();
        assert forall|c: int| #[trigger]
            self.used(c) == was.used(c) && self.device_page(c) == was.device_page(c) && (0 <= c
                < was.entries@.len() ==> self.before(c) == was.before(c)) by {
            if 0 <= c < was.entries@.len() {
                assert(self.entries@[c].used == was.entries@[c].used);
            }
        }
        assert forall|c: int| #[trigger] self.holds(c, t) by {
            assert(was.holds(c, t) && self.used(c) == was.used(c));
        }
        assert forall|q: int|
            0 <= q < self.mark_of_device_page@.len() implies #[trigger] self.whose(q) by {
            assert(was.whose(q));
            assert(self.used(was.mark_of_device_page@[q] as int) == was.used(
                was.mark_of_device_page@[q] as int,
            ));
        }
        assert forall|c: int| #[trigger] self.counted(c) by {
            reveal(TieredMarks::device_children);
            assert(was.counted(c) && self.used(c) == was.used(c));
            vstd::set_lib::lemma_int_range(0, self.entries@.len() as int);
            assert forall|x: int| 0 <= x < self.entries@.len() implies self.device_page(x)
                == was.device_page(x) && self.before(x) == was.before(x) by {
                assert(self.used(x) == was.used(x));
            }
            assert(self.device_children(c) =~= was.device_children(c));
        }
        assert forall|i: int| 0 <= i < self.free@.len() implies #[trigger] self.free@[i]
            < self.entries@.len() && !self.entries@[self.free@[i] as int].used by {
            assert(!was.entries@[was.free@[i] as int].used);
        }
        assert forall|c: int| #[trigger] self.fronts(c) by {
            assert(was.fronts(c) && self.used(c) == was.used(c));
            if self.device_page(c) is Some && self.before(c) is Some {
                assert(self.used(self.before(c)->0) == was.used(self.before(c)->0));
            }
        }
        assert forall|c: int| #[trigger] self.named(c) by {
            assert(was.named(c));
            if was.tree.marks_by_page().contains_key(c) {
                was.lemma_mark(c);
                assert(self.entries@[c].step == was.entries@[c].step && self.entries@[c].place
                    == was.entries@[c].place && self.before(c) == was.before(c));
            }
        }
        assert forall|c: int| #[trigger] self.used(c) implies was.used(c) && self.entries@[c].step
            == was.entries@[c].step by {}
        self.lemma_apart(was);
        self.lemma_linked();
        assert forall|q: int| #[trigger] was.cached(0).contains_key(q) implies self.cached(
            0,
        ).contains_key(q) && self.cached(0)[q] == was.cached(0)[q] && self.marks_by_page()[q]
            == was.marks_by_page()[q] by {
            was.lemma_device_page_has_mark(q);
            let c = was.mark_of_device_page@[q] as int;
            was.lemma_before(c);
            assert(self.used(c) == was.used(c) && self.entries@[c].recurrent_state
                == was.entries@[c].recurrent_state);
            if was.before(c) is Some {
                assert(self.used(was.before(c)->0) == was.used(was.before(c)->0));
            }
        }
        assert(self.cached(0) =~= was.cached(0));
        assert forall|q: int|
            was.marks_by_page().contains_key(q) == was.cached(0).contains_key(q)
                && self.marks_by_page().contains_key(q) == self.cached(0).contains_key(q) by {}
        assert(self.marks_by_page() =~= was.marks_by_page());
    }

    /// If the tree has the same marks, the tables are still valid for it.
    pub(super) proof fn lemma_alike(&self, was: &Self)
        requires
            was.tables() && self.tree.inv() && self.tree.stores_per_mark()
                == was.tree.stores_per_mark() && self.tree.page_token_bytes()
                == was.tree.page_token_bytes() && self.tree.cached(0) == was.tree.cached(0),
            self.tree.marks_by_page() == was.tree.marks_by_page(),
            self.entries@ == was.entries@ && self.mark_of_device_page@ == was.mark_of_device_page@
                && self.mark_of_host_page@ == was.mark_of_host_page@ && self.free@ == was.free@,
        ensures
            self.tables(),
            self.has_host_cache == was.has_host_cache ==> self.marks_by_page()
                == was.marks_by_page(),
            self.has_host_cache == was.has_host_cache && self.has_host_cache ==> self.cached(0)
                == was.cached(0),
    {
        was.lemma_links();
        self.lemma_links_alike(was, self.tree.cached(0));
        assert forall|n: int| #[trigger] self.fronts(n) by {
            assert(was.fronts(n));
        }
        assert forall|c: int| #[trigger] self.named(c) by {
            assert(was.named(c));
            if was.tree.marks_by_page().contains_key(c) {
                was.lemma_mark(c);
                assert(self.entries@[c].step == was.entries@[c].step && self.entries@[c].place
                    == was.entries@[c].place && self.before(c) == was.before(c));
            }
        }
        assert forall|c: int| #[trigger] self.used(c) implies was.used(c) && self.entries@[c].step
            == was.entries@[c].step by {}
        self.lemma_apart(was);
        self.lemma_linked();
        if self.has_host_cache && was.has_host_cache {
            assert(self.cached(0) =~= was.cached(0));
            assert(self.marks_by_page() =~= was.marks_by_page());
        }
    }
}

} // verus!
