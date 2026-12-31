//! **The table's calls for copies**: what to offload next, what was offloaded, and what was
//! restored to the GPU.
use super::*;

verus! {

/// The entries after mark `n` was placed on the GPU at `page`.
#[verifier::opaque]
spec fn on_card(at: Seq<MarkTableEntry>, n: int, page: u32) -> Seq<MarkTableEntry> {
    let (one, b) = (at.update(n, MarkTableEntry { device_page: page, ..at[n] }), at[n].before);
    if b == NONE {
        one
    } else {
        one.update(
            b as int,
            MarkTableEntry {
                device_child_count: (one[b as int].device_child_count + 1) as u32,
                ..one[b as int]
            },
        )
    }
}

/// Updates the entries to `on_card`.
fn write_device_entry(at: &mut Vec<MarkTableEntry>, n: usize, page: u32)
    requires
        n < old(at)@.len(),
        old(at)@[n as int].before != NONE ==> old(at)@[n as int].before < old(at)@.len() && old(
            at,
        )@[n as int].before != n && old(at)@[old(at)@[n as int].before as int].device_child_count
            < NONE,
    ensures
        final(at)@ == on_card(old(at)@, n as int, page) && final(at)@.len() == old(at)@.len(),
{
    proof {
        reveal(on_card);
    }
    let x = at[n];
    at.set(n, MarkTableEntry { device_page: page, ..x });
    if x.before != NONE {
        let b = at[x.before as usize];
        at.set(
            x.before as usize,
            MarkTableEntry { device_child_count: b.device_child_count + 1, ..b },
        );
    }
}

/// Entry `c` of `on_card`.
proof fn lemma_on_card(at: Seq<MarkTableEntry>, n: int, page: u32, c: int)
    requires
        0 <= n < at.len() && 0 <= c < at.len() && (at[n].before != NONE ==> at[n].before
            < at.len()),
    ensures
        on_card(at, n, page).len() == at.len(),
        on_card(at, n, page)[c] == (MarkTableEntry {
            device_page: if c == n {
                page
            } else {
                at[c].device_page
            },
            device_child_count: if at[n].before != NONE && at[n].before == c {
                (at[c].device_child_count + 1) as u32
            } else {
                at[c].device_child_count
            },
            ..at[c]
        }),
{
    reveal(on_card);
}

impl<C: PrefixMarks> TieredMarks<C> {
    /// Whether the table has a host cache.
    pub fn can_offload(&self) -> (b: bool)
        ensures
            b == self.has_host_cache(),
    {
        self.has_host_cache
    }

    /// **The chain of a mark extends that of the mark before it**, whose tokens are its own without
    /// the last page.
    pub proof fn lemma_joins(&self, of: MarkId, w: Seq<u8>)
        requires
            self.inv() && self.has_host_cache() && self.mark_has_token_ids(of, w) && w.len()
                > self.page_token_bytes(),
        ensures
            self.fact_before(of) matches Some(f) && self.kept(f) && f.token_ids == Some(
                w.subrange(0, w.len() - self.page_token_bytes()),
            ) && f.chain.is_prefix_of(self.fact_of(of).chain),
    {
        let n = of.mark as int;
        self.lemma_there(n);
        self.tree.lemma_end(n);
        self.tree.lemma_end(self.before(n)->0);
    }

    /// A mark whose number and step both match is kept, with that step.
    pub proof fn lemma_marks_kept(&self, of: MarkId)
        requires
            self.inv() && self.is_mark(of),
        ensures
            self.kept(self.fact_of(of)) && self.fact_of(of).step == Some(StepId(of.step as nat))
                && self.fact_of(of).token_ids is Some,
    {
        self.lemma_there(of.mark as int);
    }

    /// **A mark that can be restored is shown at no page, and no mark that is shown has its step**,
    /// since two marks have different steps whatever their tokens are. So no page of the GPU has
    /// the state after it.
    pub proof fn lemma_restorable_not_cached(&self, of: MarkId, page: CachedPageId)
        requires
            self.inv() && self.can_restore(of, page),
        ensures
            forall|p: int| #[trigger]
                self.marks_by_page().contains_key(p) ==> self.marks_by_page()[p].fact.step != Some(
                    StepId(of.step as nat),
                ),
            forall|p: int| #[trigger]
                self.cached(0).contains_key(p) ==> self.cached(0)[p].state_step != Some(
                    of.step as nat,
                ),
    {
        let n = of.mark as int;
        vstd::set_lib::lemma_int_range(0, self.mark_of_device_page@.len() as int);
        assert forall|p: int| #[trigger] self.cached(0).contains_key(p) implies self.cached(
            0,
        )[p].state_step != Some(of.step as nat) by {
            self.lemma_device_page_has_mark(p);
            assert(self.used(self.mark_of_device_page@[p] as int) && self.used(n));
        }
        assert forall|p: int| #[trigger]
            self.marks_by_page().contains_key(p) implies self.marks_by_page()[p].fact.step != Some(
            StepId(of.step as nat),
        ) by {
            assert(self.cached(0).contains_key(p));
            self.lemma_device_page_has_mark(p);
            let k = self.mark_of_device_page@[p] as int;
            self.lemma_there(k);
            self.lemma_device_page_shown(k);
            assert(self.used(k) && self.used(n));
        }
    }

    /// **The next page to offload**, by the order ([`PageOrder::next_out`]). It is never one that
    /// somebody reads (`free` tells this for a page), since its token sequence is in use. `None`:
    /// there is none. This is only a query: a caller that starts the copy reports it with
    /// [`TieredMarks::start_offload`].
    pub fn choose_mark_to_offload<F: Fn(u32) -> bool>(&mut self, free: F) -> (g: Option<
        OffloadCandidate,
    >)
        requires
            old(self).inv(),
            forall|p: u32|
                old(self).cached(0).contains_key(p as int) ==> #[trigger] free.requires((p,)),
        ensures
            final(self).same(old(self)),
            g matches Some(g) ==> old(self).is_mark(g.mark_id) && old(self).cached(0).contains_key(
                g.device_page as int,
            ),
    {
        let ghost was = *self;
        proof {
            self.lemma_same_self();
        }
        if !self.has_host_cache {
            return None;
        }
        let next = self.next_of(WhichPage::Out, &free);
        proof {
            self.tree.lemma_same_self();
            self.lemma_times(&was);
        }
        let (n, recurrent_state) = next?;
        proof {
            was.lemma_device_mark_cached(n as int);
        }
        let x = &self.entries[n as usize];
        Some(
            OffloadCandidate {
                mark_id: MarkId { mark: n, step: x.step },
                device_page: x.device_page,
                recurrent_state: x.recurrent_state && recurrent_state != StateOffload::NotOffloaded,
                if_free: recurrent_state == StateOffload::IfFree,
                place: x.place,
            },
        )
    }

    /// **The next page to offload while its token sequence is still read or written**
    /// ([`PageOrder::next_begun`]). A full page is never written again, so the copy can read it
    /// beside its other readers. `free`: no record in flight writes the page. Offloading it makes
    /// no room, since its readers keep it.
    pub fn next_beside_a_reader<F: Fn(u32) -> bool>(&mut self, free: F) -> (g: Option<
        OffloadCandidate,
    >)
        requires
            old(self).inv(),
            forall|p: u32|
                old(self).cached(0).contains_key(p as int) ==> #[trigger] free.requires((p,)),
        ensures
            final(self).same(old(self)),
            g matches Some(g) ==> old(self).is_mark(g.mark_id) && old(self).cached(0).contains_key(
                g.device_page as int,
            ),
    {
        let ghost was = *self;
        proof {
            self.lemma_same_self();
        }
        if !self.has_host_cache {
            return None;
        }
        let next = self.next_of(WhichPage::Begun, &free);
        proof {
            self.tree.lemma_same_self();
            self.lemma_times(&was);
        }
        let (n, _) = next?;
        proof {
            was.lemma_device_mark_cached(n as int);
        }
        let x = &self.entries[n as usize];
        Some(
            OffloadCandidate {
                mark_id: MarkId { mark: n, step: x.step },
                device_page: x.device_page,
                recurrent_state: false,
                if_free: false,
                place: x.place,
            },
        )
    }

    /// **The offload of mark `of` starts**, and the next offload continues with the mark before it.
    /// `recurrent_state`: together with the state after it. The mark is not named again unless the
    /// copy comes to nothing ([`TieredMarks::retry_mark_offload`]).
    pub fn start_offload(&mut self, of: MarkId, recurrent_state: bool)
        requires
            old(self).inv(),
        ensures
            final(self).same(old(self)),
    {
        proof {
            self.lemma_same_self();
        }
        if !self.has_host_cache {
            return;
        }
        if let Some(n) = self.find_current_mark(of) {
            if self.may_go(n) {
                self.given_out(of.mark, recurrent_state);
            }
        }
    }

    /// The offload of mark `n`, which is only on the device, starts. `recurrent_state`: together
    /// with its state.
    fn given_out(&mut self, n: u32, recurrent_state: bool)
        requires
            old(self).has_host_cache && old(self).tables() && old(self).device_page(
                n as int,
            ) is Some,
        ensures
            final(self).same(old(self)),
    {
        proof {
            reveal(crate::session::control::marks::marks_subset);
        }
        let ghost was = *self;
        self.entries[n as usize].sent = true;
        self.order.offload_started(
            &Seen { entries: &self.entries, tree: &self.tree },
            n,
            recurrent_state,
        );
        proof {
            self.lemma_host_places_unchanged(&was);
            self.lemma_only_host_places_changed(&was);
        }
    }

    /// If no place in the host cache changed, each still belongs to its mark.
    proof fn lemma_host_places_unchanged(&self, was: &Self)
        requires
            was.tables() && self.entries@.len() == was.entries@.len() && self.mark_of_host_page@
                == was.mark_of_host_page@,
            forall|c: int|
                0 <= c < was.entries@.len() ==> (#[trigger] self.entries@[c]).used
                    == was.entries@[c].used && self.entries@[c].host_page
                    == was.entries@[c].host_page && self.entries@[c].device_page
                    == was.entries@[c].device_page,
        ensures
            forall|c: int|
                0 <= c < was.entries@.len() && (#[trigger] self.entries@[c]).used
                    && self.entries@[c].host_page != NONE ==> self.entries@[c].host_page
                    < self.mark_of_host_page@.len()
                    && self.mark_of_host_page@[self.entries@[c].host_page as int] == c,
            forall|c: int|
                0 <= c < was.entries@.len() && (#[trigger] self.entries@[c]).used
                    ==> self.entries@[c].device_page != NONE || self.entries@[c].host_page != NONE,
    {
        assert forall|c: int|
            0 <= c < was.entries@.len() && (#[trigger] self.entries@[c]).used
                && self.entries@[c].host_page != NONE implies self.entries@[c].host_page
            < self.mark_of_host_page@.len()
            && self.mark_of_host_page@[self.entries@[c].host_page as int] == c by {
            assert(was.matches_tree(c));
        }
        assert forall|c: int|
            0 <= c < was.entries@.len() && (
            #[trigger] self.entries@[c]).used implies self.entries@[c].device_page != NONE
            || self.entries@[c].host_page != NONE by {
            assert(was.matches_tree(c));
        }
    }

    /// Mark `n` is only on the device, and was not handed out for a copy.
    pub(super) fn may_go(&self, n: usize) -> (b: bool)
        requires
            n < self.entries@.len(),
        ensures
            b ==> self.device_page(n as int) is Some && self.entries@[n as int].host_page == NONE,
    {
        let x = &self.entries[n];
        x.used && x.device_page != NONE && x.host_page == NONE && !x.sent
    }

    /// The offload of the mark was cancelled, or failed: the mark is to be offloaded again.
    pub fn retry_mark_offload(&mut self, of: MarkId)
        requires
            old(self).inv(),
        ensures
            final(self).same(old(self)),
    {
        let ghost was = *self;
        proof {
            self.lemma_same_self();
        }
        if !self.has_host_cache {
            return;
        }
        if let Some(n) = self.find_current_mark(of) {
            if self.entries[n].sent && self.entries[n].host_page == NONE {
                self.entries[n].sent = false;
                self.order.offload_cancelled(
                    &Seen { entries: &self.entries, tree: &self.tree },
                    of.mark,
                );
                proof {
                    self.lemma_host_places_unchanged(&was);
                    self.lemma_only_host_places_changed(&was);
                }
            }
        }
    }

    /// A request will continue from mark `of`. If the mark is in the host cache, all others there
    /// are evicted before it.
    pub fn is_wanted(&mut self, of: MarkId, restores_now: bool)
        requires
            old(self).inv(),
        ensures
            final(self).same(old(self)),
    {
        let ghost was = *self;
        proof {
            self.lemma_same_self();
        }
        if !self.has_host_cache {
            return;
        }
        if let Some(n) = self.find_current_mark(of) {
            if self.entries[n].host_page != NONE {
                self.order.wanted(
                    &Seen { entries: &self.entries, tree: &self.tree },
                    of.mark,
                    restores_now,
                );
                proof {
                    self.tree.lemma_same_self();
                    self.lemma_times(&was);
                }
            }
        }
    }

    /// **An offload is over**: records that the mark is also at `places`. `false`: the mark is
    /// gone, even if another has its number; or it was not handed out, for example because its
    /// offload was cancelled; or it already has places in the host cache; or another mark has one
    /// of these places, of any kind but a state's. Then nothing changed, and `places` stay with the
    /// caller.
    pub fn record_offloaded(&mut self, of: MarkId, places: HostCachePlaces) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).same(old(self)),
            !ok ==> *final(self) == *old(self),
            ok ==> old(self).is_mark(of),
            // The place of its windowed page belonged to nobody, and now belongs to it.
            ok ==> (places.window matches Some(p) ==> old(self).window_whose(p as int) is None
                && final(self).window_at(of) == Some(p as int) && final(self).window_whose(p as int)
                == Some(of)),
    {
        let ghost was = *self;
        proof {
            self.lemma_same_self();
        }
        if !self.has_host_cache {
            return false;
        }
        let Some(n) = self.find_current_mark(of) else {
            return false;
        };
        if !self.entries[n].sent || self.entries[n].host_page != NONE || places.page as usize
            >= self.mark_of_host_page.len() || self.mark_of_host_page[places.page as usize] != NONE
            || places.recurrent_state == Some(NONE) {
            return false;
        }
        if let Some(p) = places.window {
            if !self.window.lies_at(of, p) {
                return false;
            }
        }
        proof {
            was.lemma_links();
            assert(was.holds(n as int, was.tree.cached(0)));
        }
        self.entries[n].host_page = places.page;
        self.entries[n].host_state = match places.recurrent_state {
            Some(p) => p,
            None => NONE,
        };
        self.mark_of_host_page[places.page as usize] = of.mark;
        self.both.update_evictability(self.entries.as_slice(), of.mark);
        if let Some(b) = self.order.offload_finished(
            &Seen { entries: &self.entries, tree: &self.tree },
            of.mark,
        ) {
            // The state of mark `b` in the host's memory has no more use, if there is one.
            self.gives_state(b);
        }
        if let Some(p) = places.window {
            self.order.window_lies(&Seen { entries: &self.entries, tree: &self.tree }, of.mark);
            self.window.one_each(Ghost(of), Ghost(p as int));
        }
        proof {
            assert forall|c: int|
                0 <= c < was.entries@.len() && (#[trigger] self.entries@[c]).used
                    && self.entries@[c].host_page != NONE implies self.entries@[c].host_page
                < self.mark_of_host_page@.len()
                && self.mark_of_host_page@[self.entries@[c].host_page as int] == c by {
                assert(was.matches_tree(c));
            }
            assert(was.matches_tree(n as int));
            assert forall|c: int|
                0 <= c < was.entries@.len() && (
                #[trigger] self.entries@[c]).used implies self.entries@[c].device_page != NONE
                || self.entries@[c].host_page != NONE by {
                assert(was.matches_tree(c));
            }
            self.lemma_only_host_places_changed(&was);
        }
        true
    }

    /// Frees the place of mark `b`'s state in the host's memory; its page stays there. `false`: it
    /// has none.
    fn gives_state(&mut self, b: u32) -> (ok: bool)
        ensures
            *final(self) == (TieredMarks {
                entries: final(self).entries,
                host_evictions: final(self).host_evictions,
                ..*old(self)
            }) && final(self).entries@.len() == old(self).entries@.len(),
            forall|c: int|
                0 <= c < old(self).entries@.len() ==> (#[trigger] final(self).entries@[c]) == (
                MarkTableEntry {
                    host_state: final(self).entries@[c].host_state,
                    ..old(self).entries@[c]
                }),
    {
        if b as usize >= self.entries.len() {
            return false;
        }
        let x = self.entries[b as usize];
        if !x.used || x.host_page == NONE || x.host_state == NONE {
            return false;
        }
        self.host_evictions.push(
            HostCachePlaces { page: NONE, recurrent_state: Some(x.host_state), window: None },
        );
        self.entries.set(b as usize, MarkTableEntry { host_state: NONE, ..x });
        true
    }

    /// **Frees the place of one state in the host's memory that the order ranks below every mark**;
    /// its page stays. `false`: there is none.
    pub fn state_gives(&mut self) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).same(old(self)),
    {
        let ghost was = *self;
        proof {
            self.lemma_same_self();
        }
        if !self.has_host_cache {
            return false;
        }
        let named = self.order.next_state_gives(&Seen { entries: &self.entries, tree: &self.tree });
        let ok = match named {
            Some(b) => self.gives_state(b),
            None => false,
        };
        proof {
            self.lemma_host_places_unchanged(&was);
            self.lemma_only_host_places_changed(&was);
        }
        ok
    }

    /// **A restore is over**: the mark is at `page` on the GPU. `false`: the mark is gone, or it is
    /// already on the device, or the page before it is not, since the part of a token sequence on
    /// the device is always a prefix. Then nothing changed, and `page` stays with the caller.
    pub fn record_restored(&mut self, of: MarkId, page: CachedPageId) -> (ok: bool)
        requires
            old(self).inv() && !old(self).cached(0).contains_key(page.0 as int),
        ensures
            ok == old(self).can_restore(of, page) && (!ok ==> *final(self) == *old(self)) && (ok
                ==> final(self).has_host_cache()),
            ok ==> mark_restored_at(*old(self), *final(self), of, page),
            final(self).has_host_cache() == old(self).has_host_cache() && forall|f: StepFact|
             #[trigger]
                final(self).kept(f) == old(self).kept(f),
            forall|o: MarkId| #[trigger]
                final(self).fact_of(o) == old(self).fact_of(o) && final(self).fact_before(o) == old(
                    self,
                ).fact_before(o) && final(self).is_mark(o) == old(self).is_mark(o),
    {
        let ghost was = *self;
        let place = page.0;
        if !self.may_come(of, page) {
            return false;
        }
        let n = of.mark as usize;
        let before = self.entries[n].before;
        proof {
            was.lemma_there(n as int);
            if before != NONE {
                was.lemma_before(n as int);
            }
            vstd::set_lib::lemma_int_range(0, self.mark_of_device_page@.len() as int);
        }
        self.left.clear();
        proof {
            self.lemma_alike(&was);
        }
        let ghost cleared = *self;
        self.place_on_device(n, place);
        proof {
            assert(cleared.marks_by_page() == was.marks_by_page() && cleared.cached(0)
                == was.cached(0));
            self.lemma_device_page_shown(n as int);
            assert forall|o: MarkId| #[trigger]
                self.fact_of(o) == was.fact_of(o) && self.fact_before(o) == was.fact_before(o)
                    && self.is_mark(o) == was.is_mark(o) by {
                assert(self.used(o.mark as int) == was.used(o.mark as int));
            }
            assert(mark_restored_at(was, *self, of, page)) by {
                reveal(mark_restored_at);
            }
        }
        true
    }

    /// Decides `TieredMarks::can_restore`, before anything is changed.
    pub fn may_come(&self, of: MarkId, page: CachedPageId) -> (b: bool)
        requires
            self.inv(),
        ensures
            b == self.can_restore(of, page),
    {
        if !self.has_host_cache {
            return false;
        }
        let (n, p) = (of.mark as usize, page.0);
        if n >= self.entries.len() || !self.entries[n].used || self.entries[n].step != of.step
            || self.entries[n].device_page != NONE || p as usize >= self.mark_of_device_page.len()
            || p == NONE {
            return false;
        }
        let before = self.entries[n].before;
        proof {
            self.lemma_links();
            assert(self.holds(n as int, self.tree.cached(0)));
        }
        before == NONE || self.entries[before as usize].device_page != NONE
    }

    /// Updates the table's entries for a mark placed on the GPU. It states only the entries, not
    /// what they mean.
    fn lies_at(&mut self, n: usize, page: u32)
        requires
            n < old(self).entries@.len() && page < old(self).mark_of_device_page@.len(),
            old(self).before(n as int) matches Some(b) ==> b < old(self).entries@.len() && b != n
                && old(self).entries@[b].device_child_count < NONE,
        ensures
            *final(self) == (TieredMarks {
                entries: final(self).entries,
                mark_of_device_page: final(self).mark_of_device_page,
                both: final(self).both,
                ..*old(self)
            }),
            final(self).entries@ == on_card(old(self).entries@, n as int, page)
                && final(self).mark_of_device_page@ == old(self).mark_of_device_page@.update(
                page as int,
                n as u32,
            ),
    {
        self.mark_of_device_page.set(page as usize, n as u32);
        write_device_entry(&mut self.entries, n, page);
        self.both.update_evictability(self.entries.as_slice(), n as u32);
    }

    /// Places mark `n`, which is in the host cache, at page `page` of the GPU, which belongs to
    /// nobody.
    pub(super) fn place_on_device(&mut self, n: usize, page: u32)
        requires
            old(self).has_host_cache && old(self).tables() && old(self).used(n as int) && old(
                self,
            ).device_page(n as int) is None && page < old(self).mark_of_device_page@.len() && old(
                self,
            ).mark_of_device_page@[page as int] == NONE && page != NONE,
            old(self).before(n as int) matches Some(b) ==> old(self).device_page(b) is Some && b
                != n,
        ensures
            final(self).has_host_cache && final(self).tables() && final(self).tree == old(
                self,
            ).tree,
            !old(self).marks_by_page().contains_key(page as int)
                && final(self).marks_by_page().contains_key(page as int)
                && final(self).marks_by_page() == old(self).marks_by_page().insert(
                page as int,
                final(self).marks_by_page()[page as int],
            ),
            final(self).device_page(n as int) == Some(page as int) && forall|c: int| #[trigger]
                final(self).used(c) == old(self).used(c) && (0 <= c < old(self).entries@.len()
                    ==> final(self).entries@[c].step == old(self).entries@[c].step),
            final(self).marks_by_page()[page as int].before == (match old(self).before(n as int) {
                Some(b) => old(self).device_page(b),
                None => None,
            }),
            final(self).marks_by_page()[page as int].fact
                == final(self).tree.marks_by_page()[n as int].fact && final(self).cached(0) == old(
                self,
            ).cached(0).insert(
                page as int,
                entry_of(
                    parent_mark(final(self).marks_by_page(), page as int),
                    final(self).marks_by_page()[page as int],
                    0,
                ),
            ),
    {
        let ghost was = *self;
        let before = self.entries[n].before;
        proof {
            if before != NONE {
                assert(was.counted(before as int));
                was.lemma_device_children_bounded(before as int);
            }
        }
        self.lies_at(n, page);
        proof {
            lemma_on_card(was.entries@, n as int, page, n as int);
            assert forall|c: int| 0 <= c < was.entries@.len() implies #[trigger] self.entries@[c]
                == (MarkTableEntry {
                device_page: if c == n {
                    page
                } else {
                    was.entries@[c].device_page
                },
                device_child_count: if was.before(n as int) == Some(c) {
                    (was.entries@[c].device_child_count + 1) as u32
                } else {
                    was.entries@[c].device_child_count
                },
                ..was.entries@[c]
            }) by {
                lemma_on_card(was.entries@, n as int, page, c);
            }
        }
        let ghost full = *self;
        self.order.device_page_restored(
            &Seen { entries: &self.entries, tree: &self.tree },
            n as u32,
        );
        proof {
            full.lemma_back(&was, n as int, page as int);
            full.lemma_back_shows(&was, n as int, page as int);
            self.lemma_alike(&full);
            assert forall|c: int| #[trigger]
                self.used(c) == was.used(c) && (0 <= c < was.entries@.len()
                    ==> self.entries@[c].step == was.entries@[c].step) by {
                assert(full.used(c) == was.used(c));
            }
            self.lemma_device_page_shown(n as int);
            if before != NONE {
                assert(full.used(before as int) == was.used(before as int));
            }
        }
    }

    /// **After mark `n` is placed on the device at `p`, after a mark on the device**, the tables
    /// are valid for it.
    pub(super) proof fn lemma_back(&self, was: &Self, n: int, p: int)
        requires
            self.has_host_cache && was.has_host_cache && was.tables() && was.used(n)
                && was.device_page(n) is None && 0 <= p < was.mark_of_device_page@.len()
                && was.mark_of_device_page@[p] == NONE && p != NONE,
            was.before(n) matches Some(b) ==> was.device_page(b) is Some && b != n
                && was.entries@[b].device_child_count < NONE,
            self.tree == was.tree && self.entries@.len() == was.entries@.len()
                && self.mark_of_device_page@ == was.mark_of_device_page@.update(p, n as u32)
                && self.mark_of_host_page@ == was.mark_of_host_page@ && self.free@ == was.free@,
            forall|c: int|
                0 <= c < was.entries@.len() ==> #[trigger] self.entries@[c] == (MarkTableEntry {
                    device_page: if c == n {
                        p as u32
                    } else {
                        was.entries@[c].device_page
                    },
                    device_child_count: if was.before(n) == Some(c) {
                        (was.entries@[c].device_child_count + 1) as u32
                    } else {
                        was.entries@[c].device_child_count
                    },
                    ..was.entries@[c]
                }),
        ensures
            self.tables() && self.device_page(n) == Some(p) && forall|c: int| #[trigger]
                self.used(c) == was.used(c) && (c != n ==> self.device_page(c) == was.device_page(
                    c,
                )) && (0 <= c < was.entries@.len() ==> self.before(c) == was.before(c)),
    {
        let t = self.tree.cached(0);
        was.lemma_links();
        assert forall|c: int| #[trigger]
            self.used(c) == was.used(c) && (c != n ==> self.device_page(c) == was.device_page(c))
                && (0 <= c < was.entries@.len() ==> self.before(c) == was.before(c)) by {
            if 0 <= c < was.entries@.len() {
                assert(self.entries@[c].used == was.entries@[c].used);
            }
        }
        assert(self.device_page(n) == Some(p)) by {
            assert(self.used(n) == was.used(n));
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
                Some(p)
            } else {
                was.device_page(x)
            } && self.before(x) == was.before(x) by {
                assert(self.used(x) == was.used(x));
            }
            if was.before(n) == Some(c) {
                assert(!was.device_children(c).contains(n));
                assert(self.device_children(c) =~= was.device_children(c).insert(n));
            } else {
                assert(self.device_children(c) =~= was.device_children(c));
            }
        }
        assert forall|i: int| 0 <= i < self.free@.len() implies #[trigger] self.free@[i]
            < self.entries@.len() && !self.entries@[self.free@[i] as int].used by {
            assert(!was.entries@[was.free@[i] as int].used);
        }
        assert forall|c: int| #[trigger] self.fronts(c) by {
            assert(was.fronts(c) && self.used(c) == was.used(c));
            if self.device_page(c) is Some && self.before(c) is Some {
                let b = self.before(c)->0;
                assert(self.used(b) == was.used(b));
            }
        }
        assert forall|c: int| #[trigger] self.named(c) by {
            assert(was.named(c));
            if was.tree.marks_by_page().contains_key(c) {
                was.lemma_mark(c);
                assert(self.entries@[c].step == was.entries@[c].step);
            }
        }
        assert(self.steps_apart()) by {
            assert forall|a: int, b: int| #[trigger]
                self.used(a) && #[trigger] self.used(b) && self.entries@[a].step
                    == self.entries@[b].step implies a == b by {
                assert(self.used(a) == was.used(a) && self.used(b) == was.used(b));
                assert(self.entries@[a].step == was.entries@[a].step && self.entries@[b].step
                    == was.entries@[b].step);
            }
        }
        self.lemma_linked();
    }

    /// After that, the marks shown are those from before and `n`, the end of its token sequence,
    /// with its page.
    pub(super) proof fn lemma_back_shows(&self, was: &Self, n: int, p: int)
        requires
            self.has_host_cache && was.has_host_cache && was.tables() && was.used(n)
                && was.device_page(n) is None && 0 <= p < was.mark_of_device_page@.len()
                && was.mark_of_device_page@[p] == NONE && p != NONE,
            was.before(n) matches Some(b) ==> was.device_page(b) is Some && b != n
                && was.entries@[b].device_child_count < NONE,
            self.tree == was.tree && self.entries@.len() == was.entries@.len()
                && self.mark_of_device_page@ == was.mark_of_device_page@.update(p, n as u32)
                && self.mark_of_host_page@ == was.mark_of_host_page@ && self.free@ == was.free@,
            forall|c: int|
                0 <= c < was.entries@.len() ==> #[trigger] self.entries@[c] == (MarkTableEntry {
                    device_page: if c == n {
                        p as u32
                    } else {
                        was.entries@[c].device_page
                    },
                    device_child_count: if was.before(n) == Some(c) {
                        (was.entries@[c].device_child_count + 1) as u32
                    } else {
                        was.entries@[c].device_child_count
                    },
                    ..was.entries@[c]
                }),
            self.tables() && self.device_page(n) == Some(p) && forall|c: int| #[trigger]
                self.used(c) == was.used(c) && (c != n ==> self.device_page(c) == was.device_page(
                    c,
                )) && (0 <= c < was.entries@.len() ==> self.before(c) == was.before(c)),
        ensures
            !was.marks_by_page().contains_key(p as int) && self.marks_by_page().contains_key(
                p as int,
            ) && self.marks_by_page() == was.marks_by_page().insert(
                p as int,
                self.marks_by_page()[p as int],
            ),
            self.marks_by_page()[p as int].fact == self.tree.marks_by_page()[n as int].fact
                && self.cached(0) == was.cached(0).insert(
                p as int,
                entry_of(
                    parent_mark(self.marks_by_page(), p as int),
                    self.marks_by_page()[p as int],
                    0,
                ),
            ),
    {
        was.lemma_links();
        vstd::set_lib::lemma_int_range(0, was.mark_of_device_page@.len() as int);
        // Each other page of the GPU still shows its mark.
        assert forall|q: int| #[trigger] was.cached(0).contains_key(q) implies q != p
            && self.device_page(was.mark_of_device_page@[q] as int) == Some(q) && self.shows(
            was.mark_of_device_page@[q] as int,
        ) == was.shows(was.mark_of_device_page@[q] as int) && match was.before(
            was.mark_of_device_page@[q] as int,
        ) {
            Some(b) => self.device_page(b) == was.device_page(b),
            None => true,
        } && self.before(was.mark_of_device_page@[q] as int) == was.before(
            was.mark_of_device_page@[q] as int,
        ) && self.entries@[was.mark_of_device_page@[q] as int].recurrent_state
            == was.entries@[was.mark_of_device_page@[q] as int].recurrent_state by {
            was.lemma_device_page_has_mark(q);
            let c = was.mark_of_device_page@[q] as int;
            was.lemma_before(c);
            assert(was.fronts(c));
            assert(self.used(c) == was.used(c) && self.entries@[c].recurrent_state
                == was.entries@[c].recurrent_state && self.entries@[c].step
                == was.entries@[c].step);
            if was.before(c) is Some {
                assert(self.used(was.before(c)->0) == was.used(was.before(c)->0));
            }
        }
        self.lemma_there(n);
        self.lemma_device_page_shown(n);
        assert(self.cached(0) =~= was.cached(0).insert(p, self.shows(n)));
        assert(self.marks_by_page() =~= was.marks_by_page().insert(p, self.marks_by_page()[p])) by {
            assert forall|q: int| #[trigger]
                was.marks_by_page().contains_key(q) implies self.marks_by_page().contains_key(q)
                && self.marks_by_page()[q] == was.marks_by_page()[q] by {
                assert(was.cached(0).contains_key(q));
            }
        }
        // What the GPU's map says about it, by the mark before it, which is on the device.
        if self.before(n) is Some {
            self.lemma_device_page_shown(self.before(n)->0);
        }
    }
}

} // verus!
