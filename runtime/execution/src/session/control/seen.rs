//! **What the session's prefix cache last saw of the handle** (`SeenLast`): the run and the pages
//! of the request slots after the cache's last call. The handle has one half of this value
//! ([`SeenHere`]) and the cache the other ([`SeenThere`]), and neither can change it alone.
//!
//! The handle keeps a fact about what it did since then (`SeenHere::since`): the run went on, and
//! the pages kept what the cache relies on. So a call that has both halves again knows all that the
//! cache knew, and no call in between has to mention the cache.
use coral_runtime_table_checks::request_cells::RequestSlotPages;
use coral_runtime_session_tables::lineage::Lineage;
use vstd::prelude::*;
use vstd::resource::ghost_var::{GhostVar, GhostVarAuth};
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

verus! {

/// The run and the pages at one moment.
pub ghost struct SeenLast {
    /// The run.
    pub lineage: Lineage,
    /// The pages of the request slots.
    pub pages: RequestSlotPages,
}

/// The handle's half.
pub struct SeenHere {
    /// The value, and a flag that only a proof changes. `see` uses the flag to show that there is
    /// no third half: all halves would have to agree on it both before and after the change.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
    half: Tracked<GhostVarAuth<(SeenLast, bool)>>,
    /// The cache's half, until a cache takes it.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
    spare: Tracked<Option<GhostVar<(SeenLast, bool)>>>,
    /// A cache has taken its half.
    given: bool,
}

/// The cache's half.
pub struct SeenThere {
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
    half: Tracked<GhostVar<(SeenLast, bool)>>,
}

/// The pages `now` keep what a cache relies on that last saw the pages `was`.
#[verifier::opaque]
pub open spec fn pages_since(was: RequestSlotPages, now: RequestSlotPages) -> bool {
    now.keeps_cache(was)
}

impl SeenThere {
    /// Identifies the value that this is a half of.
    pub closed spec fn name(self) -> Loc {
        self.half@.id()
    }

    /// The value.
    pub closed spec fn seen(self) -> SeenLast {
        self.half@@.0
    }
}

impl SeenHere {
    /// Identifies the value that this is a half of.
    pub closed spec fn name(self) -> Loc {
        self.half@.id()
    }

    /// The value.
    pub closed spec fn seen(self) -> SeenLast {
        self.half@@.0
    }

    /// **What the handle did since the cache's last call**: the run went on to `line` and freed no
    /// old step, and the pages became `pages` and kept what the cache relies on.
    pub closed spec fn since(self, line: Lineage, pages: RequestSlotPages) -> bool {
        &&& line.is_later_lineage_of(self.seen().lineage) && line.no_old_step_unclaimed(
            self.seen().lineage,
        ) && pages_since(self.seen().pages, pages)
        &&& self.given == (self.spare@ is None) && (self.spare@ matches Some(v) ==> v.id()
            == self.half@.id())
        // Until a cache takes its half, no page is cached.
        &&& !self.given ==> (self.seen().pages.nothing_cached())
    }

    /// Whether a cache has the other half.
    pub fn is_cache_half_given(&self) -> (b: bool) {
        self.given
    }

    /// Both halves, for a handle that starts with `line` and `pages`.
    pub fn new(Ghost(line): Ghost<Lineage>, Ghost(pages): Ghost<RequestSlotPages>) -> (s: SeenHere)
        requires
            pages.nothing_cached(),
        ensures
            s.since(line, pages),
    {
        let tracked (here, there) = GhostVarAuth::<(SeenLast, bool)>::new(
            (SeenLast { lineage: line, pages }, false),
        );
        proof {
            line.lemma_went_on_itself();
            line.lemma_freed_itself();
            reveal(pages_since);
            pages.lemma_keeps_itself();
        }
        SeenHere { half: Tracked(here), spare: Tracked(Some(there)), given: false }
    }

    /// Gives the cache its half. `None`: a cache has it already, so a session has at most one
    /// cache.
    pub fn give(
        &mut self,
        Ghost(line): Ghost<Lineage>,
        Ghost(pages): Ghost<RequestSlotPages>,
    ) -> (t: Option<SeenThere>)
        requires
            old(self).since(line, pages),
        ensures
            final(self).since(line, pages) && final(self).name() == old(self).name(),
            t matches Some(t) ==> t.name() == old(self).name() && (pages.nothing_cached()),
    {
        if self.given {
            return None;
        }
        proof {
            reveal(pages_since);
            if !self.given {
                pages.lemma_nothing_kept(self.seen().pages);
            }
        }
        self.given = true;
        let tracked half;
        proof {
            half = self.spare.borrow_mut().tracked_take();
        }
        Some(SeenThere { half: Tracked(half) })
    }

    /// The two halves are of one value.
    pub proof fn lemma_agree(tracked &self, tracked there: &SeenThere)
        requires
            there.name() == self.name(),
        ensures
            there.seen() == self.seen(),
    {
        self.half.borrow().agree(there.half.borrow());
    }

    /// **The cache has seen everything**: the value becomes the present run and pages.
    pub fn see(
        &mut self,
        there: &mut SeenThere,
        Ghost(was): Ghost<SeenLast>,
        Ghost(line): Ghost<Lineage>,
        Ghost(pages): Ghost<RequestSlotPages>,
    )
        requires
            old(there).name() == old(self).name() && old(self).since(was.lineage, was.pages),
        ensures
            final(self).name() == old(self).name() && final(there).name() == old(there).name(),
            final(self).since(line, pages) && final(there).seen() == (SeenLast {
                lineage: line,
                pages,
            }),
    {
        proof {
            if !self.given {
                // No cache has taken its half, so the handle still holds it and `there` cannot
                // exist: a change of the value together with `there` would leave the handle's spare
                // half with the old value.
                let ghost now = self.half@@;
                let ghost other = (now.0, !now.1);
                self.half.borrow().agree(self.spare.borrow().tracked_borrow());
                self.half.borrow_mut().update(there.half.borrow_mut(), other);
                self.half.borrow().agree(self.spare.borrow().tracked_borrow());
                assert(false);
            }
            self.half.borrow_mut().update(
                there.half.borrow_mut(),
                (SeenLast { lineage: line, pages }, false),
            );
            line.lemma_went_on_itself();
            line.lemma_freed_itself();
            reveal(pages_since);
            pages.lemma_keeps_itself();
        }
    }

    /// What `since` says of the run and the pages, for a caller that has both halves.
    pub proof fn lemma_since(self, line: Lineage, pages: RequestSlotPages)
        requires
            self.since(line, pages),
        ensures
            line.is_later_lineage_of(self.seen().lineage) && line.no_old_step_unclaimed(
                self.seen().lineage,
            ) && pages_since(self.seen().pages, pages),
    {
    }

    /// `since` still holds after a change of the run that links no step and writes no line.
    pub proof fn lemma_run_same(self, old: Lineage, new: Lineage, pages: RequestSlotPages)
        requires
            self.since(old, pages) && new.name() == old.name() && new.schema() == old.schema()
                && new.step_graph() == old.step_graph() && new.known_requests().steps
                == old.known_requests().steps,
            new.no_old_step_unclaimed(old),
        ensures
            self.since(new, pages),
    {
        Lineage::lemma_went_on_same(self.seen().lineage, old, new);
        self.lemma_freed_since(old, new, pages);
    }

    /// `since` still holds after the run went on: a step learned its token (`Lineage::learn`), or
    /// outputs were read (`Lineage::lemma_went_on_read`).
    pub proof fn lemma_run_on(self, old: Lineage, new: Lineage, pages: RequestSlotPages)
        requires
            self.since(old, pages) && new.is_later_lineage_of(old) && new.no_old_step_unclaimed(
                old,
            ),
        ensures
            self.since(new, pages),
    {
        Lineage::lemma_went_on_twice(self.seen().lineage, old, new);
        self.lemma_freed_since(old, new, pages);
    }

    /// `since` still holds after a change of the run that links steps.
    pub proof fn lemma_run_later(self, old: Lineage, new: Lineage, pages: RequestSlotPages)
        requires
            self.since(old, pages) && forall|first: Lineage|
                old.is_later_lineage_of(first) ==> #[trigger] new.is_later_lineage_of(first),
            new.no_old_step_unclaimed(old),
        ensures
            self.since(new, pages),
    {
        self.lemma_freed_since(old, new, pages);
    }

    /// If the run freed no old step since the cache's last call, and frees none from `old` to
    /// `new`, then it freed none since that call up to `new`.
    proof fn lemma_freed_since(self, old: Lineage, new: Lineage, pages: RequestSlotPages)
        requires
            self.since(old, pages) && new.no_old_step_unclaimed(old),
        ensures
            new.no_old_step_unclaimed(self.seen().lineage),
    {
        reveal(Lineage::is_later_lineage_of);
        Lineage::lemma_freed_twice(self.seen().lineage, old, new);
    }

    /// `since` still holds after a change of the pages that keeps what the cache relies on.
    pub proof fn lemma_pages_kept(self, line: Lineage, was: RequestSlotPages, now: RequestSlotPages)
        requires
            self.since(line, was) && (now == was || now.keeps_cache(was)),
        ensures
            self.since(line, now),
    {
        reveal(pages_since);
        if now != was {
            RequestSlotPages::lemma_keeps_twice(self.seen().pages, was, now);
        }
    }
}

} // verus!
