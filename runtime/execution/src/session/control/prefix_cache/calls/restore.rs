//! **The cache's calls for restoring**, over [`TieredMarks`]: how far a request could resume if the
//! pages in the host cache were restored ([`Cache::reach`]), and how the restored pages join the
//! cache (`EngineHandle::cache_home`).
//!
//! **By the log, a restored page holds the steps of its own mark** (that its bytes are right too is
//! a matter of the copy), **and the request slot's chain has exactly these steps there.** Three
//! facts give this together: the request slot is at the step of the mark at the end of the token
//! sequence, a step has one chain, and the chain of each mark on the way is a prefix of that one
//! (`lemma_on_way`). The transfer names its marks by their numbers, each the one before the next
//! (`one_way`). No tokens are looked up again, since that could find a sibling with the same
//! tokens.
#[cfg(verus_keep_ghost)]
use super::super::super::apart_rows::chain_true;
#[cfg(verus_keep_ghost)]
use super::super::cells::lemma_chain_there;
#[cfg(verus_keep_ghost)]
use super::super::tiered_marks::mark_restored_at;
use super::super::tiered_marks::{TieredMarks, MarkId, ReusablePrefix};
#[cfg(verus_keep_ghost)]
use super::super::home::RestoredPage;
#[cfg(verus_keep_ghost)]
use super::super::lemma_mark_has_request_slot_pages;
use super::super::super::marks::CachedPageId;
#[cfg(verus_keep_ghost)]
use super::copies::lemma_quiet_right;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::{held::holds_pages, pool::cache_holder};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::StepFact;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way;
use coral_memory_pools::request_slots::StateUnits;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::Stores;
use coral_spec::model::graph::StepId;

#[cfg(verus_keep_ghost)]
use super::super::windowed_cells::{windowed_page_holds, windowed_pages_kept};
#[cfg(verus_keep_ghost)]
use super::super::has_page;
#[cfg(verus_keep_ghost)]
use super::super::windowed::of_marks;

mod by_store;
pub(in crate::session::control::prefix_cache) use by_store::{Lacks, WINDOW};

verus! {

impl<C: PrefixMarks> Cache<TieredMarks<C>> {
    /// **How long a prefix of `text` a request can resume from**, with the pages on the device and
    /// those in the host cache together (`PrefixCacheCoordinator::reaches`). `None`: this cache
    /// offloads nothing, because the host's memory has no room for it.
    pub(in crate::session::control::prefix_cache) fn reach(
        &mut self,
        units: &StateUnits,
        text: &[u8],
        upto: usize,
        now: u64,
        Ghost(session): Ghost<SessionName>,
    ) -> (r: Option<ReusablePrefix<C::Place>>)
        requires
            old(self).inv(session) && units.inv() && upto <= text@.len(),
        ensures
            final(self).inv(session) && final(self).keeps_hits(old(self)),
            r matches Some(r) ==> final(self).tree().has_host_cache() && final(self).tree().leads(
                &r,
                text@,
            ),
            r matches Some(r) ==> final(self).tree().reached(&r, text@) && r.device_pages <= r.pages
                && r.pages * final(self).tree().page_token_bytes() <= upto && r.missing@.len()
                == r.pages - r.device_pages && r.longest_match_bytes <= upto,
    {
        let ghost was = *self;
        let r = match &mut self.prefix_cache {
            MarksKept::Whole(f) => {
                let ghost had = *f;
                proof {
                    reveal(cache_right);
                    had.lemma_right_inv(
                        was.there.seen().pages.stores(),
                        was.there.seen().lineage.name(),
                    );
                }
                let r = f.reaches(units, text, upto, now);
                proof {
                    lemma_quiet_right(was.there.seen(), had, *f);
                    f.lemma_quiet(
                        &had,
                        was.there.seen().pages.stores(),
                        was.there.seen().lineage.name(),
                    );
                }
                if f.cache.can_offload() {
                    Some(r)
                } else {
                    None
                }
            },
            MarksKept::Windowed(w) => {
                let ghost (had, x, run) = (
                    *w,
                    was.there.seen().pages.stores(),
                    was.there.seen().lineage.name(),
                );
                proof {
                    reveal(cache_right);
                    had.lemma_right(x, run);
                }
                let r = w.reaches(text, upto, now, Ghost(x), Ghost(run));
                proof {
                    lemma_windowed_right_after_host_moves(was.there.seen(), had, *w);
                    w.lemma_quiet(&had, x, run);
                }
                if w.prefix_cache_ref().cache.can_offload() {
                    Some(r)
                } else {
                    None
                }
            },
        };
        proof {
            was.prefix_cache.prefix_cache().lemma_hits_kept(
                &was.prefix_cache.prefix_cache(),
                &was.prefix_cache.prefix_cache(),
            );
        }
        r
    }

    /// The step at the end of what was reached, and its number.
    pub(in crate::session::control::prefix_cache) fn reached_step(
        &self,
        r: &ReusablePrefix<C::Place>,
        Ghost(text): Ghost<Seq<u8>>,
    ) -> (s: Option<(StepHandle, u64)>)
        requires
            self.tree().reached(r, text),
    {
        let (held, number) = self.prefix_cache.marks().step_of(r, Ghost(text))?;
        Some((held.name_again(), number))
    }
}

/// `cache_right` still holds if only the host's side of the marks changed, for a model with a
/// windowed store.
pub(super) proof fn lemma_windowed_right_after_host_moves<C: PrefixMarks>(
    h: SeenLast,
    f: Windowed<TieredMarks<C>>,
    g: Windowed<TieredMarks<C>>,
)
    requires
        cache_right(h, MarksKept::Windowed(f)) && g.same_windowed_state(&f),
    ensures
        cache_right(h, MarksKept::Windowed(g)),
{
    reveal(crate::session::control::marks::marks_subset);
    reveal(kept_less);
    reveal(cache_right);
    reveal(PrefixCacheCoordinator::matches_lineage);
    let (x, c, d) = (h.pages, f.prefix_cache().cache(), g.prefix_cache().cache());
    g.lemma_quiet(&f, x.stores(), h.lineage.name());
    d.lemma_same(&c);
    lemma_chains_less(c, d, h.lineage);
    lemma_cells_fewer(c, d, x, h.lineage.step_graph(), h.lineage.schema());
    assert(less(MarksKept::Windowed(g), MarksKept::Windowed(f))) by {
        reveal(marks_only_removed);
    }
    lemma_windowed_less(MarksKept::Windowed(f), MarksKept::Windowed(g), x, x);
}

/// **Page `a` is the one that its mark waits for.** The page before it belongs to the mark before,
/// and the request slot's steps up to there are the mark's.
#[verifier::opaque]
spec fn awaits<C: PrefixMarks>(h: SeenLast, c: TieredMarks<C>, a: RestoredPage) -> bool {
    let (x, d, g, m) = (h.pages, h.lineage.step_graph(), h.lineage.schema(), c.fact_of(a.mark_id));
    let (q, k, of, size) = (
        a.slot_page.request_slot as int,
        a.slot_page.page_index as int,
        a.mark_id,
        x.sizes()[0] as int,
    );
    &&& a.in_slot_uncached(c, x.stores()) && c.can_restore(of, a.page) && c.kept(m)
        && m.token_ids is Some
    &&& k > 0 ==> has_pages(c, x.stores(), q, m.token_ids->0, k - 1) && c.page_before(of) == Some(
        x.stores().store(0).list(q)[k - 1] as int,
    )
    &&& chain_true(d, g, m.chain) && m.step == Some(m.chain.last()) && m.step == Some(
        StepId(of.step as nat),
    ) && h.lineage.says(of.step as nat, m.token_ids->0) && m.chain.len() * 4 == m.token_ids->0.len()
    &&& (k + 1) * size <= x.chain(q).len() && m.chain == x.chain(q).take((k + 1) * size)
}

/// `text` is the steps of a request up to step `last`: those that request slot `q` has, and then
/// one page more.
#[verifier::opaque]
pub(in crate::session::control::prefix_cache) open spec fn extends_request_by_page(
    h: SeenLast,
    q: int,
    last: u64,
    text: Seq<StepId>,
) -> bool {
    let x = h.pages;
    &&& chain_true(h.lineage.step_graph(), h.lineage.schema(), text) && text.last() == StepId(
        last as nat,
    ) && text.len() == x.chain(q).len() + x.sizes()[0]
    &&& x.chain(q).is_prefix_of(text) && forall|j: int|
        0 <= j < text.len() ==> (#[trigger] text[j]).0 <= u64::MAX
}

/// **The marks `of` are consecutive on one way**: each exists, and is directly after the one before
/// it.
#[verifier::opaque]
spec fn one_way<C: PrefixMarks>(c: TieredMarks<C>, of: Seq<Lacks>) -> bool {
    &&& forall|j: int| 0 <= j < of.len() ==> c.is_mark((#[trigger] of[j]).mark_id)
    &&& forall|j: int|
        0 < j < of.len() ==> goes_next(c, of[j - 1].mark_id, (#[trigger] of[j]).mark_id)
}

/// Mark `b` is directly after mark `a`, identified by the step of `a`.
spec fn goes_next<C: PrefixMarks>(c: TieredMarks<C>, a: MarkId, b: MarkId) -> bool {
    c.fact_of(b).token_ids matches Some(w) && c.next_after_with(b, Some(a.step), w)
}

/// **The chain of a mark is a prefix of the next one's**, one page shorter.
proof fn lemma_goes_next<C: PrefixMarks>(c: TieredMarks<C>, line: Lineage, a: MarkId, b: MarkId)
    requires
        c.inv() && c.has_host_cache() && chains_true(c, line) && c.is_mark(a) && goes_next(c, a, b),
    ensures
        c.fact_of(a).token_ids is Some && c.fact_of(b).token_ids is Some && c.fact_of(
            a,
        ).token_ids->0.len() + c.page_token_bytes() == c.fact_of(b).token_ids->0.len(),
        c.fact_of(a).chain.is_prefix_of(c.fact_of(b).chain),
{
    c.lemma_marks_kept(a);
    c.lemma_joins(b, c.fact_of(b).token_ids->0);
    // Mark `a` and the mark before `b` have the same step, and a step has one chain.
    let (x, f) = (c.fact_of(a), c.fact_before(b)->0);
    lemma_chain_there(c, line, x);
    lemma_chain_there(c, line, f);
    lemma_chain_unique(
        line.step_graph(),
        x.chain.last(),
        input_edge(line.schema())->0,
        x.chain,
        f.chain,
    );
}

/// **The chain of mark `i` of a way is a prefix of the last one's**, one page shorter for each mark
/// between them.
proof fn lemma_on_way<C: PrefixMarks>(c: TieredMarks<C>, line: Lineage, of: Seq<Lacks>, i: int)
    requires
        c.inv() && c.has_host_cache() && chains_true(c, line) && one_way(c, of) && 0 <= i
            < of.len(),
    ensures
        ({
            let (a, z) = (c.fact_of(of[i].mark_id), c.fact_of(of.last().mark_id));
            &&& c.kept(a) && c.kept(z) && a.step == Some(StepId(of[i].mark_id.step as nat))
                && z.step == Some(StepId(of.last().mark_id.step as nat))
            &&& a.token_ids is Some && z.token_ids is Some && a.token_ids->0.len() + (of.len() - 1
                - i) * c.page_token_bytes() == z.token_ids->0.len()
            &&& a.chain.is_prefix_of(z.chain)
        }),
    decreases of.len() - i,
{
    assert(c.is_mark(of[i].mark_id) && (i < of.len() - 1 ==> goes_next(
        c,
        of[i].mark_id,
        of[i + 1].mark_id,
    ))) by {
        reveal(one_way);
        if i < of.len() - 1 {
            assert(goes_next(c, of[i + 1 - 1].mark_id, of[i + 1].mark_id));
        }
    }
    c.lemma_marks_kept(of[i].mark_id);
    if i < of.len() - 1 {
        lemma_on_way(c, line, of, i + 1);
        lemma_goes_next(c, line, of[i].mark_id, of[i + 1].mark_id);
        lemma_mul_is_distributive_add_other_way(
            c.page_token_bytes() as int,
            of.len() - 1 - (i + 1),
            1,
        );
    }
}

/// Page `k` of request slot `q`, for the mark `of`.
spec fn home_page(q: usize, of: MarkId, k: int, p: u32) -> RestoredPage {
    RestoredPage {
        mark_id: of,
        page: CachedPageId(p),
        slot_page: PageToOffer { request_slot: q, page_index: k as usize },
    }
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// **The steps that request slot `q` will have after the page of mark `of`**, if that is the
    /// next page after the slot's own: first the slot's steps, and last the mark's step. `None`:
    /// the mark is gone, or is elsewhere.
    pub(in crate::session::control::prefix_cache) fn cache_next<C: PrefixMarks>(
        &self,
        f: &Cache<TieredMarks<C>>,
        q: usize,
        of: MarkId,
    ) -> (text: Option<Ghost<Seq<StepId>>>)
        requires
            self.inv() && f.inv(self.name()) && q
                < self.pages().stores().request_slot_holders().len(),
        ensures
            text matches Some(text) ==> extends_request_by_page(
                self.now(),
                q as int,
                of.step,
                text@,
            ),
    {
        proof {
            self.lemma_catch_up(f);
            reveal(cache_right);
            self.lemma_pages();
            f.prefix_cache.lemma_right(self.pages.stores(), self.steps.name());
        }
        let c = f.prefix_cache.marks();
        let last = self.pages.last_of(q);
        if last.is_none() && self.pages.steps_of(q) > 0 || !c.can_offload() || !c.is_next_after(
            of,
            last,
        ) {
            return None;
        }
        let ghost mut text = Seq::empty();
        proof {
            text = self.lemma_next(*c, q as int, of, last);
        }
        Some(Ghost(text))
    }

    /// These steps are the mark's chain.
    proof fn lemma_next<C: PrefixMarks>(
        &self,
        c: TieredMarks<C>,
        q: int,
        of: MarkId,
        last: Option<u64>,
    ) -> (text: Seq<StepId>)
        requires
            self.inv() && c.inv() && c.has_host_cache() && first_kept(
                self.pages,
                c.page_token_bytes(),
            ) && chains_true(c, self.steps),
            c.fact_of(of).token_ids matches Some(w) && c.next_after_with(of, last, w),
            0 <= q < self.pages.stores().request_slot_holders().len(),
            match last {
                None => self.pages.chain(q).len() == 0,
                Some(n) => self.pages.chain(q).len() > 0 && self.pages.chain(q).last() == StepId(
                    n as nat,
                ),
            },
        ensures
            extends_request_by_page(self.now(), q, of.step, text),
    {
        reveal(extends_request_by_page);
        let w = c.fact_of(of).token_ids->0;
        let (d, g, x) = (self.steps.step_graph(), self.steps.schema(), self.pages);
        c.lemma_page();
        c.lemma_marks_kept(of);
        lemma_chain_there(c, self.steps, c.fact_of(of));
        let (own, text) = (x.chain(q), c.fact_of(of).chain);
        assert forall|j: int| 0 <= j < text.len() implies (#[trigger] text[j]).0 <= u64::MAX by {
            lemma_chain_low(d, text.last(), input_edge(g)->0, text, j);
        }
        if last is Some {
            c.lemma_joins(of, w);
            let f = c.fact_before(of)->0;
            lemma_chain_there(c, self.steps, f);
            self.lemma_request_slot_chain(q);
            lemma_chain_unique(d, own.last(), input_edge(g)->0, own, f.chain);
        }
        text
    }

    /// **Adds the pages that a transfer restored for request slot `q` to the cache**, each at its
    /// own mark, from the front: `of` are the marks in order, and `first` pages of the slot precede
    /// them. The slot is at the step of the last of them. If one of these marks is gone, no page is
    /// added, since only the last mark identifies the slot's steps. Otherwise it stops at the first
    /// page that is not the one its mark waits for, for example because another request restored
    /// it: that page and those after it stay the request's alone.
    pub(in crate::session::control::prefix_cache) fn cache_home<C: PrefixMarks>(
        &mut self,
        f: &mut Cache<TieredMarks<C>>,
        q: usize,
        first: usize,
        of: &[Lacks],
    )
        requires
            old(self).inv() && old(f).inv(old(self).name()),
        ensures
            final(self).only_pages(*old(self)) && final(f).inv(final(self).name())
                && final(f).keeps_hits(old(f)),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            self.lemma_only_itself();
            f.lemma_kept_itself();
        }
        if !self.cache_way(f, first, of) {
            return;
        }
        let mut i: usize = 0;
        while i < of.len()
            invariant
                self.only_pages(*old(self)) && f.inv(self.name()) && f.keeps_hits(old(f))
                    && f.tree().has_host_cache() && one_way(f.tree(), of@),
            decreases of@.len() - i,
        {
            proof {
                broadcast use crate::session::control::pass_positions::group_names;

            }
            let ghost had = *f;
            if !self.cache_slot_page(f, q, first, of, i) {
                return;
            }
            proof {
                f.prefix_cache.prefix_cache().lemma_hits_kept(
                    &had.prefix_cache.prefix_cache(),
                    &old(f).prefix_cache.prefix_cache(),
                );
            }
            i += 1;
        }
    }

    /// Whether the marks `of` are still consecutive on one way (`one_way`), checked by two table
    /// entries per mark. `first`: how many pages precede them. `false`: one of them is gone.
    fn cache_way<C: PrefixMarks>(
        &self,
        f: &Cache<TieredMarks<C>>,
        first: usize,
        of: &[Lacks],
    ) -> (ok: bool)
        requires
            self.inv() && f.inv(self.name()),
        ensures
            ok ==> f.tree().has_host_cache() && one_way(f.tree(), of@),
    {
        proof {
            self.lemma_catch_up(f);
            reveal(cache_right);
            self.lemma_pages();
            f.prefix_cache.lemma_right(self.pages.stores(), self.steps.name());
        }
        let c = f.prefix_cache.marks();
        if !c.can_offload() || of.is_empty() {
            return false;
        }
        let begins = if first == 0 {
            c.is_next_after(of[0].mark_id, None)
        } else {
            c.parent_device_page(of[0].mark_id).is_some()
        };
        if !begins {
            return false;
        }
        let mut j: usize = 1;
        while j < of.len()
            invariant
                *c == f.tree() && c.inv() && c.has_host_cache() && 1 <= j <= of@.len(),
                forall|k: int| 0 <= k < j ==> c.is_mark((#[trigger] of@[k]).mark_id),
                forall|k: int|
                    0 < k < j ==> goes_next(*c, of@[k - 1].mark_id, (#[trigger] of@[k]).mark_id),
            decreases of@.len() - j,
        {
            if !c.is_next_after(of[j].mark_id, Some(of[j - 1].mark_id.step)) {
                return false;
            }
            assert(goes_next(*c, of@[j - 1].mark_id, of@[j as int].mark_id));
            j += 1;
        }
        proof {
            reveal(one_way);
        }
        true
    }

    /// The number of page `first + i` of request slot `q`, if it is the one that mark `i` waits for
    /// (`awaits`).
    fn cache_awaits<C: PrefixMarks>(
        &self,
        f: &Cache<TieredMarks<C>>,
        q: usize,
        first: usize,
        of: &[Lacks],
        i: usize,
    ) -> (p: Option<u32>)
        requires
            self.inv() && f.inv(self.name()) && i < of@.len() && f.tree().has_host_cache()
                && one_way(f.tree(), of@),
        ensures
            p matches Some(p) ==> first + i <= usize::MAX && awaits(
                self.now(),
                f.tree(),
                home_page(q, of@[i as int].mark_id, first + i, p),
            ),
    {
        proof {
            self.lemma_catch_up(f);
            reveal(cache_right);
            self.lemma_pages();
            self.pages.lemma_parts();
            f.prefix_cache.lemma_right(self.pages.stores(), self.steps.name());
        }
        let (c, x) = (f.prefix_cache.marks(), &self.pages);
        if !x.is_assigned(q) {
            return None;
        }
        let all = first.checked_add(of.len())?;
        let k = first + i;
        // The request slot is at the step of the last mark, and has as many steps as the pages up
        // to there. So its chain is that mark's, and each mark has its place in it.
        if x.last_of(q)? != of[of.len() - 1].mark_id.step || x.steps_of(q).checked_mul(4)?
            != all.checked_mul(c.page_bytes())? {
            return None;
        }
        let list = x.pages_of(0, q);
        if k >= list.len() {
            return None;
        }
        let p = list[k];
        proof {
            x.stores().lemma_request_slot(0, q as int);
            reveal(holds_pages);
        }
        if x.stores_now().in_cache(p) || !c.may_come(of[i].mark_id, CachedPageId(p)) {
            return None;
        }
        // The page of the mark before it is the request slot's own page before this one.

        if k > 0 && c.parent_device_page(of[i].mark_id)? != list[k - 1] {
            return None;
        }
        proof {
            self.lemma_awaits(
                *c,
                of@,
                i as int,
                first as int,
                home_page(q, of@[i as int].mark_id, k as int, p),
            );
        }
        Some(p)
    }

    /// `awaits` follows from what was checked: the request slot is at the step of the last of the
    /// marks `of`, which `first` pages precede, and page `a` is for mark `i` of them.
    proof fn lemma_awaits<C: PrefixMarks>(
        &self,
        c: TieredMarks<C>,
        of: Seq<Lacks>,
        i: int,
        first: int,
        a: RestoredPage,
    )
        requires
            self.inv() && c.inv() && c.has_host_cache() && c.stores_per_mark() == 1 && first_kept(
                self.pages,
                c.page_token_bytes(),
            ) && pools_right(self.pages.stores(), maps(c)) && chains_true(c, self.steps),
            one_way(c, of) && 0 <= i < of.len() && a.mark_id == of[i].mark_id
                && a.slot_page.page_index == first + i && 0 <= first,
            ({
                let (x, q, k) = (
                    self.pages,
                    a.slot_page.request_slot as int,
                    a.slot_page.page_index as int,
                );
                let list = x.stores().store(0).list(q);
                &&& q < x.stores().request_slot_holders().len()
                    && x.stores().request_slot_holders()[q] is Some && k < list.len() && list[k]
                    == a.page.0
                &&& x.chain(q).len() > 0 && x.chain(q).last() == StepId(
                    of.last().mark_id.step as nat,
                ) && x.chain(q).len() * 4 == (first + of.len()) * c.page_token_bytes()
                &&& !x.stores().store(0).pool().owner(a.page.0 as int).holders().contains(
                    cache_holder(),
                ) && c.can_restore(a.mark_id, a.page)
                &&& k > 0 ==> c.marks_by_page().contains_key(list[k - 1] as int) && c.fact_before(
                    a.mark_id,
                ) == Some(c.marks_by_page()[list[k - 1] as int].fact) && c.page_before(a.mark_id)
                    == Some(list[k - 1] as int)
            }),
        ensures
            awaits(self.now(), c, a),
    {
        let (q, k, p) = (a.slot_page.request_slot as int, a.slot_page.page_index as int, a.page.0);
        reveal(awaits);
        let (x, d, g, page) = (
            self.pages,
            self.steps.step_graph(),
            self.steps.schema(),
            c.page_token_bytes() as int,
        );
        let size = x.sizes()[0] as int;
        let (m, z) = (c.fact_of(a.mark_id), c.fact_of(of.last().mark_id));
        self.lemma_pages();
        x.lemma_parts();
        c.lemma_page();
        assert(c.is_mark(a.mark_id)) by {
            reveal(one_way);
        }
        lemma_on_way(c, self.steps, of, i);
        lemma_chain_there(c, self.steps, m);
        lemma_chain_there(c, self.steps, z);
        // The request slot's chain is that of the last mark's step.
        self.lemma_request_slot_chain(q);
        lemma_chain_unique(d, x.chain(q).last(), input_edge(g)->0, z.chain, x.chain(q));
        let (w, rest) = (m.token_ids->0, of.len() - 1 - i);
        assert(w.len() == (k + 1) * page) by {
            lemma_mul_is_distributive_add_other_way(page, k + 1, rest);
        }
        lemma_mul_is_associative(k + 1, size, 4);
        assert(m.chain =~= x.chain(q).take((k + 1) * size));
        assert(!c.cached(0).contains_key(p as int)) by {
            reveal(pools_right);
            reveal(pool_right);
            reveal(holds_pages);
            x.stores().lemma_request_slot(0, q);
            assert(maps(c)[0] == c.cached(0) && pool_right(x.stores().store(0).pool(), maps(c)[0]));
        }
        if k > 0 {
            let n = x.stores().store(0).list(q)[k - 1] as int;
            lemma_mul_is_distributive_add_other_way(page, k, 1);
            lemma_mul_inequality(1, k, page);
            c.lemma_joins(a.mark_id, w);
            c.lemma_end(n);
            lemma_mark_has_request_slot_pages(c, x.stores(), q, w, k - 1, c.marks_by_page()[n]);
        }
    }

    /// Adds page `first + i` of request slot `q` to the cache, if its mark waits for it. `false`:
    /// it does not, or the slot does not hold the page alone, and nothing changed.
    fn cache_slot_page<C: PrefixMarks>(
        &mut self,
        f: &mut Cache<TieredMarks<C>>,
        q: usize,
        first: usize,
        of: &[Lacks],
        i: usize,
    ) -> (ok: bool)
        requires
            old(self).inv() && old(f).inv(old(self).name()) && i < of@.len() && old(
                f,
            ).tree().has_host_cache() && one_way(old(f).tree(), of@),
        ensures
            final(self).only_pages(*old(self)) && final(f).inv(final(self).name())
                && final(f).keeps_hits(old(f)),
            final(f).tree().has_host_cache() && one_way(final(f).tree(), of@),
    {
        proof {
            reveal(crate::session::control::marks::marks_subset);
        }
        proof {
            self.lemma_only_itself();
            self.lemma_pages();
            self.pages.lemma_parts();
            f.lemma_kept_itself();
        }
        let Some(p) = self.cache_awaits(f, q, first, of, i) else {
            return false;
        };
        let (k, mark) = (first + i, of[i].mark_id);
        let ghost (was, prefix_cache, run) = (*self, f.prefix_cache, self.steps.name());
        let ghost h = home_page(q, mark, k as int, p);
        proof {
            self.lemma_catch_up(f);
        }
        let ghost before = self.pages;
        proof {
            reveal(cache_right);
            f.prefix_cache.lemma_right(before.stores(), run);
        }
        let x = &mut self.pages;
        // The other stores' pages are handled separately
        // (`EngineHandle::cache_restored_window_pages`).
        if !x.page_stays_in(0, q, k) {
            return false;
        }
        proof {
            reveal(awaits);
            self.lemma_cache_moved(was);
            self.pages.lemma_parts();
        }
        match &mut f.prefix_cache {
            MarksKept::Whole(s) => {
                proof {
                    reveal(cache_right);
                    s.cache.lemma_restorable_not_cached(mark, CachedPageId(p));
                }
                s.cache_restored_page(
                    mark,
                    CachedPageId(p),
                    Ghost(h),
                    Ghost(before.stores()),
                    Ghost(self.pages.stores()),
                    Ghost(run),
                );
            },
            MarksKept::Windowed(w) => {
                proof {
                    reveal(cache_right);
                    w.prefix_cache().cache().lemma_restorable_not_cached(mark, CachedPageId(p));
                }
                w.cache_restored_page(
                    mark,
                    CachedPageId(p),
                    Ghost(h),
                    Ghost(before.stores()),
                    Ghost(self.pages.stores()),
                    Ghost(run),
                );
            },
        }
        proof {
            reveal(kept_less);
            reveal(cache_right);
            // The units did not move, and the cache kept its states with the page.
            assert(self.pages.units() == before.units());
            assert(prefix_cache.states_kept(before.units()));
            assert(f.prefix_cache.states_kept(self.pages.units()));
            self.lemma_came(was, prefix_cache, f.prefix_cache, h);
            lemma_way_stays(
                prefix_cache.prefix_cache().cache(),
                f.prefix_cache.prefix_cache().cache(),
                of@,
            );
        }
        self.seen.see(&mut f.there, Ghost(was.now()), Ghost(self.steps), Ghost(self.pages));
        true
    }

    /// **After such a page is added, the cache is right for the handle**: the mark's chain is a
    /// prefix of the request slot's own, in the slot's own cells.
    proof fn lemma_came<C: PrefixMarks>(
        &self,
        was: Self,
        kept: MarksKept<TieredMarks<C>>,
        now: MarksKept<TieredMarks<C>>,
        h: RestoredPage,
    )
        requires
            was.inv() && cache_right(was.now(), kept) && self.cache_moved(was) && same_windows(
                now,
                kept,
            ),
            awaits(was.now(), kept.prefix_cache().cache(), h),
            // The page is not open, so it is full.
            was.pages.stores().page_index_in_list(h.slot_page, 0)
                < was.pages.stores().request_slot_holders()[h.slot_page.request_slot as int]->0.first_open_pages[0],
            now.right(self.pages.stores(), self.steps.name()) && mark_restored_at(
                kept.prefix_cache().cache(),
                now.prefix_cache().cache(),
                h.mark_id,
                h.page,
            ) && now.states_kept(self.pages.units()),
            now.prefix_cache().cache().has_host_cache() && kept_less(
                now.prefix_cache().cache(),
                kept.prefix_cache().cache(),
            ),
        ensures
            cache_right(self.now(), now),
    {
        reveal(crate::session::control::marks::marks_subset);
        reveal(kept_less);
        reveal(PrefixCacheCoordinator::matches_lineage);
        reveal(cache_right);
        reveal(windowed_pages_right);
        reveal(awaits);
        reveal(mark_restored_at);
        let (c, d, x, y) = (
            kept.prefix_cache().cache(),
            now.prefix_cache().cache(),
            was.pages,
            self.pages,
        );
        let (step_graph, g, q, k, p) = (
            self.steps.step_graph(),
            self.steps.schema(),
            h.slot_page.request_slot as int,
            h.slot_page.page_index as int,
            h.page.0 as int,
        );
        let (m, w) = (d.marks_by_page()[p], c.fact_of(h.mark_id).token_ids->0);
        kept.lemma_right(x.stores(), was.steps.name());
        was.lemma_pages();
        y.lemma_parts();
        d.lemma_end(p);
        lemma_chains_less(c, d, self.steps);
        lemma_cells_log(c, x, y, step_graph, g);
        assert(y.stores().store(0).list(q) == x.stores().store(0).list(q)) by {
            reveal(Stores::slots_unchanged_except);
        }
        let a = InsertedPage { was: c, mark: m, request_slot: q, page: k };
        assert(a.right(d, y, step_graph, g)) by {
            reveal(InsertedPage::right);
            assert(m.pages[0] == p && m.fact == c.fact_of(h.mark_id) && m.fact.token_ids == Some(
                w,
            ));
            assert(c.inv() && c.stores_per_mark() <= y.stores().count() && y.inv());
            assert(m.before == (if k > 0 {
                Some(y.stores().store(0).list(q)[k - 1] as int)
            } else {
                None
            })) by {
                if k == 0 {
                    assert(k + 1 == 1);
                    vstd::arithmetic::mul::lemma_mul_basics(c.page_token_bytes() as int);
                    assert((k + 1) * c.page_token_bytes() == c.page_token_bytes());
                }
            }
            if k > 0 {
                lemma_has_moved(c, x.stores(), y.stores(), q, w, k - 1);
            }
            was.lemma_request_slot_chain(q);
            assert forall|e: int|
                0 <= e < c.stores_per_mark() && 0 < #[trigger] y.sizes()[e] implies a.in_store(
                y,
                e,
            ) by {
                assert(y.back(0) == x.back(0));
                y.lemma_request_slot_cells(0, q);
                assert(y.stores().request_slot_holders() == x.stores().request_slot_holders()
                    && y.stores().page_index_in_list(h.slot_page, 0)
                    == x.stores().page_index_in_list(h.slot_page, 0)) by {
                    reveal(Stores::slots_unchanged_except);
                }
                lemma_mul_inequality(1, k + 1, y.sizes()[0] as int);
                lemma_page_full(y, h.slot_page, 0);
            }
        }
        lemma_cells_more(a, d, y, step_graph, g);
        assert(now.prefix_cache().matches_lineage(self.steps)) by {
            assert forall|n: int| #[trigger] d.marks_by_page().contains_key(n) implies ({
                let f = d.marks_by_page()[n].fact;
                f.step is Some && f.token_ids is Some && self.steps.says(
                    (f.step->0).0,
                    f.token_ids->0,
                )
            }) by {
                if n != p {
                    assert(c.marks_by_page().contains_key(n) && d.marks_by_page()[n]
                        == c.marks_by_page()[n]);
                }
            }
        }
        assert(y.back(0) == x.back(0));
        assert(windowed_pages_right(now, y)) by {
            assert(windowed_pages_right(kept, x));
            y.lemma_same_backs(x);
            if let (MarksKept::Windowed(b), MarksKept::Windowed(a)) = (kept, now) {
                b.lemma_right(x.stores(), was.steps.name());
                assert(b.windowed_pages().mark_pages(p) is None) by {
                    reveal(of_marks);
                    reveal(has_page);
                    assert(!c.cached(0).contains_key(p) && !has_page(Seq::empty(), p));
                }
                lemma_windows_stay(b.windowed_pages(), c, d, x, y, p);
                assert forall|e: int|
                    1 <= e < y.stores().count() implies #[trigger] y.store_window_within(
                    e,
                    a.back(),
                ) by {
                    assert(x.store_window_within(e, b.back()));
                    assert(y.back(e) == x.back(e));
                }
            }
        }
    }
}

/// The table of windowed pages is unchanged, if there is one.
// verus-lint: allow(no-new-open-spec): one equality for each of the two kinds
spec fn same_windows<C: PrefixMarks>(now: MarksKept<C>, was: MarksKept<C>) -> bool {
    match (now, was) {
        (MarksKept::Whole(_), MarksKept::Whole(_)) => true,
        (MarksKept::Windowed(a), MarksKept::Windowed(b)) => a.windowed_pages() == b.windowed_pages()
            && a.back() == b.back(),
        _ => false,
    }
}

/// **A restored mark has no windowed page yet**, and the others keep theirs, with the same content.
proof fn lemma_windows_stay<C: PrefixMarks>(
    t: WindowedPages,
    c: C,
    d: C,
    x: RequestSlotPages,
    y: RequestSlotPages,
    p: int,
)
    requires
        windowed_pages_kept(t, c, x) && t.mark_pages(p) is None && d.marks_by_page()
            == c.marks_by_page().insert(p, d.marks_by_page()[p]) && d.stores_per_mark()
            == c.stores_per_mark() && y.log() == x.log() && y.sizes() == x.sizes(),
    ensures
        windowed_pages_kept(t, d, y),
{
    reveal(windowed_pages_kept);
    assert forall|n: int, i: int|
        d.marks_by_page().contains_key(n) && 0 <= i
            < t.stores() implies #[trigger] windowed_page_holds(t, d, y, n, i) by {
        reveal(windowed_page_holds);
        if n != p {
            assert(windowed_page_holds(t, c, x, n, i));
        }
    }
}

/// The marks are still consecutive on one way if none was removed and none has another step.
proof fn lemma_way_stays<C: PrefixMarks>(c: TieredMarks<C>, d: TieredMarks<C>, of: Seq<Lacks>)
    requires
        one_way(c, of) && d.page_token_bytes() == c.page_token_bytes() && forall|f: StepFact|
         #[trigger]
            d.kept(f) == c.kept(f),
        forall|o: MarkId| #[trigger]
            d.fact_of(o) == c.fact_of(o) && d.fact_before(o) == c.fact_before(o) && d.is_mark(o)
                == c.is_mark(o),
    ensures
        one_way(d, of),
{
    reveal(crate::session::control::marks::marks_subset);
    reveal(one_way);
    assert forall|j: int| 0 <= j < of.len() implies d.is_mark((#[trigger] of[j]).mark_id) by {
        assert(d.fact_of(of[j].mark_id) == c.fact_of(of[j].mark_id));
    }
    assert forall|j: int| 0 < j < of.len() implies goes_next(
        d,
        of[j - 1].mark_id,
        (#[trigger] of[j]).mark_id,
    ) by {
        assert(goes_next(c, of[j - 1].mark_id, of[j].mark_id));
        assert(d.fact_of(of[j].mark_id) == c.fact_of(of[j].mark_id));
    }
}

/// The request slot's page still belongs to its mark if the slot's list is unchanged.
proof fn lemma_has_moved<C: PrefixMarks>(c: C, s: Stores, t: Stores, q: int, w: Seq<u8>, i: int)
    requires
        has_pages(c, s, q, w, i) && t.unchanged_except(s, -1) && 0 < c.stores_per_mark()
            <= s.count() && 0 <= q < s.request_slot_holders().len(),
    ensures
        has_pages(c, t, q, w, i),
{
    reveal(has_pages);
    reveal(Stores::slots_unchanged_except);
    assert(t.store(0).list(q) == s.store(0).list(q));
    assert forall|e: int| 0 <= e < c.stores_per_mark() implies i < (#[trigger] t.store(e)).list(
        q,
    ).len() && c.marks_by_page()[t.store(0).list(q)[i] as int].pages[e] == t.store(e).list(
        q,
    )[i] by {
        assert(t.store(e).list(q) == s.store(e).list(q));
    }
}

} // verus!
