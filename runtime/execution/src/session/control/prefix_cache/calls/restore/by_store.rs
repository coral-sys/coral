//! **What a transfer asks of the cache about a store after the first**: whether the request slot
//! already has the steps of the page to be restored ([`EngineHandle::cache_had`]), and what it
//! lacks in each store ([`Lacks`]).
//!
//! **A restored request begins in each store separately** ([`EngineHandle::cache_begin_by_store`]):
//! in the first store with the pages up to the first missing one, in a windowed store with its last
//! pages up to the first missing one there. So what is on the GPU in one store says nothing about
//! the other.
//!
//! Marks belong to the token sequence, so one mark names a page in each store. The first store's
//! pages bring the steps. A page of another store is for steps that the request slot has by then,
//! and its place is that of its mark: as many pages before the slot's last step as marks follow it.
#[cfg(verus_keep_ghost)]
use super::super::super::{
    cells::{lemma_cells_begin, pages_to},
    lemmas::lemma_hit_pages_cached_and_distinct,
    windowed_pages::window_page_count,
    windowed_cells::{lemma_windowed_begin, lemma_request_slot_page},
    way_pages,
};
#[cfg(verus_keep_ghost)]
use super::super::super::super::full::steps_stay;
#[cfg(verus_keep_ghost)]
use super::super::super::super::marks::{as_mark, has_token_ids, lemma_way_to, path_page, way_to};
use super::*;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::ways::cached_path_ok;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cell_log::{lemma_chain_goes_on, lemma_no_cells, window_cells};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_equality_converse, lemma_mul_is_commutative, lemma_mul_nonnegative,
};

verus! {

/// The index of the windowed store: the one after the store that keeps every page. A cache has
/// exactly one of the latter (`cache_right`).
pub(in crate::session::control::prefix_cache) const WINDOW: usize = 1;

/// **One thing that a request lacks**: a page in one store, or its state.
#[derive(Clone, Copy)]
pub(in crate::session::control::prefix_cache) struct Lacks {
    /// The index of the page's store. For a state, the number of stores.
    pub(in crate::session::control::prefix_cache) kind: usize,
    /// Its mark. The mark's step is the last one of the page, or the one after which the state was
    /// kept.
    pub(in crate::session::control::prefix_cache) mark_id: MarkId,
    /// Its place in the host's memory, among those of its kind.
    pub(in crate::session::control::prefix_cache) host_place: u32,
}

/// The model has the store that keeps every page and one windowed store, with pages of the same
/// number of steps.
// verus-lint: allow(no-new-open-spec): four facts of the stores, which three calls here hand on
spec fn two_stores(x: RequestSlotPages) -> bool {
    x.stores().count() == 2 && 0 < x.sizes()[0] == x.sizes()[WINDOW as int] && x.back(0) is None
        && x.back(WINDOW as int) is Some
}

/// A request holds slot `q` but has no page and no step yet, and no copy is in flight for it.
// verus-lint: allow(no-new-open-spec): what admission says of a request slot
pub(in crate::session::control::prefix_cache) open spec fn request_slot_is_new(
    x: RequestSlotPages,
    q: int,
) -> bool {
    &&& 0 <= q < x.stores().request_slot_holders().len()
        && x.stores().request_slot_holders()[q] is Some && x.chain(q).len() == 0
        && x.state_units().unjudged(q) == 0 && !x.copy_in_flight(q)
    &&& forall|e: int|
        0 <= e < x.stores().count() ==> #[trigger] x.stores().holds_exactly_closed_pages(
            e,
            q,
            Seq::empty(),
        )
}

impl<C: PrefixMarks> MarksKept<TieredMarks<C>> {
    /// The marks, on the device and in the host cache, in both variants.
    pub(super) fn marks(&self) -> (c: &TieredMarks<C>)
        ensures
            *c == self.prefix_cache().cache(),
    {
        match self {
            MarksKept::Whole(s) => &s.cache,
            MarksKept::Windowed(w) => &w.prefix_cache_ref().cache,
        }
    }
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// **Whether step `steps` of request slot `q` is that of the first of the marks `of`**: each
    /// mark is directly after the one before it, the last one's step is the slot's last, and the
    /// number of pages between fits. Checked by two table entries per mark. `false`: the slot has
    /// other steps there, or a mark is gone.
    pub(in crate::session::control::prefix_cache) fn cache_had<C: PrefixMarks>(
        &self,
        f: &Cache<TieredMarks<C>>,
        q: usize,
        of: &[Lacks],
        steps: usize,
    ) -> (ok: bool)
        requires
            self.inv() && f.inv(self.name()) && q
                < self.pages().stores().request_slot_holders().len(),
        ensures
            ok ==> 0 < of@.len() && 0 < steps <= self.pages().chain(q as int).len()
                && self.pages().chain(q as int)[steps - 1] == StepId(of@[0].mark_id.step as nat)
                && self.pages().chain(q as int).last().0 <= u64::MAX,
    {
        proof {
            self.lemma_catch_up(f);
            reveal(cache_right);
            self.lemma_pages();
            f.prefix_cache.lemma_right(self.pages.stores(), self.steps.name());
        }
        let c = f.prefix_cache.marks();
        let n = of.len();
        if n == 0 || steps == 0 || !c.can_offload() {
            return false;
        }
        let last = match self.pages.last_of(q) {
            Some(last) => last,
            None => return false,
        };
        if last != of[n - 1].mark_id.step {
            return false;
        }
        let ends = match (
            (n - 1).checked_mul(c.page_bytes()),
            steps.checked_mul(4),
            self.pages.steps_of(q).checked_mul(4),
        ) {
            (Some(behind), Some(upto), Some(all)) => behind <= all && all - behind == upto,
            _ => false,
        };
        if !ends {
            return false;
        }
        let mut j: usize = 1;
        while j < n
            invariant
                *c == f.tree() && c.inv() && c.has_host_cache() && 1 <= j <= n == of@.len(),
                forall|k: int|
                    0 < k < j ==> goes_next(*c, of@[k - 1].mark_id, (#[trigger] of@[k]).mark_id),
            decreases n - j,
        {
            if !c.is_next_after(of[j].mark_id, Some(of[j - 1].mark_id.step)) {
                return false;
            }
            assert(goes_next(*c, of@[j - 1].mark_id, of@[j as int].mark_id));
            j += 1;
        }
        proof {
            self.lemma_had(*c, q as int, of@, steps as int);
        }
        true
    }

    /// **The request in the empty slot `q` begins in each store separately**, on the way that `r`
    /// reached in `text`: in the first store with its first `r.device_pages` pages, in the windowed
    /// one with those of `r.window` that are on the GPU. `lacks`: the marks of the first store's
    /// pages after those. The slot has steps up to the end of the first missing page, or up to
    /// where the window begins, or all. `false`: some of this is gone, or a page has too many
    /// holders to count, and the slot must be released.
    ///
    /// For a model with one windowed store; without one, a request resumes after a hit
    /// (`EngineHandle::cache_resume`).
    pub(in crate::session::control::prefix_cache) fn cache_begin_by_store<C: PrefixMarks>(
        &mut self,
        f: &Cache<TieredMarks<C>>,
        q: usize,
        r: &ReusablePrefix<C::Place>,
        lacks: &[Lacks],
        Ghost(text): Ghost<Seq<u8>>,
    ) -> (ok: bool)
        requires
            old(self).inv() && f.inv(old(self).name()) && r.pages * f.tree().page_token_bytes()
                <= text.len() <= usize::MAX && r.device_pages <= r.pages && f.tree().leads(r, text),
            request_slot_is_new(old(self).pages(), q as int),
        ensures
            final(self).only_pages(*old(self)),
    {
        proof {
            self.lemma_only_itself();
            self.lemma_catch_up(f);
            reveal(cache_right);
            self.lemma_pages();
            f.prefix_cache.lemma_right(self.pages.stores(), self.steps.name());
        }
        let c = f.prefix_cache.marks();
        let (device_pages, all, from, here) = (
            r.device_pages,
            r.pages,
            r.window.from,
            r.window.device_page_count,
        );
        let size = c.page_bytes() / 4;
        if size == 0 || device_pages > all || lacks.len() != all - device_pages || from > all
            || from > u32::MAX as usize || here > 0 && (from > device_pages || here > device_pages
            - from) {
            return false;
        }
        let Some((upto, number, Ghost(chain))) = self.find_restored_end(
            f,
            r,
            lacks,
            Ghost(text),
        ) else {
            return false;
        };
        let Some(steps) = upto.checked_mul(size) else {
            return false;
        };
        proof {
            lemma_mul_inequality(1, upto as int, size as int);
            lemma_mul_inequality(device_pages as int, upto as int, size as int);
            lemma_mul_inequality(from + here, upto as int, size as int);
        }
        let Some((way, list)) = self.cache_lists(f, r, Ghost(chain), Ghost(text)) else {
            return false;
        };
        self.begins_with(q, from, (way.as_slice(), list.as_slice()), (steps, number), Ghost(chain))
    }

    /// **The pages of that way that are on the GPU**: those of the first store, from the first one
    /// on, and those of `r.window`. Each list holds the steps of its pages of the token sequence,
    /// and `chain` begins with these steps. `None`: one of the pages is gone.
    fn cache_lists<C: PrefixMarks>(
        &self,
        f: &Cache<TieredMarks<C>>,
        r: &ReusablePrefix<C::Place>,
        Ghost(chain): Ghost<Seq<StepId>>,
        Ghost(text): Ghost<Seq<u8>>,
    ) -> (l: Option<(Vec<u32>, Vec<u32>)>)
        requires
            self.inv() && f.inv(self.name()) && r.pages * f.tree().page_token_bytes() <= text.len()
                <= usize::MAX && r.device_pages <= r.pages && f.tree().leads(r, text),
            r.window.device_page_count > 0 ==> r.window.from + r.window.device_page_count
                <= r.device_pages,
            r.device_pages * self.pages().sizes()[0] <= chain.len() && (r.device_pages > 0
                ==> f.tree().marks_by_page()[r.last_device_page->0 as int].fact.chain == chain.take(
                r.device_pages * self.pages().sizes()[0],
            )),
        ensures
            l matches Some((way, list)) ==> {
                let (x, size) = (self.pages(), self.pages().sizes()[0] as int);
                &&& two_stores(x) && way@.len() == r.device_pages && way@.no_duplicates()
                    && list@.len() == r.window.device_page_count && list@.no_duplicates()
                &&& r.device_pages > 0 ==> window_cells(
                    x.log().held,
                    0,
                    size,
                    0,
                    way@,
                    chain,
                    r.device_pages * size,
                )
                &&& r.window.device_page_count > 0 ==> window_cells(
                    x.log().held,
                    WINDOW as int,
                    size,
                    r.window.from as nat,
                    list@,
                    chain,
                    (r.window.from + r.window.device_page_count) * size,
                )
            },
    {
        proof {
            self.lemma_catch_up(f);
            reveal(cache_right);
            reveal(windowed_pages_right);
            reveal(TieredMarks::leads);
            self.lemma_pages();
            f.prefix_cache.lemma_right(self.pages.stores(), self.steps.name());
        }
        let MarksKept::Windowed(w) = &f.prefix_cache else {
            return None;
        };
        proof {
            w.lemma_right(self.pages.stores(), self.steps.name());
        }
        let (s, table) = (w.prefix_cache_ref(), w.windowed_pages_ref());
        let (device_pages, from, here) = (
            r.device_pages,
            r.window.from,
            r.window.device_page_count,
        );
        if table.count() != 1 {
            return None;
        }
        proof {
            assert(self.pages.store_window_within(WINDOW as int, w.back()));
            table.lemma_inv();
        }
        let mut way: Vec<u32> = Vec::new();
        let mut list: Vec<u32> = Vec::new();
        if device_pages == 0 {
            return Some((way, list));
        }
        let ghost (c, ahead) = (s.cache(), r.last_device_page->0 as int);
        proof {
            c.lemma_page();
            lemma_mul_inequality(device_pages as int, r.pages as int, c.page_token_bytes() as int);
        }
        let hit = s.front_of(
            r.last_device_page?,
            device_pages,
            Ghost(text),
            Ghost(self.pages.stores()),
            Ghost(self.steps.name()),
        )?;
        if !s.holds(&hit, Ghost(text), Ghost(self.pages.stores()), Ghost(self.steps.name())) {
            return None;
        }
        s.way(&hit, Ghost(text), Ghost(self.pages.stores()), Ghost(self.steps.name()), &mut way);
        proof {
            lemma_hit_pages_cached_and_distinct(c, hit, text, 0);
            reveal(cached_path_ok);
            self.lemma_front_held(c, ahead, device_pages as int, chain);
        }
        if here > 0 {
            if !table.may_go_on(way.as_slice(), from + here, here) {
                return None;
            }
            table.list(way.as_slice(), from + here, here, 0, &mut list);
            proof {
                table.lemma_list(way@, from + here, here as int, 0);
                assert(list@ =~= table.list_of(way@, from + here, here as int, 0));
                self.lemma_window_pages_hold_steps(
                    *table,
                    c,
                    ahead,
                    (device_pages as int, from as int, here as int),
                    chain,
                );
            }
        }
        Some((way, list))
    }

    /// **The empty request slot `q` begins with these pages**: `lists.0` in the first store, and
    /// `lists.1` in the windowed one, where `from` pages of the token sequence precede them. It has
    /// the first `to.0` steps of `chain`, of which `to.1` is the last. `false`: a page has too many
    /// holders to count, or the cache does not have it any more, and the slot must be released.
    fn begins_with(
        &mut self,
        q: usize,
        from: usize,
        lists: (&[u32], &[u32]),
        to: (usize, u64),
        Ghost(chain): Ghost<Seq<StepId>>,
    ) -> (ok: bool)
        requires
            old(self).inv() && two_stores(old(self).pages()) && request_slot_is_new(
                old(self).pages(),
                q as int,
            ) && chain_true(old(self).steps().step_graph(), old(self).steps().schema(), chain),
            0 < to.0 <= chain.len() && chain[to.0 - 1] == StepId(to.1 as nat) && from <= u32::MAX,
            lists.0@.no_duplicates() && lists.1@.no_duplicates(),
            ({
                let (x, size) = (old(self).pages(), old(self).pages().sizes()[0] as int);
                &&& lists.0@.len() * size <= to.0 && (from + lists.1@.len()) * size <= to.0
                &&& lists.0@.len() > 0 ==> window_cells(
                    x.log().held,
                    0,
                    size,
                    0,
                    lists.0@,
                    chain,
                    lists.0@.len() * size,
                )
                &&& lists.1@.len() > 0 ==> window_cells(
                    x.log().held,
                    WINDOW as int,
                    size,
                    from as nat,
                    lists.1@,
                    chain,
                    (from + lists.1@.len()) * size,
                )
            }),
        ensures
            final(self).only_pages(*old(self)),
    {
        let ghost was = *self;
        let (steps, number) = to;
        proof {
            self.lemma_only_itself();
            self.lemma_pages();
            assert(was.pages.stores().holds_exactly_closed_pages(0, q as int, Seq::empty())
                && was.pages.stores().holds_exactly_closed_pages(
                WINDOW as int,
                q as int,
                Seq::empty(),
            ));
            assert(was.pages.chain(q as int).is_prefix_of(chain));
        }
        if !lists.0.is_empty() && !self.pages.begins_in(
            0,
            q,
            0,
            lists.0,
            (steps, number),
            Ghost(chain),
        ) {
            proof {
                was.lemma_begun(*self, q as int, chain);
            }
            return false;
        }
        let ghost mid = self.pages;
        proof {
            let size = was.pages.sizes()[0] as int;
            self.pages.lemma_same_backs(was.pages);
            assert(self.pages.chain(q as int).is_prefix_of(chain));
            if lists.1@.len() == 0 {
                assert(lists.1@ =~= Seq::<u32>::empty());
                lemma_mul_nonnegative(from as int, size);
                lemma_no_cells(self.pages.log().held, WINDOW as int, size, chain.skip(from * size));
            }
        }
        let ok = self.pages.begins_in(WINDOW, q, from, lists.1, (steps, number), Ghost(chain));
        proof {
            if lists.0@.len() > 0 {
                RequestSlotPages::lemma_keeps_twice(was.pages, mid, self.pages);
                RequestSlotPages::lemma_sizes_twice(was.pages, mid, self.pages);
                RequestSlotPages::lemma_no_state_twice(was.pages, mid, self.pages);
            }
            assert(self.pages.chain(q as int) == chain.take(steps as int) || self.pages.chain(
                q as int,
            ) == was.pages.chain(q as int));
            was.lemma_begun(*self, q as int, chain);
        }
        ok
    }

    /// **How many pages of steps the request slot has when it begins this way**, the number of the
    /// last of these steps, and the steps up to the end of the way, of which these are the first.
    /// It checks by two table entries per mark that the marks are still consecutive on one way.
    fn find_restored_end<C: PrefixMarks>(
        &self,
        f: &Cache<TieredMarks<C>>,
        r: &ReusablePrefix<C::Place>,
        lacks: &[Lacks],
        Ghost(text): Ghost<Seq<u8>>,
    ) -> (to: Option<(usize, u64, Ghost<Seq<StepId>>)>)
        requires
            self.inv() && f.inv(self.name()) && r.device_pages <= r.pages && lacks@.len() == r.pages
                - r.device_pages && r.window.from <= r.pages && r.pages
                * f.tree().page_token_bytes() <= text.len() && f.tree().leads(r, text),
        ensures
            to matches Some((upto, number, chain)) ==> {
                let size = self.pages().sizes()[0] as int;
                &&& 0 < upto && r.device_pages <= upto && r.window.from <= upto && chain_true(
                    self.steps().step_graph(),
                    self.steps().schema(),
                    chain@,
                )
                &&& upto * size <= chain@.len() && chain@[upto * size - 1] == StepId(number as nat)
                &&& r.device_pages > 0
                    ==> f.tree().marks_by_page()[r.last_device_page->0 as int].fact.chain
                    == chain@.take(r.device_pages * size)
            },
    {
        proof {
            self.lemma_catch_up(f);
            reveal(cache_right);
            self.lemma_pages();
            f.prefix_cache.lemma_right(self.pages.stores(), self.steps.name());
        }
        let c = f.prefix_cache.marks();
        if !c.can_offload() || r.pages == 0 {
            return None;
        }
        let device_pages = r.device_pages;
        if lacks.is_empty() {
            // All of the first store's pages are here, and only the window lacks something.
            let last = r.last?;
            if c.device_page_of(last)? != r.last_device_page? {
                return None;
            }
            proof {
                reveal(TieredMarks::leads);
                self.lemma_device_mark_chain(
                    *c,
                    r.last_device_page->0 as int,
                    device_pages as int,
                    text,
                );
                c.lemma_marks_kept(last);
            }
            return Some((device_pages, last.step, Ghost(c.fact_of(last).chain)));
        }
        if r.missing.is_empty() || lacks[0].mark_id.mark != r.missing[0].mark_id.mark
            || lacks[0].mark_id.step != r.missing[0].mark_id.step || !self.cache_way(
            f,
            device_pages,
            lacks,
        ) {
            return None;
        }
        // One page more than those that are here; or, if the window begins later, up to where it
        // begins.

        let upto = if r.window.from > device_pages {
            r.window.from
        } else {
            device_pages + 1
        };
        proof {
            reveal(TieredMarks::leads);
            lemma_mul_inequality(device_pages as int, r.pages as int, c.page_token_bytes() as int);
            lemma_mul_inequality(device_pages + 1, r.pages as int, c.page_token_bytes() as int);
            lemma_mul_nonnegative(device_pages as int, c.page_token_bytes() as int);
            assert(lacks@[0].mark_id == r.missing@[0].mark_id);
            assert(c.fact_of(r.missing@[0].mark_id).token_ids->0 == text.subrange(
                0,
                (r.device_pages + 0 + 1) * c.page_token_bytes(),
            ));
            if device_pages > 0 {
                self.lemma_device_mark_chain(
                    *c,
                    r.last_device_page->0 as int,
                    device_pages as int,
                    text,
                );
            }
            self.lemma_restored_prefix_ends_at_mark(
                *c,
                lacks@,
                device_pages as int,
                upto as int,
                r.last_device_page,
            );
        }
        Some(
            (
                upto,
                lacks[upto - device_pages - 1].mark_id.step,
                Ghost(c.fact_of(lacks[lacks.len() - 1].mark_id).chain),
            ),
        )
    }

    /// The chain of a mark on the GPU that took in the first `n` pages of a token sequence is `n`
    /// pages of steps long.
    proof fn lemma_device_mark_chain<C: PrefixMarks>(
        &self,
        c: TieredMarks<C>,
        p: int,
        n: int,
        text: Seq<u8>,
    )
        requires
            self.inv() && c.inv() && first_kept(self.pages, c.page_token_bytes()) && chains_true(
                c,
                self.steps,
            ) && 0 < n && n * c.page_token_bytes() <= text.len() && has_token_ids(
                c.marks_by_page(),
                Some(p),
                text.subrange(0, n * c.page_token_bytes()),
            ),
        ensures
            ({
                let (h, size) = (c.marks_by_page()[p].fact.chain, self.pages.sizes()[0] as int);
                chain_true(self.steps.step_graph(), self.steps.schema(), h) && h.len() == n * size
                    && 0 < n * size && h.take(n * size) == h && c.marks_by_page()[p].fact.step
                    == Some(h.last())
            }),
    {
        let size = self.pages.sizes()[0] as int;
        c.lemma_end(p);
        c.lemma_page();
        lemma_chain_there(c, self.steps, c.marks_by_page()[p].fact);
        lemma_mul_nonnegative(n, c.page_token_bytes() as int);
        lemma_mul_is_associative(n, size, 4);
        lemma_mul_inequality(1, n, size);
        let h = c.marks_by_page()[p].fact.chain;
        assert(h.take(n * size) =~= h);
    }

    /// **The first `upto` pages of a way end with the step of the mark there**: `device_pages`
    /// pages precede the first of the marks `of`, and the last of them, page `ahead`, is directly
    /// before it.
    proof fn lemma_restored_prefix_ends_at_mark<C: PrefixMarks>(
        &self,
        c: TieredMarks<C>,
        of: Seq<Lacks>,
        device_pages: int,
        upto: int,
        ahead: Option<u32>,
    )
        requires
            self.inv() && c.inv() && c.has_host_cache() && first_kept(
                self.pages,
                c.page_token_bytes(),
            ) && chains_true(c, self.steps) && one_way(c, of) && 0 < of.len() && 0 <= device_pages
                < upto <= device_pages + of.len(),
            c.fact_of(of[0].mark_id).token_ids matches Some(w) && w.len() == (device_pages + 1)
                * c.page_token_bytes(),
            device_pages > 0 ==> (ahead matches Some(p) && c.marks_by_page().contains_key(p as int)
                && c.fact_before(of[0].mark_id) == Some(c.marks_by_page()[p as int].fact)
                && c.marks_by_page()[p as int].fact.chain.len() == device_pages
                * self.pages.sizes()[0]),
        ensures
            ({
                let (h, size) = (c.fact_of(of.last().mark_id).chain, self.pages.sizes()[0] as int);
                &&& chain_true(self.steps.step_graph(), self.steps.schema(), h) && upto * size
                    <= h.len() && h[upto * size - 1] == StepId(
                    of[upto - device_pages - 1].mark_id.step as nat,
                )
                &&& device_pages > 0 ==> c.marks_by_page()[ahead->0 as int].fact.chain == h.take(
                    device_pages * size,
                )
            }),
    {
        let (i, size, page) = (
            upto - device_pages - 1,
            self.pages.sizes()[0] as int,
            c.page_token_bytes() as int,
        );
        let (a, b, z) = (
            c.fact_of(of[0].mark_id),
            c.fact_of(of[i].mark_id),
            c.fact_of(of.last().mark_id),
        );
        c.lemma_page();
        lemma_on_way(c, self.steps, of, 0);
        lemma_on_way(c, self.steps, of, i);
        lemma_chain_there(c, self.steps, a);
        lemma_chain_there(c, self.steps, b);
        lemma_chain_there(c, self.steps, z);
        if device_pages > 0 {
            assert(c.is_mark(of[0].mark_id)) by {
                reveal(one_way);
            }
            let f = c.marks_by_page()[ahead->0 as int].fact;
            c.lemma_marks_kept(of[0].mark_id);
            lemma_mul_inequality(2, device_pages + 1, page);
            c.lemma_joins(of[0].mark_id, a.token_ids->0);
            assert(f.chain.is_prefix_of(z.chain));
            assert(f.chain =~= z.chain.take(device_pages * size));
        }
        lemma_mul_is_distributive_add_other_way(page, device_pages + 1, of.len() - 1);
        lemma_mul_is_distributive_add_other_way(page, upto, of.len() - 1 - i);
        assert(b.token_ids->0.len() == upto * page);
        lemma_mul_is_associative(upto, size, 4);
        lemma_mul_inequality(1, upto, size);
        assert(b.chain.len() == upto * size);
        assert(b.chain[upto * size - 1] == z.chain[upto * size - 1]);
    }

    /// The pages of the first store on the way to page `p` hold the first steps of `chain`, since
    /// the mark's chain is a prefix of it.
    proof fn lemma_front_held<C: PrefixMarks>(
        &self,
        c: TieredMarks<C>,
        p: int,
        n: int,
        chain: Seq<StepId>,
    )
        requires
            self.inv() && c.inv() && c.stores_per_mark() == 1 && cells_kept(
                c,
                self.pages,
                self.steps.step_graph(),
                self.steps.schema(),
            ) && c.marks_by_page().contains_key(p) && first_kept(self.pages, c.page_token_bytes()),
            0 < n && n * self.pages.sizes()[0] <= chain.len() && c.marks_by_page()[p].fact.chain
                == chain.take(n * self.pages.sizes()[0]),
        ensures
            pages_to(c, p) == n && window_cells(
                self.pages.log().held,
                0,
                self.pages.sizes()[0] as int,
                0,
                way_pages(c, Some(p), n, 0),
                chain,
                n * self.pages.sizes()[0],
            ),
    {
        let (x, size, held) = (self.pages, self.pages.sizes()[0] as int, self.pages.log().held);
        lemma_cells_begin(c, x, self.steps.step_graph(), self.steps.schema(), p, 0);
        let k = pages_to(c, p);
        // The same number of steps is the same number of pages.
        lemma_mul_is_commutative(k, size);
        lemma_mul_is_commutative(n, size);
        lemma_mul_equality_converse(size, k, n);
        lemma_chain_goes_on(
            held,
            0,
            size,
            way_pages(c, Some(p), n, 0),
            c.marks_by_page()[p].fact.chain,
            chain,
            n * size,
        );
        assert(chain.skip(0 * size) =~= chain);
    }

    /// **The windowed pages of the marks from `at.1` up to `at.1 + at.2` on that way hold the steps
    /// of these pages of the token sequence**: each mark's page holds the last steps of its own
    /// chain (`windowed_pages_kept`), and the marks on one way share one chain.
    proof fn lemma_window_pages_hold_steps<C: PrefixMarks>(
        &self,
        t: WindowedPages,
        c: TieredMarks<C>,
        p: int,
        at: (int, int, int),
        chain: Seq<StepId>,
    )
        requires
            self.inv() && c.inv() && c.stores_per_mark() == 1 && cells_kept(
                c,
                self.pages,
                self.steps.step_graph(),
                self.steps.schema(),
            ) && c.marks_by_page().contains_key(p) && first_kept(self.pages, c.page_token_bytes()),
            windowed_pages_kept(t, c, self.pages) && t.inv() && t.stores() == 1
                && self.pages.stores().count() == 2 && self.pages.sizes()[WINDOW as int]
                == self.pages.sizes()[0],
            pages_to(c, p) == at.0 && 0 <= at.1 && 0 < at.2 && at.1 + at.2 <= at.0 && at.0
                * self.pages.sizes()[0] <= chain.len() && c.marks_by_page()[p].fact.chain
                == chain.take(at.0 * self.pages.sizes()[0]),
            t.goes_on(way_pages(c, Some(p), at.0, 0), at.1 + at.2, at.2),
        ensures
            ({
                let list = t.list_of(way_pages(c, Some(p), at.0, 0), at.1 + at.2, at.2, 0);
                list.len() == at.2 && window_cells(
                    self.pages.log().held,
                    WINDOW as int,
                    self.pages.sizes()[WINDOW as int] as int,
                    at.1 as nat,
                    list,
                    chain,
                    (at.1 + list.len()) * self.pages.sizes()[WINDOW as int],
                )
            }),
    {
        let (n, from, here) = at;
        let (m, size, x, held) = (
            from + here,
            self.pages.sizes()[0] as int,
            self.pages,
            self.pages.log().held,
        );
        let (d, g, way) = (
            self.steps.step_graph(),
            self.steps.schema(),
            way_pages(c, Some(p), n, 0),
        );
        let b = way_to(c.marks_by_page(), p)[m - 1];
        super::super::super::windowed_cells::lemma_one_chain(c, x, d, g, p, m);
        lemma_way_front(c, p, n, m);
        assert(window_page_count(m, here) == here);
        let (few, list) = (way_pages(c, Some(b), m, 0), t.list_of(way, m, here, 0));
        lemma_list_front(t, way, m, here);
        lemma_windowed_begin(t, c, x, d, g, b, here, 0);
        let short = c.marks_by_page()[b].fact.chain;
        lemma_mul_inequality(m, n, size);
        lemma_mul_inequality(from, m, size);
        lemma_mul_nonnegative(from, size);
        assert(short.len() == m * size);
        assert forall|i: int| 0 <= i < m * size - from * size implies #[trigger] chain.skip(
            from * size,
        )[i] == short.skip(from * size)[i] by {
            assert(short[from * size + i] == chain.take(n * size)[from * size + i]);
        }
        lemma_chain_goes_on(
            held,
            WINDOW as int,
            size,
            list,
            short.skip(from * size),
            chain.skip(from * size),
            m * size - from * size,
        );
    }

    /// **The handle is right after a request began**: the request slot's steps are a chain of the
    /// run, and no other slot's changed.
    proof fn lemma_begun(&self, now: Self, q: int, chain: Seq<StepId>)
        requires
            self.inv() && now == (EngineHandle { pages: now.pages, ..*self }) && 0 <= q
                < self.pages.stores().request_slot_holders().len() && self.pages.chain(q).len() == 0
                && chain_true(self.steps.step_graph(), self.steps.schema(), chain),
            ({
                let (x, y) = (self.pages, now.pages);
                &&& y.inv() && y.log() == x.log() && y.same_sizes(x) && y.keeps_cache(x)
                    && y.adds_no_state(x) && y.stores().marks() == x.stores().marks()
                    && y.stores().last_invocations() == x.stores().last_invocations()
                &&& y.chain(q) == x.chain(q) || exists|n: int|
                    0 < n <= chain.len() && y.chain(q) == #[trigger] chain.take(n)
                &&& forall|p: int|
                    0 <= p < x.stores().request_slot_holders().len() ==> #[trigger] y.judged_to(p)
                        == x.judged_to(p)
                &&& forall|p: int|
                    0 <= p < x.stores().request_slot_holders().len() && p != q
                        ==> #[trigger] y.chain(p) == x.chain(p)
            }),
        ensures
            now.only_pages(*self),
    {
        broadcast use crate::session::control::pass_positions::group_names;

        let (x, y) = (self.pages, now.pages);
        if y.chain(q) != x.chain(q) {
            let n = choose|n: int| 0 < n <= chain.len() && y.chain(q) == #[trigger] chain.take(n);
            lemma_chain_take(
                self.steps.step_graph(),
                chain.last(),
                input_edge(self.steps.schema())->0,
                chain,
                n - 1,
            );
            lemma_chain_low(
                self.steps.step_graph(),
                chain.last(),
                input_edge(self.steps.schema())->0,
                chain,
                n - 1,
            );
            assert(chain.take(n).last() == chain[n - 1] && chain.take(n - 1 + 1) == chain.take(n));
            assert(chain_true(self.steps.step_graph(), self.steps.schema(), y.chain(q)));
        }
        self.lemma_pages_began(now, q);
        assert(steps_stay(x, y)) by {
            reveal(steps_stay);
            assert forall|p: int|
                0 <= p < x.stores().request_slot_holders().len() implies #[trigger] x.judged_to(p)
                <= y.judged_to(p) <= y.chain(p).len() && x.chain(p).is_prefix_of(y.chain(p)) by {
                y.lemma_judged(p);
                if p == q {
                    assert(x.chain(p) =~= y.chain(p).take(0));
                }
            }
        }
        self.seen.lemma_pages_kept(self.steps, x, y);
        self.full.lemma_stays(x, y);
        assert(now.inv());
        self.lemma_only_itself();
    }

    /// **Adds the pages that a transfer restored for request slot `q` into the windowed store `e`
    /// to the cache**, each at its own mark: `of` are the marks in order, and `first` pages of the
    /// token sequence precede them. It stops at the first page that cannot be added; that page and
    /// those after it stay the request's alone.
    pub(in crate::session::control::prefix_cache) fn cache_restored_window_pages<C: PrefixMarks>(
        &mut self,
        f: &mut Cache<TieredMarks<C>>,
        q: usize,
        e: usize,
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
        let mut i: usize = 0;
        while i < of.len()
            invariant
                self.only_pages(*old(self)) && f.inv(self.name()) && f.keeps_hits(old(f)),
            decreases of@.len() - i,
        {
            proof {
                broadcast use crate::session::control::pass_positions::group_names;

            }
            let ghost had = *f;
            match first.checked_add(i) {
                Some(k) => {
                    if !self.cache_windowed_slot_page(
                        f,
                        PageToOffer { request_slot: q, page_index: k },
                        e,
                        of[i].mark_id,
                    ) {
                        return;
                    }
                },
                None => return,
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

    /// Adds page `at` of store `e` to the cache, for the mark `of`, if the mark has the slot's own
    /// page of the first store there and no page of this store. `false`: that is not so, or the
    /// slot does not hold the page alone, and nothing changed.
    fn cache_windowed_slot_page<C: PrefixMarks>(
        &mut self,
        f: &mut Cache<TieredMarks<C>>,
        at: PageToOffer,
        e: usize,
        of: MarkId,
    ) -> (ok: bool)
        requires
            old(self).inv() && old(f).inv(old(self).name()),
        ensures
            final(self).only_pages(*old(self)) && final(f).inv(final(self).name())
                && final(f).keeps_hits(old(f)),
    {
        proof {
            self.lemma_only_itself();
            self.lemma_catch_up(f);
            reveal(cache_right);
            reveal(windowed_pages_right);
            self.lemma_pages();
            self.pages.lemma_parts();
            f.lemma_kept_itself();
            f.prefix_cache.lemma_right(self.pages.stores(), self.steps.name());
        }
        let (q, k) = (at.request_slot, at.page_index);
        let MarksKept::Windowed(w) = &mut f.prefix_cache else {
            return false;
        };
        proof {
            w.lemma_right(self.pages.stores(), self.steps.name());
        }
        if e != WINDOW || w.windowed_pages_ref().count() != 1
            || !w.prefix_cache_ref().cache.can_offload() || !self.pages.is_assigned(q) {
            return false;
        }
        let n = match w.prefix_cache_ref().cache.device_page_of(of) {
            Some(n) => n,
            None => return false,
        };
        let list = self.pages.pages_of(0, q);
        if self.pages.steps_of(q) == 0 || k >= list.len() || list[k] != n
            || w.windowed_pages_ref().has_windowed_pages(n) {
            return false;
        }
        let ghost (was, prefix_cache, run) = (*self, *w, self.steps.name());
        if !self.pages.page_stays_in(e, q, k) {
            return false;
        }
        proof {
            self.lemma_cache_moved(was);
            prefix_cache.prefix_cache().cache().lemma_end(n as int);
        }
        proof {
            self.pages.lemma_parts();
        }
        w.window_page_restored(
            self.pages.stores_now(),
            n,
            at,
            Ghost(was.pages.stores()),
            Ghost(run),
        );
        proof {
            self.lemma_window_came(was, prefix_cache, *w, at, n);
        }
        self.seen.see(&mut f.there, Ghost(was.now()), Ghost(self.steps), Ghost(self.pages));
        true
    }

    /// **After such a page is added, the cache is right for the handle**: the mark has the slot's
    /// page of the first store at that place, so its chain is a prefix of the slot's, and the
    /// windowed page holds the last steps of it.
    proof fn lemma_window_came<C: PrefixMarks>(
        &self,
        was: Self,
        kept: Windowed<TieredMarks<C>>,
        now: Windowed<TieredMarks<C>>,
        at: PageToOffer,
        n: u32,
    )
        requires
            was.inv() && cache_right(was.now(), MarksKept::Windowed(kept)) && self.cache_moved(was)
                && now.right(self.pages.stores(), self.steps.name()),
            now.prefix_cache() == kept.prefix_cache() && now.back() == kept.back()
                && now.windowed_pages().but(&kept.windowed_pages(), n as int)
                && was.pages.stores().count() == 2 && self.pages.stores().count() == 2,
            now.windowed_pages().mark_pages(n as int) == Some(
                seq![
                    self.pages.stores().store(1).list(at.request_slot as int)[at.page_index
                        - self.pages.stores().store(1).first(at.request_slot as int)],
                ],
            ),
            at.request_slot < was.pages.stores().request_slot_holders().len()
                && was.pages.stores().request_slot_holders()[at.request_slot as int] is Some
                && at.page_index < was.pages.stores().store(0).list(at.request_slot as int).len()
                && was.pages.stores().store(0).list(at.request_slot as int)[at.page_index as int]
                == n,
            0 <= was.pages.stores().page_index_in_list(at, 1) < was.pages.stores().store(1).list(
                at.request_slot as int,
            ).len() && was.pages.stores().page_index_in_list(at, 1)
                < was.pages.stores().request_slot_holders()[at.request_slot as int]->0.first_open_pages[1]
                && kept.prefix_cache().cache().marks_by_page().contains_key(n as int)
                && self.pages.log() == was.pages.log() && was.pages.chain(
                at.request_slot as int,
            ).len() > 0,
            self.pages.stores().store(0) == was.pages.stores().store(0),
        ensures
            cache_right(self.now(), MarksKept::Windowed(now)),
    {
        reveal(cache_right);
        reveal(windowed_pages_right);
        reveal(kept_less);
        reveal(PrefixCacheCoordinator::matches_lineage);
        reveal(WindowedPages::but);
        let (c, x, y, d, g) = (
            kept.prefix_cache().cache(),
            was.pages,
            self.pages,
            self.steps.step_graph(),
            self.steps.schema(),
        );
        let (q, k, size) = (at.request_slot as int, at.page_index as int, x.sizes()[0] as int);
        kept.lemma_right(x.stores(), was.steps.name());
        was.lemma_pages();
        was.lemma_request_slot_chain(q);
        y.lemma_parts();
        y.lemma_same_backs(x);
        x.lemma_parts();
        x.stores().lemma_first(1, q);
        assert(x.store_window_within(1, kept.back()) && y.sizes() == x.sizes());
        lemma_cells_log(c, x, y, d, g);
        x.lemma_request_slot_cells(0, q);
        x.lemma_request_slot_cells(1, q);
        x.lemma_open_full(1, q);
        x.lemma_first(1, q);
        assert(y.stores().store(1).list(q) == x.stores().store(1).list(q) && y.stores().store(
            1,
        ).first(q) == x.stores().store(1).first(q)) by {
            reveal(Stores::slots_unchanged_except);
        }
        assert((k + 1) * size <= x.filled(1, q)) by {
            lemma_mul_inequality(
                k + 1,
                x.first(1, q) + x.stores().request_slot_holders()[q]->0.first_open_pages[1],
                size,
            );
        }
        lemma_mark_place(c, x, d, g, n as int, q, k);
        assert(windowed_pages_kept(now.windowed_pages(), c, y)) by {
            lemma_window_more(
                kept.windowed_pages(),
                now.windowed_pages(),
                c,
                x,
                y,
                n as int,
                (q, k),
            );
        }
        assert forall|e: int| 1 <= e < y.stores().count() implies #[trigger] y.store_window_within(
            e,
            now.back(),
        ) by {
            assert(x.store_window_within(e, kept.back()));
            assert(y.back(e) == x.back(e));
        }
        assert(y.back(0) == x.back(0));
    }

    /// `cache_had` is right: a step has one chain, and that of each mark on the way is a prefix of
    /// the last one's.
    proof fn lemma_had<C: PrefixMarks>(&self, c: TieredMarks<C>, q: int, of: Seq<Lacks>, steps: int)
        requires
            self.inv() && c.inv() && c.has_host_cache() && first_kept(
                self.pages,
                c.page_token_bytes(),
            ) && chains_true(c, self.steps),
            0 <= q < self.pages.stores().request_slot_holders().len() && 0 < of.len() && 0 < steps,
            forall|k: int|
                0 < k < of.len() ==> goes_next(c, of[k - 1].mark_id, (#[trigger] of[k]).mark_id),
            self.pages.chain(q).len() > 0 && self.pages.chain(q).last() == StepId(
                of.last().mark_id.step as nat,
            ),
            steps * 4 + (of.len() - 1) * c.page_token_bytes() == self.pages.chain(q).len() * 4,
        ensures
            steps <= self.pages.chain(q).len() && self.pages.chain(q)[steps - 1] == StepId(
                of[0].mark_id.step as nat,
            ),
    {
        let (own, line) = (self.pages.chain(q), self.steps);
        if of.len() == 1 {
            let gap = of.len() - 1;
            coral_math::index::lemma_factor_zero(gap, c.page_token_bytes() as int);
            assert(steps == own.len() && own[steps - 1] == own.last() && of.last() == of[0]);
            return;
        }
        let rest = of.skip(1);
        assert(one_way(c, rest)) by {
            reveal(one_way);
            assert forall|j: int| 0 <= j < rest.len() implies c.is_mark(
                (#[trigger] rest[j]).mark_id,
            ) by {
                assert(rest[j] == of[j + 1]);
                assert(goes_next(c, of[j + 1 - 1].mark_id, of[j + 1].mark_id));
            }
            assert forall|j: int| 0 < j < rest.len() implies goes_next(
                c,
                rest[j - 1].mark_id,
                (#[trigger] rest[j]).mark_id,
            ) by {
                assert(rest[j] == of[j + 1] && rest[j - 1] == of[j]);
                assert(goes_next(c, of[j + 1 - 1].mark_id, of[j + 1].mark_id));
            }
        }
        lemma_on_way(c, line, rest, 0);
        assert(rest[0] == of[1] && rest.last() == of.last());
        let (a, z) = (c.fact_of(of[1].mark_id), c.fact_of(of.last().mark_id));
        assert(goes_next(c, of[1 - 1].mark_id, of[1].mark_id));
        c.lemma_joins(of[1].mark_id, a.token_ids->0);
        let f = c.fact_before(of[1].mark_id)->0;
        lemma_chain_there(c, line, f);
        lemma_chain_there(c, line, a);
        lemma_chain_there(c, line, z);
        self.lemma_request_slot_chain(q);
        lemma_chain_unique(
            line.step_graph(),
            own.last(),
            input_edge(line.schema())->0,
            own,
            z.chain,
        );
        lemma_mul_is_distributive_add_other_way(c.page_token_bytes() as int, rest.len() - 1, 1);
        assert(f.chain.len() == steps);
        assert(a.chain[steps - 1] == f.chain[steps - 1] && own[steps - 1] == a.chain[steps - 1]);
    }
}

/// The way to page `p` begins with the way to its mark number `m`, counted from 1.
proof fn lemma_way_front<C: PrefixMarks>(c: C, p: int, n: int, m: int)
    requires
        c.inv() && c.marks_by_page().contains_key(p) && pages_to(c, p) == n && 1 <= m <= n,
    ensures
        ({
            let b = way_to(c.marks_by_page(), p)[m - 1];
            c.marks_by_page().contains_key(b) && pages_to(c, b) == m && way_pages(c, Some(b), m, 0)
                == way_pages(c, Some(p), n, 0).take(m)
        }),
{
    lemma_way_to(c, p);
    let ns = way_to(c.marks_by_page(), p);
    let b = ns[m - 1];
    assert(way_to(c.marks_by_page(), b) == ns.take(m));
    assert(way_pages(c, Some(b), m, 0) =~= way_pages(c, Some(p), n, 0).take(m)) by {
        assert forall|i: int| 0 <= i < m implies path_page(c, Some(p), i, 0) == path_page(
            c,
            Some(b),
            i,
            0,
        ) by {
            assert(ns.take(m)[i] == ns[i]);
        }
    }
}

/// The last `here` windowed pages before place `m` of a way depend only on the first `m` pages of
/// the way.
proof fn lemma_list_front(t: WindowedPages, way: Seq<u32>, m: int, here: int)
    requires
        0 < here <= m <= way.len() && t.goes_on(way, m, here),
    ensures
        t.goes_on(way.take(m), m, here) && t.list_of(way.take(m), m, here, 0) == t.list_of(
            way,
            m,
            here,
            0,
        ) && t.list_of(way, m, here, 0).len() == here,
{
    reveal(WindowedPages::goes_on);
    let few = way.take(m);
    assert forall|k: int| m - window_page_count(m, here) <= k < m implies t.mark_pages(
        #[trigger] few[k] as int,
    ) is Some by {
        assert(few[k] == way[k]);
    }
    assert(t.list_of(few, m, here, 0) =~= t.list_of(way, m, here, 0));
}

/// **A mark got its windowed page**: page `at.1` of request slot `at.0`, whose steps up to the end
/// of the page are the mark's chain.
proof fn lemma_window_more<C: PrefixMarks>(
    t: WindowedPages,
    more: WindowedPages,
    c: C,
    x: RequestSlotPages,
    y: RequestSlotPages,
    n: int,
    at: (int, int),
)
    requires
        windowed_pages_kept(t, c, x) && c.stores_per_mark() == 1 && x.stores().count() == 2
            && more.stores() == 1 && more.but(&t, n) && y.log() == x.log() && y.sizes()
            == x.sizes(),
        x.inv() && 0 <= at.0 < x.stores().request_slot_holders().len()
            && x.stores().request_slot_holders()[at.0] is Some && 0 < x.sizes()[1]
            && c.marks_by_page().contains_key(n),
        x.first(1, at.0) <= at.1 < x.first(1, at.0) + x.stores().store(1).list(at.0).len() && (at.1
            + 1) * x.sizes()[1] <= x.filled(1, at.0) <= x.chain(at.0).len(),
        c.marks_by_page()[n].fact.chain == x.chain(at.0).take((at.1 + 1) * x.sizes()[1])
            && more.mark_pages(n) == Some(
            seq![x.stores().store(1).list(at.0)[at.1 - x.first(1, at.0)]],
        ),
    ensures
        windowed_pages_kept(more, c, y),
{
    reveal(windowed_pages_kept);
    reveal(WindowedPages::but);
    assert forall|v: int, i: int|
        c.marks_by_page().contains_key(v) && 0 <= i
            < more.stores() implies #[trigger] windowed_page_holds(more, c, y, v, i) by {
        reveal(windowed_page_holds);
        if v == n {
            lemma_request_slot_page(x, 1, at.0, at.1);
        } else {
            assert(windowed_page_holds(t, c, x, v, i));
            assert(more.mark_pages(v) == t.mark_pages(v));
        }
    }
}

} // verus!
