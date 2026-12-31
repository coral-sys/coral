//! **What a running session asks its prefix cache** (`prefix_cache/asks.rs` of the engine), by the
//! names of its steps. Each call asks only the engine, like those of `request_slots.rs`.
use coral_runtime_execution::session::control::marks::PrefixMarks;
use coral_runtime_execution::session::control::{OpList, StepSchema};
use coral_runtime_session_tables::lineage::keys::key_at;
#[cfg(verus_keep_ghost)]
use super::copies_filled::{
    host_cache_same, host_cache_words_same, filled_by_copy, call_fills_match,
    lemma_host_cache_same, lemma_no_fills_match, lemma_one_fill_matches, lemma_same_fills_match,
};
#[cfg(verus_keep_ghost)]
use super::copies_held::{holds_preserved_until_seen, offload_in_flight};
use super::names::StepName;
use super::*;
use coral_runtime_execution::session::control::prefix_cache::asks::{
    EnginePrefixReuse, OfferOutcome, SessionPrefixCache,
};
use coral_runtime_execution::session::control::prefix_cache::{
    tiered_marks::TieredMarks, transfers::FilledBy,
};
use coral_runtime_execution::session::control::marks::states::LookBack;
use coral_runtime_execution::session::control::prefix_cache::worth::StateEviction;
use vstd::slice::slice_to_vec;

verus! {

/// Bytes of a token in a request's input.
const TOKEN_BYTES: usize = 4;

/// Whether the session has a prefix cache, or why it can have none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixMade {
    /// It has one.
    There,
    /// The request slots have no pages here.
    NoPages,
    /// The first store of the request slots does not keep every page, or another store is not read
    /// through a window or has pages of another size (`RequestSlotPages::reusable_prefix_shape`).
    OtherStores,
    /// The session's policy has no such cache, or a cache cannot be built over the store's pages.
    NoTree,
    /// A store of the library hands out its own units. It knows a request by the steps that it saw
    /// of it, and a request that begins after a found prefix has older ones that it did not see:
    /// its first batch would be refused.
    StoreManaged,
    /// The answers are blocks that rounds write. A request there goes on from its own last round,
    /// and a kept prefix has none.
    Rounds,
}

/// How a request begins.
pub(crate) enum SessionPrefixReuse {
    /// After this many tokens: it goes on from this step.
    Hit(StepName, usize),
    /// Pages came or went since the lookup: look again.
    Stale,
    /// At its first token.
    NotReused,
}

/// Where the value begins that token `token_index` of a prompt belongs to, if the value's tokens
/// are computed together and this one is not the first. `text`: the keys of the prompt. In a
/// session without a kind of value there is no such token.
fn aux_input_start_before(g: &StepSchema, text: &[u8], token_index: usize) -> (start: Option<
    usize,
>) {
    if g.values.is_empty() || token_index >= text.len() / 4 {
        return None;
    }
    let (kind, _, place) = g.value_read_by_key(key_at(text, token_index))?;
    if g.values[kind].together && place > 0 && place as usize <= token_index {
        Some(token_index - place as usize)
    } else {
        None
    }
}

/// **What the cache `a` has of the token sequence of request `of`, up to where a request may
/// begin.** The tokens of one value that is computed as a whole are run together, so a request that
/// would begin inside of them begins before the first of them. Returns three numbers of bytes: how
/// many the request need not run, how many the cache has pages of up to where another request wants
/// a state, and how many it has pages of in all.
fn lookup_token_sequence<O: OpList, R: StepRule<O>, C: PrefixMarks>(
    h: &mut EngineHandle<O, R>,
    a: &mut SessionPrefixCache<C>,
    of: (u64, u64),
    text: &[u8],
    upto: usize,
    now: u64,
) -> (n: (usize, usize, usize))
    requires
        old(h).inv() && old(a).inv(old(h).name()),
    ensures
        final(h).only_pages(*old(h)) && final(a).inv(final(h).name()),
{
    let (usable, found, reached) = h.lookup_prefix(a, of, text, upto, now);
    let (mut usable, mut found) = (usable, found);
    while let Some(start) = aux_input_start_before(h.schema(), text, usable / TOKEN_BYTES)
        invariant
            h.only_pages(*old(h)) && a.inv(h.name()),
        decreases usable,
    {
        proof {
            broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        }
        if start >= usable / TOKEN_BYTES {
            break;
        }
        let (u, all, _less) = h.lookup_prefix(a, of, text, start * TOKEN_BYTES, now);
        if u >= usable {
            break;
        }
        usable = u;
        found = all;
    }
    (usable, found, reached)
}

/// How many pages were evicted, and how many are then free or about to be: of the stores that keep
/// every page, and of those with a window. `None`: there is no store of that kind, or no cache.
pub type EvictedForRoom = (usize, (Option<usize>, Option<usize>));

/// The engine's number of pages in the stores of a kind: `usize::MAX` where the model has none.
fn pages_of_kind(there: usize) -> (n: Option<usize>) {
    if there == usize::MAX {
        None
    } else {
        Some(there)
    }
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    /// What each call here is given.
    pub(super) proof fn lemma_marks_begin(&self)
        requires
            self.holds(),
        ensures
            self.grew(self) && self.only_engine(self) && self.no_new_step(self)
                && self.handle.inv(),
            self.policy.cache matches Some(a) ==> a.inv(self.handle.name()),
            self.policy.host_cache matches Some(f) ==> f.inv(),
    {
        broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        self.lemma_unchanged_session();
        self.lemma_engine_inv();
        self.policy.lemma_cache(self.handle.name());
    }

    /// What each call here leaves.
    pub(super) proof fn lemma_marks_end(&self, old: Self)
        requires
            old.holds() && self.only_engine(&old) && self.handle.inv(),
            self.policy.cache matches Some(a) ==> a.inv(self.handle.name()),
            self.policy.host_cache matches Some(f) ==> f.inv(),
            host_cache_same(old.policy.host_cache, self.policy.host_cache),
            // The pools were told of no end of a copy.
            old.handle.pages().copy_holds().subset_of(self.handle.pages().copy_holds()),
        ensures
            self.holds() && self.grew(&old),
    {
        broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        lemma_host_cache_same(old.policy.host_cache, self.policy.host_cache);
        self.lemma_marks_words(old);
    }

    /// The same if an offload began or was submitted, or if the pools were told of the end of a
    /// copy: the caller shows what is still held.
    pub(super) proof fn lemma_marks_words(&self, old: Self)
        requires
            old.holds() && self.only_engine(&old) && self.handle.inv(),
            self.policy.cache matches Some(a) ==> a.inv(self.handle.name()),
            self.policy.host_cache matches Some(f) ==> f.inv(),
            host_cache_words_same(old.policy.host_cache, self.policy.host_cache),
            holds_preserved_until_seen(
                old.copied(),
                (old.handle.pages(), offload_in_flight(old.policy.host_cache)),
                (self.handle.pages(), offload_in_flight(self.policy.host_cache)),
                old.reads.collected(),
            ),
        ensures
            self.holds() && self.grew(&old),
    {
        broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        if let (Some(was), Some(now)) = (old.policy.host_cache, self.policy.host_cache) {
            if self.policy.host_cache != old.policy.host_cache {
                lemma_same_fills_match(old.copied(), old.copying, was, now);
            }
        }
        self.lemma_marks_filled(old);
    }

    /// The same for a call that says what a place in the host cache holds (`call_fills_match`).
    proof fn lemma_marks_filled(&self, old: Self)
        requires
            old.holds() && self.only_engine(&old) && self.handle.inv(),
            self.policy.cache matches Some(a) ==> a.inv(self.handle.name()),
            self.policy.host_cache matches Some(f) ==> f.inv(),
            call_fills_match(old.copied(), old.copying, old.policy, self.policy),
            holds_preserved_until_seen(
                old.copied(),
                (old.handle.pages(), offload_in_flight(old.policy.host_cache)),
                (self.handle.pages(), offload_in_flight(self.policy.host_cache)),
                old.reads.collected(),
            ),
        ensures
            self.holds() && self.grew(&old),
    {
        broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        self.policy.lemma_cache(self.handle.name());
        self.lemma_engine_transition(old);
    }

    /// **Notes that record `by.record` filled place `p` in the host cache of kind `kind`.** The
    /// session submitted that record, and it names there what ends at step `by.step`
    /// (`filled_by_copy`). The caller says this once the record is on the list, never before: a
    /// record that was refused filled nothing. Without a host cache nothing happens.
    pub(super) fn note_host_cache_fill(&mut self, kind: usize, p: u32, by: FilledBy)
        requires
            old(self).holds() && filled_by_copy(
                old(self).copied(),
                old(self).copying,
                kind as int,
                by,
            ),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).only_engine(
                &*old(self),
            ) && final(self).no_new_step(&*old(self)),
            final(self).copied() == old(self).copied() && final(self).copying == old(self).copying
                && final(self).handle == old(self).handle && offload_in_flight(
                final(self).policy.host_cache,
            ) == offload_in_flight(old(self).policy.host_cache),
    {
        proof {
            broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        }
        let ghost old = *self;
        proof {
            old.lemma_marks_begin();
        }
        if let Some(f) = &mut self.policy.host_cache {
            f.fills(kind, p, by);
        }
        let ghost host_cache = self.policy.host_cache;
        proof {
            if let (Some(was), Some(now)) = (old.policy.host_cache, host_cache) {
                lemma_one_fill_matches(
                    old.copied(),
                    old.copying,
                    was,
                    now,
                    (kind as int, p as int),
                    by,
                );
            }
            self.lemma_marks_filled(old);
        }
    }

    /// **The session gets its prefix cache**, for `request_slots` request slots. If it has one, it
    /// keeps that. In a model with states, a request keeps one mid-prompt state in each stretch of
    /// `each` tokens, or, if `each` is 0, only its last one. `bounds`: how far a later state is
    /// looked for, in pages.
    pub(super) fn marks_open(&mut self, request_slots: usize, each: usize, bounds: LookBack) -> (r:
        PrefixMade)
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).only_engine(
                &*old(self),
            ) && final(self).no_new_step(&*old(self)),
            // Where the request slots follow rounds no cache is made.
            final(self).policy.cache is Some ==> old(self).policy.cache is Some || !old(
                self,
            ).handle.pages().follows_rounds(),
    {
        proof {
            broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        }
        let ghost old = *self;
        proof {
            old.lemma_marks_begin();
        }
        if self.policy.cache.is_some() {
            return PrefixMade::There;
        }
        if !self.own.units_go_to_request_slots() {
            return PrefixMade::StoreManaged;
        }
        if self.handle.request_slots_follow_rounds() {
            return PrefixMade::Rounds;
        }
        let Some(pages) = self.handle.free_page_count(0) else {
            return PrefixMade::NoPages;
        };
        let Some(cells) = self.handle.cells_per_cache_page() else {
            return PrefixMade::OtherStores;
        };
        // A mark stays as long as its page lies on the GPU or in the host's memory.
        let kinds = self.path.host_cache_kinds();
        let host_pages = if kinds.is_empty() {
            0
        } else {
            kinds[0] as usize
        };
        let (Some(page), Some(numbers)) = (
            cells.checked_mul(TOKEN_BYTES),
            pages.saturating_add(host_pages).checked_add(1),
        ) else {
            return PrefixMade::NoTree;
        };
        let Some(tree) = self.policy.policy.marks(page, Ghost(self.handle.name().steps)) else {
            return PrefixMade::NoTree;
        };
        let stretch = if cells == 0 || each == 0 {
            0
        } else if each < cells {
            1
        } else {
            each / cells
        };
        let Some(tree) = TieredMarks::new(tree, numbers, pages, host_pages, stretch) else {
            return PrefixMade::NoTree;
        };
        // The second kind is that of the pages of a store with a window, but only if there is a
        // second store of pages. Otherwise it is the kind of the states.
        let tree = if kinds.len() > 1 && self.handle.free_page_count(1).is_some() {
            tree.with_window(kinds[1])
        } else {
            tree
        };
        let made = self.handle.open_prefix_cache(tree, pages, request_slots, stretch, bounds);
        let there = made.is_some();
        self.policy.cache = made;
        // The host cache is opened only once: a transfer in flight has its numbers there.
        if there && host_pages > 0 && self.policy.host_cache.is_none() {
            self.policy.host_cache = self.handle.open_host_cache(kinds.as_slice());
        }
        let ghost now = self.policy.host_cache;
        proof {
            if let Some(f) = now {
                if now != old.policy.host_cache {
                    lemma_no_fills_match(old.copied(), old.copying, old.policy.host_cache, f);
                }
            }
            self.lemma_marks_filled(old);
        }
        if there {
            PrefixMade::There
        } else {
            PrefixMade::NoTree
        }
    }

    /// **What the cache has of the input of the request at `root`**, as three numbers of tokens:
    /// how many the request need not run, which is never all of them, how many the cache has pages
    /// of up to where another request wants a state, and how many it has pages of in all. `None`:
    /// there is no cache, or no such request.
    pub(super) fn lookup_prefix(&mut self, root: StepName, now: u64) -> (n: Option<
        (usize, usize, usize),
    >)
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).only_engine(
                &*old(self),
            ) && final(self).no_new_step(&*old(self)),
    {
        proof {
            broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        }
        let ghost old = *self;
        proof {
            old.lemma_marks_begin();
        }
        let _cache = self.policy.cache.as_ref()?;
        let t = self.token_of(root)?;
        let text = slice_to_vec(self.handle.input_token_ids(&t)?);
        // The last token always runs, since the first output comes from it.
        let upto = text.len().checked_sub(TOKEN_BYTES)?;
        let mut n: Option<(usize, usize, usize)> = None;
        if let Some(a) = &mut self.policy.cache {
            let (usable, found, reached) = lookup_token_sequence(
                &mut self.handle,
                a,
                (root.slot, root.generation),
                text.as_slice(),
                upto,
                now,
            );
            n = Some((usable / TOKEN_BYTES, found / TOKEN_BYTES, reached / TOKEN_BYTES));
        }
        proof {
            self.lemma_marks_end(old);
        }
        n
    }

    /// How many equal tokens the inputs of two requests begin with. `None`: there is no cache, or
    /// one of the requests is not there.
    pub(super) fn marks_in_common(&self, a: StepName, b: StepName) -> (n: Option<usize>)
        requires
            self.holds(),
    {
        proof {
            self.lemma_marks_begin();
        }
        let _cache = self.policy.cache.as_ref()?;
        let (s, t) = (self.token_of(a)?, self.token_of(b)?);
        let (x, y) = (self.handle.input_token_ids(&s)?, self.handle.input_token_ids(&t)?);
        let mut i: usize = 0;
        while i < x.len() && i < y.len() && x[i] == y[i]
            invariant
                i <= x@.len() && i <= y@.len(),
            decreases x@.len() - i,
        {
            i += 1;
        }
        Some(i / TOKEN_BYTES)
    }

    /// **The request at `root` gets request slot `q` and begins after the prefix that was found for
    /// it.**
    pub(super) fn resume_root_from_prefix(&mut self, root: StepName, q: usize) -> (b:
        SessionPrefixReuse)
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).only_engine(
                &*old(self),
            ) && final(self).no_new_step(&*old(self)),
    {
        proof {
            broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        }
        let ghost old = *self;
        proof {
            old.lemma_marks_begin();
        }
        let mut b = EnginePrefixReuse::NotReused;
        if let Some(a) = &mut self.policy.cache {
            b = self.handle.resume_from_prefix(a, (root.slot, root.generation), q);
        }
        proof {
            self.lemma_marks_end(old);
        }
        match b {
            EnginePrefixReuse::Hit(t, _number, token_count) => SessionPrefixReuse::Hit(
                self.step_name(&t),
                token_count,
            ),
            EnginePrefixReuse::Stale => SessionPrefixReuse::Stale,
            EnginePrefixReuse::NotReused => SessionPrefixReuse::NotReused,
        }
    }

    /// Whether a page may bring the state after it, if that state is still kept when the page is
    /// offered.
    pub(super) fn marks_with_states(&self) -> (b: bool)
        requires
            self.holds(),
    {
        proof {
            self.lemma_marks_begin();
        }
        self.handle.request_slots_keep_states()
    }

    /// The page that is first in line for the cache: its request slot, and how many tokens of that
    /// slot's request are in when the page is full. `None`: no page waits, or there is no cache.
    pub(super) fn marks_first(&self) -> (f: Option<(usize, usize)>)
        requires
            self.holds(),
    {
        proof {
            self.lemma_marks_begin();
        }
        let a = self.policy.cache.as_ref()?;
        let first = self.handle.ask_first()?;
        let token_count = first.position.page_index.checked_add(1)?.checked_mul(
            self.handle.cache_page_bytes(a) / TOKEN_BYTES,
        )?;
        Some((first.position.request_slot, token_count))
    }

    /// **Gives that page to the cache**, with `step`, the step at its end. `false`: the page waits
    /// no longer and stays the request slot's alone, and so does the step.
    pub(super) fn marks_offer(&mut self, step: Option<StepName>, now: u64) -> (kept: bool)
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).only_engine(
                &*old(self),
            ),
    {
        proof {
            broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        }
        let ghost old = *self;
        proof {
            old.lemma_marks_begin();
        }
        let t = match step {
            Some(n) => self.token_of(n),
            None => None,
        };
        let mut kept = false;
        let mut waits = true;
        if let Some(t) = t {
            if let Some(a) = &mut self.policy.cache {
                match self.handle.ask_offer(a, t, now) {
                    OfferOutcome::EnteredCache => {
                        kept = true;
                        waits = false;
                    },
                    OfferOutcome::NotCached(_) => {
                        waits = false;
                    },
                    OfferOutcome::Other(_) => {},
                }
            }
        }
        if waits {
            self.handle.drop_first_waiting_page();
        }
        proof {
            self.lemma_marks_end(old);
        }
        kept
    }

    /// Evicts the kept states that no longer serve any request, or the oldest one, to make room.
    pub(super) fn evict_unused_states(&mut self, which: StateEviction)
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).only_engine(
                &*old(self),
            ) && final(self).no_new_step(&*old(self)),
    {
        proof {
            broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        }
        let ghost old = *self;
        proof {
            old.lemma_marks_begin();
        }
        if let Some(a) = &mut self.policy.cache {
            self.handle.ask_tidy(a, which);
        }
        proof {
            self.lemma_marks_end(old);
        }
    }

    /// How many kept states were evicted while the host's memory had no copy of them
    /// (`SessionPrefixCache::states_evicted_without_offload`).
    pub(super) fn states_evicted_without_offload(&self) -> (n: u64) {
        match &self.policy.cache {
            Some(a) => a.states_evicted_without_offload(),
            None => 0,
        }
    }

    /// How many states may be kept at present (`EngineHandle::ask_places`).
    pub(super) fn marks_places(&self) -> (n: usize) {
        self.handle.ask_places()
    }

    /// The cache lets go of pages that nobody reads, until `want` pages of the first store are free
    /// or about to be, and `windowed_pages` pages of each store with a window. Returns how many
    /// went, and how many of each kind there are then; `None`: the model has no store of that kind,
    /// or there is no cache. These are the engine's own counts, also with a host
    /// cache, since a request that runs with a full window waits for these pages.
    pub(super) fn evict_prefix_pages(&mut self, want: usize, windowed_pages: usize) -> (n:
        EvictedForRoom)
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).only_engine(
                &*old(self),
            ) && final(self).no_new_step(&*old(self)),
    {
        proof {
            broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        }
        let ghost old = *self;
        proof {
            old.lemma_marks_begin();
        }
        let mut n = (0, (None, None));
        if let Some(a) = &mut self.policy.cache {
            let (went, (whole, windowed)) = match &mut self.policy.host_cache {
                Some(f) => self.handle.make_device_room(a, f, (want, windowed_pages), None),
                None => self.handle.ask_room(a, want, windowed_pages),
            };
            n = (went, (pages_of_kind(whole), pages_of_kind(windowed)));
        }
        proof {
            self.lemma_marks_end(old);
        }
        n
    }

    /// How many steps left the cache with their pages and are still held.
    pub(super) fn marks_late(&self) -> (n: usize) {
        match &self.policy.cache {
            Some(a) => self.handle.ask_late(a),
            None => 0,
        }
    }

    /// **Releases the steps that left the cache with their pages**, except those in `on`, on which
    /// a request stands. A name in `on` that no longer names a step keeps nothing.
    pub(super) fn release_steps_evicted_from_cache(&mut self, on: &[StepName])
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).only_engine(
                &*old(self),
            ),
    {
        proof {
            broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        }
        let ghost old = *self;
        proof {
            old.lemma_marks_begin();
        }
        let mut numbers: Vec<usize> = Vec::with_capacity(on.len());
        let mut i: usize = 0;
        while i < on.len()
            invariant
                self.holds() && *self == old && self.handle.inv(),
            decreases on@.len() - i,
        {
            proof {
                broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

            }
            if let Some(t) = self.token_of(on[i]) {
                if let Some(n) = self.handle.number_of_step(&t) {
                    numbers.push(n);
                }
            }
            i += 1;
        }
        if let Some(a) = &mut self.policy.cache {
            self.handle.release_unused_evicted_steps(a, numbers.as_slice());
        }
        proof {
            self.lemma_marks_end(old);
        }
    }

    /// The request at slot `q` got a fault: no request finds a page of it from here on.
    pub(super) fn invalidate_cached_prefix(&mut self, q: usize)
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).only_engine(
                &*old(self),
            ) && final(self).no_new_step(&*old(self)),
    {
        proof {
            broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        }
        let ghost old = *self;
        proof {
            old.lemma_marks_begin();
        }
        if let Some(a) = &mut self.policy.cache {
            self.handle.invalidate_cached_prefix(a, q);
        }
        proof {
            self.lemma_marks_end(old);
        }
    }

    /// From here on the request at slot `q` leaves mid-prompt states, or none
    /// (`EngineHandle::leaves_mid_prompt_state`).
    pub(super) fn set_leaves_intermediate_state(&mut self, q: usize, may: bool)
        requires
            old(self).holds(),
        ensures
            final(self).holds() && final(self).grew(&*old(self)) && final(self).only_engine(
                &*old(self),
            ) && final(self).no_new_step(&*old(self)),
    {
        proof {
            broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        }
        let ghost old = *self;
        proof {
            old.lemma_marks_begin();
        }
        self.handle.leaves_mid_prompt_state(q, may);
        proof {
            self.lemma_marks_end(old);
        }
    }

    /// The pages of request slot `q` in store `e`.
    pub(super) fn request_pages(&self, e: usize, q: usize) -> (l: &[u32])
        requires
            self.holds(),
    {
        proof {
            self.lemma_engine_inv();
        }
        self.handle.request_pages(e, q)
    }
}

} // verus!
