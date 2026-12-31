//! **Prefixes that requests share, in the batch scheduler.** The session's prefix cache has full
//! pages whose tokens are all judged. A new request continues after the pages that its prompt
//! begins with, and reads them along with any other request that does.
//!
//! Little of this work comes before a launch, and only for a request that gets its slot there: the
//! full pages of the last batch enter the cache, and the request continues after what the cache
//! has of its prompt. Everything else comes after the launch: full pages enter the cache, pages are
//! evicted if some are short, and then the prompts of waiting requests are looked up. So what was
//! found still holds when a request slot is free, unless a page entered the cache since. The
//! exception is a request with a slot that finds no page free because the cache has them all: for
//! it, pages are evicted before the launch too.
use super::{Knobs, One, BatchScheduler, AHEAD};
use crate::BatchExecutor;
use coral_server_scheduling_policy::active_requests::SharedPages;
use coral_runtime_executor::{PrefixLookup, PrefixReuse};
use coral_runtime_requests::{InvocationIdWire, RequestSlot, StatesKept, StepIdWire, StoreSchema};

/// How many waiting requests are looked up after a launch, however long their prompts are. A lookup
/// takes some 0.04 ms for 120,000 tokens, while the devices work. With fewer, pages that a long
/// line needs are evicted before its turn: with 32 real chats at once, eight a launch find fewer
/// tokens than a look at the whole line does, and sixteen do not.
const LOOKS: usize = 16;

/// How many pages are evicted at once when one is short, so that the next batches find some. In a
/// pool of fewer than 4,096 pages it is a sixty-fourth of the pool, so that others still find
/// theirs. If more pages than that are short, as many as are short.
const ROOM: u32 = 64;

/// The pages of this many tokens, a whole prompt step, are kept free for new requests, so that a
/// new prompt goes into the next batch though the cache has filled the pool. If fewer are free, as
/// many again are evicted. In a small pool it is at most a sixty-fourth of the pages. With several
/// batches in flight as many are kept for each of them, at most a thirty-second in all.
const FREE_TOKENS: u32 = 4_096;

/// How often a request that others wait for may be found unable to run before they go on by
/// themselves.
const PATIENCE: u32 = 3;

/// When a prompt is looked up.
#[derive(Clone, Copy)]
struct Look {
    /// By the clock of the pages' use.
    now: u64,
    /// At which change of the cache.
    changes: u64,
}

/// The request that another one waits for.
#[derive(Clone, Copy)]
pub(super) struct WaitsFor {
    request_slot: RequestSlot,
    root: StepIdWire,
    /// How many tokens that request is to run for both.
    tokens: u32,
    /// How often it was found unable to run.
    stuck: u32,
}

/// **Where a long prompt keeps a state on the way**: at the end of a piece that is less than one
/// batch before the end of a stretch, once in each stretch. No piece is cut for it, so a prompt
/// takes as many batches as without. The session keeps such a state when a later one comes in
/// another stretch, and gives it up before any text's last state.
#[derive(Clone, Copy, Default)]
pub(super) struct MidPromptStates {
    /// The tokens of a stretch, in whole pages. 0: no state is kept on the way.
    each: u32,
    page: u32,
    /// The most tokens of a prompt in one batch.
    most: u32,
}

impl MidPromptStates {
    fn of(tokens: u32, k: &Knobs) -> Self {
        let page = k.page.max(1);
        let each = if tokens == 0 {
            0
        } else {
            (tokens / page).max(1).saturating_mul(page)
        };
        MidPromptStates {
            each,
            page,
            most: k.chunk,
        }
    }

    /// Whether the state of `o` is kept if a piece of its prompt ends after `at` tokens: a page
    /// ends there, the stretch ends less than a batch later, and the prompt's last state comes
    /// after that end. If it already has a state there it needs no other.
    pub(super) fn stays(self, o: &One, at: u32) -> bool {
        if self.each == 0 || o.draft_cache_invalid || at == 0 || !at.is_multiple_of(self.page) {
            return false;
        }
        let end = at.div_ceil(self.each).saturating_mul(self.each);
        let there = o.kept.0 <= end && end - o.kept.0 < self.most;
        end - at < self.most && end < o.asked_of() / self.page * self.page && !there
    }
}

/// Checks whether a text can keep a state in each stretch of `each` tokens (0: none), where a
/// batch takes up to `most` tokens of a prompt: a piece could run over a whole shorter stretch.
pub fn states_each_fits(each: u32, most: u32) -> Result<(), String> {
    if (1..most).contains(&each) {
        return Err(format!(
            "--state-every-tokens {each}: 0, or at the least {most}, the most prompt tokens in one plan execution"
        ));
    }
    Ok(())
}

/// The pages that requests share, and when the cache is asked what.
#[derive(Default)]
pub(super) struct Marks {
    pages: SharedPages,
    /// Pages that may belong to no request any more, or that a request found in the cache and
    /// others may read too. They count as held and come back with no request, until the next count.
    unsure: u32,
    /// Who reads which page changed since the last count.
    stale: bool,
    /// For each request, how many pages it alone will give back, by the last count.
    exclusive_counts: Vec<u32>,
    /// A clock for the use of pages: it advances with each iteration, and for each prompt that uses
    /// its pages.
    use_clock: u64,
    /// How often pages entered or left the cache. What was found for a prompt holds until the next
    /// time ([`One::looked_at`]).
    changes: u64,
    /// How many pages were missing that a request needs for the next batch: in the stores that
    /// keep every page, and in the sliding-window stores.
    lack: [u32; 2],
    /// Some request lacked pages in a sliding-window store, and no batch went since in which none
    /// did.
    waits_for_window_pages: bool,
    /// How many pages those requests take that found too few in the first kind of store, since a
    /// request takes some at once ([`coral_server_scheduling_policy::Knobs::pages_at_once`]). In a
    /// sliding-window store it takes only what it needs.
    wish: u32,
    /// How many pages were missing where the pass after that batch writes. The batch goes without
    /// them, but the pass does not write there: the draft model's positions stay unwritten, and
    /// later draft tokens of the request are worse for it.
    pass_lacks: u32,
    /// How texts keep their states in a session that keeps prefixes, or is to be asked to. `None`:
    /// it keeps none.
    keeps: Option<StatesKept>,
    /// The model keeps a state for each request.
    recurrent_states: bool,
    /// Where prompts keep a state on the way, once the cache is there.
    pub(super) way: MidPromptStates,
    /// `inside`: a prompt can keep the state after its last whole page while a batch runs past it,
    /// whichever plan takes it ([`BatchExecutor::keeps_mid_prompt_state`]), and there is no draft
    /// model. With one, such a state would be kept before it is known whether the pass after that
    /// batch wrote ([`BatchScheduler::unwritten`]). `unplaced`: how many such states found no
    /// place so far.
    inside: bool,
    unplaced: u64,
    /// A batch came back, with none left in flight, since full pages last entered the cache.
    due: bool,
    /// The pages that were short when the cache was last asked are free, or will be when the batch
    /// in flight ends.
    gives: bool,
    /// The cache had too few pages to evict when some were to be kept free. It is not asked for
    /// that again until a request has ended or a copy has finished: a page that enters the cache is
    /// still read by the request that wrote it.
    dry: bool,
    /// How many states the session can keep while no request has a slot, as the start computed. 0:
    /// the start does not say.
    kept_states: u64,
}

impl Marks {
    /// A look-up now.
    fn look(&self) -> Look {
        Look {
            now: self.use_clock,
            changes: self.changes,
        }
    }

    /// Pages entered or left the cache: what was found for any prompt holds no longer.
    pub(super) fn cache_changed(&mut self) {
        self.changes += 1;
    }

    /// The session is to keep prefixes. `recurrent_states`: the model keeps a state for each
    /// request, and texts keep theirs as `how` says.
    pub(super) fn asked(recurrent_states: bool, how: StatesKept) -> Self {
        Marks {
            keeps: Some(how),
            recurrent_states,
            ..Marks::default()
        }
    }

    /// Whether the session keeps prefixes, or is to be asked to.
    pub(super) fn keeps(&self) -> bool {
        self.keeps.is_some()
    }

    /// The session has places for `recurrent_states` states while no request has a slot, as the
    /// start says.
    pub(super) fn set_recurrent_state_slots(&mut self, recurrent_states: u64) {
        self.kept_states = recurrent_states;
    }

    pub(super) fn unsure(&self) -> u32 {
        self.unsure
    }

    pub(super) fn is_stale(&self) -> bool {
        self.stale
    }

    /// A request is over, or its restore failed: `own` of its `has` pages were counted for it.
    pub(super) fn gone(&mut self, own: u32, has: &mut u32) {
        (*has, self.stale, self.dry) = (0, true, false);
        self.unsure += own;
    }

    /// A request left its slot while batches are in flight; `own` pages were counted for it. Others
    /// may still read them, and then they do not come back with it. So until the pages are counted
    /// again they belong to no request and are not free. Where no pages are shared, they stay
    /// counted for this request and come back with it.
    pub(super) fn leaves(&mut self, own: &mut u32) {
        if self.keeps() {
            self.unsure += std::mem::take(own);
            self.stale = true;
        }
    }

    /// Some request's pages came free, so the pages have to be counted again.
    pub(super) fn counts_anew(&mut self) {
        self.stale = true;
    }

    /// Pages may be evicted now that could not be before.
    pub(super) fn wakes(&mut self) {
        self.dry = false;
    }

    /// Whether the request that was short when the cache was last asked has its pages after the
    /// batch in flight, even if no request ends with it.
    pub(super) fn gives(&self) -> bool {
        self.gives
    }

    /// Starts the count of missing pages for one more batch.
    pub(super) fn lacks_none(&mut self) {
        (self.lack, self.wish, self.pass_lacks) = ([0; 2], 0, 0);
    }

    /// The missing pages so far: those of [`Marks::lacks`], what is wished for beside them, and
    /// those of [`Marks::pass_lacks`].
    pub(super) fn asked_for(&self) -> [u32; 4] {
        [self.lack[0], self.lack[1], self.wish, self.pass_lacks]
    }

    /// Sets the missing pages, in the order of [`Marks::asked_for`].
    pub(super) fn asks_for(&mut self, pages: [u32; 4]) {
        let [whole, windowed, wish, pass] = pages;
        (self.lack, self.wish, self.pass_lacks) = ([whole, windowed], wish, pass);
    }

    /// Whether the session had too few pages for some request since [`Marks::lacks_none`].
    pub(super) fn lack(&self) -> bool {
        self.lack != [0; 2]
    }

    /// Whether some request lacked pages of the sliding-window store since then.
    pub(super) fn lacks_windowed_pages(&self) -> bool {
        self.lack[1] > 0
    }

    /// A request lacks `n` pages that it needs, and would take `wish` if they were there; and it
    /// lacks `windowed_pages` in the sliding-window store.
    pub(super) fn lacks(&mut self, n: u32, wish: u32, windowed_pages: u32) {
        if n > 0 {
            (self.lack[0], self.wish) = (self.lack[0] + n, self.wish + wish);
        }
        self.lack[1] += windowed_pages;
        self.waits_for_window_pages |= windowed_pages > 0;
    }

    /// Whether some request waits for pages of a sliding-window store, also since the last batch:
    /// answers take their pages before a prompt is asked again.
    pub(super) fn waits_for_window_pages(&self) -> bool {
        self.waits_for_window_pages
    }

    /// A batch went.
    pub(super) fn went(&mut self) {
        self.waits_for_window_pages = self.lacks_windowed_pages();
    }

    /// The pass after the batch lacks `n` pages, beside those of [`Marks::lacks`].
    pub(super) fn pass_lacks(&mut self, n: u32) {
        self.pass_lacks += n;
    }
}

/// How many tokens have pages in the cache, on the device or in host memory, but no state after
/// them, so that they run again however much room there is. Tokens before a state in host memory
/// are not counted: if they run again, a place on the device was missing or their copy failed.
pub(super) fn without_state(x: &PrefixLookup) -> u32 {
    x.reached
        .saturating_sub(x.reusable_tokens.max(x.restorable_tokens))
}

impl One {
    /// Looks up what the cache has of its prompt, and marks those pages as used `now`. **This takes
    /// time in proportion to the prompt's length**, so it is done after a launch, or when the
    /// request gets its slot. If the cache has more than this request can use, two texts part
    /// there, and others may continue from that place. So its state is kept there too. Returns
    /// whether more or less of its prompt was found than the last time.
    fn look<S: BatchExecutor>(&mut self, h: &mut S, Look { now, changes }: Look) -> bool {
        let had = self.held_tokens();
        let x = h.lookup_prefix(self.root, now).unwrap_or_default();
        self.host_prefix.found(&x);
        self.host_prefix.note_missing_window_pages(|| {
            h.missing_window_pages(self.root, now)
                .map(|n| u32::try_from(n).unwrap_or(u32::MAX))
        });
        (
            self.stops[0],
            self.known,
            self.stateless,
            self.looked_at,
            self.last_used_at,
        ) = (
            x.found,
            x.reusable_tokens,
            without_state(&x),
            Some(changes),
            now,
        );
        self.held_tokens() != had
    }

    /// How many tokens are looked up in the cache: those of its prompt but the last one, which runs
    /// in any case. Tokens that it emitted before it was preempted are not among them.
    fn asked_of(&self) -> u32 {
        let prompt = if self.seam > 0 {
            self.seam
        } else {
            self.prompt
        };
        prompt.saturating_sub(1)
    }

    /// Its tokens up to a stop went in, and its state here is to be kept.
    pub(super) fn at_a_stop(&self) -> bool {
        self.pos > 0 && self.pos < self.prompt && self.stops.contains(&self.pos)
    }

    /// If its part of the next batch begins at a page's start and goes past the end of the last
    /// page that an equal prompt can use, returns that end: the batch keeps the state there on the
    /// way.
    pub(super) fn leaves_mid_prompt_state(&self, page: u32) -> Option<u32> {
        let end = self.asked_of() / page * page;
        let goes_past =
            self.pos.is_multiple_of(page) && self.pos < end && end < self.pos + self.take;
        (self.mid_prompt_state && goes_past).then_some(end)
    }

    /// Whether its first `tokens` are not available to others yet: some of them did not go, the
    /// state after them is not kept yet, or the batch that ran the last of them or makes that
    /// state is still in flight, so that no request can find the last page before them. `oldest`:
    /// the oldest batch that is still in flight.
    fn still_runs(&self, tokens: u32, oldest: Option<InvocationIdWire>) -> bool {
        let completed =
            |invocation: Option<InvocationIdWire>| oldest.is_none() || invocation < oldest;
        let ran = self
            .prefill_batches
            .iter()
            .find(|(upto, _)| *upto >= tokens)
            .is_none_or(|(_, invocation)| completed(*invocation));
        self.pos < tokens
            || !ran
            || self.pos == tokens && self.at_a_stop()
            || self.kept.0 >= tokens && !completed(self.kept.1)
    }

    /// Makes its prompt stop after `tokens` for a request that waits for them. If another one waits
    /// for fewer, it stops there first.
    fn stops_behind(&mut self, tokens: u32) {
        self.stops[2] = if self.stops[2] > self.pos {
            self.stops[2].min(tokens)
        } else {
            tokens
        };
    }

    /// Where its prompt stops next. 0: nowhere.
    pub(super) fn next_stop(&self) -> u32 {
        let [parts, end, waited] = self.stops;
        // If a piece happens to end there it still counts as a stop ([`One::at_a_stop`]), since the
        // batch itself keeps only a state that it goes past.
        let own = if self.mid_prompt_state {
            [if parts == end { 0 } else { parts }, 0]
        } else {
            [parts, end]
        };
        own.into_iter()
            .chain([waited, self.seam])
            .filter(|s| *s > self.pos)
            .min()
            .unwrap_or(0)
    }
}

impl<S: BatchExecutor> BatchScheduler<S> {
    /// Asks the session once to keep prefixes, if this scheduler is to. **A draft network's cached
    /// positions are shared with the pages that they lie in**, also where each is made from a token
    /// and the token after it ([`crate::Drafter::needs_next_token`]): only full pages are shared,
    /// and the last position of a page is always made without the token after it
    /// (`fill_draft_batch`). So whoever finds a page finds the positions that its own passes would
    /// have made. With states, the batches before a kept state each had their pass
    /// ([`Self::unwritten`]). Without them a page may have positions that no pass wrote, if one was
    /// refused: later draft tokens are worse for it, and no output token is wrong.
    pub(super) fn open_cache(&mut self, h: &mut S) -> Result<(), String> {
        self.marks.pages = SharedPages::new(self.knobs.pages);
        let (Some(how), Some(s)) = (self.marks.keeps, &mut self.request_slots) else {
            return Ok(());
        };
        if self.marks.recurrent_states {
            states_each_fits(how.tokens_between_states, self.knobs.chunk)?;
            self.marks.way = MidPromptStates::of(how.tokens_between_states, &self.knobs);
            self.marks.inside = self.passes.is_none() && h.keeps_mid_prompt_state();
        }
        h.enable_prefix_reuse(
            s,
            StatesKept {
                tokens_between_states: self.marks.way.each,
                ..how
            },
        )?;
        let said = if self.marks.recurrent_states {
            self.marks.kept_states
        } else {
            0
        };
        let want = u32::try_from(said).unwrap_or(u32::MAX);
        let there = if want > 0 {
            h.recurrent_state_places_for(s, want, 0, 0)
        } else {
            0
        };
        if there < want {
            return Err(format!(
                "the prefix cache has places for {there} kept states and not for the {said} that the start counts"
            ));
        }
        let passes = self
            .passes
            .as_ref()
            .is_some_and(super::passes::Passes::has_network);
        self.transfers
            .opens(h.max_copies(), self.knobs.pages, passes);
        Ok(())
    }

    /// **Requests that begin with the same tokens run them once.** Whether the `i`th in line should
    /// wait for a request that has a slot and is to run whole pages that its own prompt begins
    /// with. Otherwise each would run them into pages of its own, and the cache keeps those of only
    /// one request. With states, the other request stops after them, so that its state is kept
    /// there and the waiting one continues from it: the cache takes no pages of one request behind
    /// those of another, and so would not keep the state that a later question needs. Without
    /// states no piece of a prompt is cut for this, and the waiting request goes on once the batch
    /// that ran the last of the tokens is over.
    ///
    /// This is asked anew each time that request slots are assigned, since the other request may be
    /// over by then, or have no page to run in. A request that only comes behind older prompts gets
    /// its turn. The prompts are compared once.
    pub(super) fn waits_for_shared_prefix(&mut self, h: &mut S, i: usize) -> bool {
        let (true, page) = (self.marks.keeps(), self.knobs.page.max(1)) else {
            return false;
        };
        let recurrent_states = self.marks.recurrent_states;
        let oldest = self.oldest();
        let Some(o) = self.waiting.get_mut(i) else {
            return false;
        };
        if let Some(b) = &mut o.behind {
            if let Some(a) = self.ones[b.request_slot.index()].as_mut().filter(|a| {
                a.root == b.root && a.still_runs(b.tokens, oldest) && !a.draft_cache_invalid
            }) {
                if a.pos < b.tokens {
                    b.stuck += u32::from(!a.runs && !a.is_restoring());
                    if recurrent_states {
                        a.stops_behind(b.tokens);
                    }
                }
                return b.stuck <= PATIENCE;
            }
            o.behind = None;
        }
        // The last token of a prompt runs in any case.
        let whole = |prompt: u32| prompt.saturating_sub(1) / page * page;
        if o.looked_at != Some(self.marks.changes) && o.look(h, self.marks.look()) {
            (self.line, self.in_order) = (None, false);
        }
        let mut most = (o.known, None);
        for (request_slot, a) in
            (0u16..)
                .map(RequestSlot)
                .zip(&mut self.ones)
                .filter_map(|(request_slot, a)| {
                    Some((request_slot, a.as_mut().filter(|a| !a.draft_cache_invalid)?))
                })
        {
            let upto = whole(o.prompt).min(whole(a.prompt));
            if upto > most.0.max(a.pos) {
                let same = (h.common_prefix_len(a.root, o.root) / page * page).min(upto);
                if same > most.0.max(a.pos) {
                    most = (same, Some((request_slot, a)));
                }
            }
        }
        let (tokens, Some((request_slot, a))) = most else {
            return false;
        };
        o.behind = Some(WaitsFor {
            request_slot,
            root: a.root,
            tokens,
            stuck: 0,
        });
        if recurrent_states {
            a.stops_behind(tokens);
        }
        true
    }

    /// Whether `o` waits for a request whose tokens will still not be there once the oldest batch
    /// in flight is over, since they have to run yet or a later batch runs them.
    pub(super) fn is_behind(&self, o: &One) -> bool {
        let there = |b: &WaitsFor| {
            self.ones[b.request_slot.index()]
                .as_ref()
                .filter(|a| a.root == b.root)
        };
        // The batch that is the oldest then.
        let then = self.out.get(1).map(|out| out.invocation);
        o.host_prefix.lacks()
            || o.behind
                .is_some_and(|b| there(&b).is_some_and(|a| a.still_runs(b.tokens, then)))
    }

    /// `o` has just got `request_slot`, and continues after what the cache has of its prompt.
    pub(super) fn begins(&mut self, h: &mut S, request_slot: RequestSlot, o: &mut One) {
        if !self.marks.keeps() {
            return;
        }
        let page = self.knobs.page.max(1);
        let mut at = PrefixReuse::Stale;
        // The prompt is looked up again if a page entered or left the cache since the last lookup,
        // or if a fault removed pages. The result then holds, since nothing else runs beside this.
        let fetch = self.fetches(h, o);
        let Some(s) = &mut self.request_slots else {
            return;
        };
        if fetch {
            at = h.begin_restore(s, request_slot);
        }
        let comes = matches!(at, PrefixReuse::Restoring(_));
        if o.looked_at == Some(self.marks.changes) && !comes {
            at = h.resume_from_prefix(s, request_slot);
        }
        if at == PrefixReuse::Stale {
            let _it_has_its_slot = o.look(h, self.marks.look());
            at = h.resume_from_prefix(s, request_slot);
        }
        o.host_prefix.gets_request_slot(comes, self.went.batches);
        if comes {
            self.transfers.restore_started();
        }
        if self.marks.recurrent_states {
            // Others may continue where the cache has more than this request can use, since two
            // texts part there, and after the last page that an equal prompt can use. A request for
            // a single token is over with the batch that has the end of its prompt. No batch
            // follows, and its pages enter the cache only after the next one, so its prompt stops
            // at that page all the same. `places` includes the draft tokens that one batch may run
            // past its last token.
            o.mid_prompt_state = self.marks.inside
                && o.places > o.prompt + self.knobs.steps_per_batch.saturating_sub(1);
            if self.marks.inside {
                h.set_leaves_recurrent_state(s, request_slot, o.mid_prompt_state);
            }
            o.stops[1] = o.asked_of() / page * page;
            self.events.found_without_state(o.stateless);
            self.events
                .states_evicted_without_offload(h.states_evicted_without_offload());
        } else {
            o.stops = [0; 3];
        }
        // A request that is being restored has all its pages too, and runs once they are written.
        if let PrefixReuse::Hit(tokens) | PrefixReuse::Restoring(tokens) = at {
            (o.pos, o.has, o.own) = (tokens, tokens.div_ceil(page), 0);
            // In a sliding-window store it has only the last of them. The others count as having
            // left before it came.
            (o.windowed_pages, o.windowed_pages_released) = (
                o.has,
                o.has
                    .saturating_sub(self.listed_windowed_pages(h, request_slot)),
            );
            self.marks.unsure += o.has;
            self.marks.stale |= o.has > 0;
            // The state that it continues from is kept already, and others may read it.
            o.kept = (tokens, None);
            o.stops
                .iter_mut()
                .filter(|x| **x <= tokens)
                .for_each(|x| *x = 0);
        }
    }

    /// Counts again which request each page belongs to, if that changed: the youngest that reads
    /// it, so it comes back when all its readers are over.
    pub(super) fn count_pages(&mut self, h: &S) {
        if !self.marks.keeps() {
            // No pages are shared.
            (self.marks.unsure, self.marks.stale) = (0, false);
            return;
        }
        let (true, Some(store)) = (self.marks.stale, self.stores.first()) else {
            return;
        };
        let [written, _] = self.written_by_copies();
        let (n, m) = (self.slots_oldest_first.len(), &mut self.marks);
        m.exclusive_counts.clear();
        m.exclusive_counts.resize(n, 0);
        let own = &mut m.exclusive_counts;
        let ones = &self.ones;
        let lists = self.slots_oldest_first.iter().rev().map(|request_slot| {
            let (all, has) = (
                h.request_pages(store.store, *request_slot),
                ones[request_slot.index()].as_ref().map_or(0, |o| o.has),
            );
            // A page that is not in every store yet is counted once it is.
            &all[..all.len().min(has as usize)]
        });
        let _all = m.pages.count(lists, |i, k| own[n - 1 - i] = k);
        for (request_slot, own) in self.slots_oldest_first.iter().zip(&m.exclusive_counts) {
            if let Some(o) = &mut self.ones[request_slot.index()] {
                o.own = *own;
            }
        }
        // The pages of a request that is over while batches are in flight are free only when those
        // are, and it is in none of the slots counted here. So they belong to no request and are
        // not free. This counts too many if others read some of them, never too few.
        let late = self.departed.iter_mut().map(|l| {
            l.one.own = 0;
            // A request whose copies are in flight is counted with them.
            if l.one.is_restoring() {
                0
            } else {
                l.one.has
            }
        });
        (m.unsure, m.stale) = (late.sum::<u32>() + written, false);
    }

    /// Before the next batch goes: makes places for the states where some of its prompts stop
    /// ([`Self::state_save_counts`], counted when the pieces were chosen), and for those that some
    /// of its parts keep while they run on ([`Self::mid_prompt_saves`], where the session
    /// [does so](BatchExecutor::keeps_mid_prompt_state)). The batch itself takes the second kind,
    /// so these come first. Kept states that no request is about to read are given up for them, so
    /// this is done while the batch before runs, or with nothing in flight. After the launch no
    /// state is given up: [`Self::hold_states`] takes the places that are there, and a state that
    /// finds none is counted.
    pub(super) fn makes_places(&mut self, h: &mut S) {
        let [stops, way] = self.state_save_counts;
        // A state that a part keeps inside the batch is the last one of its prompt, as where a
        // prompt stops.
        let last = stops + self.mid_prompt_saves;
        if let (true, Some(s)) = (
            last + way > 0 && self.marks.keeps() && self.marks.recurrent_states,
            &mut self.request_slots,
        ) {
            let _there = h.recurrent_state_places_for(s, last, way, 0);
        }
    }

    /// After the tokens of a batch were delivered: with nothing in flight its full pages are due
    /// to enter the cache.
    pub(super) fn pages_due(&mut self) {
        self.marks.due |= self.marks.keeps() && self.oldest().is_none();
    }

    /// After a launch, or, with speculative decoding, after the pass that belongs to the batch:
    /// keeps the states where prompts stopped for others. **The batch that makes them may still
    /// run**: whatever is submitted next reads such a state after it on the queue, and writes to
    /// another place. With speculative decoding no batch is in flight here, and
    /// [`Self::unwritten`] has said whose state must not be kept. A state that finds no place is
    /// lost to others, and its request goes on.
    pub(super) fn hold_states(&mut self, h: &mut S) {
        if self.marks.recurrent_states {
            self.events
                .states_evicted_without_offload(h.states_evicted_without_offload());
        }
        // The batch itself took the places for the states that its parts keep inside it, and the
        // session counts those that found none.
        if std::mem::take(&mut self.left) > 0 {
            let none = h.ways_unplaced();
            (self.marks.unplaced..none).for_each(|_| self.events.state_not_kept());
            self.marks.unplaced = none;
        }
        // A batch in which no prompt stops has nothing to hold.
        let (stopped, invocation) = std::mem::take(&mut self.stopped);
        if stopped == 0 {
            return;
        }
        // Only for requests that were in this batch: the page of any other entered the cache long
        // ago, so no request would find a state kept for it now, and its unit would stay with the
        // slot. What the next pick gave a request says nothing about this.
        let ran = |o: &One| o.last == invocation;
        let (true, Some(s)) = (
            self.marks.keeps() && self.marks.recurrent_states,
            &mut self.request_slots,
        ) else {
            return;
        };
        for (request_slot, o) in (0u16..).map(RequestSlot).zip(&mut self.ones) {
            if let Some(o) = o.as_mut().filter(|o| ran(o) && o.at_a_stop()) {
                o.stops
                    .iter_mut()
                    .filter(|x| **x == o.pos)
                    .for_each(|x| *x = 0);
                if h.keep_recurrent_state(s, request_slot) {
                    o.kept = (o.pos, o.last);
                } else {
                    self.events.state_not_kept();
                }
            }
        }
        // The states on the way come last, so that with one place too few no text loses its last
        // state for them.
        let way = self.marks.way;
        for (request_slot, o) in (0u16..).map(RequestSlot).zip(&mut self.ones) {
            if let Some(o) = o
                .as_mut()
                .filter(|o| ran(o) && o.pos < o.prompt && way.stays(o, o.pos))
            {
                if h.keep_recurrent_state(s, request_slot) {
                    o.kept = (o.pos, o.last);
                }
            }
        }
    }

    /// No pass wrote after a batch that ran a step of `request_slot`, whose request is that of
    /// `root`. So the draft network's positions for those steps are whatever the pages' last user
    /// left there, and no state of the request is kept from there on. Returns whether one could be
    /// kept until now.
    pub(super) fn unwritten(&mut self, request_slot: RequestSlot, root: StepIdWire) -> bool {
        let Some(o) = self.ones[request_slot.index()]
            .as_mut()
            .filter(|o| o.root == root)
        else {
            return false;
        };
        o.stops = [0; 3];
        !std::mem::replace(&mut o.draft_cache_invalid, true)
    }

    /// The draft output for the request in slot `request_slot` was invalid
    /// ([`DraftOutput::has_invalid_output`](crate::DraftOutput::has_invalid_output)): a number was
    /// not finite, or its tokens look as if one was. The request continues, but its pages may hold
    /// such a number, so they leave the prefix cache and no later request continues from them.
    pub(super) fn invalidate_pages_with_invalid_drafts(
        &mut self,
        h: &mut S,
        request_slot: RequestSlot,
    ) {
        if let (true, Some(s)) = (self.marks.keeps(), &mut self.request_slots) {
            h.invalidate_cached_prefix(s, request_slot);
        }
        if let Some(o) = &mut self.ones[request_slot.index()] {
            (o.stops, o.draft_cache_invalid) = ([0; 3], true);
        }
        self.marks.cache_changed();
    }

    /// Puts the full pages whose tokens were judged into the cache, for later requests with the
    /// same tokens. Called after a launch, or right before slots are assigned
    /// ([`Self::look_first`]).
    pub(super) fn keep(&mut self, h: &mut S) {
        self.marks.use_clock += 1;
        self.marks.due = false;
        let Some(s) = &mut self.request_slots else {
            return;
        };
        if self.marks.keeps() && h.cache_full_pages(s, self.marks.use_clock) > 0 {
            self.marks.cache_changed();
        }
        self.count_pages(h);
    }

    /// Evicts pages that no request reads: if a page was short, after a launch or right before one;
    /// or if few are free, only while a batch is in flight. With a batch in flight, the first
    /// requests in line mark their pages as used first, the very first last, so that what it needs
    /// is evicted last. With nothing in flight no prompt is looked up, since the devices stand
    /// idle: then the last use counts ([`Self::look_ahead`]). Returns whether a store in which a
    /// page was short has enough pages now, or more than it had.
    pub(super) fn makes_room(&mut self, h: &mut S) -> bool {
        let lack = [
            self.marks.lack[0] + self.marks.pass_lacks,
            self.marks.lack[1],
        ];
        self.marks.gives = false;
        if !self.marks.keeps() {
            return false;
        }
        let free =
            |h: &S, of: &[StoreSchema]| of.iter().filter_map(|s| h.free_page_count(s.store)).min();
        let was = free(h, &self.stores);
        // An evicted page is free once all batches in flight are over, so with more of them more
        // pages are kept free for requests that arrive meanwhile.
        let depth = u32::try_from(self.knobs.depth).unwrap_or(u32::MAX).max(1);
        let low = FREE_TOKENS
            .div_ceil(self.knobs.page.max(1))
            .saturating_mul(depth);
        let low = low.min(self.knobs.pages / 64 * depth.min(2)) as usize;
        // Only with a batch in flight, since it takes time. A model without pages is never short
        // of them. In a sliding-window store none are kept free: a prompt needs few there.
        let few = !self.out.is_empty() && !self.marks.dry && was.is_some_and(|n| n < low);
        let short = lack != [0; 2];
        if !short && !few {
            return false;
        }
        let was = was.unwrap_or(0);
        let first = if self.out.is_empty() {
            0
        } else {
            self.waiting.len().min(AHEAD)
        };
        self.line_looks(h, first);
        // What was found for any request no longer holds once pages were evicted.
        self.marks.cache_changed();
        let Some(s) = &mut self.request_slots else {
            return false;
        };
        let (windowed_stores, windowed_store_pages) = self
            .windowed_stores
            .as_ref()
            .map_or((&[][..], 0), |n| (n.stores(), n.pages()));
        // Some more than what is short, so that not every iteration has to ask. A store that is not
        // short keeps what it has: the pages that a long prompt needs are not taken from the
        // sliding-window store, where it needs few.
        let some = |of: u32, pages: u32| of.max(ROOM.min(pages / 64)) as usize;
        // The minimum that they need would not do: the first of them takes at once what the next
        // one lacks.
        let want = if lack[0] == 0 && !few {
            0
        } else {
            some(self.marks.wish + self.marks.pass_lacks, self.knobs.pages).max(if few {
                was + low
            } else {
                0
            })
        };
        let windowed_want = if lack[1] == 0 {
            0
        } else {
            some(lack[1], windowed_store_pages)
        };
        let windowed_was = free(h, windowed_stores).unwrap_or(0);
        // A page that is evicted while a batch runs is free once that batch is over, so the
        // session says how many are free or will be.
        let (went, there) = h.evict_for_room(s, want, windowed_want);
        self.events.pages_evicted(went);
        self.transfers.heard(want, there.0);
        self.transfers.heard(windowed_want, there.1);
        // More pages are asked for than are short, so the short requests may get theirs even if
        // fewer come. If only the reserve was asked for, it meets no request's need.
        let enough = |there: Option<usize>, lack: u32| there.is_none_or(|n| n >= lack as usize);
        self.marks.gives = short && enough(there.0, lack[0]) && enough(there.1, lack[1]);
        self.marks.dry = few && there.0.is_some_and(|n| n < want);
        // This counts only what is free right now, so with a batch in flight the answer is mostly
        // no. Then the next batch is picked after the wait, which brings those pages. One store
        // that was short is enough: a request that lacks a page only there gets it, and what is
        // still short is counted again when pages are given out.
        let gave = |lack: u32, was: usize, is: Option<usize>| {
            lack > 0 && is.is_none_or(|n| n >= lack as usize || n > was)
        };
        let room = gave(lack[0], was, free(h, &self.stores))
            || gave(lack[1], windowed_was, free(h, windowed_stores));
        if room {
            self.marks.lacks_none();
        }
        room
    }

    /// Before the first `n` in line get a request slot: puts the pages of the last batch into the
    /// cache, since these requests would otherwise run those tokens again. With states, up to
    /// [`AHEAD`] of the requests are looked up if a page entered or left the cache since their last
    /// lookup. Otherwise the first of them could take the place of a state that the next one
    /// continues from. Without states each is looked up when it gets its slot. If the first one has
    /// no room none is looked up, since slots may stay free for long while pages are short.
    pub(super) fn look_first(&mut self, h: &mut S, n: usize) {
        if self.marks.keeps() && self.marks.due {
            self.keep(h);
        }
        if self.marks.keeps() && self.marks.recurrent_states && self.has_pages_to_admit(0) {
            let mut changed = false;
            for o in self
                .waiting
                .iter_mut()
                .take(n.min(AHEAD))
                .filter(|o| o.looked_at != Some(self.marks.changes))
            {
                changed |= o.look(h, self.marks.look());
            }
            self.line_changed(changed);
        }
    }

    /// Marks what the first `n` in line need as used, the first one's last: of all that no request
    /// reads, that is evicted last.
    pub(super) fn line_looks(&mut self, h: &mut S, n: usize) {
        let mut changed = false;
        for o in self.waiting.iter_mut().take(n).rev() {
            self.marks.use_clock += 1;
            changed |= o.look(h, self.marks.look());
        }
        self.line_changed(changed);
    }

    /// Looks up the `i`th in line, if a page entered or left the cache since its last lookup.
    pub(super) fn looks(&mut self, h: &mut S, i: usize) {
        let changed = self
            .waiting
            .get_mut(i)
            .filter(|o| self.marks.keeps() && o.looked_at != Some(self.marks.changes))
            .is_some_and(|o| o.look(h, self.marks.look()));
        self.line_changed(changed);
    }

    /// The last work after a launch: looks up a few waiting requests, those first whose pages were
    /// marked as used longest ago. So a new arrival comes first, and then each in turn, however
    /// long the line is. The pages that they need are kept longer than those of chats that no
    /// request asks for.
    pub(super) fn look_ahead(&mut self, h: &mut S) {
        if !self.marks.keeps() {
            return;
        }
        let mut changed = false;
        for _ in 0..LOOKS {
            let next = self
                .waiting
                .iter_mut()
                .filter(|o| o.looked_at != Some(self.marks.changes))
                .min_by_key(|o| o.last_used_at);
            let Some(o) = next else { break };
            self.marks.use_clock += 1;
            changed |= o.look(h, self.marks.look());
        }
        self.line_changed(changed);
    }
}

#[cfg(test)]
#[path = "marks_tests.rs"]
mod tests;
