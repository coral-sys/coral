//! **Offload to the host cache and restore**, as the scheduler asks for them: when pages and states
//! are copied there and when they are restored. All of it is advice: the session decides which copy
//! is submitted, what it holds and which request may run after it
//! ([`BatchExecutor::submit_offload`], [`BatchExecutor::submit_restore`],
//! [`BatchExecutor::poll_transfers`]). In a session without a host cache there is nothing to copy,
//! and nothing here does anything.
//!
//! With a draft model, "after a launch" means after the launch of its pass, except where copies
//! have a queue of their own: a pass reads what the batch right before it left, and a copy is a
//! submission too.
//!
//! - **Offload**: after each launch one *piece*, some pages of a text that no request reads, chosen
//!   by the session, while no other piece is in flight. Where copies have a queue of their own
//!   beside the passes of a draft model, the piece goes right after the step, before its pass, and
//!   is over before that step's tokens are due ([`BatchScheduler::moves`]).
//! - **Restore**: a request whose text reaches further in host memory than on the device gets a
//!   request slot once there is room for all that it lacks, and takes all of it at once, so no
//!   other request can push it out again. It has no part in a batch until the host has seen the
//!   end of its copies. The others go on. To make room the cache evicts what no request reads. A
//!   request that finds no room that way starts after what is on the device.
//!
//! **Room is asked of each store of pages** ([`Room`]): in stores that keep every page, for the
//! pages that are not on the device, and in sliding-window stores for the last ones of them. A
//! request that took a slot with room in the first kind alone would wait for others while it holds
//! what those others need.
//!
//! **Room made for a waiting request is for that request, and never includes what running requests
//! need.** Those take pages of a sliding-window store at each step. If their next pages were
//! counted as free, the room made after a launch would be short by a few pages when that batch is
//! over, and the request would wait forever. So beside such a store their next pages do not count
//! as free for it ([`BatchScheduler::next_takes`]), and room is made for both after each launch.
//! Once the room is there, or will be after that batch, request slots are assigned before the next
//! batch goes ([`BatchScheduler::clears`]).
use super::pace::Direction;
use super::{BeginsAgain, One, BatchScheduler, AHEAD, CLIENT_READ_SLEEP};
use crate::scheduler::NextIteration;
use crate::BatchExecutor;
use coral_server_scheduling_policy::Window;
use coral_runtime_executor::{CopiesInFlight, PrefixLookup};
use coral_runtime_requests::{RequestSlot, StepIdWire, StoreSchema};
use std::collections::VecDeque;

/// What the scheduler knows of a request's prefix in the host cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct HostPrefix {
    /// How many tokens it could skip if what is in the host cache came back. 0: no more than with
    /// what is on the device.
    tokens: u32,
    /// How many of those tokens have their pages on the device.
    device_tokens: u32,
    /// How many pages of a sliding-window store would come with them. `None`: the session does not
    /// say.
    window_pages: Option<u32>,
    /// Room was asked for.
    asked: bool,
    /// There is room for it once what is in flight is over, so no other request may pass it.
    promised: bool,
    /// Nothing is in flight any more and there is no room: it stops asking, and starts after what
    /// is on the device.
    no_room: bool,
    /// It waits for a request slot until there is room, or until the copy for another request is
    /// over.
    lacks: bool,
    /// The slot and the root of a request whose copies restore tokens that this one's text begins
    /// with.
    same: Option<(RequestSlot, StepIdWire)>,
    /// It has a request slot, and its copies are not over.
    restoring: bool,
    /// How many batches had been submitted when it got a request slot.
    since: u64,
}

impl HostPrefix {
    /// Takes over what the last lookup found. `device_tokens`: how many tokens of its own path have
    /// pages on the device. Another prompt with equal tokens may have more there, but none of those
    /// pages is its own.
    pub(super) fn found(&mut self, x: &PrefixLookup) {
        (self.tokens, self.device_tokens) = if x.restorable_tokens > x.reusable_tokens {
            (
                x.restorable_tokens,
                x.device_tokens.min(x.restorable_tokens),
            )
        } else {
            (0, 0)
        };
    }

    /// Notes how many pages it lacks in a sliding-window store
    /// ([`BatchExecutor::missing_window_pages`]).
    pub(super) fn note_missing_window_pages(&mut self, lacks: impl FnOnce() -> Option<u32>) {
        self.window_pages = if self.wants() { lacks() } else { None };
    }

    /// It would be restored, if there is room.
    fn wants(&self) -> bool {
        self.tokens > 0 && !self.no_room
    }

    /// How many tokens of its text it has after the restore, if it wants one. 0: it wants none.
    pub(super) fn reaches(&self) -> u32 {
        if self.wants() {
            self.tokens
        } else {
            0
        }
    }

    /// How many pages of `page` tokens have to be free for that.
    fn needs(&self, page: u32) -> usize {
        let page = page.max(1);
        if self.wants() {
            (self.tokens / page - self.device_tokens / page) as usize
        } else {
            0
        }
    }

    /// How many pages of the sliding-window store have to be free: what the session said, or else
    /// all that a step after those tokens reads. 0 without such a store.
    fn window_pages_needed(&self, window: Option<Window>) -> usize {
        let Some(w) = window.filter(|_| self.wants()) else {
            return 0;
        };
        let end = self.tokens / w.cells.max(1);
        self.window_pages.unwrap_or(end - w.back(end)) as usize
    }

    /// What it had in the host cache does not come: it starts after what is on the device, and does
    /// not ask again.
    fn without_host_copy() -> HostPrefix {
        HostPrefix {
            no_room: true,
            ..HostPrefix::default()
        }
    }

    /// It got a request slot, with copies to come or without.
    pub(super) fn gets_request_slot(&mut self, restoring: bool, batches: u64) {
        self.since = batches;
        (self.lacks, self.promised, self.restoring) = (false, false, restoring);
    }

    /// The room that it was promised is there, and it may get a request slot. If another request
    /// takes some of the room first, it asks for the rest.
    fn room_came(&mut self) {
        (self.lacks, self.promised, self.asked) = (false, false, false);
    }

    /// It waits for room, or for the copy of another request.
    pub(super) fn lacks(&self) -> bool {
        self.lacks
    }

    /// It waits and its room will come. A request that passed it would take that room.
    pub(super) fn is_next(&self) -> bool {
        self.lacks && self.promised
    }
}

/// The pages that are free now for a request to be restored: of the stores that keep every page and
/// of the sliding-window stores, each in the store with the fewest.
#[derive(Clone, Copy)]
struct Room {
    whole: usize,
    windowed: usize,
    page: u32,
    window: Option<Window>,
}

impl Room {
    /// Whether all that `prefix` would bring back has a place.
    fn fits(&self, prefix: &HostPrefix) -> bool {
        prefix.needs(self.page) <= self.whole
            && prefix.window_pages_needed(self.window) <= self.windowed
    }
}

/// A request that left its slot while its copies were in flight. **The copies still write its
/// pages, so these belong to no request and are not free** until the session names the slot,
/// whatever batches are over by then.
#[derive(Clone, Copy, Debug)]
struct Gone {
    request_slot: RequestSlot,
    /// Its pages in the stores that keep every page, and those in its list in the sliding-window
    /// store.
    pages: u32,
    windowed: u32,
}

/// The copies in flight, as the scheduler counts them, so that no iteration has to go over the
/// active requests for them.
#[derive(Clone, Debug, Default)]
pub(super) struct Transfers {
    /// The most pages in flight at once in each direction. How many go in one iteration is decided
    /// by [`super::pace`], except that a piece may be as large as this where [`Self::counted`] is
    /// false and copies have no queue of their own beside draft passes. Read once from the session.
    /// 0: the session has no host cache, and nothing here is asked again.
    pub(super) most: u32,
    /// The most in flight where nothing counts them ([`Self::counted`]) though the session has room
    /// for more. 0: as many as it has room for.
    pub(super) uncounted: u32,
    /// Nothing is offloaded while one part in `part` of the device's pages is free or is in host
    /// memory too; `enough` is that number of pages. `part` 0: that is not asked.
    pub(super) free_divisor: u32,
    enough: u32,
    /// Copies have a queue of their own.
    pub(super) own_queue: bool,
    /// Copies have a queue of their own and a draft pass follows each step, so a piece is submitted
    /// between the two.
    offload_before_draft_pass: bool,
    /// [`super::pace`] decides how many copies are in flight at once. That is so on the queue of
    /// the steps without draft passes, and on a queue of their own beside draft passes, unless the
    /// start gave a number, which then is the only limit. Elsewhere nothing counts them. Beside
    /// draft passes on the queue of the steps, for example, no step is in flight when copies are
    /// submitted, and the pace does not look at the pass there.
    counted: bool,
    /// The copies in flight, as the session last said, with those submitted since: to host memory,
    /// one at a time, and back, each with one page or state.
    offloads: u32,
    restores: u32,
    /// The pages and states of each of them, the restores with the oldest first. They are reported
    /// once the copy is over, since a session that ends drops those that did not finish.
    offload_size: (u32, u32),
    restore_sizes: VecDeque<(u32, u32)>,
    /// Some waiting requests still had pages to submit when the last turn ended. The session lets
    /// no piece go until all of them are submitted, so no turn is given up for one.
    to_hand_in: bool,
    /// How many requests have slots and wait for their copies.
    waiting_requests: u32,
    /// Requests that left their slot before their copies were over. No other request gets the slot
    /// until the session names it.
    vacated_slots: Vec<Gone>,
    /// A request left its slot or a copy ended since room was asked for, so there may be more now.
    more: bool,
    /// Pages were asked for and too few are there or will be, so the next piece goes whatever
    /// `enough` says. The session evicts no text for lack of room if the text can still be copied.
    lacks: bool,
    /// A piece was asked for because of that last time, and none went: another iteration would not
    /// help.
    tried: bool,
    /// Since this iteration began, a copy or the room made for one changed something.
    pub(super) moved: bool,
}

impl Transfers {
    /// Notes what the opened session says: `most` copies at once and `pages` on the device.
    /// `passes`: a draft pass follows each step.
    pub(super) fn opens(&mut self, most: u32, pages: u32, passes: bool) {
        self.offload_before_draft_pass = self.own_queue && passes;
        // `most > uncounted` only holds where the start gave no number.
        self.counted = self.own_queue == passes && self.uncounted > 0 && most > self.uncounted;
        self.most = if self.counted || self.uncounted == 0 {
            most
        } else {
            most.min(self.uncounted)
        };
        self.enough = pages
            .checked_div(self.free_divisor)
            .map_or(u32::MAX, |n| n.max(1));
    }

    /// Of `want` pages that were asked for, `there` are free or will be, or there is no store that
    /// has to have them. If that is too few, the
    /// next piece is to go, and one more iteration follows for it even if nothing runs. One is
    /// enough: each resting text gets a copy in the end, and where no piece goes there is nothing
    /// left to wait for.
    pub(super) fn heard(&mut self, want: usize, there: Option<usize>) {
        if self.most > 0 && there.is_some_and(|n| n < want) {
            (self.lacks, self.moved) = (true, self.moved || !self.tried);
        }
    }

    /// No copy is in flight.
    fn none(&self) -> bool {
        self.offloads + self.restores == 0
    }

    /// A copy is in flight, or a request slot waits for its own.
    pub(super) fn has_some(&self) -> bool {
        !self.none() || self.waiting_requests > 0 || !self.vacated_slots.is_empty()
    }

    /// One more request has a slot and waits for its copies.
    pub(super) fn restore_started(&mut self) {
        self.waiting_requests += 1;
        self.to_hand_in = true;
    }
}

impl One {
    /// It has a request slot and its copies are not over: it has no part in a batch, and takes no
    /// page.
    pub(super) fn is_restoring(&self) -> bool {
        self.host_prefix.restoring
    }
}

/// Whether the request of `root` is still in this request slot and waits for its copies.
fn still_restoring(ones: &[Option<One>], request_slot: RequestSlot, root: StepIdWire) -> bool {
    ones.get(request_slot.index())
        .and_then(Option::as_ref)
        .is_some_and(|a| a.is_restoring() && a.root == root)
}

impl<S: BatchExecutor> BatchScheduler<S> {
    /// Says whether copies to host memory and back have a queue of their own on the GPU or share
    /// that of the steps. Call it once, before the first request.
    pub fn copies_have_own_queue(mut self, own: bool) -> Self {
        (self.transfers.own_queue, self.pace.shared) = (own, !own);
        self
    }

    /// Limits the pages in flight at once to `most` where nothing else counts them, though the
    /// session has room for more. Without this call, or with 0, only the session's room limits
    /// them.
    pub fn uncounted_copies(mut self, most: u32) -> Self {
        self.transfers.uncounted = most;
        self
    }

    /// What the `i`th in line waits for, if that is a copy or room for its own. Asked when request
    /// slots are assigned.
    pub(super) fn waits_for_memory(&mut self, h: &mut S, i: usize) -> Option<&'static str> {
        if self.transfers.most == 0 {
            return None;
        }
        self.looks(h, i);
        if self.waits_for_a_copy(h, i) {
            return Some("ACopyThatOthersWaitFor");
        }
        self.waits_for_room(h, i).then_some("RoomForItsCopy")
    }

    /// The pages that running requests take next, in a store that keeps every page and in a
    /// sliding-window store. For each decoding request that is the page after its last one,
    /// whichever step begins it, or as many as it takes at once; for the prompts, the pages of the
    /// prompt tokens that one batch has room for. Without a sliding-window store the answer is 0:
    /// there [`BatchScheduler::has_room`] already counts all that a request with a slot takes.
    pub(super) fn next_takes(&self) -> [u32; 2] {
        let Some(windowed) = &self.windowed_stores else {
            return [0; 2];
        };
        let (mut answers, mut reads) = ([0; 2], [0; 2]);
        for o in self
            .ones
            .iter()
            .flatten()
            .filter(|o| !o.is_restoring() && !o.is_through())
        {
            for (e, (has, once)) in [(o.has, self.knobs.pages_at_once), (o.windowed_pages, 1)]
                .into_iter()
                .enumerate()
            {
                if o.is_decoding() {
                    answers[e] += once.max(1).min(o.most.saturating_sub(has));
                } else {
                    reads[e] += o.input.saturating_sub(has);
                }
            }
        }
        [0, 1].map(|e| answers[e] + reads[e].min(windowed.apart()))
    }

    /// **The most pages that the next batch may take from the free ones, or add to those that
    /// [`Self::next_takes`] keeps**: for decoding requests, the pages of those that begin one with
    /// it; for requests with prompt tokens left, those of the prompt tokens that a batch has room
    /// for, and the page after them, since such a request may be decoding then. All this happens
    /// between the request for room and the assignment of the slot that the room is for, so this
    /// much is asked for in addition. Otherwise the waiting request would be short by just what the
    /// others took, and would ask again until a batch came in which no request begins a page. With
    /// decoding requests at every position of a page, no such batch comes before one of them ends.
    ///
    /// Pages of one prompt do not serve another, and each prompt may begin a page with its first
    /// token. In a store that keeps every page, one prompt may take its pages, find none in the
    /// sliding-window store and sit out, and the next one takes its own in the same pass. So there
    /// each prompt is counted with the tokens of a whole batch. **In a sliding-window store only
    /// what one plan takes is counted.** A batch that is composed anew after some request took its
    /// pages may take more, and then the waiting request asks once more. Counting as in the other
    /// store would ask for more than the cache can give when there are several long prompts, and
    /// the request would wait for all of them. Pages that a request takes because its copies end in
    /// between are not counted either: that also costs one more request for room, while counting
    /// them would make every waiting request wait longer for room that few need. Beside such a
    /// store one batch is in flight at a time.
    pub(super) fn takes_now(&self) -> [u32; 2] {
        let Some(windowed) = &self.windowed_stores else {
            return [0; 2];
        };
        let (mut takes, mut reads, mut most) = ([0; 2], 0, windowed.apart());
        for o in self
            .ones
            .iter()
            .flatten()
            .filter(|o| !o.is_restoring() && !o.is_through())
        {
            if let Some((_, whole)) = self.wants(o) {
                let steps = self.pages_for(o.pos + o.open + self.at_once()).min(o.most);
                takes = [
                    takes[0] + whole,
                    takes[1] + steps.saturating_sub(o.windowed_pages),
                ];
            } else {
                let run = self.knobs.pages_at_once.max(1);
                let behind = o.most.saturating_sub(o.input);
                takes[0] +=
                    o.input.saturating_sub(o.has).min(windowed.apart() + run) + run.min(behind);
                takes[1] += 1.min(behind);
                (reads, most) = (reads + o.input.saturating_sub(o.windowed_pages), most + 1);
            }
        }
        [takes[0], takes[1] + reads.min(most)]
    }

    /// What is free now, without what running requests take next.
    fn room(&self, h: &S) -> Room {
        let next = self.next_takes().map(|n| n as usize);
        let least = |of: &[StoreSchema]| {
            of.iter()
                .filter_map(|s| h.free_page_count(s.store))
                .min()
                .unwrap_or(0)
        };
        Room {
            whole: least(&self.stores).saturating_sub(next[0]),
            windowed: self
                .windowed_stores
                .as_ref()
                .map_or(0, |of| least(of.stores()).saturating_sub(next[1])),
            page: self.knobs.page,
            window: self.knobs.window,
        }
    }

    /// Whether `o`, which gets a request slot now, is to be restored from host memory: only if
    /// there is room for all of it.
    pub(super) fn fetches(&self, h: &S, o: &One) -> bool {
        o.host_prefix.wants() && self.room(h).fits(&o.host_prefix)
    }

    /// Whether the `i`th in line, which has been looked up, waits for room for what it would
    /// restore.
    fn waits_for_room(&mut self, h: &S, i: usize) -> bool {
        let room = self.room(h);
        let Some(lacks) = self.waiting.get(i).map(|o| !room.fits(&o.host_prefix)) else {
            return false;
        };
        // Beside a sliding-window store no request passes the first that waits, unless room was
        // already asked for it after a launch and none will come.
        let first = i < AHEAD
            && self.windowed_stores.is_some()
            && !self.waiting.iter().take(i).any(|o| o.host_prefix.lacks);
        let prefix = &mut self.waiting[i].host_prefix;
        prefix.promised |= lacks && first && !prefix.asked;
        prefix.lacks = lacks;
        lacks
    }

    /// After a launch, or with nothing in flight: submits the copies
    /// ([`Self::submit_transfers_now`]). **After a batch that a draft pass follows, only on a
    /// queue of their own**: there the pass may follow copies, but on its own queue it must follow
    /// its batch directly. The piece goes here and not before the launch, where the GPU would
    /// stand idle while this thread submits it. If it ran beside the pass, or as the step ends, it
    /// would hold up the small copy of their tokens for its whole time, since the GPU sends both to
    /// the host in turn. Without a queue of their own all copies wait until that pass was
    /// submitted.
    pub(super) fn moves(&mut self, h: &mut S) {
        if !self.has_pending_draft_pass() {
            self.submit_transfers_now(h, !self.out.is_empty());
        } else if self.transfers.offload_before_draft_pass && self.transfers.most > 0 {
            // Before the restores: whether all earlier ones were submitted is known since the last
            // draft pass.
            self.submit_piece(h, true);
            if self.transfers.waiting_requests > 0 {
                // An offload in flight was submitted just now: a poll would say that it is late.
                if self.transfers.offloads == 0 {
                    self.asks_for_ends(h);
                }
                let most = self.pace.pages_beside_step();
                self.submit_restores(h, true, most);
            }
        }
    }

    /// Lets restored requests run, submits copies back and one piece out, and makes room for the
    /// first in line that waits for it. `runs`: some request goes on, whatever becomes of the
    /// copies.
    pub(super) fn submit_transfers_now(&mut self, h: &mut S, runs: bool) {
        if self.transfers.most == 0 {
            return;
        }
        self.asks_for_ends(h);
        if self.transfers.offload_before_draft_pass {
            self.submit_restores(h, runs, u32::MAX);
            self.submit_piece(h, runs);
        } else {
            self.submit_both_ways(h, runs);
        }
        self.clears(h, runs);
    }

    /// Without draft passes, or with one queue for all: restores pages, then offloads a piece in
    /// what they leave of the iteration's time, where that is counted.
    fn submit_both_ways(&mut self, h: &mut S, runs: bool) {
        let (time, counted) = (self.pace.copy_time_budget(), self.transfers.counted);
        // Running requests are not held up by restores: this thread submits what half a step has
        // time for. If none runs, as many go as may be in flight. Where copies are counted, only
        // those of one turn go even then ([`super::pace::Pace::copy_time_budget`]), and the next
        // iteration, which comes at once, submits the next.
        let now = match (counted, runs) {
            (true, _) => self.pace.pages_in(time, Direction::Restore).max(1),
            (false, true) => self.pace.pages(),
            (false, false) => u32::MAX,
        };
        let back = self.hands_in(
            h,
            runs,
            now.min(self.transfers.most.saturating_sub(self.transfers.restores)),
        );
        // The piece is as large as may be in flight, or as the restores have left time for. If no
        // request runs, none is held up, and a request that lacks room waits for all of the piece.
        let most = if counted && self.transfers.to_hand_in {
            0
        } else if !counted || !runs {
            self.transfers.most
        } else {
            self.pace
                .piece(time, back, self.transfers.lacks)
                .min(self.transfers.most)
        };
        self.sends_piece(h, runs, most);
    }

    /// Submits at most `most` restore copies for waiting requests, and returns how many went.
    /// Afterwards [`Transfers::to_hand_in`] says whether some are left.
    fn hands_in(&mut self, h: &mut S, runs: bool, most: u32) -> u32 {
        let (mut calls, mut mixed) = (0, false);
        self.transfers.to_hand_in = false;
        let Some(s) = &mut self.request_slots else {
            return 0;
        };
        if self.transfers.waiting_requests > 0 {
            calls = self.pace.hands(most, || {
                // If nothing went, each request has its copies in flight, or the next copy waits
                // for the end of one that reads the same place. A copy that could not be submitted
                // is reported by the next poll, like one that ended.
                let restore = h.submit_restore(s);
                if restore.pages + restore.recurrent_states == 0 {
                    return false;
                }
                self.transfers.restores += 1;
                self.transfers
                    .restore_sizes
                    .push_back((restore.pages, restore.recurrent_states));
                self.events.copy_submitted(runs, self.transfers.restores);
                mixed |= restore.recurrent_states > 0;
                true
            });
            self.transfers.to_hand_in = calls == most;
            self.pace.copies_went(calls, mixed);
            if mixed {
                self.pace.other_copy();
            }
            self.events.page_costs(self.pace.page_costs());
        }
        if runs && (self.transfers.waiting_requests > 0 || !self.waiting.is_empty()) {
            self.events
                .restored_behind_launch(calls, self.no_restore_reason());
        }
        calls
    }

    /// Offloads one piece of at most `most` pages, if no other is in flight.
    ///
    /// The session lets none go while a waiting request still has pages to submit, since that
    /// request needs its places in host memory. So where copies are counted the caller asks for
    /// none then, and no restore is held up for one.
    fn sends_piece(&mut self, h: &mut S, runs: bool, most: u32) {
        self.transfers.tried = false;
        let Some(s) = self
            .request_slots
            .as_mut()
            .filter(|_| self.transfers.offloads == 0 && most > 0)
        else {
            return;
        };
        let lacked = std::mem::take(&mut self.transfers.lacks);
        let enough = if lacked {
            u32::MAX
        } else {
            self.transfers.enough
        };
        let offloaded = h.submit_offload(s, most, enough);
        if offloaded.pages + offloaded.recurrent_states == 0 {
            self.transfers.tried = lacked;
            return;
        }
        self.transfers.offloads = 1;
        self.transfers.offload_size = (offloaded.pages, offloaded.recurrent_states);
        self.transfers.moved = true;
        self.events.copy_submitted(runs, offloaded.pages);
        self.pace
            .copies_went(offloaded.pages.max(1), offloaded.recurrent_states > 0);
        if offloaded.recurrent_states > 0 {
            self.pace.other_copy();
        }
        // The next piece may replace the text in host memory that was unused the longest. The first
        // in line are looked up here so that it is not one that they wait for. With one kind of
        // store they are looked up when pages enter the cache, and that is often enough.
        if self.windowed_stores.is_some() {
            self.line_looks(h, AHEAD);
        }
    }

    /// While a draft pass runs: as [`Self::submit_transfers_now`], but where copies have a queue of
    /// their own nothing is offloaded ([`Self::moves`]).
    ///
    /// A request that lacks room gets it by an offload, and the session starts none until all pages
    /// of the requests being restored are submitted ([`Transfers::to_hand_in`]). So those never
    /// stand back for it: the sooner they are done, the sooner the offload goes.
    pub(super) fn submit_transfers_beside_pass(&mut self, h: &mut S) {
        if !self.transfers.offload_before_draft_pass {
            return self.submit_transfers_now(h, true);
        }
        if self.transfers.most == 0 {
            return;
        }
        self.asks_for_ends(h);
        self.submit_restores(h, true, u32::MAX);
        self.clears(h, true);
    }

    /// Submits restores where copies have a queue of their own beside draft passes. At most
    /// `at_once` are in flight then.
    fn submit_restores(&mut self, h: &mut S, runs: bool, at_once: u32) {
        if self.transfers.none() {
            self.pace.copies_begin();
        }
        // Running requests are not held up by restores. If none runs, as many go as may be in
        // flight.
        let writes = self
            .ones
            .iter()
            .flatten()
            .filter(|o| !o.is_restoring() && !o.is_through())
            .count() as u32;
        let now = if runs {
            self.pace
                .pages_to_restore(writes, self.transfers.waiting_requests)
        } else {
            u32::MAX
        };
        let most = if self.transfers.counted {
            self.pace.in_flight()
        } else {
            u32::MAX
        };
        let most = most
            .min(self.transfers.most)
            .min(at_once)
            .saturating_sub(self.transfers.restores);
        self.hands_in(h, runs, now.min(most));
    }

    /// Offloads a piece on that queue. Before a step whose tokens it would hold up, it is no larger
    /// than there is time for after the last restores, and none goes while some restores are not
    /// submitted yet. Where copies are counted and no request runs, it is at most what the GPU
    /// copies in one turn: a request that arrives meanwhile waits behind it for its own pages and
    /// its first token.
    fn submit_piece(&mut self, h: &mut S, runs: bool) {
        let most = match (runs, self.transfers.counted) {
            (true, _) if self.transfers.to_hand_in => 0,
            (true, _) => self
                .pace
                .pages_to_offload()
                .saturating_sub(self.transfers.restores),
            (false, true) => self.pace.in_flight(),
            (false, false) => u32::MAX,
        };
        if self.transfers.none() {
            self.pace.copies_begin();
        }
        self.sends_piece(h, runs, most.min(self.transfers.most));
    }

    /// Why no restore was submitted though a request waits: the requests with slots have all copies
    /// in flight, or as many as may be; the first in line lacks room, with an offload in flight or
    /// without; or no request has pages to restore.
    fn no_restore_reason(&self) -> &'static str {
        if self.transfers.waiting_requests > 0 {
            "AllOnTheirWay"
        } else if !self
            .waiting
            .iter()
            .take(AHEAD)
            .any(|o| o.host_prefix.lacks())
        {
            "NobodysPages"
        } else if self.transfers.offloads > 0 {
            "NoRoomAPieceGoes"
        } else {
            "NoRoom"
        }
    }

    /// Whether the `i`th in line waits for copies in flight for another request that restore pages
    /// which its own text begins with and which are not on the device, be it all of its pages or
    /// only the first ones. Otherwise both would restore them into pages of their own, and the
    /// cache keeps those of one request only. The pages that the second one fills after its own
    /// copies would then not be cached, and its next question would read the whole text again.
    /// [`BatchScheduler::waits_for_shared_prefix`] is the same for tokens that another request
    /// runs. Once the copies are over the pages are found on the device. If the other request
    /// leaves before that, this one restores them itself.
    fn waits_for_a_copy(&mut self, h: &S, i: usize) -> bool {
        if self.transfers.waiting_requests == 0 {
            return false;
        }
        let page = self.knobs.page.max(1);
        let Some(o) = self.waiting.get_mut(i).filter(|o| o.host_prefix.wants()) else {
            return false;
        };
        if o.host_prefix
            .same
            .is_none_or(|(request_slot, root)| !still_restoring(&self.ones, request_slot, root))
        {
            // The texts are compared once for each such request. Tokens that were on the device
            // when it got its slot do not come with its copies.
            let brings = |a: &One| {
                let here = o
                    .known
                    .max(o.host_prefix.device_tokens)
                    .max(a.host_prefix.device_tokens);
                let upto = a.pos.min(o.prompt.saturating_sub(1)) / page * page;
                a.is_restoring()
                    && upto > here
                    && h.common_prefix_len(a.root, o.root).min(upto) / page * page > here
            };
            let of = (0u16..)
                .map(RequestSlot)
                .zip(&self.ones)
                .filter_map(|(request_slot, a)| Some((request_slot, a.as_ref()?)));
            let mut same = of
                .filter(|(_, a)| brings(a))
                .map(|(request_slot, a)| (request_slot, a.root));
            let first = same.next();
            o.host_prefix.same = first;
        }
        let waits = o.host_prefix.same.is_some();
        o.host_prefix.lacks = waits;
        o.host_prefix.promised &= !waits;
        waits
    }

    /// Asks which copies in flight are over ([`Self::arrives`]), and returns whether one is not.
    pub(super) fn asks_for_ends(&mut self, h: &mut S) -> bool {
        if self.transfers.has_some() {
            self.arrives(h);
        }
        self.transfers.has_some()
    }

    /// Takes the ends of copies from the session. A request that has all that it lacked may run.
    /// One whose copy failed, or whose place in the host cache holds something else by now, runs
    /// its tokens again.
    fn arrives(&mut self, h: &mut S) {
        let Some(s) = &mut self.request_slots else {
            return;
        };
        let mut came = vec![];
        self.events.asked_for_ends();
        let left = h.poll_transfers(s, &mut came);
        if h.broken().is_some() {
            self.drop_failed_transfers();
            return;
        }
        let had = CopiesInFlight {
            offloads: self.transfers.offloads,
            restores: self.transfers.restores,
        };
        (self.transfers.offloads, self.transfers.restores) = (left.offloads, left.restores);
        if self.transfers.own_queue {
            let piece = self.transfers.offload_size.0 + self.transfers.offload_size.1;
            let pages = |n: &CopiesInFlight| n.offloads * piece + n.restores;
            let direction = if had.offloads > 0 {
                Direction::Offload
            } else {
                Direction::Restore
            };
            self.pace.copies_seen(
                direction,
                pages(&had).saturating_sub(pages(&left)),
                pages(&left),
            );
        } else {
            let piece = if left.offloads < had.offloads {
                self.transfers.offload_size.0.max(1)
            } else {
                0
            };
            self.pace
                .copies_ended(had.restores.saturating_sub(left.restores) + piece);
        }
        if left.offloads < had.offloads {
            let (pages, recurrent_states) = std::mem::take(&mut self.transfers.offload_size);
            self.events.offload_is_over(pages, recurrent_states);
        }
        let over = had.restores.saturating_sub(left.restores) as usize;
        for (pages, recurrent_states) in self
            .transfers
            .restore_sizes
            .drain(..over.min(self.transfers.restore_sizes.len()))
        {
            self.events.restore_is_over(pages, recurrent_states);
        }
        if left.offloads != had.offloads || left.restores != had.restores {
            // Pages that are in host memory too by now may leave the device, and a request that
            // waits for one goes on.
            self.marks.wakes();
            (self.transfers.moved, self.transfers.more) = (true, true);
        }
        if came.is_empty() {
            return;
        }
        for (request_slot, whole) in came {
            let slot = request_slot.index();
            let Some(o) = self.ones.get_mut(slot).and_then(Option::as_mut) else {
                // Its request had left. From now on the slot is like any other.
                self.transfers
                    .vacated_slots
                    .retain(|g| g.request_slot != request_slot);
                self.copies_are_over(request_slot);
                continue;
            };
            o.host_prefix.restoring = false;
            self.events.waited(self.went.batches - o.host_prefix.since);
            self.transfers.waiting_requests -= 1;
            if !whole {
                self.runs_again(h, slot);
            }
        }
        // Its pages are now in the cache too, for waiting requests with the same tokens.
        self.marks.cache_changed();
        self.transfers.moved = true;
    }

    /// What this request slot waited for does not come. Its request ran nothing and has nothing, so
    /// it leaves the slot and goes back in line before all later arrivals, to start after what is
    /// on the device.
    fn runs_again(&mut self, h: &mut S, request_slot: usize) {
        let Some(mut o) = self.ones[request_slot].take() else {
            return;
        };
        self.slots_oldest_first
            .retain(|s| s.index() != request_slot);
        self.gets_up(request_slot, &o);
        if let Some(s) = &mut self.request_slots {
            let _was_there = h.remove_request(s, RequestSlot(request_slot as u16));
        }
        self.marks.gone(std::mem::take(&mut o.own), &mut o.has);
        let again = o.begins_again(BeginsAgain {
            root: o.root,
            prompt: o.prompt,
            prompt_pages: o.input,
            seam: o.seam,
            counted: o.counted,
            host_prefix: HostPrefix::without_host_copy(),
        });
        self.waits_again(again);
    }

    /// Evicts what no request reads for the first in line that waits for room, and for that one
    /// only, so that waiting requests do not push each other out in turn. It is asked once, and
    /// again when a request left its slot or a copy ended: between those no page comes free that
    /// was not promised. Beside a sliding-window store it is asked after each launch. The last
    /// lookup is good enough for this even if a page was inserted since: the session counts anew
    /// what is there, and a request that gets a slot is looked up again. `runs`: some request goes
    /// on, so pages may still come free.
    ///
    /// **A request with a slot goes on too, even if nothing runs at this moment**: it was restored
    /// or got its slot just now, needs no room, and its pages are free once it is over. So no
    /// waiting request is told that no room comes while one with a slot has its pages on the
    /// device. Each of those comes to an end, and one that leaves its slot has the question asked
    /// again.
    ///
    /// It is also not told so before an offload was asked for because room was lacking: one page
    /// without a copy may keep a whole text on the device that has one otherwise.
    fn clears(&mut self, h: &mut S, runs: bool) {
        let (room, windowed) = (self.room(h), self.windowed_stores.is_some());
        // Beside a sliding-window store room also comes when others take less, for example once a
        // long prompt is in, and nothing reports that. A request that waits for the copies of
        // another finds its tokens on the device after those.
        let copied = |o: &One| {
            windowed
                && o.host_prefix.same.is_some_and(|(request_slot, root)| {
                    still_restoring(&self.ones, request_slot, root)
                })
        };
        let came = |o: &&mut One| {
            (o.host_prefix.promised || windowed && o.host_prefix.lacks && !copied(o))
                && room.fits(&o.host_prefix)
        };
        self.waiting
            .iter_mut()
            .take(AHEAD)
            .map(|o| &mut **o)
            .filter(came)
            .for_each(|o| o.host_prefix.room_came());
        let waits = |o: &One| !room.fits(&o.host_prefix) && !copied(o);
        let Some(i) = self
            .waiting
            .iter()
            .take(AHEAD)
            .map(|o| &**o)
            .position(waits)
        else {
            return;
        };
        let active_requests = self.ones.iter().flatten().any(|o| !o.is_restoring());
        // A request that is still being restored has pages too, even if none of its copies is in
        // flight now, and so has one that left meanwhile.
        let rests = !runs
            && !active_requests
            && self.transfers.none()
            && self.transfers.waiting_requests == 0
            && self.transfers.vacated_slots.is_empty();
        // Pages leave a sliding-window store at each step, and nothing reports it, so room is asked
        // for again there. If none came of it, that is not a change, or the loop would never find
        // that no request can go on.
        let again = self.waiting[i].host_prefix.asked
            && !std::mem::take(&mut self.transfers.more)
            && !rests;
        if again && !windowed {
            return;
        }
        let (here, comes) = self.room_for(h, i);
        self.transfers.moved |= !again;
        let ends = rests && !here && (self.transfers.tried || !self.transfers.lacks);
        self.line_changed(true);
        let prefix = &mut self.waiting[i].host_prefix;
        (prefix.asked, prefix.promised, prefix.no_room) = (true, comes, ends);
        // Beside a sliding-window store request slots are assigned after this batch. If the pages
        // are not free by then because copies are in flight, still no request passes this one
        // (`waits_for_room`).
        if here || windowed && comes {
            prefix.room_came();
        }
    }

    /// Evicts what no request reads for the `i`th in line. Returns whether there is room now for
    /// all that it lacks, and whether there will be once what is in flight is over.
    fn room_for(&mut self, h: &mut S, i: usize) -> (bool, bool) {
        let (host_prefix, root, was) = (
            self.waiting[i].host_prefix,
            self.waiting[i].root,
            self.room(h),
        );
        let ([whole_next, window_next], [whole_now, window_now]) =
            (self.next_takes(), self.takes_now());
        let window_need = host_prefix.window_pages_needed(was.window);
        // In each store where it lacks pages: also what running requests take next, and what they
        // take in the batch before it has a slot.
        let with = |need: usize, next: u32| if need > 0 { need + next as usize } else { 0 };
        let (need, window_need) = (
            with(host_prefix.needs(was.page), whole_next + whole_now),
            with(window_need, window_next + window_now),
        );
        let Some(s) = &mut self.request_slots else {
            return (false, false);
        };
        let (whole_went, there) = h.make_room_for_restore(s, root, need);
        // The call above made room in the sliding-window stores too. This one says how much there
        // is, with what is in flight.
        let (window_went, window_there) = if window_need > 0 {
            let (went, (_, there)) = h.evict_for_room(s, 0, window_need);
            (went, there)
        } else {
            (0, None)
        };
        let went = whole_went + window_went;
        self.events.pages_evicted(went);
        if went > 0 {
            self.marks.cache_changed();
            self.transfers.moved = true;
        }
        self.transfers.heard(need, Some(there));
        self.transfers.heard(window_need, window_there);
        (
            self.room(h).fits(&host_prefix),
            there >= need && window_there.is_none_or(|n| n >= window_need),
        )
    }

    /// The session has stopped, by a failed copy or by a step. The copies in flight are dropped,
    /// and counted as failed once.
    pub(super) fn drop_failed_transfers(&mut self) {
        self.events
            .copies_failed(self.transfers.offloads + self.transfers.restores);
        (self.transfers.offloads, self.transfers.restores) = (0, 0);
        self.transfers.restore_sizes.clear();
        self.pace.copies_dropped();
    }

    /// How many request slots are empty but held by a copy.
    pub(super) fn held_by_copies(&self) -> usize {
        self.transfers.vacated_slots.len()
    }

    /// The pages that copies still write for requests that left their slot: in the stores that keep
    /// every page, and in the sliding-window store.
    pub(super) fn written_by_copies(&self) -> [u32; 2] {
        [
            self.transfers.vacated_slots.iter().map(|g| g.pages).sum(),
            self.transfers
                .vacated_slots
                .iter()
                .map(|g| g.windowed)
                .sum(),
        ]
    }

    /// No copy writes the pages of the request that left `request_slot` any more. From now on they
    /// are counted with the batches that were in flight as it left, if one of those still is.
    fn copies_are_over(&mut self, request_slot: RequestSlot) {
        self.departed
            .iter_mut()
            .filter(|l| l.request_slot == request_slot)
            .for_each(|l| l.one.host_prefix.restoring = false);
        self.marks.counts_anew();
    }

    /// `one` leaves `request_slot`. If it still waited for its copies, those come for no request,
    /// and the slot waits for their end.
    pub(super) fn gets_up(&mut self, request_slot: usize, one: &One) {
        self.transfers.more = true;
        if one.is_restoring() {
            self.transfers.waiting_requests -= 1;
            let windowed = one
                .windowed_pages
                .saturating_sub(one.windowed_pages_released);
            self.transfers.vacated_slots.push(Gone {
                request_slot: RequestSlot(request_slot as u16),
                pages: one.has,
                windowed,
            });
        }
    }

    /// With no batch in flight and none that could go: when the next iteration comes, if copies
    /// are in flight or changed something since this one began. `None`: neither, so a request that
    /// is stuck stays stuck.
    pub(super) fn between_moves(&self) -> Option<NextIteration> {
        if self.nobody() {
            return None;
        }
        // A copy to host memory holds its pages too, and a request may lack one of them.
        if self.transfers.has_some() {
            return Some(NextIteration::After(CLIENT_READ_SLEEP));
        }
        self.transfers.moved.then_some(NextIteration::Now)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn found(reusable_tokens: u32, device_tokens: u32, restorable_tokens: u32) -> HostPrefix {
        let mut f = HostPrefix::default();
        f.found(&PrefixLookup {
            reusable_tokens,
            found: device_tokens,
            reached: device_tokens,
            restorable_tokens,
            device_tokens,
        });
        f
    }

    /// Pages that another text with equal tokens has on the device are not its own: it needs room
    /// for all that it restores.
    #[test]
    fn it_needs_the_pages_of_its_own_way() {
        for found in [48, 96, 160] {
            let mut f = HostPrefix::default();
            f.found(&PrefixLookup {
                reusable_tokens: 48,
                found,
                reached: found,
                restorable_tokens: 96,
                device_tokens: 16,
            });
            assert_eq!(
                (f.needs(16), f.wants()),
                (5, true),
                "{found} tokens are here or known"
            );
        }
    }

    /// Room is asked for the pages that are not on the device, and only where a restore brings the
    /// request further.
    #[test]
    fn it_needs_the_pages_that_are_only_there() {
        assert_eq!(found(32, 48, 96).needs(16), 3);
        // Only the state is missing on the device: no page is needed, and it is restored all the
        // same.
        let state = found(0, 96, 96);
        assert_eq!((state.needs(16), state.wants()), (0, true));
        for f in [found(96, 96, 96), found(96, 96, 32), found(0, 0, 0)] {
            assert_eq!((f.needs(16), f.wants()), (0, false));
        }
    }

    /// In a sliding-window store only its last pages need room: as many as the session says, or
    /// else all that the window reads of them. Without such a store none do, nor for a request that
    /// is not restored.
    #[test]
    fn it_needs_the_last_pages_behind_a_window() {
        let window = |steps| {
            Some(Window {
                steps,
                cells: 16,
                pages: 99,
                max_listed_pages: 99,
            })
        };
        let mut f = found(32, 48, 96);
        assert_eq!(
            [
                None,
                window(1),
                window(16),
                window(17),
                window(64),
                window(4_096)
            ]
            .map(|w| f.window_pages_needed(w)),
            [0, 1, 1, 2, 4, 6]
        );
        f.note_missing_window_pages(|| Some(3));
        assert_eq!([None, window(64)].map(|w| f.window_pages_needed(w)), [0, 3]);
        // The store that keeps every page has room for its three; in the sliding-window store one
        // page too few is not enough.
        let fits = |whole, windowed| {
            Room {
                whole,
                windowed,
                page: 16,
                window: window(64),
            }
            .fits(&f)
        };
        assert_eq!([fits(3, 3), fits(3, 2), fits(2, 3)], [true, false, false]);
        assert_eq!(found(96, 96, 32).window_pages_needed(window(64)), 0);
    }

    /// `enough` is a part of the device's pages, one page at the least, and unlimited if no part is
    /// given.
    #[test]
    fn room_is_a_part_of_the_card() {
        let enough = |part, pages| {
            let mut t = Transfers {
                free_divisor: part,
                ..Transfers::default()
            };
            t.opens(9, pages, true);
            (t.most, t.enough)
        };
        assert_eq!(
            [enough(4, 160), enough(4, 3), enough(0, 160)],
            [(9, 40), (9, 1), (9, u32::MAX)]
        );
    }

    /// **Copies are counted on the queue of the steps without a draft model, and on a queue of
    /// their own beside its passes**, where the start gives no number. Elsewhere no more are in
    /// flight than the number given or the default.
    #[test]
    fn only_there_they_are_counted() {
        for (own_queue, passes, room, counted) in [
            (false, false, 900, true),
            (true, true, 900, true),
            (true, false, 900, false),
            (false, true, 900, false),
            (false, false, 64, false),
            (true, true, 64, false),
        ] {
            let mut t = Transfers {
                own_queue,
                uncounted: 64,
                ..Transfers::default()
            };
            t.opens(room, 900, passes);
            assert_eq!(
                (t.counted, t.most),
                (counted, if counted { 900 } else { 64 }),
                "{own_queue} {passes} {room}"
            );
        }
        // No number is given and nothing counts them: all that the session has room for.
        let mut t = Transfers::default();
        t.opens(900, 900, false);
        assert_eq!((t.counted, t.most), (false, 900));
    }

    /// Too few pages ask for a copy each time, but for another iteration only until a copy was
    /// tried for that and none went. Otherwise the loop would never find that no request can go on.
    #[test]
    fn who_lacks_room_calls_for_one_more_iteration() {
        let mut t = Transfers {
            most: 9,
            ..Transfers::default()
        };
        t.heard(5, Some(5));
        // No store has to have them.
        t.heard(5, None);
        assert_eq!((t.lacks, t.moved), (false, false));
        t.heard(5, Some(4));
        assert_eq!((t.lacks, t.moved), (true, true));
        (t.lacks, t.moved, t.tried) = (false, false, true);
        t.heard(5, Some(4));
        assert_eq!((t.lacks, t.moved), (true, false));
    }

    /// A request that was promised room is next in line only until the room is there. Then the
    /// scheduler picks the next batch anew and gives the request a slot, and does not wait for
    /// another request to end.
    #[test]
    fn who_has_its_room_is_no_more_waited_for() {
        let mut f = found(0, 0, 64);
        (f.lacks, f.asked, f.promised) = (true, true, true);
        assert!(f.is_next());
        f.room_came();
        assert_eq!(
            (f.is_next(), f.lacks(), f.asked, f.wants()),
            (false, false, false, true)
        );
    }

    /// A request that found no room starts after what is on the device, even if a later lookup
    /// finds its text in host memory again.
    #[test]
    fn who_found_no_room_asks_no_more() {
        let mut f = found(0, 0, 64);
        f.no_room = true;
        f.found(&PrefixLookup {
            reusable_tokens: 0,
            found: 0,
            reached: 0,
            restorable_tokens: 64,
            device_tokens: 0,
        });
        assert_eq!((f.needs(16), f.wants()), (0, false));
    }
}
