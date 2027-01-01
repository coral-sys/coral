//! **Request slots and pages**: who gets a free slot, who waits for a request that shares its
//! beginning, and who gives its pages back when there are too few.
use coral_server_scheduling_policy::take;
use coral_server_scheduling_policy::active_requests::{RequestPageUse, grant, preemption_victim, spare};
use coral_runtime_requests::{CallErrWire, InvocationIdWire, RequestSlot, ServerEndReason, StoreIdWire};
use crate::BatchExecutor;
use crate::clients::Clients;
use super::{AHEAD, BatchScheduler, BeginsAgain, DepartedRequest, One, host_offload};

impl<S: BatchExecutor> BatchScheduler<S> {
    /// How many request slots are free once batch `by` is over.
    pub(super) fn free_request_slots(&self, by: Option<InvocationIdWire>) -> usize {
        let none = self
            .ones
            .iter()
            .filter(|o| o.is_none())
            .count()
            .saturating_sub(self.held_by_copies());
        // The session reuses a slot once the last batch with a part of its request is over. Only
        // the pages wait for all batches that were in flight.
        let oldest = self.oldest();
        none.saturating_sub(
            self.departed
                .iter()
                .filter(|l| l.one.last > by && l.one.last >= oldest)
                .count(),
        )
    }

    /// The oldest batch in flight. `None`: there is none.
    pub(super) fn oldest(&self) -> Option<InvocationIdWire> {
        self.out.front().map(|o| o.invocation)
    }

    /// The newest batch in flight. `None`: there is none.
    pub(super) fn newest(&self) -> Option<InvocationIdWire> {
        self.out.back().map(|o| o.invocation)
    }

    /// Takes the request out of this slot. It is over once nothing in flight can read its pages and
    /// its root.
    pub(super) fn stands_up(&mut self, request_slot: usize) {
        self.slots_oldest_first
            .retain(|s| s.index() != request_slot);
        let Some(mut one) = self.ones[request_slot].take() else {
            return;
        };
        self.gets_up(request_slot, &one);
        if self.out.is_empty() {
            self.gets_over(one);
        } else {
            self.marks.leaves(&mut one.own);
            self.departed.push(DepartedRequest {
                request_slot: RequestSlot(request_slot as u16),
                until: self.newest(),
                one,
            });
        }
    }

    /// `o` is over, and nothing of it is in flight.
    pub(super) fn gets_over(&mut self, mut o: One) {
        // The session gives its pages back by itself. Until the pages are counted again they belong
        // to no request and do not count as free.
        self.marks.gone(std::mem::take(&mut o.own), &mut o.has);
        self.over.push(o);
    }

    /// Drops the steps that the requests in `over` held.
    pub(super) fn release_ended(&mut self, h: &mut S) -> Result<(), String> {
        while let Some(o) = self.over.pop() {
            if o.preemptions.is_none() {
                self.events.dropped(o.req);
            }
            for step in o
                .ends
                .into_iter()
                .chain(Some(o.root).filter(|root| o.preemptions != Some(*root)))
            {
                // If it is refused, the engine no longer holds the step.
                if let Err(CallErrWire::Stopped(_)) = h.drop_step(step) {
                    return Err("a step to drop".into());
                }
            }
        }
        Ok(())
    }

    /// Takes pages for `o`, which has a request slot, until it has `want` or none is free, but none
    /// if it cannot get `least`. A model without pages has no stores: this call then only puts the
    /// request into its slot, and `o.has` is this scheduler's own count of how far the request may
    /// run.
    pub(super) fn grow(
        h: &mut S,
        s: &mut S::ActiveRequests,
        request_slot: RequestSlot,
        o: &mut One,
        stores: &[StoreIdWire],
        (least, want): (u32, u32),
    ) {
        if o.has < want {
            let more = h.try_allocate_pages(
                s,
                request_slot,
                stores,
                (least.saturating_sub(o.has).max(1), want - o.has),
            );
            let more = match more {
                Some(_) if stores.is_empty() => want - o.has,
                more => more.unwrap_or(0),
            };
            (o.has, o.own) = (o.has + more, o.own + more);
        }
    }

    /// All requests that hold pages or have some reserved, those with a slot in order of arrival.
    /// Requests that are over come first, since they need nothing more to give their pages back.
    pub(super) fn held(&self) -> impl Iterator<Item = RequestPageUse> + Clone + '_ {
        let active_requests = self
            .slots_oldest_first
            .iter()
            .filter_map(|s| self.ones[s.index()].as_ref());
        let first = self
            .over
            .iter()
            .chain(self.departed.iter().map(|l| &l.one))
            .map(|o| o.held(true));
        first
            .chain(active_requests.map(|o| o.held(false)))
            .chain(self.counted_in_line().map(|o| o.held(false)))
    }

    /// Those in line whose pages are reserved: its first ones.
    fn counted_in_line(&self) -> impl Iterator<Item = &One> + Clone + '_ {
        let first = self.waiting.iter().take_while(|o| o.counted).count();
        debug_assert!(
            self.waiting.iter().skip(first).all(|o| !o.counted),
            "pages are reserved behind one who has none"
        );
        self.waiting.iter().take(first).map(|o| &**o)
    }

    /// The pages of the pool that no request has. Pages that only the prefix cache has count as
    /// free, since it can evict them.
    pub(super) fn free(&self) -> u32 {
        self.knobs
            .pages
            .saturating_sub(self.held().map(|h| h.own).sum::<u32>() + self.marks.unsure())
    }

    /// Lets requests that are over give back what they held, and counts the pages again, so that a
    /// missing page may turn up. Returns whether there was anything to do, so a caller that retries
    /// as long as this is `true` comes to an end.
    pub(super) fn gives_back(&mut self, h: &mut S) -> Result<bool, String> {
        let some = !self.over.is_empty() || self.marks.is_stale();
        self.release_ended(h)?;
        self.count_pages(h);
        Ok(some)
    }

    /// The pages that a request with its whole prompt in asks for before its next step: those that
    /// it cannot do without, and those that it takes at once, with room for draft tokens and for
    /// the pass after them.
    pub(super) fn wants(&self, o: &One) -> Option<(u32, u32)> {
        let page = self.knobs.page.max(1);
        let of = |steps, run| take(o.has * page, o.pos + o.open + steps, page, run, o.most);
        o.is_decoding().then(|| {
            (
                of(1, 1),
                of(self.at_once() + self.past(), self.knobs.pages_at_once),
            )
        })
    }

    /// No request has a slot and none in line has pages reserved, so the next one is alone.
    pub(super) fn is_alone(&self) -> bool {
        self.slots_oldest_first.is_empty() && self.counted_in_line().next().is_none()
    }

    /// Whether there are `input` pages for one more request beside those with a slot, and some to
    /// spare for each of them ([`spare`]), within the limit of
    /// [`Self::active_request_token_budget`]. A request that is alone may use all pages.
    pub(super) fn has_room(&self, input: u32) -> bool {
        let kept = self.counted_in_line().count();
        let (above, more) = if self.is_alone() {
            (0, 0)
        } else {
            let each = spare(self.knobs.page, self.knobs.pages, self.slots.into());
            let all = (self.slots_oldest_first.len() + kept + 1) as i64;
            (
                self.knobs.pages.saturating_sub(self.active_page_budget),
                all * i64::from(each),
            )
        };
        let before = self.over.len() + self.departed.len();
        let wants = |i: usize| {
            let request_slot = *self.slots_oldest_first.get(i.checked_sub(before)?)?;
            self.wants(self.ones[request_slot.index()].as_ref()?)
        };
        let g = grant(
            self.free().saturating_sub(above),
            self.held(),
            wants,
            |_, _| {},
        );
        g.denied.is_none() && i64::from(input) + more <= g.room
    }

    /// Whether the `i`th in line may get a request slot as far as pages go. If it passes another
    /// request, it takes none of the pages reserved for that one, and comes after it when pages are
    /// short.
    pub(super) fn has_pages_to_admit(&self, i: usize) -> bool {
        let Some(o) = self.waiting.get(i) else {
            return false;
        };
        let kept = if o.counted { o.input } else { 0 };
        let more = o.input.saturating_sub(kept);
        more == 0 || self.has_room(more)
    }

    /// Notes that the `i`th in line gets no request slot for want of `what`. The counts report this
    /// for the first in line only, with the reason that was found first.
    pub(super) fn lacks(&mut self, i: usize, what: &'static str) {
        if i == 0 {
            self.first_lacks.get_or_insert(what);
        }
    }

    /// Gives request slots to waiting requests while there is room beside those that have one: in
    /// order of arrival, or by unread tokens where many wait ([`Self::orders_admission`]).
    pub(super) fn assign_request_slots(
        &mut self,
        h: &mut S,
        clients: &Clients,
    ) -> Result<(), String> {
        // `passed` counts requests that wait for tokens which another request is to run for them
        // too. At most as many are passed over as slots are free, or [`AHEAD`] if that is more,
        // since this runs before a launch.
        let (mut i, mut passed) = (0, 0);
        let free = self.free_request_slots(None);
        self.orders_admission();
        let most = free.max(AHEAD);
        if free > 0 && !self.waiting.is_empty() {
            self.look_first(h, free);
        }
        self.first_lacks = None;
        while i < self.waiting.len() {
            if !self.can_admit_request(None) {
                self.lacks(i, "ARequestSlot");
                return Ok(());
            }
            if !self.windowed_stores_fit(&self.waiting[i]) {
                self.lacks(i, "WindowPages");
                return Ok(());
            }
            if !self.has_pages_to_admit(i) {
                if self.gives_back(h)? {
                    continue;
                }
                self.lacks(i, "Pages");
                i += 1;
                if i >= self.admission_candidates() || !self.may_be_passed(&self.waiting[i - 1]) {
                    return Ok(());
                }
                continue;
            }
            let memory = self.waits_for_memory(h, i);
            if let Some(what) = memory {
                self.lacks(i, what);
            }
            if self.waiting[i].host_prefix.is_next() {
                return Ok(());
            }
            if memory.is_some() || self.waits_for_shared_prefix(h, i) {
                self.lacks(i, "APromptThatItShares");
                (i, passed) = (i + 1, passed + 1);
                if passed >= most || self.blocks_admission(&self.waiting[i - 1]) {
                    return Ok(());
                }
                continue;
            }
            self.adds_up_the_line();
            let came = self.line.and_then(|l| l.came);
            let Some(mut o) = self.waiting.remove(i) else {
                return Ok(());
            };
            self.line = None;
            // The second in line is the first now, and is asked next.
            self.first_lacks = self.first_lacks.filter(|_| i > 0);
            if !h.is_live(o.req) {
                clients.wake_all(h.end_request(o.req, ServerEndReason::Cancelled));
                self.over.push(*o);
                continue;
            }
            o.counted = true;
            let Some(s) = &mut self.request_slots else {
                return Ok(());
            };
            let Some(request_slot) = h.try_admit_request(s, o.root, 1) else {
                return Err("the session has no request slot where the loop knows of one".into());
            };
            // Behind the admission, so that nobody is refused for one who gets no slot after all.
            self.refuses_who_is_passed(h, clients, (&*o, came));
            // Without a page it is paused until there is one.
            self.begins(h, request_slot, &mut o);
            // A request that is being restored runs nothing before its copies are over. Beside a
            // sliding-window store it takes no more pages now: what is left is for those that run,
            // and it takes its next pages with its next tokens.
            let waits = o.is_restoring() && self.windowed_stores.is_some();
            if let Some(s) = self.request_slots.as_mut().filter(|_| !waits) {
                let first = (o.has + self.knobs.pages_at_once)
                    .min(o.input)
                    .max(o.has)
                    .max(1);
                Self::grow(h, s, request_slot, &mut o, &self.full, (1, first));
            }
            self.begun.push(o.req);
            // A request that was preempted gets its slot after later arrivals, but keeps its place
            // before them.
            let came = o.arrival();
            self.ones[request_slot.index()] = Some(*o);
            let at = |s: &RequestSlot| {
                self.ones[s.index()]
                    .as_ref()
                    .is_some_and(|a| a.arrival() < came)
            };
            let place = self.slots_oldest_first.partition_point(at);
            self.slots_oldest_first.insert(place, request_slot);
            self.went.request_slots = self.went.request_slots.max(self.slots_oldest_first.len());
        }
        Ok(())
    }

    /// Finds which requests can be in the next batch as far as pages go. One with its whole prompt
    /// in takes the pages for its next step here, as many as it may. `asked`: one whose client has
    /// no room for a token takes none and is paused. `late` is set if a page was taken. Returns
    /// whether some client had no room.
    pub(super) fn may_run(
        &mut self,
        h: &mut S,
        asked: bool,
        late: &mut bool,
    ) -> Result<bool, String> {
        let mut to = std::mem::take(&mut self.shares);
        let (full, denied) = self.deal_first(h, asked, &mut to);
        self.missing_pages = denied.is_some();
        if self.missing_pages {
            self.asks_for_way(h);
        }
        // How far the pass after the batch writes, if all draft tokens stay.
        let ahead = self.at_once() + self.past();
        for (request_slot, n) in self.slots_oldest_first.iter().zip(&to) {
            let Some(o) = &mut self.ones[request_slot.index()] else {
                continue;
            };
            let need = (o.pos + o.open + 1)
                .div_ceil(self.knobs.page.max(1))
                .min(o.most);
            // `u32::MAX` marks a prompt, which takes its pages once its piece is known, or a
            // request that may take none now.
            o.runs = (o.pos < o.prompt || *n != u32::MAX) && !o.is_restoring() && !o.rests;
            if o.pos >= o.prompt && o.runs {
                let want = o.has + n;
                let far = (o.pos + o.open + ahead)
                    .div_ceil(self.knobs.page.max(1))
                    .min(want);
                let stores = (&self.full[..], self.windowed_stores.as_ref());
                let windowed = Self::allocate_all_pages(
                    h,
                    self.request_slots.as_mut(),
                    *request_slot,
                    o,
                    stores,
                    (need, want),
                    late,
                );
                o.runs = windowed.0;
                // Its draft tokens may cross the end of a page. If it has no next page, or another
                // request waits for some, it takes in fewer of them ([`Self::fit_draft_tokens`]).
                if o.runs && !o.draft_tokens.is_empty() && !self.marks.waits_for_window_pages() {
                    let submitted = o.pos + o.open + 1 + o.draft_tokens.len() as u32;
                    let need = submitted.div_ceil(self.knobs.page.max(1)).min(o.most);
                    Self::allocate_windowed_pages(
                        h,
                        self.request_slots.as_mut(),
                        *request_slot,
                        o,
                        self.windowed_stores.as_ref(),
                        need,
                        late,
                    );
                }
                if o.runs && self.passes.is_some() && !self.marks.waits_for_window_pages() {
                    Self::allocate_windowed_pages_for_pass(
                        h,
                        self.request_slots.as_mut(),
                        *request_slot,
                        o,
                        self.windowed_stores.as_ref(),
                        (o.pos + o.open + ahead, self.knobs.page.max(1)),
                        late,
                    );
                }
                self.marks.lacks(
                    need.saturating_sub(o.has),
                    want.saturating_sub(o.has),
                    windowed.1,
                );
                self.marks.pass_lacks(far.saturating_sub(o.has.max(need)));
                self.missing_pages |= !o.runs;
            }
        }
        self.shares = to;
        Ok(full)
    }

    /// How many pages each request with a slot may take ([`grant`]), by its index in `age`;
    /// `u32::MAX` for one for which [`grant`] says nothing. Returns whether some client had no room
    /// for a token, and the first request that may not have what it needs.
    pub(super) fn deal(&self, h: &S, asked: bool, to: &mut Vec<u32>) -> (bool, Option<usize>) {
        to.clear();
        to.resize(self.slots_oldest_first.len(), u32::MAX);
        let before = self.over.len() + self.departed.len();
        let at = |i: usize| {
            i.checked_sub(before)
                .filter(|i| *i < self.slots_oldest_first.len())
        };
        let (mut full, last) = (false, self.newest());
        let wants = |i: usize| {
            let o = self.ones[self.slots_oldest_first[at(i)?].index()].as_ref()?;
            if o.is_through() || !o.is_fed(last) || o.is_restoring() || o.rests {
                return None;
            }
            let reads = !asked || !o.is_decoding() || h.can_reserve(o.req);
            full |= !reads;
            self.wants(o).filter(|_| reads)
        };
        let granted = grant(self.free(), self.held(), wants, |i, n| {
            if let Some(i) = at(i) {
                to[i] = n;
            }
        });
        (full, granted.denied.and_then(at))
    }

    /// As [`Self::deal`], with requests that have a slot before those that wait: if one of them
    /// lacks a page, the pages reserved for the line are given up.
    pub(super) fn deal_first(
        &mut self,
        h: &S,
        asked: bool,
        to: &mut Vec<u32>,
    ) -> (bool, Option<usize>) {
        let first = self.deal(h, asked, to);
        if first.1.is_none() || self.counted_in_line().next().is_none() {
            return first;
        }
        for o in self.waiting.iter_mut().take_while(|o| o.counted) {
            o.counted = false;
        }
        self.deal(h, asked, to)
    }

    /// Chooses a request to preempt if one with a slot could run but may not have a page, although
    /// the cache could evict all that no request reads, and no page comes back with what is in
    /// flight. The victim is one that arrived later ([`preemption_victim`]). It gets no further
    /// part, and leaves once its last one is over ([`Self::preempts`]). A request whose client has
    /// no room lacks nothing.
    pub(super) fn asks_for_way(&mut self, h: &S) {
        let comes = !self.over.is_empty()
            || !self.departed.is_empty()
            || self.marks.unsure() > 0
            || self.marks.is_stale();
        let one = |t: &Self, i: usize| {
            t.slots_oldest_first
                .get(i)
                .and_then(|s| t.ones[s.index()].as_ref())
                .map(|o| (o.rests || o.is_through(), !o.stays && !o.is_restoring()))
        };
        if comes
            || (0..self.slots_oldest_first.len())
                .filter_map(|i| one(self, i))
                .any(|o| o.0)
        {
            return;
        }
        let (_, Some(lacks)) = self.deal_first(h, true, &mut vec![]) else {
            return;
        };
        // A request whose pages are being restored is not preempted, since copies are writing them.
        let who = preemption_victim(lacks, self.slots_oldest_first.len(), |i| {
            one(self, i).is_some_and(|o| o.1)
        });
        if let Some(o) = who.and_then(|i| self.ones[self.slots_oldest_first[i].index()].as_mut()) {
            o.rests = true;
        }
    }

    /// Takes a preempted request out of its slot, once nothing of it is in flight, its tokens are
    /// delivered, and its full pages are in the cache, which may evict them. **The victim is chosen
    /// again here**, since a request may have ended with the last batch. The victim waits in line
    /// at its place by arrival and starts again after what is left of its pages. Its input counts
    /// as many pages as it had, so once it has a slot it is denied none that it had before.
    ///
    /// Returns whether a request left, or turned out not to be preemptible. In both cases another
    /// iteration follows.
    pub(super) fn preempts(&mut self, h: &mut S, clients: &Clients) -> bool {
        if !self.shown || !self.ones.iter().flatten().any(|o| o.rests) {
            return false;
        }
        self.ones.iter_mut().flatten().for_each(|o| o.rests = false);
        self.asks_for_way(h);
        let out = |r: Option<InvocationIdWire>| self.out.iter().any(|o| Some(o.invocation) == r);
        let rests = |o: &One| o.rests && o.owed == 0 && o.open == 0 && !out(o.last);
        let Some(request_slot) = self.ones.iter().position(|o| o.as_ref().is_some_and(rests))
        else {
            return false;
        };
        let (Some(o), Some(s)) = (self.ones[request_slot].as_mut(), &mut self.request_slots) else {
            return false;
        };
        // Its client left, and the loop ends it.
        if !h.is_live(o.req) {
            return false;
        }
        // A request that emitted no token starts its prompt again.
        let root = if o.is_decoding() || o.seam > 0 {
            h.set_aside(s, RequestSlot(request_slot as u16))
        } else {
            Some(o.root)
        };
        let tokens = |n: Option<u64>| n.and_then(|n| u32::try_from(n).ok());
        let Some(root) = root else {
            (o.rests, o.stays) = (false, true);
            return true;
        };
        let (Some(prompt), Some(said)) = (
            tokens(h.input_token_count(root)),
            tokens(h.emitted_token_count(root)),
        ) else {
            // The run in the request slot is over, and the length of the next one is unknown.
            self.unserved(
                h,
                clients,
                request_slot,
                "it was set aside, and the session does not know the tokens of its next run",
            );
            return true;
        };
        let has = (o.pos + 1)
            .div_ceil(self.knobs.page.max(1))
            .max(o.input)
            .min(o.most);
        let again = o.begins_again(BeginsAgain {
            root,
            prompt: prompt + said,
            prompt_pages: has,
            seam: if said > 0 { prompt } else { 0 },
            counted: false,
            host_prefix: host_offload::HostPrefix::default(),
        });
        let (last, req) = (o.last, o.req);
        o.preemptions = Some(root);
        let _was_there = h.remove_request(s, RequestSlot(request_slot as u16));
        self.went.preemptions += 1;
        self.events.preempt(last, req);
        self.stands_up(request_slot);
        self.waits_again(again);
        true
    }

    /// Puts `o`, which had a request slot, back in line before all later arrivals. So only an
    /// earlier request that waits for the tokens of another can be before it. The pages reserved
    /// for those behind it are given up: it has none.
    pub(super) fn waits_again(&mut self, o: One) {
        let at = if self.reordered() {
            0
        } else {
            self.waiting.partition_point(|a| a.arrival() < o.arrival())
        };
        self.waiting.insert(at, Box::new(o));
        self.line_changed(true);
        let behind = self.waiting.iter_mut().skip(at + 1);
        for o in behind.take_while(|o| o.counted) {
            o.counted = false;
        }
    }

    /// Takes pages for a request with a slot. `(least, want)`: how many it needs, and how many it
    /// takes if they are there. Returns whether it has those that it needs.
    pub(super) fn more(
        h: &mut S,
        request_slots: Option<&mut S::ActiveRequests>,
        request_slot: RequestSlot,
        o: &mut One,
        stores: &[StoreIdWire],
        (least, want): (u32, u32),
        late: &mut bool,
    ) -> bool {
        let had = o.has;
        if let Some(s) = request_slots {
            Self::grow(h, s, request_slot, o, stores, (least, want));
        }
        *late |= o.has > had;
        o.has >= least
    }

    /// Takes pages for a prompt that has waited for its policy's limit: what is free, up to `want`,
    /// though it is too little, and the rest as it comes. Else those behind it that need fewer
    /// pages take them each time, without an end. They are pages of its input, which count as its
    /// own already.
    pub(super) fn takes_some(
        h: &mut S,
        request_slots: Option<&mut S::ActiveRequests>,
        request_slot: RequestSlot,
        o: &mut One,
        stores: &[StoreIdWire],
        want: u32,
        late: &mut bool,
    ) {
        let least = o.has + 1;
        let _some = Self::more(
            h,
            request_slots,
            request_slot,
            o,
            stores,
            (least, want),
            late,
        );
    }
}
