//! **The next batch**: made from what every request can take, submitted, and what each of its
//! requests is known to have asked.
use coral_runtime_requests::{BatchIndex, CallErrWire, InvocationIdWire, BatchRefusedWire, RequestSlot};
use crate::{BatchExecutor, HowMade};
use crate::clients::Clients;
use crate::scheduler_events::BatchedRequestWent;
use super::{BatchScheduler, FEW_TOKENS, One, Out, Quiet, answer, no_go};

impl<S: BatchExecutor> BatchScheduler<S> {
    /// Submits the next batch, if a request can run. `Some`: none was submitted, and why.
    pub(super) fn go(&mut self, h: &mut S, clients: &Clients) -> Result<Option<Quiet>, String> {
        let (mut quiet, mut late, mut asked, mut again, mut smaller) =
            (Quiet::Nobody, false, false, false, false);
        self.marks.lacks_none();
        self.let_go(h, clients);
        // After a batch that computed a value, one of tokens goes first, if a request can run.
        let behind_one = self.values.just_went();
        if behind_one {
            self.look_for_values(h);
            if self.next_at_once() && self.values_go(h, clients, false)? {
                return Ok(None);
            }
        } else if self.values_go(h, clients, false)? {
            return Ok(None);
        }
        let denied = |t: &Self| {
            t.slots_oldest_first
                .iter()
                .any(|s| t.ones[s.index()].as_ref().is_some_and(|o| !o.runs))
        };
        let mut full = self.may_run(h, true, &mut late)?;
        if denied(self) && self.gives_back(h)? {
            full = self.may_run(h, true, &mut late)?;
        }
        if full {
            quiet = Quiet::Clients;
        }
        loop {
            let suspect = |s: &RequestSlot| {
                self.ones[s.index()]
                    .as_ref()
                    .is_some_and(|o| o.suspect && o.runs)
            };
            self.alone = self.slots_oldest_first.iter().copied().find(suspect);
            let plan = self.share(h, &mut late, smaller, !asked && !smaller)?;
            // With nothing in flight, evicted pages are free at once, so a request that lacks one
            // gets it in this very batch. This is tried once, since the cache may have none to
            // give. With other batches in flight the pages are free once those are over, so they
            // are asked for before this batch goes. Requests that left pages to an earlier one get
            // them now if that one still has none.
            let left = self.marks.lacks_windowed_pages();
            if self.marks.lack()
                && !std::mem::replace(&mut asked, true)
                && (self.makes_room(h) || left)
            {
                if self.may_run(h, true, &mut late)? {
                    quiet = Quiet::Clients;
                }
                continue;
            }
            let Some(plan) = plan else {
                if let Some(o) = self.alone.and_then(|s| self.ones[s.index()].as_mut()) {
                    // This suspect cannot run now, so the next one is tried.
                    o.runs = false;
                    continue;
                }
                if !self.gives_back(h)? {
                    if self.windowed_stores.is_some()
                        && self.missing_pages
                        && !std::mem::replace(&mut smaller, true)
                    {
                        if self.may_run(h, true, &mut late)? {
                            quiet = Quiet::Clients;
                        }
                        continue;
                    }
                    if (behind_one || self.values.held_back())
                        && self.values_go(h, clients, true)?
                    {
                        return Ok(None);
                    }
                    self.tell_put_off(&quiet, h.lists_busy());
                    return Ok(Some(quiet));
                }
                if self.may_run(h, true, &mut late)? {
                    quiet = Quiet::Clients;
                }
                continue;
            };
            let plan = self.fit_draft_tokens(h, plan);
            let plan = self.or_greedy_twin(plan);
            if !self.clients_read(h, true) {
                quiet = Quiet::Clients;
                continue;
            }
            self.makes_places(h);
            let Some(went) = self.launch(h, plan) else {
                return Ok(Some(Quiet::Nobody));
            };
            match went {
                Ok(()) => break,
                // No request is at fault. A batch in flight has to be over first, so this iteration
                // waits for the oldest one, and the next batch is picked anew after it.
                Err(why @ BatchRefusedWire::Busy) => {
                    self.events.put_off(&no_go(&why));
                    return Ok(Some(quiet));
                }
                // Draft tokens may be the cause: a client with room for one token may have none for
                // four.
                // A request that was noted as greedy may be none. The full plan takes any. But an
                // input that left its unit is missing to both.
                Err(BatchRefusedWire::Refused(why))
                    if !self.value_left(why) && self.gives_up_greedy_twin(plan) =>
                {
                    self.events.refused(&format!("{why:?}"));
                }
                Err(BatchRefusedWire::Refused(why)) if self.discard_batch_drafts() => {
                    self.events.record_retry_without_drafts(&format!("{why:?}"));
                }
                Err(BatchRefusedWire::Refused(why))
                    if self.value_left(why) && !std::mem::replace(&mut again, true) =>
                {
                    self.events.refused(&format!("{why:?}"));
                    if self.values_go(h, clients, true)? {
                        return Ok(None);
                    }
                }
                Err(BatchRefusedWire::Refused(why)) => {
                    if self.refused(h, clients, why) {
                        quiet = Quiet::Clients;
                    }
                }
                // What it can run was computed from the same numbers, and its room was reported
                // right before. So the session's slot and this scheduler disagree, and waiting does
                // not help.
                Err(BatchRefusedWire::RequestCannotStep(p))
                    if self.takes.get(p).is_some_and(|t| *t > 0) =>
                {
                    self.events
                        .refused(&no_go(&BatchRefusedWire::RequestCannotStep(p)));
                    self.unserved(
                        h,
                        clients,
                        self.order[p].index(),
                        "its request slot does not take the step",
                    );
                }
                Err(BatchRefusedWire::Stopped(why)) => {
                    return answer("a batch", Err(CallErrWire::Stopped(why)));
                }
                // This scheduler made the list of step counts itself, or names a request that does
                // not run.
                Err(
                    why @ (BatchRefusedWire::InvalidStepCounts
                    | BatchRefusedWire::RequestCannotStep(_)),
                ) => return Err(format!("a batch was refused: {why:?}")),
            }
        }
        self.marks.went();
        self.values.tokens_went();
        self.went_on(&quiet, late, h.lists_busy());
        if self.passes.is_none() {
            self.hold_states(h);
        }
        (self.idle, self.stands) = (0, 0);
        Ok(None)
    }

    /// Submits the batch of the requests with [`One::take`] above 0, by plan `plan`. `None`: there
    /// are no request slots.
    pub(super) fn launch(&mut self, h: &mut S, plan: u32) -> Option<Result<(), BatchRefusedWire>> {
        self.line_up(plan)?;
        self.set_batch_draft_tokens();
        let began = self.pace.now();
        let sent = h.submit_batch(
            self.request_slots.as_mut()?,
            plan,
            &self.takes,
            &mut self.ends,
        );
        Some(sent.map(|invocation| {
            self.sent(h, invocation, plan, HowMade::Never);
            self.pace.submission_began(began);
        }))
    }

    /// Orders the requests as a batch of plan `plan` wants them, and notes how many steps each
    /// makes. `None`: there are no request slots.
    pub(super) fn line_up(&mut self, plan: u32) -> Option<()> {
        self.order = S::order(self.request_slots.as_ref()?);
        // Requests with few tokens come before the prompts: a plan with states needs that, and a
        // kernel may treat the first requests of a step differently from the rest. For other plans
        // the order does not matter.
        let most = self.short(plan).unwrap_or(FEW_TOKENS);
        let first = self.stand_first(0, |o| o.take > 0 && o.take <= most && o.pos > 0)?;
        // Requests that run come first: a batch has no gaps, and its plan has room for just them.
        // The others stay behind them until they run again.
        self.stand_first(first, |o| o.take > 0)?;
        let take = |request_slot: RequestSlot| {
            self.ones[request_slot.index()]
                .as_ref()
                .map_or(0, |o| o.take)
        };
        self.takes.clear();
        self.takes.extend(self.order.iter().map(|s| take(*s)));
        self.ends.clear();
        Some(())
    }

    /// Moves the requests for which `goes` holds to the front of those from index `from` on.
    /// Returns the index after the last of them.
    pub(super) fn stand_first(
        &mut self,
        from: usize,
        goes: impl Fn(&One) -> bool,
    ) -> Option<usize> {
        let s = self.request_slots.as_mut()?;
        let goes =
            |request_slot: RequestSlot| self.ones[request_slot.index()].as_ref().is_some_and(&goes);
        let (mut p, mut last) = (from, self.order.len());
        while p < last {
            if goes(self.order[p]) {
                p += 1;
                continue;
            }
            last -= 1;
            if goes(self.order[last]) {
                S::swap_batched_requests(s, BatchIndex(p as u32), BatchIndex(last as u32));
                self.order.swap(p, last);
                p += 1;
            }
        }
        Some(p)
    }

    /// Notes that batch `invocation` of plan `plan` was submitted, made as `how` says.
    /// Must be called before any request of `h` releases a page.
    pub(super) fn sent(&mut self, h: &S, invocation: InvocationIdWire, plan: u32, how: HowMade) {
        let went = |(request_slot, take): (&RequestSlot, &u32)| {
            let o = self.ones[request_slot.index()].as_ref()?;
            BatchedRequestWent::of(o.req, o.pos, o.prompt, *take)
        };
        self.events.went(
            invocation,
            plan,
            self.order.iter().zip(&self.takes).filter_map(went),
        );
        self.log_window_pages(h, invocation);
        self.events.made(how);
        if self.plan_of_size(plan) != plan {
            self.events.by_greedy_plan();
        }
        if let Some(what) = self.first_lacks.filter(|_| !self.waiting.is_empty()) {
            self.events.first_lacks(what);
        }
        self.track_draft_batch(invocation, plan);
        self.stopped = (
            std::mem::take(&mut self.state_save_counts).iter().sum(),
            Some(invocation),
        );
        self.left = std::mem::take(&mut self.mid_prompt_saves);
        let prompt = |(request_slot, take): (&RequestSlot, &u32)| {
            let of = self.ones[request_slot.index()].as_ref();
            of.map_or((0, 0), |o| {
                (
                    u64::from(o.prompt.saturating_sub(o.pos).min(*take)),
                    u64::from(o.pos),
                )
            })
        };
        let prompts = self.order.iter().zip(&self.takes).map(prompt);
        let (prompt, before) = prompts.fold((0, 0), |(all, before), (tokens, at)| {
            (all + tokens, before + tokens * at)
        });
        let before = u32::try_from(before / prompt.max(1)).unwrap_or(u32::MAX);
        // Only batches of token plans are timed. Whether a batch reads a prompt is decided by its
        // own tokens, since a plan that may take prompt tokens is also used for answers alone.
        let of_tokens = self.values.of_tokens(self.plan_of_size(plan));
        let timed = self
            .batch_times
            .as_mut()
            .filter(|_| of_tokens)
            .map(|t| t.goes(prompt > 0));
        self.out.push_back(Out {
            invocation,
            plan,
            prompt,
            before,
            sent_at: timed,
        });
        let reads_prompt = |(request_slot, _): (&RequestSlot, &u32)| {
            self.ones[request_slot.index()]
                .as_ref()
                .is_some_and(|o| !o.is_decoding())
        };
        let quiet = !self
            .order
            .iter()
            .zip(&self.takes)
            .filter(|(_, take)| **take > 0)
            .any(reads_prompt);
        self.pace.went(plan, quiet);
    }

    /// Advances the requests of the batch that was just submitted by its steps.
    pub(super) fn went_on(&mut self, quiet: &Quiet, late: bool, busy: u64) {
        for o in self.ones.iter_mut().flatten().filter(|o| o.take > 0) {
            o.suspect = false;
        }
        // The next batch is again for all requests.
        self.alone = None;
        self.tell_put_off(quiet, busy);
        // For a model without pages they are counted all the same ([`Self::open`]), but no request
        // holds one.
        if !self.stores.is_empty() {
            self.events
                .held_most(self.knobs.pages.saturating_sub(self.free()));
        }
        self.went.batches += 1;
        self.went.batches_delayed_by_allocation += u64::from(late);
        let invocation = self.newest();
        for (request_slot, take) in self
            .order
            .iter()
            .zip(&self.takes)
            .filter(|(_, take)| **take > 0)
        {
            let Some(o) = &mut self.ones[request_slot.index()] else {
                continue;
            };
            if o.is_decoding() && *take > 1 {
                o.open = *take;
            } else {
                // Others find a state that this part keeps on the way once its batch is over, as
                // they do for one where a prompt stops.
                if let Some(end) = o.leaves_mid_prompt_state(self.knobs.page.max(1)) {
                    o.kept = (end, invocation);
                }
                let reads = o.pos < o.prompt;
                o.pos += take;
                if reads {
                    o.prefill_batches.push((o.pos, invocation));
                    if o.is_decoding() {
                        o.prompt_ended = invocation;
                    }
                }
            }
            o.last = invocation;
            // `pos` includes this part by now: a step may go on from a piece that ends its prompt,
            // and from an earlier piece none does.
            o.owed += u32::from(o.is_decoding());
        }
        for e in self.ends.drain(..) {
            if let Some(o) = &mut self.ones[e.request_slot.index()] {
                o.ends.push(e.step);
            }
        }
    }
}
