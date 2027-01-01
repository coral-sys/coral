//! **What comes back**: the oldest batch waited for, its tokens given to their requests and on to
//! the clients, and a session in which nothing moves.
use coral_runtime_requests::{BatchRefusedWire, EndWire, InvocationIdWire, ServerEndReason};
use crate::{BatchExecutor, FollowingSubmission};
use crate::clients::Clients;
use super::{BatchScheduler, IDLE, Out, Quiet, STANDS, answer};

impl<S: BatchExecutor> BatchScheduler<S> {
    /// **Waits for the oldest batch and submits the prepared one right after it**
    /// ([`BatchExecutor::wait_and_maybe_submit`]), so the devices wait only for the session. Then
    /// the tokens that came are judged; they go to the clients after the launch. Nothing is
    /// submitted if no batch was prepared or if something changed: then the next one is picked
    /// anew. A refused batch changes nothing.
    pub(super) fn on(&mut self, h: &mut S, clients: &Clients) -> Result<(), String> {
        // After a batch without tokens the next one is picked anew.
        if self.values_over(h)? && self.out.is_empty() {
            self.next = None;
            return Ok(());
        }
        let next = self
            .next
            .take()
            .filter(|plan| self.line_up(*plan).is_some());
        // A request that arrives while the devices work gets into the very next batch if a slot is
        // free and no request in line before it lacks room.
        let joins =
            self.can_admit_request(self.oldest()) && self.can_admit_first_waiting() != Some(false);
        let Some(s) = &mut self.request_slots else {
            return Ok(());
        };
        let went = h.wait_and_maybe_submit(
            s,
            next.map(|plan| (plan, self.takes.as_slice())),
            joins,
            &mut self.ends,
        );
        let went = answer("a wait for a batch", went)?;
        let back = self.out.pop_front();
        // Before the batch behind it is noted: with one in flight at most, no two overlap.
        if let Some(o) = &back {
            self.events.back(o.invocation);
        }
        let ns = if back.is_some() {
            self.pace.record_arrival()
        } else {
            0
        };
        if back.as_ref().is_some_and(|o| o.sent_at.is_none()) {
            self.completed_untimed();
        }
        let size = back
            .as_ref()
            .and_then(|o| self.plans.get(self.plan_of_size(o.plan) as usize))
            .copied()
            .flatten();
        if let (
            Some(t),
            Some(Out {
                sent_at: Some(went),
                prompt,
                before,
                ..
            }),
        ) = (&mut self.batch_times, &back)
        {
            let took = t.completed(went.at);
            if let Some(plan) = size {
                // Without a prompt token none stands before one.
                let before = if *prompt > 0 { *before } else { 0 };
                t.took(&plan, took, (went.read(*prompt), before));
                self.policy.observe_step_time(
                    &plan,
                    u64::try_from(took.as_micros()).unwrap_or(u64::MAX),
                    before,
                );
                self.events.step_us(t.by.all());
            }
        }
        match (went, next) {
            (FollowingSubmission::Attempted(Ok(invocation), how), Some(plan)) => {
                self.went.ready += 1;
                self.sent(h, invocation, plan, how);
                self.went_on(&Quiet::Nobody, false, h.lists_busy());
                self.hold_states(h);
            }
            (FollowingSubmission::Attempted(Err(why), _), next) => {
                if matches!(why, BatchRefusedWire::Refused(why) if !self.value_left(why)) {
                    // The batch is picked again, and by the full plan.
                    next.map(|plan| self.gives_up_greedy_twin(plan));
                }
                self.did_not_go(&why)?
            }
            (FollowingSubmission::Attempted(..) | FollowingSubmission::NotSubmitted, _) => {}
        }
        // `None` if nothing was in flight; then `late` is empty too.
        let ran = back.as_ref().map(|b| b.invocation);
        // The devices wait only for the draft pass, so it goes first, and the clients are told
        // while it runs.
        self.launch_draft_pass(h)?;
        let answers = self.deliver_completed(h, clients, ran)?;
        if let Some(b) = back {
            self.events.step_over(b.plan, ns, b.prompt, answers);
        }
        // A request whose last part was in this batch has left its slot only now, when the batch
        // after it had been submitted already. So its pages wait for that one too.
        let newest = self.newest();
        self.departed
            .iter_mut()
            .filter(|l| l.one.last == ran)
            .for_each(|l| l.until = newest);
        // Now that the batch is judged, the session holds nothing more for requests that waited
        // only for it.
        for l in self
            .departed
            .extract_if(.., |l| l.until <= ran)
            .collect::<Vec<_>>()
        {
            self.gets_over(l.one);
        }
        self.finish_speculative_batch(h, clients)?;
        if self.passes.is_some() {
            self.hold_states(h);
        }
        self.pages_due();
        Ok(())
    }

    /// Prepares the next batch, waits for the oldest one and delivers its tokens. New requests were
    /// admitted before this, and requests whose client left were ended by the loop.
    pub(super) fn read_oldest_batch(&mut self, h: &mut S, clients: &Clients) -> Result<(), String> {
        self.ahead(h, false)?;
        let room = self.makes_room(h);
        // Evicted pages are free once all batches in flight are over: with a single one, right
        // after this wait.
        if room || self.missing_pages && !(self.marks.gives() && self.out.len() == 1) {
            self.ahead(h, !room)?;
        }
        self.look_ahead(h);
        self.shown = self.shown || self.tell(h, clients);
        self.on(h, clients)?;
        if self.nobody() {
            // The loop may sleep now and run no further iteration, so everything that the requests
            // held goes back here, their last step at the end.
            self.behind(h, clients)?;
            while !self.out.is_empty() {
                self.on(h, clients)?;
            }
            self.release_ended(h)?;
            return self.on(h, clients);
        }
        // With nothing in flight the loop first checks which requests came and left, and the next
        // batch is picked with them.
        if self.out.is_empty() {
            Ok(())
        } else {
            self.behind(h, clients)
        }
    }

    /// Hands the tokens of batch `ran`, which were read, to their requests. A request that is over
    /// by them leaves its slot. Returns how many requests that go on got some.
    pub(super) fn deliver_completed(
        &mut self,
        h: &mut S,
        clients: &Clients,
        ran: Option<InvocationIdWire>,
    ) -> Result<u64, String> {
        let Some(s) = &mut self.request_slots else {
            return Ok(0);
        };
        self.back.clear();
        answer(
            "the tokens of a batch",
            h.deliver_completed_tokens(s, &mut self.back),
        )?;
        self.events.texts_lost(h.texts_lost(s));
        let mut back = std::mem::take(&mut self.back);
        let mut answers = 0;
        // A prompt piece that does not end the prompt gives no token, and that is no end.
        for x in back.drain(..) {
            clients.owe(x.wake);
            let slot = x.request_slot.index();
            // A part is back when its batch is, whether it gave a token, a block or nothing.
            if let Some(o) = self.ones[slot]
                .as_mut()
                .filter(|o| !x.over && o.is_owed(ran))
            {
                o.owed = o.owed.saturating_sub(1);
                answers += u64::from(x.ended != Some(EndWire::Fault));
            }
            if x.ended.is_none() && !x.over {
                continue;
            }
            // A request that was over already has no slot any more, and this part ran for nothing.
            let Some(q) = self.ones[slot].as_ref().map(|o| o.req) else {
                if let Some(l) = self
                    .departed
                    .iter()
                    .find(|l| l.request_slot == x.request_slot && l.one.last >= ran)
                {
                    self.events.dropped_batched_request(ran, l.one.req);
                }
                continue;
            };
            // The client is told only that there was a fault, and the server goes on, so the cause
            // is reported here.
            if x.ended == Some(EndWire::Fault) {
                self.went.faulted += 1;
                self.reports.say(format_args!(
                    "coral: request {} was ended by a fault: batch {} gave a token for it that is none of the vocabulary, or that its decode rule does not take",
                    q.number,
                    ran.map_or(0, |r| r.0)
                ));
            }
            // Its token did not come and its client was not told. A request that is dropped here
            // has to be told of its end.
            if h.is_live(q) {
                self.went.undelivered += 1;
                self.tell_unserved(
                    q,
                    &format!("its token came back and could not be handed out: {x:?}"),
                );
                clients.owe(h.end_request(q, ServerEndReason::Unserved));
            }
            self.stands_up(slot);
        }
        self.back = back;
        Ok(answers)
    }

    /// Nothing ran because clients have to read first. After [`STANDS`] such iterations in a row
    /// the requests whose clients have no room are ended, each with a line on stderr, so that no
    /// request waits forever unnoticed.
    pub(super) fn stands(&mut self, h: &mut S, clients: &Clients) {
        self.events.lists_busy(h.lists_busy());
        self.stands += 1;
        if self.stands < STANDS {
            return;
        }
        self.stands = 0;
        if self.nobody() {
            self.reports.say(format_args!(
                "coral: the last tokens of a request wait for its client since {STANDS} looks"
            ));
        }
        // A request that is paused for a page waits for what one of these holds, and goes on once
        // that one is ended.
        let mut ended = false;
        for request_slot in 0..self.ones.len() {
            if self.ones[request_slot]
                .as_ref()
                .is_some_and(|o| !o.runs && !h.can_reserve(o.req))
            {
                self.unserved(
                    h,
                    clients,
                    request_slot,
                    "its client took no token and had its list at every look",
                );
                ended = true;
            }
        }
        if !ended && !self.nobody() {
            // These requests do not wait for their own clients, so they are treated as any others
            // that cannot go on.
            self.idle = IDLE;
            self.stuck(h, clients);
        }
    }

    /// Nothing ran although there are requests. After [`IDLE`] such iterations the oldest is ended,
    /// so that those behind it get their turn.
    pub(super) fn stuck(&mut self, h: &mut S, clients: &Clients) {
        self.idle += 1;
        if self.idle < IDLE {
            return;
        }
        self.idle = 0;
        let first = self
            .ones
            .iter()
            .flatten()
            .chain(self.waiting.iter().map(|o| &**o))
            .map(|o| o.req)
            .min_by_key(|q| q.number);
        if let Some(q) = first {
            self.tell_unserved(q, "nothing is on its way, and no batch can be made for it");
            clients.wake_all(h.end_request(q, ServerEndReason::Unserved));
            self.left(h, q);
        }
    }
}
