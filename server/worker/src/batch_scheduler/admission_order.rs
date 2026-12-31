//! **The order in which those that wait get a request slot, and in which prompts are read.** It is
//! the order of arrival, but where the target's policy says who goes first
//! ([`coral_server_scheduling_policy::SchedulingPolicy::slot_order`]): then **a request slot goes
//! to the one with the fewest new tokens**, to the first of those with few, if the target says how
//! many are few, or to the one with the most of its prompt in the cache. One that lacks room lets
//! others pass, unless it goes before all by that rule.
//!
//! **And the policy orders who reads among those with a request slot**
//! ([`coral_server_scheduling_policy::SchedulingPolicy::order`]): it may read the fewest new tokens
//! first. Prompts are read one behind the other, so
//! without that a chat with a hundred new tokens has a request slot at once and its first token
//! when all long ones before it are in.
//!
//! The rule is [`coral_server_scheduling_policy`]'s. Here stand the numbers that it asks for, and
//! the queue that it orders.
use super::{BatchScheduler, For, One};
use crate::BatchExecutor;
use coral_server_scheduling_policy::active_requests::{pack_batch, Dealing, RequestAsk};
use coral_server_scheduling_policy::{ArrivalOrder, CachedTokens, Moment, UnreadTokens, WaitingPrompt};
use coral_runtime_requests::PlanLimits;
use std::time::Duration;

impl One {
    /// What the rule asks of it at `now`, as one that waits for a request slot.
    fn waiting_prompt(&self, now: Duration) -> WaitingPrompt {
        let held = self.held_tokens();
        self.prompt_at(
            UnreadTokens(self.prompt.saturating_sub(held)),
            CachedTokens(held),
            now,
        )
    }

    /// What the rule asks of it at `now`, as one that has a request slot and reads.
    fn reading_prompt(&self, now: Duration) -> WaitingPrompt {
        let read = self.pos.min(self.prompt);
        self.prompt_at(
            UnreadTokens(self.prompt.saturating_sub(read)),
            CachedTokens(read),
            now,
        )
    }

    /// What the rule asks of it at `now`, with these counts of its prompt.
    fn prompt_at(
        &self,
        unread_tokens: UnreadTokens,
        cached_tokens: CachedTokens,
        now: Duration,
    ) -> WaitingPrompt {
        WaitingPrompt {
            unread_tokens,
            cached_tokens,
            waited: now.saturating_sub(self.arrived_at),
            resumes_answer: self.seam > 0,
            begun: !self.prefill_batches.is_empty(),
            arrival: self.arrival(),
        }
    }

    /// The tokens of its prompt that neither the cache nor the host's memory has, by the last look,
    /// which is behind a launch ([`BatchScheduler::look_ahead`]): of one who has just come all of
    /// them. It waits for a request slot.
    fn unread_tokens(&self) -> UnreadTokens {
        UnreadTokens(self.prompt.saturating_sub(self.held_tokens()))
    }

    /// The tokens of its prompt that the cache or the host's memory has, by the same look: of one
    /// who has just come none. It waits for a request slot.
    fn held_tokens(&self) -> u32 {
        self.known.max(self.host_prefix.reaches()).min(self.prompt)
    }

    /// Requests have their numbers in the order in which they arrived.
    pub(super) fn arrival(&self) -> ArrivalOrder {
        ArrivalOrder(self.req.number)
    }
}

/// While the policy says who goes first, so many of those that wait, from the first on, are asked
/// for whether they may get a request slot: it runs in front of a launch.
const CANDIDATES: usize = 32;

impl<S: BatchExecutor> BatchScheduler<S> {
    /// What the policy is told of now.
    pub(super) fn moment(&self) -> Moment {
        let writing = self
            .ones
            .iter()
            .flatten()
            .filter(|o| o.is_decoding())
            .count();
        let reads = self
            .ones
            .iter()
            .flatten()
            .filter(|o| !o.is_decoding())
            .map(|o| UnreadTokens(o.prompt.saturating_sub(o.pos)));
        let all = reads.chain(self.waiting.iter().map(One::unread_tokens));
        let (waiting_prompts, unread_tokens) =
            all.fold((0, 0), |(n, sum), t| (n + 1, sum + u64::from(t.0)));
        let reading = self.ones.iter().flatten().filter(|o| !o.is_decoding());
        let came = reading.chain(&self.waiting).map(|o| o.arrived_at).min();
        let longest_wait = came.map_or(Duration::ZERO, |at| self.pace.now().saturating_sub(at));
        let (read, read_tokens, answers, answers_step) = self
            .batch_times
            .as_ref()
            .map_or_else(Default::default, |t| {
                (t.read, t.read_tokens, t.answers, t.answer)
            });
        Moment {
            waiting_prompts,
            unread_tokens,
            longest_wait,
            writing,
            read,
            read_tokens,
            answers,
            answers_step,
        }
    }

    /// Deals out the next batch of `of` to the `n` requests that `ask` gives, if it is for decoding
    /// requests alone, though prompts wait: its plan, or `None` if it is not, or none of these can
    /// go on. Short prompts ride along where the policy says so
    /// ([`coral_server_scheduling_policy::SchedulingPolicy::rides_along`]). Who has more left to
    /// read stays out, or a piece of it would take the place of a short one.
    pub(super) fn deal_answers_turn<'a>(
        &self,
        of: For,
        (n, ask): (usize, impl Fn(usize) -> RequestAsk<'a>),
        (plans, dealing): (&[Option<PlanLimits>], Dealing),
        dealt: &mut Vec<u32>,
    ) -> Option<u32> {
        if of != For::Tokens {
            return None;
        }
        let now = self.moment();
        if !self.policy.answers_alone(&now) {
            return None;
        }
        let alone = pack_batch(n, &ask, plans, dealing, 0, dealt)?;
        let rides = self.policy.rides_along(&now);
        if rides == 0 {
            return Some(alone);
        }
        let short = |i: usize| {
            Some(ask(i))
                .filter(|r| r.len.saturating_sub(r.at) <= rides)
                .unwrap_or_default()
        };
        pack_batch(n, short, plans, dealing, rides, dealt)
    }

    /// Whether those who wait stand as the policy says, and not by arrival.
    pub(super) fn reordered(&self) -> bool {
        self.policy.reorders(&self.ordered_at)
    }

    /// Before request slots are given: those who wait stand as the policy says, else by arrival.
    /// **Pages are kept for the first ones, and never for one behind another who has none**: those
    /// would keep that one from its request slot, and with nobody running nobody ever gave them
    /// back.
    pub(super) fn orders_admission(&mut self) {
        let was = self.reordered();
        self.ordered_at = self.moment();
        let reorders = self.reordered();
        if !reorders && !was {
            return;
        }
        let now = self.pace.now();
        let mut line: Vec<WaitingPrompt> =
            self.waiting.iter().map(|o| o.waiting_prompt(now)).collect();
        line.sort_unstable_by_key(|p| p.arrival);
        if reorders {
            self.policy.slot_order(&self.ordered_at, &mut line);
        }
        let place = places(&line);
        let waiting = self.waiting.make_contiguous();
        waiting.sort_by_cached_key(|o| place(o.arrival()));
        waiting
            .iter_mut()
            .skip_while(|o| o.counted)
            .for_each(|o| o.counted = false);
    }

    /// The requests of a batch are dealt out in the order `order`, places of
    /// [`BatchScheduler::slots_oldest_first`] by arrival. Where the policy says who goes first,
    /// those that have a request slot and read change their places among each other. Who goes on
    /// from a token stays where it is.
    pub(super) fn orders_prompt_reads(&self, order: &mut [usize]) {
        let moment = self.moment();
        if !self.policy.reorders(&moment) {
            return;
        }
        let one = |i: &usize| {
            self.slots_oldest_first
                .get(*i)
                .and_then(|s| self.ones[s.index()].as_ref())
                .filter(|o| !o.is_decoding())
        };
        let now = self.pace.now();
        let mut line: Vec<WaitingPrompt> = order
            .iter()
            .filter_map(one)
            .map(|o| o.reading_prompt(now))
            .collect();
        self.policy.order(&moment, &mut line);
        let place = places(&line);
        let mut first: Vec<usize> = order.iter().copied().filter(|i| one(i).is_some()).collect();
        first.sort_by_cached_key(|i| one(i).map(|o| place(o.arrival())));
        for (at, i) in order.iter_mut().filter(|i| one(i).is_some()).zip(first) {
            *at = i;
        }
    }

    /// `o` waits and has no room: whether others may get a request slot before it.
    pub(super) fn may_be_passed(&self, o: &One) -> bool {
        self.policy
            .may_be_passed(&o.waiting_prompt(self.pace.now()), &self.ordered_at)
    }

    /// `o` waits for something that only those with a request slot bring: room for its copy,
    /// another one's copy, or tokens that somebody runs. Whether nobody may get a request slot
    /// before it all the same, for by the policy it goes before all. That is so whatever number
    /// waits, also while they go by arrival. Then it gets its own in the end: who runs comes to an
    /// end, and with nobody left it is told that no room comes, and reads its text again.
    pub(super) fn blocks_admission(&self, o: &One) -> bool {
        self.policy
            .goes_before_all(&o.waiting_prompt(self.pace.now()), &self.ordered_at)
    }

    /// Of those that wait so many, from the first on, are asked for whether they may get a request
    /// slot.
    pub(super) fn admission_candidates(&self) -> usize {
        if self.reordered() {
            CANDIDATES
        } else {
            usize::MAX
        }
    }
}

/// The place of each request in `line`, by its arrival.
fn places(line: &[WaitingPrompt]) -> impl Fn(ArrivalOrder) -> usize {
    let mut by_arrival: Vec<(ArrivalOrder, usize)> = line
        .iter()
        .enumerate()
        .map(|(i, p)| (p.arrival, i))
        .collect();
    by_arrival.sort_unstable();
    move |arrival| {
        by_arrival
            .binary_search_by_key(&arrival, |p| p.0)
            .map_or(usize::MAX, |i| by_arrival[i].1)
    }
}
