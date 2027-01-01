//! **The order in which those that wait get a request slot, and in which prompts are read.** It is
//! the order of arrival, but where the target's policy says who goes first
//! ([`coral_server_scheduling_policy::SchedulingPolicy::slot_order`]): then **a request slot goes
//! to the one with the fewest new tokens**, to the first of those with few, if the target says how
//! many are few, or to the one with the most of its prompt in the cache. One that lacks room lets
//! others pass, unless it goes before all by that rule.
//!
//! What holds in the line of every target, whatever its policy says, stands in
//! [`coral_server_scheduling_policy::slot_line`]: who goes first while more wait than there are
//! request slots, and who is refused.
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
use coral_server_scheduling_policy::{
    slot_line, ArrivalOrder, CachedTokens, Moment, UnreadTokens, WaitingPrompt, GUARD,
};
use crate::clients::Clients;
use coral_runtime_requests::{PlanLimits, ReqIdWire, ServerEndReason};
use std::collections::VecDeque;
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
            had_slot: self.had_slot,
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
    pub(super) fn held_tokens(&self) -> u32 {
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

/// What those come to who wait for a request slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Line {
    /// The tokens of all that are still to be read.
    unread_tokens: u64,
    /// When the first of them came.
    pub(super) came: Option<Duration>,
}

impl<S: BatchExecutor> BatchScheduler<S> {
    /// How many requests are decoding.
    pub(super) fn writing(&self) -> usize {
        let all = self.ones.iter().flatten();
        all.filter(|o| o.is_decoding()).count()
    }

    /// Goes over the whole line once.
    fn line_now(&self) -> Line {
        let unread = self.waiting.iter().map(|o| u64::from(o.unread_tokens().0));
        Line {
            unread_tokens: unread.sum(),
            came: self.waiting.iter().map(|o| o.arrived_at).min(),
        }
    }

    /// Somebody came into the line, or, if `changed`, more or less of somebody's prompt was found:
    /// it is added up anew and put in order anew. Who leaves it changes no order.
    pub(super) fn line_changed(&mut self, changed: bool) {
        if changed {
            (self.line, self.in_order) = (None, false);
        }
    }

    /// Adds the line up if it changed since. The policy is asked several times for one batch, and
    /// the line may be thousands long.
    pub(super) fn adds_up_the_line(&mut self) {
        if self.line.is_none() {
            self.line = Some(self.line_now());
        }
    }

    /// What the policy is told of now.
    pub(super) fn moment(&self) -> Moment {
        let line = self.line.unwrap_or_else(|| self.line_now());
        debug_assert_eq!(line, self.line_now(), "the line changed and nobody said so");
        let writing = self.writing();
        let reads = self
            .ones
            .iter()
            .flatten()
            .filter(|o| !o.is_decoding())
            .map(|o| (u64::from(o.prompt.saturating_sub(o.pos)), o.arrived_at));
        let (mut waiting_prompts, mut unread_tokens) = (self.waiting.len(), line.unread_tokens);
        let mut came = line.came;
        for (unread, at) in reads {
            (waiting_prompts, unread_tokens) = (waiting_prompts + 1, unread_tokens + unread);
            came = Some(came.map_or(at, |t| t.min(at)));
        }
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
            request_slots: self.slots.into(),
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
        slot_line::reorders(&*self.policy, &self.ordered_at)
    }

    /// `next` has got a request slot: ends those in line that it passed though they came long
    /// before it ([`slot_line::is_passed_too_long`]). Each hears that another request needed its
    /// room, which its frontend tells as "the server is busy", and the server says on stderr who
    /// passed it. `came`: when the first of the line came.
    pub(super) fn refuses_who_is_passed(
        &mut self,
        h: &mut S,
        clients: &Clients,
        (next, came): (&One, Option<Duration>),
    ) {
        if came.is_none_or(|at| at.saturating_add(GUARD) >= next.arrived_at) {
            return;
        }
        let now = self.pace.now();
        let (passer, next) = (next.req, next.waiting_prompt(now));
        let (passed, stay): (VecDeque<_>, _) = std::mem::take(&mut self.waiting)
            .into_iter()
            .partition(|o| slot_line::is_passed_too_long(&o.waiting_prompt(now), &next));
        self.waiting = stay;
        for o in passed {
            self.events.refused_as_busy();
            let waited = now.saturating_sub(o.arrived_at);
            let line = says_who_passed((o.req, waited), (passer, next.waited));
            self.reports.say(format_args!("{line}"));
            clients.owe(h.end_request(o.req, ServerEndReason::Cancelled));
            self.over.push(*o);
        }
    }

    /// Those who wait, by arrival, or where the line `reorders` as the policy says.
    fn ordered_line(&self, reorders: bool) -> Vec<WaitingPrompt> {
        let now = self.pace.now();
        let mut line: Vec<WaitingPrompt> =
            self.waiting.iter().map(|o| o.waiting_prompt(now)).collect();
        line.sort_unstable_by_key(|p| p.arrival);
        if reorders {
            slot_line::order(&*self.policy, &self.ordered_at, &mut line);
        }
        line
    }

    /// Before request slots are given: those who wait stand as the policy says, else by arrival.
    /// **Pages are kept for the first ones, and never for one behind another who has none**: those
    /// would keep that one from its request slot, and with nobody running nobody ever gave them
    /// back.
    pub(super) fn orders_admission(&mut self) {
        let was = self.reordered();
        self.adds_up_the_line();
        self.ordered_at = self.moment();
        let reorders = self.reordered();
        if !reorders && !was {
            return;
        }
        // The order of a long line goes by what stands in it, and by no time. This runs before each
        // launch, with thousands in the line, and most steps change nothing of that.
        let long = slot_line::is_long(&self.ordered_at);
        if long && self.in_order {
            debug_assert!(
                self.ordered_line(true)
                    .iter()
                    .map(|p| p.arrival)
                    .eq(self.waiting.iter().map(|o| o.arrival())),
                "the line is not in order and nobody said so"
            );
            return;
        }
        self.in_order = long;
        let place = places(&self.ordered_line(reorders));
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
        let prompt = o.waiting_prompt(self.pace.now());
        slot_line::may_be_passed(&*self.policy, &prompt, &self.ordered_at)
    }

    /// `o` waits for something that only those with a request slot bring: room for its copy,
    /// another one's copy, or tokens that somebody runs. Whether nobody may get a request slot
    /// before it all the same, for by the policy it goes before all. That is so whatever number
    /// waits, also while they go by arrival. Then it gets its own in the end: who runs comes to an
    /// end, and with nobody left it is told that no room comes, and reads its text again.
    pub(super) fn blocks_admission(&self, o: &One) -> bool {
        let prompt = o.waiting_prompt(self.pace.now());
        slot_line::goes_before_all(&*self.policy, &prompt, &self.ordered_at)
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

/// What the server says as it refuses one that `passer` passed: both, each with how long it waited.
pub(super) fn says_who_passed(one: (ReqIdWire, Duration), passer: (ReqIdWire, Duration)) -> String {
    format!(
        "coral: request {} waited {:.1} s and is told that the server is busy: request {}, which waited {:.1} s, got a request slot",
        one.0.number,
        one.1.as_secs_f64(),
        passer.0.number,
        passer.1.as_secs_f64()
    )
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
