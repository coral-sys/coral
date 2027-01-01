//! Small policies for the tests of the scheduler, each of one piece of
//! `coral-server-scheduling-policy`.
use coral_server_scheduling_policy::active_requests::{
    pack_batch, pack_batch_mixed, ByTimes, Dealing, MixRoom,
};
use coral_server_scheduling_policy::{
    as_long_as_reading, fewest_unread_first, most_cached_first, short_first, waited_long, Mix,
    Moment, NextStep, SchedulingPolicy, UnreadTokens, WaitingPrompt,
};
use coral_runtime_requests::PlanLimits;
use std::num::NonZeroU32;
use std::time::Duration;

/// While more than `beyond` prompts wait: the fewest unread tokens first, or with a number for
/// `short` those with at most so many. `turns`: answers get as much time as reading, and so many
/// prompt tokens as `rides` says may ride along.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Order {
    pub(crate) beyond: usize,
    pub(crate) short: Option<UnreadTokens>,
    pub(crate) max_wait: Duration,
    pub(crate) turns: bool,
    pub(crate) rides: u32,
}

impl SchedulingPolicy for Order {
    fn describe(&self) -> Vec<String> {
        vec![format!("{self:?}")]
    }
    fn reorders(&self, now: &Moment) -> bool {
        now.waiting_prompts > self.beyond
    }
    fn order(&self, now: &Moment, waiting: &mut [WaitingPrompt]) {
        match self.short {
            Some(most) => short_first(waiting, most, |p| self.goes_before_all(p, now)),
            None => fewest_unread_first(waiting, |p| self.goes_before_all(p, now)),
        }
    }
    fn goes_before_all(&self, prompt: &WaitingPrompt, _: &Moment) -> bool {
        waited_long(prompt, self.max_wait)
    }
    fn answers_alone(&self, now: &Moment) -> bool {
        self.turns && as_long_as_reading(now)
    }
    fn rides_along(&self, _: &Moment) -> u32 {
        self.rides
    }
}

/// The rule of Qwen3.6 on FP8 weights with draft tokens, with its own numbers
/// (`Fp8DraftsPolicy` of `coral-qwen36-h100-fp8`, whose tests hold that policy to them): by arrival
/// while at most 7 prompts wait, else the fewest unread tokens first; answers get as much time as
/// reading; and in their turn short prompts ride along, until somebody has waited for 30 s. What a
/// ride holds is the test's, whose steps are smaller.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AsFp8 {
    pub(crate) rides: u32,
}

impl AsFp8 {
    pub(crate) const MAX_WAIT: Duration = Duration::from_secs(30);
}

impl SchedulingPolicy for AsFp8 {
    fn describe(&self) -> Vec<String> {
        vec![format!("{self:?}")]
    }
    fn reorders(&self, now: &Moment) -> bool {
        now.waiting_prompts > 7
    }
    fn order(&self, now: &Moment, waiting: &mut [WaitingPrompt]) {
        fewest_unread_first(waiting, |p| self.goes_before_all(p, now));
    }
    fn goes_before_all(&self, prompt: &WaitingPrompt, _: &Moment) -> bool {
        waited_long(prompt, Self::MAX_WAIT)
    }
    fn answers_alone(&self, now: &Moment) -> bool {
        as_long_as_reading(now)
    }
    fn rides_along(&self, now: &Moment) -> u32 {
        let few = now.waiting_prompts <= 5 && now.writing <= 6;
        if few && now.longest_wait < Self::MAX_WAIT {
            self.rides
        } else {
            0
        }
    }
}

/// Prompts are cut by the times of the steps that went.
pub(crate) struct CutByTimes(ByTimes);

impl CutByTimes {
    pub(crate) fn new(doubles_at: NonZeroU32) -> Self {
        CutByTimes(ByTimes::new(Some(doubles_at)))
    }
}

impl SchedulingPolicy for CutByTimes {
    fn describe(&self) -> Vec<String> {
        vec![]
    }
    fn deal(&mut self, step: &NextStep<'_>, dealt: &mut Vec<u32>) -> Option<u32> {
        self.0.share(
            step.requests,
            step.request,
            (step.plans, step.dealing),
            dealt,
        )
    }
    fn observe_step_time(&mut self, plan: &PlanLimits, us: u64, before: u32) {
        self.0.observe_step_time(plan, us, before);
    }
}

/// Fewer prompt tokens beside answers.
pub(crate) struct Mixed(pub(crate) Mix, pub(crate) MixRoom);

impl SchedulingPolicy for Mixed {
    fn describe(&self) -> Vec<String> {
        vec![]
    }
    fn deal(&mut self, step: &NextStep<'_>, dealt: &mut Vec<u32>) -> Option<u32> {
        pack_batch_mixed(
            step.requests,
            step.request,
            (step.plans, step.dealing, self.0),
            dealt,
            &mut self.1,
        )
    }
}

/// A prompt that needs no more than an equal share of a step goes in whole, before longer ones that
/// came sooner.
pub(crate) struct ShortPass;

impl SchedulingPolicy for ShortPass {
    fn describe(&self) -> Vec<String> {
        vec![]
    }
    fn deal(&mut self, step: &NextStep<'_>, dealt: &mut Vec<u32>) -> Option<u32> {
        let how = Dealing {
            short_pass: true,
            ..step.dealing
        };
        pack_batch(
            step.requests,
            step.request,
            step.plans,
            how,
            u32::MAX,
            dealt,
        )
    }
}

/// A step with prompt tokens has at most so many tokens while requests are decoding.
pub(crate) struct AtMost(pub(crate) u32);

impl SchedulingPolicy for AtMost {
    fn describe(&self) -> Vec<String> {
        vec![]
    }
    fn most_beside_answers(&self) -> Option<u32> {
        Some(self.0)
    }
}

/// Who waits for a request slot: the most of its prompt in the cache first, with the policy's
/// default bound; who has one is read by arrival. Llama's order on two MI210s.
pub(crate) struct MostCached;

impl SchedulingPolicy for MostCached {
    fn describe(&self) -> Vec<String> {
        vec![]
    }
    fn reorders(&self, now: &Moment) -> bool {
        now.waiting_prompts > 0
    }
    fn slot_order(&self, now: &Moment, waiting: &mut [WaitingPrompt]) {
        most_cached_first(waiting, |p| self.goes_before_all(p, now));
    }
}

/// A prompt whose reading has begun is read to its end, and of the others the one with the fewest
/// unread tokens goes first.
pub(crate) struct BegunFirst;

impl SchedulingPolicy for BegunFirst {
    fn describe(&self) -> Vec<String> {
        vec![]
    }
    fn reorders(&self, now: &Moment) -> bool {
        now.waiting_prompts > 0
    }
    fn order(&self, now: &Moment, waiting: &mut [WaitingPrompt]) {
        waiting.sort_by_key(|p| {
            (
                !self.goes_before_all(p, now),
                !p.begun,
                p.unread_tokens,
                p.arrival,
            )
        });
    }
}
