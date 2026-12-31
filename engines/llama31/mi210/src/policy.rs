//! **What Llama 3.1 8B decides of each step on MI210s**: [`OneGpu`], [`TwoGpus`], and
//! [`BesideDrafter`] on two with a drafter from another checkpoint.
use coral_server_startup::policy::{
    describe_most_cached_first, most_cached_first, pack_batch, pack_batch_mixed, Mix, MixRoom,
    Moment, NextStep, PlanLimits, SchedulingPolicy, WaitingPrompt, GUARD,
};

/// By arrival, and with many answers a step takes fewer prompt tokens than fit ([`MIX`]).
#[derive(Default)]
pub struct OneGpu {
    room: MixRoom,
}

/// For the recorded coding sessions, 32 requests at once on one MI210 (this crate's README).
const MIX: Mix = Mix {
    most: 768,
    from: 28,
    saves: 64,
    least: 256,
};

impl SchedulingPolicy for OneGpu {
    fn describe(&self) -> Vec<String> {
        vec![format!(
            "prompts are read in the order of arrival; from {} answers on a step has at most {} tokens",
            MIX.from, MIX.most
        )]
    }
    fn deal(&mut self, step: &NextStep<'_>, dealt: &mut Vec<u32>) -> Option<u32> {
        pack_batch_mixed(
            step.requests,
            step.request,
            (step.plans, step.dealing, MIX),
            dealt,
            &mut self.room,
        )
    }
}

/// Slots to the most cached first ([`most_cached_first`]), reads by arrival, steps full,
/// and **the longest step only while [`MANY_WAIT`] prompt tokens or more wait** that have a request
/// slot. A step costs its whole size however few rows it has, so none half empty is taken.
///
/// This is a trade for the first token. MEASURED on two MI210s beside the same server without the
/// longest step, on recorded sessions without pauses (two starts a side, the cards changed over, 29
/// December 2026), at 24 and 32 users: the first token came after 2.4 and 3.7 s in the mean for 3.4
/// and 5.6, whole answers 0.995 and 1.006 times as fast, an answer was written at 0.86 of the
/// speed, and the longest pause inside one was 0.76 s for 0.45. The number was chosen before that
/// run, by a replay of other sessions.
pub struct TwoGpus;

/// So many waiting prompt tokens all but fill the longest step, of 4,864 rows.
const MANY_WAIT: u64 = 4_400;

/// The longest step while fewer wait.
const FEW_WAIT_STEP: u64 = 2_432;

/// The most tokens of a step while so many prompt tokens wait.
pub(crate) const fn longest_step(waiting: u64) -> u64 {
    if waiting >= MANY_WAIT {
        u64::MAX
    } else {
        FEW_WAIT_STEP
    }
}

impl SchedulingPolicy for TwoGpus {
    fn describe(&self) -> Vec<String> {
        let steps = format!("prompts are read in the order of arrival; a step has more than {FEW_WAIT_STEP} tokens only while at least {MANY_WAIT} prompt tokens wait");
        vec![steps, describe_most_cached_first(GUARD)]
    }
    fn reorders(&self, now: &Moment) -> bool {
        now.waiting_prompts > 0
    }
    fn slot_order(&self, now: &Moment, waiting: &mut [WaitingPrompt]) {
        most_cached_first(waiting, |p| self.goes_before_all(p, now));
    }
    fn deal(&mut self, step: &NextStep<'_>, dealt: &mut Vec<u32>) -> Option<u32> {
        let waiting: u64 = (0..step.requests)
            .map(step.request)
            .filter(|r| r.runs)
            .map(|r| u64::from(r.len.saturating_sub(r.at)))
            .sum();
        let longest = longest_step(waiting);
        let plans: Vec<Option<PlanLimits>> = step
            .plans
            .iter()
            .map(|p| p.filter(|p| p.max_steps <= longest))
            .collect();
        pack_batch(
            step.requests,
            step.request,
            &plans,
            step.dealing,
            u32::MAX,
            dealt,
        )
    }
}

/// By arrival, each step as full as it goes, and draft tokens from two places ([`FROM_TEXT`]).
pub struct BesideDrafter;

/// Behind a match of so many tokens an answer takes the draft tokens of its own text, of a shorter
/// one the drafter's. CHOSEN on one half of the recorded chats of 12 users and counted on the other
/// half and on those of 32 users: 2.88 and 2.81 tokens a step with three passes.
const FROM_TEXT: u32 = 4;

impl SchedulingPolicy for BesideDrafter {
    fn describe(&self) -> Vec<String> {
        vec![
            "prompts are read in the order of arrival".into(),
            format!("draft tokens: from an answer's own text behind a match of {FROM_TEXT} tokens, else from the drafter"),
        ]
    }
    fn text_before_drafter(&self) -> Option<u32> {
        Some(FROM_TEXT)
    }
}
