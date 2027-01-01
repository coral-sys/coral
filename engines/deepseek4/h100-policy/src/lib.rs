//! **What DeepSeek-V4-Flash decides of each step on four H100s** (plain Rust, no proof): who is
//! read next, and which steps the answers sit out.
#![forbid(unsafe_code)]

use coral_server_startup::policy::{
    fewest_unread_first, pack_batch, waited_long, Moment, NextStep, PlanLimits, RequestAsk,
    SchedulingPolicy, WaitingPrompt, GUARD,
};
use std::time::Duration;

/// **Short prompts are read first, together at most `BESIDE` tokens a step; behind them who has
/// waited for one and a half times as long as reading all that waits now takes; then who has begun,
/// to its end, and the others by the fewest unread tokens. While many wait, answers go into every
/// second step alone.**
///
/// The limit follows the line: long while much waits, so that short prompts still go first, short
/// while little does, so that newcomers do not pass a long one for ever. No step is for answers
/// alone while a prompt can be read: where answers are written quicker, more users wait for their
/// first token. What this gave on cards and what answers pay for it stands on the target's page of
/// the guarantee.
#[derive(Default)]
pub struct DeepSeek4Policy {
    /// How long the last step of the largest size took. `None`: none was timed yet.
    largest_step: Option<Duration>,
    /// How many steps have ended whose plan takes prompt tokens.
    prompt_steps: u32,
}

/// The prompt tokens of the largest step, with draft tokens and without: the step sizes of either
/// target end with it.
pub const LARGEST: u32 = 4_096;

/// So many halves of the reading of all that waits. A chosen number: among 21 forms that the
/// scheduler played on recorded loads, the one that ended ahead of vLLM or level most often
/// (simulated).
const HALVES: u32 = 3;

/// The unread tokens of the short prompts that go before all others: half of the largest step.
const BESIDE: u32 = LARGEST / 2;

/// While more prompts than this wait, answers sit out every second step. A chosen number: with 2
/// the first token comes sooner still and a whole answer later, with 8 the first token later
/// (simulated).
const MOST_WAIT: usize = 4;

/// Where reading the line takes so long, answers sit out no more: 400,000 tokens at 136 ms a step
/// (300,000 to 600,000 gave the same, simulated).
pub(crate) const LONG_LINE: Duration = Duration::from_millis(13_400);

impl DeepSeek4Policy {
    /// How long reading so many tokens takes, by the last step of the largest size, if one was
    /// timed.
    pub(crate) fn reading(&self, unread: u64) -> Option<Duration> {
        let steps = u32::try_from(unread.div_ceil(u64::from(LARGEST))).unwrap_or(u32::MAX);
        self.largest_step.map(|step| step.saturating_mul(steps))
    }

    /// Who has waited for so long goes before all but the short ones.
    fn limit(&self, now: &Moment) -> Duration {
        self.reading(now.unread_tokens)
            .map_or(GUARD, |t| (t.saturating_mul(HALVES) / 2).min(GUARD))
    }
}

/// How many of `line`, from the first on, are prompts that nobody has begun, together at most
/// [`BESIDE`] tokens.
fn short_ones(line: &[WaitingPrompt]) -> usize {
    let mut room = BESIDE;
    line.iter()
        .take_while(|p| {
            let left = room.checked_sub(p.unread_tokens.0);
            room = left.unwrap_or(0);
            left.is_some() && !p.begun
        })
        .count()
}

/// It may run and has prompt tokens to read.
fn reads(ask: &RequestAsk<'_>) -> bool {
    ask.runs && ask.at < ask.len
}

impl SchedulingPolicy for DeepSeek4Policy {
    fn describe(&self) -> Vec<String> {
        vec![
            format!("prompts with few new tokens, together at most {BESIDE}, are read first; then those that have waited for {HALVES} halves of the time that reading all that waits takes, by arrival"),
            "then a prompt that has begun, to its end, and the others with the fewest new tokens first; one that was preempted in the middle of its answer, or has waited 300 s, goes before all".into(),
            format!("while more than {MOST_WAIT} prompts wait with less than {} ms of reading together, answers go on in every second step alone", LONG_LINE.as_millis()),
        ]
    }
    fn reorders(&self, now: &Moment) -> bool {
        now.waiting_prompts > 0
    }
    /// A late prompt keeps at least half of each step from the short ones, and takes the free
    /// pages for its piece before those that came after it. From [`GUARD`] on it is read before the
    /// short ones too, and one whose answer was cut off is so at once.
    fn order(&self, now: &Moment, waiting: &mut [WaitingPrompt]) {
        let before_all = |p: &WaitingPrompt| waited_long(p, GUARD);
        let is_late = |p: &WaitingPrompt| self.goes_before_all(p, now);
        fewest_unread_first(waiting, before_all);
        let guarded = waiting.iter().take_while(|p| before_all(p)).count();
        let short = guarded + short_ones(&waiting[guarded..]);
        let rest = &mut waiting[short..];
        fewest_unread_first(rest, is_late);
        let late = rest.iter().take_while(|p| is_late(p)).count();
        rest[late..].sort_by_key(|p| !p.begun);
    }
    fn goes_before_all(&self, prompt: &WaitingPrompt, now: &Moment) -> bool {
        waited_long(prompt, self.limit(now))
    }
    /// The scheduler asks this several times for one step and always gets the same answer:
    /// `prompt_steps` moves once a step has ended. **A step that would carry no token without the
    /// answers has them**, or no step would go and they would wait for ever.
    fn deal(&mut self, step: &NextStep<'_>, dealt: &mut Vec<u32>) -> Option<u32> {
        let (waiting, unread) = (0..step.requests)
            .map(step.request)
            .filter(reads)
            .fold((0, 0), |(n, sum), r| (n + 1, sum + u64::from(r.len - r.at)));
        let (n, plans, how) = (step.requests, step.plans, step.dealing);
        let line = self.reading(unread).unwrap_or_default();
        if waiting > MOST_WAIT && line < LONG_LINE && self.prompt_steps % 2 == 1 {
            let without_answers = |i: usize| {
                let ask = (step.request)(i);
                RequestAsk {
                    runs: reads(&ask),
                    ..ask
                }
            };
            let plan = pack_batch(n, without_answers, plans, how, u32::MAX, dealt);
            if plan.is_some() && dealt.iter().any(|tokens| *tokens > 0) {
                return plan;
            }
            dealt.clear();
        }
        pack_batch(n, step.request, plans, how, u32::MAX, dealt)
    }
    fn observe_step_time(&mut self, plan: &PlanLimits, us: u64, _: u32) {
        if plan.takes_prompts {
            self.prompt_steps = self.prompt_steps.wrapping_add(1);
            if plan.max_steps == u64::from(LARGEST) {
                self.largest_step = Some(Duration::from_micros(us));
            }
        }
    }
}

#[cfg(test)]
mod tests;
