//! **Short prompts first, but nobody waits longer than a limit for others to pass**
//! ([`ShortPromptsFirst`]): one policy for all targets that name it with their own numbers.
use crate::{short_first, waited_long, Moment, SchedulingPolicy, UnreadTokens, WaitingPrompt};
use std::num::NonZeroU32;
use std::time::Duration;

/// **Short prompts first, but nobody waits longer than a limit for others to pass**; each kind by
/// arrival, and each step as full as it goes, but for the rows of a step beside many who write.
///
/// **A running request takes one page at a time.** It is for a pool that is small for the requests
/// that a step holds: with eight pages at once each would hold more than its answer may ever fill.
///
/// The numbers are the target's, and each rule has one that switches it off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortPromptsFirst {
    /// A prompt with at most so many unread tokens is a short one. 0: none is, and all go by
    /// arrival.
    pub short: UnreadTokens,
    /// Who has waited for so long goes before all others. A long prompt waits for it at the most,
    /// and for those who had waited so long before it, however many short ones come meanwhile.
    pub limit: Duration,
    /// While more requests than this write, a step that reads has at most `rows_beside` rows: a
    /// larger one makes them wait too long for their next token. With so few it is worth it, for
    /// the first token of the others. `usize::MAX`: a step that reads has as many rows as a plan
    /// holds.
    pub few_writers: usize,
    /// The most rows of a step that reads while more than `few_writers` write.
    pub rows_beside: u32,
    /// Whether the target has two plans for each size of a step
    /// ([`SchedulingPolicy::has_greedy_twins`]).
    pub greedy_twins: bool,
}

impl SchedulingPolicy for ShortPromptsFirst {
    fn describe(&self) -> Vec<String> {
        let Self {
            short,
            limit,
            few_writers,
            rows_beside,
            ..
        } = self;
        vec![
            format!(
                "prompts of at most {} unread tokens are read first, and who has waited for {} ms goes before all",
                short.0,
                limit.as_millis()
            ),
            "a prompt is cut behind any of its tokens, so that it fills the step".into(),
            format!("while more than {few_writers} requests write, a step that reads has at most {rows_beside} rows"),
            "a running request takes one page at a time".into(),
        ]
    }

    fn reorders(&self, now: &Moment) -> bool {
        now.waiting_prompts > 1
    }

    fn order(&self, now: &Moment, waiting: &mut [WaitingPrompt]) {
        short_first(waiting, self.short, |p| self.goes_before_all(p, now));
    }

    fn goes_before_all(&self, prompt: &WaitingPrompt, _: &Moment) -> bool {
        waited_long(prompt, self.limit)
    }

    fn most_beside_answers(&self, writing: usize) -> Option<u32> {
        (writing > self.few_writers).then_some(self.rows_beside)
    }

    /// Behind any token, not only where a page ends, so that the end of a page leaves no row
    /// of a step empty.
    fn cuts_prompts_at(&self) -> Option<NonZeroU32> {
        Some(NonZeroU32::MIN)
    }

    fn has_greedy_twins(&self) -> bool {
        self.greedy_twins
    }

    fn pages_at_once(&self) -> u32 {
        1
    }
}

#[cfg(test)]
#[path = "short_prompts_tests.rs"]
mod tests;
