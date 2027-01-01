//! **What the target decides of each step**: who is read next, and how many pages a request takes.
use coral_server_startup::policy::{
    short_first, waited_long, Moment, SchedulingPolicy, UnreadTokens, WaitingPrompt,
};
use std::num::NonZeroU32;
use std::time::Duration;

/// A prompt with at most so many unread tokens is a short one.
const SHORT: UnreadTokens = UnreadTokens(1_024);

/// Who has waited for so long goes before all others.
const LIMIT: Duration = Duration::from_millis(2_000);

/// While more requests than this write, a step that reads has at most [`BESIDE`] rows: a larger one
/// makes them wait too long for their next token.
const FEW: usize = 4;

/// The most rows of a step that reads while more than [`FEW`] write.
const BESIDE: u32 = 1_024;

/// **Short prompts first, but nobody waits longer than a limit for others to pass**; each kind by
/// arrival, a prompt cut behind any of its tokens, and a running request takes one page at a time.
/// The numbers are those that Llama's sessions chose on the same chips; none was measured on this
/// model.
pub(crate) struct ShortFirst;

impl SchedulingPolicy for ShortFirst {
    fn describe(&self) -> Vec<String> {
        vec![
            format!(
                "prompts of at most {} unread tokens are read first, and who has waited for {} ms goes before all",
                SHORT.0,
                LIMIT.as_millis()
            ),
            "a prompt is cut behind any of its tokens, so that it fills the step".into(),
            format!("while more than {FEW} requests write, a step that reads has at most {BESIDE} rows"),
            "a running request takes one page at a time".into(),
        ]
    }

    fn reorders(&self, now: &Moment) -> bool {
        now.waiting_prompts > 1
    }

    fn order(&self, now: &Moment, waiting: &mut [WaitingPrompt]) {
        short_first(waiting, SHORT, |p| self.goes_before_all(p, now));
    }

    fn goes_before_all(&self, prompt: &WaitingPrompt, _: &Moment) -> bool {
        waited_long(prompt, LIMIT)
    }

    fn most_beside_answers(&self, writing: usize) -> Option<u32> {
        (writing > FEW).then_some(BESIDE)
    }

    fn cuts_prompts_at(&self) -> Option<NonZeroU32> {
        Some(NonZeroU32::MIN)
    }

    fn has_greedy_twins(&self) -> bool {
        true
    }

    fn pages_at_once(&self) -> u32 {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::STEP_SIZES;
    use coral_server_startup::policy::{ArrivalOrder, CachedTokens};

    /// Short ones go before a long one that came sooner, and each kind goes by arrival. Who has
    /// waited for the limit goes before them, and so does one in the middle of its answer.
    #[test]
    fn short_ones_go_first_and_who_waited_before_them() {
        let of = |arrival, tokens, waited| WaitingPrompt {
            unread_tokens: UnreadTokens(tokens),
            cached_tokens: CachedTokens(0),
            waited,
            resumes_answer: arrival == 6,
            had_slot: false,
            begun: false,
            arrival: ArrivalOrder(arrival),
        };
        let mut line = [
            of(1, 9_000, LIMIT),
            of(2, 5_000, LIMIT.saturating_sub(Duration::from_millis(1))),
            of(3, SHORT.0, Duration::ZERO),
            of(4, SHORT.0 + 1, Duration::ZERO),
            of(5, 1, Duration::ZERO),
            of(6, 8_000, Duration::ZERO),
        ];
        line.reverse();
        ShortFirst.order(&Moment::default(), &mut line);
        assert_eq!(line.map(|p| p.arrival.0), [1, 6, 3, 5, 2, 4]);
    }

    /// **At four writers a step that reads may be the largest, at five it has 1,024 rows**, a size
    /// that the target has.
    #[test]
    fn five_writers_wait_for_no_large_step() {
        let of = |writing| ShortFirst.most_beside_answers(writing);
        assert_eq!([0, 1, 4].map(of), [None; 3]);
        assert_eq!([5, 32, 256].map(of), [Some(BESIDE); 3]);
        let sizes = |rows| STEP_SIZES.iter().any(|s| s.tokens == rows);
        assert!(sizes(u64::from(BESIDE)) && sizes(2_048));
    }

    /// A prompt may be cut behind each of its tokens, so it fills whatever rows a step has left.
    #[test]
    fn a_prompt_is_cut_behind_any_token() {
        let cut = ShortFirst.cuts_prompts_at().map(NonZeroU32::get);
        assert_eq!(cut, Some(1));
    }
}
