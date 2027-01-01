//! **What Gemma 3 decides of each step on two MI210s**, with text alone ([`GemmaText`]) and with
//! pictures ([`GemmaPictures`]).
use coral_server_startup::policy::{
    by_times, by_class_then_arrival, waited_long, ByTimes, Dealing, Moment, NextStep, PlanLimits,
    InputsTogether, SchedulingPolicy, UnreadTokens, WaitingPrompt, GUARD,
};

/// The size of a step with prompt tokens goes by the times of this server's steps: a prompt's batch
/// is cut where the oldest one has its first token clearly sooner by it. A prompt that needs no
/// more than an equal share of a step goes in whole beside longer ones that came sooner. One with
/// at most `SMALL` unread tokens is read first however few wait, and while more than `MANY` wait
/// those with at most `SHORT` go before all longer ones.
///
/// The cut and the equal share were chosen by a replay with this target's step times, the share at
/// 12 users: a short question no longer waits seconds behind a long prompt. With 12 users the order
/// by `MANY` seldom acts. Played on two MI210s with 24 users, together with the word table in
/// halves, two pairs beside vLLM 0.34.0: the first token 1.52 times as soon as vLLM's, a token
/// behind it 1.10 times. What that order gives alone was not played.
pub struct GemmaText {
    times: ByTimes,
}

/// Without it a question of 427 tokens waited 26 s behind five long prompts of 104,000, three times
/// of three (MEASURED on two MI210s, 12 users): six were read at once, and a sixth of a step
/// is 341.
///
/// MEASURED on two MI210s, tuning text. Together with AMD's attention and steps of 2,432 rows,
/// beside the server without all three, 12 users with 24 chats, two starts a set: 0.54 times as
/// many short questions waited over 3 s, the first word came 1.36 times as fast, a token 1.10
/// times. With 24 users, one pair, the first word came 0.967 times as fast, where 0.97 was asked:
/// the rule is taken as a choice all the same. Alone, beside the server without it, five starts a
/// set over three: 0.62 times as many, and a token took 3 % longer.
///
/// A fifth of a step of 2,432 batch tokens. COUNTED on 897 later questions of eight tuning loads: a
/// quarter have at most so many, with 2.5 % of the unread text. By a model of this order, held
/// against two played loads, no limit from 0 to 8,192 changes words a second by 1 %; at 512 the
/// fewest short questions wait over 3 s; 2,048 gives a first word 9 to 21 % sooner for a token up
/// to 8 % slower.
const SMALL: UnreadTokens = UnreadTokens(512);
const MANY: usize = 7;
const SHORT: UnreadTokens = UnreadTokens(8_192);

/// So many tokens before them make a step's prompt tokens take twice as long: from the start of a
/// long prompt to 38,000 to 110,000 tokens on, in the recorded loads of 3 to 24 users, the line of
/// steps of 2,048 rows comes to twice its beginning (some 590 ms) at 204,000 to 252,000 tokens, and
/// that of steps of 1,024 rows (322 ms) at 191,000 to 199,000.
const DOUBLES_AT: u32 = 210_000;

impl Default for GemmaText {
    fn default() -> Self {
        GemmaText {
            times: by_times(DOUBLES_AT),
        }
    }
}

impl SchedulingPolicy for GemmaText {
    fn describe(&self) -> Vec<String> {
        vec![
            format!("however few prompts wait to be read: one with at most {} new tokens gets a request slot and is read first", SMALL.0),
            format!("while more than {MANY} prompts wait to be read: the first that has at most {} new tokens is read first", SHORT.0),
            "a prompt that needs no more than an equal share of a step goes in whole before longer ones that came sooner".into(),
            "the size of a step with prompt tokens goes by the times of this server's steps".into(),
        ]
    }
    fn reorders(&self, now: &Moment) -> bool {
        now.waiting_prompts > 1
    }
    fn order(&self, now: &Moment, waiting: &mut [WaitingPrompt]) {
        let long = if now.waiting_prompts > MANY {
            SHORT
        } else {
            UnreadTokens(u32::MAX)
        };
        by_class_then_arrival(
            waiting,
            |p| self.goes_before_all(p, now),
            |p| u32::from(p.unread_tokens > SMALL) + u32::from(p.unread_tokens > long),
        );
    }
    /// While few wait nobody passes one that lacks pages: a small one stands before it already.
    fn may_be_passed(&self, prompt: &WaitingPrompt, now: &Moment) -> bool {
        now.waiting_prompts > MANY && !self.goes_before_all(prompt, now)
    }
    fn goes_before_all(&self, prompt: &WaitingPrompt, _: &Moment) -> bool {
        waited_long(prompt, GUARD)
    }
    fn deal(&mut self, step: &NextStep<'_>, dealt: &mut Vec<u32>) -> Option<u32> {
        let how = Dealing {
            short_pass: true,
            ..step.dealing
        };
        self.times
            .share(step.requests, step.request, (step.plans, how), dealt)
    }
    fn observe_step_time(&mut self, plan: &PlanLimits, us: u64, before: u32) {
        self.times.observe_step_time(plan, us, before);
    }
}

/// By arrival, and the size of a step by the times as [`GemmaText`]. Never timed with pictures but
/// for `BESIDE_ANSWERS` and `IMAGES_TOGETHER`.
pub struct GemmaPictures {
    times: ByTimes,
}

/// The most tokens of a step with a prompt while requests are decoding. Without it a prompt's step
/// has up to 2,048 and takes some 0.6 s, and all decoding requests wait for it. Measured on 28
/// December 2026 with 1,024 beside none, on one machine in two rounds: the longest pause inside an
/// answer fell from 0.56 to 0.69 s to 0.30 to 0.40 at 3, 8, 12, 24 and 32 chats and with users at
/// their own times, and tokens a second stood at 1.001 to 1.011 of those without it in the mean.
const BESIDE_ANSWERS: u32 = 1_024;

/// Once five requests wait for image encoding, three images are encoded in a row and their prompts
/// go in by one step, until none of those who waited then is left. Seven requests at one moment
/// beside 24 decoding ones had a step each, and the last one waited for all of them.
///
/// WHY THREE: an image takes 41.5 ms in the encoder. A request by itself takes 153 ms with its step
/// of 320 rows, two take 152 each with one of 704, three 144 each with one of 1,024, which they
/// fill. A fourth does not fit beside decoding requests. WHY FIVE: those in front wait for two
/// images more, so it must not begin where few wait. From four to seven a replay of six loads is
/// level; from two the first token at 24 users with one image a request comes 2.5 % later, from
/// three the longest wait at 32 chats grows, and from eight a burst of seven no longer begins it.
///
/// MEASURED on MI210s, 29 December 2026: the longest wait for a first token at 32 users with one
/// image a request 1,296 ms for 1,353 of the same server without it, two starts, 1,262 for 1,444
/// with an earlier version of the server, four starts; tokens a second 0.997 to 1.005 at 24 and 32
/// users; the longest pause inside an answer there 445 ms for 382. With an eighth request at the
/// same moment, as in 5 of 26 starts, it is 1,363 ms, and 1,229 to 1,267 with seven.
const IMAGES_TOGETHER: InputsTogether = InputsTogether {
    waiting: 5,
    in_a_row: 3,
};

impl Default for GemmaPictures {
    fn default() -> Self {
        GemmaPictures {
            times: by_times(DOUBLES_AT),
        }
    }
}

impl SchedulingPolicy for GemmaPictures {
    fn describe(&self) -> Vec<String> {
        vec![
            format!("prompts are read in the order of arrival; a step with prompt tokens while requests are decoding has at most {BESIDE_ANSWERS} tokens"),
            format!("once {} requests are waiting for image encoding, up to {} images are encoded in a row and one step reads them, until none of those is left", IMAGES_TOGETHER.waiting, IMAGES_TOGETHER.in_a_row),
            "the size of a step with prompt tokens goes by the times of this server's steps".into(),
        ]
    }
    fn most_beside_answers(&self, _: usize) -> Option<u32> {
        Some(BESIDE_ANSWERS)
    }
    fn inputs_together(&self) -> Option<InputsTogether> {
        Some(IMAGES_TOGETHER)
    }
    fn deal(&mut self, step: &NextStep<'_>, dealt: &mut Vec<u32>) -> Option<u32> {
        self.times.share(
            step.requests,
            step.request,
            (step.plans, step.dealing),
            dealt,
        )
    }
    fn observe_step_time(&mut self, plan: &PlanLimits, us: u64, before: u32) {
        self.times.observe_step_time(plan, us, before);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_server_startup::policy::ArrivalOrder;
    use std::time::Duration;

    fn waits(number: u64, unread_tokens: u32, secs: u64) -> WaitingPrompt {
        WaitingPrompt {
            unread_tokens: UnreadTokens(unread_tokens),
            cached_tokens: coral_server_startup::policy::CachedTokens(0),
            waited: Duration::from_secs(secs),
            resumes_answer: false,
            had_slot: false,
            begun: false,
            arrival: ArrivalOrder(number),
        }
    }

    fn at(waiting_prompts: usize) -> Moment {
        Moment {
            waiting_prompts,
            ..Moment::default()
        }
    }

    /// The smallest go first by arrival however few wait, and all others by arrival until more than
    /// `MANY` do; who has waited long goes before them. Nobody passes one that lacks pages before
    /// so many wait.
    #[test]
    fn the_smallest_go_first_however_few_wait() {
        let policy = GemmaText::default();
        let order = |wait| {
            let mut line: Vec<_> = [90_000, SMALL.0 + 1, SMALL.0, SHORT.0 + 1, 7]
                .iter()
                .zip(1..)
                .map(|(n, i)| waits(i, *n, 0))
                .collect();
            line.push(waits(6, 80_000, 300));
            assert!(policy.reorders(&at(wait)));
            policy.order(&at(wait), &mut line);
            line.iter().map(|p| p.arrival.0).collect::<Vec<_>>()
        };
        assert_eq!(
            (order(MANY), order(MANY + 1)),
            (vec![6, 3, 5, 1, 2, 4], vec![6, 3, 5, 2, 1, 4])
        );
        let passed = |wait, secs| policy.may_be_passed(&waits(1, 90_000, secs), &at(wait));
        assert_eq!(
            [passed(MANY, 0), passed(MANY + 1, 0), passed(MANY + 1, 300)],
            [false, true, false]
        );
    }
}
