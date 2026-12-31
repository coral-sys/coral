//! **What DeepSeek-V2-Lite decides of each step on an H100.**
use coral_server_startup::policy::{
    fewest_unread_first, waited_long, LongPrompts, Moment, SchedulingPolicy, WaitingPrompt,
};
use crate::deepseek::SIZES;
use std::time::Duration;

/// The one with the fewest unread tokens is read first, whatever number waits. Measured on one H100
/// with recorded sessions and draft tokens, two starts each way. The mean first token came after
/// 146 and 145 ms for 211 and 176 with 12 users, 237 and 198 for 280 and 280 with 24, 321 and 401
/// for 418 and 530 with 32; whole answers took as long. The longest prompts pay for it: the last
/// first token of 32 users came after 7.9 and 8.9 s for 5.6 and 6.3. (With 12 s in the place of
/// [`LONG`].)
#[derive(Default)]
pub struct DeepSeek2Policy {
    text_before_drafter: Option<u32>,
}

impl DeepSeek2Policy {
    /// The same for a target with a drafter: behind a match of `least` tokens an answer takes the
    /// draft tokens of its own text.
    pub(crate) const fn beside_drafter(least: u32) -> DeepSeek2Policy {
        DeepSeek2Policy {
            text_before_drafter: Some(least),
        }
    }
}

/// Who has waited so long goes first, by arrival. The fewest-unread-first order leaves the longest
/// prompts for last, and this bounds how long.
///
/// A tuned number. MEASURED on one H100, one start each, 29 December 2026, unverified trials. 32
/// users who never pause, 513 questions, 2.5 s beside 12 s: the longest wait for a first token 3.9
/// s for 6.6 (vLLM's 2.9), whole answers and the time a token level, first tokens in the mean 0.264
/// s for 0.252. Where users pause, 24 and 32 users, the server with 2.5 s, [`QUICK`] and faster
/// kernels beside one without the three: a first token 1.04 and 1.02 times as fast, the longest
/// wait 3.3 s for 3.4 and 4.1 for 4.5; two equal starts differ by as much, and what 2.5 s alone
/// does there was not asked. Nor were 24 users who never pause. On other recorded sessions an
/// earlier replay had 5 s give back 40 % of the first token's gain at 32 users; not asked on a
/// card.
const LONG: Duration = Duration::from_millis(2_500);

/// **What the attention of its prompt steps holds in the quick form**: `ROOM`, `OVER` and `TILE` of
/// `latent_rows_long`. Two texts of 20,000 tokens fill it. A third one's piece is read by the other
/// form, which takes many times as long: a step of 16,384 tokens beside 25 answers took 255 ms
/// for 228. Such a prompt waits here, until it fits or stands first; one that has waited for
/// [`LONG`] stands first, so behind that it waits only for older ones. A step goes less full by it:
/// 14,025 prompt tokens in the mean for 14,150.
///
/// Measured on one H100, 32 and 24 users who never pause between two questions, 513 questions, one
/// start each, 29 December 2026, an unverified trial with the same rule over the same server
/// without it: a whole answer 1.07 and 1.05 times as fast, a first token 1.09 and 1.11, a token
/// 1.06 and 1.04. Where users pause it was played only together with [`LONG`] and faster kernels: a
/// whole answer 1.03 times as fast, which is inside what two equal starts differ by.
pub(crate) const QUICK: LongPrompts = LongPrompts {
    room: 40_960,
    over: 512,
    tile: 128,
};

/// **A small line of prompts waits for company.** A step with prompt tokens pays some 37 to 48 ms
/// whatever it reads (recorded, 29 December 2026), so many small ones cost the answers beside them
/// much. While many write and little is unread, answers go alone for some steps, and the next step
/// with prompt tokens reads more. It never waits long: not once somebody has waited for `end`, and
/// not for more than some steps of answers.
#[derive(Clone, Copy, Debug)]
struct Company {
    /// From so many writers on. With fewer a first token would come later for nothing.
    from: usize,
    /// While at most so many tokens are unread, all prompts together: above half of the largest
    /// step the next one is full enough alone.
    unread: u64,
    /// For as long as so many steps of answers take, by the last one's time, behind the last step
    /// with prompt tokens, or behind the first prompt's coming if that was later: a second prompt
    /// has to have time to come. With 24 writers one took 16 to 18 ms.
    steps: u32,
    /// Not once somebody has waited so long.
    end: Duration,
}

const COMPANY: Company = Company {
    // A choice of whom to serve first and no number of the card: by a whole answer alone 4 were
    // enough. From here on the first token was ahead of vLLM's by enough to pay for it.
    from: 12,
    unread: {
        let [.., largest] = SIZES;
        largest.tokens / 2
    },
    steps: 3,
    end: Duration::from_millis(250),
};

impl Company {
    /// Whether the next step is the answers' alone.
    fn waits(&self, now: &Moment) -> bool {
        // Without a clock no step has a time, nobody gets older, and the waiting would never end.
        !now.read.is_zero()
            && now.writing >= self.from
            && now.waiting_prompts > 0
            && (1..=self.unread).contains(&now.unread_tokens)
            && now.answers.min(now.longest_wait) < now.answers_step * self.steps
            && now.longest_wait < self.end
    }
}

impl SchedulingPolicy for DeepSeek2Policy {
    fn describe(&self) -> Vec<String> {
        let mut says =
            vec![format!("the prompt with the fewest new tokens is read first, and nobody passes one that has waited for {} ms", LONG.as_millis())];
        says.push(format!(
            "behind the first prompt of a step a longer piece than {} tokens goes in only if the texts of all such prompts have at most {} tokens together",
            QUICK.over, QUICK.room
        ));
        let c = COMPANY;
        says.push(format!(
            "while {} requests or more write, a line of at most {} unread prompt tokens waits for as long as {} steps of answers alone take, and not once somebody has waited for {} ms",
            c.from, c.unread, c.steps, c.end.as_millis()
        ));
        if let Some(least) = self.text_before_drafter {
            says.push(format!(
                "draft tokens: from an answer's own text behind a match of {least} tokens, else from the drafter"
            ));
        }
        says
    }
    fn text_before_drafter(&self) -> Option<u32> {
        self.text_before_drafter
    }
    fn searches_all_answers(&self) -> bool {
        true
    }
    fn reorders(&self, now: &Moment) -> bool {
        now.waiting_prompts > 0
    }
    fn order(&self, now: &Moment, waiting: &mut [WaitingPrompt]) {
        fewest_unread_first(waiting, |p| self.goes_before_all(p, now));
    }
    fn answers_alone(&self, now: &Moment) -> bool {
        COMPANY.waits(now)
    }
    fn goes_before_all(&self, prompt: &WaitingPrompt, _: &Moment) -> bool {
        waited_long(prompt, LONG)
    }
    fn long_prompts(&self) -> Option<LongPrompts> {
        Some(QUICK)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A small line waits three steps of answers for company, and never past its end**: whoever
    /// waits is read at last, for the time goes on by itself.
    #[test]
    fn a_small_line_waits_a_little_and_never_past_its_end() {
        let ms = Duration::from_millis;
        let now = Moment {
            waiting_prompts: 1,
            unread_tokens: 3_000,
            longest_wait: ms(120),
            writing: 24,
            read: ms(220),
            read_tokens: 14_000,
            answers: ms(38),
            answers_step: ms(17),
            request_slots: 32,
        };
        assert!(COMPANY.waits(&now));
        let just_come = Moment {
            answers: ms(900),
            longest_wait: ms(20),
            ..now
        };
        assert!(COMPANY.waits(&just_come));
        for (goes, why) in [
            (
                Moment {
                    answers: ms(57),
                    ..now
                },
                "three steps went",
            ),
            (
                Moment {
                    longest_wait: COMPANY.end,
                    answers: ms(0),
                    ..now
                },
                "it waited long enough",
            ),
            (
                Moment {
                    unread_tokens: COMPANY.unread + 1,
                    ..now
                },
                "the step is full enough",
            ),
            (
                Moment {
                    writing: COMPANY.from - 1,
                    ..now
                },
                "few write",
            ),
            (
                Moment {
                    waiting_prompts: 0,
                    unread_tokens: 0,
                    ..now
                },
                "nobody waits",
            ),
            (
                Moment {
                    read: ms(0),
                    answers: ms(0),
                    longest_wait: ms(0),
                    ..now
                },
                "no clock",
            ),
            (
                Moment {
                    answers_step: ms(0),
                    ..now
                },
                "no step of answers alone was timed",
            ),
        ] {
            assert!(!COMPANY.waits(&goes), "{why}");
        }
    }

    /// The numbers that follow the card come out as those that were played: 8,192 tokens, and 50 ms
    /// with 24 writers.
    #[test]
    fn the_wait_is_the_one_that_was_played() {
        assert_eq!(COMPANY.unread, 8_192);
        let step = Duration::from_micros(16_700);
        let waits = |us: u64| {
            COMPANY.waits(&Moment {
                waiting_prompts: 1,
                unread_tokens: 700,
                longest_wait: Duration::from_millis(200),
                writing: 24,
                read: Duration::from_millis(40),
                read_tokens: 700,
                answers: Duration::from_micros(us),
                answers_step: step,
                request_slots: 32,
            })
        };
        assert!(waits(50_000) && !waits(50_100));
    }
}
