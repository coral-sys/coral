//! **What Qwen3.6 on FP8 weights with draft tokens decides of each step on an H100.**
use coral_server_startup::policy::{
    as_long_as_reading, fewest_unread_first, waited_long, Moment, SchedulingPolicy, WaitingPrompt,
};
use std::time::Duration;

/// While more than [`MANY`] prompts wait the one with the fewest unread tokens is read first, else
/// each by arrival, and nobody gets a request slot before one that has waited for [`LONG`]. With a
/// slot such a one takes the free pages for its next piece before those behind it, though they are
/// too few; until then it is passed by those that need fewer. Answers get as much time as reading,
/// for its steps with prompts are long.
///
/// MEASURED on one H100 with recorded sessions, over vLLM 0.34.0, four starts, where the limit held
/// with 8 or more waiting alone, at 1, 3, 8, 12, 24 and 32 users: a whole answer 1.11, 0.96, 1.02,
/// 1.02, 0.95 and 0.97 times as fast, a token 0.98, 0.95, 1.24, 0.91, 0.96 and 0.94, and the
/// longest wait for a first token 1.02, 1.08, 1.01, 1.11, 1.05 and 1.06 times as long. With 8,192
/// unread tokens for a border at any number waiting, and such steps from four requests on, a whole
/// answer was 1.04, 1.00 and 1.07 at 3, 8 and 12 users and a token 0.86, 0.88 and 0.90.
///
/// Both numbers were TUNED on the recorded text of 28 December 2026, among some fifteen forms. On
/// fresh recorded loads, by a replay through the scheduler: without [`MANY`] the longest wait over
/// that by arrival is 1.40 and 1.25 at 8 and 12 users for 1.03 and 1.06; 20 to 26 s in place of 30
/// change no number by more than 2.5 %, and 40 s make it 1.14 at 24 users for 1.07 (RECKONED).
///
/// **Short prompts ride along in the steps of answers alone**: with at most [`FEW_WAIT`] prompts
/// that wait and [`FEW_WRITE`] answers, those of which at most [`RIDE`] tokens are left to read,
/// together as many. While somebody has waited for [`LONG`] nobody does. So a short question behind
/// long texts gets its first token some full steps sooner, and the answers' turn ends when it would
/// have ended. Each who writes pays for a ride with a longer step, so it is for few of them. The
/// three numbers were TUNED by replays of recorded loads through the scheduler (RECKONED). What is
/// MEASURED above is without it. With it, and never apart from a drafter that only keeps keys and
/// values behind long steps, MEASURED in four starts on one H100 over two saved starts of vLLM: a
/// whole answer 1.07 times as fast at 8 users, at least 1.01; at 12 users 1.14, but the longest
/// wait for a first token 1.07 times as long and a token 0.92 times as fast.
pub struct Fp8DraftsPolicy;

const MANY: usize = 7;

const RIDE: u32 = 2_048;
const FEW_WAIT: usize = 5;
const FEW_WRITE: usize = 6;

/// With 45 s the longest wait at 24 users was 1.21 times vLLM's (MEASURED, one start).
const LONG: Duration = Duration::from_secs(30);

impl SchedulingPolicy for Fp8DraftsPolicy {
    fn describe(&self) -> Vec<String> {
        vec![
            format!("while more than {MANY} prompts wait to be read: the one with the fewest new tokens is read first, and nobody gets a request slot before one that has waited for {} s", LONG.as_secs()),
            "behind a step with prompt tokens: steps of answers alone for as long as it took, while no more prompts wait than answers are being written".into(),
            format!("in those steps, while at most {FEW_WAIT} prompts wait and {FEW_WRITE} answers are being written: prompts of which at most {RIDE} tokens are left to read ride along, together as many, and none while somebody has waited for {} s", LONG.as_secs()),
        ]
    }
    fn reorders(&self, now: &Moment) -> bool {
        now.waiting_prompts > MANY
    }
    fn order(&self, now: &Moment, waiting: &mut [WaitingPrompt]) {
        fewest_unread_first(waiting, |p| self.goes_before_all(p, now));
    }
    fn goes_before_all(&self, prompt: &WaitingPrompt, _: &Moment) -> bool {
        waited_long(prompt, LONG)
    }
    fn answers_alone(&self, now: &Moment) -> bool {
        as_long_as_reading(now)
    }
    fn rides_along(&self, now: &Moment) -> u32 {
        let few = now.waiting_prompts <= FEW_WAIT && now.writing <= FEW_WRITE;
        if few && now.longest_wait < LONG {
            RIDE
        } else {
            0
        }
    }
}
