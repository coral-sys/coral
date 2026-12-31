//! **How long each batch takes**, by a clock that must never go backwards. The times are reported
//! with the counts, choose the size of a batch with prompt tokens where the target asks for that,
//! and decide whose turn it is, reading or answers ([`coral_server_scheduling_policy::Moment`]).
use super::BatchScheduler;
use crate::BatchExecutor;
use coral_server_scheduling_policy::active_requests::ByTimes;
use coral_runtime_requests::PlanLimits;
use std::time::Duration;

/// When a batch was submitted, and in whose turn.
#[derive(Clone, Copy)]
pub(crate) struct Went {
    pub(super) at: Duration,
    is_answers_turn: bool,
}

impl Went {
    /// How many of its `prompt` tokens count as reading: none in the answers' turn, where they ride
    /// along.
    pub(super) fn read(self, prompt: u64) -> u64 {
        if self.is_answers_turn {
            0
        } else {
            prompt
        }
    }
}

/// The times of a server's batches.
pub(super) struct BatchTimes {
    clock: Box<dyn Fn() -> Duration + Send>,
    /// When the last batch was over. The next one began then, if it had been submitted by then.
    back: Duration,
    /// The times by step class of the plans that take prompts. Batches with prompt tokens may be
    /// cut by them; otherwise they are only reported.
    pub(super) by: ByTimes,
    /// How long the last finished batch with prompt tokens took, and the last one of answers
    /// alone.
    pub(super) read: Duration,
    /// The prompt tokens of the first of the two.
    pub(super) read_tokens: u64,
    pub(super) answer: Duration,
    /// How long the batches of answers alone took together since the last one with prompt tokens.
    /// One in flight counts as long as the last one took, since the next batch may be picked
    /// before it is over.
    pub(super) answers: Duration,
    /// The batch that was picked last goes in the answers' turn. Its time is theirs, also if prompt
    /// tokens ride along.
    pub(super) is_answers_turn: bool,
}

impl BatchTimes {
    /// Notes that the batch that was picked last is submitted, and returns when and in whose turn.
    /// `reads`: it has prompt tokens.
    pub(super) fn goes(&mut self, reads: bool) -> Went {
        self.answers = if reads && !self.is_answers_turn {
            Duration::ZERO
        } else {
            self.answers + self.answer
        };
        Went {
            at: (self.clock)(),
            is_answers_turn: self.is_answers_turn,
        }
    }

    /// Notes that the oldest batch is over, which was submitted at `at`. Returns how long it took.
    pub(super) fn completed(&mut self, at: Duration) -> Duration {
        let now = (self.clock)();
        let took = now.saturating_sub(at.max(self.back));
        self.back = now;
        took
    }

    /// Notes that the oldest batch is over, and that it was not one of tokens.
    pub(super) fn completed_untimed(&mut self) {
        self.back = (self.clock)();
    }

    /// Notes that a batch of `plan` took `took`. `prompt`: how many prompt tokens it read, 0 for
    /// one of the answers' turn ([`Went::read`]); `before`: how many tokens stood before one of
    /// them, on average.
    pub(super) fn took(&mut self, plan: &PlanLimits, took: Duration, (prompt, before): (u64, u32)) {
        self.by.observe_step_time(
            plan,
            u64::try_from(took.as_micros()).unwrap_or(u64::MAX),
            before,
        );
        if prompt > 0 {
            (self.read, self.read_tokens) = (took, prompt);
        } else {
            self.answers = (self.answers + took).saturating_sub(self.answer);
            self.answer = took;
        }
    }
}

impl<S: BatchExecutor> BatchScheduler<S> {
    /// Times each batch by `clock`, which must never go backwards, and reports the times with the
    /// counts. The policy is told of each
    /// ([`coral_server_scheduling_policy::SchedulingPolicy::observe_step_time`]).
    pub fn timing(mut self, clock: impl Fn() -> Duration + Send + 'static) -> Self {
        self.batch_times = Some(BatchTimes {
            clock: Box::new(clock),
            back: Duration::ZERO,
            by: ByTimes::new(None),
            read: Duration::ZERO,
            read_tokens: 0,
            answer: Duration::ZERO,
            answers: Duration::ZERO,
            is_answers_turn: false,
        });
        self
    }
}
