//! **What a target decides of each step** ([`SchedulingPolicy`]).
//!
//! A model on a card has a policy of its own: a type in the target's crate, which puts together the
//! pieces of this crate or writes its own. The scheduler asks it and applies the answer. It knows
//! no target, and no policy is told which one asks. What a method says without a target's word is
//! the plainest that serves everybody: by arrival, and as much as fits.
//!
//! **A policy decides from sizes, counts and times that it is told.** It has no clock and no
//! device, so the same questions have the same answers. A wrong one costs speed and never a token:
//! the engine checks every step that is made from it.
//!
//! What each policy owes, and a test of each target asks: nobody waits for ever, no step holds more
//! than its plan, and all decoding requests go on.
use crate::active_requests::{pack_batch, Dealing, LongPrompts, RequestAsk};
use crate::ids::{ArrivalOrder, CachedTokens, UnreadTokens};
use coral_runtime_requests::PlanLimits;
use std::cmp::Reverse;
use std::num::NonZeroU32;
use std::time::Duration;

/// A request whose prompt waits to be read, with a request slot or without.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaitingPrompt {
    /// What of its prompt is still to be read.
    pub unread_tokens: UnreadTokens,
    /// What of its prompt the cache or the host's memory holds, by the last look. With a request
    /// slot: what of it was read.
    pub cached_tokens: CachedTokens,
    /// How long ago it arrived.
    pub waited: Duration,
    /// It was preempted in the middle of its answer.
    pub resumes_answer: bool,
    /// It had a request slot before and gave it up, since room was short.
    pub had_slot: bool,
    /// Some of its prompt was read since it got its request slot. Without a slot: no.
    pub begun: bool,
    /// Its place in the order of arrival.
    pub arrival: ArrivalOrder,
}

/// What the scheduler knows before it makes the next step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Moment {
    /// The prompts that wait to be read, with a request slot or without.
    pub waiting_prompts: usize,
    /// All their tokens that are still to be read.
    pub unread_tokens: u64,
    /// How long the one of them has waited who came first.
    pub longest_wait: Duration,
    /// The answers that are being written.
    pub writing: usize,
    /// How long the last step with prompt tokens took. Without a clock it is 0.
    pub read: Duration,
    /// How many prompt tokens it had.
    pub read_tokens: u64,
    /// How long all steps of answers alone behind it took, those with prompt tokens that rode along
    /// among them ([`SchedulingPolicy::rides_along`]).
    pub answers: Duration,
    /// How long the last step of answers alone took. 0: none was timed.
    pub answers_step: Duration,
    /// So many requests can have a request slot. 0: whoever asks does not say.
    pub request_slots: usize,
}

/// The requests of the next step and the plans that can carry it.
#[derive(Clone, Copy)]
pub struct NextStep<'a> {
    /// So many requests have a request slot, in the order in which they go.
    pub requests: usize,
    /// What each of them asks for.
    pub request: &'a dyn Fn(usize) -> RequestAsk<'a>,
    /// The limits of each plan. `None`: one that takes no request.
    pub plans: &'a [Option<PlanLimits>],
    /// With the policy's own [`SchedulingPolicy::most_beside_answers`] in it.
    pub dealing: Dealing,
}

/// Once so many requests wait for a step that reads their auxiliary inputs, such as pictures, those
/// of several are computed in a row and one step reads them all, until no input of those who waited
/// then is left to be computed. Who comes later is none of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputsTogether {
    /// So many waiting requests begin it.
    pub waiting: usize,
    /// At most so many inputs are computed in a row while requests are decoding. A step for that
    /// many has to fit into [`SchedulingPolicy::most_beside_answers`], or its later prompts wait
    /// for the next one.
    pub in_a_row: u32,
}

/// The decisions that are a target's own.
pub trait SchedulingPolicy: Send {
    /// Its rules in plain words, a line each, for the start of the server.
    fn describe(&self) -> Vec<String>;

    /// Whether [`Self::slot_order`] and [`Self::order`] are asked who goes first now. If not, all
    /// go by arrival. It is asked before each step, and the line is put together only for a yes.
    fn reorders(&self, now: &Moment) -> bool {
        let _ = now;
        false
    }

    /// Puts those who have a request slot and wait to be read in the order in which they are read.
    fn order(&self, now: &Moment, waiting: &mut [WaitingPrompt]) {
        let _ = (now, waiting);
    }

    /// Puts those who wait for a request slot in the order in which they get one. Without a
    /// target's word: as [`Self::order`] reads them.
    fn slot_order(&self, now: &Moment, waiting: &mut [WaitingPrompt]) {
        self.order(now, waiting);
    }

    /// Whether others may get a request slot before `prompt`, which stands before them and lacks
    /// pages.
    fn may_be_passed(&self, prompt: &WaitingPrompt, now: &Moment) -> bool {
        self.reorders(now) && !self.goes_before_all(prompt, now)
    }

    /// Whether `prompt` goes before all others, whatever [`Self::slot_order`] says: nobody gets a
    /// request slot before it, whatever it waits for. A policy that lets others pass has to name
    /// when that ends, or somebody waits for ever.
    fn goes_before_all(&self, prompt: &WaitingPrompt, now: &Moment) -> bool {
        let _ = now;
        waited_long(prompt, GUARD)
    }

    /// Whether the next step is for answers alone, though prompts wait.
    fn answers_alone(&self, now: &Moment) -> bool {
        let _ = now;
        false
    }

    /// The next step is for answers alone ([`Self::answers_alone`]): so many prompt tokens may ride
    /// along in it, all together, and only of prompts that have no more than so many left. It
    /// counts as a step of answers all the same, so the answers' turn gets no longer by it, and
    /// those with more to read wait no longer than without. 0: none.
    fn rides_along(&self, now: &Moment) -> u32 {
        let _ = now;
        0
    }

    /// The most tokens of a step with prompt tokens while `writing` requests are decoding, their
    /// draft tokens among them. `None`: as many as a plan holds. While nobody is decoding there is
    /// no such limit, whatever it says.
    fn most_beside_answers(&self, writing: usize) -> Option<u32> {
        let _ = writing;
        None
    }

    /// How many pages a running request takes at once when it needs one, if its answer may get that
    /// long. With many the block table changes less often. With few no request holds pages that its
    /// answer may never fill, so more requests fit into the pool: nobody knows how long an answer
    /// gets. 0 counts as 1.
    fn pages_at_once(&self) -> u32 {
        PAGES_AT_ONCE
    }

    /// **Where a prompt that does not fit into a step may be cut**: behind a multiple of so many of
    /// its tokens. A smaller number leaves fewer rows of a step empty. `None`: where a page ends. A
    /// page is shared by the step that fills it, wherever the piece of that step began, so any
    /// number is right for a model that keeps all it needs in pages. For one with recurrent states,
    /// which are kept where a page ends, it is not asked.
    fn cuts_prompts_at(&self) -> Option<NonZeroU32> {
        None
    }

    /// **Whether the target has two plans for each size of a step**: one that takes any batch, and
    /// behind it its greedy twin, which takes the likeliest token of each request and refuses who
    /// draws. A step goes by the second if every request that it gives a token to is greedy.
    fn has_greedy_twins(&self) -> bool {
        false
    }

    /// How much of long prompts the target's attention holds in its quick form in one step
    /// ([`Dealing::long_prompts`]). `None`: its plans have no such room.
    fn long_prompts(&self) -> Option<LongPrompts> {
        None
    }

    /// **From how long a match on an answer takes its draft tokens from its own text and not from
    /// the target's drafter**: so many tokens before them have to stand at an earlier place of the
    /// text too, at least one. `None`: beside a drafter no text is searched. A target without a
    /// drafter is not asked.
    fn text_before_drafter(&self) -> Option<u32> {
        None
    }

    /// Whether the answers of all requests are searched for draft tokens too, not each request's
    /// own text alone, where the start does not say `--draft-tokens-from own`. What an answer says
    /// stays the model's own, but its time may tell what another request was told.
    fn searches_all_answers(&self) -> bool {
        false
    }

    /// When the auxiliary inputs of several requests are computed before one step for all of them.
    /// `None`: each request's step goes as soon as its own are ready.
    fn inputs_together(&self) -> Option<InputsTogether> {
        None
    }

    /// Deals the tokens of the next step out: how many each request runs, into `dealt`, and the
    /// plan that carries them.
    fn deal(&mut self, step: &NextStep<'_>, dealt: &mut Vec<u32>) -> Option<u32> {
        pack_batch(
            step.requests,
            step.request,
            step.plans,
            step.dealing,
            u32::MAX,
            dealt,
        )
    }

    /// A step of `plan` took so many microseconds, and its prompt tokens had `before` tokens in
    /// front of them in the mean.
    fn observe_step_time(&mut self, plan: &PlanLimits, us: u64, before: u32) {
        let _ = (plan, us, before);
    }
}

/// The pages that a request takes at once where the policy names no number
/// ([`SchedulingPolicy::pages_at_once`]).
pub const PAGES_AT_ONCE: u32 = 8;

/// The limit of a policy that names none: in no recorded load of a target that reads by arrival has
/// a request waited so long.
pub const GUARD: Duration = Duration::from_secs(300);

/// Who was preempted in the middle of an answer, and who has waited for `limit`.
pub fn waited_long(prompt: &WaitingPrompt, limit: Duration) -> bool {
    prompt.resumes_answer || prompt.waited >= limit
}

/// **Who waits for a request slot: the one with the most of its prompt in the cache first**, and
/// equals by arrival, for a [`SchedulingPolicy::slot_order`]. Those for whom `before_all` holds go
/// before all of them, by arrival.
///
/// So a conversation whose next turn waits gets its slot while its text is still in the cache, and
/// is not read whole again because new ones took the room meanwhile. One with little in the cache
/// may be passed until `before_all` holds for it, at [`GUARD`] where a policy names no limit.
pub fn most_cached_first(
    waiting: &mut [WaitingPrompt],
    before_all: impl Fn(&WaitingPrompt) -> bool,
) {
    by_class_then_arrival(waiting, before_all, |p| Reverse(p.cached_tokens));
}

/// [`most_cached_first`] in words, with the limit `limit` of the policy, for its
/// [`SchedulingPolicy::describe`].
pub fn describe_most_cached_first(limit: Duration) -> String {
    format!(
        "who waits for a request slot: the one with the most of its prompt in the cache or the host's memory gets it first, equals by arrival; one with less may be passed until it has waited {} s or resumes its answer",
        limit.as_secs()
    )
}

/// **The one with the fewest unread tokens first**, and equals by arrival. Those for whom
/// `before_all` holds go before all of them, by arrival.
pub fn fewest_unread_first(
    waiting: &mut [WaitingPrompt],
    before_all: impl Fn(&WaitingPrompt) -> bool,
) {
    by_class_then_arrival(waiting, before_all, |p| p.unread_tokens);
}

/// **Those with at most `most` unread tokens first**, and each of the two kinds by arrival: next to
/// nobody goes before a long one but those that a step or two read. Those for whom `before_all`
/// holds go before all of them, by arrival.
pub fn short_first(
    waiting: &mut [WaitingPrompt],
    most: UnreadTokens,
    before_all: impl Fn(&WaitingPrompt) -> bool,
) {
    by_class_then_arrival(waiting, before_all, |p| p.unread_tokens > most);
}

/// **Those of the smallest `kind` first**, and each kind by arrival. Those for whom `before_all`
/// holds go before all of them, by arrival.
pub fn by_class_then_arrival<K: Ord>(
    waiting: &mut [WaitingPrompt],
    before_all: impl Fn(&WaitingPrompt) -> bool,
    kind: impl Fn(&WaitingPrompt) -> K,
) {
    waiting.sort_by_cached_key(|p| {
        let first = before_all(p);
        (!first, (!first).then(|| kind(p)), p.arrival)
    });
}

/// **Answers get as much time as reading**: steps of answers alone go behind one that read until
/// they took as long as it, while no more prompts wait than answers are written. Before the first
/// step that read has been timed there is none.
pub fn as_long_as_reading(now: &Moment) -> bool {
    now.answers < now.read && now.waiting_prompts <= now.writing
}

/// By arrival, each step as full as it goes, and nothing for answers alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ByArrival;

impl SchedulingPolicy for ByArrival {
    fn describe(&self) -> Vec<String> {
        vec!["prompts are read in the order of arrival".into()]
    }
}

#[cfg(test)]
#[path = "policy_tests.rs"]
mod tests;
