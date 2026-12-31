//! **The line for a request slot, as it holds for every target.** A request waits in this line and
//! nowhere else. While it is short the target's own policy says who goes first
//! ([`SchedulingPolicy::slot_order`]). While **more prompts wait than there are request slots**
//! ([`is_long`]) more is asked than the server can do, and then one rule holds for all targets: a
//! conversation whose text is still in the cache goes before one that has to be read whole. With
//! any other order the texts of those who wait leave the cache meanwhile, each is read whole again,
//! and the server falls to a part of its own speed.
//!
//! So one with little in the cache may be passed, and not for ever: **nobody is passed by a request
//! that came more than [`GUARD`] after it.** Where the next slot would go to such a one, whoever
//! would be passed is told at once that the server is busy ([`is_passed_too_long`]). The clock
//! alone refuses nobody: of many that come together, or that go by arrival, all are answered in
//! turn, however long that takes. Whoever had a slot and was preempted goes before all and is never
//! told so.
use crate::policy::{most_cached_first, Moment, SchedulingPolicy, WaitingPrompt, GUARD};

/// Whether more prompts wait than the server has request slots.
pub fn is_long(now: &Moment) -> bool {
    now.request_slots > 0 && now.waiting_prompts > now.request_slots
}

/// Whether the line stands in another order than that of arrival.
pub fn reorders(policy: &dyn SchedulingPolicy, now: &Moment) -> bool {
    is_long(now) || policy.reorders(now)
}

/// Puts those who wait for a request slot in the order in which they get one.
pub fn order(policy: &dyn SchedulingPolicy, now: &Moment, waiting: &mut [WaitingPrompt]) {
    if is_long(now) {
        most_cached_first(waiting, |p| p.had_slot);
    } else {
        policy.slot_order(now, waiting);
    }
}

/// Whether nobody gets a request slot before `prompt`, whatever it waits for.
pub fn goes_before_all(
    policy: &dyn SchedulingPolicy,
    prompt: &WaitingPrompt,
    now: &Moment,
) -> bool {
    if is_long(now) {
        prompt.had_slot
    } else {
        policy.goes_before_all(prompt, now)
    }
}

/// Whether others may get a request slot before `prompt`, which stands before them and lacks pages.
pub fn may_be_passed(policy: &dyn SchedulingPolicy, prompt: &WaitingPrompt, now: &Moment) -> bool {
    if is_long(now) {
        !prompt.had_slot
    } else {
        policy.may_be_passed(prompt, now)
    }
}

/// Whether `prompt`, which waits for a request slot, is refused as `next` gets one: that one came
/// more than [`GUARD`] after it.
pub fn is_passed_too_long(prompt: &WaitingPrompt, next: &WaitingPrompt) -> bool {
    !prompt.had_slot && prompt.waited > next.waited.saturating_add(GUARD)
}

/// These rules in words, for the start of the server.
pub fn describe() -> String {
    format!(
        "while more prompts wait than there are request slots: the one with the most of its prompt in the cache or the host's memory gets the next slot, equals by arrival; whoever would be passed by one that came more than {} s later is told that the server is busy",
        GUARD.as_secs()
    )
}

#[cfg(test)]
#[path = "slot_line_tests.rs"]
mod tests;
