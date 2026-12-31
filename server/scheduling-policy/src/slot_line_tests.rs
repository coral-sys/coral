use super::*;
use crate::ids::{ArrivalOrder, CachedTokens, UnreadTokens};
use crate::policy::ByArrival;
use std::time::Duration;

fn prompt(number: u64, cached: u32, waited: u64, had_slot: bool) -> WaitingPrompt {
    WaitingPrompt {
        unread_tokens: UnreadTokens(1_000),
        cached_tokens: CachedTokens(cached),
        waited: Duration::from_secs(waited),
        resumes_answer: false,
        had_slot,
        begun: false,
        arrival: ArrivalOrder(number),
    }
}

fn wait(waiting_prompts: usize) -> Moment {
    Moment {
        waiting_prompts,
        request_slots: 4,
        ..Moment::default()
    }
}

fn numbers(now: &Moment) -> Vec<u64> {
    let mut line = [
        prompt(1, 0, 299, false),
        prompt(2, 50, 0, false),
        prompt(3, 900, 0, false),
        prompt(4, 0, 0, true),
        prompt(5, 900, 0, false),
    ];
    order(&ByArrival, now, &mut line);
    line.map(|p| p.arrival.0).to_vec()
}

/// **With one more than there are slots the most cached goes first, for a target that reads by
/// arrival too**; with as many as slots its own order stands. One that had a slot goes
/// before all, and one that has waited long does not.
#[test]
fn a_long_line_goes_by_the_cache_whatever_the_target_says() {
    assert_eq!(numbers(&wait(5)), [4, 3, 5, 2, 1]);
    assert_eq!(numbers(&wait(4)), [1, 2, 3, 4, 5]);
    assert!(reorders(&ByArrival, &wait(5)) && !reorders(&ByArrival, &wait(4)));
    let unsaid = Moment {
        request_slots: 0,
        ..wait(5)
    };
    assert!(!is_long(&unsaid));
}

/// In a long line only one that had a slot holds the others up; in a short one the
/// target's own bound does.
#[test]
fn who_waited_long_holds_a_short_line_up_and_no_long_one() {
    let (late, cut) = (prompt(1, 0, 300, false), prompt(2, 0, 0, true));
    let before = |p, n| goes_before_all(&ByArrival, p, &wait(n));
    assert_eq!([before(&late, 4), before(&late, 5)], [true, false]);
    assert_eq!([before(&cut, 4), before(&cut, 5)], [false, true]);
    let passed = |p, n| may_be_passed(&ByArrival, p, &wait(n));
    assert_eq!([passed(&late, 5), passed(&cut, 5)], [true, false]);
}

/// **Nobody is passed by one that came more than 300 s later**, and time alone refuses nobody: one
/// that waited for an hour is not refused for one that came 300 s after it, nor one whose answer
/// has begun for anybody.
#[test]
fn who_would_be_passed_by_one_much_younger_is_refused() {
    let refused = |(waited, cut): (u64, bool), next: u64| {
        is_passed_too_long(&prompt(1, 0, waited, cut), &prompt(2, 9_000, next, false))
    };
    assert_eq!(
        [
            refused((301, false), 0),
            refused((300, false), 0),
            refused((3_600, false), 3_300),
            refused((3_600, false), 3_299),
            refused((3_600, true), 0),
        ],
        [true, false, false, true, false]
    );
    assert!(describe().contains("300 s"));
}
