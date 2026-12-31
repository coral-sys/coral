//! The order in which DeepSeek-V4 reads prompts, and which steps its answers sit out.
use crate::{DeepSeek4Policy, LARGEST, LONG_LINE};
use coral_server_startup::policy::{
    ArrivalOrder, CachedTokens, Knobs, Moment, NextStep, PlanLimits, RequestAsk, SchedulingPolicy,
    UnreadTokens, WaitingPrompt,
};
use std::time::Duration;

fn size(steps: u32) -> PlanLimits {
    PlanLimits {
        max_requests: 32,
        max_steps: steps.into(),
        takes_silent_steps: true,
        max_proposed_tokens: 5,
        takes_prompts: true,
        takes_answers: true,
    }
}

/// A policy that has seen a step of the largest size take 150 ms.
fn timed() -> DeepSeek4Policy {
    let mut policy = DeepSeek4Policy::default();
    policy.observe_step_time(&size(LARGEST), 150_000, 0);
    policy
}

/// The order of prompts given as (unread tokens, milliseconds waited, begun), by their places in
/// the list, which is the order of arrival.
fn order_of(policy: &DeepSeek4Policy, prompts: &[(u32, u64, bool)]) -> Vec<u64> {
    let mut line: Vec<WaitingPrompt> = (0..)
        .zip(prompts)
        .map(|(number, &(unread_tokens, waited, begun))| WaitingPrompt {
            unread_tokens: UnreadTokens(unread_tokens),
            cached_tokens: CachedTokens(0),
            waited: Duration::from_millis(waited),
            resumes_answer: false,
            had_slot: false,
            begun,
            arrival: ArrivalOrder(number),
        })
        .collect();
    let unread_tokens = prompts.iter().map(|p| u64::from(p.0)).sum();
    let now = Moment {
        waiting_prompts: prompts.len(),
        unread_tokens,
        ..Moment::default()
    };
    policy.order(&now, &mut line);
    line.iter().map(|p| p.arrival.0).collect()
}

/// The same with nobody begun.
fn order(policy: &DeepSeek4Policy, prompts: &[(u32, u64)]) -> Vec<u64> {
    order_of(
        policy,
        &prompts
            .iter()
            .map(|p| (p.0, p.1, false))
            .collect::<Vec<_>>(),
    )
}

/// 409,600 and 4,096 tokens are 101 steps, 15.15 s.
#[test]
fn a_long_prompt_is_passed_until_it_has_waited_for_half_as_long_again_as_reading_all() {
    assert_eq!(order(&timed(), &[(409_600, 22_724), (4_096, 10)]), [1, 0]);
    assert_eq!(order(&timed(), &[(409_600, 22_725), (4_096, 10)]), [0, 1]);
    // With as much again in the line the same wait is not long.
    assert_eq!(
        order(&timed(), &[(409_600, 22_725), (4_096, 10), (409_600, 5)]),
        [1, 0, 2]
    );
}

/// Those over the limit go by arrival, whatever their lengths. Four steps are 600 ms, the
/// limit 900.
#[test]
fn who_is_over_the_limit_goes_by_arrival() {
    assert_eq!(
        order(&timed(), &[(8_192, 1_000), (4_096, 900), (3_000, 5)]),
        [0, 1, 2]
    );
    assert_eq!(
        order(&timed(), &[(8_192, 890), (4_096, 880), (100, 5)]),
        [2, 1, 0]
    );
}

/// One over the limit goes before one that has begun, too.
#[test]
fn a_begun_prompt_is_read_before_shorter_ones() {
    assert_eq!(
        order_of(
            &timed(),
            &[(400_000, 90, true), (50_000, 5, false), (3_000, 1, false)]
        ),
        [0, 2, 1]
    );
    assert_eq!(
        order_of(&timed(), &[(50_000, 60_000, false), (400_000, 90, true)]),
        [0, 1]
    );
}

/// Together, not each: else a stream of short ones would take whole steps.
#[test]
fn short_ones_go_before_a_begun_one_while_together_they_take_half_a_step() {
    let long = (400_000, 90, true);
    assert_eq!(
        order_of(&timed(), &[long, (1_000, 1, false), (1_048, 1, false)]),
        [1, 2, 0]
    );
    assert_eq!(
        order_of(&timed(), &[long, (1_000, 1, false), (1_049, 1, false)]),
        [1, 0, 2]
    );
    assert_eq!(order_of(&timed(), &[long, (2_049, 1, false)]), [0, 1]);
}

/// They go before a late one too, but not before one that nobody passes any more.
#[test]
fn short_ones_go_before_a_late_one_until_it_has_waited_300_seconds() {
    let line = |waited| [(24_000, waited), (20, 1), (3_000, 1)];
    assert_eq!(order(&timed(), &line(9_000)), [1, 0, 2]);
    assert_eq!(order(&timed(), &line(299_999)), [1, 0, 2]);
    assert_eq!(order(&timed(), &line(300_000)), [0, 1, 2]);
    // One token more than half a step is not short.
    let late = (24_000, 9_000, true);
    assert_eq!(order_of(&timed(), &[late, (2_049, 1, false)]), [0, 1]);
}

/// Its client reads already: short prompts without end would leave the answer standing.
#[test]
fn who_was_preempted_in_the_middle_of_an_answer_goes_before_short_ones() {
    let prompt = |number, tokens, resumes_answer| WaitingPrompt {
        unread_tokens: UnreadTokens(tokens),
        cached_tokens: CachedTokens(0),
        waited: Duration::ZERO,
        resumes_answer,
        had_slot: resumes_answer,
        begun: false,
        arrival: ArrivalOrder(number),
    };
    let mut line = [
        prompt(0, 20, false),
        prompt(1, 1, false),
        prompt(2, 30_000, true),
    ];
    let now = Moment {
        waiting_prompts: 3,
        unread_tokens: 30_021,
        ..Moment::default()
    };
    timed().order(&now, &mut line);
    assert_eq!(line.map(|p| p.arrival.0), [2, 1, 0]);
}

/// Newcomers without end do not keep a long prompt from being read: whatever the line holds, only
/// the short ones of half a step go before it once it has waited for that, and in the end nobody.
#[test]
fn a_stream_of_short_ones_does_not_starve_a_long_one() {
    let mut line = vec![(450_000, 0)];
    line.extend([(2_000, 0); 31]);
    let mut first = |place: usize| {
        (0..).map(|second| second * 1_000).find(|waited| {
            line[0].1 = *waited;
            order(&timed(), &line)[place] == 0
        })
    };
    assert_eq!(
        first(1),
        Some(29_000),
        "125 steps of 150 ms are 18.75 s, and half as much again 28.1"
    );
    assert_eq!(first(0), Some(300_000));
}

/// The rule written a second time, as it was replayed on recorded loads before a card played it.
fn as_replayed(limit: Duration, line: &[WaitingPrompt]) -> Vec<WaitingPrompt> {
    let mut all = line.to_vec();
    all.sort_by_key(|p| (p.unread_tokens.0, p.arrival));
    let (mut room, mut out) = (2_048i64, vec![]);
    for p in &all {
        let left = i64::from(p.unread_tokens.0);
        if left > room || p.begun {
            break;
        }
        room -= left;
        out.push(*p);
    }
    let rest: Vec<_> = all.into_iter().filter(|p| !out.contains(p)).collect();
    let mut late: Vec<_> = rest.iter().copied().filter(|p| p.waited >= limit).collect();
    late.sort_by_key(|p| p.arrival);
    out.extend(late);
    for begun in [true, false] {
        out.extend(rest.iter().filter(|p| p.waited < limit && p.begun == begun));
    }
    out
}

#[test]
fn the_line_is_the_one_that_was_replayed() {
    let mut seed = 7u64;
    let mut draw = |n: u64| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 33) % n
    };
    let (mut passed_late, mut nobody_late) = (0, 0);
    for _ in 0..20_000 {
        let line: Vec<WaitingPrompt> = (0..1 + draw(12))
            .map(|number| WaitingPrompt {
                unread_tokens: UnreadTokens(match draw(3) {
                    0 => 1 + draw(100) as u32,
                    1 => 1 + draw(2_500) as u32,
                    _ => 1 + draw(120_000) as u32,
                }),
                cached_tokens: CachedTokens(0),
                waited: Duration::from_millis(draw(20_000)),
                resumes_answer: false,
                had_slot: false,
                begun: draw(4) == 0,
                arrival: ArrivalOrder(number),
            })
            .collect();
        let unread_tokens: u64 = line.iter().map(|p| u64::from(p.unread_tokens.0)).sum();
        let now = Moment {
            waiting_prompts: line.len(),
            unread_tokens,
            ..Moment::default()
        };
        let limit = Duration::from_millis(150 * unread_tokens.div_ceil(4_096) * 3 / 2);
        let mut ordered = line.clone();
        timed().order(&now, &mut ordered);
        assert_eq!(ordered, as_replayed(limit, &line));
        let late = |p: &WaitingPrompt| p.waited >= limit;
        passed_late += u32::from(!late(&ordered[0]) && line.iter().any(late));
        nobody_late += u32::from(!line.iter().any(late));
    }
    assert!(passed_late > 1_000 && nobody_late > 1_000);
}

/// Before a step of the largest size was timed, and by the time of a smaller one, only the
/// common guard holds.
#[test]
fn without_a_time_the_guard_holds() {
    let mut policy = DeepSeek4Policy::default();
    assert_eq!(order(&policy, &[(9_000, 299_999), (100, 1)]), [1, 0]);
    assert_eq!(order(&policy, &[(9_000, 300_000), (100, 1)]), [0, 1]);
    policy.observe_step_time(&size(512), 35_000, 0);
    assert_eq!(order(&policy, &[(9_000, 299_999), (100, 1)]), [1, 0]);
}

/// What each of `prompts` waiting prompts of `long` tokens gets, and each of three answers behind
/// them, in the next step of a policy that has seen `ended` steps end.
fn dealt(ended: u32, prompts: usize, long: u32) -> (Vec<u32>, Vec<u32>) {
    let mut policy = DeepSeek4Policy::default();
    for _ in 0..ended {
        policy.observe_step_time(&size(LARGEST), 150_000, 0);
    }
    let ask = |i: usize| RequestAsk {
        runs: true,
        at: if i < prompts { 0 } else { 10 },
        len: if i < prompts { long } else { 10 },
        ..RequestAsk::default()
    };
    let knobs = Knobs {
        chunk: LARGEST,
        page: 128,
        grain: 1,
        steps_per_batch: 1,
        pages_at_once: 8,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places: 524_288,
        pages: 40_960,
        window: None,
    };
    let step = NextStep {
        requests: prompts + 3,
        request: &ask,
        plans: &[Some(size(LARGEST))],
        dealing: knobs.into(),
    };
    let mut tokens = vec![];
    assert_eq!(policy.deal(&step, &mut tokens), Some(0));
    let again = tokens.clone();
    assert_eq!(policy.deal(&step, &mut tokens), Some(0));
    assert_eq!(again, tokens, "asked twice for one step, it says the same");
    let answers = tokens.split_off(prompts);
    (tokens, answers)
}

#[test]
fn answers_sit_out_every_second_step_while_more_than_four_prompts_wait() {
    for ended in 0..6 {
        let held = ended % 2 == 1;
        let (prompts, answers) = dealt(ended, 5, 3_000);
        assert_eq!(answers, [u32::from(!held); 3], "{ended} steps have ended");
        let all: u32 = prompts.iter().sum();
        assert_eq!(all, if held { LARGEST } else { LARGEST - 3 });
        for few in [0, 1, 4] {
            assert_eq!(dealt(ended, few, 3_000).1, [1; 3], "{few} wait");
        }
    }
}

/// **The line is long by the time that reading it takes**: with a step of 136 ms from some 400,000
/// tokens on, the number that was replayed; with one of 150 ms from fewer.
#[test]
fn answers_sit_out_no_step_while_the_line_is_long() {
    let mut policy = DeepSeek4Policy::default();
    assert_eq!(policy.reading(u64::MAX), None, "no step was timed");
    policy.observe_step_time(&size(LARGEST), 136_000, 0);
    let takes = |unread| policy.reading(unread).expect("a time");
    assert!(takes(400_000) < LONG_LINE && takes(402_000) >= LONG_LINE);
    assert_eq!(dealt(1, 5, 72_000).1, [0; 3]);
    assert_eq!(dealt(1, 5, 73_000).1, [1; 3]);
}
