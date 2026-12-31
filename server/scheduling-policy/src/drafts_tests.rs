//! The rule over made-up times: what it takes at which times, and that it learns both times and
//! acceptance.
use super::*;

/// Acceptance rises with the match length, except for the longest, and falls with the draft token's
/// position.
const PRIOR: AcceptancePrior = AcceptancePrior {
    drafter: &[],
    rates: [
        [0.26, 0.13, 0.08, 0.05, 0.03],
        [0.40, 0.22, 0.14, 0.10, 0.08],
        [0.51, 0.34, 0.23, 0.16, 0.12],
        [0.60, 0.41, 0.28, 0.21, 0.17],
        [0.76, 0.59, 0.49, 0.43, 0.40],
        [0.81, 0.68, 0.60, 0.52, 0.46],
        [0.91, 0.83, 0.76, 0.72, 0.69],
        [0.94, 0.90, 0.86, 0.82, 0.80],
        [0.88, 0.80, 0.76, 0.72, 0.68],
    ],
    submitted: 50.0,
};

/// Plans of one token a request, and of several.
fn plans() -> Vec<Option<PlanLimits>> {
    let of = |requests, steps| {
        let proposed_tokens = if requests == steps { 0 } else { 5 };
        Some(PlanLimits {
            max_requests: requests,
            max_steps: steps,
            takes_silent_steps: requests != steps,
            max_proposed_tokens: proposed_tokens,
            takes_prompts: true,
            takes_answers: true,
        })
    };
    vec![
        None,
        of(1, 1),
        of(1, 4),
        of(1, 8),
        of(8, 8),
        of(8, 16),
        of(8, 32),
        of(8, 64),
    ]
}

/// The rule after 100 steps of each entry of `times`: a plan, its microseconds, and the tokens that
/// the step gave.
fn timed(times: &[(u32, u64, u32)]) -> DraftRule {
    let mut rule = DraftRule::default();
    (0..100).for_each(|_| {
        times
            .iter()
            .for_each(|(plan, us, tokens)| rule.observe_step_time(*plan, false, *us, *tokens))
    });
    rule
}

/// What a request may submit: the most draft tokens, and the length of the match.
#[derive(Clone, Copy, Default)]
struct DraftLimit {
    most: u32,
    same: u32,
}

impl DraftLimit {
    fn found(self) -> DraftCandidates {
        DraftCandidates {
            drafter: 0,
            text: self.most,
            same: self.same,
        }
    }
}

/// [`DraftRule::deal`] for requests with these limits, each starting from the prior.
fn dealt(rule: &mut DraftRule, plan: u32, requests: u32, limits: &[DraftLimit]) -> (u32, Vec<u32>) {
    dealt_by(
        rule,
        plan,
        requests,
        limits,
        &AcceptanceCounts::new(&PRIOR),
        u64::MAX,
    )
}

fn dealt_by(
    rule: &mut DraftRule,
    plan: u32,
    requests: u32,
    limits: &[DraftLimit],
    shares: &AcceptanceCounts,
    widest: u64,
) -> (u32, Vec<u32>) {
    let mut takes = vec![9];
    rule.next_step();
    limits
        .iter()
        .enumerate()
        .for_each(|(who, t)| rule.set_max_drafts(who, t.found(), shares));
    let asks = Asks {
        requests,
        steps: requests,
        ..Asks::default()
    };
    let plan = rule.deal((plan, &plans()), (asks, limits.len()), widest, &mut takes);
    (plan, takes)
}

#[test]
fn a_likely_draft_goes_and_an_unlikely_one_only_where_it_is_free() {
    let long = DraftLimit { most: 5, same: 24 };
    let short = DraftLimit { most: 5, same: 1 };
    // Four tokens take a third longer than one, and eight half as long again: Gemma's step on two
    // MI210s.
    let mut rule = timed(&[(1, 27_400, 1), (2, 36_200, 1), (3, 43_100, 1)]);
    assert_eq!(dealt(&mut rule, 1, 1, &[long]), (3, vec![5]));
    // The first is worth 0.26 tokens, and three 0.47: more than the 0.25 that the longer step
    // costs.
    assert_eq!(dealt(&mut rule, 1, 1, &[short]), (2, vec![3]));
    // If a token costs as much as a step, no short match is worth one.
    let mut dear = timed(&[(1, 10_000, 1), (2, 40_000, 1), (3, 80_000, 1)]);
    assert_eq!(dealt(&mut dear, 1, 1, &[short]), (1, vec![0]));
    // A longer step that takes no more time has room for all.
    let mut free = timed(&[(1, 10_000, 1), (2, 10_000, 1), (3, 10_000, 1)]);
    assert_eq!(dealt(&mut free, 1, 1, &[short]), (3, vec![5]));
    assert_eq!(
        dealt(&mut free, 1, 1, &[DraftLimit::default()]),
        (1, vec![0])
    );
}

/// Among several requests the likeliest draft tokens go, each request's from its first on.
#[test]
fn the_likeliest_of_all_requests_go_first() {
    let mut limits = [DraftLimit { most: 5, same: 1 }; 8];
    (limits[3], limits[6]) = (
        DraftLimit { most: 5, same: 20 },
        DraftLimit { most: 2, same: 9 },
    );
    let mut rule = timed(&[
        (4, 30_000, 8),
        (5, 33_000, 8),
        (6, 60_000, 8),
        (7, 90_000, 8),
    ]);
    let (plan, takes) = dealt(&mut rule, 4, 8, &limits);
    // The next larger plan has room for eight: the seven likely ones, and one of the others.
    assert_eq!(
        (plan, takes[3], takes[6], takes.iter().sum::<u32>()),
        (5, 5, 2, 8),
        "{takes:?}"
    );
}

/// A request's own counts outweigh the prior that it started with, and a plan without a time is
/// tried.
#[test]
fn it_uses_observed_acceptance_and_timings() {
    let long = [DraftLimit { most: 5, same: 24 }];
    let mut rule = timed(&[(1, 27_400, 1), (2, 36_200, 1), (3, 43_100, 1)]);
    let mut own = AcceptanceCounts::new(&PRIOR);
    (0..1_000).for_each(|_| own.record_outcome(DraftLimit { most: 5, same: 30 }.found(), 0));
    assert_eq!(
        dealt_by(&mut rule, 1, 1, &long, &own, u64::MAX),
        (1, vec![0])
    );
    // Another request has counts of its own.
    assert_eq!(dealt(&mut rule, 1, 1, &long), (3, vec![5]));
    (0..9_000).for_each(|_| own.record_outcome(DraftLimit { most: 5, same: 24 }.found(), 5));
    assert_eq!(
        dealt_by(&mut rule, 1, 1, &long, &own, u64::MAX),
        (3, vec![5])
    );
    // The plans for several tokens have not been timed yet.
    let mut new = timed(&[(1, 27_400, 1)]);
    assert_eq!(
        dealt(&mut new, 1, 1, &[DraftLimit { most: 5, same: 1 }]),
        (3, vec![5])
    );
    new.observe_step_time(3, false, 900_000, 1);
    assert_eq!(dealt(&mut new, 1, 1, &long).0, 2);
    // One bad time is forgotten once the plan has not run for long.
    (0..FRESH).for_each(|_| new.observe_step_time(1, false, 27_400, 1));
    assert_eq!(dealt(&mut new, 1, 1, &long), (3, vec![5]));
}

/// **After a long run of steps that all had draft tokens the rule still finds what it would choose
/// with every time known.** The time of a step without any was dropped meanwhile, so one such step
/// goes and is timed, and then the plans in between, each once. This holds whether a further token
/// costs less in a longer step, or more.
#[test]
fn a_long_run_of_steps_with_drafts_leaves_the_rule_right() {
    let (long, middle, short) = (
        DraftLimit { most: 5, same: 24 },
        DraftLimit { most: 3, same: 4 },
        DraftLimit { most: 5, same: 1 },
    );
    let even = [(1, 27_400, 1), (2, 36_200, 1), (3, 43_100, 1)];
    let dear = [(1, 10_000, 1), (2, 40_000, 1), (3, 80_000, 1)];
    let steep = [(1, 10_000, 1), (2, 50_000, 1), (3, 120_000, 1)];
    let ran: [&[usize]; 3] = [&[1], &[2], &[1, 2]];
    let mut without = 0;
    for (times, limits, ran) in [even, dear, steep]
        .into_iter()
        .flat_map(|times| [long, middle, short].map(|limits| (times, limits)))
        .flat_map(|(times, limits)| ran.map(|ran| (times, limits, ran)))
    {
        let mut rule = timed(&times);
        (0..FRESH + 1).for_each(|_| {
            ran.iter()
                .for_each(|i| rule.observe_step_time(times[*i].0, false, times[*i].1, 1))
        });
        // The run changes the pace too, so the right choice is computed after the same run.
        let mut knows = rule.clone();
        times
            .iter()
            .for_each(|(plan, us, tokens)| knows.observe_step_time(*plan, false, *us, *tokens));
        let right = dealt(&mut knows, 1, 1, &[limits]);
        let chosen: Vec<_> = (0..4)
            .map(|_| {
                let got = dealt(&mut rule, 1, 1, &[limits]);
                let (plan, us, _) = times[got.0 as usize - 1];
                rule.observe_step_time(plan, false, us, 1);
                got
            })
            .collect();
        assert_eq!(chosen[0], (1, vec![0]), "{times:?}, {ran:?}");
        assert_eq!(chosen[3], right, "{times:?}, {ran:?}: {chosen:?}");
        without += usize::from(right.0 == 1);
    }
    assert!(
        (1..27).contains(&without),
        "{without} of 27 cases go without draft tokens: both kinds are asked"
    );
}

/// Draft tokens that go before any step was timed are unpriced. Once one was timed none is, not
/// even after a long run of steps with draft tokens, and a step without any never is.
#[test]
fn draft_tokens_are_unpriced_until_a_step_is_timed() {
    let long = DraftLimit { most: 5, same: 24 };
    let mut rule = DraftRule::default();
    assert!(!rule.unpriced());
    assert_eq!(
        (
            dealt(&mut rule, 1, 1, &[DraftLimit::default()]),
            rule.unpriced()
        ),
        ((1, vec![0]), false)
    );
    assert_eq!(
        (dealt(&mut rule, 1, 1, &[long]), rule.unpriced()),
        ((3, vec![5]), true)
    );
    rule.observe_step_time(3, false, 43_100, 1);
    assert_eq!(
        (dealt(&mut rule, 1, 1, &[long]), rule.unpriced()),
        ((1, vec![0]), false)
    );
    rule.observe_step_time(1, false, 27_400, 1);
    for _ in 0..2 * FRESH {
        let (plan, _) = dealt(&mut rule, 1, 1, &[long]);
        assert!(!rule.unpriced());
        rule.observe_step_time(plan, false, if plan == 1 { 27_400 } else { 43_100 }, 1);
    }
}

/// A prompt gives up a token for a likely draft token, and none for an unlikely one. How likely it
/// has to be follows from how long a prompt token takes and how fast the others decode.
#[test]
fn a_prompt_leaves_tokens_for_likely_draft_tokens_alone() {
    let (own, plans) = (AcceptanceCounts::new(&PRIOR), plans());
    let of = |rule: &DraftRule, same| {
        rule.worth_a_prompt_token(DraftLimit { most: 5, same }.found(), &own, &plans)
    };
    let mut rule = DraftRule::default();
    // Nothing is timed: the shares above a tenth.
    assert_eq!(
        (
            of(&rule, 1),
            of(&rule, 24),
            rule.worth_a_prompt_token(DraftLimit { most: 0, same: 24 }.found(), &own, &plans)
        ),
        (2, 5, 0)
    );
    // Eight requests get a token each 26 ms, and a prompt token takes 0.28 ms: from 0.09 on.
    (0..100).for_each(|_| rule.observe_step_time(4, false, 26_000, 8));
    rule.observe_step_time(7, true, 64 * 280, 8);
    assert_eq!((of(&rule, 1), of(&rule, 2), of(&rule, 24)), (2, 4, 5));
    // An expensive prompt token: from 0.3 on.
    (0..LAST).for_each(|_| rule.observe_step_time(7, true, 64 * 1_000, 8));
    assert_eq!((of(&rule, 1), of(&rule, 2), of(&rule, 24)), (0, 1, 5));
}

/// A request begins with the rates of the prior, weighted by its `submitted`: 300 refused steps
/// outweigh a prior of 10 draft tokens but not one of 1,000.
#[test]
fn a_request_begins_with_the_prior_it_is_given() {
    let mut rule = timed(&[(1, 27_400, 1), (2, 36_200, 1), (3, 43_100, 1)]);
    let mut tried = |rate, submitted, refused| {
        let mut own = AcceptanceCounts::new(&AcceptancePrior {
            drafter: &[],
            rates: [[rate; PLACES]; MATCHES.len()],
            submitted,
        });
        (0..refused).for_each(|_| own.record_outcome(DraftLimit { most: 5, same: 24 }.found(), 0));
        dealt_by(
            &mut rule,
            1,
            1,
            &[DraftLimit { most: 5, same: 24 }],
            &own,
            u64::MAX,
        )
        .1[0]
    };
    assert_eq!((tried(0.9, 10.0, 0), tried(0.01, 10.0, 0)), (5, 0));
    assert_eq!((tried(0.9, 1_000.0, 300), tried(0.9, 10.0, 300)), (5, 0));
}

/// No plan wider than allowed is used, and none beyond the largest.
#[test]
fn it_keeps_to_the_plans_that_may_go() {
    let mut free = timed(&[(4, 1_000, 8)]);
    let limits = [DraftLimit { most: 5, same: 24 }; 8];
    for (widest, want) in [(8, (4, 0)), (16, (5, 8)), (63, (6, 24)), (64, (7, 40))] {
        let (plan, takes) = dealt_by(
            &mut free,
            4,
            8,
            &limits,
            &AcceptanceCounts::new(&PRIOR),
            widest,
        );
        assert_eq!((plan, takes.iter().sum::<u32>()), want, "{widest}");
    }
}

/// Six tokens of a draft model, and behind them those of a text.
const BOTH: AcceptancePrior = AcceptancePrior {
    drafter: &[0.97, 0.93, 0.89, 0.82, 0.76, 0.64],
    ..PRIOR
};

fn near(got: &[f64], want: &[f64]) {
    let same = got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-9);
    assert!(got.len() == want.len() && same, "{got:?}, not {want:?}");
}

/// **Behind the fifth token of a text the shares go on falling** by the step from the fourth to the
/// fifth, and stay where they are if a request's own counts say that the fifth is the likelier one.
#[test]
fn a_long_draft_gets_less_likely_with_each_token() {
    let of = |last: [f64; 2]| {
        let line = [0.9, 0.8, 0.8, last[0], last[1]];
        AcceptanceCounts::new(&AcceptancePrior {
            drafter: &[],
            rates: [line; 9],
            submitted: 50.0,
        })
        .likely(DraftCandidates {
            drafter: 0,
            text: 8,
            same: 24,
        })
        .collect::<Vec<_>>()
    };
    near(&of([0.8, 0.4]), &[0.9, 0.8, 0.8, 0.8, 0.4, 0.2, 0.1, 0.05]);
    near(&of([0.4, 0.8]), &[0.9, 0.8, 0.8, 0.4, 0.4, 0.4, 0.4, 0.4]);
    near(&of([0.0, 0.0])[5..], &[0.0; 3]);
}

/// **A text's token behind those of a draft model is as likely as it and all of these are**: the
/// text's share times that of the draft model's last token. The first ones of a request are always
/// the draft model's.
#[test]
fn a_texts_token_counts_with_all_that_stand_before_it() {
    let shares = AcceptanceCounts::new(&BOTH);
    let of = |drafter, text, same| {
        let drafts = DraftCandidates {
            drafter,
            text,
            same,
        };
        shares.likely(drafts).collect::<Vec<_>>()
    };
    near(
        &of(6, 2, 4),
        &[0.97, 0.93, 0.89, 0.82, 0.76, 0.64, 0.64 * 0.60, 0.64 * 0.41],
    );
    near(&of(2, 1, 1), &[0.97, 0.93, 0.93 * 0.26]);
    near(&of(0, 2, 4), &[0.60, 0.41]);
    near(&of(1, 0, 0), &[0.97]);
    assert!(of(0, 0, 0).is_empty());
    let all = DraftCandidates {
        drafter: 6,
        text: 5,
        same: 4,
    };
    let cut = [0, 4, 6, 8, 11, 20].map(|n| (all.first(n).drafter, all.first(n).text));
    assert_eq!(cut, [(0, 0), (4, 0), (6, 0), (6, 2), (6, 5), (6, 5)]);
}

/// **What was accepted is split between the two**: first the draft model's tokens, and the text's
/// only if all of these were accepted. Else the text's say nothing, and count for nothing.
#[test]
fn an_outcome_counts_first_for_the_draft_model() {
    let drafts = DraftCandidates {
        drafter: 2,
        text: 2,
        same: 4,
    };
    let prior = AcceptancePrior {
        drafter: &[0.5, 0.5],
        rates: [[0.5; PLACES]; MATCHES.len()],
        submitted: 1.0,
    };
    let after = |accepted| {
        let mut shares = AcceptanceCounts::new(&prior);
        shares.record_outcome(drafts, accepted);
        let line = &shares.text[AcceptanceCounts::of_match(4)];
        [
            shares.drafter[0],
            shares.drafter[1],
            shares.drafter[2],
            line[0],
            line[1],
            line[2],
        ]
        .map(|c| (c.submitted, c.accepted))
    };
    let (none, no, yes) = ((1.0, 0.5), (2.0, 0.5), (2.0, 1.5));
    assert_eq!(after(0), [no, no, none, none, none, none]);
    assert_eq!(after(1), [yes, no, none, none, none, none]);
    assert_eq!(after(2), [yes, yes, none, no, no, none]);
    assert_eq!(after(3), [yes, yes, none, yes, no, none]);
    assert_eq!(after(4), [yes, yes, none, yes, yes, none]);
}

/// **Rows that are free go to the likeliest of all, and no larger plan is chosen that its time does
/// not pay for**: the steps of DeepSeek-V4 on four H100s, with 6, 48 and 192 rows. Up to four
/// requests in 48 rows submit all that they have. Eight share them, the text's tokens last, and do
/// not go to 192, though these would hold everything.
#[test]
fn what_a_text_adds_goes_where_rows_are_free() {
    let of = |requests, steps| {
        Some(PlanLimits {
            max_requests: requests,
            max_steps: steps,
            takes_silent_steps: true,
            max_proposed_tokens: 11,
            takes_prompts: true,
            takes_answers: true,
        })
    };
    let plans = [None, of(1, 7), of(8, 48), of(32, 192)];
    let shares = AcceptanceCounts::new(&BOTH);
    let dealt = |requests: usize, same: &dyn Fn(usize) -> u32| {
        let mut rule = DraftRule::default();
        (0..100).for_each(|_| {
            rule.observe_step_time(1, false, 11_300, 5);
            rule.observe_step_time(2, false, 14_400, 35);
            rule.observe_step_time(3, false, 22_400, 100);
        });
        rule.next_step();
        for who in 0..requests {
            let drafts = DraftCandidates {
                drafter: 6,
                text: 5,
                same: same(who),
            };
            rule.set_max_drafts(who, drafts, &shares);
        }
        let asks = Asks {
            requests: requests as u32,
            steps: requests as u32,
            ..Asks::default()
        };
        let mut takes = vec![];
        let plan = if requests == 1 { 1 } else { 2 };
        let plan = rule.deal((plan, &plans), (asks, requests), u64::MAX, &mut takes);
        (plan, takes)
    };
    assert_eq!(dealt(4, &|_| 24), (2, vec![11; 4]));
    let (plan, takes) = dealt(5, &|who| if who == 3 { 24 } else { 1 });
    assert_eq!((plan, takes.iter().sum::<u32>()), (2, 43), "{takes:?}");
    assert!(takes.iter().all(|n| *n >= 6) && takes[3] == 11, "{takes:?}");
    let (plan, takes) = dealt(8, &|_| 1);
    assert_eq!(
        (plan, takes),
        (2, vec![5; 8]),
        "each has its five likeliest"
    );
}

/// **What twelve requests that decode take from a prompt at the most**: each its token, three of a
/// draft model and five of its text, 108 of 8,192 rows. The unlikely ones of the text take none:
/// with a pace of 40 tokens in 10 ms and a step of 240 ms, those that are accepted together with
/// all before them less often than about one in eight.
#[test]
fn twelve_requests_take_few_rows_from_a_prompt() {
    let limit = PlanLimits {
        max_requests: 32,
        max_steps: 8_192,
        takes_silent_steps: true,
        max_proposed_tokens: 8,
        takes_prompts: true,
        takes_answers: true,
    };
    let plans = [Some(limit)];
    let mut rule = DraftRule::default();
    (0..100).for_each(|_| rule.observe_step_time(0, false, 10_000, 40));
    rule.observe_step_time(0, true, 240_000, 40);
    let shares = AcceptanceCounts::new(&AcceptancePrior {
        drafter: &[0.90, 0.78, 0.66],
        ..PRIOR
    });
    let of = |same| {
        let drafts = DraftCandidates {
            drafter: 3,
            text: 5,
            same,
        };
        rule.worth_a_prompt_token(drafts, &shares, &plans)
    };
    let rows = [24, 4, 1].map(|same| 12 * (1 + of(same)));
    println!("ROWS that twelve requests take from a prompt behind a match of 24, 4 and 1 tokens: {rows:?} of 8,192");
    assert_eq!(rows, [108, 96, 60]);
}
