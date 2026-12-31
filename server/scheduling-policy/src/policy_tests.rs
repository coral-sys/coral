use super::*;

const LIMIT: Duration = Duration::from_secs(300);

fn prompt(number: u64, unread_tokens: u32, waited: u64, resumes_answer: bool) -> WaitingPrompt {
    let (unread_tokens, arrival) = (UnreadTokens(unread_tokens), ArrivalOrder(number));
    WaitingPrompt {
        unread_tokens,
        waited: Duration::from_secs(waited),
        resumes_answer,
        begun: false,
        arrival,
    }
}

/// The numbers of `prompts` in the order that `by` puts them in.
fn order(by: impl Fn(&mut [WaitingPrompt]), mut prompts: Vec<WaitingPrompt>) -> Vec<u64> {
    by(&mut prompts);
    prompts.iter().map(|p| p.arrival.0).collect()
}

fn fewest(p: &mut [WaitingPrompt]) {
    fewest_unread_first(p, |p| waited_long(p, LIMIT));
}

fn two_kinds(p: &mut [WaitingPrompt]) {
    short_first(p, UnreadTokens(4_096), |p| waited_long(p, LIMIT));
}

#[test]
fn the_fewest_unread_tokens_go_first_and_equals_by_arrival() {
    let prompts = vec![
        prompt(1, 900, 9, false),
        prompt(2, 30, 8, false),
        prompt(3, 30, 7, false),
        prompt(4, 0, 0, false),
    ];
    assert_eq!(order(fewest, prompts), [4, 2, 3, 1]);
}

/// The number itself is short, and one more is long. Within a kind nobody goes before one that came
/// sooner, however few tokens it has.
#[test]
fn short_ones_go_first_and_each_kind_by_arrival() {
    let prompts = || {
        [90_000, 4_097, 4_096, 7, 50_000, 300]
            .iter()
            .zip(1..)
            .map(|(n, i)| prompt(i, *n, 0, false))
            .collect()
    };
    assert_eq!(order(two_kinds, prompts()), [3, 4, 6, 1, 2, 5]);
    assert_eq!(order(fewest, prompts()), [4, 6, 3, 2, 5, 1]);
}

/// Both kinds go before one with nothing left to read, and among each other by arrival alone.
#[test]
fn who_resumes_an_answer_or_waited_long_goes_before_all_by_arrival() {
    let prompts = vec![
        prompt(1, 0, 299, false),
        prompt(2, 900, 300, false),
        prompt(3, 5, 301, false),
        prompt(4, 700, 1, true),
        prompt(5, 9, 0, false),
    ];
    let before: Vec<bool> = prompts.iter().map(|p| waited_long(p, LIMIT)).collect();
    assert_eq!(before, [false, true, true, true, false]);
    assert_eq!(order(fewest, prompts.clone()), [2, 3, 4, 1, 5]);
    assert_eq!(order(two_kinds, prompts), [2, 3, 4, 1, 5]);
}

#[test]
fn answers_get_as_long_as_the_last_step_that_read() {
    let ms = Duration::from_millis;
    let alone = |answers, read, waiting_prompts, writing| {
        as_long_as_reading(&Moment {
            waiting_prompts,
            writing,
            read: ms(read),
            answers: ms(answers),
            ..Moment::default()
        })
    };
    assert_eq!(
        [0, 149, 150, 163].map(|had| alone(had, 150, 1, 1)),
        [true, true, false, false]
    );
    assert_eq!(
        [1, 2, 3].map(|waiting| alone(0, 150, waiting, 2)),
        [true, true, false]
    );
    assert!(!alone(0, 0, 0, 1), "no step that read was timed yet");
}

/// What a policy says that says nothing: by arrival, no turn for answers alone, and nobody waits
/// for ever.
#[test]
fn the_plainest_policy_serves_by_arrival() {
    let now = Moment {
        waiting_prompts: 40,
        writing: 40,
        read: Duration::from_secs(1),
        answers: Duration::ZERO,
        ..Moment::default()
    };
    assert!(
        !ByArrival.reorders(&now)
            && !ByArrival.answers_alone(&now)
            && ByArrival.rides_along(&now) == 0
            && ByArrival.most_beside_answers().is_none()
    );
    let before = [(299, false), (300, false), (0, true)]
        .map(|(s, r)| ByArrival.goes_before_all(&prompt(1, 5, s, r), &now));
    assert_eq!(before, [false, true, true]);
}
