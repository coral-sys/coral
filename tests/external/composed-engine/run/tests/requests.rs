//! Requests through the composed engine on the simulated CPU, against the tokens of each model's
//! own reference, a 64-bit Python program that knows nothing of Coral. A test run, not verified.
use external_composed_engine_run::tiny::{Case, Tiny, MAMBA2, RWKV7};
use external_composed_engine_run::{run, run_alone, run_under, Received, Order, Ran, Wave};

fn expected(cases: &[Case]) -> Vec<Received> {
    cases.iter().map(Received::right).collect()
}

/// Four requests, and two more while the first of them runs. Their lengths, prompt and answer
/// together: 15, 24, 11 and 11, then 10 and 19.
fn six(tiny: &Tiny) -> [Wave; 2] {
    let c = tiny.cases();
    let first = vec![c[2].clone(), c[5].clone(), c[1].first(10), c[0].clone()];
    let second = vec![c[0].first(7), c[3].clone()];
    let rows = |w: &[Case]| {
        w.iter()
            .map(|c| c.prompt.len() + c.tokens.len())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        (rows(&first), rows(&second)),
        (vec![15, 24, 11, 11], vec![10, 19])
    );
    [
        Wave {
            before: 0,
            cases: first,
        },
        Wave {
            before: 3,
            cases: second,
        },
    ]
}

/// The order in which those six end with one request slot under this engine's policy. The first of
/// the two of length 11 runs first; the one of length 10 comes while it runs, and passes all who
/// came before it. By arrival, last come first, or sorted once at the start, the order would be
/// another one.
const BY_LENGTH: [usize; 6] = [2, 4, 3, 0, 5, 1];

/// The order under Coral's own scheduler: as they came.
const AS_THEY_CAME: [usize; 6] = [0, 1, 2, 3, 4, 5];

/// The six ran, and each was given its reference's tokens. The order in which they ended.
fn ended(tiny: &Tiny, what: &str, go: impl FnOnce(&[Wave]) -> Ran) -> Vec<usize> {
    let waves = six(tiny);
    let ran = go(&waves);
    println!(
        "{}, {what}: they ended in the order {:?}",
        tiny.name, ran.ended
    );
    let all: Vec<Case> = waves.into_iter().flat_map(|w| w.cases).collect();
    assert_eq!(
        ran.received,
        expected(&all),
        "{}: the reference's tokens",
        tiny.name
    );
    ran.ended
}

/// **The engine's own scheduler says who ends when.** The engine names it in one place (`CHOSEN`),
/// and this test does not: with Coral's named there it fails.
#[test]
fn the_shortest_that_waits_runs_next() {
    for tiny in [&RWKV7, &MAMBA2] {
        assert_eq!(
            ended(tiny, "the engine's own scheduler", |w| run(tiny, w, 1)),
            BY_LENGTH,
            "{}",
            tiny.name
        );
    }
}

/// **The same check with the scheduler swapped comes out unequal**: the same requests on the same
/// engine under Coral's own scheduler end as they came. The tokens are the same, for no scheduler
/// has a say in them.
#[test]
fn under_corals_scheduler_the_same_requests_end_as_they_came() {
    for tiny in [&RWKV7, &MAMBA2] {
        let order = ended(tiny, "Coral's scheduler", |w| {
            run_under(Order::Arrival, tiny, w, 1)
        });
        assert_ne!(order, BY_LENGTH, "{}", tiny.name);
        assert_eq!(order, AS_THEY_CAME, "{}", tiny.name);
    }
}

/// Two and three side by side in one record, and slots that go from one request to the next: each
/// is given its own tokens.
#[test]
fn side_by_side_each_is_given_its_own_tokens() {
    for tiny in [&RWKV7, &MAMBA2] {
        for slots in [2, 3] {
            let order = ended(tiny, "several request slots", |w| run(tiny, w, slots));
            assert_eq!(order.len(), 6);
        }
    }
}

/// The loop that Verus has checked from the question to the last token gives the reference's tokens
/// too.
#[test]
fn the_verified_loop_answers_each_request_alone() {
    for tiny in [&RWKV7, &MAMBA2] {
        let cases = tiny.cases();
        assert_eq!(cases.len(), 6);
        assert_eq!(run_alone(tiny, &cases), expected(&cases), "{}", tiny.name);
    }
}
