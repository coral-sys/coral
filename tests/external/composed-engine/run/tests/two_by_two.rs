//! **The scheduler and the prefix cache are chosen apart from each other.** Two schedulers and two
//! caches on one model, all four together: the tokens go by neither, and how much of a prompt is
//! run again goes by the cache alone. Who is served when goes by the scheduler: this engine's own
//! asks for the length alone, and Coral's asks the cache too while more wait than it has slots. A
//! test run on the simulated CPU, not verified.
use external_composed_engine_run::paged::{cases, run, Cache};
use external_composed_engine_run::tiny::Case;
use external_composed_engine_run::{Received, Order, Ran, Wave};

/// Four requests, and one more while the first of them runs. Their lengths, prompt and answer
/// together: 33, 20, 29 and 17, then 15. The first and the third begin with the same two pages.
fn five() -> [Wave; 2] {
    let c = cases();
    let first = vec![c[5].clone(), c[1].clone(), c[4].clone(), c[0].clone()];
    let second = vec![c[2].clone()];
    let rows = |w: &[Case]| {
        w.iter()
            .map(|c| c.prompt.len() + c.tokens.len())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        (rows(&first), rows(&second)),
        (vec![33, 20, 29, 17], vec![15])
    );
    assert_eq!(first[0].prompt[..SHARED], first[2].prompt[..SHARED]);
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

/// The tokens of two whole pages. Whichever of the two that share them runs second finds them.
const SHARED: usize = 8;

/// Runs the five, and holds what each client was given against the reference.
fn served(order: Order, cache: Cache) -> Ran {
    let waves = five();
    let ran = run(order, cache, &waves);
    println!(
        "{order:?} with {cache:?}: order {:?}, {} records, {} tokens cached",
        ran.ended, ran.records, ran.cached
    );
    let right: Vec<Received> = waves
        .iter()
        .flat_map(|w| &w.cases)
        .map(Received::right)
        .collect();
    assert_eq!(
        ran.received, right,
        "{order:?} with {cache:?}: the reference's tokens"
    );
    ran
}

/// By length: the one of 17 first; the one of 15, which came meanwhile, next; then 20, 29 and 33.
const BY_LENGTH: [usize; 5] = [3, 4, 1, 2, 0];
const AS_THEY_CAME: [usize; 5] = [0, 1, 2, 3, 4];
/// The third begins as the first did, so its two pages are in the cache and it goes next.
const CACHED_FIRST: [usize; 5] = [0, 2, 1, 3, 4];

/// Under `order` the five end as `ended` says: with the cache of equal beginnings, and without one.
/// With one step a record, that cache saves one record for each token that it had, and it had the
/// two pages.
fn with_either_cache(order: Order, ended: [[usize; 5]; 2]) {
    let [cached, not] = [Cache::EqualBeginnings, Cache::Nothing].map(|cache| served(order, cache));
    assert_eq!(cached.ended, ended[0], "{order:?} with the cache");
    assert_eq!(not.ended, ended[1], "{order:?} without it");
    assert_eq!(
        (cached.cached, not.cached),
        (SHARED as u64, 0),
        "{order:?}: the tokens that the cache had"
    );
    assert_eq!(
        not.records - cached.records,
        SHARED as u64,
        "{order:?}: the records that it saved"
    );
}

#[test]
fn this_engines_scheduler_with_two_caches() {
    with_either_cache(Order::Shortest, [BY_LENGTH; 2]);
}

#[test]
fn corals_scheduler_with_the_same_two_caches() {
    with_either_cache(Order::Arrival, [CACHED_FIRST, AS_THEY_CAME]);
}
