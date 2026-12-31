//! **An engine from outside opens by a serving root of its own**, which names each plugin by its
//! public name. A test run on the simulated CPU, not verified; that the root opens what it was
//! given is proved (`src/root.rs`).
use external_composed_engine_run::paged::{cases, run, run_by_root, Cache};
use external_composed_engine_run::{Received, Order, Wave};

/// Five requests, the fourth and the fifth with the same two whole pages at their beginning: each
/// is given the reference's tokens, and all goes as it does when the same plugins are given to
/// `start` one by one.
#[test]
fn the_engines_own_root_serves() {
    let all = [Wave {
        before: 0,
        cases: cases()[1..6].to_vec(),
    }];
    let right: Vec<Received> = all[0].cases.iter().map(Received::right).collect();
    let by_root = run_by_root(Order::Shortest, &all);
    assert_eq!(by_root.received, right, "the reference's tokens");
    let by_start = run(Order::Shortest, Cache::EqualBeginnings, &all);
    println!(
        "by the root: order {:?}, {} records, {} tokens cached",
        by_root.ended, by_root.records, by_root.cached
    );
    assert_eq!(
        (by_root.ended, by_root.records, by_root.cached),
        (by_start.ended, by_start.records, by_start.cached)
    );
    assert_eq!(by_root.cached, 8, "the two pages that the last two share");
}
