use super::*;
use std::collections::BTreeSet;

#[test]
fn after_the_last_number_there_is_none_for_good() {
    let near = AtomicU64::new(u64::MAX - 2);
    assert_eq!(
        [draw(&near), draw(&near)],
        [Some(u64::MAX - 2), Some(u64::MAX - 1)]
    );
    assert_eq!(
        [draw(&near), draw(&near)],
        [None, None],
        "it does not start again"
    );
}

#[test]
fn threads_that_ask_at_once_get_different_numbers() {
    let ask = || {
        (0..1000)
            .map(|_| SessionNumber::next().expect("a number").get())
            .collect::<Vec<u64>>()
    };
    let given: Vec<u64> = std::thread::scope(|s| {
        let asked: Vec<_> = (0..4).map(|_| s.spawn(ask)).collect();
        asked
            .into_iter()
            .flat_map(|t| t.join().expect("a thread"))
            .collect()
    });
    assert_eq!(given.iter().collect::<BTreeSet<_>>().len(), 4000);
}
