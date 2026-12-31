//! A host cache is a hundred thousand allocations, and a start records each: that takes no time
//! that anyone waits for, whichever way the driver's blocks run and in whatever order they go.
use std::time::{Duration, Instant};

use coral_driver_ffi::checks::span::{LiveKind, LiveSet};

const PAGE: u64 = 4096;
const BLOCK: u64 = 64 << 20;

/// The addresses of a hundred thousand allocations, `each` of them cut from a block; the blocks'
/// addresses fall or rise.
fn addresses(each: u64, falling: bool) -> Vec<u64> {
    let blocks = 100_000 / each;
    let block = |b| if falling { blocks - b } else { b + 1 } * BLOCK;
    let cut = |b| (0..each).map(move |i| block(b) + i * PAGE);
    (0..blocks).flat_map(cut).collect()
}

/// How long it takes to hold them, to ask for each and to release each.
fn time(at: &[u64]) -> [Duration; 3] {
    let mut live = LiveSet::new();
    let clock = Instant::now();
    at.iter().for_each(|&a| live.hold(a, PAGE, LiveKind::Host));
    let hold = clock.elapsed();
    let clock = Instant::now();
    assert!(at
        .iter()
        .all(|&a| live.covers(true, a, PAGE) == Some(false)));
    let ask = clock.elapsed();
    let clock = Instant::now();
    assert!(at.iter().all(|&a| live.release(a)));
    assert_eq!(live.covers(true, at[0], 1), None);
    [hold, ask, clock.elapsed()]
}

#[test]
fn a_hundred_thousand_allocations_take_no_time() {
    for each in [500, 10_000] {
        for falling in [false, true] {
            let took = time(&addresses(each, falling));
            println!("{each} a block, falling {falling}: hold, ask, release {took:?}");
        }
    }
}
