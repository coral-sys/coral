//! Lying orders, each refused by the two ops that it lets run at one time, and the orders that
//! `lay` gives, all taken.
use super::*;
use crate::capture::lay::laid;
use coral_collections::ragged::Ragged;
use coral_runtime_plugin::device_order::LaneCall;

const KERNEL: OpSize = OpSize {
    calls: 1,
    library: false,
    sum: false,
};
const PRODUCT: OpSize = OpSize {
    library: true,
    ..KERNEL
};
const SUM: OpSize = OpSize {
    library: true,
    sum: true,
    ..KERNEL
};

/// The order of the calls, each its lane and what it waits for, on two lanes.
fn order(calls: &[(usize, &[usize])]) -> LaneOrder {
    let mut all = LaneOrder::new(2);
    for (lane, after) in calls {
        let e = LaneCall {
            lane: *lane,
            after: after.to_vec(),
        };
        let clock = all.clock_for(&e);
        all.add(e, clock);
    }
    all
}

/// **PLANTED: one library call on the stream 1**, with nothing that puts it behind the first; the
/// same with one wait is taken, and so is a kernel in its place.
#[test]
fn two_library_calls_side_by_side_are_refused() {
    for other in [PRODUCT, SUM] {
        let sizes = [PRODUCT, KERNEL, other];
        let lying = order(&[(0, &[]), (0, &[]), (1, &[])]);
        assert_eq!(first_overlap(&sizes, &lying), Some((0, 2)));
    }
    let sizes = [PRODUCT, KERNEL, PRODUCT];
    let waits = order(&[(0, &[]), (0, &[]), (1, &[0])]);
    assert_eq!(first_overlap(&sizes, &waits), None);
    let lying = order(&[(0, &[]), (0, &[]), (1, &[])]);
    assert_eq!(first_overlap(&[PRODUCT, KERNEL, KERNEL], &lying), None);
}

/// **PLANTED: one launch beside a collective**, before it in the list or behind it. Each of the two
/// waits is needed.
#[test]
fn a_launch_beside_a_collective_is_refused() {
    let sizes = [KERNEL, KERNEL, SUM, KERNEL];
    let honest = order(&[(0, &[]), (1, &[]), (0, &[1]), (1, &[2])]);
    assert_eq!(first_overlap(&sizes, &honest), None);
    let early = order(&[(0, &[]), (1, &[]), (0, &[]), (1, &[2])]);
    assert_eq!(first_overlap(&sizes, &early), Some((1, 2)));
    let late = order(&[(0, &[]), (1, &[]), (0, &[1]), (1, &[])]);
    assert_eq!(first_overlap(&sizes, &late), Some((2, 3)));
}

/// Every order that `lay` gives is taken, of 400 made-up lists, and each lie by one library call or
/// launch moved to the other stream and left without its waits is refused where the two rules, pair
/// by pair, refuse it.
#[test]
fn the_neighbours_say_what_all_pairs_say() {
    let mut x = 12_345u64;
    let mut next = |below: usize| {
        x = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (x >> 33) as usize % below
    };
    let (mut refused, mut taken, mut beside) = (0, 0, 0);
    for _ in 0..400 {
        let n = 2 + next(40);
        let rows: Vec<Vec<usize>> = (0..n)
            .map(|j| (0..j).filter(|_| next(6) == 0).collect())
            .collect();
        let needs = Ragged::from_rows(&rows.iter().map(Vec::as_slice).collect::<Vec<_>>());
        let sizes: Vec<OpSize> = (0..n)
            .map(|_| match next(10) {
                0 => SUM,
                1 | 2 => PRODUCT,
                _ => KERNEL,
            })
            .collect();
        let laid = laid(needs.as_ref(), &sizes, 2);
        assert_eq!(first_overlap(&sizes, &laid), None, "{rows:?}");
        beside += laid.calls().iter().filter(|c| c.lane == 1).count();
        let moved = next(n);
        let calls: Vec<(usize, &[usize])> = (0..n)
            .map(|j| match &laid.calls()[j] {
                c if j == moved => (1 - c.lane, &[] as &[usize]),
                c => (c.lane, c.after.as_slice()),
            })
            .collect();
        let lying = order(&calls);
        let found = first_overlap(&sizes, &lying);
        let pairs = (0..n).any(|b| {
            (0..b).any(|a| {
                let (p, q) = (&sizes[a], &sizes[b]);
                (p.library && q.library || p.sum || q.sum) && !lying.is_before(a, b)
            })
        });
        assert_eq!(found.is_some(), pairs, "{moved} of {rows:?}");
        if let Some((a, b)) = found {
            let (p, q) = (&sizes[a], &sizes[b]);
            assert!((p.library && q.library || p.sum || q.sum) && !lying.is_before(a, b));
            refused += 1;
        } else {
            taken += 1;
        }
    }
    assert!(
        refused > 50 && taken > 50 && beside > 500,
        "{refused}, {taken}, {beside}"
    );
}
