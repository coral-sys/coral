//! The comparison of a graph's order with what its run needs, on small orders written by hand.
use super::first_lost;
use coral_collections::ragged::Ragged;
use coral_plan_analysis::meets_earlier::all_earlier;
use coral_runtime_plugin::device_order::{LaneCall, LaneOrder};

/// Four launches on two lanes, `0 1 0 1`, where each waits for what `asked` says.
fn on_two_lanes(asked: impl Fn(usize, usize) -> bool) -> LaneOrder {
    let mut order = LaneOrder::new(2);
    for b in 0..4 {
        let after = (0..b).filter(|&a| asked(a, b)).collect();
        let call = LaneCall { lane: b % 2, after };
        let clock = order.clock_for(&call);
        order.add(call, clock);
    }
    order
}

/// Launch 3 needs 0 and 2, launch 1 needs 0; 1 and 2 need nothing of each other.
fn needs() -> Ragged<usize> {
    Ragged::from_rows(&[&[], &[0], &[0], &[0, 2]])
}

#[test]
fn an_order_that_waits_where_it_must_keeps_every_need() {
    let needs = needs();
    let order = on_two_lanes(|a, b| needs.row(b).contains(&a));
    assert_eq!(first_lost(needs.as_ref(), &order), None);
    // The two that need nothing of each other stand side by side, so the test above is no chain's.
    assert!(!order.is_before(1, 2) && !order.is_before(2, 1));
}

#[test]
fn a_lost_wait_is_named_by_its_two_launches() {
    let needs = needs();
    let order = on_two_lanes(|a, b| needs.row(b).contains(&a) && (a, b) != (2, 3));
    assert_eq!(first_lost(needs.as_ref(), &order), Some((2, 3)));
}

#[test]
fn a_need_of_a_later_launch_or_of_none_is_lost() {
    let order = LaneOrder::one_lane(2);
    for a in [1, 2, usize::MAX] {
        let needs = Ragged::from_rows(&[&[], &[a]]);
        assert_eq!(first_lost(needs.as_ref(), &order), Some((a, 1)), "{a}");
    }
}

#[test]
fn a_run_that_stays_in_one_line_needs_all_earlier_launches() {
    let needs = all_earlier(4);
    assert_eq!(needs, Ragged::from_rows(&[&[], &[0], &[0, 1], &[0, 1, 2]]));
    assert_eq!(first_lost(needs.as_ref(), &LaneOrder::one_lane(4)), None);
    // On two lanes, with the waits of `needs()` alone, launch 2 does not stand behind launch 1.
    let few = self::needs();
    let two = on_two_lanes(|a, b| few.row(b).contains(&a));
    assert_eq!(first_lost(needs.as_ref(), &two), Some((1, 2)));
}
