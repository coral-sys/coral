//! The order of a capture's calls, made from that of its ops, and the edges that keep it, one fault
//! at a time.
use super::*;

/// The order of ops: the lane of each, and the ops it waits for.
fn order(ops: &[(usize, &[usize])]) -> LaneOrder {
    let mut all = LaneOrder::new(2);
    for (lane, after) in ops {
        let e = LaneCall {
            lane: *lane,
            after: after.to_vec(),
        };
        let c = all.clock_for(&e);
        all.add(e, c);
    }
    all
}

/// Of each call its lane and what it waits for.
fn laid(o: &LaneOrder) -> Vec<(usize, Vec<usize>)> {
    o.calls()
        .iter()
        .map(|c| (c.lane, c.after.clone()))
        .collect()
}

/// Whether `edges` keep the order `o` of ops with `lens` calls.
fn kept(edges: &[(u64, u64)], lens: &[usize], o: &LaneOrder) -> bool {
    let mut at = vec![0];
    at.extend(lens.iter().scan(0, |n, l| {
        *n += l;
        Some(*n)
    }));
    keeps(edges, &at, o, Ghost::assume_new(), Ghost::assume_new())
}

/// Four ops of 2, 1, 3 and 1 calls: 0, 2 and 3 on the first lane, 1 on the second. Op 1 waits for
/// 0, and op 3 for 1.
fn sample() -> (LaneOrder, [usize; 4]) {
    (
        order(&[(0, &[]), (1, &[0]), (0, &[]), (0, &[1])]),
        [2, 1, 3, 1],
    )
}
const EDGES: [(u64, u64); 7] = [(0, 1), (1, 2), (1, 3), (3, 4), (4, 5), (5, 6), (2, 6)];

/// An op's first call waits for the last call of the op that its op waits for; the others for none.
#[test]
fn the_first_call_of_an_op_waits_for_the_last_of_another() {
    let (o, lens) = sample();
    let want = [
        (0, vec![]),
        (0, vec![]),
        (1, vec![1]),
        (0, vec![]),
        (0, vec![]),
        (0, vec![]),
        (0, vec![2]),
    ];
    assert_eq!(laid(&calls_order(&o, &lens)), want);
}

/// One wait is enough for two ops of the other lane, a wait that the op before on the lane has
/// already is not made again, and an op without a call hands its waits on.
#[test]
fn no_wait_is_made_twice_and_none_is_lost_at_an_op_without_calls() {
    let o = order(&[(1, &[]), (1, &[]), (0, &[0, 1]), (0, &[1])]);
    assert_eq!(
        laid(&calls_order(&o, &[1; 4])),
        [(1, vec![]), (1, vec![]), (0, vec![1]), (0, vec![])]
    );
    let o = order(&[(1, &[]), (0, &[0]), (0, &[])]);
    assert_eq!(
        laid(&calls_order(&o, &[1, 0, 1])),
        [(1, vec![]), (0, vec![0])]
    );
    // On one lane there is no wait at all.
    assert_eq!(
        laid(&calls_order(&LaneOrder::one_lane(3), &[1, 2, 1])),
        vec![(0, vec![]); 4]
    );
}

/// **A graph of two lanes keeps the order of its ops**, also with an edge more; without any one of
/// its edges it does not.
#[test]
fn every_edge_of_two_lanes_is_needed() {
    let (o, lens) = sample();
    assert!(kept(&EDGES, &lens, &o));
    assert!(
        kept(&[&EDGES[..], &[(1, 6)]].concat(), &lens, &o),
        "an edge that a path gives already"
    );
    for gone in EDGES {
        let left: Vec<_> = EDGES.into_iter().filter(|e| *e != gone).collect();
        assert!(!kept(&left, &lens, &o), "without {gone:?}");
    }
}

/// A chain keeps the order of two lanes too, and two lanes do not keep that of one.
#[test]
fn a_chain_keeps_every_order_and_two_lanes_not_that_of_one() {
    let (o, lens) = sample();
    let chain: Vec<_> = (0..6).map(|i| (i, i + 1)).collect();
    assert!(kept(&chain, &lens, &o) && kept(&chain, &lens, &LaneOrder::one_lane(4)));
    assert!(!kept(&EDGES, &lens, &LaneOrder::one_lane(4)));
}

/// An edge that goes back, one to the call itself and one that names no call are refused, whatever
/// else is there.
#[test]
fn an_edge_that_goes_to_no_later_call_is_refused() {
    let (o, lens) = sample();
    for bad in [(3, 1), (4, 4), (6, 7), (0, u64::MAX)] {
        assert!(!kept(&[&EDGES[..], &[bad]].concat(), &lens, &o), "{bad:?}");
    }
}
