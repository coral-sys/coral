use super::*;
use std::collections::VecDeque;

/// Numbers that look random, the same in every run.
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % n
    }
}

/// The ring beside a plain list, over many records, at each depth: the same records in the same
/// order, a request slot is over exactly when no record on its way has a row of it, and no list
/// grows.
#[test]
fn the_ring_is_a_plain_list() {
    for depth in 1..=3usize {
        let (request_slots, most) = (12u16, 8usize);
        let mut dice = Dice(depth as u64);
        let mut ring = UnfinishedInvocations::new(depth, most, request_slots);
        let mut plain: VecDeque<(u64, u32, Vec<LaunchedBatchedRequest>)> = VecDeque::new();
        let mut requests: Vec<LaunchedBatchedRequest> = Vec::with_capacity(most);
        let mut next = 1;
        let mut turned = (0, 0);
        for _ in 0..20_000 {
            assert_eq!(ring.is_full(), plain.len() == depth);
            assert_eq!(ring.count(), plain.len());
            if !ring.is_full() && dice.below(2) == 0 {
                let (mut out, from) = (0, dice.below(u64::from(request_slots)));
                for i in 0..dice.below(most as u64 + 1) {
                    let gives = u32::from(dice.below(3) > 0);
                    let request_slot = ((from + i) % u64::from(request_slots)) as u16;
                    requests.push(LaunchedBatchedRequest {
                        request_slot,
                        batch_index: i as u16,
                        old: dice.below(100) as u32,
                        steps: 1,
                        gives,
                        out,
                    });
                    out += gives;
                }
                let plan = dice.below(9) as u32;
                plain.push_back((next, plan, requests.clone()));
                ring.push_launched_record(next, plan, &mut requests);
                assert!(
                    requests.is_empty() && requests.capacity() >= most,
                    "the list that comes back has room for the next record"
                );
                next += 1 + dice.below(3);
                turned.0 += 1;
            } else if let Some((record, plan, of)) = plain.pop_front() {
                let f = ring.oldest_flight();
                assert_eq!((f.record, f.plan, &f.requests), (record, plan, &of));
                assert!(f.requests.capacity() >= most);
                ring.over();
                turned.1 += 1;
            }
            for s in 0..request_slots {
                let there = plain
                    .iter()
                    .any(|(_, _, of)| of.iter().any(|w| w.request_slot == s));
                assert_eq!(ring.is_over(s), !there, "request slot {s}");
            }
        }
        assert!(turned.0 > 5_000 && turned.1 > 5_000, "{turned:?}");
    }
}
