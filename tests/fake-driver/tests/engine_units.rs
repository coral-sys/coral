//! **A step on the first and on the last unit of the store of states**
//! (`graph_order/engine/handed.rs`), over the engine's own list of units, without a session and
//! without a GPU: those who hand the units round are the rows of its records, and the unit that
//! each has is the one that the list gave it.
//!
//! The list keeps its last free unit, unit 1, while a request slot is empty, so keeping states
//! alone never reaches it. Where somebody else sits on a wanted unit, or a state stays there, the
//! answer is no.
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]
use coral_memory_pools::units::RecurrentStatePool;
use handed::{next_units, UnitsByRequestSlot};

#[path = "graph_order/engine/handed.rs"]
mod handed;

/// How often those who hand the units round may step, as `heads.rs` has it.
const TURNS: usize = 8;

/// A list of units with its request slots: by request slot the last step of the request there, 0
/// before the first one.
struct Listed {
    units: RecurrentStatePool,
    active_requests: Vec<Option<u64>>,
    /// The last step of all. A record has the number of its first one, so each is after all before
    /// it.
    now: u64,
}

impl Listed {
    /// `apart` units are kept for the steps of a record that may not count, as a plan with draft
    /// tokens has them.
    fn new(units: usize, request_slots: usize, apart: usize) -> Self {
        Listed {
            units: RecurrentStatePool::new(units, request_slots, 1, apart),
            active_requests: vec![None; request_slots],
            now: 0,
        }
    }

    /// The units of the next `n` who get a request slot and run a step, all of whom leave again.
    fn next(&mut self, n: usize) -> Vec<u64> {
        let mut all: Vec<usize> = (0..n)
            .map(|i| self.admit(i).expect("a unit is free"))
            .collect();
        let on = self.step(&mut all).expect("a step");
        all.into_iter()
            .rev()
            .for_each(|q| self.leaves(q).expect("he sits"));
        on
    }
}

impl UnitsByRequestSlot for Listed {
    type One = usize;

    fn admit(&mut self, _: usize) -> Result<usize, String> {
        let q = self
            .active_requests
            .iter()
            .position(Option::is_none)
            .ok_or("no request slot is empty")?;
        if !self.units.try_allocate(q) {
            return Err("no unit is free".into());
        }
        self.active_requests[q] = Some(0);
        Ok(q)
    }

    fn step(&mut self, all: &mut [usize]) -> Result<Vec<u64>, String> {
        let record = self.now + 1;
        let mut on = vec![];
        for q in all.iter() {
            self.now += 1;
            on.push(self.units.launch(*q, self.now, record).write_unit as u64);
            self.active_requests[*q] = Some(self.now);
        }
        self.units.finish_invocations_in_units(record);
        Ok(on)
    }

    fn stays(&mut self, q: &usize) -> bool {
        self.units
            .offer_last_state(*q, self.active_requests[*q].expect("he sits"))
            .is_some()
    }

    fn leaves(&mut self, q: usize) -> Result<(), String> {
        self.active_requests[q].take().ok_or("nobody sits there")?;
        self.units.end(q);
        Ok(())
    }
}

/// The store of Qwen3.6 on one H100: 113 units with unit 0, which is nobody's; the program's
/// session has a request slot for two sets of 32 requests and two more.
const SERVED: (usize, usize, usize) = (113, 66, 32);

/// The next ones who get a request slot are on the wanted units, in their order: with request slots
/// that stay empty and with none, for both ends at once and for each alone, and once more behind
/// it.
#[test]
fn the_next_request_has_the_first_and_the_last_unit() {
    for (units, request_slots, most) in [
        SERVED,
        (113, 33, 32),
        (113, 32, 32),
        (40, 34, 16),
        (17, 34, 16),
        (18, 34, 16),
    ] {
        let mut s = Listed::new(units, request_slots, 0);
        let last = units as u64 - 1;
        for want in [
            vec![1, last],
            vec![1],
            vec![last],
            vec![last, 1],
            vec![1, last],
        ] {
            assert_eq!(
                next_units(&mut s, (most, TURNS), &want),
                Ok(true),
                "{units} units, {request_slots} request slots: {want:?}"
            );
            assert_eq!(s.units.free_units(), units - 1, "all have left");
            assert_eq!(
                s.next(want.len()),
                want,
                "{units} units, {request_slots} request slots"
            );
        }
    }
}

/// **The fault that this is for**: while a request slot is empty no state may stay on the last free
/// unit, and that is unit 1. So those who have a request slot never come to it, however often they
/// step.
#[test]
fn states_that_stay_never_reach_the_first_unit_while_a_request_slot_is_free() {
    let (units, request_slots, most) = SERVED;
    let mut s = Listed::new(units, request_slots, 0);
    let mut all: Vec<usize> = (0..most)
        .map(|n| s.admit(n).expect("a unit is free"))
        .collect();
    let mut seen = vec![];
    for _ in 0..TURNS {
        seen.extend(s.step(&mut all).expect("a step"));
        all.iter().for_each(|q| {
            s.stays(q);
        });
    }
    assert_eq!(
        (seen.iter().min(), seen.iter().max()),
        (Some(&2), Some(&112))
    );
    assert_eq!(s.units.free_units(), 1);
    let mut one = [s.admit(most).expect("the unit that is kept for him")];
    assert_eq!(s.step(&mut one), Ok(vec![1]));
}

/// Where somebody sits on a wanted unit the answer is no, and so it is where a state stays there
/// for others: never yes with another unit. All who came have left, and with that unit free again
/// it is yes.
#[test]
fn a_unit_that_somebody_has_is_not_promised() {
    let (units, request_slots, most) = SERVED;
    for wanted in [1, 112] {
        for stays in [false, true] {
            let mut s = Listed::new(units, request_slots, 0);
            assert_eq!(next_units(&mut s, (most, TURNS), &[wanted]), Ok(true));
            let mut him = [s.admit(0).expect("a unit is free")];
            assert_eq!(s.step(&mut him), Ok(vec![wanted]));
            let step = s.active_requests[him[0]].expect("he sits");
            if stays {
                // A page of the prefix cache leads to it, and he leaves.
                assert!(s.stays(&him[0]));
                s.units.claim_state_for_cache(step);
                s.leaves(him[0]).expect("he sits");
            }
            let free = s.units.free_units();
            assert_eq!(free, units - 2);
            assert_eq!(
                next_units(&mut s, (most, TURNS), &[1, 112]),
                Ok(false),
                "{wanted}, a state that stays: {stays}"
            );
            assert_eq!(s.units.free_units(), free, "all have left");
            if stays {
                s.units.withdraw_state(step);
            } else {
                s.leaves(him[0]).expect("he sits");
            }
            assert_eq!(next_units(&mut s, (most, TURNS), &[1, 112]), Ok(true));
            assert_eq!(s.next(2), [1, 112]);
        }
    }
}

/// A plan with draft tokens keeps units apart for its steps, and nobody who sits down gets the last
/// of those: the answer is no, and not a wrong unit.
#[test]
fn units_that_are_kept_apart_do_not_come() {
    let (units, request_slots, most) = SERVED;
    let mut s = Listed::new(units, request_slots, 32);
    assert_eq!(next_units(&mut s, (most, TURNS), &[1, 112]), Ok(false));
    assert_eq!(next_units(&mut s, (most, TURNS), &[112]), Ok(true));
    assert_eq!(s.next(1), [112]);
}
