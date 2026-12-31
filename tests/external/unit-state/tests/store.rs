//! The store by hand, without a session. A test run; the proofs are in `src/store.rs`.
#![allow(
    clippy::expect_used,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::store_driver::{
    RequestAndLastStep, RequestStore, StoreCons, StoreDriver, StoresWithHistories,
};
use external_unit_state::store::{UnitActions, UnitStore};
use vstd::prelude::Ghost;

/// What the store does for a record whose rows are of the requests `of`, each with its last step.
/// The rows run one step each, from number `first` on. `None`: it cannot serve them.
fn asked(d: &UnitStore, of: &[(u64, Option<u64>)], first: usize) -> Option<UnitActions> {
    let requests = of.iter().enumerate().map(|(b, (_, last))| BatchEntry {
        first: first + b,
        count: 1,
        old: usize::from(last.is_some()),
        gives: OutputSteps::last(1, true),
        way: None,
        chain: Ghost::assume_new(),
    });
    let batch = Batch {
        requests: requests.collect(),
        load: Ghost::assume_new(),
        held: Ghost::assume_new(),
    };
    let whose: Vec<_> = of
        .iter()
        .map(|&(request, last)| RequestAndLastStep { request, last })
        .collect();
    d.actions(&batch, &whose, 1)
}

/// The units that the rows are told.
fn units(x: &UnitActions) -> Vec<usize> {
    let (reads, writes, _) = UnitStore::words(x);
    assert_eq!(reads.iter().map(|r| r.from).collect::<Vec<_>>(), writes);
    writes
}

/// A store with two places, and requests 70 and 71 in them. Record 1 ran steps 10 and 11.
fn two() -> (UnitStore, Vec<usize>) {
    let mut d = UnitStore::new(3);
    d.enter(70);
    d.enter(71);
    assert!(!d.has_room(), "two places");
    let x = asked(&d, &[(70, None), (71, None)], 10).expect("served");
    d.submit(&x, 1);
    let u = units(&x);
    assert!(u[0] > 0 && u[1] > 0 && u[0] != u[1]);
    (d, u)
}

/// Each request goes on in its own unit, in whatever order the rows stand.
#[test]
fn each_row_has_its_requests_unit() {
    let (mut d, u) = two();
    d.complete_records_below(2);
    let x = asked(&d, &[(71, Some(11)), (70, Some(10))], 12).expect("served");
    assert_eq!(units(&x), [u[1], u[0]]);
}

/// **The value of another request**: request 70 may not go on from the step of 71.
#[test]
fn the_step_of_another_request_is_refused() {
    let (mut d, _) = two();
    d.complete_records_below(2);
    assert!(asked(&d, &[(70, Some(11))], 12).is_none());
}

/// **A stale value**: request 70 has run step 12, and may not go on from step 10.
#[test]
fn an_older_step_of_the_request_is_refused() {
    let (mut d, _) = two();
    let x = asked(&d, &[(70, Some(10))], 12).expect("served");
    d.submit(&x, 2);
    assert!(asked(&d, &[(70, Some(10))], 13).is_none());
    assert!(asked(&d, &[(70, Some(12))], 13).is_some());
}

/// **The unit of a request that has left waits for its last record.** No proof of Coral's asks this
/// of a store: the session runs its records in order. Only this test does.
#[test]
fn a_unit_waits_for_the_last_record_of_who_left() {
    let (mut d, u) = two();
    d.leave(70);
    assert!(!d.has_room(), "record 1 may still run");
    d.complete_records_below(1);
    assert!(!d.has_room(), "record 1 has not ended");
    d.complete_records_below(2);
    assert!(d.has_room());
    d.enter(72);
    let x = asked(&d, &[(72, None)], 12).expect("served");
    assert_eq!(units(&x), [u[0]]);
    let (reads, _, _) = UnitStore::words(&x);
    assert!(!reads[0].has, "the step of who left is not the new owner's");
    assert!(asked(&d, &[(70, Some(10))], 12).is_none(), "it has left");
}

/// A request that comes back to its beginning under its old number writes over what it left.
#[test]
fn a_request_without_a_step_begins_its_unit_anew() {
    let (mut d, u) = two();
    d.complete_records_below(2);
    let x = asked(&d, &[(70, None)], 12).expect("served");
    assert_eq!(units(&x), [u[0]]);
    d.submit(&x, 2);
    assert!(asked(&d, &[(70, Some(12))], 13).is_some());
}

/// One request twice in a record is not served, nor is a plan that keeps two states a request.
#[test]
fn a_request_twice_in_a_record_is_not_served() {
    let (d, _) = two();
    assert!(asked(&d, &[(70, Some(10)), (70, Some(10))], 12).is_none());
}

/// Two such stores in Coral's list, with one place in the second. Plan 1 has the second store
/// alone, and plan 2 is not listed.
fn list() -> StoresWithHistories<StoreCons<UnitStore, StoreCons<UnitStore, ()>>> {
    let stores = StoreCons {
        first: UnitStore::new(3),
        rest: StoreCons {
            first: UnitStore::new(2),
            rest: (),
        },
    };
    let plans = Ragged::from_rows(&[&[Some(1), Some(1)], &[None, Some(1)]]);
    StoresWithHistories::new(stores, plans, Ghost::assume_new())
}

/// The batch of one step of request 70, its first.
fn first_step() -> (Batch, Vec<RequestAndLastStep>) {
    let batch = Batch {
        requests: vec![BatchEntry {
            first: 5,
            count: 1,
            old: 0,
            gives: OutputSteps::last(1, true),
            way: None,
            chain: Ghost::assume_new(),
        }],
        load: Ghost::assume_new(),
        held: Ghost::assume_new(),
    };
    let whose = vec![RequestAndLastStep {
        request: 70,
        last: None,
    }];
    (batch, whose)
}

#[test]
fn a_request_comes_into_every_store_or_into_none() {
    let mut all = list();
    assert_eq!(
        all.places(),
        Some((1, 1)),
        "the second store holds the fewest"
    );
    assert!(all.has_room());
    all.enter(70);
    assert!(!all.has_room(), "the second store is full");
    all.leave(70);
    assert!(all.has_room(), "one place again");
    all.enter(71);
    assert!(!all.has_room());
    let (batch, whose) = first_step();
    assert!(
        all.actions(&batch, &whose, 0).is_none(),
        "70 is gone from both"
    );
}

/// A store that the plan does not have gets no row, so it keeps what it has.
#[test]
fn a_store_that_the_plan_does_not_have_gets_no_row() {
    let mut all = list();
    all.enter(70);
    let (batch, whose) = first_step();
    let rows = |plan: usize| {
        let x = all
            .actions(&batch, &whose, plan)
            .expect("the request has its place");
        (units(&x.first).len(), units(&x.rest.first).len())
    };
    assert_eq!([rows(0), rows(1), rows(2)], [(1, 1), (0, 1), (0, 0)]);
}
