//! What the store refuses, each by its name, one field or one record away from what it takes. A
//! test run of the checked driver, through Coral's own trait.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_runtime_table_checks::store_driver::StoreDriver;
use external_state::store::{RingRefusal, RingRow, RingStore};

/// Step `at + 1` of the one request in unit 0, whose steps are numbered from 1 on.
fn row(at: usize) -> RingRow {
    let number = |back: usize| (at >= back).then(|| (at - back) as u64 + 1);
    RingRow {
        unit: 0,
        at,
        near: number(1),
        far: number(3),
        write: number(0),
    }
}

/// Gives the store record `record`, if the store takes it.
fn give(store: &mut RingStore, rows: Option<RingRow>, record: u64) -> Result<(), RingRefusal> {
    match rows.and_then(|r| store.why(&r)) {
        Some(no) => Err(no),
        None => {
            store.submit(&rows, record);
            store.complete_records_below(record + 1);
            Ok(())
        }
    }
}

/// A store after the first `steps` steps, of which `left_out` was never written: its record says
/// that it touches no store, which Coral lets any record say.
fn after(steps: usize, left_out: Option<usize>) -> RingStore {
    let mut store = RingStore::new(2);
    for at in 0..steps {
        let rows = (left_out != Some(at)).then(|| row(at));
        assert_eq!(
            give(&mut store, rows, at as u64 + 1),
            Ok(()),
            "step at place {at}"
        );
    }
    store
}

/// What the store says to `row` behind `steps` steps.
fn said(steps: usize, row: RingRow) -> Result<(), RingRefusal> {
    give(&mut after(steps, None), Some(row), steps as u64 + 1)
}

/// The step at place 9 reads those at 8 and 6, in cells 0 and 2, after two rounds of the ring. One
/// that names the step at place 4, or at 2, reads what was written over.
#[test]
fn a_stale_read_is_refused() {
    assert_eq!(said(9, row(9)), Ok(()));
    let old_near = RingRow {
        near: row(5).near,
        ..row(9)
    };
    assert_eq!(
        said(9, old_near),
        Err(RingRefusal::Stale {
            cell: 0,
            wanted: 5,
            held: 9
        })
    );
    let old_far = RingRow {
        far: row(5).far,
        ..row(9)
    };
    assert_eq!(
        said(9, old_far),
        Err(RingRefusal::Stale {
            cell: 2,
            wanted: 3,
            held: 7
        })
    );
}

/// A step that says nothing of its own value.
#[test]
fn a_step_that_writes_nothing_is_refused() {
    assert_eq!(said(9, row(9)), Ok(()));
    assert_eq!(
        said(
            9,
            RingRow {
                write: None,
                ..row(9)
            }
        ),
        Err(RingRefusal::MissingWrite)
    );
}

/// A step whose value was never written, found by the step that reads it. In the first round of the
/// ring its cell is empty. In the second the value of four steps before is there still, and a
/// kernel would take it for the right one. The twin beside it is the same with the step written.
#[test]
fn a_write_that_is_missing_is_found_by_its_reader() {
    for (steps, left_out, why) in [
        // The step at place 3 reads that at place 2 as the one before.
        (3, 2, RingRefusal::Empty { cell: 2, wanted: 3 }),
        // The step at place 7 reads that at place 6, whose cell has the step at place 2.
        (
            7,
            6,
            RingRefusal::Stale {
                cell: 2,
                wanted: 7,
                held: 3,
            },
        ),
    ] {
        let next = steps as u64 + 1;
        assert_eq!(
            give(&mut after(steps, None), Some(row(steps)), next),
            Ok(())
        );
        assert_eq!(
            give(&mut after(steps, Some(left_out)), Some(row(steps)), next),
            Err(why)
        );
    }
}

/// A new request at the place of an ended one, whose last record was number 5. While that one may
/// still run the place is refused, and once `complete_records_below` has passed it the same row is
/// taken.
#[test]
fn a_place_is_given_again_only_when_its_last_record_has_ended() {
    let new = RingRow {
        unit: 0,
        at: 0,
        near: None,
        far: None,
        write: Some(6),
    };
    let mut store = after(4, None);
    assert_eq!(store.why(&row(4)), None);
    store.submit(&Some(row(4)), 5);
    // Record 5 is on its way: all below it have ended.
    assert_eq!(store.why(&new), Some(RingRefusal::StillRunning));
    // The request itself may go on behind it.
    assert_eq!(store.why(&row(5)), None);
    store.complete_records_below(6);
    assert_eq!(give(&mut store, Some(new), 6), Ok(()));
}

/// A request's row in another request's unit, and the other refusals, each one field away from the
/// row that is taken.
#[test]
fn every_other_refusal_has_its_name() {
    let mut store = after(5, None);
    let other = RingRow {
        unit: 1,
        at: 0,
        near: None,
        far: None,
        write: Some(6),
    };
    assert_eq!(give(&mut store, Some(other), 6), Ok(()));
    let next = RingRow {
        write: Some(7),
        ..row(5)
    };
    for (row, why) in [
        (
            RingRow { unit: 1, ..next },
            RingRefusal::Stale {
                cell: 0,
                wanted: 5,
                held: 6,
            },
        ),
        (RingRow { unit: 2, ..next }, RingRefusal::NoUnit),
        (RingRow { near: None, ..next }, RingRefusal::WrongAges),
        (
            RingRow {
                write: Some(6),
                ..next
            },
            RingRefusal::StepNotNew,
        ),
    ] {
        assert_eq!(give(&mut store, Some(row), 7), Err(why));
    }
    assert_eq!(give(&mut store, Some(next), 7), Ok(()));
}
