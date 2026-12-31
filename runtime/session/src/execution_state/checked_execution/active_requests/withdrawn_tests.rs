//! Tests of page ends that are withdrawn after an invalidation.
use super::*;

#[test]
fn after_an_invalidation_no_page_waits_and_the_request_goes_on() {
    let step = |slot| StepName {
        session: 1,
        slot,
        generation: 7,
    };
    let end = |request_slot, len, slot| PageEnd {
        request_slot,
        len,
        step: step(slot),
    };
    let mut x = ActiveRequest::nobody();
    (x.step, x.own, x.open) = (step(12), false, vec![step(20)]);
    let mut waits = Some(vec![
        end(3, 16, 5),
        end(4, 16, 6),
        end(3, 32, 12),
        end(3, 48, 20),
    ]);
    let mut owed = vec![];
    withdraw_page_ends(&mut waits, 3, &mut x, &mut owed);
    let left = waits
        .iter()
        .flatten()
        .map(|e| (e.request_slot, e.step.slot))
        .collect::<Vec<_>>();
    assert_eq!(
        left,
        [(4, 6), (3, 20)],
        "another request's page, and one of the row that is on its way"
    );
    assert_eq!(owed.iter().map(|n| n.slot).collect::<Vec<_>>(), [5]);
    assert!(
        x.own,
        "the step that it stands on is let go by itself, once the next one is there"
    );
}
