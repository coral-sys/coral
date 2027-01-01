//! Tests of the steps that wait for a token in a request slot.
use super::super::held_by_copies_tests::token_links;
use super::*;

fn step(slot: u64) -> StepName {
    StepName {
        session: 1,
        slot,
        generation: 0,
    }
}

fn slots(steps: &[StepName]) -> Vec<u64> {
    steps.iter().map(|n| n.slot).collect()
}

/// A table with one request, for whose slot the steps `1 ..= waiting` wait. Those with an odd
/// number are the slot's own. Nothing is in flight.
fn with_waiting(waiting: u64) -> (Box<ActiveRequestTable<()>>, u16) {
    let links = token_links();
    let mut all =
        ServedActiveRequests::new(2, 2, 2, follows(&[0], &links), &links, 16, (1_000, 64))
            .expect("active requests");
    let who = ReqName {
        session: 1,
        number: 1,
    };
    let s = all
        .admit(
            ActiveRequest {
                who,
                step: step(100),
                own: true,
                unread: (1..=waiting)
                    .map(|n| KeptStep {
                        step: step(n),
                        own: n % 2 == 1,
                    })
                    .collect(),
                ..ActiveRequest::nobody()
            },
            &mut (0..40).collect(),
            60,
            0,
        )
        .expect("a request slot");
    (all.out().expect("the table"), s)
}

/// **The list of the steps that wait may be one longer than the steps under way, and no longer.**
#[test]
fn one_step_more_than_those_under_way_may_wait() {
    for (waiting, too_long) in [(0, false), (1, false), (2, true), (9, true)] {
        let (all, s) = with_waiting(waiting);
        assert_eq!(all.waits_too_long(s), too_long, "{waiting} wait");
    }
}

/// **A request that loses its text goes on**: it stands on the same step, its waiting steps are let
/// go, each one that was its own once, and the loss is counted.
#[test]
fn a_request_that_loses_its_text_stays_on_its_step() {
    let (mut all, s) = with_waiting(5);
    all.loses_text(s);
    let x = &all.active_requests[s as usize];
    assert!(x.unread.is_empty() && x.text_lost);
    assert!(x.step.slot == 100 && x.own);
    assert_eq!(slots(&all.owed), [1, 3, 5]);
    assert_eq!(all.texts_lost, 1);
    assert!(!all.waits_too_long(s));
}

/// The first step that waits is let go once the next one knows its token, if it was the slot's own.
#[test]
fn the_first_that_waits_goes_when_the_next_has_learned() {
    let (mut all, s) = with_waiting(2);
    all.has_learned(s);
    assert_eq!(slots(&all.owed), [1]);
    all.has_learned(s);
    assert_eq!(slots(&all.owed), [1], "the second was not the slot's own");
    assert!(all.active_requests[s as usize].unread.is_empty());
    assert_eq!(all.texts_lost, 0);
}
