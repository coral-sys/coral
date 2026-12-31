//! Tests of request slots that a copy still holds.
use super::*;
use coral_graph_ir::ids::NodeIx;

/// The links of a rule of tokens, on edge 0.
pub(super) fn token_links() -> Links {
    Links {
        across: 0,
        within: 0,
        kept: vec![],
        input_edge: 0,
        input_node: NodeIx(0),
        input_first: true,
        input_stage: 1,
        first_stage: 1,
        stage: 1,
        fed: true,
        feed: None,
        output: NodeIx(5),
        leaves: vec![],
        load_edge: 0,
        load_stage: 0,
        aux_input_kinds: vec![],
    }
}

/// Two request slots, and a request with a prompt of 40 tokens at each that comes.
fn two() -> ServedActiveRequests<()> {
    let links = token_links();
    ServedActiveRequests::new(1, 2, 2, follows(&[0], &links), &links, 16, (1_000, 64))
        .expect("active requests")
}

fn admit(s: &mut ServedActiveRequests<()>, number: u64) -> Option<u16> {
    let who = ReqName { session: 1, number };
    s.admit(
        ActiveRequest {
            who,
            ..ActiveRequest::nobody()
        },
        &mut (0..40).collect(),
        60,
        0,
    )
}

/// **A request slot that a copy brings pages for is not reassigned before that copy is over**,
/// though its client left and no record names it. The other request slot is reassigned at once.
#[test]
fn the_request_slot_of_one_who_left_waits_for_its_copy() {
    let mut s = two();
    let step = StepName {
        session: 1,
        slot: 5,
        generation: 0,
    };
    let (a, b) = (
        admit(&mut s, 1).expect("a request slot"),
        admit(&mut s, 2).expect("the other"),
    );
    assert!(s.resume_after_cached_prefix(a, step, 32));
    s.held_by_a_copy(a);
    assert_eq!(admit(&mut s, 3), None, "both are taken");
    assert!(s.leaves(a) && s.leaves(b));
    assert_eq!(
        (s.take_left(), s.take_abandoned_held_slots()),
        (vec![b], vec![a]),
        "the pages of one alone go back"
    );
    assert!(s.take_abandoned_held_slots().is_empty(), "told once");
    assert_eq!(
        (admit(&mut s, 3), admit(&mut s, 4)),
        (Some(b), None),
        "the copy runs, and nobody gets its request slot"
    );
    s.copy_over(a);
    assert_eq!((s.take_left(), admit(&mut s, 4)), (vec![a], Some(a)));
}

/// **A copy that is over leaves no request marked as given up**: if the client left and the list
/// was not taken before that end, the next request in that slot is not mistaken for the one that
/// left.
#[test]
fn after_the_end_nobody_is_told_of_a_cancelled_request() {
    let mut s = two();
    let (a, _b) = (
        admit(&mut s, 1).expect("a request slot"),
        admit(&mut s, 2).expect("the other"),
    );
    assert!(s.resume_after_cached_prefix(
        a,
        StepName {
            session: 1,
            slot: 5,
            generation: 0
        },
        32
    ));
    s.held_by_a_copy(a);
    assert!(s.leaves(a));
    s.copy_over(a);
    assert_eq!(admit(&mut s, 3), Some(a));
    assert!(
        s.take_abandoned_held_slots().is_empty(),
        "the new one goes on"
    );
}

/// If the request is still there when its copy ends, its request slot is like any other.
#[test]
fn after_its_copy_a_request_slot_is_as_any_other() {
    let mut s = two();
    let a = admit(&mut s, 1).expect("a request slot");
    assert!(s.resume_after_cached_prefix(
        a,
        StepName {
            session: 1,
            slot: 5,
            generation: 0
        },
        32
    ));
    s.held_by_a_copy(a);
    s.copy_over(a);
    assert!(s.take_left().is_empty() && s.leaves(a));
    assert_eq!(
        (s.take_left(), s.take_abandoned_held_slots()),
        (vec![a], vec![])
    );
}
