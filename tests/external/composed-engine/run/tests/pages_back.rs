//! **A scheduler from outside learns at once which pages are free.** It removes a request and asks
//! for the number of free pages, with no other call between.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_server_worker::wire::{RequestSlot, ServerEndReason, StoreIdWire};
use coral_server_worker::BatchExecutor;
use external_composed_engine::claims::ask;
use external_composed_engine_run::paged::{cases, session};
use external_composed_engine_run::request;

const STORE: StoreIdWire = StoreIdWire(0);

/// Ten requests one after another, each with two pages: none runs, and each leaves. Without the
/// pages of those before, the pool would be short.
#[test]
fn a_request_that_is_removed_has_given_its_pages_back() {
    let (mut session, rows) = session();
    let mut active = session
        .new_active_requests(1, 1, 1, rows)
        .expect("request slots");
    let all = session.free_page_count(STORE).expect("a store of pages");
    assert!(all >= 2, "{all} pages");
    for case in cases().iter().cycle().take(10) {
        let (answer, let_in) = ask(&mut session, request(case));
        let _stream = answer.expect("there is room").expect("it is let in");
        let root = let_in.requests.first().expect("a root").root;
        let name = session.request_of(root).expect("the root's request");
        let slot: RequestSlot = session
            .try_admit_request(&mut active, root, 1)
            .expect("the slot is free");
        assert_eq!(
            session.try_allocate_pages(&mut active, slot, &[STORE], (2, 2)),
            Some(2)
        );
        assert_eq!(session.free_page_count(STORE), Some(all - 2));
        session.end_request(name, ServerEndReason::Cancelled);
        assert!(session.remove_request(&mut active, slot));
        assert_eq!(session.free_page_count(STORE), Some(all));
    }
    assert!(session.close().is_ok());
}
