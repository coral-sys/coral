//! **The teardown of `teardown.rs` on four fake GPUs** (compiled only with
//! `--cfg coral_fake_driver`): with work on the way, and with a collective that hangs.
//!
//! A program of its own, since a process has one band table: that of four ranks here, that of two
//! there.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use two_ranks::{a_hung_collective_on, alone, clean, session, the_teardown, within, GRAPHS};

mod support;
#[path = "support/two_ranks.rs"]
mod two_ranks;

/// GPU 1 of four stands still in a collective.
#[test]
fn a_hung_collective_of_four_ends_and_its_memory_goes_after_it() {
    let _alone = alone();
    a_hung_collective_on::<4>();
}

/// Four GPUs with work on the way close as two do.
#[test]
fn four_gpus_close_with_work_on_the_way() {
    let _alone = alone();
    let c = within("a clean close of four", || {
        session([GRAPHS; 4]).work().closed(the_teardown)
    });
    assert_eq!((c.got, &c.given_up[..]), (Ok(()), &[false; 4][..]));
    assert_eq!(clean(4, &c.calls, &c.graphs, &c.memory), Ok(()));
}
