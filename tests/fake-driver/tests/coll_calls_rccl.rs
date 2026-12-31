//! **What RCCL is asked by its binding, call by call** (`support/coll_play.rs`; compiled only with
//! `--cfg coral_fake_driver`), on two pretend MI210s.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]

use coral_fake_driver::{fake_collectives, fake_device_beside};

#[path = "support/coll_play.rs"]
mod coll_play;

#[test]
fn rccl_is_asked_what_the_play_says() {
    let gpus = [0, 1].map(|d| fake_device_beside(d, |_| {}).expect("a pretend MI210"));
    coll_play::play(&fake_collectives().expect("the fake RCCL"), gpus);
}
