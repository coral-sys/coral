//! **What NCCL is asked by its binding, call by call** (`support/coll_play.rs`; compiled only with
//! `--cfg coral_fake_driver`), on two pretend H100s.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]

use coral_fake_driver::{fake_cuda_device, fake_nccl_collectives};

#[path = "support/coll_play.rs"]
mod coll_play;

#[test]
fn nccl_is_asked_what_the_play_says() {
    let gpus = [0, 1].map(|d| fake_cuda_device(d, None).expect("a pretend H100"));
    coll_play::play(
        &fake_nccl_collectives([7; 32], None).expect("the fake NCCL"),
        gpus,
    );
}
