//! **The launch digests that an open collective library gives are those of the reviewed table**
//! (compiled only with `--cfg coral_fake_driver`): the library is the fake RCCL under the pinned
//! RCCL's digest, opened as a server's is, and what it says of itself goes into each digest.
//! `std/kernels/mi210/src/launch_digests.rs` is what the plans launch by, so another byte in one of
//! them refuses every plan for two GPUs.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]
use coral_backend_hip::rccl::{RCCL_BFLOAT16, RCCL_INT32};
use coral_backend_gpu::device::comm::CollSettings;
use coral_backend_gpu::table::coll_digest;
use coral_fake_driver::fake_collectives_for;
use coral_driver_ffi::gpu::CollOp;
use coral_kernel_mi210::declared::table_digest_of;
use coral_device_mi210::pins::{BANDS, BANDS_TREE};

/// The SHA-256 of `librccl.so.1`, as RCCL's manifests name it.
const RCCL: &str = "807affd27507b36ef46be64d523c9e27af9f8582bfb2b52f025403d8c5c17fe4";

/// The process has one list of variables, and a startup demands its own values of those that are
/// set: each test opens with none set, and no other beside it.
fn none_set() -> std::sync::MutexGuard<'static, ()> {
    static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let alone = ALONE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    unset();
    alone
}

/// Forgets the variables in which two band tables differ.
fn unset() {
    ["CORAL_COLL_BANDS", "NCCL_ALGO"]
        .into_iter()
        .for_each(|name| std::env::remove_var(name));
}

/// **The table that a group is opened under is the one that its launches name**: the same call has
/// another digest under each, and pins with a table that nobody reviewed open no library.
#[test]
fn a_library_opened_under_another_table_has_other_digests() {
    let _alone = none_set();
    let of = |bands: &str| {
        unset();
        let c = fake_collectives_for(2, bands, [7; 32])?;
        let said = c
            .settings()
            .env
            .iter()
            .find(|(name, _)| name == "CORAL_COLL_BANDS")
            .and_then(|(_, v)| v.clone());
        assert_eq!(
            said.as_deref(),
            Some(bands),
            "the library says the table that it was opened under"
        );
        Ok::<_, String>(coll_digest(
            c.library_set_digest(),
            CollOp::AllReduceSum,
            RCCL_BFLOAT16,
            c.settings(),
        ))
    };
    let (ring, tree) = (
        of(BANDS).expect("reviewed"),
        of(BANDS_TREE).expect("reviewed"),
    );
    assert!(ring.is_some() && tree.is_some() && ring != tree);
    let planted = BANDS_TREE.replace("344064", "344065");
    let why = of(&planted).expect_err("nobody reviewed it");
    assert!(why.contains("NoTable") && why.contains("344065"), "{why}");
}

#[test]
fn an_open_librarys_collectives_have_the_digests_that_the_plans_launch_by() {
    let mut pin = [0; 32];
    for (i, b) in pin.iter_mut().enumerate() {
        *b = u8::from_str_radix(&RCCL[2 * i..2 * i + 2], 16).expect("hex");
    }
    let _alone = none_set();
    let calls = [
        (
            BANDS,
            "rccl_all_reduce_sum_h4096_bf16",
            CollOp::AllReduceSum,
            RCCL_BFLOAT16,
        ),
        (
            BANDS,
            "rccl_all_gather_w2_vh64128_bf16",
            CollOp::AllGather,
            RCCL_BFLOAT16,
        ),
        (
            BANDS,
            "rccl_broadcast_h1_i32",
            CollOp::Broadcast { root: 0 },
            RCCL_INT32,
        ),
        (
            BANDS_TREE,
            "rccl_tree_all_reduce_sum_h4096_bf16",
            CollOp::AllReduceSum,
            RCCL_BFLOAT16,
        ),
        (
            BANDS_TREE,
            "rccl_tree_all_gather_w2_vh64128_bf16",
            CollOp::AllGather,
            RCCL_BFLOAT16,
        ),
        (
            BANDS_TREE,
            "rccl_tree_all_gather_w2_vh2_i32",
            CollOp::AllGather,
            RCCL_INT32,
        ),
    ];
    for (bands, entry, op, dtype) in calls {
        unset();
        let c = fake_collectives_for(2, bands, pin).expect("the fake RCCL under RCCL's pin");
        let want = table_digest_of(entry);
        assert!(want.is_some(), "{entry} is in the table");
        assert_eq!(
            coll_digest(c.library_set_digest(), op, dtype, c.settings()),
            want,
            "{entry}"
        );
        // Controls: one value of the list is another, and another library's file.
        let mut other: CollSettings = c.settings().clone();
        other.env[0].1 = Some("x".into());
        assert_ne!(
            coll_digest(c.library_set_digest(), op, dtype, &other),
            want,
            "{entry}: another list"
        );
        let zero = fake_collectives_for(2, bands, [0; 32])
            .expect("the fake RCCL")
            .library_set_digest();
        assert_ne!(
            coll_digest(zero, op, dtype, c.settings()),
            want,
            "{entry}: another file"
        );
    }
}
