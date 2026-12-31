//! **`collective_digests.rs` for NCCL** (compiled only with `--cfg coral_fake_driver`): the fake
//! NCCL under the pinned NCCL's digest gives its collectives the launch digests of the reviewed
//! table `std/kernels/h100/src/launch_digests.rs`. A process of its own: RCCL and NCCL read
//! variables of the same names.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]
use coral_backend_gpu::table::coll_digest;
use coral_fake_driver::fake_nccl_collectives;
use coral_driver_ffi::gpu::CollOp;
use coral_kernel_h100::declared::table_digest_of;
use coral_device_h100::pins::NCCL;

/// NCCL's codes of a 32-bit word and of a bfloat16.
const INT32: i32 = 2;
const BFLOAT16: i32 = 9;

#[test]
fn an_open_nccls_collectives_have_the_digests_that_the_plans_launch_by() {
    let c = fake_nccl_collectives(NCCL, None).expect("the fake NCCL under NCCL's pin");
    let calls = [
        (
            "nccl_all_reduce_sum_h4096_bf16",
            CollOp::AllReduceSum,
            BFLOAT16,
        ),
        (
            "nccl_all_gather_w2_vh64128_bf16",
            CollOp::AllGather,
            BFLOAT16,
        ),
        (
            "nccl_broadcast_h1_i32",
            CollOp::Broadcast { root: 0 },
            INT32,
        ),
    ];
    for (entry, op, dtype) in calls {
        let want = table_digest_of(entry);
        assert!(want.is_some(), "{entry} is in the table");
        assert_eq!(
            coll_digest(c.library_set_digest(), op, dtype, c.settings()),
            want,
            "{entry}"
        );
        // Controls: one value of the list is another, and another library's file.
        let mut other = c.settings().clone();
        other.env[0].1 = Some("x".into());
        assert_ne!(
            coll_digest(c.library_set_digest(), op, dtype, &other),
            want,
            "{entry}: another list"
        );
        assert_ne!(
            coll_digest([0; 32], op, dtype, c.settings()),
            want,
            "{entry}: another file"
        );
    }
}
