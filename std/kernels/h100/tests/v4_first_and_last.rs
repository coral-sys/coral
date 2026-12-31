//! DeepSeek-V4-Flash's small units that no other test names: the copy of a row that one GPU alone
//! puts where several would add, the last norm, and the copy of a draft token to every GPU.
//! Launches, bytes and values are written here by hand from `v4_copies.cu`, `fi_norm_nf.cu` and
//! NCCL's `ncclAllGather`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#[path = "hand/given.rs"]
mod given;
mod hand;

use coral_kernel_h100::contracts::rows::{
    collective::draft_token_join, norm::norm_by_width, shared_add::sum_of_one,
};
use coral_plan_schema::data::*;
use given::{given, Given};
use hand::*;

/// From one row to the most that the table takes.
const SIZES: [usize; 5] = [1, 6, 512, 2_048, 8_192];

/// Launch `rank` of `good` with one argument changed is another launch.
fn each_is_named(good: &Given, rank: usize, faults: &[(&str, ArgWire)]) {
    for (name, arg) in faults {
        let mut bad = good.clone();
        let at = bad.builds[0]
            .params
            .iter()
            .position(|p| p.name == *name)
            .expect("a slot of the build");
        bad.contract.events[0].launches[rank].args[at] = arg.clone();
        assert_ne!(bad.launches(), good.launches(), "{name}");
    }
}

#[test]
fn a_sum_of_one_part_is_one_copy_of_each_row() {
    for rows in SIZES {
        let of = given!(sum_of_one, 0, rows).expect("a contract");
        assert_eq!(
            of.launches(),
            [format!(
                "v4_copies_bf16 [{rows}, 1, 1] after []: x=a copies=y width=4096 count=1"
            )]
        );
        assert_eq!(of.touches(0), [vec!["a"], vec!["y"]]);
        let all = (rows * 4096 * 2) as i64;
        assert_eq!(
            [of.bytes(0, false, "a"), of.bytes(0, true, "y")],
            [[0, all, all]; 2]
        );
        assert_eq!(of.values(), ["y = coral/add[4096 1 0](a)"]);
    }
    let good = given!(sum_of_one, 0, 8).expect("a contract");
    // Four copies as at the model's start; the two buffers exchanged; half of a row.
    let faults = [
        ("count", int(4)),
        ("x", pointer(good.buffer("y"), 0)),
        ("width", int(2048)),
    ];
    each_is_named(&good, 0, &faults);
}

#[test]
fn the_last_norm_takes_its_width_and_the_whole_factor() {
    for rows in SIZES {
        let of = given!(norm_by_width, 0, rows).expect("a contract");
        // `weight_bias` is 0, which a launch's line leaves out: the stored weight is the whole
        // factor.
        let launch = format!(
            "fi_rmsnorm_bf16_v8 [{rows}, 1, 1] after []: input=x weight=w output=y err=err d=4096 stride_input=4096 stride_output=4096 eps={}",
            1e-6f32.to_bits()
        );
        assert_eq!(of.launches(), [launch]);
        let all = (rows * 4096 * 2) as i64;
        assert_eq!(
            [of.bytes(0, false, "x"), of.bytes(0, true, "y")],
            [[0, all, all]; 2]
        );
        // Each row reads the whole weight, the same 8,192 bytes.
        assert_eq!(of.bytes(0, false, "w"), [0, 8192, all]);
        assert_eq!(of.bytes(0, true, "err"), [0, 4, 4]);
        assert_eq!(
            of.values(),
            ["y = coral/rms-norm[1 4096 1 1000000 0](x, w)"]
        );
    }
    let good = given!(norm_by_width, 0, 8).expect("a contract");
    // The factor 1 more than the weight, as Qwen's norm has it; the weight read as the rows;
    // another epsilon; rows half as far apart.
    let faults = [
        ("weight_bias", int(1f32.to_bits().into())),
        ("input", pointer(good.buffer("w"), 0)),
        ("eps", int(1e-5f32.to_bits().into())),
        ("stride_input", int(2048)),
    ];
    each_is_named(&good, 0, &faults);
}

/// A word of 8 bytes goes as two numbers of 4. Each GPU sends its own list, and what a plan gets on
/// each is GPU 0's, in the first of four blocks.
#[test]
fn a_draft_token_of_gpu_0_is_copied_to_every_gpu() {
    for rows in SIZES {
        let of = given!(draft_token_join, 0, rows).expect("a contract");
        assert_eq!(of.ranks, 4);
        let one = |q| format!("{q}: send=send@{q} recv=recv@{q} count={}", 2 * rows);
        let calls = [0, 1, 2, 3].map(one).join(" / ");
        assert_eq!(
            of.launches(),
            [format!(
                "nccl_all_gather_w4_vh2_i32 [1, 1, 1] after []: {calls}"
            )]
        );
        let all = (8 * rows) as i64;
        for q in 0..4 {
            assert_eq!(of.bytes(0, false, &format!("send@{q}")), [0, all, all]);
            assert_eq!(
                of.bytes(0, true, &format!("recv@{q}")),
                [0, 4 * all, 4 * all]
            );
        }
        assert_eq!(
            of.values(),
            [0, 1, 2, 3].map(|q| format!("recv@{q} = send@0"))
        );
        // Nothing is said of the words themselves: the kernel that takes one holds it against the
        // vocabulary.
        assert!(!of.asks(0).iter().any(|f| f.contains("WordWire")));
    }
    let good = given!(draft_token_join, 0, 8).expect("a contract");
    // On GPU 1: a word as one number, a list of another GPU, and the second block for the first.
    let faults = [
        ("count", long(8)),
        ("send", pointer(good.buffer("send@0"), 0)),
        ("recv", pointer(good.buffer("recv@1"), 64)),
    ];
    each_is_named(&good, 1, &faults);
}
