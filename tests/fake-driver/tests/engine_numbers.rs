//! **The numbers of a step are the server's own** (tests/graph_order/engine/numbers.rs): its rows,
//! requests and outputs, and of each GPU that works on its own rows how many it has.
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]

#[path = "graph_order/engine/numbers.rs"]
mod numbers;

use coral_plan_units::key_forms::{EdgeCount, KeyParts};
use numbers::of_step;

const NONE: u64 = u64::MAX;

/// The names of a plan with the rows at 1 and the outputs at 3, whose GPUs' own counts are `own`.
fn names(own: (u64, u64)) -> KeyParts {
    let unused = EdgeCount {
        edge: NONE,
        count: NONE,
    };
    KeyParts {
        token_count_param: 1,
        picks: 3,
        load: NONE,
        chain: NONE,
        back: unused,
        past: unused,
        feed: NONE,
        prev: 4,
        value: NONE,
        per_gpu_counts: own,
    }
}

/// The parameters of DeepSeek-V4's plan for 32 requests and 512 rows: pages, rows, requests,
/// outputs, what a GPU holds, three stores' pages, and four GPUs' own rows.
const V4: [(i64, i64); 12] = [
    (35_840, 35_840),
    (1, 512),
    (1, 32),
    (0, 32),
    (0, 32),
    (7, 7),
    (8, 8),
    (9, 9),
    (0, 128),
    (0, 128),
    (0, 128),
    (0, 128),
];

#[test]
fn each_gpu_has_its_own_rows_of_a_step() {
    let own = |taken: &[i64]| {
        let ints = of_step(&names((8, 4)), &V4, taken, taken.len(), None).expect("the numbers");
        let rows: i64 = taken.iter().sum();
        assert_eq!(
            ints[..5],
            [35_840, rows, taken.len() as i64, taken.len() as i64, 0]
        );
        assert_eq!(ints[5..8], [7, 8, 9]);
        assert_eq!(
            ints[8..].iter().sum::<i64>(),
            rows,
            "every row is some GPU's"
        );
        ints[8..].to_vec()
    };
    assert_eq!(own(&[16; 32]), [128; 4], "a full step");
    assert_eq!(own(&[100, 199, 1]), [128, 128, 44, 0]);
    assert_eq!(own(&[128]), [128, 0, 0, 0]);
    assert_eq!(own(&[1]), [1, 0, 0, 0]);
}

/// A number with several values that nobody names is refused, and none is taken for 0: so the four
/// counts are where the plan's names do not have them.
#[test]
fn a_number_without_a_name_is_refused() {
    let without = of_step(&names((NONE, 0)), &V4, &[16; 32], 32, None);
    assert!(without.unwrap_err().contains("Unnamed(8)"));
    let two = of_step(&names((8, 2)), &V4, &[16; 32], 32, None);
    assert!(two.unwrap_err().contains("Unnamed(10)"));
}

/// A plan whose GPUs all work on every row has no such number, and one that takes a unit of a
/// request beside its counts gets it.
#[test]
fn a_plan_without_them_has_its_counts_alone() {
    let plain = &V4[..8];
    let ints = of_step(&names((NONE, 0)), plain, &[1; 32], 32, None).expect("the numbers");
    assert_eq!(ints, [35_840, 32, 32, 32, 0, 7, 8, 9]);
    let with = [plain, &[(0, 63)]].concat();
    let ints = of_step(&names((NONE, 0)), &with, &[300, 1], 2, Some((8, 41))).expect("the numbers");
    assert_eq!(ints, [35_840, 301, 2, 2, 0, 7, 8, 9, 41]);
    assert!(of_step(&names((NONE, 0)), &with, &[300, 1], 2, None).is_err());
}
