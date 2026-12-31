//! The norms of rows of 2,048 values with epsilon 1 / 1,000,000: each row of the
//! contracts against numbers written here by hand, from the model's configuration and the kernel's
//! source. 9 rows are captured, so that the last program of each kernel is not full.
#![allow(clippy::expect_used, reason = "test helpers fail the test loudly")]
mod hand;

use coral_kernel_h100::contracts::rows::{add_norm::add_norm_split, norm::norm};
use coral_plan_schema::data::*;
use hand::ROWS;

/// What a row says: its build, its operations with their words, the bytes of its buffers in order,
/// the blocks of its launch, and the launch's words of 4 bytes behind the buffers.
#[derive(Debug, PartialEq)]
struct Said {
    build: String,
    ops: Vec<(&'static str, Vec<Option<u64>>)>,
    bytes: Vec<Option<u64>>,
    blocks: i64,
    buffers: Vec<u64>,
    words: Vec<i64>,
}

macro_rules! said {
    ($row:expr) => {{
        let row = $row.expect("a row");
        let contract = row.contract().expect("its contract");
        let launch = &contract.events[0].launches[0];
        let buffer = |a: &ArgWire| {
            if let ArgWire::Ptr { buffer, .. } = a {
                Some(buffer.0)
            } else {
                None
            }
        };
        let word = |a: &ArgWire| {
            if let ArgWire::Scalar { value, width: 4 } = a {
                Some(value.linear.constant)
            } else {
                None
            }
        };
        let said = Said {
            build: row.entries().expect("its builds").join(" "),
            ops: row
                .ops()
                .expect("its operations")
                .into_iter()
                .map(|(_, op, words, _)| (op, words))
                .collect(),
            bytes: row
                .bytes()
                .expect("its buffers")
                .into_iter()
                .map(|(_, bytes, _)| bytes)
                .collect(),
            blocks: launch.grid[0].linear.constant,
            buffers: launch.args.iter().filter_map(buffer).collect(),
            words: launch.args.iter().filter_map(word).collect(),
        };
        (said, contract)
    }};
}

fn words(of: &[u64]) -> Vec<Option<u64>> {
    of.iter().copied().map(Some).collect()
}

#[test]
fn a_whole_row_is_normed_with_its_own_epsilon() {
    let (said, _) = said!(norm::variant(1, ROWS, 9));
    let want = Said {
        build: "ind_7f95a79b_sm90".into(),
        ops: vec![("coral/rms-norm", words(&[1, 2048, 1, 1_000_000, 0]))],
        bytes: words(&[9 * 2048 * 2, 2048 * 2, 9 * 2048 * 2]),
        // Two rows a program.
        blocks: 5,
        buffers: vec![0, 1, 2],
        words: vec![9, 2048],
    };
    assert_eq!(said, want);
}

/// The norm is taken of the sum before it is rounded, so the add stands twice: once under the norm,
/// once as the stored sum.
#[test]
fn the_sum_and_its_norm_are_both_stored() {
    let (said, contract) = said!(add_norm_split::variant(1, ROWS, 9));
    let row = Some(9 * 2048 * 2);
    let want = Said {
        build: "ind_d10fad7b_sm90".into(),
        ops: vec![
            ("coral/add", words(&[2048, 2, 0])),
            ("coral/rms-norm", words(&[1, 2048, 1, 1_000_000, 0])),
        ],
        bytes: vec![row, row, Some(2048 * 2), row, row],
        blocks: 5,
        buffers: vec![0, 1, 2, 3, 4],
        words: vec![9, 2048],
    };
    assert_eq!(said, want);
    assert_eq!(
        contract.body.iter().map(|n| n.op).collect::<Vec<_>>(),
        [0, 1, 0]
    );
    assert_eq!(contract.body[1].args[0], OperandWire::Body(0));
    assert_eq!(
        contract
            .outputs
            .iter()
            .map(|o| o.source.clone())
            .collect::<Vec<_>>(),
        [1, 2].map(OperandWire::Body)
    );
}
