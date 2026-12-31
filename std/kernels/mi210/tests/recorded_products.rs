//! **The library products' contracts against launches that were recorded**: each hipBLASLt launch
//! of the Llama 3.1 8B plan on one GPU, and of the head on two, at each class and on each rank
//! (`data/matmul_launch_words.tsv`). The contract's row takes the same build at that number of rows
//! and gives it the same grid, the same block and, slot by slot, the same words; and what it says
//! of each buffer ends where the recorded buffer ends.
//!
//! One thing differs by design. The recorded server passed one workspace that was large enough for
//! every product; a contract passes what its build needs, and nothing where it needs none.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use common::build;
use common::recorded::{names, recorded, unlike, Given, Recorded, Said, Word};
use coral_kernel_mi210::contracts::products::matmul::{matmul1, matmul2, matmul3};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};

const WORDS: &str = include_str!("data/matmul_launch_words.tsv");

/// A row of a contract at some number of rows: the contract, its build, and the bytes of its
/// buffers x, w, d and the workspace.
struct Made {
    contract: ContractWire,
    build: &'static str,
    bytes: Vec<u64>,
}

macro_rules! made {
    ($row:expr) => {{
        let row = $row.expect("a row of the contract takes this many rows");
        let bytes = row
            .bytes()
            .expect("its buffers")
            .into_iter()
            .map(|b| b.1.expect("a buffer of a known size"))
            .collect();
        let [build] = row.entries().expect("its build")[..] else {
            panic!("one launch")
        };
        Made {
            contract: row.contract().expect("its contract"),
            build,
            bytes,
        }
    }};
}

/// The rows of the contracts that serve `product` (`tp1_qkv`): the head has one for every row and
/// one for the gathered rows, which launch the same.
fn rows_of(product: &str, rows: usize) -> Vec<Made> {
    let (n, m) = (ParamIxWire(0), ParamIxWire(1));
    let one = |nth| made!(matmul1::variant(nth, n, rows, m));
    match product {
        "tp1_o" => vec![one(0)],
        "tp1_down" => vec![one(1)],
        "tp1_head" => vec![one(2), one(3)],
        "tp2_head" => vec![one(4), one(5)],
        "tp1_gate_up" => vec![made!(matmul2::variant(0, n, rows))],
        "tp1_qkv" => vec![made!(matmul3::variant(0, n, rows))],
        _ => panic!("no such product: {product}"),
    }
}

/// One past the last byte that `v` shows, over its captured rows.
fn end(v: &ViewWire) -> i64 {
    let last = |t: &(i64, VarWire)| match t {
        (by, VarWire::Dim(d)) => by * (v.bounds[*d as usize].constant - 1),
        other => panic!("{other:?} in a footprint"),
    };
    let of = |c: &CellWire| {
        c.offset.linear.constant
            + c.offset.linear.terms.iter().map(last).sum::<i64>()
            + c.width as i64
    };
    v.cells.iter().map(of).max().expect("a cell")
}

/// What of a recorded launch the contracts do not give, `change` made to each of them first.
fn wrong(of: &Recorded, change: fn(&mut ContractWire)) -> Vec<String> {
    let (workspace, weight) = (of.number("workspace_max"), of.number("weight_bytes"));
    let Given { grid, block, words } = of.given("args_after_weight");
    let [x, d, Word::Number(rows), Word::Buffer { bytes: room, .. }, Word::Number(_)] = &words[..]
    else {
        panic!("{}: x, d, the rows, the workspace and its size", of.line)
    };
    let [x, d] = [x, d].map(|w| {
        if let Word::Buffer { bytes, .. } = w {
            *bytes as u64
        } else {
            panic!("a buffer: {w:?}")
        }
    });
    assert!(
        workspace as i64 <= *room,
        "{}: the server's workspace was large enough",
        of.line
    );
    let (product, _) = of
        .field("entry")
        .strip_prefix("lt_l31_")
        .and_then(|n| n.split_once("_m"))
        .expect("an entry's name");
    // The contract's buffers are x, the weight, d and the workspace, each passed whole.
    let whole = |buffer, bytes| Said::Buffer {
        buffer,
        from: 0,
        bytes,
    };
    let words = vec![
        whole(1, weight),
        whole(0, x),
        whole(2, d),
        Said::Number {
            value: *rows,
            width: 4,
        },
        if workspace == 0 {
            Said::Null
        } else {
            whole(3, workspace)
        },
        Said::Number {
            value: workspace as i64,
            width: 8,
        },
    ];
    let want = Given { grid, block, words };
    let mut out = vec![];
    for mut made in rows_of(product, *rows as usize) {
        change(&mut made.contract);
        if made.build != of.field("entry") {
            out.push(format!("the build {}", made.build));
        }
        let [event] = &made.contract.events[..] else {
            panic!("one event")
        };
        let [launch] = &event.launches[..] else {
            panic!("one launch")
        };
        let bytes = |b: BufferIxWire| {
            made.bytes
                .get(b.0 as usize)
                .map(|n| Some(*n))
                .ok_or(format!("no buffer {}", b.0))
        };
        out.extend(unlike(
            build(made.build),
            launch,
            &bytes,
            &want,
            |_, said, word| said == *word,
        ));
        // Every buffer of the launch is shown to its last byte, and a written workspace is read
        // back.
        let reach = |views: &[ViewWire], b: u64| {
            views
                .iter()
                .filter(|v| v.cells[0].buffer.0 == b)
                .map(end)
                .max()
                .map_or(0, |n| n as u64)
        };
        let shown = [
            reach(&event.reads, 0),
            reach(&event.reads, 1),
            reach(&event.writes, 2),
            reach(&event.reads, 3),
            reach(&event.writes, 3),
        ];
        if shown != [x, weight, d, workspace, workspace] {
            out.push(format!("the views end at {shown:?}"));
        }
    }
    out
}

/// 71 launches of the one-GPU plans and 42 of the two-GPU plans' head on two ranks.
#[test]
fn every_recorded_launch_is_the_contracts() {
    let lines = recorded(WORDS);
    assert_eq!(lines.len(), 71 + 42);
    for of in lines {
        assert_eq!(wrong(&of, |_| ()), Vec::<String>::new(), "{}", of.line);
    }
}

/// The rows of the contracts that a recorded launch is asked of: a head's are two, and a mistake
/// has to be found in each.
fn asked(of: &Recorded) -> usize {
    if of.field("entry").contains("_head_") {
        2
    } else {
        1
    }
}

/// Planted, each a mistake that compiles: the weight exchanged with x and with the rows, a launch
/// of one row, no workspace said, a wider grid. Each is named by its slot in every launch, a
/// missing workspace in every one that needs it.
#[test]
fn a_changed_launch_is_seen() {
    fn args(c: &mut ContractWire) -> &mut Vec<ArgWire> {
        &mut c.events[0].launches[0].args
    }
    fn is(constant: i64, width: u64) -> ArgWire {
        let linear = LinearWire {
            constant,
            terms: vec![],
            stride_terms: vec![],
        };
        ArgWire::Scalar {
            value: AffineWire {
                linear,
                words: vec![],
            },
            width,
        }
    }
    /// A change, what it is found at, and whether a recorded launch cannot show it.
    type Planted = (
        fn(&mut ContractWire),
        &'static [&'static str],
        fn(&Recorded) -> bool,
    );
    let changes: [Planted; 5] = [
        (|c| args(c).swap(0, 1), &["weight", "x"], |_| false),
        (|c| args(c).swap(0, 3), &["weight", "rows"], |_| false),
        (
            |c| args(c)[3] = is(1, 4),
            &["rows"],
            |of| of.given("args_after_weight").words[2] == Word::Number(1),
        ),
        (
            |c| {
                args(c)[4] = ArgWire::Null;
                args(c)[5] = is(0, 8);
            },
            &["workspace", "workspace_bytes"],
            |of| of.number("workspace_max") == 0,
        ),
        (
            |c| c.events[0].launches[0].grid[0].linear.constant += 1,
            &["grid"],
            |_| false,
        ),
    ];
    for (change, at, blind) in changes {
        let mut seen = 0;
        for of in recorded(WORDS) {
            let found = wrong(&of, change);
            let found = names(&found);
            let want = if blind(&of) {
                vec![]
            } else {
                at.repeat(asked(&of))
            };
            assert_eq!(found, want, "{at:?}: {}", of.line);
            seen += usize::from(!found.is_empty());
        }
        assert!(seen > 0, "{at:?} is seen nowhere");
    }
}

/// Planted: the live rows where the build takes its number of rows. The slot is refused by its
/// name.
#[test]
fn a_live_row_count_is_refused() {
    fn live(c: &mut ContractWire) {
        if let ArgWire::Scalar { value, .. } = &mut c.events[0].launches[0].args[3] {
            value.linear.terms.push((1, VarWire::Param(ParamIxWire(0))));
        }
    }
    for of in recorded(WORDS) {
        let found = wrong(&of, live);
        assert!(
            found.len() == asked(&of) && found.iter().all(|w| w.contains("slot rows: no constant")),
            "{}: {found:?}",
            of.line
        );
    }
}
