//! What the drafter of Qwen3.6 starts from, written by hand from the kernel's source
//! (`images/qwen36.cu`, `q_mtp_in`) and from vLLM's drafter (`qwen3_5_mtp.py`,
//! `Qwen3_5MultiTokenPredictor.forward`): the tokens' rows of the table, normalized; the hidden
//! rows, normalized; `torch.cat` of the two.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod hand;

use coral_kernel_h100::binaries::code::MTP_IN_BF16;
use coral_kernel_h100::contracts::rows::draft_input::mtp_in_fc;
use coral_kernel_h100::contracts::rows::feed_token::feed;
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::*;
use coral_plan_schema::kernel::*;
use hand::*;
use OpModeWire::Compute;
use StepsWire::All;
use VarWire::Dim;

const WIDTH: i64 = 2048;
const VOCAB: i64 = 248_320;

/// The operations of the drafter's graph, in its order.
const OPS: [(&str, &[u64]); 4] = [
    ("coral/lookup", &[1, 248_320, 2048]),
    ("coral/rms-norm-plus-one", &[1, 2048, 1, 1_000_000, 0]),
    ("coral/concat", &[1, 2048, 2048]),
    ("coral/matmul", &[1, 2048, 4096, 0]),
];

/// The buffers in the order of the text.
const TOK: u64 = 0;
const TABLE: u64 = 1;
const W_WORD: u64 = 2;
const H: u64 = 3;
const W_H: u64 = 4;
const W: u64 = 5;
const D: u64 = 6;
const JOINED: u64 = 7;

/// The contract at a class of `rows` rows, with the numbers of a plan, and its buffers: each name
/// with its bytes.
fn at(rows: usize) -> (ContractWire, Vec<(&'static str, Option<u64>)>) {
    let policy = policy(&OPS);
    // The graph's nodes: 1 the word, 2 the table, 3 its norm's weight, 4 the hidden row, 5 its
    // norm's weight, 6 the projection's. 100 to 104 are made here.
    let ops: [Op; 5] = [
        (0, Compute, All, &[1, 2], 2048),
        (1, Compute, All, &[100, 3], 2048),
        (1, Compute, All, &[4, 5], 2048),
        (2, Compute, All, &[101, 102], 4096),
        (3, Compute, All, &[103, 6], 2048),
    ];
    let need = need(
        &policy,
        &ops,
        BatchBucketWire {
            requests: 32,
            tokens: rows as u64,
        },
    );
    let variant = mtp_in_fc::variant(0, ROWS, rows).expect("a row");
    let (names, bytes) = (
        variant.buffers().expect("its buffers"),
        variant.bytes().expect("their bytes"),
    );
    let of = |b| bytes.iter().find(|x| x.0 == b).and_then(|x| x.1);
    (
        filled!(mtp_in_fc::variant(0, ROWS, rows), &need),
        names.iter().map(|b| (b.1, of(b.0))).collect(),
    )
}

/// Every row of a class has a block, and every argument is what the source reads: one word and one
/// hidden row a lane. The word's norm takes the word's weight and the hidden row's the other; the
/// two buffers have one form, so only a list by name tells them apart.
#[test]
fn the_kernel_gets_one_word_and_one_hidden_row_a_lane() {
    for rows in [1, 2, 8, 32, 128] {
        let (contract, buffers) = at(rows);
        let n = rows as i64;
        let sizes = [
            ("tok", 4 * n),
            ("table", 2 * VOCAB * WIDTH),
            ("w_word", 2 * WIDTH),
            ("h", 2 * n * WIDTH),
            ("w_h", 2 * WIDTH),
            ("w", 2 * WIDTH * 2 * WIDTH),
            ("d", 2 * n * WIDTH),
            ("joined", 2 * n * 2 * WIDTH),
        ];
        assert_eq!(
            buffers[..sizes.len()],
            sizes.map(|(name, bytes)| (name, Some(bytes as u64)))
        );
        let [event, _] = &contract.events[..] else {
            panic!("two events")
        };
        let [launch] = &event.launches[..] else {
            panic!("one launch")
        };
        assert_eq!(
            (&launch.grid[..], &launch.block[..]),
            (&[n, 1, 1].map(number)[..], &[256, 1, 1].map(number)[..])
        );
        let want = [
            ("tag_id", long(0)),
            ("tag_decl", long(0)),
            ("tag_launch", long(0)),
            ("tag_parts", long(0)),
            ("ids", pointer(TOK, 0)),
            ("pos_p", pointer(TOK, 0)),
            ("table", pointer(TABLE, 0)),
            ("hsrc", pointer(H, 0)),
            ("sel", ArgWire::Null),
            ("we", pointer(W_WORD, 0)),
            ("wh", pointer(W_H, 0)),
            ("cat", pointer(JOINED, 0)),
            ("hidden", long(WIDTH)),
            ("ring", long(1)),
            ("T", long(1)),
            ("Tsrc", long(1)),
            ("eps", int(i64::from(1e-6f32.to_bits()))),
        ];
        let given: Vec<_> = MTP_IN_BF16
            .params
            .iter()
            .map(|p| p.name)
            .zip(launch.args.iter().cloned())
            .collect();
        assert_eq!(given, want);
    }
}

/// The kernel tests no token and has a block for every row of the class, the ones past the live
/// rows too: each token is one of the vocabulary, dead or live.
#[test]
fn every_word_of_the_class_is_one_of_the_vocabulary() {
    for rows in [1, 32, 128] {
        let (contract, _) = at(rows);
        let tok = |by| (by, word(TOK, WordKindWire::I32, sum(0, &[(1, Dim(0))])));
        let every_row =
            |facts: [AffineWire; 2]| facts.map(|fact| all(&[size(rows as i64)], &[], fact));
        for fact in every_row([with(size(0), &[tok(1)]), with(size(VOCAB - 1), &[tok(-1)])]) {
            assert!(
                contract.events[0].int_pre.contains(&fact),
                "{rows} rows: {:?}",
                contract.events[0].int_pre
            );
        }
    }
}

/// A pass that goes on from the token of the pass before takes it from the fed token: the second
/// text of Qwen3.6 there says of every row what the drafter's kernel asks, and is the first text
/// but for that.
#[test]
fn the_fed_word_gives_what_the_drafter_asks_of_every_row() {
    let asked: Vec<_> = {
        let (contract, _) = at(32);
        let every_row = |a: &&AssertWire| matches!(a, AssertWire::AllHold { bounds, .. } if bounds[..] == [size(32)]);
        contract.events[0]
            .int_pre
            .iter()
            .filter(every_row)
            .cloned()
            .collect()
    };
    assert_eq!(asked.len(), 2);
    let said = |nth| {
        feed::variant(nth, ROWS, 32, PREV, 32)
            .and_then(|row| row.contract())
            .expect("a contract")
    };
    let (live_rows, mut every_row) = (said(2), said(3));
    // The words are buffer 4 of the one and buffer 0 of the other.
    let there: Vec<_> = asked.iter().map(|a| at_buffer(a, 4)).collect();
    let post = &mut every_row.events[0].int_post;
    assert!(there.iter().all(|a| post.contains(a)), "{post:?}");
    assert!(there
        .iter()
        .all(|a| !live_rows.events[0].int_post.contains(a)));
    post.retain(|a| !there.contains(a));
    assert_eq!(every_row, live_rows);
}

/// `fact`, which speaks of one word a point, of buffer `b`.
fn at_buffer(fact: &AssertWire, b: u64) -> AssertWire {
    let mut fact = fact.clone();
    if let AssertWire::AllHold { conclusion, .. } = &mut fact {
        for (_, word) in &mut conclusion.words {
            word.buffer.0 = b;
        }
    }
    fact
}

/// The five operations in the order of the graph, each on what the graph gives it, and the one
/// result, the projection of the joined row: the word's half first.
#[test]
fn the_result_projects_the_word_and_the_hidden_row_each_normalized() {
    let (contract, _) = at(32);
    // An input by its buffer, the first byte of its row and the values of it. The table is one
    // operand, whole, for every row.
    let input = |n: u64| {
        let v = &contract.inputs[n as usize].view;
        let [cell] = &v.cells[..] else {
            panic!("one cell a value")
        };
        (
            cell.buffer.0,
            cell.offset.linear.constant,
            v.bounds[2].constant,
        )
    };
    let of = |arg: &OperandWire| match arg {
        OperandWire::Input(n) => format!("{:?}", input(*n)),
        OperandWire::Body(n) => format!("node {n}"),
        OperandWire::Carry { .. } | OperandWire::Extended { .. } => panic!("{arg:?}"),
    };
    let said: Vec<_> = contract
        .body
        .iter()
        .map(|n| {
            (
                OPS[n.op as usize].0,
                n.args.iter().map(of).collect::<Vec<_>>().join(" "),
                n.len.linear.constant,
            )
        })
        .collect();
    let want = [
        (
            "coral/lookup",
            format!("{:?} {:?}", (TOK, 0, 1), (TABLE, 0, VOCAB * WIDTH)),
            WIDTH,
        ),
        (
            "coral/rms-norm-plus-one",
            format!("node 0 {:?}", (W_WORD, 0, WIDTH)),
            WIDTH,
        ),
        (
            "coral/rms-norm-plus-one",
            format!("{:?} {:?}", (H, 0, WIDTH), (W_H, 0, WIDTH)),
            WIDTH,
        ),
        ("coral/concat", "node 1 node 2".to_string(), 2 * WIDTH),
        (
            "coral/matmul",
            format!("node 3 {:?}", (W, 0, 2 * WIDTH * WIDTH)),
            WIDTH,
        ),
    ];
    assert_eq!(said, want);
    let [out] = &contract.outputs[..] else {
        panic!("one result")
    };
    assert_eq!(out.source, OperandWire::Body(4));
    assert_eq!(
        out.view,
        rows_of(D, &live(ROWS), WIDTH, 2 * WIDTH, (2, BF16), true)
    );
    // The first kernel writes the rows past the live ones too, and nothing else.
    let written = rows_of(JOINED, &size(32), 2 * WIDTH, 2 * 2 * WIDTH, (2, BF16), true);
    assert_eq!(contract.events[0].writes, [written]);
}

/// **The product waits for the first launch** and reads the joined row that it wrote, whole and for
/// every captured row.
#[test]
fn the_product_reads_what_the_start_wrote() {
    for rows in [8, 32, 512] {
        let (contract, _) = at(rows);
        let [start, into] = &contract.events[..] else {
            panic!("two events")
        };
        assert_eq!(into.preds, [0]);
        let whole = |written| {
            let all = size(rows as i64);
            rows_of(JOINED, &all, 2 * WIDTH, 2 * 2 * WIDTH, (2, BF16), written)
        };
        assert_eq!(start.writes, [whole(true)]);
        let joined: Vec<_> = into
            .reads
            .iter()
            .filter(|v| v.cells[0].buffer.0 == JOINED)
            .cloned()
            .collect();
        assert_eq!(joined, [whole(false)]);
    }
}
