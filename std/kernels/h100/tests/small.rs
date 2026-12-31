//! The small kernels of a step (norm, add and norm, fed token, embedding, rope rows, last rows,
//! sampler, rotary, SwiGLU, KV write), each contract whole and in every class of rows: against one
//! written here by hand, from the kernel's manifest and source. Two lists of an event have no
//! order, its views and its facts; both sides are put into that of `coral_plan_schema::normal`,
//! which the card's table of kernels uses.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod hand;

use coral_kernel_h100::catalog::{by_contract, catalog_for};
use coral_kernel_h100::declared::table_digest_of;
use coral_kernel_h100::contracts::rows::{gated_act::gated_act as gated, rotary::rotary_qk};
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::kernel::*;
use coral_plan_schema::normal::normal;
use coral_plan_schema::family::KernelChoice;
use hand::sizes::{LLAMA, LLAMA_KERNELS};
use hand::*;
use std::slice::from_ref;
use AssertWire::Distinct;
use VarWire::{Dim, Param};
use WordKindWire::{I32 as Int, I64 as Long, U32 as Unsigned};

const WIDTH: i64 = 4096;
const VOCAB: i64 = 128_256;

/// The operations that these kernels compute, store or gather.
const OPS: [(&str, &[u64]); 16] = [
    ("coral/add", &[4096, 2, 0]),
    ("coral/lookup", &[1, 128_256, 4096]),
    ("coral/rms-norm", &[1, 4096, 1, 100_000, 0]),
    ("coral/sample", &[128_256]),
    ("coral/rotate", &[1, 8, 128, 0]),
    ("coral/matmul", &[1, 1024, 4096, 0]),
    ("coral/rotate", &[1, 32, 128, 0]),
    ("coral/gated-silu", &[14_336, 0]),
    ("coral/lookup", &[1, 131_072, 128]),
    ("coral/repeat-slice", &[128, 0, 64, 2]),
    ("coral/repeat-slice", &[128, 64, 64, 2]),
    ("coral/feed-word", &[128_256]),
    // One of two GPUs' half.
    ("coral/rotate", &[1, 16, 128, 0]),
    ("coral/rotate", &[1, 4, 128, 0]),
    ("coral/gated-silu", &[7168, 0]),
    ("coral/matmul", &[1, 512, 4096, 0]),
];

/// The facts of a pick table in buffer `b`: each live pick names a live row, and no two the same.
fn table_of_picks(b: u64) -> [AssertWire; 3] {
    let row = |by| (by, word(b, Int, sum(0, &[(1, Dim(0))])));
    [
        all(&[live(PICKS)], &[], with(size(0), &[row(1)])),
        all(
            &[live(PICKS)],
            &[],
            with(sum(-1, &[(1, Param(ROWS))]), &[row(-1)]),
        ),
        Distinct {
            rank: 1,
            bounds: vec![live(PICKS)],
            guards: vec![],
            value: with(size(0), &[row(1)]),
        },
    ]
}

/// One launch of `kernel`: `grid` blocks of `block` threads. The parts of the contract that follow
/// are its event's reads, writes, entry facts and exit facts, then the ports, the nodes (operation,
/// operands, width) and the outputs.
struct Hand {
    kernel: &'static str,
    grid: i64,
    block: i64,
    args: Vec<ArgWire>,
    reads: Vec<ViewWire>,
    writes: Vec<ViewWire>,
    int_pre: Vec<AssertWire>,
    int_post: Vec<AssertWire>,
    items: ParamIxWire,
    ports: Vec<ViewWire>,
    nodes: Vec<(u64, Vec<OperandWire>, i64)>,
    outputs: Vec<(ViewWire, OperandWire, Vec<AffineWire>)>,
}

impl Hand {
    fn contract(self) -> ContractWire {
        let launch = LaunchWire {
            kernel: 0,
            rank: 0,
            device: DEVICE,
            digest: table_digest_of(self.kernel).expect("in the table").to_vec(),
            grid: [self.grid, 1, 1].map(number).to_vec(),
            block: [self.block, 1, 1].map(number).to_vec(),
            peer: None,
            args: self.args,
            comm: None,
        };
        let port = |view| PortWire {
            view,
            members: number(1),
            zero: vec![],
            mirror: None,
            pin: None,
        };
        let node = |(op, args, len)| BodyNodeWire {
            op,
            args,
            len: number(len),
        };
        let output = |(view, source, live)| OutputWire {
            view,
            source,
            live,
            pin: None,
        };
        ContractWire {
            events: vec![EventWire {
                launches: vec![launch],
                preds: vec![],
                reads: self.reads,
                writes: self.writes,
                int_pre: self.int_pre,
                int_post: self.int_post,
            }],
            items: with(live(self.items), &[]),
            inputs: self.ports.into_iter().map(port).collect(),
            body: self.nodes.into_iter().map(node).collect(),
            outputs: self.outputs.into_iter().map(output).collect(),
        }
    }
}

/// The ports of these numbers, as the operands of a node.
fn given(ports: &[u64]) -> Vec<OperandWire> {
    ports.iter().copied().map(OperandWire::Input).collect()
}

// ---------------------------------------------------------------- the contracts

/// The generated kernel, `(has, src, last, leaf, tok, kept, vocab, rows, ..)`: `tok[t]` is
/// `last[src[t]]` where `has[t]` is 1, else `leaf[t]`, and 0 for a token outside the vocabulary. A
/// row that the host feeds loads entry 0. Buffers: leaf 0, the 32 kept picks 1, has 2, src 3,
/// tok 4.
fn feed(class: BatchBucketWire) -> ContractWire {
    const KEPT: i64 = 32;
    let rows = class.tokens as i64;
    let of = |b| word(b, Int, sum(0, &[(1, Dim(0))]));
    let words = |b, n: &LinearWire| rows_of(b, n, 1, 4, (4, I32), b == 4);
    let (every, some) = (size(rows), live(ROWS));
    let (fed, hosted) = (with(size(-1), &[(1, of(2))]), with(size(0), &[(-1, of(2))]));
    let (from_0, written) = (
        with(size(0), &[(1, of(3))]),
        with(sum(-1, &[(1, Param(PREV))]), &[(-1, of(3))]),
    );
    let kept = |bounds: &[LinearWire], guards: &[AffineWire]| ViewWire {
        guards: guards.to_vec(),
        ..view(1, bounds, with(size(0), &[(8, of(3))]), 8, I64, false)
    };
    // Entry 0, for each row that the host feeds: loaded, and not used.
    let unused = ViewWire {
        guards: vec![hosted.clone()],
        ..view(
            1,
            &[size(rows), size(1)],
            with(sum(0, &[(8, Dim(1))]), &[]),
            8,
            I64,
            false,
        )
    };
    let mut int_pre = [within(ROWS, 0, rows), within(PREV, 0, KEPT)].concat();
    // `has` is 0 or 1; where it is 1, `src` is an entry that the last sampler wrote; where it is 0,
    // `leaf` is a token.
    int_pre.push(all(&[size(rows)], &[], with(size(0), &[(1, of(2))])));
    int_pre.push(all(&[size(rows)], &[], with(size(1), &[(-1, of(2))])));
    int_pre.push(all(&[size(rows)], from_ref(&fed), from_0.clone()));
    int_pre.push(all(
        &[size(rows)],
        from_ref(&fed),
        with(size(KEPT - 1), &[(-1, of(3))]),
    ));
    int_pre.push(all(&[size(rows)], from_ref(&fed), written.clone()));
    int_pre.push(all(
        &[live(ROWS)],
        from_ref(&hosted),
        with(size(0), &[(1, of(0))]),
    ));
    int_pre.push(all(
        &[live(ROWS)],
        &[hosted],
        with(size(VOCAB - 1), &[(-1, of(0))]),
    ));
    // `src` is written in every row: any i32 is at least this.
    int_pre.push(all(&[size(rows)], &[], with(size(1 << 31), &[(1, of(3))])));
    let mut out = Hand {
        kernel: "ind_2e3ec014_sm90",
        grid: (rows + 2047) / 2048,
        block: 128,
        args: [2, 3, 1, 0, 4]
            .map(|b| pointer(b, 0))
            .into_iter()
            .chain([
                long(KEPT),
                long(VOCAB),
                int(rows),
                ArgWire::Null,
                ArgWire::Null,
            ])
            .collect(),
        reads: vec![
            words(0, &every),
            kept(&[size(rows)], from_ref(&fed)),
            unused,
            words(2, &every),
            words(3, &every),
        ],
        writes: vec![words(4, &every)],
        int_pre,
        int_post: vec![
            all(&[live(ROWS)], &[], with(size(0), &[(1, of(4))])),
            all(&[live(ROWS)], &[], with(size(VOCAB - 1), &[(-1, of(4))])),
        ],
        items: ROWS,
        ports: vec![
            words(0, &some),
            kept(&[live(ROWS), size(1), size(1)], &[fed, from_0, written]),
        ],
        nodes: vec![(11, given(&[0, 1]), 1)],
        outputs: vec![(words(4, &some), OperandWire::Body(0), vec![])],
    }
    .contract();
    // A row reads as many words of the step before as `has` says, one or none.
    out.inputs[1].members = with(size(0), &[(1, of(2))]);
    out
}

/// `coral_embed_gather(tok, table, out, err, rows, n, vocab)`.
fn embed(class: BatchBucketWire) -> Hand {
    let rows = class.tokens as i64;
    let tok = |n| rows_of(0, n, 1, 4, (4, I32), false);
    let out = |n| rows_of(2, n, WIDTH, 2 * WIDTH, (2, BF16), true);
    let token = |by| (by, word(0, Int, sum(0, &[(1, Dim(0))])));
    let mut int_pre = within(ROWS, 0, rows).to_vec();
    int_pre.push(all(&[live(ROWS)], &[], with(size(0), &[token(1)])));
    int_pre.push(all(&[live(ROWS)], &[], with(size(VOCAB - 1), &[token(-1)])));
    // The table is one operand, whole, for every row.
    let table = view(
        1,
        &[live(ROWS), size(1), size(VOCAB * WIDTH)],
        with(sum(0, &[(2, Dim(2))]), &[]),
        2,
        BF16,
        false,
    );
    Hand {
        kernel: "embed_gather_bf16",
        grid: rows,
        block: 256,
        args: vec![
            pointer(0, 0),
            pointer(1, 0),
            pointer(2, 0),
            pointer(3, 0),
            long(rows),
            long(WIDTH),
            long(VOCAB),
        ],
        reads: vec![
            tok(&size(rows)),
            rows_of(1, &size(VOCAB), WIDTH, 2 * WIDTH, (2, BF16), false),
            flag(3, false),
        ],
        writes: vec![out(&size(rows)), flag(3, true)],
        int_pre,
        int_post: vec![],
        items: ROWS,
        ports: vec![tok(&live(ROWS)), table],
        nodes: vec![(1, given(&[0, 1]), WIDTH)],
        outputs: vec![(out(&live(ROWS)), OperandWire::Body(0), vec![])],
    }
}

/// `coral_rope_rows_gather(positions, table, err, cos_out, sin_out, rows, half, table_rows)`: a
/// table row is 64 cosines and then 64 sines, and an output row has its half twice.
fn rope(class: BatchBucketWire) -> Hand {
    const TABLE_ROWS: i64 = 131_072;
    let rows = class.tokens as i64;
    let pos = |n| rows_of(0, n, 1, 8, (8, I64), false);
    let out = |b, n: &LinearWire| rows_of(b, n, 128, 256, (2, BF16), true);
    let position = |by| (by, word(0, Long, sum(0, &[(1, Dim(0))])));
    let mut int_pre = within(ROWS, 0, rows).to_vec();
    int_pre.push(all(&[live(ROWS)], &[], with(size(0), &[position(1)])));
    int_pre.push(all(
        &[live(ROWS)],
        &[],
        with(size(TABLE_ROWS - 1), &[position(-1)]),
    ));
    let table = view(
        1,
        &[live(ROWS), size(1), size(TABLE_ROWS * 128)],
        with(sum(0, &[(2, Dim(2))]), &[]),
        2,
        BF16,
        false,
    );
    let (every, some) = (size(rows), live(ROWS));
    Hand {
        kernel: "rope_rows_gather_bf16",
        grid: rows,
        block: 128,
        args: (0..5)
            .map(|b| pointer(b, 0))
            .chain([long(rows), long(64), long(TABLE_ROWS)])
            .collect(),
        reads: vec![
            pos(&every),
            rows_of(1, &size(TABLE_ROWS), 128, 256, (2, BF16), false),
            flag(2, false),
        ],
        writes: vec![out(3, &every), out(4, &every), flag(2, true)],
        int_pre,
        int_post: vec![],
        items: ROWS,
        ports: vec![pos(&some), table],
        nodes: vec![
            (8, given(&[0, 1]), 128),
            (9, vec![OperandWire::Body(0)], 128),
            (10, vec![OperandWire::Body(0)], 128),
        ],
        outputs: vec![
            (out(3, &some), OperandWire::Body(1), vec![]),
            (out(4, &some), OperandWire::Body(2), vec![]),
        ],
    }
}

/// The same function as the embedding's: `tok` is the pick table, `table` the step's rows, `rows`
/// the picks and `vocab` the rows.
fn head_rows(class: BatchBucketWire) -> Hand {
    let (picks, rows) = (class.requests as i64, class.tokens as i64);
    let out = |n| rows_of(2, n, WIDTH, 2 * WIDTH, (2, BF16), true);
    let row = |by| (by, word(0, Int, sum(0, &[(1, Dim(0))])));
    let at = with(sum(0, &[(2, Dim(2))]), &[row(2 * WIDTH)]);
    let picked = ViewWire {
        guards: vec![
            with(size(0), &[row(1)]),
            with(sum(-1, &[(1, Param(ROWS))]), &[row(-1)]),
        ],
        ..view(1, &[live(PICKS), size(1), size(WIDTH)], at, 2, BF16, false)
    };
    Hand {
        kernel: "head_rows_bf16",
        grid: picks,
        block: 256,
        args: vec![
            pointer(0, 0),
            pointer(1, 0),
            pointer(2, 0),
            pointer(3, 0),
            long(picks),
            long(WIDTH),
            long(rows),
        ],
        reads: vec![
            rows_of(0, &size(picks), 1, 4, (4, I32), false),
            rows_of(1, &size(rows), WIDTH, 2 * WIDTH, (2, BF16), false),
            flag(3, false),
        ],
        writes: vec![out(&size(picks)), flag(3, true)],
        int_pre: [
            &within(PICKS, 0, picks)[..],
            &within(ROWS, 0, rows),
            &table_of_picks(0),
        ]
        .concat(),
        int_post: vec![],
        items: PICKS,
        ports: vec![picked],
        nodes: vec![],
        outputs: vec![(out(&live(PICKS)), OperandWire::Input(0), vec![])],
    }
}

/// `coral_sample_bf16(logits, words, pos, out, rows, vocab)` over the picks that a table in buffer
/// 4 names, or with no table over the rows. No launch is given the table.
fn sampler(class: BatchBucketWire, table: bool) -> Hand {
    let (n, picks) = if table {
        (PICKS, class.requests as i64)
    } else {
        (ROWS, class.tokens as i64)
    };
    let ports = |n: &LinearWire| {
        vec![
            rows_of(0, n, VOCAB, 2 * VOCAB, (2, BF16), false),
            rows_of(1, n, 7, 28, (4, U32), false),
            rows_of(2, n, 1, 8, (8, I64), false),
        ]
    };
    let out = |n| rows_of(3, n, 1, 8, (8, I64), true);
    // Settings 2 and 3 are the bits of top-p and min-p: top-p over 0, neither over 1.0.
    let setting = |by, place| (by, word(1, Unsigned, sum(place, &[(7, Dim(0))])));
    let one = 0x3F80_0000;
    let mut int_pre = within(n, 0, picks).to_vec();
    int_pre.push(all(&[live(n)], &[], with(size(-1), &[setting(1, 2)])));
    int_pre.push(all(&[live(n)], &[], with(size(one), &[setting(-1, 2)])));
    int_pre.push(all(&[live(n)], &[], with(size(one), &[setting(-1, 3)])));
    if table {
        int_pre.extend(table_of_picks(4));
    }
    // A pick, or -1 for no candidate and -2 for a logit that is no finite number.
    let pick = |by| (by, word(3, Long, sum(0, &[(1, Dim(0))])));
    Hand {
        kernel: "sample_bf16",
        grid: picks,
        block: 1024,
        args: vec![
            pointer(0, 0),
            pointer(1, 0),
            pointer(2, 0),
            pointer(3, 0),
            long(picks),
            long(VOCAB),
        ],
        reads: ports(&size(picks)),
        writes: vec![out(&size(picks))],
        int_pre,
        int_post: vec![
            all(&[size(picks)], &[], with(size(2), &[pick(1)])),
            all(&[size(picks)], &[], with(size(VOCAB - 1), &[pick(-1)])),
        ],
        items: n,
        ports: ports(&live(n)),
        nodes: vec![(3, given(&[0, 1, 2]), 1)],
        outputs: vec![(out(&live(n)), OperandWire::Body(0), vec![])],
    }
}

/// The weights of a norm in buffer `b`: one row of 4,096, which every item reads.
fn norm_weights(b: u64, n: &LinearWire) -> ViewWire {
    view(
        b,
        &[n.clone(), size(1), size(WIDTH)],
        with(sum(0, &[(2, Dim(2))]), &[]),
        2,
        BF16,
        false,
    )
}

/// `triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0(in_ptr0, in_ptr1, out_ptr1, xnumel,
/// r0_numel, ..)`: rows of 4,096, a program each, and the weights.
fn norm(class: BatchBucketWire) -> Hand {
    let rows = class.tokens as i64;
    let row = |b, n: &LinearWire| rows_of(b, n, WIDTH, 2 * WIDTH, (2, BF16), b == 2);
    let (every, some) = (size(rows), live(ROWS));
    Hand {
        kernel: "ind_86034d73_sm90",
        grid: rows,
        block: 256,
        args: (0..3)
            .map(|b| pointer(b, 0))
            .chain([int(rows), int(WIDTH), ArgWire::Null, ArgWire::Null])
            .collect(),
        reads: vec![row(0, &every), norm_weights(1, &every)],
        writes: vec![row(2, &every)],
        int_pre: within(ROWS, 0, rows).to_vec(),
        int_post: vec![],
        items: ROWS,
        ports: vec![row(0, &some), norm_weights(1, &some)],
        nodes: vec![(2, given(&[0, 1]), WIDTH)],
        outputs: vec![(row(2, &some), OperandWire::Body(0), vec![])],
    }
}

/// The same name, `(in_ptr0, in_ptr1, in_ptr2, out_ptr1, out_ptr2, xnumel, r0_numel, ..)`: two rows
/// added, the weights, then the normed row and the sum. The add stands twice: the norm reads the
/// first, which nothing rounds to bf16, and the stored sum is the second.
fn add_norm(class: BatchBucketWire) -> Hand {
    let rows = class.tokens as i64;
    let row = |b, n: &LinearWire| rows_of(b, n, WIDTH, 2 * WIDTH, (2, BF16), b >= 3);
    let (every, some) = (size(rows), live(ROWS));
    Hand {
        kernel: "ind_5727e995_sm90",
        grid: rows,
        block: 256,
        args: (0..5)
            .map(|b| pointer(b, 0))
            .chain([int(rows), int(WIDTH), ArgWire::Null, ArgWire::Null])
            .collect(),
        reads: vec![row(0, &every), row(1, &every), norm_weights(2, &every)],
        writes: vec![row(3, &every), row(4, &every)],
        int_pre: within(ROWS, 0, rows).to_vec(),
        int_post: vec![],
        items: ROWS,
        ports: vec![row(0, &some), row(1, &some), norm_weights(2, &some)],
        nodes: vec![
            (0, given(&[0, 1]), WIDTH),
            (2, vec![OperandWire::Body(0), OperandWire::Input(2)], WIDTH),
            (0, given(&[0, 1]), WIDTH),
        ],
        outputs: vec![
            (row(3, &some), OperandWire::Body(1), vec![]),
            (row(4, &some), OperandWire::Body(2), vec![]),
        ],
    }
}

/// A rotary kernel: the threads of a block, the values of a program, those of a row of q and of k,
/// and both turns' places in [`OPS`].
struct Turn {
    kernel: &'static str,
    threads: i64,
    values: i64,
    q: i64,
    k: i64,
    ops: [u64; 2],
}

const TURN: Turn = Turn {
    kernel: "ind_e15bcaed_sm90",
    threads: 256,
    values: 2048,
    q: 4096,
    k: 1024,
    ops: [6, 4],
};
const HALF_TURN: Turn = Turn {
    kernel: "ind_e0025047_sm90",
    threads: 128,
    values: 1024,
    q: 2048,
    k: 512,
    ops: [12, 13],
};

/// `triton_poi_fused_3(in_ptr0, in_ptr1, in_ptr2, out_ptr1, out_ptr3, ks0, xnumel_0, xnumel_1,
/// ..)`: the fused rows of q, k and v, a row of cosines and one of sines a token, then k and q
/// turned. A program takes `values` values, those of k first.
fn rotary(class: BatchBucketWire, turn: &Turn) -> Hand {
    let &Turn {
        kernel,
        threads,
        values,
        q,
        k,
        ops,
    } = turn;
    let fused = 2 * (q + 2 * k);
    let rows = class.tokens as i64;
    let keys = |n: &LinearWire| {
        let at = with(sum(2 * q, &[(fused, Dim(0)), (2, Dim(2))]), &[]);
        view(0, &[n.clone(), size(1), size(k)], at, 2, BF16, false)
    };
    let ports = |n: &LinearWire| {
        let angles = |b| rows_of(b, n, 128, 256, (2, BF16), false);
        vec![
            rows_of(0, n, q, fused, (2, BF16), false),
            keys(n),
            angles(1),
            angles(2),
        ]
    };
    let turned = |n: &LinearWire| {
        [
            rows_of(4, n, q, 2 * q, (2, BF16), true),
            rows_of(3, n, k, 2 * k, (2, BF16), true),
        ]
    };
    let [q_out, k_out] = turned(&live(ROWS));
    let pointers = (0..5).map(|b| pointer(b, 0));
    let rest = [
        long(rows),
        int(rows * k),
        int(rows * q),
        ArgWire::Null,
        ArgWire::Null,
    ];
    Hand {
        kernel,
        grid: (rows * k + values - 1) / values + (rows * q + values - 1) / values,
        block: threads,
        args: pointers.chain(rest).collect(),
        reads: ports(&size(rows)),
        writes: turned(&size(rows)).to_vec(),
        int_pre: within(ROWS, 0, rows).to_vec(),
        int_post: vec![],
        items: ROWS,
        ports: ports(&live(ROWS)),
        nodes: vec![
            (ops[0], given(&[0, 2, 3]), q),
            (ops[1], given(&[1, 2, 3]), k),
        ],
        outputs: vec![
            (q_out, OperandWire::Body(0), vec![]),
            (k_out, OperandWire::Body(1), vec![]),
        ],
    }
}

/// `triton_poi_fused_mul_silu_slice_1(in_ptr0, out_ptr0, xnumel, ..)`: rows of `half` gates and
/// then as many values.
fn gated_act(class: BatchBucketWire, kernel: &'static str, half: i64, op: u64) -> Hand {
    let rows = class.tokens as i64;
    let ports = |n: &LinearWire| {
        [0, 2 * half].map(|from| {
            let at = with(sum(from, &[(4 * half, Dim(0)), (2, Dim(2))]), &[]);
            view(0, &[n.clone(), size(1), size(half)], at, 2, BF16, false)
        })
    };
    let y = |n| rows_of(1, n, half, 2 * half, (2, BF16), true);
    Hand {
        kernel,
        grid: rows * half / 1024,
        block: 128,
        args: vec![
            pointer(0, 0),
            pointer(1, 0),
            int(rows * half),
            ArgWire::Null,
            ArgWire::Null,
        ],
        reads: ports(&size(rows)).to_vec(),
        writes: vec![y(&size(rows))],
        int_pre: within(ROWS, 0, rows).to_vec(),
        int_post: vec![],
        items: ROWS,
        ports: ports(&live(ROWS)).to_vec(),
        nodes: vec![(op, given(&[0, 1]), half)],
        outputs: vec![(y(&live(ROWS)), OperandWire::Body(0), vec![])],
    }
}

/// vLLM's `reshape_and_cache_flash_kernel(key, value, key_cache, value_cache, slot_mapping,
/// block_stride, page_stride, head_stride, key_stride, value_stride, num_heads, head_size,
/// block_size, k_scale, v_scale, kv_scale_stride)`; the strides count values. A card has `heads`
/// key heads, and `fused` values from row to row of the fused q, k and v. Buffers: k 0, v 1, the
/// pool 2, slots 3, and three that no launch is given: the block table 4, lengths 5, starts 6.
fn kv_write(class: BatchBucketWire, heads: i64, fused: i64) -> Hand {
    const PAGE: i64 = 16;
    const TABLE_ROW: i64 = 8192;
    let kv = 128 * heads;
    let values_at = 2 * PAGE * kv;
    let (rows, requests) = (class.tokens as i64, class.requests as i64);
    let slot = |by| (by, word(3, Long, sum(0, &[(1, Dim(0))])));
    let stored = || with(size(0), &[slot(1)]);
    let ports = |n: &LinearWire| {
        vec![
            rows_of(0, n, kv, 2 * kv, (2, BF16), false),
            rows_of(1, n, kv, 2 * fused, (2, BF16), false),
        ]
    };
    // Row t, one, value, page p, row i of the page: written where the row's slot is 16 p + i.
    let pool = |from: i64| {
        let at = sum(
            from,
            &[(2 * values_at, Dim(3)), (2 * kv, Dim(4)), (2, Dim(2))],
        );
        let up = with(sum(0, &[(PAGE, Dim(3)), (1, Dim(4))]), &[slot(-1)]);
        let down = with(sum(0, &[(-PAGE, Dim(3)), (-1, Dim(4))]), &[slot(1)]);
        let bounds = [live(ROWS), size(1), size(kv), live(PAGES), size(PAGE)];
        ViewWire {
            guards: vec![stored(), up, down],
            ..view(2, &bounds, with(at, &[]), 2, BF16, true)
        }
    };
    let start = |by, r, after| (by, word(6, Int, sum(after, &[(1, Dim(r))])));
    let len = |by, r| (by, word(5, Int, sum(0, &[(1, Dim(r))])));
    let mut int_pre = vec![];
    int_pre.extend(within(ROWS, 0, rows));
    int_pre.extend(within(REQUESTS, 0, requests));
    int_pre.extend(within(PAGES, 1, (1 << 27) - 1));
    // A slot is a row of the pool, no two rows have the same one, and a padded row has none.
    int_pre.push(all(
        &[live(ROWS)],
        &[stored()],
        with(sum(-1, &[(PAGE, Param(PAGES))]), &[slot(-1)]),
    ));
    int_pre.push(Distinct {
        rank: 1,
        bounds: vec![live(ROWS)],
        guards: vec![stored()],
        value: stored(),
    });
    let padded = word(3, Long, sum(0, &[(1, Dim(0)), (1, Param(ROWS))]));
    int_pre.push(all(
        &[sum(rows, &[(-1, Param(ROWS))])],
        &[],
        with(size(-1), &[(-1, padded)]),
    ));
    // No slot is one that a request held before this step: request, page, row of the page on the
    // right.
    let held = with(
        sum(-1, &[(-PAGE, Dim(1)), (-1, Dim(2))]),
        &[len(1, 0), start(-1, 0, 1), start(1, 0, 0)],
    );
    let entry = |by, r, p| {
        (
            by,
            word(4, Int, sum(0, &[(TABLE_ROW, Dim(r)), (1, Dim(p))])),
        )
    };
    int_pre.push(AssertWire::Apart {
        left: FamilyWire {
            rank: 1,
            bounds: vec![live(ROWS)],
            guards: vec![stored()],
            value: stored(),
        },
        right: FamilyWire {
            rank: 3,
            bounds: vec![live(REQUESTS), size(TABLE_ROW), size(PAGE)],
            guards: vec![held],
            value: with(sum(0, &[(1, Dim(2))]), &[entry(PAGE, 0, 1)]),
        },
    });
    // The slot of row t of request r is the one of its position: row, request, page, row of the
    // page.
    let bounds = [live(ROWS), live(REQUESTS), size(TABLE_ROW), size(PAGE)];
    let guards = [
        with(sum(0, &[(1, Dim(0))]), &[start(-1, 1, 0)]),
        with(sum(-1, &[(-1, Dim(0))]), &[start(1, 1, 1)]),
        with(
            sum(0, &[(PAGE, Dim(2)), (1, Dim(3)), (-1, Dim(0))]),
            &[len(-1, 1), start(1, 1, 1)],
        ),
        with(
            sum(0, &[(1, Dim(0)), (-PAGE, Dim(2)), (-1, Dim(3))]),
            &[len(1, 1), start(-1, 1, 1)],
        ),
    ];
    int_pre.push(all(
        &bounds,
        &guards,
        with(sum(0, &[(-1, Dim(3))]), &[slot(1), entry(-PAGE, 1, 2)]),
    ));
    int_pre.push(all(
        &bounds,
        &guards,
        with(sum(0, &[(1, Dim(3))]), &[entry(PAGE, 1, 2), slot(-1)]),
    ));
    // Lengths within the longest request, and the live requests' rows among the live rows.
    int_pre.push(all(&[size(requests)], &[], with(size(0), &[len(1, 0)])));
    int_pre.push(all(
        &[size(requests)],
        &[],
        with(size(131_072), &[len(-1, 0)]),
    ));
    int_pre.push(all(
        &[live(REQUESTS)],
        &[],
        with(live(ROWS), &[start(-1, 0, 1)]),
    ));
    // The pool has the most pages here.
    int_pre.push(all(&[], &[], with(size(0), &[])));
    let mut reads = ports(&size(rows));
    reads.push(rows_of(3, &size(rows), 1, 8, (8, I64), false));
    Hand {
        kernel: "vllm_kv_write_flash_bf16_b512",
        grid: rows,
        block: 512,
        args: vec![
            pointer(0, 0),
            pointer(1, 0),
            pointer(2, 0),
            pointer(2, values_at),
            pointer(3, 0),
            long(values_at),
            long(kv),
            long(128),
            long(kv),
            long(fused),
            int(heads),
            int(128),
            int(PAGE),
            ArgWire::Null,
            ArgWire::Null,
            int(0),
        ],
        reads,
        writes: vec![pool(0), pool(values_at)],
        int_pre,
        int_post: vec![],
        items: ROWS,
        ports: ports(&live(ROWS)),
        nodes: vec![],
        outputs: vec![
            (pool(0), OperandWire::Input(0), vec![stored()]),
            (pool(values_at), OperandWire::Input(1), vec![stored()]),
        ],
    }
}

// ---------------------------------------------------------------- the comparison

/// An entry: its name, what a plan asks of it (operations of [`OPS`]), how many classes it has, its
/// contract by hand, and for each buffer its name and its bytes: for each row and for each request
/// of the class, and beside them. The pool's follow from the plan's pages.
type Entry = (
    &'static str,
    &'static [Op],
    usize,
    fn(BatchBucketWire) -> ContractWire,
    &'static [(&'static str, [u64; 3])],
);

const POOL: [u64; 3] = [0; 3];
use OpModeWire::{Compute, Gather, Store};
use StepsWire::{All, Emitting};

const ENTRIES: [Entry; 11] = [
    (
        "ind_2e3ec014_sm90",
        &[(11, Compute, All, &[20, 21], 1)],
        27,
        feed,
        &[
            ("leaf", [4, 0, 0]),
            ("last_picks", [0, 0, 256]),
            ("has", [4, 0, 0]),
            ("src", [4, 0, 0]),
            ("tok", [4, 0, 0]),
        ],
    ),
    (
        "ind_86034d73_sm90",
        &[(2, Compute, All, &[20, 21], 4096)],
        27,
        |class| norm(class).contract(),
        &[
            ("x", [8192, 0, 0]),
            ("w", [0, 0, 8192]),
            ("y", [8192, 0, 0]),
        ],
    ),
    (
        "ind_5727e995_sm90",
        &[
            (0, Compute, All, &[20, 21], 4096),
            (2, Compute, All, &[100, 22], 4096),
        ],
        27,
        |class| add_norm(class).contract(),
        &[
            ("a", [8192, 0, 0]),
            ("b", [8192, 0, 0]),
            ("w", [0, 0, 8192]),
            ("y", [8192, 0, 0]),
            ("sum", [8192, 0, 0]),
        ],
    ),
    (
        "embed_gather_bf16",
        &[(1, Compute, All, &[20, 21], 4096)],
        27,
        |class| embed(class).contract(),
        &[
            ("tok", [4, 0, 0]),
            ("table", [0, 0, 1_050_673_152]),
            ("out", [8192, 0, 0]),
            ("err", [0, 0, 4]),
        ],
    ),
    (
        "rope_rows_gather_bf16",
        &[
            (8, Compute, All, &[20, 21], 128),
            (9, Compute, All, &[100], 128),
            (10, Compute, All, &[100], 128),
        ],
        27,
        |class| rope(class).contract(),
        &[
            ("pos", [8, 0, 0]),
            ("rope_table", [0, 0, 33_554_432]),
            ("err", [0, 0, 4]),
            ("cos", [256, 0, 0]),
            ("sin", [256, 0, 0]),
        ],
    ),
    (
        "head_rows_bf16",
        &[(2, Gather, All, &[20, 21], 4096)],
        19,
        |class| head_rows(class).contract(),
        &[
            ("pick_rows", [0, 4, 0]),
            ("x", [8192, 0, 0]),
            ("out", [0, 8192, 0]),
            ("err", [0, 0, 4]),
        ],
    ),
    (
        "sample_bf16",
        &[(3, Compute, Emitting, &[20, 21, 22], 1)],
        27,
        |class| sampler(class, true).contract(),
        &[
            ("logits", [0, 256_512, 0]),
            ("words", [0, 28, 0]),
            ("pos", [0, 8, 0]),
            ("out", [0, 8, 0]),
            ("pick_rows", [0, 4, 0]),
        ],
    ),
    (
        "sample_bf16.rows",
        &[(3, Compute, All, &[20, 21, 22], 1)],
        8,
        |class| sampler(class, false).contract(),
        &[
            ("logits", [256_512, 0, 0]),
            ("words", [28, 0, 0]),
            ("pos", [8, 0, 0]),
            ("out", [8, 0, 0]),
        ],
    ),
    (
        "ind_e15bcaed_sm90",
        &[
            (6, Compute, All, &[20, 22, 23], 4096),
            (4, Compute, All, &[21, 22, 23], 1024),
        ],
        27,
        |class| rotary(class, &TURN).contract(),
        &[
            ("qkv", [12_288, 0, 0]),
            ("cos", [256, 0, 0]),
            ("sin", [256, 0, 0]),
            ("k_out", [2048, 0, 0]),
            ("q_out", [8192, 0, 0]),
        ],
    ),
    (
        "ind_2069f144",
        &[(7, Compute, All, &[20, 21], 14_336)],
        27,
        |class| gated_act(class, "ind_2069f144", 14_336, 7).contract(),
        &[("gate_up", [57_344, 0, 0]), ("y", [28_672, 0, 0])],
    ),
    (
        "vllm_kv_write_flash_bf16_b512",
        &[
            (4, Store(1), All, &[20, 21, 22], 1024),
            (5, Store(1), All, &[23, 24], 1024),
        ],
        27,
        |class| kv_write(class, 8, 6144).contract(),
        // The last row of the values ends inside its fused row. The table has the plan's 32
        // requests.
        &[
            ("k", [2048, 0, 0]),
            ("v", [12_288, 0, 0]),
            ("kv", POOL),
            ("slots", [8, 0, 0]),
            ("table", [0, 0, 1_048_576]),
            ("lens", [0, 4, 0]),
            ("starts", [0, 4, 4]),
        ],
    ),
];

#[test]
fn no_contract_of_this_device_has_a_fault() {
    for (name, entries) in by_contract(LLAMA_KERNELS) {
        assert_eq!(entries.map(|e| e.is_empty()).err(), None, "{name}");
    }
    assert_eq!(catalog().unmade(), []);
}

/// **An entry has those of an application's step sizes at which its kernel is right, and no
/// other**: most kernels have every one of Llama's, and none has a size of more rows than the
/// products have a build for.
#[test]
fn an_entry_has_the_sizes_that_it_is_given() {
    let entries = catalog().entries;
    assert!(entries.iter().filter(|e| e.covers.buckets == LLAMA).count() > 20);
    assert!(entries
        .iter()
        .all(|e| e.covers.buckets.iter().all(|c| LLAMA.contains(c))));
    let wide = BatchBucketWire {
        requests: 32,
        tokens: 4_096,
    };
    let products = catalog_for(
        1,
        KernelChoice {
            classes: &[LLAMA[0], wide],
            ..LLAMA_KERNELS
        },
    )
    .entries;
    // The last product runs on one row a request where a table names them, so it stands there too.
    let is = |e: &&KernelEntryWire| {
        e.id.starts_with("coral.h100/lt_l31_") && !e.id.ends_with("_emitting")
    };
    let products: Vec<_> = products.iter().filter(is).collect();
    assert!(products.len() > 5, "{}", products.len());
    assert!(
        products.iter().all(|e| e.covers.buckets == [LLAMA[0]]),
        "a product has a build for 4,096 rows"
    );
}

/// **The catalog lists the step sizes that an application names, on its number of GPUs, and no
/// others.** Its entries are those that have one of them.
#[test]
fn the_catalog_lists_the_sizes_that_it_is_given() {
    let some = [
        BatchBucketWire {
            requests: 1,
            tokens: 1,
        },
        BatchBucketWire {
            requests: 32,
            tokens: 512,
        },
    ];
    for (gpus, other) in [(1, 2), (2, 1)] {
        let c = catalog_for(
            gpus,
            KernelChoice {
                classes: &some,
                ..LLAMA_KERNELS
            },
        );
        assert_eq!(
            (c.classes_on(gpus), c.classes_on(other)),
            (Some(&some[..]), None)
        );
        let all = catalog().entries;
        let of = |e: &KernelEntryWire| {
            e.covers
                .buckets
                .iter()
                .copied()
                .filter(|r| some.contains(r))
                .collect::<Vec<_>>()
        };
        let want: Vec<_> = all
            .iter()
            .map(|e| (&e.id, of(e)))
            .filter(|(_, rows)| !rows.is_empty())
            .collect();
        assert_eq!(
            c.entries
                .iter()
                .map(|e| (&e.id, e.covers.buckets.clone()))
                .collect::<Vec<_>>(),
            want
        );
    }
}

#[test]
fn each_contract_is_the_one_written_by_hand_in_every_class() {
    let (catalog, policy) = (catalog(), policy(&OPS));
    for (name, ops, classes, hand, buffers) in ENTRIES {
        let entry = catalog
            .by_id(&format!("coral.h100/{name}"))
            .unwrap_or_else(|| panic!("no entry {name}"));
        assert_eq!(entry.covers.buckets.len(), classes, "{name}");
        for class in &entry.covers.buckets {
            let at = format!("{name} at {class:?}");
            let need = need(&policy, ops, *class);
            assert!(entry.covers.matches(&need), "{at}: {:?}", entry.covers.ops);
            let built = entry
                .build
                .of(&need)
                .unwrap_or_else(|e| panic!("{at}: {e}"));
            let sorted = |c| normal(c).unwrap_or_else(|e| panic!("{at}: {e}"));
            assert_eq!(
                differ(&sorted(built.contract), &sorted(hand(*class))),
                [""; 0],
                "{at}"
            );
            let bytes = |[row, request, more]: [u64; 3]| {
                row * class.tokens + request * class.requests + more
            };
            let said: Vec<_> = built
                .buffers
                .iter()
                .map(|b| (b.role.as_str(), b.bytes))
                .collect();
            let want: Vec<_> = buffers
                .iter()
                .map(|&(role, n)| (role, (n != POOL).then(|| bytes(n))))
                .collect();
            // The values lie in fused rows of 12,288 bytes: the last one ends after its 2,048.
            let short = |role: &str| if role == "v" { 12_288 - 2048 } else { 0 };
            let want: Vec<_> = want
                .into_iter()
                .map(|(role, n)| (role, n.map(|n| n - short(role))))
                .collect();
            assert_eq!(said, want, "{at}");
        }
    }
}

/// The store of one of two GPUs: 4 key heads, fused rows of 2,048, 512 and 512 values, and pages of
/// 32 KiB alone.
#[test]
fn the_store_of_half_the_heads_is_the_one_written_by_hand() {
    let (catalog, policy) = (catalog(), policy(&OPS));
    let entry = catalog
        .by_id("coral.h100/vllm_kv_write_flash_bf16_b512_half")
        .expect("the store");
    assert_eq!(entry.covers.buckets.len(), 27);
    let built = |class, page_bytes| {
        let mut need = need(
            &policy,
            &[
                (13, Store(1), All, &[20, 21, 22], 512),
                (15, Store(1), All, &[23, 24], 512),
            ],
            class,
        );
        need.state_layout = need.state_layout.map(|s| StateShapeWire {
            unit_stride_bytes: page_bytes,
            ..s
        });
        need.part = PartNeedWire::Split {
            axis: AxisWire::Output,
            index: 0,
            count: 2,
        };
        assert!(entry.covers.matches(&need), "{class:?}");
        entry
            .build
            .of(&need)
            .map(|b| normal(b.contract).expect("sorted"))
    };
    for class in &entry.covers.buckets {
        let mine = built(*class, 32_768).expect("built");
        let hand = |fused| normal(kv_write(*class, 4, fused).contract()).expect("sorted");
        assert_eq!(differ(&mine, &hand(3072)), [""; 0], "{class:?}");
        // The fused rows of one GPU's store are seen.
        assert!(
            differ(&mine, &hand(6144)).contains(&"argument 9".into()),
            "{class:?}"
        );
        assert_eq!(
            built(*class, 65_536).err(),
            Some("no variant of the contract has the page stride of the plan's pool")
        );
    }
}

/// The rotary turn of 16 and 4 heads and SwiGLU of 7,168 values: one of two GPUs' half.
#[test]
fn the_half_width_rows_are_the_ones_written_by_hand_in_every_class() {
    let policy = policy(&OPS);
    let sorted = |c| normal(c).expect("sorted");
    let catalog = catalog();
    let classes = &catalog
        .by_id("coral.h100/ind_2069f144")
        .expect("SwiGLU of one GPU")
        .covers
        .buckets;
    assert_eq!(classes.len(), 27);
    for class in classes {
        let rows = usize::try_from(class.tokens).expect("rows");
        let turned = need(
            &policy,
            &[
                (12, Compute, All, &[20, 22, 23], 2048),
                (13, Compute, All, &[21, 22, 23], 512),
            ],
            *class,
        );
        let turn = filled!(rotary_qk::variant(1, ROWS, rows), &turned);
        assert_eq!(
            differ(
                &sorted(turn),
                &sorted(rotary(*class, &HALF_TURN).contract())
            ),
            [""; 0],
            "{class:?}"
        );
        let gated = need(&policy, &[(14, Compute, All, &[20, 21], 7168)], *class);
        let act = filled!(gated::variant(1, ROWS, rows), &gated);
        let hand = gated_act(*class, "ind_10d35b16", 7168, 14).contract();
        assert_eq!(differ(&sorted(act), &sorted(hand)), [""; 0], "{class:?}");
    }
}

/// The fields in which the entry `name` differs from the contract written by hand once `change` was
/// made in it.
fn changed(name: &str, change: fn(&mut ContractWire)) -> Vec<String> {
    let (catalog, policy) = (catalog(), policy(&OPS));
    let (_, ops, _, hand, _) = ENTRIES
        .into_iter()
        .find(|e| e.0 == name)
        .expect("an entry of the list");
    let entry = catalog
        .by_id(&format!("coral.h100/{name}"))
        .expect("an entry of the catalog");
    let class = BatchBucketWire {
        requests: 32,
        tokens: 256,
    };
    let mut mine = entry
        .build
        .of(&need(&policy, ops, class))
        .expect("built")
        .contract;
    change(&mut mine);
    differ(
        &normal(mine).expect("sorted"),
        &normal(hand(class)).expect("sorted"),
    )
}

/// One number changed in a contract is found at its field: a stride, the pool's second pointer, a
/// guard, a fact.
#[test]
fn one_changed_number_is_named() {
    let changed = |change| changed("vllm_kv_write_flash_bf16_b512", change);
    assert_eq!(changed(|_| ()), [""; 0]);
    assert_eq!(
        changed(|c| c.events[0].launches[0].args[6] = long(128)),
        ["argument 6"]
    );
    assert_eq!(
        changed(|c| c.events[0].launches[0].args[3] = pointer(2, 0)),
        ["argument 3"]
    );
    assert_eq!(
        changed(|c| c.outputs[1].view.guards[1].linear.constant = 1),
        ["output 1"]
    );
    assert_eq!(changed(|c| c.items.linear.constant = 1), ["item 0"]);
}

/// Where a fed word's contract reads the first of the kept words.
fn first_entry(c: &ContractWire) -> usize {
    let here = |v: &ViewWire| v.cells[0].buffer.0 == 1 && v.cells[0].offset.words.is_empty();
    c.events[0]
        .reads
        .iter()
        .position(here)
        .expect("the read of the first word")
}

/// Two buffers or two operands exchanged, the row beside the right one, and a row past the live
/// ones read as live: each compiles, and is found at its field.
#[test]
fn a_mistake_in_a_row_kernel_is_named() {
    type Mistake = (&'static str, fn(&mut ContractWire), &'static [&'static str]);
    let exchanged: [Mistake; 9] = [
        // Cosines and sines: the outputs of the gather, the halves of its table's row, and the
        // operands of the turn.
        (
            "rope_rows_gather_bf16",
            |c| c.events[0].launches[0].args.swap(3, 4),
            &["argument 3", "argument 4"],
        ),
        (
            "rope_rows_gather_bf16",
            |c| c.body.swap(1, 2),
            &["node 1", "node 2"],
        ),
        (
            "ind_e15bcaed_sm90",
            |c| c.events[0].launches[0].args.swap(1, 2),
            &["argument 1", "argument 2"],
        ),
        // The turned q and k.
        (
            "ind_e15bcaed_sm90",
            |c| c.events[0].launches[0].args.swap(3, 4),
            &["argument 3", "argument 4"],
        ),
        // The row and the weights of a norm; the normed row and the sum, at the launch and in the
        // value.
        (
            "ind_86034d73_sm90",
            |c| c.body[0].args.swap(0, 1),
            &["node 0"],
        ),
        (
            "ind_5727e995_sm90",
            |c| c.events[0].launches[0].args.swap(3, 4),
            &["argument 3", "argument 4"],
        ),
        (
            "ind_5727e995_sm90",
            |c| c.body[1].args[0] = OperandWire::Input(0),
            &["node 1"],
        ),
        // The gate and the value it scales.
        ("ind_2069f144", |c| c.body[0].args.swap(0, 1), &["node 0"]),
        // `has` and `src`.
        (
            "ind_2e3ec014_sm90",
            |c| c.events[0].launches[0].args.swap(0, 1),
            &["argument 0", "argument 1"],
        ),
    ];
    let beside: [Mistake; 5] = [
        // The position of the next row, and the turn of the next row.
        (
            "rope_rows_gather_bf16",
            |c| c.inputs[0].view.cells[0].offset.linear.constant += 8,
            &["port 0"],
        ),
        (
            "ind_e15bcaed_sm90",
            |c| c.inputs[2].view.cells[0].offset.linear.constant += 256,
            &["port 2"],
        ),
        // The gates of the next row.
        (
            "ind_2069f144",
            |c| c.inputs[0].view.cells[0].offset.linear.constant += 57_344,
            &["port 0"],
        ),
        // The entry that the next row names, and the entry after the row's own.
        (
            "ind_2e3ec014_sm90",
            |c| c.inputs[1].view.cells[0].offset.words[0].1.index.constant += 1,
            &["port 1"],
        ),
        (
            "ind_2e3ec014_sm90",
            |c| c.inputs[1].view.cells[0].offset.linear.constant += 8,
            &["port 1"],
        ),
    ];
    // An exchanged buffer has another name, so lists that go by names have another order: more
    // fields than its own may differ.
    let found = |name, change, fields: &[&str]| {
        let all = changed(name, change);
        assert!(
            fields.iter().all(|f| all.iter().any(|a| a == f)),
            "{name}: {fields:?} are not all in {all:?}"
        );
    };
    for (name, change, fields) in exchanged.into_iter().chain(beside) {
        found(name, change, fields);
    }
    let rows = [
        "ind_86034d73_sm90",
        "ind_5727e995_sm90",
        "rope_rows_gather_bf16",
        "ind_e15bcaed_sm90",
        "ind_2069f144",
        "ind_2e3ec014_sm90",
    ];
    for name in rows {
        assert_eq!(changed(name, |_| ()), [""; 0], "{name}");
        assert_eq!(
            changed(name, |c| c.items.linear = size(256)),
            ["item 0"],
            "{name}"
        );
        assert_eq!(
            changed(name, |c| c.inputs[0].view.bounds[0] = size(256)),
            ["port 0"],
            "{name}"
        );
        assert_eq!(
            changed(name, |c| c.outputs[0].view.bounds[0] = size(256)),
            ["output 0"],
            "{name}"
        );
    }
    // The first of the kept words, which a row that the host feeds loads and does not use: its read
    // left out, and the word after it read.
    let left_out = |c: &mut ContractWire| {
        let at = first_entry(c);
        drop(c.events[0].reads.remove(at));
    };
    found("ind_2e3ec014_sm90", left_out, &["number of reads"]);
    let shifted = changed("ind_2e3ec014_sm90", |c| {
        let at = first_entry(c);
        c.events[0].reads[at].cells[0].offset.linear.constant += 8;
    });
    assert!(
        !shifted.is_empty() && shifted.iter().all(|f| f.starts_with("read ")),
        "{shifted:?}"
    );
    // An entry past those that the last sampler wrote: the guard that `src` is below `prev`.
    found(
        "ind_2e3ec014_sm90",
        |c| drop(c.inputs[1].view.guards.pop()),
        &["port 1"],
    );
}

/// The word of an earlier step is asked of the plan by its entry: group -4 is the kept picks, and
/// `src` says which.
#[test]
fn the_fed_word_is_keyed_by_its_entry_of_the_kept_picks() {
    let (catalog, policy) = (catalog(), policy(&OPS));
    let entry = catalog
        .by_id("coral.h100/ind_2e3ec014_sm90")
        .expect("the fed word");
    let built = entry
        .build
        .of(&need(&policy, ENTRIES[0].1, entry.covers.buckets[0]))
        .expect("built");
    let kept = &built.binding.inputs[1];
    let src = with(size(0), &[(1, word(3, Int, sum(0, &[(1, Dim(0))])))]);
    assert_eq!((&kept.group, &kept.index), (&number(-4), &src));
}

/// The store's addresses hold for pages of 64 KiB alone, so a plan whose pool has others gets no
/// contract.
#[test]
fn the_store_refuses_a_pool_with_other_pages() {
    let (catalog, policy) = (catalog(), policy(&OPS));
    let (name, ops, ..) = ENTRIES.last().expect("the store");
    let entry = catalog
        .by_id(&format!("coral.h100/{name}"))
        .expect("the store");
    let refused = |page_bytes| {
        let mut need = need(&policy, ops, entry.covers.buckets[0]);
        need.state_layout = need.state_layout.map(|s| StateShapeWire {
            unit_stride_bytes: page_bytes,
            ..s
        });
        entry.build.of(&need).err()
    };
    let no = Some("no variant of the contract has the page stride of the plan's pool");
    assert_eq!([65_536, 32_768, 131_072].map(refused), [None, no, no]);
}

/// What an entry says beside its contract: a picked item is named by the pick table's word for it,
/// any other by its row, and the block table of the store alone is kept from one step to the next.
#[test]
fn items_are_named_by_the_pick_table_and_the_block_table_is_kept() {
    let (catalog, policy) = (catalog(), policy(&OPS));
    for (name, ops, _, _, buffers) in ENTRIES {
        let entry = catalog
            .by_id(&format!("coral.h100/{name}"))
            .expect("an entry");
        let built = entry
            .build
            .of(&need(&policy, ops, entry.covers.buckets[0]))
            .expect("built");
        let table = (0..)
            .zip(buffers)
            .find(|(_, (role, _))| *role == "pick_rows")
            .map(|(b, _)| b);
        let named: Vec<u64> = built
            .binding
            .item_index
            .words
            .iter()
            .map(|(_, w)| w.buffer.0)
            .collect();
        assert_eq!(named, table.into_iter().collect::<Vec<_>>(), "{name}");
        // The embedding's weights are called `table` too.
        let kept = |role: &str| name == "vllm_kv_write_flash_bf16_b512" && role == "table";
        for b in &built.buffers {
            assert_eq!(
                (b.persistent, b.scratch, b.rank),
                (kept(&b.role), false, None),
                "{name} {}",
                b.role
            );
        }
    }
}
