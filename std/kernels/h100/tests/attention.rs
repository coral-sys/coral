//! Attention, FlashAttention-3 with one split a request, in every class of rows but the three of
//! one GPU that `tests/flash_split.rs` has. The arguments are held against a launch of vLLM's own
//! that was recorded on a card (`data/fa3_launch.tsv`), the rest of the contract against one
//! written here by hand from the kernels' source: `flash_prepare_scheduler.cu`, and of the forward
//! the loads, `block.h` and `epilogue_fwd.hpp`.
//!
//! Not held: what the kernels do with the arguments. Only a run on a card shows that.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod hand;

use coral_kernel_h100::declared::table_digest_of;
use coral_kernel_h100::contracts::paged::attention;
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::*;
use coral_plan_schema::family::{KernelApplicability, Runs};
use coral_plan_schema::kernel::*;
use coral_plan_schema::normal::normal;
use hand::sizes::{LLAMA, LLAMA_KERNELS};
use hand::*;
use std::collections::BTreeMap;
use VarWire::{Dim, Param};
use WordKindWire::I32 as Int;

// The contract's buffers, in the order of its header.
const OUT: u64 = 0;
const Q: u64 = 1;
const KV: u64 = 2;
const TABLE: u64 = 3;
const LENS: u64 = 4;
const STARTS: u64 = 5;
const LENGTHS: u64 = 6;
const NEAR: u64 = 7;
const COUNTER: u64 = 8;
const LSE: u64 = 9;

/// The place of f32 among the plan's codecs, and of the attention among its operations.
const F32: u64 = 0;
const ATTENTION: u64 = 1;

/// The heads of 128 bf16 that one card has: of the queries, and of the keys and values.
struct Card {
    heads: i64,
    keys: i64,
}

/// All of the model's, and those of one card of two.
const WHOLE: Card = Card { heads: 32, keys: 8 };
const HALF: Card = Card { heads: 16, keys: 4 };

impl Card {
    /// Bytes of a query row, and of a key row.
    const fn q_row(&self) -> i64 {
        256 * self.heads
    }
    const fn kv_row(&self) -> i64 {
        256 * self.keys
    }
    /// The first byte of the values in a page: behind 16 rows of keys. As many rows of values end
    /// the page.
    const fn v_at(&self) -> i64 {
        PAGE * self.kv_row()
    }
    const fn page_bytes(&self) -> i64 {
        2 * self.v_at()
    }
}

const PAGE: i64 = 16;
const MAX_LEN: i64 = 131_072;
const TABLE_ROW: i64 = 8192;
/// The most pages whose rows a signed 32-bit word still counts.
const MAX_PAGES: i64 = (1 << 27) - 1;

const FORWARD: &str = "fa3_fwd_hd128_bf16_paged_causal_m64";

fn prepare(class: BatchBucketWire) -> &'static str {
    // A warp takes 31 requests (`kNumBatchPerWarp`).
    if class.requests <= 31 {
        "fa3_prepare_varlen_w1"
    } else {
        "fa3_prepare_varlen_w2"
    }
}

// ---------------------------------------------------------------- the arguments, from the recorded
// launch

/// The recorded step: 32 requests of 16 rows each and no earlier key, so 16 keys each. It ran on
/// the build `w2` of the first launch, whose parameters are those of `w1`.
const RECORDED: &str = include_str!("data/fa3_launch.tsv");
const RECORDED_ROWS: i64 = 512;
const RECORDED_REQUESTS: i64 = 32;

/// The parameters that count the step's rows, times what the recorded number says, and those that
/// count its requests.
const BY_ROWS: [&str; 14] = [
    "params.mainloop.shape_Q.0",
    "params.mainloop.shape_Q_packed.0.1",
    "params.mainloop.shape_Qv_packed.0.1",
    "params.epilogue.shape_O.0",
    "params.epilogue.shape_O_packed.0.1",
    "params.epilogue.stride_LSE.1",
    "params.epilogue.shape_LSE_packed.0.1",
    "params.epilogue.stride_LSE_packed.0.0",
    "params.epilogue.stride_LSE_packed.1",
    "params.epilogue.stride_LSE_partial.1",
    "params.epilogue.stride_LSE_partial.3",
    "params.epilogue.stride_LSE_partial_packed.0.0",
    "params.epilogue.stride_LSE_partial_packed.1",
    "params.epilogue.stride_LSE_partial_packed.3",
];
/// vLLM gives these the rows of the longest request, a word of the step; we give all rows. No
/// kernel reads them where it has the starts.
const LONGEST: [&str; 2] = ["seqlen_q_static", "params.scheduler.seqlen"];
const BY_REQUESTS: [&str; 4] = [
    "num_batch",
    "params.mainloop.shape_pagetable.0",
    "params.mainloop.shape_K_new.3",
    "params.scheduler.num_batch",
];

/// Those that count heads, or something for each head: a card with half the heads gets half of the
/// recorded number. The last is a shift, `log2(heads) - 1`: 2 for 8 key heads and 1 for 4.
const BY_HEADS: [&str; 22] = [
    "num_head",
    "params.mainloop.shape_Q.2",
    "params.mainloop.stride_Q.0",
    "params.mainloop.shape_Q_packed.2",
    "params.mainloop.stride_Q_packed.0.1",
    "params.mainloop.shape_K.2",
    "params.mainloop.stride_K.0",
    "params.mainloop.stride_K.3",
    "params.mainloop.stride_V.0",
    "params.mainloop.stride_V.3",
    "params.mainloop.shape_K_new.2",
    "params.mainloop.shape_Qv_packed.2",
    "params.epilogue.shape_O.2",
    "params.epilogue.stride_O.0",
    "params.epilogue.shape_O_packed.2",
    "params.epilogue.stride_O_packed.0.1",
    "params.epilogue.shape_LSE_packed.1",
    "params.epilogue.stride_LSE_partial.3",
    "params.epilogue.stride_LSE_partial_packed.3",
    "params.scheduler.num_head",
    "params.scheduler.head_divmod.divisor",
    "params.scheduler.head_divmod.shift_right",
];

/// Where our plan gives another number than the recorded step had, and why.
const OURS: [(&str, i64, i64); 8] = [
    // The longest request, not this step's 16 keys: read only where no list of lengths is given.
    ("seqlen_k_static", 16, MAX_LEN),
    ("params.mainloop.shape_rotary.0", 16, MAX_LEN),
    // A window to the left as long as any request. The causal build has none.
    ("params.mainloop.window_size_left", 15, MAX_LEN - 1),
    // The pool's pages, and from page to page the keys and the values: vLLM has them in two
    // buffers.
    ("params.mainloop.shape_K.3", 32, MAX_PAGES),
    ("params.mainloop.stride_K.3", 16_384, 32_768),
    ("params.mainloop.stride_V.3", 16_384, 32_768),
    // The block table: its row holds the pages of the longest request.
    ("params.mainloop.shape_pagetable.1", 1, TABLE_ROW),
    ("params.mainloop.stride_pagetable.0", 1024, TABLE_ROW),
];

/// The buffer of ours, and the byte in it, for an address of the recorded launch.
fn ours(card: &Card, address: &str) -> ArgWire {
    let (buffer, at) = match address {
        "null" => return ArgWire::Null,
        "q+0" => (Q, 0),
        "k+0" => (KV, 0),
        "v+0" => (KV, card.v_at()),
        "out+0" => (OUT, 0),
        "table+0" => (TABLE, 0),
        "lens+0" => (LENS, 0),
        "starts+0" => (STARTS, 0),
        "lse+0" => (LSE, 0),
        // vLLM's schedule is one buffer: 32 lengths, 32 numbers of heads, the counter.
        "schedule+0" => (LENGTHS, 0),
        "schedule+128" => (NEAR, 0),
        "schedule+256" => (COUNTER, 0),
        other => panic!("no buffer of ours is {other}"),
    };
    pointer(buffer, at)
}

/// The recorded launch of the kernel whose name starts so: its line of sizes and its arguments by
/// name.
fn recorded(kernel: &str) -> (&'static str, Vec<(&'static str, u64, &'static str)>) {
    let mut lines = RECORDED.lines().filter(|l| l.starts_with(kernel)).map(|l| {
        let [_, name, width, value] = l.split('\t').collect::<Vec<_>>()[..] else {
            panic!("four words: {l}")
        };
        (name, width.parse().unwrap_or(0), value)
    });
    let (_, _, sizes) = lines.next().expect("the sizes");
    (sizes, lines.collect())
}

/// What a class gives in the place of a recorded argument.
fn argument(
    card: &Card,
    class: BatchBucketWire,
    (name, width, value): (&str, u64, &str),
) -> ArgWire {
    if width == 8 && value.parse::<i64>().is_err() {
        return ours(card, value);
    }
    let was: i64 = value.parse().expect("a number");
    let (rows, requests) = (class.tokens as i64, class.requests as i64);
    let n = if BY_ROWS.contains(&name) {
        assert_eq!(was % RECORDED_ROWS, 0, "{name}");
        was / RECORDED_ROWS * rows
    } else if BY_REQUESTS.contains(&name) {
        assert_eq!(was, RECORDED_REQUESTS, "{name}");
        requests
    } else if LONGEST.contains(&name) {
        assert_eq!(was, RECORDED_ROWS / RECORDED_REQUESTS, "{name}");
        rows
    } else if let Some((_, recorded, is)) = OURS.iter().find(|(p, ..)| *p == name) {
        assert_eq!(was, *recorded, "{name}: another number was recorded");
        *is
    } else {
        was
    };
    let n = if BY_HEADS.contains(&name) {
        n * card.heads / WHOLE.heads
    } else {
        n
    };
    // A flag is one byte in the kernel's record and a number of 4 in a contract.
    ArgWire::Scalar {
        value: number(n),
        width: width.max(4),
    }
}

// ---------------------------------------------------------------- the rest, by hand

/// The i32 word of request `r` in `LENS` or `STARTS`, `r` a coordinate of a view or a fact, or the
/// one `after` it.
fn at(b: u64, r: u64, after: i64) -> WordWire {
    word(b, Int, sum(after, &[(1, Dim(r))]))
}

/// `n` i32 words from the start of buffer `b`.
fn words(b: u64, n: i64, written: bool) -> ViewWire {
    rows_of(b, &size(n), 1, 4, (4, I32), written)
}

/// `n` i32 words of scratch: one coordinate, no row of a step.
fn scratch(b: u64, n: i64, written: bool) -> ViewWire {
    view(
        b,
        &[size(n)],
        with(sum(0, &[(4, Dim(0))]), &[]),
        4,
        I32,
        written,
    )
}

/// Row `t` belongs to request `r`: `starts[r] <= t` and `t < starts[r + 1]`. The coordinates of a
/// view of keys: 0 the row, 1 the position, 2 the value of the key row, 3 the request, 4 the page
/// of the request, 5 the row of the page.
fn own() -> Vec<AffineWire> {
    vec![
        with(sum(0, &[(1, Dim(0))]), &[(-1, at(STARTS, 3, 0))]),
        with(sum(-1, &[(-1, Dim(0))]), &[(1, at(STARTS, 3, 1))]),
    ]
}

/// The position of row `t` in its request is `lens[r] - starts[r + 1] + t`: `sign` times it, and
/// `more`.
fn position(sign: i64, constant: i64, more: &[(i64, VarWire)]) -> AffineWire {
    let terms = [&[(sign, Dim(0))][..], more].concat();
    with(
        sum(constant, &terms),
        &[(sign, at(LENS, 3, 0)), (-sign, at(STARTS, 3, 1))],
    )
}

/// The keys (`from` 0) or the values (`from` `v_at`) of the pool, for these rows and requests,
/// where the guards hold. Position `j` lies in row `j % 16` of the page that word `j / 16` of the
/// request's row of the table names.
fn pool(
    card: &Card,
    from: i64,
    rows: LinearWire,
    requests: LinearWire,
    mut guards: Vec<AffineWire>,
) -> ViewWire {
    guards.push(with(
        sum(0, &[(1, Dim(1)), (-PAGE, Dim(4)), (-1, Dim(5))]),
        &[],
    ));
    guards.push(with(
        sum(0, &[(-1, Dim(1)), (PAGE, Dim(4)), (1, Dim(5))]),
        &[],
    ));
    let page = word(TABLE, Int, sum(0, &[(TABLE_ROW, Dim(3)), (1, Dim(4))]));
    let cell = with(
        sum(from, &[(card.kv_row(), Dim(5)), (2, Dim(2))]),
        &[(card.page_bytes(), page)],
    );
    let bounds = [
        rows,
        size(MAX_LEN),
        size(card.kv_row() / 2),
        requests,
        size(TABLE_ROW),
        size(PAGE),
    ];
    ViewWire {
        guards,
        ..view(KV, &bounds, cell, 2, BF16, false)
    }
}

/// Position `j` is behind the row's own.
fn behind() -> AffineWire {
    with(
        sum(-1, &[(1, Dim(1)), (-1, Dim(0))]),
        &[(-1, at(LENS, 3, 0)), (1, at(STARTS, 3, 1))],
    )
}

/// Position `j` is one that the request has.
fn held() -> AffineWire {
    with(sum(-1, &[(-1, Dim(1))]), &[(1, at(LENS, 3, 0))])
}

/// A fact without a coordinate, and one for each `r` below `n`.
fn once(conclusion: AffineWire) -> AssertWire {
    all(&[], &[], conclusion)
}
fn each(n: LinearWire, constant: i64, words: &[(i64, WordWire)]) -> AssertWire {
    all(&[n], &[], with(size(constant), words))
}

/// `word == value` as two facts.
fn is(word: WordWire, value: LinearWire) -> [AssertWire; 2] {
    let minus = LinearWire {
        constant: -value.constant,
        terms: value.terms.iter().map(|(c, v)| (-c, v.clone())).collect(),
        stride_terms: vec![],
    };
    [
        once(with(minus, &[(1, word.clone())])),
        once(with(value, &[(-1, word)])),
    ]
}

/// What both kernels take for granted of the lengths and starts. The first reads them for every
/// captured request; the second for every one that has a row. The rows of a padded request must be
/// none.
fn facts_of_requests(requests: i64) -> Vec<AssertWire> {
    let mut out = vec![
        each(size(requests), 0, &[(1, at(LENS, 0, 0))]),
        each(size(requests), MAX_LEN, &[(-1, at(LENS, 0, 0))]),
        each(size(requests), 0, &[(1, at(STARTS, 0, 0))]),
        each(
            size(requests),
            0,
            &[(1, at(STARTS, 0, 1)), (-1, at(STARTS, 0, 0))],
        ),
        // A request's keys hold those of its rows in this step.
        each(
            live(REQUESTS),
            0,
            &[
                (1, at(LENS, 0, 0)),
                (-1, at(STARTS, 0, 1)),
                (1, at(STARTS, 0, 0)),
            ],
        ),
        all(
            &[live(REQUESTS)],
            &[],
            with(live(ROWS), &[(-1, at(STARTS, 0, 1))]),
        ),
    ];
    out.extend(is(word(STARTS, Int, size(0)), size(0)));
    out.extend(is(word(STARTS, Int, live(REQUESTS)), live(ROWS)));
    out.extend(is(word(STARTS, Int, size(requests)), live(ROWS)));
    out
}

fn contract(card: &Card, class: BatchBucketWire) -> ContractWire {
    let (rows, requests) = (class.tokens as i64, class.requests as i64);
    let launch = |kernel: &str, args: &str| {
        let (sizes, args) = recorded(args);
        let sizes: Vec<i64> = sizes
            .split(' ')
            .map(|n| n.parse().expect("a size"))
            .collect();
        // `w1` has half the threads of the recorded `w2`.
        let threads = if kernel.ends_with("_w1") {
            sizes[3] / 2
        } else {
            sizes[3]
        };
        // The plan numbers the kernels, not the contract.
        LaunchWire {
            kernel: 0,
            rank: 0,
            device: DEVICE,
            digest: table_digest_of(kernel).expect("in the table").to_vec(),
            grid: [sizes[0], 1, 1].map(number).to_vec(),
            block: [threads, 1, 1].map(number).to_vec(),
            peer: None,
            args: args.into_iter().map(|a| argument(card, class, a)).collect(),
            comm: None,
        }
    };
    let counts = |more: [AssertWire; 2]| {
        [
            &within(ROWS, 0, rows)[..],
            &within(REQUESTS, 0, requests),
            &more,
        ]
        .concat()
    };
    let slots = [
        once(with(sum(-requests, &[(1, Param(SLOTS))]), &[])),
        once(with(sum(256, &[(-1, Param(SLOTS))]), &[])),
    ];
    // Of each 32 threads of the schedule's build the last serves no request.
    let threads = if prepare(class).ends_with("_w1") {
        32
    } else {
        64
    };
    // And the pool has the most pages here.
    let served = vec![
        once(with(size(threads - threads / 32 - requests), &[])),
        once(with(size(0), &[])),
    ];
    let entries = sum(0, &[(TABLE_ROW, Param(SLOTS))]);
    let page = || word(TABLE, Int, sum(0, &[(1, Dim(0))]));
    let table = vec![
        each(entries.clone(), 0, &[(1, page())]),
        all(
            &[entries],
            &[],
            with(sum(-1, &[(1, Param(PAGES))]), &[(-1, page())]),
        ),
    ];
    let every = |from| pool(card, from, size(rows), size(requests), vec![held()]);
    let query = |n: &LinearWire| rows_of(Q, n, card.q_row() / 2, card.q_row(), (2, BF16), false);
    let out = |n: &LinearWire| rows_of(OUT, n, card.q_row() / 2, card.q_row(), (2, BF16), true);
    let first = EventWire {
        launches: vec![launch(prepare(class), "fa3_prepare")],
        preds: vec![],
        reads: vec![
            words(STARTS, requests + 1, false),
            words(LENS, requests, false),
        ],
        writes: vec![
            scratch(LENGTHS, requests, true),
            scratch(NEAR, requests, true),
            scratch(COUNTER, 1, true),
        ],
        int_pre: [
            counts(within(PAGES, 1, MAX_PAGES)),
            facts_of_requests(requests),
            slots.to_vec(),
            table,
            served,
        ]
        .concat(),
        int_post: vec![],
    };
    let second = EventWire {
        launches: vec![launch(FORWARD, FORWARD)],
        preds: vec![0],
        reads: vec![
            query(&size(rows)),
            every(0),
            every(card.v_at()),
            words(TABLE, TABLE_ROW * requests, false),
            words(LENS, requests, false),
            words(STARTS, requests + 1, false),
            scratch(LENGTHS, requests, false),
            scratch(NEAR, requests, false),
            scratch(COUNTER, 1, false),
        ],
        writes: vec![
            out(&size(rows)),
            scratch(COUNTER, 1, true),
            view(
                LSE,
                &[size(card.heads), size(1), size(rows)],
                with(sum(0, &[(4 * rows, Dim(0)), (4, Dim(2))]), &[]),
                4,
                F32,
                true,
            ),
        ],
        int_pre: first.int_pre.clone(),
        int_post: vec![],
    };
    let one = |view| PortWire {
        view,
        members: number(1),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    // Row t takes the positions up to its own: `position + 1` of them.
    let seen = |from| PortWire {
        members: position(1, 1, &[]),
        pin: Some(PinWire {
            guards: own(),
            count: live(REQUESTS),
        }),
        ..one(pool(
            card,
            from,
            live(ROWS),
            live(REQUESTS),
            [own(), vec![position(1, 0, &[(-1, Dim(1))])]].concat(),
        ))
    };
    ContractWire {
        events: vec![first, second],
        items: with(live(ROWS), &[]),
        inputs: vec![one(query(&live(ROWS))), seen(0), seen(card.v_at())],
        body: vec![BodyNodeWire {
            op: ATTENTION,
            args: (0..3).map(OperandWire::Input).collect(),
            len: number(card.q_row() / 2),
        }],
        outputs: vec![OutputWire {
            view: out(&live(ROWS)),
            source: OperandWire::Body(0),
            live: vec![],
            pin: None,
        }],
    }
}

/// What the forward loads and gives weight 0: values behind the row's own position. A tile has 64
/// rows of scores, so the rows of 16 tokens; its keys are loaded up to the end of the 128 in which
/// the last of the 16 stands (`get_n_block_min_max`).
fn masked(card: &Card) -> ViewWire {
    let guards = [
        own(),
        vec![behind(), position(1, 15 + 127, &[(-1, Dim(1))]), held()],
    ]
    .concat();
    pool(card, card.v_at(), live(ROWS), live(REQUESTS), guards)
}

// ---------------------------------------------------------------- the comparison

/// The entry of a class for a card with these heads, and its contract there.
fn built(card: &Card, class: BatchBucketWire) -> BuiltWire {
    built_with(card, class, card.page_bytes() as u64).unwrap_or_else(|e| panic!("{class:?}: {e}"))
}

/// The same for a plan whose pool has pages of so many bytes.
fn built_with(
    card: &Card,
    class: BatchBucketWire,
    page_bytes: u64,
) -> Result<BuiltWire, &'static str> {
    let words = [1, card.heads as u64, card.keys as u64, 128, 1, 0, 0, 0];
    let asked: [Op; 1] = [(
        ATTENTION,
        OpModeWire::Compute,
        StepsWire::All,
        &[30, 31, 32],
        128 * card.heads as u64,
    )];
    let (catalog, policy) = (
        catalog(),
        policy(&[("coral/add", &[4096, 2, 0]), ("coral/attention", &words)]),
    );
    let mut need = need(&policy, &asked, class);
    need.state_layout = need.state_layout.map(|s| StateShapeWire {
        unit_stride_bytes: page_bytes,
        ..s
    });
    if card.heads < WHOLE.heads {
        need.part = PartNeedWire::Split {
            axis: AxisWire::Output,
            index: 0,
            count: 2,
        };
    }
    let mut found = catalog.entries.iter().filter(|e| e.covers.matches(&need));
    let Some(entry) = found.next() else {
        return Err("no entry");
    };
    assert!(found.next().is_none(), "two entries for {class:?}");
    assert!(entry.id.contains(prepare(class)), "{class:?}: {}", entry.id);
    entry.build.of(&need)
}

/// The parts of an event that one side has and the other has not, both sides in full, to read a
/// failure by.
fn beside(mine: &ContractWire, hand: &ContractWire) -> String {
    fn only<T: PartialEq + std::fmt::Debug>(what: &str, a: &[T], b: &[T]) -> String {
        let lines = |who: &str, a: &[T], b: &[T]| {
            let odd = a.iter().filter(|x| !b.contains(x));
            odd.map(|x| format!("\n{who} {what}: {x:?}"))
                .collect::<String>()
        };
        lines("contract", a, b) + &lines("by hand", b, a)
    }
    let events = mine.events.iter().zip(&hand.events).map(|(a, b)| {
        only("reads", &a.reads, &b.reads)
            + &only("writes", &a.writes, &b.writes)
            + &only("entry facts", &a.int_pre, &b.int_pre)
            + &only("exit facts", &a.int_post, &b.int_post)
            + &a.launches
                .iter()
                .zip(&b.launches)
                .map(|(a, b)| only("arguments", &a.args, &b.args))
                .collect::<String>()
    });
    events.collect::<String>()
        + &only("ports", &mine.inputs, &hand.inputs)
        + &only("outputs", &mine.outputs, &hand.outputs)
}

/// The kernel of `of` that [`LLAMA_KERNELS`] has run at the size `at`.
fn runs(of: &[KernelApplicability], at: BatchBucketWire) -> &'static str {
    match LLAMA_KERNELS.runs(of, at) {
        Runs::One(k, _) => of[k].name,
        Runs::None => "none",
        Runs::Several => "several",
    }
}

/// Those of [`LLAMA`] in which a card with these heads runs with one split: on one GPU, a token of
/// one request and one of each of 8 and of 32 are cut into several.
fn classes(card: &Card) -> Vec<BatchBucketWire> {
    use coral_kernel_h100::places::{ONE_GPU_ATTENTION, TWO_GPU_ATTENTION};
    let half = card.heads < WHOLE.heads;
    let its = |c: &BatchBucketWire| {
        if half {
            runs(&TWO_GPU_ATTENTION.kernels, *c)
        } else {
            runs(&ONE_GPU_ATTENTION.kernels, *c)
        }
    };
    let names = if half {
        ["fa3_prepare_varlen_w1_half", "fa3_prepare_varlen_w2_half"]
    } else {
        ["fa3_prepare_varlen_w1", "fa3_prepare_varlen_w2"]
    };
    let of = |name| LLAMA.iter().copied().filter(move |c| its(c) == name);
    let all: Vec<_> = names.into_iter().flat_map(of).collect();
    assert_eq!(all.len(), if half { 27 } else { 24 });
    all
}

/// One GPU, and one of two, in every class of theirs. No launch of vLLM's with half the heads is
/// recorded: that the recorded numbers halve where [`BY_HEADS`] says is by reading.
fn cards_and_classes() -> impl Iterator<Item = (&'static Card, BatchBucketWire)> {
    [&WHOLE, &HALF]
        .into_iter()
        .flat_map(|card| classes(card).into_iter().map(move |class| (card, class)))
}

#[test]
fn each_class_has_the_contract_written_by_hand() {
    for (card, class) in cards_and_classes() {
        let mine = built(card, class);
        let sorted = |c| normal(c).unwrap_or_else(|e| panic!("{class:?}: {e}"));
        let (a, b) = (sorted(mine.contract), sorted(contract(card, class)));
        assert_eq!(
            differ(&a, &b),
            [""; 0],
            "{} heads, {class:?}{}",
            card.heads,
            beside(&a, &b)
        );
        let said: BTreeMap<_, _> = mine
            .buffers
            .iter()
            .map(|b| (b.role.as_str(), b.bytes))
            .collect();
        let (rows, requests, heads) = (class.tokens, class.requests, card.heads as u64);
        let bytes = [
            ("out", Some(256 * heads * rows)),
            ("q", Some(256 * heads * rows)),
            ("kv", None),
            // A row of 8,192 words for each of the plan's 32 requests.
            ("table", Some(32 * 4 * 8192)),
            ("lens", Some(4 * requests)),
            ("starts", Some(4 * requests + 4)),
            ("lengths", Some(4 * requests)),
            ("near", Some(4 * requests)),
            ("counter", Some(4)),
            ("lse", Some(4 * heads * rows)),
        ];
        assert_eq!(said, BTreeMap::from(bytes), "{class:?}");
        // The block table alone is kept from one step to the next. The schedule is dead after the
        // unit; the LSE, written and never read, is no scratch by the catalog's word.
        assert!(
            mine.binding.item_index.words.is_empty(),
            "an item is a row of the step"
        );
        for b in &mine.buffers {
            let scratch = ["lengths", "near", "counter"].contains(&b.role.as_str());
            assert_eq!(
                (b.persistent, b.scratch, b.rank),
                (b.role == "table", scratch, None),
                "{}",
                b.role
            );
        }
    }
}

/// The addresses hold for pages of 64 KiB alone, on one of two GPUs for 32 KiB, so a plan whose
/// pool has others gets no contract.
#[test]
fn a_pool_with_other_pages_is_refused() {
    let no = Some("no variant of the contract has the page stride of the plan's pool");
    for (card, class) in cards_and_classes() {
        let refused = [65_536, 32_768, 131_072].map(|bytes| built_with(card, class, bytes).err());
        let want = if card.heads == 32 {
            [None, no, no]
        } else {
            [no, None, no]
        };
        assert_eq!(refused, want, "{} heads, {class:?}", card.heads);
    }
}

/// Each rule that changes a recorded argument meets one, so a misspelt name is found.
#[test]
fn every_rule_names_a_recorded_argument() {
    let (first, second) = (recorded("fa3_prepare").1, recorded(FORWARD).1);
    assert_eq!((first.len(), second.len()), (29, 186));
    let names: Vec<&str> = first.iter().chain(&second).map(|(n, ..)| *n).collect();
    for rule in BY_ROWS
        .iter()
        .chain(&BY_REQUESTS)
        .chain(&BY_HEADS)
        .chain(&LONGEST)
        .chain(OURS.iter().map(|(n, ..)| n))
    {
        assert_eq!(names.iter().filter(|n| *n == rule).count(), 1, "{rule}");
    }
}

/// The tile that the contract counts with is the one that the build was made for: its symbol names
/// the scheduler's numbers.
#[test]
fn the_tile_is_the_builds() {
    let path = format!(
        "{}/kernels/sm90-fa3/manifests/{FORWARD}.manifest",
        env!("CARGO_MANIFEST_DIR")
    );
    let manifest = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let tile = attention::M64;
    let said = format!(
        "VarlenDynamicPersistentTileSchedulerILi{}ELi{}E",
        tile.QUERIES, tile.KEYS
    );
    assert!(
        manifest
            .lines()
            .any(|l| l.starts_with("symbol ") && l.contains(&said)),
        "{said}"
    );
}

#[test]
fn the_masked_cells_are_the_rest_of_the_tiles() {
    let (rows, requests, pages, slots) = (ROWS, REQUESTS, PAGES, SLOTS);
    for (variant, card, class) in [
        (0, &WHOLE, (8, 8)),
        (1, &WHOLE, (32, 512)),
        (2, &HALF, (8, 8)),
        (3, &HALF, (32, 512)),
    ] {
        let variant = attention::fa3::variant(
            variant,
            rows,
            class.1,
            requests,
            class.0,
            pages,
            MAX_PAGES as usize,
            slots,
        )
        .expect("a row");
        let views = variant.masked().expect("views");
        // A codec has the contract's own number here, not a plan's.
        assert_eq!(
            views,
            [ViewWire {
                codec: views[0].codec,
                ..masked(card)
            }]
        );
    }
}

/// One number changed in the contract is found at its field.
#[test]
fn one_changed_number_is_named() {
    let class = BatchBucketWire {
        requests: 32,
        tokens: 512,
    };
    let (mine, hand) = (built(&WHOLE, class).contract, contract(&WHOLE, class));
    let changed = |change: fn(&mut ContractWire)| {
        let mut c = mine.clone();
        change(&mut c);
        differ(
            &normal(c).expect("sorted"),
            &normal(hand.clone()).expect("sorted"),
        )
    };
    let named = |found: Vec<String>, name: &str| {
        assert!(
            found.iter().any(|f| f.starts_with(name)),
            "{name}: {found:?}"
        )
    };
    // The schedule's two arrays exchanged, keys and values exchanged, the counter of another
    // buffer.
    named(
        changed(|c| c.events[0].launches[0].args.swap(21, 25)),
        "argument",
    );
    named(
        changed(|c| c.events[1].launches[0].args.swap(17, 24)),
        "argument",
    );
    named(
        changed(|c| c.events[1].preds.clear()),
        "number of earlier events",
    );
    named(
        changed(|c| c.events[1].reads.truncate(5)),
        "number of reads",
    );
    named(
        changed(|c| c.events[0].writes.truncate(2)),
        "number of writes",
    );
    named(changed(|c| c.inputs[1].view.guards.truncate(2)), "port");
    named(
        changed(|c| c.events[1].launches[0].grid[0] = number(131)),
        "launch",
    );
}

/// **Which attention runs on each side of every border, with the numbers written out**: a limit
/// moved by one is red here. Steps are `(requests, rows)`.
#[test]
fn the_attention_changes_at_these_steps() {
    use coral_kernel_h100::places::{ONE_GPU_ATTENTION, SPLIT_ONCE, TWO_GPU_ATTENTION};
    let size = |requests, rows| BatchBucketWire {
        requests,
        tokens: rows,
    };
    let one = |(requests, rows)| runs(&ONE_GPU_ATTENTION.kernels, size(requests, rows));
    let (w1, w2) = ("fa3_prepare_varlen_w1", "fa3_prepare_varlen_w2");
    assert_eq!(one((1, 1)), "fa3_prepare_varlen_w1_split");
    assert_eq!(
        [(8, 8), (3, 8)].map(one),
        ["fa3_prepare_varlen_w1_split_8"; 2]
    );
    assert_eq!(
        [(32, 32), (3, 32)].map(one),
        ["fa3_prepare_varlen_w2_split"; 2]
    );
    assert_eq!(
        [
            (2, 2),
            (7, 7),
            (2, 8),
            (9, 9),
            (31, 31),
            (2, 32),
            (31, 33),
            (31, 512)
        ]
        .map(one),
        [w1; 8]
    );
    assert_eq!([(32, 33), (32, 512), (62, 512)].map(one), [w2; 3]);
    assert_eq!(one((63, 512)), "none");
    let two = |(requests, rows)| runs(&TWO_GPU_ATTENTION.kernels, size(requests, rows));
    assert_eq!(
        [(1, 1), (31, 31), (31, 2048)].map(two),
        ["fa3_prepare_varlen_w1_half"; 3]
    );
    assert_eq!(
        [(32, 32), (62, 2048)].map(two),
        ["fa3_prepare_varlen_w2_half"; 2]
    );
    assert_eq!(two((63, 2048)), "none");
    let once = |(requests, rows)| runs(&SPLIT_ONCE.kernels, size(requests, rows));
    let words = [(1, 1), (2, 2), (4, 4), (8, 8), (32, 32), (32, 512)].map(once);
    let of = ["w1.r1", "w1.r2", "w1.r4", "w1.r8", "w2.r32", "w2.r512"]
        .map(|n| format!("fa3_prepare_varlen_{n}"));
    assert_eq!(words, of.each_ref().map(String::as_str));
    // A step of 3 rows has numbers of its own, one of 2 rows for one request too, and more requests
    // than the schedule lays have none.
    assert_eq!(
        [(3, 3), (1, 2), (2, 4), (62, 512), (63, 512)].map(once),
        ["none", "none", "none", &of[5], "none"]
    );
}

/// Which of the tests' step sizes for Llama each kernel serves on one GPU, written out.
#[test]
fn each_attention_serves_these_steps() {
    use coral_kernel_h100::places::ONE_GPU_ATTENTION;
    let sizes = |name: &str| {
        let takes = |c: &&BatchBucketWire| runs(&ONE_GPU_ATTENTION.kernels, **c) == name;
        LLAMA
            .iter()
            .filter(takes)
            .map(|r| (r.requests, r.tokens))
            .collect::<Vec<_>>()
    };
    assert_eq!(sizes("fa3_prepare_varlen_w1_split"), [(1, 1)]);
    assert_eq!(sizes("fa3_prepare_varlen_w1_split_8"), [(8, 8)]);
    assert_eq!(sizes("fa3_prepare_varlen_w2_split"), [(32, 32)]);
    let words = [2, 4, 12, 16, 24].map(|n| (n, n));
    let alone = [512, 640, 768, 944, 1280, 1536, 1872, 2048].map(|n| (1, n));
    assert_eq!(
        sizes("fa3_prepare_varlen_w1"),
        [&words[..], &alone[..]].concat()
    );
    let prompts = [64, 128, 256, 512, 640, 768, 944, 1280, 1536, 1872, 2048].map(|n| (32, n));
    assert_eq!(sizes("fa3_prepare_varlen_w2"), prompts);
}

/// Each kernel of a family is the entry of its name, at the step sizes that its rules give it and
/// at no other.
#[test]
fn each_kernel_of_a_family_is_the_entry_of_its_name() {
    use coral_kernel_h100::places::{ONE_GPU_ATTENTION, TWO_GPU_ATTENTION};
    let entries = catalog().entries;
    let half = PartPatternWire::Split {
        axis: AxisWire::Output,
        count: 2,
    };
    let one = ONE_GPU_ATTENTION
        .kernels
        .map(|k| (k.name, PartPatternWire::Whole))
        .to_vec();
    let two = TWO_GPU_ATTENTION.kernels.map(|k| (k.name, half)).to_vec();
    for (name, part) in [one, two].concat() {
        let its = |c: &BatchBucketWire| {
            let of = if part == half {
                runs(&TWO_GPU_ATTENTION.kernels, *c)
            } else {
                runs(&ONE_GPU_ATTENTION.kernels, *c)
            };
            of == name
        };
        let rows: Vec<_> = LLAMA.iter().copied().filter(its).collect();
        let of: Vec<_> = entries
            .iter()
            .filter(|e| e.id == format!("coral.h100/{name}"))
            .collect();
        let covers: Vec<_> = of
            .iter()
            .map(|e| (&e.covers.buckets[..], &e.covers.parts[..]))
            .collect();
        assert_eq!(covers, [(&rows[..], &[part][..])], "{name}");
    }
}
