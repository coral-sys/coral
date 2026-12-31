//! The joins of two GPUs and of four on NCCL, each contract whole and in every class of rows
//! against one written here by hand: the sum of all ranks' partial rows, the head's logits side by
//! side, over the picks and over every row, the copy of the experts' numbers, and the choice among
//! what four GPUs found.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod hand;

use coral_kernel_h100::contracts::rows::collective::{
    choice_of_parts_join, expert_ids_join, head_join, sum_join,
};
use coral_kernel_h100::declared::table_digest_of;
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire, ParamIxWire};
use coral_plan_schema::kernel::*;
use coral_plan_schema::normal::normal;
use coral_plan_schema::select::SelectError;
use hand::*;
use AssertWire::Distinct;
use VarWire::{Dim, Param};

const OPS: [(&str, &[u64]); 7] = [
    ("coral/lookup", &[1, 128_256, 4096]),
    ("coral/add", &[4096, 2, 0]),
    ("coral/concat", &[1, 64_128, 64_128]),
    ("coral/add", &[4096, 4, 0]),
    ("coral/concat", &[1, 32_320, 32_320, 32_320, 32_320]),
    ("coral/routed-choice", &[256, 6]),
    ("coral/choice-of-parts", &[4, 512]),
];
/// The place of 32-bit floats in [`policy`].
const F32: u64 = 0;
/// The devices of rank 0, rank 1 and so on.
const RANKS: [u64; 4] = [DEVICE, 12, 13, 14];
const SUM: &str = "nccl_all_reduce_sum_h4096_bf16";
const GATHER: &str = "nccl_all_gather_w2_vh64128_bf16";

/// The joins of one model.
struct Model {
    /// How many ranks they are over.
    world: u64,
    sum: &'static str,
    gather: &'static str,
    permute: &'static str,
    /// The values of a row that a rank adds, and those of a rank's logits.
    width: i64,
    shard: i64,
    /// The two operations in [`OPS`].
    ops: [u64; 2],
    /// Its row in the text of the sum, and its two in that of the logits: over the picks and over
    /// every row.
    rows: (usize, [usize; 2]),
}

const LLAMA: Model = Model {
    world: 2,
    sum: SUM,
    gather: GATHER,
    permute: "logits_permute_bf16_w2_vh64128",
    width: 4096,
    shard: 64_128,
    ops: [1, 2],
    rows: (0, [0, 1]),
};
/// A quarter of 129,280 words a rank.
const FOUR: Model = Model {
    world: 4,
    sum: "nccl_all_reduce_sum_w4_h4096_bf16",
    gather: "nccl_all_gather_w4_vh32320_bf16",
    permute: "logits_permute_bf16_w4_vh32320",
    width: 4096,
    shard: 32_320,
    ops: [3, 4],
    rows: (1, [2, 3]),
};

/// Rank `q`'s launch of `build`. The calls of all ranks are on the plan's one communicator,
/// number 0.
fn launch(build: &str, q: usize, grid: [i64; 2], block: i64, args: Vec<ArgWire>) -> LaunchWire {
    LaunchWire {
        kernel: 0,
        rank: q as u64,
        device: RANKS[q],
        digest: table_digest_of(build).expect("a digest").to_vec(),
        grid: [grid[0], grid[1], 1].map(number).to_vec(),
        block: [block, 1, 1].map(number).to_vec(),
        peer: None,
        args,
        comm: build.starts_with("nccl_").then_some(0),
    }
}

/// `n` rows of `wide` values from byte `from` of buffer `b`, a row every `stride` bytes.
fn rows_at(b: u64, n: &LinearWire, wide: i64, from: i64, stride: i64, written: bool) -> ViewWire {
    let at = with(sum(from, &[(stride, Dim(0)), (2, Dim(2))]), &[]);
    view(b, &[n.clone(), size(1), size(wide)], at, 2, BF16, written)
}

fn port(view: ViewWire) -> PortWire {
    PortWire {
        view,
        members: number(1),
        zero: vec![],
        mirror: None,
        pin: None,
    }
}

/// One node of all ranks' ports, and its value on each rank.
fn all_of(op: u64, len: i64, outputs: Vec<ViewWire>) -> (Vec<BodyNodeWire>, Vec<OutputWire>) {
    let args = (0..outputs.len() as u64).map(OperandWire::Input).collect();
    let node = BodyNodeWire {
        op,
        args,
        len: number(len),
    };
    let out = |view| OutputWire {
        view,
        source: OperandWire::Body(0),
        live: vec![],
        pin: None,
    };
    (vec![node], outputs.into_iter().map(out).collect())
}

/// `ncclAllReduce(part, part, rows * width, ncclBfloat16, ncclSum)`: rank `q`'s rows in buffer `q`,
/// in place.
fn summed(m: &Model, rows: i64) -> ContractWire {
    let part = |b, n: &LinearWire, written| rows_at(b, n, m.width, 0, 2 * m.width, written);
    let (every, some) = (size(rows), live(ROWS));
    let call = |q| {
        launch(
            m.sum,
            q as usize,
            [1, 1],
            1,
            vec![pointer(q, 0), long(rows * m.width)],
        )
    };
    let each = |n: &LinearWire, written| {
        (0..m.world)
            .map(|b| part(b, n, written))
            .collect::<Vec<_>>()
    };
    let (body, outputs) = all_of(m.ops[0], m.width, each(&some, true));
    ContractWire {
        events: vec![EventWire {
            launches: (0..m.world).map(call).collect(),
            preds: vec![],
            reads: each(&every, false),
            writes: each(&every, true),
            int_pre: within(ROWS, 0, rows).to_vec(),
            int_post: vec![],
        }],
        items: with(some.clone(), &[]),
        inputs: each(&some, false).into_iter().map(port).collect(),
        body,
        outputs,
    }
}

/// `ncclAllGather(shard, gathered, rows * vh)`, then
/// `coral_logits_permute(in, out, rows, vh, world)` on each rank. Buffers, for `W` ranks: rank
/// `q`'s shard `q`, its gathered copy `W + q`, its logits `2 W + q`, and with `picked` the table
/// `3 W`, which no launch is given.
fn joined(m: &Model, rows: i64, live_rows: ParamIxWire, picked: bool) -> ContractWire {
    let (vh, w) = (m.shard, m.world);
    let world = i64::try_from(w).expect("ranks");
    let shard = |b, n: &LinearWire| rows_at(b, n, vh, 0, 2 * vh, false);
    let whole = |b, n: &LinearWire, written| rows_at(b, n, world * vh, 0, 2 * world * vh, written);
    let (every, some) = (size(rows), live(live_rows));
    let mut facts = within(live_rows, 0, rows).to_vec();
    if picked {
        let row = |by| (by, word(3 * w, WordKindWire::I32, sum(0, &[(1, Dim(0))])));
        facts.push(all(
            std::slice::from_ref(&some),
            &[],
            with(size(0), &[row(1)]),
        ));
        facts.push(all(
            std::slice::from_ref(&some),
            &[],
            with(sum(-1, &[(1, Param(ROWS))]), &[row(-1)]),
        ));
        facts.push(Distinct {
            rank: 1,
            bounds: vec![some.clone()],
            guards: vec![],
            value: with(size(0), &[row(1)]),
        });
    }
    let call = |q| {
        launch(
            m.gather,
            q as usize,
            [1, 1],
            1,
            vec![pointer(q, 0), pointer(w + q, 0), long(rows * vh)],
        )
    };
    // On each rank, rank 0's rows and then rank 1's, and so on.
    let blocks = (0..w).flat_map(|q| (0..world).map(move |p| (w + q, p)));
    let gather = EventWire {
        launches: (0..w).map(call).collect(),
        preds: vec![],
        reads: (0..w).map(|b| shard(b, &every)).collect(),
        writes: blocks
            .map(|(b, p)| rows_at(b, &every, vh, p * rows * 2 * vh, 2 * vh, true))
            .collect(),
        int_pre: facts,
        int_post: vec![],
    };
    let permute = |q: u64| EventWire {
        launches: vec![launch(
            m.permute,
            q as usize,
            [rows, world],
            256,
            vec![
                pointer(w + q, 0),
                pointer(2 * w + q, 0),
                long(rows),
                long(vh),
                long(world),
            ],
        )],
        preds: vec![0],
        reads: vec![whole(w + q, &every, false)],
        writes: vec![whole(2 * w + q, &every, true)],
        int_pre: within(live_rows, 0, rows).to_vec(),
        int_post: vec![],
    };
    let (body, outputs) = all_of(
        m.ops[1],
        world * vh,
        (2 * w..3 * w).map(|b| whole(b, &some, true)).collect(),
    );
    ContractWire {
        events: std::iter::once(gather).chain((0..w).map(permute)).collect(),
        items: with(some.clone(), &[]),
        inputs: (0..w).map(|b| port(shard(b, &some))).collect(),
        body,
        outputs,
    }
}

/// The need of one operation over the values of `world` ranks.
fn needed<'a>(
    policy: &'a PolicyWire,
    world: u64,
    (op, len): (u64, u64),
    steps: StepsWire,
    class: BatchBucketWire,
) -> NeedWire<'a> {
    static PARTS: [u64; 4] = [20, 21, 22, 23];
    let ops: [Op; 1] = [(
        op,
        OpModeWire::Compute,
        steps,
        &PARTS[..world as usize],
        len,
    )];
    NeedWire {
        ranks: RANKS[..world as usize].to_vec(),
        ..need(policy, &ops, class)
    }
}

/// The classes of one GPU's plan of Llama.
fn classes() -> Vec<BatchBucketWire> {
    let all = catalog()
        .by_id("coral.h100/ind_2069f144")
        .expect("a kernel of every class")
        .covers
        .buckets
        .clone();
    assert_eq!(all.len(), 27);
    all
}

fn sorted(c: ContractWire) -> ContractWire {
    normal(c).expect("sorted")
}

/// Each contract made from the text, at the class, beside the one written by hand: the sum, the
/// logits of the picks, those of every row.
fn made(m: &Model, class: BatchBucketWire) -> [(&'static str, ContractWire, ContractWire); 3] {
    let policy = policy(&OPS);
    let count = |n: u64| {
        (
            usize::try_from(n).expect("rows"),
            i64::try_from(n).expect("rows"),
        )
    };
    let long = |n: i64| u64::try_from(n).expect("a size");
    let ((steps, all_rows), (picks, most)) = (count(class.tokens), count(class.requests));
    let ([add, concat], (sum_row, [picked, every])) = (m.ops, m.rows);
    let sum = needed(
        &policy,
        m.world,
        (add, long(m.width)),
        StepsWire::All,
        class,
    );
    let words = (concat, m.world * long(m.shard));
    let by_picks = needed(&policy, m.world, words, StepsWire::Emitting, class);
    let by_rows = needed(&policy, m.world, words, StepsWire::All, class);
    [
        (
            "sum",
            filled!(sum_join::variant(sum_row, ROWS, steps), &sum),
            summed(m, all_rows),
        ),
        (
            "picks",
            filled!(head_join::variant(picked, PICKS, picks, ROWS), &by_picks),
            joined(m, most, PICKS, true),
        ),
        (
            "rows",
            filled!(head_join::variant(every, ROWS, steps, ROWS), &by_rows),
            joined(m, all_rows, ROWS, false),
        ),
    ]
}

#[test]
fn each_join_is_the_one_written_by_hand_in_every_class() {
    for (model, classes) in [(LLAMA, classes()), (FOUR, classes())] {
        for class in classes {
            for (name, mine, hand) in made(&model, class) {
                assert_eq!(
                    differ(&sorted(mine), &sorted(hand)),
                    [""; 0],
                    "{name} of {} over {} at {class:?}",
                    model.width,
                    model.world
                );
            }
        }
    }
}

/// **The catalog gives a join for the two halves of one value alone.** A residual sum has the same
/// operation and size, and one GPU has one rank: each is refused by name.
#[test]
fn a_join_is_given_for_the_two_halves_of_one_value_alone() {
    let (catalog, policy) = (catalog(), policy(&OPS));
    let class = BatchBucketWire {
        requests: 32,
        tokens: 512,
    };
    let half = |base, sub| NodeIdWire {
        base: NodeIxWire(base),
        sub,
    };
    for (mut need, first) in [
        (needed(&policy, 2, (1, 4096), StepsWire::All, class), SUM),
        (
            needed(&policy, 2, (2, 128_256), StepsWire::Emitting, class),
            GATHER,
        ),
    ] {
        let own = need.ops[0].node.base.0;
        let refused =
            |need: &NeedWire<'_>| match catalog.select(need).map(|pick| pick.entry.id.clone()) {
                Err(SelectError::NotBuilt(id, why)) if id.contains(first) => why,
                other => panic!("{first}: {other:?}"),
            };
        let no = "the combine does not join the parts of its node";
        for others in [
            [half(20, 0), half(21, 0)],
            [half(own, 2), half(own, 1)],
            [half(own, 1), half(21, 0)],
        ] {
            need.ops[0].inputs = others.to_vec();
            assert_eq!(refused(&need), no, "{first}: {others:?}");
        }
        need.ops[0].inputs = vec![half(own, 1), half(own, 2)];
        let given = catalog
            .select(&need)
            .map(|pick| pick.entry.id.clone())
            .expect("a contract");
        assert!(given.contains(first), "{first}: {given}");
        need.ranks.truncate(1);
        assert_eq!(
            refused(&need),
            "a joint contract needs a plan of as many ranks as it has",
            "{first}"
        );
    }
}

/// What two ranks can get wrong and still agree in every size: each is found at its field.
#[test]
fn a_mistake_between_the_ranks_is_named() {
    type Mistake = (usize, fn(&mut ContractWire), &'static str);
    let mistakes: [Mistake; 6] = [
        // The sum over one rank's part twice; a rank that keeps its own part.
        (0, |c| c.body[0].args[1] = OperandWire::Input(0), "node 0"),
        (
            0,
            |c| c.outputs[1].source = OperandWire::Input(1),
            "output 1",
        ),
        // The shards in the other order: in the value, and on one rank in the permute's rows.
        (1, |c| c.body[0].args.swap(0, 1), "node 0"),
        (
            1,
            |c| c.events[2].launches[0].args[1] = pointer(4, 0),
            "argument 1",
        ),
        // A permute that does not wait for the gather.
        (1, |c| c.events[1].preds.clear(), "number of earlier events"),
        // One rank's rows of the gathered copy at the live count's place.
        (
            2,
            |c| c.events[0].launches[1].args[2] = long(64_128),
            "argument 2",
        ),
    ];
    for (nth, change, field) in mistakes {
        let (name, mut mine, hand) = made(
            &LLAMA,
            BatchBucketWire {
                requests: 32,
                tokens: 256,
            },
        )[nth]
            .clone();
        change(&mut mine);
        let found = differ(&sorted(mine), &sorted(hand));
        assert!(
            found.iter().any(|f| f == field),
            "{name}: {field} is not in {found:?}"
        );
    }
}

/// **What only a third and a fourth rank can get wrong**: a sum that takes the third part twice and
/// forgets rank 3, a rank 3 that keeps its own part, a gather that puts the last two shards in the
/// other order, a permute told of two ranks, a rank 3 that is not in the call; and of the experts'
/// numbers, a rank 3 that reads its own block, not rank 0's, or whose copy lands on rank 2.
#[test]
fn a_part_that_forgets_rank_3_is_named() {
    type Mistake = (usize, fn(&mut ContractWire), &'static str);
    let mistakes: [Mistake; 8] = [
        (0, |c| c.body[0].args[3] = OperandWire::Input(2), "node 0"),
        (
            0,
            |c| c.outputs[3].source = OperandWire::Input(3),
            "output 3",
        ),
        (1, |c| c.body[0].args.swap(2, 3), "node 0"),
        (
            1,
            |c| c.events[4].launches[0].args[4] = long(2),
            "argument 4",
        ),
        // The fields are compared by place: where the fourth launch would begin stands what comes
        // behind the launches.
        (
            0,
            |c| c.events[0].launches.truncate(3),
            "number of earlier events",
        ),
        (
            3,
            |c| c.events[0].launches.truncate(3),
            "number of earlier events",
        ),
        (
            3,
            |c| c.outputs[3].view.cells[0].offset.linear.constant += 3 * 32 * 4 * 6,
            "output 3",
        ),
        (
            3,
            |c| c.events[0].launches[3].args[1] = pointer(6, 0),
            "argument 1",
        ),
    ];
    let policy = policy(&OPS);
    let copy = filled!(
        expert_ids_join::variant(SIX_ON_FOUR.row, ROWS, 32),
        &choice_copied(&policy, &SIX_ON_FOUR, 32)
    );
    let mut joins = made(
        &FOUR,
        BatchBucketWire {
            requests: 32,
            tokens: 256,
        },
    )
    .to_vec();
    joins.push(("experts", copy, copied(&SIX_ON_FOUR, 32)));
    for (nth, change, field) in mistakes {
        let (name, mut mine, hand) = joins[nth].clone();
        change(&mut mine);
        let found = differ(&sorted(mine), &sorted(hand));
        assert!(
            found.iter().any(|f| f.contains(field)),
            "{name}: {field} is not in {found:?}"
        );
    }
}

/// The copy of the experts' numbers over `world` ranks: its call, how many experts a row has, its
/// row in the text, and the choice in [`OPS`].
struct Copy {
    world: u64,
    gather: &'static str,
    top: i64,
    row: usize,
    op: u64,
}

const SIX_ON_FOUR: Copy = Copy {
    world: 4,
    gather: "nccl_all_gather_w4_vh6_i32",
    top: 6,
    row: 0,
    op: 5,
};

/// `ncclAllGather(send, recv, rows * top, ncclInt32)`. Buffers: rank `q`'s list `q`, what it gets
/// `W + q` of `W` ranks. Rank 0's live rows are the one port, and each rank's output is that port,
/// in the first block. Nothing is said of the other ranks' lists and of their blocks, and no range
/// of the numbers.
fn copied(c: &Copy, rows: i64) -> ContractWire {
    let (w, top) = (c.world, c.top);
    let (every, some) = (size(rows), live(ROWS));
    let list = |b, n: &LinearWire| rows_of(b, n, top, 4 * top, (4, I32), false);
    let block = |b, p: i64, n: &LinearWire| {
        let at = with(
            sum(p * rows * 4 * top, &[(4 * top, Dim(0)), (4, Dim(2))]),
            &[],
        );
        view(b, &[n.clone(), size(1), size(top)], at, 4, I32, true)
    };
    let call = |q| {
        launch(
            c.gather,
            q as usize,
            [1, 1],
            1,
            vec![pointer(q, 0), pointer(w + q, 0), long(rows * top)],
        )
    };
    let blocks = (0..w).flat_map(|q| (0..w as i64).map(move |p| (w + q, p)));
    let out = |b| OutputWire {
        view: block(b, 0, &some),
        source: OperandWire::Input(0),
        live: vec![],
        pin: None,
    };
    ContractWire {
        events: vec![EventWire {
            launches: (0..w).map(call).collect(),
            preds: vec![],
            reads: (0..w).map(|b| list(b, &every)).collect(),
            writes: blocks.map(|(b, p)| block(b, p, &every)).collect(),
            int_pre: within(ROWS, 0, rows).to_vec(),
            int_post: vec![],
        }],
        items: with(some.clone(), &[]),
        inputs: vec![port(list(0, &some))],
        body: vec![],
        outputs: (w..2 * w).map(out).collect(),
    }
}

/// What a plan asks for the copy: the choice, which GPU 0 made, once more in its place on each GPU.
fn choice_copied<'a>(policy: &'a PolicyWire, c: &Copy, rows: i64) -> NeedWire<'a> {
    let class = BatchBucketWire {
        requests: rows as u64,
        tokens: rows as u64,
    };
    let ops: [Op; 1] = [(
        c.op,
        OpModeWire::Gather,
        StepsWire::All,
        &[100],
        c.top as u64,
    )];
    NeedWire {
        ranks: RANKS[..c.world as usize].to_vec(),
        ..need(policy, &ops, class)
    }
}

#[test]
fn the_experts_numbers_of_gpu_0_are_copied_to_every_gpu_and_nothing_more_is_said() {
    let policy = policy(&OPS);
    let c = SIX_ON_FOUR;
    for rows in [1, 2, 4, 8, 32, 512, 2_048] {
        let mine = filled!(
            expert_ids_join::variant(c.row, ROWS, rows as usize),
            &choice_copied(&policy, &c, rows)
        );
        assert_eq!(
            differ(&sorted(mine), &sorted(copied(&c, rows))),
            [""; 0],
            "{rows} rows on {}",
            c.world
        );
    }
}

/// `ncclAllGather(told, gathered, rows * 1,024, ncclFloat32)`, then
/// `coral_v4_last_choice(in, list, rows, 4, 512)` on each rank. Buffers, for 4 ranks: what rank `q`
/// found `q`, its gathered copy `4 + q`, its list `8 + q`.
fn chosen_of_four(rows: i64) -> ContractWire {
    const W: u64 = 4;
    const TOLD: i64 = 2 * 512;
    let (every, some) = (size(rows), live(ROWS));
    let row = |b, n: &LinearWire, from: i64, wide: i64, kind, written| {
        view(
            b,
            &[n.clone(), size(1), size(wide)],
            with(sum(from, &[(4 * wide, Dim(0)), (4, Dim(2))]), &[]),
            4,
            kind,
            written,
        )
    };
    let gather = EventWire {
        launches: (0..W)
            .map(|q| {
                let args = vec![pointer(q, 0), pointer(W + q, 0), long(rows * TOLD)];
                launch("nccl_all_gather_w4_vh1024_f32", q as usize, [1, 1], 1, args)
            })
            .collect(),
        preds: vec![],
        reads: (0..W)
            .map(|b| row(b, &every, 0, TOLD, F32, false))
            .collect(),
        writes: (0..W)
            .flat_map(|q| (0..W as i64).map(move |p| (W + q, p)))
            .map(|(b, p)| row(b, &every, p * rows * 4 * TOLD, TOLD, F32, true))
            .collect(),
        int_pre: within(ROWS, 0, rows).to_vec(),
        int_post: vec![],
    };
    let last = |q: u64| EventWire {
        launches: vec![launch(
            "v4_last_choice_i32",
            q as usize,
            [rows, 1],
            1024,
            vec![
                pointer(W + q, 0),
                pointer(2 * W + q, 0),
                int(rows),
                int(4),
                int(512),
            ],
        )],
        preds: vec![0],
        // Part by part, each by the cells that the copy of it was written by.
        reads: (0..W as i64)
            .map(|p| row(W + q, &every, p * rows * 4 * TOLD, TOLD, F32, false))
            .collect(),
        writes: vec![row(2 * W + q, &every, 0, 512, I32, true)],
        int_pre: within(ROWS, 0, rows).to_vec(),
        int_post: vec![],
    };
    let (body, mut outputs) = all_of(
        6,
        512,
        (2 * W..3 * W)
            .map(|b| row(b, &some, 0, 512, I32, true))
            .collect(),
    );
    // What a rank chooses from is the very value of each part, so the plan has it on all four.
    let copy = |(q, p): (u64, u64)| OutputWire {
        view: row(W + q, &some, p as i64 * rows * 4 * TOLD, TOLD, F32, true),
        source: OperandWire::Input(p),
        live: vec![],
        pin: None,
    };
    outputs.extend((0..W).flat_map(|q| (0..W).map(move |p| (q, p))).map(copy));
    ContractWire {
        events: std::iter::once(gather).chain((0..W).map(last)).collect(),
        items: with(some.clone(), &[]),
        inputs: (0..W)
            .map(|b| port(row(b, &some, 0, TOLD, F32, false)))
            .collect(),
        body,
        outputs,
    }
}

/// `c` with its outputs in the order of their buffers and places: a plan finds each by what it
/// says, and the contract's text gives them in the order of its buffers' names.
fn by_place(mut c: ContractWire) -> ContractWire {
    c.outputs.sort_by_key(|o| {
        (
            o.view.cells[0].buffer.0,
            o.view.cells[0].offset.linear.constant,
        )
    });
    c
}

/// **One choice of the text lies on all four ranks**, each of which made it from the gathered copy.
/// Planted: a rank that reads its own part alone, one that counts the rows of another class, a list
/// that is said of the others but not of rank 2, and the parts in another order: a number names its
/// entry in the whole row, but the text gives input `k` the entries of part `k`.
#[test]
fn every_gpu_makes_the_last_choice_among_the_four_parts() {
    type Mistake = (fn(&mut ContractWire), &'static str);
    let policy = policy(&OPS);
    let need = |rows: i64| {
        let class = BatchBucketWire {
            requests: rows as u64,
            tokens: rows as u64,
        };
        needed(&policy, 4, (6, 512), StepsWire::All, class)
    };
    for rows in [1, 6, 8, 32, 512, 2_048] {
        let mine = filled!(
            choice_of_parts_join::variant(0, ROWS, rows as usize),
            &need(rows)
        );
        assert_eq!(
            differ(
                &by_place(sorted(mine)),
                &by_place(sorted(chosen_of_four(rows)))
            ),
            [""; 0],
            "{rows} rows"
        );
    }
    /// The output that stands in buffer `b`, `n` of them before it.
    fn at(c: &mut ContractWire, b: u64, n: usize) -> &mut OutputWire {
        c.outputs
            .iter_mut()
            .filter(|o| o.view.cells[0].buffer == BufferIxWire(b))
            .nth(n)
            .expect("an output")
    }
    let mistakes: [Mistake; 7] = [
        (
            |c| c.events[2].launches[0].args[0] = pointer(1, 0),
            "argument 0",
        ),
        (|c| c.events[3].launches[0].args[2] = int(4), "argument 2"),
        (
            |c| at(c, 10, 0).view.cells[0].buffer = BufferIxWire(6),
            "output ",
        ),
        (|c| c.body[0].args.swap(0, 1), "node 0"),
        // A copy of another part, one that is left out, and a launch that reads a part less.
        (|c| at(c, 5, 1).source = OperandWire::Input(2), "output "),
        (
            |c| c.outputs.retain(|o| o.source != OperandWire::Input(3)),
            "outputs",
        ),
        (|c| c.events[2].reads.truncate(3), "read"),
    ];
    for (change, field) in mistakes {
        let mut mine = filled!(choice_of_parts_join::variant(0, ROWS, 8), &need(8));
        change(&mut mine);
        let found = differ(
            &by_place(sorted(mine)),
            &by_place(sorted(chosen_of_four(8))),
        );
        assert!(
            found.iter().any(|f| f.contains(field)),
            "{field} is not in {found:?}"
        );
    }
}

/// Planted: GPU 1 keeps the list that nobody wrote there, by its own block or by its own port; a
/// row too few; and a range that no copy can state.
#[test]
fn a_wrong_copy_of_the_experts_numbers_is_named() {
    type Mistake = (fn(&mut ContractWire), &'static str);
    let policy = policy(&OPS);
    let mistakes: [Mistake; 4] = [
        (
            |c| c.outputs[1].view.cells[0].offset.linear.constant += 4 * 32,
            "output 1",
        ),
        (
            |c| c.inputs[0].view.cells[0].buffer = BufferIxWire(1),
            "port 0",
        ),
        (
            |c| c.events[0].launches[1].args[2] = long(3 * 6),
            "argument 2",
        ),
        (
            |c| c.events[0].int_post = within(ROWS, 0, 4).to_vec(),
            "number of exit facts",
        ),
    ];
    for (change, field) in mistakes {
        let mut mine = filled!(
            expert_ids_join::variant(0, ROWS, 4),
            &choice_copied(&policy, &SIX_ON_FOUR, 4)
        );
        change(&mut mine);
        let found = differ(&sorted(mine), &sorted(copied(&SIX_ON_FOUR, 4)));
        assert!(
            found.iter().any(|f| f.contains(field)),
            "{field} is not in {found:?}"
        );
    }
}
