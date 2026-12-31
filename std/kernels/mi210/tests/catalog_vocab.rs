//! Selection for the small kernels and the joins of the Llama 3.1 8B plans on one GPU and on two,
//! with the graph's op words (format word 0 = bf16): in every class the catalog picks the served
//! norm, fused add + norm, gated activation, embedding gather, rope rows, sampler, all-reduce and
//! all-gather entries. Each pick builds; its binding has one target per port and output and one
//! body node per body node, its body follows the need's input order, and every launch pointer is in
//! the event's reads or writes. The fused add + norm names the sum's copy 2 for later readers.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use common::catalog;
use coral_kernel_mi210::catalog::TARGET;
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{NodeIxWire, ParamIxWire};
use coral_plan_schema::kernel::*;
use coral_plan_schema::select::SelectError;
use common::slots::unlisted_pointers;

fn row(id: &str, words: Vec<u64>) -> RegisteredSpecWire {
    RegisteredSpecWire {
        id: id.into(),
        attributes: words,
    }
}

/// Op rows: 0 rms-norm, 1 add, 2 gated-silu, 3 lookup (embedding), 4 lookup (rope table), 5
/// repeat-slice cos, 6 sample, 7 repeat-slice sin, 8 concat (the head's halves).
fn policy() -> PolicyWire {
    PolicyWire {
        ops: vec![
            row("coral/rms-norm", vec![1, 4096, 1, 100_000, 0]),
            row("coral/add", vec![4096, 2, 0]),
            row("coral/gated-silu", vec![14336, 0]),
            row("coral/lookup", vec![1, 128_256, 4096]),
            row("coral/lookup", vec![1, 131_072, 128]),
            row("coral/repeat-slice", vec![128, 0, 64, 2]),
            row("coral/sample", vec![128_256]),
            row("coral/repeat-slice", vec![128, 64, 64, 2]),
            row("coral/concat", vec![1, 64_128, 64_128]),
        ],
        codecs: Vec::from(
            [
                "coral/bf16",
                "coral/f32",
                "coral/i32",
                "coral/i64",
                "coral/u32",
            ]
            .map(|c| row(c, vec![])),
        ),
        decode: Vec::new(),
        laws: Vec::new(),
        parts: Vec::new(),
    }
}

/// Op row `op` at node `10 + k` (`k` its place in the need), reading nodes `100 + 10 k + i`.
fn need_op(k: u64, op: u64, len: u64, inputs: u64) -> NeedOpWire {
    NeedOpWire {
        steps: StepsWire::All,
        node: NodeIdWire {
            base: NodeIxWire(10 + k),
            sub: 0,
        },
        mode: OpModeWire::Compute,
        inputs: (0..inputs)
            .map(|i| NodeIdWire {
                base: NodeIxWire(100 + 10 * k + i),
                sub: 0,
            })
            .collect(),
        op,
        len,
    }
}

/// The sample op, which only emitting steps run.
fn sample_op() -> NeedOpWire {
    NeedOpWire {
        steps: StepsWire::Emitting,
        ..need_op(0, 6, 1, 3)
    }
}

/// The gather of the final norm's value (node 10), then the head's matmul would follow.
fn gather_op() -> NeedOpWire {
    NeedOpWire {
        mode: OpModeWire::Gather,
        ..need_op(0, 0, 4096, 2)
    }
}

fn need(policy: &PolicyWire, ops: Vec<NeedOpWire>, rows: (u64, u64)) -> NeedWire<'_> {
    NeedWire {
        ranks: vec![0],
        leaves: &[],
        policy,
        target: TARGET.into(),
        ops,
        bucket: BatchBucketWire {
            requests: rows.0,
            tokens: rows.1,
        },
        max_picked_tokens: rows.0,
        item: ItemFormWire::Row,
        part: PartNeedWire::Whole,
        second_state_layout: None,
        state_layout: None,
        params: vec![
            ("pages".into(), ParamIxWire(0)),
            ("rows".into(), ParamIxWire(1)),
            ("requests".into(), ParamIxWire(2)),
            ("picks".into(), ParamIxWire(3)),
        ],
        rank: 0,
        device: 0,
    }
}

/// Classes of one GPU: decode 1 to 32 rows, two steps with draft tokens, then 32 rows at 64 to 2048
/// tokens.
fn classes() -> Vec<(u64, u64)> {
    [1, 2, 4, 8, 12, 16, 24, 32]
        .map(|r| (r, r))
        .into_iter()
        .chain([(1, 2), (31, 32)])
        .chain([64, 128, 256, 384, 512, 768, 1024, 1536, 2048].map(|t| (32, t)))
        .collect()
}

/// The rope table row at the position, its two repeat-slices (both reading that row), then a norm.
fn rope_ops() -> Vec<NeedOpWire> {
    let mut ops = vec![
        need_op(0, 4, 128, 2),
        need_op(1, 5, 128, 1),
        need_op(2, 7, 128, 1),
        need_op(3, 0, 4096, 2),
    ];
    ops[1].inputs = vec![NodeIdWire {
        base: NodeIxWire(10),
        sub: 0,
    }];
    ops[2].inputs = vec![NodeIdWire {
        base: NodeIxWire(10),
        sub: 0,
    }];
    ops
}

/// An add, then a norm of that sum.
fn add_norm_ops() -> Vec<NeedOpWire> {
    let mut ops = vec![need_op(0, 1, 4096, 2), need_op(1, 0, 4096, 2)];
    ops[1].inputs[0] = NodeIdWire {
        base: NodeIxWire(10),
        sub: 0,
    };
    ops
}

/// The pick for `ops` at `rows`: its entry name, after the structural checks.
fn pick(p: &PolicyWire, ops: Vec<NeedOpWire>, rows: (u64, u64)) -> (String, usize, BuiltWire) {
    let n = need(p, ops, rows);
    let c = catalog();
    let got = c.select(&n).unwrap_or_else(|e| panic!("{rows:?}: {e:?}"));
    let (id, covered, b) = (got.entry.id.clone(), got.covered, got.built);
    common::assert_launch_digests(&id, &b);
    let k = &b.contract;
    assert_eq!(b.binding.inputs.len(), k.inputs.len(), "{id}");
    assert_eq!(b.binding.outputs.len(), k.outputs.len(), "{id}");
    assert_eq!(b.binding.body_nodes.len(), k.body.len(), "{id}");
    assert_eq!(
        b.buffers.len(),
        b.buffers
            .iter()
            .map(|r| r.buffer.0)
            .max()
            .map_or(0, |m| m as usize + 1),
        "{id}"
    );
    for e in &k.events {
        assert_eq!(
            unlisted_pointers(e),
            Vec::new(),
            "{id}: a pointer no read or write names"
        );
    }
    // Every port feeding a body node is the need's input of that position (the graph's input
    // order).
    for (bi, body) in k.body.iter().enumerate() {
        let consumer = &b.binding.body_nodes[bi];
        let op = n
            .ops
            .iter()
            .find(|o| o.node.base == consumer.base)
            .expect("a covered node");
        assert_eq!(body.args.len(), op.inputs.len(), "{id}: body node {bi}");
        for (a, arg) in body.args.iter().enumerate() {
            if let OperandWire::Input(port) = arg {
                assert_eq!(
                    b.binding.inputs[*port as usize].node.base, op.inputs[a].base,
                    "{id}: body {bi} arg {a}"
                );
            }
        }
    }
    (
        id.trim_start_matches("coral.mi210/").to_string(),
        covered,
        b,
    )
}

#[test]
fn one_gpu_selects_the_served_vocab_kernels() {
    let p = policy();
    for rows in classes() {
        let norm = pick(
            &p,
            vec![need_op(0, 0, 4096, 2), need_op(1, 3, 4096, 2)],
            rows,
        );
        assert_eq!((norm.0.as_str(), norm.1), ("ind_86034d73", 1), "{rows:?}");
        let fused = pick(&p, add_norm_ops(), rows);
        assert_eq!((fused.0.as_str(), fused.1), ("ind_5727e995", 2), "{rows:?}");
        let act = pick(&p, vec![need_op(0, 2, 14336, 2)], rows);
        assert_eq!(act.0, "ind_267af156", "{rows:?}");
        let embed = pick(&p, vec![need_op(0, 3, 4096, 2)], rows);
        assert_eq!(embed.0, "embed_gather_bf16", "{rows:?}");
        let rope = pick(&p, rope_ops(), rows);
        assert_eq!(
            (rope.0.as_str(), rope.1),
            ("rope_rows_gather_bf16", 3),
            "{rows:?}"
        );
        let s = pick(&p, vec![sample_op()], rows);
        assert_eq!(s.0, "sample_bf16", "{rows:?}");
        // At a class where every row emits, the need may ask for the sample over all steps: keyed
        // by row, no table.
        let all = catalog()
            .select(&need(&p, vec![need_op(0, 6, 1, 3)], rows))
            .map(|got| got.entry.id.clone());
        if rows.1 == rows.0 {
            let (id, _, b) = pick(&p, vec![need_op(0, 6, 1, 3)], rows);
            assert_eq!(id, "sample_bf16.rows", "{rows:?}");
            assert!(b.binding.inputs.iter().all(|t| t.index.words.is_empty()));
            assert!(b.buffers.iter().all(|r| r.role != "pick_rows"));
        } else {
            assert!(matches!(all, Err(SelectError::Uncovered(_))), "{rows:?}");
        }
        // The gather of the final norm's value: head_rows at the mixed classes; none at a decode
        // class (every row a pick).
        let g = catalog()
            .select(&need(&p, vec![gather_op()], rows))
            .map(|got| got.entry.id.clone());
        if rows.1 > rows.0 {
            assert_eq!(
                pick(&p, vec![gather_op()], rows).0,
                "head_rows_bf16",
                "{rows:?}"
            );
        } else {
            assert!(matches!(g, Err(SelectError::Uncovered(_))), "{rows:?}");
        }
    }
}

#[test]
fn fused_add_norm_names_the_sum_copy_for_later_readers() {
    let p = policy();
    let (_, _, b) = pick(&p, add_norm_ops(), (8, 8));
    let subs: Vec<(u64, u64)> = b
        .binding
        .body_nodes
        .iter()
        .map(|n| (n.base.0, n.sub))
        .collect();
    assert_eq!(subs, vec![(10, 1), (11, 0), (10, 2)]);
    let outs: Vec<(u64, u64)> = b
        .binding
        .outputs
        .iter()
        .map(|t| (t.node.base.0, t.node.sub))
        .collect();
    assert_eq!(outs, vec![(11, 0), (10, 2)]);
    // Its five buffers are five values, no output over an input: the two addends, the weight, the
    // normed rows, the sum.
    let buffer = |v: &ViewWire| v.cells[0].buffer.0;
    let k = &b.contract;
    let all: Vec<u64> = k
        .inputs
        .iter()
        .map(|p| buffer(&p.view))
        .chain(k.outputs.iter().map(|o| buffer(&o.view)))
        .collect();
    assert_eq!(all, [0, 1, 2, 3, 4]);
    assert_eq!(
        b.buffers
            .iter()
            .map(|r| r.role.as_str())
            .collect::<Vec<_>>(),
        ["a", "b", "w", "y", "sum"]
    );
    // The norm weight is the norm's second input.
    assert_eq!(b.binding.inputs[2].node.base.0, 111);
    // A weight port has the load step's key (-1, 0); the row ports (-2, t).
    assert_eq!(b.binding.inputs[2].group.linear.constant, -1);
    assert!(
        b.binding.inputs[2].index.linear.terms.is_empty()
            && b.binding.inputs[2].index.linear.constant == 0
    );
    assert!(b.binding.inputs[..2]
        .iter()
        .all(|t| t.group.linear.constant == -2));
}

#[test]
fn the_sampler_keys_each_pick_by_its_row_in_the_pick_table() {
    let p = policy();
    let (_, _, b) = pick(&p, vec![sample_op()], (32, 512));
    // Item key and every port and output key: group -2, index the pick table's word W[j] (buffer 4,
    // i32, coordinate 0).
    let is_w = |a: &AffineWire| {
        a.linear.constant == 0
            && a.linear.terms.is_empty()
            && a.words.len() == 1
            && a.words[0].0 == 1
            && a.words[0].1.buffer.0 == 4
            && matches!(a.words[0].1.kind, WordKindWire::I32)
    };
    assert!(is_w(&b.binding.item_index));
    assert!(b
        .binding
        .inputs
        .iter()
        .chain(&b.binding.outputs)
        .all(|t| is_w(&t.index)));
    // 32 picks (the class's requests), live picks the 'picks' parameter; the pick table is homed by
    // its role.
    assert!(matches!(
        b.contract.items.linear.terms[..],
        [(1, VarWire::Param(ParamIxWire(3)))]
    ));
    assert!(b
        .buffers
        .iter()
        .any(|r| r.role == "pick_rows" && r.bytes == Some(32 * 4)));
}

#[test]
fn a_plan_without_the_u32_codec_is_refused_by_name() {
    let mut p = policy();
    p.codecs.pop();
    let n = need(&p, vec![need_op(0, 3, 4096, 2)], (1, 1));
    assert!(matches!(
        catalog().select(&n),
        Err(SelectError::NotBuilt(_, "the plan has no coral/u32 codec"))
    ));
}

#[test]
fn fused_entries_refuse_needs_whose_nodes_do_not_connect() {
    let p = policy();
    // A norm that reads another value than the add before it.
    let n = need(
        &p,
        vec![need_op(0, 1, 4096, 2), need_op(1, 0, 4096, 2)],
        (8, 8),
    );
    assert!(matches!(
        catalog().select(&n),
        Err(SelectError::NotBuilt(
            _,
            "an operation of the need does not read the one it follows in the contract"
        ))
    ));
    // Repeat-slices of another value than the looked-up row.
    let n = need(
        &p,
        vec![
            need_op(0, 4, 128, 2),
            need_op(1, 5, 128, 1),
            need_op(2, 7, 128, 1),
        ],
        (8, 8),
    );
    assert!(matches!(
        catalog().select(&n),
        Err(SelectError::NotBuilt(
            _,
            "an operation of the need does not read the one it follows in the contract"
        ))
    ));
}

#[test]
fn the_gather_keys_each_pick_by_its_row_and_copies_the_norm_value() {
    let p = policy();
    let (_, _, b) = pick(&p, vec![gather_op()], (32, 512));
    let k = &b.contract;
    assert!(k.body.is_empty() && matches!(k.outputs[0].source, OperandWire::Input(0)));
    // The port and the output both name the gathered node at (-2, W[j]), W the pick table (buffer
    // 0, role pick_rows).
    for t in b.binding.inputs.iter().chain(&b.binding.outputs) {
        assert_eq!(t.node.base, NodeIxWire(10));
        assert_eq!(t.index.words.len(), 1);
        assert_eq!(t.index.words[0].1.buffer.0, 0);
    }
    assert_eq!(b.buffers[0].role, "pick_rows");
    // An entry for every step is not chosen for the emitting sample, nor the Compute norm for the
    // gather.
    let all_steps = need(&p, vec![need_op(0, 6, 1, 3)], (32, 512));
    assert!(matches!(
        catalog().select(&all_steps),
        Err(SelectError::Uncovered(_))
    ));
}

/// A two-rank need (devices 1 and 2) for a combine of node 10's two parts.
fn joint(p: &PolicyWire, op: u64, len: u64, steps: StepsWire, rows: (u64, u64)) -> NeedWire<'_> {
    let parts = vec![
        NodeIdWire {
            base: NodeIxWire(10),
            sub: 1,
        },
        NodeIdWire {
            base: NodeIxWire(10),
            sub: 2,
        },
    ];
    let mut n = need(
        p,
        vec![NeedOpWire {
            steps,
            inputs: parts,
            ..need_op(0, op, len, 0)
        }],
        rows,
    );
    n.ranks = vec![1, 2];
    n
}

/// Classes of two GPUs: decode 1 to 32 rows, two steps with draft tokens, 32 requests with their
/// prompts, and a prompt alone.
fn tp2_classes() -> Vec<(u64, u64)> {
    let mut c: Vec<(u64, u64)> = [1, 2, 4, 8, 12, 16, 24, 32].map(|r| (r, r)).to_vec();
    c.extend([(1, 2), (31, 32)]);
    c.extend([64, 128, 256, 384, 512, 768, 1024, 1536, 2048].map(|t| (32, t)));
    c.extend([256, 384, 512, 768, 1024, 1536, 2048].map(|t| (1, t)));
    c
}

fn check_joint(b: &BuiltWire, id: &str, events: usize) {
    let k = &b.contract;
    assert_eq!(k.events.len(), events, "{id}");
    for e in &k.events {
        assert_eq!(unlisted_pointers(e), Vec::new(), "{id}");
    }
    // The gather or the all-reduce launches on both ranks' devices, from the need.
    let devices: Vec<u64> = k.events[0].launches.iter().map(|l| l.device).collect();
    assert_eq!(devices, vec![1, 2], "{id}");
    // Both outputs name the joined node itself (sub 0), one per rank.
    assert!(
        b.binding
            .outputs
            .iter()
            .all(|t| t.node.base == NodeIxWire(10) && t.node.sub == 0),
        "{id}"
    );
    assert_eq!(
        b.binding
            .inputs
            .iter()
            .map(|t| t.node.sub)
            .collect::<Vec<_>>(),
        vec![1, 2],
        "{id}"
    );
    assert!(
        b.buffers.iter().all(|r| r.rank.is_some()),
        "{id}: every buffer names its rank"
    );
}

#[test]
fn two_gpus_join_a_row_split_sum_by_the_in_place_all_reduce() {
    let p = policy();
    for rows in tp2_classes() {
        let n = joint(&p, 1, 4096, StepsWire::All, rows);
        let c = catalog();
        let got = c.select(&n).unwrap_or_else(|e| panic!("{rows:?}: {e:?}"));
        assert_eq!(
            got.entry.id, "coral.mi210/rccl_tree_all_reduce_sum_h4096_bf16",
            "{rows:?}"
        );
        check_joint(&got.built, "all-reduce", 1);
        // In place: each rank's one buffer holds its part, then the sum.
        let k = &got.built.contract;
        assert_eq!(
            k.inputs[0].view.cells[0].buffer,
            k.outputs[0].view.cells[0].buffer
        );
        assert_eq!(
            got.built.buffers.iter().map(|r| r.rank).collect::<Vec<_>>(),
            vec![Some(0), Some(1)]
        );
    }
    // A residual add (two different values) is not a combine.
    let mut n = joint(&p, 1, 4096, StepsWire::All, (8, 8));
    n.ops[0].inputs[1] = NodeIdWire {
        base: NodeIxWire(11),
        sub: 0,
    };
    assert!(matches!(
        catalog().select(&n),
        Err(SelectError::NotBuilt(
            _,
            "the combine does not join the parts of its node"
        ))
    ));
    // One rank only: refused by name.
    let mut n = joint(&p, 1, 4096, StepsWire::All, (8, 8));
    n.ranks = vec![1];
    assert!(matches!(
        catalog().select(&n),
        Err(SelectError::NotBuilt(
            _,
            "a joint contract needs a plan of as many ranks as it has"
        ))
    ));
}

#[test]
fn two_gpus_join_the_head_shards_by_the_all_gather_then_the_permute() {
    let p = policy();
    for rows in tp2_classes() {
        let steps = if rows.1 == rows.0 {
            StepsWire::All
        } else {
            StepsWire::Emitting
        };
        let n = joint(&p, 8, 128_256, steps, rows);
        let c = catalog();
        let got = c.select(&n).unwrap_or_else(|e| panic!("{rows:?}: {e:?}"));
        let picked = rows.1 != rows.0;
        let want = if picked {
            "coral.mi210/rccl_tree_all_gather_w2_vh64128_bf16+logits_permute_bf16_w2_vh64128"
        } else {
            "coral.mi210/rccl_tree_all_gather_w2_vh64128_bf16+logits_permute_bf16_w2_vh64128.rows"
        };
        assert_eq!(got.entry.id, want, "{rows:?}");
        check_joint(&got.built, want, 3);
        let k = &got.built.contract;
        // The gather, then one permute a rank after it; the body is the concatenation of the two
        // shards.
        assert!(k.events[1].preds == vec![0] && k.events[2].preds == vec![0]);
        assert_eq!(k.body.len(), 1);
        assert!(matches!(
            k.body[0].args[..],
            [OperandWire::Input(0), OperandWire::Input(1)]
        ));
        assert!(k
            .outputs
            .iter()
            .all(|o| matches!(o.source, OperandWire::Body(0))));
        // The gathered rows are internal scratch; with picks, the item key reads the pick table
        // (buffer 6).
        assert!(got
            .built
            .buffers
            .iter()
            .filter(|r| r.role.starts_with("gathered"))
            .all(|r| r.scratch));
        assert_eq!(
            got.built.binding.item_index.words.len(),
            usize::from(picked),
            "{rows:?}"
        );
    }
}

/// A two-rank need for rank `rank`'s copy of `ops` (devices 1 and 2).
fn copy_need(p: &PolicyWire, ops: Vec<NeedOpWire>, rows: (u64, u64), rank: u64) -> NeedWire<'_> {
    let mut n = need(p, ops, rows);
    n.ranks = vec![1, 2];
    n.part = PartNeedWire::Copy { rank, count: 2 };
    n.rank = rank;
    n.device = rank + 1;
    n
}

#[test]
fn two_gpus_copy_the_replicated_nodes_on_each_rank() {
    let p = policy();
    for rows in tp2_classes() {
        for rank in 0..2 {
            let c = catalog();
            let pick = |ops: Vec<NeedOpWire>| {
                let n = copy_need(&p, ops, rows, rank);
                let got = c
                    .select(&n)
                    .unwrap_or_else(|e| panic!("{rows:?} rank {rank}: {e:?}"));
                for e in &got.built.contract.events {
                    assert_eq!(unlisted_pointers(e), Vec::new());
                    assert!(
                        e.launches
                            .iter()
                            .all(|l| l.rank == rank && l.device == rank + 1),
                        "{rows:?}"
                    );
                }
                (
                    got.entry.id.trim_start_matches("coral.mi210/").to_string(),
                    got.built,
                )
            };
            let (id, b) = pick(vec![need_op(0, 0, 4096, 2), need_op(1, 3, 4096, 2)]);
            assert_eq!(id, "ind_86034d73.copy");
            assert_eq!(
                (b.binding.body_nodes[0].sub, b.binding.outputs[0].node.sub),
                (1, 1),
                "the local copy sub"
            );
            let (id, b) = pick(add_norm_ops());
            assert_eq!(id, "ind_5727e995.copy");
            let subs: Vec<(u64, u64)> = b
                .binding
                .body_nodes
                .iter()
                .map(|n| (n.base.0, n.sub))
                .collect();
            assert_eq!(subs, vec![(10, 1), (11, 1), (10, 2)]);
            assert_eq!(
                pick(vec![need_op(0, 3, 4096, 2)]).0,
                "embed_gather_bf16.copy"
            );
            assert_eq!(pick(rope_ops()).0, "rope_rows_gather_bf16.copy");
        }
    }
}

#[test]
fn two_gpus_split_the_gated_activation_by_columns() {
    let mut p = policy();
    p.ops.push(row("coral/gated-silu", vec![7168, 0]));
    for rank in 0..2 {
        let mut n = need(&p, vec![need_op(0, 9, 7168, 2)], (32, 512));
        n.part = PartNeedWire::Split {
            axis: AxisWire::Output,
            index: rank,
            count: 2,
        };
        n.ranks = vec![1, 2];
        let c = catalog();
        let got = c.select(&n).expect("the half");
        assert_eq!(got.entry.id, "coral.mi210/ind_da55bf16");
    }
}

/// `k` gives picks on rank 0 alone: every launch is on rank 0 and device `device`, every output
/// comes from those launches' one write, and no port is another rank's copy.
fn on_rank_0_alone(k: &ContractWire, device: u64) -> Result<(), &'static str> {
    if !k
        .events
        .iter()
        .flat_map(|e| &e.launches)
        .all(|l| (l.rank, l.device) == (0, device))
    {
        return Err("a launch on another rank");
    }
    if k.inputs.iter().any(|p| p.mirror.is_some()) {
        return Err("a port that is another rank's copy");
    }
    match (&k.events[..], &k.outputs[..]) {
        ([e], [o]) if e.writes.len() == 1 && e.writes[0].cells == o.view.cells => Ok(()),
        _ => Err("not one event with one output"),
    }
}

/// The sampler's op at a class: every step's where every row emits, else the emitting steps'.
fn sample_op_at(rows: (u64, u64)) -> NeedOpWire {
    if rows.0 == rows.1 {
        need_op(0, 6, 1, 3)
    } else {
        sample_op()
    }
}

/// At every two-GPU class the catalog gives the sampler that a plan on rank 0's GPU alone gets: the
/// same contract, binding and buffers.
#[test]
fn two_gpus_sample_on_rank_0_with_the_one_gpu_contract() {
    let (p, c) = (policy(), catalog());
    for rows in tp2_classes() {
        let on = |ranks: Vec<u64>| {
            let n = NeedWire {
                device: ranks[0],
                ranks,
                ..need(&p, vec![sample_op_at(rows)], rows)
            };
            let got = c.select(&n).unwrap_or_else(|e| panic!("{rows:?}: {e:?}"));
            (got.entry.id.clone(), got.built)
        };
        let (one, two) = (on(vec![1]), on(vec![1, 2]));
        assert_eq!(one, two, "{rows:?}");
        assert_eq!(on_rank_0_alone(&two.1.contract, 1), Ok(()), "{rows:?}");
        // The pick table is the gather's on the same rank: the builder homes it by rank and role.
        let tables = two
            .1
            .buffers
            .iter()
            .filter(|r| r.role == "pick_rows")
            .count();
        assert_eq!(tables, usize::from(rows.0 != rows.1), "{rows:?}");
    }
}

/// No entry samples on a second rank: a copy of the sampler for either rank is not covered.
#[test]
fn no_entry_samples_a_copy_on_each_rank() {
    let (p, c) = (policy(), catalog());
    for rows in tp2_classes() {
        for rank in 0..2 {
            let n = copy_need(&p, vec![sample_op_at(rows)], rows, rank);
            assert!(
                matches!(c.select(&n), Err(SelectError::Uncovered(_))),
                "{rows:?} rank {rank}"
            );
        }
    }
}

/// Control: the sampler's contract widened to claim rank 1's picks too, each way it could, is not
/// on rank 0 alone.
#[test]
fn a_sampler_that_claims_both_ranks_is_told_apart() {
    let (p, c) = (policy(), catalog());
    let mut n = need(&p, vec![sample_op()], (32, 512));
    (n.ranks, n.device) = (vec![1, 2], 1);
    let k = c.select(&n).expect("the sampler").built.contract;
    let with = |change: fn(&mut ContractWire)| {
        let mut k = k.clone();
        change(&mut k);
        on_rank_0_alone(&k, 1)
    };
    assert_eq!(with(|_| ()), Ok(()));
    assert_eq!(
        with(|k| k.outputs.push(k.outputs[0].clone())),
        Err("not one event with one output")
    );
    assert_eq!(
        with(|k| k.inputs[2].mirror = Some(1)),
        Err("a port that is another rank's copy")
    );
    let second = |k: &mut ContractWire| {
        let mut e = k.events[0].clone();
        (e.launches[0].rank, e.launches[0].device) = (1, 2);
        k.events.push(e);
    };
    assert_eq!(with(second), Err("a launch on another rank"));
}

#[test]
fn two_gpus_gather_each_ranks_copy_of_the_final_norm() {
    let p = policy();
    for rows in tp2_classes() {
        for rank in 0..2 {
            // The builder gives the gather the whole value (sub 0), as it gives every copy unit its
            // nodes.
            let n = copy_need(&p, vec![gather_op()], rows, rank);
            let c = catalog();
            let got = c.select(&n);
            if rows.1 == rows.0 {
                assert!(
                    matches!(got, Err(SelectError::Uncovered(_))),
                    "{rows:?}: no gather where every row emits"
                );
                continue;
            }
            let got = got.unwrap_or_else(|e| panic!("{rows:?}: {e:?}"));
            assert_eq!(got.entry.id, "coral.mi210/head_rows_bf16.copy");
            let b = &got.built;
            // The port and the output name the rank's copy: the local sub 1, which the builder maps
            // to that rank's.
            assert!(
                b.binding
                    .inputs
                    .iter()
                    .chain(&b.binding.outputs)
                    .all(|t| t.node.sub == 1),
                "{rows:?} rank {rank}"
            );
            // The names read rank 0's copy of the pick table: buffer 0 (the kernel's own) on rank
            // 0, buffer 4 (rank 0's, which no launch gets) on rank 1.
            let names = if rank == 0 { 0 } else { 4 };
            let keys = std::iter::once(&b.binding.item_index).chain(
                b.binding
                    .inputs
                    .iter()
                    .chain(&b.binding.outputs)
                    .map(|t| &t.index),
            );
            assert!(
                keys.flat_map(|a| &a.words)
                    .all(|(_, w)| w.buffer.0 == names),
                "{rows:?} rank {rank}"
            );
            let first = b.buffers.iter().find(|r| r.buffer.0 == 4);
            assert_eq!(
                first.map(|r| (r.role.as_str(), r.rank)),
                (rank == 1).then_some(("pick_rows", Some(0)))
            );
            assert!(b.contract.events[0]
                .launches
                .iter()
                .all(|l| l.device == rank + 1));
        }
    }
}

#[test]
fn launch_names_give_each_launch_its_table_row() {
    use coral_kernel_mi210::declared::table_digest_of;
    use common::launch_names;
    assert_eq!(
        launch_names("coral.mi210/ind_86034d73"),
        vec!["ind_86034d73"]
    );
    assert_eq!(
        launch_names("coral.mi210/ind_86034d73.copy"),
        vec!["ind_86034d73"]
    );
    assert_eq!(
        launch_names("coral.mi210/sample_bf16.rows"),
        vec!["sample_bf16"]
    );
    let pair = [
        "vua_decode_bf16_qh16_g4_d128_p16_s16_r32",
        "vua_reduce_bf16_qh16_g4_d128_s16",
    ];
    assert_eq!(launch_names(&format!("coral.mi210/{}", pair[0])), pair);
    let joint = launch_names(
        "coral.mi210/rccl_tree_all_gather_w2_vh64128_bf16+logits_permute_bf16_w2_vh64128",
    );
    assert_eq!(
        joint,
        vec![
            "rccl_tree_all_gather_w2_vh64128_bf16",
            "logits_permute_bf16_w2_vh64128"
        ]
    );
    // Every launch of every entry the catalog lists has its row of the table.
    for e in &catalog().entries {
        for name in launch_names(&e.id) {
            if name.starts_with("lt_l31_") {
                continue; // a matmul entry's id names its product; each pick has its own row (tests/products.rs)
            }
            assert!(
                table_digest_of(name).is_some(),
                "{}: no row for {name}",
                e.id
            );
        }
    }
}

/// Negative control of the per-launch check: a launch whose digest is not its own entry's row is
/// refused.
#[test]
#[should_panic(expected = "carries another digest")]
fn a_launch_with_another_entrys_digest_is_refused() {
    let p = policy();
    let (_, _, mut b) = pick(&p, vec![need_op(0, 3, 4096, 2)], (1, 1));
    b.contract.events[0].launches[0].digest[0] ^= 1;
    common::assert_launch_digests("coral.mi210/embed_gather_bf16", &b);
}

/// Whether `t` names the load step: group -1, index 0, as the graph's edge to a weight does.
fn names_the_load_step(t: &TargetWire) -> bool {
    let only = |a: &AffineWire, c: i64| {
        a.linear.constant == c
            && a.linear.terms.is_empty()
            && a.linear.stride_terms.is_empty()
            && a.words.is_empty()
    };
    only(&t.group, -1) && only(&t.index, 0)
}

/// q, k and v of one layer (op rows 9 and 10, matmul words `[1, N, K, 0]`), each reading the norm's
/// rows (node 100) and its own weight part.
fn qkv_ops() -> Vec<NeedOpWire> {
    let mut ops = vec![
        need_op(0, 9, 4096, 2),
        need_op(1, 10, 1024, 2),
        need_op(2, 10, 1024, 2),
    ];
    for o in &mut ops[1..] {
        o.inputs[0] = NodeIdWire {
            base: NodeIxWire(100),
            sub: 0,
        };
    }
    ops
}

/// The ports of `b` that break the weight-key rule: a port reading a weight (in these fixtures an
/// op's second input, except the add's and the gated activation's, op rows 1 and 2, whose second
/// inputs are rows) must name the load step; every other port must not. Also an error when no port
/// reads a weight.
fn weight_key_errors(ops: &[NeedOpWire], b: &BuiltWire) -> Vec<String> {
    let weights: Vec<NodeIxWire> = ops
        .iter()
        .filter(|o| o.inputs.len() == 2 && o.op != 1 && o.op != 2)
        .map(|o| o.inputs[1].base)
        .collect();
    let mut errors: Vec<String> = b
        .binding
        .inputs
        .iter()
        .enumerate()
        .filter(|(_, t)| names_the_load_step(t) != weights.contains(&t.node.base))
        .map(|(port, t)| format!("port {port} on node {:?}", t.node.base))
        .collect();
    if !b
        .binding
        .inputs
        .iter()
        .any(|t| weights.contains(&t.node.base))
    {
        errors.push("no weight port".into());
    }
    errors
}

/// Every port that reads a weight names the load step (group -1, index 0) and every other port
/// names a row, in each served pick and its 2-GPU copy: the norm weight, the fused add + norm's
/// weight, the embedding table, the rope table and the matmul weight parts.
#[test]
fn every_weight_port_names_the_load_step() {
    let mut p = policy();
    p.ops.push(row("coral/matmul", vec![1, 4096, 4096, 0]));
    p.ops.push(row("coral/matmul", vec![1, 1024, 4096, 0]));
    let norm = || vec![need_op(0, 0, 4096, 2), need_op(1, 3, 4096, 2)];
    let embed = || vec![need_op(0, 3, 4096, 2)];
    let replicated: [(&str, &dyn Fn() -> Vec<NeedOpWire>); 4] = [
        ("norm", &norm),
        ("add+norm", &add_norm_ops),
        ("embed", &embed),
        ("rope", &rope_ops),
    ];
    let mut one_gpu = Vec::from(replicated);
    one_gpu.push(("qkv", &qkv_ops));
    let c = catalog();
    for rows in classes() {
        for (name, ops) in &one_gpu {
            let got = c
                .select(&need(&p, ops(), rows))
                .unwrap_or_else(|e| panic!("{name} {rows:?}: {e:?}"));
            assert_eq!(
                weight_key_errors(&ops(), &got.built),
                Vec::<String>::new(),
                "{} {rows:?}",
                got.entry.id
            );
        }
    }
    for rows in tp2_classes() {
        for rank in 0..2 {
            for (name, ops) in &replicated {
                let n = copy_need(&p, ops(), rows, rank);
                let got = c
                    .select(&n)
                    .unwrap_or_else(|e| panic!("{name} {rows:?} rank {rank}: {e:?}"));
                let id = &got.entry.id;
                assert_eq!(
                    weight_key_errors(&ops(), &got.built),
                    Vec::<String>::new(),
                    "{id} {rows:?} rank {rank}"
                );
            }
        }
    }
}

/// Planted: the norm's weight port keyed by row, (-2, t), as the row port is. The check names that
/// port.
#[test]
fn a_weight_port_keyed_by_row_is_refused() {
    let p = policy();
    let ops = || vec![need_op(0, 0, 4096, 2), need_op(1, 3, 4096, 2)];
    let c = catalog();
    let mut b = c.select(&need(&p, ops(), (8, 8))).expect("the norm").built;
    assert_eq!(weight_key_errors(&ops(), &b), Vec::<String>::new());
    let (x, w) = b.binding.inputs.split_at_mut(1);
    std::mem::swap(&mut x[0].group, &mut w[0].group);
    std::mem::swap(&mut x[0].index, &mut w[0].index);
    // Both ports are now wrong: the weight is keyed by row and the row port names the load step.
    assert_eq!(
        weight_key_errors(&ops(), &b),
        vec![
            "port 0 on node NodeIxWire(100)",
            "port 1 on node NodeIxWire(101)"
        ]
    );
}
