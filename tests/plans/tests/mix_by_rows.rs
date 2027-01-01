//! **A plan whose GPUs each make a part of the rows of one value**, in small: two GPUs, eight rows.
//! The plan is that of `two_gpu_choice.rs`, in which the first GPU makes the experts' choice from a
//! sum that both have, and one step brings it to both. Here three of its units become five: the sum
//! of a row on the GPU that owns the row, the choice of each GPU's own rows, and a step for each
//! GPU's rows that brings them to both. Every check of the plan verifier is asked alone, for the
//! honest plan and for liars. It stands for DeepSeek-V4's mixing by rows, and lands nowhere.
#![allow(
    dead_code,
    unused_imports,
    reason = "a toy that never lands: what is left of the file it was copied from"
)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use coral_cpu_kernels::{catalog, TARGET};
use coral_test_plans::libraries::LmLibrary;
use coral_model_deepseek2::graph::own;
use coral_planner_lm::plan::frame::Pool;
use coral_planner_lm::plan::halves::split;
use coral_planner_lm::plan::{OwnRows, build, PlanLayout, Src, Target, WalkStep};
use coral_planner_lm::walk::Item;
use coral_graph_ir::plugin::specs::{LibraryRefusal, SpecKind};
use coral_plan_ir::plugin::library::Library;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::*;
use coral_plan_schema::graph::{Kind, ModelGraph, Reach};
use coral_plan_schema::halves::DeviceOpSplit;
use coral_plan_schema::ids::{
    BufferIxWire, ContractIxWire, NodeIxWire, ParamIxWire, StreamIxWire, UnitIxWire,
};
use coral_plan_schema::kernel::*;
use coral_plan_schema::model::{ModelWire, ReferenceModelWire, CheckpointTensorWire, WeightSourceWire};
use coral_plan_schema::token_step::{ops, slot, PromptForm, TokenModel, TokenStep, SETTINGS_WORDS};
use coral_test_plans::read::checked;

const F32: u64 = 1;
/// The width of a row, the experts, how many a row takes, and the width inside an expert and inside
/// the shared one.
const HIDDEN: u64 = 10;
const EXPERTS: u64 = 6;
const TAKEN: u64 = 2;
const INNER: u64 = 3;
const SHARED: u64 = 16;
const VOCAB: u64 = 32;
/// The classes: every row of a record gives a word, so no table names the rows that do.
const CLASSES: [BatchBucketWire; 2] = [
    BatchBucketWire {
        requests: 8,
        tokens: 8,
    },
    BatchBucketWire {
        requests: 1,
        tokens: 1,
    },
];
/// How two GPUs compute the operators of the graph. The ones of the experts stay whole, and their
/// weights are the first GPU's, as the router of a card gives them beside the choice. The gate has
/// one line for both of its uses: a card reads halves where they arrive, as in the shared expert,
/// and the experts' own gate gets whole rows and stays whole.
const HALVES: [DeviceOpSplit; 6] = [
    DeviceOpSplit::unsplit(ops::LOOKUP),
    DeviceOpSplit::unsplit(ops::ADD),
    DeviceOpSplit::first(own::EXPERT_WEIGHTS),
    DeviceOpSplit::unsplit(own::EXPERT_PRODUCT),
    DeviceOpSplit::unsplit(own::EXPERT_SUM),
    DeviceOpSplit::dense(ops::GATED_SILU, &[0, 1], &[0]),
];

/// The same where every GPU computes the experts' weights by the first one's choice. The router's
/// product is then a sum over the GPUs ([`Router::Within`]).
const SENT: [DeviceOpSplit; 6] = {
    let mut lines = HALVES;
    lines[2] = DeviceOpSplit::unsplit(own::EXPERT_WEIGHTS);
    lines
};

/// The nodes of one block that the tests name.
#[derive(Clone, Copy)]
struct Block {
    scores: NodeIxWire,
    choice: NodeIxWire,
    weights: NodeIxWire,
}

/// What the router reads.
#[derive(Clone, Copy)]
enum Router {
    /// The row that the block gets, whole on every GPU: the scores are the first GPU's, which alone
    /// reads them.
    Row,
    /// The row inside of the shared expert, of which a GPU has a part: the scores are the sum of
    /// all GPUs' parts, one value under one name on every GPU.
    Within,
}

fn now(n: NodeIxWire) -> (NodeIxWire, Reach) {
    (n, Reach::Now)
}

fn codec(id: &str) -> RegisteredSpecWire {
    RegisteredSpecWire {
        id: id.into(),
        attributes: vec![],
    }
}

/// The graph under construction, and the checkpoint's tensors that it reads.
#[derive(Default)]
struct Building {
    g: ModelGraph,
    weights: Vec<WeightSourceWire>,
}

impl Building {
    fn node(&mut self, op: &str, words: &[u64], inputs: &[NodeIxWire], len: u64) -> NodeIxWire {
        let kind = if [own::EXPERT_CHOICE, ops::SAMPLE].contains(&op) {
            Kind::Discrete
        } else {
            Kind::Continuous
        };
        let row = self.g.op_index(op, words, kind).expect("a row");
        self.g
            .node(
                row,
                &inputs.iter().copied().map(now).collect::<Vec<_>>(),
                len,
            )
            .expect("a node")
    }

    fn weight(&mut self, rows: u64, columns: u64) -> NodeIxWire {
        let i = self.weights.len() as u64;
        let row = self
            .g
            .op_index(ops::WEIGHT, &[i, rows * columns], Kind::Weight)
            .expect("a row");
        let node = self.g.node(row, &[], rows * columns).expect("a leaf");
        self.weights.push(WeightSourceWire {
            node,
            tensors: vec![CheckpointTensorWire {
                name: format!("w{i}"),
                shape: vec![rows, columns],
            }],
            dtype: "F32".into(),
            codec: codec("coral/f32"),
            scales: None,
        });
        node
    }

    fn matmul(&mut self, x: NodeIxWire, inner: u64, out: u64) -> NodeIxWire {
        let w = self.weight(out, inner);
        self.node(ops::MATMUL, &[1, out, inner, F32], &[x, w], out)
    }

    fn experts(
        &mut self,
        [x, taken]: [NodeIxWire; 2],
        [inner, out]: [u64; 2],
        a_row_each: u64,
    ) -> NodeIxWire {
        let table = (0..EXPERTS)
            .map(|_| self.weight(out, inner))
            .collect::<Vec<_>>();
        let words = [
            EXPERTS, TAKEN, inner, out, a_row_each, 0, EXPERTS, EXPERTS, F32,
        ];
        self.node(
            own::EXPERT_PRODUCT,
            &words,
            &[vec![x, taken], table].concat(),
            TAKEN * out,
        )
    }

    /// The router, the choice, the taken experts and the shared one, added to `x`. The router reads
    /// `x`, or the row inside of the shared expert.
    fn block(&mut self, x: NodeIxWire, router_reads: Router) -> (Block, NodeIxWire) {
        let (gate, up) = (
            self.matmul(x, HIDDEN, SHARED),
            self.matmul(x, HIDDEN, SHARED),
        );
        let within = self.node(ops::GATED_SILU, &[SHARED, F32], &[gate, up], SHARED);
        let router = match router_reads {
            Router::Row => self.matmul(x, HIDDEN, EXPERTS),
            Router::Within => self.matmul(within, SHARED, EXPERTS),
        };
        let choice = self.node(
            own::EXPERT_CHOICE,
            &[EXPERTS, TAKEN, 0, 1, 1],
            &[router],
            TAKEN,
        );
        let words = [EXPERTS, TAKEN, 0, 0, 1, 1, F32];
        let weights = self.node(own::EXPERT_WEIGHTS, &words, &[router, choice], TAKEN);
        let gate = self.experts([x, choice], [HIDDEN, INNER], 0);
        let up = self.experts([x, choice], [HIDDEN, INNER], 0);
        // Whole on both GPUs, as all of the experts' part. The shared expert's gate above is the
        // same operator, and halved.
        let act = self.node(
            ops::GATED_SILU,
            &[TAKEN * INNER, F32],
            &[gate, up],
            TAKEN * INNER,
        );
        let down = self.experts([act, choice], [INNER, HIDDEN], 1);
        let sum = self.node(
            own::EXPERT_SUM,
            &[TAKEN, HIDDEN, F32],
            &[weights, down],
            HIDDEN,
        );
        let shared = self.matmul(within, SHARED, HIDDEN);
        let both = self.node(ops::ADD, &[HIDDEN, 2, F32], &[sum, shared], HIDDEN);
        (
            Block {
                scores: router,
                choice,
                weights,
            },
            self.node(ops::ADD, &[HIDDEN, 2, F32], &[x, both], HIDDEN),
        )
    }
}

/// Two blocks between an embedding and a head, and the nodes of each.
fn model() -> (TokenModel, [Block; 2]) {
    model_with(Router::Row)
}

/// The same with routers that read `router_reads`.
fn model_with(router_reads: Router) -> (TokenModel, [Block; 2]) {
    let mut b = Building::default();
    let [token, position, settings] = [
        (slot::TOKEN, 1),
        (slot::POSITION, 1),
        (slot::SETTINGS, SETTINGS_WORDS),
    ]
    .map(|(s, len)| {
        let row =
            b.g.op_index(ops::INPUT, &[s], Kind::ClientInput)
                .expect("a row");
        b.g.node(row, &[], len).expect("a leaf")
    });
    let table = b.weight(VOCAB, HIDDEN);
    let x = b.node(ops::LOOKUP, &[1, VOCAB, HIDDEN], &[token, table], HIDDEN);
    let (first, x) = b.block(x, router_reads);
    let (second, x) = b.block(x, router_reads);
    let logits = b.matmul(x, HIDDEN, VOCAB);
    let sample = b.node(ops::SAMPLE, &[VOCAB], &[logits, settings, position], 1);
    b.g.emitting = vec![logits, sample];
    let step = TokenStep {
        token,
        position,
        settings,
        logits,
        sample,
        vocab: VOCAB,
    };
    let data = ModelWire {
        graph: step.graph_data(&b.g).expect("a graph"),
        ops: b.g.registered_specs(),
        decode: vec![RegisteredSpecWire {
            id: ops::SAMPLE_ONE.into(),
            attributes: step.rule_words(),
        }],
        weights: b.weights,
        leaves: step.leaf_codecs(),
    };
    let codecs = ["coral/f32", "coral/i32", "coral/i64", "coral/u32"]
        .map(codec)
        .into();
    let m = TokenModel {
        region_of: vec![None; b.g.nodes.len()],
        graph: b.g,
        reference: ReferenceModelWire { data, codecs },
        stores: vec![],
        regions: vec![],
        max_context_tokens: 64,
        prompt: PromptForm::Pieces,
    };
    (m, [first, second])
}

// ---------------------------------------------------------------- The kernels
/// The CPU's kernel of the first op of `need`, run by the need's rank: of a copy, the node is the
/// rank's first copy.
fn on_rank(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut kernels = catalog();
    kernels
        .entries
        .iter_mut()
        .for_each(|e| e.covers.buckets = vec![need.bucket]);
    let whole = NeedWire {
        ops: need.ops[..1].to_vec(),
        part: PartNeedWire::Whole,
        ..need.clone()
    };
    let mut built = kernels
        .select(&whole)
        .map_err(|_| "the CPU has no kernel of this operator")?
        .built;
    if matches!(need.part, PartNeedWire::Copy { .. }) {
        let b = &mut built.binding;
        b.body_nodes
            .iter_mut()
            .chain(b.outputs.iter_mut().map(|t| &mut t.node))
            .for_each(|n| n.sub = 1);
    }
    Ok(built)
}

fn lin(constant: i64, terms: Vec<(i64, VarWire)>) -> LinearWire {
    LinearWire {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn aff(constant: i64, terms: Vec<(i64, VarWire)>) -> AffineWire {
    AffineWire {
        linear: lin(constant, terms),
        words: vec![],
    }
}

/// `rows` rows of `len` numbers of `width` bytes at the start of buffer `b`.
fn view(b: u64, rows: LinearWire, (len, width, codec): (u64, u64, u64), write: bool) -> ViewWire {
    let offset = || {
        aff(
            0,
            vec![
                ((len * width) as i64, VarWire::Dim(0)),
                (width as i64, VarWire::Dim(2)),
            ],
        )
    };
    let cell = || CellWire {
        buffer: BufferIxWire(b),
        offset: offset(),
        width,
    };
    ViewWire {
        rank: 3,
        bounds: vec![rows, lin(1, vec![]), lin(len as i64, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: if write { vec![cell()] } else { vec![] },
        codec,
        lane: lin(0, vec![]),
    }
}

/// What one step over all GPUs does with a value that lies on them.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Joint {
    /// It puts every GPU's part together, of so many numbers a row.
    Parts(u64),
    /// It brings the first GPU's value to all. The call sends the other GPUs' rows too, which
    /// nobody wrote and nobody reads after it.
    First,
}

/// A step over the need's `n` GPUs: GPU `q` sends buffer `q` and has the need's whole value in
/// buffer `n + q` after it.
fn joint(need: &NeedWire<'_>, how: Joint) -> Result<BuiltWire, &'static str> {
    let (op, n) = (&need.ops[0], need.ranks.len() as u64);
    let first = how == Joint::First;
    // The CPU's choice is stored as 64-bit numbers.
    let choice = need.op_spec(op).is_some_and(|o| o.id == own::EXPERT_CHOICE);
    let (format, width) = if choice {
        ("coral/i64", 8)
    } else {
        ("coral/f32", 4)
    };
    let codec = need.codec(format, &[]).ok_or("the plan lacks the format")?;
    let len = if let Joint::Parts(len) = how {
        len
    } else {
        op.len
    };
    if !first && op.inputs.len() as u64 != n {
        return Err("a join has a part of each GPU");
    }
    let rows = need.param("rows").ok_or("the plan lacks the parameter")?;
    let live = || lin(0, vec![(1, VarWire::Param(rows))]);
    let whole = || lin(need.bucket.tokens as i64, vec![]);
    let (part, all) = ((len, width, codec), (op.len, width, codec));
    let ptr = |b| ArgWire::Ptr {
        buffer: BufferIxWire(b),
        offset: aff(0, vec![]),
    };
    let launch = |q: u64| LaunchWire {
        kernel: 0,
        rank: q,
        device: need.ranks[q as usize],
        digest: vec![0x70; 32],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![ptr(q), ptr(n + q)],
        comm: Some(0),
    };
    let role = |b: u64| BufferRoleWire {
        buffer: BufferIxWire(b),
        role: if b < n { "part" } else { "all" }.into(),
        bytes: Some(need.bucket.tokens * width * if b < n { len } else { op.len }),
        scratch: first && (1..n).contains(&b),
        rank: Some(b % n),
        persistent: false,
    };
    let target = |node: &NodeIdWire| TargetWire {
        node: node.clone(),
        group: aff(-2, vec![]),
        index: aff(0, vec![(1, VarWire::Dim(0))]),
        element: aff(0, vec![(1, VarWire::Dim(2))]),
        pin: None,
    };
    let port = |b| PortWire {
        view: view(b, live(), part, false),
        members: aff(1, vec![]),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let source = if first {
        OperandWire::Input(0)
    } else {
        OperandWire::Body(0)
    };
    let output = |b| OutputWire {
        view: view(b, live(), all, true),
        source: source.clone(),
        live: vec![],
        pin: None,
    };
    let event = EventWire {
        launches: (0..n).map(launch).collect(),
        preds: vec![],
        reads: (0..n).map(|b| view(b, whole(), part, false)).collect(),
        writes: (n..2 * n).map(|b| view(b, whole(), all, true)).collect(),
        int_pre: vec![],
        int_post: vec![],
    };
    // Of the value that is sent there is one port, and nothing is computed.
    let read = if first { 1 } else { n };
    let args = (0..n).map(OperandWire::Input).collect();
    let body = BodyNodeWire {
        op: op.op,
        args,
        len: aff(op.len as i64, vec![]),
    };
    Ok(BuiltWire {
        origin: None,
        run_first: None,
        contract: ContractWire {
            events: vec![event],
            items: AffineWire {
                linear: live(),
                words: vec![],
            },
            inputs: (0..read).map(port).collect(),
            body: if first { vec![] } else { vec![body] },
            outputs: (n..2 * n).map(output).collect(),
        },
        binding: BindingWire {
            body_nodes: if first { vec![] } else { vec![op.node.clone()] },
            item_group: aff(-2, vec![]),
            item_index: aff(0, vec![(1, VarWire::Dim(0))]),
            inputs: if first {
                vec![target(&op.node)]
            } else {
                op.inputs.iter().map(target).collect()
            },
            outputs: vec![target(&op.node); n as usize],
        },
        buffers: (0..2 * n).map(role).collect(),
    })
}

/// The parts of a row side by side on every GPU.
fn side_by_side(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    joint(
        need,
        Joint::Parts(need.ops[0].len / need.ranks.len() as u64),
    )
}

/// The sum of the GPUs' rows on each.
fn added(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    joint(need, Joint::Parts(need.ops[0].len))
}

/// The first GPU's choice on each.
fn sent(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    joint(need, Joint::First)
}

/// The first of GPU `q`'s rows, and how many a GPU has, in a step of the need's rows.
fn first_row(need: &NeedWire<'_>, q: u64) -> (i64, i64) {
    let own = (need.bucket.tokens / need.ranks.len() as u64) as i64;
    (q as i64 * own, own)
}

/// The sum of the GPUs' rows, each on the GPU whose row it is.
fn to_owners(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = added(need)?;
    for q in 0..need.ranks.len() {
        let (from, own) = first_row(need, q as u64);
        let live = vec![
            aff(-from, vec![(1, VarWire::Dim(0))]),
            aff(from + own - 1, vec![(-1, VarWire::Dim(0))]),
        ];
        b.contract.outputs[q].view.guards = live.clone();
        b.contract.events[0].writes[q].guards = live.clone();
        b.contract.outputs[q].live = live;
    }
    Ok(b)
}

/// Each GPU's rows on every GPU: one item, and a port for each GPU, whose members are its live
/// rows.
fn of_owners(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = sent(need)?;
    let n = need.ranks.len();
    let by_member = |v: &ViewWire, q: usize| {
        let count = need
            .param(&format!("c{q}"))
            .ok_or("the plan lacks a GPU's count of rows")?;
        let (mut v, (from, _)) = (v.clone(), first_row(need, q as u64));
        v.bounds = vec![
            lin(1, vec![]),
            lin(0, vec![(1, VarWire::Param(count))]),
            v.bounds[2].clone(),
        ];
        for cell in v.cells.iter_mut().chain(&mut v.write_units) {
            let stride = cell.offset.linear.terms[0].0;
            cell.offset.linear.constant += from * stride;
            cell.offset.linear.terms[0].1 = VarWire::Dim(1);
        }
        Ok::<_, &'static str>(v)
    };
    let (port, target) = (b.contract.inputs[0].clone(), b.binding.inputs[0].clone());
    let to: Vec<OutputWire> = b.contract.outputs.clone();
    (b.contract.inputs, b.contract.outputs) = (vec![], vec![]);
    (b.binding.inputs, b.binding.outputs) = (vec![], vec![]);
    for q in 0..n {
        let (from, own) = first_row(need, q as u64);
        let mut view = by_member(&port.view, q)?;
        view.cells[0].buffer = BufferIxWire(q as u64);
        let named = TargetWire {
            index: aff(from, vec![(1, VarWire::Dim(1))]),
            ..target.clone()
        };
        let members = AffineWire {
            linear: view.bounds[1].clone(),
            words: vec![],
        };
        b.contract.inputs.push(PortWire {
            view,
            members,
            ..port.clone()
        });
        b.binding.inputs.push(named.clone());
        for o in &to {
            let source = OperandWire::Input(q as u64);
            b.contract.outputs.push(OutputWire {
                view: by_member(&o.view, q)?,
                source,
                ..o.clone()
            });
            b.binding.outputs.push(named.clone());
        }
        let read = &mut b.contract.events[0].reads[q];
        read.bounds[0] = lin(own, vec![]);
        let cell = &mut read.cells[0].offset.linear;
        cell.constant += from * cell.terms[0].0;
        b.buffers[q].scratch = false;
    }
    b.contract.items = aff(1, vec![]);
    // The one item is the record's first row, which every record has.
    (b.binding.item_group, b.binding.item_index) =
        (aff(-2, vec![]), aff(0, vec![(1, VarWire::Dim(0))]));
    Ok(b)
}

/// The kernel of one GPU on each of them, as one value: every GPU reads its own copy of each input
/// and stores the result for itself.
fn on_each(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let one = on_rank(need)?;
    let (n, buffers) = (need.ranks.len() as u64, one.buffers.len() as u64);
    let of = |v: &ViewWire, q: u64| {
        let mut v = v.clone();
        v.cells
            .iter_mut()
            .chain(&mut v.write_units)
            .for_each(|c| c.buffer.0 += q * buffers);
        v
    };
    let mut all = one.clone();
    let k = &mut all.contract;
    (k.events, k.inputs, k.outputs, all.buffers) = (vec![], vec![], vec![], vec![]);
    (all.binding.inputs, all.binding.outputs) = (vec![], vec![]);
    assert_eq!(one.contract.events.len(), 1, "one launch");
    for q in 0..n {
        let mut e = one.contract.events[0].clone();
        for l in &mut e.launches {
            (l.rank, l.device) = (q, need.ranks[q as usize]);
            for a in &mut l.args {
                if let ArgWire::Ptr { buffer, .. } = a {
                    buffer.0 += q * buffers;
                }
            }
        }
        e.reads
            .iter_mut()
            .chain(&mut e.writes)
            .for_each(|v| *v = of(v, q));
        k.events.push(e);
        for (i, p) in one.contract.inputs.iter().enumerate() {
            k.inputs.push(PortWire {
                view: of(&p.view, q),
                mirror: (q > 0).then_some(i as u64),
                ..p.clone()
            });
        }
        k.outputs
            .extend(one.contract.outputs.iter().map(|o| OutputWire {
                view: of(&o.view, q),
                ..o.clone()
            }));
        all.binding
            .inputs
            .extend(one.binding.inputs.iter().cloned());
        all.binding
            .outputs
            .extend(one.binding.outputs.iter().cloned());
        let own = |b: &BufferRoleWire| {
            let buffer = BufferIxWire(b.buffer.0 + q * buffers);
            BufferRoleWire {
                buffer,
                rank: Some(q),
                ..b.clone()
            }
        };
        all.buffers.extend(one.buffers.iter().map(own));
    }
    Ok(all)
}

/// The kernels of `count` GPUs. A choice has a kernel for the whole alone; the experts' weights
/// have it for a copy too.
fn kernels(count: u64) -> KernelCatalogWire {
    let part = |axis| PartPatternWire::Split { axis, count };
    let each = [
        PartPatternWire::Copy { count },
        part(AxisWire::Output),
        part(AxisWire::Reduction),
    ];
    let mut all = catalog();
    for e in &mut all.entries {
        let alone = e
            .covers
            .ops
            .iter()
            .any(|o| [own::EXPERT_CHOICE, ops::SAMPLE].contains(&o.op.as_str()));
        e.covers.parts = if alone {
            vec![PartPatternWire::Whole]
        } else {
            each.to_vec()
        };
        if e.covers.ops[0].op == own::EXPERT_CHOICE {
            e.covers.parts.push(PartPatternWire::ByRows { count });
        }
        // The router's product may be the first GPU's, whole, and so may the weights.
        if [ops::MATMUL, own::EXPERT_WEIGHTS].contains(&e.covers.ops[0].op.as_str()) {
            e.covers.parts.push(PartPatternWire::Whole);
        }
        e.covers.buckets = CLASSES.to_vec();
        // A GPU's own rows of the larger step.
        e.covers.buckets.push(BatchBucketWire {
            requests: CLASSES[0].requests / count,
            tokens: CLASSES[0].tokens / count,
        });
        e.build = KernelBuild::Whole(on_rank);
    }
    let mut joint =
        |id: &str,
         (mode, op, words): (OpModeWire, &str, usize),
         parts: PartPatternWire,
         build: fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>| {
            let ops = vec![OpPatternWire {
                mode,
                steps: StepsWire::All,
                op: op.into(),
                words: vec![WordRuleWire::Any; words],
                len: WordRuleWire::Any,
            }];
            let covers = CoversWire {
                target: TARGET.into(),
                ops,
                buckets: CLASSES.to_vec(),
                items: vec![ItemFormWire::Row],
                parts: vec![parts],
                followed_by: None,
            };
            all.entries.push(KernelEntryWire {
                id: id.into(),
                covers,
                build: KernelBuild::Whole(build),
            });
        };
    joint(
        "t/side-by-side",
        (OpModeWire::Compute, own::CONCAT, 1 + count as usize),
        PartPatternWire::Whole,
        side_by_side,
    );
    joint(
        "t/added",
        (OpModeWire::Compute, ops::ADD, 3),
        PartPatternWire::Whole,
        added,
    );
    joint(
        "t/sent",
        (OpModeWire::Gather, own::EXPERT_CHOICE, 5),
        PartPatternWire::Whole,
        sent,
    );
    joint(
        "t/choice-on-each",
        (OpModeWire::Compute, own::EXPERT_CHOICE, 5),
        PartPatternWire::Alike { count },
        on_each,
    );
    let by_rows = PartPatternWire::ByRows { count };
    joint(
        "t/to-owners",
        (OpModeWire::Compute, ops::ADD, 3),
        by_rows,
        to_owners,
    );
    joint(
        "t/choice-of-owners",
        (OpModeWire::Gather, own::EXPERT_CHOICE, 5),
        by_rows,
        of_owners,
    );
    joint(
        "t/sum-of-owners",
        (OpModeWire::Gather, ops::MATMUL, 4),
        by_rows,
        of_owners,
    );
    all.batch_buckets = vec![BatchBucketListWire {
        devices: count,
        buckets: CLASSES.to_vec(),
    }];
    all
}

// ---------------------------------------------------------------- The plans
/// The plans of `m` on two GPUs whose walk is the split's without its copies of the choices, after
/// `change`.
fn plans(
    m: &TokenModel,
    how: &[DeviceOpSplit],
    change: impl Fn(&mut Vec<WalkStep>),
) -> DeploymentWire {
    plans_on(2, m, how, |steps| {
        let all = steps.len();
        // Of both GPUs: each also gathers the rows that emit, for itself.
        steps.retain(|x| !(x.joint && matches!(x.item, Item::Gather(_))));
        assert_eq!(all - steps.len(), 2, "a copy for each of the two blocks");
        change(steps);
    })
}

/// The plans of `m` on `cards` GPUs, whose walk is the split's after `change`.
fn plans_on(
    cards: u64,
    m: &TokenModel,
    how: &[DeviceOpSplit],
    change: impl Fn(&mut Vec<WalkStep>),
) -> DeploymentWire {
    plans_by(cards, m, how, change, OwnRows::default())
}

/// The same, where the GPUs share the rows of what `own_rows` names.
fn plans_by(
    cards: u64,
    m: &TokenModel,
    how: &[DeviceOpSplit],
    change: impl Fn(&mut Vec<WalkStep>),
    own_rows: OwnRows,
) -> DeploymentWire {
    let mut graph = m.graph.clone();
    let split = split(&mut graph, how, cards).expect("a split");
    let mut steps = split.steps(&graph).expect("steps");
    change(&mut steps);
    let data = m.reference.data.clone();
    let mut g1 = data.graph;
    g1.kinds = graph.kinds();
    let cert = split.cert(g1.nodes.len());
    let (ops, codecs) = (graph.registered_specs(), m.reference.codecs.clone());
    let policy = PolicyWire {
        ops,
        codecs,
        decode: data.decode,
        laws: vec![],
        parts: split.laws,
    };
    g1.parts = split.parts;
    let digest = |b: u8| vec![b; 32];
    let target = Target {
        device_kind: TARGET.into(),
        backend: TARGET.into(),
        ranks: (1..=cards).collect(),
        classes: CLASSES.to_vec(),
        pool: Pool {
            regions: vec![],
            once: false,
        },
        pages: vec![],
        slots: 4,
        width: one(),
        silent_steps: false,
        copy_digest: digest(0xc0),
        host_copy_digest: digest(0xc1),
        host_read_digest: digest(0xc2),
        host_slice_digest: digest(0xc3),
    };
    let layout = PlanLayout {
        own_rows,
        whole_arrays: false,
        order: vec![],
        graph: &graph,
        reference_graph: g1,
        policy,
        leaves: data.leaves,
        steps,
        cert,
        layer_of: &|_| None,
        weight_file_formats: std::collections::BTreeMap::new(),
        laid: vec![],
    };
    build(layout, &kernels(cards), &target)
        .unwrap_or_else(|e| panic!("no plans: {e:?}"))
        .deployment
}

fn no_more(_: &mut Vec<WalkStep>) {}

/// One, in whichever type of whole numbers the builder counts.
fn one<T: TryFrom<u64, Error: std::fmt::Debug>>() -> T {
    T::try_from(1).expect("a count")
}

fn refusal(m: &TokenModel, d: &DeploymentWire) -> Option<Refusal> {
    verify_plan::<LmLibrary>(&model_of(m.reference.data.clone()), &checked(d)).err()
}

/// The rule and the cause of a refusal.
fn why(m: &TokenModel, d: &DeploymentWire) -> (Rule, &'static str) {
    match refusal(m, d) {
        Some(Refusal::Failed { rule, cause, .. }) => (rule, cause),
        other => panic!("{other:?}"),
    }
}

use coral_plan_schema::pieces::{pieces, unsourced};

#[path = "support/copy_plans.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "this file asks for the list of every check's answer alone"
)]
mod every_check;
use every_check::refusals;

/// The rows of a record, of which each of two GPUs makes a half.
const ROWS: i64 = 8;
const HALF: i64 = ROWS / 2;

/// What a plan by rows leaves out or says wrongly.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Form {
    /// The plan of today: the first GPU chooses all rows, and one step brings them to both.
    Today,
    /// The sum on both GPUs whole, the choice by rows, the gather by rows.
    SumWhole,
    /// The sum of a row on its owner alone, the choice by rows, the gather by rows.
    ByRows,
    /// A liar: the second GPU makes the first one's rows again and calls them its own.
    WrongHalf,
    /// A liar: the sum of the second GPU's first row is stored nowhere, and all else is as in
    /// [`Form::ByRows`].
    SumLacksARow,
    /// A liar: no step brings the second GPU's rows to the first.
    NoGather,
    /// A liar: the gather gives each GPU's rows the names of the other one's.
    Exchanged,
    /// A liar: no step brings the sum's rows to the other GPU, and a later step reads all of them
    /// there.
    SumsLeft,
    /// A liar with its own counts: the fact that bounds a GPU's count allows one row too many.
    WeakFact,
    /// A liar with fixed counts: a record may have fewer rows than the two halves.
    RowsNobody,
    /// A liar with its own counts: no fact says that a GPU's rows are live.
    NoMost,
    /// A liar with its own counts: that fact has a bound, so it says nothing.
    BoundedFact,
    /// A liar with its own counts: no fact says that a GPU's count is not too small.
    NoLeast,
    /// A liar: the sum of each GPU's rows is stored on the other one.
    SumElsewhere,
    /// A liar: the gather does not wait for the second GPU's rows.
    NoWait,
    /// A liar: the second GPU makes the row at the border too, and says so.
    Twice,
    /// A liar: the sum says that it stores a row on the second GPU that it does not write there.
    SaysMore,
    /// A liar: both GPUs make the row at the border.
    Overlap,
    /// A liar: each GPU makes its own rows and gives them the names of the other one's.
    OthersNames,
    /// A liar: the second GPU's rows have their right names, and it says that it made them of the
    /// first one's sums.
    OthersSum,
}

/// How a GPU's count of rows stands in the plan.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Count {
    /// A record always has all rows, so each count is a number.
    Fixed,
    /// Each count is a parameter of its own, from 0 to the half.
    Own,
}

fn c(constant: i64) -> LinearWire {
    lin(constant, vec![])
}

/// `l` with the rows' parameter replaced by `n`.
fn counted(l: &LinearWire, rows: ParamIxWire, n: &LinearWire) -> LinearWire {
    let mut out = LinearWire {
        terms: vec![],
        ..l.clone()
    };
    for (k, v) in &l.terms {
        if *v == VarWire::Param(rows) {
            out.constant += k * n.constant;
            out.terms
                .extend(n.terms.iter().map(|(m, x)| (k * m, x.clone())));
        } else {
            out.terms.push((*k, v.clone()));
        }
    }
    out
}

/// `a` where coordinate 0 begins at `from`.
fn begun(a: &AffineWire, from: i64) -> AffineWire {
    let by: i64 = a
        .linear
        .terms
        .iter()
        .filter(|(_, v)| *v == VarWire::Dim(0))
        .map(|(k, _)| k * from)
        .sum();
    let mut out = a.clone();
    out.linear.constant += by;
    out
}

/// The rows `from..` of view `v`: `n` of them where it had the rows of the record, and a half where
/// it had all that the buffer has.
fn part_of(v: &ViewWire, rows: ParamIxWire, n: &LinearWire, from: i64) -> ViewWire {
    let mut v = v.clone();
    if v.bounds.is_empty() {
        return v;
    }
    v.bounds[0] = if v.bounds[0] == c(ROWS) {
        c(HALF)
    } else {
        counted(&v.bounds[0], rows, n)
    };
    for cell in v.cells.iter_mut().chain(&mut v.write_units) {
        cell.offset = begun(&cell.offset, from);
    }
    v.guards = v.guards.iter().map(|g| begun(g, from)).collect();
    v
}

fn on_buffers(v: &mut ViewWire, to: impl Fn(BufferIxWire) -> BufferIxWire) {
    v.cells
        .iter_mut()
        .chain(&mut v.write_units)
        .for_each(|x| x.buffer = to(x.buffer));
}

/// Contract `k` of a unit whose items are the rows, for the rows `from..` alone, `n` of them.
fn by_rows(k: &ContractWire, rows: ParamIxWire, n: &LinearWire, from: i64) -> ContractWire {
    let mut k = k.clone();
    k.items.linear = counted(&k.items.linear, rows, n);
    k.inputs
        .iter_mut()
        .for_each(|p| p.view = part_of(&p.view, rows, n, from));
    k.outputs
        .iter_mut()
        .for_each(|o| o.view = part_of(&o.view, rows, n, from));
    for e in &mut k.events {
        e.reads
            .iter_mut()
            .chain(&mut e.writes)
            .for_each(|v| *v = part_of(v, rows, n, from));
    }
    k
}

/// The names of such a unit: item `i` is row `from + i`.
fn named(b: &BindingWire, from: i64) -> BindingWire {
    let mut b = b.clone();
    b.item_index = begun(&b.item_index, from);
    b.inputs
        .iter_mut()
        .chain(&mut b.outputs)
        .for_each(|t| t.index = begun(&t.index, from));
    b
}

/// The plan of the record of all rows, of the first block's choice, in the form `form`.
fn toy(m: &TokenModel, block: Block, form: Form, count: Count) -> DeploymentWire {
    let mut d = plans_on(2, m, &SENT, no_more);
    if form == Form::Today {
        return d;
    }
    let DeploymentWire {
        contracts, plans, ..
    } = &mut d;
    let p = &mut plans[0];
    let at = |f: &dyn Fn(&UnitWire, &ContractWire) -> bool| {
        p.units
            .iter()
            .position(|u| f(u, &contracts[u.contract.0 as usize]))
            .expect("a unit")
    };
    let makes = |n: NodeIxWire| {
        move |u: &UnitWire, k: &ContractWire| {
            u.binding
                .body_nodes
                .first()
                .is_some_and(|b| b.base == n && b.sub == 0)
                && !k.body.is_empty()
        }
    };
    let (sum, choice) = (at(&makes(block.scores)), at(&makes(block.choice)));
    let gather = at(&|u, k| {
        k.body.is_empty()
            && k.outputs.len() == 2
            && u.binding
                .outputs
                .iter()
                .all(|t| t.node.base == block.choice)
    });
    let of = |u: usize| contracts[p.units[u].contract.0 as usize].clone();
    let (sums, chooses, brings) = (of(sum), of(choice), of(gather));
    let [VarWire::Param(rows)] = &chooses
        .items
        .linear
        .terms
        .iter()
        .map(|(_, v)| v.clone())
        .collect::<Vec<_>>()[..]
    else {
        panic!("{:?}", chooses.items)
    };
    let rows = *rows;
    let n: Vec<LinearWire> = match count {
        Count::Fixed => {
            if form != Form::RowsNobody {
                p.frame.params[rows.0 as usize] = (ROWS, ROWS);
            }
            vec![c(HALF); 2]
        }
        Count::Own => (0..2)
            .map(|_| {
                p.frame.params.push((0, HALF));
                lin(
                    0,
                    vec![(
                        1,
                        VarWire::Param(ParamIxWire(p.frame.params.len() as u64 - 1)),
                    )],
                )
            })
            .collect(),
    };
    if count == Count::Own {
        // The upload leaves two facts for each GPU: its rows are live ones, and it has all of them
        // or a full half.
        let at = p.units[..sum].iter().rposition(|u| {
            contracts[u.contract.0 as usize]
                .events
                .last()
                .is_some_and(|e| !e.int_post.is_empty())
        });
        let u = &mut p.units[at.expect("an upload")];
        let mut k = contracts[u.contract.0 as usize].clone();
        let live = |of: i64, less: &LinearWire, k: i64| {
            let mut a = aff(less.constant * k + of, vec![(-k, VarWire::Param(rows))]);
            a.linear
                .terms
                .extend(less.terms.iter().map(|(m, x)| (m * k, x.clone())));
            a
        };
        let post = &mut k.events.last_mut().expect("its last event").int_post;
        for (q, n) in n.iter().enumerate() {
            let from = q as i64 * HALF;
            let count = AffineWire {
                linear: n.clone(),
                words: vec![],
            };
            let more = |a: &AffineWire, by: i64| {
                let mut a = a.clone();
                a.linear.constant += by;
                a
            };
            let fact = |guard, conclusion| AssertWire::AllHold {
                rank: 0,
                bounds: vec![],
                guards: vec![guard],
                conclusion,
            };
            let too_many = i64::from(form == Form::WeakFact);
            // rows - from - n >= 0, where n >= 1; n - half >= 0, where rows - from - n >= 1.
            let mut most = fact(more(&count, -1), live(too_many - from, n, -1));
            if let (Form::BoundedFact, AssertWire::AllHold { bounds, .. }) = (form, &mut most) {
                bounds.push(c(1));
            }
            if form != Form::NoMost {
                post.push(most);
            }
            if form != Form::NoLeast {
                post.push(fact(live(-from - 1, n, -1), more(&count, -HALF)));
            }
        }
        u.contract = ContractIxWire(contracts.len() as u64);
        contracts.push(k);
    }
    // Where the sum, and the part of the choice, lie on each GPU.
    let first = |v: &ViewWire| v.cells[0].buffer;
    let summed = [first(&sums.outputs[0].view), first(&sums.outputs[1].view)];
    let chosen = [
        first(&brings.events[0].reads[0]),
        first(&brings.events[0].reads[1]),
    ];
    let to_second = |b: BufferIxWire| {
        let pairs = [(summed[0], summed[1]), (chosen[0], chosen[1])];
        pairs.iter().find(|(a, _)| *a == b).map_or_else(
            || panic!("{b:?} of the choice, which has {summed:?} and {chosen:?}"),
            |x| x.1,
        )
    };
    // The sum of a row on its owner.
    let mut owned = sums.clone();
    if form != Form::SumWhole {
        for q in 0..2 {
            let from = if form == Form::SumElsewhere {
                1 - q as i64
            } else {
                q as i64
            } * HALF;
            let lacks = i64::from(form == Form::SumLacksARow && q == 1);
            owned.outputs[q].live = vec![
                aff(-from - lacks, vec![(1, VarWire::Dim(0))]),
                aff(from + HALF - 1, vec![(-1, VarWire::Dim(0))]),
            ];
            // The output's guards are the live ones first, and the store writes under the same.
            let live = owned.outputs[q].live.clone();
            if form == Form::SaysMore && q == 1 {
                owned.outputs[q].live[0].linear.constant += 1;
                let said = owned.outputs[q].live.clone();
                owned.outputs[q].view.guards.splice(0..0, said);
            } else {
                owned.outputs[q].view.guards.splice(0..0, live.clone());
            }
            owned.events[0].writes[q].guards.splice(0..0, live);
        }
    }
    let mut new: Vec<(ContractWire, BindingWire, u64)> = vec![];
    for (q, live) in n.iter().enumerate() {
        let from = match (form, q) {
            (Form::WrongHalf, 1) => 0,
            (Form::Overlap | Form::Twice, 1) => HALF - 1,
            _ => q as i64 * HALF,
        };
        let mut k = by_rows(&chooses, rows, live, from);
        if q == 1 {
            let views = k
                .inputs
                .iter_mut()
                .map(|p| &mut p.view)
                .chain(k.outputs.iter_mut().map(|o| &mut o.view));
            let views = views.chain(
                k.events
                    .iter_mut()
                    .flat_map(|e| e.reads.iter_mut().chain(&mut e.writes)),
            );
            views.for_each(|v| on_buffers(v, to_second));
            for l in k.events.iter_mut().flat_map(|e| &mut e.launches) {
                (l.rank, l.device) = (1, l.device + 1);
                for a in &mut l.args {
                    if let ArgWire::Ptr { buffer, .. } = a {
                        *buffer = to_second(*buffer);
                    }
                }
            }
        }
        // The other liars' names are the right ones.
        let mut names = named(
            &p.units[choice].binding,
            if form == Form::OthersNames {
                1 - q as i64
            } else {
                q as i64
            } * HALF,
        );
        if form == Form::OthersSum && q == 1 {
            names.inputs = p.units[choice].binding.inputs.clone();
        }
        if form == Form::Twice && q == 1 {
            names = named(&p.units[choice].binding, HALF - 1);
        }
        new.push((k, names, q as u64));
    }
    // The gathers: each one joint step of one item. Port `q` has the rows of GPU `q` as its
    // members, and each GPU stores them at their rows.
    let row = VarWire::Dim(1);
    let by_member = |v: &ViewWire, q: usize, at: i64| {
        let mut v = v.clone();
        v.bounds = vec![c(1), n[q].clone(), v.bounds[2].clone()];
        for cell in v.cells.iter_mut().chain(&mut v.write_units) {
            cell.offset = begun(&cell.offset, at);
            for (_, x) in &mut cell.offset.linear.terms {
                if *x == VarWire::Dim(0) {
                    *x = row.clone();
                }
            }
        }
        v
    };
    let brought = |from_views: [&ViewWire; 2],
                   to: [&OutputWire; 2],
                   target: &TargetWire,
                   lie: bool,
                   one: bool| {
        let mut joint = brings.clone();
        let mut names = p.units[gather].binding.clone();
        let named_from = |at: i64| TargetWire {
            index: aff(at, vec![(1, row.clone())]),
            ..target.clone()
        };
        joint.items = aff(1, vec![]);
        (names.item_group, names.item_index) =
            (aff(-2, vec![]), aff(0, vec![(1, VarWire::Dim(0))]));
        (joint.inputs, joint.outputs, names.inputs, names.outputs) =
            (vec![], vec![], vec![], vec![]);
        for q in 0..(if one { 1 } else { 2 }) {
            let from = q as i64 * HALF;
            let said = if lie { (1 - q as i64) * HALF } else { from };
            let mut view = by_member(from_views[q], q, from);
            view.write_units = vec![];
            let members = AffineWire {
                linear: n[q].clone(),
                words: vec![],
            };
            joint.inputs.push(PortWire {
                view,
                members,
                ..brings.inputs[0].clone()
            });
            names.inputs.push(named_from(said));
            for (card, o) in to.iter().enumerate() {
                // In place, a GPU has its own rows already.
                if first(from_views[card]) == first(&o.view) && card == q {
                    continue;
                }
                let view = by_member(&o.view, q, from);
                joint.outputs.push(OutputWire {
                    view,
                    source: OperandWire::Input(q as u64),
                    ..brings.outputs[0].clone()
                });
                names.outputs.push(named_from(said));
            }
        }
        let e = &mut joint.events[0];
        for q in 0..2 {
            let from = q as i64 * HALF;
            let whole = |v: &ViewWire| ViewWire {
                bounds: vec![c(ROWS), c(1), v.bounds[2].clone()],
                guards: vec![],
                ..v.clone()
            };
            e.reads[q] = part_of(&whole(from_views[q]), rows, &c(HALF), from);
            e.reads[q].write_units = vec![];
            e.writes[q] = whole(&to[q].view);
            if first(from_views[q]) == first(&to[q].view) {
                e.writes[q] = part_of(&e.writes[q], rows, &c(HALF), HALF - from);
            }
            let buffers = [first(from_views[q]), first(&to[q].view)];
            for (a, b) in e.launches[q].args.iter_mut().zip(buffers) {
                if let ArgWire::Ptr { buffer, .. } = a {
                    *buffer = b;
                }
            }
        }
        (joint, names, 0)
    };
    let of_choice = &p.units[gather].binding.inputs[0];
    let second = {
        let mut v = chooses.outputs[0].view.clone();
        on_buffers(&mut v, to_second);
        v
    };
    // Each gather has a place of its own on each GPU: the plan of today gave the rest of theirs
    // away.
    let mut frame = p.frame.clone();
    let mut anew = |o: &OutputWire| {
        let of = frame.buffers[first(&o.view).0 as usize].clone();
        let mut alloc = frame.allocs[of.alloc as usize].clone();
        alloc.tiles = alloc.tiles[of.first as usize..(of.first + of.count) as usize].to_vec();
        frame.allocs.push(alloc);
        frame.buffers.push(BufferWire {
            alloc: frame.allocs.len() as u64 - 1,
            first: 0,
            count: of.count,
        });
        let mut o = o.clone();
        on_buffers(&mut o.view, |_| {
            BufferIxWire(frame.buffers.len() as u64 - 1)
        });
        o
    };
    let ends = [anew(&brings.outputs[0]), brings.outputs[1].clone()];
    let sums_at = [anew(&sums.outputs[0]), anew(&sums.outputs[1])];
    let all = brought(
        [&chooses.outputs[0].view, &second],
        [&ends[0], &ends[1]],
        of_choice,
        form == Form::Exchanged,
        form == Form::NoGather,
    );
    let of_sum = &p.units[sum].binding.outputs[0];
    let of_sums = brought(
        [&sums.outputs[0].view, &sums.outputs[1].view],
        [&sums_at[0], &sums_at[1]],
        of_sum,
        false,
        false,
    );
    new.push(all);
    let sums_too = form != Form::SumWhole && form != Form::SumsLeft;
    let mut moved = vec![(chosen[0], first(&ends[0].view))];
    if sums_too {
        new.push(of_sums);
        moved.extend((0..2).map(|q| (summed[q], first(&sums_at[q].view))));
    }
    p.frame = frame;
    // The three units become four: the two halves stand where the choice was.
    let base = contracts.len() as u64;
    contracts.push(owned);
    contracts.extend(new.iter().map(|x| x.0.clone()));
    assert!(sum < choice && choice < gather, "{sum} {choice} {gather}");
    let to = |u: u64| u + u64::from(u > choice as u64) + u64::from(sums_too && u > gather as u64);
    let old = p.units.clone();
    let mut units = vec![];
    for (i, u) in old.iter().enumerate() {
        let mut u = u.clone();
        // Who waited for the gather waits for the last one.
        let last = |w: u64| to(w) + u64::from(sums_too && w == gather as u64);
        u.waits.iter_mut().for_each(|w| w.0 = last(w.0));
        for s in u.int_srcs.iter_mut().flat_map(|s| &mut s.srcs) {
            if let SrcWire::Post { unit, .. } = s {
                *unit = to(*unit);
            }
        }
        let half = |k: usize, u: &UnitWire| UnitWire {
            contract: ContractIxWire(base + 1 + k as u64),
            binding: new[k].1.clone(),
            stream: StreamIxWire(new[k].2),
            ..u.clone()
        };
        if i == sum {
            u.contract = ContractIxWire(base);
            units.push(u);
        } else if i == choice {
            let mut second = half(1, &u);
            second.waits = vec![UnitIxWire(to(sum as u64))];
            units.extend([half(0, &u), second]);
        } else if i == gather {
            let mut all = half(2, &u);
            all.waits = if form == Form::NoWait {
                vec![]
            } else {
                vec![UnitIxWire(to(choice as u64) + 1)]
            };
            units.push(all);
            if sums_too {
                units.push(half(3, &u));
            }
        } else {
            // Who read a GPU's rows where that GPU made them reads them where the gather puts all
            // rows.
            let mut k = contracts[u.contract.0 as usize].clone();
            let old_place = |b: BufferIxWire| moved.iter().find(|x| x.0 == b).map_or(b, |x| x.1);
            let reads = k
                .inputs
                .iter_mut()
                .map(|p| &mut p.view)
                .chain(k.events.iter_mut().flat_map(|e| &mut e.reads));
            reads.for_each(|v| on_buffers(v, old_place));
            for a in k
                .events
                .iter_mut()
                .flat_map(|e| &mut e.launches)
                .flat_map(|l| &mut l.args)
            {
                if let ArgWire::Ptr { buffer, .. } = a {
                    *buffer = old_place(*buffer);
                }
            }
            if i > gather && k != contracts[u.contract.0 as usize] {
                u.contract = ContractIxWire(contracts.len() as u64);
                contracts.push(k);
            }
            units.push(u);
        }
    }
    p.units = units;
    for s in &mut p.exit_srcs {
        if let SrcWire::Post { unit, .. } = s {
            *unit = to(*unit);
        }
    }
    p.hints = pieces(p, contracts);
    d
}

/// **The builder makes the plan by rows itself**, and every check accepts it: both blocks' choices,
/// each GPU its own rows of the larger step, and in the smaller one all rows, as one value.
#[test]
fn the_builder_makes_it() {
    let (m, blocks) = model_with(Router::Within);
    for cards in [2, 4] {
        made_by_rows(cards, &m, blocks);
    }
}

/// The same on `cards` GPUs.
fn made_by_rows(cards: u64, m: &TokenModel, blocks: [Block; 2]) {
    let nodes = blocks.iter().map(|b| b.choice).collect();
    let d = plans_by(
        cards,
        m,
        &SENT,
        no_more,
        OwnRows {
            nodes,
            from: ROWS as u64,
            ..OwnRows::default()
        },
    );
    let p = &d.plans[0];
    println!(
        "BUILT on {cards}, parameters {:?}, unsourced {:?}",
        p.frame.params,
        unsourced(p, &d.contracts)
    );
    for no in refusals::<LmLibrary>(&d) {
        println!("BUILT said {no:?}");
    }
    assert_eq!(refusal(m, &d), None);
    let by_both = |n: NodeIxWire| {
        p.units
            .iter()
            .filter(|u| {
                u.binding
                    .body_nodes
                    .iter()
                    .any(|b| b.base == n && b.sub == 0)
            })
            .count()
    };
    assert_eq!(
        blocks.map(|b| by_both(b.choice) as u64),
        [cards; 2],
        "each GPU makes its rows"
    );
    let small = d.plans[1].units.iter().filter(|u| {
        blocks.iter().any(|b| {
            u.binding
                .body_nodes
                .iter()
                .any(|n| n.base == b.choice && n.sub == 0)
        })
    });
    let launches: Vec<usize> = small
        .map(|u| d.contracts[u.contract.0 as usize].events.len())
        .collect();
    assert_eq!(
        launches,
        vec![cards as usize; 2],
        "in a small step one unit makes the value on every GPU"
    );
}

/// **What every check says of each form**, printed: the first refusal of each.
#[test]
fn what_each_check_says() {
    let (m, [first, _]) = model_with(Router::Within);
    let today = toy(&m, first, Form::Today, Count::Fixed);
    assert_eq!(
        today.plans[0].hints,
        pieces(&today.plans[0], &today.contracts),
        "the hints are the builder's own"
    );
    let named = |n: NodeIxWire| {
        let p = &today.plans[0];
        for (i, u) in p.units.iter().enumerate().filter(|(_, u)| {
            u.binding
                .body_nodes
                .iter()
                .chain(u.binding.outputs.iter().map(|t| &t.node))
                .any(|x| x.base == n)
        }) {
            println!(
                "UNIT {i} stream {} waits {:?} {:?}",
                u.stream.0, u.waits, u.binding
            );
            println!("     {:?}", today.contracts[u.contract.0 as usize]);
        }
    };
    named(first.scores);
    named(first.choice);
    println!("FRAME {:?}", today.plans[0].frame.params);
    assert_eq!(refusals::<LmLibrary>(&today), vec![], "the control");
    for count in [Count::Fixed, Count::Own] {
        let honest = toy(&m, first, Form::ByRows, count);
        for form in [
            Form::SumWhole,
            Form::ByRows,
            Form::WrongHalf,
            Form::SumLacksARow,
            Form::NoGather,
            Form::Exchanged,
            Form::SumsLeft,
            Form::SumElsewhere,
            Form::NoWait,
            Form::Twice,
            Form::SaysMore,
            Form::WeakFact,
            Form::NoLeast,
            Form::RowsNobody,
            Form::NoMost,
            Form::BoundedFact,
            Form::Overlap,
            Form::OthersNames,
            Form::OthersSum,
        ] {
            let d = toy(&m, first, form, count);
            println!(
                "UNSOURCED {form:?} {count:?}: {:?}",
                unsourced(&d.plans[0], &d.contracts)
            );
            for no in refusals::<LmLibrary>(&d) {
                println!("SAID {form:?} {count:?}: {no:?}");
            }
            println!("WHOLE {form:?} {count:?}: {:?}", refusal(&m, &d));
            // The same liar with the honest plan's certificates, where the units have the same
            // numbers.
            let mut forged = d;
            if forged.plans[0].units.len() == honest.plans[0].units.len() {
                forged.plans[0].hints = honest.plans[0].hints.clone();
                for no in refusals::<LmLibrary>(&forged) {
                    println!("FORGED {form:?} {count:?}: {no:?}");
                }
            }
        }
    }
}

fn node(s: &Src) -> NodeIxWire {
    match s {
        Src::Node(n, _) | Src::Copy(n, _) => *n,
    }
}
