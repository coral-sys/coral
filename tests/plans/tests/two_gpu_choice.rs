//! **A choice of experts on two GPUs is made once, by the first**, and the builder brings it to
//! both by one step of its own. What the other tests here hold is that nothing else can stand in
//! that step's place: a plan without it is refused by the plan verifier, at the reader on the
//! second GPU, and the second GPU may not help itself by a choice of its own. So their plans leave
//! the step out. A plan with it is in `two_gpu_experts`. The graph is two feed-forward blocks of
//! DeepSeek-V2 at small sizes, without the attention between them, whose operators have no halves
//! yet.
//!
//! **Over four GPUs the whole plan is checked**, with the step that brings the first one's choice
//! to all of them ([`SENT`]): each GPU weighs the experts itself, by the one choice. A GPU that
//! chooses for itself and a part that is missing are refused.
//!
//! The kernels are the CPU's (`coral-cpu-kernels`), of which one GPU runs a copy or a half. The two
//! joins of the halves are stand-ins, contracts without code. Nothing here runs a plan.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use coral_cpu_kernels::{catalog, TARGET};
use coral_test_plans::libraries::LmLibrary;
use coral_model_deepseek2::graph::own;
use coral_planner_lm::plan::frame::Pool;
use coral_planner_lm::plan::halves::split;
use coral_planner_lm::plan::{build, PlanLayout, Src, Target, WalkStep};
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
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire};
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
        requests: 4,
        tokens: 4,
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
        // The router's product may be the first GPU's, whole, and so may the weights.
        if [ops::MATMUL, own::EXPERT_WEIGHTS].contains(&e.covers.ops[0].op.as_str()) {
            e.covers.parts.push(PartPatternWire::Whole);
        }
        e.covers.buckets = CLASSES.to_vec();
        e.build = KernelBuild::Whole(on_rank);
    }
    type Build = fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>;
    let mut joint = |id: &str, (mode, op, words): (OpModeWire, &str, usize), build: Build| {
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
            parts: vec![PartPatternWire::Whole],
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
        side_by_side,
    );
    joint("t/added", (OpModeWire::Compute, ops::ADD, 3), added);
    joint("t/sent", (OpModeWire::Gather, own::EXPERT_CHOICE, 5), sent);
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
        // Only the joint gathers go, which bring a choice to both GPUs. Each GPU's own gather of
        // the rows that emit stays.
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
        own_rows: coral_planner_lm::plan::OwnRows::default(),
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

/// GPU 0 alone makes each choice and its weights, whole, in the order in which one kernel computes
/// both, and one step brings the choice to both GPUs, in front of all that read it after the
/// weights; every other operator of the experts is on both.
#[test]
fn the_first_gpu_makes_the_choice_and_its_weights() {
    let (m, blocks) = model();
    let mut g = m.graph.clone();
    let steps = split(&mut g, &HALVES, 2)
        .expect("a split")
        .steps(&g)
        .expect("steps");
    for b in blocks {
        let at = steps
            .iter()
            .position(|x| x.item == Item::Compute(b.choice))
            .expect("a step");
        let made: Vec<_> = steps[at..at + 2]
            .iter()
            .map(|x| (x.item, x.rank, x.joint, x.part))
            .collect();
        assert_eq!(
            made,
            [b.choice, b.weights].map(|n| (Item::Compute(n), 0, false, PartNeedWire::Whole))
        );
        let again = steps[at + 2..]
            .iter()
            .filter(|x| [b.choice, b.weights].contains(&x.item.node()));
        assert_eq!(
            again.map(|x| (x.item, x.joint)).collect::<Vec<_>>(),
            [(Item::Gather(b.choice), true)],
            "once"
        );
        let copy = steps
            .iter()
            .position(|x| x.item == Item::Gather(b.choice))
            .expect("a step");
        let reader = |x: &WalkStep| !x.joint && x.inputs.iter().any(|s| node(s) == b.choice);
        assert!(
            !steps[at + 2..copy].iter().any(reader),
            "nobody reads it before it is copied"
        );
        let reads = |rank| steps.iter().filter(|x| x.rank == rank && reader(x)).count();
        assert_eq!(
            [reads(0), reads(1)],
            [4, 3],
            "three products a GPU, and the weights on the first"
        );
    }
}

fn node(s: &Src) -> NodeIxWire {
    match s {
        Src::Node(n, _) | Src::Copy(n, _) => *n,
    }
}

/// **Without the copy nothing brings the picks to GPU 1**: refused at the first unit there that
/// reads them, by the node.
#[test]
fn a_reader_on_the_second_gpu_has_no_picks() {
    let (m, [first, _]) = model();
    let d = plans(&m, &HALVES, no_more);
    let Some(Refusal::Failed {
        rule, cause, site, ..
    }) = refusal(&m, &d)
    else {
        panic!("the plan is taken")
    };
    let unit = &d.plans[0].units[site.unit.expect("a unit").0 as usize];
    let read = &unit.binding.inputs[site.port.expect("a port") as usize].node;
    assert_eq!(
        (rule, cause),
        (
            Rule::ReachingDefs,
            "no entry fact or earlier output stores the read verbatim"
        )
    );
    assert_eq!(
        (site.plan, unit.stream.0, read.base, read.sub),
        (Some(0), 1, first.choice, 0)
    );
}

/// **GPU 1 chooses for itself**, and weighs, by its own kernels: its readers then have what they
/// read, but one value has two makers, which may choose differently. Where GPU 1 chooses right
/// after GPU 0 it has no scores, since GPU 0 alone computes the router's product; where it chooses
/// after GPU 0's readers, one of these has read a choice that is made again.
#[test]
fn a_second_choice_is_refused() {
    let (m, blocks) = model();
    let chosen_twice = |beside: bool| {
        let d = plans(&m, &HALVES, |steps| {
            for n in blocks.iter().flat_map(|b| [b.choice, b.weights]) {
                let at = steps
                    .iter()
                    .position(|x| x.item == Item::Compute(n))
                    .expect("a step");
                let own = WalkStep {
                    rank: 1,
                    ..steps[at].clone()
                };
                let reads = |x: &WalkStep| x.rank == 1 && x.inputs.iter().any(|s| node(s) == n);
                let first_reader = steps.iter().position(reads).expect("a reader");
                steps.insert(if beside { at + 1 } else { first_reader }, own);
            }
        });
        why(&m, &d)
    };
    let none = "no entry fact or earlier output stores the read verbatim";
    let after = "a unit at or after the reader computes the node the input port reads (a kernel that writes and reads the same node in one unit is refused)";
    assert_eq!(
        [chosen_twice(true), chosen_twice(false)],
        [(Rule::ReachingDefs, none), (Rule::ReachingDefs, after)]
    );
}

/// Nor may the certificate say that each GPU has a copy of the choice, each read on its own GPU: a
/// choice accepts more than one result.
#[test]
fn a_choice_that_is_copied_is_refused() {
    let (m, [first, _]) = model();
    let mut d = plans(&m, &HALVES, no_more);
    let mut uses = vec![];
    for (base, reader) in (0..).map(NodeIxWire).zip(&d.reference_graph.nodes) {
        // The graph's own edge reads the first copy; copy `k` of a reader reads its own GPU's.
        let subs = if matches!(d.cert[base.0 as usize], RewriteWire::Replicate { .. }) {
            0..3
        } else {
            0..1u64
        };
        for (sub, (input, _)) in subs.flat_map(|sub| {
            let of = reader
                .inputs
                .iter()
                .enumerate()
                .filter(|(_, i)| i.source.base == first.choice);
            of.map(move |i| (sub, i))
        }) {
            uses.push(UseWire {
                consumer: NodeIdWire { base, sub },
                input: input as u64,
                copy: sub.saturating_sub(1),
            });
        }
    }
    assert_eq!(
        uses.len(),
        1 + 3 * 3,
        "the weights once, three products on two GPUs"
    );
    d.cert[first.choice.0 as usize] = RewriteWire::Replicate { copies: 2, uses };
    assert_eq!(
        why(&m, &d),
        (
            Rule::Admissible,
            "copied node's operation is not continuous"
        )
    );
}

/// A line's law stands in the plan, and one that the library does not list is refused by its name.
/// Control: with the law of the dense operators the library takes the same tables.
#[test]
fn a_law_that_the_library_does_not_list_is_refused_by_name() {
    let (m, _) = model();
    let mut how = HALVES;
    how[5].law = "t/nobodys";
    let [good, bad] = [&HALVES, &how].map(|how| plans(&m, how, no_more));
    let gate = |p: &PartUseWire| bad.policy.ops[p.op as usize].id == ops::GATED_SILU;
    let row = bad
        .reference_graph
        .parts
        .iter()
        .position(gate)
        .expect("the gate is halved");
    for (i, law) in bad.policy.parts.iter().enumerate() {
        assert_eq!(
            law.id,
            if i == row {
                "t/nobodys"
            } else {
                "coral/partition"
            }
        );
    }
    let judged = |d: &DeploymentWire| <LmLibrary>::check(&checked(d)).err();
    let unknown = LibraryRefusal::UnknownId(SpecKind::Partition, row, "t/nobodys".into());
    assert_eq!(
        [judged(&good), judged(&bad)],
        [None, Some(Refusal::Library(unknown))]
    );
}

// ---------------------------------------------------------------- Whole plans
/// **The plans of four GPUs that go by one choice are taken by the plan verifier**, and so are
/// those of two by the same code. The first GPU alone chooses, one step brings the choice to all,
/// and on every GPU the weights and the three products of a block read what that step left there.
#[test]
fn four_gpus_go_by_one_choice() {
    let (m, blocks) = model_with(Router::Within);
    for cards in [2, 4] {
        let d = plans_on(cards, &m, &SENT, no_more);
        assert_eq!(refusal(&m, &d), None, "{cards} GPUs");
        // The plan that loads the weights cuts them, and chooses nothing.
        let chooses = |n: &NodeIdWire| blocks.iter().any(|b| b.choice == n.base);
        let serves = |p: &&PlanWire| {
            p.units
                .iter()
                .any(|u| u.binding.body_nodes.iter().any(chooses))
        };
        let serving: Vec<_> = d.plans.iter().filter(serves).collect();
        assert_eq!(serving.len(), CLASSES.len());
        for (p, b) in serving
            .into_iter()
            .flat_map(|p| blocks.iter().map(move |b| (p, b)))
        {
            let is = |t: &TargetWire| {
                t.node
                    == NodeIdWire {
                        base: b.choice,
                        sub: 0,
                    }
            };
            let units = || {
                p.units
                    .iter()
                    .map(|u| (u, &d.contracts[u.contract.0 as usize]))
            };
            let makers =
                units().filter(|(u, _)| u.binding.body_nodes.iter().any(|n| n.base == b.choice));
            assert_eq!(
                makers.map(|(u, _)| u.stream.0).collect::<Vec<_>>(),
                [0],
                "one GPU chooses"
            );
            let brings =
                units().filter(|(u, c)| c.body.is_empty() && u.binding.outputs.iter().any(is));
            let launches = brings
                .map(|(_, c)| c.events[0].launches.len() as u64)
                .filter(|n| *n > 1);
            assert_eq!(
                launches.collect::<Vec<_>>(),
                [cards],
                "one step over all GPUs brings the choice"
            );
            for gpu in 0..cards {
                let reads = |(u, c): &(&UnitWire, &ContractWire)| {
                    u.stream.0 == gpu && !c.body.is_empty() && u.binding.inputs.iter().any(is)
                };
                assert_eq!(
                    units().filter(reads).count(),
                    4,
                    "GPU {gpu} of {cards}: the weights and three products"
                );
            }
        }
    }
    // Without that step the other GPUs have nothing to go by.
    let alone = plans_on(4, &m, &SENT, |steps| {
        steps.retain(|x| !(x.joint && matches!(x.item, Item::Gather(_))))
    });
    assert_eq!(
        refused_at(&m, &alone),
        Some((
            Rule::ReachingDefs,
            NOBODY_STORED_IT,
            1,
            vec![blocks[0].weights]
        ))
    );
}

/// Where a plan of `d` is refused: the rule, its cause, the GPU of the unit and the nodes that this
/// computes.
fn refused_at(
    m: &TokenModel,
    d: &DeploymentWire,
) -> Option<(Rule, &'static str, u64, Vec<NodeIxWire>)> {
    let Refusal::Failed {
        rule, cause, site, ..
    } = refusal(m, d)?
    else {
        panic!("a refusal of no plan")
    };
    let u =
        &d.plans[site.plan.expect("a plan") as usize].units[site.unit.expect("a unit").0 as usize];
    Some((
        rule,
        cause,
        u.stream.0,
        u.binding.body_nodes.iter().map(|n| n.base).collect(),
    ))
}

/// The cause of a refusal of a unit that computes something that the rewritten graph has not.
const NOT_IN_THE_GRAPH: &str =
    "a body node is not a computed node of the derived graph with the contract's op and inputs";
/// That of one that reads what nothing left there.
const NOBODY_STORED_IT: &str = "no entry fact or earlier output stores the read verbatim";

/// **A part that is missing is refused**: the fourth GPU never computes its part of the head; and
/// the join of the parts takes the third one's twice.
#[test]
fn a_missing_part_of_four_is_refused() {
    let (m, _) = model_with(Router::Within);
    // The head's product is the last node but the sampler.
    let logits = NodeIxWire(m.graph.nodes.len() as u64 - 2);
    let head = |x: &WalkStep| x.item.node() == logits && x.rank == 3 && !x.joint;
    let d = plans_on(4, &m, &SENT, |steps| {
        let all = steps.len();
        steps.retain(|x| !head(x));
        assert_eq!(all - steps.len(), 1, "one part goes");
    });
    // At the step that joins the parts, which stands on the first GPU's stream.
    assert_eq!(
        refused_at(&m, &d),
        Some((Rule::ReachingDefs, NOBODY_STORED_IT, 0, vec![logits]))
    );
    let mut d = plans_on(4, &m, &SENT, no_more);
    let joins = |u: &&mut UnitWire| u.binding.inputs.iter().map(|t| t.node.sub).eq(1..=4);
    let u = d.plans[0]
        .units
        .iter_mut()
        .find(joins)
        .expect("a join of four parts");
    u.binding.inputs[3].node.sub = 3;
    let joined = u.binding.body_nodes[0].base;
    assert_eq!(
        refused_at(&m, &d),
        Some((Rule::Bindings, NOT_IN_THE_GRAPH, 0, vec![joined]))
    );
}

/// **The same choice made again is no copy of it.** Here the scores are one joined value, so every
/// GPU has the very same ones under one name. A GPU that chooses once more from them names what it
/// chose as the first one's choice, and nothing in the names tells the two apart. Refused, since
/// two units would make one value: beside the step that brings the first one's choice, and where
/// every GPU chooses for itself and no such step is left.
#[test]
fn the_same_choice_made_again_is_no_copy() {
    let (m, blocks) = model_with(Router::Within);
    let told = |again: &[u64], brought: bool| {
        let d = plans_on(4, &m, &SENT, |steps| {
            for b in blocks {
                let at = steps
                    .iter()
                    .position(|x| x.item == Item::Compute(b.choice))
                    .expect("a choice");
                assert_eq!(
                    steps[at].inputs,
                    [Src::Node(b.scores, 0)],
                    "the joined scores"
                );
                let own = again.iter().map(|rank| WalkStep {
                    rank: *rank,
                    ..steps[at].clone()
                });
                let own: Vec<_> = own.collect();
                steps.splice(at + 1..at + 1, own);
            }
            steps.retain(|x| brought || blocks.iter().all(|b| x.item != Item::Gather(b.choice)));
        });
        match refusal(&m, &d) {
            None => None,
            Some(Refusal::Failed { rule, cause, .. }) => Some((rule, cause)),
            Some(other) => panic!("{other:?}"),
        }
    };
    assert_eq!(told(&[], true), None, "control");
    let twice = || Some((Rule::KeyForms, "two units of a plan compute one node"));
    assert_eq!(
        [told(&[3], true), told(&[1, 2, 3], false)],
        [twice(), twice()]
    );
}

/// **A joined value is made once**: the join of the head stands twice, the same operator over the
/// same parts, so every GPU has the value under its one name from two units. Refused for that. And
/// a GPU that works the whole head out for itself, by the product, and names the result as the
/// joined one: that is no node of the plan's graph, whose joined value is a join.
#[test]
fn a_joined_value_worked_out_again_is_no_copy() {
    let (m, _) = model_with(Router::Within);
    let logits = NodeIxWire(m.graph.nodes.len() as u64 - 2);
    let node = &m.graph.nodes[logits.0 as usize];
    let twice = plans_on(4, &m, &SENT, |steps| {
        let at = steps
            .iter()
            .position(|x| x.joint && x.item == Item::Compute(logits))
            .expect("the join");
        steps.insert(at + 1, steps[at].clone());
    });
    assert_eq!(
        why(&m, &twice),
        (Rule::KeyForms, "two units of a plan compute one node")
    );
    let d = plans_on(4, &m, &SENT, |steps| {
        let at = steps
            .iter()
            .position(|x| x.joint && x.item == Item::Compute(logits))
            .expect("the join");
        let part = steps[..at]
            .iter()
            .rfind(|x| x.item == Item::Compute(logits) && x.rank == 3)
            .expect("a part")
            .clone();
        // The rows are a copy on each GPU, and the weight is taken whole.
        let inputs = vec![part.inputs[0], Src::Node(node.inputs[1].0, 0)];
        let again = WalkStep {
            part: PartNeedWire::Whole,
            op: node.op as u64,
            node: Src::Node(logits, 0),
            len: node.len,
            inputs,
            ..part
        };
        steps.insert(at + 1, again);
    });
    assert_eq!(
        refused_at(&m, &d),
        Some((Rule::Bindings, NOT_IN_THE_GRAPH, 3, vec![logits]))
    );
}

/// **Each GPU's own copy of a value has a name of its own**: a reader on the fourth GPU that says
/// that it reads the first one's copy of the experts' weights, while its bytes hold its own, is
/// refused.
#[test]
fn a_reader_that_names_another_gpus_copy_is_refused() {
    let (m, [first, _]) = model_with(Router::Within);
    let mut d = plans_on(4, &m, &SENT, no_more);
    let named = |t: &TargetWire| t.node.base == first.weights;
    let reads = |u: &&mut UnitWire| u.stream.0 == 3 && u.binding.inputs.iter().any(named);
    let u = d.plans[0]
        .units
        .iter_mut()
        .find(reads)
        .expect("a reader of the weights");
    let port = u.binding.inputs.iter().position(named).expect("the port");
    assert_eq!(u.binding.inputs[port].node.sub, 4, "its own copy");
    u.binding.inputs[port].node.sub = 1;
    let reader = u.binding.body_nodes.iter().map(|n| n.base).collect();
    assert_eq!(
        refused_at(&m, &d),
        Some((Rule::Bindings, NOT_IN_THE_GRAPH, 3, reader))
    );
}

/// **The sources of a join stand in the GPUs' order**, in the names and in the bytes: the third and
/// the fourth exchanged in either is refused, at the join of the head.
#[test]
fn exchanged_sources_of_a_join_are_refused() {
    let (m, _) = model_with(Router::Within);
    let logits = NodeIxWire(m.graph.nodes.len() as u64 - 2);
    let good = plans_on(4, &m, &SENT, no_more);
    assert_eq!(refusal(&m, &good), None, "control");
    let is = |u: &UnitWire| {
        u.binding.body_nodes.iter().any(|n| n.base == logits)
            && u.binding.inputs.iter().map(|t| t.node.sub).eq(1..=4)
    };
    let at = good.plans[0]
        .units
        .iter()
        .position(is)
        .expect("the join of the head");
    let mut names = good.clone();
    names.plans[0].units[at].binding.inputs.swap(2, 3);
    assert_eq!(
        refused_at(&m, &names),
        Some((Rule::Bindings, NOT_IN_THE_GRAPH, 0, vec![logits]))
    );
    let mut bytes = good.clone();
    let c = bytes.plans[0].units[at].contract.0 as usize;
    bytes.contracts[c].inputs.swap(2, 3);
    assert_eq!(
        refused_at(&m, &bytes),
        Some((Rule::ReachingDefs, NOBODY_STORED_IT, 0, vec![logits]))
    );
}
