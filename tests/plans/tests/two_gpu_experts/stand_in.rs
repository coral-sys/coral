//! **Stand-ins for the contracts of two GPUs**: what a kernel over both would say of its inputs,
//! its value and its result, in one launch that no code stands behind. Each value is in the format
//! that the model gives it. Nothing here runs.
use coral_cpu_kernels::{catalog, TARGET};
use coral_model_qwen36::graph::own_ops::{GATED_SIGMOID, RMS_NORM_PLUS_ONE};
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::{
    AffineWire, ArgWire, AssertWire, AxisWire, BindingWire, BodyNodeWire, CellWire, ContractWire,
    EventWire, LaunchWire, LinearWire, NodeIdWire, OperandWire, OutputWire, PortWire, TargetWire,
    VarWire, ViewWire, WordKindWire, WordWire,
};
use coral_plan_schema::experts::{EXPERT_CHOICE, EXPERT_PRODUCT, EXPERT_SUM, EXPERT_WEIGHTS, SLICE};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::*;
use coral_plan_schema::token_step::{ops, SETTINGS_WORDS};

/// The classes: every row of a record gives a word, so no table names the rows that do.
pub const CLASSES: [BatchBucketWire; 2] = [
    BatchBucketWire {
        requests: 4,
        tokens: 4,
    },
    BatchBucketWire {
        requests: 1,
        tokens: 1,
    },
];

/// What makes a contract.
pub type Build = fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>;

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

/// That each of the first `count` words of buffer `b` is a number from 0 to `most - 1`, as every
/// router's contract says of the experts that it leaves. A plan whose GPUs copy such a list is
/// refused without it.
fn one_of(b: u64, count: u64, most: u64) -> Vec<AssertWire> {
    let at_least_0 = |constant: i64, by: i64| AssertWire::AllHold {
        rank: 1,
        bounds: vec![lin(count as i64, vec![])],
        guards: vec![],
        conclusion: AffineWire {
            linear: lin(constant, vec![]),
            words: vec![(
                by,
                WordWire {
                    buffer: BufferIxWire(b),
                    index: lin(0, vec![(1, VarWire::Dim(0))]),
                    kind: WordKindWire::I32,
                },
            )],
        },
    };
    vec![at_least_0(0, 1), at_least_0(most as i64 - 1, -1)]
}

/// What an operator reads as input `i`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Read {
    /// Numbers of the item's row.
    Row,
    /// The experts that the row takes: GPU 0's choice, of which GPU 1 has a copy.
    Ids,
    /// Numbers that every row shares.
    Weight,
}

fn read(op: &str, i: usize) -> Read {
    match (op, i) {
        (EXPERT_PRODUCT | EXPERT_WEIGHTS, 1) => Read::Ids,
        (EXPERT_PRODUCT, 2..) | (ops::MATMUL | RMS_NORM_PLUS_ONE | ops::LOOKUP, 1) | (SLICE, 0) => {
            Read::Weight
        }
        _ => Read::Row,
    }
}

/// The GPU of each operation of `need`: over all GPUs a half's by its name, a copy's by how often
/// its node came before, and any other GPU 0's.
fn gpus(need: &NeedWire<'_>) -> Vec<u64> {
    if !matches!(need.part, PartNeedWire::AllRanks { .. }) {
        return vec![need.rank; need.ops.len()];
    }
    let of = |(i, o): (usize, &NeedOpWire)| {
        let earlier = need.ops[..i].iter().any(|b| b.node == o.node);
        let halved = need
            .ops
            .iter()
            .any(|b| b.node.base == o.node.base && b.node.sub == 2);
        u64::from(if halved { o.node.sub == 2 } else { earlier })
    };
    need.ops.iter().enumerate().map(of).collect()
}

/// The number format of input `input` of operation `o`, or of its value: a client's as the model
/// says it, else by the operators' words. The chosen experts' numbers have the type that the
/// kernels beside them write: i64 the CPU's, beside f32, and i32 the H100's, beside bf16.
fn format<'a>(
    need: &'a NeedWire<'_>,
    o: &NeedOpWire,
    input: Option<usize>,
) -> Result<&'a str, &'static str> {
    let spec = need.op_spec(o).ok_or("an op is not in the plan's table")?;
    if let Some(leaf) = need.leaf_format(input.map_or(&o.node, |i| &o.inputs[i])) {
        return Ok(&leaf.id);
    }
    let named = |word: Option<&u64>| {
        if word == Some(&0) {
            "coral/bf16"
        } else {
            "coral/f32"
        }
    };
    let sum = need
        .policy
        .ops
        .iter()
        .find(|r| r.id == ops::ADD)
        .ok_or("a model without a sum")?;
    let model = named(sum.attributes.get(2));
    Ok(match (spec.id.as_str(), input) {
        (EXPERT_CHOICE, None) | (EXPERT_PRODUCT | EXPERT_WEIGHTS, Some(1))
            if model == "coral/f32" =>
        {
            "coral/i64"
        }
        (EXPERT_CHOICE, None) | (EXPERT_PRODUCT | EXPERT_WEIGHTS, Some(1)) => "coral/i32",
        (EXPERT_WEIGHTS, None) | (EXPERT_SUM | GATED_SIGMOID, Some(0)) => "coral/f32",
        (ops::MATMUL, None) => named(spec.attributes.get(3)),
        _ => model,
    })
}

/// The bytes of a number.
fn width(format: &str) -> u64 {
    match format {
        "coral/bf16" => 2,
        "coral/i64" => 8,
        _ => 4,
    }
}

/// What a contract holds in one buffer, which has the number of its place: on which GPU, which
/// value, how it is read, how many numbers, in which format.
struct Slot<'a> {
    gpu: u64,
    node: NodeIdWire,
    how: Read,
    len: u64,
    format: &'a str,
}

/// How many numbers of a port operation `o` reads as input `i`.
fn numbers(need: &NeedWire<'_>, o: &NeedOpWire, i: usize) -> Result<u64, &'static str> {
    let spec = need.op_spec(o).ok_or("an op is not in the plan's table")?;
    let w = |at: usize| spec.attributes.get(at).copied().unwrap_or(1);
    Ok(match (spec.id.as_str(), i) {
        (EXPERT_CHOICE, _) | (EXPERT_WEIGHTS, 0) => w(0),
        (EXPERT_WEIGHTS | EXPERT_PRODUCT, 1) => w(1),
        (EXPERT_PRODUCT, 0) => w(2) * if w(4) == 1 { w(1) } else { 1 },
        (EXPERT_PRODUCT, _) => w(6) / w(7) * w(2) * w(3),
        (SLICE, _) => w(0) * w(1),
        (ops::MATMUL, 0) => w(2),
        (ops::MATMUL | ops::LOOKUP, 1) => w(1) * w(2),
        (ops::LOOKUP, _) => 1,
        (ops::SAMPLE, 0) => w(0),
        (ops::SAMPLE, 1) => SETTINGS_WORDS,
        (RMS_NORM_PLUS_ONE, 1) => w(1),
        (coral_planner_lm::plan::halves::CONCAT, _) => o.len / 2,
        (EXPERT_SUM, 0) => w(0),
        (EXPERT_SUM, _) => w(0) * w(1),
        (GATED_SIGMOID, 0) => w(0),
        _ => o.len,
    })
}

/// `need` is for the copy of a value to both GPUs.
fn is_copy(need: &NeedWire<'_>) -> bool {
    need.ops.iter().all(|o| o.mode == OpModeWire::Gather)
}

/// `need` is for the join of two halves.
fn is_join(need: &NeedWire<'_>) -> bool {
    let halves = |o: &NeedOpWire| matches!(&o.inputs[..], [a, b] if (a.base, a.sub, b.sub) == (b.base, 1, 2));
    need.part == PartNeedWire::Whole && need.ops.iter().all(halves)
}

/// The contract of all operations of `need`, or of its first alone if it is not for all GPUs: a
/// port for each value that they read of others, on the GPU of the operation that reads it, and the
/// last one's value. Over both GPUs the value is on both; the join of two halves is such a unit
/// too, and reads each GPU's half there; and so is the copy of a value of GPU 0's, which has no
/// operation.
pub fn build_over_both_gpus(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    of_first(
        need,
        if matches!(need.part, PartNeedWire::AllRanks { .. }) {
            need.ops.len()
        } else {
            1
        },
    )
}

/// The choice of experts and their weights on one GPU, as the router's kernel makes them, but the
/// weights are its only output: what the plan verifier refuses.
pub fn choice_hidden(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    of_first(need, 2)
}

/// The contract of the first `n` operations of `need`, with the value of the last of them.
fn of_first(need: &NeedWire<'_>, n: usize) -> Result<BuiltWire, &'static str> {
    let all = matches!(need.part, PartNeedWire::AllRanks { .. });
    let covered = need.ops.get(..n).ok_or("no operation")?;
    let need = &NeedWire {
        ops: covered.to_vec(),
        ..need.clone()
    };
    let rows = need.param("rows").ok_or("the plan lacks the parameter")?;
    let gpus = gpus(need);
    let join = is_join(need);
    let copy = is_copy(need);
    let over_both = join || all || copy;
    let mut ports: Vec<Slot<'_>> = vec![];
    let mut body = vec![];
    for (at, o) in need.ops.iter().enumerate() {
        let id = need
            .op_spec(o)
            .ok_or("an op is not in the plan's table")?
            .id
            .as_str();
        if copy {
            ports.push(Slot {
                gpu: 0,
                node: o.node.clone(),
                how: Read::Ids,
                len: o.len,
                format: format(need, o, None)?,
            });
            continue;
        }
        let mut args = vec![];
        for (i, n) in o.inputs.iter().enumerate() {
            let inside = |own: bool| {
                need.ops[..at]
                    .iter()
                    .zip(&gpus)
                    .position(|(b, gpu)| b.node == *n && (!own || *gpu == gpus[at]))
            };
            if let Some(b) = inside(true).or_else(|| inside(false)) {
                args.push(OperandWire::Body(b as u64));
                continue;
            }
            let how = read(id, i);
            let gpu = if join { i as u64 } else { gpus[at] };
            let known = ports.iter().position(|p| (p.gpu, &p.node) == (gpu, n));
            args.push(OperandWire::Input(known.unwrap_or(ports.len()) as u64));
            if known.is_none() {
                let (len, format) = (numbers(need, o, i)?, format(need, o, Some(i))?);
                ports.push(Slot {
                    gpu,
                    node: n.clone(),
                    how,
                    len,
                    format,
                });
            }
        }
        body.push(BodyNodeWire {
            op: o.op,
            args,
            len: aff(o.len as i64, vec![]),
        });
    }
    let last = need.ops.last().ok_or("no operation")?;
    let writers: Vec<u64> = if over_both {
        vec![0, 1]
    } else {
        vec![need.rank]
    };
    let made = format(need, last, None)?;
    let n = ports.len();
    let mut slots = ports;
    slots.extend(writers.iter().map(|gpu| Slot {
        gpu: *gpu,
        node: last.node.clone(),
        how: Read::Row,
        len: last.len,
        format: made,
    }));
    let codecs = slots
        .iter()
        .map(|x| need.codec(x.format, &[]))
        .collect::<Option<Vec<u64>>>();
    let codecs = codecs.ok_or("the plan lacks a format")?;
    // A card's own copy is the first that it keeps.
    let own = |n: &NodeIdWire| match need.part {
        PartNeedWire::Copy { .. } => NodeIdWire {
            base: n.base,
            sub: 1,
        },
        _ => n.clone(),
    };
    let view = |b: usize, all: bool| {
        let Slot {
            how, len, format, ..
        } = slots[b];
        let width = width(format);
        let row = (how != Read::Weight).then_some(((len * width) as i64, VarWire::Dim(0)));
        let offset = aff(
            0,
            row.into_iter()
                .chain([(width as i64, VarWire::Dim(2))])
                .collect(),
        );
        let cell = CellWire {
            buffer: BufferIxWire(b as u64),
            offset,
            width,
        };
        let count = if all {
            lin(need.bucket.tokens as i64, vec![])
        } else {
            lin(0, vec![(1, VarWire::Param(rows))])
        };
        ViewWire {
            rank: 3,
            bounds: vec![count, lin(1, vec![]), lin(len as i64, vec![])],
            guards: vec![],
            write_units: if b < n { vec![] } else { vec![cell.clone()] },
            cells: vec![cell],
            codec: codecs[b],
            lane: lin(0, vec![]),
        }
    };
    let target = |node: &NodeIdWire, how: Read| TargetWire {
        node: node.clone(),
        group: aff(if how == Read::Weight { -1 } else { -2 }, vec![]),
        index: aff(
            0,
            if how == Read::Weight {
                vec![]
            } else {
                vec![(1, VarWire::Dim(0))]
            },
        ),
        element: aff(0, vec![(1, VarWire::Dim(2))]),
        pin: None,
    };
    let role = |(b, x): (usize, &Slot<'_>)| BufferRoleWire {
        buffer: BufferIxWire(b as u64),
        role: format!("b{b}"),
        bytes: Some(
            x.len
                * width(x.format)
                * if x.how == Read::Weight {
                    1
                } else {
                    need.bucket.tokens
                },
        ),
        scratch: false,
        rank: Some(x.gpu),
        persistent: false,
    };
    let ptr = |b| ArgWire::Ptr {
        buffer: BufferIxWire(b),
        offset: aff(0, vec![]),
    };
    let launch = |gpu: u64| LaunchWire {
        kernel: 0,
        rank: gpu,
        device: need.ranks[gpu as usize],
        digest: vec![0x70; 32],
        grid: vec![],
        block: vec![],
        peer: None,
        args: (0..)
            .zip(&slots)
            .filter(|(_, x)| x.gpu == gpu)
            .map(|(b, _)| ptr(b))
            .collect(),
        comm: over_both.then_some(0),
    };
    let event = EventWire {
        launches: writers.iter().map(|gpu| launch(*gpu)).collect(),
        preds: vec![],
        reads: (0..n).map(|b| view(b, true)).collect(),
        writes: (n..slots.len()).map(|b| view(b, true)).collect(),
        int_pre: vec![],
        int_post: if made == "coral/i32" && !over_both {
            let spec = need
                .op_spec(last)
                .ok_or("an op is not in the plan's table")?;
            let experts = *spec.attributes.first().ok_or("a choice among none")?;
            one_of(n as u64, need.bucket.tokens * last.len, experts)
        } else {
            vec![]
        },
    };
    let port = |b| PortWire {
        view: view(b, false),
        members: aff(1, vec![]),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let source = if copy {
        OperandWire::Input(0)
    } else {
        OperandWire::Body(need.ops.len() as u64 - 1)
    };
    let output = |b| OutputWire {
        view: view(b, false),
        source: source.clone(),
        live: vec![],
        pin: None,
    };
    Ok(BuiltWire {
        origin: None,
        run_first: None,
        contract: ContractWire {
            events: vec![event],
            items: aff(0, vec![(1, VarWire::Param(rows))]),
            inputs: (0..n).map(port).collect(),
            body,
            outputs: (n..slots.len()).map(output).collect(),
        },
        binding: BindingWire {
            body_nodes: need
                .ops
                .iter()
                .filter(|_| !copy)
                .map(|o| own(&o.node))
                .collect(),
            item_group: aff(-2, vec![]),
            item_index: aff(0, vec![(1, VarWire::Dim(0))]),
            inputs: slots[..n].iter().map(|x| target(&x.node, x.how)).collect(),
            outputs: vec![target(&own(&last.node), Read::Row); writers.len()],
        },
        buffers: slots.iter().enumerate().map(role).collect(),
    })
}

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

/// The entry `id` over the operators `of`, each with any words, of `part`.
pub fn entry(
    id: &str,
    of: &[(&str, usize)],
    part: PartPatternWire,
    build: Build,
) -> KernelEntryWire {
    let pattern = |(op, words): &(&str, usize)| OpPatternWire {
        mode: OpModeWire::Compute,
        steps: StepsWire::All,
        op: (*op).into(),
        words: vec![WordRuleWire::Any; *words],
        len: WordRuleWire::Any,
    };
    let covers = CoversWire {
        target: TARGET.into(),
        ops: of.iter().map(pattern).collect(),
        buckets: CLASSES.to_vec(),
        items: vec![ItemFormWire::Row],
        parts: vec![part],
        followed_by: None,
    };
    KernelEntryWire {
        id: id.into(),
        covers,
        build: KernelBuild::Whole(build),
    }
}

/// [`build_over_both_gpus`], but its launch on GPU 1 also reads bytes that nobody wrote, as a
/// kernel does that runs on both GPUs and whose answer GPU 0 alone needs.
pub fn reads_unwritten(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = build_over_both_gpus(need)?;
    let buffer = BufferIxWire(b.buffers.len() as u64);
    let of = b
        .contract
        .inputs
        .iter()
        .position(|p| p.view.cells[0].offset.linear.terms.len() == 2)
        .ok_or("no row")?;
    b.buffers.push(BufferRoleWire {
        buffer,
        role: "unwritten".into(),
        scratch: true,
        rank: Some(1),
        ..b.buffers[of].clone()
    });
    let event = &mut b.contract.events[0];
    let mut view = event.reads[of].clone();
    view.cells.iter_mut().for_each(|c| c.buffer = buffer);
    event.reads.push(view);
    let offset = AffineWire {
        linear: LinearWire {
            constant: 0,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    };
    event.launches[1].args.push(ArgWire::Ptr { buffer, offset });
    Ok(b)
}

/// The kernel that brings GPU 0's choice of experts to both GPUs. The call sends GPU 1's list too,
/// which nobody wrote and nobody reads after it.
fn choice_to_both() -> KernelEntryWire {
    let mut e = entry(
        "t/choice-to-both",
        &[(EXPERT_CHOICE, 5)],
        PartPatternWire::Whole,
        reads_unwritten,
    );
    e.covers.ops[0].mode = OpModeWire::Gather;
    e
}

/// The kernels of two GPUs, all of them stand-ins, for the operators `of`, each with its number of
/// words; and `more`. For sizes and formats that the CPU's kernels have not.
pub fn fake_two_gpu_catalog(
    of: &[(String, usize)],
    more: Vec<KernelEntryWire>,
) -> KernelCatalogWire {
    let two = |axis| PartPatternWire::Split { axis, count: 2 };
    let parts = [
        PartPatternWire::Whole,
        PartPatternWire::Copy { count: 2 },
        two(AxisWire::Output),
        two(AxisWire::Reduction),
    ];
    let one = |(op, words): &(String, usize)| {
        let mut e = entry(
            &format!("t{op}/{words}"),
            &[(op.as_str(), *words)],
            PartPatternWire::Whole,
            build_over_both_gpus,
        );
        e.covers.parts = parts.to_vec();
        e
    };
    KernelCatalogWire {
        entries: of
            .iter()
            .map(one)
            .chain([choice_to_both()])
            .chain(more)
            .collect(),
        batch_buckets: vec![BatchBucketListWire {
            devices: 2,
            buckets: CLASSES.to_vec(),
        }],
        ..Default::default()
    }
}

/// The kernels of two GPUs: the CPU's of one operator each, for a copy, a half, or what GPU 0 alone
/// computes; the joins; and `more`.
pub fn kernels(more: Vec<KernelEntryWire>) -> KernelCatalogWire {
    let two = |axis| PartPatternWire::Split { axis, count: 2 };
    let each = [
        PartPatternWire::Copy { count: 2 },
        two(AxisWire::Output),
        two(AxisWire::Reduction),
    ];
    let mut all = catalog();
    all.entries.retain(|e| e.covers.ops.len() == 1);
    for e in &mut all.entries {
        let op = e.covers.ops[0].op.clone();
        let alone = [EXPERT_CHOICE, EXPERT_WEIGHTS, ops::SAMPLE].contains(&op.as_str());
        e.covers.parts = if alone {
            vec![PartPatternWire::Whole]
        } else {
            each.to_vec()
        };
        e.covers.buckets = CLASSES.to_vec();
        e.build = KernelBuild::Whole(on_rank);
    }
    // The router's product: GPU 0 alone computes it, whole.
    all.entries.push(entry(
        "t/router",
        &[(ops::MATMUL, 4)],
        PartPatternWire::Whole,
        on_rank,
    ));
    all.entries.push(entry(
        "t/side-by-side",
        &[(coral_planner_lm::plan::halves::CONCAT, 3)],
        PartPatternWire::Whole,
        build_over_both_gpus,
    ));
    all.entries.push(entry(
        "t/added",
        &[(ops::ADD, 3)],
        PartPatternWire::Whole,
        build_over_both_gpus,
    ));
    all.entries.push(choice_to_both());
    all.entries.extend(more);
    all.batch_buckets = vec![BatchBucketListWire {
        devices: 2,
        buckets: CLASSES.to_vec(),
    }];
    all
}
