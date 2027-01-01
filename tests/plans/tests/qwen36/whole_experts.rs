//! **The tiny Qwen3.6 with its experts split into whole experts**: three of the five in one part
//! and two in the other, by the law of `coral-rewrite-experts`. Its plan answers with the published
//! tokens.
//!
//! Both parts and their sum are in a plan for one device, since the CPU backend is one device and
//! has no sum between GPUs. The certificate names parts and not GPUs, so the law, its check and
//! what the plan verifier takes from it are those of two GPUs. That two GPUs exchange anything is
//! not shown here.
//!
//! The plan is put together here, from what the plan builder and the law export, as a crate from
//! outside would: the library with one law more, the uses of the partition table, the rewrites and
//! the steps.
use crate::cpu_session::{with_session, Client, Live, REQUEST_SLOTS, Small, Store};
use crate::session::{cases, right, ROWS};
use coral_kernel_host::contract::HOST_SLICE_DIGEST;
use coral_rewrite_experts::law::PartitionExperts;
use coral_test_plans::libraries::{LmCodecs, LmHeld, LmKept, LmLaws, LmLibrary, LmOperators, LmRule};
use coral_test_plans::made_up::Kernels;
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::one_card::{target, StepsKept};
use coral_planner_lm::plan::{build, halves, PlanLayout, Src, WalkStep};
use coral_plan_ir::data::DeploymentData;
use coral_graph_ir::list;
use coral_graph_ir::plugin::specs::{LibraryRefusal, SpecKind};
use coral_plan_ir::plugin::Plugins;
use coral_plan_ir::refusal::Refusal;
use coral_plan_dataflow::served_library::ServedLibrary;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::data::{
    AxisWire, IntervalsWire, OpListWire, PartUseWire, PolicyWire, RewriteWire, RegisteredSpecWire,
};
use coral_plan_schema::experts::{EXPERT_PRODUCT, SLICE};
use coral_plan_schema::graph::{Kind, ModelGraph};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::kernel::{PartNeedWire, PartPatternWire};
use coral_plan_schema::token_step::{ops, TokenModel};
use coral_test_plans::qwen36::{
    classes, kernels, model, placement, weights, TinyPart, PAGES, PAGE_ROWS, TABLE,
};
use coral_test_plans::read::ReadPlans;
use coral_test_plans::tiny::paged::state_ranges;
use std::collections::BTreeMap;

/// The served library and one law more.
type Lib = Plugins<
    LmOperators,
    list![PartitionExperts<LmHeld>, ..LmLaws<LmHeld>],
    LmCodecs,
    list![LmRule],
    LmKept,
    Kernels,
>;

const LAW: &str = "coral/partition-experts";
/// The experts of the two parts.
const RUNS: [(u64, u64); 2] = [(0, 3), (3, 5)];
const EXPERTS: u64 = 5;

/// The split of a graph: its partition uses with the law of each, and which use splits a node.
struct Split {
    rows: Vec<PartUseWire>,
    laws: Vec<RegisteredSpecWire>,
    of: BTreeMap<NodeIxWire, usize>,
}

impl Split {
    fn row(&self, n: NodeIxWire) -> Option<&PartUseWire> {
        self.of.get(&n).map(|at| &self.rows[*at])
    }
}

fn op(g: &mut ModelGraph, id: &str, words: &[u64]) -> u64 {
    g.op_index(id, words, Kind::Continuous).expect("a row") as u64
}

/// The two parts' own runs of a weight that has `one` numbers an expert.
fn slices(g: &mut ModelGraph, one: u64) -> OpListWire {
    let words = |(lo, hi): (u64, u64)| [1, EXPERTS * one, lo * one, (hi - lo) * one];
    OpListWire {
        ops: RUNS.map(|r| op(g, SLICE, &words(r))).to_vec(),
    }
}

fn row(
    axis: AxisWire,
    of: u64,
    ops: Vec<u64>,
    combine: u64,
    ins: Vec<Option<OpListWire>>,
) -> PartUseWire {
    PartUseWire {
        op: of,
        axis,
        extent: EXPERTS,
        parts: RUNS.map(|r| IntervalsWire { ranges: vec![r] }).to_vec(),
        ops,
        combine,
        in_axes: ins
            .iter()
            .map(|s| s.as_ref().map(|_| AxisWire::Output))
            .collect(),
        in_slices: ins,
        out_slices: None,
    }
}

/// Splits every product with experts, and every cut of a weight that such a product reads. `g`
/// gains the rows of the parts, the slices and the sums.
fn split(g: &mut ModelGraph) -> Split {
    let mut s = Split {
        rows: vec![],
        laws: vec![],
        of: BTreeMap::new(),
    };
    for n in (0..g.nodes.len() as u64).map(NodeIxWire) {
        let node = g.nodes[n.0 as usize].clone();
        if g.ops[node.op].id != EXPERT_PRODUCT {
            continue;
        }
        let words = g.ops[node.op].attributes.clone();
        let [experts, chosen, inner, out, own, 0, EXPERTS, 1, format] = words[..] else {
            panic!("{words:?}")
        };
        let weight = node.inputs[2].0;
        if g.kind(weight) != Kind::Weight {
            // The gates or the ups, cut out of the weight that has both of every expert: each part
            // cuts its own experts' out of its own run.
            let cut = g.nodes[weight.0 as usize].op;
            let [EXPERTS, both, first, one] = g.ops[cut].attributes[..] else {
                panic!("{:?}", g.ops[cut])
            };
            let parts = RUNS
                .map(|(lo, hi)| op(g, SLICE, &[hi - lo, both, first, one]))
                .to_vec();
            let join = op(
                g,
                "coral/concat",
                &[1, RUNS[0].1 * one, (EXPERTS - RUNS[1].0) * one],
            );
            let ins = vec![Some(slices(g, both))];
            let cuts = PartUseWire {
                out_slices: Some(slices(g, one)),
                ..row(AxisWire::Output, cut as u64, parts, join, ins)
            };
            push(&mut s, weight, "coral/partition", cuts);
        }
        let of = |(lo, hi): (u64, u64)| [experts, chosen, inner, out, own, lo, hi - lo, 1, format];
        let parts = RUNS.map(|r| op(g, EXPERT_PRODUCT, &of(r))).to_vec();
        let sum = op(g, ops::ADD, &[chosen * out, 2, format]);
        let ins = vec![None, None, Some(slices(g, out * inner))];
        push(
            &mut s,
            n,
            LAW,
            row(AxisWire::Expert, node.op as u64, parts, sum, ins),
        );
    }
    s
}

/// `n` is split by `row`. Two nodes of one operator have one row.
fn push(s: &mut Split, n: NodeIxWire, law: &str, row: PartUseWire) {
    let at = s
        .rows
        .iter()
        .position(|r| r.op == row.op)
        .unwrap_or_else(|| {
            s.rows.push(row);
            s.laws.push(RegisteredSpecWire {
                id: law.into(),
                attributes: vec![],
            });
            s.rows.len() - 1
        });
    s.of.insert(n, at);
}

/// The steps on the one device: between two values that are whole, the first part's products, the
/// second's, then their sums.
fn steps(g: &ModelGraph, s: &Split) -> Vec<WalkStep> {
    let (mut out, mut parts, mut sums) = (vec![], [vec![], vec![]], vec![]);
    let whole = |n: NodeIxWire| {
        if s.of.contains_key(&n) {
            Src::Node(n, 0)
        } else {
            Src::Copy(n, 0)
        }
    };
    for step in halves::Split::none().steps(g).expect("the steps") {
        let n = step.item.node();
        let inputs: Vec<NodeIxWire> = g.nodes[n.0 as usize]
            .inputs
            .iter()
            .map(|(s, _)| *s)
            .collect();
        let Some(p) = s.row(n) else {
            for list in parts.iter_mut().chain([&mut sums]) {
                out.append(list);
            }
            out.push(WalkStep {
                inputs: inputs.into_iter().map(whole).collect(),
                ..step
            });
            continue;
        };
        for (k, part) in parts.iter_mut().enumerate() {
            let read = |(i, n): (usize, &NodeIxWire)| match &p.in_slices[i] {
                // A part of a cut that is split alike, or this part's run of a weight.
                Some(_) if s.of.contains_key(n) => Src::Node(*n, k as u64 + 1),
                Some(l) => Src::Node(*n, 1 + l.ops[k]),
                None => whole(*n),
            };
            let words = &g.ops[p.ops[k] as usize].attributes;
            part.push(WalkStep {
                // The cut of its weight and the products by it are one kernel, so both are asked
                // for as a part by experts.
                part: PartNeedWire::Split {
                    axis: AxisWire::Expert,
                    index: k as u64,
                    count: 2,
                },
                op: p.ops[k],
                node: Src::Node(n, k as u64 + 1),
                len: if p.axis == AxisWire::Output {
                    words[0] * words[3]
                } else {
                    step.len
                },
                inputs: inputs.iter().enumerate().map(read).collect(),
                ..step.clone()
            });
        }
        if p.axis == AxisWire::Expert {
            sums.push(WalkStep {
                op: p.combine,
                inputs: vec![Src::Node(n, 1), Src::Node(n, 2)],
                ..step
            });
        }
    }
    out
}

/// The plans of the tiny model with its experts split, and how many products are.
fn plans(m: &TokenModel) -> (ReadPlans, usize) {
    let at = Placement {
        host_slice_digest: HOST_SLICE_DIGEST.to_vec(),
        ..placement()
    };
    let mut graph = m.graph.clone();
    let split = split(&mut graph);
    let of = &split.of;
    let cert = (0..graph.nodes.len() as u64).map(|n| match split.row(NodeIxWire(n)) {
        Some(p) => RewriteWire::Partition {
            axis: p.axis,
            extent: p.extent,
            parts: p.parts.clone(),
        },
        None => RewriteWire::Identity,
    });
    let cert = cert.collect();
    let products = of
        .keys()
        .filter(|n| graph.ops[graph.nodes[n.0 as usize].op].id == EXPERT_PRODUCT)
        .count();
    let mg = m.reference.clone();
    let mut g1 = mg.data.graph;
    g1.kinds = graph.kinds();
    g1.parts = split.rows.clone();
    let policy = PolicyWire {
        ops: graph.registered_specs(),
        codecs: mg.codecs,
        decode: mg.data.decode,
        laws: vec![],
        parts: split.laws.clone(),
    };
    let layer_of = |n: NodeIxWire| m.region_of.get(n.0 as usize).copied().flatten();
    let steps = steps(&graph, &split);
    let layout = PlanLayout {
        own_rows: coral_planner_lm::plan::OwnRows::default(),
        whole_arrays: false,
        order: vec![],
        graph: &graph,
        reference_graph: g1,
        policy,
        leaves: mg.data.leaves,
        steps,
        cert,
        layer_of: &layer_of,
        weight_file_formats: std::collections::BTreeMap::new(),
        laid: vec![],
    };
    // The CPU's kernels take any words, so those of a part too; the catalog says so for whole
    // operators alone.
    let mut kernels = kernels(&classes(ROWS));
    for e in &mut kernels.entries {
        e.covers.parts.push(PartPatternWire::Split {
            axis: AxisWire::Expert,
            count: 2,
        });
    }
    let target = target(m, &kernels, &at, StepsKept::ONE_STEP, None, &[])
        .unwrap_or_else(|e| panic!("no target: {e:?}"));
    let mut plans: ReadPlans = build(layout, &kernels, &target)
        .unwrap_or_else(|e| panic!("the builder: {e:?}"))
        .into();
    state_ranges(&mut plans.deployment);
    (plans, products)
}

type Session<'a> = Live<'a, Lib, LmRule>;

fn tiny(run: impl FnOnce(Session<'_>)) {
    let stored = weights(TinyPart::Whole).expect("weights");
    let numbers = |name: &str| {
        stored
            .iter()
            .find(|w| w.name == name)
            .expect("a weight")
            .values
            .clone()
    };
    let m = model(TinyPart::Whole).expect("a model");
    let small = Small {
        plans: plans(&m).0,
        model: model_of(m.reference.data),
        weights: &numbers,
        apart: &[],
        page_rows: PAGE_ROWS,
        stores: Store::one(PAGES, TABLE),
        request_slots: REQUEST_SLOTS,
    };
    with_session::<Lib, LmRule, _, _>(small, run);
}

fn verdict<L: ServedLibrary>(m: &TokenModel, d: &DeploymentData) -> Option<Refusal> {
    verify_plan::<L>(&model_of(m.reference.data.clone()), d).err()
}

/// **The plan verifier takes the plan.** Every product with experts is split, three a layer, and
/// each part names its own experts. Without the law the library refuses it by the law's name.
#[test]
fn the_plan_verifier_takes_whole_experts() {
    let m = model(TinyPart::Whole).expect("a model");
    let (p, products) = plans(&m);
    assert_eq!(products, 3 * 4);
    assert_eq!(verdict::<Lib>(&m, &p.deployment), None);
    let d = &p.deployment;
    let runs: Vec<_> = d
        .policy
        .ops
        .iter()
        .filter(|r| r.id == EXPERT_PRODUCT)
        .map(|r| (r.attributes[5], r.attributes[6]))
        .collect();
    // The two operators of the graph, one for the gates and the ups and one for the downs; then the
    // parts of each.
    assert_eq!(runs, [(0, 5), (0, 5), (0, 3), (3, 2), (0, 3), (3, 2)]);
    // No unit of a serving plan computes a product with all five.
    let whole = |c: &coral_plan_ir::data::ContractData| {
        c.body.iter().any(|b| {
            let spec = &d.policy.ops[b.op as usize];
            spec.id == EXPERT_PRODUCT && spec.attributes[6] == EXPERTS
        })
    };
    assert!(!d.contracts.iter().any(whole));
    let refused = verdict::<LmLibrary>(&m, d);
    assert!(format!("{refused:?}").contains(LAW), "{refused:?}");
}

/// Planted in the plan's own table: the second part's experts begin one late; both parts have the
/// same experts; the results joined in place of added.
#[test]
fn a_wrong_split_is_refused_for_its_own_reason() {
    let m = model(TinyPart::Whole).expect("a model");
    let (p, _) = plans(&m);
    let right = p.deployment;
    let at = right
        .policy
        .parts
        .iter()
        .position(|r| r.id == LAW)
        .expect("a row of the law");
    let refusal = |plant: &dyn Fn(&mut DeploymentData), want: &str| {
        let mut d = right.clone();
        plant(&mut d);
        match verdict::<Lib>(&m, &d) {
            Some(Refusal::Library(LibraryRefusal::LawRefused(
                SpecKind::Partition,
                row,
                _,
                cause,
            ))) => {
                assert_eq!((row, cause), (at, want));
            }
            other => panic!("{want}: {other:?}"),
        }
    };
    let second = right.reference_graph.parts[at].ops[1] as usize;
    let part = "partition: a part's op is not the split op at the part's size";
    refusal(
        &|d| d.policy.ops[second].attributes[5..7].copy_from_slice(&[4, 1]),
        part,
    );
    refusal(
        &|d| d.policy.ops[second].attributes[5..7].copy_from_slice(&[0, 3]),
        part,
    );
    refusal(
        &|d| d.reference_graph.parts[at].ops[1] = d.reference_graph.parts[at].ops[0],
        part,
    );
    let join = right
        .policy
        .ops
        .iter()
        .position(|r| r.id == "coral/concat")
        .expect("a join") as u64;
    refusal(
        &|d| d.reference_graph.parts[at].combine = join,
        "partition-experts: the parts are not added up",
    );
}

/// **Every prompt alone hears the published tokens**, as it does from the plan that does not split.
#[test]
fn a_prompt_alone_hears_the_published_tokens() {
    tiny(|mut live| {
        for case in cases() {
            let mut alone = [admit(&mut live, &case)];
            run_to_end(&mut live, &mut alone);
            assert_eq!(alone[0].heard(), right(&case), "{:?}", case.0);
        }
        live.close();
    });
}

/// Three side by side hear their own tokens.
#[test]
fn three_side_by_side_hear_their_own_tokens() {
    let of = [0, 2, 3].map(|c| cases().remove(c));
    tiny(|mut live| {
        let mut cs = of.each_ref().map(|case| admit(&mut live, case));
        run_to_end(&mut live, &mut cs);
        assert_eq!(cs.each_mut().map(Client::heard), of.each_ref().map(right));
        live.close();
    });
}

fn admit(live: &mut Session<'_>, (prompt, want): &(Vec<u32>, Vec<u32>)) -> Client {
    live.admit(prompt, want.len() as u32)
}

/// Runs `cs` to their ends, one prompt token a record.
fn run_to_end(live: &mut Session<'_>, cs: &mut [Client]) {
    live.whole(cs, 1).unwrap_or_else(|e| panic!("{e}"));
}
