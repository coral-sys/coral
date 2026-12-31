//! **The shared expert of a layer as one more pick of its routed experts**: a kernel that takes its
//! matrices from after the routed ones, in the same buffers. The plans of the tiny Qwen3.6 with a
//! stand-in for that kernel's contract ([`folded`]): where the builder puts the weights, that the
//! plan verifier accepts it, alone and beside classes that compute the shared expert by itself, and
//! that it refuses the weights at any other place.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_cpu_kernels::TARGET;
use coral_test_plans::libraries::LmLibrary;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_dataflow::values_src::CAUSE_NO_SOURCE;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::token_step::TokenModel;
use coral_test_plans::folded::{
    entry, AFTER_ROUTED, GATE_APART, ONE_EARLY, PICKS, SHARES, UP_APART, UP_FIRST,
};
use coral_test_plans::qwen36::{classes, kernels, model, plans_from, TinyPart};
use coral_test_plans::read::ReadPlans;
use std::sync::LazyLock;

/// The id of the stand-in's entry, and of a second one.
const FOLDED: &str = "coral.test/folded-experts";
const OTHER: &str = "coral.test/folded-otherwise";
/// Bytes of an f32.
const WIDTH: u64 = 4;

static MODEL: LazyLock<TokenModel> =
    LazyLock::new(|| model(TinyPart::WholeWithEqualExperts).expect("a model"));

fn class(rows: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests: rows,
        tokens: rows,
    }
}

/// The plans for 2, 4 and 8 rows, with the stand-in for the classes of `folded` rows alone.
fn plans(folded: &[u64]) -> ReadPlans {
    let mut c = kernels(&classes(8));
    c.entries.push(entry::<AFTER_ROUTED>(
        FOLDED,
        TARGET,
        &folded.iter().map(|n| class(*n)).collect::<Vec<_>>(),
    ));
    plans_from(&MODEL, &c).unwrap_or_else(|e| panic!("the builder: {e}"))
}

/// Why `verify_plan` refuses `d`: the rule and its cause.
fn refused(d: &DeploymentData) -> (Rule, &'static str) {
    match refusal(d) {
        Some(Refusal::Failed { rule, cause, .. }) => (rule, cause),
        other => panic!("{other:?}"),
    }
}

/// What a serving plan is refused by that has a weight elsewhere than the load plan leaves it.
const NOT_LEFT: (Rule, &str) = (
    Rule::ReachingDefs,
    "a plan writes into an allocation that keeps a value of an entry fact, and no exit fact of it states the value",
);

fn refusal(d: &DeploymentData) -> Option<Refusal> {
    verify_plan::<LmLibrary>(&model_of(MODEL.reference.data.clone()), d).err()
}

/// The experts' weights of layer `l`: the routed gates and ups, the shared gate and the shared up;
/// the routed downs and the shared down.
fn weights(l: usize) -> [NodeIx; 5] {
    let leaf = |name: &str| {
        let name = format!("model.language_model.layers.{l}.mlp.{name}");
        let row = MODEL
            .reference
            .data
            .weights
            .iter()
            .find(|r| r.tensors.len() == 1 && r.tensors[0].name == name);
        NodeIx(row.unwrap_or_else(|| panic!("no weight {name}")).node.0)
    };
    [
        leaf("experts.gate_up_proj"),
        leaf("shared_expert.gate_proj.weight"),
        leaf("shared_expert.up_proj.weight"),
        leaf("experts.down_proj"),
        leaf("shared_expert.down_proj.weight"),
    ]
}

/// The buffer and the first byte where `facts` have weight `n`.
fn place(facts: &[AssertData], n: NodeIx) -> (u64, i64) {
    let mut at = facts.iter().filter_map(|a| match a {
        AssertData::Stores { view, target } if target.node.base == n => {
            Some((view.cells[0].buffer.0, view.cells[0].offset.linear.constant))
        }
        _ => None,
    });
    let first = at.next().expect("a fact of the weight");
    assert!(at.next().is_none(), "two facts of {n:?}");
    first
}

/// The plans of the published run, whose shared expert is narrower than a routed one: it is no pick
/// of theirs, and the stand-in says so.
#[test]
fn a_narrower_shared_expert_is_no_pick() {
    let mut c = kernels(&classes(2));
    c.entries
        .push(entry::<AFTER_ROUTED>(FOLDED, TARGET, &classes(2)));
    let why = plans_from(&model(TinyPart::Whole).expect("a model"), &c)
        .err()
        .expect("another size");
    assert!(
        why.contains("NotBuilt(") && why.contains("another size than a routed one"),
        "{why}"
    );
}

/// The number of layers.
const LAYERS: usize = 4;

/// The load plan's place among the plans, after those of the classes.
fn load(p: &ReadPlans) -> usize {
    p.plans
        .iter()
        .position(|q| q.role == PlanRole::Load)
        .expect("a load plan")
}

/// The shared expert lies after the routed ones in every plan, and each class takes the kernel that
/// has it so.
#[test]
fn the_shared_expert_is_the_block_after_the_routed_ones() {
    let p = plans(&[2, 4, 8]);
    let len = |n: NodeIx| WIDTH * MODEL.graph.nodes[n.0 as usize].len;
    for l in 0..LAYERS {
        let [routed, gate, up, downs, down] = weights(l);
        for (q, plan) in p.deployment.plans.iter().enumerate().take(load(&p) + 1) {
            let at = |n| place(&plan.exit, n);
            let (inside, below) = (at(routed).0, at(downs).0);
            assert_ne!(inside, below);
            let after = [
                (inside, 0),
                (inside, len(routed)),
                (inside, len(routed) + len(gate)),
                (below, 0),
                (below, len(downs)),
            ];
            let found = [routed, gate, up, downs, down].map(at);
            assert_eq!(
                found,
                after.map(|(b, byte)| (b, byte as i64)),
                "layer {l}, plan {q}"
            );
        }
    }
    for q in &p.plans[..3] {
        assert_eq!(
            q.kernels.iter().filter(|k| *k == FOLDED).count(),
            LAYERS,
            "{:?}",
            q.role
        );
        assert!(
            !q.kernels
                .iter()
                .any(|k| k.contains("expert-product") || k.contains("expert-sum")),
            "{:?}",
            q.kernels
        );
    }
    assert_eq!(refusal(&p.deployment), None);
}

/// **A class without the folded kernel reads the shared expert's matrices where a class with it has
/// them**, whichever comes first in the list.
#[test]
fn a_class_with_the_fold_and_one_without_have_one_place_for_each_weight() {
    for folded in [&[2, 4][..], &[8], &[4]] {
        let p = plans(folded);
        for (q, rows) in p.plans.iter().zip([2, 4, 8]) {
            let n = if folded.contains(&rows) { LAYERS } else { 0 };
            assert_eq!(
                q.kernels.iter().filter(|k| *k == FOLDED).count(),
                n,
                "{rows} rows of {folded:?}"
            );
        }
        for n in (0..LAYERS).flat_map(weights) {
            let at: Vec<_> = p
                .deployment
                .plans
                .iter()
                .take(load(&p) + 1)
                .map(|q| place(&q.exit, n))
                .collect();
            assert!(at.iter().all(|x| *x == at[0]), "{folded:?}, {n:?}: {at:?}");
        }
        assert_eq!(refusal(&p.deployment), None, "{folded:?}");
    }
}

/// Moves weight `n` to byte `to` of its buffer in plan `q`: in the plan's facts and in the ports
/// that read it.
fn put(d: &mut DeploymentData, q: usize, n: NodeIx, to: i64) {
    let p = &mut d.plans[q];
    for a in p.entry.iter_mut().chain(&mut p.exit) {
        if let AssertData::Stores { view, target } = a {
            if target.node.base == n {
                view.cells[0].offset.linear.constant = to;
            }
        }
    }
    for u in &p.units {
        let c = &mut d.contracts[u.contract.0 as usize];
        for (i, _) in u
            .binding
            .inputs
            .iter()
            .enumerate()
            .filter(|(_, t)| t.node.base == n)
        {
            // Each of these contracts reads what its ports show, port by port.
            for v in [&mut c.inputs[i].view, &mut c.events[0].reads[i]] {
                v.cells[0].offset.linear.constant = to;
            }
        }
    }
}

/// Planted: the second class takes the shared gate from the first byte of the buffer, where expert
/// 0 lies, as if nobody had told it the place.
#[test]
fn a_class_that_reads_a_weight_from_the_buffers_first_byte_is_refused() {
    let mut p = plans(&[2, 4]);
    let gate = weights(1)[1];
    let right = place(&p.deployment.plans[2].entry, gate).1;
    put(&mut p.deployment, 2, gate, right);
    assert_eq!(
        refusal(&p.deployment),
        None,
        "the same place again changes nothing"
    );
    put(&mut p.deployment, 2, gate, 0);
    assert_eq!(refused(&p.deployment), NOT_LEFT);
}

/// Two kernels that have the shared gate and up in two orders cannot both be served: the builder
/// says so by the weight.
#[test]
fn two_classes_with_a_weight_at_two_places_are_refused_by_name() {
    for [first, second] in [[2, 4], [4, 2]] {
        let mut c = kernels(&classes(4));
        c.entries
            .push(entry::<AFTER_ROUTED>(FOLDED, TARGET, &[class(first)]));
        c.entries
            .push(entry::<UP_FIRST>(OTHER, TARGET, &[class(second)]));
        let why = plans_from(&MODEL, &c).err().expect("two places");
        assert!(why.starts_with("TwoPlaces {"), "{why}");
    }
}

/// **Planted: two weights at one place, each in another class.** One class has the shared gate
/// right after the routed experts and the up by itself, the other the up there and the gate by
/// itself. Each class alone is right, and the builder joins the two buffers, since each keeps its
/// distance from the routed ones. So the load plan writes the one over the other, which the plan
/// verifier refuses.
#[test]
fn two_weights_at_one_place_in_two_classes_are_refused_by_the_plan_verifier() {
    let two = [class(2), class(4)];
    let of = |first: &[BatchBucketWire], second: &[BatchBucketWire]| {
        let mut c = kernels(&two);
        c.entries.push(entry::<UP_APART>(FOLDED, TARGET, first));
        c.entries.push(entry::<GATE_APART>(OTHER, TARGET, second));
        plans_from(&MODEL, &c)
            .unwrap_or_else(|e| panic!("the builder: {e}"))
            .deployment
    };
    assert_eq!(
        [refusal(&of(&two, &[])), refusal(&of(&[], &two))],
        [None, None]
    );
    let d = of(&two[..1], &two[1..]);
    let [_, gate, up, ..] = weights(1);
    assert_eq!(place(&d.plans[2].exit, gate), place(&d.plans[2].exit, up));
    let written_over = "a unit between the source and the reader writes a buffer the read uses";
    assert_eq!(refused(&d), (Rule::ReachingDefs, written_over));
}

/// Above the rows that the folded kernel takes, a catalog without the kernels of the separate form
/// is refused by the operator and the rows.
#[test]
fn rows_above_the_fold_without_the_separate_form_are_refused_by_name() {
    let mut c = kernels(&classes(8));
    c.entries
        .retain(|e| !e.covers.ops.iter().any(|o| o.op == "coral/expert-sum"));
    c.entries
        .push(entry::<AFTER_ROUTED>(FOLDED, TARGET, &[class(2), class(4)]));
    let why = plans_from(&MODEL, &c)
        .err()
        .expect("nothing covers the sum");
    let named = [
        "Uncovered(",
        "op: \"coral/expert-sum\"",
        "BatchBucketWire { requests: 8, tokens: 8 }",
    ];
    assert!(named.iter().all(|n| why.contains(n)), "{why}");
}

/// Planted: a kernel that has the shared expert in the place of the last routed one. The builder
/// takes the contract's word and loads both there; the plan verifier refuses it, since the routed
/// weight is then no longer what the plans ask for.
#[test]
fn the_shared_expert_in_the_last_ones_place_is_refused_by_the_plan_verifier() {
    let mut c = kernels(&classes(2));
    c.entries
        .push(entry::<ONE_EARLY>(OTHER, TARGET, &classes(2)));
    let p = plans_from(&MODEL, &c).unwrap_or_else(|e| panic!("the builder: {e}"));
    let written_over = "a unit between the source and the reader writes a buffer the read uses";
    assert_eq!(refused(&p.deployment), (Rule::ReachingDefs, written_over));
}

/// Exchanges nodes `a` and `b` in every name of plan `q`.
fn exchange(d: &mut DeploymentData, q: usize, [a, b]: [NodeIx; 2]) {
    let p = &mut d.plans[q];
    let facts = p
        .entry
        .iter_mut()
        .chain(&mut p.exit)
        .filter_map(|f| match f {
            AssertData::Stores { target, .. } => Some(target),
            _ => None,
        });
    let bound = p
        .units
        .iter_mut()
        .flat_map(|u| u.binding.inputs.iter_mut().chain(&mut u.binding.outputs));
    for t in facts.chain(bound) {
        t.node.base = match t.node.base {
            n if n == a => b,
            n if n == b => a,
            n => n,
        };
    }
}

/// Planted: the shared up lies before the shared gate. Loaded so, no serving plan finds its gate.
/// With every plan's names exchanged as well, the kernel's gate port reads the up, which is not
/// what the model's graph says.
#[test]
fn the_shared_up_before_the_shared_gate_is_refused_by_the_plan_verifier() {
    let p = plans(&[2, 4, 8]);
    let [_, gate, up, ..] = weights(1);
    assert_eq!(refusal(&p.deployment), None);
    let mut loaded = p.deployment.clone();
    exchange(&mut loaded, load(&p), [gate, up]);
    let mut everywhere = p.deployment.clone();
    (0..p.deployment.plans.len()).for_each(|q| exchange(&mut everywhere, q, [gate, up]));
    let other_graph =
        "a body node is not a computed node of the derived graph with the contract's op and inputs";
    assert_eq!(
        [refused(&loaded), refused(&everywhere)],
        [NOT_LEFT, (Rule::Bindings, other_graph)]
    );
}

/// Takes the facts of weight `n` out of plan `q`, those that it starts with and those that it ends
/// with.
fn forget(d: &mut DeploymentData, q: usize, n: NodeIx) {
    let of =
        |a: &AssertData| matches!(a, AssertData::Stores { target, .. } if target.node.base == n);
    let p = &mut d.plans[q];
    let gone = p.exit.iter().position(of).expect("a fact at the end");
    p.exit.remove(gone);
    p.exit_srcs.remove(gone);
    // The hints of that fact go with it, and those of the later facts name them by their new
    // numbers.
    let below = |i: &mut u64, gone: u64| *i -= u64::from(*i > gone);
    p.hints
        .retain(|ProofHint::Pieces { unit, port, .. }| unit.is_some() || *port != gone as u64);
    for ProofHint::Pieces { unit, port, .. } in &mut p.hints {
        if unit.is_none() {
            below(port, gone as u64);
        }
    }
    let gone = p.entry.iter().position(of).expect("a fact at the start") as u64;
    p.entry.remove(gone as usize);
    let from_it = |x: &PieceData| matches!(x.src, ValSrcData::Entry(i) if i == gone);
    p.hints
        .retain(|ProofHint::Pieces { pieces, .. }| !pieces.iter().any(from_it));
    let mut carried = vec![];
    for x in p
        .hints
        .iter_mut()
        .flat_map(|ProofHint::Pieces { pieces, .. }| pieces)
    {
        if let ValSrcData::Entry(i) = &mut x.src {
            below(i, gone);
        }
        carried.extend(x.facts.iter_mut());
    }
    let sources = p
        .units
        .iter_mut()
        .flat_map(|u| &mut u.int_srcs)
        .flat_map(|e| &mut e.srcs);
    for s in sources.chain(&mut p.exit_srcs).chain(carried) {
        if let SrcData::Entry(i) = s {
            below(i, gone);
        }
    }
}

/// Planted: nobody says that the shared down is there. Left out of what the load plan leaves, a
/// serving plan asks in vain; left out everywhere, the kernel's port has no source.
#[test]
fn the_shared_down_missing_is_refused_by_the_plan_verifier() {
    let p = plans(&[2, 4, 8]);
    let down = weights(1)[4];
    assert_eq!(refusal(&p.deployment), None);
    let mut unloaded = p.deployment.clone();
    let of =
        |a: &AssertData| matches!(a, AssertData::Stores { target, .. } if target.node.base == down);
    let q = &mut unloaded.plans[load(&p)];
    let gone = q.exit.iter().position(of).expect("a fact at the end");
    q.exit.remove(gone);
    q.exit_srcs.remove(gone);
    let mut unsaid = p.deployment.clone();
    (0..load(&p)).for_each(|q| forget(&mut unsaid, q, down));
    assert_eq!(
        [refused(&unloaded), refused(&unsaid)],
        [NOT_LEFT, (Rule::ReachingDefs, CAUSE_NO_SOURCE)]
    );
}

/// Planted: the unit's list of weights lies over its list of picks, in the frame of the first plan.
/// Its kernels take the two as apart.
#[test]
fn the_units_two_lists_over_each_other_are_refused_by_the_plan_verifier() {
    let mut d = plans(&[2, 4, 8]).deployment;
    assert_eq!(refusal(&d), None);
    let launches = |u: &UnitData| &d.contracts[u.contract.0 as usize].events[0].launches;
    let folded = d.plans[0]
        .units
        .iter()
        .find(|u| launches(u).iter().any(|l| l.digest == [0xF0; 32]))
        .expect("the unit");
    let [picks, shares] =
        [PICKS, SHARES].map(|slot| match launches(folded)[0].args[slot as usize] {
            ArgData::Ptr { buffer, .. } => buffer.0 as usize,
            _ => panic!("a slot that is no pointer"),
        });
    let buffers = &mut d.plans[0].frame.buffers;
    assert_ne!(
        (buffers[picks].alloc, buffers[picks].first),
        (buffers[shares].alloc, buffers[shares].first)
    );
    buffers[shares] = buffers[picks].clone();
    let one_storage = "a buffer the unit writes shares storage with another buffer of the unit";
    assert_eq!(refused(&d), (Rule::Contract, one_storage));
}
