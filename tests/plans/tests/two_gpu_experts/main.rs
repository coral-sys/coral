//! **A kernel over both GPUs computes a stretch of the graph as one unit**: Qwen3.6's experts,
//! whose contract has parts of both GPUs, their joins, and what is made once. The plan builder
//! offers the stretch in one need, in one order. The graph is Qwen3.6's own without its attention
//! and recurrent halves.
//!
//! The contract over both GPUs is a stand-in ([`stand_in`]). At the published sizes the plan
//! verifier takes the plan in bf16, with half of every expert on each GPU; the FP8 checkpoint's
//! experts are refused, since the builder has no halves of their weights. At tiny sizes with the
//! routed experts whole it takes the plan, and refuses each planted fault. Nothing here runs a
//! plan.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
mod stand_in;

use coral_cpu_kernels::TARGET;
use coral_test_plans::libraries::LmLibrary;
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::{BuildError, Plans};
use coral_model_qwen36::graph::own_ops as own;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_units::unit::HIDDEN_CHOICE;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::data::*;
use coral_plan_schema::experts::*;
use coral_plan_schema::halves::DeviceOpSplit;
use coral_plan_schema::kernel::*;
use coral_plan_schema::token_step::{ops, TokenModel};
use coral_test_plans::qwen36::{experts_alone, PUBLISHED};
use coral_test_plans::read::checked;
use stand_in::{
    build_over_both_gpus, choice_hidden, entry, kernels, reads_unwritten, fake_two_gpu_catalog,
    Build,
};
use std::collections::BTreeSet;

const BF16: &str = include_str!("../../../../std/models/configs/qwen36_35b_a3b.config.json");
const FP8: &str = include_str!("../../../../std/models/configs/qwen36_35b_a3b_fp8.config.json");

/// How two GPUs compute the operators of the graph: half of every expert on each.
const HALVES: [DeviceOpSplit; 8] = [
    DeviceOpSplit::unsplit(ops::LOOKUP),
    DeviceOpSplit::unsplit(own::RMS_NORM_PLUS_ONE),
    DeviceOpSplit::unsplit(ops::ADD),
    DeviceOpSplit::unsplit(EXPERT_SUM),
    DeviceOpSplit::unsplit(own::GATED_SIGMOID),
    DeviceOpSplit::first(EXPERT_WEIGHTS),
    DeviceOpSplit::dense(GATED_SILU, &[0, 1], &[0]),
    DeviceOpSplit {
        law: "t/quantized",
        ..DeviceOpSplit::dense(own::QUANT_FP8, &[0], &[1])
    },
];

/// The same with the routed experts whole, as GPU 0 alone then computes them.
fn routed_whole() -> Vec<DeviceOpSplit> {
    [
        &HALVES[..],
        &[
            DeviceOpSplit::unsplit(EXPERT_PRODUCT),
            DeviceOpSplit::unsplit(SLICE),
        ],
    ]
    .concat()
}

const ALL: PartPatternWire = PartPatternWire::AllRanks { count: 2 };

/// The tiny Qwen3.6, with one more number inside the shared expert, so that it has two halves:
/// `layers` layers of experts.
fn tiny(layers: usize) -> TokenModel {
    let all: serde_json::Value = serde_json::from_str(PUBLISHED).expect("json");
    let mut config = all["config"].clone();
    config["text_config"]["shared_expert_intermediate_size"] = 8.into();
    experts_alone(&config.to_string(), layers).expect("a model")
}

fn build(
    m: &TokenModel,
    how: &[DeviceOpSplit],
    catalog: &KernelCatalogWire,
) -> Result<Plans, BuildError> {
    let digest = |b: u8| vec![b; 32];
    let at = Placement {
        device_kind: TARGET.into(),
        backend: TARGET.into(),
        devices: vec![1, 2],
        rows_per_page: 1,
        pages: vec![],
        slots: 4,
        recurrent_states: None,
        copy_digest: digest(0xc0),
        host_copy_digest: digest(0xc1),
        host_read_digest: digest(0xc2),
        host_slice_digest: digest(0xc3),
    };
    plans_on_gpus(m, &Parallelism::of(&[2], how), catalog, &at)
}

fn plans(m: &TokenModel, how: &[DeviceOpSplit], more: Vec<KernelEntryWire>) -> Plans {
    build(m, how, &kernels(more)).unwrap_or_else(|e| panic!("no plans: {e:?}"))
}

fn refusal(m: &TokenModel, p: &Plans) -> Option<Refusal> {
    verify_plan::<LmLibrary>(&model_of(m.reference.data.clone()), &checked(&p.deployment)).err()
}

/// The units of plan 0 that entry `t/unit` built.
fn units(p: &Plans) -> Vec<&UnitWire> {
    // A unit over both GPUs has more than one node and launches on both.
    let d = &p.deployment;
    let over_both = |u: &&UnitWire| {
        let c = &d.contracts[u.contract.0 as usize];
        c.body.len() > 1 && c.events[0].launches.iter().map(|l| l.rank).eq([0, 1])
    };
    let all: Vec<_> = d.plans[0].units.iter().filter(over_both).collect();
    assert_eq!(
        all.len(),
        p.plans[0].kernels.iter().filter(|k| *k == "t/unit").count()
    );
    all
}

/// One operation of a unit: its operator without `coral/`, its words, and which part or copy of its
/// node it is.
type Made = (String, Vec<u64>, u64);

/// What the unit `u` of `p` computes, in its order.
fn made(p: &Plans, u: &UnitWire) -> Vec<Made> {
    let d = &p.deployment;
    let body = &d.contracts[u.contract.0 as usize].body;
    let one = |(b, n): (&BodyNodeWire, &NodeIdWire)| {
        let spec = &d.policy.ops[b.op as usize];
        (
            spec.id.trim_start_matches("coral/").to_string(),
            spec.attributes.clone(),
            n.sub,
        )
    };
    body.iter().zip(&u.binding.body_nodes).map(one).collect()
}

/// The operations of a layer's experts at the published sizes over two GPUs, written here by hand,
/// as the contract of the kernel over both lists them: between two joins GPU 0's, then GPU 1's.
fn published() -> Vec<Made> {
    let (n, k, h, half) = (256, 8, 2048, 256);
    let one = half * h;
    let op = |id: &str, words: &[u64], sub: u64| (id.to_string(), words.to_vec(), sub);
    let mut all = vec![];
    for q in [1, 2] {
        all.extend([0, one].map(|first| op("slice", &[n, 2 * one, first, one], q)));
        all.extend([(); 2].map(|()| op("expert-product", &[n, k, h, half, 0, 0, n, 1, 0], q)));
        all.push(op("gated-silu", &[k * half, 0], q));
        all.push(op("expert-product", &[n, k, half, h, 1, 0, n, 1, 0], q));
    }
    all.push(op("add", &[k * h, 2, 0], 0));
    all.push(op("expert-sum", &[k, h, 0], 0));
    for q in [1, 2] {
        all.extend([(); 2].map(|()| op("matmul", &[1, half, h, 0], q)));
        all.push(op("gated-silu", &[half, 0], q));
        all.push(op("matmul", &[1, h, half, 0], q));
    }
    all.push(op("add", &[h, 2, 0], 0));
    all.push(op("matmul", &[1, 1, h, 1], 0));
    all.push(op("gated-sigmoid", &[1, h, 0], 0));
    all.push(op("add", &[h, 2, 0], 0));
    all
}

/// The entry `t/unit` over what `list` names.
fn unit(list: &[Made], build: Build) -> KernelEntryWire {
    let named: Vec<(String, usize)> = list
        .iter()
        .map(|(id, words, _)| (format!("coral/{id}"), words.len()))
        .collect();
    let named: Vec<(&str, usize)> = named.iter().map(|(id, n)| (id.as_str(), *n)).collect();
    entry("t/unit", &named, ALL, build)
}

/// The kernels that the experts of `m` need over two GPUs, a stand-in each, and `more`.
fn stand_ins_of(m: &TokenModel, more: Vec<KernelEntryWire>) -> KernelCatalogWire {
    let mut of: BTreeSet<(String, usize)> = m
        .graph
        .ops
        .iter()
        .map(|r| (r.id.clone(), r.attributes.len()))
        .collect();
    of.insert(("coral/concat".into(), 3));
    fake_two_gpu_catalog(&of.into_iter().collect::<Vec<_>>(), more)
}

/// **The published sizes in BF16**: the builder offers the experts of a layer in the contract's
/// order, 26 operations, and a unit computes them in each layer. The plan verifier takes the plan:
/// the library's laws judge each split of the experts. What is made once is so in the certificate;
/// each GPU's products read their own.
#[test]
fn the_experts_of_a_layer_are_one_unit_at_the_published_sizes() {
    let m = experts_alone(BF16, 2).expect("a model");
    let want = published();
    assert_eq!(want.len(), 26);
    let p = build(
        &m,
        &HALVES,
        &stand_ins_of(&m, vec![unit(&want, build_over_both_gpus)]),
    )
    .unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(refusal(&m, &p), None);
    let found = units(&p);
    assert_eq!(found.len(), 2, "one a layer");
    for u in found {
        assert_eq!(made(&p, u), want);
        let d = &p.deployment;
        let c = &d.contracts[u.contract.0 as usize];
        for (b, n) in c.body.iter().zip(&u.binding.body_nodes) {
            let id = d.policy.ops[b.op as usize].id.as_str();
            let cert = &d.cert[n.base.0 as usize];
            match n.sub {
                0 if [EXPERT_SUM, own::GATED_SIGMOID].contains(&id) => {
                    assert_eq!(*cert, RewriteWire::Identity)
                }
                1.. => assert!(
                    matches!(cert, RewriteWire::Partition { .. }),
                    "{id}: {cert:?}"
                ),
                _ => {}
            }
        }
        // Each GPU reads the numbers of the experts from a list of its own, both under the name of
        // the one choice; and the result is written on both under one name.
        let chosen = |t: &&TargetWire| {
            m.graph.ops[m.graph.nodes[t.node.base.0 as usize].op].id == EXPERT_CHOICE
        };
        let lists: Vec<_> = u
            .binding
            .inputs
            .iter()
            .filter(chosen)
            .map(|t| &t.node)
            .collect();
        assert!(lists.len() == 2 && lists[0] == lists[1], "{lists:?}");
        assert_eq!(u.binding.outputs[0].node, u.binding.outputs[1].node);
        assert_eq!(u.binding.outputs[0].node.sub, 0);
    }
}

/// **The FP8 checkpoint's experts have no plan over two GPUs.** Their weight is 257 experts, the
/// shared one after the 256 routed, and it is cut in those two before it is cut in matrices. The
/// builder halves a weight only where every cut is one of equal pieces of it, so it refuses the
/// first cut by name.
#[test]
fn the_fp8_experts_are_refused_for_want_of_halves() {
    let m = experts_alone(FP8, 1).expect("a model");
    let why = build(&m, &HALVES, &stand_ins_of(&m, vec![])).err();
    let one = 2 * 512 * 2048;
    let says = format!(
        "{} numbers from 0 on are not one of equal pieces of {}",
        256 * one,
        257 * one
    );
    assert!(
        matches!(&why, Some(BuildError::NoSplit(w)) if w.contains("coral/slice") && w.contains(&says)),
        "{why:?}"
    );
}

/// The operations of the tiny model's experts, from the cuts of the weights to the last sum, with
/// the routed experts whole: GPU 0 alone computes those, since one node reads their result, and it
/// is made once.
fn from_the_cuts() -> Vec<Made> {
    let routed = [
        "slice/4",
        "slice/4",
        "expert-product/9",
        "expert-product/9",
        "gated-silu/2",
        "expert-product/9",
    ];
    let shared = ["matmul/4", "matmul/4", "gated-silu/2", "matmul/4"];
    let last = ["add/3", "matmul/4", "gated-sigmoid/3", "add/3"];
    named(&[&routed, &["expert-sum/3"], &shared, &shared, &last])
}

/// The same from the row's norm on, which each GPU computes for itself, with the router and the
/// choice, but without the copy of the choice to both GPUs, which both read. No unit can be built
/// that way: the copy is a step of the plan.
fn from_the_norm() -> Vec<Made> {
    let mut all = named(&[&[
        "rms-norm-plus-one/5",
        "matmul/4",
        "expert-choice/5",
        "expert-weights/7",
    ]]);
    all.extend(from_the_cuts());
    let second = all
        .iter()
        .position(|(id, _, _)| id == "expert-sum")
        .expect("the sum")
        + 5;
    all.splice(second..second, named(&[&["rms-norm-plus-one/5"]]));
    all
}

fn named(lists: &[&[&str]]) -> Vec<Made> {
    let one = |s: &&str| {
        let (id, n) = s.split_once('/').expect("a number of words");
        (id.to_string(), vec![0; n.parse().expect("a number")], 0)
    };
    lists.iter().flat_map(|l| l.iter()).map(one).collect()
}

/// **The plan verifier takes a plan whose experts are one unit over both GPUs.**
#[test]
fn a_plan_with_a_unit_over_both_gpus_is_accepted() {
    let (m, list) = (tiny(2), from_the_cuts());
    let p = plans(&m, &routed_whole(), vec![unit(&list, build_over_both_gpus)]);
    let ids = |all: &[Made]| all.iter().map(|(id, _, _)| id.clone()).collect::<Vec<_>>();
    let found = units(&p);
    assert_eq!(found.len(), 2);
    for u in found {
        assert_eq!(ids(&made(&p, u)), ids(&list));
    }
    assert_eq!(refusal(&m, &p), None);
}

/// The plans that there are without such an entry stay as they are beside one that covers no
/// stretch whole: one GPU's half alone, a join left out of the list, or a choice of experts inside
/// it without its copy for both GPUs.
#[test]
fn an_entry_that_covers_no_whole_stretch_changes_nothing() {
    let m = tiny(1);
    let today = plans(&m, &routed_whole(), vec![]).deployment;
    let whole = from_the_cuts();
    // The shared expert's halves are joined before the last three.
    let join = whole.len() - 4;
    assert_eq!(whole[join].0, "add");
    let without = [&whole[..join], &whole[join + 1..]].concat();
    // From the shared gate on: GPU 0's half, which no list has without GPU 1's.
    let half = whole[7..11].to_vec();
    for list in [without, half, from_the_norm()] {
        let p = plans(&m, &routed_whole(), vec![unit(&list, build_over_both_gpus)]);
        assert_eq!(units(&p).len(), 0);
        assert_eq!(p.deployment, today);
    }
}

/// [`build_over_both_gpus`], but the names of the two GPUs' parts are exchanged: GPU 1's part
/// stands in GPU 0's place.
fn exchanged(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = build_over_both_gpus(need)?;
    let nodes = &mut b.binding.body_nodes;
    let halved: Vec<_> = nodes
        .iter()
        .filter(|n| n.sub == 2)
        .map(|n| n.base)
        .collect();
    for n in nodes.iter_mut().filter(|n| halved.contains(&n.base)) {
        n.sub = 3 - n.sub;
    }
    Ok(b)
}

/// [`build_over_both_gpus`], but the contract's body has no join of the shared expert's halves: the
/// sigmoid takes GPU 0's part for the whole.
fn unjoined(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = build_over_both_gpus(need)?;
    let is_join = |n: &BodyNodeWire| matches!(n.args[..], [OperandWire::Body(a), OperandWire::Body(b)] if b == a + 4);
    let join = b.contract.body.iter().position(is_join).ok_or("no join")?;
    let OperandWire::Body(part) = b.contract.body[join].args[0] else {
        return Err("no part");
    };
    b.contract.body.remove(join);
    b.binding.body_nodes.remove(join);
    let join = join as u64;
    let after = |a: &mut OperandWire| {
        if let OperandWire::Body(at) = a {
            *at = if *at == join {
                part
            } else {
                *at - u64::from(*at > join)
            };
        }
    };
    b.contract
        .body
        .iter_mut()
        .flat_map(|n| &mut n.args)
        .for_each(after);
    b.contract
        .outputs
        .iter_mut()
        .for_each(|o| after(&mut o.source));
    Ok(b)
}

/// [`build_over_both_gpus`], but it reads the weights of the experts on GPU 1, where nobody wrote
/// them.
fn unwritten_weights(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = build_over_both_gpus(need)?;
    let weights = &need
        .ops
        .iter()
        .find(|o| need.op_spec(o).is_some_and(|r| r.id == EXPERT_SUM))
        .ok_or("none")?
        .inputs[0];
    let port = b
        .binding
        .inputs
        .iter()
        .position(|t| t.node == *weights)
        .ok_or("no port")?;
    // A port's buffer has the port's number.
    b.buffers[port].rank = Some(1);
    let ptr = |a: &ArgWire| matches!(a, ArgWire::Ptr { buffer, .. } if buffer.0 == port as u64);
    let launches = &mut b.contract.events[0].launches;
    let at = launches[0].args.iter().position(ptr).ok_or("no pointer")?;
    let arg = launches[0].args.remove(at);
    launches[1].args.push(arg);
    Ok(b)
}

/// **A unit that chooses the experts and stores their weights alone is refused by name**: a wrong
/// choice would hide in them, since nothing that the unit gives shows it.
#[test]
fn a_unit_that_hides_its_choice_of_experts_is_refused() {
    let m = tiny(1);
    let (id, of) = (
        "t/choice-and-weights",
        [(EXPERT_CHOICE, 5), (EXPERT_WEIGHTS, 7)],
    );
    let p = plans(
        &m,
        &routed_whole(),
        vec![entry(id, &of, PartPatternWire::Whole, choice_hidden)],
    );
    assert_eq!(p.plans[0].kernels.iter().filter(|k| *k == id).count(), 1);
    let why = refusal(&m, &p).expect("refused");
    assert!(
        matches!(
            why,
            Refusal::Failed {
                rule: Rule::Bindings,
                cause: HIDDEN_CHOICE,
                ..
            }
        ),
        "{why:?}"
    );
}

/// The plan verifier takes a unit that reads bytes that nobody wrote where no value rests on them:
/// it asks that what a value rests on was written, and no port names these.
#[test]
fn a_read_of_unwritten_bytes_that_no_value_rests_on_is_accepted() {
    let m = tiny(1);
    let p = plans(
        &m,
        &routed_whole(),
        vec![unit(&from_the_cuts(), reads_unwritten)],
    );
    assert_eq!(units(&p).len(), 1);
    assert_eq!(refusal(&m, &p), None);
}

/// **Planted faults, each refused by the plan verifier.** Control: the same plans without the fault
/// are accepted, above.
#[test]
fn a_wrong_unit_is_refused_by_the_plan_verifier() {
    let m = tiny(1);
    let refused = |build: Build| {
        let p = plans(&m, &routed_whole(), vec![unit(&from_the_cuts(), build)]);
        assert_eq!(units(&p).len(), 1);
        match refusal(&m, &p) {
            Some(Refusal::Failed { rule, cause, .. }) => (rule, cause),
            other => panic!("{other:?}"),
        }
    };
    let node =
        "a body node is not a computed node of the derived graph with the contract's op and inputs";
    let written = "no entry fact or earlier output stores the read verbatim";
    let want = [
        (Rule::Bindings, node),
        (Rule::Bindings, node),
        (Rule::ReachingDefs, written),
    ];
    assert_eq!(
        [exchanged as Build, unjoined, unwritten_weights].map(refused),
        want
    );
}

/// **Planted: the second layer's unit reads the experts that the first layer chose**, which are
/// written and lie on GPU 0: under their own name, and with their buffer under the name of its own
/// layer's.
#[test]
fn the_choice_of_another_layer_is_refused() {
    let m = tiny(2);
    let good = plans(
        &m,
        &routed_whole(),
        vec![unit(&from_the_cuts(), build_over_both_gpus)],
    );
    assert_eq!(refusal(&m, &good), None);
    let choice = |u: &UnitWire| {
        let row = |n: &NodeIdWire| &m.graph.ops[m.graph.nodes[n.base.0 as usize].op].id;
        u.binding
            .inputs
            .iter()
            .position(|t| row(&t.node) == EXPERT_CHOICE)
            .expect("a port")
    };
    let [first, second] = units(&good)[..] else {
        panic!("two layers")
    };
    let (other, own) = (choice(first), choice(second));
    let node = first.binding.inputs[other].node.clone();
    let buffer = good.deployment.contracts[first.contract.0 as usize].inputs[other]
        .view
        .cells[0]
        .buffer;
    let (at, contract) = (second.contract, second.contract.0 as usize);
    let named = {
        let mut d = good.deployment.clone();
        let u = d.plans[0]
            .units
            .iter_mut()
            .find(|u| u.contract == at)
            .expect("the unit");
        u.binding.inputs[own].node = node;
        d
    };
    let read = {
        let mut d = good.deployment.clone();
        let c = &mut d.contracts[contract];
        let old = std::mem::replace(&mut c.inputs[own].view.cells[0].buffer, buffer);
        // Wherever the launch and its reads name the list: a contract's reads have an order of
        // their own.
        let event = &mut c.events[0];
        let cells = event
            .reads
            .iter_mut()
            .flat_map(|v| &mut v.cells)
            .map(|x| &mut x.buffer);
        let pointers = event
            .launches
            .iter_mut()
            .flat_map(|l| &mut l.args)
            .filter_map(|a| match a {
                ArgWire::Ptr { buffer, .. } => Some(buffer),
                _ => None,
            });
        let named: Vec<_> = cells.chain(pointers).filter(|b| **b == old).collect();
        assert_eq!(named.len(), 2, "one read and one pointer");
        named.into_iter().for_each(|b| *b = buffer);
        d
    };
    let why = |d: &DeploymentWire| match verify_plan::<LmLibrary>(
        &model_of(m.reference.data.clone()),
        &checked(d),
    )
    .err()
    {
        Some(Refusal::Failed { rule, cause, .. }) => (rule, cause),
        other => panic!("{other:?}"),
    };
    let input =
        "a body node is not a computed node of the derived graph with the contract's op and inputs";
    let stored = "no entry fact or earlier output stores the read verbatim";
    assert_eq!(
        [why(&named), why(&read)],
        [(Rule::Bindings, input), (Rule::ReachingDefs, stored)]
    );
}
