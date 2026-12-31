//! **DeepSeek-V4's whole step over four GPUs, as the model's lines share it out, asked of its
//! library's laws**: one layer of each kind, at the published sizes. Every operator that a line
//! cuts has a law that takes its row, and the test prints which (`LAW`). No kernel, no plan.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_rewrite_deepseek4::law::PartitionDeepSeek4;
use coral_rewrite_quant::experts_and_product::PartitionExpertsAndProduct;
use coral_rewrite_deepseek4::lists::{V4Held, V4Operators};
use coral_deepseek4_h100::LINES;
use coral_model_deepseek4::graph::own;
use coral_planner_lm::plan::halves::{split, Split};
use coral_planner_lm::plan::{Src, WalkStep};
use coral_planner_lm::walk::Item;
use coral_plan_schema::data::{AxisWire, PartUseWire};
use coral_plan_schema::graph::{Kind, ModelGraph};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::token_step::{ops, TokenFamily, TokenModel};
use coral_graph_ir::plugin::law::LawSpec;
use coral_test_plans::config;
use coral_test_plans::read::{checked, nothing};
use coral_test_plans::v4_slice::{cut, SliceForm, SLICE};

const GPUS: u64 = 4;

fn model() -> TokenModel {
    let text = cut(SliceForm::AsStored).expect("the published file");
    SLICE.read(config(&text).expect("JSON")).expect("the model")
}

fn shared(m: &TokenModel) -> (ModelGraph, Split) {
    let mut g = m.graph.clone();
    let s = split(&mut g, LINES, GPUS).expect("a split");
    (g, s)
}

/// What the law `id` of the library says of the row `u` over the operators of `g`.
fn judged(g: &ModelGraph, id: &str, u: &PartUseWire) -> Result<(), &'static str> {
    let mut d = nothing();
    d.policy.ops = g.registered_specs();
    d.reference_graph.parts = vec![u.clone()];
    let d = checked(&d);
    let (ops, row) = (&d.policy.ops, &d.reference_graph.parts[0]);
    match id {
        "coral/partition-deepseek4" => {
            <PartitionDeepSeek4<V4Held> as LawSpec<V4Operators>>::check_part(ops, &[], row)
        }
        "coral/partition-experts-and-product" => {
            <PartitionExpertsAndProduct<V4Held> as LawSpec<V4Operators>>::check_part(ops, &[], row)
        }
        _ => Err("the library has no such law"),
    }
}

/// Every row has a law that takes it, and that refuses it with two GPUs' runs of an input
/// exchanged.
#[test]
fn each_operator_that_is_cut_has_a_law_that_takes_it() {
    let (g, s) = shared(&model());
    let mut refused = vec![];
    for (u, law) in s.parts.iter().zip(&s.laws) {
        let op = &g.ops[u.op as usize];
        let said = judged(&g, &law.id, u);
        println!(
            "LAW {} {:?} {:?} -> {}: {said:?}",
            op.id, u.axis, op.attributes, law.id
        );
        if said.is_err() {
            refused.push((op.id.clone(), said));
        }
        for i in (0..u.in_slices.len()).filter(|i| u.in_slices[*i].is_some()) {
            let mut wrong = u.clone();
            wrong.in_slices[i].as_mut().expect("cut").ops.swap(1, 2);
            assert!(
                judged(&g, &law.id, &wrong).is_err(),
                "{}: input {i} exchanged",
                op.id
            );
        }
    }
    assert_eq!(refused, []);
    let mut cut: Vec<&str> = s
        .parts
        .iter()
        .map(|u| g.ops[u.op as usize].id.as_str())
        .collect();
    cut.sort_unstable();
    cut.dedup();
    let mut want = [
        own::ATTEND_BLOCKS,
        own::CONCAT,
        own::CUT_GATED_SILU,
        own::GROUPED_MATMUL,
        ops::MATMUL,
        own::QUANT_MX,
        own::RMS_SCALE,
        own::ROTATE_PAIRS,
        own::EXPERTS_AND_PRODUCT,
        own::SLICE,
        own::UNROTATE_PAIRS,
    ];
    want.sort_unstable();
    assert_eq!(cut, want);
}

/// **What crosses between the GPUs**: in each layer the sum of attention's result and one of the
/// experts', the routed and the shared one; the parts of the head once; each choice of experts that
/// the first GPU makes; and the choice of entries among those that each GPU found in its part of
/// the index. Every GPU keeps every kept value whole, and computes the index's query and the
/// router's scores.
#[test]
fn two_sums_a_layer_the_head_and_the_choices_cross() {
    let m = model();
    let (g, s) = shared(&m);
    let steps = s.steps(&g).expect("steps");
    let joint: Vec<_> = steps.iter().filter(|x| x.joint).collect();
    let choices = joint
        .iter()
        .filter(|x| matches!(x.item, Item::Gather(_)))
        .count();
    let id = |n: NodeIxWire| g.ops[g.nodes[n.0 as usize].op].id.as_str();
    let axis = |n: NodeIxWire| s.nodes.iter().find(|(m, _)| *m == n).map(|(_, axis)| *axis);
    let of = |id_: &str, a: AxisWire| {
        joint
            .iter()
            .filter(|x| matches!(x.item, Item::Compute(n) if id(n) == id_ && axis(n) == Some(a)))
            .count()
    };
    let layers = g
        .nodes
        .iter()
        .filter(|n| g.ops[n.op].id == own::ATTEND_BLOCKS)
        .count();
    let routers = g
        .nodes
        .iter()
        .filter(|n| g.ops[n.op].id == own::ROUTED_CHOICE)
        .count();
    let indexes = g
        .nodes
        .iter()
        .filter(|n| g.ops[n.op].id == own::CHOICE_OF_PARTS)
        .count();
    assert_eq!((layers, routers, indexes), (3, 2, 1));
    let sums = [
        (ops::MATMUL, AxisWire::Reduction),
        (own::EXPERTS_AND_PRODUCT, AxisWire::Expert),
        (ops::MATMUL, AxisWire::Output),
    ];
    assert_eq!(sums.map(|(op, a)| of(op, a)), [layers, layers, 1]);
    let among_parts =
        |x: &&&WalkStep| matches!(x.item, Item::Compute(n) if id(n) == own::CHOICE_OF_PARTS);
    assert_eq!(
        (choices, joint.iter().filter(among_parts).count()),
        (routers, indexes)
    );
    assert_eq!(joint.len(), 2 * layers + 1 + routers + indexes);
    let mut kept = m.graph.nodes_read_over_steps();
    let mut whole = s.whole.clone();
    kept.sort_unstable_by_key(|n| n.0);
    whole.sort_unstable_by_key(|n| n.0);
    assert_eq!(whole, kept);
    // What the index's search reads each GPU computes, and one GPU a part of the search; and the
    // router's scores, which each GPU's shares read too.
    let choice = |op: &str| {
        g.nodes
            .iter()
            .position(|n| g.ops[n.op].id == op)
            .expect("a choice")
    };
    let parts = &g.nodes[choice(own::CHOICE_OF_PARTS)].inputs;
    assert_eq!(
        s.shared,
        parts
            .iter()
            .map(|(n, _)| *n)
            .zip(0..GPUS)
            .collect::<Vec<_>>(),
        "a part a GPU"
    );
    for (n, _) in parts
        .iter()
        .flat_map(|(part, _)| &g.nodes[part.0 as usize].inputs[..2])
    {
        assert!(
            !s.first.contains(n) && axis(*n).is_none(),
            "the index's query and weights"
        );
        assert_eq!(
            steps.iter().filter(|x| x.item == Item::Compute(*n)).count() as u64,
            GPUS
        );
    }
    let scores = g.nodes[choice(own::ROUTED_CHOICE)].inputs[0].0;
    assert!(!s.first.contains(&scores) && axis(scores).is_none());
    assert_eq!(
        steps
            .iter()
            .filter(|x| x.item == Item::Compute(scores))
            .count() as u64,
        GPUS
    );
    // The last GPU's attention: its own heads' query, and its own copy of the rows.
    let attends = NodeIxWire(choice(own::ATTEND_BLOCKS) as u64);
    let last = steps
        .iter()
        .find(|x| x.item == Item::Compute(attends) && x.rank == GPUS - 1)
        .expect("a part");
    assert!(
        matches!(last.inputs[0], Src::Node(_, GPUS)) && matches!(last.inputs[2], Src::Copy(_, 0))
    );
    assert!(matches!(
        g.kind(g.nodes[attends.0 as usize].inputs[1].0),
        Kind::Weight
    ));
}
