//! **DeepSeek-V4's experts in the form that a card's kernel reads, asked of the law that judges the
//! split**: the row that the plan builder writes by the model's split of the operator (`routed`),
//! for one card and for four, from the words and the weights of the published sizes. No kernel and
//! no plan.
#![allow(
    clippy::expect_used,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_rewrite_quant::experts_and_product::PartitionExpertsAndProduct;
use coral_rewrite_deepseek4::lists::{V4Held, V4Operators};
use coral_format_fp4_tiles::{SCALES, TILES};
use coral_model_deepseek4::cards::routed;
use coral_planner_lm::plan::halves::split;
use coral_graph_ir::plugin::law::LawSpec;
use coral_plan_schema::data::PartUseWire;
use coral_plan_schema::graph::{Kind, ModelGraph, Reach};
use coral_plan_schema::halves::DeviceOpSplit;
use coral_plan_schema::token_step::TokenFamily;
use coral_test_plans::config;
use coral_test_plans::read::{checked, nothing};
use coral_test_plans::v4_slice::{cut, SliceForm, SLICE};

/// The model's split of its experts, in the form of the card.
const ROUTED: DeviceOpSplit = routed(TILES, SCALES);
/// The rounding that makes the row of the product beside the experts.
const ROUNDED: DeviceOpSplit = DeviceOpSplit::dense("coral/quant-mx", &[0], &[0]);

/// The first experts of the model with their inputs, and of the rest of its graph what cuts the row
/// of the product beside them: a matrix and its rounding.
fn experts() -> ModelGraph {
    let text = cut(SliceForm::AsStored).expect("the published file");
    let model = SLICE
        .read(config(&text).expect("JSON"))
        .expect("the model")
        .graph;
    let node = model
        .nodes
        .iter()
        .find(|n| model.ops[n.op].id == ROUTED.op)
        .expect("routed experts")
        .clone();
    let mut g = ModelGraph::default();
    let input = g.op_index("t/input", &[0], Kind::ClientInput).expect("row");
    let mut inputs = vec![];
    for (i, (s, _)) in (0..).zip(&node.inputs) {
        let len = model.nodes[s.0 as usize].len;
        let row = if model.kind(*s) == Kind::Weight {
            g.op_index("t/weight", &[i, len], Kind::Weight)
                .expect("row")
        } else {
            input
        };
        let leaf = g.node(row, &[], len).expect("leaf");
        let made = if i == 7 {
            let h = model.ops[node.op].attributes[2];
            let weight = g
                .op_index("t/weight", &[99, len * h], Kind::Weight)
                .expect("row");
            let weight = g.node(weight, &[], len * h).expect("leaf");
            let row = g
                .op_index("coral/matmul", &[1, len, h, 0], Kind::Continuous)
                .expect("row");
            let row = g
                .node(row, &[inputs[0], (weight, Reach::Now)], len)
                .expect("node");
            let rounded = g
                .op_index(ROUNDED.op, &[len, 128, 8, 22], Kind::Continuous)
                .expect("row");
            g.node(rounded, &[(row, Reach::Now)], len).expect("node")
        } else {
            leaf
        };
        inputs.push((made, Reach::Now));
    }
    let row = g
        .op_index(ROUTED.op, &model.ops[node.op].attributes, Kind::Continuous)
        .expect("row");
    g.node(row, &inputs, node.len).expect("node");
    g
}

/// What the law says of the row `u` over the operators of `g`.
fn judged(g: &ModelGraph, u: &PartUseWire) -> Result<(), &'static str> {
    let mut d = nothing();
    d.policy.ops = g.registered_specs();
    d.reference_graph.parts = vec![u.clone()];
    let d = checked(&d);
    <PartitionExpertsAndProduct<V4Held> as LawSpec<V4Operators>>::check_part(
        &d.policy.ops,
        &[],
        &d.reference_graph.parts[0],
    )
}

/// The law takes the row for one card and for four. It refuses each word of the last card's part
/// that is one more, among them the form, the shift and where its experts begin, and each word of
/// what that card reads.
#[test]
fn the_law_takes_the_experts_as_a_card_reads_them() {
    for cards in [1, 4] {
        let mut g = experts();
        let s = split(&mut g, &[ROUTED, ROUNDED], cards).expect("a split");
        // On four cards the matrix and the rounding are cut too.
        assert_eq!(
            (s.parts.len(), s.nodes.len()),
            if cards == 1 { (1, 1) } else { (3, 3) },
            "{cards}"
        );
        assert_eq!(
            s.laws.last().map(|l| &l.id[..]),
            Some("coral/partition-experts-and-product")
        );
        let row = s.parts.last().expect("a row");
        assert_eq!(judged(&g, row), Ok(()), "{cards} cards");
        let last = row.ops.last().expect("a part");
        let words = &g.ops[*last as usize].attributes;
        assert_eq!(
            (words[9], words[10]),
            (256 / cards * (cards - 1), 256 / cards)
        );
        assert_eq!((words[12], words[13]), (1, 117));
        assert_eq!(words[14] * cards, g.ops[row.op as usize].attributes[14]);
        let reads = row
            .in_slices
            .iter()
            .flatten()
            .map(|l| l.ops.last().expect("a run"));
        let ops: Vec<u64> = std::iter::once(last).chain(reads).copied().collect();
        assert_eq!(
            ops.len(),
            if cards == 1 { 5 } else { 7 },
            "the operator, four weights, and the product's row and matrix"
        );
        for op in ops {
            let row_of = g.ops[op as usize].clone();
            for word in 0..row_of.attributes.len() {
                let mut wrong = g.clone();
                wrong.ops[op as usize].attributes[word] += 1;
                let said = judged(&wrong, row);
                println!("{cards} cards, {} word {word}: {said:?}", row_of.id);
                assert!(
                    said.is_err(),
                    "{cards} cards, {} with word {word} one more",
                    row_of.id
                );
            }
        }
    }
}
