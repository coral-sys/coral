//! Llama 3.1 8B's reference rows against the operators that give them a meaning: every op row the
//! model writes is well formed for the operator its id names, with the kind the graph gives it. And
//! the order in which a plan visits its graph.
use coral_model_llama31::{Config, Llama31, Model};
use coral_planner_lm::walk::{order, Item};
use coral_graph_ir::data::OpKindData;
use coral_graph_ir::plugin::list::IdList;
use coral_test_plans::read;
use coral_graph_ir::plugin::op::OpList;
use coral_test_plans::{config, Ops};
use coral_spec::model::graph::OpKind;

const LLAMA31_8B_CONFIG: &str = include_str!("../../../std/models/configs/llama31_8b.config.json");

fn same(k: &OpKind, d: &OpKindData) -> bool {
    matches!(
        (k, d),
        (OpKind::ClientInput, OpKindData::ClientInput)
            | (OpKind::Weight, OpKindData::Weight)
            | (OpKind::Continuous, OpKindData::Continuous)
            | (OpKind::Discrete, OpKindData::Discrete)
    )
}

#[test]
fn every_llama_op_row_is_well_formed_for_its_operator() {
    let r = read::model(&Llama31, config(LLAMA31_8B_CONFIG).expect("json")).expect("reference");
    let mut unlisted = vec![];
    let mut checked = 0;
    for (i, op) in r.ops.iter().enumerate() {
        match <Ops as IdList>::find(&op.id) {
            None => unlisted.push(op.id.clone()),
            Some(k) => {
                let kind = <Ops as OpList>::check_at(k, &op.attributes);
                let ok = kind
                    .as_ref()
                    .is_some_and(|kind| same(kind, &r.graph.kinds[i]));
                assert!(
                    ok,
                    "op row {i}: {} {:?} is refused or has another kind",
                    op.id, op.attributes
                );
                checked += 1;
            }
        }
    }
    assert_eq!(unlisted, Vec::<String>::new());
    assert_eq!(checked, r.ops.len());
}

#[test]
fn llama_stores_k_and_v_just_before_attention() {
    let c = Config::read(&mut config(LLAMA31_8B_CONFIG).expect("json")).expect("a configuration");
    let m = Model::new(c).expect("a graph");
    let w = order(&m.graph);
    assert_eq!(w.len(), m.graph.computed().len() + 2 * 32 + 1);
    // The step ends: the final norm, its gather to the picks, the head and the sample.
    let n = w.len();
    assert_eq!(
        w[n - 4..],
        [
            Item::Compute(m.norm_out),
            Item::Gather(m.norm_out),
            Item::Compute(m.logits),
            Item::Compute(m.sample)
        ]
    );
    for l in &m.layers {
        let at = w
            .iter()
            .position(|i| *i == Item::Compute(l.attention))
            .expect("attention");
        assert_eq!(
            w[at - 4..at],
            [
                Item::Compute(l.rotated[0]),
                Item::Compute(l.rotated[1]),
                Item::Store(l.rotated[1]),
                Item::Store(l.qkv[2])
            ]
        );
        let q = w
            .iter()
            .position(|i| *i == Item::Compute(l.qkv[0]))
            .expect("q");
        assert_eq!(
            w[q..q + 3],
            [
                Item::Compute(l.qkv[0]),
                Item::Compute(l.qkv[1]),
                Item::Compute(l.qkv[2])
            ]
        );
    }
}
