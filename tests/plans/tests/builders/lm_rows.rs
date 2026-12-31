//! Llama 3.1's graph and rows, read by the checked crates: the plan verifier's model and graph
//! checks, and the token rule.
use crate::small::tiny;
use coral_decode_rules::token::sample_one::SampleOne;
use coral_model_llama31::{Llama31, STAGE_EMIT, STAGE_FILL, STAGE_LOAD};
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::sample::Sample;
use coral_graph_ir::operators;
use coral_plan_ir::model::ModelData;
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_plan_ir::plugin::Plugins;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::config::reference_of;
use coral_plan_schema::data::{DeploymentWire, PolicyWire};
use coral_plan_schema::load::LOAD_EDGE;
use coral_plan_schema::model::ReferenceModelWire;
use coral_test_plans::config;
use coral_test_plans::llama::EIGHT_B;
use coral_test_plans::read::{checked, model, node};

/// The model's own graph, listed as the whole plan data, passes the plan verifier's model and graph
/// checks: each client input and the output has its number format, and the graph is well formed.
/// The library check comes next, and a library that links no op refuses there.
#[test]
fn the_8b_model_passes_the_model_and_graph_checks() {
    let r = reference_of(&Llama31, &mut config(EIGHT_B).expect("config.json")).expect("graph");
    let ReferenceModelWire { data, codecs } = r;
    let policy = PolicyWire {
        ops: data.ops,
        codecs,
        decode: data.decode,
        laws: vec![],
        parts: vec![],
    };
    let g1 = data.graph;
    let d = checked(&DeploymentWire {
        policy,
        devices: vec![],
        reference_graph: g1,
        cert: vec![],
        contracts: vec![],
        plans: vec![],
    });
    let refusal = |m: &ModelData| {
        verify_plan::<Plugins<(), (), (), ()>>(m, &d)
            .map(|_| ())
            .expect_err("no library")
    };
    let mut model = model(&Llama31, config(EIGHT_B).expect("config.json")).expect("graph");
    assert!(
        matches!(refusal(&model), Refusal::Library(_)),
        "{:?}",
        refusal(&model)
    );
    model.leaves.pop();
    assert!(
        matches!(
            refusal(&model),
            Refusal::Failed {
                rule: Rule::Model,
                ..
            }
        ),
        "{:?}",
        refusal(&model)
    );
}

/// The token rule reads the model's decode spec: seventeen words it accepts, and links that name
/// the model's own nodes and stages.
#[test]
fn sample_one_reads_the_models_words() {
    operators! {
        type Ops = [Sample, FeedToken];
        struct Held;
    }
    let m = tiny();
    let w = m.sample_one_words();
    assert!(
        <SampleOne<Ops, Held> as DecodeSpec<Ops>>::of_words(&w).is_some(),
        "the rule refuses {w:?}"
    );
    let l = <SampleOne<Ops, Held> as DecodeSpec<Ops>>::links_exec(&w);
    assert_eq!(
        (l.input_node, l.output, l.leaves[0].node, l.leaves[1].node),
        (
            node(m.token),
            node(m.sample),
            node(m.position),
            node(m.settings)
        )
    );
    assert_eq!(
        (
            l.input_stage,
            l.first_stage,
            l.stage,
            l.load_edge,
            l.load_stage
        ),
        (STAGE_FILL, STAGE_EMIT, STAGE_EMIT, LOAD_EDGE, STAGE_LOAD)
    );
    assert!(l.fed && l.input_first && l.feed.is_none());
}
