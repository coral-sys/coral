//! What the verifier refuses, as a caller from outside sees it: by the rule and its cause.
use coral_graph_ir::data::{GraphData, PaddingSpecData, RewriteData};
use coral_plan_ir::data::PolicyData;
use coral_plan_ir::plugin::Plugins;
use coral_plan_verifier::{verify_deployment, verify_plan, DeploymentData, ModelData, Refusal, Rule};

/// A library that links nothing. The checks below come before it is asked.
type Nothing = Plugins<(), (), (), ()>;

fn empty_graph() -> GraphData {
    GraphData {
        nodes: vec![],
        kinds: vec![],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![],
        padding: PaddingSpecData {
            pad: None,
            padded: vec![],
        },
    }
}

/// The model of nothing, and a plan for it whose certificate is `cert`.
fn planned(cert: Vec<RewriteData>) -> (ModelData, DeploymentData) {
    let model = ModelData {
        graph: empty_graph(),
        ops: vec![],
        decode: vec![],
        weights: vec![],
        leaves: vec![],
    };
    let policy = PolicyData {
        ops: vec![],
        codecs: vec![],
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    (
        model,
        DeploymentData {
            policy,
            devices: vec![],
            reference_graph: empty_graph(),
            cert,
            contracts: vec![],
            plans: vec![],
        },
    )
}

const TOO_MANY: &str = "certificate has more rewrites than the graph has nodes";

/// **An invalid certificate is refused by its own rule**, by both calls. Control: the same plan
/// without the rewrite passes that rule, and is refused by the library, which links no decode rule.
#[test]
fn a_certificate_that_rewrites_no_node_is_refused() {
    let (model, plan) = planned(vec![RewriteData::Identity]);
    for refused in [
        verify_plan::<Nothing>(&model, &plan).map(|_| ()),
        verify_deployment::<Nothing>(&model, &plan, &[]).map(|_| ()),
    ] {
        match refused {
            Err(Refusal::Failed {
                rule,
                cause,
                values,
                ..
            }) => {
                assert_eq!((rule, cause, values), (Rule::Admissible, TOO_MANY, vec![1]))
            }
            other => panic!("not refused by a rule: {other:?}"),
        }
    }
    let (model, plan) = planned(vec![]);
    assert!(matches!(
        verify_plan::<Nothing>(&model, &plan).map(|_| ()),
        Err(Refusal::Library(_))
    ));
}
