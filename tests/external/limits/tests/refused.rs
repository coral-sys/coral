//! Two things that Coral's words can say and its plan verifier refuses, each beside the plan that
//! it accepts without that one thing.
//!
//! **A red test here can be good news.** When a limit is lifted its test fails, and is then to be
//! turned round: the plan is accepted.
#![allow(
    clippy::result_large_err,
    reason = "a test asks once a plan, so the size of a refusal costs nothing"
)]

use coral_graph_ir::data::{GraphData, PaddingSpecData, PadEdgeData, StageData};
use coral_plan_ir::data::{AffineData, DeploymentData, LinearData, WordData};
use coral_plan_ir::model::ModelData;
use coral_plan_ir::refusal::Refusal;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::tiny::embed::{deployment, model};
use coral_spec::model::value::WordKindData;
use external_limits::Library;

/// The token that the client gives a step.
const TOKEN: u64 = 0;
/// The token's row of the table: what the one kernel before the sampler computes.
const LOGITS: u64 = 4;
/// An edge that the model does not use: 0 is the request's chain and 1 leads to the step that
/// loads.
const PADDED: u64 = 2;

/// The smallest token model, over four tokens, and its plans.
fn accepted() -> (ModelData, DeploymentData) {
    (
        model_of(model(4).expect("the model").data),
        deployment().expect("the plans").data,
    )
}

fn answer((model, plan): &(ModelData, DeploymentData)) -> Result<(), Refusal> {
    verify_plan::<Library>(model, plan).map(|_| ())
}

/// The graph says that a window on the edge `PADDED` may reach one step before the request's first
/// and reads zeros there: it declares a stage for such padding steps, here with the row's node.
fn pad(graph: &mut GraphData) {
    let stage = graph.stages.len() as u64;
    graph.stages.push(StageData {
        nodes: vec![LOGITS],
        outputs: vec![],
    });
    graph.padding = PaddingSpecData {
        pad: Some(stage),
        padded: vec![(PADDED, PadEdgeData { base: 0, steps: 1 })],
    };
}

/// The model and its plan say it alike, so nothing but the padding is there to refuse.
#[test]
fn a_window_that_reaches_before_the_first_step_is_refused() {
    let mut asked = accepted();
    assert_eq!(answer(&asked), Ok(()));
    pad(&mut asked.0.graph);
    pad(&mut asked.1.reference_graph);
    assert_eq!(answer(&asked), Err(Refusal::Unsupported("a padding stage")));
}

fn number(constant: i64) -> LinearData {
    LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

/// The kernel of the table works on as many rows as a word in memory says, in place of the
/// parameter that counts the plan's rows. The word is the first of a buffer that the kernel reads
/// anyway, so nothing else of its contract changes.
#[test]
fn a_kernel_whose_number_of_rows_stands_in_memory_is_refused() {
    let mut asked = accepted();
    assert_eq!(answer(&asked), Ok(()));
    let plan = &mut asked.1;
    let mut units = plan.plans[0].units.iter();
    let unit = units
        .find(|u| u.binding.body_nodes.iter().any(|n| n.base.0 == LOGITS))
        .expect("a unit computes the row");
    assert_eq!(unit.binding.inputs[0].node.base.0, TOKEN);
    let kernel = &mut plan.contracts[unit.contract.0 as usize];
    assert!(kernel.items.words.is_empty());
    let buffer = kernel.inputs[0].view.cells[0].buffer;
    let word = WordData {
        buffer,
        index: number(0),
        kind: WordKindData::I32,
    };
    kernel.items = AffineData {
        linear: number(0),
        words: vec![(1, word)],
    };
    let refused =
        "a view, count or name that loads an index word (paged key/value memory, token tables)";
    assert_eq!(answer(&asked), Err(Refusal::Unsupported(refused)));
}
