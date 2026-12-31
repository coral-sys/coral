//! **The first check.** No model, no weights, no device and none of Coral's test crates: it shows
//! that two parts of the engine answer: its order of the requests, and its library under Coral's
//! plan verifier. No request runs. `run/` has the engine at work.
use coral_graph_ir::data::{GraphData, PaddingSpecData};
use coral_plan_ir::data::{DeploymentData, PolicyData};
use coral_plan_ir::model::ModelData;
use coral_graph_ir::plugin::specs::LibraryRefusal;
use coral_plan_ir::refusal::Refusal;
use external_composed_engine::parts::{Engine, Rule};
use external_composed_engine::shortest::{ShortestFirst, Waiting};
use external_composed_engine::{compose, NotComposed};

/// Three wait, and one of them leaves. The others come out by their length, and of two of one
/// length the earlier one first.
#[test]
fn the_shortest_request_is_next() {
    let mut line = ShortestFirst::empty();
    for (number, rows) in [(1, 19), (2, 11), (3, 24), (4, 11)] {
        line.come(Waiting { number, rows });
    }
    assert!(line.leave(3), "it waits");
    assert!(!line.leave(3), "it is gone");
    let order: Vec<u64> = std::iter::from_fn(|| line.take_next())
        .map(|w| w.number)
        .collect();
    println!(
        "four came with 19, 11, 24 and 11 rows, the third left; they run in the order {order:?}"
    );
    assert_eq!(order, [2, 4, 1]);
}

fn no_graph() -> GraphData {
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

/// A plan of nothing says no rule by which tokens are picked, and the verifier refuses it for that.
#[test]
fn a_plan_of_nothing_is_refused_by_name() {
    let model = ModelData {
        graph: no_graph(),
        ops: vec![],
        decode: vec![],
        weights: vec![],
        leaves: vec![],
    };
    let plan = DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![],
        reference_graph: no_graph(),
        cert: vec![],
        contracts: vec![],
        plans: vec![],
    };
    let refused = compose::<Engine, Rule, _>(&model, &plan, &[]).map(|_| ());
    println!("a plan of nothing: {refused:?}");
    assert!(matches!(
        refused,
        Err(NotComposed::Plan(Refusal::Library(
            LibraryRefusal::NoDecodeRule
        )))
    ));
}
