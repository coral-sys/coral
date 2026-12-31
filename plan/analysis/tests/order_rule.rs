//! Rule `Order` refuses, by its cause, a unit that waits for a later unit and a contract whose
//! event predecessors are not earlier or not closed; a plan that orders forward passes it.
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::{ContractIx, StreamIx, UnitIx};
use coral_plan_ir::refusal::*;
use coral_plan_analysis::hb::check_order_rule;

fn lin() -> LinearData {
    LinearData {
        constant: 0,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn aff() -> AffineData {
    AffineData {
        linear: lin(),
        words: vec![],
    }
}

/// A contract whose events have these predecessors.
fn contract(preds: &[&[u64]]) -> ContractData {
    let event = |p: &[u64]| EventData {
        launches: vec![],
        preds: p.to_vec(),
        reads: vec![],
        writes: vec![],
        int_pre: vec![],
        int_post: vec![],
    };
    ContractData {
        events: preds.iter().map(|p| event(p)).collect(),
        items: aff(),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

/// One plan whose units (all of contract 0) have these streams and waits.
fn plan(units: &[(u64, &[u64])]) -> PlanData {
    let unit = |s: u64, w: &[u64]| UnitData {
        contract: ContractIx(0),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(),
            item_index: aff(),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(s),
        waits: w.iter().map(|x| UnitIx(*x)).collect(),
        int_srcs: vec![],
    };
    PlanData {
        units: units.iter().map(|(s, w)| unit(*s, w)).collect(),
        streams: 2,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![],
            allocs: vec![],
            buffers: vec![],
        },
        captured: None,
        hints: vec![],
    }
}

fn deployment(c: ContractData, p: PlanData) -> DeploymentData {
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![RegisteredSpec {
                id: String::new(),
                attributes: vec![],
            }],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![],
        reference_graph: GraphData {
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
        },
        cert: vec![],
        contracts: vec![c],
        plans: vec![p],
    }
}

fn order_cause(d: &DeploymentData) -> Option<&'static str> {
    match check_order_rule(d, &mut 0) {
        Ok(()) => None,
        Err(Refusal::Failed { rule, cause, .. }) => {
            assert_eq!(rule, Rule::Order);
            Some(cause)
        }
        Err(_) => Some("another refusal"),
    }
}

#[test]
fn a_forward_plan_passes_the_order_rule() {
    let d = deployment(
        contract(&[&[], &[0], &[0, 1]]),
        plan(&[(0, &[]), (1, &[0]), (0, &[1])]),
    );
    assert_eq!(order_cause(&d), None);
}

#[test]
fn a_wait_on_a_later_unit_is_refused() {
    let d = deployment(contract(&[&[]]), plan(&[(0, &[1]), (1, &[])]));
    assert_eq!(order_cause(&d), Some("a unit waits for a later unit"));
}

#[test]
fn a_later_predecessor_is_refused() {
    let cause = Some("an event's predecessor is not an earlier event");
    assert_eq!(
        order_cause(&deployment(contract(&[&[1], &[]]), plan(&[(0, &[])]))),
        cause
    );
}

#[test]
fn an_unlisted_predecessor_of_a_predecessor_is_refused() {
    // The core reads predecessors directly, so a chain must list every earlier link.
    let cause = Some("an event's predecessor has a predecessor the event does not list");
    assert_eq!(
        order_cause(&deployment(contract(&[&[], &[0], &[1]]), plan(&[(0, &[])]))),
        cause
    );
}
