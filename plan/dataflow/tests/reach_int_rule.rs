//! Rule::ReachingDefs, integer half (`check_reaching_int`): a deployment that passed InputBounds
//! passes. The check reads nothing at run time; a unit past the contracts is InputBounds' refusal
//! (`tests/input_bounds.rs` of coral-plan-verifier).
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_dataflow::reach_int::*;
use coral_plan_ir::refusal::*;

fn lin(c: i64) -> LinearData {
    LinearData {
        constant: c,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn aff(c: i64) -> AffineData {
    AffineData {
        linear: lin(c),
        words: vec![],
    }
}

fn contract() -> ContractData {
    ContractData {
        events: vec![],
        items: aff(1),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

fn unit(contract: u64) -> UnitData {
    UnitData {
        contract: ContractIx(contract),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(0),
            item_index: aff(0),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

/// A plan whose units name these contracts.
fn plan(contracts: &[u64]) -> PlanData {
    PlanData {
        units: contracts.iter().map(|c| unit(*c)).collect(),
        streams: 1,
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

/// A deployment of two contracts and these plans.
fn deployment(plans: Vec<PlanData>) -> DeploymentData {
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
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
        contracts: vec![contract(), contract()],
        plans,
    }
}

fn run(d: &DeploymentData) -> (Result<(), Refusal>, u64) {
    let mut steps = 0u64;
    let r = check_reaching_int(d, &mut steps);
    (r, steps)
}

#[test]
fn units_naming_listed_contracts_pass() {
    let d = deployment(vec![plan(&[0, 1]), plan(&[1])]);
    assert_eq!(run(&d).0, Ok(()));
}
