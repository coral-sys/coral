//! Rule::Contract, integer facts at an event's end: only an event of one launch states one.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_devices::post_launch::*;
use coral_plan_ir::refusal::*;

fn launch(device: u64) -> LaunchData {
    LaunchData {
        kernel: 0,
        rank: device,
        device,
        digest: vec![0; 32],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: None,
    }
}

fn zero() -> LinearData {
    LinearData {
        constant: 0,
        terms: vec![],
        stride_terms: vec![],
    }
}

/// The fact that 0 is not negative.
fn holds() -> AssertData {
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineData {
            linear: zero(),
            words: vec![],
        },
    }
}

/// The verdict on contract 1 of a deployment: its event 1 has `launches` launches, and `facts`
/// facts at its end. Contract 0 and event 0 have one launch and no fact.
fn verdict(launches: u64, facts: usize) -> Result<(), Refusal> {
    let event = |launches: u64, facts: usize| EventData {
        launches: (1..=launches).map(launch).collect(),
        preds: vec![],
        reads: vec![],
        writes: vec![],
        int_pre: vec![],
        int_post: (0..facts).map(|_| holds()).collect(),
    };
    let contract = |events: Vec<EventData>| ContractData {
        events,
        items: AffineData {
            linear: zero(),
            words: vec![],
        },
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    };
    let hist = PaddingSpecData {
        pad: None,
        padded: vec![],
    };
    let d = DeploymentData {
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
            padding: hist,
        },
        cert: vec![],
        contracts: vec![
            contract(vec![event(1, 0)]),
            contract(vec![event(1, 0), event(launches, facts)]),
        ],
        plans: vec![],
    };
    check_posts(&d, &mut 0)
}

#[test]
fn a_collective_that_states_a_fact_is_refused() {
    let refused = |launches: i64| {
        let site = Site {
            contract: Some(ContractIx(1)),
            ..Site::none()
        };
        Err(Refusal::Failed {
            rule: Rule::Contract,
            cause: CAUSE_POST_OF_MANY,
            site,
            values: vec![1, launches],
        })
    };
    assert_eq!(verdict(2, 1), refused(2));
    assert_eq!(verdict(0, 1), refused(0), "no launch at all");
    // The same event with one launch, and the collective that states nothing, pass.
    assert_eq!(verdict(1, 1), Ok(()));
    assert_eq!(verdict(1, 2), Ok(()));
    assert_eq!(verdict(2, 0), Ok(()));
}
