//! Controls of `check_host_launch_once` (core `host_units_launch_once`): a contract with work on a
//! host is refused, by name, as soon as one of its events has not exactly one launch; the same
//! collective without the host work, or run by no unit, passes.
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_devices::host_one::{check_host_launch_once, CAUSE_HOST_UNIT_OF_MANY};
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;

/// The device rows: the host, two GPUs.
const HOST: u64 = 0;
const GPU: u64 = 1;
const GPU2: u64 = 2;

fn lin(constant: i64) -> LinearData {
    LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn aff(constant: i64) -> AffineData {
    AffineData {
        linear: lin(constant),
        words: vec![],
    }
}

fn launch(device: u64) -> LaunchData {
    LaunchData {
        kernel: 0,
        rank: 0,
        device,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: None,
    }
}

/// A contract of one event per entry of `events`, launched on the devices the entry lists.
fn contract(events: &[&[u64]]) -> ContractData {
    let event = |on: &&[u64]| EventData {
        launches: on.iter().map(|r| launch(*r)).collect(),
        preds: vec![],
        reads: vec![],
        writes: vec![],
        int_pre: vec![],
        int_post: vec![],
    };
    ContractData {
        events: events.iter().map(event).collect(),
        items: aff(1),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

fn unit(k: u64) -> UnitData {
    let binding = BindingData {
        body_nodes: vec![],
        item_group: aff(0),
        item_index: aff(0),
        inputs: vec![],
        outputs: vec![],
    };
    UnitData {
        contract: ContractIx(k),
        binding,
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

fn plan(units: &[u64]) -> PlanData {
    PlanData {
        units: units.iter().map(|k| unit(*k)).collect(),
        frame: FrameData {
            params: vec![],
            allocs: vec![],
            buffers: vec![],
        },
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        hints: vec![],
        captured: None,
    }
}

/// One plan for each entry of `plans`, whose units run the contracts it lists.
fn dep(contracts: Vec<ContractData>, plans: &[&[u64]]) -> DeploymentData {
    let gpu = |ordinal| DeviceData {
        node: 0,
        kind: DeviceKindData::Device {
            backend: String::new(),
        },
        ordinal,
    };
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![
            DeviceData {
                node: 0,
                kind: DeviceKindData::Host,
                ordinal: 0,
            },
            gpu(0),
            gpu(1),
        ],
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
        contracts,
        plans: plans.iter().map(|us| plan(us)).collect(),
    }
}

fn check(d: &DeploymentData) -> Result<(), Refusal> {
    check_host_launch_once(d, &mut 0)
}

/// The refusal of `unit` of `plan`, which runs `contract`: its event and the event's launches.
fn refused(plan: u64, unit: u64, contract: u64, values: [i64; 2]) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(plan),
        unit: Some(UnitIx(unit)),
        contract: Some(ContractIx(contract)),
        ..Site::none()
    };
    Err(Refusal::Failed {
        rule: Rule::Contract,
        cause: CAUSE_HOST_UNIT_OF_MANY,
        site,
        values: values.to_vec(),
    })
}

#[test]
fn a_collective_beside_host_work_is_refused_by_name() {
    // Contract 1 is the host's work and then a collective of the two GPUs; unit 2 of the second
    // plan is the first to run it.
    let d = dep(
        vec![contract(&[&[GPU]]), contract(&[&[HOST], &[GPU, GPU2]])],
        &[&[0], &[0, 0, 1, 1]],
    );
    assert_eq!(check(&d), refused(1, 2, 1, [1, 2]));
    // The order of the events does not matter, nor how many events lie between.
    let d = dep(vec![contract(&[&[GPU, GPU2], &[GPU], &[HOST]])], &[&[0]]);
    assert_eq!(check(&d), refused(0, 0, 0, [0, 2]));
}

#[test]
fn host_work_of_two_launches_or_none_is_refused() {
    assert_eq!(
        check(&dep(vec![contract(&[&[HOST, GPU]])], &[&[0]])),
        refused(0, 0, 0, [0, 2])
    );
    assert_eq!(
        check(&dep(vec![contract(&[&[HOST], &[]])], &[&[0]])),
        refused(0, 0, 0, [1, 0])
    );
}

#[test]
fn one_launch_an_event_passes() {
    assert_eq!(
        check(&dep(vec![contract(&[&[HOST], &[GPU], &[GPU2]])], &[&[0]])),
        Ok(())
    );
}

#[test]
fn a_collective_without_host_work_passes() {
    assert_eq!(
        check(&dep(
            vec![contract(&[&[HOST]]), contract(&[&[GPU, GPU2]])],
            &[&[0, 1]]
        )),
        Ok(())
    );
}

#[test]
fn a_contract_that_no_unit_runs_passes() {
    assert_eq!(
        check(&dep(
            vec![contract(&[&[HOST], &[GPU, GPU2]]), contract(&[&[GPU]])],
            &[&[1]]
        )),
        Ok(())
    );
}
