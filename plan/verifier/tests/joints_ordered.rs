//! `joints_ordered`: any two events of several launches that share a device are in the plan's
//! order. Planted: a sum that stands on another line behind no other one, and two of one kernel
//! that do not name each other.
use coral_graph_ir::data::{GraphData, PaddingSpecData};
use coral_plan_ir::data::*;
use coral_plan_ir::ids::{ContractIx, StreamIx, UnitIx};
use coral_plan_ir::refusal::{Refusal, Rule, Site};
use coral_plan_verifier::joints_ordered::{
    check_joints_ordered, check_plan_joints, JointsRefusal, CAUSE_JOINTS, CAUSE_JOINTS_INSIDE,
};

fn aff(constant: i64) -> AffineData {
    AffineData {
        linear: LinearData {
            constant,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

/// An event with a launch on each of `devices`; `sum`: they name a communicator.
fn event(devices: &[u64], sum: bool, preds: &[u64]) -> EventData {
    let launch = |device: &u64| LaunchData {
        kernel: 0,
        rank: 0,
        device: *device,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: sum.then_some(7),
    };
    EventData {
        launches: devices.iter().map(launch).collect(),
        preds: preds.to_vec(),
        reads: vec![],
        writes: vec![],
        int_pre: vec![],
        int_post: vec![],
    }
}

/// A plan of these units (stream, waits, events), and its contracts, one a unit.
fn plan_of(units: Vec<(u64, &[u64], Vec<EventData>)>) -> (PlanData, Vec<ContractData>) {
    let none = || BindingData {
        body_nodes: vec![],
        item_group: aff(0),
        item_index: aff(0),
        inputs: vec![],
        outputs: vec![],
    };
    let unit = |(at, (stream, waits, _)): (usize, &(u64, &[u64], Vec<EventData>))| UnitData {
        contract: ContractIx(at as u64),
        binding: none(),
        stream: StreamIx(*stream),
        waits: waits.iter().map(|w| UnitIx(*w)).collect(),
        int_srcs: vec![],
    };
    let plan = PlanData {
        units: units.iter().enumerate().map(unit).collect(),
        streams: 8,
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
    };
    let contract = |events| ContractData {
        events,
        items: aff(1),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    };
    (
        plan,
        units
            .into_iter()
            .map(|(_, _, events)| contract(events))
            .collect(),
    )
}

/// What the check says of such a plan on six devices: nothing; the two units, or the two events,
/// that it names; or its phrase.
fn said(units: Vec<(u64, &[u64], Vec<EventData>)>) -> Option<Result<(usize, usize), &'static str>> {
    let (plan, contracts) = plan_of(units);
    match check_plan_joints(&plan, &contracts, 6, &mut 0) {
        Ok(()) => None,
        Err(JointsRefusal::Units(k)) => k.map(|k| Ok((k.earlier, k.later))),
        Err(JointsRefusal::Inside { earlier, later, .. }) => Some(Ok((earlier, later))),
        Err(JointsRefusal::Malformed(why)) => Some(Err(why)),
    }
}

fn sum(devices: &[u64]) -> Vec<EventData> {
    vec![event(devices, true, &[])]
}

/// One line is an order, and so is a wait, over a unit between them too. Two sums that share no
/// device need none, and an event of one launch is not asked.
#[test]
fn sums_in_the_plans_order_pass() {
    assert_eq!(
        said(vec![(0, &[], sum(&[1, 2])), (0, &[], sum(&[1, 2]))]),
        None
    );
    assert_eq!(
        said(vec![(0, &[], sum(&[1, 2])), (5, &[0], sum(&[1, 2]))]),
        None
    );
    let between = vec![
        (0, &[][..], sum(&[1, 2])),
        (3, &[0][..], vec![event(&[4], false, &[])]),
        (5, &[1], sum(&[2, 1])),
    ];
    assert_eq!(said(between), None);
    assert_eq!(
        said(vec![(0, &[], sum(&[1, 2])), (5, &[], sum(&[3, 4]))]),
        None
    );
    assert_eq!(
        said(vec![
            (0, &[], sum(&[1, 2])),
            (5, &[], vec![event(&[1], false, &[])])
        ]),
        None
    );
}

/// **PLANTED: a sum on a second line without a wait** is refused, by the two units; one shared
/// device is enough, and so are several launches on it without a communicator.
#[test]
fn a_sum_in_no_order_is_refused() {
    assert_eq!(
        said(vec![(0, &[], sum(&[1, 2])), (5, &[], sum(&[1, 2]))]),
        Some(Ok((0, 1)))
    );
    assert_eq!(
        said(vec![
            (0, &[], sum(&[1, 2])),
            (0, &[], sum(&[3, 4])),
            (5, &[], sum(&[4, 5]))
        ]),
        Some(Ok((1, 2)))
    );
    assert_eq!(
        said(vec![
            (0, &[], sum(&[1, 2])),
            (5, &[], vec![event(&[1, 1], false, &[])])
        ]),
        Some(Ok((0, 1)))
    );
}

/// **PLANTED: two sums of one kernel**, of which the later one does not name the earlier.
#[test]
fn two_sums_of_one_kernel_name_each_other() {
    let both = |preds: &[u64]| {
        vec![
            event(&[1, 2], true, &[]),
            event(&[1], false, &[0]),
            event(&[2, 1], true, preds),
        ]
    };
    assert_eq!(said(vec![(0, &[], both(&[0, 1]))]), None);
    assert_eq!(said(vec![(0, &[], both(&[1]))]), Some(Ok((0, 2))));
}

/// A launch on a device that the deployment does not have, and a unit that waits for a later one,
/// are no plan.
#[test]
fn a_plan_that_is_none_is_refused() {
    assert_eq!(
        said(vec![(0, &[], sum(&[1, 6]))]),
        Some(Err(
            "a launch names a device that the deployment does not have"
        ))
    );
    assert_eq!(
        said(vec![(0, &[1], sum(&[1, 2])), (0, &[], sum(&[1, 2]))]),
        Some(Err("a unit waits for a later unit"))
    );
}

/// What the rule says of a deployment of that one plan, as a start says it.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
fn ruled(units: Vec<(u64, &[u64], Vec<EventData>)>) -> Result<(), Refusal> {
    let (plan, contracts) = plan_of(units);
    let padding = PaddingSpecData {
        pad: None,
        padded: vec![],
    };
    let device = || DeviceData {
        node: 0,
        kind: DeviceKindData::Host,
        ordinal: 0,
    };
    let d = DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: (0..6).map(|_| device()).collect(),
        reference_graph: GraphData {
            nodes: vec![],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            padding,
        },
        cert: vec![],
        contracts,
        plans: vec![plan],
    };
    check_joints_ordered(&d, &mut 0)
}

/// **PLANTED, as a start meets them**: each refusal says its cause, the later unit, and what
/// clashes (the plan, the two units and the device; or the plan and the two events).
#[test]
fn a_refusal_names_its_cause() {
    let refused = |cause, unit, values| {
        let site = Site {
            plan: Some(0),
            unit: Some(UnitIx(unit)),
            ..Site::none()
        };
        Refusal::Failed {
            rule: Rule::Contract,
            cause,
            site,
            values,
        }
    };
    assert_eq!(
        ruled(vec![(0, &[], sum(&[1, 2])), (5, &[0], sum(&[1, 2]))]),
        Ok(())
    );
    let apart = ruled(vec![(0, &[], sum(&[1, 2])), (5, &[], sum(&[2, 3]))]);
    assert_eq!(apart, Err(refused(CAUSE_JOINTS, 1, vec![0, 0, 1, 2])));
    let both = vec![event(&[1, 2], true, &[]), event(&[2, 1], true, &[])];
    assert_eq!(
        ruled(vec![(0, &[], both)]),
        Err(refused(CAUSE_JOINTS_INSIDE, 0, vec![0, 0, 1]))
    );
}
