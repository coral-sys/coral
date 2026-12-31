//! Rule::InputBounds: a plan whose indices are in range passes, each out-of-range value is refused
//! with its own cause, site and values, and the check's step count grows in proportion to the plan.
use coral_plan_ir::bounds::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::plugin::Plugins;
use coral_plan_ir::refusal::*;
use coral_plan_verifier::verify::*;

mod common;
use common::model_of;

/// A library that links nothing.
type NoOps = Plugins<(), (), (), ()>;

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

fn unit(contract: u64, stream: u64) -> UnitData {
    UnitData {
        contract: ContractIx(contract),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(0),
            item_index: aff(0),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(stream),
        waits: vec![],
        int_srcs: vec![],
    }
}

/// A plan of `n` units on two streams, `n` parameters, one allocation of `n` tiles and `n` one-tile
/// buffers, captured with every parameter fixed.
fn plan(n: u64) -> PlanData {
    PlanData {
        units: (0..n).map(|u| unit(0, u % 2)).collect(),
        streams: 2,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: (0..n).map(|p| (0, p as i64)).collect(),
            allocs: vec![AllocData {
                device: 0,
                tiles: (0..n).map(|_| lin(64)).collect(),
            }],
            buffers: (0..n)
                .map(|b| BufferData {
                    alloc: 0,
                    first: b,
                    count: 1,
                })
                .collect(),
        },
        captured: Some((0..n).map(ParamIx).collect()),
        hints: vec![],
    }
}

fn deployment(p: PlanData) -> DeploymentData {
    DeploymentData {
        policy: PolicyData {
            ops: vec![RegisteredSpec {
                id: String::new(),
                attributes: vec![],
            }],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![],
        reference_graph: GraphData {
            nodes: vec![NodeData {
                op: 0,
                inputs: vec![],
            }],
            kinds: vec![OpKindData::ClientInput],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![1],
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        },
        cert: vec![],
        contracts: vec![contract()],
        plans: vec![p],
    }
}

fn site(plan: u64, unit: Option<(u64, u64)>, buffer: Option<u64>) -> Site {
    Site {
        plan: Some(plan),
        unit: unit.map(|(u, _)| UnitIx(u)),
        contract: unit.map(|(_, c)| ContractIx(c)),
        buffer: buffer.map(BufferIx),
        port: None,
        node: None,
    }
}

/// The whole refusal `check_input_bounds` gives `d`, if it refuses.
fn refusal(d: &DeploymentData) -> Option<Refusal> {
    let mut steps = 0;
    check_input_bounds(d, &mut steps).err()
}

fn failed(cause: &'static str, site: Site, values: Vec<i64>) -> Option<Refusal> {
    Some(Refusal::Failed {
        rule: Rule::InputBounds,
        cause,
        site,
        values,
    })
}

#[test]
fn a_plan_in_range_passes_and_verify_plan_goes_on_to_the_next_check() {
    let d = deployment(plan(4));
    let mut steps = 0;
    assert_eq!(check_input_bounds(&d, &mut steps), Ok(()));
    let model = model_of(deployment(plan(4)));
    let r = verify_plan::<NoOps>(&model, &d).map(|_| ());
    assert!(
        !matches!(
            r,
            Err(Refusal::Failed {
                rule: Rule::InputBounds,
                ..
            })
        ),
        "{r:?}"
    );
}

/// `verify_plan` runs Rule::InputBounds before every check but Rule::Model.
#[test]
fn verify_plan_refuses_out_of_range_input_first() {
    let mut p = plan(2);
    p.units[0] = unit(9, 0);
    let d = deployment(p);
    let model = model_of(deployment(plan(2)));
    assert_eq!(
        verify_plan::<NoOps>(&model, &d).err(),
        failed(CAUSE_NO_CONTRACT, site(0, Some((0, 9)), None), vec![9, 1])
    );
}

#[test]
fn a_plan_with_no_unit_is_refused() {
    let mut p = plan(2);
    p.units = vec![];
    assert_eq!(
        refusal(&deployment(p)),
        failed(CAUSE_NO_UNITS, site(0, None, None), vec![0, 0])
    );
}

#[test]
fn a_short_length_table_is_refused() {
    let mut d = deployment(plan(2));
    d.reference_graph.lens = vec![];
    assert_eq!(refusal(&d), failed(CAUSE_LENS, Site::none(), vec![0, 1]));
}

#[test]
fn a_unit_past_the_contracts_is_refused() {
    let mut p = plan(3);
    p.units[2] = unit(5, 0);
    assert_eq!(
        refusal(&deployment(p)),
        failed(CAUSE_NO_CONTRACT, site(0, Some((2, 5)), None), vec![5, 1])
    );
}

#[test]
fn a_unit_past_the_streams_is_refused() {
    let mut p = plan(3);
    p.units[1] = unit(0, 2);
    assert_eq!(
        refusal(&deployment(p)),
        failed(CAUSE_NO_STREAM, site(0, Some((1, 0)), None), vec![2, 2])
    );
}

/// Control: a plan with more streams than the cap (64) is refused, with its count and the cap.
#[test]
fn a_plan_with_more_streams_than_the_cap_is_refused() {
    let mut p = plan(3);
    p.streams = 65;
    assert_eq!(
        refusal(&deployment(p)),
        failed(CAUSE_TOO_MANY_STREAMS, site(0, None, None), vec![65, 64])
    );
}

#[test]
fn an_empty_parameter_range_is_refused() {
    // Negative control; the planted control `mut-plan-bounds-empty-range` removes this refusal from
    // check_params.
    let mut p = plan(3);
    p.frame.params[1] = (4, 3);
    assert_eq!(
        refusal(&deployment(p)),
        failed(CAUSE_EMPTY_PARAM, site(0, None, None), vec![4, 3])
    );
}

#[test]
fn a_buffer_past_the_allocations_is_refused() {
    let mut p = plan(3);
    p.frame.buffers[2].alloc = 1;
    assert_eq!(
        refusal(&deployment(p)),
        failed(CAUSE_NO_ALLOC, site(0, None, Some(2)), vec![1, 1])
    );
}

#[test]
fn a_buffer_whose_last_tile_overflows_is_refused() {
    let mut p = plan(3);
    p.frame.buffers[0] = BufferData {
        alloc: 0,
        first: u64::MAX,
        count: 1,
    };
    assert_eq!(
        refusal(&deployment(p)),
        failed(CAUSE_TILES_OVERFLOW, site(0, None, Some(0)), vec![-1, 1])
    );
}

#[test]
fn a_buffer_past_its_allocations_tiles_is_refused() {
    let mut p = plan(3);
    p.frame.buffers[1] = BufferData {
        alloc: 0,
        first: 2,
        count: 2,
    };
    assert_eq!(
        refusal(&deployment(p)),
        failed(CAUSE_PAST_TILES, site(0, None, Some(1)), vec![4, 3])
    );
}

#[test]
fn a_captured_parameter_past_the_frame_is_refused() {
    let mut p = plan(3);
    p.captured = Some(vec![ParamIx(0), ParamIx(3)]);
    assert_eq!(
        refusal(&deployment(p)),
        failed(CAUSE_CAPTURE_NO_PARAM, site(0, None, None), vec![3, 3])
    );
}

#[test]
fn a_captured_parameter_listed_twice_is_refused() {
    let mut p = plan(3);
    p.captured = Some(vec![ParamIx(2), ParamIx(0), ParamIx(2)]);
    assert_eq!(
        refusal(&deployment(p)),
        failed(CAUSE_CAPTURE_TWICE, site(0, None, None), vec![2, 0])
    );
}

#[test]
fn an_uncaptured_plan_needs_no_parameter_list() {
    let mut p = plan(3);
    p.captured = None;
    let mut steps = 0;
    assert_eq!(check_input_bounds(&deployment(p), &mut steps), Ok(()));
}

/// The check visits each unit, parameter, buffer and captured entry once, plus the plan and (for
/// the captured list's marks) each parameter again: `5n + 1` steps for `plan(n)`.
#[test]
fn the_step_count_is_linear_in_the_plan() {
    for n in [1u64, 10, 100, 1000] {
        let mut steps = 0;
        assert_eq!(check_input_bounds(&deployment(plan(n)), &mut steps), Ok(()));
        assert_eq!(steps, 5 * n + 1, "plan({n})");
    }
}
