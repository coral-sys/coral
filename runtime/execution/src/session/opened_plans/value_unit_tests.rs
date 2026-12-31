//! Tests with a plan that computes an auxiliary input and leaves it in a unit: which parameter
//! names the unit, also if that parameter has a single value or another stands before it, and which
//! kind the value is.
use super::super::outputs::check_outputs;
use super::super::{open_makes, OpenRefusal};
use super::{kind_made, unit_of};
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::record_params::{
    ParamFault, ParamNames, InvocationParams,
};
use coral_graph_ir::data::{GraphData, PaddingSpecData, NodeIdData};
use coral_plan_ir::data::{
    AffineData, AssertData, CellData, DeploymentData, FrameData, LinearData, PlanData, PolicyData,
    TargetData, VarData, ViewData,
};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_plan_ir::plugin::links::Links;

/// The parameters for the record's batch tokens, for something else, and for the unit.
const ROWS: u64 = 0;
const OTHER: u64 = 1;
const UNIT: u64 = 2;

fn linear(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn term(constant: i64, terms: Vec<(i64, VarData)>) -> AffineData {
    AffineData {
        linear: linear(constant, terms),
        words: vec![],
    }
}

/// The value of the record's step `item`, under key group `group`, in the cell whose offset ends
/// with parameter `unit`.
fn left(unit: u64, group: i64) -> AssertData {
    let offset = term(
        0,
        vec![(4, VarData::Dim(2)), (1024, VarData::Param(ParamIx(unit)))],
    );
    let view = ViewData {
        rank: 3,
        bounds: vec![linear(1, vec![]), linear(1, vec![]), linear(256, vec![])],
        guards: vec![],
        cells: vec![CellData {
            buffer: BufferIx(0),
            offset,
            width: 4,
        }],
        write_units: vec![],
        codec: 0,
        lane: linear(0, vec![]),
    };
    let target = TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: term(group, vec![]),
        index: term(0, vec![(1, VarData::Dim(0))]),
        element: term(0, vec![(1, VarData::Dim(2))]),
        pin: None,
    };
    AssertData::Stores { view, target }
}

/// The group of a batch token's key.
const ROW: i64 = -2;

fn plan(params: Vec<(i64, i64)>, exit: Vec<AssertData>) -> DeploymentData {
    let frame = FrameData {
        params,
        allocs: vec![],
        buffers: vec![],
    };
    let hist = PaddingSpecData {
        pad: None,
        padded: vec![],
    };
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
            padding: hist,
        },
        cert: vec![],
        contracts: vec![],
        plans: vec![PlanData {
            units: vec![],
            streams: 1,
            entry: vec![],
            exit,
            exit_srcs: vec![],
            frame,
            captured: None,
            hints: vec![],
        }],
    }
}

#[test]
fn the_facts_name_the_unit() {
    assert_eq!(
        unit_of(
            &plan(
                vec![(1, 1), (0, 9), (0, 78)],
                vec![left(UNIT, ROW), left(UNIT, ROW)]
            ),
            0
        ),
        Ok(UNIT)
    );
}

#[test]
fn a_unit_with_one_value_is_named_too() {
    assert_eq!(
        unit_of(
            &plan(vec![(1, 1), (5, 5), (3, 3)], vec![left(UNIT, ROW)]),
            0
        ),
        Ok(UNIT)
    );
}

#[test]
fn a_parameter_before_it_is_not_taken_for_it() {
    assert_eq!(
        unit_of(
            &plan(vec![(1, 1), (0, 78), (0, 78)], vec![left(UNIT, ROW)]),
            0
        ),
        Ok(UNIT)
    );
}

#[test]
fn two_units_and_none_are_refused() {
    let params = || vec![(1, 1), (0, 78), (0, 78)];
    assert_eq!(
        unit_of(&plan(params(), vec![left(UNIT, ROW), left(OTHER, ROW)]), 0),
        Err(Some(1))
    );
    assert_eq!(unit_of(&plan(params(), vec![]), 0), Err(None));
    // A fact under another key does not describe the value of the record's own step.
    assert_eq!(unit_of(&plan(params(), vec![left(UNIT, -1)]), 0), Err(None));
    assert_eq!(
        unit_of(&plan(params(), vec![left(7, ROW)]), 0),
        Err(Some(0))
    );
}

/// The parameters of a plan that computes values: its batch tokens, and the unit.
fn names(buffer_part: u64) -> ParamNames {
    ParamNames {
        steps: ROWS,
        picks: u64::MAX,
        batched_requests: u64::MAX,
        input: u64::MAX,
        back: u64::MAX,
        buffer_part,
        prev: u64::MAX,
        per_gpu_counts: (u64::MAX, 0),
        each: 0,
    }
}

#[test]
fn the_plan_with_many_units_opens() {
    assert!(InvocationParams::open(
        &[(1, 1), (5, 5), (0, 78)],
        names(UNIT),
        InvocationKind::TakesValue
    )
    .is_ok());
    // A parameter with several values and no name is refused, as in every plan.
    let unnamed = InvocationParams::open(
        &[(1, 1), (0, 9), (0, 78)],
        names(UNIT),
        InvocationKind::TakesValue,
    );
    assert_eq!(unnamed.err(), Some(ParamFault::Unnamed(OTHER)));
    // The records of batch tokens have no such parameter.
    let rows = InvocationParams::open(
        &[(1, 1), (5, 5), (0, 78)],
        names(UNIT),
        InvocationKind::Tokens,
    );
    assert_eq!(rows.err(), Some(ParamFault::Unnamed(UNIT)));
}

/// The fact by which a plan of batch tokens reads values of kind `kind`, of node `node`: from a
/// unit that an older record wrote.
fn read(kind: i64, node: u64) -> AssertData {
    let mut fact = left(UNIT, -5 - kind);
    if let AssertData::Stores { target, .. } = &mut fact {
        target.node.base = NodeIx(node);
    }
    fact
}

/// Plan 0 leaves `exit`; plan 1 reads values of kind 0 at node 0, and plan 2 values of kind 1 at
/// node 1.
fn with_readers(exit: Vec<AssertData>) -> DeploymentData {
    let mut d = plan(vec![(1, 1), (1, 1), (0, 78)], exit);
    for kind in 0..2 {
        let mut reader = plan(vec![(1, 1), (1, 1), (0, 78)], vec![]).plans.remove(0);
        reader.entry.push(read(kind as i64, kind));
        d.plans.push(reader);
    }
    d
}

/// The unit's value, computed by node `node`.
fn of_node(node: u64) -> AssertData {
    let mut fact = left(UNIT, ROW);
    if let AssertData::Stores { target, .. } = &mut fact {
        target.node.base = NodeIx(node);
    }
    fact
}

#[test]
fn a_plan_for_values_makes_those_of_one_kind() {
    let made = |exit| kind_made(&with_readers(exit), 0, InvocationKind::TakesValue);
    assert_eq!(made(vec![of_node(0)]), Ok(Some(0)));
    assert_eq!(made(vec![of_node(1), of_node(1)]), Ok(Some(1)));
    // Values of both kinds: refused at the second fact.
    assert_eq!(made(vec![of_node(0), of_node(1)]), Err(Some(1)));
    // The value of a node that no plan reads: the session would note a unit that nobody filled.
    assert_eq!(made(vec![of_node(2)]), Err(None));
}

#[test]
fn a_plan_for_anything_else_makes_none() {
    let made = |exit| kind_made(&with_readers(exit), 0, InvocationKind::Tokens);
    assert_eq!(made(vec![of_node(2)]), Ok(None));
    assert_eq!(made(vec![]), Ok(None));
    // A plan of batch tokens that also leaves a value: nobody would note the unit that it writes.
    assert_eq!(made(vec![of_node(1)]), Err(None));
}

/// **What verified startup answers for such a plan, with the reason and the plan's number.** The
/// plan verifier refuses a false fact of a plan before the engine sees it, so no complete server
/// reaches these refusals.
#[test]
fn a_plan_for_values_keeps_no_output_and_says_which_kind_it_makes() {
    let values = InvocationKind::TakesValue;
    let open = |exit, kind, keeps| open_makes(&with_readers(exit), 0, kind, keeps);
    assert_eq!(open(vec![of_node(0)], values, false), Ok(Some(0)));
    // Such a plan gives no output, so the next record would wait for one that nobody left.
    assert_eq!(
        open(vec![of_node(0)], values, true),
        Err(OpenRefusal::ValuePlanKeepsOutputs { plan: 0 })
    );
    let two = Err(OpenRefusal::ValueMade {
        plan: 0,
        fact: Some(1),
    });
    assert_eq!(open(vec![of_node(0), of_node(1)], values, false), two);
    // Batch tokens may keep their outputs, and make no value.
    assert_eq!(open(vec![], InvocationKind::Tokens, true), Ok(None));
    let made = Err(OpenRefusal::ValueMade {
        plan: 0,
        fact: None,
    });
    assert_eq!(open(vec![of_node(1)], InvocationKind::Tokens, true), made);
}

/// A step rule whose output is node `output`.
fn rule(output: u64) -> Links {
    Links {
        across: 0,
        within: 0,
        kept: vec![],
        input_edge: 0,
        input_node: NodeIx(9),
        input_first: true,
        input_stage: 0,
        first_stage: 0,
        stage: 0,
        fed: true,
        feed: None,
        output: NodeIx(output),
        leaves: vec![],
        load_edge: 1,
        load_stage: 1,
        aux_input_kinds: vec![],
    }
}

/// **A record that computes values delivers no output**: a fact of its plan about the rule's output
/// is refused, while a plan of batch tokens may have the same fact.
#[test]
fn a_plan_for_values_states_no_output_of_the_rule() {
    let mut d = plan(vec![(1, 1), (1, 1), (0, 78)], vec![of_node(1), of_node(0)]);
    d.reference_graph.lens = vec![256, 256];
    let check = |d: &DeploymentData, kind, output| {
        check_outputs(d, &rule(output), 0, kind, &None, u64::MAX)
    };
    let refused = |fact| Err(OpenRefusal::ValuePlanStatesOutput { plan: 0, fact });
    assert_eq!(check(&d, InvocationKind::TakesValue, 0), refused(1));
    assert_eq!(check(&d, InvocationKind::TakesValue, 1), refused(0));
    // A plan of batch tokens may state it, but must state how many there are, and this fact does
    // not.
    assert_eq!(
        check(&d, InvocationKind::Tokens, 1),
        Err(OpenRefusal::OutputRows { plan: 0, fact: 0 })
    );
    // A value is not an output of the rule.
    d.plans[0].exit.truncate(1);
    assert_eq!(check(&d, InvocationKind::TakesValue, 0), Ok(()));
}
