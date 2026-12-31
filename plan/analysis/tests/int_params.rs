//! Parameters of integer entry facts (`check_entry_params_fixed`): every parameter an integer entry
//! fact names, in a bound, a guard, its conclusion or value, a word's index or a stride term, and
//! in either family of an `Apart`, must be one value alike in every plan. A parameter whose range
//! is wider than one value, or one value that differs between plans, is refused with the plan and
//! the fact.
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_analysis::int_params::*;
use coral_plan_ir::refusal::*;
use coral_spec::model::value::WordKindData;

fn lin(c: i64) -> LinearData {
    LinearData {
        constant: c,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn dim(k: u64) -> LinearData {
    LinearData {
        constant: 0,
        terms: vec![(1, VarData::Dim(k))],
        stride_terms: vec![],
    }
}

/// Parameter `p` as a term.
fn param(p: u64) -> LinearData {
    LinearData {
        constant: 0,
        terms: vec![(1, VarData::Param(ParamIx(p)))],
        stride_terms: vec![],
    }
}

/// Parameter `p` only in a stride term (dimension 0's stride).
fn stride(p: u64) -> LinearData {
    LinearData {
        constant: 0,
        terms: vec![],
        stride_terms: vec![(0, p)],
    }
}

fn affine(l: LinearData) -> AffineData {
    AffineData {
        linear: l,
        words: vec![],
    }
}

/// `T[i] <= c` for `i < bound`, `T` the u32 table in buffer 0, its word read at `index`.
fn fact(bound: LinearData, index: LinearData) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![bound],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(10),
            words: vec![(
                -1,
                WordData {
                    buffer: BufferIx(0),
                    index,
                    kind: WordKindData::U32,
                },
            )],
        },
    }
}

/// An `Apart` fact whose right family's value is `right`.
fn apart(right: LinearData) -> AssertData {
    let family = |value: LinearData| FamilyData {
        rank: 1,
        bounds: vec![lin(4)],
        guards: vec![],
        value: affine(value),
    };
    AssertData::Apart {
        left: family(dim(0)),
        right: family(right),
    }
}

fn plan(entry: Vec<AssertData>, params: Vec<(i64, i64)>) -> PlanData {
    PlanData {
        units: vec![],
        streams: 1,
        entry,
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params,
            allocs: vec![],
            buffers: vec![],
        },
        captured: None,
        hints: vec![],
    }
}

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
        contracts: vec![],
        plans,
    }
}

fn check(d: &DeploymentData) -> Result<(), Refusal> {
    let mut steps = 0u64;
    check_entry_params_fixed(d, &mut steps)
}

/// Refused at plan `q`'s entry fact `x`.
fn not_fixed(q: u64, x: i64) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(q),
        unit: None,
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause: CAUSE_PARAM_NOT_FIXED,
        site,
        values: vec![x],
    })
}

/// Two plans with the same entry fact, parameter 1's range in each as given (parameter 0 is a live
/// count).
fn two_plans(a: AssertData, r0: (i64, i64), r1: (i64, i64)) -> DeploymentData {
    deployment(vec![
        plan(vec![a.clone()], vec![(1, 64), r0]),
        plan(vec![a], vec![(1, 64), r1]),
    ])
}

#[test]
fn a_parameter_fixed_alike_in_every_plan_passes() {
    assert_eq!(
        check(&two_plans(fact(param(1), dim(0)), (4, 4), (4, 4))),
        Ok(())
    );
}

#[test]
fn a_parameter_with_a_range_is_refused() {
    // Control (a): plan 1 lets parameter 1 range over 4..=8. Its twin with one value passes (the
    // test above).
    assert_eq!(
        check(&two_plans(fact(param(1), dim(0)), (4, 4), (4, 8))),
        not_fixed(0, 0)
    );
}

#[test]
fn one_value_that_differs_between_plans_is_refused() {
    assert_eq!(
        check(&two_plans(fact(param(1), dim(0)), (4, 4), (5, 5))),
        not_fixed(0, 0)
    );
}

#[test]
fn a_parameter_only_in_a_stride_term_is_refused() {
    // Control (b): the fact names parameter 1 only as a stride, inside a word's index.
    assert_eq!(
        check(&two_plans(fact(lin(4), stride(1)), (4, 8), (4, 8))),
        not_fixed(0, 0)
    );
    assert_eq!(
        check(&two_plans(fact(lin(4), stride(1)), (4, 4), (4, 4))),
        Ok(())
    );
}

#[test]
fn a_parameter_in_either_family_of_an_apart_is_checked() {
    assert_eq!(
        check(&two_plans(apart(param(1)), (4, 4), (4, 8))),
        not_fixed(0, 0)
    );
    assert_eq!(check(&two_plans(apart(param(1)), (4, 4), (4, 4))), Ok(()));
}

#[test]
fn a_live_count_in_an_entry_fact_is_refused() {
    // Parameter 0 ranges over 1..=64 in every plan: a fact naming it is not carried across records.
    let d = deployment(vec![plan(
        vec![fact(lin(4), dim(0)), fact(param(0), dim(0))],
        vec![(1, 64)],
    )]);
    assert_eq!(check(&d), not_fixed(0, 1));
}

#[test]
fn a_parameter_no_plan_declares_is_refused() {
    assert_eq!(
        check(&deployment(vec![plan(
            vec![fact(param(3), dim(0))],
            vec![(4, 4)]
        )])),
        not_fixed(0, 0)
    );
}
