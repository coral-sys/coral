//! Integer facts across plans (`check_entries_carried`): a deployment whose every plan passes on
//! every integer entry fact of every plan passes; a plan that leaves one out is refused with the
//! plan that needs it and the one that lacks it; facts are compared exactly, so the same fact on
//! swapped buffer ids is no match.
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_verifier::int_carry::*;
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

/// `T[i] <= c` for `i < 4`, `T` the u32 table in buffer `b`.
fn fact(b: u64, c: i64) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(4)],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(c),
            words: vec![(
                -1,
                WordData {
                    buffer: BufferIx(b),
                    index: dim(0),
                    kind: WordKindData::U32,
                },
            )],
        },
    }
}

fn plan(entry: Vec<AssertData>, exit: Vec<AssertData>) -> PlanData {
    PlanData {
        units: vec![],
        streams: 1,
        entry,
        exit,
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
    check_entries_carried(d, &mut steps)
}

/// Refused at plan `q1`'s entry fact `x`, which plan `q2` lacks.
fn not_carried(q1: u64, x: i64, q2: i64) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(q1),
        unit: None,
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause: CAUSE_NOT_CARRIED,
        site,
        values: vec![x, q2],
    })
}

#[test]
fn every_plan_passes_on_every_entry_fact() {
    // Two plans, each needing the other's fact at entry and passing on both at exit.
    let both = || vec![fact(0, 10), fact(1, 20)];
    let d = deployment(vec![
        plan(vec![fact(0, 10)], both()),
        plan(vec![fact(1, 20)], both()),
    ]);
    assert_eq!(check(&d), Ok(()));
}

#[test]
fn a_plan_that_leaves_one_fact_out_is_refused() {
    // Plan 1 needs T1 <= 20 at entry, and plan 1 itself does not pass it on.
    let d = deployment(vec![
        plan(vec![fact(0, 10)], vec![fact(0, 10), fact(1, 20)]),
        plan(vec![fact(1, 20)], vec![fact(0, 10)]),
    ]);
    assert_eq!(check(&d), not_carried(1, 0, 1));
}

#[test]
fn the_same_fact_on_swapped_buffer_ids_is_no_match() {
    // Plan 1 passes on the facts with buffers 0 and 1 swapped: not the same fact.
    let d = deployment(vec![
        plan(vec![fact(0, 10)], vec![fact(0, 10), fact(1, 20)]),
        plan(vec![fact(1, 20)], vec![fact(1, 10), fact(0, 20)]),
    ]);
    assert_eq!(check(&d), not_carried(0, 0, 1));
}

/// A fact about a stored value.
fn stored() -> AssertData {
    let view = ViewData {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        cells: vec![],
        write_units: vec![],
        codec: 0,
        lane: lin(0),
    };
    let target = TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: AffineData {
            linear: lin(0),
            words: vec![],
        },
        index: AffineData {
            linear: lin(0),
            words: vec![],
        },
        element: AffineData {
            linear: lin(0),
            words: vec![],
        },
        pin: None,
    };
    AssertData::Stores { view, target }
}

#[test]
fn a_stores_entry_fact_is_not_this_checks() {
    let d = deployment(vec![plan(vec![stored()], vec![])]);
    assert_eq!(check(&d), Ok(()));
}

/// **Facts of stored values are passed over, and not each held against every fact of a plan**: a
/// plan has thousands of them and a few integer facts. The integer facts among them are found, and
/// one that is missing there is refused.
#[test]
fn a_stored_value_is_looked_for_in_no_plan() {
    const STORED: u64 = 1_000;
    let among = |facts: Vec<AssertData>| {
        let many = (0..STORED).map(|_| stored());
        many.chain(facts).collect::<Vec<_>>()
    };
    let both = || vec![fact(0, 10), fact(1, 20)];
    let d = deployment(vec![
        plan(among(vec![fact(0, 10)]), among(both())),
        plan(among(vec![fact(1, 20)]), among(both())),
    ]);
    let mut steps = 0u64;
    assert_eq!(check_entries_carried(&d, &mut steps), Ok(()));
    // Two integer facts, each looked for in two plans.
    assert!(steps < 5 * STORED, "{steps} steps");
    let d = deployment(vec![
        plan(among(vec![fact(0, 10)]), among(both())),
        plan(among(vec![fact(1, 20)]), among(vec![fact(0, 10)])),
    ]);
    assert_eq!(check(&d), not_carried(1, STORED as i64, 1));
}
