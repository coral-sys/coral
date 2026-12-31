//! Values that last from the load on (`check_kept_whole`, `check_load_states`). Plan 0 serves: it
//! reads a weight on the device. Plan 1 loads it. Each control changes one part of an exit fact, or
//! of what the entry fact names, and is refused for that part.
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::each_part::Sequential;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_dataflow::kept_whole::*;
use coral_spec::model::value::WordKindData;

/// Buffers: the weight on the device, and its file in host memory.
const WEIGHT: u64 = 0;
const FILE: u64 = 1;
/// The bytes of each.
const BYTES: i64 = 64;
/// The plans.
const SERVE: u64 = 0;
const LOAD: usize = 1;
/// Two parameters: `ONE` is 1 in every plan, `MANY` is 1 or 2 in plan 0.
const ONE: u64 = 0;
const MANY: u64 = 1;

fn lin(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

fn plain(l: LinearData) -> AffineData {
    AffineData {
        linear: l,
        words: vec![],
    }
}

fn param(p: u64) -> LinearData {
    lin(0, vec![(1, VarData::Param(ParamIx(p)))])
}

/// Buffer `b` holds the weight, node 1: a row of 16 numbers of 4 bytes, under the load step's name.
fn weight(b: u64) -> AssertData {
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: plain(lin(0, vec![(4, VarData::Dim(1))])),
        width: 4,
    };
    AssertData::Stores {
        view: ViewData {
            rank: 2,
            bounds: vec![lin(1, vec![]), lin(16, vec![])],
            guards: vec![plain(lin(15, vec![(-1, VarData::Dim(1))]))],
            cells: vec![cell()],
            write_units: vec![],
            codec: 0,
            lane: lin(0, vec![]),
        },
        target: TargetData {
            node: NodeIdData {
                base: NodeIx(1),
                sub: 0,
            },
            group: plain(lin(-1, vec![])),
            index: plain(lin(0, vec![])),
            element: plain(lin(0, vec![(1, VarData::Dim(1))])),
            pin: None,
        },
    }
}

/// The weight on the device, after `change`.
fn changed(change: impl Fn(&mut ViewData, &mut TargetData)) -> AssertData {
    let mut a = weight(WEIGHT);
    if let AssertData::Stores { view, target } = &mut a {
        change(view, target);
    }
    a
}

fn plan(entry: Vec<AssertData>, exit: Vec<AssertData>) -> PlanData {
    let alloc = |device| AllocData {
        device,
        tiles: vec![lin(BYTES, vec![])],
    };
    PlanData {
        units: vec![],
        streams: 1,
        entry,
        exit,
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![(1, 1), (1, 1)],
            allocs: vec![alloc(1), alloc(0)],
            buffers: (0..2)
                .map(|alloc| BufferData {
                    alloc,
                    first: 0,
                    count: 1,
                })
                .collect(),
        },
        captured: None,
        hints: vec![],
    }
}

/// Plan 0 has these entry and exit facts; plan 1 reads the weight's file and leaves `loaded`.
fn deployment(entry: AssertData, exit: Vec<AssertData>, loaded: Vec<AssertData>) -> DeploymentData {
    let mut serve = plan(vec![entry], exit);
    serve.frame.params[MANY as usize] = (1, 2);
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        // Row 0 is the host.
        devices: vec![
            DeviceData {
                node: 0,
                kind: DeviceKindData::Host,
                ordinal: 0,
            },
            DeviceData {
                node: 0,
                kind: DeviceKindData::Device {
                    backend: "cpu".into(),
                },
                ordinal: 0,
            },
        ],
        reference_graph: GraphData {
            nodes: vec![
                NodeData {
                    op: 0,
                    inputs: vec![],
                },
                NodeData {
                    op: 1,
                    inputs: vec![],
                },
            ],
            kinds: vec![OpKindData::ClientInput, OpKindData::Weight],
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
        plans: vec![serve, plan(vec![weight(FILE)], loaded)],
    }
}

/// What `check_kept_whole` says where the entry fact is the weight, plan 0 leaves `exit` and plan 1
/// loads the weight whole.
fn leaves(exit: Vec<AssertData>) -> Result<(), Refusal> {
    check_kept_whole(
        &deployment(weight(WEIGHT), exit, vec![weight(WEIGHT)]),
        &Sequential,
        &mut 0,
    )
}

fn refused(cause: &'static str, plan: Option<u64>, values: Vec<i64>) -> Result<(), Refusal> {
    let site = Site {
        plan,
        unit: None,
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site,
        values,
    })
}

/// Plan 0 states the weight, or says nothing of it (then `kept_stated` asks it to leave the buffer
/// alone).
#[test]
fn a_weight_stated_whole_or_not_at_all_passes() {
    assert_eq!(leaves(vec![weight(WEIGHT)]), Ok(()));
    assert_eq!(leaves(vec![]), Ok(()));
}

#[test]
fn a_smaller_box_other_guards_or_another_name_is_refused() {
    let not_whole = || refused(CAUSE_NOT_WHOLE, Some(SERVE), vec![0, SERVE as i64]);
    let changes: [(&str, AssertData); 6] = [
        ("a smaller box", changed(|v, _| v.bounds[1].constant = 15)),
        (
            "a coordinate more",
            changed(|v, _| (v.rank, _) = (3, v.bounds.push(lin(1, vec![])))),
        ),
        (
            "another guard",
            changed(|v, _| v.guards[0].linear.constant = 14),
        ),
        (
            "a guard more",
            changed(|v, _| v.guards.push(plain(lin(7, vec![(-1, VarData::Dim(1))])))),
        ),
        (
            "another key group",
            changed(|_, t| t.group.linear.constant = -2),
        ),
        (
            "another key index",
            changed(|_, t| t.index.linear.constant = 1),
        ),
    ];
    for (what, fact) in changes {
        assert_eq!(leaves(vec![fact]), not_whole(), "{what}");
    }
}

/// Two exit facts in the same cells: one that says all is enough, in either order.
#[test]
fn one_whole_fact_beside_a_smaller_one_passes() {
    let small = || changed(|v, _| v.bounds[1].constant = 15);
    assert_eq!(leaves(vec![small(), weight(WEIGHT)]), Ok(()));
    assert_eq!(leaves(vec![weight(WEIGHT), small()]), Ok(()));
}

/// The plan that loads is held to the same.
#[test]
fn the_plan_that_loads_must_state_it_whole_too() {
    let short = changed(|v, _| v.bounds[1].constant = 15);
    let d = deployment(weight(WEIGHT), vec![weight(WEIGHT)], vec![short]);
    assert_eq!(
        check_kept_whole(&d, &Sequential, &mut 0),
        refused(CAUSE_NOT_WHOLE, Some(SERVE), vec![0, LOAD as i64])
    );
}

/// The last of 17 numbers of 4 bytes lies past the buffer's 64.
#[test]
fn a_view_past_its_buffer_is_refused() {
    let long = || changed(|v, _| (v.bounds[1].constant, v.guards) = (17, vec![]));
    let d = deployment(long(), vec![long()], vec![long()]);
    assert_eq!(
        check_kept_whole(&d, &Sequential, &mut 0),
        refused(CAUSE_PAST_BUFFER, Some(SERVE), vec![0])
    );
}

/// Plan 1 has plan 0's fact word for word, so what the plans state of it is asked once. Where the
/// fact differs, or plan 1's own buffer is shorter, plan 1 is asked for itself.
#[test]
fn a_fact_that_the_plan_before_has_too_is_judged_in_its_own_plan() {
    let twice = |second: AssertData, exit: Vec<AssertData>| {
        let mut d = deployment(weight(WEIGHT), vec![weight(WEIGHT)], exit);
        d.plans[LOAD].entry = vec![second];
        d
    };
    let d = twice(weight(WEIGHT), vec![weight(WEIGHT)]);
    assert_eq!(check_kept_whole(&d, &Sequential, &mut 0), Ok(()));
    let mut short = twice(weight(WEIGHT), vec![weight(WEIGHT)]);
    short.plans[LOAD].frame.allocs[0].tiles[0].constant = BYTES - 1;
    assert_eq!(
        check_kept_whole(&short, &Sequential, &mut 0),
        refused(CAUSE_PAST_BUFFER, Some(LOAD as u64), vec![0])
    );
    let other = twice(
        changed(|v, _| v.bounds[1].constant = 15),
        vec![weight(WEIGHT)],
    );
    assert_eq!(
        check_kept_whole(&other, &Sequential, &mut 0),
        refused(CAUSE_NOT_WHOLE, Some(LOAD as u64), vec![0, SERVE as i64])
    );
}

/// The same where plan 0 has the fact at another place: plan 1's own index is the one that a
/// refusal names.
#[test]
fn a_fact_that_the_plan_before_has_at_another_place_is_judged_in_its_own_plan() {
    let moved = |second: AssertData| {
        let mut d = deployment(weight(FILE), vec![weight(WEIGHT)], vec![weight(WEIGHT)]);
        d.plans[SERVE as usize].entry.push(weight(WEIGHT));
        d.plans[LOAD].entry = vec![second];
        d
    };
    let d = moved(weight(WEIGHT));
    assert_eq!(check_kept_whole(&d, &Sequential, &mut 0), Ok(()));
    let mut short = moved(weight(WEIGHT));
    short.plans[LOAD].frame.allocs[0].tiles[0].constant = BYTES - 1;
    assert_eq!(
        check_kept_whole(&short, &Sequential, &mut 0),
        refused(CAUSE_PAST_BUFFER, Some(LOAD as u64), vec![0])
    );
    let other = moved(changed(|v, _| v.bounds[1].constant = 15));
    assert_eq!(
        check_kept_whole(&other, &Sequential, &mut 0),
        refused(CAUSE_NOT_WHOLE, Some(LOAD as u64), vec![0, SERVE as i64])
    );
}

// ---------------------------------------------------------------- Parameters
/// A bound of one value in every plan says what the number says.
#[test]
fn a_bound_with_one_value_is_that_number() {
    let by_one = || changed(|v, _| v.bounds[0] = param(ONE));
    let d = deployment(by_one(), vec![by_one()], vec![weight(WEIGHT)]);
    assert!(lasting_x(&d, &d.plans[0].entry[0], &mut 0));
    assert_eq!(
        (
            check_kept_whole(&d, &Sequential, &mut 0),
            check_load_states(&d, LOAD, &mut 0)
        ),
        (Ok(()), Ok(()))
    );
    // Where the plan that loads says 2, it says something else.
    let two = changed(|v, _| v.bounds[0] = lin(2, vec![]));
    let d = deployment(by_one(), vec![by_one()], vec![two]);
    assert_eq!(
        check_kept_whole(&d, &Sequential, &mut 0),
        refused(CAUSE_NOT_WHOLE, Some(SERVE), vec![0, LOAD as i64])
    );
}

/// Such a parameter may stand in a guard and in a cell. One that is 1 or 2 in some plan, or that a
/// plan lacks, may stand nowhere: the fact is not one of these, and a count of the facts that name
/// the load step and are none of these shows it.
#[test]
fn a_parameter_lasts_only_with_one_value_in_every_plan() {
    type Place = fn(&mut ViewData, u64);
    let places: [(&str, Place); 3] = [
        ("a bound", |v, p| v.bounds[0] = param(p)),
        ("a guard", |v, p| v.guards.push(plain(param(p)))),
        ("a cell", |v, p| {
            v.cells[0].offset.linear.constant = -4;
            v.cells[0]
                .offset
                .linear
                .terms
                .push((4, VarData::Param(ParamIx(p))));
        }),
    ];
    for (what, place) in places {
        let fact = |p| changed(|v, _| place(v, p));
        let lasts = |d: &DeploymentData, p| lasting_x(d, &fact(p), &mut 0);
        let mut d = deployment(fact(ONE), vec![fact(ONE)], vec![fact(ONE)]);
        assert!(lasts(&d, ONE), "{what}");
        assert_eq!(
            (
                check_kept_whole(&d, &Sequential, &mut 0),
                check_load_states(&d, LOAD, &mut 0)
            ),
            (Ok(()), Ok(())),
            "{what}"
        );
        assert!(!lasts(&d, MANY), "{what}, a parameter of 1 or 2");
        d.plans[LOAD].frame.params.clear();
        assert!(!lasts(&d, ONE), "{what}, a parameter that a plan lacks");
    }
}

/// A word, a stride, a coordinate the view lacks, or a digit of base 0.
#[test]
fn a_fact_that_a_record_may_change_does_not_last() {
    let d = deployment(weight(WEIGHT), vec![], vec![]);
    let word = || {
        (
            1,
            WordData {
                buffer: BufferIx(WEIGHT),
                index: lin(0, vec![]),
                kind: WordKindData::U32,
            },
        )
    };
    let changes: [(&str, AssertData); 6] = [
        (
            "a word in a cell",
            changed(|v, _| v.cells[0].offset.words.push(word())),
        ),
        (
            "a word in a guard",
            changed(|v, _| v.guards[0].words.push(word())),
        ),
        (
            "a stride",
            changed(|v, _| v.bounds[1].stride_terms.push((0, ONE))),
        ),
        (
            "a coordinate the view lacks",
            changed(|_, t| t.element.linear.terms.push((1, VarData::Dim(2)))),
        ),
        (
            "a digit of base 0",
            changed(|v, _| v.lane.terms.push((1, VarData::ItemMod(0)))),
        ),
        (
            "a step of the request",
            changed(|_, t| t.index.linear.terms.push((1, VarData::Dim(0)))),
        ),
    ];
    for (what, fact) in changes {
        assert!(!lasting_x(&d, &fact, &mut 0), "{what}");
    }
    assert!(lasting_x(&d, &weight(WEIGHT), &mut 0));
}

// ---------------------------------------------------------------- The plan that loads
/// Every plan may leave a weight alone, and then only the plan that loads can have put it there.
#[test]
fn a_load_plan_that_lacks_a_weight_is_refused() {
    let honest = deployment(weight(WEIGHT), vec![], vec![weight(WEIGHT)]);
    assert_eq!(check_load_states(&honest, LOAD, &mut 0), Ok(()));
    let none = deployment(weight(WEIGHT), vec![], vec![]);
    assert_eq!(check_kept_whole(&none, &Sequential, &mut 0), Ok(()));
    assert_eq!(
        check_load_states(&none, LOAD, &mut 0),
        refused(CAUSE_NOT_LOADED, Some(SERVE), vec![0, LOAD as i64])
    );
}

/// Its own weight's file is not asked of it, and a number that no plan has is refused.
#[test]
fn the_file_is_not_asked_and_the_plan_must_exist() {
    let d = deployment(weight(WEIGHT), vec![], vec![weight(WEIGHT)]);
    let file = &d.plans[LOAD].entry[0];
    assert!(lasting_x(&d, file, &mut 0));
    assert_eq!(off_host_at(&d, LOAD, file, &mut 0), Some(false));
    assert_eq!(
        check_load_states(&d, 2, &mut 0),
        refused(CAUSE_NO_LOAD_PLAN, None, vec![2])
    );
}

/// The two answers for a caller that Verus does not check: what the verified functions say of a
/// plan that exists, `None` past the last one.
#[test]
fn a_plan_that_does_not_exist_has_no_answer() {
    let d = deployment(weight(WEIGHT), vec![], vec![weight(WEIGHT)]);
    let (served, file) = (&d.plans[SERVE as usize].entry[0], &d.plans[LOAD].entry[0]);
    let off = |q, a| off_host_at(&d, q, a, &mut 0);
    assert_eq!(
        (off(SERVE as usize, served), off(LOAD, file)),
        (Some(true), Some(false))
    );
    let exits = StatedBy::plans(&d, &mut 0).expect("lists refuse nothing");
    let stated = |p| exits.at(p, served, &mut 0);
    assert_eq!(
        (stated(LOAD), stated(SERVE as usize)),
        (Some(HowStated::Whole), Some(HowStated::Not))
    );
    for past in [d.plans.len(), usize::MAX] {
        assert_eq!((off(past, served), stated(past)), (None, None));
    }
}
