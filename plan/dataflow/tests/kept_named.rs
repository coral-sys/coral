//! Facts about values in a page pool (`check_kept_named`): each finds a row by its request and page
//! and names it by request and position. A fact is over position 0, element 1, batched request 2,
//! page 3 and row in page 4; a table of eight pages a request finds the cells.
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_plan_ir::each_part::Sequential;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_dataflow::kept_named::*;
use coral_plan_ir::refusal::*;
use coral_spec::model::value::WordKindData;

const POOL: u64 = 0;
const TABLE: u64 = 1;
const STAGED: u64 = 3;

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

/// `lens[row] - 1 - position`.
fn below_length() -> AffineData {
    let len = WordData {
        buffer: BufferIx(STAGED),
        index: lin(64, vec![(1, VarData::Dim(2))]),
        kind: WordKindData::I32,
    };
    AffineData {
        linear: lin(-1, vec![(-1, VarData::Dim(0))]),
        words: vec![(1, len)],
    }
}

/// `sign * (position - 16 page - row in page) >= 0`.
fn in_page(sign: i64) -> AffineData {
    plain(lin(
        0,
        vec![
            (sign, VarData::Dim(0)),
            (-16 * sign, VarData::Dim(3)),
            (-sign, VarData::Dim(4)),
        ],
    ))
}

/// The value in the pool, its step named by batched request and position.
fn kept() -> (ViewData, TargetData) {
    let page = WordData {
        buffer: BufferIx(TABLE),
        index: lin(0, vec![(8, VarData::Dim(2)), (1, VarData::Dim(3))]),
        kind: WordKindData::I32,
    };
    let offset = AffineData {
        linear: lin(0, vec![(256, VarData::Dim(4)), (2, VarData::Dim(1))]),
        words: vec![(4096, page)],
    };
    let view = ViewData {
        rank: 5,
        bounds: vec![
            lin(128, vec![]),
            lin(128, vec![]),
            lin(0, vec![(1, VarData::Param(ParamIx(2)))]),
            lin(8, vec![]),
            lin(16, vec![]),
        ],
        guards: vec![below_length(), in_page(1), in_page(-1)],
        cells: vec![CellData {
            buffer: BufferIx(POOL),
            offset,
            width: 2,
        }],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    };
    let target = TargetData {
        node: NodeIdData {
            base: NodeIx(7),
            sub: 0,
        },
        group: plain(lin(0, vec![(1, VarData::Dim(2))])),
        index: plain(lin(0, vec![(1, VarData::Dim(0))])),
        element: plain(lin(0, vec![(1, VarData::Dim(1))])),
        pin: None,
    };
    (view, target)
}

/// The value with a change.
fn with(change: impl Fn(&mut ViewData, &mut TargetData)) -> AssertData {
    let (mut view, mut target) = kept();
    change(&mut view, &mut target);
    AssertData::Stores { view, target }
}

/// The value as it is.
fn same() -> AssertData {
    with(|_, _| ())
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

/// Plan 0 has entry fact `entry` and exit facts `exit`; plan 1 reads and states the value as it is.
fn check(entry: AssertData, exit: Vec<AssertData>) -> Result<(), Refusal> {
    beside(entry, exit, same())
}

/// The same, where plan 1 reads and states `other`.
fn beside(entry: AssertData, exit: Vec<AssertData>, other: AssertData) -> Result<(), Refusal> {
    of(
        vec![
            plan(vec![entry], exit),
            plan(vec![other.clone()], vec![other]),
        ],
        &mut 0,
    )
}

/// The check of these plans, and its steps.
fn of(plans: Vec<PlanData>, steps: &mut u64) -> Result<(), Refusal> {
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
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        },
        cert: vec![],
        contracts: vec![],
        plans,
    };
    check_kept_named(&d, &Sequential, steps)
}

fn refused(plan: u64, cause: &'static str, values: Vec<i64>) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(plan),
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

#[test]
fn a_row_named_by_request_and_position_passes() {
    assert_eq!(check(same(), vec![same()]), Ok(()));
}

#[test]
fn an_entry_without_the_position_in_its_page_is_refused() {
    let form = refused(0, CAUSE_PAGE_FORM, vec![0]);
    // Row 3 of the next page is taken for the position too.
    assert_eq!(
        check(with(|v, _| drop(v.guards.remove(1))), vec![same()]),
        form
    );
    assert_eq!(
        check(with(|v, _| drop(v.guards.remove(2))), vec![same()]),
        form
    );
    assert_eq!(
        check(
            with(|v, _| v.guards[1].linear.terms[1].0 = -8),
            vec![same()]
        ),
        form
    );
}

#[test]
fn a_page_of_another_row_is_refused() {
    let form = refused(0, CAUSE_PAGE_FORM, vec![0]);
    let other =
        |d: u64| with(move |v, _| v.cells[0].offset.words[0].1.index.terms[0].1 = VarData::Dim(d));
    assert_eq!(check(other(4), vec![same()]), form);
    let next = with(|v, _| v.cells[0].offset.words[0].1.index.constant = 1);
    assert_eq!(check(next, vec![same()]), form);
}

#[test]
fn a_length_that_counts_another_coordinate_is_refused() {
    let other = with(|v, _| v.guards[0].linear.terms[0].1 = VarData::Dim(4));
    assert_eq!(
        check(other, vec![same()]),
        refused(0, CAUSE_PAGE_FORM, vec![0])
    );
}

#[test]
fn an_element_that_reads_the_batched_request_is_refused() {
    let other = with(|_, t| t.element.linear.terms[0].1 = VarData::Dim(2));
    assert_eq!(
        check(other, vec![same()]),
        refused(0, CAUSE_PAGE_FORM, vec![0])
    );
}

#[test]
fn an_entry_that_names_the_next_position_is_refused() {
    let other = with(|_, t| t.index.linear.constant = 1);
    assert_eq!(
        check(other, vec![same()]),
        refused(0, CAUSE_POSITION_KEY, vec![0])
    );
}

#[test]
fn an_exit_that_names_another_request_is_refused() {
    let first = with(|_, t| t.group.linear.terms.clear());
    assert_eq!(
        check(same(), vec![first]),
        refused(0, CAUSE_POSITION_KEY, vec![0, 0, 0])
    );
}

#[test]
fn a_plan_that_does_not_state_the_value_is_refused() {
    assert_eq!(
        check(same(), vec![]),
        refused(0, CAUSE_PAGED_LEFT, vec![0, 0])
    );
}

#[test]
fn a_plan_without_paged_values_need_not_state_them() {
    let flat = with(|v, _| v.cells[0].offset.words.clear());
    assert_eq!(check(flat, vec![]), Ok(()));
}

/// The value kept once in `n` positions: coordinate 0 counts the cached positions, and each is
/// named by the last position that it stands for.
fn once_in(n: i64) -> AssertData {
    with(|v, t| {
        v.guards[0].linear = lin(-n, vec![(-n, VarData::Dim(0))]);
        t.index = plain(lin(n - 1, vec![(n, VarData::Dim(0))]));
    })
}

/// `once_in(4)` with its key changed.
fn keyed(key: LinearData) -> AssertData {
    let mut a = once_in(4);
    if let AssertData::Stores { target, .. } = &mut a {
        target.index = plain(key);
    }
    a
}

#[test]
fn a_row_kept_once_in_n_positions_passes() {
    // A row a position is n = 1: one plan's facts say it so, the other's are the plain ones.
    assert_eq!(beside(once_in(1), vec![same()], same()), Ok(()));
    for n in [1, 2, 4, 128] {
        assert_eq!(beside(once_in(n), vec![once_in(n)], once_in(n)), Ok(()));
    }
}

#[test]
fn a_packed_row_taken_for_another_position_is_refused() {
    let by = |c, k| keyed(lin(c, vec![(k, VarData::Dim(0))]));
    // The first position of the row, the one before the last, the next row's first, rows counted
    // backwards, and one key for all rows.
    for (c, k) in [(0, 4), (2, 4), (4, 4), (-5, -4), (-1, 0)] {
        assert_eq!(
            beside(by(c, k), vec![once_in(4)], once_in(4)),
            refused(0, CAUSE_POSITION_KEY, vec![0])
        );
        assert_eq!(
            beside(once_in(4), vec![by(c, k)], once_in(4)),
            refused(0, CAUSE_POSITION_KEY, vec![0, 0, 0])
        );
    }
    // The row's own number is the key of a row a position, so the exit fact is what differs.
    assert_eq!(
        beside(by(0, 1), vec![once_in(4)], once_in(4)),
        refused(0, CAUSE_POSITION_KEY, vec![0, 0, 0])
    );
}

#[test]
fn a_packed_row_left_under_the_positions_of_another_layer_is_refused() {
    // Whole facts of another cadence, each right by itself: in the plan's own exit, and in the
    // other plan's.
    assert_eq!(
        beside(once_in(4), vec![once_in(128)], once_in(4)),
        refused(0, CAUSE_POSITION_KEY, vec![0, 0, 0])
    );
    assert_eq!(
        beside(once_in(4), vec![once_in(4)], once_in(128)),
        refused(0, CAUSE_POSITION_KEY, vec![0, 1, 0])
    );
    assert_eq!(
        check(once_in(4), vec![once_in(4)]),
        refused(0, CAUSE_POSITION_KEY, vec![0, 1, 0])
    );
}

/// The value of another layer: its rows lie `k` bytes further in the page.
fn layer(k: i64) -> AssertData {
    with(move |v, _| v.cells[0].offset.linear.constant = k)
}

/// A plan that reads and states these values.
fn keeps(values: &[AssertData]) -> PlanData {
    plan(values.to_vec(), values.to_vec())
}

#[test]
fn plans_that_keep_the_same_values_in_another_order_pass() {
    let (a, b, c) = (layer(0), layer(2), layer(4));
    let plans = vec![keeps(&[a.clone(), b.clone(), c.clone()]), keeps(&[c, a, b])];
    assert_eq!(of(plans, &mut 0), Ok(()));
}

#[test]
fn a_value_that_an_earlier_plan_did_not_keep_is_held_against_every_plan() {
    let (a, b) = (layer(0), layer(2));
    // Plan 1 alone reads the second value: plan 0 does not state it.
    let plans = vec![keeps(std::slice::from_ref(&a)), keeps(&[a.clone(), b])];
    assert_eq!(of(plans, &mut 0), refused(1, CAUSE_PAGED_LEFT, vec![1, 0]));
}

#[test]
fn a_judged_value_named_by_other_positions_is_refused() {
    // The same cells: only the entry of plan 1 names the row by 128 positions.
    let plans = vec![
        keeps(&[once_in(4)]),
        plan(vec![once_in(128)], vec![once_in(4)]),
    ];
    assert_eq!(
        of(plans, &mut 0),
        refused(1, CAUSE_POSITION_KEY, vec![0, 0, 0])
    );
}

#[test]
fn the_cost_is_straight_in_the_plans() {
    let steps = |n: usize| {
        let mut steps = 0;
        let plans = (0..n).map(|_| keeps(&[layer(0), layer(2)])).collect();
        assert_eq!(of(plans, &mut steps), Ok(()));
        steps
    };
    assert_eq!(steps(300) - steps(200), steps(200) - steps(100));
}
