//! What a plan that copies back finds in the host's memory, a plan that copies out left there
//! (`check_copies_whole`). Plan 0 copies back a page of 16 rows: a value of 4 numbers a row, and
//! after each of its rows one of 2 in the same piece, and a third value in a piece of its own. Plan
//! 1 copies out two such pages. Each test takes one thing away, or puts it elsewhere.
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
#![allow(clippy::panic, reason = "a test fails by panicking")]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_dataflow::restore_params::restore_params;
use coral_plan_dataflow::host_copies::{
    check_copies_whole, copies_meet_x, names_page_x, page_pairs, CAUSE_COPY_PART,
};

/// The parameters of plan 0, and of plan 1 for its page `i`: the batched request, the first
/// position of each page, the place of each on the card.
const ROW: u64 = 0;
const FIRST: u64 = 1;
const DEVICE_UNIT: u64 = 4;
/// Rows of a page, and the bytes of a piece.
const ROWS: i64 = 16;
const PIECE: i64 = 256;

fn number(c: i64) -> LinearData {
    LinearData {
        constant: c,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn sum(terms: Vec<(i64, VarData)>) -> AffineData {
    AffineData {
        linear: LinearData {
            constant: 0,
            terms,
            stride_terms: vec![],
        },
        words: vec![],
    }
}

fn param(k: i64, p: u64) -> (i64, VarData) {
    (k, VarData::Param(ParamIx(p)))
}

/// A value of a piece: its node, its place among the page's pieces, where row 0 starts there, and
/// its numbers a row.
#[derive(Clone, Copy)]
struct Value(u64, u64, i64, i64);

/// The page's values.
const VALUES: [Value; 3] = [Value(1, 0, 0, 4), Value(2, 0, 8, 2), Value(3, 1, 0, 8)];

/// The fact about `v` of page `page`, in buffer `buffer`. `out`: the term of the page's place on
/// the card, and its opposite.
fn host_fact(v: Value, page: u64, buffer: u64, rows: i64, out: bool) -> AssertData {
    let mut place = vec![(16, VarData::Dim(0)), (2, VarData::Dim(2))];
    if out {
        place.extend([
            param(PIECE, DEVICE_UNIT + page),
            param(-PIECE, DEVICE_UNIT + page),
        ]);
    }
    let mut offset = sum(place);
    offset.linear.constant = v.2;
    let view = ViewData {
        rank: 3,
        bounds: vec![number(rows), number(1), number(v.3)],
        guards: vec![],
        cells: vec![CellData {
            buffer: BufferIx(buffer),
            offset,
            width: 2,
        }],
        write_units: vec![],
        codec: 0,
        lane: number(0),
    };
    let target = TargetData {
        node: NodeIdData {
            base: NodeIx(v.0),
            sub: 0,
        },
        group: sum(vec![param(1, ROW)]),
        index: sum(vec![param(1, FIRST + page), (1, VarData::Dim(0))]),
        element: sum(vec![(1, VarData::Dim(2))]),
        pin: None,
    };
    AssertData::Stores { view, target }
}

/// A plan whose four buffers are pieces of the host's memory.
fn plan(entry: Vec<AssertData>, exit: Vec<AssertData>) -> PlanData {
    PlanData {
        units: vec![],
        streams: 1,
        entry,
        exit,
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![(0, 31); 8],
            allocs: (0..4)
                .map(|_| AllocData {
                    device: 0,
                    tiles: vec![number(PIECE)],
                })
                .collect(),
            buffers: (0..4)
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

/// Plan 0 restores a page of `rows` rows, plan 1 takes two out.
fn both(rows: i64) -> DeploymentData {
    let back = VALUES
        .iter()
        .map(|v| host_fact(*v, 0, v.1, rows, false))
        .collect();
    let out = (0..2)
        .flat_map(|page| {
            VALUES
                .iter()
                .map(move |v| host_fact(*v, page, 2 * page + v.1, rows, true))
        })
        .collect();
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
            DeviceData {
                node: 0,
                kind: DeviceKindData::Device {
                    backend: "cpu".into(),
                },
                ordinal: 0,
            },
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
        contracts: vec![],
        plans: vec![plan(back, vec![]), plan(vec![], out)],
    }
}

/// The view and the name of the fact.
fn of(a: &mut AssertData) -> (&mut ViewData, &mut TargetData) {
    match a {
        AssertData::Stores { view, target } => (view, target),
        _ => panic!("no stored value"),
    }
}

/// Refused: the plan back, and the plan out with the entry fact that has no partner.
fn refused(d: &DeploymentData, fact: Option<i64>, what: &str) {
    match check_copies_whole(d, &mut 0) {
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause,
            site,
            values,
        }) => {
            assert_eq!(
                (cause, site.plan, values.first()),
                (CAUSE_COPY_PART, Some(0), Some(&1)),
                "{what}"
            );
            assert_eq!(values.get(1).copied(), fact, "{what}");
        }
        r => panic!("{what}: {r:?}"),
    }
}

/// A page, and a state, which has one row.
const UNITS: [i64; 2] = [ROWS, 1];

#[test]
fn a_whole_page_and_a_whole_state_pass() {
    for rows in UNITS {
        assert_eq!(check_copies_whole(&both(rows), &mut 0), Ok(()));
        // The facts of a page may stand in any order.
        let mut d = both(rows);
        d.plans[1].exit.reverse();
        assert_eq!(check_copies_whole(&d, &mut 0), Ok(()));
    }
}

/// **A plan out that leaves a value out is refused**, though it is true of itself: the plan back
/// finds a value there that nobody left.
#[test]
fn a_copy_out_without_a_part_is_refused() {
    for rows in UNITS {
        for (out, fact) in [(2, 2), (0, 0), (5, 2)] {
            let mut d = both(rows);
            d.plans[1].exit.remove(out);
            refused(&d, Some(fact), "a value left out");
        }
    }
}

#[test]
fn a_value_at_another_place_is_refused() {
    type Change = fn(&mut ViewData, &mut TargetData);
    let changes: [(&str, Change); 10] = [
        ("a row further in the piece", |v, _| {
            v.cells[0].offset.linear.constant += 16
        }),
        ("rows of another length", |v, _| {
            v.cells[0].offset.linear.terms[0].0 = 8
        }),
        ("a place that moves with the page", |v, _| {
            v.cells[0].offset.linear.terms.truncate(3)
        }),
        ("two numbers that do not cancel", |v, _| {
            v.cells[0].offset.linear.terms[3] = param(-PIECE, DEVICE_UNIT + 1)
        }),
        ("fewer numbers a row", |v, _| v.bounds[2].constant = 2),
        ("one coordinate more", |v, _| {
            v.rank = 4;
            v.bounds.push(number(1));
        }),
        ("another format", |v, _| v.codec = 1),
        ("a guard", |v, _| v.guards.push(sum(vec![]))),
        ("the numbers one on", |_, t| t.element.linear.constant = 1),
        ("another value", |_, t| t.node.base = NodeIx(9)),
    ];
    for (what, change) in changes {
        let mut d = both(ROWS);
        let (v, t) = of(&mut d.plans[1].exit[0]);
        change(v, t);
        refused(&d, Some(0), what);
    }
    // A name of another form: its order counts too.
    let mut d = both(ROWS);
    of(&mut d.plans[1].exit[0]).1.index.linear.terms.reverse();
    refused(&d, None, "another name");
}

/// The pieces of the one plan are those of the other: two values in one buffer there lie in one
/// here, and a piece is as long.
#[test]
fn another_piece_is_refused() {
    // The second value of the first piece in the buffer of the other piece.
    let mut d = both(ROWS);
    of(&mut d.plans[1].exit[1]).0.cells[0].buffer = BufferIx(1);
    refused(&d, Some(1), "a piece in two");
    // Two pieces in one buffer.
    let mut d = both(ROWS);
    of(&mut d.plans[1].exit[2]).0.cells[0].buffer = BufferIx(0);
    refused(&d, Some(2), "two pieces in one");
    let mut d = both(ROWS);
    d.plans[1].frame.allocs[1].tiles[0].constant = 2 * PIECE;
    refused(&d, Some(2), "a longer piece");
}

/// What a plan back reads lies in its piece: a value that both plans say a row further on ends
/// after it.
#[test]
fn a_value_beside_its_piece_is_refused() {
    let mut d = both(ROWS);
    for p in &mut d.plans {
        for a in p.entry.iter_mut().chain(&mut p.exit) {
            of(a).0.cells[0].offset.linear.constant += 16;
        }
    }
    refused(&d, Some(0), "beside the piece");
}

/// A plan out of another store has no value in common with the plan back, and one that runs steps
/// says nothing by a number.
#[test]
fn a_plan_of_another_store_is_not_asked() {
    let mut d = both(ROWS);
    for a in &mut d.plans[1].exit {
        of(a).1.node.base.0 += 10;
    }
    assert_eq!(check_copies_whole(&d, &mut 0), Ok(()));
    // Values on the card are not the host's.
    let mut d = both(ROWS);
    for a in &mut d.plans[1].frame.allocs {
        a.device = 1;
    }
    d.plans[1].exit.remove(0);
    assert_eq!(check_copies_whole(&d, &mut 0), Ok(()));
}

/// Which plan out goes with a plan back: one of its store, and of the pages that it says.
#[test]
fn a_restore_plan_meets_the_offload_plan_of_its_store() {
    let d = both(ROWS);
    assert!(copies_meet_x(&d, 0, 1, &mut 0) && !copies_meet_x(&d, 1, 0, &mut 0));
    let pages = [
        (ROW, FIRST),
        (ROW, FIRST + 1),
        (ROW, FIRST + 2),
        (FIRST, FIRST),
    ];
    assert_eq!(
        pages.map(|n| names_page_x(&d, 1, n, &mut 0)),
        [true, true, false, false]
    );
    assert!(!names_page_x(&d, 0, pages[0], &mut 0));
}

/// **Which buffer goes with which, page by page**: the plan back has the two pieces of its page in
/// buffers 0 and 1, the plan out those of its second page in 2 and 3.
#[test]
fn the_pieces_of_a_page_are_paired() {
    let mut d = both(ROWS);
    let pairs = |d: &DeploymentData, page| page_pairs(d, 0, 1, (ROW, FIRST + page), &mut 0);
    assert_eq!(
        (pairs(&d, 0), pairs(&d, 1)),
        (Some(vec![(0, 0), (1, 1)]), Some(vec![(0, 2), (1, 3)]))
    );
    // A page that it does not take, and one without a value.
    assert_eq!(pairs(&d, 2), None);
    d.plans[1].exit.remove(4);
    assert_eq!((pairs(&d, 0).is_some(), pairs(&d, 1)), (true, None));
}

/// **A place that no record of the plan out has is refused**: the last page's stands after its
/// parameters.
#[test]
fn a_number_that_the_plan_out_has_not_is_refused() {
    let mut d = both(ROWS);
    d.plans[1].frame.params.truncate(DEVICE_UNIT as usize + 1);
    refused(&d, Some(0), "one parameter less");
    d.plans[1].frame.params.push((0, 31));
    assert_eq!(check_copies_whole(&d, &mut 0), Ok(()));
}

/// The page as the plan back leaves it on the card, at the place that the record's number says.
fn device_fact(v: Value) -> AssertData {
    let mut a = host_fact(v, 0, 2, ROWS, false);
    of(&mut a).0.cells[0]
        .offset
        .linear
        .terms
        .push(param(PIECE, DEVICE_UNIT));
    a
}

/// `both`, with what plan 0 leaves on the card.
fn restore_params_after(change: impl Fn(&mut DeploymentData)) -> Option<[u64; 3]> {
    let mut d = both(ROWS);
    d.plans[0].exit = VALUES.map(device_fact).to_vec();
    change(&mut d);
    restore_params(&d, 0, &mut 0).map(|k| [k.device_unit, k.row, k.first])
}

/// **A plan back has three numbers, by which each of its facts goes**: one that goes by others, or
/// none on one of the two sides, and it has none.
#[test]
fn a_restore_plan_has_three_params() {
    assert_eq!(
        restore_params_after(|_| ()),
        Some([DEVICE_UNIT, ROW, FIRST])
    );
    // It finds a page on the card, and it leaves one that no number places.
    assert_eq!(
        restore_params_after(|d| d.plans[0].entry.push(device_fact(VALUES[0]))),
        None
    );
    assert_eq!(
        restore_params_after(|d| d.plans[0]
            .exit
            .push(host_fact(VALUES[0], 0, 0, ROWS, false))),
        None
    );
    let last = VALUES.len() - 1;
    assert_eq!(
        restore_params_after(|d| of(&mut d.plans[0].entry[last]).1.index =
            sum(vec![param(1, FIRST + 1), (1, VarData::Dim(0))])),
        None
    );
    assert_eq!(
        restore_params_after(|d| of(&mut d.plans[0].exit[last]).1.index =
            sum(vec![param(1, FIRST + 1), (1, VarData::Dim(0))])),
        None
    );
    assert_eq!(
        restore_params_after(
            |d| of(&mut d.plans[0].exit[last]).1.group = sum(vec![param(1, FIRST)])
        ),
        None
    );
    assert_eq!(
        restore_params_after(|d| of(&mut d.plans[0].exit[last]).0.cells[0]
            .offset
            .linear
            .terms[2] = param(PIECE, DEVICE_UNIT + 1)),
        None
    );
    assert_eq!(restore_params_after(|d| d.plans[0].entry.clear()), None);
    assert_eq!(restore_params_after(|d| d.plans[0].exit.clear()), None);
    // The plan out finds nothing in the host's memory.
    assert!(restore_params(&both(ROWS), 1, &mut 0).is_none());
}
