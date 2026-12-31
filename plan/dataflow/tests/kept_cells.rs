//! A paged value kept cell by cell across plans (`check_kept_cells`). Two plans read a value of 4
//! elements a row from a pool of pages, 16 rows a page, 8 pages a request, and leave it there.
//! Coordinates: position 0, element 1, batched request 2, page 3, row 4. Each test breaks one
//! thing. Some keep a second, wider value in the same pages.
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_plan_ir::each_part::Sequential;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_dataflow::kept_cells_check::*;
use coral_spec::model::value::WordKindData;

const POOL: u64 = 0;
const TABLE: u64 = 1;
const LENS: u64 = 2;
const STAGED: u64 = 3;

fn lin(c: i64, terms: &[(i64, u64)]) -> LinearData {
    LinearData {
        constant: c,
        terms: terms.iter().map(|(k, d)| (*k, VarData::Dim(*d))).collect(),
        stride_terms: vec![],
    }
}

fn plain(l: LinearData) -> AffineData {
    AffineData {
        linear: l,
        words: vec![],
    }
}

/// Word `at` of batched request 0 in buffer `b`, the next batched request's after it.
fn by_row(b: u64, at: i64) -> WordData {
    WordData {
        buffer: BufferIx(b),
        index: lin(at, &[(1, 2)]),
        kind: WordKindData::I32,
    }
}

/// `lens[row] - 1 - position`.
fn all_rows() -> AffineData {
    AffineData {
        linear: lin(-1, &[(-1, 0)]),
        words: vec![(1, by_row(LENS, 64))],
    }
}

/// The same less the rows that the record adds.
fn old_rows() -> AffineData {
    let words = vec![
        (1, by_row(STAGED, 64)),
        (-1, by_row(STAGED, 129)),
        (1, by_row(STAGED, 128)),
    ];
    AffineData {
        linear: lin(-1, &[(-1, 0)]),
        words,
    }
}

/// The position is row 4 of page 3, one way (`sign` 1) or the other.
fn in_page(sign: i64) -> AffineData {
    plain(lin(0, &[(sign, 0), (-sign * 16, 3), (-sign, 4)]))
}

/// The value in the pool, for the positions that `count` counts.
fn kept(count: AffineData) -> AssertData {
    let page = WordData {
        buffer: BufferIx(TABLE),
        index: lin(0, &[(8, 2), (1, 3)]),
        kind: WordKindData::I32,
    };
    let requests = LinearData {
        constant: 0,
        terms: vec![(1, VarData::Param(ParamIx(2)))],
        stride_terms: vec![],
    };
    let view = ViewData {
        rank: 5,
        bounds: vec![
            lin(128, &[]),
            lin(4, &[]),
            requests,
            lin(8, &[]),
            lin(16, &[]),
        ],
        guards: vec![count, in_page(1), in_page(-1)],
        cells: vec![CellData {
            buffer: BufferIx(POOL),
            offset: AffineData {
                linear: lin(0, &[(8, 4), (2, 1)]),
                words: vec![(128, page)],
            },
            width: 2,
        }],
        write_units: vec![],
        codec: 0,
        lane: lin(0, &[]),
    };
    let target = TargetData {
        node: NodeIdData {
            base: NodeIx(7),
            sub: 0,
        },
        group: plain(lin(0, &[(1, 2)])),
        index: plain(lin(0, &[(1, 0)])),
        element: plain(lin(0, &[(1, 1)])),
        pin: None,
    };
    AssertData::Stores { view, target }
}

fn entry() -> AssertData {
    kept(old_rows())
}

fn exit() -> AssertData {
    kept(all_rows())
}

fn plan(entry: Vec<AssertData>, exit: Vec<AssertData>) -> PlanData {
    let tiles = || {
        vec![LinearData {
            constant: 4096,
            terms: vec![],
            stride_terms: vec![],
        }]
    };
    PlanData {
        units: vec![],
        streams: 1,
        entry,
        exit,
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![],
            allocs: (0..4)
                .map(|_| AllocData {
                    device: 0,
                    tiles: tiles(),
                })
                .collect(),
            buffers: (0..4)
                .map(|a| BufferData {
                    alloc: a,
                    first: 0,
                    count: 1,
                })
                .collect(),
        },
        captured: None,
        hints: vec![],
    }
}

fn check(plans: Vec<PlanData>) -> Result<(), Refusal> {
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
    check_kept_cells(&d, &Sequential, &mut 0)
}

/// Plan 0 reads and leaves the value as it should; plan 1 leaves `exits`.
fn left(exits: Vec<AssertData>) -> Result<(), Refusal> {
    check(vec![
        plan(vec![entry()], vec![exit()]),
        plan(vec![entry()], exits),
    ])
}

/// Both plans read and leave the value with `change` made to every fact about it, so the facts
/// agree with one another.
fn everywhere(change: impl Fn(&mut ViewData, &mut TargetData)) -> Result<(), Refusal> {
    let one = || plan(vec![with(entry(), &change)], vec![with(exit(), &change)]);
    check(vec![one(), one()])
}

fn with(mut a: AssertData, change: impl Fn(&mut ViewData, &mut TargetData)) -> AssertData {
    if let AssertData::Stores { view, target } = &mut a {
        change(view, target);
    }
    a
}

fn refused(cause: &'static str, values: &[i64]) -> Result<(), Refusal> {
    refused_at(0, cause, values)
}

/// Refused for an entry fact of plan `plan`.
fn refused_at(plan: u64, cause: &'static str, values: &[i64]) -> Result<(), Refusal> {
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
        values: values.to_vec(),
    })
}

#[test]
fn whole_cells_under_the_rows_own_names_are_kept() {
    assert_eq!(left(vec![exit()]), Ok(()));
}

#[test]
fn a_plan_that_leaves_the_pool_alone_keeps_it() {
    // As one that loads the weights: no fact about the value, and no write.
    assert_eq!(
        check(vec![
            plan(vec![entry()], vec![exit()]),
            plan(vec![], vec![])
        ]),
        Ok(())
    );
}

#[test]
fn a_place_that_moves_with_the_batched_request_is_refused() {
    // The cell, the lane, the element's term and a word of it.
    let row = || (1, VarData::Dim(2));
    let read = refused(CAUSE_CELLS_READ, &[0]);
    assert_eq!(
        everywhere(|v, _| v.cells[0].offset.linear.terms.push(row())),
        read
    );
    assert_eq!(everywhere(|v, _| v.lane.terms.push(row())), read);
    assert_eq!(everywhere(|_, t| t.element.linear.terms.push(row())), read);
    assert_eq!(
        everywhere(|_, t| t.element.words.push((1, by_row(LENS, 0)))),
        read
    );
}

#[test]
fn an_element_that_moves_with_the_position_is_refused() {
    assert_eq!(
        everywhere(|_, t| t.element.linear.terms.push((1, VarData::Dim(0)))),
        refused(CAUSE_CELLS_READ, &[0])
    );
}

#[test]
fn rows_that_overlap_are_refused() {
    // A row of 4 elements of 2 bytes, every 4 bytes; and 16 rows of 8 bytes in a page of 64.
    let read = refused(CAUSE_CELLS_READ, &[0]);
    assert_eq!(
        everywhere(|v, _| v.cells[0].offset.linear.terms[0].0 = 4),
        read
    );
    assert_eq!(everywhere(|v, _| v.cells[0].offset.words[0].0 = 64), read);
}

#[test]
fn a_box_shorter_than_the_block_table_is_refused() {
    assert_eq!(
        everywhere(|v, _| v.bounds[0] = lin(64, &[])),
        refused(CAUSE_CELLS_READ, &[0])
    );
}

#[test]
fn a_guard_beside_the_three_is_refused() {
    // The positions from 3 on only: at the entry in both plans, then in the exit fact of plan 1.
    let more = || plain(lin(-3, &[(1, 0)]));
    let read = || {
        plan(
            vec![with(entry(), |v, _| v.guards.push(more()))],
            vec![exit()],
        )
    };
    assert_eq!(check(vec![read(), read()]), refused(CAUSE_CELLS_READ, &[0]));
    assert_eq!(
        left(vec![with(exit(), |v, _| v.guards.push(more()))]),
        refused(CAUSE_CELLS_LEFT, &[0, 1, 0])
    );
}

#[test]
fn an_entry_fact_of_other_rows_than_those_before_the_record_is_refused() {
    let read = |change: &dyn Fn(&mut Vec<AffineData>)| {
        let one = || {
            plan(
                vec![with(entry(), |v, _| change(&mut v.guards))],
                vec![exit()],
            )
        };
        assert_eq!(check(vec![one(), one()]), refused(CAUSE_CELLS_READ, &[0]));
    };
    // The rows that the record adds are among them, and nothing stored them yet.
    read(&|g| g[0].words.truncate(1));
    read(&|g| g[0].linear.constant = 0);
    // The start of the row after the next.
    read(&|g| g[0].words[1] = (-1, by_row(STAGED, 130)));
    // No guard on the position; one more that loads a word; one on a coordinate that the box lacks.
    read(&|g| drop(g.remove(0)));
    read(&|g| {
        g.push(AffineData {
            linear: lin(0, &[]),
            words: vec![(1, by_row(STAGED, 256))],
        })
    });
    read(&|g| g.push(plain(lin(0, &[(1, 5)]))));
}

#[test]
fn an_exit_fact_of_fewer_rows_is_refused() {
    let lost = refused(CAUSE_CELLS_LEFT, &[0, 1, 0]);
    // Fewer positions; a fixed number of batched requests; and a length that says nothing of the
    // position, but of the page.
    assert_eq!(
        left(vec![with(exit(), |v, _| v.bounds[0] = lin(64, &[]))]),
        lost
    );
    assert_eq!(
        left(vec![with(exit(), |v, _| v.bounds[2] = lin(4, &[]))]),
        lost
    );
    assert_eq!(
        left(vec![with(exit(), |v, _| v.guards[0].linear.terms =
            vec![(-1, VarData::Dim(3))])]),
        lost
    );
    // A guard that both facts have, whose word may be another one at the earlier record; and one on
    // the batched request.
    assert_eq!(
        left(vec![with(exit(), |v, _| v.guards.push(old_rows()))]),
        lost
    );
    assert_eq!(
        left(vec![with(exit(), |v, _| v
            .guards
            .push(plain(lin(0, &[(1, 2)]))))]),
        lost
    );
}

#[test]
fn an_exit_fact_without_one_of_its_guards_is_refused() {
    // Without a page guard it would say that every row of a page holds the value of each position
    // of the page; without the count, that every page is full.
    for g in [0, 1, 2] {
        let loose = with(exit(), |v, _| {
            v.guards.remove(g);
        });
        assert_eq!(left(vec![loose]), refused(CAUSE_CELLS_LEFT, &[0, 1, 0]));
    }
}

#[test]
fn an_exit_fact_of_the_older_rows_alone_is_refused() {
    // The rows of the record's own steps would be lost.
    assert_eq!(left(vec![entry()]), refused(CAUSE_CELLS_LEFT, &[0, 1, 0]));
}

#[test]
fn an_exit_fact_under_another_name_is_refused() {
    let other = with(exit(), |_, t| t.index = plain(lin(1, &[(1, 0)])));
    assert_eq!(left(vec![other]), refused(CAUSE_CELLS_LEFT, &[0, 1, 0]));
}

#[test]
fn a_value_left_twice_is_refused() {
    assert_eq!(
        left(vec![exit(), exit()]),
        refused(CAUSE_CELLS_LEFT, &[0, 1, 1])
    );
}

#[test]
fn another_buffer_under_the_pools_number_is_refused() {
    // It reads no value itself, so the pair is met from one side alone.
    let mut other = plan(vec![], vec![exit()]);
    other.frame.buffers[POOL as usize].alloc = 3;
    assert_eq!(
        check(vec![plan(vec![entry()], vec![exit()]), other]),
        refused(CAUSE_CELLS_PLAN, &[0, 1])
    );
}

/// Both plans read the value. The check goes plan by plan, so the first pair it meets is the second
/// plan's fact against the first plan.
#[test]
fn another_buffer_is_refused_where_both_plans_read_the_value() {
    let mut other = plan(vec![entry()], vec![exit()]);
    other.frame.buffers[POOL as usize].alloc = 3;
    assert_eq!(
        check(vec![plan(vec![entry()], vec![exit()]), other]),
        refused_at(1, CAUSE_CELLS_PLAN, &[0, 0])
    );
}

/// Both plans read and leave the value, and a second one of node 8 with `change` made to every fact
/// about it: 6 elements a row, after the 128 bytes of the first in a page of 512.
fn beside(change: impl Fn(&mut ViewData, &mut TargetData)) -> Result<(), Refusal> {
    let page = |v: &mut ViewData| v.cells[0].offset.words[0].0 = 512;
    let first = |a| with(a, |v, _| page(v));
    let second = |a| {
        let wide = with(a, |v, t| {
            page(v);
            v.bounds[1] = lin(6, &[]);
            v.cells[0].offset.linear.constant = 128;
            v.cells[0].offset.linear.terms[0].0 = 12;
            t.node.base = NodeIx(8);
        });
        with(wide, &change)
    };
    let one = || {
        plan(
            vec![first(entry()), second(entry())],
            vec![first(exit()), second(exit())],
        )
    };
    check(vec![one(), one()])
}

/// The second value of plan 0 against its first.
fn over() -> Result<(), Refusal> {
    refused(CAUSE_CELLS_PLACE, &[1, 0, 0])
}

#[test]
fn two_widths_in_one_page_are_kept() {
    assert_eq!(beside(|_, _| ()), Ok(()));
}

#[test]
fn two_values_over_one_another_are_refused() {
    // The second starts in the first's last row; in its first byte; and the first's 128 bytes lie
    // inside the second's rows.
    for at in [127, 120, 0] {
        assert_eq!(
            beside(|v, _| v.cells[0].offset.linear.constant = at),
            over()
        );
    }
}

#[test]
fn two_values_at_one_place_with_rows_of_one_width_are_refused() {
    // Their caches are equal, so only the nodes tell them apart.
    let same = |v: &mut ViewData, _: &mut TargetData| {
        v.bounds[1] = lin(4, &[]);
        v.cells[0].offset.linear.constant = 0;
        v.cells[0].offset.linear.terms[0].0 = 8;
    };
    assert_eq!(beside(same), over());
}

/// Rows of 20 bytes in pages of 512: the first value's 8, then the second's, `ne` elements of 2
/// bytes from byte `at` on.
fn in_one_row(at: i64, ne: i64) -> Result<(), Refusal> {
    let first = |a| {
        with(a, |v, _| {
            v.cells[0].offset.words[0].0 = 512;
            v.cells[0].offset.linear.terms[0].0 = 20;
        })
    };
    let second = |a| {
        with(first(a), |v, t| {
            v.bounds[1] = lin(ne, &[]);
            v.cells[0].offset.linear.constant = at;
            t.node.base = NodeIx(8);
        })
    };
    let one = || {
        plan(
            vec![first(entry()), second(entry())],
            vec![first(exit()), second(exit())],
        )
    };
    check(vec![one(), one()])
}

#[test]
fn two_values_side_by_side_in_one_row_are_kept() {
    assert_eq!(in_one_row(8, 6), Ok(()));
}

#[test]
fn two_values_over_one_another_in_one_row_are_refused() {
    // The second starts in the first's last element; and its last element lies in the first's next
    // row.
    assert_eq!(in_one_row(6, 6), over());
    assert_eq!(in_one_row(8, 7), over());
}

#[test]
fn two_values_in_pages_of_two_sizes_are_refused() {
    assert_eq!(beside(|v, _| v.cells[0].offset.words[0].0 = 1024), over());
}

#[test]
fn a_value_that_leaves_its_page_is_refused() {
    // 16 rows of 12 bytes from byte 324 on end at byte 516 of a page of 512; from byte -4 on they
    // start in the page before.
    for at in [324, -4] {
        assert_eq!(
            beside(|v, _| v.cells[0].offset.linear.constant = at),
            refused(CAUSE_CELLS_READ, &[1])
        );
    }
}

#[test]
fn one_value_at_two_places_is_refused() {
    // Plan 1 reads and leaves node 7 at byte 128 of the page, plan 0 at byte 0. The places are
    // apart, but the value is one.
    let moved = |a, at| {
        with(a, |v, _| {
            v.cells[0].offset.words[0].0 = 512;
            v.cells[0].offset.linear.constant = at;
        })
    };
    let one = |at| plan(vec![moved(entry(), at)], vec![moved(exit(), at)]);
    assert_eq!(check(vec![one(0), one(0)]), Ok(()));
    assert_eq!(
        check(vec![one(0), one(128)]),
        refused_at(1, CAUSE_CELLS_PLACE, &[0, 0, 0])
    );
}

#[test]
fn two_values_in_two_buffers_are_kept() {
    // Whether two buffers lie over one another is asked of each event (`check_cache_writes`).
    let to = |a| with(a, |v, _| v.cells[0].buffer = BufferIx(STAGED));
    let second = |a| with(to(a), |_, t| t.node.base = NodeIx(8));
    let one = || plan(vec![entry(), second(entry())], vec![exit(), second(exit())]);
    assert_eq!(check(vec![one(), one()]), Ok(()));
}

// ---------------------------------------------------------------- Pages that have left
/// The word in the lengths' block of a fact that says how many pages of batched request 0 have
/// left.
const LEFT: i64 = 256;

/// `a` for a store that gives old pages back: entry `p` is page `p + first`, and a request may have
/// `positions` positions.
fn slid(a: AssertData, positions: i64) -> AssertData {
    with(a, |v, _| {
        let block = v.guards[0].words[0].1.buffer.0;
        v.bounds[0] = lin(positions, &[]);
        for (g, sign) in v.guards[1..].iter_mut().zip([1, -1]) {
            g.words = vec![(-16 * sign, by_row(block, LEFT))];
        }
    })
}

/// Two plans that read and leave the value of such a store, with a change to each entry and each
/// exit fact.
fn gives_back(
    entries: impl Fn(&mut ViewData, &mut TargetData),
    exits: impl Fn(&mut ViewData, &mut TargetData),
) -> Result<(), Refusal> {
    let one = || {
        plan(
            vec![with(slid(entry(), 1024), &entries)],
            vec![with(slid(exit(), 1024), &exits)],
        )
    };
    check(vec![one(), one()])
}

#[test]
fn whole_cells_are_kept_where_pages_have_left() {
    let as_it_is = |_: &mut ViewData, _: &mut TargetData| ();
    assert_eq!(gives_back(as_it_is, as_it_is), Ok(()));
    // Without the word the box has to be the request's row of the table: position 128 has no entry.
    let every = |v: &mut ViewData, _: &mut TargetData| {
        v.guards[1..].iter_mut().for_each(|g| g.words.clear())
    };
    assert_eq!(gives_back(every, every), refused(CAUSE_CELLS_READ, &[0]));
}

#[test]
fn a_fact_that_counts_other_pages_is_refused_where_pages_have_left() {
    let as_it_is = |_: &mut ViewData, _: &mut TargetData| ();
    let one_more = |v: &mut ViewData, _: &mut TargetData| {
        v.guards[1].linear.constant = -16;
        v.guards[2].linear.constant = 16;
    };
    let next_row =
        |v: &mut ViewData, _: &mut TargetData| v.guards[2].words[0].1.index.constant += 1;
    let third = |v: &mut ViewData, _: &mut TargetData| {
        let g = AffineData {
            linear: lin(-1, &[]),
            words: v.guards[1].words.clone(),
        };
        v.guards.push(g);
    };
    assert_eq!(
        gives_back(one_more, as_it_is),
        refused(CAUSE_CELLS_READ, &[0])
    );
    assert_eq!(
        gives_back(next_row, as_it_is),
        refused(CAUSE_CELLS_READ, &[0])
    );
    assert_eq!(gives_back(third, as_it_is), refused(CAUSE_CELLS_READ, &[0]));
    assert_eq!(
        gives_back(as_it_is, one_more),
        refused(CAUSE_CELLS_LEFT, &[0, 0, 0])
    );
    assert_eq!(
        gives_back(as_it_is, next_row),
        refused(CAUSE_CELLS_LEFT, &[0, 0, 0])
    );
    assert_eq!(
        gives_back(as_it_is, third),
        refused(CAUSE_CELLS_LEFT, &[0, 0, 0])
    );
}

// ---------------------------------------------------------------- A row for each n positions
/// `a` for a value kept once in `n` positions: coordinate 0 counts the cached positions, each
/// counts where its last position does, and is named by it.
fn once_in(n: i64) -> impl Fn(&mut ViewData, &mut TargetData) {
    move |v, t| {
        v.guards[0].linear = lin(-n, &[(-n, 0)]);
        t.index = plain(lin(n - 1, &[(n, 0)]));
    }
}

/// Both plans read and leave the value kept once in 4 positions, with `change` made to each entry
/// and each exit fact.
fn packed(change: impl Fn(&mut ViewData, &mut TargetData)) -> [Result<(), Refusal>; 2] {
    let four = |a| with(a, once_in(4));
    let one = |r, l| plan(vec![r], vec![l]);
    let read = || one(with(four(entry()), &change), four(exit()));
    let left = || one(four(entry()), with(four(exit()), &change));
    [check(vec![read(), read()]), check(vec![left(), left()])]
}

/// Refused at the entry, and at the exit.
fn both_refused() -> [Result<(), Refusal>; 2] {
    [
        refused(CAUSE_CELLS_READ, &[0]),
        refused(CAUSE_CELLS_LEFT, &[0, 0, 0]),
    ]
}

#[test]
fn a_value_kept_once_in_n_positions_is_kept() {
    for n in [1, 2, 4, 128] {
        assert_eq!(everywhere(once_in(n)), Ok(()));
    }
    assert_eq!(packed(|_, _| ()), [Ok(()), Ok(())]);
    // Beside a value with a row a position, in the same pages.
    assert_eq!(beside(once_in(4)), Ok(()));
}

#[test]
fn a_packed_row_taken_for_another_position_is_refused_too() {
    // The first position that the row stands for, the one before the last, and the next row's
    // first.
    for c in [0, 2, 4] {
        assert_eq!(packed(|_, t| t.index.linear.constant = c), both_refused());
    }
}

#[test]
fn one_row_more_than_closed_is_refused() {
    // A row counts from its first, second or third position on; and one row fewer than closed.
    for c in [-1, -2, -3, -5, -8] {
        assert_eq!(
            packed(|v, _| v.guards[0].linear.constant = c),
            both_refused()
        );
    }
}

#[test]
fn a_count_of_another_layers_positions_is_refused() {
    // The rows counted by 128 or 1 and named by 4, and named by 128 and counted by 4.
    for n in [1, 128] {
        assert_eq!(
            packed(|v, _| v.guards[0].linear = lin(-n, &[(-n, 0)])),
            both_refused()
        );
        assert_eq!(
            packed(|_, t| t.index = plain(lin(n - 1, &[(n, 0)]))),
            both_refused()
        );
    }
}

#[test]
fn a_packed_value_is_kept_where_pages_have_left() {
    for n in [4, 128] {
        assert_eq!(gives_back(once_in(n), once_in(n)), Ok(()));
        let one_more = |v: &mut ViewData, t: &mut TargetData| {
            once_in(n)(v, t);
            v.guards[0].linear.constant += 1;
        };
        assert_eq!(
            gives_back(one_more, once_in(n)),
            refused(CAUSE_CELLS_READ, &[0])
        );
        assert_eq!(
            gives_back(once_in(n), one_more),
            refused(CAUSE_CELLS_LEFT, &[0, 0, 0])
        );
    }
}
