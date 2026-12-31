//! Tests of the reindex piece of the value check.
use super::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;

fn hints(hs: Vec<Vec<(i64, u64)>>) -> Vec<MultipliersData> {
    hs.into_iter()
        .map(|pairs| MultipliersData { pairs })
        .collect()
}

fn lin(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

fn aff(c: i64, terms: Vec<(i64, VarData)>) -> AffineData {
    AffineData {
        linear: lin(c, terms),
        words: vec![],
    }
}

use VarData::Dim as D;

#[allow(non_snake_case)]
fn P(p: u64) -> VarData {
    VarData::Param(ParamIx(p))
}

const ALL: u64 = 0;
const OLD: u64 = 1;
const NEW: u64 = 2;

/// One allocation of three tiles (32 START, 32 N, the rest of 64 rows); buffers 'all' (all three),
/// 'old' (tile 0), 'new' (tile 1). START is parameter 0 (0 to 56), N parameter 1 (1 to 8). A fourth
/// buffer is in a second allocation.
fn frame() -> FrameData {
    FrameData {
        params: vec![(0, 56), (1, 8)],
        allocs: vec![
            AllocData {
                device: 0,
                tiles: vec![
                    lin(0, vec![(32, P(0))]),
                    lin(0, vec![(32, P(1))]),
                    lin(2048, vec![(-32, P(0)), (-32, P(1))]),
                ],
            },
            AllocData {
                device: 0,
                tiles: vec![lin(2048, vec![])],
            },
        ],
        buffers: vec![
            BufferData {
                alloc: 0,
                first: 0,
                count: 3,
            },
            BufferData {
                alloc: 0,
                first: 0,
                count: 1,
            },
            BufferData {
                alloc: 0,
                first: 1,
                count: 1,
            },
            BufferData {
                alloc: 1,
                first: 0,
                count: 1,
            },
        ],
    }
}

fn cell(buf: u64, terms: Vec<(i64, VarData)>) -> CellData {
    CellData {
        buffer: BufferIx(buf),
        offset: aff(0, terms),
        width: 4,
    }
}

fn view(rank_bounds: Vec<LinearData>, guards: Vec<AffineData>, c: fn() -> CellData) -> ViewData {
    ViewData {
        rank: rank_bounds.len() as u64,
        bounds: rank_bounds,
        guards,
        cells: vec![c()],
        write_units: vec![c()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// The tiny plan's attention port: `[N, START + t + 1, E]` on 'all', cell `32 j + 4 e`, member
/// `(0, j)`.
fn port(guards: Vec<AffineData>) -> ViewData {
    view(
        vec![
            lin(0, vec![(1, P(1))]),
            lin(1, vec![(1, P(0)), (1, D(0))]),
            lin(8, vec![]),
        ],
        guards,
        || cell(ALL, vec![(32, D(1)), (4, D(2))]),
    )
}

fn member(index: AffineData) -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(5),
            sub: 0,
        },
        group: aff(0, vec![]),
        index,
        element: aff(0, vec![(1, D(2))]),
        pin: None,
    }
}

fn port_target() -> TargetData {
    member(aff(0, vec![(1, D(1))]))
}

fn g_old() -> AffineData {
    aff(-1, vec![(1, P(0)), (-1, D(1))])
}

fn g_new() -> AffineData {
    aff(0, vec![(-1, P(0)), (1, D(1))])
}

/// The row write: `[N, 1, E]` on 'new', cell `32 t + 4 e`, member `(0, START + t)`.
fn write_view() -> ViewData {
    view(
        vec![lin(0, vec![(1, P(1))]), lin(1, vec![]), lin(8, vec![])],
        vec![],
        || cell(NEW, vec![(32, D(0)), (4, D(2))]),
    )
}

fn write_target() -> TargetData {
    member(aff(0, vec![(1, P(0)), (1, D(0))]))
}

/// The earlier rows: `[N, START, E]` on 'old', cell `32 j + 4 e`, member `(0, j)`.
fn entry_view() -> ViewData {
    view(
        vec![
            lin(0, vec![(1, P(1))]),
            lin(0, vec![(1, P(0))]),
            lin(8, vec![]),
        ],
        vec![],
        || cell(OLD, vec![(32, D(1)), (4, D(2))]),
    )
}

fn new_rows(sig0: LinearData, hint1: Vec<(i64, u64)>) -> ReindexData {
    ReindexData {
        sig: vec![sig0, lin(0, vec![]), lin(0, vec![(1, D(2))])],
        hints: hints(vec![
            vec![(1, 6)],
            hint1,
            vec![],
            vec![],
            vec![(1, 4)],
            vec![(1, 5)],
        ]),
    }
}

fn sig0() -> LinearData {
    lin(0, vec![(1, D(1)), (-1, P(0))])
}

fn old_rows() -> ReindexData {
    ReindexData {
        sig: vec![
            lin(0, vec![(1, D(0))]),
            lin(0, vec![(1, D(1))]),
            lin(0, vec![(1, D(2))]),
        ],
        hints: hints(vec![
            vec![(1, 0)],
            vec![(1, 1)],
            vec![(1, 2)],
            vec![(1, 6)],
            vec![(1, 4)],
            vec![(1, 5)],
        ]),
    }
}

#[test]
fn new_rows_from_the_write() {
    let rx = new_rows(sig0(), vec![(1, 3), (1, 1)]);
    assert_eq!(
        check_reindex(
            &port(vec![g_new()]),
            &port_target(),
            &write_view(),
            &write_target(),
            &rx,
            &frame()
        ),
        Ok(())
    );
}

#[test]
fn old_rows_from_the_entry() {
    assert_eq!(
        check_reindex(
            &port(vec![g_old()]),
            &port_target(),
            &entry_view(),
            &port_target(),
            &old_rows(),
            &frame()
        ),
        Ok(())
    );
}

/// Control: the substitution forgets `- START`, so the write's address is 32 START further on.
#[test]
fn wrong_substitution_refused() {
    let rx = new_rows(lin(0, vec![(1, D(1))]), vec![(1, 3), (1, 1)]);
    assert_eq!(
        check_reindex(
            &port(vec![g_new()]),
            &port_target(),
            &write_view(),
            &write_target(),
            &rx,
            &frame()
        ),
        Err(CAUSE_REINDEX_CELLS)
    );
}

/// A slice at a runtime position of a source of 64 rows. Only the ranges say that row START + t is
/// one of them: START is at most `start` and N at most 8.
fn ranged(start: i64, hint: Vec<(i64, u64)>) -> Result<(), &'static str> {
    // The slice: rows t < N, at row START + t of 'all'. The source: rows j < 64, at row j.
    let slice = view(
        vec![lin(0, vec![(1, P(1))]), lin(1, vec![]), lin(8, vec![])],
        vec![],
        || cell(ALL, vec![(32, P(0)), (32, D(0)), (4, D(2))]),
    );
    let source = view(
        vec![lin(64, vec![]), lin(1, vec![]), lin(8, vec![])],
        vec![],
        || cell(ALL, vec![(32, D(0)), (4, D(2))]),
    );
    let row = |terms| member(aff(0, terms));
    let rx = ReindexData {
        sig: vec![
            lin(0, vec![(1, P(0)), (1, D(0))]),
            lin(0, vec![]),
            lin(0, vec![(1, D(2))]),
        ],
        // Facts: 0 and 1 are 0 <= t < N; 6 and 7 are START >= 0 and START <= `start`; 8 and 9 are
        // N >= 1 and N <= 8.
        hints: hints(vec![
            vec![(1, 0), (1, 6)],
            hint,
            vec![],
            vec![],
            vec![(1, 4)],
            vec![(1, 5)],
        ]),
    };
    let (at, by) = (row(vec![(1, P(0)), (1, D(0))]), row(vec![(1, D(0))]));
    let mut f = frame();
    f.params[0].1 = start;
    check_reindex(&slice, &at, &source, &by, &rx, &f)
}

#[test]
fn a_substitution_right_inside_the_ranges_passes() {
    assert_eq!(ranged(56, vec![(1, 1), (1, 7), (1, 9)]), Ok(()));
}

/// Control: START may be 57, so with N = 8 the slice reads row 64, past the source.
#[test]
fn a_range_one_wider_is_refused() {
    assert_eq!(
        ranged(57, vec![(1, 1), (1, 7), (1, 9)]),
        Err(CAUSE_REINDEX_NEEDS)
    );
}

/// Control: without the ranges the hint does not add up, and a fact past the last parameter does
/// not exist.
#[test]
fn a_missing_range_fact_is_refused() {
    assert_eq!(ranged(56, vec![(1, 1), (1, 7)]), Err(CAUSE_REINDEX_NEEDS));
    assert_eq!(
        ranged(56, vec![(1, 1), (1, 7), (1, 9), (0, 10)]),
        Err(CAUSE_REINDEX_NEEDS)
    );
}

/// Control: the hint for `j - START < N` leaves out `t < N`.
#[test]
fn short_hint_refused() {
    let rx = new_rows(sig0(), vec![(1, 3)]);
    assert_eq!(
        check_reindex(
            &port(vec![g_new()]),
            &port_target(),
            &write_view(),
            &write_target(),
            &rx,
            &frame()
        ),
        Err(CAUSE_REINDEX_NEEDS)
    );
}

#[test]
fn negative_multiplier_refused() {
    let rx = new_rows(sig0(), vec![(1, 3), (1, 1), (-1, 0), (1, 0)]);
    assert_eq!(
        check_reindex(
            &port(vec![g_new()]),
            &port_target(),
            &write_view(),
            &write_target(),
            &rx,
            &frame()
        ),
        Err(CAUSE_REINDEX_NEEDS)
    );
}

/// Control: without `j >= START` the slice reaches rows the write never wrote.
#[test]
fn unguarded_slice_refused() {
    let rx = new_rows(sig0(), vec![(1, 3), (1, 1)]);
    assert_eq!(
        check_reindex(
            &port(vec![]),
            &port_target(),
            &write_view(),
            &write_target(),
            &rx,
            &frame()
        ),
        Err(CAUSE_REINDEX_NEEDS)
    );
}

#[test]
fn other_member_refused() {
    let rx = new_rows(sig0(), vec![(1, 3), (1, 1)]);
    let wt = member(aff(1, vec![(1, P(0)), (1, D(0))]));
    assert_eq!(
        check_reindex(
            &port(vec![g_new()]),
            &port_target(),
            &write_view(),
            &wt,
            &rx,
            &frame()
        ),
        Err(CAUSE_REINDEX_TARGET)
    );
}

/// Control: the write named on 'old' (another start) is not at the slice's addresses.
#[test]
fn other_buffer_start_refused() {
    let rx = new_rows(sig0(), vec![(1, 3), (1, 1)]);
    let wv = view(
        vec![lin(0, vec![(1, P(1))]), lin(1, vec![]), lin(8, vec![])],
        vec![],
        || cell(OLD, vec![(32, D(0)), (4, D(2))]),
    );
    assert_eq!(
        check_reindex(
            &port(vec![g_new()]),
            &port_target(),
            &wv,
            &write_target(),
            &rx,
            &frame()
        ),
        Err(CAUSE_REINDEX_CELLS)
    );
}

/// Control: a buffer of another allocation never shares an address.
#[test]
fn other_allocation_refused() {
    let ev = view(
        vec![
            lin(0, vec![(1, P(1))]),
            lin(0, vec![(1, P(0))]),
            lin(8, vec![]),
        ],
        vec![],
        || cell(3, vec![(32, D(1)), (4, D(2))]),
    );
    assert_eq!(
        check_reindex(
            &port(vec![g_old()]),
            &port_target(),
            &ev,
            &port_target(),
            &old_rows(),
            &frame()
        ),
        Err(CAUSE_REINDEX_CELLS)
    );
}

/// Control: the source stores another codec.
#[test]
fn other_codec_refused() {
    let rx = new_rows(sig0(), vec![(1, 3), (1, 1)]);
    let mut wv = write_view();
    wv.codec = 1;
    assert_eq!(
        check_reindex(
            &port(vec![g_new()]),
            &port_target(),
            &wv,
            &write_target(),
            &rx,
            &frame()
        ),
        Err(CAUSE_REINDEX_SHAPE)
    );
}

/// The slice's name with a pin: the row's request, one of `N`.
fn pinned(t: TargetData) -> TargetData {
    TargetData {
        pin: Some(PinData {
            guards: vec![aff(0, vec![(1, D(3))])],
            count: lin(0, vec![(1, P(1))]),
        }),
        ..t
    }
}

/// A pin is no part of the name's meaning, so a pinned slice has the same certificate.
#[test]
fn pinned_slice_passes() {
    let rx = new_rows(sig0(), vec![(1, 3), (1, 1)]);
    let read = port(vec![g_new()]);
    assert_eq!(
        check_reindex(
            &read,
            &pinned(port_target()),
            &write_view(),
            &write_target(),
            &rx,
            &frame()
        ),
        Ok(())
    );
}

/// Control: a pinned slice that names another row than its source.
#[test]
fn pinned_slice_with_another_name_refused() {
    let rx = new_rows(sig0(), vec![(1, 3), (1, 1)]);
    let other = pinned(member(aff(1, vec![(1, D(1))])));
    assert_eq!(
        check_reindex(
            &port(vec![g_new()]),
            &other,
            &write_view(),
            &write_target(),
            &rx,
            &frame()
        ),
        Err(CAUSE_REINDEX_TARGET)
    );
}

/// Control: the substitution names a slice coordinate past its rank.
#[test]
fn missing_coordinate_refused() {
    let rx = new_rows(lin(0, vec![(1, D(7))]), vec![(1, 3), (1, 1)]);
    assert_eq!(
        check_reindex(
            &port(vec![g_new()]),
            &port_target(),
            &write_view(),
            &write_target(),
            &rx,
            &frame()
        ),
        Err(CAUSE_REINDEX_VARS)
    );
}

/// Control: the slice reads another lane than the source stores.
#[test]
fn other_lane_refused() {
    let rx = new_rows(sig0(), vec![(1, 3), (1, 1)]);
    let mut pv = port(vec![g_new()]);
    pv.lane = lin(1, vec![]);
    assert_eq!(
        check_reindex(
            &pv,
            &port_target(),
            &write_view(),
            &write_target(),
            &rx,
            &frame()
        ),
        Err(CAUSE_REINDEX_LANE)
    );
}
