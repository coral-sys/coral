//! The gather: the read of row `W[p]` of a buffer stored row by row
//! (`reindex_gather_x::check_gather_reindex`). The shape is that of a served plan's gather port,
//! scaled down: the slice is `(p, j)` over `[4, 2]`, guarded by `0 <= W[p] <= N - 1`, with cell
//! `ROWS + 2 j + 4 W[p]` and name `(-2, W[p], j)`; the source is the row write `(t, j)` over
//! `[N, 2]`, cell `ROWS + 4 t + 2 j`, name `(-2, t, j)`. The certificate is `t := W[p]`, `j := j`.
//! Each refusal changes one thing in the honest data.
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_dataflow::reach_reindex::*;
use coral_plan_dataflow::reindex_gather_x::*;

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
use coral_spec::model::value::WordKindData;

#[allow(non_snake_case)]
fn P(p: u64) -> VarData {
    VarData::Param(ParamIx(p))
}

/// The device block holding `W`.
const TABLE: u64 = 0;
/// The rows the source writes and the gather reads.
const ROWS: u64 = 1;
/// The host staging block.
const STAGE: u64 = 2;
/// The inbox.
const INBOX: u64 = 3;
/// Another table.
const OTHER: u64 = 4;
/// `-2^31`: an i32 atom's coordinate is its value plus `2^31`.
const SHIFT: i64 = -2147483648;

/// Parameter 0 is the live row count N (1 to 8). Five buffers, each its own allocation.
fn frame() -> FrameData {
    FrameData {
        params: vec![(1, 8)],
        allocs: (0..5)
            .map(|_| AllocData {
                device: 0,
                tiles: vec![lin(4096, vec![])],
            })
            .collect(),
        buffers: (0..5)
            .map(|a| BufferData {
                alloc: a,
                first: 0,
                count: 1,
            })
            .collect(),
    }
}

/// `buf[d0]`, an i32 word.
fn w(buf: u64) -> WordData {
    WordData {
        buffer: BufferIx(buf),
        index: lin(0, vec![(1, D(0))]),
        kind: WordKindData::I32,
    }
}

/// `buf[d0] >= 0` and `N - 1 - buf[d0] >= 0` (or `N - buf[d0] >= 0` when `past`).
fn row_guards(buf: u64, past: bool) -> Vec<AffineData> {
    vec![
        AffineData {
            linear: lin(0, vec![]),
            words: vec![(1, w(buf))],
        },
        AffineData {
            linear: lin(if past { 0 } else { -1 }, vec![(1, P(0))]),
            words: vec![(-1, w(buf))],
        },
    ]
}

fn view(bounds: Vec<LinearData>, guards: Vec<AffineData>, offset: AffineData) -> ViewData {
    ViewData {
        rank: bounds.len() as u64,
        bounds,
        guards,
        cells: vec![CellData {
            buffer: BufferIx(ROWS),
            offset,
            width: 2,
        }],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn name(index: AffineData) -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(779),
            sub: 0,
        },
        group: aff(-2, vec![]),
        index,
        element: aff(0, vec![(1, D(1))]),
        pin: None,
    }
}

/// The gather's port: guards on `W`, cell on `W[p]`, name word in `name_buf`.
fn slice(guards: Vec<AffineData>, name_buf: u64) -> (ViewData, TargetData) {
    (
        view(
            vec![lin(4, vec![]), lin(2, vec![])],
            guards,
            AffineData {
                linear: lin(0, vec![(2, D(1))]),
                words: vec![(4, w(TABLE))],
            },
        ),
        name(AffineData {
            linear: lin(0, vec![]),
            words: vec![(1, w(name_buf))],
        }),
    )
}

/// The row write.
fn source() -> (ViewData, TargetData) {
    (
        view(
            vec![lin(0, vec![(1, P(0))]), lin(2, vec![])],
            vec![],
            aff(0, vec![(4, D(0)), (2, D(1))]),
        ),
        name(aff(0, vec![(1, D(0))])),
    )
}

/// `t := atom - 2^31` (the atom on coordinate `atom_dim`), `j := j`. The primed slice's facts: box
/// `0..2 (2 + n)`, then its guards; the source box goals `t >= 0`, `N - 1 - t >= 0` are the two
/// guards on the atom (`g_lo`, `g_lo + 1`).
fn certificate(atom_dim: u64, g_lo: u64) -> ReindexData {
    ReindexData {
        sig: vec![lin(SHIFT, vec![(1, D(atom_dim))]), lin(0, vec![(1, D(1))])],
        hints: [
            vec![(1, g_lo)],
            vec![(1, g_lo + 1)],
            vec![(1, 2)],
            vec![(1, 3)],
        ]
        .into_iter()
        .map(|pairs| MultipliersData { pairs })
        .collect(),
    }
}

fn check(
    va: &ViewData,
    ta: &TargetData,
    vb: &ViewData,
    tb: &TargetData,
    rx: &ReindexData,
    fa: (&Vec<AssertData>, &Vec<EqualBlockWordData>),
) -> Result<(), &'static str> {
    check_gather_reindex((va, ta, vb, tb), rx, &frame(), fa).map(|_| ())
}

#[test]
fn gather_with_its_name_in_the_table_passes() {
    let ((va, ta), (vb, tb)) = (slice(row_guards(TABLE, false), TABLE), source());
    assert_eq!(
        check(&va, &ta, &vb, &tb, &certificate(2, 6), (&vec![], &vec![])),
        Ok(())
    );
}

// ---------------------------------------------------------------- The name in the inbox
/// `x[d] - y[d] >= 0` for `d < n`, i32 words (one half of a block copy's equality).
fn eq_half(x: u64, y: u64, n: i64) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(n, vec![])],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(0, vec![]),
            words: vec![(1, w(x)), (-1, w(y))],
        },
    }
}

/// The copies: the table equals the staging block, the staging block equals the inbox (both halves
/// each).
fn copy_facts() -> Vec<AssertData> {
    vec![
        eq_half(TABLE, STAGE, 64),
        eq_half(STAGE, TABLE, 64),
        eq_half(STAGE, INBOX, 64),
        eq_half(INBOX, STAGE, 64),
    ]
}

/// The table word's index `p` is below 4 over the slice's box: goals from the box facts `p >= 0`
/// (0) and `3 - p >= 0` (1).
fn table_alias(pairs: Vec<(u64, u64)>) -> EqualBlockWordData {
    EqualBlockWordData {
        index: lin(0, vec![(1, D(0))]),
        bound: 4,
        hints: vec![
            MultipliersData {
                pairs: vec![(1, 0)],
            },
            MultipliersData {
                pairs: vec![(1, 1)],
            },
        ],
        pairs,
    }
}

#[test]
fn gather_named_by_the_inbox_passes_through_the_copies() {
    let ((va, ta), (vb, tb)) = (slice(row_guards(TABLE, false), INBOX), source());
    let rx = certificate(2, 6);
    assert_eq!(
        check(
            &va,
            &ta,
            &vb,
            &tb,
            &rx,
            (&copy_facts(), &vec![table_alias(vec![(0, 1), (2, 3)])])
        ),
        Ok(())
    );
}

/// Control: the chain stops one copy short of the inbox that names the rows.
#[test]
fn chain_without_its_last_pair_is_refused() {
    let ((va, ta), (vb, tb)) = (slice(row_guards(TABLE, false), INBOX), source());
    let rx = certificate(2, 6);
    assert_eq!(
        check(
            &va,
            &ta,
            &vb,
            &tb,
            &rx,
            (&copy_facts(), &vec![table_alias(vec![(0, 1)])])
        ),
        Err(CAUSE_GATHER_NAME)
    );
}

#[test]
fn name_in_the_inbox_with_no_alias_is_refused() {
    let ((va, ta), (vb, tb)) = (slice(row_guards(TABLE, false), INBOX), source());
    assert_eq!(
        check(
            &va,
            &ta,
            &vb,
            &tb,
            &certificate(2, 6),
            (&copy_facts(), &vec![])
        ),
        Err(CAUSE_GATHER_NAME)
    );
}

// ---------------------------------------------------------------- Wrong data
/// The certificate takes the row from another table (also guarded), while the cell reads `W`: the
/// addresses differ.
#[test]
fn row_from_another_table_is_refused() {
    let mut guards = row_guards(TABLE, false);
    guards.extend(row_guards(OTHER, false));
    let ((va, ta), (vb, tb)) = (slice(guards, TABLE), source());
    assert_eq!(
        check(&va, &ta, &vb, &tb, &certificate(3, 10), (&vec![], &vec![])),
        Err(CAUSE_REINDEX_CELLS)
    );
}

/// The guard lets `W[p]` be `N`, one row past the source's box.
#[test]
fn word_past_the_rows_is_refused() {
    let ((va, ta), (vb, tb)) = (slice(row_guards(TABLE, true), TABLE), source());
    assert_eq!(
        check(&va, &ta, &vb, &tb, &certificate(2, 6), (&vec![], &vec![])),
        Err(CAUSE_REINDEX_NEEDS)
    );
}

/// No guard reads `W`: nothing says the word has a value.
#[test]
fn unguarded_atom_is_refused() {
    let ((va, ta), (vb, tb)) = (slice(vec![], TABLE), source());
    assert_eq!(
        check(&va, &ta, &vb, &tb, &certificate(2, 6), (&vec![], &vec![])),
        Err(CAUSE_GATHER_UNGUARDED)
    );
}

/// The source reads a word too: the substitution may name an atom only for a word-free source.
#[test]
fn source_loading_a_word_is_refused() {
    let ((va, ta), (mut vb, tb)) = (slice(row_guards(TABLE, false), TABLE), source());
    vb.cells[0].offset.words.push((4, w(TABLE)));
    assert_eq!(
        check(&va, &ta, &vb, &tb, &certificate(2, 6), (&vec![], &vec![])),
        Err(CAUSE_GATHER_SOURCE)
    );
}

/// The name's element names a coordinate the slice does not have.
#[test]
fn name_on_a_missing_coordinate_is_refused() {
    let ((va, mut ta), (vb, tb)) = (slice(row_guards(TABLE, false), TABLE), source());
    ta.element = aff(0, vec![(1, D(5))]);
    assert_eq!(
        check(&va, &ta, &vb, &tb, &certificate(2, 6), (&vec![], &vec![])),
        Err(CAUSE_GATHER_VARS)
    );
}
