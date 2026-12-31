//! A read through index words (a paged pool read) is its source read through the words as
//! extra coordinates (`reindex_words_x::check_words_reindex`). The shapes are a served plan's pool
//! fact and attention read, scaled down: a table buffer holds `len[s]` (u32) and the block table
//! `bt` (i32); the pool cell is `2 e + 16 bt[8 + 4 s + p]`. Each refusal changes one thing in the
//! honest data.
use coral_plan_devices::copy::host::words_equal;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_dataflow::reach_reindex::*;
use coral_plan_dataflow::reindex_words_x::*;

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

const TABLE: u64 = 0;
const POOL: u64 = 1;

/// Parameter 0 is the request count S (1 to 4). The table and the pool are two allocations.
fn frame() -> FrameData {
    FrameData {
        params: vec![(1, 4)],
        allocs: vec![
            AllocData {
                device: 0,
                tiles: vec![lin(4096, vec![])],
            },
            AllocData {
                device: 0,
                tiles: vec![lin(65536, vec![])],
            },
        ],
        buffers: vec![
            BufferData {
                alloc: 0,
                first: 0,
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

fn word(buf: u64, index: LinearData, kind: WordKindData) -> WordData {
    WordData {
        buffer: BufferIx(buf),
        index,
        kind,
    }
}

/// `len[s] - 1 - p >= 0`, with `s` and `p` the coordinates `ds` and `dp`.
fn len_guard(ds: u64, dp: u64) -> AffineData {
    AffineData {
        linear: lin(-1, vec![(-1, D(dp))]),
        words: vec![(1, word(TABLE, lin(0, vec![(1, D(ds))]), WordKindData::U32))],
    }
}

/// The pool cell `2 e + 16 bt[8 + 4 s + p]`.
fn pool_cell(ds: u64, dp: u64, de: u64) -> CellData {
    CellData {
        buffer: BufferIx(POOL),
        offset: AffineData {
            linear: lin(0, vec![(2, D(de))]),
            words: vec![(
                16,
                word(
                    TABLE,
                    lin(8, vec![(4, D(ds)), (1, D(dp))]),
                    WordKindData::I32,
                ),
            )],
        },
        width: 2,
    }
}

fn view(bounds: Vec<LinearData>, guards: Vec<AffineData>, c: CellData) -> ViewData {
    ViewData {
        rank: bounds.len() as u64,
        bounds,
        guards,
        cells: vec![c],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn member(index: LinearData, element: LinearData) -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(3),
            sub: 0,
        },
        group: aff(0, vec![]),
        index: AffineData {
            linear: index,
            words: vec![],
        },
        element: AffineData {
            linear: element,
            words: vec![],
        },
        pin: None,
    }
}

/// The pool fact (source): `(s, p, e)` over `[S, 4, 8]`, rows where `p < len[s]`.
fn source() -> (ViewData, TargetData) {
    (
        view(
            vec![lin(0, vec![(1, P(0))]), lin(4, vec![]), lin(8, vec![])],
            vec![len_guard(0, 1)],
            pool_cell(0, 1, 2),
        ),
        member(lin(0, vec![(4, D(0)), (1, D(1))]), lin(0, vec![(1, D(2))])),
    )
}

/// The attention read (slice): `(t, s, p, e)` over `[2, S, 4, 8]`, the same rows.
fn slice() -> (ViewData, TargetData) {
    (
        view(
            vec![
                lin(2, vec![]),
                lin(0, vec![(1, P(0))]),
                lin(4, vec![]),
                lin(8, vec![]),
            ],
            vec![len_guard(1, 2)],
            pool_cell(1, 2, 3),
        ),
        member(lin(0, vec![(4, D(1)), (1, D(2))]), lin(0, vec![(1, D(3))])),
    )
}

/// Source coordinate `(s, p, e)` is slice `(D1, D2, D3)`. Hints in the plan's numbering: goals
/// `2k`, `2k + 1` are the slice's box facts `2 (k + 1)`, `2 (k + 1) + 1`; the source guard (goal 6)
/// is the slice guard (fact 8).
fn certificate() -> ReindexData {
    ReindexData {
        sig: vec![
            lin(0, vec![(1, D(1))]),
            lin(0, vec![(1, D(2))]),
            lin(0, vec![(1, D(3))]),
        ],
        hints: [
            vec![(1, 2)],
            vec![(1, 3)],
            vec![(1, 4)],
            vec![(1, 5)],
            vec![(1, 6)],
            vec![(1, 7)],
            vec![(1, 8)],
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
) -> Result<(), &'static str> {
    check_words_reindex(va, ta, vb, tb, rx, &frame(), (&vec![], &vec![])).map(|_| ())
}

#[test]
fn paged_read_is_its_source_through_the_words() {
    let ((va, ta), (vb, tb)) = (slice(), source());
    assert_eq!(check(&va, &ta, &vb, &tb, &certificate()), Ok(()));
}

#[test]
fn source_cell_on_another_table_entry_is_refused() {
    let ((va, ta), (mut vb, tb)) = (slice(), source());
    vb.cells[0].offset.words[0].1.index = lin(9, vec![(4, D(0)), (1, D(1))]);
    assert_eq!(
        check(&va, &ta, &vb, &tb, &certificate()),
        Err(CAUSE_WORDS_UNMATCHED)
    );
}

#[test]
fn source_guard_word_in_another_buffer_is_refused() {
    let ((va, ta), (mut vb, tb)) = (slice(), source());
    vb.guards[0].words[0].1.buffer = BufferIx(POOL);
    assert_eq!(
        check(&va, &ta, &vb, &tb, &certificate()),
        Err(CAUSE_WORDS_UNMATCHED)
    );
}

#[test]
fn source_word_of_another_kind_is_refused() {
    let ((va, ta), (mut vb, tb)) = (slice(), source());
    vb.cells[0].offset.words[0].1.kind = WordKindData::U32;
    assert_eq!(
        check(&va, &ta, &vb, &tb, &certificate()),
        Err(CAUSE_WORDS_UNMATCHED)
    );
}

#[test]
fn u64_word_is_refused() {
    let ((mut va, ta), (vb, tb)) = (slice(), source());
    va.cells[0].offset.words[0].1.kind = WordKindData::U64;
    assert_eq!(
        check(&va, &ta, &vb, &tb, &certificate()),
        Err(CAUSE_WORDS_KIND)
    );
}

#[test]
fn missing_guard_hint_is_refused() {
    let ((va, ta), (vb, tb)) = (slice(), source());
    let mut rx = certificate();
    rx.hints[6].pairs.clear();
    assert_eq!(check(&va, &ta, &vb, &tb, &rx), Err(CAUSE_REINDEX_NEEDS));
}

#[test]
fn slice_reading_more_rows_than_the_source_is_refused() {
    // The slice reads one row more (`p <= len[s]`): that row is not in the source.
    let ((mut va, ta), (vb, tb)) = (slice(), source());
    va.guards[0].linear = lin(0, vec![(-1, D(2))]);
    assert_eq!(
        check(&va, &ta, &vb, &tb, &certificate()),
        Err(CAUSE_REINDEX_NEEDS)
    );
}

#[test]
fn slice_cell_off_by_one_element_is_refused() {
    let ((mut va, ta), (vb, tb)) = (slice(), source());
    va.cells[0].offset.linear = lin(2, vec![(2, D(3))]);
    assert_eq!(
        check(&va, &ta, &vb, &tb, &certificate()),
        Err(CAUSE_REINDEX_CELLS)
    );
}

#[test]
fn coefficient_too_large_for_the_primed_constant_is_refused() {
    // The i32 word's shift (2^31) times 2^33 does not fit an i64.
    let ((mut va, ta), (vb, tb)) = (slice(), source());
    va.cells[0].offset.words[0].0 = 1 << 33;
    assert_eq!(
        check(&va, &ta, &vb, &tb, &certificate()),
        Err(CAUSE_WORDS_SIZE)
    );
}

// ---------------------------------------------------------------- Aliases
const STAGE: u64 = 2;
const INBOX: u64 = 3;

/// The table, the pool, a staging block and the inbox: four allocations.
fn frame4() -> FrameData {
    let mut f = frame();
    f.allocs.push(AllocData {
        device: 0,
        tiles: vec![lin(4096, vec![])],
    });
    f.allocs.push(AllocData {
        device: 0,
        tiles: vec![lin(4096, vec![])],
    });
    f.buffers.push(BufferData {
        alloc: 2,
        first: 0,
        count: 1,
    });
    f.buffers.push(BufferData {
        alloc: 3,
        first: 0,
        count: 1,
    });
    f
}

/// `x[d] - y[d] >= 0` for `d < n` on words of `kind`: one half of a block copy's equality, built by
/// hand for the kind control (the honest facts come from `copy::host::words_equal`).
fn eq_half(x: u64, y: u64, n: i64, kind: WordKindData) -> AssertData {
    let d0 = || lin(0, vec![(1, D(0))]);
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(n, vec![])],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(0, vec![]),
            words: vec![(1, word(x, d0(), kind)), (-1, word(y, d0(), kind))],
        },
    }
}

/// The copies, as the fill and the upload state them (`words_equal`): the table equals the staging
/// block, the staging block equals the inbox (both halves each).
fn copy_facts(n: i64) -> Vec<AssertData> {
    let mut f = words_equal(BufferIx(TABLE), BufferIx(STAGE), n);
    f.extend(words_equal(BufferIx(STAGE), BufferIx(INBOX), n));
    f
}

/// The block table word's index `8 + 4 s + p` is below 32 over the slice's box: goal 0 from
/// `4 s + p >= 0` (facts 2 and 4), goal 1 (`23 - 4 s - p`) from
/// `4 (S - 1 - s) + (3 - p) + 4 (4 - S)` (facts 3, 5 and 9).
fn bt_alias(bound: u64, pairs: Vec<(u64, u64)>) -> EqualBlockWordData {
    EqualBlockWordData {
        index: lin(8, vec![(4, D(1)), (1, D(2))]),
        bound,
        hints: vec![
            MultipliersData {
                pairs: vec![(4, 2), (1, 4)],
            },
            MultipliersData {
                pairs: vec![(4, 3), (1, 5), (4, 9)],
            },
        ],
        pairs,
    }
}

/// The pool fact reads its block table word in the inbox.
fn source_in_inbox() -> (ViewData, TargetData) {
    let (mut vb, tb) = source();
    vb.cells[0].offset.words[0].1.buffer = BufferIx(INBOX);
    (vb, tb)
}

fn check_alias(
    facts: &Vec<AssertData>,
    alias: &Vec<EqualBlockWordData>,
) -> Result<(), &'static str> {
    let ((va, ta), (vb, tb)) = (slice(), source_in_inbox());
    check_words_reindex(
        &va,
        &ta,
        &vb,
        &tb,
        &certificate(),
        &frame4(),
        (facts, alias),
    )
    .map(|_| ())
}

#[test]
fn word_in_the_inbox_is_the_table_word_through_two_copies() {
    assert_eq!(
        check_alias(&copy_facts(64), &vec![bt_alias(32, vec![(0, 1), (2, 3)])]),
        Ok(())
    );
}

#[test]
fn word_in_the_inbox_with_no_alias_is_refused() {
    assert_eq!(
        check_alias(&copy_facts(64), &vec![]),
        Err(CAUSE_WORDS_UNMATCHED)
    );
}

#[test]
fn chain_that_stops_short_of_the_inbox_is_refused() {
    assert_eq!(
        check_alias(&copy_facts(64), &vec![bt_alias(32, vec![(0, 1)])]),
        Err(CAUSE_WORDS_UNMATCHED)
    );
}

#[test]
fn copy_shorter_than_the_bound_is_refused() {
    assert_eq!(
        check_alias(&copy_facts(16), &vec![bt_alias(32, vec![(0, 1), (2, 3)])]),
        Err(CAUSE_WORDS_ALIAS)
    );
}

#[test]
fn bound_the_box_does_not_give_is_refused() {
    // The index reaches 27 over the box; a bound of 20 has no hint.
    assert_eq!(
        check_alias(&copy_facts(64), &vec![bt_alias(20, vec![(0, 1), (2, 3)])]),
        Err(CAUSE_WORDS_ALIAS)
    );
}

#[test]
fn one_half_of_a_copy_is_refused() {
    // The step names the forward half twice: `x >= y` alone does not make the words equal.
    assert_eq!(
        check_alias(&copy_facts(64), &vec![bt_alias(32, vec![(0, 0), (2, 3)])]),
        Err(CAUSE_WORDS_ALIAS)
    );
}

#[test]
fn copy_of_32_bit_words_with_another_kind_is_refused() {
    // The same pairs with u32 words: not `words_equal`'s form.
    let facts = vec![
        eq_half(TABLE, STAGE, 64, WordKindData::U32),
        eq_half(STAGE, TABLE, 64, WordKindData::U32),
        eq_half(STAGE, INBOX, 64, WordKindData::U32),
        eq_half(INBOX, STAGE, 64, WordKindData::U32),
    ];
    assert_eq!(
        check_alias(&facts, &vec![bt_alias(32, vec![(0, 1), (2, 3)])]),
        Err(CAUSE_WORDS_ALIAS)
    );
}
