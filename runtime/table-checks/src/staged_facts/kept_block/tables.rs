//! **A plan's tables as one list of columns** ([`tables_of`]), made once at verified startup from
//! the plan's writer, which verified startup ties to the plan (`PlanBlockWriter::for_plan`). A plan
//! is refused if no column here describes one of its tables, or if two of its tables share a byte.
#[cfg(verus_keep_ghost)]
use super::super::record_writer::{ConstWriteSpec, PicksWritePlan};
#[cfg(verus_keep_ghost)]
use super::super::record_window::WindowWritePlan;
use super::super::record_write_beside::SplitListTable;
use super::super::record_write_states::StateWritePlan;
#[cfg(verus_keep_ghost)]
use super::super::record_write_states::one_table;
use super::super::record_writer::{
    AuxiliaryInputWritePlan, CellsWritePlan, FeedWritePlan, LeafWriteSpec, PlanBlockWriter,
};
use super::super::record_group_lists::GroupsListPlan;
use super::super::record_numbers::{NumberWord, NumbersPlan};
use super::super::elems::FEW;
use super::super::record_open::kind_eq;
use super::super::record_write_runs::RunsWritePlan;
use super::block::{BlockColumn, ColumnContent};
use super::step_words::StepWord;
#[cfg(verus_keep_ghost)]
use super::lists::list_column;
use super::aux_inputs::AuxiliaryInputColumn;
use super::feed::FeedColumn;
use super::groups::GroupWord;
use super::units::{ReadWord, UnitAsks};
#[cfg(verus_keep_ghost)]
use super::block::columns;
use coral_plan_input_tables::column::Column;
use coral_plan_input_tables::layout::columns_apart;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::layout::laid_out;
use coral_plan_ir::data::kind_width;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
use vstd::prelude::*;

verus! {

/// `n` words of `kind` from byte `at` on, one after another.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn packed_at(at: usize, n: int, kind: WordKindData) -> Column {
    Column { at, step: word_width(kind.den()) as usize, n: n as usize, kind }
}

/// `packed_at`, as running code.
pub(super) fn pack(at: usize, n: usize, kind: WordKindData) -> (c: Column)
    ensures
        c == packed_at(at, n as int, kind),
{
    Column { at, step: kind_width(&kind) as usize, n, kind }
}

/// The tables of store `e` are in the list.
#[verifier::opaque]
pub open spec fn store_in(ts: Seq<BlockColumn>, w: CellsWritePlan, e: usize) -> bool {
    &&& w.requests < usize::MAX
    &&& ts.contains(
        BlockColumn {
            at: packed_at(w.starts_at, w.requests + 1, w.kind),
            what: ColumnContent::Starts,
        },
    )
    &&& ts.contains(
        BlockColumn {
            at: packed_at(w.lens_at, w.requests as int, w.kind),
            what: ColumnContent::Lens,
        },
    )
    &&& w.first_at matches Some(at) ==> ts.contains(
        BlockColumn {
            at: packed_at(at, w.requests as int, w.kind),
            what: ColumnContent::Firsts(e),
        },
    )
    &&& ts.contains(
        BlockColumn {
            at: packed_at(w.slots_at, w.tokens as int, w.slot_kind),
            what: ColumnContent::Slots(e, w.cells),
        },
    )
}

/// What the store's tables leave to be asked of the batched requests.
// verus-lint: allow(no-new-open-spec): one constructor
pub open spec fn unit_asks_of(w: StateWritePlan) -> UnitAsks {
    UnitAsks { keeps: w.keeps, one_step: w.starts_at is None, one_cell: w.cell_at is None }
}

/// Where the second part of the table of written units begins: after one word for each batched
/// request that the plan has room for.
// verus-lint: allow(no-new-open-spec): one sum
pub open spec fn part_at(w: StateWritePlan) -> int {
    w.to_at + w.requests * word_width(w.kind.den())
}

/// The tables of the written units are in the list: one table, or its two parts and the table of
/// the intermediate states.
// verus-lint: allow(no-new-open-spec): a part of `state_in`
pub open spec fn units_in(ts: Seq<BlockColumn>, w: StateWritePlan, asks: UnitAsks) -> bool {
    match w.cut_at {
        None => ts.contains(
            BlockColumn {
                at: packed_at(w.to_at, w.requests * w.keeps, w.kind),
                what: ColumnContent::Unit(w.store, asks),
            },
        ),
        Some(s) => {
            &&& w.keeps == 2 && part_at(w) <= usize::MAX
            &&& ts.contains(
                BlockColumn {
                    at: packed_at(w.to_at, w.requests as int, w.kind),
                    what: ColumnContent::Part(w.store, asks, 0),
                },
            ) && ts.contains(
                BlockColumn {
                    at: packed_at(part_at(w) as usize, w.requests as int, w.kind),
                    what: ColumnContent::Part(w.store, asks, 1),
                },
            )
            &&& ts.contains(
                BlockColumn {
                    at: packed_at(s.0, w.requests + 1, s.1),
                    what: ColumnContent::Cut(w.store, (w.requests + 1) as usize),
                },
            )
        },
    }
}

/// The tables of a store of units are in the list. If one table serves for the units that are read
/// and written, it is there once, as the table of the written units.
#[verifier::opaque]
pub open spec fn state_in(ts: Seq<BlockColumn>, w: StateWritePlan) -> bool {
    let asks = unit_asks_of(w);
    &&& w.requests < usize::MAX && w.requests * w.keeps <= usize::MAX
    &&& one_table(w) || ts.contains(
        BlockColumn {
            at: packed_at(w.from_at, w.requests as int, w.kind),
            what: ColumnContent::Read(w.store, ReadWord::From),
        },
    )
    &&& ts.contains(
        BlockColumn {
            at: packed_at(w.has_at, w.requests as int, w.has_kind),
            what: ColumnContent::Read(w.store, ReadWord::Has),
        },
    )
    &&& units_in(ts, w, asks)
    &&& w.cell_at matches Some(at) ==> ts.contains(
        BlockColumn {
            at: packed_at(at, w.requests as int, w.kind),
            what: ColumnContent::Read(w.store, ReadWord::Cell),
        },
    )
    &&& w.starts_at matches Some(s) ==> ts.contains(
        BlockColumn { at: packed_at(s.0, w.requests + 1, s.1), what: ColumnContent::Starts },
    )
}

/// The two additional tables of store `w.store`, whose other tables `at` describes, are in the
/// list.
#[verifier::opaque]
pub open spec fn window_in(ts: Seq<BlockColumn>, w: WindowWritePlan, at: CellsWritePlan) -> bool {
    &&& ts.contains(
        BlockColumn {
            at: packed_at(w.listed.0, at.requests as int, w.listed.1),
            what: ColumnContent::Listed(w.store, at.cells),
        },
    )
    &&& ts.contains(
        BlockColumn {
            at: packed_at(w.low.0, at.tokens as int, w.low.1),
            what: ColumnContent::ByStep(StepWord::Low(w.back)),
        },
    )
}

/// The two additional tables of window `i` of the plan are in the list.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn plan_window_in(ts: Seq<BlockColumn>, w: PlanBlockWriter, i: int) -> bool {
    let x = w.windows_plan@[i];
    x.store < w.cells_plans@.len() && window_in(ts, x, w.cells_plans@[x.store as int])
}

/// The constant, which is the same in every record, is in the list.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn const_in(ts: Seq<BlockColumn>, c: ConstWriteSpec) -> bool {
    ts.contains(BlockColumn { at: packed_at(c.at, 1, c.kind), what: ColumnContent::Word(c.value) })
}

/// The pick table is in the list.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn picks_in(ts: Seq<BlockColumn>, w: Option<PicksWritePlan>) -> bool {
    w matches Some(k) ==> ts.contains(
        BlockColumn { at: packed_at(k.at, k.entries as int, k.kind), what: ColumnContent::Picks },
    )
}

/// `n` rows of input `s` lie in its part of the block, and one more would not.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn fills_part(s: LeafWriteSpec, n: int) -> bool {
    &&& n > 0 ==> s.span_start + (n - 1) * s.row_stride + s.elem_count * s.elem_stride <= s.span_end
    &&& s.span_start + n * s.row_stride + s.elem_count * s.elem_stride > s.span_end
}

/// `t` is element `j` of input `x`, which `s` says how to write, for as many rows as fit in the
/// input's part of the block.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn element_is(t: BlockColumn, s: LeafWriteSpec, x: int, j: int) -> bool {
    &&& t.what == ColumnContent::Leaf(x as usize, s.picked_only, j as usize)
    &&& t.at.kind == s.kind && t.at.step == s.row_stride && t.at.at == s.span_start + j
        * s.elem_stride
    &&& fills_part(s, t.at.n as int)
}

/// Element `j` of input `x` is in the list.
#[verifier::opaque]
pub open spec fn element_in(ts: Seq<BlockColumn>, s: LeafWriteSpec, x: int, j: int) -> bool {
    exists|i: int| 0 <= i < ts.len() && element_is(#[trigger] ts[i], s, x, j)
}

/// All elements of input `x` are one column of the list: they lie one after another, and the
/// input's part of the block has one row.
#[verifier::opaque]
pub open spec fn whole_in(ts: Seq<BlockColumn>, s: LeafWriteSpec, x: int) -> bool {
    &&& !s.picked_only && fills_part(s, 1)
    &&& ts.contains(
        BlockColumn {
            at: packed_at(s.span_start, s.elem_count as int, s.kind),
            what: ColumnContent::Whole(x as usize, s.elem_count),
        },
    )
}

/// Each element of input `x` is a column of the list, or all of them are one column. The elements
/// of a row lie one after another.
#[verifier::opaque]
pub open spec fn leaf_in(ts: Seq<BlockColumn>, s: LeafWriteSpec, x: int) -> bool {
    &&& s.elem_stride == word_width(s.kind.den()) && s.elem_count > 0
    &&& whole_in(ts, s, x) || forall|j: int|
        0 <= j < s.elem_count ==> #[trigger] element_in(ts, s, x, j)
}

/// The two columns of the feed table are in the list.
#[verifier::opaque]
pub open spec fn feed_in(ts: Seq<BlockColumn>, w: FeedWritePlan) -> bool {
    &&& ts.contains(
        BlockColumn {
            at: packed_at(w.has_at, w.tokens as int, WordKindData::I32),
            what: ColumnContent::Feed(FeedColumn::Has),
        },
    )
    &&& ts.contains(
        BlockColumn {
            at: packed_at(w.src_at, w.tokens as int, WordKindData::I32),
            what: ColumnContent::Feed(FeedColumn::Src),
        },
    )
}

/// Column `w` of the tables of auxiliary inputs and groups begins at byte `at`, and is in the list.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn aux_inputs_at(
    ts: Seq<BlockColumn>,
    at: usize,
    n: u32,
    w: AuxiliaryInputColumn,
) -> bool {
    ts.contains(
        BlockColumn {
            at: packed_at(at, n as int, WordKindData::I32),
            what: ColumnContent::AuxiliaryInput(w),
        },
    )
}

/// The columns of the tables of auxiliary inputs and groups are in the list.
#[verifier::opaque]
pub open spec fn aux_inputs_in(ts: Seq<BlockColumn>, w: AuxiliaryInputWritePlan) -> bool {
    &&& w.values matches Some(v) ==> {
        &&& aux_inputs_at(ts, v.has_at, w.tokens, AuxiliaryInputColumn::Has) && aux_inputs_at(
            ts,
            v.unit_at,
            w.tokens,
            AuxiliaryInputColumn::Unit,
        )
        &&& v.at_at matches Some(at) ==> aux_inputs_at(
            ts,
            at,
            w.tokens,
            AuxiliaryInputColumn::ValueIndex,
        )
    }
    &&& w.groups matches Some(g) ==> aux_inputs_at(
        ts,
        g.high_at,
        w.tokens,
        AuxiliaryInputColumn::High,
    ) && aux_inputs_at(ts, g.req_at, w.tokens, AuxiliaryInputColumn::Req) && aux_inputs_at(
        ts,
        g.pos_at,
        w.tokens,
        AuxiliaryInputColumn::Pos,
    )
}

/// **The list has every table of the plan's writer**, except the lists of the record's groups
/// (`groups_plan`) and the tables of numbers (`numbers_plan`), of which this says nothing.
#[verifier::opaque]
pub open spec fn tables_right(ts: Seq<BlockColumn>, w: PlanBlockWriter) -> bool {
    &&& forall|e: int|
        0 <= e < w.cells_plans@.len() ==> #[trigger] store_in(ts, w.cells_plans@[e], e as usize)
    &&& picks_in(ts, w.picks_plan)
    &&& forall|x: int|
        0 <= x < w.leaves_plan@.len() ==> #[trigger] leaf_in(ts, w.leaves_plan@[x], x)
    &&& forall|i: int| 0 <= i < w.states_plan@.len() ==> #[trigger] state_in(ts, w.states_plan@[i])
    &&& forall|i: int| 0 <= i < w.consts_plan@.len() ==> #[trigger] const_in(ts, w.consts_plan@[i])
    &&& forall|i: int| 0 <= i < w.windows_plan@.len() ==> #[trigger] plan_window_in(ts, w, i)
    &&& w.feed_plan matches Some(k) ==> feed_in(ts, k)
    &&& w.aux_inputs_plan matches Some(k) ==> aux_inputs_in(ts, k)
    &&& lists_in(ts, w.runs_plan)
    &&& forall|i: int| 0 <= i < w.beside_plan@.len() ==> #[trigger] beside_in(ts, w.beside_plan@[i])
}

/// The table that divides the requests between two kernels is in the list.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn beside_in(ts: Seq<BlockColumn>, t: SplitListTable) -> bool {
    ts.contains(
        BlockColumn { at: packed_at(t.at, t.n as int, t.kind), what: ColumnContent::Beside(t) },
    )
}

/// Table `j` of the plan's lists of blocks is in the list, and its words stand a whole number of
/// words apart.
// verus-lint: allow(no-new-open-spec): the term that `lists_in` is matched on
pub open spec fn list_in(ts: Seq<BlockColumn>, p: RunsWritePlan, j: int) -> bool {
    let t = p.tables@[j];
    &&& t.list < p.lists@.len() && t.step as int % (word_width(t.kind.den()) as int) == 0
    &&& ts.contains(
        BlockColumn { at: list_column(t), what: ColumnContent::List(t, p.lists@[t.list as int]) },
    )
}

/// Some table is of list `i`.
#[verifier::opaque]
pub open spec fn has_table(p: RunsWritePlan, i: int) -> bool {
    exists|j: int| #[trigger] list_used(p, i, j)
}

/// Table `j` is of list `i`.
// verus-lint: allow(no-new-open-spec): the term that `has_table` is matched on
pub open spec fn list_used(p: RunsWritePlan, i: int, j: int) -> bool {
    0 <= j < p.tables@.len() && p.tables@[j].list == i
}

/// Each table of the plan's lists of blocks is in the list, and each list has a table.
#[verifier::opaque]
pub open spec fn lists_in(ts: Seq<BlockColumn>, p: RunsWritePlan) -> bool {
    &&& forall|j: int| 0 <= j < p.tables@.len() ==> #[trigger] list_in(ts, p, j)
    &&& forall|i: int| 0 <= i < p.lists@.len() ==> #[trigger] has_table(p, i)
}

/// A longer list has every column of the shorter one.
proof fn lemma_more(ts: Seq<BlockColumn>, more: Seq<BlockColumn>)
    requires
        ts.len() <= more.len(),
        forall|i: int| 0 <= i < ts.len() ==> #[trigger] more[i] == ts[i],
    ensures
        forall|t: BlockColumn|
            #![trigger ts.contains(t)]
            #![trigger more.contains(t)]
            ts.contains(t) ==> more.contains(t),
        forall|w: CellsWritePlan, e: usize|
            #![trigger store_in(ts, w, e)]
            #![trigger store_in(more, w, e)]
            store_in(ts, w, e) ==> store_in(more, w, e),
        forall|w: StateWritePlan|
            #![trigger state_in(ts, w)]
            #![trigger state_in(more, w)]
            state_in(ts, w) ==> state_in(more, w),
        forall|w: WindowWritePlan, at: CellsWritePlan|
            #![trigger window_in(ts, w, at)]
            #![trigger window_in(more, w, at)]
            window_in(ts, w, at) ==> window_in(more, w, at),
        forall|s: LeafWriteSpec, x: int, j: int|
            #![trigger element_in(ts, s, x, j)]
            #![trigger element_in(more, s, x, j)]
            element_in(ts, s, x, j) ==> element_in(more, s, x, j),
        forall|s: LeafWriteSpec, x: int|
            #![trigger leaf_in(ts, s, x)]
            #![trigger leaf_in(more, s, x)]
            leaf_in(ts, s, x) ==> leaf_in(more, s, x),
{
    reveal(leaf_in);
    assert forall|t: BlockColumn| #[trigger] ts.contains(t) implies more.contains(t) by {
        let i = choose|i: int| 0 <= i < ts.len() && ts[i] == t;
        assert(more[i] == t);
    }
    assert forall|w: CellsWritePlan, e: usize| #[trigger] store_in(ts, w, e) implies store_in(
        more,
        w,
        e,
    ) by {
        reveal(store_in);
    }
    assert forall|w: StateWritePlan| #[trigger] state_in(ts, w) implies state_in(more, w) by {
        reveal(state_in);
    }
    assert forall|w: WindowWritePlan, at: CellsWritePlan| #[trigger]
        window_in(ts, w, at) implies window_in(more, w, at) by {
        reveal(window_in);
    }
    assert forall|s: LeafWriteSpec, x: int, j: int| #[trigger]
        element_in(ts, s, x, j) implies element_in(more, s, x, j) by {
        reveal(element_in);
        let i = choose|i: int| 0 <= i < ts.len() && element_is(#[trigger] ts[i], s, x, j);
        assert(element_is(more[i], s, x, j));
    }
    assert forall|s: LeafWriteSpec, x: int| leaf_in(ts, s, x) implies #[trigger] leaf_in(
        more,
        s,
        x,
    ) by {
        reveal(whole_in);
        if !whole_in(ts, s, x) {
            assert forall|j: int| 0 <= j < s.elem_count implies #[trigger] element_in(
                more,
                s,
                x,
                j,
            ) by {
                assert(element_in(ts, s, x, j));
            }
        }
    }
}

/// Adds the table of all requests' starts, or of their lengths, if it is not in the list already.
/// Such a table names no store, and several stores may share one.
fn add_count(ts: &mut Vec<BlockColumn>, at: Column, starts: bool)
    ensures
        final(ts)@.contains(
            BlockColumn {
                at,
                what: if starts {
                    ColumnContent::Starts
                } else {
                    ColumnContent::Lens
                },
            },
        ),
        final(ts)@.len() >= old(ts)@.len() && forall|i: int|
            0 <= i < old(ts)@.len() ==> #[trigger] final(ts)@[i] == old(ts)@[i],
{
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len() && ts@ == old(ts)@,
        decreases ts@.len() - i,
    {
        let c = &ts[i];
        let one = match c.what {
            ColumnContent::Starts => starts,
            ColumnContent::Lens => !starts,
            _ => false,
        };
        if one && c.at.at == at.at && c.at.step == at.step && c.at.n == at.n && kind_eq(
            c.at.kind,
            at.kind,
        ) {
            assert(ts@[i as int] == BlockColumn {
                at,
                what: if starts {
                    ColumnContent::Starts
                } else {
                    ColumnContent::Lens
                },
            });
            return;
        }
        i += 1;
    }
    let ghost n = ts@.len() as int;
    ts.push(
        BlockColumn {
            at,
            what: if starts {
                ColumnContent::Starts
            } else {
                ColumnContent::Lens
            },
        },
    );
    assert(ts@[n] == BlockColumn {
        at,
        what: if starts {
            ColumnContent::Starts
        } else {
            ColumnContent::Lens
        },
    });
}

/// Adds the tables of store `e` to the list.
fn add_store(ts: &mut Vec<BlockColumn>, w: &CellsWritePlan, e: usize) -> (r: Option<()>)
    ensures
        r is Some ==> store_in(final(ts)@, *w, e),
        final(ts)@.len() >= old(ts)@.len() && forall|i: int|
            0 <= i < old(ts)@.len() ==> #[trigger] final(ts)@[i] == old(ts)@[i],
{
    let requests = w.requests as usize;
    if requests == usize::MAX {
        return None;
    }
    let ghost starts = BlockColumn {
        at: packed_at(w.starts_at, w.requests + 1, w.kind),
        what: ColumnContent::Starts,
    };
    let ghost lens = BlockColumn {
        at: packed_at(w.lens_at, w.requests as int, w.kind),
        what: ColumnContent::Lens,
    };
    add_count(ts, pack(w.starts_at, requests + 1, w.kind), true);
    let ghost first = ts@.index_of(starts);
    add_count(ts, pack(w.lens_at, requests, w.kind), false);
    assert(ts@[first] == starts);
    let ghost second = ts@.index_of(lens);
    let ghost n = ts@.len() as int;
    ts.push(
        BlockColumn {
            at: pack(w.slots_at, w.tokens as usize, w.slot_kind),
            what: ColumnContent::Slots(e, w.cells),
        },
    );
    if let Some(at) = w.first_at {
        ts.push(BlockColumn { at: pack(at, requests, w.kind), what: ColumnContent::Firsts(e) });
    }
    proof {
        reveal(store_in);
        assert(ts@[first] == starts && ts@[second] == lens);
        assert(ts@[n].what is Slots);
        if w.first_at is Some {
            assert(ts@[n + 1].what is Firsts);
        }
    }
    Some(())
}

/// Adds the tables of the units that a store writes: `places` words in one table, or in two parts
/// followed by the table of the intermediate states.
fn add_units(ts: &mut Vec<BlockColumn>, w: &StateWritePlan, places: usize, asks: UnitAsks) -> (r:
    Option<()>)
    requires
        w.requests < usize::MAX && places == w.requests * w.keeps,
    ensures
        r is Some ==> units_in(final(ts)@, *w, asks),
        final(ts)@.len() >= old(ts)@.len() && forall|i: int|
            0 <= i < old(ts)@.len() ==> #[trigger] final(ts)@[i] == old(ts)@[i],
{
    let requests = w.requests as usize;
    let ghost n = ts@.len() as int;
    match w.cut_at {
        None => {
            ts.push(
                BlockColumn {
                    at: pack(w.to_at, places, w.kind),
                    what: ColumnContent::Unit(w.store, asks),
                },
            );
            assert(ts@[n].what is Unit);
        },
        Some((at, kind)) => {
            if w.keeps != 2 {
                return None;
            }
            let second = requests.checked_mul(kind_width(&w.kind) as usize)?.checked_add(w.to_at)?;
            ts.push(
                BlockColumn {
                    at: pack(w.to_at, requests, w.kind),
                    what: ColumnContent::Part(w.store, asks, 0),
                },
            );
            ts.push(
                BlockColumn {
                    at: pack(second, requests, w.kind),
                    what: ColumnContent::Part(w.store, asks, 1),
                },
            );
            ts.push(
                BlockColumn {
                    at: pack(at, requests + 1, kind),
                    what: ColumnContent::Cut(w.store, requests + 1),
                },
            );
            assert(ts@[n].what is Part && ts@[n + 1].what is Part && ts@[n + 2].what is Cut);
        },
    }
    Some(())
}

/// Of the tables that the batched requests read, all but the cell are in the list: from which unit,
/// and whether a state is there.
#[verifier::opaque]
spec fn reads_in(ts: Seq<BlockColumn>, w: StateWritePlan) -> bool {
    &&& one_table(w) || ts.contains(
        BlockColumn {
            at: packed_at(w.from_at, w.requests as int, w.kind),
            what: ColumnContent::Read(w.store, ReadWord::From),
        },
    )
    &&& ts.contains(
        BlockColumn {
            at: packed_at(w.has_at, w.requests as int, w.has_kind),
            what: ColumnContent::Read(w.store, ReadWord::Has),
        },
    )
}

/// The tables that a store has only under some plans are in the list: the cell that a batched
/// request reads, and the store's own table of starts.
#[verifier::opaque]
spec fn optional_columns_listed(ts: Seq<BlockColumn>, w: StateWritePlan) -> bool {
    &&& w.cell_at matches Some(at) ==> ts.contains(
        BlockColumn {
            at: packed_at(at, w.requests as int, w.kind),
            what: ColumnContent::Read(w.store, ReadWord::Cell),
        },
    )
    &&& w.starts_at matches Some(s) ==> ts.contains(
        BlockColumn { at: packed_at(s.0, w.requests + 1, s.1), what: ColumnContent::Starts },
    )
}

/// Adds the tables of `reads_in`.
fn add_reads(ts: &mut Vec<BlockColumn>, w: &StateWritePlan)
    ensures
        reads_in(final(ts)@, *w),
        final(ts)@.len() >= old(ts)@.len() && forall|i: int|
            0 <= i < old(ts)@.len() ==> #[trigger] final(ts)@[i] == old(ts)@[i],
{
    let (requests, one_unit) = (w.requests as usize, w.in_one_table());
    if !one_unit {
        ts.push(
            BlockColumn {
                at: pack(w.from_at, requests, w.kind),
                what: ColumnContent::Read(w.store, ReadWord::From),
            },
        );
    }
    let ghost n = ts@.len() as int;
    ts.push(
        BlockColumn {
            at: pack(w.has_at, requests, w.has_kind),
            what: ColumnContent::Read(w.store, ReadWord::Has),
        },
    );
    proof {
        reveal(reads_in);
        assert(!one_unit ==> ts@[n - 1].what is Read);
        assert(ts@[n].what is Read);
    }
}

/// Adds the tables of `optional_columns_listed`.
fn add_ends(ts: &mut Vec<BlockColumn>, w: &StateWritePlan)
    requires
        w.requests < usize::MAX,
    ensures
        optional_columns_listed(final(ts)@, *w),
        final(ts)@.len() >= old(ts)@.len() && forall|i: int|
            0 <= i < old(ts)@.len() ==> #[trigger] final(ts)@[i] == old(ts)@[i],
{
    let requests = w.requests as usize;
    let ghost c = ts@.len() as int;
    if let Some(at) = w.cell_at {
        ts.push(
            BlockColumn {
                at: pack(at, requests, w.kind),
                what: ColumnContent::Read(w.store, ReadWord::Cell),
            },
        );
    }
    let ghost m = ts@.len() as int;
    if let Some((at, kind)) = w.starts_at {
        ts.push(BlockColumn { at: pack(at, requests + 1, kind), what: ColumnContent::Starts });
    }
    proof {
        reveal(optional_columns_listed);
        if w.cell_at is Some {
            assert(ts@[c].what is Read);
        }
        if w.starts_at is Some {
            assert(ts@[m].what is Starts);
        }
    }
}

/// The three parts together are the store's tables.
proof fn lemma_state_parts(
    ts: (Seq<BlockColumn>, Seq<BlockColumn>, Seq<BlockColumn>),
    w: StateWritePlan,
)
    requires
        w.requests < usize::MAX && w.requests * w.keeps <= usize::MAX && reads_in(ts.0, w)
            && units_in(ts.1, w, unit_asks_of(w)) && optional_columns_listed(ts.2, w),
        ts.0.len() <= ts.1.len() <= ts.2.len(),
        forall|i: int| 0 <= i < ts.0.len() ==> #[trigger] ts.1[i] == ts.0[i],
        forall|i: int| 0 <= i < ts.1.len() ==> #[trigger] ts.2[i] == ts.1[i],
    ensures
        state_in(ts.2, w),
{
    assert(reads_in(ts.2, w)) by {
        assert forall|i: int| 0 <= i < ts.0.len() implies #[trigger] ts.2[i] == ts.0[i] by {
            assert(ts.1[i] == ts.0[i]);
        }
        lemma_more(ts.0, ts.2);
        reveal(reads_in);
    }
    assert(units_in(ts.2, w, unit_asks_of(w))) by {
        lemma_more(ts.1, ts.2);
    }
    reveal(reads_in);
    reveal(optional_columns_listed);
    reveal(state_in);
}

/// Adds the tables of a store of units to the list.
fn add_state(ts: &mut Vec<BlockColumn>, w: &StateWritePlan) -> (r: Option<()>)
    ensures
        r is Some ==> state_in(final(ts)@, *w),
        final(ts)@.len() >= old(ts)@.len() && forall|i: int|
            0 <= i < old(ts)@.len() ==> #[trigger] final(ts)@[i] == old(ts)@[i],
{
    let places = (w.requests as usize).checked_mul(w.keeps as usize)?;
    if w.requests as usize == usize::MAX {
        return None;
    }
    let asks = UnitAsks {
        keeps: w.keeps,
        one_step: w.starts_at.is_none(),
        one_cell: w.cell_at.is_none(),
    };
    let ghost was = ts@;
    add_reads(ts, w);
    let ghost read = ts@;
    add_units(ts, w, places, asks)?;
    let ghost with_units = ts@;
    add_ends(ts, w);
    proof {
        lemma_state_parts((read, with_units, ts@), *w);
        assert forall|i: int| 0 <= i < was.len() implies #[trigger] ts@[i] == was[i] by {
            assert(with_units[i] == read[i]);
        }
    }
    Some(())
}

/// How many items of `item_bytes` bytes lie in the input's part: whole items from its first byte
/// on, as many as fit.
fn items_of(s: &LeafWriteSpec, item_bytes: usize) -> (r: Option<usize>)
    requires
        item_bytes > 0,
    ensures
        r matches Some(n) ==> n > 0 ==> s.span_start + (n - 1) * s.row_stride + item_bytes
            <= s.span_end,
        r matches Some(n) ==> s.span_start + n * s.row_stride + item_bytes > s.span_end,
{
    let bytes = s.span_end.checked_sub(s.span_start)?;
    if bytes == 0 {
        return Some(0);
    }
    if s.row_stride == 0 || bytes < item_bytes {
        return None;
    }
    let more = (bytes - item_bytes) / s.row_stride;
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(
            bytes - item_bytes,
            s.row_stride as int,
        );
        vstd::arithmetic::mul::lemma_mul_is_commutative(more as int, s.row_stride as int);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
            s.row_stride as int,
            more as int,
            1,
        );
    }
    more.checked_add(1)
}

/// Adds the elements of input `x` to the list.
fn add_leaf(ts: &mut Vec<BlockColumn>, s: &LeafWriteSpec, x: usize) -> (r: Option<()>)
    ensures
        r is Some ==> leaf_in(final(ts)@, *s, x as int),
        final(ts)@.len() >= old(ts)@.len() && forall|i: int|
            0 <= i < old(ts)@.len() ==> #[trigger] final(ts)@[i] == old(ts)@[i],
{
    proof {
        reveal(leaf_in);
    }
    if s.elem_stride != kind_width(&s.kind) as usize || s.elem_count == 0 {
        return None;
    }
    let item_bytes = s.elem_count.checked_mul(s.elem_stride)?;
    proof {
        vstd::arithmetic::mul::lemma_mul_strictly_positive(
            s.elem_count as int,
            s.elem_stride as int,
        );
    }
    let n = items_of(s, item_bytes)?;
    // More elements than a batched request gives as numbers: this is a value, and its record
    // computes it alone.
    if s.elem_count > FEW && n == 1 && !s.picked_only {
        let ghost at = ts@.len() as int;
        ts.push(
            BlockColumn {
                at: pack(s.span_start, s.elem_count, s.kind),
                what: ColumnContent::Whole(x, s.elem_count),
            },
        );
        proof {
            reveal(whole_in);
            assert(ts@[at].what is Whole);
        }
        return Some(());
    }
    let mut j: usize = 0;
    while j < s.elem_count
        invariant
            j <= s.elem_count && s.elem_stride == word_width(s.kind.den()) && s.elem_count > 0,
            n > 0 ==> s.span_start + (n - 1) * s.row_stride + s.elem_count * s.elem_stride
                <= s.span_end,
            s.span_start + n * s.row_stride + s.elem_count * s.elem_stride > s.span_end,
            ts@.len() >= old(ts)@.len() && forall|i: int|
                0 <= i < old(ts)@.len() ==> #[trigger] ts@[i] == old(ts)@[i],
            forall|k: int| 0 <= k < j ==> #[trigger] element_in(ts@, *s, x as int, k),
        decreases s.elem_count - j,
    {
        let at = j.checked_mul(s.elem_stride)?.checked_add(s.span_start)?;
        let t = BlockColumn {
            at: Column { at, step: s.row_stride, n, kind: s.kind },
            what: ColumnContent::Leaf(x, s.picked_only, j),
        };
        let ghost before = ts@;
        ts.push(t);
        proof {
            lemma_more(before, ts@);
            assert(element_in(ts@, *s, x as int, j as int)) by {
                reveal(element_in);
                assert(element_is(ts@[before.len() as int], *s, x as int, j as int));
            }
        }
        j += 1;
    }
    Some(())
}

/// Adds the two additional tables of each store that is read a window back.
fn add_windows(ts: &mut Vec<BlockColumn>, w: &PlanBlockWriter) -> (r: Option<()>)
    ensures
        r is Some ==> forall|i: int|
            0 <= i < w.windows_plan@.len() ==> #[trigger] plan_window_in(final(ts)@, *w, i),
        final(ts)@.len() >= old(ts)@.len() && forall|i: int|
            0 <= i < old(ts)@.len() ==> #[trigger] final(ts)@[i] == old(ts)@[i],
{
    let mut i: usize = 0;
    while i < w.windows_plan.len()
        invariant
            i <= w.windows_plan@.len() && forall|k: int|
                0 <= k < i ==> #[trigger] plan_window_in(ts@, *w, k),
            ts@.len() >= old(ts)@.len() && forall|i: int|
                0 <= i < old(ts)@.len() ==> #[trigger] ts@[i] == old(ts)@[i],
        decreases w.windows_plan@.len() - i,
    {
        let ghost before = ts@;
        let x = &w.windows_plan[i];
        if x.store >= w.cells_plans.len() {
            return None;
        }
        let at = &w.cells_plans[x.store];
        ts.push(
            BlockColumn {
                at: pack(x.listed.0, at.requests as usize, x.listed.1),
                what: ColumnContent::Listed(x.store, at.cells),
            },
        );
        ts.push(
            BlockColumn {
                at: pack(x.low.0, at.tokens as usize, x.low.1),
                what: ColumnContent::ByStep(StepWord::Low(x.back)),
            },
        );
        proof {
            lemma_more(before, ts@);
            assert(window_in(ts@, *x, *at)) by {
                reveal(window_in);
                assert(ts@[before.len() as int].what is Listed && ts@[before.len() as int
                    + 1].what is ByStep);
            }
            assert forall|k: int| 0 <= k < i + 1 implies #[trigger] plan_window_in(ts@, *w, k) by {
                if k < i {
                    assert(plan_window_in(before, *w, k));
                }
            }
        }
        i += 1;
    }
    Some(())
}

/// Whether each list of blocks has a table.
fn all_used(p: &RunsWritePlan) -> (r: bool)
    ensures
        r ==> forall|i: int| 0 <= i < p.lists@.len() ==> #[trigger] has_table(*p, i),
{
    let mut i: usize = 0;
    while i < p.lists.len()
        invariant
            forall|x: int| 0 <= x < i ==> #[trigger] has_table(*p, x),
        decreases p.lists@.len() - i,
    {
        let mut j: usize = 0;
        while j < p.tables.len() && p.tables[j].list != i
            invariant
                j <= p.tables@.len(),
            decreases p.tables@.len() - j,
        {
            j += 1;
        }
        if j == p.tables.len() {
            return false;
        }
        assert(has_table(*p, i as int)) by {
            reveal(has_table);
            assert(list_used(*p, i as int, j as int));
        }
        i += 1;
    }
    true
}

/// Adds the tables of the plan's lists of blocks.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
fn add_lists(ts: &mut Vec<BlockColumn>, p: &RunsWritePlan) -> (r: Option<()>)
    ensures
        r is Some ==> lists_in(final(ts)@, *p),
        final(ts)@.len() >= old(ts)@.len() && forall|i: int|
            0 <= i < old(ts)@.len() ==> #[trigger] final(ts)@[i] == old(ts)@[i],
{
    if !all_used(p) {
        return None;
    }
    let mut j: usize = 0;
    while j < p.tables.len()
        invariant
            j <= p.tables@.len() && forall|k: int| 0 <= k < j ==> #[trigger] list_in(ts@, *p, k),
            ts@.len() >= old(ts)@.len() && forall|i: int|
                0 <= i < old(ts)@.len() ==> #[trigger] ts@[i] == old(ts)@[i],
        decreases p.tables@.len() - j,
    {
        let ghost before = ts@;
        let t = p.tables[j];
        if t.list >= p.lists.len() || t.step % kind_width(&t.kind) as usize != 0 {
            return None;
        }
        ts.push(
            BlockColumn {
                at: Column { at: t.at, step: t.step, n: t.n as usize, kind: t.kind },
                what: ColumnContent::List(t, p.lists[t.list]),
            },
        );
        proof {
            lemma_more(before, ts@);
            assert forall|k: int| 0 <= k < j + 1 implies #[trigger] list_in(ts@, *p, k) by {
                if k < j {
                    assert(list_in(before, *p, k));
                } else {
                    assert(ts@[before.len() as int].what is List);
                }
            }
        }
        j += 1;
    }
    proof {
        reveal(lists_in);
    }
    Some(())
}

/// Adds the tables of the stores of units and the constants.
fn add_plain(ts: &mut Vec<BlockColumn>, w: &PlanBlockWriter) -> (r: Option<()>)
    ensures
        r is Some ==> forall|i: int|
            0 <= i < w.states_plan@.len() ==> #[trigger] state_in(final(ts)@, w.states_plan@[i]),
        r is Some ==> forall|i: int|
            0 <= i < w.consts_plan@.len() ==> #[trigger] const_in(final(ts)@, w.consts_plan@[i]),
        final(ts)@.len() >= old(ts)@.len() && forall|i: int|
            0 <= i < old(ts)@.len() ==> #[trigger] final(ts)@[i] == old(ts)@[i],
{
    let mut g: usize = 0;
    while g < w.states_plan.len()
        invariant
            g <= w.states_plan@.len() && forall|k: int|
                0 <= k < g ==> #[trigger] state_in(ts@, w.states_plan@[k]),
            ts@.len() >= old(ts)@.len() && forall|i: int|
                0 <= i < old(ts)@.len() ==> #[trigger] ts@[i] == old(ts)@[i],
        decreases w.states_plan@.len() - g,
    {
        let ghost before = ts@;
        add_state(ts, &w.states_plan[g])?;
        proof {
            lemma_more(before, ts@);
        }
        g += 1;
    }
    let mut i: usize = 0;
    while i < w.consts_plan.len()
        invariant
            i <= w.consts_plan@.len() && forall|k: int|
                0 <= k < i ==> #[trigger] const_in(ts@, w.consts_plan@[k]),
            forall|k: int|
                0 <= k < w.states_plan@.len() ==> #[trigger] state_in(ts@, w.states_plan@[k]),
            ts@.len() >= old(ts)@.len() && forall|i: int|
                0 <= i < old(ts)@.len() ==> #[trigger] ts@[i] == old(ts)@[i],
        decreases w.consts_plan@.len() - i,
    {
        let ghost before = ts@;
        let c = &w.consts_plan[i];
        ts.push(BlockColumn { at: pack(c.at, 1, c.kind), what: ColumnContent::Word(c.value) });
        proof {
            lemma_more(before, ts@);
            assert forall|k: int| 0 <= k < i + 1 implies #[trigger] const_in(
                ts@,
                w.consts_plan@[k],
            ) by {
                if k < i {
                    assert(const_in(before, w.consts_plan@[k]));
                } else {
                    assert(ts@[before.len() as int].what is Word);
                }
            }
        }
        i += 1;
    }
    Some(())
}

/// Adds the tables that divide the requests between two kernels.
fn add_beside(ts: &mut Vec<BlockColumn>, p: &[SplitListTable])
    ensures
        forall|i: int| 0 <= i < p@.len() ==> #[trigger] beside_in(final(ts)@, p@[i]),
        final(ts)@.len() >= old(ts)@.len() && forall|i: int|
            0 <= i < old(ts)@.len() ==> #[trigger] final(ts)@[i] == old(ts)@[i],
{
    let mut i: usize = 0;
    while i < p.len()
        invariant
            i <= p@.len() && forall|k: int| 0 <= k < i ==> #[trigger] beside_in(ts@, p@[k]),
            ts@.len() >= old(ts)@.len() && forall|i: int|
                0 <= i < old(ts)@.len() ==> #[trigger] ts@[i] == old(ts)@[i],
        decreases p@.len() - i,
    {
        let ghost before = ts@;
        let t = p[i];
        ts.push(
            BlockColumn { at: pack(t.at, t.n as usize, t.kind), what: ColumnContent::Beside(t) },
        );
        proof {
            lemma_more(before, ts@);
            assert forall|k: int| 0 <= k < i + 1 implies #[trigger] beside_in(ts@, p@[k]) by {
                if k < i {
                    assert(beside_in(before, p@[k]));
                } else {
                    assert(ts@[before.len() as int].what is Beside);
                }
            }
        }
        i += 1;
    }
}

/// Adds the two columns of the feed table, for a plan that has it.
fn add_feed(ts: &mut Vec<BlockColumn>, f: &Option<FeedWritePlan>)
    ensures
        *f matches Some(k) ==> feed_in(final(ts)@, k),
        final(ts)@.len() >= old(ts)@.len() && forall|i: int|
            0 <= i < old(ts)@.len() ==> #[trigger] final(ts)@[i] == old(ts)@[i],
{
    if let Some(k) = f {
        let ghost n = ts@.len() as int;
        ts.push(
            BlockColumn {
                at: pack(k.has_at, k.tokens as usize, WordKindData::I32),
                what: ColumnContent::Feed(FeedColumn::Has),
            },
        );
        ts.push(
            BlockColumn {
                at: pack(k.src_at, k.tokens as usize, WordKindData::I32),
                what: ColumnContent::Feed(FeedColumn::Src),
            },
        );
        proof {
            reveal(feed_in);
            assert(ts@[n].what is Feed && ts@[n + 1].what is Feed);
        }
    }
}

/// Adds one column of the tables of auxiliary inputs and groups.
fn add_word(ts: &mut Vec<BlockColumn>, at: usize, n: u32, w: AuxiliaryInputColumn)
    ensures
        aux_inputs_at(final(ts)@, at, n, w),
        final(ts)@.len() >= old(ts)@.len() && forall|i: int|
            0 <= i < old(ts)@.len() ==> #[trigger] final(ts)@[i] == old(ts)@[i],
        forall|t: BlockColumn| #[trigger] old(ts)@.contains(t) ==> final(ts)@.contains(t),
{
    let ghost before = ts@;
    ts.push(
        BlockColumn {
            at: pack(at, n as usize, WordKindData::I32),
            what: ColumnContent::AuxiliaryInput(w),
        },
    );
    proof {
        lemma_more(before, ts@);
        assert(ts@[before.len() as int].what is AuxiliaryInput);
    }
}

/// Adds the columns of the tables of auxiliary inputs and groups, for a plan that has them.
fn add_aux_inputs(ts: &mut Vec<BlockColumn>, w: &Option<AuxiliaryInputWritePlan>)
    ensures
        *w matches Some(k) ==> aux_inputs_in(final(ts)@, k),
        final(ts)@.len() >= old(ts)@.len() && forall|i: int|
            0 <= i < old(ts)@.len() ==> #[trigger] final(ts)@[i] == old(ts)@[i],
{
    let Some(k) = w else { return };
    if let Some(v) = &k.values {
        add_word(ts, v.has_at, k.tokens, AuxiliaryInputColumn::Has);
        add_word(ts, v.unit_at, k.tokens, AuxiliaryInputColumn::Unit);
        if let Some(at) = v.at_at {
            add_word(ts, at, k.tokens, AuxiliaryInputColumn::ValueIndex);
        }
    }
    if let Some(g) = &k.groups {
        add_word(ts, g.high_at, k.tokens, AuxiliaryInputColumn::High);
        add_word(ts, g.req_at, k.tokens, AuxiliaryInputColumn::Req);
        add_word(ts, g.pos_at, k.tokens, AuxiliaryInputColumn::Pos);
    }
    proof {
        reveal(aux_inputs_in);
    }
}

/// Adds `n` words of a list of the record's groups, from byte `at` on, unless another kernel's list
/// has them already.
fn add_group_word(ts: &mut Vec<BlockColumn>, at: usize, n: usize, w: GroupWord)
    ensures
        final(ts)@.len() >= old(ts)@.len() && forall|i: int|
            0 <= i < old(ts)@.len() ==> #[trigger] final(ts)@[i] == old(ts)@[i],
{
    let mut k: usize = 0;
    while k < ts.len()
        invariant
            ts@ == old(ts)@,
        decreases ts@.len() - k,
    {
        if let ColumnContent::Groups(_, _) = ts[k].what {
            if ts[k].at.at == at {
                return;
            }
        }
        k += 1;
    }
    ts.push(BlockColumn { at: pack(at, n, WordKindData::I32), what: ColumnContent::Groups(w, n) });
}

/// Adds the lists of the record's groups. `None`: the number of words does not fit a `usize`.
fn add_group_lists(ts: &mut Vec<BlockColumn>, gs: &[GroupsListPlan]) -> (r: Option<()>)
    ensures
        final(ts)@.len() >= old(ts)@.len() && forall|i: int|
            0 <= i < old(ts)@.len() ==> #[trigger] final(ts)@[i] == old(ts)@[i],
{
    let mut i: usize = 0;
    while i < gs.len()
        invariant
            ts@.len() >= old(ts)@.len() && forall|i: int|
                0 <= i < old(ts)@.len() ==> #[trigger] ts@[i] == old(ts)@[i],
        decreases gs@.len() - i,
    {
        let x = &gs[i];
        let base = match x.from {
            Some((at, base)) => {
                add_group_word(ts, at, x.requests as usize, GroupWord::From(base));
                Some(base)
            },
            None => None,
        };
        let words = (x.requests as usize).checked_mul(x.most as usize)?.checked_mul(2)?;
        add_group_word(ts, x.runs, words, GroupWord::Runs(x.most, base));
        i += 1;
    }
    Some(())
}

/// Adds the tables that go by the numbers of the batch.
fn add_numbers(ts: &mut Vec<BlockColumn>, xs: &[NumbersPlan])
    ensures
        final(ts)@.len() >= old(ts)@.len() && forall|i: int|
            0 <= i < old(ts)@.len() ==> #[trigger] final(ts)@[i] == old(ts)@[i],
{
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            ts@.len() >= old(ts)@.len() && forall|i: int|
                0 <= i < old(ts)@.len() ==> #[trigger] ts@[i] == old(ts)@[i],
        decreases xs@.len() - i,
    {
        let x = &xs[i];
        ts.push(
            BlockColumn {
                at: pack(x.at, x.words as usize, x.kind),
                what: match x.what {
                    NumberWord::Step(w) => ColumnContent::ByStep(w),
                    NumberWord::ClosedBefore(block) => ColumnContent::ClosedBefore(block),
                    NumberWord::List(l) => ColumnContent::Entries(l, x.words as usize),
                },
            },
        );
        i += 1;
    }
}

/// **The list of the plan's tables**, made once for each plan. `None`: no column describes some
/// table, two tables share a byte, or one leaves the block.
pub fn tables_of(w: &PlanBlockWriter) -> (r: Option<Vec<BlockColumn>>)
    ensures
        r matches Some(ts) ==> tables_right(ts@, *w) && laid_out(columns(ts@), w.block_len as int),
{
    proof {
        reveal(tables_right);
    }
    let mut ts: Vec<BlockColumn> = Vec::new();
    let mut e: usize = 0;
    while e < w.cells_plans.len()
        invariant
            e <= w.cells_plans@.len(),
            forall|k: int| 0 <= k < e ==> #[trigger] store_in(ts@, w.cells_plans@[k], k as usize),
        decreases w.cells_plans@.len() - e,
    {
        let ghost before = ts@;
        add_store(&mut ts, &w.cells_plans[e], e)?;
        proof {
            lemma_more(before, ts@);
        }
        e += 1;
    }
    let ghost stores = ts@;
    if let Some(k) = &w.picks_plan {
        ts.push(
            BlockColumn { at: pack(k.at, k.entries as usize, k.kind), what: ColumnContent::Picks },
        );
        assert(ts@[stores.len() as int].what is Picks);
    }
    proof {
        lemma_more(stores, ts@);
    }
    let mut x: usize = 0;
    while x < w.leaves_plan.len()
        invariant
            x <= w.leaves_plan@.len() && picks_in(ts@, w.picks_plan),
            forall|k: int|
                0 <= k < w.cells_plans@.len() ==> #[trigger] store_in(
                    ts@,
                    w.cells_plans@[k],
                    k as usize,
                ),
            forall|k: int| 0 <= k < x ==> #[trigger] leaf_in(ts@, w.leaves_plan@[k], k),
        decreases w.leaves_plan@.len() - x,
    {
        let ghost before = ts@;
        add_leaf(&mut ts, &w.leaves_plan[x], x)?;
        proof {
            lemma_more(before, ts@);
        }
        x += 1;
    }
    let ghost leaves = ts@;
    add_plain(&mut ts, w)?;
    let ghost plain = ts@;
    add_windows(&mut ts, w)?;
    let ghost windows = ts@;
    add_feed(&mut ts, &w.feed_plan);
    let ghost feeds = ts@;
    add_aux_inputs(&mut ts, &w.aux_inputs_plan);
    let ghost before_feed = ts@;
    add_group_lists(&mut ts, w.groups_plan.as_slice())?;
    add_numbers(&mut ts, w.numbers_plan.as_slice());
    let ghost fed = ts@;
    add_beside(&mut ts, w.beside_plan.as_slice());
    let ghost parted = ts@;
    add_lists(&mut ts, &w.runs_plan)?;
    proof {
        lemma_more(leaves, plain);
        lemma_more(plain, windows);
        lemma_more(windows, feeds);
        lemma_more(feeds, before_feed);
        lemma_more(before_feed, fed);
        lemma_more(fed, parted);
        lemma_more(parted, ts@);
        assert forall|i: int| 0 <= i < w.beside_plan@.len() implies #[trigger] beside_in(
            ts@,
            w.beside_plan@[i],
        ) by {
            assert(beside_in(parted, w.beside_plan@[i]));
        }
        assert(w.feed_plan matches Some(k) ==> feed_in(ts@, k)) by {
            reveal(feed_in);
        }
        assert(w.aux_inputs_plan matches Some(k) ==> aux_inputs_in(ts@, k)) by {
            reveal(aux_inputs_in);
        }
        assert forall|i: int| 0 <= i < w.windows_plan@.len() implies #[trigger] plan_window_in(
            ts@,
            *w,
            i,
        ) by {
            assert(plan_window_in(windows, *w, i));
            assert(plan_window_in(feeds, *w, i));
            assert(plan_window_in(before_feed, *w, i));
            assert(plan_window_in(fed, *w, i));
            assert(plan_window_in(parted, *w, i));
        }
        assert forall|k: int| 0 <= k < w.consts_plan@.len() implies #[trigger] const_in(
            ts@,
            w.consts_plan@[k],
        ) by {
            assert(const_in(plain, w.consts_plan@[k]));
            assert(const_in(windows, w.consts_plan@[k]));
            assert(const_in(feeds, w.consts_plan@[k]));
            assert(const_in(before_feed, w.consts_plan@[k]));
            assert(const_in(fed, w.consts_plan@[k]));
            assert(const_in(parted, w.consts_plan@[k]));
        }
    }
    let mut cs: Vec<Column> = Vec::new();
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len() && cs@.len() == i && forall|k: int|
                0 <= k < i ==> #[trigger] cs@[k] == ts@[k].at,
        decreases ts@.len() - i,
    {
        cs.push(ts[i].at);
        i += 1;
    }
    assert(cs@ =~= columns(ts@));
    if columns_apart(cs.as_slice(), w.block_len) {
        Some(ts)
    } else {
        None
    }
}

} // verus!
