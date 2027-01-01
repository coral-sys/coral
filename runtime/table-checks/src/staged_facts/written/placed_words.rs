//! **The words of a table that the block holds at one of its parts.** The record check says each
//! table's meaning of the block's own words: `block_words` for one table (and each table of
//! auxiliary inputs, `aux_in`), and for a store's tables and its units the byte columns at which a
//! writer puts them (`cells_place`, `state_place`), read by the writer's own word functions
//! (`cells_of`, `store_words_of`). No memory is named there.
//!
//! One placement lemma for each kind of table carries the words to a memory: a memory that holds
//! the block at its parts has those words at the table's place (`lemma_placed_table`,
//! `lemma_cells_placed`, `lemma_units_placed`), and a device's copy of a part
//! has them at the same words of its buffer (`lemma_table_copied`). The writer side
//! (`lemma_block_words`, `lemma_cells_place`, `lemma_state_place`, `lemma_aux_in`) shows that the
//! chosen columns are the writer's.
#[cfg(verus_keep_ghost)]
use super::super::{
    page_words::{lemma_table_words, table_word, table_words},
    record_aux_inputs::{AuxWords, AuxiliaryInputTables},
    record_cells::{cells_at, CellTables},
    cell_facts::lemma_parts_inside,
    record_check::{block_in, part_in_memory, parts_apart, parts_cover, parts_inside, InboxPart},
    record_open::within_copy,
    record_feed::FeedAt,
    record_states::{room, store_words_at, StoreTables},
    record_write_states::{starts_for, state_for, word_for, StateWritePlan},
    record_writer::{
        aux_inputs_for, cells_for, lies_in, placed, AuxiliaryInputWritePlan, CellsWritePlan,
    },
};
#[cfg(verus_keep_ghost)]
use super::{
    aux_inputs::{aux_of, column_there},
    cells::cells_of,
    lemma_placed_word,
    states::{store_words_of, units_room},
};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, lemma_words_of, step_of, word_of, words_of, Column};
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_read::TableAt;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{word_width, Args, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// **The words of a placed table are its words in the block**, in every memory that holds the
/// block.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_placed_words(
    m: Mem,
    args: Args,
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    t: TableAt,
    c: Column,
)
    requires
        block_in(m, args, parts, b),
        parts_inside(parts, b.len() as int),
        placed(parts, t, c.kind, c.n as int, c.at as int),
        c.step == step_of(c.kind),
    ensures
        table_words(m, args, t, c.kind, c.n as nat) == Some(words_of(b, c)),
{
    lemma_words_of(b, c);
    assert forall|i: int| 0 <= i < c.n implies #[trigger] table_word(m, args, t, c.kind, i) == Some(
        words_of(b, c)[i],
    ) by {
        lemma_placed_word(m, args, parts, b, t, c, i);
    }
    lemma_table_words(m, args, t, c.kind, words_of(b, c));
}

/// A placed table starts inside a `usize` and has no more words than a `usize` counts: it lies in
/// a part.
pub(in crate::staged_facts) proof fn lemma_placed_fits(
    parts: Seq<InboxPart>,
    t: TableAt,
    kind: WordKindData,
    n: int,
    from: int,
)
    requires
        placed(parts, t, kind, n, from),
        0 <= n,
    ensures
        0 <= from <= usize::MAX && n <= usize::MAX,
{
    reveal(placed);
    let k = word_width(kind.den()) as int;
    let i = choose|i: int| 0 <= i < parts.len() && #[trigger] lies_in(parts[i], t, kind, n, from);
    vstd::arithmetic::mul::lemma_mul_inequality(1, k, n);
    vstd::arithmetic::mul::lemma_mul_is_commutative(k, n);
    vstd::arithmetic::mul::lemma_mul_nonnegative(t.at as int, k);
    vstd::arithmetic::mul::lemma_mul_nonnegative(n, k);
}

/// The last of `parts` in buffer `buf`.
spec fn part_in(parts: Seq<InboxPart>, buf: u64) -> Option<int>
    decreases parts.len(),
{
    if parts.len() == 0 {
        None
    } else if parts.last().buffer.0 == buf {
        Some(parts.len() - 1)
    } else {
        part_in(parts.drop_last(), buf)
    }
}

/// `part_in` names a part in the buffer.
proof fn lemma_part_in(parts: Seq<InboxPart>, buf: u64)
    ensures
        part_in(parts, buf) matches Some(i) ==> 0 <= i < parts.len() && parts[i].buffer.0 == buf,
    decreases parts.len(),
{
    if parts.len() > 0 && parts.last().buffer.0 != buf {
        lemma_part_in(parts.drop_last(), buf);
    }
}

/// Where each part has a buffer of its own, `part_in` names the part in the buffer.
proof fn lemma_part_in_once(parts: Seq<InboxPart>, buf: u64, j: int)
    requires
        forall|i: int, k: int|
            0 <= i < k < parts.len() ==> (#[trigger] parts[i]).buffer != (
            #[trigger] parts[k]).buffer,
        0 <= j < parts.len() && parts[j].buffer.0 == buf,
    ensures
        part_in(parts, buf) == Some(j),
    decreases parts.len(),
{
    let last = parts.len() - 1;
    if j < last {
        assert(parts[j].buffer != parts[last].buffer);
        let d = parts.drop_last();
        assert forall|i: int, k: int| 0 <= i < k < d.len() implies (#[trigger] d[i]).buffer != (
        #[trigger] d[k]).buffer by {
            assert(d[i] == parts[i] && d[k] == parts[k]);
        }
        lemma_part_in_once(d, buf, j);
    }
}

/// **The first byte of the `n` words of `kind` of table `t` in the block**, where the part in the
/// table's buffer holds them all.
pub closed spec fn place_at(
    parts: Seq<InboxPart>,
    t: TableAt,
    kind: WordKindData,
    n: int,
) -> Option<int> {
    match part_in(parts, t.buf) {
        Some(i) => {
            let from = parts[i].start + t.at * word_width(kind.den());
            if lies_in(parts[i], t, kind, n, from) {
                Some(from)
            } else {
                None
            }
        },
        None => None,
    }
}

/// The place of a table is where it lies, inside a `usize`.
proof fn lemma_place_at(parts: Seq<InboxPart>, t: TableAt, kind: WordKindData, n: int)
    requires
        0 <= n,
    ensures
        place_at(parts, t, kind, n) matches Some(f) ==> placed(parts, t, kind, n, f) && 0 <= f
            <= usize::MAX && n <= usize::MAX,
{
    lemma_part_in(parts, t.buf);
    if let Some(f) = place_at(parts, t, kind, n) {
        let i = part_in(parts, t.buf)->0;
        assert(lies_in(parts[i], t, kind, n, f));
        reveal(placed);
        lemma_placed_fits(parts, t, kind, n, f);
    }
}

/// **A table lies at one place of the block**: the parts are in buffers of their own, so the place
/// of a placed table is its place.
proof fn lemma_place_at_once(
    parts: Seq<InboxPart>,
    t: TableAt,
    kind: WordKindData,
    n: int,
    from: int,
)
    requires
        parts_apart(parts),
        placed(parts, t, kind, n, from),
    ensures
        place_at(parts, t, kind, n) == Some(from),
{
    reveal(placed);
    reveal(parts_apart);
    let j = choose|j: int| 0 <= j < parts.len() && #[trigger] lies_in(parts[j], t, kind, n, from);
    lemma_part_in_once(parts, t.buf, j);
}

/// **The `n` words of `kind` of table `t` in the block**, where one of `parts` holds them all; none
/// where no part does.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub closed spec fn block_words(
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    t: TableAt,
    kind: WordKindData,
    n: nat,
) -> Option<Seq<int>> {
    match place_at(parts, t, kind, n as int) {
        Some(f) => Some(words_of(b, column_at(f as usize, kind, n as int))),
        None => None,
    }
}

/// **The words of a table that a writer puts at byte `from` are the block's words of the table.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_block_words(
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    t: TableAt,
    kind: WordKindData,
    n: nat,
    from: int,
)
    requires
        parts_apart(parts),
        placed(parts, t, kind, n as int, from),
    ensures
        block_words(parts, b, t, kind, n) == Some(
            words_of(b, column_at(from as usize, kind, n as int)),
        ),
{
    lemma_place_at_once(parts, t, kind, n as int, from);
}

/// **Placement of one table: a memory that holds the block at its parts has the table's words of
/// the block at the table's place.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub proof fn lemma_placed_table(
    m: Mem,
    args: Args,
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    t: TableAt,
    kind: WordKindData,
    n: nat,
)
    requires
        block_in(m, args, parts, b) && parts_inside(parts, b.len() as int),
        block_words(parts, b, t, kind, n) is Some,
    ensures
        table_words(m, args, t, kind, n) == block_words(parts, b, t, kind, n),
{
    lemma_place_at(parts, t, kind, n as int);
    let from = place_at(parts, t, kind, n as int)->0;
    lemma_placed_words(m, args, parts, b, t, column_at(from as usize, kind, n as int));
}

/// **The words of the feed table in the block**, both parts, where parts hold them.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
// verus-lint: allow(no-new-open-spec): two tables' words, which every reader of the feed unfolds
pub open spec fn feed_in(parts: Seq<InboxPart>, b: Seq<u8>, f: FeedAt) -> Option<
    (Seq<int>, Seq<int>),
> {
    match (
        block_words(parts, b, f.has, WordKindData::I32, f.tokens as nat),
        block_words(parts, b, f.src, WordKindData::I32, f.tokens as nat),
    ) {
        (Some(h), Some(s)) => Some((h, s)),
        _ => None,
    }
}

/// **Where a store's tables `t` lie in the block**, as the byte columns of a writer of them, where
/// parts hold them all.
pub closed spec fn cells_place(parts: Seq<InboxPart>, t: CellTables) -> Option<CellsWritePlan> {
    let n = t.requests as int;
    let first = match t.window {
        Some(x) => match place_at(parts, x.first, t.kind, n) {
            Some(f) => Some(Some(f as usize)),
            None => None,
        },
        None => Some(None),
    };
    match (
        place_at(parts, t.starts, t.kind, n + 1),
        place_at(parts, t.lens, t.kind, n),
        place_at(parts, t.slots, t.slot_kind, t.tokens as int),
        first,
    ) {
        (Some(s), Some(l), Some(k), Some(f)) => Some(
            CellsWritePlan {
                starts_at: s as usize,
                lens_at: l as usize,
                slots_at: k as usize,
                kind: t.kind,
                slot_kind: t.slot_kind,
                requests: t.requests,
                tokens: t.tokens,
                cells: t.cells,
                first_at: f,
            },
        ),
        _ => None,
    }
}

/// The columns of `cells_place` write the tables `t` where they lie.
pub(in crate::staged_facts) proof fn lemma_cells_place_for(parts: Seq<InboxPart>, t: CellTables)
    ensures
        cells_place(parts, t) matches Some(w) ==> cells_for(w, t, parts),
{
    let n = t.requests as int;
    lemma_place_at(parts, t.starts, t.kind, n + 1);
    lemma_place_at(parts, t.lens, t.kind, n);
    lemma_place_at(parts, t.slots, t.slot_kind, t.tokens as int);
    if let Some(x) = t.window {
        lemma_place_at(parts, x.first, t.kind, n);
    }
}

/// **The columns of the tables `t` are those of their writer.**
pub(in crate::staged_facts) proof fn lemma_cells_place(
    parts: Seq<InboxPart>,
    t: CellTables,
    w: CellsWritePlan,
)
    requires
        parts_apart(parts),
        cells_for(w, t, parts),
    ensures
        cells_place(parts, t) == Some(w),
{
    let n = t.requests as int;
    lemma_place_at_once(parts, t.starts, t.kind, n + 1, w.starts_at as int);
    lemma_place_at_once(parts, t.lens, t.kind, n, w.lens_at as int);
    lemma_place_at_once(parts, t.slots, t.slot_kind, t.tokens as int, w.slots_at as int);
    if let Some(x) = t.window {
        lemma_place_at_once(parts, x.first, t.kind, n, (w.first_at->0) as int);
    }
}

/// The starts have no more words than a `usize` counts: they lie in a part.
proof fn lemma_starts_fit(w: CellsWritePlan, t: CellTables, parts: Seq<InboxPart>)
    requires
        cells_for(w, t, parts),
    ensures
        w.requests + 1 <= usize::MAX,
{
    lemma_placed_fits(parts, t.starts, t.kind, t.requests + 1, w.starts_at as int);
}

/// **Placement of a store's tables: a memory that holds the block has the words of the block at
/// the tables' places.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub proof fn lemma_cells_placed(
    m: Mem,
    args: Args,
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    t: CellTables,
)
    requires
        block_in(m, args, parts, b) && parts_inside(parts, b.len() as int),
        cells_place(parts, t) is Some,
    ensures
        cells_at(m, args, t) == Some(cells_of(b, cells_place(parts, t)->0)),
{
    lemma_cells_place_for(parts, t);
    let w = cells_place(parts, t)->0;
    reveal(cells_at);
    lemma_starts_fit(w, t, parts);
    lemma_placed_words(m, args, parts, b, t.starts, column_at(w.starts_at, w.kind, w.requests + 1));
    lemma_placed_words(m, args, parts, b, t.lens, column_at(w.lens_at, w.kind, w.requests as int));
    lemma_placed_words(
        m,
        args,
        parts,
        b,
        t.slots,
        column_at(w.slots_at, w.slot_kind, w.tokens as int),
    );
    if let Some(x) = t.window {
        let c = column_at(w.first_at->0, w.kind, w.requests as int);
        lemma_placed_words(m, args, parts, b, x.first, c);
    }
}

/// The place of a table that a plan may lack: none where the plan lacks it.
spec fn maybe_place(
    parts: Seq<InboxPart>,
    t: Option<TableAt>,
    kind: WordKindData,
    n: int,
) -> Option<Option<usize>> {
    match t {
        Some(x) => match place_at(parts, x, kind, n) {
            Some(f) => Some(Some(f as usize)),
            None => None,
        },
        None => Some(None),
    }
}

/// The place of a table of a kind of its own that a plan may lack, with its kind.
spec fn maybe_kind_place(
    parts: Seq<InboxPart>,
    t: Option<(TableAt, WordKindData)>,
    n: int,
) -> Option<Option<(usize, WordKindData)>> {
    match t {
        Some(x) => match place_at(parts, x.0, x.1, n) {
            Some(f) => Some(Some((f as usize, x.1))),
            None => None,
        },
        None => Some(None),
    }
}

/// **Where a store's tables of units `t` lie in the block**, as the byte columns of a writer of
/// them (which names store 0), where parts hold them all.
pub closed spec fn state_place(parts: Seq<InboxPart>, t: StoreTables) -> Option<StateWritePlan> {
    let (x, n) = (t.inbox, t.inbox.requests as int);
    match (
        place_at(parts, x.from, x.kind, n),
        place_at(parts, x.has, x.has_kind, n),
        place_at(parts, x.to, x.kind, n * x.keeps),
        maybe_place(parts, x.cell, x.kind, n),
        maybe_kind_place(parts, x.cut, n + 1),
        maybe_kind_place(parts, t.starts, n + 1),
    ) {
        (Some(from), Some(has), Some(to), Some(cell), Some(cut), Some(starts)) => Some(
            StateWritePlan {
                store: 0,
                from_at: from as usize,
                to_at: to as usize,
                cell_at: cell,
                kind: x.kind,
                has_at: has as usize,
                has_kind: x.has_kind,
                starts_at: starts,
                cut_at: cut,
                requests: x.requests,
                keeps: x.keeps,
            },
        ),
        _ => None,
    }
}

/// The place of a table that a plan may lack is where the table lies.
proof fn lemma_maybe_place(parts: Seq<InboxPart>, t: Option<TableAt>, kind: WordKindData, n: int)
    requires
        0 <= n,
    ensures
        maybe_place(parts, t, kind, n) matches Some(w) ==> word_for(w, t, (kind, n), parts),
{
    if let Some(x) = t {
        lemma_place_at(parts, x, kind, n);
    }
}

/// The place of a table of a kind of its own that a plan may lack is where the table lies.
proof fn lemma_maybe_kind_place(parts: Seq<InboxPart>, t: Option<(TableAt, WordKindData)>, n: int)
    requires
        0 <= n,
    ensures
        maybe_kind_place(parts, t, n) matches Some(w) ==> starts_for(w, t, n, parts),
{
    if let Some(x) = t {
        lemma_place_at(parts, x.0, x.1, n);
    }
}

/// The columns of `state_place` write the tables `t` where they lie.
pub(in crate::staged_facts) proof fn lemma_state_place_for(parts: Seq<InboxPart>, t: StoreTables)
    ensures
        state_place(parts, t) matches Some(w) ==> state_for(w, t, parts),
{
    let (x, n) = (t.inbox, t.inbox.requests as int);
    vstd::arithmetic::mul::lemma_mul_nonnegative(n, x.keeps as int);
    lemma_place_at(parts, x.from, x.kind, n);
    lemma_place_at(parts, x.has, x.has_kind, n);
    lemma_place_at(parts, x.to, x.kind, n * x.keeps);
    lemma_maybe_place(parts, x.cell, x.kind, n);
    lemma_maybe_kind_place(parts, x.cut, n + 1);
    lemma_maybe_kind_place(parts, t.starts, n + 1);
    if let Some(w) = state_place(parts, t) {
        assert(state_for(w, t, parts)) by {
            reveal(state_for);
        }
    }
}

/// **The columns of the tables `t` are those of their writer**, whichever store it names.
pub(in crate::staged_facts) proof fn lemma_state_place(
    parts: Seq<InboxPart>,
    t: StoreTables,
    w: StateWritePlan,
)
    requires
        parts_apart(parts),
        state_for(w, t, parts),
    ensures
        state_place(parts, t) == Some(
            StateWritePlan { store: (state_place(parts, t)->0).store, ..w },
        ),
{
    reveal(state_for);
    let (x, n) = (t.inbox, t.inbox.requests as int);
    lemma_place_at_once(parts, x.from, x.kind, n, w.from_at as int);
    lemma_place_at_once(parts, x.has, x.has_kind, n, w.has_at as int);
    lemma_place_at_once(parts, x.to, x.kind, n * x.keeps, w.to_at as int);
    if let Some(c) = x.cell {
        lemma_place_at_once(parts, c, x.kind, n, (w.cell_at->0) as int);
    }
    if let Some(c) = x.cut {
        lemma_place_at_once(parts, c.0, c.1, n + 1, (w.cut_at->0).0 as int);
    }
    if let Some(c) = t.starts {
        lemma_place_at_once(parts, c.0, c.1, n + 1, (w.starts_at->0).0 as int);
    }
}

/// **Placement of a store's tables of units: a memory that holds the block has the words of the
/// block at the tables' places**, for as many rows and units.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub proof fn lemma_units_placed(
    m: Mem,
    args: Args,
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    t: StoreTables,
)
    requires
        block_in(m, args, parts, b) && parts_inside(parts, b.len() as int),
        state_place(parts, t) is Some,
    ensures
        store_words_at(m, args, t.inbox, t.starts) == Some(
            store_words_of(b, state_place(parts, t)->0),
        ),
        room(t.inbox) == units_room(state_place(parts, t)->0),
        (state_place(parts, t)->0).cut_at is Some == t.inbox.cut is Some,
{
    lemma_state_place_for(parts, t);
    let w = state_place(parts, t)->0;
    reveal(store_words_of);
    reveal(state_for);
    reveal(store_words_at);
    let (x, n) = (t.inbox, t.inbox.requests as int);
    let k = n * x.keeps;
    vstd::arithmetic::mul::lemma_mul_nonnegative(n, x.keeps as int);
    lemma_placed_fits(parts, x.to, x.kind, k, w.to_at as int);
    lemma_placed_words(m, args, parts, b, x.from, column_at(w.from_at, w.kind, n));
    lemma_placed_words(m, args, parts, b, x.has, column_at(w.has_at, w.has_kind, n));
    lemma_placed_words(m, args, parts, b, x.to, column_at(w.to_at, w.kind, k));
    if let Some(c) = x.cell {
        lemma_placed_words(m, args, parts, b, c, column_at(w.cell_at->0, w.kind, n));
    }
    if let Some(c) = x.cut {
        let s = w.cut_at->0;
        lemma_placed_fits(parts, c.0, c.1, n + 1, s.0 as int);
        lemma_placed_words(m, args, parts, b, c.0, column_at(s.0, s.1, n + 1));
    }
    if let Some(c) = t.starts {
        let s = w.starts_at->0;
        lemma_placed_fits(parts, c.0, c.1, n + 1, s.0 as int);
        lemma_placed_words(m, args, parts, b, c.0, column_at(s.0, s.1, n + 1));
    }
}

/// The words of table `x` in the block, `n` of them, where the plan has it (`there`).
// verus-lint: allow(bytes): the block's bytes, which a writer fills
// verus-lint: allow(no-new-open-spec): `block_words` of a table that a plan may lack
pub open spec fn block_words_there(
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    there: bool,
    x: TableAt,
    n: nat,
) -> Option<Seq<int>> {
    if there {
        block_words(parts, b, x, WordKindData::I32, n)
    } else {
        None
    }
}

/// **The words of the tables of auxiliary inputs `f` in the block**: each table's own block words,
/// where parts hold every table that the plan has.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn aux_in(parts: Seq<InboxPart>, b: Seq<u8>, f: AuxiliaryInputTables) -> Option<
    AuxWords,
> {
    let (n, v, g) = (f.tokens as nat, f.values, f.groups);
    let w = AuxWords {
        has: block_words_there(parts, b, v is Some, v->0.has, n),
        unit: block_words_there(parts, b, v is Some, v->0.unit, n),
        at: block_words_there(parts, b, v is Some && v->0.at is Some, v->0.at->0, n),
        high: block_words_there(parts, b, g is Some, g->0.high, n),
        req: block_words_there(parts, b, g is Some, g->0.req, n),
        pos: block_words_there(parts, b, g is Some, g->0.pos, n),
        near: block_words_there(parts, b, g is Some && g->0.near is Some, (g->0.near->0).0, n),
        whole: block_words_there(parts, b, g is Some && g->0.whole is Some, (g->0.whole->0).0, n),
    };
    if (v is Some ==> w.has is Some && w.unit is Some && (v->0.at is Some ==> w.at is Some)) && (
    g is Some ==> w.high is Some && w.req is Some && w.pos is Some && (g->0.near is Some
        ==> w.near is Some) && (g->0.whole is Some ==> w.whole is Some)) {
        Some(w)
    } else {
        None
    }
}

/// **The words of the tables `f` in the block are their writers'**: `aux_of` at the writer's
/// columns, and the given words of the first positions.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_aux_in(
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    f: AuxiliaryInputTables,
    w: AuxiliaryInputWritePlan,
    lows: (Option<Seq<int>>, Option<Seq<int>>),
)
    requires
        parts_apart(parts),
        aux_inputs_for(Some(w), Some(f), parts),
        f.groups matches Some(g) ==> {
            &&& g.near matches Some(x) ==> lows.0 is Some && block_words(
                parts,
                b,
                x.0,
                WordKindData::I32,
                f.tokens as nat,
            ) == lows.0
            &&& g.whole matches Some(x) ==> lows.1 is Some && block_words(
                parts,
                b,
                x.0,
                WordKindData::I32,
                f.tokens as nat,
            ) == lows.1
        },
        f.groups matches Some(g) ==> (g.near is None ==> lows.0 is None) && (g.whole is None
            ==> lows.1 is None),
        f.groups is None ==> lows.0 is None && lows.1 is None,
    ensures
        aux_in(parts, b, f) == Some(AuxWords { near: lows.0, whole: lows.1, ..aux_of(b, w) }),
{
    lemma_columns_in(parts, b, f, w);
    reveal(aux_of);
    reveal(aux_in);
}

/// Each table of values and of groups that `w` writes has the block's words at `w`'s column.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_columns_in(
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    f: AuxiliaryInputTables,
    w: AuxiliaryInputWritePlan,
)
    requires
        parts_apart(parts),
        aux_inputs_for(Some(w), Some(f), parts),
    ensures
        ({
            let (n, kind) = (f.tokens as nat, WordKindData::I32);
            &&& f.values matches Some(v) ==> {
                let a = w.values->0;
                &&& w.values is Some
                &&& block_words(parts, b, v.has, kind, n) == column_there(
                    b,
                    true,
                    a.has_at,
                    n as int,
                )
                &&& block_words(parts, b, v.unit, kind, n) == column_there(
                    b,
                    true,
                    a.unit_at,
                    n as int,
                )
                &&& v.at matches Some(x) ==> a.at_at is Some && block_words(parts, b, x, kind, n)
                    == column_there(b, true, a.at_at->0, n as int)
                &&& v.at is None ==> a.at_at is None
            }
            &&& f.values is None ==> w.values is None
            &&& f.groups matches Some(g) ==> {
                let a = w.groups->0;
                &&& w.groups is Some
                &&& block_words(parts, b, g.high, kind, n) == column_there(
                    b,
                    true,
                    a.high_at,
                    n as int,
                )
                &&& block_words(parts, b, g.req, kind, n) == column_there(
                    b,
                    true,
                    a.req_at,
                    n as int,
                )
                &&& block_words(parts, b, g.pos, kind, n) == column_there(
                    b,
                    true,
                    a.pos_at,
                    n as int,
                )
            }
            &&& f.groups is None ==> w.groups is None
            &&& w.tokens == f.tokens
        }),
{
    let (n, kind) = (f.tokens as nat, WordKindData::I32);
    if let Some(v) = f.values {
        let a = w.values->0;
        lemma_block_words(parts, b, v.has, kind, n, a.has_at as int);
        lemma_block_words(parts, b, v.unit, kind, n, a.unit_at as int);
        if let Some(x) = v.at {
            lemma_block_words(parts, b, x, kind, n, (a.at_at->0) as int);
        }
    }
    if let Some(g) = f.groups {
        let a = w.groups->0;
        lemma_block_words(parts, b, g.high, kind, n, a.high_at as int);
        lemma_block_words(parts, b, g.req, kind, n, a.req_at as int);
        lemma_block_words(parts, b, g.pos, kind, n, a.pos_at as int);
    }
}

/// **Placement of one table in a device's copy of a part**: a memory that holds part `p` of the
/// block at buffer `d` has there, at the words of table `t` inside `p`, the table's words of the
/// block.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub proof fn lemma_table_copied(
    ma: (Mem, Args),
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    t: TableAt,
    kind: WordKindData,
    n: nat,
    pd: (InboxPart, BufferIx),
)
    requires
        parts_apart(parts) && parts_cover(parts, b.len() as int) && parts.contains(pd.0),
        part_in_memory(ma.0, ma.1, InboxPart { buffer: pd.1, ..pd.0 }, b),
        t.buf == pd.0.buffer.0 && within_copy(t.at as int, n as int, kind, pd.0.end - pd.0.start),
    ensures
        block_words(parts, b, t, kind, n) is Some,
        table_words(ma.0, ma.1, TableAt { buf: pd.1.0, ..t }, kind, n) == block_words(
            parts,
            b,
            t,
            kind,
            n,
        ),
{
    let ((m, args), (p, d)) = (ma, pd);
    let (k, q) = (word_width(kind.den()) as int, InboxPart { buffer: d, ..p });
    let from = p.start + t.at * k;
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(k, t.at as int, n as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(k, t.at as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(k, n as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(k, t.at + n);
    lemma_parts_inside(parts, b.len() as int);
    let i = choose|i: int| 0 <= i < parts.len() && parts[i] == p;
    assert(parts[i] == p);
    assert(lies_in(parts[i], t, kind, n as int, from));
    assert(placed(parts, t, kind, n as int, from)) by {
        reveal(placed);
    }
    lemma_block_words(parts, b, t, kind, n, from);
    let there = TableAt { buf: d.0, ..t };
    assert(lies_in(seq![q][0], there, kind, n as int, from));
    assert(placed(seq![q], there, kind, n as int, from)) by {
        reveal(placed);
    }
    assert(parts_inside(seq![q], b.len() as int)) by {
        reveal(parts_inside);
        assert(p.start <= p.end <= b.len());
    }
    assert(block_in(m, args, seq![q], b)) by {
        reveal(block_in);
    }
    lemma_placed_fits(seq![q], there, kind, n as int, from);
    lemma_placed_words(m, args, seq![q], b, there, column_at(from as usize, kind, n as int));
}

} // verus!
