//! **Whether a node is the attention over the last kept rows and over all entries of the closed
//! blocks** that its note says ([`super::entries_note`]). The window's five operands are checked as
//! those of an attention over the window alone (`super::attend_window::check_near`). Behind them
//! stand three lists of entries: codes, scales and turned numbers. Each shows the entries from
//! before the step by a port and goes on with those that the step makes, and the text reads two
//! pools behind the step's own stores of them ([`super::run_behind`]).
//!
//! The tables are the step's: which row is of which request the program's own starts say
//! ([`super::step_entries`]), and how many entries a row has is the number of blocks that are
//! closed at it. Why the node then owes nothing more is in `crate::proofs::entries_owed`.
use super::asked::No;
use super::attend_window::{check_near, NearFound};
#[cfg(verus_keep_ghost)]
use super::attend_window::{
    is_near, lemma_lists_read, lemma_near_unit, lemma_note_fits, node_at, WindowFound,
};
use super::attended::find_array;
#[cfg(verus_keep_ghost)]
use super::attended::is_array;
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
use super::blocks::reshaped_from;
use super::bytes::named::Lies;
use super::entries::{
    before::{check_before_places, check_goes_on},
    RunSeen,
};
#[cfg(verus_keep_ghost)]
use super::entries::{
    asked::as_step,
    before::{goes_on_by_blocks, is_before_port, stands_in},
    counted::{lemma_counts_told, lemma_word_there, same_step},
};
use super::entries_kept::{find_listed, same_lies, EntriesFound};
use super::entries_note::{EntriesNote, EntriesRead};
#[cfg(verus_keep_ghost)]
use super::entry_stores::{entry_pool, lemma_found_store};
#[cfg(verus_keep_ghost)]
use super::held::{gives_on, head_right, lemma_unit, node_right, HeldAgainst};
use super::held::{NodesAsked, PortAsked};
use super::kept_lines::{rows_kept_in, KeptAs, OTHER_ROWS};
#[cfg(verus_keep_ghost)]
use super::kept_lines::lines_as;
use super::first_rows::find_first_rows;
use super::listed_brought::{check_listed_bits, check_listed_bytes, ListedGiven};
#[cfg(verus_keep_ghost)]
use super::listed_brought::{has_rows_of, listed_in, store_lists};
use super::nodes::check_head;
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::note::{all_hold, ModuleValues};
#[cfg(verus_keep_ghost)]
use super::noted::*;
use super::ports::{has_format, has_powers};
#[cfg(verus_keep_ghost)]
use super::run_behind::{lemma_run_told, run_goes_on, RunStored};
use super::step_entries::{find_step_tables, EntriesNamed, TablesFound};
#[cfg(verus_keep_ghost)]
use super::step_entries::{
    are_tables, lemma_rows_named, lemma_run_asked, lemma_step_tables_of, lemma_who_is,
};
use super::stored_rows::StoredRowsNote;
#[cfg(verus_keep_ghost)]
use super::tables::reads_codecs;
#[cfg(verus_keep_ghost)]
use super::window_note::WindowNote;
use crate::builder::same_element;
use crate::ir::{Element, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::*,
    means,
    num::*,
    ops::*,
    readings::{reads_by, CellReading},
    unit::*,
    wire::*,
    RunStart,
};
use crate::meaning::HloMeaning;
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::{lemma_index_of, numbers_of},
    attended::lemma_one_request,
    attention::PagedCall,
    block_in_order::entry_calls,
    block_lines::of_line,
    compose::*,
    entries_owed::*,
    entries_shown::*,
    entries_told::*,
    first_entries::*,
    last_rows::{in_line, lemma_line_inside, lemma_on_its_page},
    operators::*,
    pages_shown::rows_are,
    paged_port::*,
    row_store::*,
    row_store_calls::numbered,
    rows::*,
    rows_stand::line_of_i32,
    store::lemma_patterns,
    window_owed::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::ShapedOp;
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::attend::AttendBlocks;
use coral_plan_schema::data::OperandWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
use coral_spec::execution::{kernel_contract::OwnItems, memory::Affine};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What was found
/// A store of the step's entries behind which a pool is read, and where the pool lay before it.
pub(crate) struct PoolBehind {
    /// The store.
    pub note: StoredRowsNote,
    /// What the step says of it.
    pub found: EntriesFound,
    /// The pool.
    pub lie: Lies,
}

/// The tables that the note names.
pub(crate) open spec fn named_by(n: EntriesNote) -> EntriesNamed {
    EntriesNamed {
        rows: n.near.rows,
        requests: n.near.requests,
        listed: n.listed,
        pages: n.pages,
        page: n.page,
        block: n.words@[5],
        lists: n.lists,
        starts: n.near.starts,
    }
}

/// The same, for who goes on with them.
pub(crate) fn names_of(n: &EntriesNote) -> (r: EntriesNamed)
    requires
        n.words@.len() == 8,
    ensures
        r == named_by(*n),
{
    EntriesNamed {
        rows: n.near.rows,
        requests: n.near.requests,
        listed: n.listed,
        pages: n.pages,
        page: n.page,
        block: n.words[5],
        lists: n.lists,
        starts: n.near.starts,
    }
}

/// How many blocks are closed at each row, where the program has a value that says so.
pub(crate) open spec fn closed_in(n: EntriesNote, f: ModuleValues) -> HloMeaning {
    match n.read {
        EntriesRead::All(closed) => (f.m)(closed),
        EntriesRead::Taken { .. } => arbitrary(),
    }
}

/// Value `v` is what the store left, or another shape of it.
pub(crate) open spec fn is_left(f: ModuleValues, v: Val, k: StoredRowsNote) -> bool {
    f.has(v) && ((f.m)(v) == (f.m)(k.value) || (f.m)(v) == means::reshape((f.m)(k.value), f.ty(v)))
}

/// What was found of it, for every unit: it is a store of the step's entries, by the step's tables,
/// and value `v` is the pool behind it.
pub(crate) open spec fn is_pool(
    x: NodesAsked<'_>,
    (n, g): (EntriesNamed, TablesFound),
    (d, v): (PoolBehind, Val),
    chip: int,
) -> bool {
    let (f, k) = (x.f.values(), d.note);
    &&& k.holds(f) && is_left(f, v, k) && 0 < k.rows && d.found.note.value == k.slots
    &&& d.found.right(
        (x.f.it().program(), read_contract(*x.asked.contract)),
        f,
        (k.rows, k.places, chip),
    )
    &&& d.found.sizes == (n.rows, n.pages, n.page) && same_step(
        d.found.store(k.rows, chip),
        (g.t, g.beside),
    )
    &&& forall|u: Lowered| #[trigger]
        x.held().is_unit(u) ==> is_array(u, (f.m)(k.pool), d.lie, chip, f.ty(k.pool).shape)
}

/// The note of the store that left value `v`, which may have got another shape since.
fn store_behind<'a>(x: NodesAsked<'a>, v: Val) -> (r: Result<&'a StoredRowsNote, No>)
    requires
        x.right() && x.f.values().has(v),
    ensures
        r matches Ok(k) ==> k.holds(x.f.values()) && is_left(x.f.values(), v, *k),
{
    let unstored = "a pool of entries that no store of the step left";
    let notes = x.f.notes();
    let at = match rows_kept_in(notes, v) {
        Some(at) => at,
        None => {
            let Some(left) = reshaped_from(x.steps, v) else {
                return Err(unstored);
            };
            match rows_kept_in(notes, left) {
                Some(at) => at,
                None => return Err(unstored),
            }
        },
    };
    let LoweringNote::StoredRows(k) = &notes[at] else {
        return Err(unstored);
    };
    proof {
        reveal(all_hold);
        assert(notes@[at as int].holds(x.f.values()));
        reveal(LoweringNote::holds);
    }
    Ok(k)
}

/// The same note, for who keeps it.
fn same_note(k: &StoredRowsNote) -> (r: StoredRowsNote)
    ensures
        r == *k,
{
    StoredRowsNote {
        rows: k.rows,
        places: k.places,
        wide: k.wide,
        first: k.first,
        many: k.many,
        pool: k.pool,
        slots: k.slots,
        new: k.new,
        value: k.value,
    }
}

/// **The store behind which value `v` is read**, one of the step's entries by these tables.
pub(crate) fn find_pool(
    x: NodesAsked<'_>,
    (n, g): (&EntriesNamed, &TablesFound),
    v: Val,
    chip: u64,
) -> (r: Result<PoolBehind, No>)
    requires
        x.right() && x.f.values().has(v) && chip < x.f.it().chips,
    ensures
        r matches Ok(d) ==> is_pool(x, (*n, *g), (d, v), chip as int),
{
    let k = store_behind(x, v)?;
    let (_, lie) = find_array(x, k.pool, chip)?;
    if x.asked.contract.events.is_empty() || k.rows == 0 {
        return Err("a step that makes no entries");
    }
    let of = (x.steps.whole(), x.steps, x.f.notes());
    let writes = &x.asked.contract.events[0].writes;
    let found = find_listed(x.asked, of, writes, (chip, lie.buffer.0), k)?;
    if found.sizes.0 != n.rows || found.sizes.1 != n.pages || found.sizes.2 != n.page {
        return Err("a store of entries of other sizes than those that are read");
    }
    let (t, c) = (&found.said.0, &found.said.1);
    let same = same_lies(&t.lens, &g.beside.lens) && same_lies(&t.starts, &g.t.starts) && same_lies(
        &t.table,
        &g.t.table,
    ) && same_lies(&c.up_to, &g.t.closed);
    let counted = t.rows == g.t.rows && t.served == g.t.served && t.requests == g.t.requests
        && t.listed == g.t.listed && found.note.block == g.beside.block && g.t.page == n.page;
    if !same || !counted {
        return Err("a store of another step than the one whose entries are read");
    }
    Ok(PoolBehind { note: same_note(k), found, lie })
}

// ---------------------------------------------------------------- One list
/// Operand `a` of the node is a run of each entry's numbers, and how its integers are numbers.
#[derive(Clone, Copy)]
pub(crate) struct RunAsked {
    /// The operand.
    pub a: usize,
    /// The run in the pool as it lay before the step.
    pub run: RunSeen,
    /// How it is read.
    pub by: KeptAs,
}

/// The port and the node that such an operand is made of.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) struct RunFound {
    /// The port.
    pub init: u64,
    /// The node that makes the entries.
    pub body: usize,
    /// The two sums by which the operand goes on.
    pub sums: Ghost<(Affine, OwnItems)>,
}

impl RunFound {
    /// The operand.
    pub(crate) open spec fn operand(self) -> (nat, nat, Affine, OwnItems) {
        (self.init as nat, self.body as nat, self.sums@.0, self.sums@.1)
    }
}

/// How the port's codec reads the run.
pub(crate) open spec fn is_read_so(
    rd: ByteReading,
    codec: coral_spec::model::eval::CodecId,
    k: RunAsked,
) -> bool {
    match k.by {
        KeptAs::Bits(of) => of == k.run.of && codec == (rd.codec)(of),
        KeptAs::Power => k.run.array.element is U8 && reads_by(rd, codec, CellReading::Power),
    }
}

/// **What the check finds of one list**: it shows the run's entries from before the step, goes on
/// by blocks with a node's rows, and the store is given what stands for that node's numbers.
pub(crate) open spec fn is_run(
    x: NodesAsked<'_>,
    (b, g): (int, TablesFound),
    (d, k, o): (PoolBehind, RunAsked, RunFound),
) -> bool {
    let (c, note, run) = (x.asked.contract, d.note, k.run);
    let port = read_port(c.inputs@[o.init as int]);
    &&& k.a < c.body@[b].args@.len() && read_body_node(c.body@[b]).args[k.a as int] == (
    Operand::Extended {
        init: o.operand().0,
        body: o.operand().1,
        count: o.operand().2,
        own: o.operand().3,
    })
    &&& o.init < c.inputs@.len() && o.body < b && x.who.nodes@[o.body as int].chip
        == x.who.nodes@[b].chip
    &&& is_before_port(port, (g.t, g.beside), (run.run(), port.view.codec))
    &&& goes_on_by_blocks((o.sums@.0, o.sums@.1), (g.t, g.beside))
    &&& forall|rd: ByteReading| #[trigger]
        reads_codecs(rd, x.asked.codecs@) ==> is_read_so(rd, port.view.codec, k)
    &&& run.array == d.lie && run.wide == note.wide && note.first <= run.first && run.first
        + run.many <= note.first + note.many
    &&& store_lists(
        (x.held(), x.f.values()),
        (b, x.who.nodes@[b].chip as int, o.body as int),
        (note.new, d.found.note.which),
        (
            x.f.values().ty(d.found.note.which).shape[0] as int,
            run.first - note.first,
            run.many as int,
        ),
        (run.array.element, k.by),
    ) && has_rows_of(x.held(), o.body as int, run.many)
    &&& float_format(run.of) && width(run.of) == width(run.array.element)
    &&& run.array.element is U8 || run.array.element is U16 || run.array.element is U32
}

/// Whether the integers are as wide as the numbers whose bits they are, or as the bytes that the
/// run is laid by.
fn is_as_wide(run: &RunSeen) -> (r: bool)
    ensures
        r ==> float_format(run.of) && width(run.of) == width(run.array.element) && (
        run.array.element is U8 || run.array.element is U16),
{
    matches!(
        (run.array.element, run.of),
        (Element::U8, Element::F8E4M3Fn) | (Element::U16, Element::Bf16)
    )
}

/// **Whether operand `k.a` is such a list.**
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
pub(crate) fn check_run(
    x: NodesAsked<'_>,
    b: usize,
    g: &TablesFound,
    (d, k): (&PoolBehind, RunAsked),
) -> (r: Result<RunFound, No>)
    requires
        x.right() && b < x.who.nodes@.len() && k.a < x.asked.contract.body@[b as int].args@.len(),
        k.by matches KeptAs::Bits(of) ==> of == k.run.of,
    ensures
        r matches Ok(o) ==> is_run(x, (b as int, *g), (*d, k, o)),
{
    proof {
        reveal(read_operand);
    }
    let (c, run, note) = (x.asked.contract, k.run, &d.note);
    let OperandWire::Extended { init, body, count, own } = &c.body[b].args[k.a] else {
        return Err("entries that do not go on with the step's own");
    };
    if *init >= c.inputs.len() as u64 || *body >= b as u64 {
        return Err("a port that the contract has not, or a node that comes later");
    }
    let at = *body as usize;
    if x.who.nodes[at].chip != x.who.nodes[b].chip {
        return Err("entries that another chip makes");
    }
    let port = &c.inputs[*init as usize];
    check_before_places(port, (&g.t, &g.beside), &run)?;
    let (read, bytes) = match k.by {
        KeptAs::Bits(of) => (
            has_format(x.asked, &port.view, run.of),
            same_element(of, Element::F8E4M3Fn),
        ),
        KeptAs::Power => (has_powers(x.asked, &port.view), true),
    };
    if !read {
        return Err("entries whose numbers are of another format");
    }
    check_goes_on((count, own), (&g.t, &g.beside))?;
    let there = run.wide == note.wide && note.first <= run.first && run.many <= note.many
        && run.first - note.first <= note.many - run.many;
    if !there || !same_lies(&run.array, &d.lie) || !is_as_wide(&run) {
        return Err("entries that lie otherwise in their pool than the store brings them");
    }
    let given = ListedGiven {
        new: note.new,
        at: run.first - note.first,
        node_at: at,
        which: d.found.note.which,
    };
    if bytes {
        if !same_element(run.array.element, Element::U8) {
            return Err(OTHER_ROWS);
        }
        check_listed_bytes(x, (b, given), run.many, k.by)?;
    } else {
        if !same_element(run.array.element, Element::U16) || !same_element(run.of, Element::Bf16) {
            return Err(OTHER_ROWS);
        }
        check_listed_bits(x, (b, given), run.many, (Element::Bf16, Element::U16))?;
    }
    let o = RunFound {
        init: *init,
        body: at,
        sums: Ghost((read_affine(*count), read_own_items(*own))),
    };
    proof {
        assert(read_port(*port).view == read_view(port.view)) by {
            reveal(read_port);
        }
        assert(run.array == d.lie);
    }
    Ok(o)
}

// ---------------------------------------------------------------- The same, in one unit
/// Such a run with its store, in the words of its proof.
pub(crate) open spec fn stored_run(
    (n, z, f): (EntriesNamed, HloMeaning, ModuleValues),
    (d, k, o): (PoolBehind, RunAsked, RunFound),
    (u, chip): (Lowered, int),
) -> RunStored {
    RunStored {
        store: (d.found.store(d.note.rows, chip), entry_pool(d.note, f, d.found.note.block as int)),
        f,
        left: (f.m)(d.note.value),
        run: k.run.run(),
        read: (k.by, u.k.inputs[o.init as int].view.codec),
        tables: ((f.m)(n.lists), z, (f.m)(n.starts)),
        who: n.who(f, chip),
        node: u.nodes[o.body as int].m,
    }
}

/// The run's store is the step's, in each launch of the unit.
proof fn lemma_is_the_steps(
    x: NodesAsked<'_>,
    (n, z, g): (EntriesNamed, HloMeaning, TablesFound),
    (b, chip, v): (int, int, Val),
    (d, k, o): (PoolBehind, RunAsked, RunFound),
    u: Lowered,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.who.nodes@[b].chip == chip && 0 <= chip
            < x.f.it().chips,
        n.typed(x.f.values()) && are_tables(x, (n, z), g, chip) && is_pool(x, (n, g), (d, v), chip),
        is_run(x, (b, g), (d, k, o)) && x.held().is_unit(u),
    ensures
        stored_run((n, z, x.f.values()), (d, k, o), (u, chip)).is_the_steps(u, (g.t, g.beside)),
{
    let f = x.f.values();
    let s = stored_run((n, z, f), (d, k, o), (u, chip));
    let (e, of) = s.store;
    lemma_step_tables_of(x, (n, g), (u, b));
    lemma_unit(x.held(), u);
    assert(u.p.chips == x.f.it().chips);
    lemma_found_store((d.found, d.note), (u.p, u.k), f, chip);
    assert forall|r: ProgramLaunch| #[trigger] u.happened(r) implies ints_hold(
        u.k.events[0].int_pre,
        r.m0,
        r.args,
    ) && r.args.base.contains_key(s.run.array.buffer) by {
        lemma_run_asked(u, g, n, r);
        assert(is_array(u, (f.m)(d.note.pool), d.lie, chip, f.ty(d.note.pool).shape));
        reveal(is_array);
    }
    assert(stands_in(u, (g.t, g.beside))) by {
        reveal(stands_in);
    }
    lemma_rows_named(n, f, g, u, chip, (s.run, s.read.1));
    lemma_counts_told((u, e), (f, of), (g.t, g.beside), (s.run, s.read.1), (s.counts(), s.who));
    reveal(RunStored::is_the_steps);
}

/// What a store of listed rows is given, in one unit of these parts.
proof fn lemma_lists_in(
    (h, f): (HeldAgainst, ModuleValues),
    (b, chip, j): (int, int, int),
    (new, which): (Val, Val),
    run: (int, int, int),
    kept: (Element, KeptAs),
    u: Lowered,
)
    requires
        store_lists((h, f), (b, chip, j), (new, which), run, kept) && h.is_unit(u),
    ensures
        listed_in(u, (b, chip), ((f.m)(new), u.nodes[j].m, (f.m)(which)), run, kept),
{
    reveal(store_lists);
}

/// The run is one of the numbers that the store brings.
proof fn lemma_is_brought(
    x: NodesAsked<'_>,
    (n, z, g): (EntriesNamed, HloMeaning, TablesFound),
    (b, chip, v): (int, int, Val),
    (d, k, o): (PoolBehind, RunAsked, RunFound),
    u: Lowered,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.who.nodes@[b].chip == chip && 0 <= chip
            < x.f.it().chips,
        n.typed(x.f.values()) && are_tables(x, (n, z), g, chip) && is_pool(x, (n, g), (d, v), chip),
        is_run(x, (b, g), (d, k, o)) && x.held().is_unit(u),
    ensures
        stored_run((n, z, x.f.values()), (d, k, o), (u, chip)).is_brought(
            (u, b),
            g.t,
            (x.f.values().ty(d.note.pool).shape, n.rows),
        ),
{
    let (f, note, shape) = (x.f.values(), d.note, x.f.values().ty(d.note.pool).shape);
    let s = stored_run((n, z, f), (d, k, o), (u, chip));
    lemma_step_tables_of(x, (n, g), (u, b));
    lemma_unit(x.held(), u);
    assert(numbered(note.pool_in(f), note.rows) && f.ty(note.value) == f.ty(note.pool) && f.has(
        note.value,
    )) by {
        reveal(StoredRowsNote::holds);
    }
    assert(note.places * note.wide == volume(shape) && note.first + note.many <= note.wide) by {
        reveal(numbered);
        reveal(RowPool::fits);
    }
    assert(is_array(u, (f.m)(note.pool), d.lie, chip, shape));
    assert(holds_entries(u, (g.t.tables(), s.run), s.values(), chip, (shape, n.rows))) by {
        reveal(is_array);
        reveal(holds_entries);
    }
    assert(entries_fit((g.t.tables(), s.run), shape)) by {
        reveal(entries_fit);
        reveal(run_fits);
    }
    assert(u.k.inputs[o.init as int] == read_port(x.asked.contract.inputs@[o.init as int])) by {
        reveal(read_contract);
    }
    assert(s.is_read(u.rd));
    lemma_has_types(x.steps);
    assert forall|w: RunStart| (#[trigger] (s.left)(w)).ty.shape == shape by {
        reveal(has_types);
        assert(((f.m)(note.value)(w)).ty == f.ty(note.value));
    }
    assert forall|w: RunStart|
        {
            let ty = (#[trigger] (s.node)(w)).ty;
            float_format(ty.element) && ty.shape.len() == 2 && ty.shape[1] == s.run.many
        } by {
        reveal(has_rows_of);
        reveal(typed_as);
    }
    let (j, which) = (o.body as int, d.found.note.which);
    let given = (f.ty(which).shape[0] as int, k.run.first - note.first, k.run.many as int);
    lemma_lists_in(
        (x.held(), f),
        (b, chip, j),
        (note.new, which),
        given,
        (k.run.array.element, k.by),
        u,
    );
    assert(f.ty(which).shape == seq![note.rows]);
    assert(given == (s.store.0.made as int, s.run.first - s.store.1.k.first, s.run.many as int));
    assert(s.store.1.new == (f.m)(note.new) && s.node == u.nodes[j].m && s.store.0.note.which
        == which);
    assert(s.run.array.element == k.run.array.element && s.read.0 == k.by);
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies 0 <= i
        < n.rows by {
        lemma_run_asked(u, g, n, r);
    }
    reveal(RunStored::is_brought);
}

// ---------------------------------------------------------------- As the text reads it
/// A run of the closed entries of each row's request, as the attention's proof has it: of the
/// pool `array`, whose lines have `wide` numbers.
pub(crate) open spec fn run_read(
    at: EntriesNode,
    who: RequestOf,
    pool: (HloMeaning, int),
    run: (int, int),
    kept: (Element, KeptAs),
) -> ListMeaning {
    |w: RunStart, c: int, i: int| at.run((w, i, who(w, i)), pool, run, kept)
}

/// A number of a line is the same in whichever shape the lines are.
proof fn lemma_line_in_shape(
    f: ModuleValues,
    (v, k): (Val, StoredRowsNote),
    (w, c): (RunStart, int),
    (line, e): (int, int),
)
    requires
        is_left(f, v, k) && k.holds(f) && w.exact && has_types(f),
        0 <= line < k.places && 0 <= e < k.wide && volume(f.ty(v).shape) == volume(
            f.ty(k.value).shape,
        ),
    ensures
        of_line((f.m)(v), k.wide as int, (w, c), line)(e) == ((f.m)(k.value)(w).at)(
            c,
            in_line((f.m)(k.value)(w).ty.shape, k.wide as int, line, e),
        ),
{
    let (now, was, at) = (f.ty(v).shape, f.ty(k.value).shape, line * k.wide + e);
    assert(k.places * k.wide == volume(was) && f.has(k.value)) by {
        reveal(StoredRowsNote::holds);
        reveal(numbered);
        reveal(RowPool::fits);
    }
    lemma_line_inside(line, e, k.places as int, k.wide as int);
    lemma_index_of(now, at);
    assert((f.m)(v)(w).ty == f.ty(v) && (f.m)(k.value)(w).ty == f.ty(k.value)) by {
        reveal(has_types);
    }
}

/// **The run as the store left it is the run as the text reads it**, for each item.
proof fn lemma_read_as_left(
    x: NodesAsked<'_>,
    (n, z, g): (EntriesNamed, HloMeaning, TablesFound),
    (b, chip, v): (int, int, Val),
    (d, k, o): (PoolBehind, RunAsked, RunFound),
    (at, u): (EntriesNode, Lowered),
    (r, i): (ProgramLaunch, int),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.who.nodes@[b].chip == chip && 0 <= chip
            < x.f.it().chips,
        n.typed(x.f.values()) && are_tables(x, (n, z), g, chip) && is_pool(x, (n, g), (d, v), chip),
        is_run(x, (b, g), (d, k, o)) && x.held().is_unit(u),
        u.happened(r) && u.item(r, i) && at.near.chip == chip,
        volume(x.f.values().ty(v).shape) == volume(x.f.values().ty(d.note.value).shape),
        at.a.far == entry_calls(
            (n.page as int, n.listed as int, n.pages as int),
            ((x.f.values().m)(n.lists), z),
        ),
    ensures
        ({
            let (f, run) = (x.f.values(), k.run);
            let mine = run_read(
                at,
                n.who(f, chip),
                ((f.m)(v), run.wide as int),
                (run.first as int, run.many as int),
                (run.array.element, k.by),
            );
            (stored_run((n, z, f), (d, k, o), (u, chip)).told(g.t.page))(u.start(r), chip, i)
                == mine(u.start(r), chip, i)
        }),
{
    let (f, run, w) = (x.f.values(), k.run, u.start(r));
    let s = stored_run((n, z, f), (d, k, o), (u, chip));
    let (shape, t, q) = (f.ty(d.note.pool).shape, g.t.tables(), (s.who)(w, i));
    let mine = run_read(
        at,
        n.who(f, chip),
        ((f.m)(v), run.wide as int),
        (run.first as int, run.many as int),
        (run.array.element, k.by),
    );
    let (one, two) = ((s.told(g.t.page))(w, chip, i), mine(w, chip, i));
    lemma_is_the_steps(x, (n, z, g), (b, chip, v), (d, k, o), u);
    lemma_is_brought(x, (n, z, g), (b, chip, v), (d, k, o), u);
    lemma_has_types(x.steps);
    assert(w.exact) by {
        reveal(world);
    }
    assert(rows_are(u, t.shown(s.run, s.read.1), s.who)) by {
        reveal(RunStored::is_the_steps);
    }
    assert(holds_entries(u, (t, s.run), s.values(), chip, (shape, n.rows)) && entries_fit(
        (t, s.run),
        shape,
    ) && 0 <= i < n.rows) by {
        reveal(RunStored::is_brought);
    }
    lemma_row_reads(u, (t, s.run, s.read.1), s.values(), chip, (shape, n.rows), s.who, (r, i));
    let many = word_of(t.closed, r.m0, r.args, i);
    let far = (at.a.far)(w, chip);
    assert(far.has(i) == many && 0 <= many <= n.listed * n.page);
    assert(0 < n.page && d.note.places == n.pages * n.page && f.ty(d.note.value).shape == shape)
        by {
        reveal(entries_fit);
        reveal(StoredRowsNote::holds);
    }
    reveal(entries_of);
    assert(one.len() == many && two.len() == many);
    assert forall|j: int| 0 <= j < many implies one[j] == two[j] by {
        let line = entry_line(((f.m)(n.lists)(w), chip), n.page as int, (q, j));
        lemma_entry_words(u, (t, s.run), s.values(), chip, (shape, n.rows), (r, i), (q, j));
        lemma_on_its_page(j, n.listed as int, n.page as int);
        let page = t.page_of(r.m0, r.args, q, j);
        assert(0 <= page < n.pages);
        lemma_line_inside(page, j % n.page as int, n.pages as int, n.page as int);
        assert(line == page * n.page + j % n.page as int && line == far.line(q, j));
        assert forall|e: int| 0 <= e < run.many implies #[trigger] one[j].get(e) == two[j].get(
            e,
        ) by {
            assert(0 <= run.first + e < run.wide) by {
                reveal(entries_fit);
                reveal(run_fits);
            }
            lemma_line_in_shape(f, (v, d.note), (w, chip), (line, run.first + e));
        }
        assert(one[j] =~= two[j]);
    }
    assert(one =~= two);
}

/// Two lists that are the same for every item are an operand alike.
proof fn lemma_operand_same(
    u: Lowered,
    (b, a): (int, int),
    of: Element,
    (x, y): (ListMeaning, ListMeaning),
)
    requires
        u.operand_is(b, a, OperandMeaning::List(of, x)),
        forall|r: ProgramLaunch, i: int|
            u.happened(r) && #[trigger] u.item(r, i) ==> x(u.start(r), u.nodes[b].chip, i) == y(
                u.start(r),
                u.nodes[b].chip,
                i,
            ),
    ensures
        u.operand_is(b, a, OperandMeaning::List(of, y)),
{
    reveal(tensors_at);
    reveal(Lowered::operand_is);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) implies u.operand_there((r, i), (b, a), OperandMeaning::List(of, y), u.nodes[b].chip) by {
        assert(u.operand_there((r, i), (b, a), OperandMeaning::List(of, x), u.nodes[b].chip));
    }
}

/// **The operand is the run as the text reads it**, and it is numbers where the item's request is
/// known.
pub(crate) proof fn lemma_run_unit(
    x: NodesAsked<'_>,
    (n, z, g): (EntriesNamed, HloMeaning, TablesFound),
    (b, chip, v): (int, int, Val),
    (d, k, o): (PoolBehind, RunAsked, RunFound),
    (at, u): (EntriesNode, Lowered),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.who.nodes@[b].chip == chip && 0 <= chip
            < x.f.it().chips,
        n.typed(x.f.values()) && are_tables(x, (n, z), g, chip) && is_pool(x, (n, g), (d, v), chip),
        is_run(x, (b, g), (d, k, o)) && x.held().is_unit(u) && at.near.chip == chip,
        volume(x.f.values().ty(v).shape) == volume(x.f.values().ty(d.note.value).shape),
        at.a.far == entry_calls(
            (n.page as int, n.listed as int, n.pages as int),
            ((x.f.values().m)(n.lists), z),
        ),
    ensures
        ({
            let (f, run) = (x.f.values(), k.run);
            let l = run_read(
                at,
                n.who(f, chip),
                ((f.m)(v), run.wide as int),
                (run.first as int, run.many as int),
                (run.array.element, k.by),
            );
            &&& u.operand_is(b, k.a as int, OperandMeaning::List(run.of, l))
            &&& forall|r: ProgramLaunch, i: int|
                u.happened(r) && #[trigger] u.item(r, i) && u.request_known(r, i, b) ==> is_list(
                    run.of,
                    l(u.start(r), chip, i),
                )
        }),
{
    let (f, run, a) = (x.f.values(), k.run, k.a as int);
    let s = stored_run((n, z, f), (d, k, o), (u, chip));
    let (told, shape) = (s.told(g.t.page), f.ty(d.note.pool).shape);
    let l = run_read(
        at,
        n.who(f, chip),
        ((f.m)(v), run.wide as int),
        (run.first as int, run.many as int),
        (run.array.element, k.by),
    );
    lemma_is_the_steps(x, (n, z, g), (b, chip, v), (d, k, o), u);
    lemma_is_brought(x, (n, z, g), (b, chip, v), (d, k, o), u);
    lemma_unit(x.held(), u);
    lemma_step_tables_of(x, (n, g), (u, b));
    assert(u.nodes[o.body as int].chip == x.who.nodes@[o.body as int].chip);
    assert(u.k.inputs[o.init as int] == read_port(x.asked.contract.inputs@[o.init as int]) && o.init
        < u.k.inputs.len()) by {
        reveal(read_contract);
    }
    assert(run_goes_on(u, (b, a), o.operand(), (g.t, g.beside), s));
    lemma_run_told(u, (b, a), o.operand(), (g.t, g.beside), s, (shape, n.rows));
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies told(
        u.start(r),
        chip,
        i,
    ) == l(u.start(r), chip, i) by {
        lemma_read_as_left(x, (n, z, g), (b, chip, v), (d, k, o), (at, u), (r, i));
    }
    lemma_operand_same(u, (b, a), run.of, (told, l));
}

// ---------------------------------------------------------------- The node
/// The runs of an entry: its codes, its scales and its turned numbers.
pub(crate) open spec fn entry_run(n: EntriesNote, k: int) -> ((int, int), (Element, KeptAs)) {
    let z = n.near;
    if k == 0 {
        ((0, z.codes as int), (Element::U8, KeptAs::Bits(Element::F8E4M3Fn)))
    } else if k == 1 {
        ((z.codes as int, z.codes as int / z.group as int), (Element::U8, KeptAs::Power))
    } else {
        ((0, z.width - z.codes), (Element::U16, KeptAs::Bits(Element::Bf16)))
    }
}

/// What the node's proof speaks of, where `z` is how many blocks are closed at each row.
pub(crate) open spec fn entries_at(
    (n, z): (EntriesNote, HloMeaning),
    f: ModuleValues,
    g: WindowFound,
    chip: int,
) -> EntriesNode {
    let bare = EntriesNode {
        near: node_at(n.near, f, g, chip),
        a: n.told(f, z),
        words: attr_words(n.words@),
        arrays: ((f.m)(n.coded), (f.m)(n.turned)),
        lists: arbitrary(),
    };
    let who = named_by(n).who(f, chip);
    let (width, ends) = (n.near.width as int, n.near.width - n.near.codes);
    let (x, y, v) = (entry_run(n, 0), entry_run(n, 1), entry_run(n, 2));
    EntriesNode {
        lists: (
            (Element::F8E4M3Fn, run_read(bare, who, (bare.arrays.0, width), x.0, x.1)),
            (Element::F8E4M3Fn, run_read(bare, who, (bare.arrays.0, width), y.0, y.1)),
            (Element::Bf16, run_read(bare, who, (bare.arrays.1, ends), v.0, v.1)),
        ),
        ..bare
    }
}

/// The node as if its rows read all entries: what its lists are does not hang on a choice.
pub(crate) open spec fn without_choice(g: EntriesNode) -> EntriesNode {
    EntriesNode { a: BlocksAsked { taken: None, ..g.a }, ..g }
}

/// The tables that the note names have the types that their finder asks.
pub(crate) proof fn lemma_named_typed(n: EntriesNote, x: NodesAsked<'_>)
    requires
        x.right() && n.sized() && n.typed(x.f.values()),
    ensures
        named_by(n).typed(x.f.values()),
{
    let (f, starts) = (x.f.values(), n.near.starts);
    lemma_has_types(x.steps);
    let w = arbitrary::<RunStart>();
    assert((f.m)(starts)(w).ty == line_of_i32((n.near.requests + 1) as u64)) by {
        reveal(typed_as);
    }
    assert((f.m)(starts)(w).ty == f.ty(starts)) by {
        reveal(has_types);
    }
}

/// The note's words and sizes are what the node's proof asks, by any table that may be that of the
/// closed blocks.
pub(crate) proof fn lemma_entries_fit(
    (n, z): (EntriesNote, HloMeaning),
    x: NodesAsked<'_>,
    g: WindowFound,
    chip: int,
)
    requires
        x.right() && n.holds(x.f.values()) && n.near.is_laid(x.f.values()),
        n.may_close(x.f.values(), z),
    ensures
        named_by(n).typed(x.f.values()),
        entries_at((n, z), x.f.values(), g, chip).fits(),
        attends_entries(n.told(x.f.values(), z), (x.f.values().m)(n.near.value)),
{
    let (f, at) = (x.f.values(), entries_at((n, z), x.f.values(), g, chip));
    n.lemma_gives(f, z);
    lemma_named_typed(n, x);
    lemma_note_fits(n.near, x, g, chip);
    assert(at.near.words =~= near_words(at.words)) by {
        let (w, v) = (n.words@, n.near.words@);
        assert(w[0] == v[0] && w[1] == v[1] && w[2] == v[2] && w[3] == v[3] && w[4] == v[4]);
    }
    assert(words_of_entries(at.a, at.words));
    if let EntriesRead::Taken { words, .. } = n.read {
        assert(typed_as((f.m)(words), f.ty(words))) by {
            lemma_has_types(x.steps);
            reveal(has_types);
            reveal(typed_as);
        }
        assert(seq![n.near.rows, n.listed as int as u64] =~= seq![n.near.rows, n.listed]);
    }
    reveal(EntriesNode::fits);
}

/// A row is of the request that the program's own starts name.
proof fn lemma_who_of(
    (n, f): (EntriesNamed, ModuleValues),
    call: PagedCall,
    (w, chip): (RunStart, int),
    (live, t, q): (int, int, int),
)
    requires
        call.rows_by_request(live) && call.is_row_of(t, q) && call.chip == chip,
        call.z.requests == n.requests && call.xs.len() == 5 && call.xs[4] == (f.m)(n.starts)(w),
    ensures
        (n.who(f, chip))(w, t) == q,
{
    let starts = (f.m)(n.starts);
    assert forall|p: int| #[trigger] call.start(p) == entry_of(starts, w, chip, seq![p]) by {}
    assert(0 <= q < n.requests && entry_of(starts, w, chip, seq![q]) <= t < entry_of(
        starts,
        w,
        chip,
        seq![q + 1],
    )) by {
        assert(call.start(q) <= t < call.start(q + 1));
    }
    super::attended::node::lemma_request_below(starts, w, chip, t, n.requests as int, q);
    let p = (n.who(f, chip))(w, t);
    assert(0 <= p < n.requests && entry_of(starts, w, chip, seq![p]) <= t < entry_of(
        starts,
        w,
        chip,
        seq![p + 1],
    ));
    assert(call.start(p) <= t < call.start(p + 1));
    lemma_one_request(call, live, t, p, q);
}

/// The lists are a row's closed entries.
pub(crate) proof fn lemma_entry_lists_read(
    (n, z): (EntriesNote, HloMeaning),
    x: NodesAsked<'_>,
    g: WindowFound,
    chip: int,
)
    requires
        x.right() && n.holds(x.f.values()),
    ensures
        entries_at((n, z), x.f.values(), g, chip).lists_read(),
{
    let (f, at) = (x.f.values(), entries_at((n, z), x.f.values(), g, chip));
    assert forall|w: RunStart, t: int, q: int, live: int|
        #![trigger at.a.tables_hold((w, chip), live), (at.a.near.calls)(w, chip).is_row_of(t, q)]
        at.a.tables_hold((w, chip), live) && 0 <= t < live && (at.a.near.calls)(w, chip).is_row_of(
            t,
            q,
        ) implies (named_by(n).who(f, chip))(w, t) == q by {
        let call = (at.a.near.calls)(w, chip);
        assert(call.rows_by_request(live)) by {
            reveal(PagedCall::tables_right);
        }
        lemma_who_of((named_by(n), f), call, (w, chip), (live, t, q));
    }
    reveal(EntriesNode::lists_read);
}

/// What `EntryCall::right` says of one live row and its request.
#[verifier::opaque]
spec fn row_is_far(far: EntryCall, t: int, r: int) -> bool {
    &&& far.closed_at(t) is Int && 0 <= far.has(t) <= far.listed * far.page
    &&& forall|p: int|
        0 <= p < far.listed ==> (#[trigger] far.page_of(r, p)) is Int && 0 <= far.page_of(
            r,
            p,
        )->Int_0 < far.pages
}

/// Said of each live row, it is the whole.
proof fn lemma_rows_far(far: EntryCall, calls: PagedCall, live: int)
    requires
        0 < far.page && 0 <= far.listed,
        forall|t: int, r: int|
            0 <= t < live && #[trigger] calls.is_row_of(t, r) ==> row_is_far(far, t, r),
    ensures
        far.right(calls, live),
{
    reveal(EntryCall::right);
    assert forall|t: int, r: int| 0 <= t < live && #[trigger] calls.is_row_of(t, r) implies {
        &&& far.closed_at(t) is Int && 0 <= far.has(t) <= far.listed * far.page
        &&& forall|p: int|
            0 <= p < far.listed ==> (#[trigger] far.page_of(r, p)) is Int && 0 <= far.page_of(
                r,
                p,
            )->Int_0 < far.pages
    } by {
        reveal(row_is_far);
    }
}

/// One live row `i` of request `q`, by what was found of the tables and nothing else of the check.
proof fn lemma_row_known(
    u: Lowered,
    (own, f, g): (EntriesNamed, ModuleValues, TablesFound),
    closed: HloMeaning,
    (call, far): (PagedCall, EntryCall),
    (live, chip): (int, int),
    r: ProgramLaunch,
    (i, q): (int, int),
)
    requires
        own.typed(f) && g.sized(own) && g.there(own, f, u, chip) && u.happened(r),
        g.said(u.k.events[0].int_pre, own) && ints_hold(u.k.events[0].int_pre, r.m0, r.args),
        live == as_step(g.t, g.beside).live(r.args) && 0 <= i < live,
        is_array(u, closed, g.t.closed, chip, seq![own.rows]),
        call.rows_by_request(live) && call.is_row_of(i, q) && call.chip == chip,
        call.z.requests == own.requests && call.xs.len() == 5,
        call.xs[4] == (f.m)(own.starts)(u.start(r)),
        far.lists == (f.m)(own.lists)(u.start(r)) && far.closed == closed(u.start(r)),
        far.chip == chip && far.page == own.page && far.listed == own.listed,
        far.pages == own.pages,
    ensures
        row_is_far(far, i, q),
{
    lemma_who_is(own, f, g, u, chip, (r, i));
    lemma_who_of((own, f), call, (u.start(r), chip), (live, i, q));
    lemma_row_far(u, (own, g), ((f.m)(own.lists), closed), (far, chip), (r, i, q));
    reveal(row_is_far);
}

/// **The step's tables of entries are right in each launch**: a row's list names pages of the pool,
/// and it has no more closed entries than the list has room for.
pub(crate) proof fn lemma_far_right(
    x: NodesAsked<'_>,
    (n, z, g): (EntriesNote, HloMeaning, TablesFound),
    (b, chip): (int, int),
    (u, r): (Lowered, ProgramLaunch),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.who.nodes@[b].chip == chip,
        n.holds(x.f.values()) && are_tables(x, (named_by(n), z), g, chip),
        x.held().is_unit(u) && u.happened(r),
        ((n.told(x.f.values(), z).near.calls)(u.start(r), chip)).tables_right(
            item_count(r.m0, r.args, u.k),
        ),
    ensures
        ({
            let a = n.told(x.f.values(), z);
            (a.far)(u.start(r), chip).right(
                (a.near.calls)(u.start(r), chip),
                item_count(r.m0, r.args, u.k),
            )
        }),
{
    let (f, own, w, live) = (x.f.values(), named_by(n), u.start(r), item_count(r.m0, r.args, u.k));
    let a = n.told(f, z);
    let (call, far) = ((a.near.calls)(w, chip), (a.far)(w, chip));
    assert(own.typed(f) && 0 < n.page) by {
        reveal(EntriesNote::holds);
        lemma_named_typed(n, x);
    }
    lemma_step_tables_of(x, (own, g), (u, b));
    lemma_run_asked(u, g, own, r);
    assert(call.rows_by_request(live)) by {
        reveal(PagedCall::tables_right);
    }
    assert(call.chip == chip && call.z.requests == own.requests && call.xs.len() == 5 && call.xs[4]
        == (f.m)(own.starts)(w));
    assert(far.lists == (f.m)(own.lists)(w) && far.closed == z(w) && far.chip == chip && far.page
        == own.page && far.listed == own.listed && far.pages == own.pages);
    assert forall|i: int, q: int|
        0 <= i < live && #[trigger] call.is_row_of(i, q) implies row_is_far(far, i, q) by {
        lemma_row_known(u, (own, f, g), z, (call, far), (live, chip), r, (i, q));
    }
    lemma_rows_far(far, call, live);
}

/// One row's list names pages of the pool, and it has as many closed entries as the list has room
/// for.
proof fn lemma_row_far(
    u: Lowered,
    (own, g): (EntriesNamed, TablesFound),
    (lists, closed): (HloMeaning, HloMeaning),
    (far, chip): (EntryCall, int),
    (r, i, q): (ProgramLaunch, int, int),
)
    requires
        g.sized(own) && u.happened(r) && g.t.tables().has_row(r.m0, r.args, i, q) && 0 <= i
            < own.rows && 0 <= q < own.requests,
        g.t.tables().sound(r.m0, r.args),
        is_array(u, lists, g.t.table, chip, seq![own.requests, own.listed]),
        is_array(u, closed, g.t.closed, chip, seq![own.rows]),
        far.lists == lists(u.start(r)) && far.closed == closed(u.start(r)) && far.chip == chip,
        far.page == own.page && far.listed == own.listed && far.pages == own.pages,
    ensures
        far.closed_at(i) is Int && 0 <= far.has(i) <= far.listed * far.page,
        forall|p: int|
            0 <= p < far.listed ==> (#[trigger] far.page_of(q, p)) is Int && 0 <= far.page_of(
                q,
                p,
            )->Int_0 < far.pages,
{
    let (t, m, args) = (g.t.tables(), r.m0, r.args);
    assert(element_bytes(m, t.closed.begins(args), t.closed.element, i) is Some && 0 <= word_of(
        t.closed,
        m,
        args,
        i,
    ) <= t.listed * t.page) by {
        reveal(EntryTables::sound);
    }
    lemma_word_there(u, (closed, g.t.closed), (chip, own.rows, i), r);
    assert(far.closed_at(i) == HloNum::Int(word_of(t.closed, m, args, i)));
    assert forall|p: int| 0 <= p < far.listed implies (#[trigger] far.page_of(q, p)) is Int && 0
        <= far.page_of(q, p)->Int_0 < far.pages by {
        assert(t.names_page(m, args, q, p)) by {
            reveal(EntryTables::sound);
        }
        lemma_list_there(u, (lists, g.t.table), (chip, own), r, (q, p));
    }
}

/// Word `p` of request `q`'s list is the word of memory.
proof fn lemma_list_there(
    u: Lowered,
    (v, at): (HloMeaning, Lies),
    (c, n): (int, EntriesNamed),
    r: ProgramLaunch,
    (q, p): (int, int),
)
    requires
        is_array(u, v, at, c, seq![n.requests, n.listed]) && u.happened(r) && at.element is I32,
        0 <= q < n.requests && 0 <= p < n.listed,
        element_bytes(r.m0, at.array().begins(r.args), at.element, q * n.listed + p) is Some,
    ensures
        (v(u.start(r)).at)(c, seq![q, p]) == HloNum::Int(
            word_of(at.array(), r.m0, r.args, q * n.listed + p),
        ),
{
    let (shape, at2) = (seq![n.requests, n.listed], seq![q, p]);
    lemma_patterns(
        at.element,
        element_bytes(r.m0, at.array().begins(r.args), at.element, q * n.listed + p)->0,
    );
    super::attended::tables::lemma_flat_two(n.requests, n.listed, q, p);
    assert(inside(shape, at2)) by {
        reveal(inside);
        assert forall|k: int| 0 <= k < 2 implies 0 <= #[trigger] at2[k] < shape[k] by {
            assert(k == 0 || k == 1);
        }
    }
    reveal(is_array);
    reveal(numbers_of);
}

/// What the check has found of the whole node.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) struct EntriesSeenOf {
    /// The window's part.
    pub near: NearFound,
    /// The tables.
    pub g: TablesFound,
    /// The pool of codes and scales, and that of turned numbers.
    pub pools: (PoolBehind, PoolBehind),
    /// The three lists.
    pub runs: (RunFound, RunFound, RunFound),
}

/// The runs that the three lists have to be.
pub(crate) open spec fn runs_asked(n: EntriesNote, pools: (PoolBehind, PoolBehind)) -> (
    RunAsked,
    RunAsked,
    RunAsked,
) {
    let (z, eighths) = (n.near, Element::F8E4M3Fn);
    let of = |lie: Lies, of: Element, wide: u64, first: u64, many: u64|
        RunSeen { array: lie, of, wide, first, many };
    let ends = (z.width - z.codes) as u64;
    (
        RunAsked {
            a: 5,
            run: of(pools.0.lie, eighths, z.width, 0, z.codes),
            by: KeptAs::Bits(eighths),
        },
        RunAsked {
            a: 6,
            run: of(pools.0.lie, eighths, z.width, z.codes, (z.codes / z.group) as u64),
            by: KeptAs::Power,
        },
        RunAsked {
            a: 7,
            run: of(pools.1.lie, Element::Bf16, ends, 0, ends),
            by: KeptAs::Bits(Element::Bf16),
        },
    )
}

/// **What the check finds of the three lists of entries.**
pub(crate) open spec fn is_far(
    x: NodesAsked<'_>,
    (n, z, s): (EntriesNote, HloMeaning, EntriesSeenOf),
    (b, chip): (int, int),
) -> bool {
    let (own, g, f) = (named_by(n), s.g, x.f.values());
    let (one, two) = s.pools;
    let (p, q, r) = runs_asked(n, s.pools);
    &&& are_tables(x, (own, z), g, chip)
    &&& is_pool(x, (own, g), (one, n.coded), chip) && is_pool(x, (own, g), (two, n.turned), chip)
    &&& volume(f.ty(n.coded).shape) == volume(f.ty(one.note.value).shape)
    &&& volume(f.ty(n.turned).shape) == volume(f.ty(two.note.value).shape)
    &&& is_run(x, (b, g), (one, p, s.runs.0)) && is_run(x, (b, g), (one, q, s.runs.1))
    &&& is_run(x, (b, g), (two, r, s.runs.2)) && one.lie.element is U8 && two.lie.element is U16
}

/// **The three lists of entries are the node's operands behind the window's**, and the lists of a
/// row are numbers where its request is known.
pub(crate) proof fn lemma_far_unit(
    x: NodesAsked<'_>,
    (n, z, s): (EntriesNote, HloMeaning, EntriesSeenOf),
    (b, chip): (int, int),
    u: Lowered,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.who.nodes@[b].chip == chip && 0 <= chip
            < x.f.it().chips,
        n.holds(x.f.values()) && n.near.is_laid(x.f.values()) && is_far(x, (n, z, s), (b, chip)),
        n.may_close(x.f.values(), z),
        x.held().is_unit(u),
    ensures
        ({
            let at = entries_at((n, z), x.f.values(), s.near.found(), chip);
            &&& u.operand_is(b, 5, at.operands()[5]) && u.operand_is(b, 6, at.operands()[6])
            &&& u.operand_is(b, 7, at.operands()[7]) && entries_lists_known(
                u,
                b,
                without_choice(at),
            )
        }),
{
    let (f, own, g, near) = (x.f.values(), named_by(n), s.g, s.near.found());
    let at = entries_at((n, z), f, near, chip);
    let (one, two) = s.pools;
    let (p, q, r) = runs_asked(n, s.pools);
    let bare = EntriesNode { lists: arbitrary(), ..at };
    lemma_entries_fit((n, z), x, near, chip);
    assert(n.sized() && n.near.codes < n.near.width && 0 < n.near.group) by {
        reveal(EntriesNote::holds);
    }
    lemma_run_unit(x, (own, z, g), (b, chip, n.coded), (one, p, s.runs.0), (bare, u));
    lemma_run_unit(x, (own, z, g), (b, chip, n.coded), (one, q, s.runs.1), (bare, u));
    lemma_run_unit(x, (own, z, g), (b, chip, n.turned), (two, r, s.runs.2), (bare, u));
    assert forall|e: ProgramLaunch, i: int|
        u.happened(e) && #[trigger] u.item(e, i) && u.request_known(e, i, b) implies without_choice(
        at,
    ).known(u.start(e), i) by {}
    reveal(entries_lists_known);
}

/// In one unit whose ports read what is asked, the node owes nothing more.
proof fn lemma_entries_in_unit(
    x: NodesAsked<'_>,
    asks: Seq<PortAsked>,
    (n, s): (EntriesNote, EntriesSeenOf),
    (b, chip): (int, int),
    u: Lowered,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && n.holds(x.f.values()) && n.near.is_laid(
            x.f.values(),
        ),
        x.who.nodes@[b].chip == chip && 0 <= chip < x.f.it().chips,
        x.asked.contract.body@[b].args@.len() == 8,
        x.who.nodes@[b].note < x.f.noted().len() && x.f.noted()[x.who.nodes@[b].note as int]
            == LoweringNote::AttendEntries(n),
        x.who.nodes@[b].at == (super::unit::ValueSeen {
            value: n.near.value,
            bits_of: None,
            of: super::unit::SeenAs::Itself,
        }),
        head_right(x.held(), b, ProvedOperator::AttendBlocks, n.words@, n.near.rows),
        is_near(x, asks, (n.near, s.near.found()), (b, chip)) && n.read is All,
        is_far(x, (n, closed_in(n, x.f.values()), s), (b, chip)),
        x.held().given(u, asks, b),
    ensures
        u.node_owed(b) && gives_on(x.held(), u, b),
{
    reveal(ProvedOperator::stands);
    let (h, f, words, g) = (x.held(), x.f.values(), attr_words(n.words@), s.near.found());
    let z = closed_in(n, f);
    let at = entries_at((n, z), f, g, chip);
    assert(without_choice(at) == at);
    lemma_entries_fit((n, z), x, g, chip);
    lemma_note_fits(n.near, x, g, chip);
    lemma_lists_read(n.near, x, g, chip);
    lemma_entry_lists_read((n, z), x, g, chip);
    lemma_near_unit(x, asks, (n.near, g), (b, chip), u);
    lemma_unit(h, u);
    assert(u.nodes[b].m == (f.m)(n.near.value));
    assert(has_its_rows(u, b, n.near.rows as int, f.ty(n.near.value)) && stands_for::<
        ShapedOp<AttendBlocks>,
    >(u.sem.policy, u.k.body[b].op, words)) by {
        reveal(head_right);
    }
    lemma_is_operator::<ShapedOp<AttendBlocks>>(u.sem, u.k.body[b].op, words);
    lemma_has_shape(u, b, n.near.rows as int, f.ty(n.near.value));
    lemma_far_unit(x, (n, z, s), (b, chip), u);
    assert(entry_tables_right(u, at)) by {
        assert forall|r: ProgramLaunch| #[trigger] u.happened(r) implies at.a.tables_hold(
            (u.start(r), chip),
            item_count(r.m0, r.args, u.k),
        ) by {
            reveal(launches_right);
            lemma_far_right(x, (n, z, s.g), (b, chip), (u, r));
        }
        reveal(entry_tables_right);
    }
    assert forall|a: int| 0 <= a < 8 implies #[trigger] u.operand_is(b, a, at.operands()[a]) by {
        if a < 5 {
            assert(at.operands()[a] == at.near.operands()[a]);
        } else {
            assert(a == 5 || a == 6 || a == 7);
        }
    }
    lemma_entries_owed(u, b, at);
}

/// **The node owes nothing more**, in each unit of these parts whose ports read what is asked.
proof fn lemma_entries_right(
    x: NodesAsked<'_>,
    asks: Seq<PortAsked>,
    (n, s): (EntriesNote, EntriesSeenOf),
    (b, chip): (int, int),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && n.holds(x.f.values()) && n.near.is_laid(
            x.f.values(),
        ),
        x.who.nodes@[b].chip == chip && 0 <= chip < x.f.it().chips,
        x.asked.contract.body@[b].args@.len() == 8,
        x.who.nodes@[b].note < x.f.noted().len() && x.f.noted()[x.who.nodes@[b].note as int]
            == LoweringNote::AttendEntries(n),
        x.who.nodes@[b].at == (super::unit::ValueSeen {
            value: n.near.value,
            bits_of: None,
            of: super::unit::SeenAs::Itself,
        }),
        head_right(x.held(), b, ProvedOperator::AttendBlocks, n.words@, n.near.rows),
        is_near(x, asks, (n.near, s.near.found()), (b, chip)) && n.read is All,
        is_far(x, (n, closed_in(n, x.f.values()), s), (b, chip)),
    ensures
        node_right(x.held(), asks, b),
{
    let h = x.held();
    assert forall|u: Lowered| #[trigger] h.given(u, asks, b) implies u.node_owed(b) && gives_on(
        h,
        u,
        b,
    ) by {
        lemma_entries_in_unit(x, asks, (n, s), (b, chip), u);
    }
    reveal(node_right);
}

// ---------------------------------------------------------------- The check
/// How many numbers a value has, if 64 bits count them.
fn size_of(x: NodesAsked<'_>, v: Val) -> (r: Option<u64>)
    requires
        x.right(),
    ensures
        r matches Some(n) ==> n == volume(x.f.values().ty(v).shape),
{
    let t = x.steps.ty(v)?;
    crate::builder::count(t.shape.as_slice())
}

/// Whether two values have as many numbers.
fn are_as_many(x: NodesAsked<'_>, v: Val, k: &StoredRowsNote) -> (r: bool)
    requires
        x.right(),
    ensures
        r ==> volume(x.f.values().ty(v).shape) == volume(x.f.values().ty(k.value).shape),
{
    match (size_of(x, v), size_of(x, k.value)) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

/// The three lists of entries, by the step's tables `g`.
pub(crate) fn check_far(
    x: NodesAsked<'_>,
    b: usize,
    n: &EntriesNote,
    (near, g): (NearFound, TablesFound),
    Ghost(closed): Ghost<HloMeaning>,
) -> (r: Result<EntriesSeenOf, No>)
    requires
        x.right() && b < x.who.nodes@.len() && n.holds(x.f.values()),
        x.who.nodes@[b as int].chip < x.f.it().chips,
        8 <= x.asked.contract.body@[b as int].args@.len(),
        are_tables(x, (named_by(*n), closed), g, x.who.nodes@[b as int].chip as int),
    ensures
        r matches Ok(s) ==> s.near == near && s.g == g && is_far(
            x,
            (*n, closed, s),
            (b as int, x.who.nodes@[b as int].chip as int),
        ),
{
    let (chip, z) = (x.who.nodes[b].chip, &n.near);
    proof {
        reveal(EntriesNote::holds);
        lemma_named_typed(*n, x);
    }
    let own = names_of(n);
    let one = find_pool(x, (&own, &g), n.coded, chip)?;
    let two = find_pool(x, (&own, &g), n.turned, chip)?;
    if !are_as_many(x, n.coded, &one.note) || !are_as_many(x, n.turned, &two.note) || !same_element(
        one.lie.element,
        Element::U8,
    ) || !same_element(two.lie.element, Element::U16) {
        return Err("pools of entries that lie otherwise than the text reads them");
    }
    let (eighths, half, ends) = (Element::F8E4M3Fn, Element::Bf16, z.width - z.codes);
    let run = RunSeen { array: one.lie, of: eighths, wide: z.width, first: 0, many: z.codes };
    let codes = RunAsked { a: 5, run, by: KeptAs::Bits(eighths) };
    let scales = RunAsked {
        a: 6,
        run: RunSeen { first: z.codes, many: z.codes / z.group, ..run },
        by: KeptAs::Power,
    };
    let turned = RunAsked {
        a: 7,
        run: RunSeen { array: two.lie, of: half, wide: ends, first: 0, many: ends },
        by: KeptAs::Bits(half),
    };
    let runs = (
        check_run(x, b, &g, (&one, codes))?,
        check_run(x, b, &g, (&one, scales))?,
        check_run(x, b, &g, (&two, turned))?,
    );
    Ok(EntriesSeenOf { near, g, pools: (one, two), runs })
}

/// Whether the queries by heads are another shape of the given ones, by the module's steps.
fn check_laid(x: NodesAsked<'_>, n: &EntriesNote) -> (r: Result<(), No>)
    requires
        x.right() && n.holds(x.f.values()),
    ensures
        r is Ok ==> n.near.is_laid(x.f.values()),
{
    let of_the_given = match reshaped_from(x.steps, n.near.query) {
        Some(v) => v.0 == n.near.given.0,
        None => false,
    };
    if !of_the_given {
        return Err("queries by heads that are another shape of other numbers than the given ones");
    }
    proof {
        reveal(EntriesNote::holds);
        reveal(WindowNote::is_laid);
    }
    Ok(())
}

/// **Whether node `b` is the attention over the last kept rows and over all entries of the closed
/// blocks that its note says.**
///
/// # Errors
/// What of the node, of the text or of the contract is another, by its name.
pub(crate) fn check_attend_entries(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        x.who.nodes@[b as int].note < x.f.noted().len(),
        *note == x.f.noted()[x.who.nodes@[b as int].note as int],
        note.holds(x.f.values()) && note is AttendEntries,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    let LoweringNote::AttendEntries(n) = note else {
        return Err("a node whose note is no attention's over entries");
    };
    proof {
        assert(n.holds(x.f.values())) by {
            reveal(LoweringNote::holds);
        }
    }
    let EntriesRead::All(closed) = n.read else {
        return Err("an attention over entries that a choice has taken, as if it read them all");
    };
    check_laid(x, n)?;
    check_head(x, b, ProvedOperator::AttendBlocks, n.words.as_slice(), n.near.rows, n.near.value)?;
    if x.asked.contract.body[b].args.len() != 8 {
        return Err("an attention over entries with other operands than it has");
    }
    let near = check_near(x, b, &n.near, asks)?;
    let chip = x.who.nodes[b].chip;
    proof {
        reveal(EntriesNote::holds);
        lemma_named_typed(*n, x);
    }
    let at = find_first_rows(x, closed, chip)?;
    let g = find_step_tables(x, &names_of(n), (chip, near.given.0.tables.served), at)?;
    let found = check_far(x, b, n, (near, g), Ghost((x.f.values().m)(closed)))?;
    proof {
        let chip = x.who.nodes@[b as int].chip as int;
        lemma_entries_right(x, asks@, (*n, found), (b as int, chip));
    }
    Ok(())
}

} // verus!
