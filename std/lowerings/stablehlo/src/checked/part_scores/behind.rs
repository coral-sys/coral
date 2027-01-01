//! **The lists of the search's nodes that go on with the step's own entries**
//! (`find_scores_behind`, and for the count [`super::count`]): the program stores the entries that
//! the step's rows close, and the search reads the two pools as the stores left them. The finder
//! asks the text for the stores and the contract for the operands, and gives the same as the finder
//! of an index that lay in memory: what each row is told.
#[cfg(verus_keep_ghost)]
use super::super::attended::is_array;
use super::super::attended::find_array;
use super::super::asked::No;
use super::super::blocks::reshaped_from;
#[cfg(verus_keep_ghost)]
use super::super::blocks::{has_types, lemma_has_types};
use super::super::bytes::named::Lies;
use super::super::entries::{before::*, RunSeen};
#[cfg(verus_keep_ghost)]
use super::super::entries::{asked::AskedBeside, counted::*, EntriesSeen};
use super::super::entries_kept::{beside_listed, find_listed, same_lies};
#[cfg(verus_keep_ghost)]
use super::super::entry_stores::*;
use super::super::held::NodesAsked;
#[cfg(verus_keep_ghost)]
use super::super::held::*;
use super::super::kept_lines::rows_kept_in;
#[cfg(verus_keep_ghost)]
use super::super::kept_lines::KeptAs;
use super::super::listed_brought::{check_listed_bits, check_listed_codes, ListedGiven};
#[cfg(verus_keep_ghost)]
use super::super::listed_brought::{has_rows_of, listed_in, store_lists};
use super::super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::super::note::{all_hold, ModuleValues};
use super::super::scores_behind::StoresFound;
#[cfg(verus_keep_ghost)]
use super::super::unit::node_meaning;
#[cfg(verus_keep_ghost)]
use super::super::scores_behind::*;
use super::super::stored_rows::StoredRowsNote;
use super::{FoundTables, PartScoresNote};
#[cfg(verus_keep_ghost)]
use super::{
    are_tables, count::counts_list, lemma_rows_named, lemma_run_asked, lemma_tables_of, lists_told,
};
use crate::builder::{same_element, same_shape};
use crate::ir::{Element, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::element_bytes, num::HloNum, ops::*, unit::*, wire::*, HloMeaning, RunStart,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    compose::*, entries_shown::*, lists_by::gone_on_by, norm::regrouped, pages_shown::rows_are,
    row_store::*, row_store_calls::numbered, rows::*, search_told::*,
};
use coral_plan_schema::data::OperandWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
use coral_spec::execution::{kernel_contract::OwnItems, memory::Affine};
use crate::proofs::search_told::IndexTold;
use vstd::prelude::*;

verus! {

/// What the program reads of the index, with the nodes that make the codes and the scales.
pub(super) open spec fn read_of(
    n: PartScoresNote,
    f: ModuleValues,
    nodes: (HloMeaning, HloMeaning),
    chip: int,
) -> ReadBehind {
    ReadBehind {
        z: n.of_index(),
        index: n.arrays(f),
        counts: ((f.m)(n.closed), (f.m)(n.starts)),
        who: n.who(f, chip),
        nodes,
        chip,
    }
}

/// **The two stores behind which the index is read**, and where their pools lay before the launch.
pub(super) struct FoundBehind {
    /// The stores.
    pub s: StoresFound,
    /// The pools.
    pub lie: (Lies, Lies),
}

/// What was found of them, for every unit.
pub(super) open spec fn are_stores(
    x: NodesAsked<'_>,
    n: PartScoresNote,
    (g, d): (FoundTables, FoundBehind),
    chip: int,
) -> bool {
    let (f, s, t, w) = (x.f.values(), d.s, g.t, g.beside);
    let k = read_contract(*x.asked.contract);
    &&& s.is_step((x.f.it().program(), k), f, chip) && s.codes.1.sizes.0 == n.rows
    &&& forall|nodes: (HloMeaning, HloMeaning)| s.fills(f, #[trigger] read_of(n, f, nodes, chip))
    &&& same_step(s.of_codes(f, chip).0, (t, w))
    &&& d.lie.0.element is U8 && d.lie.1.element is U32
    &&& forall|u: Lowered| #[trigger]
        x.held().is_unit(u) ==> is_array(
            u,
            (f.m)(s.codes.0.pool),
            d.lie.0,
            chip,
            f.ty(s.codes.0.pool).shape,
        ) && is_array(u, (f.m)(s.scales.0.pool), d.lie.1, chip, f.ty(s.scales.0.pool).shape)
}

/// The note of the store that value `v`, an array of the index, is the pool of: as the store left
/// it, or in another shape.
fn store_under<'a>(x: NodesAsked<'a>, v: Val) -> (r: Result<&'a StoredRowsNote, No>)
    requires
        x.right(),
    ensures
        r matches Ok(k) ==> {
            let f = x.f.values();
            &&& k.holds(f) && f.has(v)
            &&& regrouped((f.m)(v), (f.m)(k.value), f.ty(k.value).shape, f.ty(v))
        },
{
    let unstored = "an index behind the step that no store of the step left";
    let notes = x.f.notes();
    let at = match rows_kept_in(notes, v) {
        Some(at) => at,
        None => {
            let Some(left) = reshaped_from(x.steps, v) else {
                return Err(unstored);
            };
            let another = match (x.steps.ty(left), x.steps.ty(v)) {
                (Some(from), Some(to)) => !same_shape(&from.shape, &to.shape),
                _ => false,
            };
            match rows_kept_in(notes, left) {
                Some(at) if another => at,
                _ => return Err(unstored),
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
        reveal(StoredRowsNote::holds);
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

/// Whether the elements of a value are of this type.
fn is_of(x: NodesAsked<'_>, v: Val, e: Element) -> (r: bool)
    requires
        x.right(),
    ensures
        r ==> x.f.values().ty(v).element == e,
{
    match x.steps.ty(v) {
        Some(t) => same_element(t.element, e),
        None => false,
    }
}

/// **The stores that the index's two arrays are left by**, of the step that the tables tell of.
pub(super) fn find_stores(
    x: NodesAsked<'_>,
    chip: u64,
    (n, g): (&PartScoresNote, &FoundTables),
) -> (r: Result<FoundBehind, No>)
    requires
        x.right() && n.holds(x.f.values()) && are_tables(x, *n, *g, chip as int) && chip
            < x.f.it().chips,
    ensures
        r matches Ok(d) ==> are_stores(x, *n, (*g, d), chip as int),
{
    let (a, b) = (store_under(x, n.codes)?, store_under(x, n.scales)?);
    let (_, codes) = find_array(x, a.pool, chip)?;
    let (_, scales) = find_array(x, b.pool, chip)?;
    let of = (x.steps.whole(), x.steps, x.f.notes());
    if x.asked.contract.events.is_empty() || a.rows == 0 {
        return Err("a step that makes no entries");
    }
    let writes = &x.asked.contract.events[0].writes;
    let one = find_listed(x.asked, of, writes, (chip, codes.buffer.0), a)?;
    let two = beside_listed(x.asked, of, (chip, &one), (a, b))?;
    // An entry is a line of each pool: all its codes, and its one scale.
    let whole = a.wide == n.width && a.first == 0 && a.many == n.width && b.wide == 1 && b.first
        == 0 && b.many == 1;
    let laid = one.sizes.0 == n.rows && one.sizes.1 == n.stored && one.sizes.2 == n.each;
    if !whole || !laid {
        return Err("a store whose entries lie otherwise than the search reads them");
    }
    if !same_element(codes.element, Element::U8) || !same_element(scales.element, Element::U32)
        || !is_of(x, n.codes, Element::U8) || !is_of(x, n.scales, Element::U32) {
        return Err("an index that does not lie as bytes and as the bits of its scales");
    }
    let (t, c) = (&one.said.0, &one.said.1);
    let same = same_lies(&t.lens, &g.beside.lens) && same_lies(&t.starts, &g.t.starts) && same_lies(
        &t.table,
        &g.t.table,
    ) && same_lies(&c.up_to, &g.t.closed);
    let counted = t.rows == g.t.rows && t.served == g.t.served && t.requests == g.t.requests
        && t.listed == g.t.listed && one.note.block == g.beside.block;
    if !same || !counted {
        return Err("a store of another step than the one whose entries are read");
    }
    let s = StoresFound { codes: (same_note(a), one), scales: (same_note(b), two) };
    let d = FoundBehind { s, lie: (codes, scales) };
    proof {
        let f = x.f.values();
        x.asked.lemma_reads();
        assert(s.codes.0 == *a && s.scales.0 == *b);
        assert forall|nodes: (HloMeaning, HloMeaning)|
            s.fills(f, #[trigger] read_of(*n, f, nodes, chip as int)) by {
            assert(f.ty(n.codes) == (Ty {
                element: Element::U8,
                shape: seq![n.stored, n.each, n.width],
            }));
            assert(f.ty(n.scales) == (Ty { element: Element::U32, shape: seq![n.stored, n.each] }));
        }
    }
    Ok(d)
}

/// An operand that goes on with the step's own entries: its port, its node and its two sums.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(super) struct GoesFound {
    /// The port.
    pub init: u64,
    /// The node that makes the entries.
    pub body: usize,
    /// The sums.
    pub sums: Ghost<(Affine, OwnItems)>,
}

impl GoesFound {
    /// The operand.
    pub(super) open spec fn operand(self) -> (nat, nat, Affine, OwnItems) {
        (self.init as nat, self.body as nat, self.sums@.0, self.sums@.1)
    }
}

/// Whether operand `a` of node `b` is such a one, over a run of the entries.
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
pub(super) fn find_goes(
    x: NodesAsked<'_>,
    (b, a): (usize, usize),
    g: &FoundTables,
    run: &RunSeen,
) -> (r: Result<GoesFound, No>)
    requires
        x.right() && b < x.who.nodes@.len() && a < x.asked.contract.body@[b as int].args@.len(),
    ensures
        r matches Ok(o) ==> o.body < b && 0 < g.beside.block <= i32::MAX && forall|u: Lowered|
         #[trigger]
            x.held().is_unit(u) ==> goes_behind(
                u,
                (b as int, a as int),
                o.operand(),
                (g.t, g.beside),
                run.run(),
            ),
{
    proof {
        reveal(crate::meaning::wire::read_operand);
    }
    let OperandWire::Extended { init, body, count, own } = &x.asked.contract.body[b].args[a] else {
        return Err("one list that goes on with the step's own entries, and one that does not");
    };
    if *init >= x.asked.contract.inputs.len() as u64 || *body >= b as u64 {
        return Err("a port that the contract has not, or a node that comes later");
    }
    let at = *body as usize;
    if x.who.nodes[at].chip != x.who.nodes[b].chip {
        return Err("entries that another chip makes");
    }
    let port = &x.asked.contract.inputs[*init as usize];
    check_before_port(x.asked, port, (&g.t, &g.beside), run)?;
    check_goes_on((count, own), (&g.t, &g.beside))?;
    let o = GoesFound {
        init: *init,
        body: at,
        sums: Ghost((read_affine(*count), read_own_items(*own))),
    };
    proof {
        let h = x.held();
        assert forall|u: Lowered| #[trigger] h.is_unit(u) implies goes_behind(
            u,
            (b as int, a as int),
            o.operand(),
            (g.t, g.beside),
            run.run(),
        ) by {
            lemma_unit(h, u);
            assert(u.k.body[b as int] == read_body_node(h.c.body@[b as int]));
            assert(u.k.inputs[*init as int] == read_port(h.c.inputs@[*init as int])) by {
                reveal(read_contract);
            }
        }
    }
    Ok(o)
}

// ---------------------------------------------------------------- One unit
/// Whose the rows are and how many, for both runs of the entries: what the tables say in one unit,
/// whatever was stored.
proof fn lemma_runs_named(
    x: NodesAsked<'_>,
    (n, g, d): (PartScoresNote, FoundTables, FoundBehind),
    (u, b): (Lowered, int),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && n.holds(x.f.values()),
        are_tables(x, n, g, x.who.nodes@[b].chip as int) && are_stores(
            x,
            n,
            (g, d),
            x.who.nodes@[b].chip as int,
        ) && x.held().is_unit(u),
    ensures
        ({
            let (f, c) = (x.f.values(), u.nodes[b].chip);
            let runs = runs_of(d.lie, n.of_index());
            &&& rows_are(u, g.t.tables().shown(runs.0, (u.rd.codec)(runs.0.of)), n.who(f, c))
            &&& rows_are(u, g.t.tables().shown(runs.1, (u.rd.codec)(runs.1.of)), n.who(f, c))
            &&& forall|r: ProgramLaunch, i: int|
                u.happened(r) && #[trigger] u.item(r, i) ==> 0 <= i < n.rows
        }),
{
    let (f, c) = (x.f.values(), u.nodes[b].chip);
    let runs = runs_of(d.lie, n.of_index());
    lemma_tables_of(x, (n, g), (u, b));
    assert forall|l: ProgramLaunch| #[trigger] u.happened(l) implies l.args.base.contains_key(
        runs.0.array.buffer,
    ) && l.args.base.contains_key(runs.1.array.buffer) by {
        reveal(is_array);
    }
    assert forall|l: ProgramLaunch, i: int| u.happened(l) && #[trigger] u.item(l, i) implies 0 <= i
        < n.rows by {
        lemma_run_asked(u, g, n, l);
    }
    lemma_rows_named(n, f, g, u, c, (runs.0, (u.rd.codec)(runs.0.of)));
    lemma_rows_named(n, f, g, u, c, (runs.1, (u.rd.codec)(runs.1.of)));
}

/// **What the stores and the tables are in one unit**, in the words of their proof.
proof fn lemma_behind_unit(
    x: NodesAsked<'_>,
    (n, g, d): (PartScoresNote, FoundTables, FoundBehind),
    (u, b): (Lowered, int),
    nodes: (HloMeaning, HloMeaning),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && n.holds(x.f.values()),
        are_tables(x, n, g, x.who.nodes@[b].chip as int) && are_stores(
            x,
            n,
            (g, d),
            x.who.nodes@[b].chip as int,
        ) && x.held().is_unit(u),
    ensures
        ({
            let (f, c, w) = (x.f.values(), u.nodes[b].chip, g.beside);
            let r = read_of(n, f, nodes, c);
            let runs = runs_of(d.lie, r.z);
            &&& is_behind(u, d.s, f, r, (g.t, w)) && counts_told(
                u,
                (g.t, w),
                r.who,
                three_of(d.s, f, r),
            )
            &&& rows_are(u, g.t.tables().shown(runs.0, (u.rd.codec)(runs.0.of)), r.who)
            &&& rows_are(u, g.t.tables().shown(runs.1, (u.rd.codec)(runs.1.of)), r.who)
            &&& is_array(u, r.counts.0, g.t.closed, c, seq![n.rows])
            &&& forall|r: ProgramLaunch, i: int|
                u.happened(r) && #[trigger] u.item(r, i) ==> 0 <= i < n.rows
        }),
{
    let (f, c, w) = (x.f.values(), u.nodes[b].chip, g.beside);
    let r = read_of(n, f, nodes, c);
    let (runs, s) = (runs_of(d.lie, r.z), d.s);
    lemma_tables_of(x, (n, g), (u, b));
    assert(u.k == read_contract(*x.asked.contract)) by {
        lemma_unit(x.held(), u);
    }
    assert forall|l: ProgramLaunch| #[trigger] u.happened(l) implies ints_hold(
        u.k.events[0].int_pre,
        l.m0,
        l.args,
    ) && l.args.base.contains_key(runs.0.array.buffer) && l.args.base.contains_key(
        runs.1.array.buffer,
    ) by {
        lemma_run_asked(u, g, n, l);
        reveal(is_array);
    }
    assert(stands_in(u, (g.t, w))) by {
        reveal(stands_in);
    }
    lemma_runs_named(x, (n, g, d), (u, b));
    lemma_found_store((s.codes.1, s.codes.0), (u.p, u.k), f, c);
    lemma_counts_told(
        (u, s.of_codes(f, c).0),
        (f, s.of_codes(f, c).1),
        (g.t, w),
        (runs.0, (u.rd.codec)(runs.0.of)),
        (counts_of(s, f, r), r.who),
    );
}

/// The pool of one half as it was, in the words of a list of its entries.
proof fn lemma_pool_laid(
    (u, c): (Lowered, int),
    f: ModuleValues,
    (k, lie, of): (StoredRowsNote, Lies, Element),
    (n, g): (PartScoresNote, FoundTables),
)
    requires
        k.holds(f) && k.first == 0 && k.many == k.wide && k.places == n.stored * n.each,
        is_array(u, (f.m)(k.pool), lie, c, f.ty(k.pool).shape),
        n.typed(f) && g.sized(n) && g.there(n, f, u, c) && 0 < n.each,
        (of is F8E4M3Fn && lie.element is U8) || (of is F32 && lie.element is U32),
    ensures
        ({
            let run = EntryRun {
                array: lie.array(),
                of,
                wide: k.wide as int,
                first: 0,
                many: k.wide as nat,
            };
            let v = EntryValues {
                array: (f.m)(k.pool),
                lists: (f.m)(n.lists),
                closed: (f.m)(n.closed),
            };
            &&& holds_entries(u, (g.t.tables(), run), v, c, (f.ty(k.pool).shape, n.rows))
            &&& entries_fit((g.t.tables(), run), f.ty(k.pool).shape)
        }),
{
    reveal(is_array);
    reveal(holds_entries);
    reveal(entries_fit);
    reveal(run_fits);
    reveal(StoredRowsNote::holds);
    reveal(numbered);
    reveal(RowPool::fits);
}

// ---------------------------------------------------------------- The two nodes
/// The run of the scales, and of the codes.
pub(super) fn runs_seen(n: &PartScoresNote, d: &FoundBehind) -> (r: (RunSeen, RunSeen))
    ensures
        (r.0.run(), r.1.run()) == runs_of(d.lie, n.of_index()),
{
    let codes = RunSeen {
        array: d.lie.0,
        of: Element::F8E4M3Fn,
        wide: n.width,
        first: 0,
        many: n.width,
    };
    (codes, RunSeen { array: d.lie.1, of: Element::F32, wide: 1, first: 0, many: 1 })
}

/// The scales that are stored are the bits of the node's that the operand goes on with.
pub(super) fn check_scales(x: NodesAsked<'_>, b: usize, d: &FoundBehind, o: &GoesFound) -> (r:
    Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        r is Ok ==> store_lists(
            (x.held(), x.f.values()),
            (b as int, x.who.nodes@[b as int].chip as int, o.body as int),
            (d.s.scales.0.new, d.s.scales.1.note.which),
            (x.f.values().ty(d.s.scales.1.note.which).shape[0] as int, 0, 1),
            (Element::U32, KeptAs::Bits(Element::F32)),
        ) && has_rows_of(x.held(), o.body as int, 1),
{
    let k = ListedGiven {
        new: d.s.scales.0.new,
        at: 0,
        node_at: o.body,
        which: d.s.scales.1.note.which,
    };
    check_listed_bits(x, (b, k), 1, (Element::F32, Element::U32))
}

/// A node's rows of `many` floats.
pub(super) proof fn lemma_wide(h: HeldAgainst, u: Lowered, (j, many): (int, u64))
    requires
        has_rows_of(h, j, many) && h.is_unit(u),
    ensures
        forall|w: RunStart| is_wide((#[trigger] (u.nodes[j].m)(w)).ty, many as int),
{
    reveal(has_rows_of);
    reveal(typed_as);
}

/// The pools' values and the nodes' have their types.
proof fn lemma_typed_behind(
    x: NodesAsked<'_>,
    (n, d): (PartScoresNote, FoundBehind),
    nodes: (HloMeaning, HloMeaning),
    chip: int,
)
    requires
        x.right() && d.s.codes.0.holds(x.f.values()) && d.s.scales.0.holds(x.f.values()),
        forall|w: RunStart| is_wide((#[trigger] (nodes.0)(w)).ty, n.width as int),
        forall|w: RunStart| is_wide((#[trigger] (nodes.1)(w)).ty, 1),
    ensures
        typed_behind(d.s, x.f.values(), read_of(n, x.f.values(), nodes, chip)),
{
    lemma_has_types(x.steps);
    reveal(has_types);
    reveal(StoredRowsNote::holds);
}

/// The scales' operand of a node, in one unit: a list of f32 with as many members as the program
/// knows that the row has closed blocks.
pub(super) proof fn lemma_scales_unit(
    x: NodesAsked<'_>,
    (n, g, d): (PartScoresNote, FoundTables, FoundBehind),
    (a, o): (int, GoesFound),
    (u, b): (Lowered, int),
    nodes: (HloMeaning, HloMeaning),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && n.holds(x.f.values()),
        are_tables(x, n, g, x.who.nodes@[b].chip as int) && are_stores(
            x,
            n,
            (g, d),
            x.who.nodes@[b].chip as int,
        ) && x.held().is_unit(u),
        goes_behind(u, (b, a), o.operand(), (g.t, g.beside), runs_of(d.lie, n.of_index()).1),
        nodes.1 == u.nodes[o.body as int].m && forall|w: RunStart|
            is_wide((#[trigger] (nodes.1)(w)).ty, 1),
    ensures
        ({
            let (f, c) = (x.f.values(), u.nodes[b].chip);
            let l = told_behind((d.s, f), read_of(n, f, nodes, c), (g.t, d.lie)).scales;
            &&& u.operand_is(b, a, OperandMeaning::List(Element::F32, l))
            &&& counts_list(u, b, ((f.m)(n.closed), l), c)
        }),
{
    let (f, c, s, w) = (x.f.values(), u.nodes[b].chip, d.s, g.beside);
    let r = read_of(n, f, nodes, c);
    let run = runs_of(d.lie, r.z).1;
    lemma_behind_unit(x, (n, g, d), (u, b), nodes);
    lemma_tables_of(x, (n, g), (u, b));
    let k = s.scales.0;
    assert(s.fills(f, read_of(n, f, nodes, c)));
    lemma_pool_laid((u, c), f, (k, d.lie.1, Element::F32), (n, g));
    let v = EntryValues { array: (f.m)(k.pool), lists: (f.m)(n.lists), closed: (f.m)(n.closed) };
    let (old, many, last) = three_of(s, f, r);
    lemma_one_list(
        u,
        (b, a),
        o.operand(),
        (g.t, w, run),
        v,
        (f.ty(k.pool).shape, n.rows),
        (r.who, old, many, last),
    );
    let l = told_behind((s, f), r, (g.t, d.lie)).scales;
    assert(l == gone_on_by(
        old_list((g.t.tables(), run), v, r.who, old),
        nodes.1,
        (many, last),
        w.block as int,
    ));
    assert forall|q: ProgramLaunch, i: int|
        u.happened(q) && u.item(q, i) && u.sources_known(q, i, b) && #[trigger] u.nodes_known(
            q,
            i,
            b,
        ) implies index_at((f.m)(n.closed)(u.start(q)), c, i) == HloNum::Int(
        l(u.start(q), c, i).len() as int,
    ) by {
        assert(u.item(q, i) && 0 <= i < n.rows);
        assert(element_bytes(
            q.m0,
            g.t.closed.array().begins(q.args),
            g.t.closed.element,
            i,
        ) is Some) by {
            reveal(stands_in);
            reveal(EntryTables::sound);
            reveal(rows_are);
            assert(g.t.tables().has_row(q.m0, q.args, i, (r.who)(u.start(q), i)));
        }
        lemma_word_there(u, ((f.m)(n.closed), g.t.closed), (c, n.rows, i), q);
    }
    reveal(counts_list);
}

/// The codes' operand, in one unit.
proof fn lemma_codes_unit(
    x: NodesAsked<'_>,
    (n, g, d): (PartScoresNote, FoundTables, FoundBehind),
    (a, o): (int, GoesFound),
    (u, b): (Lowered, int),
    nodes: (HloMeaning, HloMeaning),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && n.holds(x.f.values()),
        are_tables(x, n, g, x.who.nodes@[b].chip as int) && are_stores(
            x,
            n,
            (g, d),
            x.who.nodes@[b].chip as int,
        ) && x.held().is_unit(u),
        goes_behind(u, (b, a), o.operand(), (g.t, g.beside), runs_of(d.lie, n.of_index()).0),
        nodes.0 == u.nodes[o.body as int].m && forall|w: RunStart|
            is_wide((#[trigger] (nodes.0)(w)).ty, n.width as int),
    ensures
        ({
            let (f, c) = (x.f.values(), u.nodes[b].chip);
            let l = told_behind((d.s, f), read_of(n, f, nodes, c), (g.t, d.lie)).codes;
            u.operand_is(b, a, OperandMeaning::List(Element::F8E4M3Fn, l))
        }),
{
    let (f, c, s, w) = (x.f.values(), u.nodes[b].chip, d.s, g.beside);
    let r = read_of(n, f, nodes, c);
    let run = runs_of(d.lie, r.z).0;
    lemma_behind_unit(x, (n, g, d), (u, b), nodes);
    lemma_tables_of(x, (n, g), (u, b));
    let k = s.codes.0;
    assert(s.fills(f, read_of(n, f, nodes, c)));
    lemma_pool_laid((u, c), f, (k, d.lie.0, Element::F8E4M3Fn), (n, g));
    let v = EntryValues { array: (f.m)(k.pool), lists: (f.m)(n.lists), closed: (f.m)(n.closed) };
    let (old, many, last) = three_of(s, f, r);
    lemma_one_list(
        u,
        (b, a),
        o.operand(),
        (g.t, w, run),
        v,
        (f.ty(k.pool).shape, n.rows),
        (r.who, old, many, last),
    );
    let l = told_behind((s, f), r, (g.t, d.lie)).codes;
    assert(l == gone_on_by(
        old_list((g.t.tables(), run), v, r.who, old),
        nodes.0,
        (many, last),
        w.block as int,
    ));
}

/// What a store is given for a list, in one of the units.
proof fn lemma_listed_of(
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

/// Each row is told its entries, in one unit.
proof fn lemma_told_unit(
    x: NodesAsked<'_>,
    (n, g, d): (PartScoresNote, FoundTables, FoundBehind),
    (codes, scales): (GoesFound, GoesFound),
    (u, b): (Lowered, int),
    nodes: (HloMeaning, HloMeaning),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && n.holds(x.f.values()),
        are_tables(x, n, g, x.who.nodes@[b].chip as int) && are_stores(
            x,
            n,
            (g, d),
            x.who.nodes@[b].chip as int,
        ) && x.held().is_unit(u),
        ({
            let runs = runs_of(d.lie, n.of_index());
            &&& goes_behind(u, (b, 2), codes.operand(), (g.t, g.beside), runs.0)
            &&& goes_behind(u, (b, 3), scales.operand(), (g.t, g.beside), runs.1)
        }),
        nodes == (u.nodes[codes.body as int].m, u.nodes[scales.body as int].m),
        forall|w: RunStart| is_wide((#[trigger] (nodes.0)(w)).ty, n.width as int),
        forall|w: RunStart| is_wide((#[trigger] (nodes.1)(w)).ty, 1),
        store_lists(
            (x.held(), x.f.values()),
            (b, x.who.nodes@[b].chip as int, codes.body as int),
            (d.s.codes.0.new, d.s.codes.1.note.which),
            (x.f.values().ty(d.s.codes.1.note.which).shape[0] as int, 0, n.width as int),
            (Element::U8, KeptAs::Bits(Element::F8E4M3Fn)),
        ),
        store_lists(
            (x.held(), x.f.values()),
            (b, x.who.nodes@[b].chip as int, scales.body as int),
            (d.s.scales.0.new, d.s.scales.1.note.which),
            (x.f.values().ty(d.s.scales.1.note.which).shape[0] as int, 0, 1),
            (Element::U32, KeptAs::Bits(Element::F32)),
        ),
    ensures
        ({
            let (f, c) = (x.f.values(), u.nodes[b].chip);
            index_told(u, b, told_behind((d.s, f), read_of(n, f, nodes, c), (g.t, d.lie)), c)
        }),
{
    let (f, c, s, w) = (x.f.values(), u.nodes[b].chip, d.s, g.beside);
    let r = read_of(n, f, nodes, c);
    lemma_behind_unit(x, (n, g, d), (u, b), nodes);
    lemma_tables_of(x, (n, g), (u, b));
    lemma_typed_behind(x, (n, d), nodes, c);
    let o = GoesBehind { codes: codes.operand(), scales: scales.operand() };
    let (one, two) = (s.codes, s.scales);
    assert(f.ty(one.1.note.which).shape == seq![one.0.rows] && two.1.note.which
        == one.1.note.which);
    assert(f.ty(one.1.note.which).shape[0] == one.0.rows && one.0.rows == two.0.rows);
    assert(u.nodes[b].chip == x.who.nodes@[b].chip as int);
    assert(nodes.0 == u.nodes[codes.body as int].m && nodes.1 == u.nodes[scales.body as int].m);
    let all = one.0.rows as int;
    lemma_listed_of(
        (x.held(), f),
        (b, c, codes.body as int),
        (one.0.new, one.1.note.which),
        (all, 0, n.width as int),
        (Element::U8, KeptAs::Bits(Element::F8E4M3Fn)),
        u,
    );
    lemma_listed_of(
        (x.held(), f),
        (b, c, scales.body as int),
        (two.0.new, one.1.note.which),
        (all, 0, 1),
        (Element::U32, KeptAs::Bits(Element::F32)),
        u,
    );
    assert(reads_behind(u, b, (s, f), r, (g.t, w, d.lie), o));
    lemma_behind_told(u, b, (s, f), r, (g.t, w, d.lie), o, n.rows);
}

/// What the walk says that a node is.
pub(super) open spec fn node_of(x: NodesAsked<'_>, j: int) -> HloMeaning {
    node_meaning(x.f.values(), *x.who, x.who.nodes@[j].at)
}

/// **The lists of the node of scores, behind the step's own stores.**
///
/// # Errors
/// What of the stores, of the operands or of the bytes is another, by its name.
pub(super) fn find_scores_behind(
    x: NodesAsked<'_>,
    b: usize,
    (n, g): (&PartScoresNote, &FoundTables),
) -> (r: Result<Ghost<IndexTold>, No>)
    requires
        x.right() && b < x.who.nodes@.len() && n.holds(x.f.values()),
        x.who.nodes@[b as int].chip < x.f.it().chips,
        are_tables(x, *n, *g, x.who.nodes@[b as int].chip as int),
        x.asked.contract.body@[b as int].args@.len() == 4,
    ensures
        r matches Ok(told) ==> n.tells(x.f.values(), x.who.nodes@[b as int].chip as int, told@)
            && lists_told(x.held(), (b as int, Some(2int), 3), told@),
{
    let chip = x.who.nodes[b].chip;
    let d = find_stores(x, chip, (n, g))?;
    let (of_codes, of_scales) = runs_seen(n, &d);
    let codes = find_goes(x, (b, 2), g, &of_codes)?;
    let scales = find_goes(x, (b, 3), g, &of_scales)?;
    check_scales(x, b, &d, &scales)?;
    let k = ListedGiven {
        new: d.s.codes.0.new,
        at: 0,
        node_at: codes.body,
        which: d.s.codes.1.note.which,
    };
    check_listed_codes(x, (b, k), n.width)?;
    let ghost nodes = (node_of(x, codes.body as int), node_of(x, scales.body as int));
    let ghost told = told_behind(
        (d.s, x.f.values()),
        read_of(*n, x.f.values(), nodes, chip as int),
        (g.t, d.lie),
    );
    proof {
        let (h, all) = (x.held(), (*n, *g, d));
        assert forall|u: Lowered| #[trigger] h.is_unit(u) implies {
            &&& index_told(u, b as int, told, u.nodes[b as int].chip)
            &&& u.operand_is(b as int, 2, OperandMeaning::List(Element::F8E4M3Fn, told.codes))
            &&& u.operand_is(b as int, 3, OperandMeaning::List(Element::F32, told.scales))
        } by {
            lemma_unit(h, u);
            lemma_tables_of(x, (*n, *g), (u, b as int));
            assert(nodes == (u.nodes[codes.body as int].m, u.nodes[scales.body as int].m));
            lemma_wide(h, u, (codes.body as int, n.width));
            lemma_wide(h, u, (scales.body as int, 1));
            lemma_told_unit(x, all, (codes, scales), (u, b as int), nodes);
            lemma_codes_unit(x, all, (2, codes), (u, b as int), nodes);
            lemma_scales_unit(x, all, (3, scales), (u, b as int), nodes);
        }
        reveal(lists_told);
    }
    Ok(Ghost(told))
}

} // verus!
