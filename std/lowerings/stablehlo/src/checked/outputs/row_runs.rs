//! **A store of rows holds its nodes' rows**: an output whose view reads a run of the numbers that
//! each row brings, at the row's slot of the pool, as a kept row's codes, its scales or its turned
//! numbers. Where the store is, is found with the pool ([`super::super::rows_found`]); what stands
//! there is `proofs/rows_output.rs`'; and that what was stored is the node's row is shown as of
//! every other output (`has_node`), of the value that has just these columns of what is stored.
use super::coded::check_coded_rows;
use super::*;
use crate::checked::pool::view::check_run;
#[cfg(verus_keep_ghost)]
use crate::checked::pool::view::PoolRun;
#[cfg(verus_keep_ghost)]
use crate::checked::pool::{
    flat::param_sum,
    lemma_items, numbers_fit,
    view::{is_run, lemma_point_of_run, run_of, slot_at},
};
use crate::checked::entries_kept::goes_to_ended_blocks;
use crate::checked::note::LoweringNote;
use crate::checked::rows_found::{find_rows, find_slots, RowsSeen};
#[cfg(verus_keep_ghost)]
use crate::checked::rows_found::SlotsSeen;
#[cfg(verus_keep_ghost)]
use crate::checked::rows_found::{goes_by_table, is_store_at, rows_there};
#[cfg(verus_keep_ghost)]
use crate::checked::stored_rows::StoredRowsNote;
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::requests::none_left_out;
use crate::proofs::{rows_left::RowsLeft, rows_output::StoredRun};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    row_store::*,
    row_store_calls::numbered,
    rows_left::*,
    rows_output::*,
    states_read::lemma_word_stays,
    store::{lemma_back, lemma_flat_more, lemma_flat_one, slot_of},
    stored::integer_in,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecId, Scalar};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_fundamental_div_mod, lemma_mod_bound},
    mul::lemma_mul_nonnegative,
};
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Where the view's points stand
/// Each item has the row of its own number.
pub(crate) open spec fn own_row() -> OfItem {
    |r: ProgramLaunch, i: int, q: int| q == i
}

/// The output that reads run `b` of each item's own row.
pub(crate) open spec fn output_of(o: int, b: PoolRun) -> StoredRun {
    StoredRun { o, a: b.at.array(), first: b.first, many: b.many, of_item: own_row() }
}

/// What a run of the contract's view has to do with a store.
pub(crate) open spec fn is_run_of(s: RowsLeft, t: SlotsSeen, b: PoolRun) -> bool {
    &&& b.slots == t.words && b.step == s.k.wide && b.at.element == s.k.t.element
    &&& s.k.first <= b.first && b.first + b.many <= s.k.first + s.k.many
    &&& s.k.block == 1 && s.k.fits()
}

/// One point of such a view: the item's own row is stored where it stands.
proof fn lemma_point_at_row(
    (u, s, o): (Lowered, RowsLeft, int),
    (t, b): (SlotsSeen, PoolRun),
    (r, pt): (ProgramLaunch, Point),
)
    requires
        is_run(u.k.outputs[o].view, b) && is_run_of(s, t, b),
        goes_by_table((u.p, u.k), s, t),
        u.k.items.words.len() == 0 && u.k.items.linear == param_sum(t.words.rows),
        numbers_fit(u.k.events[0].int_pre, t.words, s.rows as int, u64::MAX as int),
        u.happened(r) && pt.len() >= 3 && u.item(r, pt[0]),
        point_ok(r.m1, r.args, u.k.outputs[o].view, pt),
    ensures
        at_place((u, s, output_of(o, b)), r, pt, (pt[0], slot_at(b.slots, pt))),
{
    let (v, i, p) = (u.k.outputs[o].view, pt[0], slot_at(b.slots, pt));
    lemma_point_of_run(v, b, r.m1, r.args, pt);
    lemma_mul_nonnegative(pt[3], b.slots.positions as int);
    assert(launched(u.p, u.k, r.args, r.m0)) by {
        reveal(Lowered::happened);
    }
    assert(0 <= i < s.rows) by {
        reveal(numbers_fit);
        lemma_items(u.k, t.words, r.m0, r.args);
    }
    let slots = (s.a.slots)(u.start(r));
    let run = (r.args, r.m0, true, r.own);
    assert(u.start(r) == world(u.p, u.rd, launch_of(u.k), run.0, run.1, run.2, run.3));
    assert(slots.ty.shape == seq![s.rows] && index_at(slots, s.chip, i) == HloNum::Int(p)
        && slots_fit(u.p, u.rd, u.k, s)) by {
        reveal(goes_by_table);
        let a = t.words.table.array();
        lemma_word_stays(
            u,
            r,
            (t.table.take as int, t.table.value.0 as int),
            (a, t.table.words),
            s.chip,
            i,
        );
        assert(index_at(slots, s.chip, i) == integer_in(r.m0, a.begins(r.args), a.element, i));
    }
    let live = choose|live: int| #[trigger] s.k.asked(slots, u.p.chips, (s.chip, live));
    assert(s.k.asked(slots, u.p.chips, (s.chip, live))) by {
        reveal(slots_fit);
        assert(launched(u.p, u.k, run.0, run.1));
    }
    lemma_places_apart(s.k, slots, (s.chip, live), (i, i));
    lemma_fundamental_div_mod(p, 1);
    lemma_mod_bound(p, 1);
    assert(slot_of(slots, s.chip, i) == p && closed_place(p, 1) == p);
}

/// **The output names that run of what is stored.**
proof fn lemma_names_run((u, s, o): (Lowered, RowsLeft, int), (t, b): (SlotsSeen, PoolRun))
    requires
        is_run(u.k.outputs[o].view, b) && is_run_of(s, t, b),
        goes_by_table((u.p, u.k), s, t),
        u.k.items.words.len() == 0 && u.k.items.linear == param_sum(t.words.rows),
        numbers_fit(u.k.events[0].int_pre, t.words, s.rows as int, u64::MAX as int),
    ensures
        names_run(u, s, output_of(o, b)),
{
    let v = u.k.outputs[o].view;
    assert forall|r: ProgramLaunch, pt: Point|
        #![trigger u.happened(r), point_ok(r.m1, r.args, v, pt)]
        u.happened(r) && pt.len() >= 3 && u.item(r, pt[0]) && point_ok(
            r.m1,
            r.args,
            v,
            pt,
        ) implies exists|at: (int, int)| #[trigger]
        at_place((u, s, output_of(o, b)), r, pt, at) by {
        lemma_point_at_row((u, s, o), (t, b), (r, pt));
    }
    reveal(is_run);
    reveal(names_run);
}

// ---------------------------------------------------------------- What is stored there
/// **Value `v` has on chip `chip` node `j`'s row in each row that is an item's**, of `rows` rows,
/// as elements in whose bytes the codec reads the node's numbers (`reads_as`).
#[verifier::opaque]
pub(crate) open spec fn node_reads(
    (u, j): (Lowered, int),
    (v, chip, rows): (HloMeaning, int, int),
    of_item: OfItem,
    of: (Element, CodecId),
    long: int,
) -> bool {
    forall|r: ProgramLaunch, i: int, q: int| #[trigger]
        row_stands((u, j), (v, chip, rows), of_item, (r, i, q), (of, long))
}

/// What an output of node `j` may rest on for item `i`: the chip has the node's row, and the nodes
/// of the request are known up to that one, and none of them was left out.
pub(crate) open spec fn is_owed(u: Lowered, r: ProgramLaunch, i: int, j: int, chip: int) -> bool {
    &&& is_asked(u, r, i, j, chip) && u.request_known(r, i, j + 1)
    &&& none_left_out(u.exact(), u.ops, u.k, u.unit(r), i, j + 1)
}

/// In launch `r` row `q`, if it is item `i`'s and the item is owed, is read as the node's.
#[verifier::opaque]
pub(crate) open spec fn row_stands(
    (u, j): (Lowered, int),
    (v, chip, rows): (HloMeaning, int, int),
    of_item: OfItem,
    (r, i, q): (ProgramLaunch, int, int),
    (of, long): ((Element, CodecId), int),
) -> bool {
    is_owed(u, r, i, j, chip) && of_item(r, i, q) && 0 <= q < rows ==> row_is_read(
        (u, j),
        (v, chip),
        (r, i, q),
        of,
        long,
    )
}

/// That, for one row.
proof fn lemma_row_stands(
    (u, j): (Lowered, int),
    (v, chip, rows): (HloMeaning, int, int),
    of_item: OfItem,
    (r, i, q): (ProgramLaunch, int, int),
    (of, long): ((Element, CodecId), int),
)
    requires
        node_reads((u, j), (v, chip, rows), of_item, of, long),
    ensures
        row_stands((u, j), (v, chip, rows), of_item, (r, i, q), (of, long)),
{
    reveal(node_reads);
}

/// In launch `r` row `q` of the value is read as item `i`'s row of the node.
#[verifier::opaque]
pub(crate) open spec fn row_is_read(
    (u, j): (Lowered, int),
    (v, chip): (HloMeaning, int),
    (r, i, q): (ProgramLaunch, int, int),
    of: (Element, CodecId),
    long: int,
) -> bool {
    let want = row_of((u.nodes[j].m)(u.start(r)), u.nodes[j].chip, i);
    want.len() == long && forall|e: int|
        0 <= e < long ==> reads_as(u.rd, of, #[trigger] cell(v(u.start(r)), chip, q, e), want[e])
}

/// **An element that is a number, or has its bits, reads as it**, whatever bytes hold it.
pub(super) proof fn lemma_reads_as(
    u: Lowered,
    r: ProgramLaunch,
    n: HloNum,
    of: (Element, Element),
    q: real,
)
    requires
        stands_for(u.start(r).decode, n, of, q) && has_numbers(u.rd, of.1),
        width(of.0) == width(of.1),
        of.0 == of.1 || float_format(of.1) && (of.0 is U16 || of.0 is U32),
    ensures
        reads_as(u.rd, (of.0, (u.rd.codec)(of.1)), n, q),
{
    lemma_start_reads(u, r);
    assert forall|b: Seq<u8>|
        b.len() == width(of.0) && #[trigger] holds_element(u.rd, of.0, n, b) implies (
    u.rd.codecs.decode)((u.rd.codec)(of.1), 0, seq![b]) == Scalar::Finite(q) by {
        lemma_number_read(u.rd, u.start(r), n, of, q, b);
    }
    reveal(reads_as);
}

/// A value that has a node's numbers as they are, or as their bits, reads so.
proof fn lemma_node_reads(
    (u, j): (Lowered, int),
    (v, chip, rows): (HloMeaning, int, int),
    of: (Element, Element),
    long: int,
)
    requires
        has_node(u, j, v, chip, of, long) && has_numbers(u.rd, of.1) && width(of.0) == width(of.1),
        of.0 == of.1 || float_format(of.1) && (of.0 is U16 || of.0 is U32),
    ensures
        node_reads((u, j), (v, chip, rows), own_row(), (of.0, (u.rd.codec)(of.1)), long),
{
    let by = (of.0, (u.rd.codec)(of.1));
    let own = own_row();
    assert forall|r: ProgramLaunch, i: int, q: int| #[trigger]
        row_stands((u, j), (v, chip, rows), own, (r, i, q), (by, long)) by {
        reveal(row_stands);
        if is_owed(u, r, i, j, chip) && own(r, i, q) && 0 <= q < rows {
            let w = u.start(r);
            let want = row_of((u.nodes[j].m)(w), u.nodes[j].chip, i);
            assert(has_row_there(u, (r, i, j), v, chip, of, long)) by {
                reveal(has_node);
            }
            reveal(has_row_there);
            reveal(row_is_read);
            lemma_start_reads(u, r);
            assert forall|e: int| 0 <= e < long implies reads_as(
                u.rd,
                by,
                #[trigger] cell(v(w), chip, q, e),
                want[e],
            ) by {
                let n = cell(v(w), chip, i, e);
                assert(stands_for(w.decode, n, of, want[e]));
                lemma_reads_as(u, r, n, of, want[e]);
            }
        }
    }
    reveal(node_reads);
}

/// Column `b.column + e` of row `i` of what is stored is the block's number there.
proof fn lemma_block_cell(
    (f, new, many): (ModuleValues, Val, u64),
    b: Block,
    (w, c, i, e): (RunStart, int, int, int),
)
    requires
        has_types(f) && is_block(f, new, many as int, b) && b.row == 0,
        f.ty(new).shape.len() == 2 && f.ty(new).shape[1] == many && !float_format(
            f.ty(new).element,
        ),
        0 <= i < b.rows && i < f.ty(new).shape[0] && 0 <= e < b.columns,
    ensures
        cell((f.m)(b.value)(w), c, i, e) == cell((f.m)(new)(w), c, i, b.column + e),
{
    let (s, at, col) = (f.ty(new).shape, (f.m)(new)(w), b.column + e);
    assert(at.ty == f.ty(new)) by {
        reveal(has_types);
        reveal(is_block);
    }
    assert(b.column + b.columns <= many && cell((f.m)(b.value)(w), c, i, e) == number_of(
        at,
        c,
        (b.row + i) * many + b.column + e,
    )) by {
        reveal(is_block);
    }
    let x = seq![i, col];
    assert(s =~= seq![s[0]].push(s[1]) && x =~= seq![i].push(col));
    assert(inside(s, x)) by {
        reveal(inside);
    }
    lemma_back(s, x);
    lemma_flat_one(s[0], i);
    lemma_flat_more(seq![s[0]], seq![i], s[1], col);
}

/// What is found of an output of node `j`: it reads a run of a store's rows, and the value that
/// was stored in these columns has the node's row in each row that is an item's.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct RowsThere {
    /// The store.
    pub s: RowsLeft,
    /// The run that the output reads, and whose row is whose.
    pub x: StoredRun,
    /// The value that has just the run's columns of what is stored.
    pub v: HloMeaning,
}

impl RowsThere {
    /// In unit `u` it is so for node `j`.
    pub(crate) open spec fn stands(self, u: Lowered, j: nat) -> bool {
        let (s, x) = (self.s, self.x);
        &&& u.rd.codecs == u.sem.codecs && rows_there(u.p, u.k, (s, x.a))
        &&& slots_fit(u.p, u.rd, u.k, s) && names_run(u, s, x)
        &&& u.k.outputs[x.o].source == Operand::Body(j) && j < u.k.body.len()
        &&& node_reads(
            (u, j as int),
            (self.v, s.chip, s.rows as int),
            x.of_item,
            (s.k.t.element, u.k.outputs[x.o].view.codec),
            x.many,
        )
        &&& forall|w: RunStart, q: int, e: int|
            0 <= q < s.rows && 0 <= e < x.many ==> #[trigger] cell((self.v)(w), s.chip, q, e)
                == cell((s.a.new)(w), s.chip, q, x.first + e - s.k.first)
    }
}

/// Item `i`'s row of the node is what the output holds.
proof fn lemma_rows_hold(y: RowsThere, u: Lowered, j: nat, (r, i): (ProgramLaunch, int))
    requires
        y.stands(u, j) && is_owed(u, r, i, j as int, y.s.chip),
        is_row((u.nodes[j as int].m)(u.start(r)), u.nodes[j as int].chip, i),
    ensures
        u.output_holds(r, i, y.x.o),
{
    let (s, x) = (y.s, y.x);
    let want = row_of((u.nodes[j as int].m)(u.start(r)), u.nodes[j as int].chip, i);
    let asked = (u.k.outputs[x.o].view.codec, want);
    let of = (s.k.t.element, asked.0);
    assert forall|q: int| #[trigger] (x.of_item)(r, i, q) && 0 <= q < s.rows implies row_reads(
        (u, s, x),
        r,
        asked,
        q,
    ) by {
        let held = (y.v, s.chip, s.rows as int);
        lemma_row_stands((u, j as int), held, x.of_item, (r, i, q), (of, x.many));
        reveal(row_stands);
        reveal(row_is_read);
        reveal(row_reads);
        assert forall|e: int| 0 <= e < x.many implies #[trigger] number_reads(
            (u, s, x),
            r,
            asked,
            (q, e),
        ) by {
            reveal(number_reads);
            assert(cell((y.v)(u.start(r)), s.chip, q, e) == cell(
                (s.a.new)(u.start(r)),
                s.chip,
                q,
                x.first + e - s.k.first,
            ));
        }
    }
    assert(rows_lie(u.p, s) && outputs_rows(u.p, s) && lies_at(u.p, u.k, s.result, x.a)) by {
        reveal(rows_there);
    }
    lemma_rows_are_left(u.p, u.rd, u.k, s);
    lemma_node_wanted(u, r, i, x.o, j);
    lemma_run_output((u, s, x), (r, i), want);
}

/// **An output that reads a run of a store's rows owes nothing.**
pub(crate) proof fn lemma_rows_owe_nothing(y: RowsThere, u: Lowered, j: nat)
    requires
        y.stands(u, j) && has_it_too(u, j as int, y.s.chip) && 0 <= y.s.chip < u.p.chips,
    ensures
        u.output_owed(y.x.o),
{
    let (o, chip) = (y.x.o, y.s.chip);
    assert(u.output_owed(o)) by {
        reveal(Lowered::output_owed);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && u.request_known(
                r,
                i,
                nodes_up_to(u.k.outputs[o].source),
            ) && none_left_out(
                u.exact(),
                u.ops,
                u.k,
                u.unit(r),
                i,
                nodes_up_to(u.k.outputs[o].source),
            ) implies #[trigger] u.output_holds(r, i, o) by {
            reveal(nodes_up_to);
            lemma_known_is_asked(u, r, i, j as int, chip);
            lemma_rows_hold(y, u, j, (r, i));
        }
    }
}

// ---------------------------------------------------------------- The check
/// The first number of a place that a view of `rank` bounds names, and how many. A hint: the check
/// of the view holds it against that.
pub(super) fn run_hinted(view: &ViewWire, rank: usize, (first, element): (i64, Element)) -> Option<
    (u64, u64),
> {
    if view.cells.len() != 1 || view.bounds.len() != rank || rank < 3 {
        return None;
    }
    let many = view.bounds[2].constant;
    let from = view.cells[0].offset.linear.constant.checked_sub(first)?;
    let wide = bytes(element);
    if many <= 0 || from < 0 || wide == 0 {
        return None;
    }
    Some((from as u64 / wide, many as u64))
}

/// Whether node `j` is no choice's: what a choice gave is told by its output whatever is known, and
/// that is not shown of a store of rows.
#[allow(clippy::ptr_arg, reason = "the statement reads the list")]
pub(super) fn is_no_choice(notes: &Vec<LoweringNote>, who: &WhoHasWhat, j: u64) -> (r: bool)
    ensures
        r ==> j < who.nodes@.len() && !drawn_by_note(notes@, *who, j as int),
{
    if j >= who.nodes.len() as u64 {
        return false;
    }
    let n = who.nodes[j as usize].note;
    n >= notes.len()
        || !matches!(
        &notes[n],
        LoweringNote::Chosen { .. } | LoweringNote::Experts { .. }
    )
}

/// Value `v` has, for each stored row, numbers `first .. first + many` of its position, as the row
/// brings them.
#[verifier::opaque]
pub(super) open spec fn is_piece(
    f: ModuleValues,
    what: StoredRowsNote,
    v: Val,
    (first, many): (u64, u64),
) -> bool {
    &&& what.first <= first && first + many <= what.first + what.many
    &&& f.ty(v).shape.len() == 2 && f.ty(v).shape[1] == many && what.rows <= f.ty(v).shape[0]
    &&& f.ty(v).element == f.ty(what.new).element
    &&& forall|w: RunStart, c: int, q: int, e: int|
        0 <= q < what.rows && 0 <= e < many ==> #[trigger] cell((f.m)(v)(w), c, q, e) == cell(
            (f.m)(what.new)(w),
            c,
            q,
            first + e - what.first,
        )
}

/// **The value that was stored in just these columns**, if one of those that the stored rows are
/// joined of is.
pub(super) fn find_piece(steps: &Steps<'_>, x: &RowsSeen, (first, many): (u64, u64)) -> (r: Result<
    Val,
    No,
>)
    requires
        steps.right() && x.what.holds(steps.values()),
    ensures
        r matches Ok(v) ==> is_piece(steps.values(), x.what, v, (first, many)),
{
    let what = &x.what;
    let (Some(end), Some(all)) = (first.checked_add(many), what.first.checked_add(what.many)) else {
        return Err("a run of a row's numbers past 64 bits");
    };
    if first < what.first || end > all {
        return Err("an output of numbers that no stored row brings");
    }
    let parts = blocks(steps, what.new, what.many)?;
    let at = Columns { width: what.many, row: 0, first: first - what.first, count: many };
    let Some(block) = block_at(parts.as_slice(), at) else {
        return Err("no value of its own in the output's columns of a stored row");
    };
    if block.rows < what.rows {
        return Err("more rows than the output's value has");
    }
    proof {
        let f = steps.values();
        lemma_has_types(steps);
        reveal(StoredRowsNote::holds);
        reveal(numbered);
        assert(f.ty(what.new).shape =~= seq![what.rows, what.many]);
        assert(is_block(f, what.new, what.many as int, block)) by {
            reveal(made_of);
            reveal(are_blocks);
        }
        assert(f.ty(block.value).shape == seq![block.rows, block.columns] && f.ty(
            block.value,
        ).element == f.ty(what.new).element) by {
            reveal(is_block);
        }
        assert forall|w: RunStart, c: int, q: int, e: int|
            0 <= q < what.rows && 0 <= e < many implies #[trigger] cell(
            (f.m)(block.value)(w),
            c,
            q,
            e,
        ) == cell((f.m)(what.new)(w), c, q, first + e - what.first) by {
            lemma_block_cell((f, what.new, what.many), block, (w, c, q, e));
        }
        reveal(is_piece);
    }
    Ok(block.value)
}

/// Whose row is whose, in each unit: each item has its own.
pub(crate) open spec fn own_rows() -> spec_fn(Lowered) -> OfItem {
    |u: Lowered| own_row()
}

/// The same, of unit `u`, if the check speaks of it.
#[verifier::opaque]
pub(crate) open spec fn read_there(
    of: (NotedModule, ContractWire, Tables, WhoHasWhat),
    at: (int, Val, int),
    own: spec_fn(Lowered) -> OfItem,
    to: (int, (Element, CodecId), int),
    u: Lowered,
) -> bool {
    let (f, c, tables, who) = of;
    let (j, v, chip) = at;
    unit_of_check(f, c, tables, who, u) && joins_everywhere(u, f.noted(), who) ==> has_it_too(
        u,
        j,
        chip,
    ) && node_reads((u, j), (f.it().m(v), chip, to.0), own(u), to.1, to.2)
}

/// **Value `at.1` of the module is read as the rows of node `at.0` on chip `at.2`** in each unit
/// that the check speaks of: what a store's rows owe of an output ([`node_reads`]), by whatever
/// bytes the store holds them. `to` is how many rows, the element and the codec, and how many
/// numbers a row.
#[verifier::opaque]
pub(crate) open spec fn read_in_each(
    of: (NotedModule, ContractWire, Tables, WhoHasWhat),
    at: (int, Val, int),
    own: spec_fn(Lowered) -> OfItem,
    to: (int, (Element, CodecId), int),
) -> bool {
    forall|u: Lowered| #[trigger] read_there(of, at, own, to, u)
}

/// So it is in this one.
pub(super) proof fn lemma_read_there(
    of: (NotedModule, ContractWire, Tables, WhoHasWhat),
    at: (int, Val, int),
    own: spec_fn(Lowered) -> OfItem,
    to: (int, (Element, CodecId), int),
    u: Lowered,
)
    requires
        read_in_each(of, at, own, to),
        unit_of_check(of.0, of.1, of.2, of.3, u) && joins_everywhere(u, of.0.noted(), of.3),
    ensures
        has_it_too(u, at.0, at.2),
        node_reads((u, at.0), (of.0.it().m(at.1), at.2, to.0), own(u), to.1, to.2),
{
    reveal(read_in_each);
    assert(read_there(of, at, own, to, u));
    reveal(read_there);
}

/// The format of an output's codec, if an array of `kept` holds its numbers as they are or as
/// their bits.
pub(super) fn format_kept(asked: Asked<'_>, (kept, codec): (Element, u64)) -> (r: Result<
    Element,
    No,
>)
    ensures
        r matches Ok(e) ==> {
            &&& codec < asked.codecs@.len() && names_format(asked.codecs@[codec as int].id@, e)
            &&& width(kept) == width(e)
            &&& kept == e || float_format(e) && (kept is U16 || kept is U32)
        },
{
    let Some(format) = format_of(asked.codecs, codec) else {
        return Err("a format that no program has");
    };
    if !holds(kept, format) {
        return Err("a pool of numbers in another format than the output's");
    }
    Ok(format)
}

/// **Whether value `v` has on chip `chip`, for each of `rows` items, `long` elements of `kept`
/// that codec `codec` reads as the item's row of node `j`.**
fn check_rows_read(
    asked: Asked<'_>,
    (f, steps): (&NotedModule, &Steps<'_>),
    who: &WhoHasWhat,
    j: u64,
    (v, chip): (Val, u64),
    (rows, long): (u64, u64),
    (kept, codec): (Element, u64),
) -> (r: Result<(), No>)
    requires
        asked.right() && steps.right() && steps.it() == f.it() && steps.values() == f.values(),
        who.nodes@.len() == asked.contract.body@.len() && chip < f.it().chips,
        f.values().ty(v).shape.len() == 2 && f.values().ty(v).shape[1] == long,
    ensures
        r is Ok ==> j < asked.contract.body@.len() && read_in_each(
            (*f, *asked.contract, asked.tables(), *who),
            (j as int, v, chip as int),
            own_rows(),
            (rows as int, (kept, CodecId(codec as nat)), long as int),
        ),
{
    if same_element(kept, Element::U8) {
        return check_coded_rows(asked, (f, steps), who, j, (v, chip), (rows, long), codec);
    }
    let format = format_kept(asked, (kept, codec))?;
    check_held(asked, (f, steps), who, j, (v, chip), (kept, format))?;
    proof {
        let (c, tables, own) = (*asked.contract, asked.tables(), own_rows());
        let (m, at, of) = (f.it().m(v), chip as int, (kept, CodecId(codec as nat)));
        let e = (kept, format);
        assert forall|u: Lowered| #[trigger]
            unit_of_check(*f, c, tables, *who, u) && joins_everywhere(
                u,
                f.noted(),
                *who,
            ) implies has_it_too(u, j as int, at) && node_reads(
            (u, j as int),
            (m, at, rows as int),
            own(u),
            of,
            long as int,
        ) by {
            assert(has_it_too(u, j as int, at) && has_node(u, j as int, m, at, e, long as int)) by {
                reveal(has_node_in_each);
            }
            assert(of.1 == (u.rd.codec)(format) && has_numbers(u.rd, format)) by {
                reveal(reads_codecs);
                assert(names_format(asked.codecs@[codec as int].id@, format));
            }
            lemma_node_reads((u, j as int), (m, at, rows as int), e, long as int);
        }
        let on = (*f, c, tables, *who);
        let (x, to) = ((j as int, v, at), (rows as int, of, long as int));
        assert forall|u: Lowered| #[trigger] read_there(on, x, own, to, u) by {
            reveal(read_there);
        }
        reveal(read_in_each);
    }
    Ok(())
}

/// **Whether pool `g` of rows holds what output `o`, the value of node `j`, asks for.**
pub(crate) fn check_in_rows(
    asked: Asked<'_>,
    (f, steps): (&NotedModule, &Steps<'_>),
    who: &WhoHasWhat,
    (o, j): (usize, u64),
    left: &Left<'_>,
    g: Ghost<int>,
) -> (r: Result<(), No>)
    requires
        asked.right() && steps.right() && steps.it() == f.it() && steps.values() == f.values(),
        o < asked.contract.outputs@.len(),
        asked.contract.outputs@[o as int].source == OperandWire::Body(j),
        who.nodes@.len() == asked.contract.body@.len(),
        all_some_right(*who, f.values()),
        is_left(steps.it(), steps.kept_types(), read_launch(*asked.launch), g@, *left),
    ensures
        r is Ok ==> output_right(*f, *asked.contract, asked.tables(), *who, o as int),
{
    proof {
        reveal(crate::meaning::wire::read_operand);
    }
    let view = &asked.contract.outputs[o].view;
    let notes = f.notes();
    let writes = &asked.contract.events[0].writes;
    let module = f.module();
    if !is_no_choice(notes, who, j) {
        return Err("a store of rows that a choice made");
    }
    let x = find_rows(asked, (module, steps, notes), left)?;
    proof {
        asked.lemma_reads();
        let k = read_contract(*asked.contract);
        assert(is_left(*module, steps.kept_types(), launch_of(k), g@, *left));
        assert(is_store_at((*module, steps, k), (*left, x), g@));
        reveal(is_store_at);
        assert(rows_there(module.program(), k, (x.store(steps.values(), *left, g@), x.at.array())));
    }
    if goes_to_ended_blocks(notes, &x) {
        return entry_runs::check_in_entries(asked, (f, steps), who, (o, j), (left, &x), g);
    }
    let (words, Ghost(t)) = find_slots(asked, (module, steps), writes, (left, &x))?;
    let what = &x.what;
    let Some((first, many)) = run_hinted(view, 5, (left.first, x.at.element)) else {
        return Err("no view of a run of a row's numbers");
    };
    if !check_run(view, (&x.at, &words), what.wide, (first, many)) {
        return Err("no view of a run of a row's numbers at its slot of the pool");
    }
    let v = find_piece(steps, &x, (first, many))?;
    proof {
        assert(left.chip < f.it().chips) by {
            reveal(is_left);
        }
        reveal(is_piece);
    }
    let (at, by) = ((v, left.chip), (x.at.element, view.codec));
    check_rows_read(asked, (f, steps), who, j, at, (what.rows, many), by)?;
    proof {
        let (c, k, vals) = (*asked.contract, read_contract(*asked.contract), f.values());
        asked.lemma_reads();
        lemma_has_types(steps);
        let b = run_of(x.at, t.words, what.wide, (first, many));
        let there = RowsThere {
            s: x.store(vals, *left, g@),
            x: output_of(o as int, b),
            v: f.it().m(v),
        };
        let s = there.s;
        assert(is_left(f.it(), steps.kept_types(), launch_of(k), g@, *left));
        assert(rows_there(f.it().program(), k, (s, x.at.array())));
        assert(s.k.fits() && x.at.element == s.k.t.element && s.k.first <= first && first + many
            <= s.k.first + s.k.many && vals.ty(v).shape[1] == many) by {
            reveal(is_piece);
            reveal(StoredRowsNote::holds);
            reveal(numbered);
            reveal(rows_there);
        }
        assert forall|w: RunStart, i: int, e: int|
            0 <= i < s.rows && 0 <= e < b.many implies #[trigger] cell((there.v)(w), s.chip, i, e)
            == cell((s.a.new)(w), s.chip, i, b.first + e - s.k.first) by {
            reveal(is_piece);
            assert(cell((vals.m)(v)(w), s.chip, i, e) == cell(
                (vals.m)(what.new)(w),
                s.chip,
                i,
                first + e - what.first,
            ));
        }
        reveal(output_right);
        assert forall|u: Lowered| #[trigger]
            unit_of_check(*f, c, asked.tables(), *who, u) && joins_everywhere(
                u,
                f.noted(),
                *who,
            ) implies u.output_owed(o as int) by {
            assert(u.p == module.program() && u.k == k);
            assert(u.k.outputs[o as int] == read_output(c.outputs@[o as int]) && u.k.body.len()
                == c.body@.len()) by {
                reveal(read_contract);
            }
            assert(has_it_too(u, j as int, s.chip) && node_reads(
                (u, j as int),
                (there.v, s.chip, s.rows as int),
                there.x.of_item,
                (x.at.element, read_view(*view).codec),
                b.many,
            )) by {
                let to = (s.rows as int, (x.at.element, CodecId(view.codec as nat)), many as int);
                let (on, at) = ((*f, c, asked.tables(), *who), (j as int, v, s.chip));
                lemma_read_there(on, at, own_rows(), to, u);
                assert(own_rows()(u) == own_row());
                assert(read_view(*view).codec == to.1.1) by {
                    reveal(read_view);
                }
            }
            assert(slots_fit(u.p, u.rd, u.k, s)) by {
                reveal(goes_by_table);
            }
            lemma_names_run((u, s, o as int), (t, b));
            assert(there.stands(u, j as nat));
            lemma_rows_owe_nothing(there, u, j as nat);
        }
    }
    Ok(())
}

} // verus!
