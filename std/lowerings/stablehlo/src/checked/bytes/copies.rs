//! **An output that copies a port lands as the port's own integers** (`copy_lands`), in either
//! reading of a run. Two halves meet in the rows of one argument (`PortRows`): where the port's
//! view reads each number (`port_has`), and that the value which is stored has that number's bits
//! (`value_has`). A port may read a row an item, or the row that an index word names.
#[cfg(verus_keep_ghost)]
use super::super::{
    blocks::{has_types, is_block, number_of},
    note::ModuleValues,
    origin::{is_kept, is_picked_kept, keeps_integers, kept_at, ArgumentNumbers},
};
#[cfg(verus_keep_ghost)]
use super::kept::*;
#[cfg(verus_keep_ghost)]
use super::named::{lemma_cell_there, lemma_result_begins, lemma_stands, lies_at};
#[cfg(verus_keep_ghost)]
use crate::compose::dense::{
    picked::{reads_picked, run_of_words},
    rows::{reads_columns, run_of_columns},
    Starts,
};
#[cfg(verus_keep_ghost)]
use crate::compose::ranges::at_most;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, unit::*, wire::read_word_kind, HloMeaning, RunsOwn};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::{lemma_points_to, points_to},
    bytes::*,
    outputs::{as_port, lemma_point_of_run},
    picked::*,
    ports::*,
    rows::cell,
    words::{lemma_word_is_element, word_in},
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
};
use coral_spec::execution::memory::{Args, Mem, Linear};
use crate::checked::blocks::Block;
use crate::checked::bytes::named::Lies;
use crate::compose::dense::{Columns, Index};
use crate::ir::Val;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

verus! {

/// **What output `o` owes that copies a port**: each element that it copies is one of its port's,
/// and lands.
#[verifier::opaque]
pub(crate) open spec fn copy_lands(u: UnitBytes, o: int) -> bool {
    let q = copy_source(u.k, o);
    forall|r: ByteLaunch, pt: Point|
        u.happened(r) && #[trigger] u.copies(r, o, q, pt) ==> 0 <= pt[2] < member_len(
            r.args,
            u.k.inputs[q].view,
            pt[0],
            pt[1],
        ) && exists|g: int, x: int| #[trigger] u.lands_at(r, o, q, pt, g, x)
}

/// Each output that copies a port lands, so the unit's copies do.
pub(crate) proof fn lemma_copies_land(u: UnitBytes)
    requires
        forall|o: int|
            0 <= o < u.k.outputs.len() && copy_source(u.k, o) >= 0 ==> #[trigger] copy_lands(u, o),
    ensures
        u.copies_land(),
{
    reveal(UnitBytes::copies);
    assert forall|r: ByteLaunch, o: int, q: int, pt: Point|
        u.happened(r) && #[trigger] u.copies(r, o, q, pt) implies 0 <= pt[2] < member_len(
        r.args,
        u.k.inputs[q].view,
        pt[0],
        pt[1],
    ) && exists|g: int, x: int| #[trigger] u.lands_at(r, o, q, pt, g, x) by {
        assert(copy_lands(u, o));
        reveal(copy_lands);
    }
    reveal(UnitBytes::copies_land);
}

// ---------------------------------------------------------------- What the two halves meet in
/// Rows of an argument that a port reads: item `i` has `count` numbers from column `first` on, of
/// row `row(args, m, i)` of an array that is read as rows of `wide` numbers.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct PortRows {
    /// The argument.
    pub t: int,
    /// Numbers of a whole row.
    pub wide: int,
    /// The first column.
    pub first: int,
    /// How many an item has.
    pub count: nat,
    /// The item's row in a launch, where it has one.
    pub row: spec_fn(Args, Mem, int) -> Option<int>,
}

impl PortRows {
    /// Number `e` of row `n`, counted from the array's first.
    pub(crate) open spec fn place(self, n: int, e: int) -> int {
        n * self.wide + self.first + e
    }

    /// The type that the array keeps.
    pub(crate) open spec fn element(self, u: UnitBytes) -> Element {
        u.p.takes[self.t].array.ty.element
    }
}

/// What holds of a port whose view has rows, whatever memory is.
#[verifier::opaque]
pub(crate) open spec fn is_port_of_rows(p: Port, count: nat, e: Element) -> bool {
    &&& p.view.cells.len() == 1 && p.view.rank == 3 && p.view.bounds.len() == 3 && p.zero.len() == 0
        && p.view.cells[0].dtype.width == width(e)
    &&& forall|m: Mem, args: Args, i: int| #[trigger] member_count(m, args, p, i) == 1
    &&& forall|args: Args, i: int| #[trigger] member_len(args, p.view, i, 0) == count
    &&& forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, p.view.lane)) == Some(0int)
}

/// **Port `q` reads those rows**: an element that is there is at its own point, and is the row's.
#[verifier::opaque]
pub(crate) open spec fn port_has(u: UnitBytes, q: int, s: PortRows) -> bool {
    let p = u.k.inputs[q];
    forall|args: Args, m: Mem, i: int, e: int|
        u.starts(args, m) && 0 <= e < s.count && #[trigger] elem_at(
            u.rd.codecs,
            m,
            args,
            p,
            i,
            0,
            e,
        ) is Some ==> {
            &&& (s.row)(args, m, i) is Some
            &&& elem_point(m, args, p.view, i, 0, e) == Some(point_of(i, e))
            &&& cell_value(m, args, point_of(i, e), p.view.cells[0]) == argument_bytes(
                u,
                args,
                m,
                s.t,
                s.place((s.row)(args, m, i)->0, e),
            )
        }
}

/// **Value `y` has on chip `chip` the bits of those rows**, for the first `rows` items.
#[verifier::opaque]
pub(crate) open spec fn value_has(
    u: UnitBytes,
    y: HloMeaning,
    chip: int,
    rows: int,
    s: PortRows,
) -> bool {
    forall|args: Args, m: Mem, own: RunsOwn, i: int, e: int|
        u.starts(args, m) && 0 <= i < rows && 0 <= e < s.count && (s.row)(args, m, i) is Some ==> {
            let there = argument_bytes(u, args, m, s.t, s.place((s.row)(args, m, i)->0, e));
            there is Some && #[trigger] cell(y(u.start(args, m, own)), chip, i, e) == element_of(
                u.rd,
                s.element(u),
                there->0,
            )
        }
}

// ---------------------------------------------------------------- The port's half
/// Where argument `t` begins in a launch.
proof fn lemma_argument_begins(u: UnitBytes, t: int, at: Lies, args: Args, m: Mem)
    requires
        0 <= t < u.p.takes.len(),
        points_to(launch_of(u.k), u.p.takes[t].slot, at.array()),
        u.starts(args, m),
    ensures
        taken_at(u.p, launch_of(u.k), args, m, t) == Some(at.array().begins(args)),
        args.base.contains_key(at.array().buffer),
{
    assert(taken_at(u.p, launch_of(u.k), args, m, t) is Some) by {
        reveal(UnitBytes::starts);
        reveal(placed);
    }
    lemma_points_to(launch_of(u.k), u.p.takes[t].slot, at.array(), args, m);
}

/// The rows of a view that reads one an item.
pub(crate) open spec fn rows_an_item(t: int, c: Columns) -> PortRows {
    PortRows {
        t,
        wide: c.width as int,
        first: c.first as int,
        count: c.count as nat,
        row: |args: Args, m: Mem, i: int| Some(c.row + i),
    }
}

/// **A view that reads a row an item reads those rows.**
pub(crate) proof fn lemma_port_of_rows(u: UnitBytes, q: int, t: int, at: Lies, c: Columns)
    requires
        0 <= t < u.p.takes.len() && u.p.takes[t].array.ty.element == at.element,
        points_to(launch_of(u.k), u.p.takes[t].slot, at.array()),
        is_port_of_rows(u.k.inputs[q], c.count as nat, at.element),
        reads_columns(u.k.inputs[q].view, c, false, at.first as int),
        u.k.inputs[q].view.cells[0].buffer == at.array().buffer,
    ensures
        port_has(u, q, rows_an_item(t, c)),
{
    let (p, s) = (u.k.inputs[q], rows_an_item(t, c));
    let v = p.view;
    reveal(is_port_of_rows);
    assert forall|args: Args, m: Mem, i: int, e: int|
        u.starts(args, m) && 0 <= e < s.count && #[trigger] elem_at(
            u.rd.codecs,
            m,
            args,
            p,
            i,
            0,
            e,
        ) is Some implies {
        &&& (s.row)(args, m, i) is Some
        &&& elem_point(m, args, v, i, 0, e) == Some(point_of(i, e))
        &&& cell_value(m, args, point_of(i, e), v.cells[0]) == argument_bytes(
            u,
            args,
            m,
            t,
            s.place((s.row)(args, m, i)->0, e),
        )
    } by {
        lemma_element_point(u.rd.codecs, m, args, p, ItemElement { i, e });
        lemma_argument_begins(u, t, at, args, m);
        lemma_cell_there(v, c, at, args, m, (i, e));
    }
    reveal(port_has);
}

/// The rows of a view that reads those that index words name, where they are of the array's
/// `entries`.
pub(crate) open spec fn rows_by_words(t: int, run: PickedRun, entries: int) -> PortRows {
    PortRows {
        t,
        wide: run.width,
        first: run.first,
        count: run.count,
        row: |args: Args, m: Mem, i: int|
            match word_of(run, m, args, i) {
                Some(n) => if 0 <= n < entries {
                    Some(n)
                } else {
                    None
                },
                None => None,
            },
    }
}

/// How a view reads picked rows: the columns, the word, how far the words go by the contract's
/// facts, and the arrays' types and first bytes.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct PickedAsked {
    /// The columns.
    pub c: Columns,
    /// The word.
    pub index: Index,
    /// The sum that each word is below.
    pub below: Linear,
    /// The rows of the array.
    pub entries: int,
    /// Where the array lies.
    pub at: Lies,
    /// Where the table does.
    pub table: Lies,
}

impl PickedAsked {
    /// The run of the view.
    pub(crate) open spec fn run(self, v: View) -> PickedRun {
        run_of_words(
            v,
            self.c,
            self.index,
            self.at.element,
            self.table.element,
            Starts { array: self.at.first, table: self.table.first },
        )
    }

    /// What the view and the contract's facts say of it.
    pub(crate) open spec fn holds(self, u: UnitBytes, v: View) -> bool {
        let starts = Starts { array: self.at.first, table: self.table.first };
        &&& reads_picked(v, self.c, self.index, self.below, starts)
        &&& v.cells[0].buffer == self.at.array().buffer && self.index.table == self.table.buffer
        &&& word_in(self.table.element) == Some(read_word_kind(self.index.kind))
        &&& exists|most: int| #[trigger]
            at_most(u.k.events[0].int_pre, self.below, most) && most <= self.entries
    }
}

/// The words of a launch are below the array's rows.
proof fn lemma_words_fit(u: UnitBytes, a: PickedAsked, v: View, args: Args, m: Mem)
    requires
        a.holds(u, v),
        u.starts(args, m),
    ensures
        (WordLimit { below: a.below, entries: a.entries }).fits(args),
{
    let most = choose|most: int| #[trigger]
        at_most(u.k.events[0].int_pre, a.below, most) && most <= a.entries;
    assert(ints_hold(u.k.events[0].int_pre, m, args)) by {
        reveal(UnitBytes::starts);
    }
    reveal(at_most);
    reveal(WordLimit::fits);
}

/// **A view that reads the rows that words name reads those rows**, each of them of the array.
pub(crate) proof fn lemma_port_of_picks(u: UnitBytes, q: int, t: int, a: PickedAsked)
    requires
        0 <= t < u.p.takes.len() && u.p.takes[t].array.ty.element == a.at.element,
        points_to(launch_of(u.k), u.p.takes[t].slot, a.at.array()),
        is_port_of_rows(u.k.inputs[q], a.c.count as nat, a.at.element),
        a.holds(u, u.k.inputs[q].view),
    ensures
        port_has(u, q, rows_by_words(t, a.run(u.k.inputs[q].view), a.entries)),
{
    let p = u.k.inputs[q];
    let v = p.view;
    let run = a.run(v);
    let s = rows_by_words(t, run, a.entries);
    let rd = ByteReading {
        codecs: u.rd.codecs,
        codec: |f: Element| v.codec,
        kernels: u.rd.kernels,
    };
    reveal(is_port_of_rows);
    assert(stands_picked(as_port(v), rd, run, a.below)) by {
        reveal(reads_picked);
        assert((rd.codec)(a.at.element) == v.codec);
    }
    let limit = WordLimit { below: a.below, entries: a.entries };
    assert forall|args: Args, m: Mem, i: int, e: int|
        u.starts(args, m) && 0 <= e < s.count && #[trigger] elem_at(
            u.rd.codecs,
            m,
            args,
            p,
            i,
            0,
            e,
        ) is Some implies {
        &&& (s.row)(args, m, i) is Some
        &&& elem_point(m, args, v, i, 0, e) == Some(point_of(i, e))
        &&& cell_value(m, args, point_of(i, e), v.cells[0]) == argument_bytes(
            u,
            args,
            m,
            t,
            s.place((s.row)(args, m, i)->0, e),
        )
    } by {
        lemma_element_point(u.rd.codecs, m, args, p, ItemElement { i, e });
        lemma_argument_begins(u, t, a.at, args, m);
        lemma_words_fit(u, a, v, args, m);
        lemma_picked_cell(rd, m, args, as_port(v), run, limit, ItemElement { i, e });
    }
    reveal(port_has);
}

/// What a view of picks says holds for one reading of bytes at least, whatever the plan's is.
pub(crate) proof fn lemma_picks_stand(v: View, a: PickedAsked) -> (rd: ByteReading)
    requires
        reads_picked(v, a.c, a.index, a.below, Starts { array: a.at.first, table: a.table.first }),
        v.cells[0].dtype.width == width(a.at.element),
        word_in(a.table.element) == Some(read_word_kind(a.index.kind)),
    ensures
        stands_picked(as_port(v), rd, a.run(v), a.below),
{
    let rd = ByteReading { codecs: arbitrary(), codec: |f: Element| v.codec, kernels: arbitrary() };
    reveal(reads_picked);
    assert((rd.codec)(a.at.element) == v.codec);
    rd
}

// ---------------------------------------------------------------- The value's half
/// **A value that is rows of the argument has the bits of the rows that a view reads one an item**,
/// where both begin at one number.
pub(crate) proof fn lemma_value_of_rows(
    u: UnitBytes,
    y: HloMeaning,
    chip: int,
    p: ArgumentNumbers,
    rows: int,
    c: Columns,
)
    requires
        p.take < u.p.takes.len() && is_kept(u.p, y, chip, p),
        p.element == p.kept && !float_format(p.kept),
        p.shape@.len() == 2 && rows <= p.shape@[0] && p.shape@[1] == c.count,
        forall|i: int, e: int|
            0 <= i < p.shape@[0] && 0 <= e < c.count ==> #[trigger] p.element_at(i, e) == c.row
                * c.width + c.first + i * c.width + e,
        c.first + c.count <= c.width,
        (c.row + rows) * c.width <= volume(u.p.takes[p.take as int].array.ty.shape),
    ensures
        value_has(u, y, chip, rows, rows_an_item(p.take as int, c)),
{
    let (t, wide) = (p.take as int, c.width as int);
    let s = rows_an_item(t, c);
    let ty = u.p.takes[t].array.ty;
    reveal(is_kept);
    let v = choose|v: int| #[trigger]
        keeps_integers(u.p, chip, p, v) && forall|w: crate::meaning::RunStart, i: HloIndex|
            #![trigger (y(w).at)(chip, i)]
            inside(p.shape@, i) && 0 <= p.place(i) < volume(ty.shape) ==> (y(w).at)(chip, i)
                == kept_at(u.p, w, chip, p, v, i);
    reveal(keeps_integers);
    assert forall|args: Args, m: Mem, own: RunsOwn, i: int, e: int|
        u.starts(args, m) && 0 <= i < rows && 0 <= e < s.count && (s.row)(
            args,
            m,
            i,
        ) is Some implies {
        let there = argument_bytes(u, args, m, t, s.place((s.row)(args, m, i)->0, e));
        there is Some && #[trigger] cell(y(u.start(args, m, own)), chip, i, e) == element_of(
            u.rd,
            ty.element,
            there->0,
        )
    } by {
        let n = s.place(c.row + i, e);
        lemma_mul_is_distributive_add_other_way(wide, c.row as int, i);
        lemma_row_ends(c.row + i, c.row + rows, wide, c.first + e);
        assert(p.element_at(i, e) == n);
        assert(inside(p.shape@, seq![i, e])) by {
            reveal(inside);
        }
        lemma_argument_value(u, args, m, (t, v), chip, n, own);
    }
    reveal(value_has);
}

/// A number of a row is before the end of the last one.
pub(crate) proof fn lemma_row_ends(n: int, rows: int, wide: int, e: int)
    requires
        0 <= n < rows && 0 <= e < wide,
    ensures
        0 <= n * wide + e < rows * wide,
{
    lemma_mul_nonnegative(n, wide);
    lemma_mul_inequality(n + 1, rows, wide);
    lemma_mul_is_distributive_add_other_way(wide, n, 1);
}

/// Where number `i` of a list of numbers stands.
pub(crate) open spec fn number_at_row(by: ArgumentNumbers, i: int) -> int {
    by.place(seq![i])
}

/// **A value that is picked rows of the argument has the bits of the rows that the view's words
/// name**, where the numbers that pick are those words.
pub(crate) proof fn lemma_value_of_picks(
    u: UnitBytes,
    y: HloMeaning,
    chip: int,
    (of, by): (ArgumentNumbers, ArgumentNumbers),
    rows: int,
    run: PickedRun,
    entries: int,
)
    requires
        of.take < u.p.takes.len() && by.take < u.p.takes.len(),
        is_picked_kept(u.p, y, chip, of, by),
        of.element == of.kept && !float_format(of.kept),
        by.element == by.kept && word_in(by.kept) == Some(run.kind),
        of.shape@.len() == 2 && by.shape@.len() == 1 && rows <= by.shape@[0],
        of.shape@[1] == run.count && of.shape@[0] == entries && entries <= i32::MAX,
        forall|n: int, e: int|
            0 <= n < entries && 0 <= e < run.count ==> #[trigger] of.element_at(n, e) == run.first
                + n * run.width + e,
        forall|i: int|
            0 <= i < rows ==> #[trigger] number_at_row(by, i) == i * run.words + run.column && 0
                <= number_at_row(by, i) < volume(u.p.takes[by.take as int].array.ty.shape),
        0 <= run.first && run.first + run.count <= run.width,
        entries * run.width <= volume(u.p.takes[of.take as int].array.ty.shape),
        points_to(launch_of(u.k), u.p.takes[by.take as int].slot, run.table),
        run.table.element == by.kept,
    ensures
        value_has(u, y, chip, rows, rows_by_words(of.take as int, run, entries)),
{
    let (t, b) = (of.take as int, by.take as int);
    let s = rows_by_words(t, run, entries);
    let ty = u.p.takes[t].array.ty;
    let to = by.shape@ + of.shape@.drop_first();
    reveal(is_picked_kept);
    let v = choose|v: (int, int)| #[trigger]
        keeps_integers(u.p, chip, of, v.0) && #[trigger] keeps_integers(u.p, chip, by, v.1)
            && forall|w: crate::meaning::RunStart, i: HloIndex|
            #![trigger (y(w).at)(chip, i)]
            inside(to, i) ==> (kept_at(u.p, w, chip, by, v.1, seq![i[0]]) matches HloNum::Int(n)
                ==> 0 <= n < of.shape@[0] && n <= i32::MAX ==> (y(w).at)(chip, i) == kept_at(
                u.p,
                w,
                chip,
                of,
                v.0,
                i.update(0, n),
            ));
    reveal(keeps_integers);
    assert(to =~= seq![by.shape@[0], of.shape@[1]]);
    assert forall|args: Args, m: Mem, own: RunsOwn, i: int, e: int|
        u.starts(args, m) && 0 <= i < rows && 0 <= e < s.count && (s.row)(
            args,
            m,
            i,
        ) is Some implies {
        let there = argument_bytes(u, args, m, t, s.place((s.row)(args, m, i)->0, e));
        there is Some && #[trigger] cell(y(u.start(args, m, own)), chip, i, e) == element_of(
            u.rd,
            ty.element,
            there->0,
        )
    } by {
        let w = u.start(args, m, own);
        let n = word_of(run, m, args, i)->0;
        assert(0 <= n < entries);
        lemma_word_picked(u, (args, m), (b, v.1), chip, run, (i, number_at_row(by, i)), own);
        assert(kept_at(u.p, w, chip, by, v.1, seq![i]) == HloNum::Int(n));
        assert(inside(to, seq![i, e])) by {
            reveal(inside);
        }
        assert(seq![i, e].update(0, n) =~= seq![n, e]);
        assert(of.element_at(n, e) == s.place(n, e));
        assert(seq![seq![i, e][0]] =~= seq![i]);
        lemma_row_ends(n, entries, run.width, run.first + e);
        lemma_argument_value(u, args, m, (t, v.0), chip, s.place(n, e), own);
    }
    reveal(value_has);
}

/// The program's element `n` of a table is the contract's word for item `i`.
proof fn lemma_word_picked(
    u: UnitBytes,
    (args, m): (Args, Mem),
    (b, v): (int, int),
    chip: int,
    run: PickedRun,
    (i, n): (int, int),
    own: RunsOwn,
)
    requires
        u.starts(args, m),
        0 <= b < u.p.takes.len(),
        crate::proofs::stored::is_argument(u.p, (b, v), u.p.takes[b].array.ty, chip),
        u.p.takes[b].array.ty.element == run.table.element,
        word_in(run.table.element) == Some(run.kind),
        n == i * run.words + run.column && 0 <= n < volume(u.p.takes[b].array.ty.shape),
        points_to(launch_of(u.k), u.p.takes[b].slot, run.table),
    ensures
        word_of(run, m, args, i) is Some,
        (crate::proofs::module::input(v, u.p.takes[b].array.ty)(u.start(args, m, own)).at)(
            chip,
            unflat(u.p.takes[b].array.ty.shape, n),
        ) == HloNum::Int(word_of(run, m, args, i)->0),
{
    lemma_argument_value(u, args, m, (b, v), chip, n, own);
    assert(taken_at(u.p, launch_of(u.k), args, m, b) is Some) by {
        reveal(UnitBytes::starts);
        reveal(placed);
    }
    lemma_points_to(launch_of(u.k), u.p.takes[b].slot, run.table, args, m);
    reveal(word_of);
    lemma_word_is_element(u.rd, run.table.element, run.kind, argument_bytes(u, args, m, b, n)->0);
}

// ---------------------------------------------------------------- They meet
/// Where an output stores rows, and what is stored there.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct StoredAt {
    /// The result.
    pub g: int,
    /// Where it lies.
    pub at: Lies,
    /// The chip that has it.
    pub chip: int,
    /// The module's value for it.
    pub result: Val,
    /// The columns of it that the output's view names.
    pub c: Columns,
    /// The part of it that those are.
    pub b: Block,
}

impl StoredAt {
    /// It is so of output `o`.
    pub(crate) open spec fn holds(self, u: UnitBytes, f: ModuleValues, o: int) -> bool {
        let v = u.k.outputs[o].view;
        &&& lies_at(u, self.g, self.at) && given_by(u.p, self.g, self.chip, (f.m)(self.result))
        &&& has_types(f)
        &&& f.ty(self.result) == u.p.gives[self.g].array.ty
        &&& !float_format(self.at.element) && !(self.at.element is Bool)
        &&& reads_columns(v, self.c, false, self.at.first as int) && v.cells[0].buffer
            == self.at.array().buffer && v.cells[0].dtype.width == width(self.at.element)
        &&& self.c.width > 0 && is_block(f, self.result, self.c.width as int, self.b)
        &&& self.b.row == self.c.row && self.b.column == self.c.first && self.b.columns
            == self.c.count
    }
}

/// The element of the result that number `e` of item `i` is stored in.
proof fn lemma_stored_in(u: UnitBytes, f: ModuleValues, o: int, a: StoredAt, i: int, e: int)
    requires
        a.holds(u, f, o),
        0 <= i < a.b.rows && 0 <= e < a.c.count,
    ensures
        ({
            let x = (a.c.row + i) * a.c.width + a.c.first + e;
            &&& u.has_element(a.g, x) && u.element(a.g) == a.at.element
            &&& forall|w: crate::meaning::RunStart|
                ((#[trigger] (f.m)(a.result)(w)).at)(
                    a.chip,
                    unflat(u.p.gives[a.g].array.ty.shape, x),
                ) == cell((f.m)(a.b.value)(w), a.chip, i, e)
        }),
{
    reveal(lies_at);
    reveal(is_block);
    reveal(has_types);
    lemma_row_ends(a.b.row + i, a.b.row + a.b.rows, a.c.width as int, a.b.column + e);
    assert forall|w: crate::meaning::RunStart|
        ((#[trigger] (f.m)(a.result)(w)).at)(
            a.chip,
            unflat(u.p.gives[a.g].array.ty.shape, (a.c.row + i) * a.c.width + a.c.first + e),
        ) == cell((f.m)(a.b.value)(w), a.chip, i, e) by {
        assert(cell((f.m)(a.b.value)(w), a.chip, i, e) == number_of(
            (f.m)(a.result)(w),
            a.chip,
            (a.b.row + i) * a.c.width + a.b.column + e,
        ));
    }
}

/// One element of a copy lands.
proof fn lemma_one_lands(
    u: UnitBytes,
    f: ModuleValues,
    o: int,
    a: StoredAt,
    s: PortRows,
    r: ByteLaunch,
    (i, e): (int, int),
)
    requires
        a.holds(u, f, o),
        ({
            let q = copy_source(u.k, o);
            let (out, port) = (u.k.outputs[o].view, u.k.inputs[q]);
            &&& port_has(u, q, s) && is_port_of_rows(port, s.count, s.element(u))
            &&& elem_at(u.rd.codecs, r.m0, r.args, port, i, 0, e) is Some
            &&& out.codec == port.view.codec
            &&& in_items(out, r.args, point_of(i, e))
        }),
        value_has(u, (f.m)(a.b.value), a.chip, a.b.rows as int, s),
        s.count == a.c.count && s.element(u) == a.at.element,
        u.starts(r.args, r.m0),
        0 <= i < a.b.rows && 0 <= e < s.count,
    ensures
        u.lands_at(
            r,
            o,
            copy_source(u.k, o),
            point_of(i, e),
            a.g,
            (a.c.row + i) * a.c.width + a.c.first + e,
        ),
{
    let q = copy_source(u.k, o);
    let (out, port, pt) = (u.k.outputs[o].view, u.k.inputs[q], point_of(i, e));
    let x = (a.c.row + i) * a.c.width + a.c.first + e;
    assert(pt[0] == i && pt[1] == 0 && pt[2] == e);
    let there = argument_bytes(u, r.args, r.m0, s.t, s.place((s.row)(r.args, r.m0, i)->0, e));
    lemma_stored_in(u, f, o, a, i, e);
    assert((s.row)(r.args, r.m0, i) is Some && elem_point(r.m0, r.args, port.view, i, 0, e) == Some(
        pt,
    ) && cell_value(r.m0, r.args, pt, port.view.cells[0]) == there) by {
        reveal(port_has);
    }
    assert forall|own: RunsOwn|
        there is Some && ((#[trigger] (f.m)(a.result)(u.start(r.args, r.m0, own))).at)(
            a.chip,
            unflat(u.p.gives[a.g].array.ty.shape, x),
        ) == element_of(u.rd, a.at.element, there->0) by {
        let w = u.start(r.args, r.m0, own);
        assert(there is Some && cell((f.m)(a.b.value)(w), a.chip, i, e) == element_of(
            u.rd,
            a.at.element,
            there->0,
        )) by {
            reveal(value_has);
        }
    }
    assert(there is Some) by {
        reveal(value_has);
        let w = u.start(r.args, r.m0, r.own);
        assert(cell((f.m)(a.b.value)(w), a.chip, i, e) == element_of(u.rd, a.at.element, there->0));
    }
    lemma_makes(u, a.g, (a.chip, (f.m)(a.result)), r.args, r.m0, x, there->0);
    lemma_result_begins(u, a.g, a.at, r.args, r.m0);
    lemma_cell_there(out, a.c, a.at, r.args, r.m1, (i, e));
    reveal(is_port_of_rows);
    reveal(UnitBytes::lands_at);
}

/// **An output whose stored value has the bits of its port's rows lands**, if no launch has more
/// items than the value has rows; and it has no member that the port has not.
pub(crate) proof fn lemma_copy_lands(
    u: UnitBytes,
    f: ModuleValues,
    o: int,
    a: StoredAt,
    s: PortRows,
)
    requires
        a.holds(u, f, o),
        0 <= o < u.k.outputs.len() && 0 <= copy_source(u.k, o) < u.k.inputs.len(),
        port_has(u, copy_source(u.k, o), s),
        is_port_of_rows(u.k.inputs[copy_source(u.k, o)], s.count, s.element(u)),
        u.k.outputs[o].view.codec == u.k.inputs[copy_source(u.k, o)].view.codec,
        value_has(u, (f.m)(a.b.value), a.chip, a.b.rows as int, s),
        s.count == a.c.count && s.element(u) == a.at.element,
        forall|args: Args, m: Mem| #[trigger]
            u.starts(args, m) ==> item_count(m, args, u.k) <= a.b.rows,
    ensures
        copy_lands(u, o),
{
    reveal(UnitBytes::copies);
    let q = copy_source(u.k, o);
    let (out, port) = (u.k.outputs[o].view, u.k.inputs[q]);
    assert forall|r: ByteLaunch, pt: Point|
        u.happened(r) && #[trigger] u.copies(r, o, q, pt) implies 0 <= pt[2] < member_len(
        r.args,
        port.view,
        pt[0],
        pt[1],
    ) && exists|g: int, x: int| #[trigger] u.lands_at(r, o, q, pt, g, x) by {
        assert(u.starts(r.args, r.m0)) by {
            reveal(UnitBytes::happened);
        }
        let rd = lemma_stands(out, a.c, a.at);
        let run = run_of_columns(out, a.c, false, a.at.element, a.at.first as int);
        lemma_point_of_run(rd, r.m1, r.args, out, run, pt);
        let (i, e) = (pt[0], pt[2]);
        assert(pt[1] == 0 && member_len(r.args, port.view, i, 0) == s.count) by {
            reveal(is_port_of_rows);
            assert(member_count(r.m0, r.args, port, i) == 1);
        }
        assert(elem_at(u.rd.codecs, r.m0, r.args, port, i, 0, e) matches Some(Scalar::Finite(_)));
        lemma_one_lands(u, f, o, a, s, r, (i, e));
    }
    reveal(copy_lands);
}

/// **The output has one member an item, and so has the port.**
#[verifier::opaque]
pub(crate) open spec fn one_member(out: View, port: Port) -> bool {
    &&& forall|m: Mem, args: Args, i: int| #[trigger] member_count(m, args, port, i) == 1
    &&& forall|m: Mem, args: Args, pt: Point| #[trigger]
        point_ok(m, args, out, pt) && pt.len() >= 3 ==> pt[1] == 0
}

/// It is so of an output and a port of rows.
pub(crate) proof fn lemma_one_member_out(u: UnitBytes, o: int, a: StoredAt, s: PortRows)
    requires
        reads_columns(u.k.outputs[o].view, a.c, false, a.at.first as int),
        u.k.outputs[o].view.cells[0].dtype.width == width(a.at.element),
        is_port_of_rows(u.k.inputs[copy_source(u.k, o)], s.count, s.element(u)),
    ensures
        one_member(u.k.outputs[o].view, u.k.inputs[copy_source(u.k, o)]),
{
    let out = u.k.outputs[o].view;
    let rd = lemma_stands(out, a.c, a.at);
    let run = run_of_columns(out, a.c, false, a.at.element, a.at.first as int);
    assert forall|m: Mem, args: Args, pt: Point| #[trigger]
        point_ok(m, args, out, pt) && pt.len() >= 3 implies pt[1] == 0 by {
        lemma_point_of_run(rd, m, args, out, run, pt);
    }
    reveal(is_port_of_rows);
    reveal(one_member);
}

/// **A copy that passes lands**, and has no member that its port has not: what one output owes that
/// copies port `p`, in either reading of the floats.
pub(crate) open spec fn copy_is_right(u: UnitBytes, o: int) -> bool {
    &&& copy_lands(u, o)
    &&& one_member(u.k.outputs[o].view, u.k.inputs[copy_source(u.k, o)])
}

} // verus!
