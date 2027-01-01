//! A store of rows of whole numbers into a pool whose page is one line, as it lies: DeepSeek-V4's
//! small stores, a few numbers a place, of which a page has many.
//!
//! Each page that the step touches is fetched once, the rows go into what was fetched, by the very
//! store that puts them into a pool ([`super::rows`]), and the page is put back once. The pool is
//! never laid anew as the list of its places: a chip would write it out and back as a whole for
//! that, in each step. The rows may stand in any order, and rows without a place among them.
use super::{pages::each_its_own, rows::put_rows};
use crate::builder::{same_element, ModuleBuilder};
use crate::checked::{note::LoweringNote, stored_rows::StoredRowsNote};
use crate::ir::{is_float, BinaryOperation, Element, Fold, Number, Order, Val};
use crate::meaning::HloMeaning;
use crate::proofs::{lying_rows::LyingSizes, row_store::RowArrays};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use crate::{
    builder::lengths_left,
    checked::stored_rows::row_pool,
    ir::Ty,
    meaning::{means, ops::*, RunStart},
    proofs::{
        latent_store::each as same_each,
        lying_rows::*,
        row_store::{stores_rows, RowPool},
        row_store_calls::*,
        row_store_pages::*,
        store::places_of,
    },
};
use vstd::prelude::*;

#[cfg(test)]
mod tests;

verus! {

fn refuse<T>(why: &'static str) -> (r: Result<T, EmitError>)
    ensures
        r is Err,
{
    Err(EmitError::Shape { at: "lying-rows", why })
}

/// To which page each row goes, and which row goes there first: `[rows]` in i32, or a truth each.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct PageOfRow {
    /// The page, or -1.
    page: Val,
    /// Whether the row has a place.
    stored: Val,
    /// The first row that goes to the same page: itself perhaps. Of a row without a place, the
    /// first of those.
    first_row: Val,
    /// Whether the row has a place and is the first that goes to its page.
    begins: Val,
    /// The places of a page, for every row.
    size: Val,
    /// -1, for every row.
    nowhere: Val,
}

/// [`PageOfRow`] of the places `at`, `[rows]` in i32, for pages of `each` places.
fn rows_pages(
    b: &mut ModuleBuilder,
    at: Val,
    (rows, each): (u64, u64),
    Ghost(s): Ghost<LyingSizes>,
) -> (r: Result<PageOfRow, EmitError>)
    requires
        old(b).has(at) && old(b).type_of(at) == s.list() && s.rows == rows && s.per == each,
        rows <= i32::MAX && each <= i32::MAX,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(p) ==> {
            let m = old(b).m(at);
            &&& final(b).has_as(p.page, s.list(), page_by(s, m))
            &&& final(b).has_as(p.stored, s.flags(), stored_by(s, m))
            &&& final(b).has_as(p.first_row, s.list(), first_by(s, m))
            &&& final(b).has_as(p.begins, s.flags(), begins_by(s, m))
            &&& final(b).has_as(p.size, s.list(), s.size())
            &&& final(b).has_as(p.nowhere, s.list(), same_each(-1i64, s.list()))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    proof {
        assert([rows]@ =~= seq![rows] && [rows, rows]@ =~= seq![rows, rows]);
        assert([0usize]@ =~= seq![0usize] && [1usize]@ =~= seq![1usize]);
        lemma_folded_shape(rows);
    }
    let zero = b.constant(Number::Int(0), Element::I32, &[rows])?;
    let size = b.constant(Number::Int(each as i64), Element::I32, &[rows])?;
    let nowhere = b.constant(Number::Int(-1), Element::I32, &[rows])?;
    let stored = b.compare(Order::Ge, at, zero)?;
    let page = b.binary(BinaryOperation::Divide, at, size)?;
    let page = b.select(stored, page, nowhere)?;

    // Which row is the first that goes to row `r`'s page, whatever stands between them: the least
    // of those with the same page. A row without a place has none, and is the first of none.
    let own = b.broadcast(page, &[rows, rows], &[0])?;
    let all = b.broadcast(page, &[rows, rows], &[1])?;
    let same = b.compare(Order::Eq, own, all)?;
    let column = b.iota(Element::I32, &[rows, rows], 1)?;
    let behind = b.constant(Number::Int(rows as i64), Element::I32, &[rows, rows])?;
    let who = b.select(same, column, behind)?;
    let first_row = b.reduce(Fold::Minimum, who, &[1])?;
    let row = b.iota(Element::I32, &[rows], 0)?;
    let is_first = b.compare(Order::Eq, first_row, row)?;
    let begins = b.binary(BinaryOperation::And, stored, is_first)?;
    Ok(PageOfRow { page, stored, first_row, begins, size, nowhere })
}

/// What a fold along the second of two dimensions leaves.
proof fn lemma_folded_shape(rows: u64)
    ensures
        lengths_left(seq![rows, rows], seq![1usize]) == seq![rows],
{
    let used = seq![1usize];
    assert(used[0] == 1usize);
    assert(used.contains(1usize) && !used.contains(0usize));
    reveal_with_fuel(left_of, 4);
    assert(left_of(2, used) =~= seq![0int]);
    assert(lengths_left(seq![rows, rows], used) =~= seq![rows]);
}

/// The sizes of a store into a pool of lines.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct LineStore {
    /// The rows that the step gives.
    rows: u64,
    /// The pages of the pool, a line each.
    pages: u64,
    /// The numbers of a line.
    line: u64,
    /// The places of a line.
    each: u64,
    /// The numbers of a place.
    wide: u64,
    /// The first of them that a row brings.
    first: u64,
    /// How many it brings.
    many: u64,
}

impl LineStore {
    /// The pool, by what its rows bring.
    spec fn pool(self, t: Ty) -> RowPool {
        row_pool(t, self.pages * self.each, (self.wide as int, self.first as int, self.many as int))
    }

    /// The sizes fit each other and an i32.
    spec fn fits(self) -> bool {
        &&& 0 < self.rows <= i32::MAX && 0 < self.each <= i32::MAX && 0 < self.wide
        &&& self.line == self.each * self.wide && 0 < self.pages * self.each <= i32::MAX
        &&& 0 < self.many && self.first + self.many <= self.wide
    }
}

/// The sizes of a store of `new` at the places `slots` of `pool`.
fn sizes_of(
    b: &ModuleBuilder,
    (pool, slots, new): (Val, Val, Val),
    (wide, first): (u64, u64),
) -> (r: Result<LineStore, EmitError>)
    ensures
        r matches Ok(z) ==> {
            let t = b.type_of(pool);
            &&& b.has(pool) && b.has(slots) && b.has(new) && z.fits() && z.wide == wide
            &&& z.first == first && t.shape == seq![z.pages, z.line]
            &&& !crate::ir::float_format(t.element)
            &&& b.type_of(slots).shape == seq![z.rows]
            &&& b.type_of(new) == (Ty { element: t.element, shape: seq![z.rows, z.many] })
        },
{
    if !b.knows(pool) || !b.knows(slots) || !b.knows(new) {
        return refuse("a value that the module does not have");
    }
    if is_float(b.element(pool)) || !same_element(b.element(new), b.element(pool)) {
        return refuse("the pool or the rows are floats, whose bits the chips may change");
    }
    if b.shape(pool).len() != 2 || b.shape(slots).len() != 1 || b.shape(new).len() != 2 {
        return refuse("no pool of lines, no list of places or no row for each");
    }
    let (pages, line) = (b.shape(pool)[0], b.shape(pool)[1]);
    let rows = b.shape(slots)[0];
    let many = b.shape(new)[1];
    if b.shape(new)[0] != rows || rows == 0 || rows > i32::MAX as u64 {
        return refuse("not one row of numbers for each place");
    }
    if many == 0 || first > wide || many > wide - first {
        return refuse("a row that a place has no room for");
    }
    if line == 0 || line % wide != 0 || line / wide > i32::MAX as u64 {
        return refuse("a page that has no whole places");
    }
    let each = line / wide;
    match pages.checked_mul(each) {
        Some(n) if 0 < n && n <= i32::MAX as u64 => {},
        _ => return refuse("more places than an i32 counts"),
    }
    proof {
        lemma_whole_places(line as int, wide as int);
        assert(b.type_of(pool).shape =~= seq![pages, line]);
        assert(b.type_of(slots).shape =~= seq![rows]);
        assert(b.type_of(new).shape =~= seq![rows, many]);
    }
    Ok(LineStore { rows, pages, line, each, wide, first, many })
}

/// A line of whole places.
proof fn lemma_whole_places(line: int, wide: int)
    requires
        0 < line && 0 < wide && line % wide == 0,
    ensures
        line == (line / wide) * wide && 0 < line / wide,
{
    let q = line / wide;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(line, wide);
    vstd::arithmetic::mul::lemma_mul_is_commutative(q, wide);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(line, wide);
    if q == 0 {
        vstd::arithmetic::mul::lemma_mul_basics(wide);
    }
}

/// **The pool `[pages, line]` with row `r` of `new`, `[rows, many]`, at place `slots[r]`**: from
/// number `first` of the place's `wide` on. A negative one stores nothing. No two rows have the
/// same one, which the program promises the compiler. Every number that no row brings stays, bit
/// for bit, as [`super::rows::keep_rows`] leaves it, and with the same note.
///
/// A page stands in the list of those that are fetched at the number of the first row that goes
/// there. The list has a place for every row, so there is no bound on the pages that a step
/// touches, and nothing of the launch to check.
///
/// # Errors
/// Shapes that do not fit, floats, a line that is no whole places, or more places or rows than an
/// i32 numbers.
pub fn keep_as_it_lies(
    b: &mut ModuleBuilder,
    (pool, slots): (Val, Val),
    new: Val,
    (wide, first): (u64, u64),
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let (t, many) = (old(b).type_of(pool), old(b).type_of(new).shape[1]);
            let rows = old(b).type_of(slots).shape[0];
            let k = row_pool(
                t,
                volume(t.shape) / wide as int,
                (wide as int, first as int, many as int),
            );
            &&& old(b).has(pool) && old(b).has(slots) && old(b).has(new)
            &&& numbered(k, rows) && old(b).type_of(slots).shape == seq![rows]
            &&& old(b).type_of(new) == numbers_for(k, rows, k.many)
            &&& final(b).has(v) && final(b).type_of(v) == t
            &&& stores_rows(
                k,
                rows,
                RowArrays { pool: old(b).m(pool), slots: old(b).m(slots), new: old(b).m(new) },
                final(b).m(v),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let ghost was = *b;
    let z = sizes_of(b, (pool, slots, new), (wide, first))?;
    let rows = z.rows;
    let ghost (t, e) = (was.type_of(pool), was.type_of(slots).element);
    let ghost k = z.pool(t);
    let ghost a = RowArrays { pool: was.m(pool), slots: was.m(slots), new: was.m(new) };
    proof {
        lemma_sizes(z, t);
        lemma_typed_store(was, (pool, slots, new), (z, e));
    }
    let value = left_by_rows(b, (pool, slots, new), z, Ghost(e), Ghost(a))?;
    let note = LoweringNote::StoredRows(
        StoredRowsNote {
            rows,
            places: z.pages * z.each,
            wide,
            first,
            many: z.many,
            pool,
            slots,
            new,
            value,
        },
    );
    proof {
        b.lemma_keeps(was, pool);
        b.lemma_keeps(was, slots);
        b.lemma_keeps(was, new);
        reveal(LoweringNote::holds);
        reveal(StoredRowsNote::holds);
    }
    b.note(note);
    Ok(value)
}

/// The store without its note, once the sizes are known to fit.
fn left_by_rows(
    b: &mut ModuleBuilder,
    (pool, slots, new): (Val, Val, Val),
    z: LineStore,
    Ghost(e): Ghost<Element>,
    Ghost(a): Ghost<RowArrays>,
) -> (r: Result<Val, EmitError>)
    requires
        old(b).wf() && old(b).has_as(pool, old(b).type_of(pool), a.pool),
        old(b).type_of(pool).shape == seq![z.pages, z.line],
        store_fits(z, old(b).type_of(pool), e, a),
        old(b).has_as(new, numbers_for(z.pool(old(b).type_of(pool)), z.rows, z.many as int), a.new),
        old(b).has_as(slots, Ty { element: e, shape: seq![z.rows] }, a.slots),
    ensures
        final(b).grows(*old(b)),
        r matches Ok(v) ==> {
            let t = old(b).type_of(pool);
            &&& final(b).has(v) && final(b).type_of(v) == t
            &&& stores_rows(z.pool(t), z.rows, a, final(b).m(v))
        },
{
    proof {
        reveal(places_of);
    }
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let rows = z.rows;
    let ghost t = b.type_of(pool);
    let ghost k = z.pool(t);
    proof {
        assert([rows]@ =~= seq![rows]);
    }
    // Every place below 0 is -1 before it is cut to 32 bits, and its page is none.
    let none = b.constant(Number::Int(-1), b.element(slots), &[rows])?;
    let at = b.binary(BinaryOperation::Maximum, slots, none)?;
    let at = b.convert(at, Element::I32)?;
    proof {
        assert(b.has_as(
            at,
            Ty { element: Element::I32, shape: seq![rows] },
            places_of(a.slots, e, rows),
        ));
    }
    if z.line == z.wide && z.many == z.wide {
        // A place is a whole page, so nothing that the page had stays.
        let to = each_its_own(b, at, rows)?;
        proof {
            lemma_one_place(z, t);
            lemma_whole_pages((k, rows, e), a);
        }
        b.put_rows_all_differ(pool, to, new)
    } else {
        by_pages(b, (pool, at, new), z, Ghost(e), Ghost(a))
    }
}

/// The sizes as the store of rows has them.
proof fn lemma_sizes(z: LineStore, t: Ty)
    requires
        z.fits() && t.shape == seq![z.pages, z.line] && !crate::ir::float_format(t.element),
    ensures
        numbered(z.pool(t), z.rows) && volume(t.shape) / z.wide as int == z.pages * z.each,
{
    let places = z.pages * z.each;
    lemma_volumes((z.pages, z.line));
    vstd::arithmetic::mul::lemma_mul_is_associative(z.pages as int, z.each as int, z.wide as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        volume(t.shape),
        z.wide as int,
        places,
        0,
    );
    reveal(numbered);
    reveal(RowPool::fits);
}

/// The arrays of a store have their types in every run, and its sizes fit.
spec fn store_fits(z: LineStore, t: Ty, e: Element, a: RowArrays) -> bool {
    &&& z.fits() && numbered(z.pool(t), z.rows)
    &&& forall|w: RunStart| #[trigger] typed_in(z.pool(t), z.rows, a, w)
    &&& forall|w: RunStart| (#[trigger] (a.slots)(w)).ty == (Ty { element: e, shape: seq![z.rows] })
}

/// Where each row goes in the fetched pages, or -1: `[rows]` in i32.
fn places_there(
    b: &mut ModuleBuilder,
    at: Val,
    of: PageOfRow,
    Ghost(s): Ghost<LyingSizes>,
    Ghost(m): Ghost<HloMeaning>,
) -> (r: Result<Val, EmitError>)
    requires
        old(b).wf() && old(b).has_as(at, s.list(), m),
        old(b).has_as(of.page, s.list(), page_by(s, m)),
        old(b).has_as(of.stored, s.flags(), stored_by(s, m)),
        old(b).has_as(of.first_row, s.list(), first_by(s, m)),
        old(b).has_as(of.size, s.list(), s.size()),
        old(b).has_as(of.nowhere, s.list(), same_each(-1i64, s.list())),
    ensures
        final(b).grows(*old(b)),
        r matches Ok(v) ==> final(b).has_as(v, s.list(), there_by(s, m)),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let begin = b.binary(BinaryOperation::Multiply, of.page, of.size)?;
    let in_page = b.binary(BinaryOperation::Subtract, at, begin)?;
    let there = b.binary(BinaryOperation::Multiply, of.first_row, of.size)?;
    let there = b.binary(BinaryOperation::Add, there, in_page)?;
    b.select(of.stored, there, of.nowhere)
}

/// The store where a page has more than what a row brings: its pages are fetched, filled and put
/// back.
fn by_pages(
    b: &mut ModuleBuilder,
    (pool, at, new): (Val, Val, Val),
    z: LineStore,
    Ghost(e): Ghost<Element>,
    Ghost(a): Ghost<RowArrays>,
) -> (r: Result<Val, EmitError>)
    requires
        old(b).wf() && old(b).has_as(pool, old(b).type_of(pool), a.pool),
        old(b).type_of(pool).shape == seq![z.pages, z.line],
        store_fits(z, old(b).type_of(pool), e, a),
        old(b).has_as(new, numbers_for(z.pool(old(b).type_of(pool)), z.rows, z.many as int), a.new),
        old(b).has_as(
            at,
            Ty { element: Element::I32, shape: seq![z.rows] },
            places_of(a.slots, e, z.rows),
        ),
    ensures
        final(b).grows(*old(b)),
        r matches Ok(v) ==> {
            let t = old(b).type_of(pool);
            &&& final(b).has(v) && final(b).type_of(v) == t
            &&& stores_rows(z.pool(t), z.rows, a, final(b).m(v))
        },
{
    proof {
        reveal(places_of);
    }
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (rows, line) = (z.rows, z.line);
    let ghost was = *b;
    let ghost t = was.type_of(pool);
    let ghost (s, k) = (LyingSizes { rows, per: z.each }, z.pool(t));
    let ghost small = fetched_pool(k, rows as int, z.each as int);
    let ghost m_at = places_of(a.slots, e, rows);
    let of = rows_pages(b, at, (rows, z.each), Ghost(s))?;
    let list = b.select(of.begins, of.page, of.nowhere)?;
    let fetched = b.take_rows(pool, list)?;
    proof {
        assert(seq![rows] + t.shape.skip(1) =~= seq![rows, line]);
        assert(small.t.shape =~= seq![rows, line]);
        assert(b.has_as(list, s.list(), pages_by(s, m_at)));
        assert(b.has_as(fetched, small.t, fetched_by(k, rows as int, (a.pool, pages_by(s, m_at)))));
    }
    let there = places_there(b, at, of, Ghost(s), Ghost(m_at))?;
    proof {
        assert([rows, 1u64, line]@ =~= one_line_each(k, rows).shape);
        assert([rows, 1u64, line]@.len() == 3 && [rows, line]@ =~= seq![rows, line]);
        lemma_small_sizes(z, t);
    }
    // The store into it lays its pool out as a list of places, and refuses one that is such a list.
    let fetched = b.reshape(fetched, &[rows, 1, line])?;
    let filled = put_rows(b, fetched, there, new, (z.wide, z.first))?;
    let ghost (m_filled, mid) = (b.m(filled), *b);
    proof {
        assert forall|w: RunStart| (#[trigger] m_filled(w)).ty == one_line_each(k, rows) by {
            mid.lemma_typed(filled, w);
        }
    }
    let filled = b.reshape(filled, &[rows, line])?;
    let to = each_its_own(b, list, rows)?;
    let value = b.put_rows_all_differ(pool, to, filled)?;
    proof {
        assert(b.m(value) == means::put_rows_all_differ(
            a.pool,
            lists_by(s, m_at).back,
            means::reshape(m_filled, small.t),
            t,
        ));
        assert(lying_fits(k, s)) by {
            reveal(numbered);
            reveal(lying_fits);
        }
        lemma_as_pages((z, k));
        lemma_lying_store((k, s, e), a, m_filled);
    }
    Ok(value)
}

/// The sizes of the fetched pages.
proof fn lemma_small_sizes(z: LineStore, t: Ty)
    requires
        z.fits() && t.shape == seq![z.pages, z.line],
    ensures
        ({
            let (k, rows) = (z.pool(t), z.rows as int);
            let line = one_line_each(k, z.rows);
            row_pool(
                line,
                volume(line.shape) / z.wide as int,
                (z.wide as int, z.first as int, z.many as int),
            ) == (RowPool { t: line, ..fetched_pool(k, rows, z.each as int) })
        }),
{
    let places = z.rows * z.each;
    lemma_volumes((z.rows, z.line));
    vstd::arithmetic::mul::lemma_mul_is_associative(z.rows as int, z.each as int, z.wide as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        z.rows * z.line,
        z.wide as int,
        places,
        0,
    );
}

/// The arrays have their types in every run.
proof fn lemma_typed_store(
    was: ModuleBuilder,
    (pool, slots, new): (Val, Val, Val),
    (z, e): (LineStore, Element),
)
    requires
        was.wf() && was.has(pool) && was.has(slots) && was.has(new) && z.fits(),
        numbered(z.pool(was.type_of(pool)), z.rows),
        was.type_of(slots) == (Ty { element: e, shape: seq![z.rows] }),
        was.type_of(new) == numbers_for(z.pool(was.type_of(pool)), z.rows, z.many as int),
    ensures
        store_fits(
            z,
            was.type_of(pool),
            e,
            RowArrays { pool: was.m(pool), slots: was.m(slots), new: was.m(new) },
        ),
{
    let a = RowArrays { pool: was.m(pool), slots: was.m(slots), new: was.m(new) };
    assert forall|w: RunStart| #[trigger] typed_in(z.pool(was.type_of(pool)), z.rows, a, w) by {
        was.lemma_typed(pool, w);
        was.lemma_typed(slots, w);
        was.lemma_typed(new, w);
        reveal(typed_in);
    }
    assert forall|w: RunStart|
        (#[trigger] (a.slots)(w)).ty == (Ty { element: e, shape: seq![z.rows] }) by {
        was.lemma_typed(slots, w);
    }
}

/// A line of one place is a place of the pool.
proof fn lemma_one_place(z: LineStore, t: Ty)
    requires
        z.fits() && z.line == z.wide && t.shape == seq![z.pages, z.line],
    ensures
        t.shape == seq![(z.pages * z.each) as u64, z.wide] && z.each == 1,
{
    let (line, wide) = (z.line as int, z.wide as int);
    vstd::arithmetic::mul::lemma_mul_basics(wide);
    vstd::arithmetic::mul::lemma_mul_basics(z.pages as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(line, wide, 1, 0);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(line, wide, z.each as int, 0);
}

/// The pool's pages as the store by pages asks them.
proof fn lemma_as_pages((z, k): (LineStore, RowPool))
    requires
        z.fits() && k == z.pool(k.t) && numbered(k, z.rows),
        k.t.shape == seq![z.pages, z.line],
    ensures
        in_pages(k, z.rows as int, z.each as int),
{
    reveal(numbered);
    reveal(in_pages);
    lemma_volumes((1, z.line));
    assert(k.t.shape.update(0, 1) =~= seq![1u64, z.line]);
    vstd::arithmetic::mul::lemma_mul_basics(z.line as int);
}

} // verus!
