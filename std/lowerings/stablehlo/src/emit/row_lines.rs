//! A store of rows into a pool whose lines have two positions, one behind the other: **one fetch
//! and one store of a line for each row**.
//!
//! The pool is never laid anew as lines of one position. DeepSeek-V4's turned numbers are 64 a
//! position and 128 a line, and a chip fills every line up to 128: a pool of lines of 64 takes
//! twice the room, and the compiler writes the whole store out and back for it.
//!
//! A row puts its whole line back: its own position, and the other one as the step's row that is
//! stored there brings it, or as it was. Where two rows share a line, the one of its front half
//! puts it back for both, and the other puts nothing. So no two rows have one line.
use super::rows::put_rows;
use crate::builder::{count, same_element, ModuleBuilder};
use crate::checked::{note::LoweringNote, stored_rows::StoredRowsNote};
use crate::ir::{is_float, BinaryOperation, Element, Fold, Number, Order, Val};
use crate::proofs::row_store_lines::{LineArrays, LineSizes};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use crate::{
    builder::{alike, lengths_left, sliced_from, together},
    checked::{note::ModuleValues, stored_rows::row_pool},
    ir::Ty,
    meaning::{means, ops::*, HloMeaning, RunStart},
    proofs::{
        latent_store::each,
        row_store::{stores_rows, RowArrays, RowPool},
        row_store_calls::*,
        row_store_lines::*,
        store::places_of,
    },
};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

#[cfg(test)]
mod tests;

verus! {

fn refuse<T>(why: &'static str) -> (r: Result<T, EmitError>)
    ensures
        r is Err,
{
    Err(EmitError::Shape { at: "row-lines", why })
}

/// Where each row stands in its line.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Halves {
    /// The line, `[rows]` in i32, as the next two.
    lines: Val,
    /// The row of the step that is stored at the other position, or -1.
    other: Val,
    /// -1.
    nowhere: Val,
    /// Whether the row has the back half, `[rows]`.
    is_back: Val,
    /// Whether there is such another row, `[rows]`.
    has_other: Val,
    /// 0 a row.
    zero: Val,
}

/// [`Halves`] of the places `at`, `[rows]` in i32.
fn halves_of(b: &mut ModuleBuilder, at: Val, rows: u64, Ghost(s): Ghost<LineSizes>) -> (r: Result<
    Halves,
    EmitError,
>)
    requires
        old(b).has(at) && old(b).type_of(at) == s.list() && s.rows == rows,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(h) ==> {
            let m = old(b).m(at);
            &&& final(b).has_as(h.lines, s.list(), lines_by(s, m))
            &&& final(b).has_as(h.other, s.list(), other_by(s, m))
            &&& final(b).has_as(h.nowhere, s.list(), each(-1i64, s.list()))
            &&& final(b).has_as(h.is_back, s.flags(), is_back_by(s, m))
            &&& final(b).has_as(h.has_other, s.flags(), has_other_by(s, m))
            &&& final(b).has_as(h.zero, s.list(), each(0i64, s.list()))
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
    let one = b.constant(Number::Int(1), Element::I32, &[rows])?;
    let two = b.constant(Number::Int(2), Element::I32, &[rows])?;
    let nowhere = b.constant(Number::Int(-1), Element::I32, &[rows])?;
    let lines = b.binary(BinaryOperation::Divide, at, two)?;
    let front = b.binary(BinaryOperation::Multiply, lines, two)?;
    let half = b.binary(BinaryOperation::Subtract, at, front)?;
    let is_back = b.compare(Order::Eq, half, one)?;

    // The row that stores the other position of a row's line, or -1.
    let beside = b.binary(BinaryOperation::Subtract, one, half)?;
    let beside = b.binary(BinaryOperation::Add, front, beside)?;
    let beside = b.broadcast(beside, &[rows, rows], &[0])?;
    let all = b.broadcast(at, &[rows, rows], &[1])?;
    let is_other = b.compare(Order::Eq, all, beside)?;
    let row = b.iota(Element::I32, &[rows, rows], 1)?;
    let nobody = b.constant(Number::Int(-1), Element::I32, &[rows, rows])?;
    let whose = b.select(is_other, row, nobody)?;
    let other = b.reduce(Fold::Maximum, whose, &[1])?;
    let has_other = b.compare(Order::Ge, other, zero)?;
    Ok(Halves { lines, other, nowhere, is_back, has_other, zero })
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

/// The line that each row puts back, its own position's numbers being `new` and the pool's lines
/// `flat`.
fn both_of(
    b: &mut ModuleBuilder,
    (flat, new): (Val, Val),
    h: Halves,
    (rows, wide): (u64, u64),
    Ghost(s): Ghost<LineSizes>,
    Ghost(a): Ghost<LineArrays>,
) -> (r: Result<Val, EmitError>)
    requires
        s.fit() && s.rows == rows && s.wide == wide && 0 < wide && 2 * wide <= u64::MAX,
        old(b).has_as(flat, s.flat(), a.flat) && old(b).has_as(new, s.line(wide), a.new),
        old(b).has_as(h.lines, s.list(), lines_by(s, a.at)),
        old(b).has_as(h.other, s.list(), other_by(s, a.at)),
        old(b).has_as(h.is_back, s.flags(), is_back_by(s, a.at)),
        old(b).has_as(h.has_other, s.flags(), has_other_by(s, a.at)),
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            s.line((2 * wide) as u64),
            both_by(s, a),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let line = 2 * wide;
    proof {
        assert([rows, wide]@ =~= seq![rows, wide] && [0usize]@ =~= seq![0usize]);
        assert(seq![rows] + s.flat().shape.skip(1) =~= seq![rows, line]);
        assert(seq![rows] + seq![rows, wide].skip(1) =~= seq![rows, wide]);
        assert(seq![rows, line].update(1, wide) =~= seq![rows, wide]);
        assert(seq![rows, wide].update(1, line) =~= seq![rows, line]);
        assert(sliced_from(2, 1, 0) =~= seq![0u64, 0u64]);
        assert(sliced_from(2, 1, wide) =~= seq![0u64, wide]);
    }
    let had = b.take_rows(flat, h.lines)?;
    let had_front = b.slice(had, 1, 0, wide)?;
    let had_back = b.slice(had, 1, wide, line)?;
    let back = b.broadcast(h.is_back, &[rows, wide], &[0])?;
    let brought = b.take_rows(new, h.other)?;
    let stands = b.select(back, had_front, had_back)?;
    let is_new = b.broadcast(h.has_other, &[rows, wide], &[0])?;
    let others = b.select(is_new, brought, stands)?;
    let front = b.select(back, others, new)?;
    let rest = b.select(back, new, others)?;
    let ghost mid = *b;
    let v = b.concatenate(&[front, rest], 1)?;
    proof {
        let parts = [front, rest]@;
        let (tys, ms) = (
            parts.map_values(|p: Val| mid.type_of(p)),
            parts.map_values(|p: Val| mid.m(p)),
        );
        assert(parts =~= seq![front, rest]);
        assert(tys =~= seq![mid.type_of(front), mid.type_of(rest)]);
        assert(ms =~= seq![mid.m(front), mid.m(rest)]);
        assert(tys.drop_last().last() == tys[0]);
        reveal_with_fuel(together, 3);
    }
    Ok(v)
}

/// The line that each row puts back, by the places `at`: -1 where another row does, or the row is
/// stored nowhere.
fn places_put(
    b: &mut ModuleBuilder,
    at: Val,
    h: Halves,
    Ghost(s): Ghost<LineSizes>,
    Ghost(a): Ghost<LineArrays>,
) -> (r: Result<Val, EmitError>)
    requires
        old(b).has_as(at, s.list(), a.at) && old(b).has_as(h.lines, s.list(), lines_by(s, a.at)),
        old(b).has_as(h.nowhere, s.list(), each(-1i64, s.list())),
        old(b).has_as(h.zero, s.list(), each(0i64, s.list())),
        old(b).has_as(h.is_back, s.flags(), is_back_by(s, a.at)),
        old(b).has_as(h.has_other, s.flags(), has_other_by(s, a.at)),
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> final(b).has_as(v, s.list(), puts_by(s, a.at))),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let yields = b.binary(BinaryOperation::And, h.is_back, h.has_other)?;
    let stored = b.compare(Order::Ge, at, h.zero)?;
    let places = b.select(stored, h.lines, h.nowhere)?;
    b.select(yields, h.nowhere, places)
}

/// What the note says is so where the pool has such lines and the rows are stored.
proof fn lemma_lines_noted(f: ModuleValues, n: StoredRowsNote, lines: int)
    requires
        f.has(n.pool) && f.has(n.slots) && f.has(n.new) && f.has(n.value),
        in_lines(n.pool_in(f), lines) && f.ty(n.value) == f.ty(n.pool) && n.rows <= i32::MAX,
        f.ty(n.slots).shape == seq![n.rows],
        f.ty(n.new) == numbers_for(n.pool_in(f), n.rows, n.pool_in(f).many),
        stores_rows(n.pool_in(f), n.rows, n.arrays(f), (f.m)(n.value)),
    ensures
        LoweringNote::StoredRows(n).holds(f),
{
    assert(numbered(n.pool_in(f), n.rows)) by {
        reveal(numbered);
        reveal(in_lines);
    }
    assert(n.holds(f)) by {
        reveal(StoredRowsNote::holds);
    }
    reveal(LoweringNote::holds);
}

/// **The pool with row `r` of `new`, `[rows, wide]`, at position `slots[r]`**, where a line of the
/// pool is two positions of `wide` numbers: as [`super::rows::keep_rows`] leaves it, and with the
/// same note.
///
/// # Errors
/// Shapes that do not fit, floats, rows that do not fill their position, or more positions or rows
/// than an i32 numbers.
pub fn keep_in_lines(b: &mut ModuleBuilder, pool: Val, slots: Val, new: Val) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let (t, wide) = (old(b).type_of(pool), old(b).type_of(new).shape[1]);
            let rows = old(b).type_of(slots).shape[0];
            let k = row_pool(t, volume(t.shape) / wide as int, (wide as int, 0, wide as int));
            &&& old(b).has(pool) && old(b).has(slots) && old(b).has(new)
            &&& final(b).has(v) && final(b).type_of(v) == t
            &&& stores_rows(
                k,
                rows,
                RowArrays { pool: old(b).m(pool), slots: old(b).m(slots), new: old(b).m(new) },
                final(b).m(v),
            )
        }),
{
    proof {
        reveal(crate::proofs::store::places_of);
    }
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let ghost was = *b;
    if !b.knows(pool) || !b.knows(slots) || !b.knows(new) {
        return refuse("a value that the module does not have");
    }
    if is_float(b.element(pool)) || !same_element(b.element(new), b.element(pool)) {
        return refuse("the pool or the rows are floats, whose bits the chips may change");
    }
    if !matches!(b.element(slots), Element::I32 | Element::I64) || b.shape(slots).len() != 1 {
        return refuse("the places are no list");
    }
    let rows = b.shape(slots)[0];
    if b.shape(new).len() != 2 || b.shape(new)[0] != rows || rows == 0 || rows > i32::MAX as u64 {
        return refuse("not one row of numbers for each place");
    }
    let wide = b.shape(new)[1];
    if wide == 0 || wide > i32::MAX as u64 {
        return refuse("a row of no number, or of more than an i32 counts");
    }
    let line = 2 * wide;
    let whole = slice_to_vec(b.shape(pool));
    if whole.len() < 2 || whole[whole.len() - 1] != line {
        return refuse("a pool whose lines are not two positions");
    }
    let lines = match count(&whole) {
        Some(n) if n > 0 && n % line == 0 && n / line <= (i32::MAX / 2) as u64 => n / line,
        _ => return refuse("more positions than an i32 counts"),
    };
    if whole.len() == 2 {
        return refuse("a pool that is the list of its lines already");
    }
    let e = b.element(slots);
    let ghost (t, element) = (was.type_of(pool), was.type_of(pool).element);
    let ghost k = row_pool(t, 2 * lines as int, (wide as int, 0, wide as int));
    let ghost s = LineSizes { rows, lines, wide, element };
    let ghost a = RowArrays { pool: was.m(pool), slots: was.m(slots), new: was.m(new) };
    let ghost of = line_arrays((s, e), a);
    proof {
        lemma_sizes(volume(t.shape), (lines as int, wide as int));
        assert(whole@ == t.shape && [rows]@ =~= seq![rows]);
        assert(was.type_of(slots).shape =~= seq![rows]);
        assert(was.type_of(new).shape =~= seq![rows, wide]);
        assert([lines, line]@ =~= s.flat().shape);
        assert(s.fit()) by {
            reveal(LineSizes::fit);
        }
        assert(in_lines(k, lines as int)) by {
            reveal(in_lines);
            reveal(RowPool::fits);
        }
        lemma_typed_lines(was, (pool, slots, new), (k, s, e));
    }
    // Every place below 0 is -1 before it is cut to 32 bits.
    let none = b.constant(Number::Int(-1), e, &[rows])?;
    let at = b.binary(BinaryOperation::Maximum, slots, none)?;
    let at = b.convert(at, Element::I32)?;
    proof {
        assert(b.has_as(at, s.list(), of.at));
    }
    let h = halves_of(b, at, rows, Ghost(s))?;
    let flat = b.reshape(pool, &[lines, line])?;
    proof {
        assert(b.has_as(flat, s.flat(), of.flat));
    }
    let both = both_of(b, (flat, new), h, (rows, wide), Ghost(s), Ghost(of))?;

    let places = places_put(b, at, h, Ghost(s), Ghost(of))?;
    let value = put_rows(b, pool, places, both, (line, 0))?;
    let note = StoredRowsNote {
        rows,
        places: 2 * lines,
        wide,
        first: 0,
        many: wide,
        pool,
        slots,
        new,
        value,
    };
    proof {
        let one = row_pool(t, volume(t.shape) / line as int, (line as int, 0, line as int));
        assert(one == by_line(k, lines as int));
        lemma_lines_store_rows((k, s, e), a, b.m(value));
        b.lemma_keeps(was, pool);
        b.lemma_keeps(was, slots);
        b.lemma_keeps(was, new);
        if was.wf() {
            lemma_lines_noted(b.values(), note, lines as int);
        }
    }
    b.note(LoweringNote::StoredRows(note));
    Ok(value)
}

/// So many lines of two positions fill the pool.
proof fn lemma_sizes(all: int, (lines, wide): (int, int))
    requires
        0 < wide && 0 < all && all % (2 * wide) == 0 && lines == all / (2 * wide),
    ensures
        lines * (2 * wide) == all && (2 * lines) * wide == all && 0 < lines,
        all / wide == 2 * lines && all / (2 * wide) == lines,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(all, 2 * wide);
    vstd::arithmetic::mul::lemma_mul_is_commutative(lines, 2 * wide);
    vstd::arithmetic::mul::lemma_mul_is_associative(lines, 2, wide);
    vstd::arithmetic::mul::lemma_mul_is_commutative(lines, 2);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(all, 2 * wide);
    if lines == 0 {
        vstd::arithmetic::mul::lemma_mul_basics(2 * wide);
    }
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(all, wide, 2 * lines, 0);
}

/// The arrays have their types in every run.
proof fn lemma_typed_lines(
    was: ModuleBuilder,
    (pool, slots, new): (Val, Val, Val),
    (k, s, e): (RowPool, LineSizes, Element),
)
    requires
        was.wf() && was.has(pool) && was.has(slots) && was.has(new),
        in_lines(k, s.lines as int) && s.fit() && s.wide == k.wide && s.element == k.t.element,
        e is I32 || e is I64,
        was.type_of(pool) == k.t && was.type_of(new) == s.line(s.wide),
        was.type_of(slots) == (Ty { element: e, shape: seq![s.rows] }),
    ensures
        lines_fit((k, s, e), RowArrays { pool: was.m(pool), slots: was.m(slots), new: was.m(new) }),
{
    reveal(lines_fit);
    assert forall|w: RunStart| (#[trigger] was.m(pool)(w)).ty == k.t by {
        was.lemma_typed(pool, w);
    }
    assert forall|w: RunStart|
        (#[trigger] was.m(slots)(w)).ty == (Ty { element: e, shape: seq![s.rows] }) by {
        was.lemma_typed(slots, w);
    }
    assert forall|w: RunStart| (#[trigger] was.m(new)(w)).ty == s.line(s.wide) by {
        was.lemma_typed(new, w);
    }
}

} // verus!
