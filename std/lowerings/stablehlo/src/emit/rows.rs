//! A store of rows of whole numbers into a pool of any shape, one a position: DeepSeek-V4's raw
//! rows, its coded rows, and the entries of its closed blocks.
//!
//! The pool is taken as the list of its positions, `wide` numbers each, so two positions may share
//! a line of the array. A row may bring a part of its position alone; what it does not bring is
//! read before the store and goes back as it was.
use super::pages::each_its_own;
use crate::builder::{count, same_element, ModuleBuilder};
use crate::checked::{note::LoweringNote, stored_rows::StoredRowsNote};
use crate::ir::{is_float, BinaryOperation, Element, Number, Val};
use crate::proofs::row_store::{RowArrays, RowPool};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use crate::{
    builder::{alike, sliced_from, together},
    checked::stored_rows::row_pool,
    ir::Ty,
    meaning::{means, ops::volume, RunStart},
    proofs::{
        row_store::stores_rows, row_store_calls::*, store::places_of, store_once::own_places,
    },
};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

#[cfg(test)]
mod tests;

verus! {

const AT: &str = "keep-rows";

fn refuse<T>(why: &'static str) -> (r: Result<T, EmitError>)
    ensures
        r is Err,
{
    Err(EmitError::Shape { at: AT, why })
}

/// **The pool with row `r` of `new`, `[rows, many]`, at position `slots[r]`**: from number `first`
/// of the position's `wide` on. A negative one stores nothing. No two rows have the same one, which
/// the program promises the compiler. Every number that no row brings stays, bit for bit
/// (`stores_rows`).
///
/// # Errors
/// Shapes that do not fit, floats, or more positions or rows than an i32 numbers.
pub fn keep_rows(
    b: &mut ModuleBuilder,
    pool: Val,
    slots: Val,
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
    let value = put_rows(b, pool, slots, new, (wide, first))?;
    let (rows, many) = (b.shape(slots)[0], b.shape(new)[1]);
    let Some(all) = count(b.shape(pool)) else {
        return refuse("a pool of more numbers than 64 bits count");
    };
    if wide == 0 {
        return refuse("positions of no number");
    }
    let places = all / wide;
    let note = LoweringNote::StoredRows(
        StoredRowsNote { rows, places, wide, first, many, pool, slots, new, value },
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

/// [`keep_rows`] without its note: for a store that says by one of its own what it leaves.
///
/// # Errors
/// As [`keep_rows`].
pub(super) fn put_rows(
    b: &mut ModuleBuilder,
    pool: Val,
    slots: Val,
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
    if b.shape(slots).len() != 1 {
        return refuse("the places are no list");
    }
    let rows = b.shape(slots)[0];
    if b.shape(new).len() != 2 || b.shape(new)[0] != rows {
        return refuse("not one row of numbers for each place");
    }
    let many = b.shape(new)[1];
    if many == 0 || first > wide || many > wide - first {
        return refuse("a row that a position has no room for");
    }
    let whole = slice_to_vec(b.shape(pool));
    let places = match count(&whole) {
        Some(n) if n > 0 && n % wide == 0 && n / wide <= i32::MAX as u64 => n / wide,
        _ => return refuse("the pool is not positions of so many numbers that an i32 counts"),
    };
    if whole.len() == 2 && whole[0] == places {
        return refuse("a pool that is the list of its positions already");
    }
    let ghost (t, e) = (was.type_of(pool), was.type_of(slots).element);
    let ghost k = row_pool(t, places as int, (wide as int, first as int, many as int));
    let ghost a = RowArrays { pool: was.m(pool), slots: was.m(slots), new: was.m(new) };
    proof {
        lemma_sizes(volume(t.shape), wide as int);
        reveal(RowPool::fits);
        assert(whole@ == t.shape);
        assert(k.fits());
        assert(b.type_of(slots).shape =~= seq![rows]);
        assert(b.type_of(new).shape =~= seq![rows, many]);
        assert([rows]@ =~= seq![rows]);
        assert([places, wide]@ =~= by_position(k).shape);
        if whole@ == by_position(k).shape {
            assert(whole@[0] == places && whole@.len() == 2);
        }
    }
    // Every negative number becomes -1 before a place of 64 bits is cut to 32.
    let none = b.constant(Number::Int(-1), b.element(slots), &[rows])?;
    let at = b.binary(BinaryOperation::Maximum, slots, none)?;
    let at = b.convert(at, Element::I32)?;
    let at = each_its_own(b, at, rows)?;
    let ghost m_at = places_by(a.slots, e, rows);
    proof {
        assert(numbered(k, rows)) by {
            reveal(numbered);
        }
        assert(b.m(at) == m_at);
    }
    let flat = b.reshape(pool, &[places, wide])?;
    let line = position_of(b, (flat, at, new), (rows, wide, first, many), Ghost(k), Ghost(a))?;
    let put = b.put_rows_all_differ(flat, at, line)?;
    let made = b.reshape(put, &whole)?;
    proof {
        if was.wf() {
            assert(b.type_of(flat) == by_position(k));
            assert(by_position(k) != t);
            assert(b.m(made) == rows_by_calls(k, rows, a, (a.slots, e)));
            lemma_kept(was, (pool, slots, new), k, rows);
        }
    }
    Ok(made)
}

/// What the calls make of these values is the store of rows.
proof fn lemma_kept(was: ModuleBuilder, (pool, slots, new): (Val, Val, Val), k: RowPool, rows: u64)
    requires
        was.wf() && was.has(pool) && was.has(slots) && was.has(new),
        numbered(k, rows) && k.block == 1 && was.type_of(pool) == k.t,
        was.type_of(slots).shape == seq![rows],
        was.type_of(new) == numbers_for(k, rows, k.many),
    ensures
        ({
            let a = RowArrays { pool: was.m(pool), slots: was.m(slots), new: was.m(new) };
            stores_rows(
                k,
                rows,
                a,
                rows_by_calls(k, rows, a, (a.slots, was.type_of(slots).element)),
            )
        }),
{
    let a = RowArrays { pool: was.m(pool), slots: was.m(slots), new: was.m(new) };
    let e = was.type_of(slots).element;
    assert forall|w: RunStart| #[trigger] typed_in(k, rows, a, w) by {
        was.lemma_typed(pool, w);
        was.lemma_typed(slots, w);
        was.lemma_typed(new, w);
        reveal(typed_in);
    }
    assert forall|w: RunStart|
        (#[trigger] (a.slots)(w)).ty == (Ty { element: e, shape: seq![rows] }) by {
        was.lemma_typed(slots, w);
    }
    lemma_stored_at_their_slots(k, rows, a, e);
}

/// So many positions of `wide` numbers fill the pool.
proof fn lemma_sizes(all: int, wide: int)
    requires
        0 < wide && 0 < all && all % wide == 0,
    ensures
        all / wide * wide == all && 0 < all / wide,
{
    let q = all / wide;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(all, wide);
    vstd::arithmetic::mul::lemma_mul_is_commutative(q, wide);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(all, wide);
    vstd::arithmetic::mul::lemma_mul_basics(wide);
    if q == 0 {
        assert(q * wide == 0);
    }
}

/// What the position of each row gets, `[rows, wide]`: the row, and before and behind it what the
/// position has in `flat`.
fn position_of(
    b: &mut ModuleBuilder,
    (flat, at, new): (Val, Val, Val),
    (rows, wide, first, many): (u64, u64, u64, u64),
    Ghost(k): Ghost<RowPool>,
    Ghost(a): Ghost<RowArrays>,
) -> (r: Result<Val, EmitError>)
    requires
        old(b).wf() ==> {
            &&& k.wide == wide && k.first == first && k.many == many && numbered(k, rows)
            &&& old(b).has_as(flat, by_position(k), means::reshape(a.pool, by_position(k)))
            &&& old(b).has(at) && old(b).type_of(at).shape == seq![rows]
            &&& old(b).has_as(new, numbers_for(k, rows, k.many), a.new)
        },
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            numbers_for(k, rows, k.wide),
            line_by(k, rows, a, old(b).m(at)),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    proof {
        reveal(numbered);
        reveal(RowPool::fits);
    }
    if many == wide {
        return Ok(new);
    }
    let last = first + many;
    let ghost m_at = b.m(at);
    let had = b.take_rows(flat, at)?;
    proof {
        assert(by_position(k).shape.skip(1) =~= seq![k.wide as u64]);
        assert(seq![rows] + seq![k.wide as u64] =~= numbers_for(k, rows, k.wide).shape);
        assert(b.has_as(had, numbers_for(k, rows, k.wide), had_by(k, rows, a.pool, m_at)));
    }
    let ghost m_had = had_by(k, rows, a.pool, m_at);
    if first == 0 {
        let tail = b.slice(had, 1, last, wide)?;
        proof {
            lemma_cut(k, rows, last, (wide - last) as u64);
            lemma_joined(b, seq![new, tail], k, rows, seq![many, (wide - last) as u64]);
            assert([new, tail]@ =~= seq![new, tail]);
            assert([new, tail]@.map_values(|p: Val| b.m(p)) =~= new_by(k, rows, a.new, m_had));
        }
        b.concatenate(&[new, tail], 1)
    } else if last == wide {
        let front = b.slice(had, 1, 0, first)?;
        proof {
            lemma_cut(k, rows, 0, first);
            lemma_joined(b, seq![front, new], k, rows, seq![first, many]);
            assert([front, new]@ =~= seq![front, new]);
            assert([front, new]@.map_values(|p: Val| b.m(p)) =~= seq![
                cut_by(k, rows, m_had, (0, k.first)),
            ] + new_by(k, rows, a.new, m_had));
        }
        b.concatenate(&[front, new], 1)
    } else {
        let front = b.slice(had, 1, 0, first)?;
        let tail = b.slice(had, 1, last, wide)?;
        proof {
            lemma_cut(k, rows, 0, first);
            lemma_cut(k, rows, last, (wide - last) as u64);
            let sizes = seq![first, many, (wide - last) as u64];
            lemma_joined(b, seq![front, new, tail], k, rows, sizes);
            assert([front, new, tail]@ =~= seq![front, new, tail]);
            assert([front, new, tail]@.map_values(|p: Val| b.m(p)) =~= seq![
                cut_by(k, rows, m_had, (0, k.first)),
            ] + new_by(k, rows, a.new, m_had));
        }
        b.concatenate(&[front, new, tail], 1)
    }
}

/// `n` numbers of each position from number `from` on, as a slice has them.
proof fn lemma_cut(k: RowPool, rows: u64, from: u64, n: u64)
    ensures
        sliced_from(2, 1, from) == seq![0u64, from],
        numbers_for(k, rows, k.wide).shape.update(1, n) == numbers_for(k, rows, n as int).shape,
{
    assert(sliced_from(2, 1, from) =~= seq![0u64, from]);
    assert(numbers_for(k, rows, k.wide).shape.update(1, n) =~= numbers_for(
        k,
        rows,
        n as int,
    ).shape);
}

/// Parts of a position one behind the other have a position's type.
proof fn lemma_joined(b: &ModuleBuilder, parts: Seq<Val>, k: RowPool, rows: u64, sizes: Seq<u64>)
    requires
        k.fits() && k.wide <= u64::MAX && 2 <= parts.len() <= 3 && sizes.len() == parts.len(),
        forall|j: int|
            0 <= j < parts.len() ==> b.type_of(#[trigger] parts[j]) == numbers_for(
                k,
                rows,
                sizes[j] as int,
            ),
        parts.len() == 2 ==> sizes[0] + sizes[1] == k.wide,
        parts.len() == 3 ==> sizes[0] + sizes[1] + sizes[2] == k.wide,
    ensures
        ({
            let tys = parts.map_values(|p: Val| b.type_of(p));
            &&& together(tys, 1) == k.wide
            &&& tys[0].shape.update(1, together(tys, 1) as u64) == numbers_for(
                k,
                rows,
                k.wide,
            ).shape
            &&& tys[0].element == k.t.element
        }),
{
    let tys = parts.map_values(|p: Val| b.type_of(p));
    reveal_with_fuel(together, 4);
    assert(tys[0] == b.type_of(parts[0]) && tys[1] == b.type_of(parts[1]));
    if parts.len() == 3 {
        assert(tys[2] == b.type_of(parts[2]));
        assert(tys.drop_last().last() == tys[1] && tys.drop_last().drop_last().last() == tys[0]);
    } else {
        assert(tys.last() == tys[1] && tys.drop_last().last() == tys[0]);
    }
    assert(tys[0].shape.update(1, together(tys, 1) as u64) =~= numbers_for(k, rows, k.wide).shape);
}

} // verus!
