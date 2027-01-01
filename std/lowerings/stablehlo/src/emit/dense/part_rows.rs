//! A lookup in the chip's own run of a table's rows.
use super::super::OperatorInput;
use super::{moves::lookup, refuse};
use crate::builder::{same_shape, ModuleBuilder};
use crate::checked::note::LoweringNote;
use crate::ir::{is_float, BinaryOperation, Element, Number, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::proofs::{lookup::*, norm::rows_of, part_rows::*};
use crate::why::EmitError;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// The most rows of a whole table: no difference of a row's number and a chip's first row runs
/// over an i32.
const MOST_ROWS: u64 = 0x4000_0000;

/// Row numbers of a table that is cut into `parts` runs of `own` rows, one a chip, counted from the
/// first row of the chip's run: a number of another run's row is none of `0..own`.
pub(crate) fn from_the_part(b: &mut ModuleBuilder, numbers: Val, own: u64, parts: u64) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(numbers) && old(b).on() == parts ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == old(b).type_of(numbers)
            &&& is_from_part(final(b).m(v), old(b).m(numbers), own as int, parts as int)
            &&& all_from_part(final(b).m(v), old(b).m(numbers), own as int, parts as int)
            &&& own * parts <= 0x4000_0000
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let element = b.element(numbers);
    let shape = slice_to_vec(b.shape(numbers));
    let few = match own.checked_mul(parts) {
        Some(all) => all <= MOST_ROWS && own <= MOST_ROWS && parts <= MOST_ROWS,
        None => false,
    };
    if !matches!(element, Element::I32 | Element::I64) || !few {
        return refuse("lookup", "row numbers that are no i32 or i64, or more than 2^30 rows");
    }
    let part = b.part_index(parts)?;
    let part = b.convert(part, element)?;
    let ghost m_part = b.m(part);
    let part = b.broadcast(part, &shape, &[])?;
    let each = b.constant(Number::Int(own as i64), element, &shape)?;
    let first = b.binary(BinaryOperation::Multiply, part, each)?;
    let r = b.binary(BinaryOperation::Subtract, numbers, first);
    proof {
        if r is Ok && was.wf() && was.has(numbers) && was.on() == parts {
            let to = was.type_of(numbers);
            vstd::arithmetic::div_mod::lemma_div_by_self(parts as int);
            let none: [usize; 0] = [];
            assert(none@ =~= Seq::<usize>::empty());
            assert(b.m(r->Ok_0) == from_part(was.m(numbers), to, own, m_part));
            lemma_from_part(was.m(numbers), to, own, parts, m_part);
            lemma_all_from_part(was.m(numbers), to, own, parts, m_part);
        }
    }
    r
}

/// `coral/lookup-rows` on every chip, words places, entries, width and the chip's first row: chip
/// `c` has the rows from `c * entries` on of a table, `[entries, width]`. At each number of a row
/// that names one of them stands that row, and zeros at every other.
pub(crate) fn lookup_in_part(
    b: &mut ModuleBuilder,
    [places, entries, width]: [u64; 3],
    rows: u64,
    (numbers, table): (Val, Val),
) -> (r: Result<Val, EmitError>)
    ensures
        final(b).grows(*old(b)),
        r matches Ok(v) ==> final(b).has(v),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let ghost was = *b;
    if !b.knows(numbers) || !b.knows(table) {
        return refuse("lookup", "the module has no such value");
    }
    if is_float(b.element(numbers)) || !same_shape(b.shape(numbers), &[rows, places])
        || !same_shape(b.shape(table), &[entries, width]) {
        return refuse("lookup", "numbers or a table of another shape than the words say");
    }
    // The length of a result's row: `lookup` refuses one that a u64 does not count, but does not
    // promise that it does.

    if places.checked_mul(width).is_none() {
        return refuse("lookup", "more elements than a 64-bit number counts");
    }
    let chips = b.chips();
    let own = from_the_part(b, numbers, entries, chips)?;
    let ghost mid = *b;
    let words = [places, entries, width];
    let inputs = [OperatorInput::Rows(own), OperatorInput::Flat(table)];
    let value = lookup(b, &words, rows, &inputs)?;
    let note = LoweringNote::LookedUpInPart { places, entries, width, rows, numbers, table, value };
    proof {
        reveal(LoweringNote::holds);
        let s = LookupSizes { rows, places, entries, width };
        assert([rows, places]@ =~= seq![rows, places]);
        assert([entries, width]@ =~= seq![entries, width]);
        assert(inputs@[0].val() == own && inputs@[1].val() == table);
        assert(mid.m(table) == was.m(table) && mid.type_of(table) == was.type_of(table));
        lemma_in_part(b.m(value), mid.m(own), was.m(numbers), was.m(table), s, chips as int);
        assert(b.m(numbers) == was.m(numbers) && b.m(table) == was.m(table));
        assert(b.type_of(value).shape =~= rows_of(rows, places, width));
    }
    b.note(note);
    Ok(value)
}

} // verus!
