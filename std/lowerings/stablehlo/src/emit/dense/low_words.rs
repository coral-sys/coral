//! A look-up in a table of 64-bit numbers that lies as pairs of 32-bit words, the low word first.
use super::super::OperatorInput;
use super::{moves::lookup, refuse};
use crate::builder::{same_shape, ModuleBuilder};
use crate::checked::note::LoweringNote;
use crate::ir::{Element, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::proofs::{lookup::*, low_words::*, rows::*};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_is_associative;
use vstd::prelude::*;

verus! {

/// `coral/lookup`, words places, entries and width, in a table `[entries, 2 * width]` of i32 whose
/// pairs are the contract's numbers of 64 bits (`low_words`): the rows that the numbers name are
/// taken first, and of them the low word of each pair. So no step has a number of 64 bits, and none
/// goes over the whole table. The result is i32.
pub(crate) fn lookup_in_words(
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
    let (Some(twice), Some(length)) = (width.checked_mul(2), places.checked_mul(width)) else {
        return refuse("lookup", "more elements than a 64-bit number counts");
    };
    if length.checked_mul(2).is_none() {
        return refuse("lookup", "more elements than a 64-bit number counts");
    }
    if !matches!(b.element(numbers), Element::I32 | Element::I64) || !same_shape(
        b.shape(numbers),
        &[rows, places],
    ) {
        return refuse("lookup", "numbers of another shape than the words say");
    }
    if !matches!(b.element(table), Element::I32) || !same_shape(b.shape(table), &[entries, twice]) {
        return refuse("lookup", "a table in words that is no array of i32 of twice the width");
    }
    let words = [places, entries, twice];
    let inputs = [OperatorInput::Rows(numbers), OperatorInput::Flat(table)];
    let found = lookup(b, &words, rows, &inputs)?;
    let ghost m_found = b.m(found);
    let ghost of_found = b.type_of(found);
    proof {
        b.lemma_typed_as(found);
    }
    let pairs = b.reshape(found, &[rows, length, 2])?;
    let low = b.slice(pairs, 2, 0, 1)?;
    let value = b.reshape(low, &[rows, length])?;
    let note = LoweringNote::LookedUpInWords {
        places,
        entries,
        width,
        rows,
        numbers,
        table,
        alike: false,
        value,
    };
    proof {
        let s = LookupSizes { rows, places, entries, width };
        let to = was.type_of(numbers);
        let i32s = Element::I32;
        assert([rows, places]@ =~= seq![rows, places]);
        assert([entries, twice]@ =~= seq![entries, twice]);
        assert([rows, length, 2u64]@ =~= seq![rows, length, 2u64]);
        assert([rows, length]@ =~= seq![rows, length]);
        assert(inputs@[0].val() == numbers && inputs@[1].val() == table);
        lemma_mul_is_associative(places as int, width as int, 2);
        assert(of_found == (Ty { element: i32s, shape: seq![rows, (2 * length) as u64] }));
        assert(seq![rows, length, 2u64].update(2, 1u64) =~= seq![rows, length, 1u64]);
        assert(of_found.shape.len() != seq![rows, length, 2u64].len());
        assert(seq![rows, length, 1u64].len() != seq![rows, length].len());
        assert(b.m(value) == low_of(m_found, i32s, rows, length));
        was.lemma_typed_as(numbers);
        was.lemma_typed_as(table);
        assert(was.type_of(table) == (Ty { element: i32s, shape: seq![entries, twice] }));
        let v = LowValues { numbers: was.m(numbers), table: was.m(table), found: m_found };
        lemma_lookup_in_words(v, s, (twice, length), to);
        lemma_takes_low_words(v, s, (twice, length));
        assert(b.m(numbers) == was.m(numbers) && b.m(table) == was.m(table));
        reveal(LoweringNote::holds);
    }
    b.note(note);
    Ok(value)
}

} // verus!
