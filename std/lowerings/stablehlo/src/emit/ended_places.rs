//! Where the entries of closed blocks go: for each row that the host's list names, the block of the
//! store that it ends by its slot. An entry of the list that names no row has no place, and neither
//! has a row that ends no block.
use crate::builder::{same_element, ModuleBuilder};
use crate::checked::{ended_places::EndedPlacesNote, note::LoweringNote};
use crate::ir::{BinaryOperation, Element, Number, Order, Val};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use crate::{
    ir::Ty,
    proofs::{listed_places::*, row_store_ends::*},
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
    Err(EmitError::Shape { at: "ended-places", why })
}

/// The slots of the rows that `which` names, `[entries]` in i32, by those of all rows, `slots`;
/// -1 for an entry below 0.
///
/// # Errors
/// Slots or a list that are no whole numbers, one a row.
fn named_slots(b: &mut ModuleBuilder, slots: Val, which: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let t = Ty {
                element: old(b).type_of(slots).element,
                shape: old(b).type_of(which).shape,
            };
            &&& final(b).has_as(v, t, listed_by((old(b).m(slots), old(b).m(which)), t))
            &&& old(b).type_of(slots).shape.len() == 1 && old(b).type_of(slots).shape[0] > 0
            &&& old(b).type_of(which).element is I32 && t.shape.len() == 1
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let ghost was = *b;
    if !b.knows(slots) || !b.knows(which) {
        return refuse("a value that the module does not have");
    }
    if b.shape(slots).len() != 1 || b.shape(which).len() != 1 || !same_element(
        b.element(which),
        Element::I32,
    ) {
        return refuse("no list of slots, or no list of rows in i32");
    }
    let shape = slice_to_vec(b.shape(which));
    let taken = b.take_rows(slots, which)?;
    let none = b.constant(Number::Int(0), Element::I32, &shape)?;
    let is_row = b.compare(Order::Ge, which, none)?;
    let nowhere = b.constant(Number::Int(-1), b.element(slots), &shape)?;
    let v = b.select(is_row, taken, nowhere)?;
    proof {
        if was.wf() {
            let (ts, tw) = (was.type_of(slots), was.type_of(which));
            assert(shape@ == tw.shape && tw.shape + ts.shape.skip(1) =~= tw.shape);
            assert(tw == (Ty { element: Element::I32, shape: tw.shape }));
        }
    }
    Ok(v)
}

/// The blocks of `block` positions that rows with these places among positions end, `[rows]`, or
/// -1. Block `e` is of the positions from `block * e` on, so the row at the last of them ends it.
fn blocks_ended(b: &mut ModuleBuilder, slots: Val, block: u64) -> (r: Result<Val, EmitError>)
    requires
        0 < block <= i32::MAX,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let t = old(b).type_of(slots);
            final(b).has_as(v, t, ended_by(old(b).m(slots), t, block as i64))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let ghost was = *b;
    if !b.knows(slots) {
        return refuse("a value that the module does not have");
    }
    let (element, rows) = (b.element(slots), slice_to_vec(b.shape(slots)));
    let one = b.constant(Number::Int(1), element, &rows)?;
    let by = b.constant(Number::Int(block as i64), element, &rows)?;
    let behind = b.binary(BinaryOperation::Add, slots, one)?;
    let ended = b.binary(BinaryOperation::Divide, behind, by)?;
    let back = b.binary(BinaryOperation::Multiply, ended, by)?;
    let ends = b.compare(Order::Eq, back, behind)?;
    let nothing = b.constant(Number::Int(0), element, &rows)?;
    let there = b.compare(Order::Gt, ended, nothing)?;
    let ends = b.binary(BinaryOperation::And, ends, there)?;
    let entry = b.binary(BinaryOperation::Subtract, ended, one)?;
    let nowhere = b.constant(Number::Int(-1), element, &rows)?;
    let v = b.select(ends, entry, nowhere)?;
    proof {
        if was.wf() {
            let t = was.type_of(slots);
            assert(t == (Ty { element, shape: rows@ }));
        }
    }
    Ok(v)
}

/// **For each entry of the host's list `which` the block that the row ends**, by the rows' slots,
/// and below 0 for none (`ended_places_by`). The note says so.
///
/// # Errors
/// Slots or a list that are no whole numbers, one a row, or blocks of no position.
pub fn ended_places(b: &mut ModuleBuilder, slots: Val, which: Val, block: u64) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let t = Ty {
                element: old(b).type_of(slots).element,
                shape: old(b).type_of(which).shape,
            };
            &&& old(b).has(slots) && old(b).has(which) && 0 < block <= i32::MAX
            &&& final(b).has_as(
                v,
                t,
                ended_places_by((old(b).m(slots), old(b).m(which)), t, block as i64),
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
    if !b.knows(slots) || !b.knows(which) {
        return refuse("a value that the module does not have");
    }
    if !matches!(b.element(slots), Element::I32 | Element::I64) || block == 0 || block
        > i32::MAX as u64 {
        return refuse("slots that are no whole numbers, or blocks of no position");
    }
    let named = named_slots(b, slots, which)?;
    let value = blocks_ended(b, named, block)?;
    let note = EndedPlacesNote { slots, which, block, value };
    proof {
        b.lemma_keeps(was, slots);
        b.lemma_keeps(was, which);
        reveal(LoweringNote::holds);
        reveal(EndedPlacesNote::holds);
    }
    b.note(LoweringNote::EndedPlaces(note));
    Ok(value)
}

} // verus!
