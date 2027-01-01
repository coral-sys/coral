//! Which part of an array a view of rows reads or stores: item by item one row or a run of columns
//! of one, the same numbers for all items, or the row that an index word names.
use super::sums::equal_sums;
use super::view::{number, sum, sum_form, Not, Seen};
#[cfg(verus_keep_ghost)]
use crate::meaning::wire::*;
use coral_plan_schema::data::{AffineWire, CellWire, LinearWire, VarWire, ViewWire, WordKindWire};
use coral_plan_schema::ids::BufferIxWire;
#[cfg(verus_keep_ghost)]
use picked::reads_picked;
#[cfg(verus_keep_ghost)]
use rows::{counts_items, lemma_one_item, reads_columns};
use vstd::prelude::*;

pub(crate) mod picked;
pub(crate) mod rows;

verus! {

/// A run of columns of an array that is read as rows of `width` numbers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Columns {
    /// Numbers of a whole row.
    pub width: u64,
    /// The row of item 0.
    pub row: u64,
    /// The first column.
    pub first: u64,
    /// How many.
    pub count: u64,
}

/// One index word an item: number `column` of row `t` of a table with `width` words a row.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Index {
    /// The table.
    pub table: BufferIxWire,
    /// The type of its words.
    pub kind: WordKindWire,
    /// Words of a row; `None` where there is one item, and the table is one row.
    pub width: Option<u64>,
    /// The word.
    pub column: u64,
}

/// Where the numbers of each item stand.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum Stands {
    /// Item `t`'s in row `row + t`.
    Rows(Columns),
    /// The same for every item: `count` numbers from number `first` on.
    Shared {
        /// The first number.
        first: u64,
        /// How many.
        count: u64,
    },
    /// Item `t`'s in the row that its index word names, which is one of the first `below`.
    Picked {
        /// The columns; its `row` is 0.
        columns: Columns,
        /// The word.
        index: Index,
        /// How many rows a word may name.
        below: LinearWire,
    },
}

/// The first bytes, in their buffers, of the arrays that a view is of.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Starts {
    /// Of the array that its numbers are in.
    pub array: i64,
    /// Of the table that its index words are in, if it has any.
    pub table: i64,
}

/// Arrays that begin their buffers.
pub(crate) const AT_THE_FIRST_BYTE: Starts = Starts { array: 0, table: 0 };

/// **What `stands` says is so of the view**: where it has its numbers, by [`rows`] and [`picked`].
pub(crate) open spec fn is_so(v: ViewWire, items: LinearWire, starts: Starts, s: Stands) -> bool {
    let view = read_view(v);
    counts_items(view, read_linear(items)) && match s {
        Stands::Rows(c) => reads_columns(view, c, false, starts.array as int),
        Stands::Shared { first, count } => reads_columns(
            view,
            Columns { width: 0, row: 0, first, count },
            true,
            starts.array as int,
        ),
        Stands::Picked { columns, index, below } => reads_picked(
            view,
            columns,
            index,
            read_linear(below),
            starts,
        ),
    }
}

/// Where the numbers of a view of `items` items stand, in arrays that begin there.
pub(crate) fn stands(v: &ViewWire, items: &LinearWire, starts: Starts) -> (r: Result<Stands, Not>)
    ensures
        r matches Ok(s) ==> is_so(*v, *items, starts, s),
{
    if v.cells.len() == 1 && !v.cells[0].offset.words.is_empty() {
        picked::picked_rows(v, items, starts)
    } else {
        rows::rows_or_shared(v, items, starts.array)
    }
}

/// The two cells are one, neither with an index word.
pub(crate) fn same_cell(a: &CellWire, b: &CellWire) -> (r: bool)
    ensures
        r ==> read_cell(*a) == read_cell(*b),
{
    let same = a.buffer.0 == b.buffer.0 && a.width == b.width && a.offset.words.is_empty()
        && b.offset.words.is_empty() && equal_sums(&a.offset.linear, &b.offset.linear);
    proof {
        if same {
            assert(read_affine(a.offset).words =~= read_affine(b.offset).words);
        }
    }
    same
}

/// The columns that a stored view names, of an array of `total` numbers: one row where there is one
/// item. What a launch says that it writes is no more than the cell.
pub(crate) fn stored(v: &ViewWire, items: &LinearWire, total: u64, starts: Starts) -> (r: Result<
    Columns,
    Not,
>)
    ensures
        r matches Ok(c) ==> {
            let view = read_view(*v);
            &&& counts_items(view, read_linear(*items)) && reads_columns(
                view,
                c,
                false,
                starts.array as int,
            )
            &&& view.write_units.len() == 0 || view.write_units == view.cells
        },
{
    let at = stands(v, items, starts)?;
    let units = v.write_units.len();
    if units > 1 || v.cells.len() != 1 || (units == 1 && !same_cell(
        &v.write_units[0],
        &v.cells[0],
    )) {
        return Err("a store of more than its cell");
    }
    proof {
        reveal(read_view);
        assert(units == 1 ==> read_view(*v).write_units =~= read_view(*v).cells);
    }
    match at {
        Stands::Rows(at) => Ok(at),
        Stands::Shared { first, count } => {
            if !rows::is_always(items, 1) {
                return Err("every item stores in one place");
            }
            proof {
                lemma_one_item(
                    *v,
                    *items,
                    Columns { width: 0, row: 0, first, count },
                    total,
                    starts.array as int,
                );
            }
            Ok(Columns { width: total, row: 0, first, count })
        },
        Stands::Picked { .. } => Err("a store at the row that an index word names"),
    }
}

} // verus!
/// What a sum adds for each item, and that it depends on nothing else.
fn an_item(l: &LinearWire) -> Result<i64, Not> {
    match l.terms[..] {
        [] => Ok(0),
        [(n, VarWire::Dim(0))] => Ok(n),
        _ => Err("an offset by something other than the item and the element"),
    }
}

/// The word of each item that says whether the item reads the port at all: it is the number of the
/// port's members, 1 or 0. The view says so too, by a condition that is taken out of it here: what
/// is left is the view of the items that read.
pub(crate) fn only_where(v: &mut Seen, members: &AffineWire) -> Result<Index, Not> {
    let other = "a number of members that is not one word of each item";
    let form = sum_form(members, &[])?;
    let [(1, word)] = &form.words[..] else {
        return Err(other);
    };
    let width = u64::try_from(an_item(&word.index)?).map_err(|_| other)?;
    let column = u64::try_from(word.index.constant).map_err(|_| other)?;
    if number(&form.linear) != Some(0) || column >= width {
        return Err(other);
    }
    let reads = sum_form(&sum(-1, &[], &[(1, word.clone())]), &[])?;
    let at = v.guards.iter().position(|g| *g == reads);
    let at = at.ok_or("a view that does not say which items read it")?;
    v.guards.remove(at);
    Ok(Index {
        table: word.buffer,
        kind: word.kind,
        width: Some(width),
        column,
    })
}

/// Takes out of a view of picks the condition that the number of the pick is below `all`, where the
/// view has it: as many as the array has, so it says nothing of which one is read. A plan has it
/// for its own check, in which no pick may have been made yet.
pub(crate) fn below_all(v: &mut Seen, all: u64) -> Result<(), Not> {
    let [(_, word)] = &v.offset.words[..] else {
        return Ok(());
    };
    let last = i64::try_from(all).map_err(|_| "more picks than 64 bits count")? - 1;
    let below = sum_form(&sum(last, &[], &[(-1, word.clone())]), &[])?;
    if let Some(at) = v.guards.iter().position(|g| *g == below) {
        v.guards.remove(at);
    }
    Ok(())
}
