//! **The rows of a step in groups that read the same places, and their results back**, by three
//! tables of the host: `group_start` `[G]`, the first row of each group; `alone` `[S]`, the rows
//! that are alone for their request; and `seat` `[rows]`, for each row the number of its group, or
//! `G` and the number of its place in `alone`. -1 stands where nothing is.
//!
//! **A row counts in a group only where its `seat` says so.** Behind a group's last row stand rows
//! of the next request, and an unused group has some rows too: they count nowhere there, read
//! nothing, and nobody reads what they get.
use super::refuse;
use crate::builder::{same_shape, ModuleBuilder};
use crate::emit::reads::held;
#[cfg(verus_keep_ghost)]
use crate::builder::together;
use crate::ir::{BinaryOperation, Element, Number, Order, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{block_groups::*, block_step::*, rows::typed_as};
use crate::why::EmitError;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// The tables, each i32.
#[derive(Clone, Copy, Debug)]
pub struct SeatLists {
    /// `[G]`.
    pub group_start: Val,
    /// `[S]`.
    pub alone: Val,
    /// `[rows]`.
    pub seat: Val,
}

impl SeatLists {
    /// What they are in the module.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn of(self, b: ModuleBuilder) -> SeatTables {
        SeatTables { start: b.m(self.group_start), alone: b.m(self.alone), seat: b.m(self.seat) }
    }

    /// How many groups, of `many` rows, and how many single rows they are for, of `rows`.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn sizes(self, b: ModuleBuilder, (rows, many): (u64, u64)) -> GroupSizes {
        GroupSizes {
            rows,
            groups: b.type_of(self.group_start).shape[0],
            many,
            singles: b.type_of(self.alone).shape[0],
        }
    }

    /// The module has them, as lists of i32, with a seat for each of `rows` rows.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn there(self, b: ModuleBuilder, rows: u64) -> bool {
        let z = self.sizes(b, (rows, 0));
        &&& b.wf() && b.has(self.group_start) && b.has(self.alone) && b.has(self.seat)
        &&& b.type_of(self.group_start) == z.list(z.groups) && b.type_of(self.alone) == z.list(
            z.singles,
        ) && b.type_of(self.seat) == z.list(rows)
    }

    /// More calls change none of this.
    pub(crate) proof fn lemma_still_there(
        self,
        (was, b): (ModuleBuilder, ModuleBuilder),
        (rows, many): (u64, u64),
    )
        requires
            self.there(was, rows) && b.grows(was),
        ensures
            self.there(b, rows) && self.of(b) == self.of(was),
            self.sizes(b, (rows, many)) == self.sizes(was, (rows, many)),
            self.sizes(b, (rows, 0)) == self.sizes(was, (rows, 0)),
    {
        broadcast use ModuleBuilder::lemma_keeps;

    }

    /// So they have the types that the proof takes.
    proof fn lemma_typed(self, b: ModuleBuilder, (rows, many): (u64, u64))
        requires
            self.there(b, rows),
        ensures
            tables_typed(self.sizes(b, (rows, many)), self.of(b)),
    {
        b.lemma_typed_as(self.group_start);
        b.lemma_typed_as(self.alone);
        b.lemma_typed_as(self.seat);
        reveal(typed_as);
        reveal(tables_typed);
    }
}

/// Rows as they stand in groups.
#[derive(Clone, Copy, Debug)]
pub struct Grouped {
    /// `[groups, rows of a group]`, i32: which row of the step stands there.
    pub row: Val,
    /// The same shape, truth values: whether it counts there.
    pub counts: Val,
}

impl Grouped {
    /// The rows as they are laid, by their values.
    pub(crate) open spec fn laid(self, b: ModuleBuilder) -> RowsLaid {
        let shape = b.type_of(self.row).shape;
        rows_laid((b.m(self.row), b.m(self.counts)), shape[0], shape[1])
    }

    /// The module has them, in groups.
    pub(crate) open spec fn there(self, b: ModuleBuilder) -> bool {
        let shape = b.type_of(self.row).shape;
        &&& b.has(self.row) && b.type_of(self.row) == laid_type(shape[0], shape[1])
        &&& b.has(self.counts) && b.type_of(self.counts) == (Ty { element: Element::Bool, shape })
    }
}

/// Row `group_start[g] + p` of the step at place `p` of group `g`, for groups of `many` rows of
/// `rows`.
///
/// # Errors
/// Tables that are no lists of i32.
pub fn in_groups(b: &mut ModuleBuilder, tables: SeatLists, rows: u64, many: u64) -> (r: Result<
    Grouped,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        tables.there(*old(b), rows) ==> (r matches Ok(g) ==> {
            let z = tables.sizes(*old(b), (rows, many));
            &&& final(b).has(g.row) && final(b).type_of(g.row) == laid_type(z.groups, many)
            &&& final(b).has(g.counts) && final(b).type_of(g.counts) == (Ty {
                element: Element::Bool,
                shape: seq![z.groups, many],
            })
            &&& laid_out(
                z,
                tables.of(*old(b)),
                (final(b).m(g.row), final(b).m(g.counts)),
                (0, z.groups, many),
            )
            &&& 0 < many ==> begin_with_their_first(z, tables.of(*old(b)), final(b).m(g.row))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let groups = slice_to_vec(b.shape(tables.group_start));
    if groups.len() != 1 || rows == 0 || rows > i32::MAX as u64 || many > i32::MAX as u64 {
        return refuse("no table of groups, or no rows");
    }
    if groups[0] > i32::MAX as u64 || rows + many > i32::MAX as u64 {
        return refuse("a row and its place in a group are more than an i32 counts");
    }
    let ghost was = *b;
    let last = rows as i64 - 1;
    let laid = [groups[0], many];
    let first = held(b, tables.group_start, 0, last)?;
    let first = b.broadcast(first, &laid, &[0])?;
    let place = b.iota(Element::I32, &laid, 1)?;
    let row = b.binary(BinaryOperation::Add, first, place)?;
    let row = held(b, row, 0, last)?;
    let own = b.iota(Element::I32, &laid, 0)?;
    let counts = seats_are(b, tables.seat, rows, row, own)?;
    proof {
        if tables.there(was, rows) {
            let (z, x) = (tables.sizes(was, (rows, many)), tables.of(was));
            assert(laid@ =~= laid_type(z.groups, many).shape);
            assert([0usize]@ =~= seq![0usize]);
            tables.lemma_typed(was, (rows, many));
            assert(b.m(row) == rows_of_groups(z, x.start));
            lemma_groups_laid(z, x);
            if 0 < many {
                lemma_groups_begin(z, x);
            }
        }
    }
    Ok(Grouped { row, counts })
}

/// Row `alone[x]` as the only one of group `x`.
///
/// # Errors
/// Tables that are no lists of i32.
pub fn alone(b: &mut ModuleBuilder, tables: SeatLists, rows: u64) -> (r: Result<Grouped, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        tables.there(*old(b), rows) ==> (r matches Ok(g) ==> {
            let singles = tables.sizes(*old(b), (rows, 0)).singles;
            &&& final(b).has(g.row) && final(b).type_of(g.row) == laid_type(singles, 1)
            &&& final(b).has(g.counts) && final(b).type_of(g.counts) == (Ty {
                element: Element::Bool,
                shape: seq![singles, 1],
            })
            &&& forall|many: u64|
                #![trigger tables.sizes(*old(b), (rows, many))]
                {
                    let z = tables.sizes(*old(b), (rows, many));
                    laid_out(
                        z,
                        tables.of(*old(b)),
                        (final(b).m(g.row), final(b).m(g.counts)),
                        (z.groups as int, singles, 1),
                    )
                }
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (groups, singles) = (
        slice_to_vec(b.shape(tables.group_start)),
        slice_to_vec(b.shape(tables.alone)),
    );
    if groups.len() != 1 || singles.len() != 1 || rows == 0 || rows > i32::MAX as u64 || groups[0]
        > i32::MAX as u64 {
        return refuse("no tables of groups and single rows, or no rows");
    }
    if singles[0] > i32::MAX as u64 - groups[0] {
        return refuse("more seats than an i32 counts");
    }
    let ghost was = *b;
    let laid = [singles[0], 1];
    let row = b.reshape(tables.alone, &laid)?;
    let row = held(b, row, 0, rows as i64 - 1)?;
    let own = b.iota(Element::I32, &laid, 0)?;
    let behind = b.constant(Number::Int(groups[0] as i64), Element::I32, &laid)?;
    let own = b.binary(BinaryOperation::Add, own, behind)?;
    let counts = seats_are(b, tables.seat, rows, row, own)?;
    proof {
        if tables.there(was, rows) {
            let x = tables.of(was);
            assert(laid@ =~= laid_type(singles[0], 1).shape);
            assert forall|many: u64|
                #![trigger tables.sizes(was, (rows, many))]
                {
                    let z = tables.sizes(was, (rows, many));
                    laid_out(z, x, (b.m(row), b.m(counts)), (z.groups as int, singles[0], 1))
                } by {
                let z = tables.sizes(was, (rows, many));
                tables.lemma_typed(was, (rows, many));
                assert(b.m(row) == rows_of_singles(z, x.alone));
                assert(b.m(own) == seats_of_singles(z));
                lemma_singles_laid(z, x);
            }
        }
    }
    Ok(Grouped { row, counts })
}

/// Whether the seat of each `row` is `own`.
fn seats_are(b: &mut ModuleBuilder, seat: Val, rows: u64, row: Val, own: Val) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(row) && old(b).has(own) && old(b).type_of(seat) == (Ty {
            element: Element::I32,
            shape: seq![rows],
        }) && old(b).type_of(row).element is I32 ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            Ty { element: Element::Bool, shape: old(b).type_of(row).shape },
            seat_is(old(b).m(seat), old(b).m(row), old(b).m(own), old(b).type_of(row)),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !same_shape(b.shape(seat), &[rows]) {
        return refuse("not one seat for each row");
    }
    let ghost was = *b;
    let taken = b.take_rows(seat, row)?;
    proof {
        if was.wf() && was.type_of(seat).shape == seq![rows] {
            let shape = was.type_of(row).shape;
            assert(shape + was.type_of(seat).shape.skip(1) =~= shape);
        }
    }
    b.compare(Order::Eq, taken, own)
}

/// Where each row's numbers lie among those of all groups and of the single rows.
fn places_back(b: &mut ModuleBuilder, tables: SeatLists, (rows, many): (u64, u64)) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        tables.there(*old(b), rows) && tables.sizes(*old(b), (rows, many)).fit() ==> (r matches Ok(
            v,
        ) ==> {
            let z = tables.sizes(*old(b), (rows, many));
            &&& final(b).has(v) && final(b).type_of(v) == z.list(rows)
            &&& final(b).m(v) == places_of_rows(z, tables.of(*old(b)))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let groups = slice_to_vec(b.shape(tables.group_start));
    if groups.len() != 1 || groups[0] == 0 || groups[0] > i32::MAX as u64 || many
        > i32::MAX as u64 {
        return refuse("no table of groups");
    }
    let Some(all) = groups[0].checked_mul(many) else {
        return refuse("more rows in groups than there are numbers");
    };
    let count = groups[0] as i64;
    let ghost was = *b;
    // Row `t` of group `g` stands at `g * many + t - group_start[g]`, the single row `x` behind all
    // groups.
    let group = held(b, tables.seat, 0, count - 1)?;
    let first = b.take_rows(tables.group_start, group)?;
    let own = b.iota(Element::I32, &[rows], 0)?;
    let place = b.binary(BinaryOperation::Subtract, own, first)?;
    let wide = b.constant(Number::Int(many as i64), Element::I32, &[rows])?;
    let before = b.binary(BinaryOperation::Multiply, group, wide)?;
    let in_group = b.binary(BinaryOperation::Add, before, place)?;
    let less = b.constant(Number::Int(count), Element::I32, &[rows])?;
    let lone = b.binary(BinaryOperation::Subtract, tables.seat, less)?;
    let behind = b.constant(Number::Int(all as i64), Element::I32, &[rows])?;
    let as_single = b.binary(BinaryOperation::Add, behind, lone)?;
    let is_grouped = b.compare(Order::Lt, tables.seat, less)?;
    let at = b.select(is_grouped, in_group, as_single)?;
    proof {
        if tables.there(was, rows) && tables.sizes(was, (rows, many)).fit() {
            let (z, x) = (tables.sizes(was, (rows, many)), tables.of(was));
            assert([rows]@ =~= z.list(rows).shape);
            assert(z.list(rows).shape + was.type_of(tables.group_start).shape.skip(1) =~= z.list(
                rows,
            ).shape);
            assert(b.m(at) == places_of_rows(z, x));
        }
    }
    Ok(at)
}

/// The results of the step's rows, `[rows, length]`, out of those of the groups, `[G * many,
/// length]`, and of the single rows, `[S, length]`. A dead row gets some row's.
///
/// # Errors
/// Shapes that do not fit.
pub fn back(
    b: &mut ModuleBuilder,
    tables: SeatLists,
    of_groups: Val,
    of_singles: Val,
    many: u64,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        forall|rows: u64| #[trigger]
            tables.there(*old(b), rows) ==> (r matches Ok(v) ==> {
                let of = old(b).type_of(of_groups);
                &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                    element: of.element,
                    shape: of.shape.update(0, rows),
                })
                &&& rows_back(
                    tables.sizes(*old(b), (rows, many)),
                    tables.of(*old(b)),
                    (old(b).m(of_groups), old(b).m(of_singles)),
                    final(b).m(v),
                )
            }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (groups, singles, seats) = (
        slice_to_vec(b.shape(tables.group_start)),
        slice_to_vec(b.shape(tables.alone)),
        slice_to_vec(b.shape(tables.seat)),
    );
    if groups.len() != 1 || singles.len() != 1 || seats.len() != 1 || groups[0] == 0 {
        return refuse("no tables of groups, single rows and seats");
    }
    let (of_all, of_each) = (slice_to_vec(b.shape(of_groups)), slice_to_vec(b.shape(of_singles)));
    if !b.knows(of_groups) || !b.knows(of_singles) || of_all.is_empty() || of_each.is_empty()
        || of_each[0] != singles[0] {
        return refuse("not a result for each single row");
    }
    let all = match groups[0].checked_mul(many) {
        Some(all) => all,
        None => return refuse("more rows in groups than there are numbers"),
    };
    if of_all[0] != all || all > i32::MAX as u64 || groups[0] > i32::MAX as u64 || many
        > i32::MAX as u64 || seats[0] > i32::MAX as u64 {
        return refuse("not a result for each row of the groups");
    }
    let rows = seats[0];
    if rows == 0 || rows > i32::MAX as u64 - many || singles[0] > i32::MAX as u64 - all {
        return refuse("no rows, or more results than an i32 counts");
    }
    let ghost was = *b;
    let at = places_back(b, tables, (rows, many))?;
    let ghost laid = *b;
    let parts = [of_groups, of_singles];
    let results = b.concatenate(&parts, 0)?;
    let ghost whole = b.type_of(results);
    let made = b.take_rows(results, at)?;
    proof {
        if tables.there(was, rows) {
            let (z, x) = (tables.sizes(was, (rows, many)), tables.of(was));
            let tys = parts@.map_values(|p: Val| laid.type_of(p));
            let of = (was.m(of_groups), was.m(of_singles));
            tables.lemma_typed(was, (rows, many));
            assert(laid.has(parts@[0]) && laid.has(parts@[1]));
            assert(tys =~= seq![was.type_of(of_groups), was.type_of(of_singles)]);
            assert(together(tys, 0) == all + singles[0]) by {
                reveal_with_fuel(together, 3);
                assert(tys.drop_last() =~= seq![was.type_of(of_groups)]);
                assert(seq![was.type_of(of_groups)].drop_last() =~= Seq::<Ty>::empty());
            }
            assert(parts@.map_values(|p: Val| laid.m(p)) =~= seq![of.0, of.1]);
            was.lemma_typed_as(of_groups);
            was.lemma_typed_as(of_singles);
            assert(z.list(rows).shape + whole.shape.skip(1) =~= was.type_of(of_groups).shape.update(
                0,
                rows,
            ));
            assert forall|w: RunStart| (#[trigger] (of.0)(w)).ty == was.type_of(of_groups) by {
                reveal(typed_as);
            }
            assert forall|w: RunStart| (#[trigger] (of.1)(w)).ty == was.type_of(of_singles) by {
                reveal(typed_as);
            }
            lemma_back(z, x, of, (whole, b.type_of(made)));
        }
        assert forall|rows2: u64| #[trigger] tables.there(was, rows2) implies rows2 == rows by {
            assert(was.type_of(tables.seat).shape == seq![rows2]);
            assert(seq![rows2][0] == rows2);
        }
    }
    Ok(made)
}

} // verus!
