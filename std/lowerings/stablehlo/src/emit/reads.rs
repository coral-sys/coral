//! **The rows that were kept of a request's last positions, read by plain operations**:
//! DeepSeek-V4's raw rows, its coded rows and the entries of its closed blocks, for the operators
//! that work them out themselves.
//!
//! A pool is the list of its positions, `wide` whole numbers each, as `rows::keep_rows` stores
//! them: position `p` of a request lies at line `list[p / page] * page + p % page`. The pool read
//! is the value behind the step's own store, so the step's rows are among the positions.
//!
//! **Where a pool gives a request's oldest pages back**, all positions here are counted from the
//! first page that is left, as its list is: `lens` is then the contract's table of the positions on
//! the pages left, and not the request's length.
//!
//! **A pool is fetched from in the shape that it has**, and what was fetched is cut into positions:
//! where two of them share a line of the array, the pool in another shape is another layout on a
//! chip, and that a second copy of it.
//!
//! There are two forms, and both say of each place whether it is read. **Of a place that is not,
//! nothing is said**: another row's numbers may stand there, and whoever takes them has to ask.
//! - By places ([`last_places`]): one position a piece, the oldest first and the row itself last.
//!   For few rows, such as those that close a block.
//! - By whole pages ([`pages_in_reach`], [`entries_in_reach`]): a chip takes as long for one
//!   position as for a page, so rows of one request read their pages together.
use crate::builder::{count, same_element, same_shape, ModuleBuilder};
#[cfg(verus_keep_ghost)]
use crate::builder::sliced_from;
use crate::checked::{last_rows::LastRowsNote, note::LoweringNote};
use crate::ir::{is_float, BinaryOperation, Element, Fold, Number, Order, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, ops::volume, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    first_entries::*, first_entries_text::*, last_pages::*, last_pages_text::*, last_rows::*,
    last_rows_text::*, norm::lemma_one_line_left, rows_stand::*,
};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod,
    mul::{
        lemma_mul_basics, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
        lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

#[cfg(test)]
mod tests;

verus! {

/// More rows of a group, positions of a page or pages than any step has.
const MOST: u64 = 0x10_0000;

fn refuse<T>(why: &'static str) -> (r: Result<T, EmitError>)
    ensures
        r is Err,
{
    Err(EmitError::Shape { at: "kept rows", why })
}

/// The step's tables of its requests, each i32.
#[derive(Clone, Copy, Debug)]
pub struct Requests {
    /// `[Q + 1]`: the rows of request `r` are `starts[r] .. starts[r + 1]`.
    pub starts: Val,
    /// `[Q]`: how many positions request `r` has behind the step, on the pages that it still has.
    pub lens: Val,
    /// `[Q, L]`: the pages of request `r` in the order of its positions, those that it still has.
    pub lists: Val,
}

/// Where rows of the step stand, each i32 and of the shape of the rows.
#[derive(Clone, Copy, Debug)]
pub struct Stand {
    /// The number of its request.
    pub request: Val,
    /// Its position in that request.
    pub own: Val,
}

/// What [`held`] makes of the numbers `x`.
pub(crate) open spec fn held_by(x: HloMeaning, (least, most): (i64, i64), to: Ty) -> HloMeaning {
    let c = |n: i64| means::constant(Number::Int(n), to);
    means::binary(
        BinaryOperation::Maximum,
        means::binary(BinaryOperation::Minimum, x, c(most), to),
        c(least),
        to,
    )
}

/// `x` and the same number at each place.
fn with(b: &mut ModuleBuilder, op: BinaryOperation, x: Val, number: i64) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> old(b).has(x) && final(b).has_as(
            v,
            old(b).type_of(x),
            with_number(op, old(b).m(x), number, old(b).type_of(x)),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(x) {
        return refuse("no value of the module");
    }
    let shape = slice_to_vec(b.shape(x));
    assert(shape@ =~= b.type_of(x).shape);
    let element = b.element(x);
    let number = b.constant(Number::Int(number), element, &shape)?;
    b.binary(op, x, number)
}

/// The whole numbers `x`, each above `most` as `most` and each below `least` as `least`: the very
/// lines that the text has for a clamp ([`ModuleBuilder::clamp`]), as steps of their own. A clamp
/// gives a number whatever `x` is, and for that its result may have one reader alone; what is read
/// here has more, and `x` is known.
pub(crate) fn held(b: &mut ModuleBuilder, x: Val, least: i64, most: i64) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let to = old(b).type_of(x);
            old(b).has(x) && final(b).has_as(v, to, held_by(old(b).m(x), (least, most), to))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let below = with(b, BinaryOperation::Minimum, x, most)?;
    with(b, BinaryOperation::Maximum, below, least)
}

/// Where each of the step's `rows` rows stands. Of a row behind the last request nothing is said.
///
/// # Errors
/// Tables that do not fit each other.
pub fn stand(b: &mut ModuleBuilder, of: Requests, rows: u64) -> (r: Result<Stand, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(at) ==> {
            let requests = old(b).type_of(of.lens).shape[0];
            &&& old(b).has(of.starts) && old(b).has(of.lens) && old(b).type_of(of.lens)
                == line_of_i32(requests) && requests < i32::MAX && rows <= i32::MAX
            &&& old(b).type_of(of.starts) == line_of_i32((requests + 1) as u64)
            &&& final(b).has(at.request) && final(b).type_of(at.request) == line_of_i32(rows)
            &&& final(b).has(at.own) && final(b).type_of(at.own) == line_of_i32(rows)
            &&& rows_stand(
                (old(b).m(of.starts), old(b).m(of.lens)),
                (final(b).m(at.request), final(b).m(at.own)),
                (rows as int, requests as int),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    if !b.knows(of.lens) || !b.knows(of.starts) {
        return refuse("no value of the module");
    }
    let lens = slice_to_vec(b.shape(of.lens));
    let starts = slice_to_vec(b.shape(of.starts));
    if lens.len() != 1 || starts.len() != 1 || lens[0] == 0 || lens[0] >= i32::MAX as u64
        || starts[0] != lens[0] + 1 || rows == 0 || rows > i32::MAX as u64 {
        return refuse("not a length and a start for each request");
    }
    if !same_element(b.element(of.lens), Element::I32) || !same_element(
        b.element(of.starts),
        Element::I32,
    ) {
        return refuse("a table of requests that is no i32");
    }
    let requests = lens[0];
    let ends = b.slice(of.starts, 0, 1, requests + 1)?;
    let ghost m_ends = b.m(ends);
    // The request of row `t` is how many requests end at or before it.
    let laid = [rows, requests];
    let each_end = b.broadcast(ends, &laid, &[1])?;
    let each_row = b.iota(Element::I32, &laid, 0)?;
    let over = b.compare(Order::Le, each_end, each_row)?;
    let over = b.convert(over, Element::I32)?;
    let ghost m_over = b.m(over);
    let request = b.reduce(Fold::Add, over, &[1])?;
    let ghost m_request = b.m(request);
    let len = b.take_rows(of.lens, request)?;
    let ghost m_len = b.m(len);
    let end = b.take_rows(ends, request)?;
    let ghost m_end = b.m(end);
    let row = b.iota(Element::I32, &[rows], 0)?;
    let before = b.binary(BinaryOperation::Subtract, len, end)?;
    let own = b.binary(BinaryOperation::Add, before, row)?;
    proof {
        if was.wf() {
            lemma_one_line_left(rows, requests);
            assert([rows, requests]@ =~= seq![rows, requests] && [rows]@ =~= seq![rows]);
            assert([1usize]@ =~= seq![1usize]);
            assert(was.type_of(of.starts).shape =~= seq![(requests + 1) as u64]);
            assert(was.type_of(of.lens).shape =~= seq![requests]);
            assert(was.type_of(of.starts).shape.update(0, requests) =~= seq![requests]);
            assert(sliced_from(1, 0, 1) =~= seq![1u64]);
            assert(seq![rows] + seq![requests].skip(1) =~= seq![rows]);
            was.lemma_typed_as(of.starts);
            was.lemma_typed_as(of.lens);
            let s = StandSteps {
                ends: m_ends,
                over: m_over,
                request: m_request,
                len: m_len,
                end: m_end,
                own: b.m(own),
            };
            let tables = (was.m(of.starts), was.m(of.lens));
            assert(stands_by_lines(s, tables, (rows, requests))) by {
                reveal(stands_by_lines);
            }
            lemma_rows_stand(s, tables, (rows, requests));
        }
    }
    Ok(Stand { request, own })
}

/// The same of the rows `which`, of any shape. A number below 0 stands for no row, and of its place
/// nothing is said.
///
/// # Errors
/// Numbers that are no i32.
pub fn stand_at(b: &mut ModuleBuilder, all: Stand, which: Val) -> (r: Result<Stand, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(at) ==> {
            let (n, k) = (old(b).type_of(which).shape, old(b).type_of(all.request).shape);
            &&& old(b).has(which) && old(b).has(all.request) && old(b).has(all.own)
            &&& final(b).has(at.request) && final(b).has(at.own)
            &&& old(b).type_of(all.request) == line_of_i32(k[0]) && old(b).type_of(all.own)
                == line_of_i32(k[0]) ==> {
                let row = Ty { element: Element::I32, shape: n };
                &&& final(b).type_of(at.request) == row && final(b).type_of(at.own) == row
                &&& final(b).m(at.request) == means::take_rows(
                    old(b).m(all.request),
                    old(b).m(which),
                    row,
                )
                &&& final(b).m(at.own) == means::take_rows(old(b).m(all.own), old(b).m(which), row)
            }
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(which) || !b.knows(all.request) || !b.knows(all.own) {
        return refuse("no value of the module");
    }
    let request = b.take_rows(all.request, which)?;
    let own = b.take_rows(all.own, which)?;
    proof {
        let (n, k) = (old(b).type_of(which).shape, old(b).type_of(all.request).shape);
        if old(b).wf() && old(b).type_of(all.request) == line_of_i32(k[0]) {
            assert(n + k.skip(1) =~= n);
        }
    }
    Ok(Stand { request, own })
}

/// The last positions of each row, `[rows, window]`: the oldest first, the row itself last.
#[derive(Clone, Copy, Debug)]
pub struct Places {
    /// Truth values: whether the request has such a position. Before its first one there is none.
    pub there: Val,
    /// i32: the line of the pool where it lies.
    pub line: Val,
}

/// How many elements a shape of two numbers has.
proof fn lemma_volume_of_two(a: u64, b: u64)
    ensures
        volume(seq![a, b]) == a * b,
{
    reveal_with_fuel(volume, 3);
    let s = seq![a, b];
    assert(s.drop_last() =~= seq![a] && seq![a].drop_last() =~= Seq::<u64>::empty());
}

/// The pages of each request one behind the other, and how many each has.
fn all_lists(b: &mut ModuleBuilder, lists: Val) -> (r: Result<(Val, u64), EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        r matches Ok(v) ==> 0 < v.1 <= i32::MAX,
        old(b).wf() ==> (r matches Ok((v, each)) ==> {
            let t = old(b).type_of(lists);
            let all = Ty { element: t.element, shape: seq![(t.shape[0] * t.shape[1]) as u64] };
            &&& old(b).has(lists) && t.shape == seq![t.shape[0], each]
            &&& t.shape[0] * each <= i32::MAX
            &&& final(b).has_as(v, all, means::reshape(old(b).m(lists), all))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(lists) {
        return refuse("no value of the module");
    }
    let shape = slice_to_vec(b.shape(lists));
    if shape.len() != 2 || shape[1] == 0 {
        return refuse("no list of pages for each request");
    }
    let all = match count(&shape) {
        Some(n) if 0 < n && n <= i32::MAX as u64 && shape[1] <= n => n,
        _ => return refuse("more pages than an i32 counts"),
    };
    let flat = b.reshape(lists, &[all])?;
    proof {
        if old(b).wf() {
            let t = old(b).type_of(lists);
            assert(t.shape =~= seq![t.shape[0], t.shape[1]]);
            lemma_volume_of_two(t.shape[0], t.shape[1]);
            assert([all]@ =~= seq![all]);
            assert(t.shape.len() != [all]@.len());
        }
    }
    Ok((flat, shape[1]))
}

/// Where the last `window` positions of the rows at `at`, `[rows]`, lie in a pool of pages of
/// `page` positions.
///
/// # Errors
/// Tables that do not fit, or no window.
pub fn last_places(
    b: &mut ModuleBuilder,
    of: Requests,
    at: Stand,
    (window, page): (u64, u64),
) -> (r: Result<Places, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let (rows, t) = (old(b).type_of(at.own).shape, old(b).type_of(of.lists));
            &&& old(b).has(at.own) && old(b).has(at.request) && old(b).has(of.lists)
            &&& rows.len() == 1 && t.shape.len() == 2
            &&& final(b).has(v.there) && final(b).has(v.line) && final(b).type_of(v.line) == (Ty {
                element: Element::I32,
                shape: seq![rows[0], window],
            })
            &&& finds_lines(
                (rows[0] as int, window as int),
                ListSizes {
                    requests: t.shape[0] as int,
                    listed: t.shape[1] as int,
                    page: page as int,
                },
                (old(b).m(at.request), old(b).m(at.own), old(b).m(of.lists)),
                (final(b).m(v.there), final(b).m(v.line)),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    if !b.knows(at.own) || !b.knows(at.request) || !b.knows(of.lists) {
        return refuse("no value of the module");
    }
    if !same_element(b.element(at.own), Element::I32) || !same_element(
        b.element(at.request),
        Element::I32,
    ) || !same_element(b.element(of.lists), Element::I32) {
        return refuse("rows or lists that are no i32");
    }
    let rows = slice_to_vec(b.shape(at.own));
    if rows.len() != 1 || window == 0 || window > i32::MAX as u64 || page == 0 || page
        > i32::MAX as u64 {
        return refuse("no list of rows, or no window");
    }
    let laid = [rows[0], window];
    let ghost to = Ty { element: Element::I32, shape: seq![rows@[0], window] };
    assert(laid@ =~= to.shape && [0usize]@ =~= seq![0usize]);
    let own = b.broadcast(at.own, &laid, &[0])?;
    let first = with(b, BinaryOperation::Subtract, own, window as i64 - 1)?;
    let place = b.iota(Element::I32, &laid, 1)?;
    let position = b.binary(BinaryOperation::Add, first, place)?;
    let ghost m_position = b.m(position);
    let none = b.constant(Number::Int(0), Element::I32, &laid)?;
    let there = b.compare(Order::Ge, position, none)?;
    let ghost m_there = b.m(there);
    // So no page is looked for in front of the list.
    let position = b.select(there, position, none)?;
    let ghost m_safe = b.m(position);

    let number = with(b, BinaryOperation::Divide, position, page as i64)?;
    let ghost m_number = b.m(number);
    let before = with(b, BinaryOperation::Multiply, number, page as i64)?;
    let in_page = b.binary(BinaryOperation::Subtract, position, before)?;
    let ghost m_in_page = b.m(in_page);
    let (flat, each) = all_lists(b, of.lists)?;
    let ghost m_flat_type = b.type_of(flat);
    let request = b.broadcast(at.request, &laid, &[0])?;
    let list = with(b, BinaryOperation::Multiply, request, each as i64)?;
    let entry = b.binary(BinaryOperation::Add, list, number)?;
    let its_page = b.take_rows(flat, entry)?;
    let ghost m_its_page = b.m(its_page);
    let begins = with(b, BinaryOperation::Multiply, its_page, page as i64)?;
    let line = b.binary(BinaryOperation::Add, begins, in_page)?;
    proof {
        if was.wf() {
            let t = was.type_of(of.lists);
            let z = ReadSizes {
                rows: rows@[0],
                places: window,
                page,
                requests: t.shape[0],
                listed: t.shape[1],
            };
            let given = (was.m(at.request), was.m(at.own), was.m(of.lists));
            assert(z.laid() == to);
            assert(m_position == position_found(z, given.1));
            assert(m_there == there_found(z, given.1));
            assert(m_safe == safe_position(z, given.1));
            assert(m_number == list_page(z, given.1));
            assert(m_in_page == on_page(z, given.1));
            assert(to.shape + m_flat_type.shape.skip(1) =~= to.shape);
            assert(m_its_page == list_entry(
                (z.requests, z.listed),
                (given.0, m_number, given.2),
                to,
            ));
            assert(b.m(line) == line_found(z, given));
            assert(t.shape =~= seq![z.requests, z.listed]);
            assert forall|w: RunStart|
                (#[trigger] (given.2)(w)).ty.shape == seq![z.requests, z.listed] by {
                was.lemma_typed(of.lists, w);
            }
            lemma_finds_lines(z, given);
        }
    }
    Ok(Places { there, line })
}

/// What lies at each `line` of the pool, `wide` whole numbers each: the shape of `line`, then
/// `wide`.
///
/// # Errors
/// A pool of floats, whose bits a chip may change, or one whose lines are not one position each.
pub fn at_lines(b: &mut ModuleBuilder, pool: Val, line: Val, wide: u64) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let (t, of) = (old(b).type_of(pool), old(b).type_of(line).shape);
            &&& old(b).has(pool) && old(b).has(line) && 0 < wide && volume(t.shape) % (wide as int)
                == 0
            &&& of.len() == 2 ==> final(b).has(v) && final(b).type_of(v) == (Ty {
                element: t.element,
                shape: seq![of[0], of[1], wide],
            }) && takes_lines(
                (of[0] as int, of[1] as int),
                (old(b).m(pool), wide as int, volume(t.shape) / (wide as int)),
                old(b).m(line),
                final(b).m(v),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(pool) || !b.knows(line) {
        return refuse("no value of the module");
    }
    let positions = positions_of(b, pool, wide)?;
    let shape = slice_to_vec(b.shape(pool));
    if shape.is_empty() || shape[shape.len() - 1] != wide {
        return refuse("a pool with other lines than its positions: read it by whole pages");
    }
    let flat = b.reshape(pool, &[positions, wide])?;
    let v = b.take_rows(flat, line)?;
    proof {
        let of = old(b).type_of(line).shape;
        if old(b).wf() && of.len() == 2 {
            let t = old(b).type_of(pool);
            let of_two = seq![of[0], of[1]];
            assert(of =~= of_two);
            assert([positions, wide]@ =~= seq![positions, wide]);
            assert(of + seq![positions, wide].skip(1) =~= seq![of[0], of[1], wide]);
            assert forall|w: RunStart| (#[trigger] old(b).m(pool)(w)).ty == t by {
                old(b).lemma_typed(pool, w);
            }
            assert forall|w: RunStart| (#[trigger] old(b).m(line)(w)).ty.shape == of_two by {
                old(b).lemma_typed(line, w);
            }
            lemma_takes_lines(
                (of[0], of[1]),
                (old(b).m(pool), wide, positions),
                (b.m(flat), old(b).m(line)),
                t,
            );
        }
    }
    Ok(v)
}

/// What a read gives, for each row that it is of and each of its places: whether there is a row,
/// and its numbers.
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    /// `[asked, places]`, truth values.
    pub there: Val,
    /// `[asked, places, wide]`, the array's own integers.
    pub numbers: Val,
    /// What the module's note says of it.
    pub note: LastRowsNote,
}

/// The sizes of a read by places.
#[derive(Clone, Copy, Debug)]
pub struct ReadBy {
    /// Rows of the step.
    pub rows: u64,
    /// The last positions that each row sees.
    pub places: u64,
    /// Positions of a page.
    pub page: u64,
    /// Numbers of a position.
    pub wide: u64,
}

/// **The last positions of each row's request, out of the array**, with the note of it
/// (`crate::checked::last_rows`): of each row of the step, or of those that `which` names by their
/// numbers, below 0 for none.
///
/// # Errors
/// Tables or an array that do not fit the sizes.
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
pub(crate) fn last_rows(
    b: &mut ModuleBuilder,
    of: Requests,
    which: Option<Val>,
    array: Val,
    by: ReadBy,
) -> (r: Result<Seen, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let n = v.note;
            &&& LoweringNote::LastRows(n).holds(final(b).values())
            &&& final(b).has(v.there) && final(b).has(v.numbers) && final(b).type_of(v.numbers) == (
            Ty { element: old(b).type_of(array).element, shape: seq![n.asked, by.places, by.wide] })
            &&& n.there == v.there && n.seen == v.numbers && n.array == array && n.which == which
            &&& n.places == by.places && n.wide == by.wide && n.rows == by.rows
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let ReadBy { rows, places, page, wide } = by;
    if places == 0 {
        return refuse("a read of no places");
    }
    if !b.knows(of.starts) || !b.knows(of.lens) || !b.knows(of.lists) || !b.knows(array) {
        return refuse("no value of the module");
    }
    let laid = slice_to_vec(b.shape(of.lists));
    let lens = slice_to_vec(b.shape(of.lens));
    if laid.len() != 2 || lens.len() != 1 || laid[0] != lens[0] || page == 0 {
        return refuse("no list of pages for each request");
    }
    let (requests, listed) = (laid[0], laid[1]);
    match listed.checked_mul(page) {
        Some(n) if n <= i32::MAX as u64 => {},
        _ => return refuse("more positions of a request than an i32 counts"),
    }
    let lines = positions_of(b, array, wide)?;
    if lines % page != 0 {
        return refuse("an array of no whole pages");
    }
    let ghost was = *b;
    let all = stand(b, of, rows)?;
    let ghost at_all = *b;
    let (at, asked) = match which {
        None => (all, rows),
        Some(k) => {
            if !b.knows(k) || b.shape(k).len() != 1 || !same_element(b.element(k), Element::I32) {
                return refuse("rows that are named by no list of i32");
            }
            let asked = b.shape(k)[0];
            (stand_at(b, all, k)?, asked)
        },
    };
    proof {
        if let Some(k) = which {
            assert(was.wf() ==> at_all.type_of(k).shape =~= seq![asked]);
        }
    }
    let ghost at_rows = *b;
    let found = last_places(b, of, at, (places, page))?;
    let ghost at_places = *b;
    let numbers = at_lines(b, array, found.line, wide)?;
    let note = LastRowsNote {
        rows,
        asked,
        requests,
        listed,
        page,
        lines,
        wide,
        places,
        starts: of.starts,
        lens: of.lens,
        lists: of.lists,
        array,
        which,
        each_request: all.request,
        each_own: all.own,
        request: at.request,
        own: at.own,
        line: found.line,
        there: found.there,
        seen: numbers,
    };
    proof {
        if was.wf() {
            let now = b.values();
            was.lemma_typed_as(of.starts);
            was.lemma_typed_as(of.lens);
            was.lemma_typed_as(of.lists);
            at_all.lemma_typed_as(all.request);
            at_all.lemma_typed_as(all.own);
            assert(was.type_of(of.lens).shape =~= seq![requests]);
            assert(was.type_of(of.lists).shape =~= seq![requests, listed]);
            if let Some(k) = which {
                at_all.lemma_typed_as(k);
                assert(at_all.type_of(k).shape =~= seq![asked]);
            }
            assert(note.fits());
            assert(note.typed(now));
            assert(note.picks(now));
            assert(rows_stand(
                ((now.m)(of.starts), (now.m)(of.lens)),
                ((now.m)(all.request), (now.m)(all.own)),
                (rows as int, requests as int),
            ));
            assert(finds_lines(
                (asked as int, places as int),
                note.lists_laid(),
                ((now.m)(at.request), (now.m)(at.own), (now.m)(of.lists)),
                ((now.m)(found.there), (now.m)(found.line)),
            ));
            assert(takes_lines(
                (asked as int, places as int),
                ((now.m)(array), wide as int, lines as int),
                (now.m)(found.line),
                (now.m)(numbers),
            ));
            assert(note.holds(now));
            assert(LoweringNote::LastRows(note).holds(now)) by {
                reveal(LoweringNote::holds);
            }
        }
    }
    let ghost before = *b;
    b.note(LoweringNote::LastRows(note));
    proof {
        b.lemma_values_kept(before);
        crate::checked::note::lemma_note_kept(
            LoweringNote::LastRows(note),
            b.values(),
            before.values(),
        );
    }
    Ok(Seen { there: found.there, numbers, note })
}

/// How many positions of `wide` numbers the pool has.
fn positions_of(b: &ModuleBuilder, pool: Val, wide: u64) -> (r: Result<u64, EmitError>)
    ensures
        r matches Ok(n) ==> 0 < n <= i32::MAX && 0 < wide,
        b.has(pool) ==> (r matches Ok(n) ==> {
            let t = b.type_of(pool);
            &&& !float_format(t.element) && volume(t.shape) == n * wide
            &&& volume(t.shape) / (wide as int) == n && volume(t.shape) % (wide as int) == 0
        }),
{
    if is_float(b.element(pool)) {
        return refuse("a pool of floats, whose bits the chips may change");
    }
    let other = "the pool is not positions of so many numbers that an i32 counts";
    let Some(all) = count(b.shape(pool)) else {
        return refuse(other);
    };
    if wide == 0 || all == 0 || all % wide != 0 || all / wide == 0 || all / wide > i32::MAX as u64 {
        return refuse(other);
    }
    proof {
        lemma_fundamental_div_mod(all as int, wide as int);
        lemma_mul_is_commutative(wide as int, all as int / wide as int);
    }
    Ok(all / wide)
}

/// The sizes of a read by whole pages.
#[derive(Clone, Copy, Debug)]
pub struct PagesText {
    /// Groups.
    pub groups: u64,
    /// Rows of each.
    pub rows: u64,
    /// Positions that a row sees.
    pub window: u64,
    /// Positions of a page.
    pub page: u64,
    /// Pages that a group reads.
    pub pages: u64,
    /// Places of these.
    pub places: u64,
    /// Requests.
    pub requests: u64,
    /// Pages of a list.
    pub listed: u64,
}

/// Whole pages that the rows of each group read together: `M` groups of `B` rows of one request
/// each, `P` pages a group, their places in the order of the positions.
#[derive(Clone, Copy, Debug)]
pub struct PagesRead {
    /// `[M, P]`, i32: the pages.
    pub pages: Val,
    /// `[M, B, P * each]`, truth values: whether the row reads the place.
    pub sees: Val,
}

/// `sees` where the row counts, else false. Not both by `and`: where a row does not count its
/// position may be known to nobody, and the group is not to learn it.
fn where_it_counts(b: &mut ModuleBuilder, sees: Val, counts: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let to = old(b).type_of(sees);
            &&& old(b).has(sees) && old(b).has(counts) && to.element is Bool
            &&& final(b).has_as(
                v,
                to,
                means::select(
                    old(b).m(counts),
                    old(b).m(sees),
                    means::constant(Number::Int(0), to),
                    to,
                ),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(sees) || !b.knows(counts) {
        return refuse("no value of the module");
    }
    let shape = slice_to_vec(b.shape(sees));
    assert(shape@ =~= b.type_of(sees).shape);
    let no = b.constant(Number::Int(0), Element::Bool, &shape)?;
    b.select(counts, sees, no)
}

/// Entry `number` of the request's list, held inside the list.
spec fn entry_held(
    lists_are: Seq<u64>,
    (request, number, lists): (HloMeaning, HloMeaning, HloMeaning),
    to: Ty,
) -> HloMeaning {
    list_entry(
        (lists_are[0], lists_are[1]),
        (request, held_by(number, (0, (lists_are[1] - 1) as i64), to), lists),
        to,
    )
}

/// `number` as entry of its request's list, `[M, P]`.
fn listed(b: &mut ModuleBuilder, of: Requests, request: Val, number: Val, laid: &[u64; 2]) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let t = old(b).type_of(of.lists);
            let to = Ty { element: Element::I32, shape: seq![laid@[0], laid@[1]] };
            &&& old(b).has(of.lists) && old(b).has(request) && old(b).has(number)
            &&& t.shape == seq![t.shape[0], t.shape[1]] && 0 < t.shape[1] <= i32::MAX
            &&& t.shape[0] * t.shape[1] <= i32::MAX
            &&& final(b).has_as(
                v,
                to,
                entry_held(t.shape, (old(b).m(request), old(b).m(number), old(b).m(of.lists)), to),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    if !b.knows(of.lists) || !b.knows(request) || !b.knows(number) {
        return refuse("no value of the module");
    }
    if !same_element(b.element(of.lists), Element::I32) || !same_shape(b.shape(number), laid) {
        return refuse("lists that are no i32, or not one page a place");
    }
    let ghost given = (b.m(request), b.m(number), b.m(of.lists));
    let ghost to = Ty { element: Element::I32, shape: seq![laid@[0], laid@[1]] };
    assert(laid@ =~= to.shape && [0usize]@ =~= seq![0usize]);
    let (flat, each) = all_lists(b, of.lists)?;
    let ghost m_flat_type = b.type_of(flat);
    let request = b.broadcast(request, laid, &[0])?;
    // A page outside the list holds no position that a row reads. It is not to be another list's.
    let number = held(b, number, 0, each as i64 - 1)?;
    let ghost m_number = b.m(number);
    let list = with(b, BinaryOperation::Multiply, request, each as i64)?;
    let entry = b.binary(BinaryOperation::Add, list, number)?;
    let v = b.take_rows(flat, entry)?;
    proof {
        if was.wf() {
            assert(m_number == held_by(given.1, (0, (each - 1) as i64), to));
            assert(to.shape + m_flat_type.shape.skip(1) =~= to.shape);
            assert(b.m(v) == entry_held(was.type_of(of.lists).shape, given, to));
        }
    }
    Ok(v)
}

/// Which pages of its request's list each group reads: from the one with the oldest position that
/// the group's first row sees on.
fn numbers_of_pages(b: &mut ModuleBuilder, first: Val, z: PagesText) -> (r: Result<Val, EmitError>)
    requires
        0 < z.window <= i32::MAX && 0 < z.page <= i32::MAX,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(first) && old(b).type_of(first) == z.one() ==> (r matches Ok(v)
            ==> final(b).has_as(v, z.laid(), page_numbers(z, old(b).m(first)))),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let laid = [z.groups, z.pages];
    assert(laid@ =~= z.laid().shape && [0usize]@ =~= seq![0usize]);
    let begins = with(b, BinaryOperation::Subtract, first, z.window as i64 - 1)?;
    let begins = with(b, BinaryOperation::Maximum, begins, 0)?;
    let from = with(b, BinaryOperation::Divide, begins, z.page as i64)?;
    let from = b.broadcast(from, &laid, &[0])?;
    let behind = b.iota(Element::I32, &laid, 1)?;
    b.binary(BinaryOperation::Add, from, behind)
}

/// The position of each place of the pages `number`, the pages one behind the other.
fn positions_of_pages(b: &mut ModuleBuilder, number: Val, z: PagesText) -> (r: Result<
    Val,
    EmitError,
>)
    requires
        0 < z.page <= i32::MAX,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(number) && old(b).type_of(number) == z.laid() ==> (r matches Ok(v)
            ==> final(b).has_as(v, z.line(), positions_on(z, old(b).m(number)))),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (cut, line) = ([z.groups, z.pages, z.page], [z.groups, z.places]);
    assert(cut@ =~= z.cut().shape && line@ =~= z.line().shape);
    assert([0usize, 1usize]@ =~= seq![0usize, 1usize]);
    assert(cut@.len() != line@.len());
    let before = with(b, BinaryOperation::Multiply, number, z.page as i64)?;
    let before = b.broadcast(before, &cut, &[0, 1])?;
    let place = b.iota(Element::I32, &cut, 2)?;
    let position = b.binary(BinaryOperation::Add, before, place)?;
    b.reshape(position, &line)
}

/// The module has the rows' positions, whether they count, and the places' positions.
spec fn rows_and_places(
    b: ModuleBuilder,
    (own, counts): (Val, Val),
    position: Val,
    z: PagesText,
) -> bool {
    &&& b.has(own) && b.has(counts) && b.has(position)
    &&& b.type_of(own).element is I32 && b.type_of(counts).element is Bool
    &&& b.type_of(position) == z.line()
}

/// Which places each row sees: its own position and what is less than a window before it, and none
/// where it does not count.
fn seen_by_rows(
    b: &mut ModuleBuilder,
    (own, counts): (Val, Val),
    position: Val,
    z: PagesText,
) -> (r: Result<Val, EmitError>)
    requires
        0 < z.window <= i32::MAX,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && rows_and_places(*old(b), (own, counts), position, z) ==> (r matches Ok(v)
            ==> final(b).has_as(
            v,
            z.all(Element::Bool),
            sees_of(z, (old(b).m(own), old(b).m(counts)), old(b).m(position)),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost given = (b.m(own), b.m(counts), b.m(position));
    let ghost known = old(b).wf() && rows_and_places(*b, (own, counts), position, z);
    let all = [z.groups, z.rows, z.places];
    assert(all@ =~= z.all(Element::I32).shape);
    assert([0usize, 1usize]@ =~= seq![0usize, 1usize]);
    assert([0usize, 2usize]@ =~= seq![0usize, 2usize]);
    let position = b.broadcast(position, &all, &[0, 2])?;
    let own = b.broadcast(own, &all, &[0, 1])?;
    let counts = b.broadcast(counts, &all, &[0, 1])?;
    let back = b.binary(BinaryOperation::Subtract, own, position)?;
    assert(known ==> b.has(back) && b.type_of(back) == z.all(Element::I32) && b.m(back) == far_back(
        z,
        given.0,
        given.2,
    ));
    let sees = less_than_a_window(b, back, z)?;
    where_it_counts(b, sees, counts)
}

/// Whether `back` is no less than nothing and less than a window.
fn less_than_a_window(b: &mut ModuleBuilder, back: Val, z: PagesText) -> (r: Result<Val, EmitError>)
    requires
        0 < z.window <= i32::MAX,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(back) && old(b).type_of(back) == z.all(Element::I32) ==> (
        r matches Ok(v) ==> final(b).has_as(v, z.all(Element::Bool), is_near(z, old(b).m(back)))),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let all = [z.groups, z.rows, z.places];
    assert(all@ =~= z.all(Element::I32).shape);
    let none = b.constant(Number::Int(0), Element::I32, &all)?;
    let end = b.constant(Number::Int(z.window as i64), Element::I32, &all)?;
    let is_before = b.compare(Order::Ge, back, none)?;
    let near = b.compare(Order::Lt, back, end)?;
    b.binary(BinaryOperation::And, is_before, near)
}

/// The pages with the last `window` positions of every row of a group. `first`, `[M]`, is where
/// each group's first row stands; the others stand behind it, `own` `[M, B]`, and `counts`, of the
/// same shape, says which rows are of the group. A pool has pages of `page` positions.
///
/// # Errors
/// Shapes that do not fit, or no window.
pub fn pages_in_reach(
    b: &mut ModuleBuilder,
    of: Requests,
    first: Stand,
    (own, counts): (Val, Val),
    (window, page): (u64, u64),
) -> (r: Result<PagesRead, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let (rows, t) = (old(b).type_of(own).shape, old(b).type_of(of.lists).shape);
            let pages = final(b).type_of(v.pages).shape;
            let z = PageSizes {
                groups: rows[0] as int,
                rows: rows[1] as int,
                window: window as int,
                pages: pages[1] as int,
                lists: ListSizes { requests: t[0] as int, listed: t[1] as int, page: page as int },
            };
            let q = GroupedRows {
                request: old(b).m(first.request),
                first: old(b).m(first.own),
                own: old(b).m(own),
                counts: old(b).m(counts),
            };
            &&& old(b).has(first.request) && old(b).has(first.own) && old(b).has(own)
            &&& old(b).has(counts) && old(b).has(of.lists) && rows.len() == 2 && t.len() == 2
            &&& final(b).has(v.pages) && pages == seq![rows[0], pages[1]]
            &&& final(b).has(v.sees) && final(b).type_of(v.sees) == (Ty {
                element: Element::Bool,
                shape: seq![rows[0], rows[1], (pages[1] * page) as u64],
            })
            &&& z.reach_all() && finds_pages(
                z,
                (q, old(b).m(of.lists)),
                (final(b).m(v.pages), final(b).m(v.sees)),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    if !b.knows(first.request) || !b.knows(first.own) || !b.knows(own) || !b.knows(counts)
        || !b.knows(of.lists) {
        return refuse("no value of the module");
    }
    if !same_element(b.element(first.own), Element::I32) || !same_element(
        b.element(own),
        Element::I32,
    ) || !same_element(b.element(counts), Element::Bool) {
        return refuse("positions that are no i32, or counts that are no truth values");
    }
    let shape = slice_to_vec(b.shape(own));
    if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 || shape[1] > MOST || window == 0
        || window > MOST || page == 0 || page > MOST {
        return refuse("no rows in groups, or no window");
    }
    let (groups, rows) = (shape[0], shape[1]);
    // `window + rows - 1` positions from any place of a page on: at which place of the pages the
    // last of them stands, if the first stands at the end of its page.
    let last = window + rows + page - 3;
    let pages = last / page + 1;
    let places = match pages.checked_mul(page) {
        Some(places) => places,
        None => return refuse("too many places"),
    };
    let lists = slice_to_vec(b.shape(of.lists));
    // The last position of the last page that a request could reach.
    let most = if lists.len() == 2 && lists[1] <= i32::MAX as u64 {
        lists[1].checked_add(pages)
    } else {
        None
    };
    let most = match most {
        Some(most) => most.checked_mul(page),
        None => None,
    };
    match most {
        Some(most) if most <= i32::MAX as u64 => {},
        _ => return refuse("positions past what an i32 counts"),
    }
    if !same_shape(b.shape(first.own), &[groups]) {
        return refuse("not one first row for each group");
    }
    let ghost q = GroupedRows {
        request: b.m(first.request),
        first: b.m(first.own),
        own: b.m(own),
        counts: b.m(counts),
    };
    let z = PagesText {
        groups,
        rows,
        window,
        page,
        pages,
        places,
        requests: lists[0],
        listed: lists[1],
    };
    let laid = [groups, pages];
    proof {
        assert(laid@ =~= z.laid().shape && [groups]@ =~= z.one().shape);
        // What the pages reach over.
        lemma_fundamental_div_mod(last as int, page as int);
        lemma_mul_is_commutative(page as int, last as int / page as int);
        lemma_mul_is_distributive_add_other_way(page as int, last as int / page as int, 1);
        lemma_mul_basics(page as int);
        assert(z.sizes().reach_all());
    }
    let number = numbers_of_pages(b, first.own, z)?;
    let ghost m_number = b.m(number);
    let read = listed(b, of, first.request, number, &laid)?;
    let ghost m_read = b.m(read);
    assert(was.wf() ==> b.has(number) && b.type_of(number) == z.laid());
    let position = positions_of_pages(b, number, z)?;
    assert(was.wf() ==> rows_and_places(*b, (own, counts), position, z));
    let sees = seen_by_rows(b, (own, counts), position, z)?;
    proof {
        if was.wf() {
            let lists = was.m(of.lists);
            let t = was.type_of(of.lists).shape;
            assert(m_number == page_numbers(z, q.first));
            assert(b.m(sees) == sees_found(z, q));
            assert forall|w: RunStart|
                (#[trigger] lists(w)).ty.shape == seq![z.requests, z.listed] by {
                was.lemma_typed(of.lists, w);
            }
            assert(m_read == pages_found(z, (q, lists)));
            lemma_finds_pages(z, (q, lists));
        }
    }
    Ok(PagesRead { pages: read, sees })
}

/// The sizes of a read of entries by whole pages.
#[derive(Clone, Copy, Debug)]
pub struct EntriesText {
    /// Groups.
    pub groups: u64,
    /// Rows of each.
    pub rows: u64,
    /// The first page of a list that is read.
    pub from: u64,
    /// Pages that a group reads.
    pub pages: u64,
    /// Entries of a page.
    pub each: u64,
    /// Places of the pages.
    pub places: u64,
    /// Entries in front of them.
    pub before: u64,
    /// Requests.
    pub requests: u64,
    /// Pages of a list.
    pub listed: u64,
}

/// Which places each row sees: those whose entry is less than its number, and none where it does
/// not count.
fn entries_by_rows(b: &mut ModuleBuilder, (closed, counts): (Val, Val), z: EntriesText) -> (r:
    Result<Val, EmitError>)
    requires
        z.before <= i32::MAX,
        old(b).wf() ==> {
            &&& old(b).has(closed) && old(b).has(counts)
            &&& old(b).type_of(closed).element is I32 && old(b).type_of(counts).element is Bool
        },
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            z.all(Element::Bool),
            entries_seen(
                z,
                EntriesAsked {
                    request: arbitrary(),
                    closed: old(b).m(closed),
                    counts: old(b).m(counts),
                },
            ),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let all = [z.groups, z.rows, z.places];
    assert(all@ =~= z.all(Element::I32).shape);
    assert([0usize, 1usize]@ =~= seq![0usize, 1usize]);
    let place = b.iota(Element::I32, &all, 2)?;
    let entry = with(b, BinaryOperation::Add, place, z.before as i64)?;
    let closed = b.broadcast(closed, &all, &[0, 1])?;
    let counts = b.broadcast(counts, &all, &[0, 1])?;
    let sees = b.compare(Order::Lt, entry, closed)?;
    where_it_counts(b, sees, counts)
}

/// The pages `from .. to` of each group's request, with `each` entries a page, one for each closed
/// block. Row `i` of group `g` reads the first `closed[g, i]` entries of its request, and none
/// where `counts` is false.
///
/// # Errors
/// Shapes that do not fit, or no page.
pub fn entries_in_reach(
    b: &mut ModuleBuilder,
    of: Requests,
    request: Val,
    (closed, counts): (Val, Val),
    (from, to, each): (u64, u64, u64),
) -> (r: Result<PagesRead, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let (rows, t) = (old(b).type_of(closed).shape, old(b).type_of(of.lists).shape);
            let z = EntryPages {
                groups: rows[0] as int,
                rows: rows[1] as int,
                from: from as int,
                pages: to - from,
                lists: ListSizes { requests: t[0] as int, listed: t[1] as int, page: each as int },
            };
            let q = EntriesAsked {
                request: old(b).m(request),
                closed: old(b).m(closed),
                counts: old(b).m(counts),
            };
            &&& old(b).has(request) && old(b).has(closed) && old(b).has(counts)
            &&& old(b).has(of.lists) && rows.len() == 2 && t.len() == 2
            &&& from < to && to <= t[1] && 0 < each
            &&& final(b).has(v.pages) && final(b).type_of(v.pages).shape == seq![
                rows[0],
                (to - from) as u64,
            ]
            &&& final(b).has(v.sees) && final(b).type_of(v.sees) == (Ty {
                element: Element::Bool,
                shape: seq![rows[0], rows[1], ((to - from) * each) as u64],
            })
            &&& finds_entries(z, (q, old(b).m(of.lists)), (final(b).m(v.pages), final(b).m(v.sees)))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let ghost was = *b;
    if !b.knows(request) || !b.knows(closed) || !b.knows(counts) || !b.knows(of.lists) {
        return refuse("no value of the module");
    }
    if !same_element(b.element(closed), Element::I32) || !same_element(
        b.element(counts),
        Element::Bool,
    ) {
        return refuse("numbers that are no i32, or counts that are no truth values");
    }
    let (shape, lists) = (slice_to_vec(b.shape(closed)), slice_to_vec(b.shape(of.lists)));
    if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 || from >= to || to > MOST {
        return refuse("no rows in groups, or no pages");
    }
    if lists.len() != 2 || lists[1] < to || lists[1] > i32::MAX as u64 {
        return refuse("the lists have no such page");
    }
    match to.checked_mul(each) {
        Some(all) if each > 0 && all <= i32::MAX as u64 => {},
        _ => return refuse("more entries than an i32 counts, or none a page"),
    }
    let (groups, rows, pages) = (shape[0], shape[1], to - from);
    proof {
        lemma_mul_is_distributive_add_other_way(each as int, from as int, pages as int);
        lemma_mul_nonnegative(from as int, each as int);
        lemma_mul_nonnegative(pages as int, each as int);
    }
    let z = EntriesText {
        groups,
        rows,
        from,
        pages,
        each,
        places: pages * each,
        before: from * each,
        requests: lists[0],
        listed: lists[1],
    };
    let laid = [groups, pages];
    assert(laid@ =~= z.laid().shape);
    let behind = b.iota(Element::I32, &laid, 1)?;
    let number = with(b, BinaryOperation::Add, behind, from as i64)?;
    let ghost m_number = b.m(number);
    let read = listed(b, of, request, number, &laid)?;
    let ghost m_read = b.m(read);
    let sees = entries_by_rows(b, (closed, counts), z)?;
    proof {
        if was.wf() {
            let table = was.m(of.lists);
            let t = was.type_of(of.lists).shape;
            let q = EntriesAsked {
                request: was.m(request),
                closed: was.m(closed),
                counts: was.m(counts),
            };
            assert(m_number == entry_pages(z));
            assert(b.m(sees) == entries_seen(z, q));
            assert forall|w: RunStart|
                (#[trigger] table(w)).ty.shape == seq![z.requests, z.listed] by {
                was.lemma_typed(of.lists, w);
            }
            assert(m_read == entry_pages_found(z, (q, table)));
            lemma_finds_entries(z, (q, table));
        }
    }
    Ok(PagesRead { pages: read, sees })
}

/// What lies in the `pages` `[M, P]` of the pool, `each` positions of `wide` whole numbers a page:
/// `[M, P * each, wide]`.
///
/// # Errors
/// A pool of floats, or one that is no whole number of pages.
pub fn whole_pages(b: &mut ModuleBuilder, pool: Val, pages: Val, (each, wide): (u64, u64)) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let (t, of) = (old(b).type_of(pool), old(b).type_of(pages).shape);
            &&& old(b).has(pool) && old(b).has(pages) && of.len() == 2 && 0 < t.shape.len()
            &&& volume(t.shape) == (t.shape[0] * each) * wide
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: t.element,
                shape: seq![of[0], (of[1] * each) as u64, wide],
            })
            &&& forall|z: PageSizes|
                z.groups == of[0] && z.pages == of[1] && z.lists.page == each
                    ==> #[trigger] takes_pages(
                    z,
                    (old(b).m(pool), wide as int, t.shape[0] * each),
                    old(b).m(pages),
                    final(b).m(v),
                )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    if !b.knows(pool) || !b.knows(pages) {
        return refuse("no value of the module");
    }
    let positions = positions_of(b, pool, wide)?;
    let of = slice_to_vec(b.shape(pages));
    let shape = slice_to_vec(b.shape(pool));
    if of.len() != 2 || shape.is_empty() || each == 0 || positions % each != 0 || shape[0]
        != positions / each {
        return refuse("no pages for each group, or a pool of other pages");
    }
    let places = match of[1].checked_mul(each) {
        Some(n) => n,
        None => return refuse("too many places"),
    };
    let read = b.take_rows(pool, pages)?;
    let ghost (m_read, read_type) = (b.m(read), b.type_of(read));
    let v = b.reshape(read, &[of[0], places, wide])?;
    proof {
        if was.wf() {
            let t = was.type_of(pool);
            let x = PoolOfPages { t, page: each, wide };
            lemma_fundamental_div_mod(positions as int, each as int);
            lemma_mul_is_commutative(each as int, positions as int / each as int);
            assert(was.type_of(pages).shape =~= seq![of@[0], of@[1]]);
            assert([of@[0], places, wide]@ =~= seq![of@[0], places, wide]);
            assert(x.fits());
            assert forall|w: RunStart| (#[trigger] was.m(pool)(w)).ty == t by {
                was.lemma_typed(pool, w);
            }
            assert forall|w: RunStart|
                (#[trigger] was.m(pages)(w)).ty.shape == seq![of@[0], of@[1]] by {
                was.lemma_typed(pages, w);
            }
            assert(read_type.shape == seq![of@[0], of@[1]] + x.rest());
            lemma_takes_pages(x, (was.m(pool), was.m(pages)), (of@[0], of@[1], places), b.m(v));
        }
    }
    Ok(v)
}

} // verus!
