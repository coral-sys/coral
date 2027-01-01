//! **The check of a copy** (`check_copy`): the output's own rows of a result are made of a value,
//! that value is rows of an argument, and those rows are the ones that the port reads. The numbers
//! are never read as such: what is held against each other are places and bits.
use crate::checked::asked::{is_number, Asked, No};
use crate::checked::origin::{are_rows, Origin, ArgumentNumbers, Steps};
#[cfg(verus_keep_ghost)]
use crate::checked::origin::{is_origin, strided};
use crate::checked::outputs::{elements, find_place, Left, Place};
#[cfg(verus_keep_ghost)]
use crate::checked::{
    blocks::{is_block, lemma_has_types},
    outputs::{is_left, is_place},
};
use super::named::Lies;
#[cfg(verus_keep_ghost)]
use super::{copies::*, kept::lemma_left_given, named::lies_at};
use crate::builder::same_element;
#[cfg(verus_keep_ghost)]
use crate::compose::dense::rows::{lemma_one_item, reads_columns};
use crate::compose::dense::{stands, Columns, Stands, Starts};
use crate::compose::formats::{bytes, has_words};
use crate::compose::ranges::most_said;
#[cfg(verus_keep_ghost)]
use crate::compose::ranges::at_most;
use crate::ir::{is_float, Element, Module};
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::width, unit::*, wire::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{bytes::UnitBytes, module::taken_of, outputs::as_port, ports::stands_in};
use coral_plan_schema::data::{LinearWire, OutputWire, PortWire, ViewWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// **The port is one of rows**, from its data and what its view was found to be.
proof fn lemma_port_is_plain(port: PortWire, count: nat, e: Element)
    requires
        port.pin is None && port.zero@.len() == 0 && port.members.words@.len() == 0,
        forall|args: Args, pt: Point| #[trigger]
            eval_linear(args, pt, read_linear(port.members.linear)) == Some(1int),
        ({
            let v = read_view(port.view);
            &&& v.rank == 3 && v.bounds.len() == 3 && v.cells.len() == 1
            &&& v.cells[0].dtype.width == width(e)
            &&& forall|args: Args, pt: Point|
                (#[trigger] eval_linear(args, pt, v.lane)) == Some(0int)
            &&& forall|args: Args, pt: Point|
                pt.len() >= 2 ==> (#[trigger] eval_linear(args, pt, v.bounds[2])) == Some(
                    count as int,
                )
        }),
    ensures
        is_port_of_rows(read_port(port), count, e),
        read_port(port).view == read_view(port.view),
{
    let p = read_port(port);
    reveal(read_port);
    lemma_no_pin();
    assert forall|m: Mem, args: Args, i: int| #[trigger] member_count(m, args, p, i) == 1 by {
        reveal_with_fuel(sum_words, 1);
        assert(p.members.words.len() == 0);
        assert(eval_linear(args, seq![i], p.members.linear) == Some(1int));
    }
    assert forall|args: Args, i: int| #[trigger] member_len(args, p.view, i, 0) == count by {
        assert(seq![i, 0int].len() == 2);
    }
    reveal(is_port_of_rows);
}

/// The columns that a view without index words reads, one row an item: of a view of one item its
/// one row, which ends with its last number.
fn rows_read(v: &ViewWire, items: &LinearWire, first: i64) -> (r: Result<Columns, No>)
    ensures
        r matches Ok(c) ==> reads_columns(read_view(*v), c, false, first as int),
{
    match stands(v, items, Starts { array: first, table: 0 })? {
        Stands::Rows(c) => Ok(c),
        Stands::Shared { first: at, count } => {
            let Some(width) = at.checked_add(count) else {
                return Err("numbers behind the last one");
            };
            if !is_number(items, 1) {
                return Err("rows of another kind than the port's");
            }
            proof {
                let c = Columns { width: 0, row: 0, first: at, count };
                lemma_one_item(*v, *items, c, width, first as int);
            }
            Ok(Columns { width, row: 0, first: at, count })
        },
        Stands::Picked { .. } => Err("rows of another kind than the port's"),
    }
}

/// Whether `rows` rows of `width` numbers from row `row` on end inside `total` numbers.
fn end_inside(row: u64, rows: u64, width: u64, total: u64) -> (r: bool)
    ensures
        r ==> (row + rows) * width <= total,
{
    match row.checked_add(rows) {
        Some(end) => match end.checked_mul(width) {
            Some(n) => n <= total,
            None => false,
        },
        None => false,
    }
}

/// An argument of integers of one type, and where the launch has it.
struct Integers {
    /// Its first byte.
    at: Lies,
    /// How many there are.
    total: u64,
}

/// Argument `p.take`, if `p` is of its own integers.
fn integers_of(asked: Asked<'_>, module: &Module, p: &ArgumentNumbers) -> (r: Result<Integers, No>)
    ensures
        r matches Ok(x) ==> {
            let (program, t) = (module.program(), p.take as int);
            &&& p.take < program.takes.len() && p.element == p.kept && !float_format(p.kept)
            &&& program.takes[t].array.ty.element == p.kept && x.at.element == p.kept
            &&& x.total == 0 || x.total == crate::meaning::ops::volume(
                program.takes[t].array.ty.shape,
            )
            &&& crate::proofs::array_places::points_to(
                read_launch(*asked.launch),
                program.takes[t].slot,
                x.at.array(),
            )
        },
{
    let other = "a copy of numbers that are no integers of an argument";
    if p.take >= module.takes.len() || !same_element(p.element, p.kept) || is_float(p.kept) {
        return Err(other);
    }
    let array = &module.takes[p.take].array;
    if !same_element(array.element, p.kept) {
        return Err(other);
    }
    let (buffer, first) = asked.pointer(module.takes[p.take].slot)?;
    proof {
        assert(module.program().takes[p.take as int] == taken_of(module.takes@[p.take as int]));
    }
    Ok(Integers { at: Lies { buffer, first, element: array.element }, total: elements(array) })
}

/// **What is found of a copy**: the port reads rows of an argument, and the value that is stored
/// has their bits.
pub(crate) open spec fn is_copied(
    u: UnitBytes,
    q: int,
    y: crate::meaning::HloMeaning,
    chip: int,
    x: Place,
    e: Element,
) -> bool {
    exists|s: PortRows|
        {
            &&& #[trigger] port_has(u, q, s) && value_has(u, y, chip, x.block.rows as int, s)
            &&& is_port_of_rows(u.k.inputs[q], s.count, s.element(u))
            &&& s.count == x.at.count && s.element(u) == e
        }
}

/// The unit is the one that the check is asked of.
pub(crate) open spec fn is_unit(u: UnitBytes, asked: Asked<'_>, module: Module) -> bool {
    u.p == module.program() && u.k == read_contract(*asked.contract)
}

/// A value that is rows of an argument, held against a port that reads a row an item.
fn check_rows(
    asked: Asked<'_>,
    (module, steps): (&Module, &Steps<'_>),
    port: &PortWire,
    (chip, x): (u64, &Place),
    p: &ArgumentNumbers,
    e: Element,
) -> (r: Result<(), No>)
    requires
        steps.right() && steps.it() == *module && asked.right(),
        is_origin(module.program(), module.m(x.block.value), chip as int, Origin::Placed(*p)),
        port.pin is None && port.zero@.len() == 0 && port.members.words@.len() == 0,
        forall|args: Args, pt: Point| #[trigger]
            eval_linear(args, pt, read_linear(port.members.linear)) == Some(1int),
        port.view.cells@.len() == 1 && port.view.cells@[0].width == width(e),
    ensures
        r is Ok ==> forall|u: UnitBytes, q: int|
            is_unit(u, asked, *module) && 0 <= q < u.k.inputs.len() && #[trigger] u.k.inputs[q]
                == read_port(*port) ==> is_copied(
                u,
                q,
                module.m(x.block.value),
                chip as int,
                *x,
                e,
            ),
{
    let from = integers_of(asked, module, p)?;
    if from.at.buffer.0 != port.view.cells[0].buffer.0 || !same_element(p.kept, e) {
        return Err("a value of another buffer than the port's");
    }
    let c = rows_read(&port.view, &asked.contract.items.linear, from.at.first)?;
    let other = "other numbers of the array than the port's";
    let Some(before) = c.row.checked_mul(c.width) else {
        return Err(other);
    };
    let Some(first) = before.checked_add(c.first) else {
        return Err(other);
    };
    let Some(end) = c.first.checked_add(c.count) else {
        return Err(other);
    };
    if c.count != x.at.count || end > c.width || !are_rows(p, c.width, first, c.count) {
        return Err(other);
    }
    if p.shape[0] < x.block.rows || from.total == 0 || !end_inside(
        c.row,
        x.block.rows,
        c.width,
        from.total,
    ) {
        return Err("more rows than the array of the copy has");
    }
    proof {
        let (program, t) = (module.program(), p.take as int);
        let v = read_view(port.view);
        crate::compose::dense::rows::lemma_view_parts(port.view);
        let rd = super::named::lemma_stands(v, c, from.at);
        assert(v.rank == 3 && v.bounds.len() == 3 && v.cells.len() == 1 && (forall|
            args: Args,
            pt: Point,
        |
            (#[trigger] eval_linear(args, pt, v.lane)) == Some(0int)) && (forall|
            args: Args,
            pt: Point,
        |
            pt.len() >= 2 ==> (#[trigger] eval_linear(args, pt, v.bounds[2])) == Some(
                c.count as int,
            ))) by {
            reveal(stands_in);
        }
        lemma_port_is_plain(*port, c.count as nat, e);
        asked.lemma_reads();
        assert forall|u: UnitBytes, q: int|
            is_unit(u, asked, *module) && 0 <= q < u.k.inputs.len() && #[trigger] u.k.inputs[q]
                == read_port(*port) implies is_copied(
            u,
            q,
            module.m(x.block.value),
            chip as int,
            *x,
            e,
        ) by {
            lemma_port_of_rows(u, q, t, from.at, c);
            lemma_value_of_rows(
                u,
                module.m(x.block.value),
                chip as int,
                *p,
                x.block.rows as int,
                c,
            );
            assert(port_has(u, q, rows_an_item(t, c)));
        }
    }
    Ok(())
}

/// The place of a number in a list of its own.
proof fn lemma_one_stride(p: ArgumentNumbers, i: int)
    requires
        p.strides@.len() == 1,
    ensures
        number_at_row(p, i) == p.origin + i * p.strides@[0],
{
    let one = p.strides@;
    assert(seq![i].drop_last() =~= Seq::<int>::empty());
    assert(strided(p.origin as int, one.drop_last(), seq![i].drop_last()) == p.origin);
    assert(one.last() == one[0] && seq![i].last() == i);
}

/// Whether the numbers `by` are, for the first `rows` items, the words `column` of rows of `wide`
/// words, all of them inside `total`.
fn are_words(by: &ArgumentNumbers, column: u64, wide: u64, rows: u64, total: u64) -> (r: bool)
    ensures
        r ==> by.shape@.len() == 1 && rows <= by.shape@[0] && forall|i: int|
            0 <= i < rows ==> #[trigger] number_at_row(*by, i) == i * wide + column && 0
                <= number_at_row(*by, i) < total,
{
    if by.shape.len() != 1 || by.strides.len() != 1 || by.origin != column || rows > by.shape[0] {
        return false;
    }
    if rows > 1 && by.strides[0] != wide {
        return false;
    }
    // The last row's word is inside, so all are.

    if rows > 0 {
        let Some(before) = (rows - 1).checked_mul(wide) else {
            return false;
        };
        let Some(last) = before.checked_add(column) else {
            return false;
        };
        if last >= total {
            return false;
        }
    }
    proof {
        assert forall|i: int| 0 <= i < rows implies #[trigger] number_at_row(*by, i) == i * wide
            + column && 0 <= number_at_row(*by, i) < total by {
            lemma_one_stride(*by, i);
            vstd::arithmetic::mul::lemma_mul_inequality(i, rows - 1, wide as int);
            vstd::arithmetic::mul::lemma_mul_nonnegative(i, wide as int);
            if rows == 1 {
                vstd::arithmetic::mul::lemma_mul_basics(by.strides@[0] as int);
                vstd::arithmetic::mul::lemma_mul_basics(wide as int);
            }
        }
    }
    true
}

/// A value that is picked rows of an argument, held against a port that reads the rows which index
/// words name.
fn check_picks(
    asked: Asked<'_>,
    (module, steps): (&Module, &Steps<'_>),
    port: &PortWire,
    (chip, x): (u64, &Place),
    (of, by): (&ArgumentNumbers, &ArgumentNumbers),
    e: Element,
) -> (r: Result<(), No>)
    requires
        steps.right() && steps.it() == *module && asked.right(),
        is_origin(
            module.program(),
            module.m(x.block.value),
            chip as int,
            Origin::Picked { of: *of, by: *by },
        ),
        port.pin is None && port.zero@.len() == 0 && port.members.words@.len() == 0,
        forall|args: Args, pt: Point| #[trigger]
            eval_linear(args, pt, read_linear(port.members.linear)) == Some(1int),
        port.view.cells@.len() == 1 && port.view.cells@[0].width == width(e),
    ensures
        r is Ok ==> forall|u: UnitBytes, q: int|
            is_unit(u, asked, *module) && 0 <= q < u.k.inputs.len() && #[trigger] u.k.inputs[q]
                == read_port(*port) ==> is_copied(
                u,
                q,
                module.m(x.block.value),
                chip as int,
                *x,
                e,
            ),
{
    let (from, table) = (integers_of(asked, module, of)?, integers_of(asked, module, by)?);
    if from.at.buffer.0 != port.view.cells[0].buffer.0 || !same_element(of.kept, e) {
        return Err("a value of another buffer than the port's");
    }
    let starts = Starts { array: from.at.first, table: table.at.first };
    let (c, index, below) = match stands(&port.view, &asked.contract.items.linear, starts)? {
        Stands::Picked { columns, index, below } => (columns, index, below),
        _ => return Err("rows of another kind than the port's"),
    };
    if index.table.0 != table.at.buffer.0 || !has_words(table.at.element, index.kind) {
        return Err("row numbers of another table than the port's");
    }
    let wide = index.width.unwrap_or(0);
    let other = "other numbers of the array than the port's";
    let Some(end) = c.first.checked_add(c.count) else {
        return Err(other);
    };
    if c.count != x.at.count || end > c.width || !are_rows(of, c.width, c.first, c.count) {
        return Err(other);
    }
    let entries = of.shape[0];
    let most = most_said(asked.facts, &below);
    let inside = match most {
        Some(n) => n < 0 || n as u64 <= entries,
        None => false,
    };
    if !inside || entries > i32::MAX as u64 {
        return Err("a row number that may name a row that the array has not");
    }
    if from.total == 0 || !end_inside(0, entries, c.width, from.total) || !are_words(
        by,
        index.column,
        wide,
        x.block.rows,
        table.total,
    ) {
        return Err("more rows than the array of the copy, or its table, has");
    }
    proof {
        let (program, t) = (module.program(), of.take as int);
        let v = read_view(port.view);
        crate::compose::dense::rows::lemma_view_parts(port.view);
        let a = PickedAsked {
            c,
            index,
            below: read_linear(below),
            entries: entries as int,
            at: from.at,
            table: table.at,
        };
        let rd = lemma_picks_stand(v, a);
        assert(v.rank == 3 && v.bounds.len() == 3 && v.cells.len() == 1 && (forall|
            args: Args,
            pt: Point,
        |
            (#[trigger] eval_linear(args, pt, v.lane)) == Some(0int)) && (forall|
            args: Args,
            pt: Point,
        |
            pt.len() >= 2 ==> (#[trigger] eval_linear(args, pt, v.bounds[2])) == Some(
                c.count as int,
            ))) by {
            reveal(crate::proofs::picked::stands_picked);
        }
        lemma_port_is_plain(*port, c.count as nat, e);
        asked.lemma_reads();
        assert forall|u: UnitBytes, q: int|
            is_unit(u, asked, *module) && 0 <= q < u.k.inputs.len() && #[trigger] u.k.inputs[q]
                == read_port(*port) implies is_copied(
            u,
            q,
            module.m(x.block.value),
            chip as int,
            *x,
            e,
        ) by {
            assert(at_most(u.k.events[0].int_pre, a.below, most->0 as int));
            assert(a.holds(u, v));
            lemma_port_of_picks(u, q, t, a);
            lemma_value_of_picks(
                u,
                module.m(x.block.value),
                chip as int,
                (*of, *by),
                x.block.rows as int,
                a.run(v),
                entries as int,
            );
            assert(port_has(u, q, rows_by_words(t, a.run(v), entries as int)));
        }
    }
    Ok(())
}

/// The value at a place of a result, held against a port.
fn check_value(
    asked: Asked<'_>,
    of: (&Module, &Steps<'_>),
    port: &PortWire,
    (left, x): (&Left<'_>, &Place),
) -> (r: Result<(), No>)
    requires
        of.1.right() && of.1.it() == *of.0 && asked.right(),
    ensures
        r is Ok ==> !float_format(left.array.element) && !(left.array.element is Bool) && forall|
            u: UnitBytes,
            q: int,
        |
            is_unit(u, asked, *of.0) && 0 <= q < u.k.inputs.len() && #[trigger] u.k.inputs[q]
                == read_port(*port) ==> is_copied(
                u,
                q,
                of.0.m(x.block.value),
                left.chip as int,
                *x,
                left.array.element,
            ),
{
    let e = left.array.element;
    if is_float(e) || matches!(e, Element::Bool) {
        return Err("a copy of floats, whose bits a chip may change");
    }
    if port.pin.is_some() || !port.zero.is_empty() {
        return Err("a port of a pool or a state, or one with zeros in place of numbers");
    }
    if !port.members.words.is_empty() || !is_number(&port.members.linear, 1) {
        return Err("a port that has not one member for each item");
    }
    if port.view.cells.len() != 1 || port.view.cells[0].width != bytes(e) {
        return Err("numbers that are read in another format than the port's");
    }
    match of.1.origin(x.block.value, left.chip)? {
        Origin::Placed(p) => check_rows(asked, of, port, (left.chip, x), &p, e),
        Origin::Picked { of: rows, by } => check_picks(
            asked,
            of,
            port,
            (left.chip, x),
            (&rows, &by),
            e,
        ),
    }
}

/// No launch has more items than the block has rows.
proof fn lemma_items_fit(u: UnitBytes, asked: Asked<'_>, most: int)
    requires
        asked.right() && u.k == read_contract(*asked.contract),
        asked.contract.items.words@.len() == 0,
        at_most(read_asserts(asked.facts@), read_linear(asked.contract.items.linear), most),
    ensures
        forall|args: Args, m: Mem| #[trigger]
            u.starts(args, m) ==> item_count(m, args, u.k) <= most,
{
    asked.lemma_reads();
    assert forall|args: Args, m: Mem| #[trigger] u.starts(args, m) implies item_count(m, args, u.k)
        <= most by {
        assert(ints_hold(u.k.events[0].int_pre, m, args)) by {
            reveal(UnitBytes::starts);
        }
        reveal(at_most);
        reveal_with_fuel(sum_words, 1);
        assert(eval_linear(args, Seq::empty(), read_linear(asked.contract.items.linear)) is Some);
    }
}

/// From what was found to what the copy owes.
proof fn lemma_found_lands(
    u: UnitBytes,
    asked: Asked<'_>,
    of: (&Module, &Steps<'_>),
    out: OutputWire,
    port: PortWire,
    (g, left, x): (int, Left<'_>, Place),
    o: int,
)
    requires
        of.1.right() && of.1.it() == *of.0 && asked.right() && is_unit(u, asked, *of.0),
        is_left(*of.0, of.1.kept_types(), launch_of(u.k), g, left),
        is_place(of.1.values(), asked.codecs@, out.view, left, x),
        asked.contract.items.words@.len() == 0 && at_most(
            read_asserts(asked.facts@),
            read_linear(asked.contract.items.linear),
            x.block.rows as int,
        ),
        !float_format(left.array.element) && !(left.array.element is Bool),
        0 <= o < u.k.outputs.len() && u.k.outputs[o] == read_output(out),
        0 <= copy_source(u.k, o) < u.k.inputs.len(),
        u.k.inputs[copy_source(u.k, o)] == read_port(port) && port.view.codec == out.view.codec,
        is_copied(
            u,
            copy_source(u.k, o),
            of.0.m(x.block.value),
            left.chip as int,
            x,
            left.array.element,
        ),
    ensures
        copy_is_right(u, o),
{
    reveal(read_operand);
    let (q, f) = (copy_source(u.k, o), of.1.values());
    let s = choose|s: PortRows|
        {
            &&& #[trigger] port_has(u, q, s) && value_has(
                u,
                of.0.m(x.block.value),
                left.chip as int,
                x.block.rows as int,
                s,
            )
            &&& is_port_of_rows(u.k.inputs[q], s.count, s.element(u))
            &&& s.count == x.at.count && s.element(u) == left.array.element
        };
    let at = Lies { buffer: left.buffer, first: left.first, element: left.array.element };
    let a = StoredAt { g, at, chip: left.chip as int, result: left.value, c: x.at, b: x.block };
    lemma_left_given(*of.0, of.1.kept_types(), launch_of(u.k), g, left);
    lemma_has_types(of.1);
    lemma_items_fit(u, asked, x.block.rows as int);
    assert(lies_at(u, g, at)) by {
        reveal(lies_at);
        reveal(is_left);
    }
    assert(a.holds(u, f, o)) by {
        reveal(is_place);
        reveal(is_left);
        reveal(is_block);
    }
    assert(u.k.outputs[o].view.codec == u.k.inputs[q].view.codec) by {
        reveal(read_view);
        reveal(read_port);
    }
    lemma_copy_lands(u, f, o, a, s);
    lemma_one_member_out(u, o, a, s);
}

/// The port that an output names, and whether the output is a copy of its format.
fn port_of<'a>(asked: Asked<'a>, o: &OutputWire, p: u64) -> (r: Result<&'a PortWire, No>)
    ensures
        r matches Ok(port) ==> p < asked.contract.inputs@.len() && *port
            == asked.contract.inputs@[p as int] && port.view.codec == o.view.codec,
{
    if p as usize as u64 != p || p as usize >= asked.contract.inputs.len() {
        return Err("a port that the contract has not");
    }
    if o.pin.is_some() {
        return Err("a copy of a port for a request's last row alone");
    }
    if !o.live.is_empty() {
        return Err("a store of keys or values from a port");
    }
    let port = &asked.contract.inputs[p as usize];
    if port.view.codec != o.view.codec {
        return Err("a copy into another format");
    }
    Ok(port)
}

/// **Whether output `o` of the contract, which copies port `p`, has the port's own integers** where
/// its view reads.
#[allow(clippy::ptr_arg, reason = "the statement reads the list")]
pub(crate) fn check_copy(
    asked: Asked<'_>,
    of: (&Module, &Steps<'_>),
    results: &Vec<Left<'_>>,
    copy: (&OutputWire, u64),
) -> (r: Result<(), No>)
    requires
        of.1.right() && of.1.it() == *of.0 && asked.right(),
        forall|g: int|
            0 <= g < results@.len() ==> is_left(
                *of.0,
                of.1.kept_types(),
                read_launch(*asked.launch),
                g,
                #[trigger] results@[g],
            ),
    ensures
        r is Ok ==> forall|u: UnitBytes, n: int|
            is_unit(u, asked, *of.0) && 0 <= n < u.k.outputs.len() && #[trigger] u.k.outputs[n]
                == read_output(*copy.0) && copy_source(u.k, n) == copy.1 ==> copy_is_right(u, n),
{
    proof {
        reveal(read_operand);
    }
    let (o, p) = copy;
    let port = port_of(asked, o, p)?;
    let mut why = "an output into a buffer that the program does not write";
    let mut g = 0;
    while g < results.len()
        invariant
            g <= results.len() && o == copy.0 && p == copy.1,
            of.1.right() && of.1.it() == *of.0 && asked.right(),
            p < asked.contract.inputs@.len() && *port == asked.contract.inputs@[p as int]
                && port.view.codec == o.view.codec,
            forall|g: int|
                0 <= g < results@.len() ==> is_left(
                    *of.0,
                    of.1.kept_types(),
                    read_launch(*asked.launch),
                    g,
                    #[trigger] results@[g],
                ),
        decreases results.len() - g,
    {
        let left = &results[g];
        if o.view.cells.len() == 1 && o.view.cells[0].buffer.0 == left.buffer.0 {
            proof {
                reveal(is_left);
                assert(is_left(
                    *of.0,
                    of.1.kept_types(),
                    read_launch(*asked.launch),
                    g as int,
                    results@[g as int],
                ));
            }
            match find_place(asked, of.1, &o.view, left) {
                Err(no) => why = no,
                Ok(x) => match check_value(asked, of, port, (left, &x)) {
                    Err(no) => why = no,
                    Ok(()) => {
                        proof {
                            lemma_port_read(*asked.contract, p as int);
                            asked.lemma_reads();
                            assert forall|u: UnitBytes, n: int|
                                is_unit(u, asked, *of.0) && 0 <= n < u.k.outputs.len()
                                    && #[trigger] u.k.outputs[n] == read_output(*o) && copy_source(
                                    u.k,
                                    n,
                                ) == p implies copy_is_right(u, n) by {
                                assert(u.k.inputs[p as int] == read_port(*port));
                                lemma_found_lands(u, asked, of, *o, *port, (g as int, *left, x), n);
                            }
                        }
                        return Ok(());
                    },
                },
            }
        }
        g += 1;
    }
    Err(why)
}

/// A port of the contract, as its data has it.
proof fn lemma_port_read(c: coral_plan_schema::data::ContractWire, p: int)
    requires
        0 <= p < c.inputs@.len(),
    ensures
        p < read_contract(c).inputs.len(),
        read_contract(c).inputs[p] == read_port(c.inputs@[p]),
{
    reveal(read_contract);
}

} // verus!
