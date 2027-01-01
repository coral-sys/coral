//! **A value of the module is what a port reads** (`port_is`), whichever node takes it. The check
//! goes back from the value over the module's own steps, a shape, a part, bits read as numbers, to
//! an argument of the program ([`super::origin`]), which the launch gives a pointer to that very
//! array; and it finds the run of the array that the port's view reads (`stands`, on the contract's
//! own view). The two runs have to be one.
//!
//! **What it shows** (`check_port`): if it says yes, `port_is` holds of the port, the chip and
//! the value, in every unit that is this module for this contract (`port_right`). What the two runs
//! have to do with each other is in [`shown`].
#[cfg(verus_keep_ghost)]
use super::asked::array_at;
use super::asked::{Asked, No};
#[cfg(verus_keep_ghost)]
use super::held::read_so;
use super::origin::{are_rows, Origin, ArgumentNumbers, Steps};
#[cfg(verus_keep_ghost)]
use super::origin::{is_picked, is_placed};
#[cfg(verus_keep_ghost)]
use super::outputs::lemma_items_below;
#[cfg(verus_keep_ghost)]
use super::tables::reads_codecs;
#[cfg(verus_keep_ghost)]
use super::unit::{SeenAs, ValueSeen};
use crate::builder::same_element;
#[cfg(verus_keep_ghost)]
use crate::compose::dense::{
    picked::{reads_picked, run_of_words},
    rows::{reads_columns, run_of_columns},
};
use crate::compose::dense::{stands, Columns, Stands, Starts};
#[cfg(verus_keep_ghost)]
use crate::compose::formats::names_format;
use crate::compose::formats::{bytes, format_of, has_words};
#[cfg(verus_keep_ghost)]
use crate::compose::ranges::at_most;
use crate::compose::ranges::most_said;
use crate::emit::OperatorInput;
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::ByteReading,
    num::width,
    readings::{reads_by, CellReading},
    unit::*,
    wire::*,
};
use crate::meaning::{border::Program, readings::is_power_format, HloMeaning};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    compose::*, module::taken_of, outputs::as_port, picked::*, ports::*, rows::*,
    table_reads::lemma_made_row, words::has_numbers,
};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::{ContractWire, RegisteredSpecWire};
use coral_plan_schema::data::{PortWire, ViewWire};
use coral_plan_schema::ids::BufferIxWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{eval_linear, BufferId};
#[cfg(verus_keep_ghost)]
use shown::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

pub mod blocks;
pub(crate) mod bounded;
pub mod some;
pub mod shown;
pub(crate) mod weighed;
pub mod words;

verus! {

/// **To every item that port `p` has something for, that is what `x` is on chip `chip`**: one
/// tensor, or a list's.
#[verifier::opaque]
pub(crate) open spec fn port_is(u: Lowered, p: int, chip: int, x: OperandMeaning) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) ==> {
            let ts = tensors_at(x, u.start(r), chip, i);
            ts is Some && port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) == ts
        }
}

/// **An operand that is such a port, of a node on its chip, is that value.**
pub(crate) proof fn lemma_port_operand(u: Lowered, b: int, a: int, p: nat, x: OperandMeaning)
    requires
        0 <= b < u.k.body.len() && 0 <= a < u.k.body[b].args.len(),
        u.k.body[b].args[a] == Operand::Input(p) && p < u.k.inputs.len(),
        port_is(u, p as int, u.nodes[b].chip, x),
    ensures
        u.operand_is(b, a, x),
{
    reveal(tensors_at);
    reveal(Lowered::operand_is);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) implies u.operand_there((r, i), (b, a), x, u.nodes[b].chip) by {
        reveal(port_is);
        assert(u.item(r, i));
        let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
        assert(ins[p as int] == port_tensors(
            u.sem.codecs,
            r.m0,
            r.args,
            u.k.inputs[p as int],
            i,
        )->0);
    }
}

// ---------------------------------------------------------------- What the check promises
/// `u` is a unit of this program for this contract, by a model and a reading of bytes that the
/// plan's codecs stand for.
pub(crate) open spec fn is_held(
    u: Lowered,
    program: Program,
    c: ContractWire,
    codecs: Seq<RegisteredSpecWire>,
) -> bool {
    &&& u.p == program && u.k == read_contract(c)
    &&& u.rd.codecs == u.sem.codecs && reads_codecs(u.rd, codecs)
}

/// **Port `p` reads on the chip what `x` is**, whatever the model and the reading of bytes.
#[verifier::opaque]
pub(crate) open spec fn port_right(
    program: Program,
    c: ContractWire,
    codecs: Seq<RegisteredSpecWire>,
    (p, chip): (int, int),
    x: OperandMeaning,
) -> bool {
    forall|u: Lowered| #[trigger] is_held(u, program, c, codecs) ==> port_is(u, p, chip, x)
}

// ---------------------------------------------------------------- What the check reads
/// Where the launch's pointer for such an argument goes: the buffer and the byte.
pub(crate) fn begins(asked: Asked<'_>, steps: &Steps<'_>, at: &ArgumentNumbers) -> (r: Result<
    (BufferIxWire, i64),
    No,
>)
    ensures
        asked.right() ==> (r matches Ok(to) ==> forall|u: Lowered| #[trigger]
            is_held(u, steps.it().program(), *asked.contract, asked.codecs@) ==> at.is_in(
                u,
                array_at(to.0, to.1, at.kept),
            )),
{
    let module = steps.whole();
    if at.take >= module.takes.len() {
        return Err("an argument that the program has not");
    }
    match asked.pointer(module.takes[at.take].slot) {
        Err(why) => Err(why),
        Ok(to) => {
            proof {
                if asked.right() {
                    asked.lemma_reads();
                    let program = module.program();
                    let t = at.take as int;
                    assert(program.takes[t] == taken_of(module.takes@[t]));
                    assert(array_at(to.0, to.1, at.kept).element == at.kept);
                }
            }
            Ok(to)
        },
    }
}

/// The port has one member an item, no pin and no zeros in place of numbers.
fn is_plain_port(port: &PortWire) -> (r: bool)
    ensures
        r ==> reads_view(read_port(*port), read_view(port.view)),
{
    let l = &port.members.linear;
    let plain = port.pin.is_none() && port.zero.is_empty() && port.members.words.is_empty()
        && l.constant == 1 && l.terms.is_empty() && l.stride_terms.is_empty();
    proof {
        if plain {
            reveal(read_port);
            let (p, v) = (read_port(*port), read_view(port.view));
            assert(p.members.linear.terms =~= Seq::empty());
            assert(p.members.linear.stride_terms =~= Seq::empty());
            assert(p.members.words =~= Seq::empty());
            assert(p.members == as_port(v).members);
        }
    }
    plain
}

/// The format of the numbers of a view, if a value of `element` has them as they are.
pub(crate) fn has_format(asked: Asked<'_>, view: &ViewWire, element: Element) -> (r: bool)
    ensures
        r ==> forall|rd: ByteReading| #[trigger]
            reads_codecs(rd, asked.codecs@) ==> (rd.codec)(element) == read_view(*view).codec
                && has_numbers(rd, element),
{
    match format_of(asked.codecs, view.codec) {
        Some(format) => {
            proof {
                let n = view.codec as int;
                assert forall|rd: ByteReading| #[trigger] reads_codecs(rd, asked.codecs@) implies (
                rd.codec)(format) == read_view(*view).codec && has_numbers(rd, format) by {
                    reveal(reads_codecs);
                    reveal(read_view);
                    assert(names_format(asked.codecs@[n].id@, format));
                }
            }
            same_element(format, element)
        },
        None => false,
    }
}

/// Whether the view's codec reads each byte as the power of two that it names.
pub(crate) fn has_powers(asked: Asked<'_>, view: &ViewWire) -> (r: bool)
    ensures
        r ==> forall|rd: ByteReading| #[trigger]
            reads_codecs(rd, asked.codecs@) ==> reads_by(
                rd,
                read_view(*view).codec,
                CellReading::Power,
            ),
{
    if view.codec >= asked.codecs.len() as u64 || !is_power_format(
        &asked.codecs[view.codec as usize],
    ) {
        return false;
    }
    proof {
        assert forall|rd: ByteReading| #[trigger] reads_codecs(rd, asked.codecs@) implies reads_by(
            rd,
            read_view(*view).codec,
            CellReading::Power,
        ) by {
            lemma_made_row(rd, asked.codecs@, view.codec as int, CellReading::Power);
            reveal(read_view);
        }
    }
    true
}

/// How many items a launch has at the most, if that is no more than `rows`.
pub(crate) fn has_room(asked: Asked<'_>, rows: u64) -> (r: bool)
    ensures
        asked.right() && r ==> forall|u: Lowered|
            u.k == read_contract(*asked.contract) ==> #[trigger] has_rows_for(u, rows as int),
{
    match asked.most_items() {
        Ok(most) => {
            proof {
                if asked.right() && most <= rows {
                    asked.lemma_reads();
                    assert forall|u: Lowered|
                        u.k == read_contract(*asked.contract) implies #[trigger] has_rows_for(
                        u,
                        rows as int,
                    ) by {
                        reveal(has_rows_for);
                        assert forall|r: ProgramLaunch, i: int| #[trigger]
                            u.item(r, i) && u.happened(r) implies i < rows by {
                            lemma_items_below(u, r, i, most as int);
                        }
                    }
                }
            }
            most <= rows
        },
        Err(_) => false,
    }
}

/// **Whether operand `x` of a node on chip `chip` is what port `p` reads**: its numbers, or, with
/// `bits_of`, the numbers of that type whose bits it has.
pub(crate) fn check_port(
    asked: Asked<'_>,
    steps: &Steps<'_>,
    (p, chip): (usize, u64),
    x: OperatorInput,
    bits_of: Option<Element>,
) -> (r: Result<(), No>)
    requires
        p < asked.contract.inputs@.len(),
    ensures
        asked.right() && steps.right() && r is Ok ==> port_right(
            steps.it().program(),
            *asked.contract,
            asked.codecs@,
            (p as int, chip as int),
            read_so(steps.values(), x, bits_of),
        ),
{
    let port = &asked.contract.inputs[p];
    if !is_plain_port(port) {
        return Err(
            "a port of a pool or a state, one with zeros in place of numbers, or not of one member",
        );
    }
    let v = match &x {
        OperatorInput::Rows(v) => *v,
        OperatorInput::Flat(v) => *v,
    };
    let origin = match steps.numbers_seen(v, chip, bits_of) {
        Ok(origin) => origin,
        Err(why) => return Err(why),
    };
    let of = match &origin {
        Origin::Placed(of) => of,
        Origin::Picked { of, .. } => of,
    };
    let to = match begins(asked, steps, of) {
        Ok(to) => to,
        Err(why) => return Err(why),
    };
    let view = &port.view;
    if view.cells.len() != 1 || view.cells[0].buffer.0 != to.0.0 {
        return Err("a value of another buffer than the port's");
    }
    // The numbers are read as the port's codec has them, from elements of the cell's width.

    if !has_format(asked, view, of.element) || view.cells[0].width != bytes(of.element) {
        return Err("numbers that are read in another format than the port's");
    }
    proof {
        lemma_one_cell_read(*view);
    }
    let ghost program = steps.it().program();
    let ghost z = (ValueSeen { value: v, bits_of, of: SeenAs::Itself }).meaning(steps.values());
    match &origin {
        Origin::Placed(at) => {
            let starts = Starts { array: to.1, table: 0 };
            let found = match stands(view, &asked.contract.items.linear, starts) {
                Ok(found) => found,
                Err(why) => return Err(why),
            };
            let rows = match &x {
                OperatorInput::Rows(_) => true,
                OperatorInput::Flat(_) => false,
            };
            match (found, rows) {
                (Stands::Rows(c), true) => check_rows(
                    asked,
                    (port, p),
                    (at, to),
                    (c, false),
                    Ghost((steps.right(), program, chip as int, z)),
                ),
                // Of a view that all items share, its one row, if there is one item.
                (Stands::Shared { first, count }, true) => check_rows(
                    asked,
                    (port, p),
                    (at, to),
                    (Columns { width: 0, row: 0, first, count }, true),
                    Ghost((steps.right(), program, chip as int, z)),
                ),
                (Stands::Shared { first, count }, false) => check_flat(
                    asked,
                    (port, p),
                    (at, to),
                    (first, count),
                    Ghost((steps.right(), program, chip as int, z)),
                ),
                _ => Err("rows of another kind than the port's"),
            }
        },
        Origin::Picked { of, by } => {
            let table = match begins(asked, steps, by) {
                Ok(table) => table,
                Err(why) => return Err(why),
            };
            match &x {
                OperatorInput::Rows(_) => check_picked(
                    asked,
                    (port, p),
                    (of, to),
                    (by, table),
                    Ghost((steps.right(), program, chip as int, z)),
                ),
                OperatorInput::Flat(_) => Err("rows that numbers name, taken as one array"),
            }
        },
    }
}

/// What the parts of the check have of the value: whether anything is known of the module, the
/// program, the chip, and the value.
pub(crate) type SeenBy = (bool, Program, int, HloMeaning);

/// What every part starts from: the port is a plain one, and the value's array is the view's.
spec fn starts_from(
    asked: Asked<'_>,
    (port, p): (PortWire, int),
    at: ArgumentNumbers,
    to: (BufferIxWire, i64),
    program: Program,
) -> bool {
    let v = read_view(port.view);
    &&& 0 <= p < asked.contract.inputs@.len() && asked.contract.inputs@[p] == port
    &&& reads_view(read_port(port), v) && v.cells.len() == 1
    &&& v.cells[0].buffer == BufferId(to.0.0 as nat) && v.cells[0].dtype.width == width(at.element)
    &&& forall|rd: ByteReading| #[trigger]
        reads_codecs(rd, asked.codecs@) ==> (rd.codec)(at.element) == v.codec && has_numbers(
            rd,
            at.element,
        )
    &&& forall|u: Lowered| #[trigger]
        is_held(u, program, *asked.contract, asked.codecs@) ==> at.is_in(
            u,
            array_at(to.0, to.1, at.kept),
        )
}

/// Rows of its own; with `shared` the one row of a view that all items share, for one item.
fn check_rows(
    asked: Asked<'_>,
    (port, p): (&PortWire, usize),
    (at, to): (&ArgumentNumbers, (BufferIxWire, i64)),
    (c, shared): (Columns, bool),
    seen: Ghost<SeenBy>,
) -> (r: Result<(), No>)
    requires
        asked.right() && seen@.0 ==> {
            &&& starts_from(asked, (*port, p as int), *at, to, seen@.1)
            &&& is_placed(seen@.1, seen@.3, seen@.2, *at)
            &&& reads_columns(read_view(port.view), c, shared, to.1 as int)
        },
        shared ==> c.width == 0 && c.row == 0,
    ensures
        asked.right() && seen@.0 && r is Ok ==> port_right(
            seen@.1,
            *asked.contract,
            asked.codecs@,
            (p as int, seen@.2),
            OperandMeaning::Rows(seen@.3),
        ),
{
    let other = "other numbers of the array than the port's";
    let first = match c.row.checked_mul(c.width) {
        Some(n) => match n.checked_add(c.first) {
            Some(first) => first,
            None => return Err(other),
        },
        None => return Err(other),
    };
    if !are_rows(at, c.width, first, c.count) {
        return Err(other);
    }
    if shared && at.shape[0] != 1 {
        return Err("rows of its own for each item, of which the port has one for all");
    }
    if !has_room(asked, at.shape[0]) {
        return Err("more items than the value has rows");
    }
    proof {
        let (known, program, chip, z) = seen@;
        if asked.right() && known {
            reveal(port_right);
            let x = OperandMeaning::Rows(z);
            assert forall|u: Lowered| #[trigger]
                is_held(u, program, *asked.contract, asked.codecs@) implies port_is(
                u,
                p as int,
                chip,
                x,
            ) by {
                let v = read_view(port.view);
                let run = run_of_columns(v, c, shared, at.element, to.1 as int);
                let a = array_at(to.0, to.1, at.kept);
                lemma_port_read(asked, u, *port, p as int);
                lemma_same_port(u.rd, u.k.inputs[p as int], v);
                assert(stands_in(as_port(v), u.rd, run)) by {
                    reveal(reads_columns);
                }
                assert forall|i: int, e: int|
                    0 <= i < at.shape@[0] && 0 <= e < run.count implies #[trigger] at.element_at(
                    i,
                    e,
                ) == number_at(run, i, e) by {
                    lemma_run_places(c.row as int, c.width as int, i);
                    lemma_mul_basics(i);
                }
                assert(at.read(a) == run.array);
                lemma_rows_are_port(u, (p as int, chip), z, (*at, a), run);
            }
        }
    }
    Ok(())
}

/// An array that all items share.
fn check_flat(
    asked: Asked<'_>,
    (port, p): (&PortWire, usize),
    (at, to): (&ArgumentNumbers, (BufferIxWire, i64)),
    (first, count): (u64, u64),
    seen: Ghost<SeenBy>,
) -> (r: Result<(), No>)
    requires
        asked.right() && seen@.0 ==> {
            &&& starts_from(asked, (*port, p as int), *at, to, seen@.1)
            &&& is_placed(seen@.1, seen@.3, seen@.2, *at)
            &&& reads_columns(
                read_view(port.view),
                Columns { width: 0, row: 0, first, count },
                true,
                to.1 as int,
            )
        },
    ensures
        asked.right() && seen@.0 && r is Ok ==> port_right(
            seen@.1,
            *asked.contract,
            asked.codecs@,
            (p as int, seen@.2),
            OperandMeaning::Flat(seen@.3),
        ),
{
    let all = match at.count() {
        Some(n) => n == count,
        None => false,
    };
    if !at.in_a_row() || !all || at.origin != first {
        return Err("other numbers of the array than the port's");
    }
    proof {
        let (known, program, chip, z) = seen@;
        if asked.right() && known {
            reveal(port_right);
            let x = OperandMeaning::Flat(z);
            assert forall|u: Lowered| #[trigger]
                is_held(u, program, *asked.contract, asked.codecs@) implies port_is(
                u,
                p as int,
                chip,
                x,
            ) by {
                let v = read_view(port.view);
                let c = Columns { width: 0, row: 0, first, count };
                let run = run_of_columns(v, c, true, at.element, to.1 as int);
                let a = array_at(to.0, to.1, at.kept);
                lemma_port_read(asked, u, *port, p as int);
                lemma_same_port(u.rd, u.k.inputs[p as int], v);
                assert(stands_in(as_port(v), u.rd, run)) by {
                    reveal(reads_columns);
                }
                assert(at.read(a) == run.array);
                lemma_flat_is_port(u, (p as int, chip), z, (*at, a), run);
            }
        }
    }
    Ok(())
}

/// Rows that index words name.
fn check_picked(
    asked: Asked<'_>,
    (port, p): (&PortWire, usize),
    (of, to): (&ArgumentNumbers, (BufferIxWire, i64)),
    (by, table): (&ArgumentNumbers, (BufferIxWire, i64)),
    seen: Ghost<SeenBy>,
) -> (r: Result<(), No>)
    requires
        asked.right() && seen@.0 ==> {
            &&& starts_from(asked, (*port, p as int), *of, to, seen@.1)
            &&& is_picked(seen@.1, seen@.3, seen@.2, *of, *by)
            &&& forall|u: Lowered| #[trigger]
                is_held(u, seen@.1, *asked.contract, asked.codecs@) ==> by.is_in(
                    u,
                    array_at(table.0, table.1, by.kept),
                )
        },
    ensures
        asked.right() && seen@.0 && r is Ok ==> port_right(
            seen@.1,
            *asked.contract,
            asked.codecs@,
            (p as int, seen@.2),
            OperandMeaning::Rows(seen@.3),
        ),
{
    let starts = Starts { array: to.1, table: table.1 };
    let (c, index, below) = match stands(&port.view, &asked.contract.items.linear, starts) {
        Ok(Stands::Picked { columns, index, below }) => (columns, index, below),
        Ok(_) => return Err("rows of another kind than the port's"),
        Err(why) => return Err(why),
    };
    if index.table.0 != table.0.0 || !has_words(by.kept, index.kind) {
        return Err("row numbers of another table than the port's");
    }
    if !same_element(by.element, by.kept) || by.shape.len() != 1 || by.strides.len() != 1 {
        return Err("row numbers that are read as something else");
    }
    if c.count == 0 || !are_rows(of, c.width, c.first, c.count) || by.origin != index.column {
        return Err("other numbers of the array than the port's");
    }
    let steps_match = match index.width {
        Some(words) => by.strides[0] == words,
        None => by.strides[0] == 0,
    };
    if by.shape[0] > 1 && !steps_match {
        return Err("other row numbers of the table than the port's");
    }
    let rows = of.shape[0];
    let inside = match most_said(asked.facts, &below) {
        Some(most) => most <= 0 || most as u64 <= rows,
        None => false,
    };
    if !inside || rows > i32::MAX as u64 {
        return Err("a row number that may name a row that the array has not");
    }
    if !has_room(asked, by.shape[0]) {
        return Err("more items than the value has rows");
    }
    proof {
        let (known, program, chip, z) = seen@;
        if asked.right() && known {
            reveal(port_right);
            let x = OperandMeaning::Rows(z);
            assert forall|u: Lowered| #[trigger]
                is_held(u, program, *asked.contract, asked.codecs@) implies port_is(
                u,
                p as int,
                chip,
                x,
            ) by {
                let v = read_view(port.view);
                let run = run_of_words(v, c, index, of.element, by.kept, starts);
                let limit = WordLimit { below: read_linear(below), entries: rows as int };
                lemma_port_read(asked, u, *port, p as int);
                lemma_same_port(u.rd, u.k.inputs[p as int], v);
                assert(stands_picked(as_port(v), u.rd, run, limit.below)) by {
                    reveal(reads_picked);
                }
                let it = PickedPort {
                    of: *of,
                    a: array_at(to.0, to.1, of.kept),
                    by: *by,
                    t: array_at(table.0, table.1, by.kept),
                    run,
                    limit,
                };
                assert(it.agrees()) by {
                    assert(of.read(it.a) == run.array);
                    assert(by.read(it.t) == run.table);
                    assert forall|n: int, e: int|
                        0 <= n < of.shape@[0] && 0 <= e
                            < run.count implies #[trigger] of.element_at(n, e) == run.first + n
                        * run.width + e by {}
                }
                assert(fits_always(u, limit)) by {
                    lemma_fits(asked, u, limit);
                }
                lemma_picked_is_port(u, (p as int, chip), z, it);
            }
        }
    }
    Ok(())
}

/// The view that the data denotes has the one cell.
pub(crate) proof fn lemma_one_cell_read(view: ViewWire)
    requires
        view.cells@.len() == 1,
    ensures
        ({
            let (cells, cell) = (read_view(view).cells, view.cells@[0]);
            &&& cells.len() == 1 && cells[0].buffer == BufferId(cell.buffer.0 as nat)
            &&& cells[0].dtype.width == cell.width
        }),
{
    reveal(read_view);
    assert(read_view(view).cells[0] == read_cell(view.cells@[0]));
}

/// The contract that the data denotes has the port.
pub(crate) proof fn lemma_port_read(asked: Asked<'_>, u: Lowered, port: PortWire, p: int)
    requires
        u.k == read_contract(*asked.contract),
        0 <= p < asked.contract.inputs@.len() && asked.contract.inputs@[p] == port,
    ensures
        0 <= p < u.k.inputs.len() && u.k.inputs[p] == read_port(port),
{
    reveal(read_contract);
}

/// What the contract's facts say of a sum holds in each launch.
pub(crate) proof fn lemma_fits(asked: Asked<'_>, u: Lowered, limit: WordLimit)
    requires
        asked.right() && u.k == read_contract(*asked.contract) && 0 <= limit.entries,
        exists|most: int| #[trigger]
            at_most(read_asserts(asked.facts@), limit.below, most) && most <= limit.entries,
    ensures
        fits_always(u, limit),
{
    asked.lemma_reads();
    let most = choose|most: int| #[trigger]
        at_most(read_asserts(asked.facts@), limit.below, most) && most <= limit.entries;
    reveal(fits_always);
    assert forall|r: ProgramLaunch| #[trigger] u.happened(r) implies limit.fits(r.args) by {
        assert(ints_hold(u.k.events[0].int_pre, r.m0, r.args)) by {
            reveal(Lowered::happened);
        }
        reveal(WordLimit::fits);
        assert forall|i: int, e: int| #[trigger]
            eval_linear(r.args, point_of(i, e), limit.below) matches Some(b) ==> b
                <= limit.entries by {
            reveal(at_most);
        }
    }
}

} // verus!
