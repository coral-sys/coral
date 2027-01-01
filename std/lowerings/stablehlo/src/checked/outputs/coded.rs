//! **Bytes that stand for a node's numbers**: a row that is kept in codes has for the node
//! `coral/mx-codes` a byte a number, and for `coral/mx-scales` a byte a group. In the module the
//! node's value is numbers, and what is stored is another value. The note of the packing
//! ([`CodedNote`]) joins the two, and here the bytes are read as the node's row, by the codec that
//! the contract's output names.
//!
//! The note speaks of a row whose numbers are all known. Which row that is the note says too: the
//! one that the rounding was made of, a port's or an earlier node's (`check_whole_row`).
//!
//! A store of entries has the same of the rows that a list names (`check_coded_entries`): there the
//! node and the row that it rounds are both made for these items alone.
//!
//! Codes that are stored without their scales have a note of their own ([`CodesNote`]): there each
//! byte speaks for itself, and nothing is asked of the row.
//!
//! **A scale's byte is known only for a power of two that a byte names.** That each scale is one
//! follows from the operator and its words, for a row that the statement asks (`none_left_out`).
//! So the codes need nothing of the plan's operators and the scales do.
use super::*;
#[cfg(verus_keep_ghost)]
use super::{
    entry_runs::{is_made_by, listed_row, listed_rows},
    row_runs::{
        is_owed, node_reads, own_row, own_rows, read_in_each, read_there, row_is_read, row_stands,
    },
};
use super::entry_runs::find_made;
use crate::checked::coded::{CodedNote, CodesNote};
#[cfg(verus_keep_ghost)]
use crate::checked::{
    for_some::{full_of, SomeSeen},
    ports::shown::has_rows_for,
};
#[cfg(verus_keep_ghost)]
use crate::checked::held::read_so;
#[cfg(verus_keep_ghost)]
use crate::checked::note::all_hold;
use crate::checked::note::LoweringNote;
use crate::checked::ports::check_port;
#[cfg(verus_keep_ghost)]
use crate::checked::ports::{is_held, port_is, port_right};
#[cfg(verus_keep_ghost)]
use crate::checked::tables::same_rows;
use crate::emit::OperatorInput;
use crate::ir::is_float;
use crate::meaning::readings::is_power_format;
#[cfg(verus_keep_ghost)]
use crate::meaning::readings::{is_value_row, reads_by, CellReading};
use crate::proofs::operators::{known_operator, ProvedOperator};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    for_some::{entry_is, gathered},
    coded_rows::{are_codes_of, is_code_of, names_scale, packed_at, packs, row_known, PackedRows},
    operators::{reads_operators, stands_for as operator_stands_for},
    rounded_node::{is_named, lemma_rounds_its_row, lemma_scales_are_named, rounds_its_row},
    rows_output::{reads_as, OfItem},
    table_reads::lemma_made_row,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_math::field::pow2_real;
#[cfg(verus_keep_ghost)]
use coral_op_quant::mx_parts::{MxScales, PartOp};
#[cfg(verus_keep_ghost)]
use coral_spec::model::{
    eval::{CodecId, Scalar},
    graph::OpId,
};

verus! {

// ---------------------------------------------------------------- What a byte reads as
/// **Bytes that have the bits of a number in the 8-bit format read as it**, by the codec that reads
/// those bits.
proof fn lemma_code_reads(rd: ByteReading, c: CodecId, q: real)
    requires
        c == (rd.codec)(Element::F8E4M3Fn),
    ensures
        reads_as(rd, (Element::U8, c), HloNum::Held(Element::F8E4M3Fn, q), q),
{
    reveal(reads_as);
}

/// **The byte `n` reads as the power of two that it names.**
proof fn lemma_scale_reads(rd: ByteReading, c: CodecId, n: int)
    requires
        reads_by(rd, c, CellReading::Power) && 0 <= n < 255,
    ensures
        reads_as(rd, (Element::U8, c), HloNum::Int(n), pow2_real(n - 127)),
{
    let (e, by) = (Element::U8, CellReading::Power);
    assert forall|b: Seq<u8>|
        b.len() == width(e) && #[trigger] holds_element(rd, e, HloNum::Int(n), b) implies (
    rd.codecs.decode)(c, 0, seq![b]) == Scalar::Finite(pow2_real(n - 127)) by {
        let bytes = seq![b];
        reveal(reads_by);
        assert(by.cells() =~= seq![e]);
        assert(bytes.len() == by.cells().len() && bytes[0].len() == width(by.cells()[0]));
        let read = Seq::new(by.cells().len(), |k: int| element_of(rd, by.cells()[k], bytes[k]));
        assert((rd.codecs.decode)(c, 0, bytes) == by.number(read));
        assert(read[0] == HloNum::Int(n));
    }
    reveal(reads_as);
}

// ---------------------------------------------------------------- What is taken for granted
/// In launch `r` row `q` of the value is item `i`'s row of node `j`, each number as it is.
#[verifier::opaque]
pub(crate) open spec fn has_numbers_there(
    (u, j): (Lowered, int),
    (v, chip): (HloMeaning, int),
    (r, i, q): (ProgramLaunch, int, int),
    long: int,
) -> bool {
    let want = row_of((u.nodes[j].m)(u.start(r)), u.nodes[j].chip, i);
    want.len() == long && forall|n: int|
        0 <= n < long ==> #[trigger] cell(v(u.start(r)), chip, q, n) == HloNum::Real(want[n])
}

/// The row that was rounded is known there, if the bytes ask for one.
pub(crate) open spec fn knows_row(
    row: Option<HloMeaning>,
    w: RunStart,
    (chip, q): (int, int),
) -> bool {
    row matches Some(row) ==> is_row(row(w), chip, q)
}

/// What a value of the module means, if there is one.
pub(crate) open spec fn meant(f: NotedModule, v: Option<Val>) -> Option<HloMeaning> {
    match v {
        Some(v) => Some(f.it().m(v)),
        None => None,
    }
}

/// **The bytes `v` are read as node `j`'s row** in each of `rows` rows where `value` has the node's
/// numbers and those of `row`, the row that was rounded, are all known. `None`: each byte speaks
/// for itself, and of no row anything is asked.
#[verifier::opaque]
pub(crate) open spec fn bytes_are_read(
    (u, j): (Lowered, int),
    (row, value, v): (Option<HloMeaning>, HloMeaning, HloMeaning),
    rows: int,
    (c, long): (CodecId, int),
) -> bool {
    forall|r: ProgramLaunch, i: int, q: int, chip: int|
        0 <= q < rows && knows_row(row, u.start(r), (chip, q)) && is_owed(u, r, i, j, chip)
            && #[trigger] has_numbers_there((u, j), (value, chip), (r, i, q), long) ==> row_is_read(
            (u, j),
            (v, chip),
            (r, i, q),
            (Element::U8, c),
            long,
        )
}

/// What is known up to a later node is known up to an earlier one.
proof fn lemma_known_before(u: Lowered, r: ProgramLaunch, i: int, (n, m): (int, int))
    requires
        u.request_known(r, i, m) && n <= m,
    ensures
        u.request_known(r, i, n),
{
    reveal(Lowered::request_known);
    reveal(Lowered::nodes_known);
    reveal(none_left_out);
}

// ---------------------------------------------------------------- The row that a rounding is made
// of
/// Chip `chip` knows each number of item `i`'s row of value `v`, wherever the request is known up
/// to node `j`.
#[verifier::opaque]
pub(crate) open spec fn has_whole_row(u: Lowered, j: int, (v, chip): (HloMeaning, int)) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && #[trigger] u.request_known(r, i, j) ==> is_row(
            v(u.start(r)),
            chip,
            i,
        )
}

/// It is so in each unit that the check speaks of.
#[verifier::opaque]
pub(crate) open spec fn whole_row_in_each(
    f: NotedModule,
    c: ContractWire,
    tables: Tables,
    who: WhoHasWhat,
    j: int,
    (v, chip): (Val, u64),
) -> bool {
    forall|u: Lowered| #[trigger]
        unit_of_check(f, c, tables, who, u) && joins_everywhere(u, f.noted(), who)
            ==> has_whole_row(u, j, (f.it().m(v), chip as int))
}

/// A value that has a node's row has it whole.
proof fn lemma_whole_by_node(
    u: Lowered,
    (k, j): (int, int),
    (v, chip): (HloMeaning, int),
    (e, long): (Element, int),
)
    requires
        0 <= k < j && has_it_too(u, k, chip) && has_node(u, k, v, chip, (e, e), long),
        forall|w: RunStart|
            (#[trigger] v(w)).ty.shape.len() == 2 && v(w).ty.shape[1] == long && v(w).ty.element
                == e,
    ensures
        has_whole_row(u, j, (v, chip)),
{
    reveal(has_whole_row);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && #[trigger] u.request_known(r, i, j) implies is_row(
        v(u.start(r)),
        chip,
        i,
    ) by {
        let w = u.start(r);
        lemma_known_before(u, r, i, (k + 1, j));
        lemma_known_is_asked(u, r, i, k, chip);
        assert(has_row_there(u, (r, i, k), v, chip, (e, e), long)) by {
            reveal(has_node);
        }
        reveal(has_row_there);
        reveal(is_row);
        let want = row_of((u.nodes[k].m)(w), u.nodes[k].chip, i);
        assert forall|n: int| 0 <= n < v(w).ty.shape[1] implies is_known(
            v(w).ty.element,
            #[trigger] cell(v(w), chip, i, n),
        ) by {
            assert(stands_for(w.decode, cell(v(w), chip, i, n), (e, e), want[n]));
            reveal(rebitten);
        }
    }
}

/// And so has one that a port reads.
proof fn lemma_whole_by_port(u: Lowered, j: int, p: int, (v, chip): (HloMeaning, int))
    requires
        port_is(u, p, chip, OperandMeaning::Rows(v)),
    ensures
        has_whole_row(u, j, (v, chip)),
{
    reveal(tensors_at);
    reveal(has_whole_row);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && #[trigger] u.request_known(r, i, j) implies is_row(
        v(u.start(r)),
        chip,
        i,
    ) by {
        reveal(port_is);
        reveal(tensor_of);
        assert(u.item(r, i));
        assert(tensors_at(OperandMeaning::Rows(v), u.start(r), chip, i) is Some);
    }
}

/// Whether what the contract names here, a port or a node before `j`, is value `row` on the chip.
fn check_source(
    asked: Asked<'_>,
    (f, steps): (&NotedModule, &Steps<'_>),
    who: &WhoHasWhat,
    (source, j): (&OperandWire, u64),
    (row, chip): (Val, u64),
) -> (r: Result<(), No>)
    requires
        asked.right() && steps.right() && steps.it() == f.it() && steps.values() == f.values(),
        who.nodes@.len() == asked.contract.body@.len() && chip < f.it().chips,
    ensures
        r is Ok ==> whole_row_in_each(
            *f,
            *asked.contract,
            asked.tables(),
            *who,
            j as int,
            (row, chip),
        ),
{
    let ghost c = *asked.contract;
    match source {
        OperandWire::Input(p) => {
            if *p >= asked.contract.inputs.len() as u64 {
                return Err("a port that the contract has not");
            }
            let of = OperatorInput::Rows(row);
            check_port(asked, steps, (*p as usize, chip), of, None)?;
            proof {
                reveal(whole_row_in_each);
                let m = f.it().m(row);
                assert(read_so(steps.values(), of, None) == OperandMeaning::Rows(m));
                assert forall|u: Lowered| #[trigger]
                    unit_of_check(*f, c, asked.tables(), *who, u) && joins_everywhere(
                        u,
                        f.noted(),
                        *who,
                    ) implies has_whole_row(u, j as int, (m, chip as int)) by {
                    reveal(port_right);
                    assert(is_held(u, steps.it().program(), c, asked.codecs@));
                    lemma_whole_by_port(u, j as int, *p as int, (m, chip as int));
                }
            }
            Ok(())
        },
        OperandWire::Body(k) => {
            if *k >= j {
                return Err("a node that comes later");
            }
            let Some(t) = steps.ty(row) else {
                return Err("a value that the module has not");
            };
            let e = t.element;
            if !is_float(e) {
                return Err("a row that is no numbers");
            }
            check_held(asked, (f, steps), who, *k, (row, chip), (e, e))?;
            proof {
                reveal(whole_row_in_each);
                let (m, g) = (f.it().m(row), f.values());
                let long = g.ty(row).shape[1] as int;
                lemma_has_types(steps);
                assert((g.m)(row) == m && g.has(row) && g.ty(row).element == e);
                assert forall|w: RunStart| (#[trigger] m(w)).ty == g.ty(row) by {
                    reveal(has_types);
                    assert((g.m)(row)(w).ty == g.ty(row));
                }
                assert forall|u: Lowered| #[trigger]
                    unit_of_check(*f, c, asked.tables(), *who, u) && joins_everywhere(
                        u,
                        f.noted(),
                        *who,
                    ) implies has_whole_row(u, j as int, (m, chip as int)) by {
                    reveal(has_node_in_each);
                    let of = (*k as int, j as int);
                    lemma_whole_by_node(u, of, (m, chip as int), (e, long));
                }
            }
            Ok(())
        },
        _ => Err("a rounding of rows that are neither a port's nor a node's"),
    }
}

/// **Whether value `row` is the whole row that node `j` rounds**: what its operand is cut out of,
/// or that operand itself. The first is a hint and may be another operator's: whatever of the
/// contract the value is, its numbers are known.
fn check_whole_row(
    asked: Asked<'_>,
    (f, steps): (&NotedModule, &Steps<'_>),
    who: &WhoHasWhat,
    j: u64,
    (row, chip): (Val, u64),
) -> (r: Result<(), No>)
    requires
        asked.right() && steps.right() && steps.it() == f.it() && steps.values() == f.values(),
        who.nodes@.len() == asked.contract.body@.len() && chip < f.it().chips,
        j < asked.contract.body@.len(),
    ensures
        r is Ok ==> whole_row_in_each(
            *f,
            *asked.contract,
            asked.tables(),
            *who,
            j as int,
            (row, chip),
        ),
{
    let body = &asked.contract.body;
    let args = &body[j as usize].args;
    if args.is_empty() {
        return Err("a rounding of nothing");
    }
    let rounded = &args[0];
    if let OperandWire::Body(k) = rounded {
        if *k < j && !body[*k as usize].args.is_empty() {
            let whole = &body[*k as usize].args[0];
            if check_source(asked, (f, steps), who, (whole, j), (row, chip)).is_ok() {
                return Ok(());
            }
        }
    }
    check_source(asked, (f, steps), who, (rounded, j), (row, chip))
}

/// Chip `chip` knows each number of row `q` of value `v`, of `rows` rows, wherever entry `q` of the
/// list `which` is an item whose request is known up to node `j`.
#[verifier::opaque]
pub(crate) open spec fn has_listed_rows(
    u: Lowered,
    j: int,
    (v, which): (HloMeaning, HloMeaning),
    (chip, rows): (int, int),
) -> bool {
    forall|r: ProgramLaunch, i: int, q: int|
        #![trigger u.request_known(r, i, j), index_at(which(u.start(r)), chip, q)]
        u.happened(r) && u.item(r, i) && u.request_known(r, i, j) && 0 <= q < rows && index_at(
            which(u.start(r)),
            chip,
            q,
        ) == HloNum::Int(i) ==> is_row(v(u.start(r)), chip, q)
}

/// It is so in each unit that the check speaks of.
#[verifier::opaque]
pub(crate) open spec fn listed_rows_in_each(
    f: NotedModule,
    c: ContractWire,
    tables: Tables,
    who: WhoHasWhat,
    j: int,
    (v, which): (Val, Val),
    (chip, rows): (u64, u64),
) -> bool {
    forall|u: Lowered| #[trigger]
        unit_of_check(f, c, tables, who, u) ==> has_listed_rows(
            u,
            j,
            (f.it().m(v), f.it().m(which)),
            (chip as int, rows as int),
        )
}

/// **A row that is made for an entry of a list is the node's for the item that the entry names.**
proof fn lemma_listed_row(
    (u, j): (Lowered, int),
    (made, which): (HloMeaning, HloMeaning),
    (rows, items, chip): (int, int, int),
    (r, i, q): (ProgramLaunch, int, int),
)
    requires
        gathered(made, u.nodes[j].m, which, (rows, items)) && has_rows_for(u, items),
        u.nodes[j].chip == chip && 0 <= chip < u.p.chips && 0 <= q < rows,
        u.happened(r) && u.item(r, i) && u.node_known(r, i, j),
        index_at(which(u.start(r)), chip, q) == HloNum::Int(i),
    ensures
        is_row(made(u.start(r)), chip, q),
        row_of(made(u.start(r)), chip, q) == row_of((u.nodes[j].m)(u.start(r)), chip, i),
{
    let w = u.start(r);
    assert(w.exact && w.chips == u.p.chips) by {
        reveal(world);
    }
    assert(0 <= i < items) by {
        reveal(has_rows_for);
        assert(u.item(r, i));
    }
    assert(entry_is(which, w, chip, (q, i))) by {
        reveal(entry_is);
    }
    reveal(gathered);
}

/// What the walk says of a value that is made for some items holds in each unit.
proof fn lemma_made_in_each(
    (f, c, tables, who): (NotedModule, ContractWire, Tables, WhoHasWhat),
    (j, chip): (int, int),
    (which, made, items): (Val, Val, u64),
    u: Lowered,
)
    requires
        all_some_right(who, f.values()) && unit_of_check(f, c, tables, who, u),
        (f.values().m)(made) == f.it().m(made) && (f.values().m)(which) == f.it().m(which),
        0 <= j < who.nodes@.len() && who.nodes@[j].chip == chip,
        exists|n: SomeSeen| #[trigger] is_made_by(who, (j, n), (which, made, items)),
    ensures
        u.nodes[j].chip == chip && f.values().has(which) && f.values().ty(which).shape.len() == 1,
        gathered(
            f.it().m(made),
            u.nodes[j].m,
            f.it().m(which),
            (f.values().ty(which).shape[0] as int, items as int),
        ),
{
    let vals = f.values();
    let n = choose|n: SomeSeen| #[trigger] is_made_by(who, (j, n), (which, made, items));
    reveal(all_some_right);
    assert(some_right(who.some@, vals, n.by as int));
    reveal(some_right);
    assert(u.nodes[j].m == full_of(who.some@, vals, n.by as int));
}

/// Whether this operand of a node, a node before `j`, is made for the rows of `which` as value
/// `row`.
fn check_listed_source(
    asked: Asked<'_>,
    (f, steps): (&NotedModule, &Steps<'_>),
    who: &WhoHasWhat,
    (source, j): (&OperandWire, u64),
    (row, which): (Val, Val),
    (chip, rows): (u64, u64),
) -> (r: Result<(), No>)
    requires
        asked.right() && steps.right() && steps.it() == f.it() && steps.values() == f.values(),
        who.nodes@.len() == asked.contract.body@.len() && chip < f.it().chips,
        all_some_right(*who, f.values()),
        rows <= f.values().ty(which).shape[0],
    ensures
        r is Ok ==> listed_rows_in_each(
            *f,
            *asked.contract,
            asked.tables(),
            *who,
            j as int,
            (row, which),
            (chip, rows),
        ),
{
    let OperandWire::Body(k) = source else {
        return Err("a rounding, for the rows of a list, of rows that are no node's");
    };
    if *k >= j {
        return Err("a node that comes later");
    }
    let Some(t) = steps.ty(row) else {
        return Err("a value that the module has not");
    };
    if t.shape.len() != 2 {
        return Err("a row that is no row");
    }
    let (made, items) = find_made(asked, who, (*k, chip), (which, t.shape[1]))?;
    if made.0 != row.0 {
        return Err("another row than the one that the rounding is made of");
    }
    proof {
        reveal(listed_rows_in_each);
        let (c, tables, at) = (*asked.contract, asked.tables(), chip as int);
        let (m, list, k) = (f.it().m(row), f.it().m(which), *k as int);
        let all = f.values().ty(which).shape[0] as int;
        assert forall|u: Lowered| #[trigger]
            unit_of_check(*f, c, tables, *who, u) implies has_listed_rows(
            u,
            j as int,
            (m, list),
            (at, rows as int),
        ) by {
            assert((f.values().m)(made) == m && (f.values().m)(which) == list);
            lemma_made_in_each((*f, c, tables, *who), (k, at), (which, made, items), u);
            assert(has_rows_for(u, items as int));
            reveal(has_listed_rows);
            assert forall|r: ProgramLaunch, i: int, q: int|
                #![trigger u.request_known(r, i, j as int), index_at(list(u.start(r)), at, q)]
                u.happened(r) && u.item(r, i) && u.request_known(r, i, j as int) && 0 <= q < rows
                    && index_at(list(u.start(r)), at, q) == HloNum::Int(i) implies is_row(
                m(u.start(r)),
                at,
                q,
            ) by {
                lemma_known_before(u, r, i, (k + 1, j as int));
                lemma_known_with(u, r, i, k);
                lemma_listed_row((u, k), (m, list), (all, items as int, at), (r, i, q));
            }
        }
    }
    Ok(())
}

/// **Whether value `row`, a row for each entry of `which`, is the whole row that node `j` rounds**,
/// as `check_whole_row` finds it.
fn check_listed_row(
    asked: Asked<'_>,
    (f, steps): (&NotedModule, &Steps<'_>),
    who: &WhoHasWhat,
    j: u64,
    (row, which): (Val, Val),
    (chip, rows): (u64, u64),
) -> (r: Result<(), No>)
    requires
        asked.right() && steps.right() && steps.it() == f.it() && steps.values() == f.values(),
        who.nodes@.len() == asked.contract.body@.len() && chip < f.it().chips,
        j < asked.contract.body@.len() && all_some_right(*who, f.values()),
        rows <= f.values().ty(which).shape[0],
    ensures
        r is Ok ==> listed_rows_in_each(
            *f,
            *asked.contract,
            asked.tables(),
            *who,
            j as int,
            (row, which),
            (chip, rows),
        ),
{
    let body = &asked.contract.body;
    let args = &body[j as usize].args;
    if args.is_empty() {
        return Err("a rounding of nothing");
    }
    let (rounded, of, at) = (&args[0], (row, which), (chip, rows));
    if let OperandWire::Body(k) = rounded {
        if *k < j && !body[*k as usize].args.is_empty() {
            let whole = &body[*k as usize].args[0];
            if check_listed_source(asked, (f, steps), who, (whole, j), of, at).is_ok() {
                return Ok(());
            }
        }
    }
    check_listed_source(asked, (f, steps), who, (rounded, j), of, at)
}

// ---------------------------------------------------------------- One row
/// A value that has the node's row has its numbers.
proof fn lemma_own_numbers(
    u: Lowered,
    (r, i, j): (ProgramLaunch, int, int),
    (v, chip): (HloMeaning, int),
    (e, long): (Element, int),
)
    requires
        float_format(e) && has_row_there(u, (r, i, j), v, chip, (e, e), long),
    ensures
        has_numbers_there((u, j), (v, chip), (r, i, i), long),
{
    reveal(has_numbers_there);
    reveal(has_row_there);
    reveal(rebitten);
    let w = u.start(r);
    let want = row_of((u.nodes[j].m)(w), u.nodes[j].chip, i);
    assert forall|n: int| 0 <= n < long implies #[trigger] cell(v(w), chip, i, n) == HloNum::Real(
        want[n],
    ) by {
        assert(stands_for(w.decode, cell(v(w), chip, i, n), (e, e), want[n]));
    }
}

/// Bytes of which each has the bits of its number in the 8-bit format are read as the node's row.
proof fn lemma_code_row_read(
    (u, j): (Lowered, int),
    (r, i, q): (ProgramLaunch, int, int),
    (codes, bytes, chip): (HloMeaning, HloMeaning, int),
    (c, long): (CodecId, int),
)
    requires
        has_numbers_there((u, j), (codes, chip), (r, i, q), long),
        c == (u.rd.codec)(Element::F8E4M3Fn),
        forall|n: int|
            0 <= n < long ==> is_code_of(
                #[trigger] cell(bytes(u.start(r)), chip, q, n),
                cell(codes(u.start(r)), chip, q, n),
            ),
    ensures
        row_is_read((u, j), (bytes, chip), (r, i, q), (Element::U8, c), long),
{
    let w = u.start(r);
    let want = row_of((u.nodes[j].m)(w), u.nodes[j].chip, i);
    reveal(has_numbers_there);
    assert forall|n: int| 0 <= n < long implies reads_as(
        u.rd,
        (Element::U8, c),
        #[trigger] cell(bytes(w), chip, q, n),
        want[n],
    ) by {
        assert(cell(codes(w), chip, q, n) == HloNum::Real(want[n]));
        lemma_code_reads(u.rd, c, want[n]);
    }
    reveal(row_is_read);
}

/// **The bytes of the codes are read as the node's row.**
proof fn lemma_codes_read(
    (u, j): (Lowered, int),
    (r, i, q): (ProgramLaunch, int, int),
    (v, chip, rows): (PackedRows, int, int),
    (c, long): (CodecId, int),
)
    requires
        packs(v, rows) && 0 <= q < rows && is_row((v.row)(u.start(r)), chip, q),
        has_numbers_there((u, j), (v.codes, chip), (r, i, q), long),
        (v.codes)(u.start(r)).ty.shape[1] == long && c == (u.rd.codec)(Element::F8E4M3Fn),
    ensures
        row_is_read((u, j), (v.code_bytes, chip), (r, i, q), (Element::U8, c), long),
{
    let w = u.start(r);
    lemma_start_reads(u, r);
    assert(packed_at(v, w, chip, q)) by {
        reveal(packs);
        assert(row_known(v, w, chip, q));
    }
    lemma_code_row_read((u, j), (r, i, q), (v.codes, v.code_bytes, chip), (c, long));
}

/// Each number of the row is a power of two that a byte names.
#[verifier::opaque]
pub(crate) open spec fn all_named(t: Tensor) -> bool {
    forall|g: int| 0 <= g < t.len() ==> is_named(#[trigger] t[g])
}

/// **And those of the scales**, where each of them is one that a byte names.
proof fn lemma_scales_read(
    (u, j): (Lowered, int),
    (r, i, q): (ProgramLaunch, int, int),
    (v, chip, rows): (PackedRows, int, int),
    (c, long): (CodecId, int),
)
    requires
        packs(v, rows) && 0 <= q < rows && is_row((v.row)(u.start(r)), chip, q),
        has_numbers_there((u, j), (v.scales, chip), (r, i, q), long),
        (v.scales)(u.start(r)).ty.shape[1] == long && reads_by(u.rd, c, CellReading::Power),
        all_named(row_of((u.nodes[j].m)(u.start(r)), u.nodes[j].chip, i)),
    ensures
        row_is_read((u, j), (v.scale_bytes, chip), (r, i, q), (Element::U8, c), long),
{
    let w = u.start(r);
    let want = row_of((u.nodes[j].m)(w), u.nodes[j].chip, i);
    lemma_start_reads(u, r);
    assert(packed_at(v, w, chip, q)) by {
        reveal(packs);
        assert(row_known(v, w, chip, q));
    }
    reveal(has_numbers_there);
    assert forall|g: int| 0 <= g < long implies reads_as(
        u.rd,
        (Element::U8, c),
        #[trigger] cell((v.scale_bytes)(w), chip, q, g),
        want[g],
    ) by {
        assert(is_named(want[g])) by {
            reveal(all_named);
        }
        let n = choose|n: int| 1 <= n <= 254 && want[g] == #[trigger] pow2_real(n - 127);
        assert(names_scale(cell((v.scale_bytes)(w), chip, q, g), cell((v.scales)(w), chip, q, g)));
        lemma_scale_reads(u.rd, c, n);
    }
    reveal(row_is_read);
}

// ---------------------------------------------------------------- The operator of the scales
/// Node `j` is `coral/mx-scales` with words whose scales a byte names.
#[verifier::opaque]
pub(crate) open spec fn gives_named_scales(
    c: ContractWire,
    ops: Seq<RegisteredSpecWire>,
    j: int,
) -> bool {
    let n = c.body@[j].op as int;
    let words = ops[n].attributes@;
    &&& n < ops.len() && ops[n].id@ == ProvedOperator::MxScales.id()
    &&& words.len() == 4 && words[1] > 0 && words[2] == 8 && words[3] <= 57
}

/// Whether it is.
fn check_scales(asked: Asked<'_>, j: u64) -> (r: Result<(), No>)
    requires
        j < asked.contract.body@.len(),
    ensures
        r is Ok ==> gives_named_scales(*asked.contract, asked.ops@, j as int),
{
    proof {
        reveal(ProvedOperator::id);
    }
    if j >= asked.contract.body.len() as u64 {
        return Err("a node that the contract has not");
    }
    let op = asked.contract.body[j as usize].op;
    if op >= asked.ops.len() as u64 {
        return Err("an operator that the plan has not");
    }
    let row = &asked.ops[op as usize];
    match known_operator(row.id.as_str()) {
        Some(ProvedOperator::MxScales) => {},
        _ => return Err("bytes of scales for a node that gives none"),
    }
    let words = &row.attributes;
    if words.len() != 4 || words[1] == 0 || words[2] != 8 || words[3] > 57 {
        return Err("scales that a byte may have no name for");
    }
    proof {
        reveal(gives_named_scales);
        let own = asked.ops@[op as int];
        assert(op == asked.contract.body@[j as int].op);
        assert(own.id@ == ProvedOperator::MxScales.id());
        assert(own.attributes@ == words@);
    }
    Ok(())
}

/// What the contract's words say of such a node, in a unit that reads them so.
proof fn lemma_scales_stand(
    u: Lowered,
    (c, ops): (ContractWire, Seq<RegisteredSpecWire>),
    j: int,
) -> (words: Seq<nat>)
    requires
        u.k == read_contract(c) && u.ops == ops && (forall|table: Seq<RegisteredSpec>| #[trigger]
            same_rows(ops, table) ==> reads_operators(u.sem.policy, table)) && 0 <= j
            < c.body@.len(),
        gives_named_scales(c, ops, j),
    ensures
        j < u.k.body.len() && rounds_its_row(u.ops, u.k.body[j].op),
        operator_stands_for::<PartOp<MxScales>>(u.sem.policy, u.k.body[j].op, words),
        words.len() == 4 && words[1] > 0 && words[2] == 8 && words[3] <= 57,
{
    reveal(ProvedOperator::stands);
    reveal(gives_named_scales);
    let n = c.body@[j].op as int;
    let words = attr_words(ops[n].attributes@);
    assert(u.k.body.len() == c.body@.len() && u.k.body[j].op == OpId(n as nat)) by {
        reveal(read_contract);
        assert(u.k.body[j] == read_body_node(c.body@[j]));
    }
    lemma_rounds_its_row(ops, n, ProvedOperator::MxScales);
    assert(operator_stands_for::<PartOp<MxScales>>(u.sem.policy, OpId(n as nat), words)) by {
        let table = Seq::new(
            ops.len(),
            |k: int| RegisteredSpec { id: ops[k].id, attributes: ops[k].attributes },
        );
        assert(same_rows(ops, table)) by {
            reveal(same_rows);
        }
        reveal(reads_operators);
        assert(ProvedOperator::MxScales.stands(
            u.sem.policy,
            OpId(n as nat),
            attr_words(table[n].attributes@),
        ));
    }
    words
}

/// One number after the other.
proof fn lemma_all_named(t: Tensor)
    requires
        forall|g: int| 0 <= g < t.len() ==> is_named(#[trigger] t[g]),
    ensures
        all_named(t),
{
    reveal(all_named);
}

/// **Each scale that such a node has for an item that is asked is one that a byte names.**
proof fn lemma_named_where_owed(
    u: Lowered,
    (c, ops): (ContractWire, Seq<RegisteredSpecWire>),
    (r, i, j): (ProgramLaunch, int, int),
)
    requires
        u.k == read_contract(c) && u.ops == ops && (forall|table: Seq<RegisteredSpec>| #[trigger]
            same_rows(ops, table) ==> reads_operators(u.sem.policy, table)) && 0 <= j
            < c.body@.len(),
        gives_named_scales(c, ops, j) && u.happened(r) && u.item(r, i) && u.request_known(
            r,
            i,
            j + 1,
        ) && none_left_out(u.exact(), u.ops, u.k, u.unit(r), i, j + 1),
    ensures
        all_named(row_of((u.nodes[j].m)(u.start(r)), u.nodes[j].chip, i)),
{
    let words = lemma_scales_stand(u, (c, ops), j);
    assert(u.node_known(r, i, j)) by {
        lemma_known_with(u, r, i, j);
        reveal(Lowered::nodes_known);
    }
    assert(may_be_asked(u.exact(), u.ops, u.k, u.unit(r), i, j)) by {
        reveal(none_left_out);
    }
    lemma_scales_are_named(u, j, words, (r, i));
    let t = u.unit(r).body_values[(i, j)];
    lemma_all_named(t);
    assert(t == row_of((u.nodes[j].m)(u.start(r)), u.nodes[j].chip, i));
}

// ---------------------------------------------------------------- The check
/// The note that value `v` is bytes of, and whether they are those of its scales.
fn find_packing(notes: &[LoweringNote], v: Val) -> (r: Option<(CodedNote, bool)>)
    ensures
        r matches Some((n, scales)) ==> notes@.contains(LoweringNote::Coded(n)) && v == (if scales {
            n.scale_bytes
        } else {
            n.code_bytes
        }),
{
    let mut k: usize = 0;
    while k < notes.len()
        invariant
            k <= notes@.len(),
        decreases notes@.len() - k,
    {
        if let LoweringNote::Coded(n) = &notes[k] {
            assert(notes@[k as int] == LoweringNote::Coded(*n));
            if n.code_bytes.0 == v.0 {
                return Some((*n, false));
            }
            if n.scale_bytes.0 == v.0 {
                return Some((*n, true));
            }
        }
        k += 1;
    }
    None
}

/// The bytes of a packing's codes are read as the node, by the codec of the 8-bit floats.
proof fn lemma_codes_are_read(
    (u, j): (Lowered, int),
    (b, most): (PackedRows, int),
    rows: int,
    (c, long): (CodecId, int),
)
    requires
        packs(b, most) && rows <= most && c == (u.rd.codec)(Element::F8E4M3Fn),
        forall|w: RunStart| (#[trigger] (b.codes)(w)).ty.shape[1] == long,
    ensures
        bytes_are_read((u, j), (Some(b.row), b.codes, b.code_bytes), rows, (c, long)),
{
    reveal(bytes_are_read);
    assert forall|r: ProgramLaunch, i: int, q: int, chip: int|
        0 <= q < rows && knows_row(Some(b.row), u.start(r), (chip, q)) && is_owed(u, r, i, j, chip)
            && #[trigger] has_numbers_there(
            (u, j),
            (b.codes, chip),
            (r, i, q),
            long,
        ) implies row_is_read((u, j), (b.code_bytes, chip), (r, i, q), (Element::U8, c), long) by {
        lemma_codes_read((u, j), (r, i, q), (b, chip, most), (c, long));
    }
}

/// And those of its scales, by the codec of powers of two.
proof fn lemma_scales_are_read(
    (u, j): (Lowered, int),
    (k, ops): (ContractWire, Seq<RegisteredSpecWire>),
    (b, most): (PackedRows, int),
    rows: int,
    (c, long): (CodecId, int),
)
    requires
        packs(b, most) && rows <= most && reads_by(u.rd, c, CellReading::Power),
        forall|w: RunStart| (#[trigger] (b.scales)(w)).ty.shape[1] == long,
        u.k == read_contract(k) && u.ops == ops && 0 <= j < k.body@.len(),
        gives_named_scales(k, ops, j),
        forall|table: Seq<RegisteredSpec>| #[trigger]
            same_rows(ops, table) ==> reads_operators(u.sem.policy, table),
    ensures
        bytes_are_read((u, j), (Some(b.row), b.scales, b.scale_bytes), rows, (c, long)),
{
    reveal(bytes_are_read);
    assert forall|r: ProgramLaunch, i: int, q: int, chip: int|
        0 <= q < rows && knows_row(Some(b.row), u.start(r), (chip, q)) && is_owed(u, r, i, j, chip)
            && #[trigger] has_numbers_there(
            (u, j),
            (b.scales, chip),
            (r, i, q),
            long,
        ) implies row_is_read((u, j), (b.scale_bytes, chip), (r, i, q), (Element::U8, c), long) by {
        lemma_named_where_owed(u, (k, ops), (r, i, j));
        lemma_scales_read((u, j), (r, i, q), (b, chip, most), (c, long));
    }
}

/// The bytes of such a packing are read as node `j`, in each unit that the check speaks of.
proof fn lemma_found(
    f: NotedModule,
    c: ContractWire,
    tables: Tables,
    who: WhoHasWhat,
    ((note, scales), j): ((CodedNote, bool), int),
    (rows, long): (int, int),
    codec: int,
)
    requires
        note.holds(f.values()) && has_types(f.values()) && 0 <= j < c.body@.len(),
        0 <= codec < tables.0.len(),
        (f.values().m)(note.row) == f.it().m(note.row),
        scales ==> {
            &&& is_value_row(tables.0[codec], CellReading::Power)
            &&& gives_named_scales(c, tables.1, j) && f.values().ty(note.scales).shape[1] == long
            &&& rows <= f.values().ty(note.scales).shape[0]
            &&& (f.values().m)(note.scales) == f.it().m(note.scales)
            &&& (f.values().m)(note.scale_bytes) == f.it().m(note.scale_bytes)
        },
        !scales ==> {
            &&& names_format(tables.0[codec].id@, Element::F8E4M3Fn)
            &&& f.values().ty(note.codes).shape[1] == long
            &&& rows <= f.values().ty(note.codes).shape[0]
            &&& (f.values().m)(note.codes) == f.it().m(note.codes)
            &&& (f.values().m)(note.code_bytes) == f.it().m(note.code_bytes)
        },
    ensures
        forall|u: Lowered| #[trigger]
            unit_of_check(f, c, tables, who, u) ==> bytes_are_read(
                (u, j),
                if scales {
                    (Some(f.it().m(note.row)), f.it().m(note.scales), f.it().m(note.scale_bytes))
                } else {
                    (Some(f.it().m(note.row)), f.it().m(note.codes), f.it().m(note.code_bytes))
                },
                rows,
                (CodecId(codec as nat), long),
            ),
{
    let g = f.values();
    let (b, by, most) = (note.rows(g), CodecId(codec as nat), g.ty(note.codes).shape[0] as int);
    reveal(CodedNote::holds);
    assert forall|u: Lowered| #[trigger] unit_of_check(f, c, tables, who, u) implies bytes_are_read(
        (u, j),
        if scales {
            (Some(b.row), b.scales, b.scale_bytes)
        } else {
            (Some(b.row), b.codes, b.code_bytes)
        },
        rows,
        (by, long),
    ) by {
        if scales {
            assert forall|w: RunStart| (#[trigger] (b.scales)(w)).ty.shape[1] == long by {
                reveal(has_types);
                assert((g.m)(note.scales)(w).ty == g.ty(note.scales));
            }
            lemma_made_row(u.rd, tables.0, codec, CellReading::Power);
            lemma_scales_are_read((u, j), (c, tables.1), (b, most), rows, (by, long));
        } else {
            assert forall|w: RunStart| (#[trigger] (b.codes)(w)).ty.shape[1] == long by {
                reveal(has_types);
                assert((g.m)(note.codes)(w).ty == g.ty(note.codes));
            }
            assert(by == (u.rd.codec)(Element::F8E4M3Fn)) by {
                reveal(reads_codecs);
                assert(names_format(tables.0[codec].id@, Element::F8E4M3Fn));
            }
            lemma_codes_are_read((u, j), (b, most), rows, (by, long));
        }
    }
}

/// What the note that was found says is true of the module.
proof fn lemma_packing_holds(notes: Seq<LoweringNote>, f: ModuleValues, note: CodedNote)
    requires
        all_hold(notes, f),
        exists|k: int| 0 <= k < notes.len() && notes[k] == LoweringNote::Coded(note),
    ensures
        note.holds(f),
{
    let k = choose|k: int| 0 <= k < notes.len() && notes[k] == LoweringNote::Coded(note);
    reveal(all_hold);
    assert(notes[k].holds(f));
    reveal(LoweringNote::holds);
}

/// The same of a note of codes alone.
pub(crate) proof fn lemma_codes_hold(notes: Seq<LoweringNote>, f: ModuleValues, note: CodesNote)
    requires
        all_hold(notes, f),
        exists|k: int| 0 <= k < notes.len() && notes[k] == LoweringNote::Codes(note),
    ensures
        note.holds(f),
{
    let k = choose|k: int| 0 <= k < notes.len() && notes[k] == LoweringNote::Codes(note);
    reveal(all_hold);
    assert(notes[k].holds(f));
    reveal(LoweringNote::holds);
}

/// The note that value `v` is the bytes of codes that stand alone.
pub(crate) fn find_codes(notes: &[LoweringNote], v: Val) -> (r: Option<CodesNote>)
    ensures
        r matches Some(n) ==> notes@.contains(LoweringNote::Codes(n)) && v == n.code_bytes,
{
    let mut k: usize = 0;
    while k < notes.len()
        invariant
            k <= notes@.len(),
        decreases notes@.len() - k,
    {
        if let LoweringNote::Codes(n) = &notes[k] {
            assert(notes@[k as int] == LoweringNote::Codes(*n));
            if n.code_bytes.0 == v.0 {
                return Some(*n);
            }
        }
        k += 1;
    }
    None
}

/// Bytes of codes that stand alone are read as the node, whatever else its row has.
proof fn lemma_alone_are_read(
    (u, j): (Lowered, int),
    (codes, bytes): (HloMeaning, HloMeaning),
    rows: int,
    (c, long): (CodecId, int),
)
    requires
        are_codes_of(bytes, codes) && c == (u.rd.codec)(Element::F8E4M3Fn),
    ensures
        bytes_are_read((u, j), (None, codes, bytes), rows, (c, long)),
{
    reveal(bytes_are_read);
    assert forall|r: ProgramLaunch, i: int, q: int, chip: int|
        0 <= q < rows && knows_row(None, u.start(r), (chip, q)) && is_owed(u, r, i, j, chip)
            && #[trigger] has_numbers_there(
            (u, j),
            (codes, chip),
            (r, i, q),
            long,
        ) implies row_is_read((u, j), (bytes, chip), (r, i, q), (Element::U8, c), long) by {
        lemma_start_reads(u, r);
        reveal(are_codes_of);
        lemma_code_row_read((u, j), (r, i, q), (codes, bytes, chip), (c, long));
    }
}

/// What the bytes `v` are made of where a row's codes are stored without its scales. The scales are
/// numbers of an array of their own, so **a number that is none has to say so itself**: its byte is
/// that of none, and nothing is asked of the row.
fn find_alone(
    asked: Asked<'_>,
    (f, steps): (&NotedModule, &Steps<'_>),
    Ghost(who): Ghost<WhoHasWhat>,
    (v, j): (Val, u64),
    (rows, long): (u64, u64),
    codec: u64,
) -> (r: Result<(Option<Val>, Val, Element), No>)
    requires
        asked.right() && steps.right() && steps.it() == f.it() && steps.values() == f.values(),
    ensures
        r matches Ok((row, value, e)) ==> {
            let t = f.values().ty(value);
            &&& j < asked.contract.body@.len() && float_format(e) && f.values().has(value)
            &&& t.element == e && t.shape.len() == 2 && t.shape[1] == long
            &&& forall|u: Lowered| #[trigger]
                unit_of_check(*f, *asked.contract, asked.tables(), who, u) ==> bytes_are_read(
                    (u, j as int),
                    (meant(*f, row), f.it().m(value), f.it().m(v)),
                    rows as int,
                    (CodecId(codec as nat), long as int),
                )
        },
{
    let notes = f.notes();
    let Some(note) = find_codes(notes, v) else {
        return Err("bytes that no packing of a row made");
    };
    if j >= asked.contract.body.len() as u64 {
        return Err("a node that the contract has not");
    }
    if codec >= asked.codecs.len() as u64 {
        return Err("a format that the plan has not");
    }
    let Some(t) = steps.ty(note.codes) else {
        return Err("a value that the module has not");
    };
    let e = t.element;
    if !is_float(e) || t.shape.len() != 2 || t.shape[0] < rows || t.shape[1] != long {
        return Err("bytes of other rows than the output's");
    }
    if !matches!(format_of(asked.codecs, codec), Some(Element::F8E4M3Fn)) {
        return Err("bytes of a row in another format than the output's");
    }
    proof {
        let (g, by) = (f.values(), CodecId(codec as nat));
        lemma_codes_hold(notes@, g, note);
        reveal(CodesNote::holds);
        let of = (f.it().m(note.codes), f.it().m(v));
        assert((g.m)(note.codes) == of.0 && (g.m)(v) == of.1);
        assert forall|u: Lowered| #[trigger]
            unit_of_check(*f, *asked.contract, asked.tables(), who, u) implies bytes_are_read(
            (u, j as int),
            (None, of.0, of.1),
            rows as int,
            (by, long as int),
        ) by {
            assert(by == (u.rd.codec)(Element::F8E4M3Fn)) by {
                reveal(reads_codecs);
                assert(names_format(asked.codecs@[codec as int].id@, Element::F8E4M3Fn));
            }
            lemma_alone_are_read((u, j as int), of, rows as int, (by, long as int));
        }
    }
    Ok((None, note.codes, e))
}

/// What the bytes `v` are made of: the row that was rounded, if they ask for it, and the value that
/// has the numbers of node `j`, its codes or its scales; with the element of these.
fn find_bytes(
    asked: Asked<'_>,
    (f, steps): (&NotedModule, &Steps<'_>),
    Ghost(who): Ghost<WhoHasWhat>,
    (v, j): (Val, u64),
    (rows, long): (u64, u64),
    codec: u64,
) -> (r: Result<(Option<Val>, Val, Element), No>)
    requires
        asked.right() && steps.right() && steps.it() == f.it() && steps.values() == f.values(),
    ensures
        r matches Ok((row, value, e)) ==> {
            let t = f.values().ty(value);
            &&& j < asked.contract.body@.len() && float_format(e) && f.values().has(value)
            &&& t.element == e && t.shape.len() == 2 && t.shape[1] == long
            &&& forall|u: Lowered| #[trigger]
                unit_of_check(*f, *asked.contract, asked.tables(), who, u) ==> bytes_are_read(
                    (u, j as int),
                    (meant(*f, row), f.it().m(value), f.it().m(v)),
                    rows as int,
                    (CodecId(codec as nat), long as int),
                )
        },
{
    let notes = f.notes();
    let Some((note, scales)) = find_packing(notes, v) else {
        return find_alone(asked, (f, steps), Ghost(who), (v, j), (rows, long), codec);
    };
    if j >= asked.contract.body.len() as u64 {
        return Err("a node that the contract has not");
    }
    if codec >= asked.codecs.len() as u64 {
        return Err("a format that the plan has not");
    }
    let value = if scales {
        note.scales
    } else {
        note.codes
    };
    let Some(t) = steps.ty(value) else {
        return Err("a value that the module has not");
    };
    let e = t.element;
    if !is_float(e) || t.shape.len() != 2 || t.shape[0] < rows || t.shape[1] != long {
        return Err("bytes of other rows than the output's");
    }
    let read = if scales {
        is_power_format(&asked.codecs[codec as usize])
    } else {
        matches!(format_of(asked.codecs, codec), Some(Element::F8E4M3Fn))
    };
    if !read {
        return Err("bytes of a row in another format than the output's");
    }
    if scales {
        check_scales(asked, j)?;
    }
    proof {
        let g = f.values();
        lemma_has_types(steps);
        lemma_packing_holds(notes@, g, note);
        assert((g.m)(note.row) == f.it().m(note.row) && (g.m)(value) == f.it().m(value));
        assert((g.m)(v) == f.it().m(v));
        let (of, to) = ((note, scales), (rows as int, long as int));
        lemma_found(*f, *asked.contract, asked.tables(), who, (of, j as int), to, codec as int);
    }
    Ok((Some(note.row), value, e))
}

/// Row `q` of the bytes stands where the value has item `i`'s numbers in that row and the row that
/// was rounded is known there.
proof fn lemma_bytes_stand(
    (u, j): (Lowered, int),
    (row, value, v): (Option<HloMeaning>, HloMeaning, HloMeaning),
    (chip, rows): (int, int),
    of_item: OfItem,
    (r, i, q): (ProgramLaunch, int, int),
    (c, long): (CodecId, int),
)
    requires
        bytes_are_read((u, j), (row, value, v), rows, (c, long)),
        is_owed(u, r, i, j, chip) && of_item(r, i, q) && 0 <= q < rows ==> knows_row(
            row,
            u.start(r),
            (chip, q),
        ) && has_numbers_there((u, j), (value, chip), (r, i, q), long),
    ensures
        row_stands((u, j), (v, chip, rows), of_item, (r, i, q), ((Element::U8, c), long)),
{
    reveal(row_stands);
    if is_owed(u, r, i, j, chip) && of_item(r, i, q) && 0 <= q < rows {
        reveal(bytes_are_read);
        assert(has_numbers_there((u, j), (value, chip), (r, i, q), long));
        assert(row_is_read((u, j), (v, chip), (r, i, q), (Element::U8, c), long));
    }
}

/// **The bytes of a value that has the node, a row for each item, are read as the node's rows.**
proof fn lemma_rows_stand(
    (u, j): (Lowered, int),
    (row, value, v): (Option<HloMeaning>, HloMeaning, HloMeaning),
    (chip, rows): (int, int),
    e: Element,
    (c, long): (CodecId, int),
)
    requires
        bytes_are_read((u, j), (row, value, v), rows, (c, long)) && float_format(e),
        has_node(u, j, value, chip, (e, e), long),
        row matches Some(row) ==> has_whole_row(u, j, (row, chip)),
    ensures
        node_reads((u, j), (v, chip, rows), own_row(), (Element::U8, c), long),
{
    let own = own_row();
    reveal(node_reads);
    assert forall|r: ProgramLaunch, i: int, q: int| #[trigger]
        row_stands((u, j), (v, chip, rows), own, (r, i, q), ((Element::U8, c), long)) by {
        if is_owed(u, r, i, j, chip) && own(r, i, q) && 0 <= q < rows {
            assert(q == i);
            assert(has_row_there(u, (r, i, j), value, chip, (e, e), long)) by {
                reveal(has_node);
            }
            lemma_own_numbers(u, (r, i, j), (value, chip), (e, long));
            lemma_known_before(u, r, i, (j, j + 1));
            assert(knows_row(row, u.start(r), (chip, i))) by {
                reveal(has_whole_row);
            }
        }
        lemma_bytes_stand((u, j), (row, value, v), (chip, rows), own, (r, i, q), (c, long));
    }
}

/// A row that is known, of an array of floats, has the numbers that `row_of` says.
proof fn lemma_numbers_of_row(
    (u, j): (Lowered, int),
    (v, chip): (HloMeaning, int),
    (r, i, q): (ProgramLaunch, int, int),
    long: int,
)
    requires
        is_row(v(u.start(r)), chip, q) && float_format(v(u.start(r)).ty.element),
        v(u.start(r)).ty.shape[1] == long && long >= 0,
        row_of(v(u.start(r)), chip, q) == row_of((u.nodes[j].m)(u.start(r)), u.nodes[j].chip, i),
    ensures
        has_numbers_there((u, j), (v, chip), (r, i, q), long),
{
    reveal(has_numbers_there);
    reveal(is_row);
    reveal(row_of);
    let w = u.start(r);
    let want = row_of((u.nodes[j].m)(w), u.nodes[j].chip, i);
    assert(row_of(v(w), chip, q).len() == long);
    assert forall|n: int| 0 <= n < long implies #[trigger] cell(v(w), chip, q, n) == HloNum::Real(
        want[n],
    ) by {
        assert(row_of(v(w), chip, q)[n] == real_of(cell(v(w), chip, q, n)));
    }
}

/// Row `q` of a value that is made for the rows of a list has the numbers of the item that entry
/// `q` names, and the row that was rounded is known there.
proof fn lemma_entry_there(
    (u, j): (Lowered, int),
    (row, value): (Option<HloMeaning>, HloMeaning),
    (which, all, items): (HloMeaning, int, int),
    (chip, rows): (int, int),
    (r, i, q): (ProgramLaunch, int, int),
    long: int,
)
    requires
        gathered(value, u.nodes[j].m, which, (all, items)) && has_rows_for(u, items),
        u.nodes[j].chip == chip && 0 <= chip < u.p.chips && 0 <= j && 0 <= q < rows <= all,
        long >= 0,
        row matches Some(row) ==> has_listed_rows(u, j, (row, which), (chip, rows)),
        float_format(value(u.start(r)).ty.element) && value(u.start(r)).ty.shape[1] == long,
        is_owed(u, r, i, j, chip) && index_at(which(u.start(r)), chip, q) == HloNum::Int(i),
    ensures
        knows_row(row, u.start(r), (chip, q)),
        has_numbers_there((u, j), (value, chip), (r, i, q), long),
{
    lemma_known_with(u, r, i, j);
    lemma_listed_row((u, j), (value, which), (all, items, chip), (r, i, q));
    lemma_numbers_of_row((u, j), (value, chip), (r, i, q), long);
    lemma_known_before(u, r, i, (j, j + 1));
    assert(knows_row(row, u.start(r), (chip, q))) by {
        reveal(has_listed_rows);
    }
}

/// **The same for a value that is made for the rows of a list.**
proof fn lemma_entries_stand(
    (u, j): (Lowered, int),
    (row, value, v): (Option<HloMeaning>, HloMeaning, HloMeaning),
    (which, all, items): (HloMeaning, int, int),
    (chip, rows): (int, int),
    (c, long): (CodecId, int),
)
    requires
        bytes_are_read((u, j), (row, value, v), rows, (c, long)) && rows <= all && long >= 0,
        gathered(value, u.nodes[j].m, which, (all, items)) && has_rows_for(u, items),
        u.nodes[j].chip == chip && 0 <= chip < u.p.chips && 0 <= j,
        row matches Some(row) ==> has_listed_rows(u, j, (row, which), (chip, rows)),
        forall|w: RunStart|
            float_format((#[trigger] value(w)).ty.element) && value(w).ty.shape[1] == long,
    ensures
        node_reads((u, j), (v, chip, rows), listed_row(u, which, chip), (Element::U8, c), long),
{
    let own = listed_row(u, which, chip);
    assert forall|r: ProgramLaunch, i: int, q: int| #[trigger]
        row_stands((u, j), (v, chip, rows), own, (r, i, q), ((Element::U8, c), long)) by {
        if is_owed(u, r, i, j, chip) && own(r, i, q) && 0 <= q < rows {
            let at = (chip, rows);
            lemma_entry_there((u, j), (row, value), (which, all, items), at, (r, i, q), long);
        }
        lemma_bytes_stand((u, j), (row, value, v), (chip, rows), own, (r, i, q), (c, long));
    }
    reveal(node_reads);
}

/// **Whether value `v` has on chip `chip`, for each of `rows` items, bytes that codec `codec` reads
/// as the item's row of node `j`**: the codes or the scales of a packing.
pub(crate) fn check_coded_rows(
    asked: Asked<'_>,
    (f, steps): (&NotedModule, &Steps<'_>),
    who: &WhoHasWhat,
    j: u64,
    (v, chip): (Val, u64),
    (rows, long): (u64, u64),
    codec: u64,
) -> (r: Result<(), No>)
    requires
        asked.right() && steps.right() && steps.it() == f.it() && steps.values() == f.values(),
        who.nodes@.len() == asked.contract.body@.len() && chip < f.it().chips,
    ensures
        r is Ok ==> j < asked.contract.body@.len() && read_in_each(
            (*f, *asked.contract, asked.tables(), *who),
            (j as int, v, chip as int),
            own_rows(),
            (rows as int, (Element::U8, CodecId(codec as nat)), long as int),
        ),
{
    let whose = Ghost(*who);
    let (row, value, e) = find_bytes(asked, (f, steps), whose, (v, j), (rows, long), codec)?;
    check_held(asked, (f, steps), who, j, (value, chip), (e, e))?;
    if let Some(row) = row {
        check_whole_row(asked, (f, steps), who, j, (row, chip))?;
    }
    proof {
        let (c, tables, at, j) = (*asked.contract, asked.tables(), chip as int, j as int);
        let (m, long, by) = (f.it().m(value), long as int, CodecId(codec as nat));
        let (on, x) = ((*f, c, tables, *who), (j, v, at));
        let (own, to) = (own_rows(), (rows as int, (Element::U8, by), long));
        assert forall|u: Lowered| #[trigger] read_there(on, x, own, to, u) by {
            reveal(read_there);
            if unit_of_check(*f, c, tables, *who, u) && joins_everywhere(u, f.noted(), *who) {
                assert(has_it_too(u, j, at) && has_node(u, j, m, at, (e, e), long)) by {
                    reveal(has_node_in_each);
                }
                assert(row matches Some(row) ==> has_whole_row(u, j, (f.it().m(row), at))) by {
                    reveal(whole_row_in_each);
                }
                let of = (meant(*f, row), m, f.it().m(v));
                assert(bytes_are_read((u, j), of, rows as int, (by, long)));
                lemma_rows_stand((u, j), of, (at, rows as int), e, (by, long));
                assert(own(u) == own_row());
            }
        }
        reveal(read_in_each);
    }
    Ok(())
}

/// **The same for the rows of a list**: whether row `q` of value `v`, of `rows` rows, has on chip
/// `chip` bytes that codec `codec` reads as node `j`'s row of the item that entry `q` of `which`
/// names. The text makes the node for these items alone, and the row that it rounds too.
pub(crate) fn check_coded_entries(
    asked: Asked<'_>,
    (f, steps): (&NotedModule, &Steps<'_>),
    who: &WhoHasWhat,
    (j, which): (u64, Val),
    (v, chip): (Val, u64),
    (rows, long): (u64, u64),
    codec: u64,
) -> (r: Result<(), No>)
    requires
        asked.right() && steps.right() && steps.it() == f.it() && steps.values() == f.values(),
        who.nodes@.len() == asked.contract.body@.len() && chip < f.it().chips,
        all_some_right(*who, f.values()),
    ensures
        r is Ok ==> j < asked.contract.body@.len() && read_in_each(
            (*f, *asked.contract, asked.tables(), *who),
            (j as int, v, chip as int),
            listed_rows(f.it().m(which), chip as int),
            (rows as int, (Element::U8, CodecId(codec as nat)), long as int),
        ),
{
    let whose = Ghost(*who);
    let (row, value, e) = find_bytes(asked, (f, steps), whose, (v, j), (rows, long), codec)?;
    let listed = match steps.ty(which) {
        Some(t) => t.shape.len() == 1 && t.shape[0] >= rows,
        None => false,
    };
    if !listed {
        return Err("a list of fewer rows than are stored");
    }
    let (made, items) = find_made(asked, who, (j, chip), (which, long))?;
    if made.0 != value.0 {
        return Err("bytes of another value than that of the node which the output names");
    }
    if let Some(row) = row {
        check_listed_row(asked, (f, steps), who, j, (row, which), (chip, rows))?;
    }
    proof {
        let (c, tables, at, j) = (*asked.contract, asked.tables(), chip as int, j as int);
        let (m, long, by) = (f.it().m(value), long as int, CodecId(codec as nat));
        let (list, all) = (f.it().m(which), f.values().ty(which).shape[0] as int);
        let (on, x) = ((*f, c, tables, *who), (j, v, at));
        let (own, to) = (listed_rows(list, at), (rows as int, (Element::U8, by), long));
        lemma_has_types(steps);
        assert forall|w: RunStart| (#[trigger] m(w)).ty == f.values().ty(value) by {
            reveal(has_types);
            assert((f.values().m)(value)(w).ty == f.values().ty(value));
        }
        assert forall|u: Lowered| #[trigger] read_there(on, x, own, to, u) by {
            reveal(read_there);
            if unit_of_check(*f, c, tables, *who, u) && joins_everywhere(u, f.noted(), *who) {
                assert((f.values().m)(made) == m && (f.values().m)(which) == list);
                lemma_made_in_each((*f, c, tables, *who), (j, at), (which, made, items), u);
                assert(has_rows_for(u, items as int));
                assert(row matches Some(row) ==> has_listed_rows(
                    u,
                    j,
                    (f.it().m(row), list),
                    (at, rows as int),
                )) by {
                    reveal(listed_rows_in_each);
                }
                let (of, listed) = ((meant(*f, row), m, f.it().m(v)), (list, all, items as int));
                assert(bytes_are_read((u, j), of, rows as int, (by, long)));
                lemma_entries_stand((u, j), of, listed, (at, rows as int), (by, long));
                assert(own(u) == listed_row(u, list, at));
            }
        }
        reveal(read_in_each);
    }
    Ok(())
}

} // verus!
