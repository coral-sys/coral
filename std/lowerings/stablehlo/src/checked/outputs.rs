//! **The module leaves each node's value where an output's view reads** (`outputs_shown`): whole
//! arrays, several values side by side, some columns of some rows of an array that comes back.
//!
//! All of them are one case. A result of the module is made of blocks, each a value of its own
//! ([`super::blocks`]). The output's view names some columns of the result's rows (`stored`), and
//! one block is just those: a place (`Place`). The block's value has the numbers of the node that
//! the output names, as they are or as their bits (`has_node`); and what a run leaves in memory
//! at a number of the result is the block's number there (`lemma_element_there`).
//!
//! An output that copies a port is a matter of bytes ([`super::bytes`]).
#[cfg(verus_keep_ghost)]
use super::asked::{array_at, Tables};
use super::asked::{Asked, No};
#[cfg(verus_keep_ghost)]
use super::blocks::*;
use super::blocks::{blocks, Block};
use crate::builder::finished::NotedModule;
#[cfg(verus_keep_ghost)]
use crate::builder::finished::{typed, values_of};
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
#[cfg(verus_keep_ghost)]
use super::note::LoweringNote;
use super::origin::Steps;
use super::rows_found::has_rows;
#[cfg(verus_keep_ghost)]
use super::for_some::rows::some_right;
#[cfg(verus_keep_ghost)]
use super::tables::{reads_codecs, same_rows};
#[cfg(verus_keep_ghost)]
use super::unit::{kernels_keep, lowered};
use super::unit::{ValueSeen, WhoHasWhat};
use crate::builder::{count, same_element, same_shape};
#[cfg(verus_keep_ghost)]
use crate::compose::dense::rows::{reads_columns, run_of_columns};
use crate::compose::dense::{stored, Columns, Starts};
use crate::compose::formats::{bytes, format_of, holds};
#[cfg(verus_keep_ghost)]
use crate::compose::formats::names_format;
#[cfg(verus_keep_ghost)]
use crate::compose::ranges::at_most;
use crate::ir::{Element, Module, Operation, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::*, means, num::*, ops::*, requests::*, result, unit::*, wire::*, HloMeaning, RunStart,
    RunsOwn,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    operators::reads_operators, across::*, array_places::*, compose::*, outputs::*, ports::*,
    rows::*, stored::lemma_bits_read, words::*,
};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::{ContractWire};
use coral_plan_schema::data::{OperandWire, ViewWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::{ProgramArrayWire, ProgramPlaceWire, ProgramResultWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_inequality, lemma_mul_is_distributive_add_other_way};
use coral_plan_schema::data::RegisteredSpecWire;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::RegisteredSpec;
use crate::ir::Type;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

pub mod coded;
pub mod entry_runs;
pub mod pool_rows;
pub mod row_runs;
pub mod state_rows;

verus! {

/// **What this part has to show**: no output that holds a node's value owes anything.
#[verifier::opaque]
pub(crate) open spec fn outputs_shown(u: Lowered) -> bool {
    forall|o: int|
        0 <= o < u.k.outputs.len() && copy_source(u.k, o) < 0 ==> #[trigger] u.output_owed(o)
}

// ---------------------------------------------------------------- A result, where the launch has
// it
/// A result of the program, where the launch has it.
#[derive(Clone, Copy)]
pub(crate) struct Left<'a> {
    /// The chip that has it.
    pub chip: u64,
    /// The array.
    pub array: &'a ProgramArrayWire,
    /// The module's value for it.
    pub value: Val,
    /// The buffer that it lies in.
    pub buffer: BufferIxWire,
    /// Its first byte there.
    pub first: i64,
    /// The argument that it is written over.
    pub over: Option<usize>,
}

/// The launch's pointer to result `g`.
pub(crate) open spec fn pointer_of(p: Program, g: int) -> int {
    match p.gives[g].into {
        ResultPlace::InPlace(t) => p.takes[t].slot,
        ResultPlace::Fresh(slot) => slot,
    }
}

/// **`left` is result `g`**: the array lies whole on its one chip, from that byte of the buffer on,
/// and is the output `left.value` of the text there.
#[verifier::opaque]
pub(crate) open spec fn is_left(
    module: Module,
    types: Seq<Type>,
    l: Launch,
    g: int,
    left: Left<'_>,
) -> bool {
    let (p, a, f) = (module.program(), module.gives@[g].array, values_of(module, types));
    &&& 0 <= g < module.gives@.len() && *left.array == a && left.chip < module.chips
    &&& f.has(left.value) && f.ty(left.value).element == a.element && f.ty(left.value).shape
        == a.shape@
    &&& !(p.gives[g].array.place is Parts)
    &&& match left.over {
        Some(t) => t < p.takes.len() && p.gives[g].into == ResultPlace::InPlace(t as int),
        None => p.gives[g].into is Fresh,
    }
    &&& points_to(l, pointer_of(p, g), array_at(left.buffer, left.first, a.element))
    &&& forall|c: int, v: int|
        0 <= c < p.chips && lies_on(p.gives[g].array, c) && 0 <= v < module.outputs@.len() && v
            < those_on(given_arrays(p), c).len() && #[trigger] those_on(given_arrays(p), c)[v] == g
            ==> c == left.chip && module.outputs@[v] == left.value
}

/// The place that array `g` has among those of its chip: as many as lie there before it.
proof fn lemma_place_on(arrays: Seq<Array>, g: int, c: int)
    requires
        0 <= g < arrays.len(),
        lies_on(arrays[g], c),
    ensures
        ({
            let v = those_on(arrays.take(g), c).len();
            v < those_on(arrays, c).len() && those_on(arrays, c)[v as int] == g
        }),
    decreases arrays.len(),
{
    let front = arrays.drop_last();
    if g == arrays.len() - 1 {
        assert(front =~= arrays.take(g));
    } else {
        assert(front[g] == arrays[g]);
        lemma_place_on(front, g, c);
        assert(front.take(g) =~= arrays.take(g));
    }
}

/// How many of the first `g` results lie on chip `chip`.
fn earlier(module: &Module, g: usize, chip: u64) -> (r: usize)
    requires
        g <= module.gives@.len(),
    ensures
        r == those_on(given_arrays(module.program()).take(g as int), chip as int).len(),
{
    let ghost all = given_arrays(module.program());
    let mut n: usize = 0;
    let mut k: usize = 0;
    proof {
        assert(all.take(0) =~= Seq::<Array>::empty());
    }
    while k < g
        invariant
            k <= g <= module.gives@.len() && n <= k,
            all == given_arrays(module.program()) && all.len() == module.gives@.len(),
            n == those_on(all.take(k as int), chip as int).len(),
        decreases g - k,
    {
        let here = match &module.gives[k].array.place {
            ProgramPlaceWire::OnChip(c) => *c as u64 == chip,
            _ => true,
        };
        proof {
            let more = all.take(k + 1);
            assert(more.drop_last() =~= all.take(k as int) && more.last() == all[k as int]);
            assert(all[k as int] == crate::proofs::module::array_of(module.gives@[k as int].array));
        }
        if here {
            n += 1;
        }
        k += 1;
    }
    n
}

/// Result `g`, if its array lies on one chip, or whole on a mesh of one.
fn result_at<'a>(asked: Asked<'_>, module: &'a Module, steps: &Steps<'_>, g: usize) -> (r: Result<
    Left<'a>,
    No,
>)
    requires
        g < module.gives@.len(),
        steps.it() == *module,
    ensures
        r matches Ok(left) ==> is_left(
            *module,
            steps.kept_types(),
            read_launch(*asked.launch),
            g as int,
            left,
        ),
{
    let given = &module.gives[g];
    let chip = match &given.array.place {
        ProgramPlaceWire::OnChip(c) => *c as u64,
        ProgramPlaceWire::Whole => 0,
        ProgramPlaceWire::Cut { .. } => return Err("a result that lies on several chips"),
    };
    let whole = matches!(given.array.place, ProgramPlaceWire::Whole);
    if whole && module.chips != 1 {
        return Err("a result that lies on several chips");
    }
    if chip >= module.chips {
        return Err("a result on a chip that is not there");
    }
    let (slot, over) = match &given.into {
        ProgramResultWire::Fresh(slot) => (*slot, None),
        ProgramResultWire::InPlace(t) => {
            let t = *t as usize;
            if t >= module.takes.len() {
                return Err("a result over an argument that is not there");
            }
            (module.takes[t].slot, Some(t))
        },
    };
    let (buffer, first) = asked.pointer(slot)?;
    let at = earlier(module, g, chip);
    if at >= module.outputs.len() {
        return Err("a result that the text has not");
    }
    let value = module.outputs[at];
    let Some(t) = steps.ty(value) else {
        return Err("a result that the text has not");
    };
    if !same_element(t.element, given.array.element) || !same_shape(&t.shape, &given.array.shape) {
        return Err("a result of another type than its array");
    }
    let left = Left { chip, array: &given.array, value, buffer, first, over };
    proof {
        reveal(is_left);
        let (p, all) = (module.program(), given_arrays(module.program()));
        assert(p.gives[g as int] == crate::proofs::module::given_of(module.gives@[g as int]));
        assert(all[g as int] == p.gives[g as int].array);
        lemma_place_on(all, g as int, chip as int);
        assert forall|c: int, v: int|
            0 <= c < p.chips && lies_on(p.gives[g as int].array, c) && 0 <= v
                < module.outputs@.len() && v < those_on(all, c).len() && #[trigger] those_on(
                all,
                c,
            )[v] == g implies c == left.chip && module.outputs@[v] == left.value by {
            assert(c == chip);
            crate::proofs::module::lemma_those_on(all, c);
            let own = those_on(all, c);
            assert(own[at as int] == g);
            if v < at {
                assert(own[v] < own[at as int]);
            } else if v > at {
                assert(own[at as int] < own[v]);
            }
        }
        assert(points_to(
            read_launch(*asked.launch),
            pointer_of(p, g as int),
            array_at(buffer, first, given.array.element),
        ));
    }
    Ok(left)
}

/// **The results of a program**, all of them in order, whose arrays lie on one chip each, or whole
/// on a mesh of one.
pub(crate) fn results<'a>(asked: Asked<'_>, module: &'a Module, steps: &Steps<'_>) -> (r: Result<
    Vec<Left<'a>>,
    No,
>)
    requires
        steps.it() == *module,
    ensures
        r matches Ok(all) ==> all@.len() == module.gives@.len() && forall|g: int|
            0 <= g < all@.len() ==> is_left(
                *module,
                steps.kept_types(),
                read_launch(*asked.launch),
                g,
                #[trigger] all@[g],
            ),
{
    let mut all: Vec<Left<'a>> = Vec::new();
    let mut g: usize = 0;
    while g < module.gives.len()
        invariant
            g <= module.gives@.len() && all@.len() == g && steps.it() == *module,
            forall|k: int|
                0 <= k < g ==> is_left(
                    *module,
                    steps.kept_types(),
                    read_launch(*asked.launch),
                    k,
                    #[trigger] all@[k],
                ),
        decreases module.gives@.len() - g,
    {
        let left = result_at(asked, module, steps, g)?;
        all.push(left);
        g += 1;
    }
    Ok(all)
}

/// The elements of an array; 0 where they are more than 64 bits count.
pub(crate) fn elements(a: &ProgramArrayWire) -> (r: u64)
    ensures
        r == 0 || r == volume(a.shape@),
{
    count(&a.shape).unwrap_or(0)
}

/// **What a run leaves at number `n` of a result**: bytes that hold the number that the result's
/// value has there on its chip. It is so of a run over the exact reals and of one of which nothing
/// is known of the floats.
pub(crate) proof fn lemma_element_there(
    (module, types): (Module, Seq<Type>),
    k: KernelContract,
    rd: ByteReading,
    (g, left): (int, Left<'_>),
    (args, m0, m1): (Args, Mem, Mem),
    (exact, own): (bool, RunsOwn),
    n: int,
)
    requires
        has_types(values_of(module, types)),
        is_left(module, types, launch_of(k), g, left),
        placed(module.program(), k, args, m0),
        ran_by(module.program(), rd, launch_of(k), args, (m0, m1), exact, own),
        0 <= n < volume(left.array.shape@),
    ensures
        ({
            let (a, e) = (
                array_at(left.buffer, left.first, left.array.element),
                left.array.element,
            );
            let w = world(module.program(), rd, launch_of(k), args, m0, exact, own);
            let bs = element_bytes(m1, a.begins(args), e, n);
            &&& args.base.contains_key(a.buffer) && bs is Some && bs->0.len() == width(e)
            &&& holds_element(rd, e, number_of(module.m(left.value)(w), left.chip as int, n), bs->0)
        }),
{
    reveal(is_left);
    let (p, l, f) = (module.program(), launch_of(k), values_of(module, types));
    let w = world(p, rd, l, args, m0, exact, own);
    let (a, e) = (array_at(left.buffer, left.first, left.array.element), left.array.element);
    assert(p.gives[g] == crate::proofs::module::given_of(module.gives@[g]));
    let there = given_at(p, l, args, m0, g);
    assert(there is Some) by {
        reveal(placed);
    }
    assert(there == pointed(l, args, m0, pointer_of(p, g)));
    lemma_points_to(l, pointer_of(p, g), a, args, m0);
    let bytes = element_bytes(m1, there->0, p.gives[g].array.ty.element, n);
    assert(bytes is Some && exists|by: (int, int, HloIndex)| #[trigger]
        left_by(p, w, rd, g, n, bytes->0, by)) by {
        reveal(ran_by);
    }
    let by = choose|by: (int, int, HloIndex)| #[trigger] left_by(p, w, rd, g, n, bytes->0, by);
    let (c, v, i) = by;
    reveal(left_by);
    assert(those_on(given_arrays(p), c)[v] == g);
    assert(p.outputs[v] == module.m(left.value));
    lemma_place_of(left.array.shape@, i);
    assert(module.m(left.value)(w).ty == f.ty(left.value)) by {
        reveal(has_types);
        assert((f.m)(left.value)(w).ty == f.ty(left.value));
    }
}

// ---------------------------------------------------------------- What an element stands for
/// Element `n`, of type `of.0` in memory, is the number `q` to whoever reads its bits as one of
/// type `of.1`: the same type, or the integers that a float's bits are.
pub(crate) open spec fn stands_for(
    decode: spec_fn(Element, int) -> HloNum,
    n: HloNum,
    of: (Element, Element),
    q: real,
) -> bool {
    let read = rebitten(decode, n, of.0, of.1);
    is_known(of.1, read) && real_of(read) == q
}

/// Bytes that hold such an element are that number to a contract.
proof fn lemma_number_read(
    rd: ByteReading,
    w: RunStart,
    n: HloNum,
    of: (Element, Element),
    q: real,
    bytes: Seq<u8>,
)
    requires
        w.decode == (|e: Element, n: int| float_of(rd, e, bytes_of(n, width(e)))),
        has_numbers(rd, of.1) && width(of.0) == width(of.1),
        of.0 == of.1 || float_format(of.1) && (of.0 is U16 || of.0 is U32),
        bytes.len() == width(of.0),
        holds_element(rd, of.0, n, bytes),
        stands_for(w.decode, n, of, q),
    ensures
        float_of(rd, of.1, bytes) == HloNum::Real(q),
{
    if of.0 == of.1 {
        reveal(rebitten);
        lemma_number_held(rd, of.1, n, bytes);
    } else {
        lemma_bits_read(rd, w, of, n, bytes, q);
    }
}

// ---------------------------------------------------------------- Where an output's view reads
/// Where an output stands in a result: the columns of it that the view names, the block that is
/// just those, and the format of the numbers.
#[derive(Clone, Copy)]
pub(crate) struct Place {
    /// The columns.
    pub at: Columns,
    /// The block.
    pub block: Block,
    /// The format that the view reads.
    pub format: Element,
}

/// **The view names just the numbers of the block**, one row an item, in a format that the result's
/// array holds.
#[verifier::opaque]
pub(crate) open spec fn is_place(
    f: ModuleValues,
    codecs: Seq<RegisteredSpecWire>,
    v: ViewWire,
    left: Left<'_>,
    x: Place,
) -> bool {
    let (view, kept) = (read_view(v), left.array.element);
    &&& reads_columns(view, x.at, false, left.first as int)
    &&& view.cells.len() == 1 && view.cells[0].buffer == BufferId(left.buffer.0 as nat)
    &&& view.cells[0].dtype.width == width(x.format) && width(kept) == width(x.format)
    &&& kept == x.format || float_format(x.format) && (kept is U16 || kept is U32)
    &&& v.codec < codecs.len() && names_format(codecs[v.codec as int].id@, x.format)
    &&& is_block(f, left.value, x.at.width as int, x.block) && f.ty(left.value).shape
        == left.array.shape@
    &&& x.at.count > 0 && x.block.row == x.at.row && x.block.column == x.at.first && x.block.columns
        == x.at.count
}

/// The block that is just these columns, if one is.
fn block_at(all: &[Block], at: Columns) -> (r: Option<Block>)
    ensures
        r matches Some(b) ==> {
            &&& exists|n: int| 0 <= n < all@.len() && #[trigger] all@[n] == b
            &&& b.row == at.row && b.column == at.first && b.columns == at.count
        },
{
    let mut n: usize = 0;
    while n < all.len()
        invariant
            n <= all@.len(),
        decreases all@.len() - n,
    {
        let b = all[n];
        if b.row == at.row && b.column == at.first && b.columns == at.count {
            return Some(b);
        }
        n += 1;
    }
    None
}

/// **Where `view` stands in result `left`.** The block has a row for each item that a launch may
/// have.
pub(crate) fn find_place(
    asked: Asked<'_>,
    steps: &Steps<'_>,
    view: &ViewWire,
    left: &Left<'_>,
) -> (r: Result<Place, No>)
    requires
        steps.right(),
        steps.values().ty(left.value).shape == left.array.shape@,
    ensures
        r matches Ok(x) ==> {
            &&& is_place(steps.values(), asked.codecs@, *view, *left, x)
            &&& asked.contract.items.words@.len() == 0 && at_most(
                read_asserts(asked.facts@),
                read_linear(asked.contract.items.linear),
                x.block.rows as int,
            )
        },
{
    let items = &asked.contract.items.linear;
    let starts = Starts { array: left.first, table: 0 };
    if view.cells.len() != 1 || view.cells[0].buffer.0 != left.buffer.0 {
        return Err("an output into another buffer than the result's");
    }
    let at = stored(view, items, elements(left.array), starts)?;
    if at.count == 0 {
        return Err("an output of no numbers");
    }
    let Some(format) = format_of(asked.codecs, view.codec) else {
        return Err("a format that no program has");
    };
    let kept = left.array.element;
    if !holds(kept, format) || view.cells[0].width != bytes(kept) {
        return Err("a result in another format than the output's");
    }
    let all = blocks(steps, left.value, at.width)?;
    let Some(block) = block_at(all.as_slice(), at) else {
        return Err("no value of its own at the output's place");
    };
    let most = asked.most_items()?;
    if most > block.rows {
        return Err("more items than the output's value has rows");
    }
    let x = Place { at, block, format };
    proof {
        reveal(read_view);
        reveal(is_place);
        reveal(made_of);
        reveal(are_blocks);
        reveal(at_most);
    }
    Ok(x)
}

// ---------------------------------------------------------------- What stands there
/// The premise under which an output of node `j` is asked of item `i`: the chip that it comes from
/// knows the row, and it is the one that the node's own chip has.
pub(crate) open spec fn is_asked(u: Lowered, r: ProgramLaunch, i: int, j: int, chip: int) -> bool {
    u.happened(r) && u.item(r, i) && has_row_of(u, r, i, j, chip)
}

/// The chip is the node's own, or every chip has the node.
pub(crate) open spec fn has_it_too(u: Lowered, j: int, chip: int) -> bool {
    chip == u.nodes[j].chip || 0 <= chip < u.p.chips && on_every_chip(u, j)
}

/// **Where the request's nodes up to `j` are known, such a chip is asked.**
pub(crate) proof fn lemma_known_is_asked(u: Lowered, r: ProgramLaunch, i: int, j: int, chip: int)
    requires
        0 <= j && has_it_too(u, j, chip),
        u.happened(r) && u.item(r, i) && u.request_known(r, i, j + 1),
    ensures
        is_asked(u, r, i, j, chip),
        is_row((u.nodes[j].m)(u.start(r)), u.nodes[j].chip, i),
{
    lemma_known_with(u, r, i, j);
    if chip == u.nodes[j].chip {
        reveal(has_row_of);
    } else {
        reveal(on_every_chip);
        assert(has_row_of(u, r, i, j, chip));
    }
}

/// Item `i`'s row of node `j`, as the node's own chip has it, is on chip `chip` row `i` of value
/// `v`, `long` numbers, each as `of` says ([`stands_for`]).
#[verifier::opaque]
pub(crate) open spec fn has_row_there(
    u: Lowered,
    (r, i, j): (ProgramLaunch, int, int),
    v: HloMeaning,
    chip: int,
    of: (Element, Element),
    long: int,
) -> bool {
    let w = u.start(r);
    let want = row_of((u.nodes[j].m)(w), u.nodes[j].chip, i);
    want.len() == long && forall|e: int|
        0 <= e < long ==> stands_for(w.decode, #[trigger] cell(v(w), chip, i, e), of, want[e])
}

/// **On chip `chip` value `v` has node `j`'s value**, wherever that chip has the node's row: for
/// each item the row, number by number, as it is or as its bits.
#[verifier::opaque]
pub(crate) open spec fn has_node(
    u: Lowered,
    j: int,
    v: HloMeaning,
    chip: int,
    of: (Element, Element),
    long: int,
) -> bool {
    forall|r: ProgramLaunch, i: int| #[trigger]
        is_asked(u, r, i, j, chip) ==> has_row_there(u, (r, i, j), v, chip, of, long)
}

/// `v` has the numbers of `z`, each as `of` says, wherever they are known.
#[verifier::opaque]
spec fn held_as(z: HloMeaning, v: HloMeaning, of: (Element, Element)) -> bool {
    forall|w: RunStart, c: int, i: int, e: int|
        w.exact && is_known(z(w).ty.element, #[trigger] cell(z(w), c, i, e)) ==> stands_for(
            w.decode,
            cell(v(w), c, i, e),
            of,
            real_of(cell(z(w), c, i, e)),
        )
}

/// `x` has the numbers of `z` themselves, in type `to`.
#[verifier::opaque]
pub(crate) open spec fn same_reals(z: HloMeaning, x: HloMeaning, to: Element) -> bool {
    forall|w: RunStart, c: int, i: int, e: int|
        w.exact && is_known(z(w).ty.element, #[trigger] cell(z(w), c, i, e)) ==> {
            let n = cell(x(w), c, i, e);
            x(w).ty.element == to && is_known(to, n) && real_of(n) == real_of(cell(z(w), c, i, e))
        }
}

/// The numbers themselves are held as they are.
proof fn lemma_held_plain(z: HloMeaning, x: HloMeaning, to: Element)
    requires
        same_reals(z, x, to),
    ensures
        held_as(z, x, (to, to)),
{
    reveal(same_reals);
    reveal(held_as);
    reveal(rebitten);
}

/// And as their bits, where those are taken.
proof fn lemma_held_bits(z: HloMeaning, x: HloMeaning, v: HloMeaning, f: Element, to: Ty)
    requires
        same_reals(z, x, f),
        float_format(f) && !float_format(to.element),
        v == means::bits_as(x, to),
    ensures
        held_as(z, v, (to.element, f)),
{
    reveal(same_reals);
    reveal(held_as);
    assert forall|w: RunStart, c: int, i: int, e: int|
        w.exact && is_known(z(w).ty.element, #[trigger] cell(z(w), c, i, e)) implies stands_for(
        w.decode,
        cell(v(w), c, i, e),
        (to.element, f),
        real_of(cell(z(w), c, i, e)),
    ) by {
        let n = cell(x(w), c, i, e);
        assert(is_known(f, n) && x(w).ty.element == f);
        assert(cell(v(w), c, i, e) == rebitten(w.decode, n, f, to.element));
        reveal(rebitten);
    }
}

/// A wider float has the narrower one's number.
proof fn lemma_wider(z: HloMeaning, x: HloMeaning, to: Ty)
    requires
        forall|w: RunStart| float_format((#[trigger] z(w)).ty.element),
        float_format(to.element),
        x == means::convert(z, to),
    ensures
        same_reals(z, x, to.element),
{
    reveal(same_reals);
    reveal(converted);
}

/// A value that is the bits of numbers is held as those: its elements are the bits.
proof fn lemma_held_moved(z: HloMeaning, v: HloMeaning, f: Element, own: Ty)
    requires
        z == means::bits_as(v, Ty { element: f, shape: own.shape }),
        forall|w: RunStart| (#[trigger] v(w)).ty == own,
    ensures
        held_as(z, v, (own.element, f)),
{
    reveal(held_as);
    assert forall|w: RunStart, c: int, i: int, e: int|
        w.exact && is_known(z(w).ty.element, #[trigger] cell(z(w), c, i, e)) implies stands_for(
        w.decode,
        cell(v(w), c, i, e),
        (own.element, f),
        real_of(cell(z(w), c, i, e)),
    ) by {
        assert(v(w).ty == own);
        assert(cell(z(w), c, i, e) == rebitten(w.decode, cell(v(w), c, i, e), own.element, f));
    }
}

/// **A value that holds a node's numbers has the node**, on the node's chip, or on any where every
/// chip has it.
proof fn lemma_has_node(
    u: Lowered,
    j: int,
    v: HloMeaning,
    chip: int,
    of: (Element, Element),
    shape: Seq<u64>,
)
    requires
        0 <= j < u.k.body.len(),
        held_as(u.nodes[j].m, v, of),
        shape.len() == 2,
        forall|w: RunStart| (#[trigger] (u.nodes[j].m)(w)).ty.shape == shape,
    ensures
        has_node(u, j, v, chip, of, shape[1] as int),
{
    reveal(has_node);
    assert forall|r: ProgramLaunch, i: int| #[trigger]
        is_asked(u, r, i, j, chip) implies has_row_there(
        u,
        (r, i, j),
        v,
        chip,
        of,
        shape[1] as int,
    ) by {
        let w = u.start(r);
        let z = (u.nodes[j].m)(w);
        reveal(has_row_of);
        assert(is_row(z, chip, i) && row_of(z, chip, i) == row_of(z, u.nodes[j].chip, i));
        assert(w.exact) by {
            reveal(world);
        }
        reveal(has_row_there);
        reveal(row_of);
        reveal(is_row);
        assert forall|e: int| 0 <= e < shape[1] implies stands_for(
            w.decode,
            #[trigger] cell(v(w), chip, i, e),
            of,
            row_of(z, u.nodes[j].chip, i)[e],
        ) by {
            reveal(held_as);
            assert(is_known(z.ty.element, cell(z, chip, i, e)));
            assert(row_of(z, chip, i)[e] == real_of(cell(z, chip, i, e)));
        }
    }
}

/// What `v` was before its bits were read in another type, if that is all that made it.
pub(crate) fn cast_from(steps: &Steps<'_>, v: Val) -> (r: Option<Val>)
    requires
        steps.right(),
    ensures
        r matches Some(x) ==> steps.values().has(v) && (steps.values().m)(v) == means::bits_as(
            (steps.values().m)(x),
            steps.values().ty(v),
        ),
{
    match steps.maker(v) {
        Some((Operation::BitcastConvert, from)) if from.len() == 1 => {
            proof {
                let f = steps.values();
                reveal(result);
                assert((f.m)(v) =~= means::bits_as((f.m)(from@[0]), f.ty(v)));
            }
            Some(from[0])
        },
        _ => None,
    }
}

/// What `v` was before its numbers were given another type.
fn converted_from(steps: &Steps<'_>, v: Val) -> (r: Option<Val>)
    requires
        steps.right(),
    ensures
        r matches Some(x) ==> steps.values().has(v) && (steps.values().m)(v) == means::convert(
            (steps.values().m)(x),
            steps.values().ty(v),
        ),
{
    match steps.maker(v) {
        Some((Operation::Convert, from)) if from.len() == 1 => {
            proof {
                let f = steps.values();
                reveal(result);
                assert((f.m)(v) =~= means::convert((f.m)(from@[0]), f.ty(v)));
            }
            Some(from[0])
        },
        _ => None,
    }
}

/// Whether `x`, of type `format`, has the numbers of `value`: it is that, or a wider float that was
/// made of it.
pub(crate) fn is_same_reals(steps: &Steps<'_>, value: Val, x: Val, format: Element) -> (r: bool)
    requires
        steps.right(),
    ensures
        r ==> {
            let f = steps.values();
            f.has(x) && f.ty(x).element == format && same_reals((f.m)(value), (f.m)(x), format)
        },
{
    let (Some(from), Some(to)) = (steps.ty(value), steps.ty(x)) else {
        return false;
    };
    if !same_element(to.element, format) {
        return false;
    }
    let ghost f = steps.values();
    proof {
        lemma_has_types(steps);
        reveal(has_types);
    }
    if x.0 == value.0 {
        proof {
            assert(x == value);
            reveal(same_reals);
        }
        return true;
    }
    if !same_element(from.element, Element::Bf16) || !same_element(format, Element::F32) {
        return false;
    }
    let Some(y) = converted_from(steps, x) else {
        return false;
    };
    if y.0 != value.0 {
        return false;
    }
    proof {
        assert(y == value);
        lemma_wider((f.m)(value), (f.m)(x), f.ty(x));
    }
    true
}

/// Whether `v`, in an array of `kept`, holds the node's value `at` in the format that is read.
fn is_held(steps: &Steps<'_>, at: ValueSeen, v: Val, kept: Element, format: Element) -> (r: bool)
    requires
        steps.right(),
        kept == format || float_format(format) && !float_format(kept),
    ensures
        r ==> {
            let f = steps.values();
            let z = at.meaning(f);
            &&& at.of is Itself && f.has(v) && held_as(z, (f.m)(v), (kept, format))
            &&& forall|w: RunStart| (#[trigger] z(w)).ty.shape == f.ty(v).shape
        },
{
    let (Some(own), Some(node)) = (steps.ty(v), steps.ty(at.value)) else {
        return false;
    };
    // What no operation of the module makes, no output stores.
    if !at.is_itself() {
        return false;
    }
    if !same_element(own.element, kept) || !same_shape(&own.shape, &node.shape) {
        return false;
    }
    let ghost f = steps.values();
    let ghost z = at.meaning(f);
    proof {
        lemma_has_types(steps);
        reveal(has_types);
    }
    if let Some(of) = at.bits_of {
        if !same_element(of, format) {
            return false;
        }
        if v.0 == at.value.0 {
            // The bits as they are.
            proof {
                assert(v == at.value);
                lemma_held_moved(z, (f.m)(v), format, f.ty(v));
            }
            return true;
        }
        // Or the numbers that they are, in an array of those.

        let Some(x) = cast_from(steps, v) else {
            return false;
        };
        if x.0 != at.value.0 || !same_element(kept, format) {
            return false;
        }
        proof {
            assert(x == at.value);
            assert(f.ty(v) == (Ty { element: format, shape: f.ty(at.value).shape }));
            assert((f.m)(v) == z);
            reveal(same_reals);
            lemma_held_plain(z, (f.m)(v), format);
        }
        return true;
    }
    if same_element(kept, format) {
        if is_same_reals(steps, at.value, v, format) {
            proof {
                lemma_held_plain(z, (f.m)(v), format);
            }
            return true;
        }
        return false;
    }
    let Some(x) = cast_from(steps, v) else {
        return false;
    };
    if !is_same_reals(steps, at.value, x, format) {
        return false;
    }
    proof {
        lemma_held_bits(z, (f.m)(x), (f.m)(v), format, f.ty(v));
    }
    true
}

// ---------------------------------------------------------------- One output
/// No launch has more items than so many.
pub(crate) proof fn lemma_items_below(u: Lowered, r: ProgramLaunch, i: int, most: int)
    requires
        u.happened(r),
        u.item(r, i),
        u.k.items.words.len() == 0,
        at_most(u.k.events[0].int_pre, u.k.items.linear, most),
    ensures
        0 <= i < most,
{
    assert(ints_hold(u.k.events[0].int_pre, r.m0, r.args)) by {
        reveal(Lowered::happened);
    }
    reveal(at_most);
    reveal_with_fuel(sum_words, 1);
    assert(eval_linear(r.args, Seq::empty(), u.k.items.linear) matches Some(n) && n <= most);
}

/// What an output's proof takes: where it stands, and which result that is.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct Found<'a> {
    /// The module.
    pub module: Module,
    /// The types of its values.
    pub types: Seq<Type>,
    /// The plan's codecs.
    pub codecs: Seq<RegisteredSpecWire>,
    /// The output's view.
    pub view: ViewWire,
    /// Which result it is in.
    pub result: int,
    /// That result.
    pub left: Left<'a>,
    /// Where it stands there.
    pub place: Place,
}

impl Found<'_> {
    /// All that was found, in the words of a unit.
    spec fn stands(self, u: Lowered, o: int) -> bool {
        let (f, x) = (values_of(self.module, self.types), self.place);
        &&& u.p == self.module.program() && has_types(f)
        &&& u.rd.codecs == u.sem.codecs && reads_codecs(u.rd, self.codecs)
        &&& u.k.outputs[o].view == read_view(self.view)
        &&& is_left(self.module, self.types, launch_of(u.k), self.result, self.left)
        &&& is_place(f, self.codecs, self.view, self.left, x)
        &&& u.k.items.words.len() == 0
        &&& at_most(u.k.events[0].int_pre, u.k.items.linear, x.block.rows as int)
    }

    /// The run that the view reads.
    spec fn run(self) -> RowRun {
        run_of_columns(
            read_view(self.view),
            self.place.at,
            false,
            self.place.format,
            self.left.first as int,
        )
    }

    /// The type of the elements in memory, and the one that they are read as.
    spec fn of(self) -> (Element, Element) {
        (self.left.array.element, self.place.format)
    }
}

/// The format of the view is one of numbers, and the view reads the run in it.
proof fn lemma_found_reads(x: Found<'_>, u: Lowered, o: int)
    requires
        x.stands(u, o),
    ensures
        has_numbers(u.rd, x.place.format),
        stands_in(as_port(u.k.outputs[o].view), u.rd, x.run()),
{
    reveal(is_place);
    let (n, e, v) = (x.view.codec as int, x.place.format, read_view(x.view));
    assert(names_format(x.codecs[n].id@, e));
    reveal(reads_codecs);
    assert(v.codec == (u.rd.codec)(e)) by {
        reveal(read_view);
    }
    reveal(reads_columns);
}

/// How a run over the exact reals reads bits.
proof fn lemma_start_reads(u: Lowered, r: ProgramLaunch)
    ensures
        u.start(r).exact,
        u.start(r).decode == (|e: Element, n: int| float_of(u.rd, e, bytes_of(n, width(e)))),
{
    reveal(world);
}

/// One number of an item, as the run left it.
proof fn lemma_found_number(
    x: Found<'_>,
    u: Lowered,
    o: int,
    (r, i, j): (ProgramLaunch, int, int),
    e: int,
)
    requires
        x.stands(u, o),
        u.happened(r),
        0 <= i < x.place.block.rows,
        has_row_there(
            u,
            (r, i, j),
            x.module.m(x.place.block.value),
            x.left.chip as int,
            x.of(),
            x.place.at.count as int,
        ),
        0 <= e < x.place.at.count,
    ensures
        r.args.base.contains_key(x.run().array.buffer),
        reads_number(
            u.rd,
            x.run(),
            r.m1,
            r.args,
            i,
            e,
            row_of((u.nodes[j].m)(u.start(r)), u.nodes[j].chip, i)[e],
        ),
{
    let (f, b, at, w) = (values_of(x.module, x.types), x.place.block, x.place.at, u.start(r));
    let (chip, wide) = (x.left.chip as int, at.width as int);
    let n = (b.row + i) * wide + b.column + e;
    lemma_found_reads(x, u, o);
    reveal(is_place);
    assert(0 <= n < volume(x.left.array.shape@)) by {
        reveal(is_block);
        lemma_mul_inequality(b.row + i + 1, b.row + b.rows, wide);
        lemma_mul_is_distributive_add_other_way(wide, b.row + i, 1);
        vstd::arithmetic::mul::lemma_mul_nonnegative(b.row + i, wide);
    }
    assert(launched(u.p, u.k, r.args, r.m0) && ran_by(
        u.p,
        u.rd,
        launch_of(u.k),
        r.args,
        (r.m0, r.m1),
        true,
        r.own,
    )) by {
        reveal(Lowered::happened);
    }
    lemma_element_there(
        (x.module, x.types),
        u.k,
        u.rd,
        (x.result, x.left),
        (r.args, r.m0, r.m1),
        (true, r.own),
        n,
    );
    lemma_start_reads(u, r);
    let own = cell(x.module.m(b.value)(w), chip, i, e);
    assert(own == number_of(x.module.m(x.left.value)(w), chip, n)) by {
        reveal(is_block);
        assert(cell((f.m)(b.value)(w), chip, i, e) == number_of((f.m)(x.left.value)(w), chip, n));
    }
    let want = row_of((u.nodes[j].m)(w), u.nodes[j].chip, i);
    assert(stands_for(w.decode, own, x.of(), want[e])) by {
        reveal(has_row_there);
    }
    let a = array_at(x.left.buffer, x.left.first, x.left.array.element);
    let bs = element_bytes(r.m1, a.begins(r.args), a.element, n)->0;
    lemma_number_read(u.rd, w, own, x.of(), want[e], bs);
    assert(number_at(x.run(), i, e) == n);
    assert(x.run().array.begins(r.args) == a.begins(r.args));
}

/// What is found of an output of node `j`: its place has the node's value.
spec fn is_there(x: Found<'_>, u: Lowered, o: int, j: nat) -> bool {
    &&& x.stands(u, o) && u.k.outputs[o].source == Operand::Body(j) && j < u.k.body.len()
    &&& has_node(
        u,
        j as int,
        x.module.m(x.place.block.value),
        x.left.chip as int,
        x.of(),
        x.place.at.count as int,
    )
}

/// Item `i`'s row of the node is what the output holds.
proof fn lemma_found_holds(
    x: Found<'_>,
    u: Lowered,
    (o, j): (int, nat),
    (r, i): (ProgramLaunch, int),
)
    requires
        is_there(x, u, o, j),
        is_asked(u, r, i, j as int, x.left.chip as int),
        is_row((u.nodes[j as int].m)(u.start(r)), u.nodes[j as int].chip, i),
    ensures
        u.output_holds(r, i, o),
{
    let long = x.place.at.count as int;
    lemma_items_below(u, r, i, x.place.block.rows as int);
    let want = row_of((u.nodes[j as int].m)(u.start(r)), u.nodes[j as int].chip, i);
    let there = (r, i, j as int);
    assert(has_row_there(
        u,
        there,
        x.module.m(x.place.block.value),
        x.left.chip as int,
        x.of(),
        long,
    )) by {
        reveal(has_node);
    }
    assert(want.len() == long) by {
        reveal(has_row_there);
    }
    lemma_found_reads(x, u, o);
    assert forall|e: int| 0 <= e < long implies #[trigger] reads_number(
        u.rd,
        x.run(),
        r.m1,
        r.args,
        i,
        e,
        want[e],
    ) by {
        lemma_found_number(x, u, o, there, e);
    }
    assert(r.args.base.contains_key(x.run().array.buffer)) by {
        reveal(is_place);
        lemma_found_number(x, u, o, there, 0);
    }
    lemma_view_holds(u.rd, r.m1, r.args, u.k.outputs[o], x.run(), i, want);
    lemma_node_wanted(u, r, i, o, j);
    reveal(Lowered::output_holds);
}

/// Where all chips have a row, each is asked for it.
pub(crate) proof fn lemma_all_are_asked(u: Lowered, r: ProgramLaunch, i: int, j: int, chip: int)
    requires
        0 <= chip < u.p.chips && u.happened(r) && u.item(r, i) && u.row_on_all(r, i, j),
    ensures
        is_asked(u, r, i, j, chip),
        is_row((u.nodes[j].m)(u.start(r)), u.nodes[j].chip, i),
{
    reveal(Lowered::row_on_all);
    reveal(has_row_of);
    assert(is_row((u.nodes[j].m)(u.start(r)), chip, i));
}

/// **An output whose place has the node's value owes nothing**; and it tells what the node has.
proof fn lemma_found_owes_nothing(x: Found<'_>, u: Lowered, o: int, j: nat)
    requires
        is_there(x, u, o, j) && has_it_too(u, j as int, x.left.chip as int),
    ensures
        u.output_owed(o) && u.output_tells(o),
{
    let chip = x.left.chip as int;
    assert(u.output_owed(o)) by {
        reveal(Lowered::output_owed);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && u.request_known(
                r,
                i,
                nodes_up_to(u.k.outputs[o].source),
            ) implies #[trigger] u.output_holds(r, i, o) by {
            reveal(nodes_up_to);
            lemma_known_is_asked(u, r, i, j as int, chip);
            lemma_found_holds(x, u, (o, j), (r, i));
        }
    }
    assert(0 <= chip < u.p.chips) by {
        reveal(is_left);
    }
    reveal(Lowered::output_tells);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.row_on_all(
            r,
            i,
            j as int,
        ) implies #[trigger] u.output_holds(r, i, o) by {
        lemma_all_are_asked(u, r, i, j as int, chip);
        lemma_found_holds(x, u, (o, j), (r, i));
    }
}

/// Node `j`'s note is a choice's.
pub(crate) open spec fn drawn_by_note(notes: Seq<LoweringNote>, who: WhoHasWhat, j: int) -> bool {
    let n = who.nodes@[j].note as int;
    n < notes.len() && (notes[n] is Chosen || notes[n] is Experts)
}

/// Of each node whose note is of what all chips made together: every chip has its value. It is
/// shown with the nodes ([`super::nodes`]).
#[verifier::opaque]
pub(crate) open spec fn joins_everywhere(
    u: Lowered,
    notes: Seq<LoweringNote>,
    who: WhoHasWhat,
) -> bool {
    forall|j: int|
        0 <= j < who.nodes@.len() && who.nodes@[j].note < notes.len()
            && notes[who.nodes@[j].note as int].everywhere() ==> #[trigger] on_every_chip(u, j)
}

/// The unit that the check speaks of, for a model and a reading of bytes that the plan's tables
/// stand for.
pub(crate) open spec fn unit_of_check(
    f: NotedModule,
    c: ContractWire,
    tables: Tables,
    who: WhoHasWhat,
    u: Lowered,
) -> bool {
    &&& u == lowered(f, read_contract(c), u.sem, u.rd, tables.1, who)
    &&& forall|table: Seq<RegisteredSpec>| #[trigger]
        same_rows(tables.1, table) ==> reads_operators(u.sem.policy, table)
    &&& u.rd.codecs == u.sem.codecs && reads_codecs(u.rd, tables.0)
    &&& kernels_keep(f.noted(), u.rd)
}

/// Output `o` is of a node that a choice made.
pub(crate) open spec fn drawn_from(
    f: NotedModule,
    c: ContractWire,
    who: WhoHasWhat,
    o: int,
) -> bool {
    c.outputs@[o].source matches OperandWire::Body(j) && drawn_by_note(f.noted(), who, j as int)
}

/// **Output `o` is right**: it owes nothing, whatever the model and the reading of bytes, once the
/// joins are on every chip; and where its node is a choice's, it tells what the choice gave.
#[verifier::opaque]
pub(crate) open spec fn output_right(
    f: NotedModule,
    c: ContractWire,
    tables: Tables,
    who: WhoHasWhat,
    o: int,
) -> bool {
    forall|u: Lowered| #[trigger]
        unit_of_check(f, c, tables, who, u) && joins_everywhere(u, f.noted(), who)
            ==> u.output_owed(o) && (drawn_from(f, c, who, o) ==> u.output_tells(o))
}

/// **All outputs that hold a node's value are right, so the part is shown.**
pub(crate) proof fn lemma_outputs_shown(
    f: NotedModule,
    c: ContractWire,
    tables: Tables,
    who: WhoHasWhat,
    u: Lowered,
)
    requires
        forall|o: int|
            0 <= o < c.outputs@.len() && !((#[trigger] c.outputs@[o]).source is Input)
                ==> output_right(f, c, tables, who, o),
        unit_of_check(f, c, tables, who, u),
        joins_everywhere(u, f.noted(), who),
    ensures
        outputs_shown(u),
{
    reveal(read_operand);
    reveal(outputs_shown);
    reveal(read_contract);
    assert forall|o: int|
        0 <= o < u.k.outputs.len() && copy_source(u.k, o) < 0 implies #[trigger] u.output_owed(
        o,
    ) by {
        assert(u.k.outputs[o] == read_output(c.outputs@[o]));
        reveal(output_right);
    }
}

/// **And each output of a choice tells what the choice gave.**
pub(crate) proof fn lemma_draw_told(
    f: NotedModule,
    c: ContractWire,
    tables: Tables,
    who: WhoHasWhat,
    u: Lowered,
    b: int,
)
    requires
        forall|o: int|
            0 <= o < c.outputs@.len() && !((#[trigger] c.outputs@[o]).source is Input)
                ==> output_right(f, c, tables, who, o),
        unit_of_check(f, c, tables, who, u),
        joins_everywhere(u, f.noted(), who),
        0 <= b && drawn_by_note(f.noted(), who, b),
    ensures
        forall|o: int|
            0 <= o < u.k.outputs.len() && u.k.outputs[o].source == Operand::Body(b as nat)
                ==> #[trigger] u.output_tells(o),
{
    reveal(read_operand);
    reveal(read_contract);
    assert forall|o: int|
        0 <= o < u.k.outputs.len() && u.k.outputs[o].source == Operand::Body(
            b as nat,
        ) implies #[trigger] u.output_tells(o) by {
        assert(u.k.outputs[o] == read_output(c.outputs@[o]));
        assert(c.outputs@[o].source matches OperandWire::Body(j) && j as int == b);
        assert(output_right(f, c, tables, who, o));
        reveal(output_right);
    }
}

/// A list of the module's results, each what the launch has.
pub(crate) open spec fn are_left(steps: Steps<'_>, l: Launch, all: Seq<Left<'_>>) -> bool {
    forall|g: int|
        0 <= g < all.len() ==> is_left(steps.it(), steps.kept_types(), l, g, #[trigger] all[g])
}

/// Chip `chip` has node `j`'s value as value `v` of the module, in each unit that the check speaks
/// of ([`has_node`]).
#[verifier::opaque]
pub(crate) open spec fn has_node_in_each(
    f: NotedModule,
    c: ContractWire,
    tables: Tables,
    who: WhoHasWhat,
    j: int,
    (v, chip): (Val, u64),
    of: (Element, Element),
) -> bool {
    let long = f.values().ty(v).shape[1] as int;
    forall|u: Lowered| #[trigger]
        unit_of_check(f, c, tables, who, u) && joins_everywhere(u, f.noted(), who) ==> has_it_too(
            u,
            j,
            chip as int,
        ) && has_node(u, j, f.it().m(v), chip as int, of, long)
}

/// Whether value `v` has on chip `chip` the row of node `j` for each item, as elements of `of.0`
/// that are read as numbers of `of.1`.
pub(crate) fn check_held(
    asked: Asked<'_>,
    (f, steps): (&NotedModule, &Steps<'_>),
    who: &WhoHasWhat,
    j: u64,
    (v, chip): (Val, u64),
    of: (Element, Element),
) -> (r: Result<(), No>)
    requires
        asked.right() && steps.right() && steps.it() == f.it() && steps.values() == f.values(),
        who.nodes@.len() == asked.contract.body@.len(),
        chip < f.it().chips,
        of.0 == of.1 || float_format(of.1) && !float_format(of.0),
    ensures
        r is Ok ==> {
            &&& j < asked.contract.body@.len() && f.values().ty(v).shape.len() == 2
            &&& has_node_in_each(*f, *asked.contract, asked.tables(), *who, j as int, (v, chip), of)
        },
{
    if j >= who.nodes.len() as u64 {
        return Err("a node of which the walk says nothing");
    }
    let seen = &who.nodes[j as usize];
    let notes = f.notes();
    let everywhere = seen.note < notes.len() && notes[seen.note].is_everywhere();
    if seen.chip != chip && !everywhere {
        return Err("an output of a value that another chip has");
    }
    let rows = match steps.ty(v) {
        Some(t) => t.shape.len() == 2,
        None => false,
    };
    if !rows || !is_held(steps, seen.at, v, of.0, of.1) {
        return Err("another value than that of the node which the output names");
    }
    proof {
        let c = *asked.contract;
        reveal(has_node_in_each);
        assert forall|u: Lowered| #[trigger]
            unit_of_check(*f, c, asked.tables(), *who, u) && joins_everywhere(
                u,
                f.noted(),
                *who,
            ) implies has_it_too(u, j as int, chip as int) && has_node(
            u,
            j as int,
            f.it().m(v),
            chip as int,
            of,
            f.values().ty(v).shape[1] as int,
        ) by {
            reveal(read_contract);
            assert(u.nodes[j as int].m == seen.at.meaning(f.values()));
            assert(on_every_chip(u, j as int) || seen.chip == chip) by {
                reveal(joins_everywhere);
            }
            assert((f.values().m)(v) == f.it().m(v));
            lemma_has_node(u, j as int, f.it().m(v), chip as int, of, f.values().ty(v).shape);
        }
    }
    Ok(())
}

/// Whether result `g` holds what output `o`, the value of node `j`, asks for.
fn check_in(
    asked: Asked<'_>,
    (f, steps): (&NotedModule, &Steps<'_>),
    who: &WhoHasWhat,
    (o, j): (usize, u64),
    left: &Left<'_>,
    g: Ghost<int>,
) -> (r: Result<(), No>)
    requires
        asked.right() && steps.right() && steps.it() == f.it() && steps.values() == f.values(),
        o < asked.contract.outputs@.len(),
        asked.contract.outputs@[o as int].source == OperandWire::Body(j),
        who.nodes@.len() == asked.contract.body@.len(),
        is_left(steps.it(), steps.kept_types(), read_launch(*asked.launch), g@, *left),
    ensures
        r is Ok ==> output_right(*f, *asked.contract, asked.tables(), *who, o as int),
{
    proof {
        reveal(read_operand);
    }
    proof {
        reveal(is_left);
    }
    let view = &asked.contract.outputs[o].view;
    let place = find_place(asked, steps, view, left)?;
    let kept = left.array.element;
    proof {
        reveal(is_place);
    }
    let v = place.block.value;
    check_held(asked, (f, steps), who, j, (v, left.chip), (kept, place.format))?;
    proof {
        let c = *asked.contract;
        let x = Found {
            module: steps.it(),
            types: steps.kept_types(),
            codecs: asked.codecs@,
            view: *view,
            result: g@,
            left: *left,
            place,
        };
        asked.lemma_reads();
        lemma_has_types(steps);
        reveal(output_right);
        assert forall|u: Lowered| #[trigger]
            unit_of_check(*f, c, asked.tables(), *who, u) && joins_everywhere(
                u,
                f.noted(),
                *who,
            ) implies u.output_owed(o as int) && u.output_tells(o as int) by {
            reveal(read_contract);
            assert(u.k.outputs[o as int] == read_output(c.outputs@[o as int]));
            assert(x.stands(u, o as int));
            assert(f.values().ty(v).shape == seq![place.block.rows, place.block.columns]) by {
                reveal(is_block);
            }
            reveal(has_node_in_each);
            assert(is_there(x, u, o as int, j as nat));
            lemma_found_owes_nothing(x, u, o as int, j as nat);
        }
    }
    Ok(())
}

/// Each value of the walk's list that the text makes for some items alone is what it says.
#[verifier::opaque]
pub(crate) open spec fn all_some_right(who: WhoHasWhat, f: ModuleValues) -> bool {
    forall|n: int| 0 <= n < who.some@.len() ==> #[trigger] some_right(who.some@, f, n)
}

/// **Whether output `o`, which holds a node's value, finds it where its view reads.** Several
/// arrays may lie in one buffer: the output is in the one that its place falls in.
pub(crate) fn check_output(
    asked: Asked<'_>,
    of: (&NotedModule, &Steps<'_>),
    who: &WhoHasWhat,
    results: &[Left<'_>],
    o: usize,
) -> (r: Result<(), No>)
    requires
        asked.right() && of.1.right() && of.1.it() == of.0.it() && of.1.values() == of.0.values(),
        o < asked.contract.outputs@.len(),
        who.nodes@.len() == asked.contract.body@.len(),
        all_some_right(*who, of.0.values()),
        are_left(*of.1, read_launch(*asked.launch), results@),
    ensures
        r is Ok ==> output_right(*of.0, *asked.contract, asked.tables(), *who, o as int),
{
    let out = &asked.contract.outputs[o];
    let j = match &out.source {
        OperandWire::Body(j) => *j,
        _ => return Err("an output of an operand that goes on over the items"),
    };
    if out.view.cells.is_empty() {
        return Err("a view of no cell");
    }
    // The rows of a store, which some items have not, are at their slots of a pool.

    let in_a_pool = !out.live.is_empty();
    // One that a request leaves in a store of states goes by the request, which the pin names.
    let of_states = out.pin.is_some();
    let mut why = "an output into a buffer that the program does not write";
    let mut g: usize = 0;
    while g < results.len()
        invariant
            g <= results@.len(),
            asked.right() && of.1.right() && of.1.it() == of.0.it() && of.1.values()
                == of.0.values(),
            o < asked.contract.outputs@.len() && *out == asked.contract.outputs@[o as int],
            out.source == OperandWire::Body(j) && out.view.cells@.len() > 0,
            who.nodes@.len() == asked.contract.body@.len(),
            all_some_right(*who, of.0.values()),
            are_left(*of.1, read_launch(*asked.launch), results@),
        decreases results@.len() - g,
    {
        if results[g].buffer.0 == out.view.cells[0].buffer.0 {
            // A store of rows is told by its note: an entry's view has a pin too, the block that
            // its row ends, and is of no store of states.
            let shown = if in_a_pool && has_rows(of.0.notes(), results[g].value) {
                row_runs::check_in_rows(asked, of, who, (o, j), &results[g], Ghost(g as int))
            } else if of_states {
                state_rows::check_in_states(asked, of, who, (o, j), &results[g], Ghost(g as int))
            } else if in_a_pool {
                pool_rows::check_in_pool(asked, of, who, (o, j), &results[g], Ghost(g as int))
            } else {
                check_in(asked, of, who, (o, j), &results[g], Ghost(g as int))
            };
            match shown {
                Ok(()) => return Ok(()),
                Err(no) => why = no,
            }
        }
        g += 1;
    }
    Err(why)
}

} // verus!
