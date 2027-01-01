//! **A port of two cells: a weight that lies as codes and scales** (`check_read`). The program has
//! the two arrays and makes the weight of them, one value, and says so in a note
//! ([`LoweringNote::Weighed`]). So the value is no array of the launch. It is the operand all the
//! same, if the port's view is the one box of such a weight ([`super::blocks`]), its first cell the
//! note's codes and its second the note's scales, each array whole and where the view says, and if
//! the plan reads the port's numbers as code times scale (`reads_codecs`).
//!
//! It is asked here for every operator alike: a node hands on what it takes of a port, whatever its
//! operator is.
//!
//! Each chip has its own arrays. Where a matrix is cut over the chips, a chip's arrays are its
//! part, the first scale the one of the block that the part begins with. A view that begins inside
//! a block says so in its conditions, and is refused.
use super::blocks::{blocks_seen, has_box};
use super::*;
use crate::builder::same_shape;
use crate::checked::held::NodesAsked;
use crate::checked::note::LoweringNote;
use crate::compose::formats::{has_code_row, has_f32_row};
#[cfg(verus_keep_ghost)]
use crate::checked::{held::read_so, note::all_hold};
#[cfg(verus_keep_ghost)]
use crate::compose::dense::rows::lemma_one_member;
#[cfg(verus_keep_ghost)]
use crate::checked::{noted::lemma_own_run, origin::*, places::*};
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
use crate::meaning::readings::is_weight_format;
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    num::HloNum,
    ops::*,
    readings::{numbers_by, CellReading},
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::*,
    scaled::*,
    scaled_port::*,
    scaled_view::{is_block_box, lemma_box_stands},
    scaled_weight::*,
    table_reads::lemma_made_row,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, Mem};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{div_mod::lemma_fundamental_div_mod_converse, mul::*};

verus! {

// ---------------------------------------------------------------- What the program has
/// The two arrays that a weight is made of, and how it is cut: the codes and their shape, the
/// scales and theirs, and the rows and columns of a block.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct WeightOf {
    /// The codes.
    pub codes: HloMeaning,
    /// The scales.
    pub scales: HloMeaning,
    /// The shape of the codes, and so of the weight.
    pub shape: Seq<u64>,
    /// The blocks below each other and beside each other: the shape of the scales.
    pub blocks: Seq<u64>,
    /// The rows and the columns of a block.
    pub block: Seq<u64>,
}

/// On the chip the codes and the scales are the two arrays of `at`, whole and as they lie, and the
/// weight is cut as `at` says.
spec fn has_arrays(u: Lowered, chip: int, at: ScaledRun, o: WeightOf) -> bool {
    &&& whole_blocks(o.shape, o.blocks, o.block)
    &&& o.block[0] == at.rows && o.block[1] == at.columns
    &&& o.shape[1] == at.len && o.blocks[1] == at.across && volume(o.shape) == at.count
    &&& numbers_of(o.codes, u, at.codes, chip, o.shape, |i: HloIndex| flat(o.shape, i))
    &&& numbers_of(o.scales, u, at.scales, chip, o.blocks, |i: HloIndex| flat(o.blocks, i))
}

/// Number `e` of the weight is at `[e / len, e % len]`, and its scale is number `scale_at` of the
/// scales.
proof fn lemma_scale_there(at: ScaledRun, o: WeightOf, e: int)
    requires
        whole_blocks(o.shape, o.blocks, o.block),
        o.block[0] == at.rows && o.block[1] == at.columns,
        o.shape[1] == at.len && o.blocks[1] == at.across && volume(o.shape) == at.count,
        0 <= e < at.count,
    ensures
        ({
            let k = block_of(unflat(o.shape, e), o.block[0], o.block[1]);
            inside(o.blocks, k) && flat(o.blocks, k) == scale_at(at, e)
        }),
{
    reveal(whole_blocks);
    let j = unflat(o.shape, e);
    lemma_index_of(o.shape, e);
    reveal(inside);
    assert(j.len() == 2 && 0 <= j[0] < o.shape[0] && 0 <= j[1] < o.shape[1]);
    lemma_flat_two(o.shape, j);
    lemma_fundamental_div_mod_converse(e, at.len, j[0], j[1]);
    let k = block_of(j, o.block[0], o.block[1]);
    lemma_in_part(j[0], o.blocks[0] as int, o.block[0] as int);
    lemma_in_part(j[1], o.blocks[1] as int, o.block[1] as int);
    assert(inside(o.blocks, k)) by {
        assert forall|d: int| 0 <= d < 2 implies 0 <= #[trigger] k[d] < o.blocks[d] by {
            assert(d == 0 || d == 1);
        }
    }
    lemma_flat_two(o.blocks, k);
}

/// In a run the value has at the place of number `e` the product that the port reads there.
proof fn lemma_product_there(
    u: Lowered,
    chip: int,
    at: ScaledRun,
    o: WeightOf,
    x: HloMeaning,
    (r, e): (ProgramLaunch, int),
)
    requires
        u.happened(r) && 0 <= e < at.count && has_forms(at),
        has_arrays(u, chip, at, o),
        is_scaled(x, (o.codes, o.scales), (o.block[0], o.block[1]), o.shape),
        products_known(u.rd, at, r.m0, r.args),
    ensures
        (x(u.start(r)).at)(chip, unflat(o.shape, e)) == HloNum::Real(
            products_of(u.rd, at, r.m0, r.args)[e],
        ),
{
    let (w, j) = (u.start(r), unflat(o.shape, e));
    let k = block_of(j, o.block[0], o.block[1]);
    lemma_own_run(u, r);
    lemma_index_of(o.shape, e);
    lemma_scale_there(at, o, e);
    let (a, b) = (code_number(u.rd, at, r.m0, r.args, e), scale_number(u.rd, at, r.m0, r.args, e));
    assert(a is Finite && b is Finite) by {
        reveal(products_known);
    }
    assert(((o.codes)(w).at)(chip, j) == number_in(at.codes, u, r, e) && ((o.scales)(w).at)(chip, k)
        == number_in(at.scales, u, r, scale_at(at, e)) && (o.codes)(w).ty.element is F8E4M3Fn && (
    o.scales)(w).ty.element is F32) by {
        reveal(numbers_of);
    }
    assert(((o.codes)(w).at)(chip, j) == HloNum::Real(a->Finite_0) && ((o.scales)(w).at)(chip, k)
        == HloNum::Real(b->Finite_0));
    lemma_scaled_at(
        w,
        (o.codes, o.scales),
        (o.block[0], o.block[1]),
        (chip, j),
        (a->Finite_0, b->Finite_0),
    );
    reveal(is_scaled);
    reveal(products_of);
}

/// **A value with the products' numbers is what such a port reads**, for every item.
proof fn lemma_weight_is_port(
    u: Lowered,
    (p, chip): (int, int),
    at: ScaledRun,
    o: WeightOf,
    x: HloMeaning,
)
    requires
        0 <= p < u.k.inputs.len() && u.rd.codecs == u.sem.codecs,
        stands_scaled(u.k.inputs[p], u.rd, at) && has_arrays(u, chip, at, o),
        is_scaled(x, (o.codes, o.scales), (o.block[0], o.block[1]), o.shape),
        forall|r: ProgramLaunch| #[trigger]
            u.happened(r) ==> r.args.base.contains_key(at.codes.buffer) && r.args.base.contains_key(
                at.scales.buffer,
            ),
    ensures
        port_is(u, p, chip, OperandMeaning::Flat(x)),
{
    reveal(tensors_at);
    reveal(port_is);
    assert(has_forms(at)) by {
        reveal(stands_scaled);
    }
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        let ts = tensors_at(OperandMeaning::Flat(x), u.start(r), chip, i);
        ts is Some && port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) == ts
    } by {
        let v = x(u.start(r));
        let products = products_of(u.rd, at, r.m0, r.args);
        assert(port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) is Some);
        lemma_scaled_reads(u.rd, r.m0, r.args, u.k.inputs[p], at, i);
        assert(float_format(v.ty.element) && v.ty.shape == o.shape) by {
            lemma_own_run(u, r);
            reveal(is_scaled);
        }
        assert forall|e: int| 0 <= e < at.count implies #[trigger] (v.at)(chip, unflat(o.shape, e))
            == HloNum::Real(products[e]) by {
            lemma_product_there(u, chip, at, o, x, (r, e));
        }
        assert(is_flat(v, chip)) by {
            reveal(is_flat);
        }
        assert(flat_of(v, chip) =~= products) by {
            reveal(flat_of);
            reveal(products_of);
        }
        reveal(tensor_of);
    }
}

// ---------------------------------------------------------------- What the check reads
/// Value `v` is on the chip a whole array of the launch, of elements `of`, one behind the other
/// from its first byte on.
spec fn is_whole(
    program: Program,
    v: HloMeaning,
    chip: int,
    at: ArgumentNumbers,
    of: Element,
) -> bool {
    &&& is_placed(program, v, chip, at) && at.element == of && at.origin == 0
    &&& in_order_of(at.shape@, at.strides@)
    &&& at.take < program.takes.len() && program.takes[at.take as int].array.ty.element == of
}

/// Where the array of value `v` is, if `v` is all of one, of elements `of`: the launch's pointer
/// to it.
fn whole_array(asked: Asked<'_>, steps: &Steps<'_>, (v, chip): (Val, u64), of: Element) -> (r:
    Result<(ArgumentNumbers, (BufferIxWire, i64)), No>)
    ensures
        asked.right() && steps.right() ==> (r matches Ok((at, to)) ==> {
            &&& is_whole(steps.it().program(), (steps.values().m)(v), chip as int, at, of)
            &&& at.shape@ == steps.values().ty(v).shape
            &&& forall|u: Lowered| #[trigger]
                is_held(u, steps.it().program(), *asked.contract, asked.codecs@) ==> at.is_in(
                    u,
                    array_at(to.0, to.1, at.kept),
                )
        }),
{
    let at = match steps.numbers_seen(v, chip, None) {
        Ok(Origin::Placed(at)) => at,
        Ok(Origin::Picked { .. }) => return Err("rows that numbers name, in a weight's place"),
        Err(why) => return Err(why),
    };
    let to = begins(asked, steps, &at)?;
    let module = steps.whole();
    if at.take >= module.takes.len() || !same_element(at.element, of) || !same_element(
        module.takes[at.take].array.element,
        of,
    ) {
        return Err("a weight's codes or scales in elements of another type");
    }
    let Some(ty) = steps.ty(v) else {
        return Err("a weight's codes or scales without a type");
    };
    if at.origin != 0 || !at.in_a_row() || !same_shape(at.shape.as_slice(), ty.shape.as_slice()) {
        return Err("a weight's codes or scales that are no whole array");
    }
    proof {
        if asked.right() && steps.right() {
            let t = at.take as int;
            assert(module.program().takes[t] == taken_of(module.takes@[t]));
            assert(steps.values().ty(v) == steps.kept_types()[v.0 as int].spec());
        }
    }
    Ok((at, to))
}

/// An array of the launch that is read as it lies has its numbers in the order of the shape.
proof fn lemma_as_it_lies(
    u: Lowered,
    (v, chip): (HloMeaning, int),
    at: ArgumentNumbers,
    a: ArrayIn,
    of: Element,
)
    requires
        is_whole(u.p, v, chip, at, of) && at.is_in(u, a),
    ensures
        numbers_of(v, u, at.read(a), chip, at.shape@, |i: HloIndex| flat(at.shape@, i)),
{
    let shape = at.shape@;
    assert(numbers_of(v, u, at.read(a), chip, shape, |i: HloIndex| at.place(i))) by {
        reveal(is_placed);
    }
    reveal(numbers_of);
    assert forall|i: HloIndex| #[trigger] inside(shape, i) implies at.place(i) == flat(
        shape,
        i,
    ) by {
        lemma_in_order(0, shape, at.strides@, i);
    }
}

/// **Whether `value`, a weight of these codes and scales, is what port `p` reads on the chip.**
fn check_weight(
    asked: Asked<'_>,
    steps: &Steps<'_>,
    (p, chip): (usize, u64),
    (codes, scales, block): (Val, Val, (u64, u64)),
    value: Val,
) -> (r: Result<(), No>)
    requires
        p < asked.contract.inputs@.len(),
    ensures
        ({
            let f = steps.values();
            let x = (f.m)(value);
            asked.right() && steps.right() && r is Ok && is_scaled(
                x,
                ((f.m)(codes), (f.m)(scales)),
                block,
                f.ty(codes).shape,
            ) ==> port_right(
                steps.it().program(),
                *asked.contract,
                asked.codecs@,
                (p as int, chip as int),
                OperandMeaning::Flat(x),
            )
        }),
{
    let port = &asked.contract.inputs[p];
    let view = &port.view;
    if !is_plain_port(port) || view.cells.len() != 2 {
        return Err("a port of a weight with a pin, zeros or members of its own");
    }
    let (at, to) = whole_array(asked, steps, (codes, chip), Element::F8E4M3Fn)?;
    let (by, from) = whole_array(asked, steps, (scales, chip), Element::F32)?;
    if view.cells[0].buffer.0 != to.0.0 || view.cells[1].buffer.0 != from.0.0 {
        return Err("codes or scales of another buffer than the port's");
    }
    if view.cells[0].width != 1 || view.cells[1].width != 4 {
        return Err("codes or scales of another width than the port's");
    }
    if by.shape.len() != 2 {
        return Err("scales that are no table of blocks");
    }
    let (blocks, block) = ([by.shape[0], by.shape[1]], [block.0, block.1]);
    let Some(z) = blocks_seen(blocks, block) else {
        return Err("a weight without a number, or with too many");
    };
    if !same_shape(at.shape.as_slice(), &[z.down as u64, z.len as u64]) {
        return Err("codes that are not cut in whole blocks, a scale for each");
    }
    if !has_box(view, &z, (to.1, from.1), (1, 4)) {
        return Err("another view than that of a weight in blocks, each with its scale");
    }
    let codec = view.codec;
    if codec >= asked.codecs.len() as u64 || !is_weight_format(&asked.codecs[codec as usize]) {
        return Err("a port whose format is not that of codes with a 32-bit scale for each block");
    }
    // Without them nothing says how the two elements are read.

    if !has_code_row(asked.codecs.as_slice()) || !has_f32_row(asked.codecs.as_slice()) {
        return Err("a weight in codes, and the plan has no format of a code or none of a scale");
    }
    proof {
        let (f, program, c) = (steps.values(), steps.it().program(), *asked.contract);
        let x = (f.m)(value);
        let o = WeightOf {
            codes: (f.m)(codes),
            scales: (f.m)(scales),
            shape: at.shape@,
            blocks: blocks@,
            block: block@,
        };
        if asked.right() && steps.right() && is_scaled(
            x,
            (o.codes, o.scales),
            (block@[0], block@[1]),
            f.ty(codes).shape,
        ) {
            assert(whole_blocks(o.shape, o.blocks, o.block)) by {
                reveal(whole_blocks);
            }
            assert(by.shape@ =~= o.blocks);
            assert(volume(o.shape) == z.count) by {
                lemma_volume_two(o.shape);
                lemma_mul_is_commutative(z.len as int, z.down as int);
            }
            reveal(port_right);
            assert forall|u: Lowered| #[trigger]
                is_held(u, program, c, asked.codecs@) implies port_is(
                u,
                p as int,
                chip as int,
                OperandMeaning::Flat(x),
            ) by {
                let (a, b) = (array_at(to.0, to.1, at.kept), array_at(from.0, from.1, by.kept));
                let run = z.run(at.read(a), by.read(b));
                lemma_port_read(asked, u, *port, p as int);
                let port_of = u.k.inputs[p as int];
                assert(is_block_box(port_of.view, run));
                assert(numbers_by(u.rd, port_of.view.codec, CellReading::Weighed)) by {
                    lemma_made_row(u.rd, asked.codecs@, codec as int, CellReading::Weighed);
                    reveal(read_view);
                }
                assert(port_of.view.cells[0] == read_cell(view.cells@[0]) && port_of.view.cells[1]
                    == read_cell(view.cells@[1])) by {
                    reveal(read_view);
                }
                assert forall|m: Mem, args: Args, i: int| #[trigger]
                    member_count(m, args, port_of, i) == 1 by {
                    lemma_one_member(port_of.view, m, args, i);
                }
                lemma_box_stands(port_of, u.rd, run);
                lemma_as_it_lies(u, (o.codes, chip as int), at, a, Element::F8E4M3Fn);
                lemma_as_it_lies(u, (o.scales, chip as int), by, b, Element::F32);
                assert forall|r: ProgramLaunch| #[trigger]
                    u.happened(r) implies r.args.base.contains_key(run.codes.buffer)
                    && r.args.base.contains_key(run.scales.buffer) by {
                    lemma_has_base(u, r, at, a);
                    lemma_has_base(u, r, by, b);
                }
                lemma_weight_is_port(u, (p as int, chip as int), run, o, x);
            }
        }
    }
    Ok(())
}

/// The numbers of a table of two sides.
proof fn lemma_volume_two(shape: Seq<u64>)
    requires
        shape.len() == 2,
    ensures
        volume(shape) == shape[0] * shape[1],
{
    reveal_with_fuel(volume, 3);
    assert(shape.drop_last() =~= seq![shape[0]]);
    lemma_mul_basics(shape[0] as int);
}

/// **Whether operand `v` of a node is what port `at.0` reads on chip `at.1`**: an array of the
/// launch, or parts of one ([`check_port`]); or of a port of two cells the weight that a note says
/// is made of its codes and its scales.
pub(crate) fn check_read(
    x: NodesAsked<'_>,
    at: (usize, u64),
    v: OperatorInput,
    bits_of: Option<Element>,
) -> (r: Result<(), No>)
    requires
        x.right() && at.0 < x.asked.contract.inputs@.len(),
    ensures
        r is Ok ==> port_right(
            x.f.it().program(),
            *x.asked.contract,
            x.asked.codecs@,
            (at.0 as int, at.1 as int),
            read_so(x.f.values(), v, bits_of),
        ),
{
    if x.asked.contract.inputs[at.0].view.cells.len() != 2 {
        return check_port(x.asked, x.steps, at, v, bits_of);
    }
    let OperatorInput::Flat(value) = v else {
        return Err("a weight of codes and scales that is taken as rows of its own");
    };
    if bits_of.is_some() {
        return Err("a weight of codes and scales that is taken as bits");
    }
    let notes = x.f.notes();
    let mut n: usize = 0;
    while n < notes.len()
        invariant
            n <= notes@.len() && all_hold(notes@, x.f.values()),
            x.right() && at.0 < x.asked.contract.inputs@.len(),
            v == OperatorInput::Flat(value) && bits_of is None,
        decreases notes@.len() - n,
    {
        if let LoweringNote::Weighed { codes, scales, rows, columns, value: own } = &notes[n] {
            if own.0 == value.0 {
                proof {
                    reveal(all_hold);
                    assert(notes@[n as int].holds(x.f.values()));
                    reveal(LoweringNote::holds);
                }
                return check_weight(
                    x.asked,
                    x.steps,
                    at,
                    (*codes, *scales, (*rows, *columns)),
                    value,
                );
            }
        }
        n += 1;
    }
    Err("a weight of codes and scales, and no note says that the value is made of any")
}

} // verus!
