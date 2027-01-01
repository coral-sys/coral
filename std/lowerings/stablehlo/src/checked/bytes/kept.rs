//! **What comes back as it was**: a value whose numbers are an argument's own integers, to the
//! bit, is on every chip that has it what memory held there before the launch. It is said of
//! integers, so of both readings of a run: over the exact reals, and in the one that says nothing
//! of floats.
#[cfg(verus_keep_ghost)]
use super::super::blocks::Block;
#[cfg(verus_keep_ghost)]
use super::super::{
    blocks::{has_types, is_block, number_of},
    note::ModuleValues,
    asked::array_at,
    outputs::{is_left, pointer_of, Left},
};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Module, Ty, Type, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, unit::*, HloMeaning, RunsOwn};
#[cfg(verus_keep_ghost)]
use crate::proofs::{array_places::*, bytes::*, module::input, rows::cell, stored::*};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::Launch;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- A result and its value
/// **Result `g` of the program is value `x` of chip `chip`**, and no other chip has it.
#[verifier::opaque]
pub(crate) open spec fn given_by(p: Program, g: int, chip: int, x: HloMeaning) -> bool {
    &&& 0 <= g < p.gives.len() && !(p.gives[g].array.place is Parts)
    &&& forall|c: int, v: int|
        0 <= c < p.chips && lies_on(p.gives[g].array, c) && 0 <= v < p.outputs.len() && v
            < those_on(given_arrays(p), c).len() && #[trigger] those_on(given_arrays(p), c)[v] == g
            ==> c == chip && p.outputs[v] == x
}

/// So it is of a result that was found.
pub(crate) proof fn lemma_left_given(
    module: Module,
    types: Seq<Type>,
    l: Launch,
    g: int,
    left: Left<'_>,
)
    requires
        is_left(module, types, l, g, left),
    ensures
        given_by(module.program(), g, left.chip as int, module.m(left.value)),
        module.program().gives[g].array.ty == (Ty {
            element: left.array.element,
            shape: left.array.shape@,
        }),
        points_to(
            l,
            pointer_of(module.program(), g),
            array_at(left.buffer, left.first, left.array.element),
        ),
{
    let p = module.program();
    reveal(is_left);
    assert(p.gives[g] == crate::proofs::module::given_of(module.gives@[g]));
    assert forall|v: int| 0 <= v < p.outputs.len() implies #[trigger] p.outputs[v] == module.m(
        module.outputs@[v],
    ) by {}
    reveal(given_by);
}

/// **An element of a result is made as the bytes that its value has there.**
pub(crate) proof fn lemma_makes(
    u: UnitBytes,
    g: int,
    (chip, v): (int, HloMeaning),
    args: Args,
    m: Mem,
    x: int,
    b: Seq<u8>,
)
    requires
        given_by(u.p, g, chip, v),
        !float_format(u.element(g)) && !(u.element(g) is Bool),
        b.len() == width(u.element(g)),
        forall|own: RunsOwn|
            ((#[trigger] v(u.start(args, m, own))).at)(chip, unflat(u.p.gives[g].array.ty.shape, x))
                == element_of(u.rd, u.element(g), b),
    ensures
        u.makes_bits(args, m, g, x, b),
{
    let e = u.element(g);
    assert forall|by: (int, int, HloIndex), own: RunsOwn| #[trigger]
        u.stands_at(g, x, by) && #[trigger] is_own(own) implies (u.p.outputs[by.1](
        u.start(args, m, own),
    ).at)(by.0, by.2) == element_of(u.rd, e, b) by {
        reveal(UnitBytes::stands_at);
        reveal(given_by);
        lemma_place_of(u.p.gives[g].array.ty.shape, by.2);
        assert(u.p.outputs[by.1] == v);
        assert((v(u.start(args, m, own)).at)(chip, unflat(u.p.gives[g].array.ty.shape, x))
            == element_of(u.rd, e, b));
    }
    reveal(UnitBytes::makes_bits);
}

// ---------------------------------------------------------------- An argument and its bytes
/// The bytes of element `n` of argument `t` before the launch.
// verus-lint: allow(bytes): what a launch leaves is bytes, and that they are kept is what this file proves
pub(crate) open spec fn argument_bytes(u: UnitBytes, args: Args, m: Mem, t: int, n: int) -> Option<
    Seq<u8>,
> {
    element_bytes(m, taken_at(u.p, launch_of(u.k), args, m, t)->0, u.p.takes[t].array.ty.element, n)
}

/// **An argument's element is its bytes**, which it has when the program is launched, whatever the
/// run has of its own.
pub(crate) proof fn lemma_argument_value(
    u: UnitBytes,
    args: Args,
    m: Mem,
    (t, v): (int, int),
    chip: int,
    n: int,
    own: RunsOwn,
)
    requires
        u.starts(args, m),
        0 <= t < u.p.takes.len(),
        is_argument(u.p, (t, v), u.p.takes[t].array.ty, chip),
        !float_format(u.p.takes[t].array.ty.element),
        0 <= n < volume(u.p.takes[t].array.ty.shape),
    ensures
        argument_bytes(u, args, m, t, n) matches Some(b) && b.len() == width(
            u.p.takes[t].array.ty.element,
        ) && (input(v, u.p.takes[t].array.ty)(u.start(args, m, own)).at)(
            chip,
            unflat(u.p.takes[t].array.ty.shape, n),
        ) == element_of(u.rd, u.p.takes[t].array.ty.element, b),
{
    let ty = u.p.takes[t].array.ty;
    let run = (args, m, u.exact, own);
    assert(launched(u.p, u.k, args, m)) by {
        reveal(UnitBytes::starts);
    }
    assert(taken_at(u.p, launch_of(u.k), args, m, t) is Some) by {
        reveal(placed);
    }
    lemma_index_of(ty.shape, n);
    lemma_argument_there(u.p, u.k, args, m, t, n);
    lemma_argument_at(u.p, u.rd, u.k, run, (t, v), (ty, chip), unflat(ty.shape, n));
}

// ---------------------------------------------------------------- A block that was there
/// **Every element of the block comes back**, the result being rows of `wide` numbers.
#[verifier::opaque]
pub(crate) open spec fn comes_back_whole(u: UnitBytes, g: int, wide: int, b: Block) -> bool {
    forall|args: Args, m: Mem, x: int|
        u.starts(args, m) && u.has_element(g, x) && b.has(x / wide, x % wide) ==> #[trigger] stays(
            u,
            args,
            m,
            g,
            x,
        )
}

/// Element `x` of result `g` was there, and is made as the integer that it was.
#[verifier::opaque]
pub(crate) open spec fn stays(u: UnitBytes, args: Args, m: Mem, g: int, x: int) -> bool {
    &&& u.p.gives[g].into is InPlace
    &&& u.bytes_in(args, m, m, g, x) matches Some(b) ==> u.makes_bits(args, m, g, x, b)
}

/// **Rows of an argument**: number `e` of row `r` of `y` is on chip `chip` element
/// `first + r * wide + e` of argument `t`, which is input `v` there, in every run.
#[verifier::opaque]
pub(crate) open spec fn rows_of_argument(
    p: Program,
    y: HloMeaning,
    chip: int,
    (t, v): (int, int),
    of: (int, int, int, int),
) -> bool {
    let (rows, columns, wide, first) = of;
    let ty = p.takes[t].array.ty;
    &&& 0 <= t < p.takes.len() && is_argument(p, (t, v), ty, chip)
    &&& forall|w: crate::meaning::RunStart, r: int, e: int|
        0 <= r < rows && 0 <= e < columns ==> {
            let n = first + r * wide + e;
            0 <= n < volume(ty.shape) ==> #[trigger] cell(y(w), chip, r, e) == (input(v, ty)(w).at)(
                chip,
                unflat(ty.shape, n),
            )
        }
}

/// **A block that is the same rows and columns of the array that the result is written over comes
/// back.**
pub(crate) proof fn lemma_block_back(
    u: UnitBytes,
    f: ModuleValues,
    g: int,
    (chip, result): (int, Val),
    (t, v): (int, int),
    wide: int,
    b: Block,
)
    requires
        u.all_fit_back() && given_by(u.p, g, chip, (f.m)(result)) && has_types(f),
        f.ty(result).shape == u.p.gives[g].array.ty.shape,
        f.ty(result).element == u.element(g),
        !float_format(u.element(g)) && !(u.element(g) is Bool),
        u.p.gives[g].into == ResultPlace::InPlace(t),
        wide > 0 && is_block(f, result, wide, b),
        rows_of_argument(
            u.p,
            (f.m)(b.value),
            chip,
            (t, v),
            (b.rows as int, b.columns as int, wide, b.row * wide + b.column),
        ),
    ensures
        comes_back_whole(u, g, wide, b),
{
    let ty = u.p.gives[g].array.ty;
    assert(u.fits_back(g)) by {
        reveal(UnitBytes::all_fit_back);
        reveal(given_by);
    }
    assert forall|args: Args, m: Mem, x: int|
        u.starts(args, m) && u.has_element(g, x) && b.has(
            x / wide,
            x % wide,
        ) implies #[trigger] stays(u, args, m, g, x) by {
        let (r, e) = (x / wide - b.row, x % wide - b.column);
        lemma_fundamental_div_mod(x, wide);
        lemma_mul_is_commutative(wide, x / wide);
        lemma_mul_is_distributive_add_other_way(wide, b.row as int, r);
        assert((b.row + r) * wide + b.column + e == x);
        assert(b.row * wide + b.column + r * wide + e == x);
        assert(is_argument(u.p, (t, v), ty, chip)) by {
            reveal(rows_of_argument);
        }
        let there = argument_bytes(u, args, m, t, x)->0;
        assert forall|own: RunsOwn|
            ((#[trigger] (f.m)(result)(u.start(args, m, own))).at)(chip, unflat(ty.shape, x))
                == element_of(u.rd, ty.element, there) by {
            let w = u.start(args, m, own);
            assert(cell((f.m)(b.value)(w), chip, r, e) == ((f.m)(result)(w).at)(
                chip,
                unflat(ty.shape, x),
            )) by {
                reveal(is_block);
                reveal(has_types);
                assert(cell((f.m)(b.value)(w), chip, r, e) == number_of(
                    (f.m)(result)(w),
                    chip,
                    (b.row + r) * wide + b.column + e,
                ));
            }
            assert(cell((f.m)(b.value)(w), chip, r, e) == (input(v, ty)(w).at)(
                chip,
                unflat(ty.shape, x),
            )) by {
                reveal(rows_of_argument);
            }
            lemma_argument_value(u, args, m, (t, v), chip, x, own);
        }
        lemma_argument_value(u, args, m, (t, v), chip, x, arbitrary());
        lemma_makes(u, g, (chip, (f.m)(result)), args, m, x, there);
        assert(given_at(u.p, launch_of(u.k), args, m, g) == taken_at(
            u.p,
            launch_of(u.k),
            args,
            m,
            t,
        ));
        reveal(stays);
    }
    reveal(comes_back_whole);
}

} // verus!
