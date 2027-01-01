//! `coral/gated-gelu-tanh`: what the lowering in [`crate::emit::dense`] makes of each element is
//! the exact value.
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Number, Ty, UnaryOperation};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{elements::*, gated::lemma_given, rows::*};
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::{lemma_real_mul_assoc, lemma_real_mul_comm},
    real::root,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::gated::{gated_gelu_tanh_exact, gelu_inner, gelu_tanh, GatedGeluTanh};
#[cfg(verus_keep_ghost)]
use coral_real_axioms::{axiom_exp_pos, pi};
use vstd::prelude::*;

verus! {

/// The factor of the cube, as the text has it.
pub(crate) open spec fn of_the_cube(to: Ty) -> HloMeaning {
    means::constant(Number::Ratio(44_715, 1_000_000), to)
}

/// The calls that write out `2 sqrt(2 / pi) (x + 0.044715 x^3)`.
pub(crate) open spec fn written_inner(x: HloMeaning, to: Ty) -> HloMeaning {
    let square = means::binary(BinaryOperation::Multiply, x, x, to);
    let cube = means::binary(BinaryOperation::Multiply, square, x, to);
    let part = means::binary(BinaryOperation::Multiply, cube, of_the_cube(to), to);
    let inner = means::binary(BinaryOperation::Add, x, part, to);
    means::binary(
        BinaryOperation::Multiply,
        inner,
        means::constant(Number::TwiceRootOfTwoOverPi, to),
        to,
    )
}

/// The calls that write out `x / (1 + exp(-z))`, for `z` of [`written_inner`].
pub(crate) open spec fn written_gelu(x: HloMeaning, to: Ty) -> HloMeaning {
    let power = means::unary(
        UnaryOperation::Exponential,
        means::unary(UnaryOperation::Negate, written_inner(x, to), to),
        to,
    );
    let below = means::binary(BinaryOperation::Add, means::constant(Number::Int(1), to), power, to);
    means::binary(BinaryOperation::Divide, x, below, to)
}

/// **`y` is the GELU of `x`** in its `tanh` form, over the exact reals.
#[verifier::opaque]
pub(crate) open spec fn is_gelu(y: HloMeaning, x: HloMeaning) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.exact && (x(w).at)(c, i) is Real ==> (#[trigger] (y(w).at)(c, i)) == HloNum::Real(
            gelu_tanh(real_of((x(w).at)(c, i))),
        )
}

/// The order in which the text multiplies.
proof fn lemma_in_our_order(x: real, k: real, r: real)
    ensures
        (x + x * x * x * k) * (2real * r) == 2real * (r * (x + k * (x * x * x))),
{
    let cube = x * x * x;
    lemma_real_mul_comm(cube, k);
    let s = x + k * cube;
    lemma_real_mul_comm(s, 2real * r);
    lemma_real_mul_assoc(2real, r, s);
}

/// The first of those calls give the argument of the exponential.
proof fn lemma_written_inner(x: HloMeaning, to: Ty, w: RunStart, c: int, i: HloIndex)
    requires
        float_format(to.element),
        w.exact && (x(w).at)(c, i) is Real,
    ensures
        (written_inner(x, to)(w).at)(c, i) == HloNum::Real(
            2real * gelu_inner(real_of((x(w).at)(c, i))),
        ),
{
    let (k, r) = (44715real / 1000000real, root(2, 2real / pi())->Some_0);
    lemma_in_our_order(real_of((x(w).at)(c, i)), k, r);
    assert(44715i64 as real == 44715real && 1000000u64 as real == 1000000real);
    reveal(number);
    reveal(two);
    reveal(two_reals);
}

/// Those calls give the GELU.
pub(crate) proof fn lemma_written_gelu(x: HloMeaning, to: Ty)
    requires
        float_format(to.element),
    ensures
        is_gelu(written_gelu(x, to), x),
{
    reveal(is_gelu);
    let y = written_gelu(x, to);
    assert forall|w: RunStart, c: int, i: HloIndex| w.exact && (x(w).at)(c, i) is Real implies (
    #[trigger] (y(w).at)(c, i)) == HloNum::Real(gelu_tanh(real_of((x(w).at)(c, i)))) by {
        lemma_written_inner(x, to, w, c, i);
        axiom_exp_pos(-(2real * gelu_inner(real_of((x(w).at)(c, i)))));
        reveal(number);
        reveal(one);
        reveal(two);
        reveal(two_reals);
        assert(1i64 as real == 1real);
    }
}

/// The values of the lowering that its proof speaks of, in their order.
pub ghost struct GeluValues {
    /// The gate and the second input, as they are given.
    pub given: (HloMeaning, HloMeaning),
    /// The gate in f32.
    pub gate: HloMeaning,
    /// The second input in f32.
    pub up: HloMeaning,
    /// The GELU of the gate.
    pub active: HloMeaning,
    /// The result.
    pub out: HloMeaning,
}

impl GeluValues {
    /// How each value comes from those before it: `to` is the type that is computed in, `types`
    /// those of what is given and of the result.
    pub(crate) open spec fn come_so(self, to: Ty, types: (Ty, Ty, Ty)) -> bool {
        &&& float_format(to.element) && float_format(types.2.element) && to.shape.len() == 2
        &&& typed_as(self.given.0, types.0) && types.0.shape == to.shape
        &&& typed_as(self.given.1, types.1) && types.1.shape == to.shape
        &&& typed_as(self.out, types.2) && types.2.shape == to.shape
        &&& same_numbers(self.gate, self.given.0)
        &&& same_numbers(self.up, self.given.1)
        &&& is_gelu(self.active, self.gate)
        &&& same_numbers(
            self.out,
            means::binary(BinaryOperation::Multiply, self.active, self.up, to),
        )
    }
}

/// **Each element of the second input times the GELU of the first is the operator's value.**
pub(crate) proof fn lemma_gated_gelu(words: Seq<nat>, v: GeluValues, to: Ty, types: (Ty, Ty, Ty))
    requires
        words.len() == 2,
        v.come_so(to, types),
        to.shape[1] == words[0],
    ensures
        lowers::<GatedGeluTanh>(
            words,
            to.shape[0] as int,
            seq![OperandMeaning::Rows(v.given.0), OperandMeaning::Rows(v.given.1)],
            v.out,
        ),
{
    reveal(tensors_at);
    let xs = seq![OperandMeaning::Rows(v.given.0), OperandMeaning::Rows(v.given.1)];
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < to.shape[0] implies #[trigger] lowers_at::<
        GatedGeluTanh,
    >(words, xs, v.out, w, c, i) by {
        reveal(lowers_at);
        let ins = tensors_of(xs, w, c, i);
        if all_known(xs, w, c, i) && gated_gelu_tanh_exact(words, ins) is Some {
            let want = gated_gelu_tanh_exact(words, ins)->0;
            assert((v.given.0)(w).ty.shape == to.shape && (v.given.1)(w).ty.shape == to.shape && (
            v.out)(w).ty == types.2) by {
                reveal(typed_as);
            }
            lemma_given(xs, 0, v.given.0, v.gate, w, c, i);
            lemma_given(xs, 1, v.given.1, v.up, w, c, i);
            assert forall|e: int| 0 <= e < want.len() implies #[trigger] cell((v.out)(w), c, i, e)
                == HloNum::Real(want[e]) by {
                let (gate, up) = (ins[0][0][e], ins[1][0][e]);
                assert(cell((v.gate)(w), c, i, e) == HloNum::Real(gate));
                assert(cell((v.up)(w), c, i, e) == HloNum::Real(up));
                assert(cell((v.active)(w), c, i, e) == HloNum::Real(gelu_tanh(gate))) by {
                    reveal(is_gelu);
                }
                reveal(two);
                reveal(two_reals);
                reveal(same_numbers);
            }
            lemma_row_is((v.out)(w), c, i, want);
        }
    }
}

} // verus!
