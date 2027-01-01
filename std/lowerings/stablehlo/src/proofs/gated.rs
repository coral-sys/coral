//! `coral/gated-silu` and `coral/gated-sigmoid`, and the sigmoid that every gate opens by: what the
//! lowerings in [`crate::emit::dense`] make of each element alone is the exact value.
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Number, Ty, UnaryOperation};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    elements::*,
    indices::lemma_split_row,
    moves::{copies_shape, lemma_three},
    norm::rows_of,
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::lemma_real_mul_assoc,
    vector::{lemma_quotient_multiple, lemma_quotient_times, silu},
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::activation::{gated_silu_exact, GatedSilu};
#[cfg(verus_keep_ghost)]
use coral_op_dense::gate::{gated_sigmoid_exact, GatedSigmoid};
#[cfg(verus_keep_ghost)]
use coral_op_dense::recurrent::delta::sigmoid;
#[cfg(verus_keep_ghost)]
use coral_real_axioms::{axiom_exp_pos, exp};
use vstd::prelude::*;

verus! {

/// The calls that write out `1 / (1 + exp(-x))`.
pub(crate) open spec fn written_out(x: HloMeaning, to: Ty) -> HloMeaning {
    let one = means::constant(Number::Int(1), to);
    let power = means::unary(
        UnaryOperation::Exponential,
        means::unary(UnaryOperation::Negate, x, to),
        to,
    );
    means::binary(
        BinaryOperation::Divide,
        one,
        means::binary(BinaryOperation::Add, one, power, to),
        to,
    )
}

/// **`y` is the sigmoid of `x`**: over the exact reals, `1 / (1 + exp(-x))` of each number of `x`.
#[verifier::opaque]
pub(crate) open spec fn is_sigmoid(y: HloMeaning, x: HloMeaning) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.exact && (x(w).at)(c, i) is Real ==> (#[trigger] (y(w).at)(c, i)) == HloNum::Real(
            sigmoid(real_of((x(w).at)(c, i))),
        )
}

/// Those calls give the sigmoid.
pub(crate) proof fn lemma_written_out(x: HloMeaning, to: Ty)
    requires
        float_format(to.element),
    ensures
        is_sigmoid(written_out(x, to), x),
{
    reveal(is_sigmoid);
    let y = written_out(x, to);
    assert forall|w: RunStart, c: int, i: HloIndex| w.exact && (x(w).at)(c, i) is Real implies (
    #[trigger] (y(w).at)(c, i)) == HloNum::Real(sigmoid(real_of((x(w).at)(c, i)))) by {
        axiom_exp_pos(-real_of((x(w).at)(c, i)));
        reveal(number);
        reveal(one);
        reveal(two);
        reveal(two_reals);
        assert(1i64 as real == 1real);
    }
}

/// A gate times its sigmoid is its SiLU.
pub(crate) proof fn lemma_silu(gate: real)
    ensures
        gate * sigmoid(gate) == silu(gate),
{
    let d = 1real + exp(-gate);
    axiom_exp_pos(-gate);
    lemma_quotient_times(1real, d);
    lemma_real_mul_assoc(gate, 1real / d, d);
    lemma_quotient_multiple(gate * (1real / d), d);
}

/// `up`, let through as far as `gate` opens.
pub(crate) open spec fn let_through(
    gate: HloMeaning,
    open: HloMeaning,
    up: HloMeaning,
    to: Ty,
) -> HloMeaning {
    means::binary(
        BinaryOperation::Multiply,
        means::binary(BinaryOperation::Multiply, gate, open, to),
        up,
        to,
    )
}

/// The values of the lowering that its proof speaks of, in their order.
pub ghost struct GatedValues {
    /// The gate and the second input, as they are given.
    pub given: (HloMeaning, HloMeaning),
    /// The gate in f32.
    pub gate: HloMeaning,
    /// The second input in f32.
    pub up: HloMeaning,
    /// How far the gate opens.
    pub open: HloMeaning,
    /// The result.
    pub out: HloMeaning,
}

impl GatedValues {
    /// How each value comes from those before it: `to` is the type that is computed in, `types`
    /// those of what is given and of the result.
    pub(crate) open spec fn come_so(self, to: Ty, types: (Ty, Ty, Ty)) -> bool {
        &&& float_format(to.element) && float_format(types.2.element) && to.shape.len() == 2
        &&& typed_as(self.given.0, types.0) && types.0.shape == to.shape
        &&& typed_as(self.given.1, types.1) && types.1.shape == to.shape
        &&& typed_as(self.out, types.2) && types.2.shape == to.shape
        &&& same_numbers(self.gate, self.given.0)
        &&& same_numbers(self.up, self.given.1)
        &&& is_sigmoid(self.open, self.gate)
        &&& same_numbers(self.out, let_through(self.gate, self.open, self.up, to))
    }
}

/// `y`, which has the numbers of operand `a`, has those that the operand is to item `i`.
pub(crate) proof fn lemma_given(
    xs: Seq<OperandMeaning>,
    a: int,
    x: HloMeaning,
    y: HloMeaning,
    w: RunStart,
    c: int,
    i: int,
)
    requires
        w.exact,
        0 <= a < xs.len(),
        xs[a] == OperandMeaning::Rows(x),
        all_known(xs, w, c, i),
        same_numbers(y, x),
    ensures
        tensors_of(xs, w, c, i)[a][0].len() == x(w).ty.shape[1],
        forall|e: int|
            0 <= e < x(w).ty.shape[1] ==> #[trigger] cell(y(w), c, i, e) == HloNum::Real(
                tensors_of(xs, w, c, i)[a][0][e],
            ),
{
    reveal(tensors_at);
    reveal(all_known);
    reveal(tensor_of);
    reveal(is_row);
    reveal(row_of);
    reveal(same_numbers);
    assert(tensor_of(xs[a], w, c, i) is Some);
    assert forall|e: int| 0 <= e < x(w).ty.shape[1] implies #[trigger] cell(y(w), c, i, e)
        == HloNum::Real(tensors_of(xs, w, c, i)[a][0][e]) by {
        assert(is_known(x(w).ty.element, cell(x(w), c, i, e)));
    }
}

/// **Each element of the second input times the SiLU of the first is the operator's value.**
pub(crate) proof fn lemma_gated_silu(words: Seq<nat>, v: GatedValues, to: Ty, types: (Ty, Ty, Ty))
    requires
        words.len() == 2,
        v.come_so(to, types),
        to.shape[1] == words[0],
    ensures
        lowers::<GatedSilu>(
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
        GatedSilu,
    >(words, xs, v.out, w, c, i) by {
        reveal(lowers_at);
        let ins = tensors_of(xs, w, c, i);
        if all_known(xs, w, c, i) && gated_silu_exact(words, ins) is Some {
            let want = gated_silu_exact(words, ins)->0;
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
                assert(cell((v.open)(w), c, i, e) == HloNum::Real(sigmoid(gate))) by {
                    reveal(is_sigmoid);
                }
                lemma_silu(gate);
                reveal(two);
                reveal(two_reals);
                reveal(same_numbers);
            }
            lemma_row_is((v.out)(w), c, i, want);
        }
    }
}

// ---------------------------------------------------------------- One gate for several values
/// How many rows, gates a row and values a gate there are.
pub ghost struct GateSizes {
    /// The rows, one an item.
    pub rows: u64,
    /// The gates of a row.
    pub gates: u64,
    /// The values that a gate lets through.
    pub each: u64,
}

/// The calls that give each value its gate's `open`: value `e` of a row has gate `e / each`.
pub(crate) open spec fn for_each_value(open: HloMeaning, z: GateSizes) -> HloMeaning {
    let element = Element::F32;
    means::reshape(
        means::broadcast(
            seq![0usize, 1usize],
            open,
            Ty { element, shape: copies_shape(z.rows, z.gates, z.each) },
        ),
        Ty { element, shape: rows_of(z.rows, z.gates, z.each) },
    )
}

/// Element `e` of a row of them is that of gate `e / each`.
proof fn lemma_for_each_value(open: HloMeaning, z: GateSizes, w: RunStart, c: int, i: int, e: int)
    requires
        w.exact && z.gates * z.each <= u64::MAX,
        0 <= i < z.rows && 0 <= e < z.gates * z.each,
    ensures
        0 <= e / z.each as int && e / (z.each as int) < z.gates,
        cell(for_each_value(open, z)(w), c, i, e) == cell(open(w), c, i, e / z.each as int),
{
    lemma_split_row(z.gates, z.each, e);
    let (p, q) = (e / z.each as int, e % z.each as int);
    lemma_three(z.rows, z.gates, z.each, i, p, q);
    let (at, dims) = (seq![i, p, q], seq![0usize, 1usize]);
    let to = Ty { element: Element::F32, shape: copies_shape(z.rows, z.gates, z.each) };
    let wide = means::broadcast(dims, open, to);
    assert(wide(w).ty == to);
    assert(cell(for_each_value(open, z)(w), c, i, e) == (wide(w).at)(c, at));
    assert(Seq::new(dims.len(), |d: int| at[dims[d] as int]) =~= seq![i, p]);
}

/// The values of that lowering that its proof speaks of, in their order.
pub ghost struct GateValues {
    /// The gates and the values, as they are given.
    pub given: (HloMeaning, HloMeaning),
    /// The gates in f32.
    pub gate: HloMeaning,
    /// The values in f32.
    pub values: HloMeaning,
    /// How far each gate opens.
    pub open: HloMeaning,
    /// The result.
    pub out: HloMeaning,
}

impl GateValues {
    /// How each value comes from those before it: `types` are those of what is given and of the
    /// result.
    pub(crate) open spec fn come_so(self, z: GateSizes, types: (Ty, Ty, Ty)) -> bool {
        let all = rows_of(z.rows, z.gates, z.each);
        &&& z.gates * z.each <= u64::MAX && float_format(types.2.element)
        &&& typed_as(self.given.0, types.0) && types.0.shape == seq![z.rows, z.gates]
        &&& typed_as(self.given.1, types.1) && types.1.shape == all
        &&& typed_as(self.out, types.2) && types.2.shape == all
        &&& same_numbers(self.gate, self.given.0)
        &&& same_numbers(self.values, self.given.1)
        &&& is_sigmoid(self.open, self.gate)
        &&& same_numbers(
            self.out,
            means::binary(
                BinaryOperation::Multiply,
                for_each_value(self.open, z),
                self.values,
                Ty { element: Element::F32, shape: all },
            ),
        )
    }
}

/// **Each value times the sigmoid of its own gate is the operator's value.**
pub(crate) proof fn lemma_gated_sigmoid(
    words: Seq<nat>,
    v: GateValues,
    z: GateSizes,
    types: (Ty, Ty, Ty),
)
    requires
        words.len() == 3 && words[0] == z.gates && words[1] == z.each,
        v.come_so(z, types),
    ensures
        lowers::<GatedSigmoid>(
            words,
            z.rows as int,
            seq![OperandMeaning::Rows(v.given.0), OperandMeaning::Rows(v.given.1)],
            v.out,
        ),
{
    reveal(tensors_at);
    let xs = seq![OperandMeaning::Rows(v.given.0), OperandMeaning::Rows(v.given.1)];
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < z.rows implies #[trigger] lowers_at::<GatedSigmoid>(
        words,
        xs,
        v.out,
        w,
        c,
        i,
    ) by {
        reveal(lowers_at);
        let ins = tensors_of(xs, w, c, i);
        if all_known(xs, w, c, i) && gated_sigmoid_exact(words, ins) is Some {
            let want = gated_sigmoid_exact(words, ins)->0;
            assert((v.given.0)(w).ty == types.0 && (v.given.1)(w).ty == types.1 && (v.out)(w).ty
                == types.2) by {
                reveal(typed_as);
            }
            lemma_given(xs, 0, v.given.0, v.gate, w, c, i);
            lemma_given(xs, 1, v.given.1, v.values, w, c, i);
            assert forall|e: int| 0 <= e < want.len() implies #[trigger] cell((v.out)(w), c, i, e)
                == HloNum::Real(want[e]) by {
                lemma_for_each_value(v.open, z, w, c, i, e);
                let p = e / z.each as int;
                let (gate, value) = (ins[0][0][p], ins[1][0][e]);
                assert(cell((v.gate)(w), c, i, p) == HloNum::Real(gate));
                assert(cell((v.values)(w), c, i, e) == HloNum::Real(value));
                assert(cell((v.open)(w), c, i, p) == HloNum::Real(sigmoid(gate))) by {
                    reveal(is_sigmoid);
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
