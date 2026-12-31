//! Two cases worked by hand. The first, and four plausible mistakes that give a different result in
//! it: the scale of another group, the scale multiplied in twice, a wrong group size and the other
//! `scale_form`. The case is one row of 4 in groups of 2, form 0: `3, 1, 448, 7` gives
//! `3, 27/28, 448, 7`. The second is one small number, `5/8192`, which form 0 leaves as it is and
//! form 2 does not, for its least magnitude is larger. Each planted control claims that one of the
//! mistakes gives the right result.
#[cfg(verus_keep_ghost)]
use crate::fp8::*;
#[cfg(verus_keep_ghost)]
use crate::grid::*;
#[cfg(verus_keep_ghost)]
use crate::scale::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{
    lemma_real_distrib, lemma_real_mul_comm, lemma_real_mul_nonneg, lemma_row, row,
};
#[cfg(verus_keep_ghost)]
use coral_math::vector::lemma_quotient_times;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The words for one row of four in groups of `group`, with scale form `form`.
pub closed spec fn hand_words(group: nat, form: nat) -> Seq<nat> {
    seq![1, 4, group, form]
}

/// The input `3, 1, 448, 7`.
pub closed spec fn hand_input() -> Seq<Seq<Tensor>> {
    seq![seq![seq![3real, 1real, 448real, 7real]]]
}

/// The input itself, which is also the result with a wrong group size of 4, and with form 1.
pub closed spec fn unchanged() -> Tensor {
    seq![3real, 1real, 448real, 7real]
}

/// The words of the case describe an instance; those with groups of 3 do not.
pub proof fn example_words()
    ensures
        QuantFp8::wf(hand_words(2, 0)),
        QuantFp8::wf(hand_words(4, 0)),
        QuantFp8::wf(hand_words(2, 1)),
        !QuantFp8::wf(hand_words(3, 0)),
{
    assert(4nat % 3nat == 1);
}

/// The magnitude of a group is its largest element, if that is known, positive and at least
/// `magnitude_floor`.
proof fn lemma_magnitude_is(form: nat, x: Seq<real>, i: int)
    requires
        0 <= i < x.len(),
        x[i] >= magnitude_floor(form),
        forall|j: int| 0 <= j < x.len() ==> size_of_real(#[trigger] x[j]) <= x[i],
    ensures
        group_magnitude(form, x) == x[i],
{
    lemma_largest_size(x);
    assert(size_of_real(x[i]) == x[i]);
}

/// A quotient lies between two bounds if its dividend lies between their products with the divisor.
proof fn lemma_quotient_between(x: real, t: real, lo: real, hi: real)
    requires
        t > 0real,
        lo * t < x < hi * t,
    ensures
        lo < x / t < hi,
{
    let q = x / t;
    lemma_quotient_times(x, t);
    lemma_real_mul_comm(q, t);
    if q <= lo {
        lemma_real_mul_nonneg(t, lo - q);
        lemma_real_distrib(t, lo - q, q);
        lemma_real_mul_comm(lo, t);
        assert((lo - q) + q == lo);
    }
    if q >= hi {
        lemma_real_mul_nonneg(t, q - hi);
        lemma_real_distrib(t, q - hi, hi);
        lemma_real_mul_comm(hi, t);
        assert((q - hi) + hi == q);
    }
}

/// With the scale of form 0, the element from which the scale was computed is returned as the
/// group's magnitude, and no element gives more. Any number `y` that is at least `127/128` of the
/// magnitude gets the code of 448.
proof fn lemma_largest_kept(a: real, y: real)
    requires
        a > 0real,
        128real * y >= 127real * a,
    ensures
        rounded_with(a / 448real, y) == a,
{
    let t = a / 448real;
    let v = y / t;
    let hi = v + 1real;
    lemma_some_values();
    lemma_quotient_times(y, t);
    assert(hi * t > y) by {
        lemma_real_mul_comm(hi, t);
        lemma_real_mul_comm(v, t);
        lemma_real_distrib(t, v, 1real);
    }
    lemma_quotient_between(y, t, 432real, hi);
    lemma_rounds_to(v, 126);
    lemma_e4m3_is_code(v);
    lemma_real_mul_comm(448real, t);
}

/// The two groups of a row of four.
proof fn lemma_two_groups(x: Tensor)
    requires
        x.len() == 4,
    ensures
        row(x, 2, 0) == seq![x[0], x[1]],
        row(x, 2, 1) == seq![x[2], x[3]],
        row(x, 4, 0) == x,
{
    lemma_row(x, 2, 2, 0);
    lemma_row(x, 2, 2, 1);
    lemma_row(x, 1, 4, 0);
    assert(row(x, 2, 0) =~= seq![x[0], x[1]]);
    assert(row(x, 2, 1) =~= seq![x[2], x[3]]);
    assert(row(x, 4, 0) =~= x);
}

/// The quantizer's value on four numbers, given element by element.
proof fn lemma_hand_value(group: nat, form: nat, out: Tensor)
    requires
        group == 2 || group == 4,
        out.len() == 4,
        forall|i: int|
            0 <= i < 4 ==> #[trigger] out[i] == rounded_with(
                scale_of(
                    form,
                    group_magnitude(
                        form,
                        row(hand_input()[0][0], group, (i / group as int) as nat),
                    ),
                ),
                hand_input()[0][0][i],
            ),
    ensures
        QuantFp8::exact(hand_words(group, form), hand_input()) == Some(out),
{
    reveal(quant_exact);
    reveal(quant_shaped);
    let (w, ins) = (hand_words(group, form), hand_input());
    vstd::arithmetic::mul::lemma_mul_basics(4);
    assert(w[0] * w[1] == 4 && w[2] == group && w[3] == form);
    assert(4nat / 2nat == 2 && 4nat / 4nat == 1);
    let t = quant_exact(w, ins)->Some_0;
    assert forall|i: int| 0 <= i < 4 implies t[i] == out[i] by {
        assert(0 <= i / group as int && (i / group as int) < 4nat / group) by {
            assert(i / 2 < 2 && i / 4 < 1);
        }
        assert(quant_seen(w, ins)[1][0][i / group as int] == group_magnitude(
            form,
            row(ins[0][0], group, (i / group as int) as nat),
        ));
    }
    assert(t =~= out);
}

/// The magnitudes of the case's groups: 3 and 448 in groups of 2, and 448 in the one group of 4.
proof fn lemma_hand_magnitudes(form: nat)
    ensures
        ({
            let x = hand_input()[0][0];
            &&& row(x, 2, 0) == seq![3real, 1real]
            &&& row(x, 2, 1) == seq![448real, 7real]
            &&& group_magnitude(form, row(x, 2, 0)) == 3real
            &&& group_magnitude(form, row(x, 2, 1)) == 448real
            &&& group_magnitude(form, row(x, 4, 0)) == 448real
        }),
{
    let x = hand_input()[0][0];
    lemma_two_groups(x);
    lemma_magnitude_is(form, row(x, 2, 0), 0);
    lemma_magnitude_is(form, row(x, 2, 1), 0);
    lemma_magnitude_is(form, row(x, 4, 0), 2);
}

/// With scale 1, the numbers 3, 1, 448 and 7 are numbers of the format, so they are unchanged.
proof fn lemma_scale_one()
    ensures
        rounded_with(1real, 3real) == 3real,
        rounded_with(1real, 1real) == 1real,
        rounded_with(1real, 448real) == 448real,
        rounded_with(1real, 7real) == 7real,
{
    lemma_some_values();
    lemma_e4m3_of_value(56);
    lemma_e4m3_of_value(68);
    lemma_e4m3_of_value(78);
    lemma_e4m3_of_value(126);
}

/// **The case**: `3, 1, 448, 7` gives `3, 27/28, 448, 7`.
pub proof fn example_quant()
    ensures
        QuantFp8::exact(hand_words(2, 0), hand_input()) == Some(
            seq![3real, 27real / 28real, 448real, 7real],
        ),
{
    let t = 3real / 448real;
    lemma_hand_magnitudes(0);
    lemma_scale_one();
    lemma_largest_kept(3real, 3real);
    assert(rounded_with(t, 1real) == 27real / 28real) by {
        lemma_some_values();
        assert(1real / t == 448real / 3real);
        lemma_rounds_to(1real / t, 113);
        lemma_e4m3_is_code(1real / t);
    }
    lemma_hand_value(2, 0, seq![3real, 27real / 28real, 448real, 7real]);
}

/// A group of 4 gives the input itself, because its scale is 1.
pub proof fn example_group_of_four()
    ensures
        QuantFp8::exact(hand_words(4, 0), hand_input()) == Some(unchanged()),
{
    lemma_hand_magnitudes(0);
    lemma_scale_one();
    lemma_hand_value(4, 0, unchanged());
}

/// Form 1 gives the input itself. Its scales are `2^-7` and 1.
pub proof fn example_other_form()
    ensures
        QuantFp8::exact(hand_words(2, 1), hand_input()) == Some(unchanged()),
{
    let t = 1real / 128real;
    lemma_hand_magnitudes(1);
    lemma_scale_one();
    reveal_with_fuel(two_at, 34);
    assert(two_at(26) == t);
    assert(two_at(33) == 1real);
    lemma_doubled_to(0, 26, 3real / 448real);
    lemma_doubled_to(0, 33, 1real);
    lemma_some_values();
    lemma_e4m3_of_value(124);
    lemma_e4m3_of_value(112);
    assert(3real / t == 384real && 1real / t == 128real);
    lemma_hand_value(2, 1, unchanged());
}

/// **Four mistakes, each with a different result**: the scale of another group (the codes
/// `448, 144` and `448, 7`, each multiplied by the other group's scale), the scale multiplied in
/// twice (`3` and `27/28`, each multiplied by `3 / 448` once more), a wrong group size, and the
/// other form.
pub proof fn refuse_mistakes()
    ensures
        QuantFp8::exact(hand_words(2, 0), hand_input()) != Some(
            seq![448real, 144real, 3real, 3real / 64real],
        ),
        QuantFp8::exact(hand_words(2, 0), hand_input()) != Some(
            seq![9real / 448real, 81real / 12_544real, 448real, 7real],
        ),
        QuantFp8::exact(hand_words(2, 0), hand_input()) != QuantFp8::exact(
            hand_words(4, 0),
            hand_input(),
        ),
        QuantFp8::exact(hand_words(2, 0), hand_input()) != QuantFp8::exact(
            hand_words(2, 1),
            hand_input(),
        ),
{
    let right = seq![3real, 27real / 28real, 448real, 7real];
    example_quant();
    example_group_of_four();
    example_other_form();
    assert(right[0] == 3real && right[1] == 27real / 28real);
    assert(seq![448real, 144real, 3real, 3real / 64real][0] == 448real);
    assert(seq![9real / 448real, 81real / 12_544real, 448real, 7real][0] == 9real / 448real);
    assert(unchanged()[1] == 1real);
}

/// The words for one number in a group of its own.
pub closed spec fn small_words(form: nat) -> Seq<nat> {
    seq![1, 1, 1, form]
}

/// The input `5/8192`, under the least magnitude of form 2 and far over that of form 0.
pub closed spec fn small_input() -> Seq<Seq<Tensor>> {
    seq![seq![seq![5real / 8192real]]]
}

/// The quantizer's value on the one small number.
proof fn lemma_small_value(form: nat)
    ensures
        QuantFp8::exact(small_words(form), small_input()) == Some(
            seq![
                rounded_with(
                    scale_of(form, group_magnitude(form, small_input()[0][0])),
                    5real / 8192real,
                ),
            ],
        ),
        largest_size(small_input()[0][0]) == 5real / 8192real,
{
    reveal(quant_exact);
    reveal(quant_shaped);
    let (w, ins) = (small_words(form), small_input());
    let x = ins[0][0];
    vstd::arithmetic::mul::lemma_mul_basics(1);
    assert(w[0] == 1 && w[1] == 1 && w[2] == 1);
    assert(w[0] * w[1] == 1);
    assert(1nat / 1nat == 1);
    lemma_row(x, 1, 1, 0);
    assert(row(x, 1, 0) =~= x);
    lemma_largest_size(x);
    assert(size_of_real(x[0]) == 5real / 8192real);
    let y = quant_exact(w, ins)->Some_0;
    assert(w[0] * w[1] / w[2] == 1);
    assert(quant_seen(w, ins)[1][0][0] == group_magnitude(form, row(x, 1, 0)));
    assert(y =~= seq![rounded_with(scale_of(form, group_magnitude(form, x)), 5real / 8192real)]);
}

/// **The least magnitude of form 2**: `5/8192` is 140 times the least scale, `1 / 229,376`, and
/// gets the code of 144. In form 0 it is the largest of its group and stays what it is.
pub proof fn example_least_magnitude()
    ensures
        QuantFp8::exact(small_words(0), small_input()) == Some(seq![5real / 8192real]),
        QuantFp8::exact(small_words(2), small_input()) == Some(seq![144real / 229_376real]),
        QuantFp8::exact(small_words(2), small_input()) != QuantFp8::exact(
            small_words(0),
            small_input(),
        ),
{
    let (y, t) = (5real / 8192real, 1real / 229_376real);
    lemma_small_value(0);
    lemma_small_value(2);
    lemma_largest_kept(y, y);
    assert(scale_of(2, group_magnitude(2, small_input()[0][0])) == t);
    assert(rounded_with(t, y) == 144real / 229_376real) by {
        lemma_some_values();
        assert(y / t == 140real);
        lemma_rounds_to(140real, 113);
        lemma_e4m3_is_code(140real);
    }
    assert(seq![144real / 229_376real][0] != seq![y][0]);
}

} // verus!
