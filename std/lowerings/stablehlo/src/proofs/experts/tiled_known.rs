//! **What a kernel of V4's experts gives, written down** (`known_sum`): for each row the sum over
//! the places that name it, by the numbers that the kernel was given and nothing else. It keeps to
//! all that is believed of such a kernel (`lemma_a_kernel_adds`), in every run.
//!
//! The statement ([`super::tiled_call`]) is asked for all words of the operator and for each row
//! that is rounded to the one given, all at once. If two of them had two sums, no kernel could keep
//! to it, and a theorem that takes it for granted would say nothing. They have one: the least scale
//! of a rounding and the shift of the scales do not come into the sum (`lemma_its_part`).
//!
//! **No row is left out for being large.** What was rounded may have numbers of 2^128 and more,
//! which no float of the program has: over exact numbers its rounding is a row like any other, and
//! the sum is a number. What a program may say of such a row is a matter of its own rounding, which
//! is made before the kernel.
#[cfg(verus_keep_ghost)]
use super::tiled_call::*;
#[cfg(verus_keep_ghost)]
use crate::calls::{PinnedCall, PinnedKernel};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::HloNum, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{fitting::*, rows::real_of};
#[cfg(verus_keep_ghost)]
use coral_math::{
    field::pow2_real,
    sum::*,
    vector::{lemma_quotient_multiple, silu},
};
#[cfg(verus_keep_ghost)]
use coral_op_quant::{
    experts::{
        below, exact_row, expert_inside, expert_part, fp4_dot, is_scale, scale_number,
        scale_powers, scales_ok,
    },
    mx::mx_row,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The value
/// The numbers that scale bytes name: `2^(b - 127)` for the byte `b`.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn powers_of(bytes: Tensor) -> Tensor {
    Seq::new(bytes.len(), |i: int| pow2_real(bytes[i].floor() - 127))
}

/// Row `r` as the kernel was given it.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn row_given(x: TiledCall, r: int) -> Tensor {
    Seq::new(width() as nat, |i: int| real_of(x.at2(0, r, i)))
}

/// What goes into the last product of expert `q` for the row `v`: its gate, cut from above, times
/// its values, cut on both sides.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn inside_of(x: TiledCall, v: Tensor, q: int) -> Tensor {
    let (codes, scales) = (x.bytes(6, q), powers_of(x.bytes(7, q)));
    let kept = (0nat, (2 * inner()) as nat);
    Seq::new(
        inner() as nat,
        |i: int|
            {
                let gate = fp4_dot(kept, codes, scales, 32, i, v);
                let up = fp4_dot(kept, codes, scales, 32, inner() + i, v);
                silu(below(gate, 10real)) * -below(-below(up, 10real), 10real)
            },
    )
}

/// Number `e` of what expert `q` makes of the row `v`, times a share.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn part_of(x: TiledCall, v: Tensor, (q, share): (int, real), e: int) -> real {
    share * fp4_dot(
        (0nat, width() as nat),
        x.bytes(8, q),
        powers_of(x.bytes(9, q)),
        32,
        e,
        exact_row(inside_of(x, v, q), 128),
    )
}

/// What place `n` of tile `g` adds to number `e` of row `r`.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn place_gives(x: TiledCall, (r, e): (int, int), (g, n): (int, int)) -> real {
    if x.names(g, n, r) {
        part_of(x, row_given(x, r), (x.expert(g), real_of(x.at1(5, x.begin(g) + n))), e)
    } else {
        0real
    }
}

/// **Number `e` of row `r`**: what all places give.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn sum_given(x: TiledCall, r: int, e: int) -> real {
    sum_range(
        |g: int| sum_range(|n: int| place_gives(x, (r, e), (g, n)), 0, x.size(g)),
        0,
        x.tiles(),
    )
}

/// The weights of expert `q` are bytes that are known, each scale one that the kernel holds.
#[verifier::opaque]
pub open spec fn weights_given(x: TiledCall, q: int) -> bool {
    &&& forall|operand: int, i: HloIndex|
        6 <= operand < 10 && inside(x.xs[operand].ty.shape, i) && i[0] == q ==> (
        #[trigger] x.element(operand, i)) is Int
    &&& forall|operand: int, i: HloIndex|
        (operand == 7 || operand == 9) && inside(x.xs[operand].ty.shape, i) && i[0] == q ==> 114
            <= (#[trigger] x.element(operand, i))->Int_0 <= 140
}

/// **All that the sum of row `r` is made of is known**: the list, in order; the row's numbers; and
/// of each place that names it the share and the expert's weights.
#[verifier::opaque]
pub open spec fn all_given(x: TiledCall, r: int) -> bool {
    &&& x.tiles_right() && 0 <= r < x.rows()
    &&& forall|i: int| 0 <= i < width() ==> (#[trigger] x.at2(0, r, i)) is Real
    &&& forall|g: int, n: int| #[trigger]
        x.names(g, n, r) ==> x.at1(5, x.begin(g) + n) is Real && weights_given(x, x.expert(g))
}

/// **What the kernel gives**: the sum where all of it is known, and else nothing is said.
#[verifier::opaque]
pub open spec fn known_sum(xs: Seq<HloValue>) -> spec_fn(int, HloIndex) -> HloNum {
    |chip: int, i: HloIndex|
        {
            let x = TiledCall { xs, chip };
            if all_given(x, i[0]) && 0 <= i[1] < width() {
                HloNum::Real(sum_given(x, i[0], i[1]))
            } else {
                HloNum::Unknown
            }
        }
}

/// The run's kernel `k` gives that, wherever it is given the ten operands of such a call.
#[verifier::opaque]
pub open spec fn computes_the_sum(w: RunStart, k: PinnedKernel) -> bool {
    forall|xs: Seq<HloValue>| xs.len() == 10 ==> #[trigger] (w.kernels)(k, xs, 0) == known_sum(xs)
}

// ---------------------------------------------------------------- It is the operator's
/// The scales that the operator takes are the powers that the bytes name, whatever its shift is.
proof fn lemma_its_powers(bytes: Tensor, shift: nat)
    requires
        scales_ok(bytes, 0, shift),
    ensures
        scale_powers(bytes, 0, shift) == powers_of(bytes),
{
    reveal(scales_ok);
    assert forall|i: int| 0 <= i < bytes.len() implies scale_powers(bytes, 0, shift)[i]
        == powers_of(bytes)[i] by {
        assert(is_scale(bytes[i].floor() + 0, shift));
        assert(scale_number(bytes[i].floor(), 0, shift) == Some(
            pow2_real(bytes[i].floor() + 0 - 127),
        ));
    }
    assert(scale_powers(bytes, 0, shift) =~= powers_of(bytes));
}

/// What goes into an expert's last product is the operator's.
proof fn lemma_its_inside(x: TiledCall, words: Seq<nat>, u: Tensor, (q, share): (int, real))
    requires
        words_fit(words) && x.weights_right(q, words[13]),
    ensures
        expert_inside(of_one_expert(words), x.alone(u, q, share), 0) == inside_of(
            x,
            mx_row(u, words[6], 8, words[7]),
            q,
        ),
{
    let (w, ins, v) = (
        of_one_expert(words),
        x.alone(u, q, share),
        mx_row(u, words[6], 8, words[7]),
    );
    assert(scales_ok(x.bytes(7, q), 0, words[13])) by {
        reveal(TiledCall::weights_right);
    }
    lemma_its_powers(x.bytes(7, q), words[13]);
    assert(ins[0][0] == u && ins[3][0] == x.bytes(6, q) && ins[4][0] == x.bytes(7, q));
    assert(w[4] as real / w[5] as real == 10real) by {
        assert(w[4] == 10 && w[5] == 1);
        assert(w[4] as real == 10real * w[5] as real);
        lemma_quotient_multiple(10real, w[5] as real);
    }
    assert(w[2] == width() && w[3] == inner() && w[6] == words[6] && w[7] == words[7]);
    assert(w[8] == 32 && w[12] == 0 && w[13] == words[13]);
    reveal(expert_inside);
    let (a, b) = (expert_inside(w, ins, 0), inside_of(x, v, q));
    assert(a.len() == b.len());
    assert forall|i: int| 0 <= i < a.len() implies a[i] == b[i] by {
        assert(2 * 0 * 2048 + i == i && (2 * 0 + 1) * 2048 + i == 2048 + i);
    }
    assert(a =~= b);
}

/// **What an expert makes of a row is the operator's part of it**, whatever words the operator has
/// that the kernel does not know.
proof fn lemma_its_part(x: TiledCall, words: Seq<nat>, u: Tensor, (q, share): (int, real), e: int)
    requires
        words_fit(words) && x.weights_right(q, words[13]),
    ensures
        expert_part(of_one_expert(words), x.alone(u, q, share), 0, e) == part_of(
            x,
            mx_row(u, words[6], 8, words[7]),
            (q, share),
            e,
        ),
{
    let (w, ins) = (of_one_expert(words), x.alone(u, q, share));
    assert(scales_ok(x.bytes(9, q), 0, words[13])) by {
        reveal(TiledCall::weights_right);
    }
    lemma_its_powers(x.bytes(9, q), words[13]);
    lemma_its_inside(x, words, u, (q, share));
    assert(ins[1][0][0] == 0real && ins[2][0][0] == share);
    assert(ins[5][0] == x.bytes(8, q) && ins[6][0] == x.bytes(9, q));
    assert(w[2] == width() && w[6] == 128 && w[8] == 32 && w[9] == 0 && w[10] == 1);
    assert(w[12] == 0 && w[13] == words[13]);
    assert(ins[1][0][0].floor() - w[9] == 0) by {
        assert(0real.floor() == 0);
    }
    assert(0 * w[2] + e == e);
}

/// Where the statement asks for a number, all that it is made of is known.
pub(crate) proof fn lemma_all_given(x: TiledCall, words: Seq<nat>, u: Tensor, r: int, e: int)
    requires
        may_add(x, words, u, r, e),
    ensures
        all_given(x, r),
        row_given(x, r) == mx_row(u, words[6], 8, words[7]),
{
    let v = mx_row(u, words[6], 8, words[7]);
    reveal(TiledCall::row_whole);
    assert(v.len() == width());
    assert forall|i: int| 0 <= i < width() implies (#[trigger] x.at2(0, r, i)) is Real && row_given(
        x,
        r,
    )[i] == v[i] by {
        assert(x.at2(0, r, i) == HloNum::Real(v[i]));
    }
    assert(row_given(x, r) =~= v);
    reveal(all_given);
    assert forall|g: int, n: int| #[trigger] x.names(g, n, r) implies x.at1(
        5,
        x.begin(g) + n,
    ) is Real && weights_given(x, x.expert(g)) by {
        reveal(TiledCall::weights_right);
        reveal(weights_given);
    }
}

/// **The one sum of a row**: by any words and for any row that is rounded to it.
proof fn lemma_its_sum(x: TiledCall, words: Seq<nat>, u: Tensor, r: int, e: int)
    requires
        may_add(x, words, u, r, e),
    ensures
        x.row_sum(words, u, r, e) == sum_given(x, r, e),
{
    lemma_all_given(x, words, u, r, e);
    let one = |g: int| sum_range(|n: int| x.place_adds(words, u, (r, e), (g, n)), 0, x.size(g));
    let own = |g: int| sum_range(|n: int| place_gives(x, (r, e), (g, n)), 0, x.size(g));
    assert forall|g: int| 0 <= g < x.tiles() implies #[trigger] one(g) == own(g) by {
        let (p, q) = (
            |n: int| x.place_adds(words, u, (r, e), (g, n)),
            |n: int| place_gives(x, (r, e), (g, n)),
        );
        assert forall|n: int| 0 <= n < x.size(g) implies #[trigger] p(n) == q(n) by {
            if x.names(g, n, r) {
                let share = real_of(x.at1(5, x.begin(g) + n));
                assert(x.weights_right(x.expert(g), words[13])) by {
                    reveal(TiledCall::row_whole);
                }
                lemma_its_part(x, words, u, (x.expert(g), share), e);
            }
        }
        lemma_sum_range_ext(p, q, 0, x.size(g));
    }
    lemma_sum_range_ext(one, own, 0, x.tiles());
    assert(x.row_sum(words, u, r, e) == sum_range(one, 0, x.tiles()));
    assert(sum_given(x, r, e) == sum_range(own, 0, x.tiles()));
}

// ---------------------------------------------------------------- The whole
/// **A kernel that gives this keeps to what is believed**, in every run. Of a call of another role
/// the statement says nothing. It does not lean on which texts are listed.
pub proof fn lemma_a_kernel_adds(w: RunStart, call: PinnedCall)
    requires
        call.role is ExpertsTiled ==> computes_the_sum(w, call.kernel()),
    ensures
        kernel_adds_the_experts(w, call),
{
    reveal(kernel_adds_the_experts);
    assert forall|x: TiledCall, words: Seq<nat>, u: Tensor, r: int, e: int|
        w.exact && is_tiled(call, x) && 0 <= x.chip < w.chips && may_add(
            x,
            words,
            u,
            r,
            e,
        ) implies #[trigger] adds_up(w.kernels, call.kernel(), x, (words, u), (r, e)) by {
        lemma_ten(call, x);
        lemma_all_given(x, words, u, r, e);
        lemma_its_sum(x, words, u, r, e);
        assert((w.kernels)(call.kernel(), x.xs, 0) == known_sum(x.xs)) by {
            reveal(computes_the_sum);
        }
        let i = seq![r, e];
        assert(i[0] == r && i[1] == e);
        assert(TiledCall { xs: x.xs, chip: x.chip } == x);
        reveal(known_sum);
    }
}

/// Such a call has ten operands.
proof fn lemma_ten(call: PinnedCall, x: TiledCall)
    requires
        is_tiled(call, x),
    ensures
        call.role is ExpertsTiled && x.xs.len() == 10,
{
    reveal(is_tiled);
    let elements = Seq::new(x.xs.len(), |i: int| x.xs[i].ty.element);
    assert(elements.len() == 10);
}

/// **Given nothing but bits it says nothing**: no number came in, so it names none.
pub(crate) proof fn lemma_no_sum_of_bits(xs: Seq<HloValue>, c: int, i: HloIndex)
    requires
        xs.len() == 10 && fits(xs[0]),
    ensures
        known_sum(xs)(c, i) is Unknown,
{
    let x = TiledCall { xs, chip: c };
    reveal(known_sum);
    if all_given(x, i[0]) {
        assert(x.at2(0, i[0], 0) is Real) by {
            reveal(all_given);
        }
        assert(fits_type(xs[0].ty.element, (xs[0].at)(c, seq![i[0], 0]))) by {
            reveal(fits);
        }
    }
}

} // verus!
