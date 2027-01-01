//! **Each operator of the one-layer plan has a result that it accepts, on all inputs of its
//! lengths** (`HasResult`). So no input of numbers leaves one of its kernels without a right
//! result. The numbers of the result are ones that a format can say: 0 where the operator rounds, 0
//! or a number of one input where it is exact, a whole number where it chooses.
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::acceptable;
use coral_graph_ir::plugin::op::{OpClass, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::{lemma_digits, lemma_index_digits, lemma_row, row},
    norm::{lemma_rmsnorm, rms_divisor},
    real::{lemma_none_of, lemma_over_pos, lemma_root, lemma_root_exists, root},
};
use coral_op_dense::activation::*;
use coral_op_dense::attention::*;
use coral_op_dense::attention_scaled::*;
use coral_op_dense::copy::*;
use coral_op_dense::gated::*;
use coral_op_dense::linear::*;
use coral_op_dense::lookup_rows::*;
use coral_op_dense::norm::*;
use coral_op_dense::norm_plus_one::*;
use coral_op_dense::places::*;
use coral_op_dense::rotate::*;
use coral_op_dense::sample::always::*;
use coral_op_dense::sample::*;
use coral_op_dense::scale::*;
use coral_spec::model::eval::*;
use vstd::prelude::*;

verus! {

/// `v` is a number of `x`.
pub open spec fn stands_in(x: Tensor, v: real) -> bool {
    exists|k: int| 0 <= k < x.len() && #[trigger] x[k] == v
}

/// `v` is a whole number from -2 on, below 2^22: what a sampler's launch may store, -2 for a row
/// whose logits are no numbers.
pub open spec fn whole_word(v: real) -> bool {
    v == v.floor() as real && -2 <= v.floor() < 4194304
}

/// Every number of `t` is one that a format can say: by the operator's class, where `from` is the
/// input that an exact operator takes its numbers from. One that chooses gives a word below its
/// first word `w[0]`.
pub open spec fn numbers_known(c: OpClass, w: Seq<nat>, from: Tensor, t: Tensor) -> bool {
    forall|e: int|
        0 <= e < t.len() ==> {
            let v = #[trigger] t[e];
            match c {
                OpClass::Rounded => v == 0real,
                OpClass::Exact => v == 0real || stands_in(from, v),
                OpClass::Decision => whole_word(v) && v.floor() < w[0],
            }
        }
}

/// An operator with an accepted result on all inputs of its lengths.
pub trait HasResult: OpSpec {
    /// The inputs have the lengths that the words say, and those that are to be whole numbers are.
    spec fn takes(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool;

    /// How long the result is.
    spec fn gives(w: Seq<nat>) -> nat;

    /// The input that an exact operator takes its numbers from.
    spec fn from() -> int;

    /// The result.
    proof fn lemma_has_result(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> (t: Tensor)
        requires
            Self::wf(w) && Self::takes(w, ins),
        ensures
            acceptable::<Self>(w, ins, t) && t.len() == Self::gives(w),
            numbers_known(Self::class(w), w, ins[Self::from()][0], t),
    ;
}

/// There are `n` inputs of one member each, input `k` with `lens[k]` numbers.
pub open spec fn one_of_each(ins: Seq<Seq<Tensor>>, lens: Seq<nat>) -> bool {
    ins.len() == lens.len() && forall|k: int|
        0 <= k < ins.len() ==> (#[trigger] ins[k]).len() == 1 && ins[k][0].len() == lens[k]
}

/// Then `single` holds.
proof fn lemma_single(ins: Seq<Seq<Tensor>>, lens: Seq<nat>)
    requires
        one_of_each(ins, lens),
    ensures
        single(ins, lens.len()),
{
    reveal(single);
}

/// Where an operator that rounds has a value, any numbers of that length are accepted: the claim
/// promises no nearness of a rounded value.
pub proof fn lemma_any_rounded<A: OpSpec>(w: Seq<nat>, ins: Seq<Seq<Tensor>>, t: Tensor)
    requires
        A::class(w) is Rounded,
        A::exact(w, ins) is Some && A::exact(w, ins)->0.len() == t.len(),
    ensures
        acceptable::<A>(w, ins, t),
{
}

/// So of a product.
pub proof fn lemma_any_product(w: Seq<nat>, ins: Seq<Seq<Tensor>>, t: Tensor)
    requires
        Matmul::wf(w) && Matmul::takes(w, ins) && t.len() == w[0] * w[1],
    ensures
        acceptable::<Matmul>(w, ins, t),
{
    reveal(matmul_exact);
    lemma_single(ins, seq![w[0] * w[2], w[1] * w[2]]);
    lemma_by_row_lens();
    lemma_any_rounded::<Matmul>(w, ins, t);
}

/// Where an operator that rounds has a value, zeros are accepted.
proof fn lemma_zeros<A: OpSpec>(w: Seq<nat>, ins: Seq<Seq<Tensor>>, n: nat) -> (t: Tensor)
    requires
        A::class(w) is Rounded,
        A::exact(w, ins) is Some && A::exact(w, ins)->0.len() == n,
    ensures
        acceptable::<A>(w, ins, t) && t.len() == n,
        forall|e: int| 0 <= e < t.len() ==> #[trigger] t[e] == 0real,
{
    zero_tensor(n)
}

impl HasResult for Matmul {
    open spec fn takes(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        one_of_each(ins, seq![w[0] * w[2], w[1] * w[2]])
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0] * w[1]
    }

    open spec fn from() -> int {
        0
    }

    proof fn lemma_has_result(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> (t: Tensor) {
        reveal(matmul_exact);
        lemma_single(ins, seq![w[0] * w[2], w[1] * w[2]]);
        lemma_by_row_lens();
        lemma_zeros::<Self>(w, ins, w[0] * w[1])
    }
}

impl HasResult for Add {
    open spec fn takes(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        one_of_each(ins, Seq::new(w[1], |k: int| w[0]))
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0]
    }

    open spec fn from() -> int {
        0
    }

    proof fn lemma_has_result(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> (t: Tensor) {
        reveal(add_exact);
        lemma_single(ins, Seq::new(w[1], |k: int| w[0]));
        lemma_zeros::<Self>(w, ins, w[0])
    }
}

impl HasResult for GatedSilu {
    open spec fn takes(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        one_of_each(ins, seq![w[0], w[0]])
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0]
    }

    open spec fn from() -> int {
        0
    }

    proof fn lemma_has_result(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> (t: Tensor) {
        reveal(gated_silu_exact);
        lemma_single(ins, seq![w[0], w[0]]);
        lemma_zeros::<Self>(w, ins, w[0])
    }
}

impl HasResult for GatedGeluTanh {
    open spec fn takes(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        GatedSilu::takes(w, ins)
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0]
    }

    open spec fn from() -> int {
        0
    }

    proof fn lemma_has_result(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> (t: Tensor) {
        lemma_single(ins, seq![w[0], w[0]]);
        lemma_zeros::<Self>(w, ins, w[0])
    }
}

impl HasResult for Rotate {
    open spec fn takes(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        one_of_each(ins, seq![w[0] * (w[1] * w[2]), w[0] * w[2], w[0] * w[2]])
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0] * (w[1] * w[2])
    }

    open spec fn from() -> int {
        0
    }

    proof fn lemma_has_result(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> (t: Tensor) {
        lemma_single(ins, seq![w[0] * (w[1] * w[2]), w[0] * w[2], w[0] * w[2]]);
        lemma_by_row_lens();
        lemma_zeros::<Self>(w, ins, w[0] * (w[1] * w[2]))
    }
}

/// The norm of a row of numbers has a value: the mean of squares and the epsilon are above 0, and
/// so is their root.
proof fn lemma_norm_there(w: Seq<nat>, ins: Seq<Seq<Tensor>>, p: nat)
    requires
        RmsNorm::wf(w) && p < w[0],
        ins[0][0].len() == w[0] * w[1] && ins[1][0].len() == w[1],
    ensures
        normed_at(w, ins, p) is Some,
{
    let (x, eps) = (row(ins[0][0], w[1], p), w[2] as real / w[3] as real);
    lemma_row(ins[0][0], w[0], w[1], p);
    lemma_root_argument(w, x);
    let s = coral_math::norm::mean_square(x) + eps;
    lemma_over_pos(w[2] as real, w[3] as real);
    assert(coral_math::norm::mean_square(x) >= 0real) by {
        coral_math::vector::lemma_mean_square_nonneg(x);
    }
    lemma_root_exists(s);
    let r = root(2, s)->0;
    lemma_root(2, s, r);
    coral_math::real::lemma_square(r);
    if r == 0real {
        lemma_none_of(r, r);
    }
    assert(r > 0real);
    assert(rms_divisor(x, eps) is Some);
    lemma_rmsnorm(x, ins[1][0], eps);
}

impl HasResult for RmsNorm {
    open spec fn takes(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        one_of_each(ins, seq![w[0] * w[1], w[1]])
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0] * w[1]
    }

    open spec fn from() -> int {
        0
    }

    proof fn lemma_has_result(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> (t: Tensor) {
        reveal(rms_norm_exact);
        lemma_single(ins, seq![w[0] * w[1], w[1]]);
        lemma_by_row_lens();
        assert forall|p: nat| p < w[0] implies #[trigger] normed_at(w, ins, p) is Some by {
            lemma_norm_there(w, ins, p);
        }
        lemma_zeros::<Self>(w, ins, w[0] * w[1])
    }
}

/// The weight's numbers do not matter: `RmsNorm` has a result on any.
impl HasResult for RmsNormPlusOne {
    open spec fn takes(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        RmsNorm::takes(w, ins)
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        RmsNorm::gives(w)
    }

    open spec fn from() -> int {
        0
    }

    proof fn lemma_has_result(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> (t: Tensor) {
        lemma_single(ins, seq![w[0] * w[1], w[1]]);
        let t = RmsNorm::lemma_has_result(w, seq![ins[0], seq![plus_one(ins[1][0])]]);
        lemma_any_rounded::<Self>(w, ins, t);
        t
    }
}

/// Without marks, a query sees its own place, the last member's.
proof fn lemma_sees_own(r: KeySight, m: nat, p: nat)
    requires
        p < r.places && m >= 1 && r.skip == 0,
        r.mask == 2 ==> r.window >= 1,
    ensures
        seen(r, Seq::empty(), m, p).len() > 0,
{
    broadcast use vstd::seq_lib::group_filter_ensures;

    reveal(seen);
    let marks: Seq<Tensor> = Seq::empty();
    let s = Seq::new(m * r.places, |t: int| t as nat);
    let f = |t: nat| sees(r, marks, m, p, t);
    let own = ((m - 1) * r.places + p) as nat;
    assert(own < m * r.places) by {
        lemma_digits((m - 1) as nat, m, p, r.places);
    }
    assert(s[own as int] == own && f(own));
    assert(s.filter(f).contains(own));
}

impl HasResult for Attend {
    open spec fn takes(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        &&& w[6] == 0 && ins.len() == 3 && ins[1].len() >= 1
        &&& ins[0].len() == 1 && ins[0][0].len() == w[0] * (w[1] * w[3])
        &&& ins[2].len() == ins[1].len()
        &&& forall|j: int|
            0 <= j < ins[1].len() ==> (#[trigger] ins[1][j]).len() == w[0] * (w[2] * w[3])
        &&& forall|j: int|
            0 <= j < ins[2].len() ==> (#[trigger] ins[2][j]).len() == w[0] * (w[2] * w[3])
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0] * (w[1] * w[3])
    }

    open spec fn from() -> int {
        0
    }

    proof fn lemma_has_result(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> (t: Tensor) {
        reveal(attention_wf);
        reveal(attention_exact);
        reveal(attention_fits);
        reveal(members);
        reveal(all_see);
        lemma_by_row_lens();
        lemma_root_exists(w[3] as real);
        let r = reach_of(w);
        assert forall|p: nat| p < r.places implies #[trigger] seen(
            r,
            marks_of(w, ins),
            ins[1].len(),
            p,
        ).len() > 0 by {
            lemma_sees_own(r, ins[1].len(), p);
        }
        lemma_zeros::<Self>(w, ins, w[0] * (w[1] * w[3]))
    }
}

/// `Attend` has a result on any queries, so on the rescaled ones too.
impl HasResult for AttendScaled {
    open spec fn takes(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        Attend::takes(w.subrange(0, 8), ins)
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        Attend::gives(w.subrange(0, 8))
    }

    open spec fn from() -> int {
        0
    }

    proof fn lemma_has_result(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> (t: Tensor) {
        let t = Attend::lemma_has_result(w.subrange(0, 8), rescaled_inputs(w, ins));
        lemma_any_rounded::<Self>(w, ins, t);
        t
    }
}

impl HasResult for Lookup {
    open spec fn takes(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        &&& one_of_each(ins, seq![w[0], w[1] * w[2]])
        &&& forall|p: int| 0 <= p < w[0] ==> #[trigger] ins[0][0][p] == ins[0][0][p].floor() as real
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0] * w[2]
    }

    open spec fn from() -> int {
        1
    }

    proof fn lemma_has_result(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> (t: Tensor) {
        reveal(lookup_exact);
        lemma_single(ins, seq![w[0], w[1] * w[2]]);
        lemma_by_row_lens();
        let (rows, width, table) = (w[1], w[2], ins[1][0]);
        let f = |p: nat| table_row(table, rows, width, ins[0][0][p as int]);
        let t = by_row(w[0], width, f);
        assert forall|e: int| 0 <= e < t.len() implies #[trigger] t[e] == 0real || stands_in(
            table,
            t[e],
        ) by {
            reveal(by_row);
            let (p, c) = (e / width as int, e % width as int);
            lemma_index_digits(e as nat, w[0], width);
            let n = ins[0][0][p].floor();
            if 0 <= n < rows {
                lemma_row(table, rows, width, n as nat);
                assert(t[e] == table[n * width + c]);
            }
        }
        t
    }
}

/// A row that is not among these is one of zeros, so the result's numbers are 0 or the table's.
impl HasResult for LookupRows {
    open spec fn takes(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        &&& one_of_each(ins, seq![w[0], w[1] * w[2]])
        &&& forall|p: int| 0 <= p < w[0] ==> #[trigger] ins[0][0][p] == ins[0][0][p].floor() as real
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0] * w[2]
    }

    open spec fn from() -> int {
        1
    }

    proof fn lemma_has_result(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> (t: Tensor) {
        reveal(lookup_rows_exact);
        lemma_single(ins, seq![w[0], w[1] * w[2]]);
        lemma_by_row_lens();
        let (rows, width, table) = (w[1], w[2], ins[1][0]);
        let f = |p: nat| table_row(table, rows, width, ins[0][0][p as int] - w[3] as real);
        let t = by_row(w[0], width, f);
        assert forall|e: int| 0 <= e < t.len() implies #[trigger] t[e] == 0real || stands_in(
            table,
            t[e],
        ) by {
            reveal(by_row);
            let (p, c) = (e / width as int, e % width as int);
            lemma_index_digits(e as nat, w[0], width);
            let n = (ins[0][0][p] - w[3] as real).floor();
            if 0 <= n < rows {
                lemma_row(table, rows, width, n as nat);
                assert(t[e] == table[n * width + c]);
            }
        }
        t
    }
}

impl HasResult for Scale {
    open spec fn takes(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        one_of_each(ins, seq![w[0]])
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0]
    }

    open spec fn from() -> int {
        0
    }

    proof fn lemma_has_result(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> (t: Tensor) {
        lemma_single(ins, seq![w[0]]);
        lemma_zeros::<Self>(w, ins, w[0])
    }
}

impl HasResult for RepeatSlice {
    open spec fn takes(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        one_of_each(ins, seq![w[0]])
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[3] * w[2]
    }

    open spec fn from() -> int {
        0
    }

    proof fn lemma_has_result(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> (t: Tensor) {
        lemma_single(ins, seq![w[0]]);
        lemma_by_row_lens();
        let t = repeat_slice_exact(w, ins)->0;
        assert(t.len() == w[3] * w[2]);
        assert forall|e: int| 0 <= e < t.len() implies stands_in(ins[0][0], #[trigger] t[e]) by {
            vstd::arithmetic::mul::lemma_mul_is_commutative(w[3] as int, w[2] as int);
            lemma_repeat_slice(w, ins, e as nat);
            assert(0 <= e % w[2] as int && e % (w[2] as int) < w[2]);
        }
        t
    }
}

/// The sampler gives `x` for the logits `l`, the settings `c` and the place `p`.
#[verifier::opaque]
spec fn may_give(n: nat, l: Tensor, c: Tensor, p: Tensor, x: int) -> bool {
    acceptable::<Sample>(seq![n], seq![seq![l], seq![c], seq![p]], seq![x as real])
}

/// There is a word that the settings allow.
proof fn lemma_may_give(n: nat, l: Tensor, c: Tensor, p: Tensor) -> (x: int)
    requires
        1 <= n <= MAX_VOCAB && l.len() == n && c.len() == SETTINGS_WORDS && p.len() == 1,
        forall|i: int|
            0 <= i < c.len() ==> #[trigger] c[i] >= 0real && c[i] == c[i].floor() as real,
    ensures
        -1 <= x < n && may_give(n, l, c, p, x),
{
    reveal(may_give);
    lemma_sample_has(n, l, c, p)
}

/// It is a whole word.
proof fn lemma_word_of(x: int)
    requires
        -1 <= x < 4194304,
    ensures
        whole_word(x as real),
{
    lemma_whole(x as real, x);
}

/// Three inputs of one member each, written out.
pub proof fn lemma_three(ins: Seq<Seq<Tensor>>, a: Tensor, b: Tensor, c: Tensor)
    requires
        ins.len() == 3 && ins[0].len() == 1 && ins[1].len() == 1 && ins[2].len() == 1,
        ins[0][0] == a && ins[1][0] == b && ins[2][0] == c,
    ensures
        ins == seq![seq![a], seq![b], seq![c]],
{
    assert(ins[0] =~= seq![a]);
    assert(ins[1] =~= seq![b]);
    assert(ins[2] =~= seq![c]);
    assert(ins =~= seq![ins[0], ins[1], ins[2]]);
}

impl HasResult for Sample {
    open spec fn takes(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
        &&& w.len() == 1 && 1 <= w[0] <= MAX_VOCAB
        &&& one_of_each(ins, seq![w[0], SETTINGS_WORDS as nat, 1])
        &&& forall|i: int|
            0 <= i < ins[1][0].len() ==> #[trigger] ins[1][0][i] >= 0real && ins[1][0][i]
                == ins[1][0][i].floor() as real
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        1
    }

    open spec fn from() -> int {
        0
    }

    proof fn lemma_has_result(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> (t: Tensor) {
        let (l, c, p) = (ins[0][0], ins[1][0], ins[2][0]);
        lemma_three(ins, l, c, p);
        assert(w =~= seq![w[0]]);
        let x = lemma_may_give(w[0], l, c, p);
        lemma_word_of(x);
        let t = seq![x as real];
        assert(acceptable::<Self>(w, ins, t)) by {
            reveal(may_give);
        }
        assert forall|e: int| 0 <= e < t.len() implies whole_word(#[trigger] t[e]) && t[e].floor()
            < w[0] by {
            assert(t[e] == x as real);
            lemma_whole(x as real, x);
        }
        t
    }
}

} // verus!
