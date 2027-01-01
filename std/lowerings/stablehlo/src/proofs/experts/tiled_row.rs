//! **A chip's experts of DeepSeek-V4 by the pinned kernel, and the shared expert's last product
//! added, are `coral/rounded-experts-and-product` of the row** (`lemma_adds_the_experts`): the
//! rule for the sum of the experts.
//!
//! What is believed of the kernel speaks of the row's rounding, a list of tiles and the experts of
//! the kernel's arrays, one by one ([`super::tiled_call`]). The contract's operator has the row as
//! it was, its choice, and the chip's own run of each array. `Handed` has both sides, and
//! `hands_over` what the lowering owes of them: that the row was rounded by the operator's rule,
//! that the list is in order and has the step's choices, and that the product is the operator's.
//!
//! The words of the contract are the first chip's; chip `c` has the experts from `c` times its
//! count behind them (`words_on`). The sum over the chips is the next node's.
//!
//! **Only the row asked for is looked at.** Other rows' choices have to be whole numbers, since
//! the list is made of all; that a dead row is in no tile is not said and not used.
#[cfg(verus_keep_ghost)]
use super::{
    score_shares::are_near, tile_calls::*, tile_choices::*, tile_list::*, tiled_alone::*,
    tiled_call::*, tiled_sum::*, tiled_value::*,
};
use crate::calls::PinnedCall;
use crate::emit::experts::tiles::TileSizes;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    means,
    num::{two, two_reals, HloNum},
    ops::*,
    RunStart,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    elements::same_numbers,
    exact_rows::{lemma_some_of, some_of},
    rounding::row::{lowers_within, row_fits},
    rows::{
        all_known, cell, flat_of, is_flat, is_known, is_row, lowers, lowers_at, real_of, row_of,
        tensor_of, tensors_at, tensors_of, OperandMeaning,
    },
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::{index::row, linalg::xmv, sum::sum_range};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    linear::{matmul_exact, Matmul},
    places::{by_row, lemma_each_is_one},
    examples::lemma_one_row,
};
#[cfg(verus_keep_ghost)]
use coral_op_quant::{
    experts::{expert_part, experts_fit, scales_ok, RoundedExperts},
    experts_and_product::{experts_and_product, row_product, ExpertsAndProduct},
    mx::{mx_row, mx_shaped, QuantMx},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_is_commutative, lemma_mul_nonnegative};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Both sides
/// What the program hands to the kernel and adds to what it gives, and what the contract's node is
/// given of the same.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct Handed {
    /// The kernel.
    pub call: PinnedCall,
    /// The contract's fifteen words, by the first chip.
    pub words: Seq<nat>,
    /// The sizes of the list.
    pub sizes: TileSizes,
    /// The rows as the contract has them, and each as the kernel gets it, rounded.
    pub rows: (HloMeaning, HloMeaning),
    /// The contract's choices, and the same as the list is made of them.
    pub ids: (HloMeaning, HloMeaning),
    /// Their shares, and the same in f32.
    pub shares: (HloMeaning, HloMeaning),
    /// The list: of each place the row, and of each tile its expert, its first place, its size.
    pub list: (HloMeaning, HloMeaning, HloMeaning, HloMeaning),
    /// Of each place the share.
    pub share: HloMeaning,
    /// The arrays, whole: the codes of gate and up, their scales, the codes of down, its scales.
    pub arrays: (HloMeaning, HloMeaning, HloMeaning, HloMeaning),
    /// What goes into the shared expert's last product, and its weight.
    pub inside: (HloMeaning, HloMeaning),
    /// That product.
    pub product: HloMeaning,
}

/// The bytes that the arrays have of one expert: codes of gate and up, their scales, codes of down,
/// its scales.
pub(crate) open spec fn bytes_of_one(p: int) -> nat {
    if p == 0 {
        8388608
    } else if p == 1 {
        524288
    } else if p == 2 {
        4194304
    } else {
        262144
    }
}

impl Handed {
    /// The array behind port `3 + p` of the contract's node.
    pub(crate) open spec fn array(self, p: int) -> HloMeaning {
        if p == 0 {
            self.arrays.0
        } else if p == 1 {
            self.arrays.1
        } else if p == 2 {
            self.arrays.2
        } else {
            self.arrays.3
        }
    }

    /// The bytes that the node is given of it: those of the layer's experts.
    pub(crate) open spec fn own_run(self, p: int) -> HloMeaning {
        some_of(
            self.array(p),
            (self.sizes.moved * bytes_of_one(p)) as nat,
            (self.sizes.count * bytes_of_one(p)) as nat,
        )
    }

    /// **The nine operands of the contract's node.**
    pub(crate) open spec fn given(self) -> Seq<OperandMeaning> {
        seq![
            OperandMeaning::Rows(self.rows.0),
            OperandMeaning::Rows(self.ids.0),
            OperandMeaning::Rows(self.shares.0),
            OperandMeaning::Flat(self.own_run(0)),
            OperandMeaning::Flat(self.own_run(1)),
            OperandMeaning::Flat(self.own_run(2)),
            OperandMeaning::Flat(self.own_run(3)),
            OperandMeaning::Rows(self.inside.0),
            OperandMeaning::Flat(self.inside.1),
        ]
    }

    /// **The ten operands of the kernel.**
    pub(crate) open spec fn operands(self) -> Seq<HloMeaning> {
        seq![
            self.rows.1,
            self.list.0,
            self.list.1,
            self.list.2,
            self.list.3,
            self.share,
            self.arrays.0,
            self.arrays.1,
            self.arrays.2,
            self.arrays.3,
        ]
    }

    /// What chip `c` hands to the kernel in one run.
    pub(crate) open spec fn on(self, w: RunStart, c: int) -> TiledCall {
        TiledCall { xs: means::all_in(self.operands(), w), chip: c }
    }

    /// The type of the result.
    pub(crate) open spec fn sums(self) -> Ty {
        Ty { element: Element::F32, shape: seq![self.sizes.rows, 4096u64] }
    }

    /// What the kernel gives.
    pub(crate) open spec fn made(self) -> HloMeaning {
        means::called(self.call.kernel(), self.operands(), 0, self.sums())
    }

    /// And the product added.
    pub(crate) open spec fn total(self) -> HloMeaning {
        means::binary(BinaryOperation::Add, self.made(), self.product, self.sums())
    }

    /// The contract's words on chip `c`: its experts begin behind those of the chips before it.
    pub(crate) open spec fn words_on(self, c: int) -> Seq<nat> {
        self.words.update(9, (self.words[9] + c * self.words[10]) as nat)
    }

    /// The words of the rounding, by the operator's.
    pub(crate) open spec fn rounding_words(self) -> Seq<nat> {
        seq![4096nat, 128nat, 8nat, self.words[7]]
    }

    /// The words of the product.
    pub(crate) open spec fn product_words(self) -> Seq<nat> {
        seq![1nat, 4096nat, self.words[14], 1nat]
    }

    /// **The words and the sizes are ones that the kernel computes by.**
    pub(crate) open spec fn fits(self) -> bool {
        let (w, s) = (self.words, self.sizes);
        &&& w.len() == 15 && words_fit(w.subrange(0, 14)) && 113 <= w[13] <= 128
        &&& w[1] == 6 && s.chosen == 6 && s.tile == 64 && 0 < s.rows && 0 < s.count
        &&& w[9] == s.first && w[10] == s.count && s.moved + s.count <= i32::MAX
    }

    /// The kernel takes these operands on every chip, its list is as long as the program's, and its
    /// arrays have the layer's experts.
    pub(crate) open spec fn is_called(self, w: RunStart, c: int) -> bool {
        let x = self.on(w, c);
        &&& is_tiled(self.call, x) && x.rows() == self.sizes.rows
        &&& x.tiles() == room_of(self.sizes).tiles
        &&& self.sizes.moved + self.sizes.count <= x.experts()
    }

    /// **What the lowering owes**, on `chips` chips.
    #[verifier::opaque]
    pub(crate) open spec fn hands_over(self, chips: int) -> bool {
        let s = self.sizes;
        &&& self.fits() && forall|w: RunStart, c: int|
            w.chips == chips && 0 <= c < chips ==> #[trigger] self.is_called(w, c)
        &&& lowers_within::<QuantMx>(
            self.rounding_words(),
            s.rows as int,
            seq![OperandMeaning::Rows(self.rows.0)],
            self.rows.1,
        )
        &&& are_near(self.ids.1, self.ids.0) && same_numbers(self.shares.1, self.shares.0)
        &&& makes_a_list(self.list, self.ids.1, s, chips)
        &&& lists_the_choices(self.list, self.share, (self.ids.1, self.shares.1), s, chips)
        &&& lowers::<Matmul>(
            self.product_words(),
            s.rows as int,
            seq![OperandMeaning::Rows(self.inside.0), OperandMeaning::Flat(self.inside.1)],
            self.product,
        )
    }

    /// **Of what runs and rows it is said**: runs over the exact numbers in which the kernel does
    /// what is believed of it; every row's choices whole numbers; and the row's own numbers ones
    /// that a float can have.
    pub(crate) open spec fn is_asked(self, w: RunStart, (c, i): (int, int)) -> bool {
        &&& w.exact && is_own(w.own) && kernel_adds_the_experts(w, self.call)
        &&& 0 <= c < w.chips && 0 <= i < self.sizes.rows
        &&& ids_are_whole(self.ids.1(w), c, self.sizes)
        &&& row_fits(tensors_of(self.given(), w, c, i))
    }

    /// The row asked for, as the sum over the tiles has it.
    pub(crate) open spec fn asked(self, w: RunStart, (c, i): (int, int)) -> AskedRow {
        AskedRow {
            words: self.words_on(c).subrange(0, 14),
            ins: tensors_of(self.given(), w, c, i).subrange(0, 7),
            ids: self.ids.1(w),
            shares: self.shares.1(w),
            r: i,
        }
    }
}

// ---------------------------------------------------------------- What the node is given
/// The tensors of the node's operands, each of which is one.
proof fn lemma_given(h: Handed, w: RunStart, (c, i): (int, int))
    requires
        all_known(h.given(), w, c, i),
    ensures
        ({
            let ins = tensors_of(h.given(), w, c, i);
            &&& ins.len() == 9
            &&& is_row(h.rows.0(w), c, i) && ins[0] == seq![row_of(h.rows.0(w), c, i)]
            &&& is_row(h.ids.0(w), c, i) && ins[1] == seq![row_of(h.ids.0(w), c, i)]
            &&& is_row(h.shares.0(w), c, i) && ins[2] == seq![row_of(h.shares.0(w), c, i)]
            &&& is_row(h.inside.0(w), c, i) && ins[7] == seq![row_of(h.inside.0(w), c, i)]
            &&& is_flat(h.inside.1(w), c) && ins[8] == seq![flat_of(h.inside.1(w), c)]
            &&& forall|p: int|
                0 <= p < 4 ==> is_flat(#[trigger] h.own_run(p)(w), c) && ins[3 + p] == seq![
                    flat_of(h.own_run(p)(w), c),
                ]
        }),
{
    let xs = h.given();
    reveal(all_known);
    reveal(tensors_at);
    reveal(tensor_of);
    assert forall|a: int| 0 <= a < 9 implies tensors_at(#[trigger] xs[a], w, c, i) is Some by {}
    assert(xs[0] == OperandMeaning::Rows(h.rows.0) && xs[1] == OperandMeaning::Rows(h.ids.0));
    assert(xs[2] == OperandMeaning::Rows(h.shares.0) && xs[7] == OperandMeaning::Rows(h.inside.0));
    assert(xs[8] == OperandMeaning::Flat(h.inside.1));
    assert forall|p: int| 0 <= p < 4 implies is_flat(#[trigger] h.own_run(p)(w), c) && tensors_of(
        xs,
        w,
        c,
        i,
    )[3 + p] == seq![flat_of(h.own_run(p)(w), c)] by {
        assert(xs[3 + p] == OperandMeaning::Flat(h.own_run(p)));
    }
}

/// **The operator's value** is the sum over the choices and the product.
proof fn lemma_operator(words: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        ExpertsAndProduct::exact(words, ins) is Some,
    ensures
        words.len() == 15 && ins.len() == 9,
        experts_fit(words.subrange(0, 14), ins.subrange(0, 7)),
        ins[7].len() == 1 && ins[8].len() == 1 && ins[7][0].len() == words[14],
        ins[8][0].len() == words[2] * words[14],
        ExpertsAndProduct::exact(words, ins)->0.len() == words[2],
        forall|e: int|
            0 <= e < words[2] ==> #[trigger] ExpertsAndProduct::exact(words, ins)->0[e]
                == sum_range(
                |j: int| expert_part(words.subrange(0, 14), ins.subrange(0, 7), j, e),
                0,
                words[1] as int,
            ) + xmv(ins[8][0], words[2], words[14], ins[7][0])[e],
{
    reveal(experts_and_product);
    let (w, a, b) = (words.subrange(0, 14), ins.subrange(0, 7), ins.subrange(7, 9));
    assert(RoundedExperts::exact(w, a) is Some && row_product(words[2], words[14], b) is Some);
    assert(b[0] == ins[7] && b[1] == ins[8]);
    assert(w[2] == words[2] && w[1] == words[1]);
}

// ---------------------------------------------------------------- The weights
/// What an expert has of each of the kernel's arrays.
proof fn lemma_array_sizes(h: Handed, w: RunStart, c: int, p: int)
    requires
        h.is_called(w, c) && 0 <= p < 4,
    ensures
        ({
            let v = h.on(w, c).xs[6 + p];
            &&& v == h.array(p)(w) && v.ty.element is U8 && v.ty.shape.len() > 0
            &&& v.ty.shape[0] == h.on(w, c).experts() && volume(v.ty.shape.skip(1)) == bytes_of_one(
                p,
            )
            &&& volume(v.ty.shape) == v.ty.shape[0] * bytes_of_one(p)
        }),
{
    let (x, v) = (h.on(w, c), h.on(w, c).xs[6 + p]);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(x.xs.len(), |i: int| of(x.xs[i].ty.shape));
    let elements = Seq::new(x.xs.len(), |i: int| x.xs[i].ty.element);
    reveal(is_tiled);
    assert(shapes[6 + p] == of(v.ty.shape) && elements[6 + p] == v.ty.element);
    let s = v.ty.shape;
    assert(s.len() == of(s).len());
    assert forall|d: int| 0 <= d < s.len() implies s[d] as int == #[trigger] of(s)[d] by {}
    let n = s[0];
    if p == 0 {
        assert(s =~= seq![n, 2u64, 2048u64, 2048u64]);
        assert(s.skip(1) =~= seq![2u64, 2048u64, 2048u64]);
        lemma_four(n, 2048);
        lemma_same_factor(n as int, bytes_of_one(p) as int, 8388608);
    } else if p == 1 {
        assert(s =~= seq![n, 2u64, 2048u64, 128u64]);
        assert(s.skip(1) =~= seq![2u64, 2048u64, 128u64]);
        lemma_four(n, 128);
        lemma_same_factor(n as int, bytes_of_one(p) as int, 524288);
    } else if p == 2 {
        assert(s =~= seq![n, 4096u64, 1024u64]);
        assert(s.skip(1) =~= seq![4096u64, 1024u64]);
        lemma_three(n, 1024);
        lemma_same_factor(n as int, bytes_of_one(p) as int, 4194304);
    } else {
        assert(s =~= seq![n, 4096u64, 64u64]);
        assert(s.skip(1) =~= seq![4096u64, 64u64]);
        lemma_three(n, 64);
        lemma_same_factor(n as int, bytes_of_one(p) as int, 262144);
    }
}

/// A product by a number that has another name.
proof fn lemma_same_factor(a: int, b: int, c: int)
    requires
        b == c,
    ensures
        a * b == a * c,
{
}

/// One dimension more, of `l`.
proof fn lemma_one_more_dimension(s: Seq<u64>, l: u64)
    ensures
        volume(s.push(l)) == volume(s) * l,
{
    assert(s.push(l).drop_last() =~= s && s.push(l).last() == l);
}

/// The numbers of gate and up, or of their scales.
proof fn lemma_four(n: u64, last: u64)
    ensures
        volume(seq![2u64, 2048u64, last]) == 4096 * last,
        volume(seq![n, 2u64, 2048u64, last]) == (n * 4096) * last,
{
    let none = Seq::<u64>::empty();
    assert(volume(none) == 1);
    lemma_one_more_dimension(none, 2);
    lemma_one_more_dimension(none.push(2), 2048);
    lemma_one_more_dimension(none.push(2).push(2048), last);
    assert(volume(none.push(2).push(2048)) == 4096);
    assert(none.push(2).push(2048).push(last) =~= seq![2u64, 2048u64, last]);
    let all = none.push(n);
    lemma_one_more_dimension(none, n);
    lemma_mul_basics(n as int);
    lemma_one_more_dimension(all, 2);
    lemma_one_more_dimension(all.push(2), 2048);
    lemma_one_more_dimension(all.push(2).push(2048), last);
    assert(volume(all.push(2).push(2048)) == n * 4096);
    assert(all.push(2).push(2048).push(last) =~= seq![n, 2u64, 2048u64, last]);
}

/// Those of down, or of its scales.
proof fn lemma_three(n: u64, last: u64)
    ensures
        volume(seq![4096u64, last]) == 4096 * last,
        volume(seq![n, 4096u64, last]) == (n * 4096) * last,
{
    let none = Seq::<u64>::empty();
    assert(volume(none) == 1);
    lemma_one_more_dimension(none, 4096);
    lemma_one_more_dimension(none.push(4096), last);
    assert(volume(none.push(4096)) == 4096);
    assert(none.push(4096).push(last) =~= seq![4096u64, last]);
    let all = none.push(n);
    lemma_one_more_dimension(none, n);
    lemma_mul_basics(n as int);
    lemma_one_more_dimension(all, 4096);
    lemma_one_more_dimension(all.push(4096), last);
    assert(volume(all.push(4096)) == n * 4096);
    assert(all.push(4096).push(last) =~= seq![n, 4096u64, last]);
}

/// **The node's bytes of an array have those of each of the chip's experts**, behind one another.
proof fn lemma_own_bytes(h: Handed, w: RunStart, c: int, (p, q): (int, int))
    requires
        h.fits() && h.is_called(w, c) && 0 <= p < 4 && 0 <= q < h.sizes.count,
        is_flat(h.own_run(p)(w), c),
    ensures
        ({
            let x = h.on(w, c);
            let own = x.bytes(6 + p, h.sizes.moved + q);
            &&& is_flat(x.xs[6 + p], c) && own.len() == bytes_of_one(p)
            &&& has_part(flat_of(h.own_run(p)(w), c), own, q)
        }),
{
    let (x, s, n) = (h.on(w, c), h.sizes, bytes_of_one(p));
    lemma_array_sizes(h, w, c, p);
    let (first, many) = ((s.moved * n) as nat, (s.count * n) as nat);
    assert(0 < many <= u64::MAX && first + many <= x.experts() * n);
    lemma_some_of(h.array(p), (first, many), w, c);
    let part = flat_of(h.own_run(p)(w), c);
    lemma_has_part(x, 6 + p, (s.moved as int, s.count as int), part, q);
}

/// The scales of one expert are ones that the operator takes, if all are.
proof fn lemma_own_scales(whole: Tensor, own: Tensor, q: int, shift: nat)
    requires
        scales_ok(whole, 0, shift) && has_part(whole, own, q),
    ensures
        scales_ok(own, 0, shift),
{
    reveal(scales_ok);
    reveal(has_part);
    assert forall|b: int| 0 <= b < own.len() implies #[trigger] own[b] == whole[q * own.len()
        + b] by {}
}

/// What the node has of an expert by port `3 + p`, and the kernel by its operand `6 + p`.
proof fn lemma_of_array(h: Handed, w: RunStart, (c, i): (int, int), (p, q): (int, int))
    requires
        h.fits() && h.is_called(w, c) && 0 <= p < 4 && 0 <= q < h.sizes.count,
        all_known(h.given(), w, c, i),
    ensures
        ({
            let (x, at) = (h.on(w, c), h.sizes.moved + q);
            let (v, own) = (x.xs[6 + p], x.bytes(6 + p, at));
            &&& 0 < v.ty.shape.len() && 0 <= at < v.ty.shape[0] && v.ty.element is U8
            &&& is_flat(v, x.chip) && own.len() == bytes_of_one(p)
            &&& has_part(tensors_of(h.given(), w, c, i)[3 + p][0], own, q)
        }),
{
    lemma_given(h, w, (c, i));
    assert(is_flat(h.own_run(p)(w), c));
    lemma_array_sizes(h, w, c, p);
    lemma_own_bytes(h, w, c, (p, q));
}

/// **Each of the chip's experts stands in the node's weights, and is right for the kernel.**
proof fn lemma_expert(h: Handed, w: RunStart, (c, i): (int, int), q: int)
    requires
        h.fits() && h.is_called(w, c) && 0 <= q < h.sizes.count,
        all_known(h.given(), w, c, i),
        scales_ok(tensors_of(h.given(), w, c, i)[4][0], 0, h.words[13]),
        scales_ok(tensors_of(h.given(), w, c, i)[6][0], 0, h.words[13]),
    ensures
        ({
            let x = h.on(w, c);
            &&& has_expert_at(h.asked(w, (c, i)).ins, x, (h.sizes.moved as int, q))
            &&& x.weights_right(h.sizes.moved + q, h.words[13])
        }),
{
    let (x, at) = (h.on(w, c), h.sizes.moved + q);
    let (ins, a) = (tensors_of(h.given(), w, c, i), h.asked(w, (c, i)));
    lemma_given(h, w, (c, i));
    lemma_of_array(h, w, (c, i), (0, q));
    lemma_of_array(h, w, (c, i), (1, q));
    lemma_of_array(h, w, (c, i), (2, q));
    lemma_of_array(h, w, (c, i), (3, q));
    assert(a.ins[3] == ins[3] && a.ins[4] == ins[4] && a.ins[5] == ins[5] && a.ins[6] == ins[6]);
    lemma_own_scales(ins[4][0], x.bytes(7, at), q, h.words[13]);
    lemma_own_scales(ins[6][0], x.bytes(9, at), q, h.words[13]);
    lemma_weights_are_right(x, at, h.words[13]);
}

// ---------------------------------------------------------------- The row
/// **The kernel gets the row as the operator rounds it.**
proof fn lemma_rounded(h: Handed, w: RunStart, (c, i): (int, int), chips: int)
    requires
        h.hands_over(chips) && h.is_asked(w, (c, i)) && w.chips == chips,
        all_known(h.given(), w, c, i) && h.rows.0(w).ty.shape[1] == width(),
    ensures
        ({
            let u = row_of(h.rows.0(w), c, i);
            &&& u.len() == width()
            &&& forall|e: int|
                0 <= e < width() ==> #[trigger] h.on(w, c).at2(0, i, e) == HloNum::Real(
                    mx_row(u, 128, 8, h.words[7])[e],
                )
        }),
{
    let (xs, u) = (seq![OperandMeaning::Rows(h.rows.0)], row_of(h.rows.0(w), c, i));
    lemma_given(h, w, (c, i));
    assert(u.len() == width()) by {
        reveal(row_of);
    }
    assert(all_known(xs, w, c, i) && tensors_of(xs, w, c, i) =~= seq![seq![u]]) by {
        reveal(all_known);
        reveal(tensors_at);
        reveal(tensor_of);
        assert(xs[0] == OperandMeaning::Rows(h.rows.0));
    }
    let (words, v) = (h.rounding_words(), h.rows.1(w));
    assert(lowers_at::<QuantMx>(words, xs, h.rows.1, w, c, i)) by {
        reveal(Handed::hands_over);
        reveal(lowers_within);
        assert(tensors_of(h.given(), w, c, i)[0] == seq![u]);
    }
    assert(QuantMx::exact(words, seq![seq![u]]) == Some(mx_row(u, 128, 8, h.words[7]))) by {
        reveal(mx_shaped);
    }
    assert(is_row(v, c, i) && row_of(v, c, i) == mx_row(u, 128, 8, h.words[7])) by {
        reveal(lowers_at);
    }
    assert(h.on(w, c).xs[0] == v);
    assert(v.ty.element is Bf16 && v.ty.shape.len() == 2 && v.ty.shape[1] == width()) by {
        lemma_first_type(h, w, c, chips);
    }
    reveal(is_row);
    reveal(row_of);
    assert forall|e: int| 0 <= e < width() implies #[trigger] h.on(w, c).at2(0, i, e)
        == HloNum::Real(mx_row(u, 128, 8, h.words[7])[e]) by {
        assert(cell(v, c, i, e) == h.on(w, c).at2(0, i, e));
        assert(is_known(Element::Bf16, cell(v, c, i, e)));
        assert(row_of(v, c, i)[e] == real_of(cell(v, c, i, e)));
    }
}

/// The type of the rows that the kernel gets.
proof fn lemma_first_type(h: Handed, w: RunStart, c: int, chips: int)
    requires
        h.hands_over(chips) && w.chips == chips && 0 <= c < chips,
    ensures
        ({
            let t = h.rows.1(w).ty;
            &&& t.element is Bf16 && t.shape.len() == 2 && t.shape[1] == width()
            &&& t.shape[0] == h.sizes.rows
        }),
{
    let x = h.on(w, c);
    assert(h.is_called(w, c)) by {
        reveal(Handed::hands_over);
    }
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(x.xs.len(), |i: int| of(x.xs[i].ty.shape));
    let elements = Seq::new(x.xs.len(), |i: int| x.xs[i].ty.element);
    reveal(is_tiled);
    assert(x.xs[0] == h.rows.1(w));
    assert(shapes[0] == of(x.xs[0].ty.shape) && elements[0] == x.xs[0].ty.element);
    assert(shapes[0].len() == 2 && shapes[0][1] == width());
    assert(of(x.xs[0].ty.shape)[1] == x.xs[0].ty.shape[1]);
}

/// **The row's choices and shares are those that the list was made of.**
proof fn lemma_choices_given(h: Handed, w: RunStart, (c, i): (int, int), chips: int)
    requires
        h.hands_over(chips) && h.is_asked(w, (c, i)) && w.chips == chips,
        all_known(h.given(), w, c, i),
        h.ids.0(w).ty.shape[1] == 6 && h.shares.0(w).ty.shape[1] == 6,
        !float_format(h.ids.0(w).ty.element),
    ensures
        ({
            let a = h.asked(w, (c, i));
            &&& forall|j: int| 0 <= j < 6 ==> (#[trigger] cell(a.ids, c, i, j)) is Int
            &&& forall|j: int|
                0 <= j < 6 ==> #[trigger] a.ins[1][0][j] == real_of(cell(a.ids, c, i, j))
            &&& forall|j: int|
                0 <= j < 6 ==> #[trigger] a.ins[2][0][j] == real_of(cell(a.shares, c, i, j))
            &&& forall|j: int| 0 <= j < 6 ==> #[trigger] cell(a.shares, c, i, j) is Real
        }),
{
    let a = h.asked(w, (c, i));
    let (ids, shares) = (h.ids.0(w), h.shares.0(w));
    lemma_given(h, w, (c, i));
    assert(a.ins[1] == seq![row_of(ids, c, i)] && a.ins[2] == seq![row_of(shares, c, i)]);
    assert(h.sizes.chosen == 6 && are_near(h.ids.1, h.ids.0) && same_numbers(
        h.shares.1,
        h.shares.0,
    )) by {
        reveal(Handed::hands_over);
    }
    reveal(is_row);
    reveal(row_of);
    assert forall|j: int| 0 <= j < 6 implies (#[trigger] cell(a.ids, c, i, j)) is Int
        && a.ins[1][0][j] == real_of(cell(a.ids, c, i, j)) by {
        assert(is_known(ids.ty.element, cell(ids, c, i, j)));
        assert(cell(a.ids, c, i, j) is Int) by {
            reveal(ids_are_whole);
        }
        assert(cell(a.ids, c, i, j) == cell(ids, c, i, j)) by {
            reveal(are_near);
        }
    }
    assert forall|j: int| 0 <= j < 6 implies #[trigger] a.ins[1][0][j] == real_of(
        cell(a.ids, c, i, j),
    ) by {
        assert(cell(a.ids, c, i, j) is Int);
    }
    assert forall|j: int| 0 <= j < 6 implies cell(a.shares, c, i, j) is Real && real_of(
        #[trigger] cell(a.shares, c, i, j),
    ) == a.ins[2][0][j] by {
        assert(is_known(shares.ty.element, cell(shares, c, i, j)));
        reveal(same_numbers);
        assert((h.shares.1(w).at)(c, seq![i, j]) == HloNum::Real(
            real_of((shares.at)(c, seq![i, j])),
        ));
    }
    assert forall|j: int| 0 <= j < 6 implies #[trigger] a.ins[2][0][j] == real_of(
        cell(a.shares, c, i, j),
    ) by {
        assert(cell(a.shares, c, i, j) is Real);
    }
}

// ---------------------------------------------------------------- The sum
/// What the node's value asks of the lengths of its operands.
proof fn lemma_lengths(h: Handed, w: RunStart, (c, i): (int, int))
    requires
        h.fits() && 0 <= c && all_known(h.given(), w, c, i),
        ExpertsAndProduct::exact(h.words_on(c), tensors_of(h.given(), w, c, i)) is Some,
    ensures
        ({
            let (a, ins) = (h.asked(w, (c, i)), tensors_of(h.given(), w, c, i));
            &&& words_fit(a.words) && a.words[1] == 6 && a.words[10] == h.sizes.count
            &&& a.words[9] == h.sizes.first + c * h.sizes.count && a.words[13] == h.words[13]
            &&& a.words[7] == h.words[7]
            &&& h.rows.0(w).ty.shape[1] == width() && h.ids.0(w).ty.shape[1] == 6
            &&& h.shares.0(w).ty.shape[1] == 6
            &&& scales_ok(ins[4][0], 0, h.words[13]) && scales_ok(ins[6][0], 0, h.words[13])
            &&& h.words_on(c)[2] == 4096 && h.words_on(c)[1] == 6 && h.words_on(c)[14]
                == h.words[14]
        }),
{
    let (words, ins) = (h.words_on(c), tensors_of(h.given(), w, c, i));
    let (a, first) = (h.asked(w, (c, i)), h.words.subrange(0, 14));
    lemma_given(h, w, (c, i));
    lemma_operator(words, ins);
    assert(0 <= c * h.words[10]) by {
        lemma_mul_nonnegative(c, h.words[10] as int);
    }
    assert forall|k: int| 0 <= k < 14 && k != 9 implies #[trigger] a.words[k] == first[k] by {
        assert(a.words[k] == words[k] && words[k] == h.words[k]);
    }
    assert(a.words[9] == words[9]);
    assert(a.ins[0] == ins[0] && a.ins[1] == ins[1] && a.ins[2] == ins[2] && a.ins[4] == ins[4]
        && a.ins[6] == ins[6]);
    assert(a.ins[0][0].len() == 4096 && a.ins[1][0].len() == 6 && a.ins[2][0].len() == 6
        && scales_ok(a.ins[4][0], 0, a.words[13]) && scales_ok(a.ins[6][0], 0, a.words[13])) by {
        reveal(experts_fit);
    }
    reveal(row_of);
}

/// The list is in order, and has the step's choices.
proof fn lemma_list_there(h: Handed, w: RunStart, c: int, chips: int)
    requires
        h.hands_over(chips) && w.exact && is_own(w.own) && w.chips == chips && 0 <= c < chips,
        ids_are_whole(h.ids.1(w), c, h.sizes),
    ensures
        ({
            let (x, s, given) = (h.on(w, c), h.sizes, (h.ids.1(w), h.shares.1(w)));
            &&& list_in_order(list_of(x), room_of(s))
            &&& has_the_choices(list_of(x), x.xs[5], given, s)
            &&& places_have_choices(list_of(x), x.xs[5], given, s)
        }),
{
    let (x, s) = (h.on(w, c), h.sizes);
    let (order, expert, begin, size) = h.list;
    let t = TileList {
        order: order(w),
        expert: expert(w),
        begin: begin(w),
        size: size(w),
        chip: c,
    };
    assert(x.xs[1] == order(w) && x.xs[2] == expert(w) && x.xs[3] == begin(w) && x.xs[4] == size(w)
        && x.xs[5] == (h.share)(w));
    assert(list_of(x) == t);
    assert(makes_a_list((order, expert, begin, size), h.ids.1, s, chips) && lists_the_choices(
        (order, expert, begin, size),
        h.share,
        (h.ids.1, h.shares.1),
        s,
        chips,
    )) by {
        reveal(Handed::hands_over);
    }
    assert(list_in_order(t, room_of(s))) by {
        reveal(makes_a_list);
    }
    // The promise has the ids as the first of two, and its trigger with them.
    let given = (h.ids.1, h.shares.1);
    assert(ids_are_whole(given.0(w), c, s) && given.1(w) == h.shares.1(w));
    assert(has_the_choices(t, (h.share)(w), (h.ids.1(w), h.shares.1(w)), s) && places_have_choices(
        t,
        (h.share)(w),
        (h.ids.1(w), h.shares.1(w)),
        s,
    )) by {
        reveal(lists_the_choices);
    }
}

/// **What the kernel gives of the row is the operator's sum over its experts.**
proof fn lemma_experts_part(h: Handed, w: RunStart, (c, i): (int, int), (chips, e): (int, int))
    requires
        h.hands_over(chips) && h.is_asked(w, (c, i)) && w.chips == chips && 0 <= e < width(),
        all_known(h.given(), w, c, i) && !float_format(h.ids.0(w).ty.element),
        ExpertsAndProduct::exact(h.words_on(c), tensors_of(h.given(), w, c, i)) is Some,
    ensures
        ({
            let a = h.asked(w, (c, i));
            (h.made()(w).at)(c, seq![i, e]) == HloNum::Real(
                sum_range(|j: int| expert_part(a.words, a.ins, j, e), 0, 6),
            )
        }),
{
    let (x, a, s) = (h.on(w, c), h.asked(w, (c, i)), h.sizes);
    assert(h.fits() && h.is_called(w, c)) by {
        reveal(Handed::hands_over);
    }
    lemma_given(h, w, (c, i));
    lemma_lengths(h, w, (c, i));
    lemma_rounded(h, w, (c, i), chips);
    lemma_choices_given(h, w, (c, i), chips);
    assert forall|q: int| 0 <= q < s.count implies #[trigger] has_expert_at(
        a.ins,
        x,
        (s.moved as int, q),
    ) && x.weights_right(s.moved + q, a.words[13]) by {
        lemma_expert(h, w, (c, i), q);
    }
    assert forall|q: int| 0 <= q < s.count implies #[trigger] x.weights_right(
        s.moved + q,
        a.words[13],
    ) by {
        assert(has_expert_at(a.ins, x, (s.moved as int, q)));
    }
    assert(a.ins[0][0] == row_of(h.rows.0(w), c, i));
    assert(a.is_given(x, s)) by {
        reveal(AskedRow::is_given);
    }
    assert(row_is_known(x, a, s));
    lemma_list_there(h, w, c, chips);
    assert(x.places() == 6 * x.rows()) by {
        reveal(is_tiled);
    }
    lemma_kernel_row(w, h.call, x, a, (s, room_of(s)), e);
    assert(a.parts(e) == (|j: int| expert_part(a.words, a.ins, j, e)));
}

/// **The product is the operator's own.**
proof fn lemma_product_part(h: Handed, w: RunStart, (c, i): (int, int), chips: int)
    requires
        h.hands_over(chips) && h.is_asked(w, (c, i)) && w.chips == chips,
        all_known(h.given(), w, c, i) && (h.product)(w).ty == h.sums(),
        ExpertsAndProduct::exact(h.words_on(c), tensors_of(h.given(), w, c, i)) is Some,
    ensures
        ({
            let ins = tensors_of(h.given(), w, c, i);
            forall|e: int|
                0 <= e < width() ==> #[trigger] cell((h.product)(w), c, i, e) == HloNum::Real(
                    xmv(ins[8][0], 4096, h.words[14], ins[7][0])[e],
                )
        }),
{
    let (ins, of) = (tensors_of(h.given(), w, c, i), h.words[14]);
    let (x, m) = (row_of(h.inside.0(w), c, i), flat_of(h.inside.1(w), c));
    let xs = seq![OperandMeaning::Rows(h.inside.0), OperandMeaning::Flat(h.inside.1)];
    assert(h.fits()) by {
        reveal(Handed::hands_over);
    }
    lemma_given(h, w, (c, i));
    lemma_lengths(h, w, (c, i));
    lemma_operator(h.words_on(c), ins);
    assert(all_known(xs, w, c, i) && tensors_of(xs, w, c, i) =~= seq![seq![x], seq![m]]) by {
        reveal(all_known);
        reveal(tensors_at);
        reveal(tensor_of);
        assert(xs[0] == OperandMeaning::Rows(h.inside.0) && xs[1] == OperandMeaning::Flat(
            h.inside.1,
        ));
    }
    let words = h.product_words();
    assert(lowers_at::<Matmul>(words, xs, h.product, w, c, i)) by {
        reveal(Handed::hands_over);
        reveal(lowers);
    }
    lemma_one_row_product(words, x, m, of);
    let v = (h.product)(w);
    assert(is_row(v, c, i) && row_of(v, c, i) == xmv(m, 4096, of, x)) by {
        reveal(lowers_at);
    }
    reveal(is_row);
    reveal(row_of);
    assert forall|e: int| 0 <= e < width() implies #[trigger] cell(v, c, i, e) == HloNum::Real(
        xmv(ins[8][0], 4096, of, ins[7][0])[e],
    ) by {
        assert(is_known(Element::F32, cell(v, c, i, e)));
        assert(row_of(v, c, i)[e] == real_of(cell(v, c, i, e)));
    }
}

/// A product of one place a row is the matrix times the row.
proof fn lemma_one_row_product(words: Seq<nat>, x: Tensor, m: Tensor, of: nat)
    requires
        words == seq![1nat, 4096nat, of, 1nat] && x.len() == of && m.len() == 4096 * of,
    ensures
        Matmul::exact(words, seq![seq![x], seq![m]]) == Some(xmv(m, 4096, of, x)),
{
    let ins = seq![seq![x], seq![m]];
    let (places, out) = (words[0], words[1]);
    assert(places == 1 && out == 4096 && words[2] == of);
    lemma_mul_basics(of as int);
    lemma_mul_is_commutative(places as int, of as int);
    lemma_same_factor(of as int, places as int, 1);
    lemma_mul_is_commutative(out as int, of as int);
    lemma_same_factor(of as int, out as int, 4096);
    assert(ins[0].len() == 1 && ins[1].len() == 1 && ins[0][0] == x && ins[1][0] == m);
    lemma_each_is_one(ins, 2);
    let inner = words[2];
    let f = |p: nat| xmv(ins[1][0], out, inner, row(ins[0][0], inner, p));
    assert(matmul_exact(words, ins) == Some(by_row(places, out, f)));
    assert(row(x, of, 0) =~= x) by {
        reveal(row);
    }
    assert(f(0) == xmv(m, 4096, of, x));
    assert(f(0).len() == out) by {
        reveal(xmv);
    }
    lemma_one_row(out, f);
}

/// **The rule for the sum: what the program has of the row is the contract's operator**, in a run
/// and for a row of which it is asked.
pub(crate) proof fn lemma_adds_the_experts(
    h: Handed,
    value: HloMeaning,
    w: RunStart,
    (c, i): (int, int),
    chips: int,
)
    requires
        h.hands_over(chips) && h.is_asked(w, (c, i)) && w.chips == chips,
        (h.product)(w).ty == h.sums() && !float_format(h.ids.0(w).ty.element),
        same_numbers(value, h.total()) && float_format(value(w).ty.element),
        value(w).ty.shape == h.sums().shape,
    ensures
        lowers_at::<ExpertsAndProduct>(h.words_on(c), h.given(), value, w, c, i),
{
    let (words, ins, v) = (h.words_on(c), tensors_of(h.given(), w, c, i), value(w));
    reveal(lowers_at);
    if all_known(h.given(), w, c, i) && ExpertsAndProduct::exact(words, ins) is Some {
        let (a, t) = (h.asked(w, (c, i)), ExpertsAndProduct::exact(words, ins)->0);
        assert(h.fits()) by {
            reveal(Handed::hands_over);
        }
        lemma_operator(words, ins);
        lemma_lengths(h, w, (c, i));
        lemma_product_part(h, w, (c, i), chips);
        assert forall|e: int| 0 <= e < 4096 implies #[trigger] cell(v, c, i, e) == HloNum::Real(
            t[e],
        ) by {
            lemma_experts_part(h, w, (c, i), (chips, e));
            assert(cell((h.product)(w), c, i, e) is Real);
            lemma_added(h, w, (c, i), e);
            reveal(same_numbers);
            assert((value(w).at)(c, seq![i, e]) == HloNum::Real(
                real_of((h.total()(w).at)(c, seq![i, e])),
            ));
        }
        reveal(is_row);
        reveal(row_of);
        assert(row_of(v, c, i) =~= t);
    }
}

/// The two added, number by number.
proof fn lemma_added(h: Handed, w: RunStart, (c, i): (int, int), e: int)
    requires
        w.exact && (h.made()(w).at)(c, seq![i, e]) is Real && ((h.product)(w).at)(
            c,
            seq![i, e],
        ) is Real,
    ensures
        (h.total()(w).at)(c, seq![i, e]) == HloNum::Real(
            (h.made()(w).at)(c, seq![i, e])->Real_0 + ((h.product)(w).at)(c, seq![i, e])->Real_0,
        ),
        h.total()(w).ty == h.sums(),
{
    reveal(two);
    reveal(two_reals);
}

} // verus!
