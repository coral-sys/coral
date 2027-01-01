//! **From a sum with the shared expert to the contract's nodes.** Beside the routed sum
//! ([`super::nodes`]) the contract has the shared expert as nodes of its own: on each chip the row
//! times one line of weights, two products, the gate and the product back; then these joined over
//! the chips, the first chip's score as the gate of all, and one sum of both. The program takes all
//! of that as one sum (`routes_with` in [`super::shared`]). Here each node between has the value
//! that the contract asks of it, and the last one is the program's (`lemma_adds_at`).
//!
//! The gate that the program weighs by is the first chip's on every chip (`gates_as_first`).
#[cfg(verus_keep_ghost)]
use super::contract::{alone, lemma_cut_place, weighed};
#[cfg(verus_keep_ghost)]
use super::gate::{is_shared_gate, score_of};
#[cfg(verus_keep_ghost)]
use super::nodes::same_row;
use super::nodes::RoutedGroup;
#[cfg(verus_keep_ghost)]
use super::routed::{all_parts, chip_part};
#[cfg(verus_keep_ghost)]
use super::shared::{one_each, one_gate, routes_with, routes_with_at, shared_sum};
#[cfg(verus_keep_ghost)]
use super::ExpertMatrixSizes;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{elements::*, exact_rows::*, given_bits::numbers_given, joins::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::{lemma_digits, lemma_real_mul_comm, lemma_row, row},
    linalg::{lemma_xmv, xmv, xwsum},
    sum::{lemma_sum_range_ext, sum_range},
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    activation::{gated_silu_exact, GatedSilu},
    copy::{columns_of, concat_exact, slice_exact, width_upto, Concat, Slice},
    experts::sum::{expert_sum_exact, ExpertSum},
    gate::{gated_sigmoid_exact, GatedSigmoid},
    linear::{add_exact, added, matmul_exact, Add, Matmul},
    places::{lemma_by_row_at, lemma_by_row_len, lemma_by_row_lens, lemma_each_is_one},
    recurrent::delta::sigmoid,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_basic_div,
    mul::{
        lemma_mul_basics, lemma_mul_is_associative, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One gate for all chips
/// **On each of `chips` chips row `r` of `gate` is the sigmoid of the first chip's score**, which
/// is `x[r]` times `share`, where that chip knows both.
#[verifier::opaque]
pub(crate) open spec fn gates_as_first(
    gate: HloMeaning,
    x: HloMeaning,
    share: HloMeaning,
    (chips, rows): (int, int),
) -> bool {
    forall|w: RunStart, c: int, r: int|
        w.exact && w.chips == chips && 0 <= c < chips && 0 <= r < rows && is_row(x(w), 0, r)
            && is_flat(share(w), 0) ==> #[trigger] cell(gate(w), c, r, 0) == HloNum::Real(
            sigmoid(score_of(row_of(x(w), 0, r), flat_of(share(w), 0))),
        )
}

/// What the first chip gives to all of its own gate is that.
pub(crate) proof fn lemma_gates_as_first(
    (gate, own): (HloMeaning, HloMeaning),
    (x, share): (HloMeaning, HloMeaning),
    (chips, rows): (int, u64),
)
    requires
        is_shared_gate(own, x, share) && numbers_given(gate, own, chips),
        typed_as(own, one_each(rows, Element::F32)),
    ensures
        gates_as_first(gate, x, share, (chips, rows as int)),
{
    reveal(gates_as_first);
    assert forall|w: RunStart, c: int, r: int|
        w.exact && w.chips == chips && 0 <= c < chips && 0 <= r < rows && is_row(x(w), 0, r)
            && is_flat(share(w), 0) implies #[trigger] cell(gate(w), c, r, 0) == HloNum::Real(
        sigmoid(score_of(row_of(x(w), 0, r), flat_of(share(w), 0))),
    ) by {
        assert(cell(own(w), 0, r, 0) is Real) by {
            reveal(is_shared_gate);
        }
        assert(cell(gate(w), c, r, 0) == cell(own(w), 0, r, 0)) by {
            reveal(numbers_given);
            reveal(typed_as);
            assert(inside(own(w).ty.shape, seq![r, 0int])) by {
                reveal(inside);
            }
        }
        reveal(is_shared_gate);
    }
}

// ---------------------------------------------------------------- One product
/// Number `q` of a row through a matrix.
proof fn lemma_through_at((out, inner, format): (nat, nat, nat), x: Tensor, m: Tensor, q: nat)
    requires
        matmul_exact(seq![1, out, inner, format], alone(seq![x, m])) is Some,
        q < out,
    ensures
        x.len() == inner && m.len() == out * inner,
        matmul_exact(seq![1, out, inner, format], alone(seq![x, m]))->0.len() == out,
        matmul_exact(seq![1, out, inner, format], alone(seq![x, m]))->0[q as int] == sum_range(
            |k: int| m[q * inner + k] * x[k],
            0,
            inner as int,
        ),
{
    let ins = alone(seq![x, m]);
    assert(ins[0] == seq![x] && ins[1] == seq![m]);
    let f = |p: nat| xmv(ins[1][0], out, inner, row(ins[0][0], inner, p));
    lemma_mul_basics(inner as int);
    assert(row(x, inner, 0) =~= x) by {
        lemma_row(x, 1, inner, 0);
    }
    lemma_by_row_len(1, out, f);
    lemma_by_row_at(1, out, f, 0, q);
    lemma_xmv(m, out, inner, x, q);
}

// ---------------------------------------------------------------- The nodes
/// A sum with the shared expert as the contract has it.
pub ghost struct GatedGroup {
    /// The routed sum in it.
    pub routed: RoutedGroup,
    /// The experts of the arrays, one of them the shared one, which stands last.
    pub count: nat,
    /// The line of weights of its gate.
    pub share: HloMeaning,
}

impl GatedGroup {
    /// The numbers of one of an expert's matrices.
    pub(crate) open spec fn half(self) -> nat {
        self.routed.z.half()
    }

    /// Where the shared expert's gate matrix begins in the first array, or its up matrix.
    pub(crate) open spec fn at(self, up: bool) -> nat {
        ((self.count - 1) * (self.half() * 2) + (if up {
            self.half() as int
        } else {
            0
        })) as nat
    }

    /// Where its down matrix begins in the second.
    pub(crate) open spec fn at_down(self) -> nat {
        ((self.count - 1) * self.half()) as nat
    }

    /// They are where they are said to be: none of the products is below 0.
    proof fn lemma_places(self)
        requires
            0 < self.count,
        ensures
            forall|up: bool| #[trigger]
                self.at(up) == (self.count - 1) * (self.half() * 2) + (if up {
                    self.half() as int
                } else {
                    0
                }),
            self.at_down() == (self.count - 1) * self.half(),
    {
        lemma_mul_nonnegative(self.count - 1, (self.half() * 2) as int);
        lemma_mul_nonnegative(self.count - 1, self.half() as int);
    }

    /// The sizes of the arrays.
    pub(crate) open spec fn sizes(self) -> ExpertMatrixSizes {
        let z = self.routed.z;
        ExpertMatrixSizes { count: self.count as u64, width: z.width as u64, inner: z.inner as u64 }
    }

    /// The counts are numbers of 64 bits and not 0, and the arrays have the shared expert.
    pub(crate) open spec fn sized(self) -> bool {
        let (g, z) = (self.routed, self.routed.z);
        &&& g.sized() && 0 < self.count <= u64::MAX && 0 < g.chips <= u64::MAX
        &&& 0 < z.width <= u64::MAX && 0 < z.inner <= u64::MAX && 0 < self.half() <= u64::MAX
        &&& forall|w: RunStart|
            self.at(true) + self.half() <= volume((#[trigger] (g.of.gate_up)(w)).ty.shape)
        &&& forall|w: RunStart|
            self.at_down() + self.half() <= volume((#[trigger] (g.of.down)(w)).ty.shape)
    }

    /// The words of a chip's score.
    pub(crate) open spec fn score_words(self) -> Seq<nat> {
        seq![1, 1, self.routed.z.width, 1]
    }

    /// What it is of.
    pub(crate) open spec fn score_from(self) -> Seq<OperandMeaning> {
        seq![OperandMeaning::Rows(self.routed.of.x), OperandMeaning::Flat(self.share)]
    }

    /// A chip's score of the row.
    pub(crate) open spec fn own_score(self) -> HloMeaning {
        exact_rows::<Matmul>(self.score_words(), self.score_from(), rows_of(self.routed.rows, 1))
    }

    /// The words of the scores side by side.
    pub(crate) open spec fn beside_words(self) -> Seq<nat> {
        Seq::new(self.routed.chips + 1, |k: int| 1nat)
    }

    /// The chips' scores side by side.
    pub(crate) open spec fn scores(self) -> HloMeaning {
        let g = self.routed;
        exact_join::<Concat>(
            self.beside_words(),
            g.chips as int,
            self.own_score(),
            rows_of(g.rows, g.chips),
        )
    }

    /// The words of the slice that takes the first.
    pub(crate) open spec fn first_words(self) -> Seq<nat> {
        seq![1, self.routed.chips, 0, 1]
    }

    /// The first chip's score.
    pub(crate) open spec fn score(self) -> HloMeaning {
        exact_rows::<Slice>(
            self.first_words(),
            seq![OperandMeaning::Rows(self.scores())],
            rows_of(self.routed.rows, 1),
        )
    }

    /// The words of the products into the shared expert.
    pub(crate) open spec fn into_words(self) -> Seq<nat> {
        let z = self.routed.z;
        seq![1, z.inner, z.width, z.format]
    }

    /// What one of them is of.
    pub(crate) open spec fn into_from(self, up: bool) -> Seq<OperandMeaning> {
        let of = self.routed.of;
        seq![
            OperandMeaning::Rows(of.x),
            OperandMeaning::Flat(some_of(of.gate_up, self.at(up), self.half())),
        ]
    }

    /// The row through its gate matrix, or its up matrix.
    pub(crate) open spec fn into(self, up: bool) -> HloMeaning {
        exact_rows::<Matmul>(
            self.into_words(),
            self.into_from(up),
            rows_of(self.routed.rows, self.routed.z.inner),
        )
    }

    /// The gate's words.
    pub(crate) open spec fn inside_words(self) -> Seq<nat> {
        seq![self.routed.z.inner, self.routed.z.format]
    }

    /// What the gate takes.
    pub(crate) open spec fn inside_from(self) -> Seq<OperandMeaning> {
        seq![OperandMeaning::Rows(self.into(false)), OperandMeaning::Rows(self.into(true))]
    }

    /// The numbers inside the shared expert.
    pub(crate) open spec fn inside(self) -> HloMeaning {
        exact_rows::<GatedSilu>(
            self.inside_words(),
            self.inside_from(),
            rows_of(self.routed.rows, self.routed.z.inner),
        )
    }

    /// The words of the product back.
    pub(crate) open spec fn back_words(self) -> Seq<nat> {
        let z = self.routed.z;
        seq![1, z.width, z.inner, z.format]
    }

    /// What it is of.
    pub(crate) open spec fn back_from(self) -> Seq<OperandMeaning> {
        seq![
            OperandMeaning::Rows(self.inside()),
            OperandMeaning::Flat(some_of(self.routed.of.down, self.at_down(), self.half())),
        ]
    }

    /// A chip's part of the shared expert's result.
    pub(crate) open spec fn part(self) -> HloMeaning {
        exact_rows::<Matmul>(
            self.back_words(),
            self.back_from(),
            rows_of(self.routed.rows, self.routed.z.width),
        )
    }

    /// The words of the sum of the parts.
    pub(crate) open spec fn whole_words(self) -> Seq<nat> {
        let g = self.routed;
        seq![g.z.width, g.chips, g.z.format]
    }

    /// The shared expert's result.
    pub(crate) open spec fn whole(self) -> HloMeaning {
        let g = self.routed;
        exact_join::<Add>(
            self.whole_words(),
            g.chips as int,
            self.part(),
            rows_of(g.rows, g.z.width),
        )
    }

    /// The words of the gate on it.
    pub(crate) open spec fn opened_words(self) -> Seq<nat> {
        seq![1, self.routed.z.width, self.routed.z.format]
    }

    /// What that gate takes.
    pub(crate) open spec fn opened_from(self) -> Seq<OperandMeaning> {
        seq![OperandMeaning::Rows(self.score()), OperandMeaning::Rows(self.whole())]
    }

    /// The shared expert's result as far as the row opens it.
    pub(crate) open spec fn opened(self) -> HloMeaning {
        exact_rows::<GatedSigmoid>(
            self.opened_words(),
            self.opened_from(),
            rows_of(self.routed.rows, self.routed.z.width),
        )
    }

    /// The routed sum, which here is a node between.
    pub(crate) open spec fn chosen(self) -> HloMeaning {
        let g = self.routed;
        exact_rows::<ExpertSum>(g.weigh_words(), g.weigh_of(), rows_of(g.rows, g.z.width))
    }

    /// The words of the last sum.
    pub(crate) open spec fn both_words(self) -> Seq<nat> {
        seq![self.routed.z.width, 2, self.routed.z.format]
    }

    /// What it adds.
    pub(crate) open spec fn both_from(self) -> Seq<OperandMeaning> {
        seq![OperandMeaning::Rows(self.chosen()), OperandMeaning::Rows(self.opened())]
    }

    /// How many numbers each operator gives.
    pub(crate) proof fn lemma_long(self)
        requires
            0 < self.routed.chips,
        ensures
            is_long::<Matmul>(self.score_words(), 1),
            is_long::<Slice>(self.first_words(), 1),
            is_long::<Matmul>(self.into_words(), self.routed.z.inner),
            is_long::<GatedSilu>(self.inside_words(), self.routed.z.inner),
            is_long::<Matmul>(self.back_words(), self.routed.z.width),
            is_long::<Add>(self.whole_words(), self.routed.z.width),
            is_long::<GatedSigmoid>(self.opened_words(), self.routed.z.width),
            is_long::<ExpertSum>(self.routed.weigh_words(), self.routed.z.width),
    {
        let z = self.routed.z;
        lemma_long_through(1, z.width, 1);
        lemma_long_through(z.inner, z.width, z.format);
        lemma_long_through(z.width, z.inner, z.format);
        lemma_long_first(self.first_words());
        lemma_long_opened(self.opened_words());
        lemma_by_row_lens();
        reveal(add_exact);
        reveal(expert_sum_exact);
        reveal(xwsum);
        reveal(is_long);
    }

    /// The scores side by side are one a chip.
    pub(crate) proof fn lemma_long_beside(self)
        requires
            0 < self.routed.chips,
        ensures
            is_long::<Concat>(self.beside_words(), self.routed.chips),
    {
        reveal(is_long);
        let words = self.beside_words();
        assert forall|ins: Seq<Seq<Tensor>>|
            (#[trigger] Concat::exact(words, ins)) is Some implies Concat::exact(
            words,
            ins,
        )->0.len() == self.routed.chips by {
            lemma_concat_len(self.beside_words(), ins);
        }
    }

    // ------------------------------------------------------------ The gate
    /// **Where the contract knows the first chip's score**, that chip knows the row and the line of
    /// weights, and it is their product.
    proof fn lemma_score(self, w: RunStart, c: int, i: int)
        requires
            self.sized() && w.exact && 0 <= c < w.chips,
            is_row(self.score()(w), c, i),
        ensures
            w.chips == self.routed.chips,
            is_row((self.routed.of.x)(w), 0, i) && is_flat((self.share)(w), 0),
            row_of(self.score()(w), c, i).len() == 1,
            row_of(self.score()(w), c, i)[0] == score_of(
                row_of((self.routed.of.x)(w), 0, i),
                flat_of((self.share)(w), 0),
            ),
    {
        reveal(tensors_at);
        let (g, own, all) = (self.routed, self.own_score(), self.scores());
        let (n, rows) = (g.chips as int, g.rows);
        let xs = seq![OperandMeaning::Rows(all)];
        self.lemma_long();
        self.lemma_long_beside();
        lemma_made_of_known::<Slice>(self.first_words(), xs, rows, 1, w, c, i);
        assert(is_row(all(w), c, i)) by {
            reveal(all_known);
            reveal(tensor_of);
            assert(tensor_of(xs[0], w, c, i) is Some);
        }
        lemma_joined_of_known::<Concat>(self.beside_words(), n, own, (rows, g.chips), w, (c, i));
        assert(is_row(own(w), 0, i)) by {
            reveal(parts_known);
        }
        let from = self.score_from();
        lemma_made_of_known::<Matmul>(self.score_words(), from, rows, 1, w, 0, i);
        let (x, share) = (row_of((g.of.x)(w), 0, i), flat_of((self.share)(w), 0));
        assert(is_row((g.of.x)(w), 0, i) && is_flat((self.share)(w), 0)) by {
            reveal(all_known);
            reveal(tensor_of);
            assert(tensor_of(from[0], w, 0, i) is Some && tensor_of(from[1], w, 0, i) is Some);
        }
        assert(tensors_of(from, w, 0, i) =~= alone(seq![x, share])) by {
            reveal(tensor_of);
        }
        lemma_through_at((1, g.z.width, 1), x, share, 0);
        let (f, h) = (|k: int| share[0 * g.z.width + k] * x[k], |k: int| x[k] * share[k]);
        assert forall|k: int| 0 <= k < g.z.width implies #[trigger] f(k) == h(k) by {
            lemma_real_mul_comm(share[k], x[k]);
        }
        lemma_sum_range_ext(f, h, 0, g.z.width as int);
        // The first of the scores side by side.
        let parts = Seq::new(w.chips, |p: int| row_of(own(w), p, i));
        assert(parts_of(own, w, i) =~= each_alone(parts));
        assert forall|p: int| 0 <= p < parts.len() implies (#[trigger] parts[p]).len() == 1 by {
            reveal(row_of);
        }
        lemma_first_part(self.beside_words(), parts);
        let line = row_of(all(w), c, i);
        assert(tensors_of(xs, w, c, i) =~= alone(seq![line])) by {
            reveal(tensor_of);
        }
        lemma_first_cut(self.first_words(), line);
    }

    /// So every chip's gate is that score's sigmoid.
    proof fn lemma_one_gate(self, gate: HloMeaning, w: RunStart, (c, p): (int, int), i: int)
        requires
            self.sized() && w.exact && 0 <= c < w.chips && 0 <= p < w.chips,
            0 <= i < self.routed.rows,
            typed_as(gate, one_each(self.routed.rows, Element::F32)),
            gates_as_first(
                gate,
                self.routed.of.x,
                self.share,
                (self.routed.chips as int, self.routed.rows as int),
            ),
            is_row(self.score()(w), c, i),
        ensures
            one_gate(gate, w, p, i),
            row_of(gate(w), p, i)[0] == sigmoid(row_of(self.score()(w), c, i)[0]),
    {
        self.lemma_score(w, c, i);
        let open = seq![sigmoid(row_of(self.score()(w), c, i)[0])];
        assert forall|q: int| 0 <= q < w.chips implies #[trigger] is_row(gate(w), q, i) && row_of(
            gate(w),
            q,
            i,
        ) == open by {
            reveal(typed_as);
            assert(cell(gate(w), q, i, 0) == HloNum::Real(open[0])) by {
                reveal(gates_as_first);
            }
            lemma_row_is(gate(w), q, i, open);
        }
        assert(is_row(gate(w), p, i));
        reveal(one_gate);
    }

    // ------------------------------------------------------------ The shared expert's part
    /// Number `f` of the row through one of the shared expert's matrices, where it is known.
    proof fn lemma_into(self, up: bool, w: RunStart, p: int, i: int, f: int)
        requires
            self.sized() && 0 <= p < w.chips && 0 <= f < self.routed.z.inner,
            is_row(self.into(up)(w), p, i),
        ensures
            row_of(self.into(up)(w), p, i).len() == self.routed.z.inner,
            row_of(self.into(up)(w), p, i)[f] == self.routed.of.row(w, p, i).through(
                self.sizes(),
                self.count - 1,
                if up {
                    self.routed.z.inner + f
                } else {
                    f
                },
            ),
    {
        reveal(tensors_at);
        let (g, z, e) = (self.routed, self.routed.z, self.count - 1);
        let (xs, first, half) = (self.into_from(up), self.at(up), self.half());
        let t = g.of.row(w, p, i);
        self.lemma_long();
        self.lemma_places();
        lemma_made_of_known::<Matmul>(self.into_words(), xs, g.rows, z.inner, w, p, i);
        let few = some_of(g.of.gate_up, first, half);
        assert(is_row((g.of.x)(w), p, i) && is_flat(few(w), p)) by {
            reveal(all_known);
            reveal(tensor_of);
            assert(tensor_of(xs[0], w, p, i) is Some && tensor_of(xs[1], w, p, i) is Some);
        }
        assert(first + half <= volume((g.of.gate_up)(w).ty.shape)) by {
            assert(self.at(false) + half <= self.at(true) + half);
        }
        lemma_some_of(g.of.gate_up, (first, half), w, p);
        let m = flat_of(few(w), p);
        assert(tensors_of(xs, w, p, i) =~= alone(seq![t.x, m])) by {
            reveal(tensor_of);
        }
        lemma_through_at((z.inner, z.width, z.format), t.x, m, f as nat);
        let h = if up {
            z.inner + f
        } else {
            f
        };
        let s = self.sizes();
        let (own, said) = (
            |k: int| m[f * z.width + k] * t.x[k],
            |k: int| t.x[k] * t.gate_up[(e * (2 * s.inner) + h) * s.width + k],
        );
        assert(t.gate_up.len() == volume((g.of.gate_up)(w).ty.shape)) by {
            reveal(flat_of);
        }
        assert forall|k: int| 0 <= k < z.width implies #[trigger] own(k) == said(k) by {
            lemma_cut_place(z, up, e, f, k);
            lemma_digits(f as nat, z.inner, k as nat, z.width);
            assert(m[f * z.width + k] == t.gate_up[first + (f * z.width + k)]);
            lemma_real_mul_comm(m[f * z.width + k], t.x[k]);
        }
        lemma_sum_range_ext(own, said, 0, z.width as int);
    }

    /// **A chip's part of the shared expert's result**, where it is known.
    proof fn lemma_part(self, w: RunStart, p: int, i: int, d: int)
        requires
            self.sized() && 0 <= p < w.chips && 0 <= d < self.routed.z.width,
            is_row(self.part()(w), p, i),
        ensures
            row_of(self.part()(w), p, i).len() == self.routed.z.width,
            row_of(self.part()(w), p, i)[d] == self.routed.of.row(w, p, i).result(
                self.sizes(),
                self.count - 1,
                d,
            ),
    {
        reveal(tensors_at);
        let (g, z, e) = (self.routed, self.routed.z, self.count - 1);
        let (xs, two, half) = (self.back_from(), self.inside_from(), self.half());
        let (t, s) = (g.of.row(w, p, i), self.sizes());
        self.lemma_long();
        self.lemma_places();
        lemma_made_of_known::<Matmul>(self.back_words(), xs, g.rows, z.width, w, p, i);
        let few = some_of(g.of.down, self.at_down(), half);
        assert(is_row(self.inside()(w), p, i) && is_flat(few(w), p)) by {
            reveal(all_known);
            reveal(tensor_of);
            assert(tensor_of(xs[0], w, p, i) is Some && tensor_of(xs[1], w, p, i) is Some);
        }
        lemma_some_of(g.of.down, (self.at_down(), half), w, p);
        let (inside, m) = (row_of(self.inside()(w), p, i), flat_of(few(w), p));
        assert(tensors_of(xs, w, p, i) =~= alone(seq![inside, m])) by {
            reveal(tensor_of);
        }
        lemma_through_at((z.width, z.inner, z.format), inside, m, d as nat);
        lemma_made_of_known::<GatedSilu>(self.inside_words(), two, g.rows, z.inner, w, p, i);
        assert(is_row(self.into(false)(w), p, i) && is_row(self.into(true)(w), p, i)) by {
            reveal(all_known);
            reveal(tensor_of);
            assert(tensor_of(two[0], w, p, i) is Some && tensor_of(two[1], w, p, i) is Some);
        }
        let (gate, up) = (row_of(self.into(false)(w), p, i), row_of(self.into(true)(w), p, i));
        assert(tensors_of(two, w, p, i) =~= alone(seq![gate, up])) by {
            reveal(tensor_of);
        }
        let ins = alone(seq![gate, up]);
        assert(ins[0][0] == gate && ins[1][0] == up);
        assert(t.down.len() == volume((g.of.down)(w).ty.shape)) by {
            reveal(flat_of);
        }
        let (own, said) = (
            |f: int| m[d * z.inner + f] * inside[f],
            |f: int| t.inside(s, e, f) * t.down[(e * s.width + d) * s.inner + f],
        );
        assert forall|f: int| 0 <= f < z.inner implies #[trigger] own(f) == said(f) by {
            self.lemma_into(false, w, p, i, f);
            self.lemma_into(true, w, p, i, f);
            assert(inside[f] == t.inside(s, e, f));
            lemma_digits(d as nat, z.width, f as nat, z.inner);
            lemma_mul_is_commutative(z.width as int, z.inner as int);
            lemma_down_place(z.width as int, z.inner as int, e, d, f);
            assert(m[d * z.inner + f] == t.down[self.at_down() + (d * z.inner + f)]);
            lemma_real_mul_comm(m[d * z.inner + f], inside[f]);
        }
        lemma_sum_range_ext(own, said, 0, z.inner as int);
    }

    /// All chips' parts of it added up.
    proof fn lemma_whole(self, w: RunStart, c: int, i: int, d: int)
        requires
            self.sized() && w.exact && 0 <= c < w.chips && 0 <= d < self.routed.z.width,
            is_row(self.whole()(w), c, i),
        ensures
            w.chips == self.routed.chips,
            row_of(self.whole()(w), c, i).len() == self.routed.z.width,
            row_of(self.whole()(w), c, i)[d] == shared_sum(self.routed.of, self.sizes(), w, i, d),
    {
        let (g, z, part) = (self.routed, self.routed.z, self.part());
        let (words, n, of, s) = (self.whole_words(), g.chips as int, g.of, self.sizes());
        self.lemma_long();
        lemma_joined_of_known::<Add>(words, n, part, (g.rows, z.width), w, (c, i));
        let ins = parts_of(part, w, i);
        reveal(add_exact);
        assert(row_of(self.whole()(w), c, i)[d] == added(ins, g.chips, d));
        let (own, said) = (
            |k: int| ins[k][0][d],
            |p: int| of.row(w, p, i).result(s, s.count - 1, d),
        );
        assert forall|p: int| 0 <= p < n implies #[trigger] own(p) == said(p) by {
            assert(is_row(part(w), p, i)) by {
                reveal(parts_known);
            }
            self.lemma_part(w, p, i, d);
        }
        lemma_sum_range_ext(own, said, 0, n);
    }

    // ------------------------------------------------------------ The last node
    /// Number `d` of the shared expert's result as far as the row opens it.
    proof fn lemma_opened(self, w: RunStart, c: int, i: int)
        requires
            self.sized() && w.exact && 0 <= c < w.chips,
            is_row(self.opened()(w), c, i),
        ensures
            is_row(self.score()(w), c, i),
            row_of(self.opened()(w), c, i).len() == self.routed.z.width,
            forall|d: int|
                0 <= d < self.routed.z.width ==> #[trigger] row_of(self.opened()(w), c, i)[d]
                    == sigmoid(row_of(self.score()(w), c, i)[0]) * shared_sum(
                    self.routed.of,
                    self.sizes(),
                    w,
                    i,
                    d,
                ),
    {
        reveal(tensors_at);
        let (g, z, xs) = (self.routed, self.routed.z, self.opened_from());
        self.lemma_long();
        lemma_made_of_known::<GatedSigmoid>(self.opened_words(), xs, g.rows, z.width, w, c, i);
        assert(is_row(self.score()(w), c, i) && is_row(self.whole()(w), c, i)) by {
            reveal(all_known);
            reveal(tensor_of);
            assert(tensor_of(xs[0], w, c, i) is Some && tensor_of(xs[1], w, c, i) is Some);
        }
        let (score, whole) = (row_of(self.score()(w), c, i), row_of(self.whole()(w), c, i));
        let ins = alone(seq![score, whole]);
        lemma_mul_basics(z.width as int);
        assert(self.opened_words()[0] * self.opened_words()[1] == z.width);
        assert(tensors_of(xs, w, c, i) =~= ins) by {
            reveal(tensor_of);
        }
        assert(ins[0][0] == score && ins[1][0] == whole);
        assert forall|d: int| 0 <= d < z.width implies #[trigger] row_of(self.opened()(w), c, i)[d]
            == sigmoid(score[0]) * shared_sum(g.of, self.sizes(), w, i, d) by {
            self.lemma_whole(w, c, i, d);
            lemma_basic_div(d, z.width as int);
        }
    }

    /// **One row on one chip**: where chip `c` knows both halves, chip `p` has their sum.
    pub(crate) proof fn lemma_adds_at(
        self,
        (gate, out): (HloMeaning, HloMeaning),
        w: RunStart,
        (c, p): (int, int),
        i: int,
    )
        requires
            self.sized() && w.exact && 0 <= c < w.chips && 0 <= p < w.chips,
            0 <= i < self.routed.rows,
            same_row(self.routed.of.weights, w, i),
            typed_as(gate, one_each(self.routed.rows, Element::F32)),
            gates_as_first(
                gate,
                self.routed.of.x,
                self.share,
                (self.routed.chips as int, self.routed.rows as int),
            ),
            routes_with(
                self.routed.z,
                self.sizes(),
                (self.routed.chips as int, self.routed.rows as int),
                self.routed.of,
                gate,
                out,
            ),
            all_known(self.both_from(), w, c, i),
        ensures
            Add::exact(self.both_words(), tensors_of(self.both_from(), w, c, i)) is Some,
            is_row(out(w), p, i),
            row_of(out(w), p, i) == Add::exact(
                self.both_words(),
                tensors_of(self.both_from(), w, c, i),
            )->0,
    {
        reveal(tensors_at);
        let (g, z, s, xs) = (self.routed, self.routed.z, self.sizes(), self.both_from());
        assert(is_row(self.chosen()(w), c, i) && is_row(self.opened()(w), c, i)) by {
            reveal(all_known);
            reveal(tensor_of);
            assert(tensor_of(xs[0], w, c, i) is Some && tensor_of(xs[1], w, c, i) is Some);
        }
        let (one, two) = (row_of(self.chosen()(w), c, i), row_of(self.opened()(w), c, i));
        self.lemma_long();
        let (words, of) = (g.weigh_words(), g.weigh_of());
        lemma_made_of_known::<ExpertSum>(words, of, g.rows, z.width, w, c, i);
        g.lemma_weighed_known(w, (c, p), i);
        self.lemma_opened(w, c, i);
        self.lemma_one_gate(gate, w, (c, p), i);
        let sum = Seq::new(w.chips, |q: int| chip_part(z, g.of, w, q, i)->0);
        assert(weighed(z, row_of((g.of.weights)(w), p, i), sum) == Some(one));
        assert(routes_with_at(z, s, g.of, gate, out, w, (p, i))) by {
            reveal(routes_with);
        }
        let made = Seq::new(
            s.width as nat,
            |d: int| one[d] + row_of(gate(w), p, i)[0] * shared_sum(g.of, s, w, i, d),
        );
        assert(is_row(out(w), p, i) && row_of(out(w), p, i) =~= made) by {
            reveal(routes_with_at);
        }
        let ins = alone(seq![one, two]);
        assert(tensors_of(xs, w, c, i) =~= ins) by {
            reveal(tensor_of);
        }
        assert(one.len() == z.width) by {
            reveal(row_of);
        }
        lemma_two_added(self.both_words(), ins, (one, two));
        assert(made =~= Add::exact(self.both_words(), ins)->0);
    }
}

/// A product with one row is as long as the matrix has rows.
proof fn lemma_long_through(out: nat, inner: nat, format: nat)
    ensures
        is_long::<Matmul>(seq![1, out, inner, format], out),
{
    let w = seq![1nat, out, inner, format];
    lemma_by_row_lens();
    lemma_mul_basics(out as int);
    assert(w[0] * w[1] == out);
    reveal(is_long);
}

/// A slice of one number of one row.
proof fn lemma_long_first(w: Seq<nat>)
    requires
        w.len() == 4 && w[0] == 1 && w[3] == 1,
    ensures
        is_long::<Slice>(w, 1),
{
    lemma_by_row_lens();
    assert(w[0] * w[3] == 1);
    reveal(is_long);
}

/// One row behind a gate.
proof fn lemma_long_opened(w: Seq<nat>)
    requires
        w.len() == 3 && w[0] == 1,
    ensures
        is_long::<GatedSigmoid>(w, w[1]),
{
    lemma_mul_basics(w[1] as int);
    assert(w[0] * w[1] == w[1]);
    reveal(is_long);
}

/// Where number `f` of row `d` of the shared expert's down matrix stands.
proof fn lemma_down_place(width: int, inner: int, e: int, d: int, f: int)
    ensures
        (e * width + d) * inner + f == e * (inner * width) + (d * inner + f),
{
    lemma_mul_is_associative(e, width, inner);
    lemma_mul_is_commutative(width, inner);
    lemma_mul_is_distributive_add_other_way(inner, e * width, d);
}

/// The first number of a line, by a slice.
proof fn lemma_first_cut(words: Seq<nat>, line: Tensor)
    requires
        words.len() == 4 && words[0] == 1 && words[2] == 0 && words[3] == 1 && 0 < words[1],
        slice_exact(words, alone(seq![line])) is Some,
    ensures
        slice_exact(words, alone(seq![line]))->0.len() == 1,
        slice_exact(words, alone(seq![line]))->0[0] == line[0],
{
    let ins = alone(seq![line]);
    assert(ins[0][0] == line);
    let f = |r: nat| columns_of(row(ins[0][0], words[1], r), 0, 1);
    lemma_by_row_len(1, 1, f);
    lemma_by_row_at(1, 1, f, 0, 0);
    lemma_row(line, 1, words[1], 0);
}

/// The first `k` widths of one are `k` together.
proof fn lemma_widths_of_one(words: Seq<nat>, k: nat)
    requires
        k < words.len() && forall|j: int| 0 <= j < words.len() ==> #[trigger] words[j] == 1,
    ensures
        width_upto(words, k) == k,
    decreases k,
{
    if k > 0 {
        lemma_widths_of_one(words, (k - 1) as nat);
        assert(words[k as int] == 1);
    }
}

/// As many numbers as there are parts of one.
proof fn lemma_concat_len(words: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        1 < words.len() && forall|k: int| 0 <= k < words.len() ==> #[trigger] words[k] == 1,
        concat_exact(words, ins) is Some,
    ensures
        concat_exact(words, ins)->0.len() == words.len() - 1,
{
    let n = (words.len() - 1) as nat;
    lemma_widths_of_one(words, n);
    lemma_by_row_lens();
    lemma_mul_basics(n as int);
    assert(words[0] == 1);
    reveal(concat_exact);
}

/// Two rows added.
proof fn lemma_two_added(words: Seq<nat>, ins: Seq<Seq<Tensor>>, (one, two): (Tensor, Tensor))
    requires
        words.len() == 3 && words[1] == 2 && one.len() == words[0] && two.len() == words[0],
        ins == alone(seq![one, two]),
    ensures
        add_exact(words, ins) is Some && add_exact(words, ins)->0.len() == words[0],
        forall|d: int|
            0 <= d < words[0] ==> #[trigger] add_exact(words, ins)->0[d] == one[d] + two[d],
{
    assert(ins[0] == seq![one] && ins[1] == seq![two]);
    reveal(add_exact);
    lemma_each_is_one(ins, 2);
    assert forall|d: int| 0 <= d < words[0] implies #[trigger] added(ins, 2, d) == one[d]
        + two[d] by {
        let f = |k: int| ins[k][0][d];
        reveal_with_fuel(sum_range, 3);
        assert(f(0) == one[d] && f(1) == two[d]);
    }
}

} // verus!
