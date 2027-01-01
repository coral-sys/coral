//! **From a routed sum to the contract's nodes.** The program computes seven nodes of each chip,
//! the sum over the chips and the weighed sum behind it as one value. Here each node between has
//! the value that the contract asks of it ([`crate::proofs::exact_rows`]), so it owes nothing, and
//! the last one is the program's (`lemma_weighs_at`).
//!
//! That a row's weights are the same on all chips is a condition (`same_row`), since the program
//! weighs on each chip. Where the operands are, and that no output names a node between, is the
//! check's ([`crate::checked::routed::node`]).
#[cfg(verus_keep_ghost)]
use super::contract::{alone, into, part_of, weighed};
use super::contract::RoutedWords;
use super::program::ExpertValues;
#[cfg(verus_keep_ghost)]
use super::routed::{all_parts, chip_part, first_experts, routes, routes_at};
#[cfg(verus_keep_ghost)]
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{exact_rows::*, joins::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    activation::{gated_silu_exact, GatedSilu},
    copy::Slice,
    experts::{
        product::{expert_product_exact, ExpertProduct},
        sum::ExpertSum,
    },
    linear::{add_exact, Add},
    places::lemma_by_row_lens,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_is_associative;
use vstd::prelude::*;

verus! {

/// **Where one chip knows row `i` of `m`, every chip knows it, as the same numbers**, in run `w`.
#[verifier::opaque]
pub(crate) open spec fn same_row(m: HloMeaning, w: RunStart, i: int) -> bool {
    forall|c: int, p: int|
        0 <= c < w.chips && 0 <= p < w.chips && #[trigger] is_row(m(w), c, i) ==> #[trigger] is_row(
            m(w),
            p,
            i,
        ) && row_of(m(w), p, i) == row_of(m(w), c, i)
}

/// So chip `p` has the row that chip `c` knows.
proof fn lemma_same_row(m: HloMeaning, w: RunStart, i: int, (c, p): (int, int))
    requires
        same_row(m, w, i) && 0 <= c < w.chips && 0 <= p < w.chips,
        is_row(m(w), c, i),
    ensures
        is_row(m(w), p, i) && row_of(m(w), p, i) == row_of(m(w), c, i),
{
    reveal(same_row);
    if !is_row(m(w), p, i) {
        assert(false);
    }
}

/// A routed sum as the contract has it: its words, and the program's values that it is of.
pub ghost struct RoutedGroup {
    /// The words that the nodes share.
    pub z: RoutedWords,
    /// The rows.
    pub rows: u64,
    /// The chips, each with a part.
    pub chips: nat,
    /// What the sum is of.
    pub of: ExpertValues,
}

impl RoutedGroup {
    /// The numbers of the first two matrices that the nodes read.
    pub(crate) open spec fn both(self) -> nat {
        self.z.experts * (self.z.half() * 2)
    }

    /// The numbers of one matrix of every expert.
    pub(crate) open spec fn one(self) -> nat {
        self.z.experts * self.z.half()
    }

    /// The numbers inside a row's experts.
    pub(crate) open spec fn wide(self) -> nat {
        self.z.chosen * self.z.inner
    }

    /// The numbers of a row's results.
    pub(crate) open spec fn results(self) -> nat {
        self.z.chosen * self.z.width
    }

    /// No node is of no numbers, 64 bits count each one's, and the arrays have what the nodes read.
    pub(crate) open spec fn sized(self) -> bool {
        &&& 0 < self.one() && 0 < self.wide() && 0 < self.results()
        &&& self.both() <= u64::MAX && self.wide() <= u64::MAX && self.results() <= u64::MAX
        &&& forall|w: RunStart| self.both() <= volume((#[trigger] (self.of.gate_up)(w)).ty.shape)
        &&& forall|w: RunStart| self.one() <= volume((#[trigger] (self.of.down)(w)).ty.shape)
    }

    /// The gate and up matrices, as a port has them.
    pub(crate) open spec fn matrices(self) -> OperandMeaning {
        OperandMeaning::Flat(some_of(self.of.gate_up, 0, self.both()))
    }

    /// The down matrices.
    pub(crate) open spec fn downs(self) -> OperandMeaning {
        OperandMeaning::Flat(some_of(self.of.down, 0, self.one()))
    }

    /// The words of the slice of the gate matrices, or of the up matrices.
    pub(crate) open spec fn cut_words(self, up: bool) -> Seq<nat> {
        self.z.cut(
            if up {
                self.z.half()
            } else {
                0
            },
        )
    }

    /// Those matrices alone.
    pub(crate) open spec fn cut(self, up: bool) -> HloMeaning {
        exact_rows::<Slice>(
            self.cut_words(up),
            seq![self.matrices()],
            rows_of(self.rows, self.one()),
        )
    }

    /// What the product into the experts takes.
    pub(crate) open spec fn into_of(self, up: bool) -> Seq<OperandMeaning> {
        seq![
            OperandMeaning::Rows(self.of.x),
            OperandMeaning::Rows(self.of.ids),
            OperandMeaning::Rows(self.cut(up)),
        ]
    }

    /// The row through them.
    pub(crate) open spec fn through(self, up: bool) -> HloMeaning {
        exact_rows::<ExpertProduct>(
            self.z.forth(),
            self.into_of(up),
            rows_of(self.rows, self.wide()),
        )
    }

    /// The gate's words.
    pub(crate) open spec fn gate_words(self) -> Seq<nat> {
        seq![self.wide(), self.z.format]
    }

    /// What the gate takes.
    pub(crate) open spec fn gate_of(self) -> Seq<OperandMeaning> {
        seq![OperandMeaning::Rows(self.through(false)), OperandMeaning::Rows(self.through(true))]
    }

    /// The numbers inside the experts.
    pub(crate) open spec fn gated(self) -> HloMeaning {
        exact_rows::<GatedSilu>(self.gate_words(), self.gate_of(), rows_of(self.rows, self.wide()))
    }

    /// What the product back takes.
    pub(crate) open spec fn back_of(self) -> Seq<OperandMeaning> {
        seq![OperandMeaning::Rows(self.gated()), OperandMeaning::Rows(self.of.ids), self.downs()]
    }

    /// A chip's part of the results.
    pub(crate) open spec fn part(self) -> HloMeaning {
        exact_rows::<ExpertProduct>(
            self.z.back(),
            self.back_of(),
            rows_of(self.rows, self.results()),
        )
    }

    /// The words of the sum over the chips.
    pub(crate) open spec fn sum_words(self) -> Seq<nat> {
        seq![self.results(), self.chips, self.z.format]
    }

    /// The results.
    pub(crate) open spec fn sum(self) -> HloMeaning {
        exact_join::<Add>(
            self.sum_words(),
            self.chips as int,
            self.part(),
            rows_of(self.rows, self.results()),
        )
    }

    /// The words of the weighed sum.
    pub(crate) open spec fn weigh_words(self) -> Seq<nat> {
        seq![self.z.chosen, self.z.width, self.z.format]
    }

    /// What it takes.
    pub(crate) open spec fn weigh_of(self) -> Seq<OperandMeaning> {
        seq![OperandMeaning::Rows(self.of.weights), OperandMeaning::Rows(self.sum())]
    }

    /// The gate and up matrices are twice as many numbers as the down matrices.
    pub(crate) proof fn lemma_sizes(self)
        ensures
            self.both() == 2 * self.one(),
    {
        lemma_mul_is_associative(self.z.experts as int, self.z.half() as int, 2);
    }

    /// How many numbers each operator gives.
    pub(crate) proof fn lemma_long(self)
        ensures
            forall|up: bool| is_long::<Slice>(#[trigger] self.cut_words(up), self.one()),
            is_long::<ExpertProduct>(self.z.forth(), self.wide()),
            is_long::<GatedSilu>(self.gate_words(), self.wide()),
            is_long::<ExpertProduct>(self.z.back(), self.results()),
            is_long::<Add>(self.sum_words(), self.results()),
    {
        lemma_by_row_lens();
        reveal(expert_product_exact);
        reveal(add_exact);
        assert forall|up: bool| is_long::<Slice>(#[trigger] self.cut_words(up), self.one()) by {
            reveal(is_long);
        }
        assert(is_long::<ExpertProduct>(self.z.forth(), self.wide())) by {
            reveal(is_long);
        }
        assert(is_long::<GatedSilu>(self.gate_words(), self.wide())) by {
            reveal(is_long);
        }
        assert(is_long::<ExpertProduct>(self.z.back(), self.results())) by {
            reveal(is_long);
        }
        assert(is_long::<Add>(self.sum_words(), self.results())) by {
            reveal(is_long);
        }
    }

    /// The row through one of the matrices, where it is known.
    proof fn lemma_through(self, up: bool, w: RunStart, p: int, i: int)
        requires
            self.sized(),
            is_row(self.through(up)(w), p, i),
        ensures
            is_row((self.of.x)(w), p, i) && is_row((self.of.ids)(w), p, i),
            is_flat((self.of.gate_up)(w), p),
            into(
                self.z,
                if up {
                    self.z.half()
                } else {
                    0
                },
                row_of((self.of.x)(w), p, i),
                row_of((self.of.ids)(w), p, i),
                flat_of((self.of.gate_up)(w), p).subrange(0, self.both() as int),
            ) == Some(row_of(self.through(up)(w), p, i)),
    {
        reveal(tensors_at);
        self.lemma_long();
        self.lemma_sizes();
        let (xs, given) = (self.into_of(up), seq![self.matrices()]);
        lemma_made_of_known::<ExpertProduct>(self.z.forth(), xs, self.rows, self.wide(), w, p, i);
        reveal(all_known);
        reveal(tensor_of);
        assert(tensor_of(xs[0], w, p, i) is Some && tensor_of(xs[1], w, p, i) is Some && tensor_of(
            xs[2],
            w,
            p,
            i,
        ) is Some);
        lemma_made_of_known::<Slice>(self.cut_words(up), given, self.rows, self.one(), w, p, i);
        assert(tensor_of(given[0], w, p, i) is Some);
        lemma_some_of(self.of.gate_up, (0, self.both()), w, p);
        let m = flat_of((self.of.gate_up)(w), p).subrange(0, self.both() as int);
        assert(tensors_of(given, w, p, i) =~= alone(seq![m]));
        assert(tensors_of(xs, w, p, i) =~= alone(
            seq![
                row_of((self.of.x)(w), p, i),
                row_of((self.of.ids)(w), p, i),
                row_of(self.cut(up)(w), p, i),
            ],
        ));
    }

    /// **A chip's part, where it is known**: all that it is of is known on that chip, and it is the
    /// contract's.
    proof fn lemma_part(self, w: RunStart, p: int, i: int)
        requires
            self.sized(),
            is_row(self.part()(w), p, i),
        ensures
            is_row((self.of.x)(w), p, i) && is_row((self.of.ids)(w), p, i),
            is_flat((self.of.gate_up)(w), p) && is_flat((self.of.down)(w), p),
            chip_part(self.z, self.of, w, p, i) == Some(row_of(self.part()(w), p, i)),
    {
        reveal(tensors_at);
        self.lemma_long();
        self.lemma_sizes();
        let (xs, two) = (self.back_of(), self.gate_of());
        lemma_made_of_known::<ExpertProduct>(self.z.back(), xs, self.rows, self.results(), w, p, i);
        reveal(all_known);
        reveal(tensor_of);
        assert(tensor_of(xs[0], w, p, i) is Some && tensor_of(xs[2], w, p, i) is Some);
        lemma_some_of(self.of.down, (0, self.one()), w, p);
        lemma_made_of_known::<GatedSilu>(self.gate_words(), two, self.rows, self.wide(), w, p, i);
        assert(tensor_of(two[0], w, p, i) is Some && tensor_of(two[1], w, p, i) is Some);
        self.lemma_through(false, w, p, i);
        self.lemma_through(true, w, p, i);
        let down = flat_of((self.of.down)(w), p).subrange(0, self.one() as int);
        assert(tensors_of(two, w, p, i) =~= alone(
            seq![row_of(self.through(false)(w), p, i), row_of(self.through(true)(w), p, i)],
        ));
        assert(tensors_of(xs, w, p, i) =~= alone(
            seq![row_of(self.gated()(w), p, i), row_of((self.of.ids)(w), p, i), down],
        ));
    }

    /// What is known of row `i` on chip `p`, where chip `c` knows the results and the weights.
    proof fn lemma_chip(self, w: RunStart, c: int, p: int, i: int)
        requires
            self.sized(),
            same_row(self.of.weights, w, i),
            w.exact && w.chips == self.chips,
            0 <= c < w.chips && 0 <= p < w.chips && 0 <= i < self.rows,
            is_row((self.of.weights)(w), c, i),
            parts_known(self.part(), w, i),
        ensures
            self.of.known(w, p, i),
            chip_part(self.z, self.of, w, p, i) == Some(row_of(self.part()(w), p, i)),
            row_of((self.of.weights)(w), p, i) == row_of((self.of.weights)(w), c, i),
    {
        assert(is_row(self.part()(w), p, i)) by {
            reveal(parts_known);
        }
        self.lemma_part(w, p, i);
        lemma_same_row(self.of.weights, w, i, (c, p));
    }

    /// So all chips' parts are the contract's.
    proof fn lemma_chips(self, w: RunStart, c: int, i: int)
        requires
            self.sized(),
            same_row(self.of.weights, w, i),
            w.exact && w.chips == self.chips,
            0 <= c < w.chips && 0 <= i < self.rows,
            is_row((self.of.weights)(w), c, i),
            parts_known(self.part(), w, i),
        ensures
            all_parts(self.z, self.of, w, c, i),
            alone(Seq::new(w.chips, |p: int| chip_part(self.z, self.of, w, p, i)->0)) == parts_of(
                self.part(),
                w,
                i,
            ),
    {
        assert(all_parts(self.z, self.of, w, c, i)) by {
            reveal(all_parts);
            assert forall|p: int| 0 <= p < w.chips implies #[trigger] self.of.known(w, p, i)
                && chip_part(self.z, self.of, w, p, i) is Some && row_of((self.of.weights)(w), p, i)
                == row_of((self.of.weights)(w), c, i) by {
                self.lemma_chip(w, c, p, i);
            }
        }
        let parts = Seq::new(w.chips, |p: int| chip_part(self.z, self.of, w, p, i)->0);
        let (one, other) = (alone(parts), parts_of(self.part(), w, i));
        assert forall|p: int| 0 <= p < w.chips implies #[trigger] one[p] == other[p] by {
            self.lemma_chip(w, c, p, i);
        }
        assert(one =~= other);
    }

    /// **Where chip `c` knows the weights and the results, every chip has what the program's sum
    /// asks for**, and that sum has the contract's value.
    pub(crate) proof fn lemma_weighed_known(self, w: RunStart, (c, p): (int, int), i: int)
        requires
            self.sized(),
            same_row(self.of.weights, w, i),
            w.exact,
            0 <= c < w.chips,
            0 <= p < w.chips,
            0 <= i < self.rows,
            all_known(self.weigh_of(), w, c, i),
        ensures
            w.chips == self.chips,
            all_parts(self.z, self.of, w, p, i),
            weighed(
                self.z,
                row_of((self.of.weights)(w), p, i),
                Seq::new(w.chips, |q: int| chip_part(self.z, self.of, w, q, i)->0),
            ) == ExpertSum::exact(self.weigh_words(), tensors_of(self.weigh_of(), w, c, i)),
    {
        reveal(tensors_at);
        let (xs, n) = (self.weigh_of(), self.chips as int);
        self.lemma_long();
        assert(is_row((self.of.weights)(w), c, i) && is_row(self.sum()(w), c, i)) by {
            reveal(all_known);
            reveal(tensor_of);
            assert(tensor_of(xs[0], w, c, i) is Some && tensor_of(xs[1], w, c, i) is Some);
        }
        let (words, part, many) = (self.sum_words(), self.part(), self.results());
        lemma_joined_of_known::<Add>(words, n, part, (self.rows, many), w, (c, i));
        lemma_same_row(self.of.weights, w, i, (c, p));
        self.lemma_chips(w, p, i);
        assert(tensors_of(xs, w, c, i) =~= alone(
            seq![row_of((self.of.weights)(w), p, i), row_of(self.sum()(w), c, i)],
        )) by {
            reveal(tensor_of);
        }
    }

    /// One row: what chip `c` has the operands of, chip `p` has the value of.
    pub(crate) proof fn lemma_weighs_at(
        self,
        out: HloMeaning,
        w: RunStart,
        (c, p): (int, int),
        i: int,
    )
        requires
            self.sized(),
            routes(self.z, self.chips as int, self.rows as int, self.of, out),
            same_row(self.of.weights, w, i),
            w.exact,
            0 <= c < w.chips,
            0 <= p < w.chips,
            0 <= i < self.rows,
            all_known(self.weigh_of(), w, c, i),
        ensures
            ExpertSum::exact(self.weigh_words(), tensors_of(self.weigh_of(), w, c, i)) matches Some(
                t,
            ) ==> is_row(out(w), p, i) && row_of(out(w), p, i) == t,
    {
        reveal(tensors_at);
        self.lemma_weighed_known(w, (c, p), i);
        assert(routes_at(self.z, self.of, out, w, p, i)) by {
            reveal(routes);
        }
        reveal(routes_at);
    }
}

} // verus!
