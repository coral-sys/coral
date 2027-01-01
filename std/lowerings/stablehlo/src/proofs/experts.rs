//! **The experts of a row, weighed and added up over the chips** ([`crate::emit::experts::fused`]):
//! what the program computes is what the contract's nodes say.
//!
//! The contract weighs behind the sum over the chips, the program before it. [`contract`] has the
//! nodes' value as sums over a row's numbers, by a choice; here is that the program's sum over all
//! experts is the same.
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::lemma_real_mul_comm,
    sum::{
        lemma_sum_range_ext, lemma_sum_range_one, lemma_sum_range_scale, lemma_sum_range_swap,
        sum_range,
    },
    vector::silu,
};
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

pub mod by_score;
pub mod choice;
pub mod contract;
pub mod gate;
pub mod gated_nodes;
pub mod int_tables;
pub mod nodes;
pub mod places;
pub mod program;
pub mod routed;
pub mod score;
pub mod score_shares;
pub mod shared;
pub mod shared_choice;
pub mod tile_calls;
pub mod tile_choices;
pub mod tile_list;
pub mod tile_sums;
pub mod tiled_alone;
pub mod tiled_call;
pub mod tiled_made;
pub mod tiled_row;
pub mod tiled_sum;
pub mod tiled_value;
pub mod tiled_fillings;
pub mod tiled_known;
pub mod weights;

verus! {

/// The sizes of the experts' matrices that a chip has.
pub ghost struct ExpertMatrixSizes {
    /// The experts of the arrays.
    pub count: u64,
    /// The numbers of a row.
    pub width: u64,
    /// The chip's part of the numbers inside an expert.
    pub inner: u64,
}

/// What the sum over a row's experts is of, on one chip.
pub ghost struct ExpertRow {
    /// The row.
    pub x: Tensor,
    /// The numbers of its experts.
    pub ids: Seq<int>,
    /// Their weights.
    pub weights: Tensor,
    /// Of each expert its gate matrix, then its up matrix, `inner` rows of `width` each.
    pub gate_up: Tensor,
    /// Of each expert its down matrix, `width` rows of `inner`.
    pub down: Tensor,
}

/// What choice `j` of a row gives to expert `e`: its weight, if that is its number.
pub(crate) open spec fn given_to(ids: Seq<int>, weights: Tensor, j: int, e: int) -> real {
    if ids[j] == e {
        weights[j]
    } else {
        0real
    }
}

/// What a row gives to expert `e`: the sum of its weights whose number that is.
pub(crate) open spec fn share_of(ids: Seq<int>, weights: Tensor, e: int) -> real {
    sum_range(|j: int| given_to(ids, weights, j, e), 0, ids.len() as int)
}

impl ExpertRow {
    /// The row through row `h` of the two matrices of expert `e`: the gate's rows come first.
    pub(crate) open spec fn through(self, s: ExpertMatrixSizes, e: int, h: int) -> real {
        sum_range(
            |k: int| self.x[k] * self.gate_up[(e * (2 * s.inner) + h) * s.width + k],
            0,
            s.width as int,
        )
    }

    /// Number `f` inside expert `e`.
    pub(crate) open spec fn inside(self, s: ExpertMatrixSizes, e: int, f: int) -> real {
        silu(self.through(s, e, f)) * self.through(s, e, s.inner + f)
    }

    /// Number `d` of what expert `e` makes of the row, as far as this chip has it.
    pub(crate) open spec fn result(self, s: ExpertMatrixSizes, e: int, d: int) -> real {
        sum_range(
            |f: int| self.inside(s, e, f) * self.down[(e * s.width + d) * s.inner + f],
            0,
            s.inner as int,
        )
    }

    /// What the row gives to expert `e`.
    pub(crate) open spec fn share(self, e: int) -> real {
        share_of(self.ids, self.weights, e)
    }

    /// Number `d` of the sum over all experts, as the program takes it.
    pub(crate) open spec fn over_experts(self, s: ExpertMatrixSizes, d: int) -> real {
        sum_range(|e: int| self.share(e) * self.result(s, e, d), 0, s.count as int)
    }

    /// The same sum over the row's choices.
    pub(crate) open spec fn over_choices(self, s: ExpertMatrixSizes, d: int) -> real {
        sum_range(
            |j: int| self.weights[j] * self.result(s, self.ids[j], d),
            0,
            self.ids.len() as int,
        )
    }

    /// Each choice is an expert of the arrays.
    pub(crate) open spec fn chosen_from(self, s: ExpertMatrixSizes) -> bool {
        forall|j: int| 0 <= j < self.ids.len() ==> 0 <= #[trigger] self.ids[j] < s.count
    }

    /// **Over all experts it is the sum over the choices.** An expert that the row takes twice has
    /// both weights.
    pub(crate) proof fn lemma_over_choices(self, s: ExpertMatrixSizes, d: int)
        requires
            self.chosen_from(s),
        ensures
            self.over_experts(s, d) == self.over_choices(s, d),
    {
        let (n, m) = (s.count as int, self.ids.len() as int);
        let both = |e: int, j: int| given_to(self.ids, self.weights, j, e) * self.result(s, e, d);
        let by_expert = |e: int| sum_range(|j: int| both(e, j), 0, m);
        let by_choice = |j: int| sum_range(|e: int| both(e, j), 0, n);
        let shares = |e: int| self.share(e) * self.result(s, e, d);
        assert forall|e: int| 0 <= e < n implies #[trigger] shares(e) == by_expert(e) by {
            let c = self.result(s, e, d);
            let (one, times) = (
                |j: int| given_to(self.ids, self.weights, j, e),
                |j: int| both(e, j),
            );
            assert forall|j: int| 0 <= j < m implies #[trigger] times(j) == c * one(j) by {
                lemma_real_mul_comm(given_to(self.ids, self.weights, j, e), c);
            }
            lemma_sum_range_scale(one, times, c, 0, m);
            lemma_real_mul_comm(self.share(e), c);
        }
        lemma_sum_range_ext(shares, by_expert, 0, n);
        lemma_sum_range_swap(both, n, m);
        let choices = |j: int| self.weights[j] * self.result(s, self.ids[j], d);
        assert forall|j: int| 0 <= j < m implies #[trigger] by_choice(j) == choices(j) by {
            let column = |e: int| both(e, j);
            let k = self.ids[j];
            assert forall|e: int| 0 <= e < n && e != k implies #[trigger] column(e) == 0real by {
                assert(given_to(self.ids, self.weights, j, e) == 0real);
            }
            lemma_sum_range_one(column, 0, n, k);
        }
        lemma_sum_range_ext(by_choice, choices, 0, m);
    }
}

} // verus!
