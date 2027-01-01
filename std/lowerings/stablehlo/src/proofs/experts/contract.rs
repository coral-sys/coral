//! **The contract's side of a routed sum**: the nodes that `compose/experts.rs` finds, by the exact
//! value of each. On a chip two slices cut the gate and the up matrices out of one array, two
//! products take the row through them, the gate lets one through by the other, and a product takes
//! that back; `coral/add` adds the chips' parts up, and `coral/expert-sum` weighs the sum.
#[cfg(verus_keep_ghost)]
use super::{ExpertRow, ExpertMatrixSizes};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::{lemma_digits, lemma_real_mul_comm, lemma_row, row},
    linalg::{lemma_xmv, lemma_xwsum, xmv},
    sum::{lemma_sum_range_ext, lemma_sum_range_scale, lemma_sum_range_swap, sum_range},
    vector::silu,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    activation::{gated_silu_exact, GatedSilu},
    copy::{columns_of, slice_exact, Slice},
    experts::{
        names_experts,
        product::{
            expert_block, expert_product_exact, expert_row, lemma_fits_one_weight, part_size,
            ExpertProduct,
        },
        sum::{expert_sum_exact, ExpertSum},
    },
    linear::{add_exact, added, Add},
    places::{lemma_by_row_at, lemma_by_row_len},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_basic_div, lemma_div_basics, lemma_small_mod},
    mul::{
        lemma_mul_is_associative, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
    },
};
use vstd::prelude::*;

verus! {

/// The words that the nodes share.
pub ghost struct RoutedWords {
    /// The experts that a row can take: the arrays may have more, which are not read.
    pub experts: nat,
    /// How many a row takes.
    pub chosen: nat,
    /// The numbers of a row.
    pub width: nat,
    /// A chip's part of the numbers inside an expert.
    pub inner: nat,
    /// The number format's word.
    pub format: nat,
}

impl RoutedWords {
    /// The numbers of one of an expert's matrices.
    pub(crate) open spec fn half(self) -> nat {
        self.inner * self.width
    }

    /// The words of the slice that takes the matrices from number `first` of each expert's two.
    pub(crate) open spec fn cut(self, first: nat) -> Seq<nat> {
        seq![self.experts, self.half() * 2, first, self.half()]
    }

    /// The words of the products into an expert.
    pub(crate) open spec fn forth(self) -> Seq<nat> {
        seq![self.experts, self.chosen, self.width, self.inner, 0, 0, self.experts, 1, self.format]
    }

    /// The words of the product back.
    pub(crate) open spec fn back(self) -> Seq<nat> {
        seq![self.experts, self.chosen, self.inner, self.width, 1, 0, self.experts, 1, self.format]
    }
}

/// One tensor an operand.
pub(crate) open spec fn alone(ts: Seq<Tensor>) -> Seq<Seq<Tensor>> {
    ts.map_values(|t: Tensor| seq![t])
}

/// The row's numbers inside its experts, by one of the two matrices.
pub(crate) open spec fn into(
    z: RoutedWords,
    first: nat,
    x: Tensor,
    ids: Tensor,
    gate_up: Tensor,
) -> Option<Tensor> {
    match Slice::exact(z.cut(first), alone(seq![gate_up])) {
        Some(m) => ExpertProduct::exact(z.forth(), alone(seq![x, ids, m])),
        None => None,
    }
}

/// **A chip's part**: what its nodes make of the row, the experts' numbers and its two arrays.
pub(crate) open spec fn part_of(
    z: RoutedWords,
    x: Tensor,
    ids: Tensor,
    gate_up: Tensor,
    down: Tensor,
) -> Option<Tensor> {
    match (into(z, 0, x, ids, gate_up), into(z, z.half(), x, ids, gate_up)) {
        (Some(gate), Some(up)) => match GatedSilu::exact(
            seq![z.chosen * z.inner, z.format],
            alone(seq![gate, up]),
        ) {
            Some(inner) => ExpertProduct::exact(z.back(), alone(seq![inner, ids, down])),
            None => None,
        },
        _ => None,
    }
}

/// **The whole**: the parts added up, and the sum weighed.
pub(crate) open spec fn weighed(z: RoutedWords, weights: Tensor, parts: Seq<Tensor>) -> Option<
    Tensor,
> {
    match Add::exact(seq![z.chosen * z.width, parts.len(), z.format], alone(parts)) {
        Some(sum) => ExpertSum::exact(seq![z.chosen, z.width, z.format], alone(seq![weights, sum])),
        None => None,
    }
}

/// Number `k` of a slice's row `r`.
proof fn lemma_cut_at(z: RoutedWords, first: nat, gate_up: Tensor, r: nat, k: nat)
    requires
        slice_exact(z.cut(first), alone(seq![gate_up])) is Some,
        first + z.half() <= z.half() * 2,
        r < z.experts,
        k < z.half(),
    ensures
        slice_exact(z.cut(first), alone(seq![gate_up]))->0[(r * z.half() + k) as int] == gate_up[(r
            * (z.half() * 2) + first + k) as int],
{
    let (n, both, half) = (z.experts, z.half() * 2, z.half());
    let ins = alone(seq![gate_up]);
    assert(ins[0][0] == gate_up);
    let f = |r: nat| columns_of(row(ins[0][0], both, r), first, half);
    lemma_by_row_at(n, half, f, r, k);
    lemma_row(gate_up, n, both, r);
}

/// Number `q` of what a product makes for choice `j`: row `q` of the matrix of the expert that the
/// choice names, with the row that is the choice's or all choices'.
proof fn lemma_product_at(w: Seq<nat>, x: Tensor, ids: Tensor, m: Tensor, j: nat, q: nat)
    requires
        w.len() == 9 && w[5] == 0 && w[6] == w[0] && w[7] == 1,
        expert_product_exact(w, alone(seq![x, ids, m])) is Some,
        j < w[1],
        q < w[3],
    ensures
        ids.len() == w[1],
        0 <= ids[j as int].floor() < w[0],
        ids[j as int] == ids[j as int].floor() as real,
        expert_product_exact(w, alone(seq![x, ids, m]))->0.len() == w[1] * w[3],
        expert_product_exact(w, alone(seq![x, ids, m]))->0[(j * w[3] + q) as int] == sum_range(
            |k: int|
                m[(ids[j as int].floor() * w[3] + q) * w[2] + k] * x[(if w[4] == 1 {
                    j as int
                } else {
                    0
                }) * w[2] + k],
            0,
            w[2] as int,
        ),
{
    let ins = alone(seq![x, ids, m]);
    let (n, inner, out) = (w[0], w[2], w[3]);
    let e = ids[j as int].floor();
    let at = if w[4] == 1 {
        j
    } else {
        0nat
    };
    assert(ins.len() == 3 && ins[0] == seq![x] && ins[1] == seq![ids] && ins[2] == seq![m]);
    lemma_fits_one_weight(w, ins);
    reveal(expert_product_exact);
    assert(0 <= e < n && ids[j as int] == e as real) by {
        reveal(names_experts);
        assert(ins[1][0][j as int] == ids[j as int]);
    }
    let f = |j: nat| expert_row(w, ins, j);
    lemma_by_row_len(w[1], out, f);
    lemma_by_row_at(w[1], out, f, j, q);
    lemma_div_basics(n as int);
    assert(part_size(w) == n);
    lemma_basic_div(e, n as int);
    lemma_small_mod(e as nat, n);
    let (block, line) = (row(m, out * inner, e as nat), row(x, inner, at));
    assert(expert_block(w, ins, e) == block);
    assert(f(j) == xmv(block, out, inner, line));
    lemma_row(m, n, out * inner, e as nat);
    lemma_row(
        x,
        if w[4] == 1 {
            w[1]
        } else {
            1
        },
        inner,
        at,
    );
    lemma_xmv(block, out, inner, line, q);
    let own = |k: int| block[q * inner + k] * line[k];
    let said = |k: int| m[(e * out + q) * inner + k] * x[at * inner + k];
    assert forall|k: int| 0 <= k < inner implies #[trigger] own(k) == said(k) by {
        lemma_digits(q, out, k as nat, inner);
        lemma_mul_is_associative(e, out as int, inner as int);
        lemma_mul_is_distributive_add_other_way(inner as int, e * out, q as int);
    }
    lemma_sum_range_ext(own, said, 0, inner as int);
}

/// Where number `k` of row `f` of a cut matrix stands among an expert's two.
pub(crate) proof fn lemma_cut_place(z: RoutedWords, second: bool, e: int, f: int, k: int)
    ensures
        e * (z.half() * 2) + (if second {
            z.half() as int
        } else {
            0
        }) + (f * z.width + k) == (e * (2 * z.inner) + (if second {
            z.inner + f
        } else {
            f
        })) * z.width + k,
        (e * z.inner + f) * z.width + k == e * z.half() + (f * z.width + k),
{
    let (i, d) = (z.inner as int, z.width as int);
    lemma_mul_is_associative(2, i, d);
    lemma_mul_is_commutative(i * d, 2);
    lemma_mul_is_associative(e, 2 * i, d);
    lemma_mul_is_associative(e, i, d);
    lemma_mul_is_distributive_add_other_way(d, e * (2 * i), i + f);
    lemma_mul_is_distributive_add_other_way(d, e * (2 * i), f);
    lemma_mul_is_distributive_add_other_way(d, i, f);
    lemma_mul_is_distributive_add_other_way(d, e * i, f);
}

/// The row's experts by their numbers, as real numbers.
pub(crate) open spec fn in_reals(ids: Seq<int>) -> Tensor {
    ids.map_values(|n: int| n as real)
}

/// What the row is through one of the two matrices, for choice `j`.
proof fn lemma_into_at(
    z: RoutedWords,
    s: ExpertMatrixSizes,
    t: ExpertRow,
    second: bool,
    j: nat,
    f: nat,
)
    requires
        s.width == z.width && s.inner == z.inner,
        t.ids.len() == z.chosen,
        j < z.chosen,
        f < z.inner,
        into(
            z,
            if second {
                z.half()
            } else {
                0
            },
            t.x,
            in_reals(t.ids),
            t.gate_up,
        ) is Some,
    ensures
        ({
            let made = into(
                z,
                if second {
                    z.half()
                } else {
                    0
                },
                t.x,
                in_reals(t.ids),
                t.gate_up,
            )->0;
            &&& 0 <= t.ids[j as int] < z.experts
            &&& made.len() == z.chosen * z.inner
            &&& made[(j * z.inner + f) as int] == t.through(
                s,
                t.ids[j as int],
                if second {
                    (z.inner + f) as int
                } else {
                    f as int
                },
            )
        }),
{
    let first = if second {
        z.half()
    } else {
        0
    };
    let (ids, e) = (in_reals(t.ids), t.ids[j as int]);
    let m = slice_exact(z.cut(first), alone(seq![t.gate_up]))->0;
    lemma_product_at(z.forth(), t.x, ids, m, j, f);
    assert(ids[j as int] == e as real && (e as real).floor() == e);
    let h = if second {
        (z.inner + f) as int
    } else {
        f as int
    };
    let own = |k: int| m[(e * z.inner + f) * z.width + k] * t.x[0 * z.width + k];
    let said = |k: int| t.x[k] * t.gate_up[(e * (2 * s.inner) + h) * s.width + k];
    assert forall|k: int| 0 <= k < z.width implies #[trigger] own(k) == said(k) by {
        lemma_cut_place(z, second, e, f as int, k);
        lemma_digits(f, z.inner, k as nat, z.width);
        lemma_cut_at(z, first, t.gate_up, e as nat, (f * z.width + k) as nat);
        lemma_real_mul_comm(t.x[k], t.gate_up[(e * (2 * s.inner) + h) * s.width + k]);
    }
    lemma_sum_range_ext(own, said, 0, z.width as int);
}

/// **A chip's part by its numbers**: for choice `j` what the expert that it names makes of the row.
pub(crate) proof fn lemma_part_at(
    z: RoutedWords,
    s: ExpertMatrixSizes,
    t: ExpertRow,
    j: nat,
    d: nat,
)
    requires
        s.width == z.width && s.inner == z.inner,
        t.ids.len() == z.chosen,
        j < z.chosen,
        d < z.width,
        part_of(z, t.x, in_reals(t.ids), t.gate_up, t.down) is Some,
    ensures
        part_of(z, t.x, in_reals(t.ids), t.gate_up, t.down)->0.len() == z.chosen * z.width,
        part_of(z, t.x, in_reals(t.ids), t.gate_up, t.down)->0[(j * z.width + d) as int]
            == t.result(s, t.ids[j as int], d as int),
        0 <= t.ids[j as int] < z.experts,
{
    let (ids, e) = (in_reals(t.ids), t.ids[j as int]);
    let gate = into(z, 0, t.x, ids, t.gate_up)->0;
    let up = into(z, z.half(), t.x, ids, t.gate_up)->0;
    let ins = alone(seq![gate, up]);
    let inner = gated_silu_exact(seq![z.chosen * z.inner, z.format], ins)->0;
    assert(ins[0][0] == gate && ins[1][0] == up);
    lemma_product_at(z.back(), inner, ids, t.down, j, d);
    assert(ids[j as int] == e as real && (e as real).floor() == e);
    let own = |k: int| t.down[(e * z.width + d) * z.inner + k] * inner[j * z.inner + k];
    let said = |f: int| t.inside(s, e, f) * t.down[(e * s.width + d) * s.inner + f];
    assert forall|k: int| 0 <= k < z.inner implies #[trigger] own(k) == said(k) by {
        lemma_into_at(z, s, t, false, j, k as nat);
        lemma_into_at(z, s, t, true, j, k as nat);
        lemma_digits(j, z.chosen, k as nat, z.inner);
        assert(inner[j * z.inner + k] == t.inside(s, e, k));
        lemma_real_mul_comm(t.inside(s, e, k), t.down[(e * s.width + d) * s.inner + k]);
    }
    lemma_sum_range_ext(own, said, 0, z.inner as int);
}

/// The parts of a row on all chips, by the chip.
pub(crate) open spec fn parts_by_chip(
    z: RoutedWords,
    t: spec_fn(int) -> ExpertRow,
    chips: nat,
) -> Seq<Tensor> {
    Seq::new(chips, |p: int| part_of(z, t(p).x, in_reals(t(p).ids), t(p).gate_up, t(p).down)->0)
}

/// **Weighed behind the sum over the chips, or before it**: the contract's number `d` is the sum
/// over the chips of what each has weighed, where all have the same weights.
pub(crate) proof fn lemma_weighed_at(
    z: RoutedWords,
    s: ExpertMatrixSizes,
    t: spec_fn(int) -> ExpertRow,
    weights: Tensor,
    chips: nat,
    d: nat,
)
    requires
        s.width == z.width && s.inner == z.inner,
        d < z.width,
        forall|p: int|
            #![trigger t(p)]
            0 <= p < chips ==> t(p).ids.len() == z.chosen && t(p).weights == weights && part_of(
                z,
                t(p).x,
                in_reals(t(p).ids),
                t(p).gate_up,
                t(p).down,
            ) is Some,
        weighed(z, weights, parts_by_chip(z, t, chips)) is Some,
    ensures
        weighed(z, weights, parts_by_chip(z, t, chips))->0.len() == z.width,
        weighed(z, weights, parts_by_chip(z, t, chips))->0[d as int] == sum_range(
            |p: int| t(p).over_choices(s, d as int),
            0,
            chips as int,
        ),
{
    reveal(add_exact);
    reveal(expert_sum_exact);
    let parts = parts_by_chip(z, t, chips);
    let ins = alone(parts);
    let sum = add_exact(seq![z.chosen * z.width, chips, z.format], ins)->0;
    let of = alone(seq![weights, sum]);
    assert(of[0][0] == weights && of[1][0] == sum);
    lemma_xwsum(weights, sum, z.width, d);
    let (m, n, dd) = (z.chosen as int, chips as int, d as int);
    let each = |j: int, p: int| weights[j] * t(p).result(s, t(p).ids[j], dd);
    let whole = |j: int| weights[j] * sum[j * z.width + d];
    let by_choice = |j: int| sum_range(|p: int| each(j, p), 0, n);
    assert forall|j: int| 0 <= j < m implies #[trigger] whole(j) == by_choice(j) by {
        lemma_digits(j as nat, z.chosen, d, z.width);
        let k = j * z.width + d;
        let (terms, times) = (|p: int| ins[p][0][k], |p: int| each(j, p));
        assert(sum[k] == sum_range(terms, 0, n));
        assert forall|p: int| 0 <= p < n implies #[trigger] times(p) == weights[j] * terms(p) by {
            let r = t(p);
            assert(r.ids.len() == z.chosen);
            lemma_part_at(z, s, r, j as nat, d);
            assert(ins[p][0] == parts[p]);
        }
        lemma_sum_range_scale(terms, times, weights[j], 0, n);
    }
    lemma_sum_range_ext(whole, by_choice, 0, m);
    lemma_sum_range_swap(each, m, n);
    let by_chip = |p: int| sum_range(|j: int| each(j, p), 0, m);
    let said = |p: int| t(p).over_choices(s, dd);
    assert forall|p: int| 0 <= p < n implies #[trigger] by_chip(p) == said(p) by {
        let r = t(p);
        assert(r.weights == weights && r.ids.len() == z.chosen);
        lemma_sum_range_ext(
            |j: int| each(j, p),
            |j: int| r.weights[j] * r.result(s, r.ids[j], dd),
            0,
            m,
        );
    }
    lemma_sum_range_ext(by_chip, said, 0, n);
}

} // verus!
