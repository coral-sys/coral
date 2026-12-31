//! **Whole experts, some on each GPU.** `expert-product` gives a row of zeros for a taken expert
//! whose matrix it does not have. So if each expert is on exactly one GPU, that GPU computes the
//! expert's rows of the result, and every other GPU adds zeros to them.
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::cuts::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_index_digits, lemma_nat_distrib, lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_math::linalg::xmv;
#[cfg(verus_keep_ghost)]
use coral_math::partition::{lemma_parts_are_runs, lemma_run_parts, lemma_runs_cover, run_parts};
#[cfg(verus_keep_ghost)]
use coral_math::runs::{lemma_runs_scaled, lemma_scale_mono, scaled};
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_ext, lemma_sum_range_one, lemma_sum_range_zero, sum_range};
#[cfg(verus_keep_ghost)]
use coral_op_dense::experts::product::*;
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{by_row, lemma_by_row_at, lemma_by_row_len};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::in_some_part;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{zero_tensor, Tensor};
use vstd::prelude::*;

verus! {

/// The words of `expert-product` that are the same on every GPU, and the first expert of the
/// unsplit product.
pub ghost struct WholeExperts {
    /// How many experts the model has.
    pub experts: nat,
    /// How many a row takes.
    pub chosen: nat,
    /// The columns of a matrix.
    pub inner: nat,
    /// Its rows.
    pub out: nat,
    /// 1 if each taken expert has an input row of its own.
    pub own: nat,
    /// The first expert of the unsplit product.
    pub from: nat,
    /// The number format of the result.
    pub format: nat,
}

impl WholeExperts {
    /// The operator's words for the experts `from .. from + count`, all in one weight.
    // verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
    pub open spec fn words(self, from: nat, count: nat) -> Seq<nat> {
        seq![self.experts, self.chosen, self.inner, self.out, self.own, from, count, 1, self.format]
    }

    /// The entries of one expert's matrix.
    // verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
    pub open spec fn matrix(self) -> nat {
        self.out * self.inner
    }

    /// The words of part `k`, whose experts are the units `b[k] .. b[k + 1]`, each of `w` experts.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; the law's lemma unfolds it
    pub open spec fn part(self, b: Seq<nat>, w: nat, k: int) -> Seq<nat> {
        self.words(self.from + b[k] * w, ((b[k + 1] - b[k]) * w) as nat)
    }

    /// How the weight is cut: it is one row, and a unit of the axis has `w` whole matrices.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; the law's lemma unfolds it
    pub open spec fn cuts(self, b: Seq<nat>, w: nat) -> Cuts {
        Cuts { rows: 1, w: w * self.matrix(), b }
    }
}

/// What part `k` reads: the rows and the numbers of the taken experts whole, and its own experts'
/// matrices.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; the law's lemma unfolds it
pub open spec fn part_reads(
    z: WholeExperts,
    b: Seq<nat>,
    w: nat,
    cs: Seq<Seq<Tensor>>,
    k: int,
) -> Seq<Seq<Tensor>> {
    seq![cs[0], cs[1], seq![z.cuts(b, w).cut(cs[2][0], k)]]
}

/// Row `j` of a product with the experts `from .. from + count`: the matrix of the `j`-th taken
/// expert times its input row if that expert is one of them, and zeros if not.
proof fn lemma_row_here(z: WholeExperts, from: nat, count: nat, ins: Seq<Seq<Tensor>>, j: nat)
    ensures
        ({
            let b = ins[1][0][j as int].floor() - from;
            expert_row(z.words(from, count), ins, j) == if 0 <= b < count {
                xmv(
                    row(ins[2][0], z.matrix(), b as nat),
                    z.out,
                    z.inner,
                    row(
                        ins[0][0],
                        z.inner,
                        if z.own == 1 {
                            j
                        } else {
                            0
                        },
                    ),
                )
            } else {
                zero_tensor(z.out)
            }
        }),
{
    let b = ins[1][0][j as int].floor() - from;
    vstd::arithmetic::div_mod::lemma_div_basics(count as int);
    assert(part_size(z.words(from, count)) == count);
    if 0 <= b < count {
        vstd::arithmetic::div_mod::lemma_basic_div(b, count as int);
        vstd::arithmetic::div_mod::lemma_small_mod(b as nat, count);
    }
}

/// **A part's matrix of an expert is the whole's of the same expert.** `e` counts from the first
/// expert of the whole.
proof fn lemma_same_matrix(z: WholeExperts, b: Seq<nat>, w: nat, t: Tensor, k: int, e: nat)
    requires
        z.cuts(b, w).wf(),
        0 <= k < z.cuts(b, w).n(),
        t.len() == z.cuts(b, w).width(),
        b[k] * w <= e < b[k + 1] * w,
    ensures
        row(z.cuts(b, w).cut(t, k), z.matrix(), (e - b[k] * w) as nat) == row(t, z.matrix(), e),
{
    let (c, one, first) = (z.cuts(b, w), z.matrix(), b[k] * w);
    let (at, count, all) = ((e - first) as nat, ((b[k + 1] - b[k]) * w) as nat, c.extent() * w);
    let s = c.cut(t, k);
    lemma_cut_bounds(c, k);
    lemma_scale_mono(b[k], b[k + 1], w);
    lemma_scale_mono(b[k + 1], c.extent(), w);
    vstd::arithmetic::mul::lemma_mul_is_associative(b[k] as int, w as int, one as int);
    vstd::arithmetic::mul::lemma_mul_is_associative(b[k + 1] - b[k], w as int, one as int);
    vstd::arithmetic::mul::lemma_mul_is_associative(c.extent() as int, w as int, one as int);
    lemma_one_row_cut(c, t, k);
    lemma_row(s, count, one, at);
    lemma_row(t, all, one, e);
    lemma_nat_distrib(e, first, at, one);
    assert forall|i: int| 0 <= i < one implies row(s, one, at)[i] == row(t, one, e)[i] by {
        assert(row(s, one, at)[i] == s[at * one + i]);
        assert(row(t, one, e)[i] == t[e * one + i]);
    }
    assert(row(s, one, at) =~= row(t, one, e));
}

/// `b` is a valid list of bounds: they cut the units of an axis into runs.
// verus-lint: allow(no-new-open-spec): what the bounds of a split are, which each split's lemma unfolds
pub open spec fn bounds_ok(b: Seq<nat>) -> bool {
    Cuts { rows: 1, w: 1, b }.wf()
}

/// Expert `e`, counted from the first expert of the whole, is one of part `k`'s.
#[verifier::opaque]
pub closed spec fn has_expert(b: Seq<nat>, w: nat, k: int, e: int) -> bool {
    b[k] * w <= e < b[k + 1] * w
}

/// A part has expert `e` exactly if `e`, counted from the part's own first expert, is below the
/// part's number of experts. A part has only experts of the whole.
pub proof fn lemma_own_count(b: Seq<nat>, w: nat, k: int, e: int)
    requires
        bounds_ok(b),
        0 <= k < b.len() - 1,
    ensures
        0 <= (b[k + 1] - b[k]) * w == b[k + 1] * w - b[k] * w,
        b[k + 1] * w <= b.last() * w,
        0 <= e - b[k] * w < (b[k + 1] - b[k]) * w <==> has_expert(b, w, k, e),
        has_expert(b, w, k, e) ==> 0 <= e < b.last() * w,
{
    lemma_cut_bounds(Cuts { rows: 1, w: 1, b }, k);
    lemma_scale_mono(b[k], b[k + 1], w);
    lemma_scale_mono(b[k + 1], b.last(), w);
    reveal(has_expert);
}

/// **Exactly one part, `k`, has expert `e`.**
pub proof fn lemma_one_holder(b: Seq<nat>, w: nat, e: int) -> (k: int)
    requires
        bounds_ok(b),
        0 <= e < b.last() * w,
    ensures
        0 <= k < b.len() - 1,
        has_expert(b, w, k, e),
        forall|q: int| 0 <= q < b.len() - 1 && q != k ==> !#[trigger] has_expert(b, w, q, e),
{
    let (n, s, parts) = ((b.len() - 1) as nat, scaled(b, w), run_parts(scaled(b, w)));
    reveal(has_expert);
    lemma_runs_scaled(b, n, w);
    lemma_run_parts(s, n);
    lemma_parts_are_runs(parts, s);
    lemma_runs_cover(parts, s);
    assert(in_some_part(parts, e as nat));
    let k = choose|k: int| 0 <= k < parts.len() && #[trigger] parts[k].contains(e as nat);
    assert(s[k] == b[k] * w && s[k + 1] == b[k + 1] * w);
    assert forall|q: int| 0 <= q < n && q != k implies !#[trigger] has_expert(b, w, q, e) by {
        assert(s[q] == b[q] * w && s[q + 1] == b[q + 1] * w);
        if has_expert(b, w, q, e) {
            assert(parts[q].contains(e as nat));
        }
    }
    k
}

/// Row `j` of part `k` is the whole's row `j` if the part has the taken expert, and zeros if not.
proof fn lemma_part_row(z: WholeExperts, b: Seq<nat>, w: nat, cs: Seq<Seq<Tensor>>, j: nat, k: int)
    requires
        z.cuts(b, w).wf(),
        cs[2][0].len() == z.cuts(b, w).width(),
        0 <= k < z.cuts(b, w).n(),
    ensures
        expert_row(z.part(b, w, k), part_reads(z, b, w, cs, k), j) == if has_expert(
            b,
            w,
            k,
            cs[1][0][j as int].floor() - z.from,
        ) {
            expert_row(z.words(z.from, z.cuts(b, w).extent() * w), cs, j)
        } else {
            zero_tensor(z.out)
        },
{
    let e = cs[1][0][j as int].floor() - z.from;
    lemma_own_count(b, w, k, e);
    lemma_row_here(z, z.from, z.cuts(b, w).extent() * w, cs, j);
    let ins = part_reads(z, b, w, cs, k);
    lemma_row_here(z, z.from + b[k] * w, ((b[k + 1] - b[k]) * w) as nat, ins, j);
    // The part counts the same expert from its own first expert.
    assert(ins[0] == cs[0] && ins[1] == cs[1] && ins[2][0] == z.cuts(b, w).cut(cs[2][0], k));
    assert(ins[1][0][j as int].floor() - (z.from + b[k] * w) == e - b[k] * w);
    if has_expert(b, w, k, e) {
        assert(b[k] * w <= e < b[k + 1] * w) by {
            reveal(has_expert);
        }
        lemma_same_matrix(z, b, w, cs[2][0], k, e as nat);
    }
}

/// **Entry `r` of row `j` is the sum of the parts' entries there**: one part has the expert, and
/// the others add zeros.
proof fn lemma_row_adds(z: WholeExperts, b: Seq<nat>, w: nat, cs: Seq<Seq<Tensor>>, j: nat, r: int)
    requires
        z.cuts(b, w).wf(),
        cs[2][0].len() == z.cuts(b, w).width(),
        0 <= r < z.out,
    ensures
        expert_row(z.words(z.from, z.cuts(b, w).extent() * w), cs, j)[r] == sum_range(
            |k: int| expert_row(z.part(b, w, k), part_reads(z, b, w, cs, k), j)[r],
            0,
            z.cuts(b, w).n() as int,
        ),
{
    let (n, all, e) = (
        z.cuts(b, w).n(),
        z.cuts(b, w).extent() * w,
        cs[1][0][j as int].floor() - z.from,
    );
    let y = expert_row(z.words(z.from, all), cs, j);
    let f = |k: int| expert_row(z.part(b, w, k), part_reads(z, b, w, cs, k), j)[r];
    assert forall|k: int| 0 <= k < n implies #[trigger] f(k) == if has_expert(b, w, k, e) {
        y[r]
    } else {
        0real
    } by {
        lemma_part_row(z, b, w, cs, j, k);
    }
    if 0 <= e < all {
        let k = lemma_one_holder(b, w, e);
        assert forall|q: int| 0 <= q < n && q != k implies #[trigger] f(q) == 0real by {
            assert(!has_expert(b, w, q, e));
        }
        lemma_sum_range_one(f, 0, n as int, k);
    } else {
        assert forall|k: int| 0 <= k < n implies #[trigger] f(k) == 0real by {
            lemma_own_count(b, w, k, e);
        }
        lemma_row_here(z, z.from, all, cs, j);
        lemma_sum_range_zero(f, 0, n as int);
    }
}

/// **The whole has a value exactly if part `k` has one**, for a weight as long as all the parts'
/// together.
pub proof fn lemma_part_fits(z: WholeExperts, b: Seq<nat>, w: nat, cs: Seq<Seq<Tensor>>, k: int)
    requires
        z.cuts(b, w).wf(),
        0 <= k < z.cuts(b, w).n(),
        cs.len() == 3 && cs[2].len() == 1,
        cs[2][0].len() == z.cuts(b, w).width(),
    ensures
        expert_product_exact(z.words(z.from, z.cuts(b, w).extent() * w), cs) is Some
            <==> expert_product_exact(z.part(b, w, k), part_reads(z, b, w, cs, k)) is Some,
{
    let (c, one, ins) = (z.cuts(b, w), z.matrix(), part_reads(z, b, w, cs, k));
    let count = ((b[k + 1] - b[k]) * w) as nat;
    vstd::arithmetic::mul::lemma_mul_is_associative(b[k + 1] - b[k], w as int, one as int);
    vstd::arithmetic::mul::lemma_mul_is_associative(c.extent() as int, w as int, one as int);
    lemma_cut_bounds(c, k);
    lemma_one_row_cut(c, cs[2][0], k);
    lemma_fits_one_weight(z.words(z.from, c.extent() * w), cs);
    lemma_fits_one_weight(z.part(b, w, k), ins);
    reveal(expert_product_exact);
}

/// If the whole has a value, there are three inputs of one tensor each, and the weight is as long
/// as all the parts' together.
pub proof fn lemma_whole_shape(z: WholeExperts, b: Seq<nat>, w: nat, cs: Seq<Seq<Tensor>>)
    requires
        expert_product_exact(z.words(z.from, z.cuts(b, w).extent() * w), cs) is Some,
    ensures
        cs.len() == 3 && forall|i: int| 0 <= i < 3 ==> (#[trigger] cs[i]).len() == 1,
        cs[2][0].len() == z.cuts(b, w).width(),
{
    let c = z.cuts(b, w);
    vstd::arithmetic::mul::lemma_mul_is_associative(c.extent() as int, w as int, z.matrix() as int);
    lemma_fits_one_weight(z.words(z.from, c.extent() * w), cs);
    reveal(expert_product_exact);
}

/// **The parts add up to the whole, number for number.** If the whole has a value, so has each
/// part.
pub proof fn lemma_experts_add(z: WholeExperts, b: Seq<nat>, w: nat, cs: Seq<Seq<Tensor>>)
    requires
        z.cuts(b, w).wf(),
        expert_product_exact(z.words(z.from, z.cuts(b, w).extent() * w), cs) is Some,
    ensures
        ({
            let y = expert_product_exact(z.words(z.from, z.cuts(b, w).extent() * w), cs)->Some_0;
            let part = |k: int| expert_product_exact(z.part(b, w, k), part_reads(z, b, w, cs, k));
            &&& y.len() == z.chosen * z.out
            &&& forall|k: int|
                0 <= k < z.cuts(b, w).n() ==> (#[trigger] part(k) matches Some(t) && t.len()
                    == z.chosen * z.out)
            &&& forall|i: int|
                0 <= i < y.len() ==> #[trigger] y[i] == sum_range(
                    |k: int| part(k)->Some_0[i],
                    0,
                    z.cuts(b, w).n() as int,
                )
        }),
{
    let (n, all) = (z.cuts(b, w).n(), z.words(z.from, z.cuts(b, w).extent() * w));
    let y = expert_product_exact(all, cs)->Some_0;
    let part = |k: int| expert_product_exact(z.part(b, w, k), part_reads(z, b, w, cs, k));
    let whole_row = |j: nat| expert_row(all, cs, j);
    let part_row = |k: int, j: nat| expert_row(z.part(b, w, k), part_reads(z, b, w, cs, k), j);
    lemma_whole_shape(z, b, w, cs);
    assert(y == by_row(z.chosen, z.out, whole_row)) by {
        reveal(expert_product_exact);
    }
    lemma_by_row_len(z.chosen, z.out, whole_row);
    assert forall|k: int| 0 <= k < n implies #[trigger] part(k) == Some(
        by_row(z.chosen, z.out, |j: nat| part_row(k, j)),
    ) && part(k)->Some_0.len() == z.chosen * z.out by {
        lemma_part_fits(z, b, w, cs, k);
        reveal(expert_product_exact);
        coral_op_dense::places::lemma_by_row_ext(
            z.chosen,
            z.out,
            |j: nat| expert_row(z.part(b, w, k), part_reads(z, b, w, cs, k), j),
            |j: nat| part_row(k, j),
        );
        lemma_by_row_len(z.chosen, z.out, |j: nat| part_row(k, j));
    }
    assert forall|i: int| 0 <= i < y.len() implies #[trigger] y[i] == sum_range(
        |k: int| part(k)->Some_0[i],
        0,
        n as int,
    ) by {
        lemma_index_digits(i as nat, z.chosen, z.out);
        let (j, r) = ((i / z.out as int) as nat, (i % z.out as int) as nat);
        lemma_by_row_at(z.chosen, z.out, whole_row, j, r);
        lemma_row_adds(z, b, w, cs, j, r as int);
        let f = |k: int| expert_row(z.part(b, w, k), part_reads(z, b, w, cs, k), j)[r as int];
        let g = |k: int| part(k)->Some_0[i];
        assert forall|k: int| 0 <= k < n implies #[trigger] f(k) == g(k) by {
            assert(part(k) == Some(by_row(z.chosen, z.out, |j: nat| part_row(k, j))));
            lemma_by_row_at(z.chosen, z.out, |j: nat| part_row(k, j), j, r);
        }
        lemma_sum_range_ext(f, g, 0, n as int);
    }
}

} // verus!
