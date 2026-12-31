//! The mathematics of the two splits of a matrix-vector product, by rows (an output split) and by
//! columns (a reduction split), over `coral-math`'s `xmv`. No op's meaning is defined here: a slice
//! is described by its entries.
//!
//! A split counts its axis in units, such as attention heads or single columns. If one unit has `w`
//! entries, the units `b[k] .. b[k + 1]` of part `k` are the entries `b[k] * w .. b[k + 1] * w`
//! (`coral_math::runs`).
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_nat_distrib, lemma_row};
#[cfg(verus_keep_ghost)]
use coral_math::linalg::{lemma_xmv, xmv};
#[cfg(verus_keep_ghost)]
use coral_math::partition::{lemma_runs_mono, runs_wf};
#[cfg(verus_keep_ghost)]
use coral_math::runs::{lemma_run_len, lemma_scale_mono, lemma_sum_runs, lemma_swap};
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_ext, lemma_sum_range_shift, sum_range};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{zero_tensor, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::slice_len;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Slices
/// **Core's slice length is the length of the run**: for an input of `extent` units of `w` entries,
/// the slice of run `k` has the run's `(hi - lo) * w` entries. The division in `slice_len` leaves
/// no remainder.
pub proof fn lemma_slice_len(extent: nat, w: nat, parts: Seq<ISet<nat>>, k: int, lo: nat, hi: nat)
    requires
        extent > 0,
        0 <= k < parts.len(),
        lo <= hi,
        forall|x: nat| #[trigger] parts[k].contains(x) <==> lo <= x < hi,
    ensures
        slice_len(extent * w, extent, parts, k) == (hi - lo) * w,
{
    lemma_run_len(parts[k], lo, hi);
    let m = (hi - lo) as nat;
    lemma_swap(extent, m, w);
    vstd::arithmetic::mul::lemma_mul_is_associative(extent as int, m as int, w as int);
    vstd::arithmetic::mul::lemma_mul_is_associative(extent as int, w as int, m as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(m as int, w as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(extent as int, (m * w) as int);
    vstd::arithmetic::div_mod::lemma_div_by_multiple((m * w) as int, extent as int);
}

/// A slice of zeros is zeros.
pub proof fn lemma_zero_run(n: nat, lo: nat, hi: nat)
    requires
        lo <= hi <= n,
    ensures
        zero_tensor(n).subrange(lo as int, hi as int) == zero_tensor((hi - lo) as nat),
{
    assert(zero_tensor(n).subrange(lo as int, hi as int) =~= zero_tensor((hi - lo) as nat));
}

/// A matrix-vector product: the matrix `m`, `rows` by `cols`, times `x`.
#[verifier::ext_equal]
pub ghost struct MatVec {
    /// The matrix, row after row.
    pub m: Seq<real>,
    /// Its rows.
    pub rows: nat,
    /// Its columns.
    pub cols: nat,
    /// The vector.
    pub x: Seq<real>,
}

impl MatVec {
    /// The matrix and the vector have the lengths that `rows` and `cols` give.
    // verus-lint: allow(no-new-open-spec): arithmetic of one product's halves, unfolded by both of its splits
    pub open spec fn fits(self) -> bool {
        self.m.len() == self.rows * self.cols && self.x.len() == self.cols
    }

    /// The product.
    // verus-lint: allow(no-new-open-spec): arithmetic of one product's halves, unfolded by both of its splits
    pub open spec fn value(self) -> Seq<real> {
        xmv(self.m, self.rows, self.cols, self.x)
    }

    /// Term `j` of entry `r` of the result.
    // verus-lint: allow(no-new-open-spec): arithmetic of one product's halves, unfolded by both of its splits
    pub open spec fn term(self, r: int) -> spec_fn(int) -> real {
        |j: int| self.m[r * self.cols + j] * self.x[j]
    }
}

// ---------------------------------------------------------------- The output split
/// The part that has the rows `lo .. hi` of the matrix, times the whole vector.
// verus-lint: allow(no-new-open-spec): arithmetic of one product's halves, unfolded by both of its splits
pub open spec fn rows_product(p: MatVec, lo: nat, hi: nat) -> MatVec {
    MatVec {
        m: p.m.subrange((lo * p.cols) as int, (hi * p.cols) as int),
        rows: (hi - lo) as nat,
        ..p
    }
}

/// Entry `i` of the product over the rows `lo .. hi` is entry `lo + i` of the whole.
proof fn lemma_rows_entry(p: MatVec, lo: nat, hi: nat, i: nat)
    requires
        p.fits(),
        lo <= hi <= p.rows,
        i < hi - lo,
    ensures
        rows_product(p, lo, hi).fits(),
        rows_product(p, lo, hi).value().len() == hi - lo,
        rows_product(p, lo, hi).value()[i as int] == p.value()[(lo + i) as int],
{
    let q = rows_product(p, lo, hi);
    let (s, n, cols) = (q.m, q.rows, p.cols);
    lemma_scale_mono(lo, hi, cols);
    lemma_scale_mono(hi, p.rows, cols);
    lemma_xmv(s, n, cols, p.x, i);
    lemma_xmv(p.m, p.rows, cols, p.x, lo + i);
    lemma_nat_distrib(lo + i, lo, i, cols);
    lemma_row(s, n, cols, i);
    let f = |j: int| s[i * cols + j] * p.x[j];
    let g = |j: int| p.m[(lo + i) * cols + j] * p.x[j];
    assert forall|j: int| 0 <= j < cols implies #[trigger] f(j) == g(j) by {
        assert(s[i * cols + j] == p.m[lo * cols + (i * cols + j)]);
    }
    lemma_sum_range_ext(f, g, 0, cols as int);
}

/// **An output split**: the product over the rows `lo .. hi` is that run of the whole product.
pub proof fn lemma_rows_split(p: MatVec, lo: nat, hi: nat)
    requires
        p.fits(),
        lo <= hi <= p.rows,
    ensures
        rows_product(p, lo, hi).fits(),
        p.value().len() == p.rows,
        rows_product(p, lo, hi).value() == p.value().subrange(lo as int, hi as int),
{
    let (a, y) = (rows_product(p, lo, hi).value(), p.value());
    lemma_scale_mono(lo, hi, p.cols);
    lemma_scale_mono(hi, p.rows, p.cols);
    assert(a.len() == hi - lo && y.len() == p.rows) by {
        reveal(xmv);
    }
    assert forall|i: int| 0 <= i < hi - lo implies #[trigger] a[i] == y.subrange(
        lo as int,
        hi as int,
    )[i] by {
        lemma_rows_entry(p, lo, hi, i as nat);
    }
    assert(a =~= y.subrange(lo as int, hi as int));
}

/// `s` is the columns `lo .. hi` of the product's matrix.
#[verifier::opaque]
pub open spec fn cols_of(s: Seq<real>, p: MatVec, lo: nat, hi: nat) -> bool {
    &&& s.len() == p.rows * (hi - lo)
    &&& forall|r: int, j: int|
        #![trigger s[r * (hi - lo) + j]]
        0 <= r < p.rows && 0 <= j < hi - lo ==> s[r * (hi - lo) + j] == p.m[r * p.cols + (lo + j)]
}

/// The part that has the columns `lo .. hi` of the matrix (`s`), times that run of the vector.
// verus-lint: allow(no-new-open-spec): arithmetic of one product's halves, unfolded by both of its splits
pub open spec fn part_product(s: Seq<real>, p: MatVec, lo: nat, hi: nat) -> MatVec {
    MatVec { m: s, rows: p.rows, cols: (hi - lo) as nat, x: p.x.subrange(lo as int, hi as int) }
}

/// Entry `r` of the product over the columns `lo .. hi` and that run of `x` is the sum of the terms
/// `lo .. hi` of the whole's entry `r`.
pub proof fn lemma_cols_entry(s: Seq<real>, p: MatVec, lo: nat, hi: nat, r: nat)
    requires
        p.fits(),
        cols_of(s, p, lo, hi),
        lo <= hi <= p.cols,
        r < p.rows,
    ensures
        part_product(s, p, lo, hi).value().len() == p.rows,
        part_product(s, p, lo, hi).value()[r as int] == sum_range(
            p.term(r as int),
            lo as int,
            hi as int,
        ),
{
    reveal(cols_of);
    let q = part_product(s, p, lo, hi);
    let w = q.cols;
    lemma_xmv(q.m, q.rows, w, q.x, r);
    let f = |j: int| s[r * w + j] * q.x[j];
    let g = p.term(r as int);
    let h = |j: int| g(j + lo);
    assert forall|j: int| 0 <= j < w implies #[trigger] f(j) == h(j) by {
        assert(s[r * w + j] == p.m[r * p.cols + (lo + j)]);
    }
    lemma_sum_range_ext(f, h, 0, w as int);
    lemma_sum_range_shift(g, h, lo as int, 0, w as int);
}

/// **A reduction split**: entry `r` of the whole product is the sum over the runs of entry `r` of
/// each part's product. Part `k` has the columns of run `k` (`ms[k]`) and that run of the vector.
pub proof fn lemma_cols_split(ms: Seq<Tensor>, p: MatVec, b: Seq<nat>, r: nat)
    requires
        p.fits(),
        runs_wf(b, ms.len()),
        b[ms.len() as int] == p.cols,
        r < p.rows,
        forall|k: int| 0 <= k < ms.len() ==> cols_of(#[trigger] ms[k], p, b[k], b[k + 1]),
    ensures
        p.value()[r as int] == sum_range(
            |k: int| part_product(ms[k], p, b[k], b[k + 1]).value()[r as int],
            0,
            ms.len() as int,
        ),
{
    let n = ms.len();
    let f = p.term(r as int);
    let g = |k: int| sum_range(f, b[k] as int, b[k + 1] as int);
    let h = |k: int| part_product(ms[k], p, b[k], b[k + 1]).value()[r as int];
    lemma_xmv(p.m, p.rows, p.cols, p.x, r);
    let e = |j: int| p.m[r * p.cols + j] * p.x[j];
    assert forall|j: int| 0 <= j < p.cols implies #[trigger] e(j) == f(j) by {}
    lemma_sum_range_ext(e, f, 0, p.cols as int);
    lemma_sum_runs(f, b, n, n);
    assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == h(k) by {
        lemma_runs_mono(b, n, k as nat, (k + 1) as nat);
        lemma_runs_mono(b, n, (k + 1) as nat, n);
        assert(cols_of(ms[k], p, b[k], b[k + 1]));
        lemma_cols_entry(ms[k], p, b[k], b[k + 1], r);
    }
    lemma_sum_range_ext(g, h, 0, n as int);
}

} // verus!
