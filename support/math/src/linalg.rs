//! **Exact linear algebra over the reals, on flat matrices.** A `rows x cols` matrix is a flat
//! tensor of `rows * cols` entries read through `crate::index::row`; vectors are tensors. Every
//! product is a `sum_range`.
//!
//! - `xdot(a, b)`: the dot product over `a`'s length.
//! - `xmv(m, rows, cols, x)`: `m x`, row `r` of `m` dotted with `x`.
//! - `xcol(m, rows, cols, l)`: column `l` of `m`.
//! - `xmm(a, b, n, k, r)`: `a b` for `a` of `n x k` and `b` of `k x r`, flat `n x r`.
//! - `xwsum(p, v, cols)`: `sum_j p[j] v_j` over the `p.len()` rows `v_j` of `v`, which is `v^T p`.
//!
//! Proved: the dot product is symmetric and linear, and splits over contiguous column blocks
//! (`lemma_xdot_blocks`, `lemma_xmv_blocks`: a column-sharded product is the sum of the shards'
//! partial products); a matrix crosses a dot product as its transpose (`lemma_transpose`); products
//! associate (`lemma_assoc`); and a weighted sum of a linear map's outputs is the map applied to
//! the weighted sum of its inputs (`lemma_wsum_linear`; so in multi-head latent attention (MLA),
//! attending over the latent rows and then projecting up equals attending over the projected rows).
//!
//! Slices are vstd's `subrange` and the concatenation of equal rows is `flatten` of
//! `crate::index::rows_of`; there is no second slice or concatenation here.
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::{
    index::{
        lemma_real_mul_comm, lemma_real_mul_left_comm, lemma_real_mul_rotate, lemma_row,
        lemma_row_in, lemma_split_digits, row,
    },
    sum::{
        lemma_sum_range_add, lemma_sum_range_blocks, lemma_sum_range_ext, lemma_sum_range_scale,
        lemma_sum_range_shift, lemma_sum_range_swap, sum_range,
    },
};

verus! {

/// **The dot product of `a` and `b`** over `a`'s length, exact.
#[verifier::opaque]
pub open spec fn xdot(a: Seq<real>, b: Seq<real>) -> real {
    sum_range(|j: int| a[j] * b[j], 0, a.len() as int)
}

/// **`m x`** for `m` of `rows x cols`: row `r` of `m` dotted with `x`.
#[verifier::opaque]
pub open spec fn xmv(m: Seq<real>, rows: nat, cols: nat, x: Seq<real>) -> Seq<real> {
    Seq::new(rows, |r: int| xdot(row(m, cols, r as nat), x))
}

/// **Column `l`** of `m` of `rows x cols`.
#[verifier::opaque]
pub open spec fn xcol(m: Seq<real>, rows: nat, cols: nat, l: nat) -> Seq<real> {
    Seq::new(rows, |i: int| row(m, cols, i as nat)[l as int])
}

/// **`a b`** for `a` of `n x k` and `b` of `k x r`: the flat `n x r` matrix whose entry `(i, l)` is
/// row `i` of `a` dotted with column `l` of `b`.
#[verifier::opaque]
pub open spec fn xmm(a: Seq<real>, b: Seq<real>, n: nat, k: nat, r: nat) -> Seq<real> {
    Seq::new(
        n * r,
        |t: int| xdot(row(a, k, (t / (r as int)) as nat), xcol(b, k, r, (t % (r as int)) as nat)),
    )
}

/// **`sum_j p[j] v_j`** over the `p.len()` rows `v_j` of `v`, each of `cols` entries: entry `e` is
/// `p` dotted with column `e` of `v`.
#[verifier::opaque]
pub open spec fn xwsum(p: Seq<real>, v: Seq<real>, cols: nat) -> Seq<real> {
    Seq::new(cols, |e: int| xdot(p, xcol(v, p.len(), cols, e as nat)))
}

// ------------------------------------------------------------------------------------------------
// entries
/// `xdot` unfolded.
pub proof fn lemma_xdot(a: Seq<real>, b: Seq<real>)
    ensures
        xdot(a, b) == sum_range(|j: int| a[j] * b[j], 0, a.len() as int),
{
    reveal(xdot);
}

/// **Entry `i` of `m x`** is `sum_j m[i * cols + j] x[j]`.
pub proof fn lemma_xmv(m: Seq<real>, rows: nat, cols: nat, x: Seq<real>, i: nat)
    requires
        m.len() == rows * cols,
        i < rows,
    ensures
        xmv(m, rows, cols, x).len() == rows,
        xmv(m, rows, cols, x)[i as int] == sum_range(
            |j: int| m[i * cols + j] * x[j],
            0,
            cols as int,
        ),
{
    reveal(xmv);
    let ri = row(m, cols, i);
    lemma_row(m, rows, cols, i);
    lemma_xdot(ri, x);
    let c1 = |j: int| ri[j] * x[j];
    let c2 = |j: int| m[i * cols + j] * x[j];
    assert forall|j: int| 0 <= j < cols implies #[trigger] c1(j) == c2(j) by {}
    lemma_sum_range_ext(c1, c2, 0, cols as int);
}

/// **Entry `i` of column `l`** of `m` is `m[i * cols + l]`.
pub proof fn lemma_xcol(m: Seq<real>, rows: nat, cols: nat, l: nat)
    requires
        m.len() == rows * cols,
        l < cols,
    ensures
        xcol(m, rows, cols, l).len() == rows,
        forall|i: nat|
            i < rows ==> #[trigger] xcol(m, rows, cols, l)[i as int] == m[(i * cols + l) as int],
{
    reveal(xcol);
    assert forall|i: nat| i < rows implies #[trigger] xcol(m, rows, cols, l)[i as int] == m[(i
        * cols + l) as int] by {
        lemma_row(m, rows, cols, i);
    }
}

/// **Entry `e` of `sum_j p[j] v_j`** is `sum_j p[j] v[j * cols + e]`.
pub proof fn lemma_xwsum(p: Seq<real>, v: Seq<real>, cols: nat, e: nat)
    requires
        v.len() == p.len() * cols,
        e < cols,
    ensures
        xwsum(p, v, cols).len() == cols,
        xwsum(p, v, cols)[e as int] == sum_range(
            |j: int| p[j] * v[j * cols + e],
            0,
            p.len() as int,
        ),
{
    reveal(xwsum);
    let c = xcol(v, p.len(), cols, e);
    lemma_xcol(v, p.len(), cols, e);
    lemma_xdot(p, c);
    let c3 = |j: int| p[j] * c[j];
    let c4 = |j: int| p[j] * v[j * cols + e];
    assert forall|j: int| 0 <= j < p.len() implies #[trigger] c3(j) == c4(j) by {
        assert(c[(j as nat) as int] == v[((j as nat) * cols + e) as int]);
    }
    lemma_sum_range_ext(c3, c4, 0, p.len() as int);
}

/// **Row `i` of `a b`**: `r` entries, entry `l` being `sum_j a[i * k + j] b[j * r + l]`.
pub proof fn lemma_xmm(a: Seq<real>, b: Seq<real>, n: nat, k: nat, r: nat, i: nat, l: nat)
    requires
        a.len() == n * k,
        b.len() == k * r,
        i < n,
        l < r,
    ensures
        xmm(a, b, n, k, r).len() == n * r,
        row(xmm(a, b, n, k, r), r, i).len() == r,
        row(xmm(a, b, n, k, r), r, i)[l as int] == sum_range(
            |j: int| a[i * k + j] * b[j * r + l],
            0,
            k as int,
        ),
{
    reveal(xmm);
    let ab = xmm(a, b, n, k, r);
    lemma_row(ab, n, r, i);
    lemma_split_digits(i, l, r);
    let (ai, cl) = (row(a, k, i), xcol(b, k, r, l));
    assert(ab[(i * r + l) as int] == xdot(ai, cl));
    lemma_row(a, n, k, i);
    lemma_xcol(b, k, r, l);
    lemma_xdot(ai, cl);
    let c5 = |j: int| ai[j] * cl[j];
    let c6 = |j: int| a[i * k + j] * b[j * r + l];
    assert forall|j: int| 0 <= j < k implies #[trigger] c5(j) == c6(j) by {
        assert(cl[(j as nat) as int] == b[((j as nat) * r + l) as int]);
    }
    lemma_sum_range_ext(c5, c6, 0, k as int);
}

// ------------------------------------------------------------------------------------------------
// dot products
/// **The dot product is symmetric.**
pub proof fn lemma_xdot_comm(a: Seq<real>, b: Seq<real>)
    requires
        a.len() == b.len(),
    ensures
        xdot(a, b) == xdot(b, a),
{
    lemma_xdot(a, b);
    lemma_xdot(b, a);
    let c7 = |j: int| a[j] * b[j];
    let c8 = |j: int| b[j] * a[j];
    assert forall|j: int| 0 <= j < a.len() implies #[trigger] c7(j) == c8(j) by {
        lemma_real_mul_comm(a[j], b[j]);
    }
    lemma_sum_range_ext(c7, c8, 0, a.len() as int);
}

/// **The dot product is linear in its first argument**: `u = c a + b` entrywise gives
/// `u . x = c (a . x) + b . x`.
pub proof fn lemma_xdot_linear(c: real, a: Seq<real>, b: Seq<real>, u: Seq<real>, x: Seq<real>)
    requires
        a.len() == u.len(),
        b.len() == u.len(),
        forall|j: int| 0 <= j < u.len() ==> #[trigger] u[j] == c * a[j] + b[j],
    ensures
        xdot(u, x) == c * xdot(a, x) + xdot(b, x),
{
    let n = u.len() as int;
    let (fa, fb, fu) = (|j: int| a[j] * x[j], |j: int| b[j] * x[j], |j: int| u[j] * x[j]);
    let ca = |j: int| c * fa(j);
    lemma_xdot(u, x);
    lemma_xdot(a, x);
    lemma_xdot(b, x);
    assert forall|j: int| 0 <= j < n implies #[trigger] fu(j) == ca(j) + fb(j) by {
        lemma_real_mul_comm(c * a[j] + b[j], x[j]);
        lemma_real_mul_comm(a[j], x[j]);
        lemma_real_mul_comm(b[j], x[j]);
        crate::index::lemma_real_distrib(x[j], c * a[j], b[j]);
        lemma_real_mul_left_comm(x[j], c, a[j]);
    }
    lemma_sum_range_add(ca, fb, fu, 0, n);
    assert forall|j: int| 0 <= j < n implies #[trigger] ca(j) == c * fa(j) by {}
    lemma_sum_range_scale(fa, ca, c, 0, n);
}

/// **A dot product over `n` contiguous blocks of `w` entries** is the sum of the blocks' dot
/// products.
pub proof fn lemma_xdot_blocks(a: Seq<real>, b: Seq<real>, n: nat, w: nat)
    requires
        a.len() == n * w,
        b.len() == n * w,
    ensures
        xdot(a, b) == sum_range(
            |s: int| xdot(row(a, w, s as nat), row(b, w, s as nat)),
            0,
            n as int,
        ),
{
    let f = |j: int| a[j] * b[j];
    let blocks = |s: int| sum_range(f, s * w, s * w + w);
    let dots = |s: int| xdot(row(a, w, s as nat), row(b, w, s as nat));
    lemma_xdot(a, b);
    lemma_sum_range_blocks(f, n, w);
    assert forall|s: int| 0 <= s < n implies #[trigger] blocks(s) == dots(s) by {
        let sn = s as nat;
        let (ra, rb) = (row(a, w, sn), row(b, w, sn));
        lemma_row(a, n, w, sn);
        lemma_row(b, n, w, sn);
        lemma_xdot(ra, rb);
        let g = |j: int| ra[j] * rb[j];
        assert forall|j: int| 0 <= j < w implies #[trigger] g(j) == f(j + sn * w) by {}
        lemma_sum_range_shift(f, g, (sn * w) as int, 0, w as int);
    }
    lemma_sum_range_ext(blocks, dots, 0, n as int);
}

/// **A column-sharded product is the sum of the shards' partial products**: entry `i` of `m x`, for
/// `m` of `rows x (n w)`, is the sum over shards `s < n` of block `s` of row `i` dotted with block
/// `s` of `x`.
pub proof fn lemma_xmv_blocks(m: Seq<real>, rows: nat, n: nat, w: nat, x: Seq<real>, i: nat)
    requires
        m.len() == rows * (n * w),
        x.len() == n * w,
        i < rows,
    ensures
        xmv(m, rows, n * w, x)[i as int] == sum_range(
            |s: int| xdot(row(row(m, n * w, i), w, s as nat), row(x, w, s as nat)),
            0,
            n as int,
        ),
{
    reveal(xmv);
    lemma_row(m, rows, n * w, i);
    lemma_xdot_blocks(row(m, n * w, i), x, n, w);
}

// ------------------------------------------------------------------------------------------------
// products
/// **A matrix crosses a dot product as its transpose**: `(q x) . y = x . (q^T y)`, for `q` of
/// `n x d`.
pub proof fn lemma_transpose(q: Seq<real>, n: nat, d: nat, x: Seq<real>, y: Seq<real>)
    requires
        q.len() == n * d,
        x.len() == d,
        y.len() == n,
    ensures
        xdot(xmv(q, n, d, x), y) == xdot(x, xwsum(y, q, d)),
{
    let qx = xmv(q, n, d, x);
    let qty = xwsum(y, q, d);
    let f = |i: int, j: int| y[i] * (q[i * d + j] * x[j]);
    lemma_sum_range_swap(f, n as int, d as int);
    // Rows: sum_j f(i, j) == qx[i] y[i].
    let rows = |i: int| sum_range(|j: int| f(i, j), 0, d as int);
    let lhs = |i: int| qx[i] * y[i];
    assert forall|i: int| 0 <= i < n implies #[trigger] rows(i) == lhs(i) by {
        let inner = |j: int| q[(i as nat) * d + j] * x[j];
        lemma_xmv(q, n, d, x, i as nat);
        let c9 = |j: int| f(i, j);
        assert forall|j: int| 0 <= j < d implies #[trigger] c9(j) == y[i] * inner(j) by {}
        lemma_sum_range_scale(inner, c9, y[i], 0, d as int);
        lemma_real_mul_comm(y[i], qx[i]);
    }
    lemma_sum_range_ext(rows, lhs, 0, n as int);
    reveal(xmv);
    lemma_xdot(qx, y);
    // Columns: sum_i f(i, j) == x[j] qty[j].
    let cols = |j: int| sum_range(|i: int| f(i, j), 0, n as int);
    let rhs = |j: int| x[j] * qty[j];
    assert forall|j: int| 0 <= j < d implies #[trigger] cols(j) == rhs(j) by {
        let inner = |i: int| y[i] * q[i * d + (j as nat)];
        lemma_xwsum(y, q, d, j as nat);
        let c10 = |i: int| f(i, j);
        assert forall|i: int| 0 <= i < n implies #[trigger] c10(i) == x[j] * inner(i) by {
            lemma_real_mul_left_comm(y[i], q[i * d + j], x[j]);
            lemma_real_mul_rotate(x[j], y[i], q[i * d + j]);
            lemma_real_mul_comm(x[j], y[i] * q[i * d + j]);
            lemma_real_mul_comm(q[i * d + j], x[j]);
        }
        lemma_sum_range_scale(inner, c10, x[j], 0, n as int);
    }
    lemma_sum_range_ext(cols, rhs, 0, d as int);
    reveal(xwsum);
    lemma_xdot(x, qty);
}

/// **Products associate**: `(a b) c = a (b c)`, for `a` of `n x k`, `b` of `k x r` and `c` of `r`
/// entries.
pub proof fn lemma_assoc(a: Seq<real>, b: Seq<real>, n: nat, k: nat, r: nat, c: Seq<real>)
    requires
        a.len() == n * k,
        b.len() == k * r,
        c.len() == r,
    ensures
        xmv(xmm(a, b, n, k, r), n, r, c) == xmv(a, n, k, xmv(b, k, r, c)),
{
    let ab = xmm(a, b, n, k, r);
    let bc = xmv(b, k, r, c);
    let (lhs, rhs) = (xmv(ab, n, r, c), xmv(a, n, k, bc));
    assert(ab.len() == n * r) by {
        reveal(xmm);
    }
    assert forall|i: int| 0 <= i < n implies #[trigger] lhs[i] == rhs[i] by {
        lemma_assoc_entry(a, b, n, k, r, c, i as nat);
    }
    reveal(xmv);
    assert(lhs =~= rhs);
}

/// Entry `i` of `(a b) c = a (b c)`.
proof fn lemma_assoc_entry(a: Seq<real>, b: Seq<real>, n: nat, k: nat, r: nat, c: Seq<real>, i: nat)
    requires
        a.len() == n * k,
        b.len() == k * r,
        c.len() == r,
        i < n,
    ensures
        xmv(xmm(a, b, n, k, r), n, r, c)[i as int] == xmv(a, n, k, xmv(b, k, r, c))[i as int],
{
    let ab = xmm(a, b, n, k, r);
    let bc = xmv(b, k, r, c);
    let f = |j: int, l: int| a[i * k + j] * (b[j * r + l] * c[l]);
    lemma_sum_range_swap(f, k as int, r as int);
    // Rows j: sum_l f(j, l) == a[i k + j] bc[j].
    let rows = |j: int| sum_range(|l: int| f(j, l), 0, r as int);
    let rt = |j: int| a[i * k + j] * bc[j];
    assert forall|j: int| 0 <= j < k implies #[trigger] rows(j) == rt(j) by {
        let inner = |l: int| b[(j as nat) * r + l] * c[l];
        lemma_xmv(b, k, r, c, j as nat);
        let c11 = |l: int| f(j, l);
        assert forall|l: int| 0 <= l < r implies #[trigger] c11(l) == a[i * k + j] * inner(l) by {}
        lemma_sum_range_scale(inner, c11, a[i * k + j], 0, r as int);
    }
    lemma_sum_range_ext(rows, rt, 0, k as int);
    assert(bc.len() == k) by {
        reveal(xmv);
    }
    lemma_xmv(a, n, k, bc, i);
    // Columns l: sum_j f(j, l) == (a b)[i, l] c[l].
    let cols = |l: int| sum_range(|j: int| f(j, l), 0, k as int);
    let lt = |l: int| ab[i * r + l] * c[l];
    assert(ab.len() == n * r) by {
        reveal(xmm);
    }
    assert forall|l: int| 0 <= l < r implies #[trigger] cols(l) == lt(l) by {
        let inner = |j: int| a[i * k + j] * b[j * r + (l as nat)];
        lemma_xmm(a, b, n, k, r, i, l as nat);
        lemma_row(ab, n, r, i);
        let c12 = |j: int| f(j, l);
        assert forall|j: int| 0 <= j < k implies #[trigger] c12(j) == c[l] * inner(j) by {
            lemma_real_mul_rotate(a[i * k + j], b[j * r + l], c[l]);
            crate::index::lemma_real_mul_assoc(a[i * k + j], b[j * r + l], c[l]);
        }
        lemma_sum_range_scale(inner, c12, c[l], 0, k as int);
        lemma_real_mul_comm(c[l], sum_range(inner, 0, k as int));
    }
    lemma_sum_range_ext(cols, lt, 0, r as int);
    lemma_xmv(ab, n, r, c, i);
}

/// **A weighted sum of a linear map's outputs is the map applied to the weighted sum of its
/// inputs**: for `v` of `vd x kr`, inputs `cs` (`p.len()` rows of `kr`) and outputs `ys` (`p.len()`
/// rows of `vd`) with output row `j` equal to `v` applied to input row `j`,
/// `sum_j p[j] ys_j == v (sum_j p[j] cs_j)`.
pub proof fn lemma_wsum_linear(
    p: Seq<real>,
    v: Seq<real>,
    vd: nat,
    kr: nat,
    cs: Seq<real>,
    ys: Seq<real>,
)
    requires
        v.len() == vd * kr,
        cs.len() == p.len() * kr,
        ys.len() == p.len() * vd,
        forall|j: nat| j < p.len() ==> #[trigger] row(ys, vd, j) == xmv(v, vd, kr, row(cs, kr, j)),
    ensures
        xwsum(p, ys, vd) == xmv(v, vd, kr, xwsum(p, cs, kr)),
{
    let (lhs, rhs) = (xwsum(p, ys, vd), xmv(v, vd, kr, xwsum(p, cs, kr)));
    assert forall|e: int| 0 <= e < vd implies #[trigger] lhs[e] == rhs[e] by {
        lemma_wsum_linear_entry(p, v, vd, kr, cs, ys, e as nat);
    }
    reveal(xwsum);
    reveal(xmv);
    assert(lhs =~= rhs);
}

/// Entry `e` of `lemma_wsum_linear`.
proof fn lemma_wsum_linear_entry(
    p: Seq<real>,
    v: Seq<real>,
    vd: nat,
    kr: nat,
    cs: Seq<real>,
    ys: Seq<real>,
    e: nat,
)
    requires
        v.len() == vd * kr,
        cs.len() == p.len() * kr,
        ys.len() == p.len() * vd,
        forall|j: nat| j < p.len() ==> #[trigger] row(ys, vd, j) == xmv(v, vd, kr, row(cs, kr, j)),
        e < vd,
    ensures
        xwsum(p, ys, vd)[e as int] == xmv(v, vd, kr, xwsum(p, cs, kr))[e as int],
{
    let np = p.len();
    let pc = xwsum(p, cs, kr);
    let f = |j: int, l: int| p[j] * (v[e * kr + l] * cs[j * kr + l]);
    lemma_sum_range_swap(f, np as int, kr as int);
    // Rows j: sum_l f(j, l) == p[j] ys[j vd + e].
    let rows = |j: int| sum_range(|l: int| f(j, l), 0, kr as int);
    let rt = |j: int| p[j] * ys[j * vd + e];
    assert forall|j: int| 0 <= j < np implies #[trigger] rows(j) == rt(j) by {
        let jn = j as nat;
        let cj = row(cs, kr, jn);
        let inner = |l: int| v[e * kr + l] * cs[j * kr + l];
        lemma_row(cs, np, kr, jn);
        lemma_row(ys, np, vd, jn);
        assert(row(ys, vd, jn) == xmv(v, vd, kr, cj));
        lemma_xmv(v, vd, kr, cj, e);
        let c13 = |l: int| v[e * kr + l] * cj[l];
        assert forall|l: int| 0 <= l < kr implies #[trigger] c13(l) == inner(l) by {}
        lemma_sum_range_ext(c13, inner, 0, kr as int);
        let c14 = |l: int| f(j, l);
        assert forall|l: int| 0 <= l < kr implies #[trigger] c14(l) == p[j] * inner(l) by {}
        lemma_sum_range_scale(inner, c14, p[j], 0, kr as int);
    }
    lemma_sum_range_ext(rows, rt, 0, np as int);
    lemma_xwsum(p, ys, vd, e);
    // Columns l: sum_j f(j, l) == v[e kr + l] pc[l].
    let cols = |l: int| sum_range(|j: int| f(j, l), 0, np as int);
    let ct = |l: int| v[e * kr + l] * pc[l];
    assert forall|l: int| 0 <= l < kr implies #[trigger] cols(l) == ct(l) by {
        let ln = l as nat;
        let inner = |j: int| p[j] * cs[j * kr + ln];
        lemma_xwsum(p, cs, kr, ln);
        let c15 = |j: int| f(j, l);
        assert forall|j: int| 0 <= j < np implies #[trigger] c15(j) == v[e * kr + l] * inner(j) by {
            lemma_real_mul_left_comm(p[j], v[e * kr + l], cs[j * kr + l]);
        }
        lemma_sum_range_scale(inner, c15, v[e * kr + l], 0, np as int);
    }
    lemma_sum_range_ext(cols, ct, 0, kr as int);
    assert(pc.len() == kr) by {
        reveal(xwsum);
    }
    lemma_xmv(v, vd, kr, pc, e);
}

} // verus!
