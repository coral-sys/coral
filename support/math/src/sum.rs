//! **The finite sum of reals.** `sum_range(f, lo, hi)` is `f(lo) + .. + f(hi - 1)` (zero when
//! `hi <= lo`), and the sum of a tensor `t` is `sum(t) = sum_range(|i| t[i], 0, t.len())`. The
//! other sums of this library, such as those of its linear algebra and its norm, are stated over
//! these two.
//!
//! `sum_range` is opaque: callers use the lemmas here, never its body. Each lemma holds for every
//! summand, so it applies to summands built from uninterpreted real functions. The lemmas are
//! pointwise: a caller passes its own summands and proves the relation between them one index at a
//! time (`lemma_sum_range_ext`, `_add`, `_scale`, `_shift`), so no caller has to make two closures
//! syntactically equal.
//!
//! Proved: unfolding at either end, splitting at any index, extensionality, sums of sums, constant
//! factors, zero, non-negative and positive sums, a single non-zero term (`lemma_sum_range_one`),
//! shifting the index, swapping the two sums of a table (`lemma_sum_range_swap`), a sum over
//! contiguous blocks (`lemma_sum_range_blocks`), the sum of a concatenation (`lemma_sum_concat`),
//! and the partition sum (`lemma_sum_parts`): over any partition that covers `[0, extent)`
//! (`coral_spec`'s `parts_cover`), the sum is the sum of the parts' sums. A part's sum is taken by
//! membership (`part_sum`), so no order or non-emptiness of the parts is assumed.
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::index::{lemma_nat_distrib, lemma_real_distrib};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::{in_some_part, parts_cover};

verus! {

/// **`f(lo) + .. + f(hi - 1)`**, exact; zero when `hi <= lo`.
#[verifier::opaque]
pub open spec fn sum_range(f: spec_fn(int) -> real, lo: int, hi: int) -> real
    decreases hi - lo,
{
    if hi <= lo {
        0real
    } else {
        sum_range(f, lo, hi - 1) + f(hi - 1)
    }
}

/// **The sum of a tensor's entries.**
pub open spec fn sum(t: Seq<real>) -> real {
    sum_range(|i: int| t[i], 0, t.len() as int)
}

// ------------------------------------------------------------------------------------------------
// unfolding
/// An empty range sums to zero.
pub proof fn lemma_sum_range_empty(f: spec_fn(int) -> real, lo: int, hi: int)
    requires
        hi <= lo,
    ensures
        sum_range(f, lo, hi) == 0real,
{
    reveal_with_fuel(sum_range, 1);
}

/// **The last term comes off**: `sum_range(f, lo, hi) == sum_range(f, lo, hi - 1) + f(hi - 1)` for
/// `lo < hi`.
pub proof fn lemma_sum_range_last(f: spec_fn(int) -> real, lo: int, hi: int)
    requires
        lo < hi,
    ensures
        sum_range(f, lo, hi) == sum_range(f, lo, hi - 1) + f(hi - 1),
{
    reveal_with_fuel(sum_range, 1);
}

/// **The first term comes off**: `sum_range(f, lo, hi) == f(lo) + sum_range(f, lo + 1, hi)` for
/// `lo < hi`.
pub proof fn lemma_sum_range_first(f: spec_fn(int) -> real, lo: int, hi: int)
    requires
        lo < hi,
    ensures
        sum_range(f, lo, hi) == f(lo) + sum_range(f, lo + 1, hi),
    decreases hi - lo,
{
    lemma_sum_range_last(f, lo, hi);
    if lo + 1 < hi {
        lemma_sum_range_first(f, lo, hi - 1);
        lemma_sum_range_last(f, lo + 1, hi);
    } else {
        lemma_sum_range_empty(f, lo, hi - 1);
        lemma_sum_range_empty(f, lo + 1, hi);
    }
}

/// **A sum splits at any index**: `[lo, hi)` is `[lo, mid)` then `[mid, hi)`.
pub proof fn lemma_sum_range_split(f: spec_fn(int) -> real, lo: int, mid: int, hi: int)
    requires
        lo <= mid <= hi,
    ensures
        sum_range(f, lo, hi) == sum_range(f, lo, mid) + sum_range(f, mid, hi),
    decreases hi - mid,
{
    if mid < hi {
        lemma_sum_range_split(f, lo, mid, hi - 1);
        lemma_sum_range_last(f, lo, hi);
        lemma_sum_range_last(f, mid, hi);
    } else {
        lemma_sum_range_empty(f, mid, hi);
    }
}

// ------------------------------------------------------------------------------------------------
// pointwise
/// **Pointwise equal summands have equal sums.**
pub proof fn lemma_sum_range_ext(f: spec_fn(int) -> real, g: spec_fn(int) -> real, lo: int, hi: int)
    requires
        forall|i: int| lo <= i < hi ==> #[trigger] f(i) == g(i),
    ensures
        sum_range(f, lo, hi) == sum_range(g, lo, hi),
    decreases hi - lo,
{
    if lo < hi {
        lemma_sum_range_ext(f, g, lo, hi - 1);
        lemma_sum_range_last(f, lo, hi);
        lemma_sum_range_last(g, lo, hi);
    } else {
        lemma_sum_range_empty(f, lo, hi);
        lemma_sum_range_empty(g, lo, hi);
    }
}

/// **A sum of termwise sums is the sum of the sums**: `h = f + g` pointwise gives
/// `sum h = sum f + sum g`.
pub proof fn lemma_sum_range_add(
    f: spec_fn(int) -> real,
    g: spec_fn(int) -> real,
    h: spec_fn(int) -> real,
    lo: int,
    hi: int,
)
    requires
        forall|i: int| lo <= i < hi ==> #[trigger] h(i) == f(i) + g(i),
    ensures
        sum_range(h, lo, hi) == sum_range(f, lo, hi) + sum_range(g, lo, hi),
    decreases hi - lo,
{
    if lo < hi {
        lemma_sum_range_add(f, g, h, lo, hi - 1);
        lemma_sum_range_last(f, lo, hi);
        lemma_sum_range_last(g, lo, hi);
        lemma_sum_range_last(h, lo, hi);
    } else {
        lemma_sum_range_empty(f, lo, hi);
        lemma_sum_range_empty(g, lo, hi);
        lemma_sum_range_empty(h, lo, hi);
    }
}

/// **A constant factor leaves the sum**: `g = c f` pointwise gives `sum g = c sum f`.
pub proof fn lemma_sum_range_scale(
    f: spec_fn(int) -> real,
    g: spec_fn(int) -> real,
    c: real,
    lo: int,
    hi: int,
)
    requires
        forall|i: int| lo <= i < hi ==> #[trigger] g(i) == c * f(i),
    ensures
        sum_range(g, lo, hi) == c * sum_range(f, lo, hi),
    decreases hi - lo,
{
    if lo < hi {
        lemma_sum_range_scale(f, g, c, lo, hi - 1);
        lemma_sum_range_last(f, lo, hi);
        lemma_sum_range_last(g, lo, hi);
        lemma_real_distrib(c, sum_range(f, lo, hi - 1), f(hi - 1));
    } else {
        lemma_sum_range_empty(f, lo, hi);
        lemma_sum_range_empty(g, lo, hi);
    }
}

/// **Shifting the index**: `g(i) = f(i + d)` pointwise gives
/// `sum_range(g, lo, hi) == sum_range(f, lo + d, hi + d)`.
pub proof fn lemma_sum_range_shift(
    f: spec_fn(int) -> real,
    g: spec_fn(int) -> real,
    d: int,
    lo: int,
    hi: int,
)
    requires
        forall|i: int| lo <= i < hi ==> #[trigger] g(i) == f(i + d),
    ensures
        sum_range(g, lo, hi) == sum_range(f, lo + d, hi + d),
    decreases hi - lo,
{
    if lo < hi {
        lemma_sum_range_shift(f, g, d, lo, hi - 1);
        lemma_sum_range_last(g, lo, hi);
        lemma_sum_range_last(f, lo + d, hi + d);
        assert(g(hi - 1) == f(hi - 1 + d));
    } else {
        lemma_sum_range_empty(g, lo, hi);
        lemma_sum_range_empty(f, lo + d, hi + d);
    }
}

/// A sum of zeros is zero.
pub proof fn lemma_sum_range_zero(f: spec_fn(int) -> real, lo: int, hi: int)
    requires
        forall|i: int| lo <= i < hi ==> #[trigger] f(i) == 0real,
    ensures
        sum_range(f, lo, hi) == 0real,
    decreases hi - lo,
{
    if lo < hi {
        lemma_sum_range_zero(f, lo, hi - 1);
        lemma_sum_range_last(f, lo, hi);
    } else {
        lemma_sum_range_empty(f, lo, hi);
    }
}

/// A sum of non-negative terms is not negative.
pub proof fn lemma_sum_range_nonneg(f: spec_fn(int) -> real, lo: int, hi: int)
    requires
        forall|i: int| lo <= i < hi ==> #[trigger] f(i) >= 0real,
    ensures
        sum_range(f, lo, hi) >= 0real,
    decreases hi - lo,
{
    if lo < hi {
        lemma_sum_range_nonneg(f, lo, hi - 1);
        lemma_sum_range_last(f, lo, hi);
    } else {
        lemma_sum_range_empty(f, lo, hi);
    }
}

/// A sum of non-negative terms with a positive term at `k` is positive.
pub proof fn lemma_sum_range_pos(f: spec_fn(int) -> real, lo: int, hi: int, k: int)
    requires
        lo <= k < hi,
        forall|i: int| lo <= i < hi ==> #[trigger] f(i) >= 0real,
        f(k) > 0real,
    ensures
        sum_range(f, lo, hi) > 0real,
{
    lemma_sum_range_split(f, lo, k, hi);
    lemma_sum_range_nonneg(f, lo, k);
    lemma_sum_range_first(f, k, hi);
    lemma_sum_range_nonneg(f, k + 1, hi);
}

/// **A single non-zero term**: a sum whose terms are zero except at `k` is its term at `k`.
pub proof fn lemma_sum_range_one(f: spec_fn(int) -> real, lo: int, hi: int, k: int)
    requires
        lo <= k < hi,
        forall|i: int| lo <= i < hi && i != k ==> #[trigger] f(i) == 0real,
    ensures
        sum_range(f, lo, hi) == f(k),
{
    lemma_sum_range_split(f, lo, k, hi);
    lemma_sum_range_zero(f, lo, k);
    lemma_sum_range_first(f, k, hi);
    lemma_sum_range_zero(f, k + 1, hi);
}

// ------------------------------------------------------------------------------------------------
// tables
/// **Two sums of a table swap**: summing `f(i, j)` over `j < n` for each `i < m` and then over `i`
/// equals summing over `i < m` for each `j < n` and then over `j`.
pub proof fn lemma_sum_range_swap(f: spec_fn(int, int) -> real, m: int, n: int)
    ensures
        sum_range(|i: int| sum_range(|j: int| f(i, j), 0, n), 0, m) == sum_range(
            |j: int| sum_range(|i: int| f(i, j), 0, m),
            0,
            n,
        ),
    decreases n,
{
    let rows = |i: int| sum_range(|j: int| f(i, j), 0, n);
    let cols = |j: int| sum_range(|i: int| f(i, j), 0, m);
    if n <= 0 {
        assert forall|i: int| 0 <= i < m implies #[trigger] rows(i) == 0real by {
            lemma_sum_range_empty(|j: int| f(i, j), 0, n);
        }
        lemma_sum_range_zero(rows, 0, m);
        lemma_sum_range_empty(cols, 0, n);
    } else {
        lemma_sum_range_swap(f, m, n - 1);
        let rows1 = |i: int| sum_range(|j: int| f(i, j), 0, n - 1);
        let last = |i: int| f(i, n - 1);
        assert forall|i: int| 0 <= i < m implies #[trigger] rows(i) == rows1(i) + last(i) by {
            lemma_sum_range_last(|j: int| f(i, j), 0, n);
        }
        lemma_sum_range_add(rows1, last, rows, 0, m);
        lemma_sum_range_last(cols, 0, n);
        assert(cols(n - 1) == sum_range(last, 0, m));
    }
}

/// **A sum over contiguous blocks**: the sum over `[0, n * w)` is the sum over blocks `s < n` of
/// the sum over `[s * w, s * w + w)`.
pub proof fn lemma_sum_range_blocks(f: spec_fn(int) -> real, n: nat, w: nat)
    ensures
        sum_range(f, 0, (n * w) as int) == sum_range(
            |s: int| sum_range(f, s * w, s * w + w),
            0,
            n as int,
        ),
    decreases n,
{
    let blocks = |s: int| sum_range(f, s * w, s * w + w);
    if n == 0 {
        lemma_sum_range_empty(f, 0, (n * w) as int);
        lemma_sum_range_empty(blocks, 0, n as int);
    } else {
        let k = (n - 1) as nat;
        lemma_sum_range_blocks(f, k, w);
        lemma_nat_distrib(n, k, 1, w);
        lemma_sum_range_split(f, 0, (k * w) as int, (n * w) as int);
        lemma_sum_range_last(blocks, 0, n as int);
    }
}

// ------------------------------------------------------------------------------------------------
// partitions
/// **The sum of `f` over part `k`** of `parts`: `f(x)` for each `x < extent` that part `k`
/// contains, by membership.
pub open spec fn part_sum(
    f: spec_fn(int) -> real,
    parts: Seq<ISet<nat>>,
    k: int,
    extent: nat,
) -> real {
    sum_range(
        |x: int|
            if parts[k].contains(x as nat) {
                f(x)
            } else {
                0real
            },
        0,
        extent as int,
    )
}

/// **The partition sum**: for parts that cover `[0, extent)`, the sum over `[0, extent)` is the sum
/// over the parts of each part's sum. No order or non-emptiness of the parts is assumed.
pub proof fn lemma_sum_parts(f: spec_fn(int) -> real, extent: nat, parts: Seq<ISet<nat>>)
    requires
        parts_cover(extent, parts),
    ensures
        sum_range(f, 0, extent as int) == sum_range(
            |k: int| part_sum(f, parts, k, extent),
            0,
            parts.len() as int,
        ),
{
    reveal(parts_cover);
    reveal(in_some_part);
    let (n, e) = (parts.len() as int, extent as int);
    let g = |k: int, x: int|
        if parts[k].contains(x as nat) {
            f(x)
        } else {
            0real
        };
    lemma_sum_range_swap(g, n, e);
    // Rows: part k's sum.
    let rows = |k: int| sum_range(|x: int| g(k, x), 0, e);
    let sums = |k: int| part_sum(f, parts, k, extent);
    assert forall|k: int| 0 <= k < n implies #[trigger] rows(k) == sums(k) by {
        let gk = |x: int| g(k, x);
        let pk = |x: int|
            if parts[k].contains(x as nat) {
                f(x)
            } else {
                0real
            };
        assert forall|x: int| 0 <= x < e implies #[trigger] gk(x) == pk(x) by {}
        lemma_sum_range_ext(gk, pk, 0, e);
    }
    lemma_sum_range_ext(rows, sums, 0, n);
    // Columns: index x lies in exactly one part, so its column sums to f(x).
    let cols = |x: int| sum_range(|k: int| g(k, x), 0, n);
    assert forall|x: int| 0 <= x < e implies #[trigger] cols(x) == f(x) by {
        assert(in_some_part(parts, x as nat));
        lemma_sum_part_column(f, extent, parts, x, n);
        let gx = |k: int| g(k, x);
        let px = |k: int|
            if parts[k].contains(x as nat) {
                f(x)
            } else {
                0real
            };
        assert forall|k: int| 0 <= k < n implies #[trigger] gx(k) == px(k) by {}
        lemma_sum_range_ext(gx, px, 0, n);
    }
    lemma_sum_range_ext(cols, f, 0, e);
}

/// Column `x` of the partition table over parts `0..m`: `f(x)` when one of them holds `x`, and 0
/// when none does (index `x` lies in at most one part).
proof fn lemma_sum_part_column(
    f: spec_fn(int) -> real,
    extent: nat,
    parts: Seq<ISet<nat>>,
    x: int,
    m: int,
)
    requires
        parts_cover(extent, parts),
        0 <= x,
        0 <= m <= parts.len(),
    ensures
        (exists|k: int| 0 <= k < m && #[trigger] parts[k].contains(x as nat)) ==> sum_range(
            |k: int|
                if parts[k].contains(x as nat) {
                    f(x)
                } else {
                    0real
                },
            0,
            m,
        ) == f(x),
        (forall|k: int| 0 <= k < m ==> !#[trigger] parts[k].contains(x as nat)) ==> sum_range(
            |k: int|
                if parts[k].contains(x as nat) {
                    f(x)
                } else {
                    0real
                },
            0,
            m,
        ) == 0real,
    decreases m,
{
    reveal(parts_cover);
    let gx = |k: int|
        if parts[k].contains(x as nat) {
            f(x)
        } else {
            0real
        };
    if m == 0 {
        lemma_sum_range_empty(gx, 0, m);
    } else {
        lemma_sum_part_column(f, extent, parts, x, m - 1);
        lemma_sum_range_last(gx, 0, m);
        if parts[m - 1].contains(x as nat) {
            assert forall|k: int| 0 <= k < m - 1 implies !#[trigger] parts[k].contains(
                x as nat,
            ) by {
                if parts[k].contains(x as nat) {
                    assert(parts[m - 1].contains(x as nat));
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// tensors
/// `sum(t)` unfolded: the sum of `t[0..t.len())`.
pub proof fn lemma_sum(t: Seq<real>)
    ensures
        sum(t) == sum_range(|i: int| t[i], 0, t.len() as int),
{
}

/// **The sum of a concatenation** is the sum of the parts.
pub proof fn lemma_sum_concat(a: Seq<real>, b: Seq<real>)
    ensures
        sum(a + b) == sum(a) + sum(b),
{
    let ab = a + b;
    let (fa, fb, fab) = (|i: int| a[i], |i: int| b[i], |i: int| ab[i]);
    let (na, nb) = (a.len() as int, b.len() as int);
    lemma_sum_range_split(fab, 0, na, na + nb);
    assert forall|i: int| 0 <= i < na implies #[trigger] fab(i) == fa(i) by {}
    lemma_sum_range_ext(fab, fa, 0, na);
    let g = |i: int| fab(i + na);
    assert forall|i: int| 0 <= i < nb implies #[trigger] g(i) == fb(i) by {}
    lemma_sum_range_ext(g, fb, 0, nb);
    lemma_sum_range_shift(fab, g, na, 0, nb);
}

} // verus!
