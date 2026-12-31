//! **Runs counted in units and in entries.** A plan cuts a dimension in units (attention heads,
//! single columns); a tensor counts entries. With `w` entries a unit, run `k` of units
//! `b[k] .. b[k + 1]` is run `b[k] w .. b[k + 1] w` of entries.
//!
//! Proved: the scaled bounds are runs again (`lemma_runs_scaled`), a run of indices has as many
//! members as its length (`lemma_run_len`), and a sum over the whole range is the sum of its runs'
//! sums (`lemma_sum_runs`).
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::index::lemma_nat_distrib;
#[cfg(verus_keep_ghost)]
use crate::partition::{lemma_runs_mono, lemma_runs_wf, runs_wf};
#[cfg(verus_keep_ghost)]
use crate::sum::{lemma_sum_range_empty, lemma_sum_range_last, lemma_sum_range_split, sum_range};

verus! {

/// The bounds in entries, for units of `w` entries.
pub open spec fn scaled(b: Seq<nat>, w: nat) -> Seq<nat> {
    b.map_values(|x: nat| x * w)
}

/// `a <= b` gives `a * w <= b * w`.
pub proof fn lemma_scale_mono(a: nat, b: nat, w: nat)
    requires
        a <= b,
    ensures
        a * w <= b * w,
        b * w - a * w == (b - a) * w,
{
    lemma_nat_distrib(b, a, (b - a) as nat, w);
}

/// **Runs of units are runs of entries.**
pub proof fn lemma_runs_scaled(b: Seq<nat>, n: nat, w: nat)
    requires
        runs_wf(b, n),
    ensures
        runs_wf(scaled(b, w), n),
        scaled(b, w)[n as int] == b[n as int] * w,
{
    lemma_runs_wf(b, n);
    let s = scaled(b, w);
    assert(s[0] == 0 * w);
    assert forall|p: int| 0 <= p < n implies #[trigger] s[p] <= s[p + 1] by {
        assert(b[p] <= b[p + 1]);
        lemma_scale_mono(b[p], b[p + 1], w);
    }
    lemma_runs_wf(s, n);
}

/// `a (b c) == b (a c)`.
pub proof fn lemma_swap(a: nat, b: nat, c: nat)
    ensures
        a * (b * c) == b * (a * c),
{
    vstd::arithmetic::mul::lemma_mul_is_associative(a as int, b as int, c as int);
    vstd::arithmetic::mul::lemma_mul_is_associative(b as int, a as int, c as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(a as int, b as int);
}

/// A run of naturals is finite and has as many members as its length.
pub proof fn lemma_run_len(s: ISet<nat>, lo: nat, hi: nat)
    requires
        lo <= hi,
        forall|x: nat| #[trigger] s.contains(x) <==> lo <= x < hi,
    ensures
        s.finite(),
        s.len() == hi - lo,
    decreases hi - lo,
{
    broadcast use {vstd::iset::lemma_iset_empty_finite, vstd::iset::lemma_iset_empty_len};

    if lo == hi {
        assert(s =~= ISet::<nat>::empty());
    } else {
        let x = (hi - 1) as nat;
        let r = s.remove(x);
        lemma_run_len(r, lo, x);
        assert(s =~= r.insert(x));
        vstd::iset::lemma_iset_insert_finite(r, x);
        vstd::iset::lemma_iset_insert_len(r, x);
    }
}

// ---------------------------------------------------------------- The reduction split
/// A sum over consecutive runs is the sum of the runs' sums.
pub proof fn lemma_sum_runs(f: spec_fn(int) -> real, b: Seq<nat>, n: nat, m: nat)
    requires
        runs_wf(b, n),
        m <= n,
    ensures
        sum_range(f, 0, b[m as int] as int) == sum_range(
            |k: int| sum_range(f, b[k] as int, b[k + 1] as int),
            0,
            m as int,
        ),
    decreases m,
{
    let g = |k: int| sum_range(f, b[k] as int, b[k + 1] as int);
    lemma_runs_wf(b, n);
    if m == 0 {
        lemma_sum_range_empty(f, 0, b[0] as int);
        lemma_sum_range_empty(g, 0, 0);
    } else {
        let p = (m - 1) as nat;
        lemma_sum_runs(f, b, n, p);
        lemma_runs_mono(b, n, 0, p);
        lemma_runs_mono(b, n, p, m);
        lemma_sum_range_split(f, 0, b[p as int] as int, b[m as int] as int);
        lemma_sum_range_last(g, 0, m as int);
    }
}

} // verus!
