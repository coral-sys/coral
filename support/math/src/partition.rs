//! **Partitions into contiguous runs, and the concatenation of the parts' outputs.** The partition
//! type is `coral_spec`'s `Seq<ISet<nat>>`; this module adds the runs that parallel plans cut a
//! dimension into.
//!
//! - `runs_wf(b, n)`: bounds `b[0] = 0 <= b[1] <= .. <= b[n]` cut `[0, b[n])` into `n` consecutive
//!   runs.
//! - `run_parts(b)`: the partition whose part `k` is the run `[b[k], b[k + 1])`;
//!   `parts_are_runs(parts, b)` says a partition is that one.
//! - `even_bounds(n, w)`: `n` runs of `w` each (`0, w, .., n w`), so even chunks are
//!   `run_parts(even_bounds(n, w))`.
//!
//! Proved: runs are a partition (`lemma_runs_cover`: they cover `[0, b[n])` with each index in
//! exactly one part, and each part is contiguous), and **the outputs of the parts, concatenated in
//! part order, are the whole output** (`lemma_concat_runs`): part `k`'s output is
//! `out.subrange(b[k], b[k + 1])`, and parts may be uneven.
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::index::lemma_step;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::{in_some_part, parts_contiguous, parts_cover};

verus! {

/// **Bounds `b` cut `[0, b[n])` into `n` consecutive runs**: `n + 1` bounds from 0, never
/// decreasing. Closed: callers use `lemma_runs_wf`.
pub closed spec fn runs_wf(b: Seq<nat>, n: nat) -> bool {
    &&& b.len() == n + 1
    &&& b[0] == 0
    &&& forall|p: int| 0 <= p < n ==> #[trigger] b[p] <= b[p + 1]
}

/// **The partition into the runs of `b`**: part `k` is `[b[k], b[k + 1])`, for `k < b.len() - 1`.
pub open spec fn run_parts(b: Seq<nat>) -> Seq<ISet<nat>> {
    Seq::new((b.len() - 1) as nat, |k: int| ISet::new(|x: nat| b[k] <= x < b[k + 1]))
}

/// **`parts` is the partition into the runs of `b`.** Closed: callers use `lemma_parts_are_runs`.
pub closed spec fn parts_are_runs(parts: Seq<ISet<nat>>, b: Seq<nat>) -> bool {
    &&& runs_wf(b, parts.len())
    &&& forall|k: int, x: nat|
        0 <= k < parts.len() ==> (#[trigger] parts[k].contains(x) <==> b[k] <= x < b[k + 1])
}

/// **`n` even runs of `w` each**: the bounds `0, w, 2 w, .., n w`.
pub open spec fn even_bounds(n: nat, w: nat) -> Seq<nat> {
    Seq::new(n + 1, |k: int| (k * w) as nat)
}

// ------------------------------------------------------------------------------------------------
// runs
/// `runs_wf` unfolded.
pub proof fn lemma_runs_wf(b: Seq<nat>, n: nat)
    ensures
        runs_wf(b, n) <==> {
            &&& b.len() == n + 1
            &&& b[0] == 0
            &&& forall|p: int| 0 <= p < n ==> #[trigger] b[p] <= b[p + 1]
        },
{
}

/// `parts_are_runs` unfolded.
pub proof fn lemma_parts_are_runs(parts: Seq<ISet<nat>>, b: Seq<nat>)
    ensures
        parts_are_runs(parts, b) <==> {
            &&& runs_wf(b, parts.len())
            &&& forall|k: int, x: nat|
                0 <= k < parts.len() ==> (#[trigger] parts[k].contains(x) <==> b[k] <= x < b[k + 1])
        },
{
}

/// **Run bounds never decrease**: `b[m] <= b[k]` for `m <= k <= n`.
pub proof fn lemma_runs_mono(b: Seq<nat>, n: nat, m: nat, k: nat)
    requires
        runs_wf(b, n),
        m <= k <= n,
    ensures
        b[m as int] <= b[k as int],
    decreases k - m,
{
    if m < k {
        assert(b[m as int] <= b[(m + 1) as int]);
        lemma_runs_mono(b, n, m + 1, k);
    }
}

/// **`run_parts(b)` is the partition into the runs of `b`.**
pub proof fn lemma_run_parts(b: Seq<nat>, n: nat)
    requires
        runs_wf(b, n),
    ensures
        run_parts(b).len() == n,
        parts_are_runs(run_parts(b), b),
{
    let parts = run_parts(b);
    assert forall|k: int, x: nat| 0 <= k < n implies (#[trigger] parts[k].contains(x) <==> b[k] <= x
        < b[k + 1]) by {
        vstd::iset::lemma_iset_new(|x: nat| b[k] <= x < b[k + 1], x);
    }
}

/// **Even runs are runs**: `even_bounds(n, w)` cuts `[0, n w)` into `n` runs of `w`.
pub proof fn lemma_even_bounds(n: nat, w: nat)
    ensures
        runs_wf(even_bounds(n, w), n),
        even_bounds(n, w)[n as int] == n * w,
        forall|k: int|
            0 <= k < n ==> #[trigger] even_bounds(n, w)[k + 1] == even_bounds(n, w)[k] + w,
{
    let b = even_bounds(n, w);
    assert forall|k: int| 0 <= k < n implies #[trigger] b[k + 1] == b[k] + w by {
        lemma_even_step(n, w, k);
    }
    assert forall|p: int| 0 <= p < n implies #[trigger] b[p] <= b[p + 1] by {
        lemma_even_step(n, w, p);
    }
    lemma_step(n as int, w as int);
}

/// One even step: `even_bounds(n, w)[k + 1] == even_bounds(n, w)[k] + w` for `k < n`.
proof fn lemma_even_step(n: nat, w: nat, k: int)
    requires
        0 <= k < n,
    ensures
        even_bounds(n, w)[k + 1] == even_bounds(n, w)[k] + w,
{
    lemma_step(k, w as int);
    lemma_step(k + 1, w as int);
}

/// The run holding `x < b[m]`: some `k < m` with `b[k] <= x < b[k + 1]`.
proof fn lemma_run_index(b: Seq<nat>, n: nat, m: nat, x: nat) -> (k: int)
    requires
        runs_wf(b, n),
        m <= n,
        x < b[m as int],
    ensures
        0 <= k < m,
        b[k] <= x < b[k + 1],
    decreases m,
{
    let p = m - 1;
    assert(b[p] <= b[p + 1]);
    if b[p] <= x {
        p
    } else {
        lemma_run_index(b, n, p as nat, x)
    }
}

/// **Runs are a partition**: the runs of `b` cover `[0, b[n])`, each index lies in exactly one run,
/// no run names an index outside, and each run is contiguous.
pub proof fn lemma_runs_cover(parts: Seq<ISet<nat>>, b: Seq<nat>)
    requires
        parts_are_runs(parts, b),
    ensures
        parts_cover(b[parts.len() as int], parts),
        parts_contiguous(parts),
{
    reveal(parts_cover);
    reveal(in_some_part);
    reveal(parts_contiguous);
    let n = parts.len();
    let extent = b[n as int];
    assert forall|x: nat| x < extent implies #[trigger] in_some_part(parts, x) by {
        let k = lemma_run_index(b, n, n, x);
        assert(parts[k].contains(x));
    }
    assert forall|k1: int, k2: int, x: nat|
        0 <= k1 < n && 0 <= k2 < n && #[trigger] parts[k1].contains(x)
            && #[trigger] parts[k2].contains(x) implies k1 == k2 by {
        if k1 < k2 {
            lemma_runs_mono(b, n, (k1 + 1) as nat, k2 as nat);
        } else if k2 < k1 {
            lemma_runs_mono(b, n, (k2 + 1) as nat, k1 as nat);
        }
    }
    assert forall|k: int, x: nat| 0 <= k < n && #[trigger] parts[k].contains(x) implies x
        < extent by {
        lemma_runs_mono(b, n, (k + 1) as nat, n);
    }
    assert forall|k: int, x: nat, y: nat, z: nat|
        #![trigger parts[k].contains(x), parts[k].contains(z), parts[k].contains(y)]
        0 <= k < n && parts[k].contains(x) && parts[k].contains(z) && x <= y
            <= z implies parts[k].contains(y) by {}
}

// ------------------------------------------------------------------------------------------------
// outputs
/// **The outputs of the parts, concatenated in part order, are the whole output**: for parts that
/// are the runs of `b`, with `b[n] == out.len()`, part `k`'s output is
/// `out.subrange(b[k], b[k + 1])` and their concatenation is `out`.
pub proof fn lemma_concat_runs<A>(out: Seq<A>, parts: Seq<ISet<nat>>, b: Seq<nat>)
    requires
        parts_are_runs(parts, b),
        b[parts.len() as int] == out.len(),
    ensures
        Seq::new(parts.len(), |k: int| out.subrange(b[k] as int, b[k + 1] as int)).flatten() == out,
{
    let n = parts.len();
    lemma_concat_first_runs(out, b, n, n);
    assert(out.subrange(0, b[n as int] as int) =~= out);
}

/// The first `m` runs of `out`, concatenated in order, are `out.subrange(0, b[m])`.
proof fn lemma_concat_first_runs<A>(out: Seq<A>, b: Seq<nat>, n: nat, m: nat)
    requires
        runs_wf(b, n),
        m <= n,
        b[n as int] <= out.len(),
    ensures
        Seq::new(m, |k: int| out.subrange(b[k] as int, b[k + 1] as int)).flatten() == out.subrange(
            0,
            b[m as int] as int,
        ),
    decreases m,
{
    let f = |k: int| out.subrange(b[k] as int, b[k + 1] as int);
    let s = Seq::new(m, f);
    if m == 0 {
        assert(s.flatten() =~= out.subrange(0, b[m as int] as int));
    } else {
        let p = (m - 1) as nat;
        lemma_concat_first_runs(out, b, n, p);
        let s1 = Seq::new(p, f);
        assert(s =~= s1.push(f(p as int)));
        s1.lemma_flatten_push(f(p as int));
        lemma_runs_mono(b, n, p, m);
        lemma_runs_mono(b, n, m, n);
        lemma_subrange_concat(out, 0, b[p as int] as int, b[m as int] as int);
    }
}

/// `out[lo..mid] + out[mid..hi] == out[lo..hi]`.
proof fn lemma_subrange_concat<A>(out: Seq<A>, lo: int, mid: int, hi: int)
    requires
        0 <= lo <= mid <= hi <= out.len(),
    ensures
        out.subrange(lo, mid) + out.subrange(mid, hi) == out.subrange(lo, hi),
{
    assert(out.subrange(lo, mid) + out.subrange(mid, hi) =~= out.subrange(lo, hi));
}

} // verus!
