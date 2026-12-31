//! Proofs about what `coral_spec::{model::graph, optimization::rewrite}` defines, and what only
//! they name.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_fundamental_div_mod, lemma_mod_bound, lemma_mod_multiples_basic};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add,
    lemma_mul_strict_inequality_converse,
};
use vstd::prelude::*;

verus! {

/// Nothing padded.
pub open spec fn no_padding() -> PaddingSpec {
    PaddingSpec { pad: None, padded: IMap::empty() }
}

/// A graph that declares no padding needs no proof about it.
pub proof fn lemma_no_padding(g: OperatorGraph)
    requires
        g.padding == no_padding(),
    ensures
        padding_ok(g),
        forall|d: StepGraph, s: StepId| !#[trigger] is_pad(g, d, s),
        forall|d: StepGraph| #[trigger] step_graph_pads_ok(g, d),
{
}

/// `d1` extends `d0` by appending steps.
pub open spec fn step_graph_extends(d0: StepGraph, d1: StepGraph) -> bool {
    d0.steps.is_prefix_of(d1.steps)
}

// ---------------------------------------------------------------- The steps of a window
/// The step `back` steps before `s` ends a block of `k`: so many steps of the chain are up to it,
/// itself among them, that `k` divides them.
// verus-lint: allow(no-new-open-spec-theorems): one divisibility, a word of what lemma_end_at and lemma_end_has say
pub open spec fn ends_block(d: StepGraph, s: StepId, w: DepWindow, back: nat, k: nat) -> bool {
    k >= 1 && (depth(d, s, w.edge) + 1 - back) % k as int == 0
}

/// How far before `s` member `j` of its window over blocks of `k` stands.
spec fn end_back(d: StepGraph, s: StepId, w: DepWindow, k: nat, j: int) -> int {
    let n = depth(d, s, w.edge) + 1;
    n - k * ((n - window_top(d, s, w)) / k as int + j + 1)
}

/// That lies in the window, and a block ends there.
proof fn lemma_block_back(d: StepGraph, s: StepId, w: DepWindow, k: nat, j: int)
    requires
        k >= 1 && w.lo < window_top(d, s, w),
        0 <= j < (depth(d, s, w.edge) + 1 - w.lo) / k as int - (depth(d, s, w.edge) + 1
            - window_top(d, s, w)) / k as int,
    ensures
        w.lo <= end_back(d, s, w, k, j) < window_top(d, s, w),
        (depth(d, s, w.edge) + 1 - end_back(d, s, w, k, j)) % k as int == 0,
{
    let (n, top, lo, e) = (
        depth(d, s, w.edge) + 1,
        window_top(d, s, w) as int,
        w.lo as int,
        k as int,
    );
    let (first, last) = ((n - top) / e, (n - lo) / e);
    lemma_fundamental_div_mod(n - top, e);
    lemma_fundamental_div_mod(n - lo, e);
    lemma_mod_bound(n - top, e);
    lemma_mod_bound(n - lo, e);
    lemma_mul_inequality(first + 1, first + j + 1, e);
    lemma_mul_inequality(first + j + 1, last, e);
    lemma_mul_is_distributive_add(e, first, 1);
    lemma_mul_is_commutative(e, first + 1);
    lemma_mul_is_commutative(e, first + j + 1);
    lemma_mul_is_commutative(e, last);
    lemma_mod_multiples_basic(first + j + 1, e);
}

/// **Member `j` of a window is a step inside it that ends a block**: `back` steps before `s`.
pub proof fn lemma_end_at(d: StepGraph, s: StepId, w: DepWindow, k: nat, j: int) -> (back: nat)
    requires
        0 <= j < end_steps(d, s, w, k).len(),
    ensures
        w.lo <= back < window_top(d, s, w) && back <= depth(d, s, w.edge),
        ends_block(d, s, w, back, k),
        end_steps(d, s, w, k)[j] == ancestor(d, s, w.edge, back).unwrap(),
{
    lemma_block_back(d, s, w, k, j);
    end_back(d, s, w, k, j) as nat
}

/// **And each such step is a member**: a window leaves none out.
pub proof fn lemma_end_has(d: StepGraph, s: StepId, w: DepWindow, k: nat, back: nat) -> (j: int)
    requires
        w.lo <= back < window_top(d, s, w),
        ends_block(d, s, w, back, k),
    ensures
        0 <= j < end_steps(d, s, w, k).len(),
        end_steps(d, s, w, k)[j] == ancestor(d, s, w.edge, back).unwrap(),
{
    let (n, top, lo, e) = (
        depth(d, s, w.edge) + 1,
        window_top(d, s, w) as int,
        w.lo as int,
        k as int,
    );
    let (first, last, q) = ((n - top) / e, (n - lo) / e, (n - back) / e);
    lemma_fundamental_div_mod(n - top, e);
    lemma_fundamental_div_mod(n - lo, e);
    lemma_fundamental_div_mod(n - back, e);
    lemma_mod_bound(n - top, e);
    lemma_mod_bound(n - lo, e);
    lemma_mul_is_commutative(e, first);
    lemma_mul_is_commutative(e, q);
    lemma_mul_is_commutative(e, last);
    lemma_mul_is_distributive_add(e, last, 1);
    lemma_mul_is_commutative(e, last + 1);
    lemma_mul_strict_inequality_converse(first, q, e);
    lemma_mul_strict_inequality_converse(q, last + 1, e);
    q - first - 1
}

} // verus!
