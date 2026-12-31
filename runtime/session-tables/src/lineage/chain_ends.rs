//! **The steps of a chain that each end a block**, as places on the chain. A read of one kept value
//! per block names member `j` by the place that ends block `j`, and this says that the graph's
//! window reaches those steps and no other.
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::{lemma_closed_below, closing_place};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{depth, window_steps, DepWindow};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::Pick;

verus! {

/// Of the steps of chain `c`, those that end a block of `k`, oldest first.
// verus-lint: allow(no-new-open-spec): the names of a record compare a port's members with it
pub open spec fn chain_ends(c: Seq<StepId>, k: int) -> Seq<StepId> {
    Seq::new((c.len() as int / k) as nat, |j: int| c[closing_place(k, j)])
}

/// **What a window reaches that takes the ends of blocks, from a step back to the root**: for each
/// closed block `j`, the step at place `k j + k - 1` of the step's chain. That is the step itself
/// if it ends a block.
pub proof fn lemma_window_ends(d: StepGraph, s: StepId, w: DepWindow, c: Seq<StepId>, k: nat)
    requires
        is_chain_to(d, s, w.edge, c),
        w.lo == 0 && w.hi is None && w.pick == Pick::Ends(k) && k >= 1,
    ensures
        window_steps(d, s, w) == chain_ends(c, k as int),
        forall|j: int|
            0 <= j < chain_ends(c, k as int).len() ==> 0 <= #[trigger] closing_place(k as int, j)
                < c.len(),
{
    lemma_depth_chain(d, s, w.edge, c);
    let (n, e) = (c.len() as int, k as int);
    vstd::arithmetic::div_mod::lemma_basic_div(0, e);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(n, e);
    let (ws, cs) = (window_steps(d, s, w), chain_ends(c, e));
    assert(ws.len() == cs.len());
    assert forall|j: int| 0 <= j < cs.len() implies 0 <= #[trigger] closing_place(e, j) < n && ws[j]
        == cs[j] by {
        lemma_closed_below(e, n, j);
        vstd::arithmetic::mul::lemma_mul_nonnegative(e, j);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add(e, j, 1);
        let back = (n - e * (0 + j + 1)) as nat;
        assert(ancestor(d, s, w.edge, back) == Some(c[n - 1 - back]));
    }
    assert(ws =~= cs);
}

/// In a chain of ten steps with blocks of four, places 3 and 7, counted from 0, each end a block,
/// and places 8 and 9 are in an open block. With blocks of one every step ends its own.
proof fn lemma_ends_example(c: Seq<StepId>)
    requires
        c.len() == 10,
    ensures
        chain_ends(c, 4) =~= seq![c[3], c[7]],
        chain_ends(c, 1) =~= c,
        chain_ends(c, 128) =~= Seq::empty(),
{
}

} // verus!
