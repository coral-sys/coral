//! **A row that ends its own group reads it as steps that follow each other** ([`lemma_in_order`]).
//!
//! A window with the reader's group (`Pick::Group`) has the steps of the group behind the reader
//! too. Where the window's last step is the reader's own, none is behind it: the group's steps
//! before the reader and those that the window reaches back to are then one run of the chain, and
//! the window is that of a read of each step, with another end. An extended operand may stand for
//! such an edge (`extended_follows`, `extended_members_exact`).
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::window::lemma_ancestor_depth;
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::derive_proof::exact::{lemma_filter_tail, lemma_turn_in_group};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::Pick;
use vstd::prelude::*;

verus! {

/// The last step of the reader's group is the last of its own.
proof fn lemma_end_of_end(d: StepGraph, s: StepId)
    ensures
        group_end(d, group_end(d, s)) == group_end(d, s),
{
    if s.0 < d.steps.len() && group_whole(d, s) {
        assert(s.0 <= group_end(d, s).0) by {
            reveal(group_whole);
        }
        lemma_turn_in_group(d, s, group_end(d, s));
    }
}

/// **The last step of a window that holds the reader's group is the group's last one.**
pub(super) proof fn lemma_group_last(d: StepGraph, s: StepId, w: DepWindow)
    requires
        holds_group(d, w),
    ensures
        window_steps(d, s, w).len() > 0,
        window_steps(d, s, w).last() == group_end(d, s),
{
    let z = group_end(d, s);
    let c = chain_steps(d, z, w.edge);
    lemma_end_of_end(d, s);
    lemma_ancestor_depth(d, z, w.edge, 0);
    assert(c.len() > 0 && c.last() == z);
    assert(taken(d, s, w)(c.last()));
    reveal(Seq::filter);
}

/// A step of the chain that the window takes is followed by one that it takes, up to `s`, the last
/// of its group.
proof fn lemma_next_taken(d: StepGraph, s: StepId, w: DepWindow, back: nat)
    requires
        holds_group(d, w) && w.lo == 0,
        group_end(d, s) == s,
        1 <= back <= depth(d, s, w.edge),
        taken(d, s, w)(ancestor(d, s, w.edge, back).unwrap()),
    ensures
        taken(d, s, w)(ancestor(d, s, w.edge, (back - 1) as nat).unwrap()),
{
    let (a, next) = (
        ancestor(d, s, w.edge, back).unwrap(),
        ancestor(d, s, w.edge, (back - 1) as nat).unwrap(),
    );
    lemma_ancestor_depth(d, s, w.edge, back);
    lemma_ancestor_depth(d, s, w.edge, (back - 1) as nat);
    if !near(d, s, w, a) {
        assert(group_end(d, a) == s && a.0 < s.0);
        assert(parent(d, next, w.edge) == Some(a));
        assert(a.0 < next.0 <= s.0);
        lemma_turn_in_group(d, a, next);
    }
}

/// From where on the window takes the chain: `m` is the number of steps that it leaves out. All
/// further back than `back` are left out already.
proof fn lemma_cut(d: StepGraph, s: StepId, w: DepWindow, back: nat) -> (top: nat)
    requires
        holds_group(d, w) && w.lo == 0,
        group_end(d, s) == s,
        back <= depth(d, s, w.edge),
        forall|k: nat| k <= back ==> taken(d, s, w)(#[trigger] ancestor(d, s, w.edge, k).unwrap()),
    ensures
        back < top <= depth(d, s, w.edge) + 1,
        forall|k: nat|
            k <= depth(d, s, w.edge) ==> taken(d, s, w)(
                #[trigger] ancestor(d, s, w.edge, k).unwrap(),
            ) == (k < top),
    decreases depth(d, s, w.edge) - back,
{
    let next = back + 1;
    if next > depth(d, s, w.edge) {
        next
    } else if taken(d, s, w)(ancestor(d, s, w.edge, next).unwrap()) {
        lemma_cut(d, s, w, next)
    } else {
        assert forall|k: nat| next <= k <= depth(d, s, w.edge) implies !taken(d, s, w)(
            #[trigger] ancestor(d, s, w.edge, k).unwrap(),
        ) by {
            lemma_none_further(d, s, w, next, k);
        }
        next
    }
}

/// Once the window leaves a step out it takes none before it.
proof fn lemma_none_further(d: StepGraph, s: StepId, w: DepWindow, out: nat, k: nat)
    requires
        holds_group(d, w) && w.lo == 0,
        group_end(d, s) == s,
        1 <= out <= k <= depth(d, s, w.edge),
        !taken(d, s, w)(ancestor(d, s, w.edge, out).unwrap()),
    ensures
        !taken(d, s, w)(ancestor(d, s, w.edge, k).unwrap()),
    decreases k,
{
    if out < k {
        lemma_none_further(d, s, w, out, (k - 1) as nat);
        if taken(d, s, w)(ancestor(d, s, w.edge, k).unwrap()) {
            lemma_next_taken(d, s, w, k);
        }
    }
}

/// **The window of a reader that ends its group is that of a read of each step**, `to`: from the
/// reader back, without a gap.
pub(crate) proof fn lemma_in_order(d: StepGraph, s: StepId, w: DepWindow) -> (to: DepWindow)
    requires
        w.pick is Each || w.pick is Group && w.lo == 0 && window_steps(d, s, w).len() > 0
            && window_steps(d, s, w).last() == s,
    ensures
        to.pick is Each && to.edge == w.edge && to.lo == w.lo,
        window_steps(d, s, to) == window_steps(d, s, w),
{
    if !holds_group(d, w) {
        let to = DepWindow { pick: Pick::Each, ..w };
        assert(window_top(d, s, to) == window_top(d, s, w));
        assert(window_steps(d, s, to) =~= window_steps(d, s, w));
        return to;
    }
    lemma_group_last(d, s, w);
    lemma_ancestor_depth(d, s, w.edge, 0);
    assert(ancestor(d, s, w.edge, 0) == Some(s));
    let top = lemma_cut(d, s, w, 0);
    let to = DepWindow { hi: Some(top), pick: Pick::Each, ..w };
    let c = chain_steps(d, s, w.edge);
    let m = c.len() - top;
    assert(c.len() == depth(d, s, w.edge) + 1);
    assert forall|i: int| 0 <= i < c.len() implies taken(d, s, w)(#[trigger] c[i]) == (m <= i) by {
        assert(c[i] == ancestor(d, s, w.edge, (c.len() - 1 - i) as nat).unwrap());
    }
    lemma_filter_tail(c, taken(d, s, w), m);
    assert(window_steps(d, s, to) =~= c.skip(m));
    to
}

} // verus!
