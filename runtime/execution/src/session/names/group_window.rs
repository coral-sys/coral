//! **The steps that a batch token reads through a group's window, as positions of its request's
//! chain** (`lemma_group_window`).
//!
//! The batch token at position `k` is in a group, the positions `f` to `z` of the chain. For a
//! token of text both are `k`; for a position of an image they are the image's first and last
//! position. The graph reads every step of the group and the steps that the window reaches back
//! from the batch token. The window may begin before or after the group's first position. So the
//! batch token reads the positions from the earlier of the two (`first_read`) up to `z`, without a
//! gap.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::lone_window::lemma_filter_rest;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    is_chain_to, chain_window, lemma_chain_parent_at, lemma_chain_take, lemma_window_chain,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

/// The first position that the batch token at position `k` reads, by a window of `hi` steps, in a
/// group that begins at position `f`: the window's first position, or the group's if that is
/// earlier. If `hi` is `None`, the window reaches the first step of the chain.
// verus-lint: allow(no-new-open-spec): one number, which the record's check compares with the row's word
pub open spec fn first_read(f: int, k: int, hi: Option<nat>) -> int {
    let own = match hi {
        Some(h) => if k + 1 <= h {
            0
        } else {
            k + 1 - h
        },
        None => 0,
    };
    if f < own {
        f
    } else {
        own
    }
}

/// **Positions `f` to `z` of the chain `c` are the group of position `k`**: the groups of `f` and
/// of `k` end at the step of position `z`, and the step before position `f` is of another group.
// verus-lint: allow(no-new-open-spec): five comparisons, which the giver shows from what the session told of the row
pub open spec fn group_at(d: StepGraph, c: Seq<StepId>, k: int, f: int, z: int) -> bool {
    &&& 0 <= f <= k <= z < c.len() && c[z].0 < d.steps.len()
    &&& d.steps[c[f].0 as int].last == c[z] && d.steps[c[k].0 as int].last == c[z]
    &&& f > 0 ==> d.steps[c[f - 1].0 as int].last != c[z]
}

/// The step numbers of a chain do not decrease.
proof fn lemma_chain_up(d: StepGraph, e: EdgeId, c: Seq<StepId>, i: int, j: int)
    requires
        is_chain_to(d, c.last(), e, c),
        0 <= i <= j < c.len(),
    ensures
        c[i].0 <= c[j].0,
        i < j ==> c[i].0 < c[j].0,
    decreases j - i,
{
    if i < j {
        lemma_chain_parent_at(d, c.last(), e, c, j);
        assert(parent(d, c[j], e) == Some(c[j - 1]));
        lemma_chain_up(d, e, c, i, j - 1);
    }
}

/// Of the positions up to `z`, exactly those from `f` on are of the group that ends there.
proof fn lemma_group_places(d: StepGraph, e: EdgeId, c: Seq<StepId>, k: int, f: int, z: int, q: int)
    requires
        step_graph_wf(d),
        is_chain_to(d, c.last(), e, c),
        group_at(d, c, k, f, z),
        0 <= q <= z,
    ensures
        c[q].0 < d.steps.len(),
        group_end(d, c[q]) == c[z] <==> f <= q,
{
    lemma_chain_up(d, e, c, q, z);
    assert(group_whole(d, c[q]));
    assert(group_end(d, c[q]) == d.steps[c[q].0 as int].last);
    if f <= q {
        lemma_chain_up(d, e, c, f, q);
        assert(group_whole(d, c[f])) by {
            assert(c[f].0 < d.steps.len());
        }
        reveal(group_whole);
        if f < q {
            assert(d.steps[c[q].0 as int].last == c[z]);
        }
    } else if d.steps[c[q].0 as int].last == c[z] {
        // The group runs from position `q` on without a gap, so it contains the position before
        // `f`.
        lemma_chain_up(d, e, c, q, f - 1);
        lemma_chain_up(d, e, c, f - 1, z);
        reveal(group_whole);
        if q < f - 1 {
            assert(d.steps[c[f - 1].0 as int].last == c[z]);
        }
        assert(false);
    }
}

/// The depth of the step at position `q` of a chain is `q`.
proof fn lemma_place_depth(d: StepGraph, e: EdgeId, c: Seq<StepId>, q: int)
    requires
        is_chain_to(d, c.last(), e, c),
        0 <= q < c.len(),
    ensures
        depth(d, c[q], e) == q,
    decreases q,
{
    lemma_chain_parent_at(d, c.last(), e, c, q);
    reveal_with_fuel(depth, 1);
    if q > 0 {
        assert(parent(d, c[q], e) == Some(c[q - 1]));
        lemma_place_depth(d, e, c, q - 1);
    }
}

/// **The window of a batch token with its whole group is a range of the chain**: from the first
/// position that the batch token reads to the last of the group.
pub(super) proof fn lemma_group_window(
    d: StepGraph,
    c: Seq<StepId>,
    w: DepWindow,
    k: int,
    f: int,
    z: int,
)
    requires
        step_graph_wf(d),
        w.pick is Group && w.edge == d.group && w.lo == 0,
        is_chain_to(d, c.last(), w.edge, c),
        group_at(d, c, k, f, z),
    ensures
        0 <= first_read(f, k, w.hi) <= k,
        window_steps(d, c[k], w) == c.subrange(first_read(f, k, w.hi), z + 1),
{
    let (e, y, has) = (w.edge, first_read(f, k, w.hi), taken(d, c[k], w));
    let run = c.take(z + 1);
    lemma_group_places(d, e, c, k, f, z, k);
    assert(chain_steps(d, c[z], e) == run) by {
        let whole = DepWindow { edge: e, lo: 0, hi: None, pick: Pick::Each };
        lemma_chain_take(d, c.last(), e, c, z);
        lemma_window_chain(d, c[z], whole, run);
        assert(window_steps(d, c[z], whole) == past_steps(d, c[z], whole));
        assert(chain_window(run, whole) =~= run);
    }
    lemma_place_depth(d, e, c, k);
    assert forall|q: int| 0 <= q < run.len() implies has(#[trigger] run[q]) == (q >= y) by {
        assert(run[q] == c[q]);
        lemma_group_places(d, e, c, k, f, z, q);
        lemma_place_depth(d, e, c, q);
        assert(near(d, c[k], w, c[q]) == (q <= k && (w.hi matches Some(h) ==> k - q < h)));
    }
    lemma_filter_rest(run, has, y);
    assert(run.subrange(y, run.len() as int) =~= c.subrange(y, z + 1));
}

/// An image at positions 12 to 267 and a window of 50 steps. The batch token at position 100 reads
/// from the image's first position, 39 before the window's own. The one at position 12 reads from
/// the first position of the chain.
proof fn control_the_way_back_to_the_first_place()
    ensures
        first_read(12, 100, Some(50)) == 12,
        first_read(12, 12, Some(50)) == 0,
        first_read(12, 40, Some(50)) == 0,
        first_read(12, 267, None) == 0,
        first_read(300, 300, Some(50)) == 251,
{
}

/// **A batch token whose word names a later first position is refused**: the window has more
/// members than the batch token counts.
proof fn control_a_later_first_place(
    d: StepGraph,
    c: Seq<StepId>,
    w: DepWindow,
    k: int,
    f: int,
    z: int,
    y: int,
)
    requires
        step_graph_wf(d),
        w.pick is Group && w.edge == d.group && w.lo == 0,
        is_chain_to(d, c.last(), w.edge, c),
        group_at(d, c, k, f, z),
        first_read(f, k, w.hi) < y <= z,
    ensures
        window_steps(d, c[k], w).len() != z + 1 - y,
{
    lemma_group_window(d, c, w, k, f, z);
}

} // verus!
