//! The cut's invocations are valid (`invocations_ok`): the step graph prefix below the first step a
//! later invocation runs (`invocations_floor`) is well formed and padded as the reference graph
//! says, and invocations `0..=k` partition its real steps in order.
//!
//! The cut step graph is a prefix of the run's: below its length every step keeps its parents,
//! stage and padding, and a parent is numbered below its child, so depths and the padding rule are
//! the run's. A real step below the cut's top is run by some invocation of `r`, and that invocation
//! is one of `0..=k`: the step just below the top is run by an invocation `<= k`, and a later
//! invocation's steps are all numbered above it.
#[cfg(verus_keep_ghost)]
use crate::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- A step graph prefix
/// The first `n` steps of step graph `d`.
pub open spec fn step_graph_take(d: StepGraph, n: nat) -> StepGraph {
    StepGraph { steps: d.steps.take(n as int), group: d.group }
}

/// Below `n` a step of the prefix has the step graph's parents and padding; at or above `n` it has
/// neither.
proof fn lemma_take_step(g: OperatorGraph, d: StepGraph, n: nat, s: StepId, e: EdgeId)
    requires
        n <= d.steps.len(),
    ensures
        s.0 < n ==> step_graph_take(d, n).steps[s.0 as int] == d.steps[s.0 as int],
        s.0 < n ==> parent(step_graph_take(d, n), s, e) == parent(d, s, e),
        s.0 >= n ==> parent(step_graph_take(d, n), s, e) is None,
        is_pad(g, step_graph_take(d, n), s) == (s.0 < n && is_pad(g, d, s)),
{
}

/// Below `n` a step of the prefix has the step graph's depth along every edge (its ancestors are
/// numbered below it).
proof fn lemma_take_depth(d: StepGraph, n: nat, s: StepId, e: EdgeId)
    requires
        n <= d.steps.len(),
        s.0 < n,
    ensures
        depth(step_graph_take(d, n), s, e) == depth(d, s, e),
    decreases s.0,
{
    assert(parent(step_graph_take(d, n), s, e) == parent(d, s, e));
    match parent(d, s, e) {
        Some(p) => {
            if p.0 < s.0 {
                lemma_take_depth(d, n, p, e);
            }
        },
        None => {},
    }
}

/// Below `n` the prefix pads a step exactly as the step graph does.
proof fn lemma_take_pads(g: OperatorGraph, d: StepGraph, n: nat, s: StepId, e: EdgeId)
    requires
        n <= d.steps.len(),
        s.0 < n,
    ensures
        step_pads_ok(g, step_graph_take(d, n), s, e) == step_pads_ok(g, d, s, e),
{
    let dt = step_graph_take(d, n);
    lemma_take_step(g, d, n, s, e);
    match parent(d, s, e) {
        Some(q) => lemma_take_step(g, d, n, q, e),
        None => {},
    }
    if g.padding.padded.contains_key(e) {
        let b = g.padding.padded[e].base;
        lemma_take_step(g, d, n, s, b);
        match parent(d, s, b) {
            Some(p) => lemma_take_step(g, d, n, p, e),
            None => {},
        }
        match parent(d, s, e) {
            Some(q) => {
                lemma_take_step(g, d, n, q, e);
                lemma_take_depth(d, n, q, e);
            },
            None => {},
        }
        assert(pad_parent_ok(g, dt, s, e) == pad_parent_ok(g, d, s, e));
    }
}

/// The first `n` steps cut no group: the last step of the group of each of them is among them.
#[verifier::opaque]
pub open spec fn cuts_no_group(d: StepGraph, n: nat) -> bool {
    forall|s: StepId| s.0 < n ==> (#[trigger] d.steps[s.0 as int]).last.0 < n
}

/// In a prefix `d0` of `d1` that cuts no group, a step's group is whole exactly when it is in `d1`.
pub(super) proof fn lemma_group_prefix(d0: StepGraph, d1: StepGraph, n: nat, s: StepId)
    requires
        n <= d1.steps.len(),
        d0.steps == d1.steps.take(n as int) && d0.group == d1.group,
        cuts_no_group(d1, n),
        s.0 < n,
    ensures
        group_whole(d0, s) == group_whole(d1, s),
        d0.steps[s.0 as int] == d1.steps[s.0 as int],
        d1.steps[s.0 as int].last.0 < n,
{
    reveal(cuts_no_group);
    reveal(group_whole);
    let z = d1.steps[s.0 as int].last;
    assert(d0.steps[s.0 as int] == d1.steps[s.0 as int]);
    assert forall|t: int| 0 <= t < n implies #[trigger] d0.steps[t] == d1.steps[t] by {}
    assert forall|t: StepId, e: EdgeId| t.0 < n implies #[trigger] parent(d0, t, e) == parent(
        d1,
        t,
        e,
    ) by {
        assert(d0.steps[t.0 as int] == d1.steps[t.0 as int]);
    }
    assert(z.0 < n && d0.steps.len() == n);
    // One way and back: the two have the same steps and parents below `n`.
    assert forall|a: StepGraph, b: StepGraph|
        (a == d0 && b == d1 || a == d1 && b == d0) && #[trigger] group_whole(
            a,
            s,
        ) implies #[trigger] group_whole(b, s) by {
        assert forall|t: int| s.0 < t <= z.0 implies (#[trigger] b.steps[t]).last == z && parent(
            b,
            StepId(t as nat),
            b.group,
        ) == Some(StepId((t - 1) as nat)) by {
            assert(a.steps[t].last == z);
        }
        assert forall|t: StepId, e: EdgeId| s.0 <= t.0 <= z.0 && e != b.group implies ((
        #[trigger] parent(b, t, e)) matches Some(p) ==> b.steps[p.0 as int].last != z) by {
            if let Some(p) = parent(b, t, e) {
                assert(parent(a, t, e) == Some(p));
                assert(p.0 < n && a.steps[p.0 as int] == b.steps[p.0 as int]);
            }
        }
    }
}

/// A prefix of a well-formed step graph that the reference graph's padding rule holds of is well
/// formed and padded the same way, if it cuts no group.
proof fn lemma_take_step_graph(g: OperatorGraph, d: StepGraph, n: nat)
    requires
        n <= d.steps.len(),
        cuts_no_group(d, n),
        step_graph_wf(d),
        step_graph_pads_ok(g, d),
    ensures
        step_graph_wf(step_graph_take(d, n)),
        step_graph_pads_ok(g, step_graph_take(d, n)),
{
    let dt = step_graph_take(d, n);
    assert forall|i: int, e: EdgeId|
        0 <= i < dt.steps.len() && #[trigger] dt.steps[i].parents.contains_key(
            e,
        ) implies dt.steps[i].parents[e].0 < i by {
        assert(dt.steps[i] == d.steps[i]);
        assert(d.steps[i].parents.contains_key(e));
    }
    assert forall|s: StepId| s.0 < dt.steps.len() implies #[trigger] group_whole(dt, s) by {
        assert(group_whole(d, s));
        lemma_group_prefix(dt, d, n, s);
    }
    assert forall|s: StepId, e: EdgeId|
        #![trigger parent(dt, s, e)]
        s.0 < dt.steps.len() implies step_pads_ok(g, dt, s, e) by {
        lemma_take_pads(g, d, n, s, e);
        assert(parent(d, s, e) == parent(d, s, e));
        assert(step_pads_ok(g, d, s, e));
    }
}

// ---------------------------------------------------------------- The cut's invocations
/// An invocation of the cut is an invocation `0..=k` of `r`, unchanged.
proof fn lemma_cut_in_invocation(r: Run, k: nat, k2: int, s: StepId)
    requires
        k < r.invocations.len(),
    ensures
        in_invocation(cut(r, k), k2, s) == (k2 <= k && in_invocation(r, k2, s)),
        0 <= k2 <= k ==> cut(r, k).invocations[k2] == r.invocations[k2],
{
    lemma_cut_parts(r, k);
}

/// The cut step graph is the run's first `invocations_floor(r, k + 1)` steps: every step
/// invocations `0..=k` run or name is below that, and every step a later invocation runs is at or
/// above it.
proof fn lemma_cut_top(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
    ensures
        cut(r, k).step_graph == step_graph_take(r.step_graph, invocations_floor(r, k + 1)),
        invocations_floor(r, k + 1) <= r.step_graph.steps.len(),
        forall|k2: int, s: StepId|
            0 <= k2 <= k && #[trigger] in_invocation(r, k2, s) ==> s.0 < invocations_floor(
                r,
                k + 1,
            ),
        forall|k2: int, key: ItemKey|
            0 <= k2 <= k && #[trigger] r.invocations[k2].names.contains_key(key)
                ==> r.invocations[k2].names[key].0 < invocations_floor(r, k + 1),
        forall|k3: int, s: StepId|
            k < k3 && #[trigger] in_invocation(r, k3, s) ==> invocations_floor(r, k + 1) <= s.0,
{
    reveal(invocations_ok_through);
    let f = invocations_floor(r, k + 1);
    lemma_cut_parts(r, k);
    lemma_invocations_floor(r, k + 1);
    assert forall|k3: int, s: StepId| k < k3 && #[trigger] in_invocation(r, k3, s) implies f
        <= s.0 by {
        let i = choose|i: int|
            0 <= i < r.invocations[k3].steps.len() && r.invocations[k3].steps[i] == s;
        assert(f <= r.invocations[k3].steps[i].0);
    }
    if f < r.step_graph.steps.len() {
        let (k3, i) = choose|k3: int, i: int|
            k + 1 <= k3 < r.invocations.len() && 0 <= i < r.invocations[k3].steps.len() && (
            #[trigger] r.invocations[k3].steps[i]).0 == f;
        let s3 = r.invocations[k3].steps[i];
        assert(in_invocation(r, k3, s3));
        assert forall|k2: int, s: StepId|
            0 <= k2 <= k && #[trigger] in_invocation(r, k2, s) implies s.0 < f by {
            assert(in_invocation(r, k2, s) && in_invocation(r, k3, s3) && k2 < k3);
        }
        assert forall|k2: int, key: ItemKey|
            0 <= k2 <= k && #[trigger] r.invocations[k2].names.contains_key(
                key,
            ) implies r.invocations[k2].names[key].0 < f by {
            assert(r.invocations[k2].names.contains_key(key) && in_invocation(r, k3, s3) && k2
                < k3);
        }
    } else {
        assert forall|k2: int, key: ItemKey|
            0 <= k2 <= k && #[trigger] r.invocations[k2].names.contains_key(
                key,
            ) implies r.invocations[k2].names[key].0 < f by {
            let nm = r.invocations[k2].names[key];
            if !is_pad(optimized_graph(d), r.step_graph, nm) {
                let k3 = choose|k3: int| k3 <= k2 && #[trigger] in_invocation(r, k3, nm);
                assert(in_invocation(r, k3, nm));
            }
        }
    }
}

/// A real step below the cut's top is run by an invocation `0..=k`: some invocation of `r` runs it,
/// and an invocation after `k` runs only steps at or above the top.
proof fn lemma_cut_step_has_invocation(d: Deployment, r: Run, k: nat, s: StepId)
    requires
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
        s.0 < invocations_floor(r, k + 1),
        !is_pad(optimized_graph(d), r.step_graph, s),
    ensures
        step_has_invocation(cut(r, k), s),
{
    reveal(invocations_ok_through);
    lemma_cut_top(d, r, k);
    assert(step_has_invocation(r, s));
    let k2 = choose|k2: int| #[trigger] in_invocation(r, k2, s);
    lemma_cut_in_invocation(r, k, k2, s);
    assert(in_invocation(cut(r, k), k2, s));
}

/// A cut after an invocation cuts no group, since one invocation computes all of it
/// (`groups_in_one_invocation`).
pub(super) proof fn lemma_cut_no_group(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
    ensures
        cuts_no_group(r.step_graph, invocations_floor(r, k + 1)),
{
    let (t, g) = (invocations_floor(r, k + 1), optimized_graph(d));
    lemma_cut_top(d, r, k);
    reveal(cuts_no_group);
    assert forall|s: StepId| s.0 < t implies (#[trigger] r.step_graph.steps[s.0 as int]).last.0
        < t by {
        reveal(groups_in_one_invocation);
        assert(groups_in_one_invocation(g, r)) by {
            reveal(invocations_ok_through);
        }
        if !is_pad(g, r.step_graph, s) {
            lemma_cut_step_has_invocation(d, r, k, s);
            assert(step_has_invocation(cut(r, k), s));
            let k2 = choose|k2: int| #[trigger] in_invocation(cut(r, k), k2, s);
            lemma_cut_in_invocation(r, k, k2, s);
            assert(in_invocation(r, k2, s));
            assert(runs_last_of_group(r, k2, s));
            reveal(runs_last_of_group);
            assert(in_invocation(r, k2, r.step_graph.steps[s.0 as int].last));
        }
    }
}

/// In the cut, too, one invocation computes all of a group.
proof fn lemma_cut_groups(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
    ensures
        groups_in_one_invocation(optimized_graph(d), cut(r, k)),
{
    let (c, t, g) = (cut(r, k), invocations_floor(r, k + 1), optimized_graph(d));
    lemma_cut_top(d, r, k);
    reveal(groups_in_one_invocation);
    assert(groups_in_one_invocation(g, r)) by {
        reveal(invocations_ok_through);
    }
    assert forall|k2: int, s: StepId| #[trigger] in_invocation(c, k2, s) implies runs_last_of_group(
        c,
        k2,
        s,
    ) by {
        lemma_cut_in_invocation(r, k, k2, s);
        assert(in_invocation(r, k2, s));
        assert(runs_last_of_group(r, k2, s));
        reveal(runs_last_of_group);
        let z = r.step_graph.steps[s.0 as int].last;
        lemma_cut_in_invocation(r, k, k2, z);
        lemma_take_step(g, r.step_graph, t, s, EdgeId(0));
        assert(in_invocation(c, k2, z));
    }
    assert forall|s: StepId| #[trigger]
        is_pad(g, c.step_graph, s) implies c.step_graph.steps[s.0 as int].last == s by {
        lemma_take_step(g, r.step_graph, t, s, EdgeId(0));
        assert(is_pad(g, r.step_graph, s));
    }
}

/// The cut's step graph clauses: well formed, padded as the reference graph says, every real step
/// recorded.
pub(super) proof fn lemma_cut_step_graph_clauses(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
    ensures
        step_graph_wf(cut(r, k).step_graph),
        step_graph_pads_ok(optimized_graph(d), cut(r, k).step_graph),
        forall|s: StepId|
            s.0 < cut(r, k).step_graph.steps.len() && !is_pad(
                optimized_graph(d),
                cut(r, k).step_graph,
                s,
            ) ==> #[trigger] step_has_invocation(cut(r, k), s),
{
    reveal(invocations_ok_through);
    let (t, g) = (invocations_floor(r, k + 1), optimized_graph(d));
    lemma_cut_top(d, r, k);
    lemma_cut_no_group(d, r, k);
    lemma_take_step_graph(g, r.step_graph, t);
    assert forall|s: StepId|
        s.0 < cut(r, k).step_graph.steps.len() && !is_pad(
            g,
            cut(r, k).step_graph,
            s,
        ) implies #[trigger] step_has_invocation(cut(r, k), s) by {
        lemma_take_step(g, r.step_graph, t, s, EdgeId(0));
        lemma_cut_step_has_invocation(d, r, k, s);
    }
}

/// The cut's invocation clauses: a recorded step is real, recorded once, below the top with its
/// parents in its invocation or an earlier one, and a later invocation's steps are numbered above.
proof fn lemma_cut_invocation_clauses(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
    ensures
        forall|k2: int, s: StepId| #[trigger]
            in_invocation(cut(r, k), k2, s) ==> !is_pad(
                optimized_graph(d),
                cut(r, k).step_graph,
                s,
            ),
        forall|k2: int, k3: int, s: StepId| #[trigger]
            in_invocation(cut(r, k), k2, s) && #[trigger] in_invocation(cut(r, k), k3, s) ==> k2
                == k3,
        forall|k2: int, s: StepId| #[trigger]
            in_invocation(cut(r, k), k2, s) ==> s.0 < cut(r, k).step_graph.steps.len()
                && parents_not_later(cut(r, k), k2, s),
        forall|k2: int, k3: int, s: StepId, s2: StepId| #[trigger]
            in_invocation(cut(r, k), k2, s) && #[trigger] in_invocation(cut(r, k), k3, s2) && k2
                < k3 ==> s.0 < s2.0,
{
    reveal(invocations_ok_through);
    let (c, t, g) = (cut(r, k), invocations_floor(r, k + 1), optimized_graph(d));
    lemma_cut_top(d, r, k);
    assert forall|k2: int, s: StepId| #[trigger] in_invocation(c, k2, s) implies !is_pad(
        g,
        c.step_graph,
        s,
    ) by {
        lemma_cut_in_invocation(r, k, k2, s);
        lemma_take_step(g, r.step_graph, t, s, EdgeId(0));
    }
    assert forall|k2: int, k3: int, s: StepId| #[trigger]
        in_invocation(c, k2, s) && #[trigger] in_invocation(c, k3, s) implies k2 == k3 by {
        lemma_cut_in_invocation(r, k, k2, s);
        lemma_cut_in_invocation(r, k, k3, s);
    }
    assert forall|k2: int, s: StepId| #[trigger] in_invocation(c, k2, s) implies s.0
        < c.step_graph.steps.len() && parents_not_later(c, k2, s) by {
        lemma_cut_in_invocation(r, k, k2, s);
        assert(parents_not_later(r, k2, s));
        assert forall|e: EdgeId|
            #![trigger parent(c.step_graph, s, e)]
            match parent(c.step_graph, s, e) {
                Some(p) => forall|k3: int| #[trigger] in_invocation(c, k3, p) ==> k3 <= k2,
                None => true,
            } by {
            lemma_take_step(g, r.step_graph, t, s, e);
            match parent(r.step_graph, s, e) {
                Some(p) => {
                    assert forall|k3: int| #[trigger] in_invocation(c, k3, p) implies k3 <= k2 by {
                        lemma_cut_in_invocation(r, k, k3, p);
                    }
                },
                None => {},
            }
        }
    }
    assert forall|k2: int, k3: int, s: StepId, s2: StepId| #[trigger]
        in_invocation(c, k2, s) && #[trigger] in_invocation(c, k3, s2) && k2 < k3 implies s.0
        < s2.0 by {
        lemma_cut_in_invocation(r, k, k2, s);
        lemma_cut_in_invocation(r, k, k3, s2);
    }
}

/// The cut's step clauses: every invocation has its plan's shape, and each starts where the one
/// before ended.
proof fn lemma_cut_step_clauses(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
    ensures
        forall|k2: int|
            0 <= k2 < cut(r, k).invocations.len() ==> invocation_shape_ok(
                d,
                #[trigger] cut(r, k).invocations[k2],
            ),
        forall|k2: int|
            0 <= k2 < cut(r, k).invocations.len() - 1 ==> invocation_exit(
                #[trigger] cut(r, k).invocations[k2],
            ) == invocation_entry(cut(r, k).invocations[k2 + 1]),
{
    reveal(invocations_ok_through);
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    assert forall|k2: int| 0 <= k2 < c.invocations.len() implies invocation_shape_ok(
        d,
        #[trigger] c.invocations[k2],
    ) by {
        assert(c.invocations[k2] == r.invocations[k2]);
    }
    assert forall|k2: int| 0 <= k2 < c.invocations.len() - 1 implies invocation_exit(
        #[trigger] c.invocations[k2],
    ) == invocation_entry(c.invocations[k2 + 1]) by {
        assert(c.invocations[k2] == r.invocations[k2] && c.invocations[k2 + 1] == r.invocations[k2
            + 1]);
    }
}

// ---------------------------------------------------------------- The names
/// The cut's names clause: an invocation's name points at a padding step of the cut step graph or a
/// step its invocation or an earlier one runs.
proof fn lemma_cut_names(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
    ensures
        forall|k2: int, key: ItemKey|
            0 <= k2 < cut(r, k).invocations.len() && #[trigger] cut(
                r,
                k,
            ).invocations[k2].names.contains_key(key) ==> is_pad(
                optimized_graph(d),
                cut(r, k).step_graph,
                cut(r, k).invocations[k2].names[key],
            ) || exists|k3: int|
                k3 <= k2 && #[trigger] in_invocation(
                    cut(r, k),
                    k3,
                    cut(r, k).invocations[k2].names[key],
                ),
{
    reveal(invocations_ok_through);
    let (c, t, g) = (cut(r, k), invocations_floor(r, k + 1), optimized_graph(d));
    lemma_cut_top(d, r, k);
    lemma_cut_parts(r, k);
    assert forall|k2: int, key: ItemKey|
        0 <= k2 < c.invocations.len() && #[trigger] c.invocations[k2].names.contains_key(
            key,
        ) implies is_pad(g, c.step_graph, c.invocations[k2].names[key]) || exists|k3: int|
        k3 <= k2 && #[trigger] in_invocation(c, k3, c.invocations[k2].names[key]) by {
        let nm = r.invocations[k2].names[key];
        assert(c.invocations[k2] == r.invocations[k2]);
        lemma_take_step(g, r.step_graph, t, nm, EdgeId(0));
        if !is_pad(g, r.step_graph, nm) {
            let k3 = choose|k3: int| k3 <= k2 && #[trigger] in_invocation(r, k3, nm);
            lemma_cut_in_invocation(r, k, k3, nm);
            assert(in_invocation(c, k3, nm));
        }
    }
}

/// The cut's names point below every step of a later invocation of it, as `r`'s do.
proof fn lemma_cut_names_below(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
    ensures
        names_below_later(cut(r, k)),
{
    reveal(invocations_ok_through);
    reveal(names_below_later);
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    assert forall|k2: int, k3: int, key: ItemKey, s2: StepId|
        0 <= k2 < k3 && #[trigger] c.invocations[k2].names.contains_key(key)
            && #[trigger] in_invocation(c, k3, s2) implies c.invocations[k2].names[key].0
        < s2.0 by {
        lemma_cut_in_invocation(r, k, k3, s2);
        assert(c.invocations[k2] == r.invocations[k2]);
        assert(r.invocations[k2].names.contains_key(key) && in_invocation(r, k3, s2));
    }
}

// ---------------------------------------------------------------- The lemma
/// **The cut's invocations are valid.**
pub proof fn lemma_cut_invocations_ok(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
    ensures
        invocations_ok(d, cut(r, k)),
{
    lemma_cut_step_graph_clauses(d, r, k);
    lemma_cut_groups(d, r, k);
    lemma_cut_invocation_clauses(d, r, k);
    lemma_cut_step_clauses(d, r, k);
    lemma_cut_names(d, r, k);
    lemma_cut_names_below(d, r, k);
}

} // verus!
