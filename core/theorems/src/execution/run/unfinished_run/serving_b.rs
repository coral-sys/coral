//! The serving duties hold of the cut: its ingress, and the runtime protocol (entry facts
//! sourced, emissions backed, names valid over the cut step graph).
//!
//! The cut step graph is the first `invocations_floor(r, k + 1)` steps of `r`'s, and every step an
//! invocation in `0..=k` runs or names is below that length (`invocations_ok_through`). Every read
//! of the step graph in these duties is at such a step, at an ancestor of one or at a step of its
//! group. `parent` only goes to smaller steps and the cut splits no group (`cuts_no_group`), so on
//! the cut step graph they read what they read on `r`'s: the leaves, the instantiated values, the
//! padding steps, the windows. A kept emission's host read is a kept op, its start memory agrees
//! with `r`'s on what it loads, and every happens-before path into it stays in its invocation or
//! earlier (an edge is within an invocation or a forward fence), so the path is one of the cut's.
#[cfg(verus_keep_ghost)]
use super::logs::*;
#[cfg(verus_keep_ghost)]
use super::trace::{kept_at, lemma_cut_op, lemma_cut_op_start, lemma_kept_at, lemma_kept_order};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::trace::kept;
#[cfg(verus_keep_ghost)]
use crate::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::piece::{lemma_carry_moves, lemma_extended_moves};
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::{lemma_filter_same, lemma_group_member};
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::points::{lemma_entry_carried, lemma_whole_carry};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::emissions_explained::points::{
    entry_carried, point_carried, points_sourced,
};
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::window::lemma_window_member;
#[cfg(verus_keep_ghost)]
use super::records::cuts_no_group;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- A step graph prefix
/// A step below the prefix's length has the same parent in the prefix, and a parent is a smaller
/// step.
proof fn lemma_parent_prefix(d0: StepGraph, d1: StepGraph, n: nat, s: StepId, e: EdgeId)
    requires
        n <= d1.steps.len(),
        d0.steps == d1.steps.take(n as int),
        s.0 < n,
    ensures
        parent(d0, s, e) == parent(d1, s, e),
        parent(d1, s, e) is Some ==> parent(d1, s, e).unwrap().0 < s.0,
{
    assert(d0.steps[s.0 as int] == d1.steps[s.0 as int]);
}

/// A step below the prefix's length has the same depth in the prefix.
proof fn lemma_depth_prefix(d0: StepGraph, d1: StepGraph, n: nat, s: StepId, e: EdgeId)
    requires
        n <= d1.steps.len(),
        d0.steps == d1.steps.take(n as int),
        s.0 < n,
    ensures
        depth(d0, s, e) == depth(d1, s, e),
    decreases s.0,
{
    lemma_parent_prefix(d0, d1, n, s, e);
    if parent(d1, s, e) is Some {
        let p = parent(d1, s, e).unwrap();
        lemma_depth_prefix(d0, d1, n, p, e);
    }
}

/// A step below the prefix's length has the same ancestors in the prefix, none of them later than
/// it.
proof fn lemma_ancestor_prefix(d0: StepGraph, d1: StepGraph, n: nat, s: StepId, e: EdgeId, j: nat)
    requires
        n <= d1.steps.len(),
        d0.steps == d1.steps.take(n as int),
        s.0 < n,
    ensures
        ancestor(d0, s, e, j) == ancestor(d1, s, e, j),
        ancestor(d1, s, e, j) is Some ==> ancestor(d1, s, e, j).unwrap().0 <= s.0,
    decreases j,
{
    if j > 0 {
        let j1 = (j - 1) as nat;
        lemma_ancestor_prefix(d0, d1, n, s, e, j1);
        if ancestor(d1, s, e, j1) is Some {
            lemma_parent_prefix(d0, d1, n, ancestor(d1, s, e, j1).unwrap(), e);
        }
    }
}

/// A step below the prefix's length has the same window steps in the prefix.
proof fn lemma_window_prefix(d0: StepGraph, d1: StepGraph, n: nat, s: StepId, w: DepWindow)
    requires
        n <= d1.steps.len(),
        d0.steps == d1.steps.take(n as int) && d0.group == d1.group && cuts_no_group(d1, n),
        s.0 < n,
    ensures
        window_steps(d0, s, w) == window_steps(d1, s, w),
{
    lemma_depth_prefix(d0, d1, n, s, w.edge);
    assert forall|j: nat|
        #![trigger ancestor(d0, s, w.edge, j)]
        ancestor(d0, s, w.edge, j) == ancestor(d1, s, w.edge, j) by {
        lemma_ancestor_prefix(d0, d1, n, s, w.edge, j);
    }
    super::records::lemma_group_prefix(d0, d1, n, s);
    assert(past_steps(d0, s, w) =~= past_steps(d1, s, w));
    if let Pick::Ends(b) = w.pick {
        assert(end_steps(d0, s, w, b) =~= end_steps(d1, s, w, b));
    }
    if holds_group(d1, w) {
        let (z, e) = (group_end(d1, s), w.edge);
        assert(group_end(d0, s) == z && z.0 < n);
        lemma_depth_prefix(d0, d1, n, z, e);
        assert forall|j: nat|
            #![trigger ancestor(d0, z, e, j)]
            ancestor(d0, z, e, j) == ancestor(d1, z, e, j) by {
            lemma_ancestor_prefix(d0, d1, n, z, e, j);
        }
        let chain = chain_steps(d1, z, e);
        assert(chain_steps(d0, z, e) =~= chain);
        assert forall|i: int| 0 <= i < chain.len() implies taken(d0, s, w)(#[trigger] chain[i])
            == taken(d1, s, w)(chain[i]) by {
            let all = DepWindow { edge: e, lo: 0, hi: None, pick: Pick::Each };
            assert(window_steps(d1, z, all) == chain);
            lemma_window_member(d1, z, all, i);
            super::records::lemma_group_prefix(d0, d1, n, chain[i]);
            lemma_depth_prefix(d0, d1, n, chain[i], e);
        }
        lemma_filter_same(chain, taken(d0, s, w), taken(d1, s, w));
    }
}

/// A window from a step below the prefix's length stays below it.
proof fn lemma_window_below(d: StepGraph, n: nat, s: StepId, w: DepWindow, j: int)
    requires
        n <= d.steps.len(),
        cuts_no_group(d, n),
        s.0 < n,
        0 <= j < window_steps(d, s, w).len(),
    ensures
        window_steps(d, s, w)[j].0 < n,
{
    if holds_group(d, w) {
        reveal(cuts_no_group);
        assert(d.steps[s.0 as int].last.0 < n);
        lemma_group_member(d, s, w, j);
    } else {
        lemma_window_member(d, s, w, j);
    }
}

/// A carry or an extended operand of an item whose step is below the prefix's length reads the same
/// members in the prefix.
proof fn lemma_carry_prefix(
    w0: EvaluationContext,
    w1: EvaluationContext,
    n: nat,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
)
    requires
        n <= w1.step_graph.steps.len(),
        w0.step_graph.steps == w1.step_graph.steps.take(n as int) && w0.step_graph.group
            == w1.step_graph.group && cuts_no_group(w1.step_graph, n),
        x.s.0 < n,
    ensures
        forall|init: nat, cont: Affine| #[trigger]
            carry_members_exact(w1, gi, k, b, x, init, cont) ==> carry_members_exact(
                w0,
                gi,
                k,
                b,
                x,
                init,
                cont,
            ),
        forall|o: Operand| #[trigger]
            extended_members_exact(w1, gi, k, b, x, o) ==> extended_members_exact(
                w0,
                gi,
                k,
                b,
                x,
                o,
            ),
{
    lemma_window_prefix(w0.step_graph, w1.step_graph, n, x.s, gi.window);
    assert forall|d: nat| #[trigger]
        ancestor(w1.step_graph, x.s, gi.window.edge, d) == ancestor(
            w0.step_graph,
            x.s,
            gi.window.edge,
            d,
        ) by {
        lemma_ancestor_prefix(w0.step_graph, w1.step_graph, n, x.s, gi.window.edge, d);
    }
    lemma_carry_moves(w1, w0, gi, k, b, x);
    lemma_extended_moves(w1, w0, gi, k, b, x);
}

/// A value at a step below the prefix's length has the same inputs in the prefix.
proof fn lemma_input_ids_prefix(g: OperatorGraph, d0: StepGraph, d1: StepGraph, n: nat, id: ValueId)
    requires
        n <= d1.steps.len(),
        d0.steps == d1.steps.take(n as int) && d0.group == d1.group && cuts_no_group(d1, n),
        id.step.0 < n,
    ensures
        input_ids(g, d0, id) == input_ids(g, d1, id),
{
    let ins = g.nodes[id.node].inputs;
    assert forall|i: int| 0 <= i < ins.len() implies #[trigger] window_steps(
        d0,
        id.step,
        ins[i].window,
    ) == window_steps(d1, id.step, ins[i].window) by {
        lemma_window_prefix(d0, d1, n, id.step, ins[i].window);
    }
    assert(input_ids(g, d0, id) =~= input_ids(g, d1, id));
}

/// In the prefix, a value is instantiated and a step is padding exactly when it is below the
/// prefix's length and so in the whole step graph.
proof fn lemma_inst_prefix(g: OperatorGraph, d0: StepGraph, d1: StepGraph, n: nat, id: ValueId)
    requires
        n <= d1.steps.len(),
        d0.steps == d1.steps.take(n as int),
    ensures
        instantiated(g, d0, id) == (id.step.0 < n && instantiated(g, d1, id)),
        is_pad(g, d0, id.step) == (id.step.0 < n && is_pad(g, d1, id.step)),
{
    if id.step.0 < n {
        assert(d0.steps[id.step.0 as int] == d1.steps[id.step.0 as int]);
    }
}

// ---------------------------------------------------------------- The cut step graph
/// The cut step graph is the first `invocations_floor(r, k + 1)` steps of `r`'s, and every step an
/// invocation in `0..=k` runs or names is below that length.
pub proof fn lemma_floor(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
    ensures
        invocations_floor(r, k + 1) <= r.step_graph.steps.len(),
        cut(r, k).step_graph.steps == r.step_graph.steps.take(invocations_floor(r, k + 1) as int),
        cut(r, k).step_graph.group == r.step_graph.group && cuts_no_group(
            r.step_graph,
            invocations_floor(r, k + 1),
        ),
        forall|k2: int, s: StepId|
            0 <= k2 <= k && #[trigger] in_invocation(r, k2, s) ==> s.0 < invocations_floor(
                r,
                k + 1,
            ),
        forall|k2: int, key: ItemKey|
            0 <= k2 <= k && #[trigger] r.invocations[k2].names.contains_key(key)
                ==> r.invocations[k2].names[key].0 < invocations_floor(r, k + 1),
{
    super::records::lemma_cut_no_group(d, r, k);
    reveal(invocations_ok_through);
    lemma_cut_parts(r, k);
    lemma_invocations_floor(r, k + 1);
    let f = invocations_floor(r, k + 1);
    if f != r.step_graph.steps.len() {
        let (k3, i) = choose|k3: int, i: int|
            k + 1 <= k3 < r.invocations.len() && 0 <= i < r.invocations[k3].steps.len() && (
            #[trigger] r.invocations[k3].steps[i]).0 == f;
        let s2 = r.invocations[k3].steps[i];
        assert(in_invocation(r, k3, s2));
        assert forall|k2: int, s: StepId|
            0 <= k2 <= k && #[trigger] in_invocation(r, k2, s) implies s.0 < f by {
            assert(in_invocation(r, k3, s2));
        }
        assert forall|k2: int, key: ItemKey|
            0 <= k2 <= k && #[trigger] r.invocations[k2].names.contains_key(
                key,
            ) implies r.invocations[k2].names[key].0 < f by {
            assert(in_invocation(r, k3, s2));
        }
    } else {
        assert forall|k2: int, key: ItemKey|
            0 <= k2 <= k && #[trigger] r.invocations[k2].names.contains_key(
                key,
            ) implies r.invocations[k2].names[key].0 < f by {
            if !is_pad(optimized_graph(d), r.step_graph, r.invocations[k2].names[key]) {
                let k3 = choose|k3: int|
                    k3 <= k2 && #[trigger] in_invocation(r, k3, r.invocations[k2].names[key]);
            }
        }
    }
}

/// The cut's leaf values are `r`'s at steps below the cut step graph's length.
proof fn lemma_cut_leaf_env(d: Deployment, r: Run, k: nat, id: ValueId)
    requires
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
    ensures
        leaf_env(d, cut(r, k)).contains_key(id) == (id.step.0 < invocations_floor(r, k + 1)
            && leaf_env(d, r).contains_key(id)),
        leaf_env(d, cut(r, k)).contains_key(id) ==> leaf_env(d, cut(r, k))[id] == leaf_env(
            d,
            r,
        )[id],
{
    lemma_cut_parts(r, k);
    lemma_floor(d, r, k);
    lemma_inst_prefix(
        optimized_graph(d),
        cut(r, k).step_graph,
        r.step_graph,
        invocations_floor(r, k + 1),
        id,
    );
}

// ---------------------------------------------------------------- Ingress
/// An entry assertion of an invocation in `0..=k` that holds of `r`'s leaves holds of the cut's:
/// the values it names are at steps the invocation names, below the cut step graph's length.
proof fn lemma_holds_for_cut(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    k: nat,
    k2: int,
    a: MemAssert,
    ofs: (spec_fn(ValueId) -> bool, spec_fn(ValueId) -> bool),
)
    requires
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
        0 <= k2 <= k,
        forall|id: ValueId| #[trigger] (ofs.1)(id) ==> (ofs.0)(id),
        holds_for(
            cx,
            invocation_entry(r.invocations[k2]),
            r.invocations[k2].args,
            r.invocations[k2].names,
            a,
            leaf_env(d, r),
            ofs.0,
        ),
    ensures
        holds_for(
            cx,
            invocation_entry(r.invocations[k2]),
            r.invocations[k2].args,
            r.invocations[k2].names,
            a,
            leaf_env(d, cut(r, k)),
            ofs.1,
        ),
{
    lemma_floor(d, r, k);
    let m = invocation_entry(r.invocations[k2]);
    let args = r.invocations[k2].args;
    let names = r.invocations[k2].names;
    if let MemAssert::Stores { view, target } = a {
        assert forall|pt: Point| #[trigger]
            in_box(args, pt, view.rank, view.bounds) implies guards_defined(
            m,
            args,
            pt,
            view.guards,
        ) && (guards_hold(m, args, pt, view.guards) ==> match target_id(
            m,
            args,
            names,
            target,
            pt,
        ) {
            Some((id, e)) => (ofs.1)(id) ==> stores_at(
                cx,
                m,
                args,
                names,
                view,
                target,
                leaf_env(d, cut(r, k)),
                pt,
            ),
            None => false,
        }) by {
            if let Some((id, e)) = target_id(m, args, names, target, pt) {
                lemma_cut_leaf_env(d, r, k, id);
            }
        }
    }
}

/// Ingress of the leaf values `ofs` picks (`ofs.0` in `r`, `ofs.1` in the cut, no more) carries to
/// the cut.
proof fn lemma_cut_leaf_ingress(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    k: nat,
    on: spec_fn(GraphNodeId) -> bool,
    ofs: (spec_fn(ValueId) -> bool, spec_fn(ValueId) -> bool),
)
    requires
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
        forall|id: ValueId| #[trigger] (ofs.1)(id) ==> (ofs.0)(id),
        leaf_ingress_ok_through(cx, d, r, on, ofs.0, k),
    ensures
        leaf_ingress_ok(cx, d, cut(r, k), on, ofs.1),
{
    reveal(leaf_ingress_ok_through);
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    assert forall|id: ValueId| #[trigger]
        leaf_env(d, c).contains_key(id) && (ofs.1)(id) implies ok_value(leaf_env(d, c)[id]).len()
        == (optimized_graph(d).lens)(id) by {
        lemma_cut_leaf_env(d, r, k, id);
    }
    assert forall|k2: int, x: int|
        0 <= k2 < c.invocations.len() && 0 <= x < entry_of(d, c, k2).len() && is_ingress_assert(
            d,
            #[trigger] entry_of(d, c, k2)[x],
        ) && on(assert_node(entry_of(d, c, k2)[x])) && arrives(
            d,
            c,
            k2,
            entry_of(d, c, k2)[x],
        ) implies holds_for(
        cx,
        invocation_entry(#[trigger] c.invocations[k2]),
        c.invocations[k2].args,
        c.invocations[k2].names,
        entry_of(d, c, k2)[x],
        leaf_env(d, c),
        ofs.1,
    ) by {
        assert(c.invocations[k2] == r.invocations[k2]);
        assert(is_ingress_assert(d, entry_of(d, r, k2)[x]) && arrives(
            d,
            r,
            k2,
            entry_of(d, r, k2)[x],
        ));
        lemma_holds_for_cut(cx, d, r, k, k2, entry_of(d, r, k2)[x], ofs);
    }
}

/// **The cut's ingress**: both halves carry (the client values and the engine's are picked by
/// `engine_fed`, which the cut keeps whole).
proof fn lemma_cut_ingress(cx: CodecEnv, d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
        ingress_ok_through(cx, d, r, k),
    ensures
        ingress_ok(cx, d, cut(r, k)),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    let on_client = |n: GraphNodeId| input_node(d, n);
    let client_r = |id: ValueId| client_value(d, r, id);
    let client_c = |id: ValueId| client_value(d, c, id);
    assert forall|id: ValueId| #[trigger] client_c(id) implies client_r(id) by {}
    lemma_cut_leaf_ingress(cx, d, r, k, on_client, (client_r, client_c));
    let on_all = |n: GraphNodeId| true;
    let engine_r = |id: ValueId| !client_value(d, r, id);
    let engine_c = |id: ValueId| !client_value(d, c, id);
    assert forall|id: ValueId| #[trigger] engine_c(id) implies engine_r(id) by {}
    lemma_cut_leaf_ingress(cx, d, r, k, on_all, (engine_r, engine_c));
}

// ---------------------------------------------------------------- Entry facts sourced
/// A footprint is protected between two invocations in `0..=k` of the cut exactly when it is in
/// `r`.
proof fn lemma_cut_protected(r: Run, k: nat, j: int, k2: int, fp: ISet<Addr>)
    requires
        0 <= j < k2 <= k < r.invocations.len(),
    ensures
        protected(cut(r, k), j, k2, fp) == protected(r, j, k2, fp),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    if protected(r, j, k2, fp) {
        assert forall|k3: int, u: int, e: int|
            #![trigger c.invocations[k3].units[u].events[e]]
            j < k3 < k2 && 0 <= u < c.invocations[k3].units.len() && 0 <= e
                < c.invocations[k3].units[u].events.len() implies c.invocations[k3].units[u].events[e].stores.disjoint(
        fp) by {
            assert(c.invocations[k3] == r.invocations[k3]);
        }
    }
    if protected(c, j, k2, fp) {
        assert forall|k3: int, u: int, e: int|
            #![trigger r.invocations[k3].units[u].events[e]]
            j < k3 < k2 && 0 <= u < r.invocations[k3].units.len() && 0 <= e
                < r.invocations[k3].units[u].events.len() implies r.invocations[k3].units[u].events[e].stores.disjoint(
        fp) by {
            assert(c.invocations[k3] == r.invocations[k3]);
        }
    }
}

/// An exit fact reaches an entry fact between two invocations in `0..=k` of the cut exactly when it
/// does in `r`.
proof fn lemma_cut_carried(d: Deployment, r: Run, k: nat, j: int, y: int, k2: int, x: int)
    requires
        0 <= j < k2 <= k < r.invocations.len(),
    ensures
        carried(d, cut(r, k), j, y, k2, x) == carried(d, r, j, y, k2, x),
{
    lemma_cut_parts(r, k);
    assert(cut(r, k).invocations[j] == r.invocations[j]);
    assert(cut(r, k).invocations[k2] == r.invocations[k2]);
    lemma_cut_protected(
        r,
        k,
        j,
        k2,
        footprint(invocation_exit(r.invocations[j]), r.invocations[j].args, exit_of(d, r, j)[y]),
    );
}

/// Every entry fact of an invocation of the cut has its source in `r`, which the cut keeps.
proof fn lemma_cut_sourced(cx: CodecEnv, d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        forall|k2: int, x: int|
            0 <= k2 <= k && k2 < r.invocations.len() && 0 <= x < entry_of(d, r, k2).len()
                ==> #[trigger] entry_sourced(d, r, k2, x),
    ensures
        forall|k2: int, x: int|
            0 <= k2 < cut(r, k).invocations.len() && 0 <= x < entry_of(d, cut(r, k), k2).len()
                ==> #[trigger] entry_sourced(d, cut(r, k), k2, x),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    assert forall|k2: int, x: int|
        0 <= k2 < c.invocations.len() && 0 <= x < entry_of(
            d,
            c,
            k2,
        ).len() implies #[trigger] entry_sourced(d, c, k2, x) by {
        assert(c.invocations[k2] == r.invocations[k2]);
        assert(entry_sourced(d, r, k2, x));
        if !(is_ingress_assert(d, entry_of(d, r, k2)[x]) && arrives(
            d,
            r,
            k2,
            entry_of(d, r, k2)[x],
        )) && !(k2 == 0 && !(entry_of(d, r, k2)[x] is Stores)) {
            lemma_cut_entry_carried(d, r, k, k2, x);
        }
    }
}

/// An entry fact of an invocation in `0..=k` carried in `r` is carried in the cut: whole, by
/// `lemma_cut_carried`; point by point, by `lemma_cut_points`.
proof fn lemma_cut_entry_carried(d: Deployment, r: Run, k: nat, k2: int, x: int)
    requires
        0 <= k2 <= k < r.invocations.len(),
        0 <= x < entry_of(d, r, k2).len(),
        entry_carried(d, r, k2, x),
    ensures
        entry_carried(d, cut(r, k), k2, x),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    lemma_entry_carried(d, r, k2, x);
    if exists|j: int, y: int|
        0 <= j < k2 && 0 <= y < exit_of(d, r, j).len() && #[trigger] carried(d, r, j, y, k2, x) {
        let (j, y) = choose|j: int, y: int|
            0 <= j < k2 && 0 <= y < exit_of(d, r, j).len() && #[trigger] carried(d, r, j, y, k2, x);
        assert(c.invocations[j] == r.invocations[j]);
        lemma_cut_carried(d, r, k, j, y, k2, x);
        lemma_whole_carry(d, c, j, y, k2, x);
    } else {
        lemma_cut_points(d, r, k, k2, x);
    }
}

/// A stored entry fact of an invocation in `0..=k` sourced point by point in `r` is so in the cut:
/// each source invocation, and every invocation between it and the fact's, is below the cut.
proof fn lemma_cut_points(d: Deployment, r: Run, k: nat, k2: int, x: int)
    requires
        0 <= k2 <= k < r.invocations.len(),
        0 <= x < entry_of(d, r, k2).len(),
        entry_of(d, r, k2)[x] is Stores,
        points_sourced(d, r, k2, x),
    ensures
        entry_carried(d, cut(r, k), k2, x),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    reveal(points_sourced);
    let sk = r.invocations[k2];
    assert(c.invocations[k2] == sk);
    let v1 = entry_of(d, r, k2)[x]->Stores_view;
    assert forall|pt1: Point| #[trigger]
        in_box(sk.args, pt1, v1.rank, v1.bounds) implies guards_defined(
        invocation_entry(sk),
        sk.args,
        pt1,
        v1.guards,
    ) && (guards_hold(invocation_entry(sk), sk.args, pt1, v1.guards) ==> exists|
        j: int,
        y: int,
        pt0: Point,
    |
        0 <= j < k2 && 0 <= y < exit_of(d, c, j).len() && #[trigger] point_carried(
            d,
            c,
            (k2, x),
            pt1,
            j,
            y,
            pt0,
        )) by {
        if guards_hold(invocation_entry(sk), sk.args, pt1, v1.guards) {
            let (j, y, pt0) = choose|j: int, y: int, pt0: Point|
                0 <= j < k2 && 0 <= y < exit_of(d, r, j).len() && #[trigger] point_carried(
                    d,
                    r,
                    (k2, x),
                    pt1,
                    j,
                    y,
                    pt0,
                );
            lemma_cut_point_carried(d, r, k, (k2, x), pt1, (j, y, pt0));
        }
    }
    assert(points_sourced(d, c, k2, x));
    reveal(entry_carried);
}

/// **A point's source is a matter of its two invocations and of what is stored between them**: a
/// run that has the same two, and whose invocations in between store into no more, has it too. Here
/// the runs are any two, so the proof has nothing of the cut before it.
proof fn lemma_point_two_invocations(
    d: Deployment,
    r: Run,
    c: Run,
    at: (int, int),
    pt1: Point,
    src: (int, int, Point),
)
    requires
        c.invocations[src.0] == r.invocations[src.0],
        c.invocations[at.0] == r.invocations[at.0],
        forall|fp: ISet<Addr>|
            protected(r, src.0, at.0, fp) ==> #[trigger] protected(c, src.0, at.0, fp),
        point_carried(d, r, at, pt1, src.0, src.1, src.2),
    ensures
        point_carried(d, c, at, pt1, src.0, src.1, src.2),
{
    assert(exit_of(d, c, src.0) == exit_of(d, r, src.0) && entry_of(d, c, at.0) == entry_of(
        d,
        r,
        at.0,
    ));
    reveal(point_carried);
    let (sj, v0) = (r.invocations[src.0], exit_of(d, r, src.0)[src.1]->Stores_view);
    assert(protected(c, src.0, at.0, cells_bytes(invocation_exit(sj), sj.args, src.2, v0.cells)));
}

/// One point's source in `r` is its source in the cut: the two invocations and the invocations
/// between are below the cut.
proof fn lemma_cut_point_carried(
    d: Deployment,
    r: Run,
    k: nat,
    at: (int, int),
    pt1: Point,
    src: (int, int, Point),
)
    requires
        0 <= src.0 < at.0 <= k < r.invocations.len(),
        0 <= src.1 < exit_of(d, r, src.0).len(),
        point_carried(d, r, at, pt1, src.0, src.1, src.2),
    ensures
        0 <= src.1 < exit_of(d, cut(r, k), src.0).len(),
        point_carried(d, cut(r, k), at, pt1, src.0, src.1, src.2),
{
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    assert(c.invocations[src.0] == r.invocations[src.0] && c.invocations[at.0]
        == r.invocations[at.0]);
    assert forall|fp: ISet<Addr>| protected(r, src.0, at.0, fp) implies #[trigger] protected(
        c,
        src.0,
        at.0,
        fp,
    ) by {
        lemma_cut_protected(r, k, src.0, at.0, fp);
    }
    lemma_point_two_invocations(d, r, c, at, pt1, src);
}

// ---------------------------------------------------------------- Happens-before in the cut
/// The submitter's rules give that waits point forward.
proof fn lemma_forward(d: Deployment, r: Run)
    requires
        submission_prefix_rules(d, r),
    ensures
        fences_forward(r),
{
    reveal(submission_prefix_rules);
}

/// A happens-before edge of `r` does not go to an earlier invocation.
proof fn lemma_edge_step(d: Deployment, r: Run, i: int, j: int)
    requires
        fences_forward(r),
        hb_edge(d, run_fences(r), r.trace.ops[i], r.trace.ops[j]),
    ensures
        r.trace.ops[i].step <= r.trace.ops[j].step,
{
    if run_fences(r).contains((op_ref(r.trace.ops[i]), op_ref(r.trace.ops[j]))) {
        assert(ref_lt(op_ref(r.trace.ops[i]), op_ref(r.trace.ops[j])));
    }
}

/// Every op on a happens-before path of `r` is of an invocation no later than the path's last op's.
proof fn lemma_path_step(d: Deployment, r: Run, path: Seq<int>, q: int)
    requires
        fences_forward(r),
        path.len() >= 1,
        forall|p: int| 0 <= p < path.len() ==> 0 <= #[trigger] path[p] < r.trace.ops.len(),
        forall|p: int|
            #![trigger path[p]]
            0 <= p < path.len() - 1 ==> hb_edge(
                d,
                run_fences(r),
                r.trace.ops[path[p]],
                r.trace.ops[path[p + 1]],
            ),
        0 <= q < path.len(),
    ensures
        r.trace.ops[path[q]].step <= r.trace.ops[path.last()].step,
    decreases path.len() - q,
{
    if q < path.len() - 1 {
        lemma_path_step(d, r, path, q + 1);
        assert(hb_edge(d, run_fences(r), r.trace.ops[path[q]], r.trace.ops[path[q + 1]]));
        lemma_edge_step(d, r, path[q], path[q + 1]);
    }
}

/// An edge of `r` between two kept ops is an edge of the cut (its fence is one the cut keeps).
proof fn lemma_cut_edge(d: Deployment, r: Run, k: nat, ts: (int, int))
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        0 <= ts.0 < cut(r, k).trace.ops.len(),
        0 <= ts.1 < cut(r, k).trace.ops.len(),
        hb_edge(d, run_fences(r), r.trace.ops[kept(r, k)[ts.0]], r.trace.ops[kept(r, k)[ts.1]]),
    ensures
        hb_edge(d, run_fences(cut(r, k)), cut(r, k).trace.ops[ts.0], cut(r, k).trace.ops[ts.1]),
{
    reveal(cut);
    lemma_cut_op(r, k, ts.0);
    lemma_cut_op(r, k, ts.1);
    let a = r.trace.ops[kept(r, k)[ts.0]];
    let b = r.trace.ops[kept(r, k)[ts.1]];
    assert(op_ref(cut(r, k).trace.ops[ts.0]) == op_ref(a));
    assert(op_ref(cut(r, k).trace.ops[ts.1]) == op_ref(b));
    lemma_cut_fences(d, r, k, op_ref(a), op_ref(b));
}

/// **Happens-before of `r` between two kept ops is happens-before of the cut**: every op on the
/// path is of an invocation no later than the last op's, so kept, and every edge is the cut's.
proof fn lemma_cut_hb(d: Deployment, r: Run, k: nat, ts: (int, int))
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        0 <= ts.0 < cut(r, k).trace.ops.len(),
        0 <= ts.1 < cut(r, k).trace.ops.len(),
        hb(d, run_fences(r), r.trace, kept(r, k)[ts.0], kept(r, k)[ts.1]),
    ensures
        hb(d, run_fences(cut(r, k)), cut(r, k).trace, ts.0, ts.1),
{
    reveal(cut);
    let c = cut(r, k);
    lemma_forward(d, r);
    lemma_cut_op(r, k, ts.0);
    lemma_cut_op(r, k, ts.1);
    let a = kept(r, k)[ts.0];
    let b = kept(r, k)[ts.1];
    let path = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == a && path.last() == b && (forall|p: int|
            0 <= p < path.len() ==> 0 <= #[trigger] path[p] < r.trace.ops.len()) && (forall|p: int|
            #![trigger path[p]]
            0 <= p < path.len() - 1 ==> hb_edge(
                d,
                run_fences(r),
                r.trace.ops[path[p]],
                r.trace.ops[path[p + 1]],
            ));
    let np = Seq::new(path.len(), |q: int| kept_at(r, k, path[q]));
    assert forall|q: int| 0 <= q < np.len() implies 0 <= #[trigger] np[q] < c.trace.ops.len()
        && kept(r, k)[np[q]] == path[q] by {
        lemma_path_step(d, r, path, q);
        lemma_kept_at(r, k, path[q]);
    }
    assert forall|q: int| #![trigger np[q]] 0 <= q < np.len() - 1 implies hb_edge(
        d,
        run_fences(c),
        c.trace.ops[np[q]],
        c.trace.ops[np[q + 1]],
    ) by {
        assert(0 <= np[q + 1] < c.trace.ops.len() && kept(r, k)[np[q + 1]] == path[q + 1]);
        assert(hb_edge(d, run_fences(r), r.trace.ops[path[q]], r.trace.ops[path[q + 1]]));
        lemma_cut_edge(d, r, k, (np[q], np[q + 1]));
    }
    let last = np.len() - 1;
    assert(0 <= np[last] < c.trace.ops.len() && kept(r, k)[np[last]] == path[last]);
    lemma_kept_order(r, k, np[0], ts.0);
    lemma_kept_order(r, k, np[last], ts.1);
    assert(np.len() >= 2 && np[0] == ts.0 && np.last() == ts.1);
}

// ---------------------------------------------------------------- Emissions backed
/// What the emission proofs read of the unfinished run, without the trace facts.
proof fn lemma_unfinished_run_facts(d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
    ensures
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
        submission_prefix_rules(d, r),
{
    lemma_unfinished(d, r, k);
}

/// A kept op starts in the cut from bytes that agree with `r`'s on everything it consults.
pub proof fn lemma_read_start(d: Deployment, r: Run, k: nat, i: int)
    requires
        unfinished_physical(d, r, k),
        0 <= i < r.trace.ops.len(),
        r.trace.ops[i].step <= k,
    ensures
        0 <= kept_at(r, k, i) < cut(r, k).trace.ops.len(),
        kept(r, k)[kept_at(r, k, i)] == i,
        agree_on(
            cut(r, k).trace.ops[kept_at(r, k, i)].event.m0,
            r.trace.ops[i].event.m0,
            op_consults(d, r, i),
        ),
{
    reveal(cut);
    lemma_unfinished(d, r, k);
    lemma_kept_at(r, k, i);
    lemma_cut_op_start(d, r, k, kept_at(r, k, i));
}

/// A kept emission's host read holds in the cut: its op is kept, starts from bytes that agree with
/// `r`'s on what it loads, and every store of its invocation into those bytes happens before it in
/// the cut.
proof fn lemma_cut_emission_read(d: Deployment, r: Run, k: nat, e: Emission, view: View)
    requires
        unfinished_physical(d, r, k),
        e.invocation <= k,
        emission_read(d, r, e, view),
    ensures
        emission_read(d, cut(r, k), e, view),
{
    let c = cut(r, k);
    let kk = e.invocation as int;
    lemma_unfinished_run_facts(d, r, k);
    lemma_cut_parts(r, k);
    assert(c.invocations[kk] == r.invocations[kk]);
    lemma_cut_events(d, r, k, e.read);
    let bytes = view_footprint(invocation_exit(r.invocations[kk]), r.invocations[kk].args, view);
    let i = choose|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] op_ref(r.trace.ops[i]) == e.read && finished(
            r.trace.ops[i],
        ) && bytes.subset_of(r.trace.ops[i].event.loads) && agree_on(
            r.trace.ops[i].event.m0,
            invocation_exit(r.invocations[kk]),
            bytes,
        ) && forall|i2: int|
            0 <= i2 < r.trace.ops.len() && (#[trigger] r.trace.ops[i2]).step == kk
                && !r.trace.ops[i2].event.stores.disjoint(bytes) ==> hb(
                d,
                run_fences(r),
                r.trace,
                i2,
                i,
            );
    assert(r.trace.ops[i].step == e.read.step);
    lemma_read_start(d, r, k, i);
    let t = kept_at(r, k, i);
    lemma_cut_op(r, k, t);
    assert forall|x: Addr| #[trigger] bytes.contains(x) implies (
    c.trace.ops[t].event.m0.bytes.contains_key(x) <==> invocation_exit(
        c.invocations[kk],
    ).bytes.contains_key(x)) && (c.trace.ops[t].event.m0.bytes.contains_key(x)
        ==> c.trace.ops[t].event.m0.bytes[x] == invocation_exit(c.invocations[kk]).bytes[x]) by {
        assert(op_consults(d, r, i).contains(x));
    }
    assert forall|i2: int|
        0 <= i2 < c.trace.ops.len() && (#[trigger] c.trace.ops[i2]).step == kk
            && !c.trace.ops[i2].event.stores.disjoint(bytes) implies hb(
        d,
        run_fences(c),
        c.trace,
        i2,
        t,
    ) by {
        lemma_cut_op(r, k, i2);
        let i2r = kept(r, k)[i2];
        assert(r.trace.ops[i2r].step == kk && !r.trace.ops[i2r].event.stores.disjoint(bytes));
        lemma_cut_hb(d, r, k, (i2, t));
    }
    assert(op_ref(c.trace.ops[t]) == e.read);
}

/// A kept emission is backed in the cut: its invocation, its step (below the cut step graph's
/// length), its exit fact and its host read are `r`'s.
proof fn lemma_cut_emission(cx: CodecEnv, d: Deployment, r: Run, k: nat, e: Emission)
    requires
        unfinished_physical(d, r, k),
        e.invocation <= k,
        emission_backed(cx, d, r, e),
    ensures
        emission_backed(cx, d, cut(r, k), e),
{
    hide(emission_read);
    let c = cut(r, k);
    let kk = e.invocation as int;
    let s = e.value.step.0 as int;
    lemma_unfinished_run_facts(d, r, k);
    lemma_cut_parts(r, k);
    lemma_floor(d, r, k);
    assert(c.invocations[kk] == r.invocations[kk]);
    assert(in_invocation(r, kk, e.value.step));
    assert(c.step_graph.steps[s] == r.step_graph.steps[s]);
    assert(exit_of(d, c, kk) == exit_of(d, r, kk));
    assert(0 <= kk < c.invocations.len());
    assert(c.invocations[kk].steps.contains(e.value.step) && s < c.step_graph.steps.len());
    assert(e.out.len() == (optimized_graph(d).lens)(e.value) && e.out.len() > 0);
    assert(optimized_graph(d).outputs.contains_key(c.step_graph.steps[s].stage));
    let oi = choose|i: int|
        0 <= i < optimized_graph(d).outputs[r.step_graph.steps[s].stage].len()
            && #[trigger] optimized_graph(d).outputs[r.step_graph.steps[s].stage][i]
            == e.value.node;
    assert(0 <= oi < optimized_graph(d).outputs[c.step_graph.steps[s].stage].len()
        && optimized_graph(d).outputs[c.step_graph.steps[s].stage][oi] == e.value.node);
    assert(e.via < exit_of(d, c, kk).len());
    let exr = exit_of(d, r, kk)[e.via as int];
    let ex = exit_of(d, c, kk)[e.via as int];
    assert(ex == exr);
    assert(exr is Stores);
    let view_r = exr->Stores_view;
    let target_r = exr->Stores_target;
    let view = ex->Stores_view;
    let target = ex->Stores_target;
    assert(view == view_r && target == target_r);
    assert(target.node == e.value.node);
    lemma_cut_emission_read(d, r, k, e, view_r);
    assert(emission_read(d, c, e, view));
    assert(c.invocations[kk] == r.invocations[kk]);
}

/// Every emission of the cut is backed: it is one of `r`'s, of an invocation in `0..=k`.
proof fn lemma_cut_emissions(cx: CodecEnv, d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
        forall|e: int|
            0 <= e < r.emitted.len() && r.emitted[e].invocation <= k ==> emission_backed(
                cx,
                d,
                r,
                #[trigger] r.emitted[e],
            ),
    ensures
        forall|i: int|
            0 <= i < cut(r, k).emitted.len() ==> emission_backed(
                cx,
                d,
                cut(r, k),
                #[trigger] cut(r, k).emitted[i],
            ),
{
    let c = cut(r, k);
    let f = |e: Emission| e.invocation <= k;
    lemma_cut_parts(r, k);
    reveal(cut_emitted);
    broadcast use vstd::seq_lib::group_filter_ensures;

    assert forall|i: int| 0 <= i < c.emitted.len() implies emission_backed(
        cx,
        d,
        c,
        #[trigger] c.emitted[i],
    ) by {
        let em = c.emitted[i];
        assert(r.emitted.filter(f)[i] == em);
        assert(r.emitted.filter(f).contains(em));
        assert(em.invocation <= k);
        r.emitted.lemma_filter_contains_rev(f, em);
        let j = choose|j: int| 0 <= j < r.emitted.len() && r.emitted[j] == em;
        assert(emission_backed(cx, d, r, r.emitted[j]));
        lemma_cut_emission(cx, d, r, k, em);
    }
}

// ---------------------------------------------------------------- Names over the cut step graph
/// Over a step graph prefix that holds every step an invocation names, the zero points of one input
/// port of one of its units still name padding steps.
proof fn lemma_zeros_prefix(
    w0: EvaluationContext,
    w1: EvaluationContext,
    n: nat,
    d: Deployment,
    st: PlanInvocation,
    up: (int, int),
)
    requires
        w0.operator_graph == w1.operator_graph,
        n <= w1.step_graph.steps.len(),
        w0.step_graph.steps == w1.step_graph.steps.take(n as int) && w0.step_graph.group
            == w1.step_graph.group && cuts_no_group(w1.step_graph, n),
        forall|key: ItemKey| #[trigger] st.names.contains_key(key) ==> st.names[key].0 < n,
        zeros_are_padding(
            w1,
            contract_of(d, st.plan, up.0).inputs[up.1],
            plan_unit(d, st.plan, up.0).binding.inputs[up.1],
            st.args,
            st.names,
            entry(st.units[up.0]),
        ),
    ensures
        zeros_are_padding(
            w0,
            contract_of(d, st.plan, up.0).inputs[up.1],
            plan_unit(d, st.plan, up.0).binding.inputs[up.1],
            st.args,
            st.names,
            entry(st.units[up.0]),
        ),
{
    let p = contract_of(d, st.plan, up.0).inputs[up.1];
    let t = plan_unit(d, st.plan, up.0).binding.inputs[up.1];
    let m = entry(st.units[up.0]);
    assert forall|pt: Point| #[trigger]
        point_ok(m, st.args, p.view, pt) && zero_at(m, st.args, p, pt) implies match target_id(
        m,
        st.args,
        st.names,
        t,
        pt,
    ) {
        Some((id, e)) => is_pad(w0.operator_graph, w0.step_graph, id.step),
        None => false,
    } by {
        if let Some((id, e)) = target_id(m, st.args, st.names, t, pt) {
            lemma_inst_prefix(w0.operator_graph, w0.step_graph, w1.step_graph, n, id);
        }
    }
}

/// The invocation's members and port values over the prefix: a member's window is the whole step
/// graph's (its item names a step below the prefix's length), and each value that a port names is
/// at a step that the invocation names, so instantiated there too.
proof fn lemma_members_prefix(
    w0: EvaluationContext,
    w1: EvaluationContext,
    n: nat,
    d: Deployment,
    st: PlanInvocation,
)
    requires
        w0.operator_graph == w1.operator_graph,
        n <= w1.step_graph.steps.len(),
        w0.step_graph.steps == w1.step_graph.steps.take(n as int) && w0.step_graph.group
            == w1.step_graph.group && cuts_no_group(w1.step_graph, n),
        forall|key: ItemKey| #[trigger] st.names.contains_key(key) ==> st.names[key].0 < n,
        invocation_names_ok(w1, d, st),
    ensures
        forall|u: int, i: int, bi: int, a: int|
            0 <= u < st.units.len() && 0 <= i < item_count(
                entry(st.units[u]),
                st.args,
                contract_of(d, st.plan, u),
            ) && 0 <= bi < contract_of(d, st.plan, u).body.len() && 0 <= a < contract_of(
                d,
                st.plan,
                u,
            ).body[bi].args.len() ==> #[trigger] members_exact(
                w0,
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                st.args,
                st.names,
                entry(st.units[u]),
                i,
                bi,
                a,
            ),
        forall|u: int, i: int, p: int, j: int|
            #![trigger member_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding.inputs[p], i, j)]
            0 <= u < st.units.len() && 0 <= i < item_count(
                entry(st.units[u]),
                st.args,
                contract_of(d, st.plan, u),
            ) && 0 <= p < contract_of(d, st.plan, u).inputs.len() && 0 <= j < member_count(
                entry(st.units[u]),
                st.args,
                contract_of(d, st.plan, u).inputs[p],
                i,
            ) ==> match member_id(
                entry(st.units[u]),
                st.args,
                st.names,
                plan_unit(d, st.plan, u).binding.inputs[p],
                i,
                j,
            ) {
                Some(id) => instantiated(w0.operator_graph, w0.step_graph, id),
                None => false,
            },
{
    assert forall|u: int, i: int, bi: int, a: int|
        0 <= u < st.units.len() && 0 <= i < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u),
        ) && 0 <= bi < contract_of(d, st.plan, u).body.len() && 0 <= a < contract_of(
            d,
            st.plan,
            u,
        ).body[bi].args.len() implies #[trigger] members_exact(
        w0,
        contract_of(d, st.plan, u),
        plan_unit(d, st.plan, u).binding,
        st.args,
        st.names,
        entry(st.units[u]),
        i,
        bi,
        a,
    ) by {
        let b = plan_unit(d, st.plan, u).binding;
        let m = entry(st.units[u]);
        assert(members_exact(w1, contract_of(d, st.plan, u), b, st.args, st.names, m, i, bi, a));
        if let Some(s) = item_step(m, st.args, st.names, b, i) {
            let gi = w1.operator_graph.nodes[b.body_nodes[bi]].inputs[a];
            lemma_window_prefix(w0.step_graph, w1.step_graph, n, s, gi.window);
            lemma_carry_prefix(
                w0,
                w1,
                n,
                gi,
                contract_of(d, st.plan, u),
                b,
                ItemContext { args: st.args, names: st.names, m, i, s },
            );
        }
    }
    assert forall|u: int, i: int, p: int, j: int|
        #![trigger member_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding.inputs[p], i, j)]
        0 <= u < st.units.len() && 0 <= i < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u),
        ) && 0 <= p < contract_of(d, st.plan, u).inputs.len() && 0 <= j < member_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u).inputs[p],
            i,
        ) implies match member_id(
        entry(st.units[u]),
        st.args,
        st.names,
        plan_unit(d, st.plan, u).binding.inputs[p],
        i,
        j,
    ) {
        Some(id) => instantiated(w0.operator_graph, w0.step_graph, id),
        None => false,
    } by {
        if let Some(id) = member_id(
            entry(st.units[u]),
            st.args,
            st.names,
            plan_unit(d, st.plan, u).binding.inputs[p],
            i,
            j,
        ) {
            lemma_inst_prefix(w0.operator_graph, w0.step_graph, w1.step_graph, n, id);
        }
    }
}

/// The invocation's items over the prefix: each names a step of the invocation, instantiated and
/// not padding there too.
proof fn lemma_body_prefix(
    w0: EvaluationContext,
    w1: EvaluationContext,
    n: nat,
    d: Deployment,
    st: PlanInvocation,
)
    requires
        w0.operator_graph == w1.operator_graph,
        n <= w1.step_graph.steps.len(),
        w0.step_graph.steps == w1.step_graph.steps.take(n as int) && w0.step_graph.group
            == w1.step_graph.group && cuts_no_group(w1.step_graph, n),
        forall|s: StepId| #[trigger] st.steps.contains(s) ==> s.0 < n,
        forall|key: ItemKey| #[trigger] st.names.contains_key(key) ==> st.names[key].0 < n,
        invocation_names_ok(w1, d, st),
    ensures
        forall|u: int, i: int, bi: int|
            #![trigger body_value_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding, i, bi)]
            0 <= u < st.units.len() && 0 <= i < item_count(
                entry(st.units[u]),
                st.args,
                contract_of(d, st.plan, u),
            ) && 0 <= bi < contract_of(d, st.plan, u).body.len() ==> match body_value_id(
                entry(st.units[u]),
                st.args,
                st.names,
                plan_unit(d, st.plan, u).binding,
                i,
                bi,
            ) {
                Some(id) => st.steps.contains(id.step) && instantiated(
                    w0.operator_graph,
                    w0.step_graph,
                    id,
                ) && !is_pad(w0.operator_graph, w0.step_graph, id.step),
                None => false,
            },
{
    let g = w0.operator_graph;
    assert forall|u: int, i: int, bi: int|
        #![trigger body_value_id(entry(st.units[u]), st.args, st.names, plan_unit(d, st.plan, u).binding, i, bi)]
        0 <= u < st.units.len() && 0 <= i < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u),
        ) && 0 <= bi < contract_of(d, st.plan, u).body.len() implies match body_value_id(
        entry(st.units[u]),
        st.args,
        st.names,
        plan_unit(d, st.plan, u).binding,
        i,
        bi,
    ) {
        Some(id) => st.steps.contains(id.step) && instantiated(w0.operator_graph, w0.step_graph, id)
            && !is_pad(w0.operator_graph, w0.step_graph, id.step),
        None => false,
    } by {
        if let Some(id) = body_value_id(
            entry(st.units[u]),
            st.args,
            st.names,
            plan_unit(d, st.plan, u).binding,
            i,
            bi,
        ) {
            lemma_inst_prefix(g, w0.step_graph, w1.step_graph, n, id);
        }
    }
}

/// The inputs of the invocation's values over the prefix: a window from a step below the prefix's
/// length stays below it, so they are instantiated there too.
proof fn lemma_inputs_prefix(
    w0: EvaluationContext,
    w1: EvaluationContext,
    n: nat,
    d: Deployment,
    st: PlanInvocation,
)
    requires
        w0.operator_graph == w1.operator_graph,
        n <= w1.step_graph.steps.len(),
        w0.step_graph.steps == w1.step_graph.steps.take(n as int) && w0.step_graph.group
            == w1.step_graph.group && cuts_no_group(w1.step_graph, n),
        forall|s: StepId| #[trigger] st.steps.contains(s) ==> s.0 < n,
        forall|key: ItemKey| #[trigger] st.names.contains_key(key) ==> st.names[key].0 < n,
        invocation_names_ok(w1, d, st),
    ensures
        forall|id: ValueId, i: int, j: int|
            #![trigger instantiated(w0.operator_graph, w0.step_graph, id), input_ids(w0.operator_graph, w0.step_graph, id)[i][j]]
            instantiated(w0.operator_graph, w0.step_graph, id) && st.steps.contains(id.step) && 0
                <= i < input_ids(w0.operator_graph, w0.step_graph, id).len() && 0 <= j < input_ids(
                w0.operator_graph,
                w0.step_graph,
                id,
            )[i].len() ==> instantiated(
                w0.operator_graph,
                w0.step_graph,
                input_ids(w0.operator_graph, w0.step_graph, id)[i][j],
            ),
{
    let g = w0.operator_graph;
    assert forall|id: ValueId, i: int, j: int|
        #![trigger instantiated(w0.operator_graph, w0.step_graph, id), input_ids(w0.operator_graph, w0.step_graph, id)[i][j]]
        instantiated(w0.operator_graph, w0.step_graph, id) && st.steps.contains(id.step) && 0 <= i
            < input_ids(w0.operator_graph, w0.step_graph, id).len() && 0 <= j < input_ids(
            w0.operator_graph,
            w0.step_graph,
            id,
        )[i].len() implies instantiated(
        w0.operator_graph,
        w0.step_graph,
        input_ids(w0.operator_graph, w0.step_graph, id)[i][j],
    ) by {
        lemma_inst_prefix(g, w0.step_graph, w1.step_graph, n, id);
        lemma_input_ids_prefix(g, w0.step_graph, w1.step_graph, n, id);
        let win = g.nodes[id.node].inputs[i].window;
        lemma_window_below(w1.step_graph, n, id.step, win, j);
        let mid = input_ids(g, w1.step_graph, id)[i][j];
        assert(mid.step == window_steps(w1.step_graph, id.step, win)[j]);
        assert(instantiated(w1.operator_graph, w1.step_graph, mid));
        lemma_inst_prefix(g, w0.step_graph, w1.step_graph, n, mid);
    }
}

/// The invocation's zero points over the prefix: each names a padding step there too.
proof fn lemma_zeros_all(
    w0: EvaluationContext,
    w1: EvaluationContext,
    n: nat,
    d: Deployment,
    st: PlanInvocation,
)
    requires
        w0.operator_graph == w1.operator_graph,
        n <= w1.step_graph.steps.len(),
        w0.step_graph.steps == w1.step_graph.steps.take(n as int) && w0.step_graph.group
            == w1.step_graph.group && cuts_no_group(w1.step_graph, n),
        forall|key: ItemKey| #[trigger] st.names.contains_key(key) ==> st.names[key].0 < n,
        invocation_names_ok(w1, d, st),
    ensures
        forall|u: int, p: int|
            0 <= u < st.units.len() && 0 <= p < contract_of(d, st.plan, u).inputs.len()
                ==> zeros_are_padding(
                w0,
                #[trigger] contract_of(d, st.plan, u).inputs[p],
                plan_unit(d, st.plan, u).binding.inputs[p],
                st.args,
                st.names,
                entry(st.units[u]),
            ),
{
    assert forall|u: int, p: int|
        0 <= u < st.units.len() && 0 <= p < contract_of(
            d,
            st.plan,
            u,
        ).inputs.len() implies zeros_are_padding(
        w0,
        #[trigger] contract_of(d, st.plan, u).inputs[p],
        plan_unit(d, st.plan, u).binding.inputs[p],
        st.args,
        st.names,
        entry(st.units[u]),
    ) by {
        lemma_zeros_prefix(w0, w1, n, d, st, (u, p));
    }
}

/// **An invocation's naming duties over a step graph prefix** that holds every step it runs or
/// names.
proof fn lemma_names_prefix(
    w0: EvaluationContext,
    w1: EvaluationContext,
    n: nat,
    d: Deployment,
    st: PlanInvocation,
)
    requires
        w0.operator_graph == w1.operator_graph,
        n <= w1.step_graph.steps.len(),
        w0.step_graph.steps == w1.step_graph.steps.take(n as int) && w0.step_graph.group
            == w1.step_graph.group && cuts_no_group(w1.step_graph, n),
        forall|s: StepId| #[trigger] st.steps.contains(s) ==> s.0 < n,
        forall|key: ItemKey| #[trigger] st.names.contains_key(key) ==> st.names[key].0 < n,
        invocation_names_ok(w1, d, st),
    ensures
        invocation_names_ok(w0, d, st),
{
    hide(invocation_names_ok);
    lemma_body_prefix(w0, w1, n, d, st);
    lemma_members_prefix(w0, w1, n, d, st);
    lemma_zeros_all(w0, w1, n, d, st);
    lemma_inputs_prefix(w0, w1, n, d, st);
    assert(invocation_names_ok(w0, d, st)) by {
        reveal(invocation_names_ok);
    }
}

/// **The cut's names**: each invocation of the cut is `r`'s, and every step it runs or names is
/// below the cut step graph's length.
proof fn lemma_cut_names(cx: CodecEnv, d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
        forall|k2: int|
            0 <= k2 <= k && k2 < r.invocations.len() ==> invocation_names_ok(
                EvaluationContext {
                    operator_graph: optimized_graph(d),
                    step_graph: r.step_graph,
                    policy: arbitrary(),
                    codecs: cx,
                    ingress: r.ingress,
                    weights: r.weights,
                },
                d,
                #[trigger] r.invocations[k2],
            ),
    ensures
        invocations_names_ok(cx, d, cut(r, k)),
{
    hide(invocation_names_ok);
    let c = cut(r, k);
    let n = invocations_floor(r, k + 1);
    lemma_cut_parts(r, k);
    lemma_floor(d, r, k);
    let w1 = EvaluationContext {
        operator_graph: optimized_graph(d),
        step_graph: r.step_graph,
        policy: arbitrary(),
        codecs: cx,
        ingress: r.ingress,
        weights: r.weights,
    };
    let w0 = EvaluationContext {
        operator_graph: optimized_graph(d),
        step_graph: c.step_graph,
        policy: arbitrary(),
        codecs: cx,
        ingress: c.ingress,
        weights: c.weights,
    };
    assert forall|k2: int| 0 <= k2 < c.invocations.len() implies invocation_names_ok(
        w0,
        d,
        #[trigger] c.invocations[k2],
    ) by {
        assert(c.invocations[k2] == r.invocations[k2]);
        assert(invocation_names_ok(w1, d, r.invocations[k2]));
        assert forall|s: StepId| #[trigger] r.invocations[k2].steps.contains(s) implies s.0 < n by {
            assert(in_invocation(r, k2, s));
        }
        lemma_names_prefix(w0, w1, n, d, r.invocations[k2]);
    }
}

// ---------------------------------------------------------------- The lemma
/// **The cut's runtime protocol**: entry facts sourced, the first invocation's integers and the
/// invocations' arguments, emissions backed, ownership, names.
proof fn lemma_cut_runtime(cx: CodecEnv, d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
        engine_protocol_ok_through(cx, d, r, k),
    ensures
        runtime_ok(cx, d, cut(r, k)),
{
    reveal(engine_protocol_ok_through);
    lemma_unfinished(d, r, k);
    lemma_cut_sourced(cx, d, r, k);
    super::steps::lemma_cut_steps(d, r, k);
    lemma_cut_emissions(cx, d, r, k);
    super::owner::lemma_cut_owner(d, r, k);
    lemma_cut_names(cx, d, r, k);
}

/// **The cut's ingress and runtime protocol hold.**
pub proof fn lemma_cut_serving_duties(sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        unfinished_serving(sem, d, r, k),
    ensures
        ingress_ok(sem.codecs, d, cut(r, k)),
        runtime_ok(sem.codecs, d, cut(r, k)),
{
    lemma_unfinished_serving(sem, d, r, k);
    lemma_unfinished(d, r, k);
    lemma_cut_ingress(sem.codecs, d, r, k);
    lemma_cut_runtime(sem.codecs, d, r, k);
}

} // verus!
