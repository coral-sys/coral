//! **A call that takes several steps of each request** (`Operand::Carry`), one item a step. Five
//! facts about it:
//!
//! - `lemma_piece_steps`: each value of a piece is what the graph's own one-step operator gives for
//!   the graph's own inputs, the state of the step before among them. So a piece in one call says
//!   what its steps one by one say.
//! - `lemma_requests_apart`: a bad value of one request never reaches the items of another.
//! - `lemma_run_own_steps`: the items an item goes on from are steps its own step comes after.
//! - `lemma_start_port_is_own`: what the port of a carry operand shows an item is of earlier steps
//!   of its own request, also where the item goes on and the operator does not take it.
//! - `lemma_goes_on_kept`: the call does not change where its items go on, since it writes no word
//!   that says so.
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::unit_step_proof::evals::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::unit_step_proof::facts::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::unit_step_proof::unit_step::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::memory::*;
use vstd::prelude::*;

verus! {

/// What a carry operand asks of a world is the window of its graph input and the chain back over
/// that edge: where another world has the same, the operand reads the same there.
pub proof fn lemma_carry_moves(
    w1: EvaluationContext,
    w2: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
)
    requires
        window_steps(w1.step_graph, x.s, gi.window) == window_steps(w2.step_graph, x.s, gi.window),
        forall|d: nat| #[trigger]
            ancestor(w1.step_graph, x.s, gi.window.edge, d) == ancestor(
                w2.step_graph,
                x.s,
                gi.window.edge,
                d,
            ),
    ensures
        forall|init: nat, cont: Affine| #[trigger]
            carry_members_exact(w1, gi, k, b, x, init, cont) ==> carry_members_exact(
                w2,
                gi,
                k,
                b,
                x,
                init,
                cont,
            ),
{
    assert forall|p: nat| #[trigger] port_in_own_past(w1, gi, k, b, x, p) implies port_in_own_past(
        w2,
        gi,
        k,
        b,
        x,
        p,
    ) by {
        reveal(port_in_own_past);
    }
    assert forall|p: nat| #[trigger]
        port_members_exact(w1, gi, k, b, x, p) implies port_members_exact(w2, gi, k, b, x, p) by {
        reveal(port_members_exact);
    }
    reveal(carry_members_exact);
}

/// The step of item `i - 1` is a parent of item `i`'s step: the two are steps of one request, one
/// after the other. Item 0 has no item before it.
#[verifier::opaque]
pub open spec fn follows_the_item_before(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    i: int,
) -> bool {
    let (s, before) = (
        item_step(entry(ev), ev.args, names, b, i),
        item_step(entry(ev), ev.args, names, b, i - 1),
    );
    i >= 1 && s is Some && before is Some && exists|e: EdgeId| #[trigger]
        parent(w.step_graph, s.unwrap(), e) == before
}

/// **An item goes on only from a step that the graph has as its parent**: the first item of a
/// request's piece goes on from no other, since the item before it, if there is one, is a step of
/// another request.
pub proof fn lemma_piece_starts(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    i: int,
)
    requires
        binding_ok(w, k, b, ev.args, names, entry(ev)),
        0 <= i < item_count(entry(ev), ev.args, k),
        !follows_the_item_before(w, k, b, ev, names, i),
    ensures
        starts_here(k, ev, i),
{
    let (m, args) = (entry(ev), ev.args);
    let r = UnitRun { sem: sem_of(w), k, b, ev, names, env: IMap::empty() };
    assert(binding_ok_opaque(w, k, b, args, names, m)) by {
        reveal(binding_ok_opaque);
    }
    assert forall|bi: int, a: int|
        #![trigger k.body[bi].args[a]]
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() implies match k.body[bi].args[a] {
        Operand::Carry { init, cont, .. } => !(carry_eval(m, args, k, init, cont, i) matches Some(c)
            && c >= 0),
        Operand::Input(_) | Operand::Body(_) => true,
    } by {
        if let Operand::Carry { init, body, cont } = k.body[bi].args[a] {
            if carry_eval(m, args, k, init, cont, i) matches Some(c) && c >= 0 {
                lemma_takes_value(w, r, (i, bi, a), (i - 1, body));
                let (s, wd) = (
                    item_step(m, args, names, b, i)->Some_0,
                    input_at(w, b, (i, bi, a)).window,
                );
                lemma_one_back(w.step_graph, s, wd);
                assert(parent(w.step_graph, s, wd.edge) == item_step(m, args, names, b, i - 1));
                reveal(follows_the_item_before);
            }
        }
    }
    reveal(starts_here);
}

/// A window of one step back that has a step has the parent.
proof fn lemma_one_back(d: StepGraph, s: StepId, w: DepWindow)
    requires
        w.lo == 1 && w.hi == Some(2nat) && w.pick is Each,
        window_steps(d, s, w).len() == 1,
    ensures
        parent(d, s, w.edge) == Some(window_steps(d, s, w)[0]),
{
    reveal_with_fuel(ancestor, 2);
    reveal_with_fuel(depth, 2);
    assert(window_steps(d, s, w)[0] == ancestor(d, s, w.edge, 1).unwrap());
}

/// Step `t` is `s` or comes before it: parent by parent, over any edges.
#[verifier::opaque]
pub open spec fn comes_after(d: StepGraph, s: StepId, t: StepId) -> bool
    decreases s.0,
{
    s == t || exists|e: EdgeId|
        (#[trigger] parent(d, s, e)) matches Some(p) && p.0 < s.0 && comes_after(d, p, t)
}

/// **The items an item goes on from are of its own past**: from `from` up to `i` each item goes on
/// from the one before it, so the step of `i` comes after the step of `from`. Another request's
/// step is never among them.
pub proof fn lemma_run_own_steps(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    from: int,
    i: int,
)
    requires
        binding_ok(w, k, b, ev.args, names, entry(ev)),
        0 <= from <= i < item_count(entry(ev), ev.args, k),
        item_step(entry(ev), ev.args, names, b, i) is Some,
        forall|h: int| from < h <= i ==> !#[trigger] starts_here(k, ev, h),
    ensures
        item_step(entry(ev), ev.args, names, b, from) is Some,
        comes_after(
            w.step_graph,
            item_step(entry(ev), ev.args, names, b, i)->Some_0,
            item_step(entry(ev), ev.args, names, b, from)->Some_0,
        ),
    decreases i,
{
    let step = |h: int| item_step(entry(ev), ev.args, names, b, h);
    reveal_with_fuel(comes_after, 2);
    if from < i {
        assert(!starts_here(k, ev, i));
        assert(follows_the_item_before(w, k, b, ev, names, i)) by {
            if !follows_the_item_before(w, k, b, ev, names, i) {
                lemma_piece_starts(w, k, b, ev, names, i);
            }
        }
        reveal(follows_the_item_before);
        lemma_run_own_steps(w, k, b, ev, names, from, i - 1);
        let e = choose|e: EdgeId| #[trigger]
            parent(w.step_graph, step(i)->Some_0, e) == step(i - 1);
        assert(parent(w.step_graph, step(i)->Some_0, e) matches Some(p) && p.0 < step(i)->Some_0.0
            && comes_after(w.step_graph, p, step(from)->Some_0));
    }
}

/// One parent further back is still earlier.
proof fn lemma_after_more(d: StepGraph, s: StepId, t: StepId, e: EdgeId)
    requires
        comes_after(d, s, t),
        parent(d, t, e) is Some,
    ensures
        comes_after(d, s, parent(d, t, e)->Some_0),
    decreases s.0,
{
    let u = parent(d, t, e)->Some_0;
    reveal_with_fuel(comes_after, 2);
    if s == t {
        assert(parent(d, s, e) matches Some(p) && p.0 < s.0 && comes_after(d, p, u));
    } else {
        let e1 = choose|e1: EdgeId|
            (#[trigger] parent(d, s, e1)) matches Some(p) && p.0 < s.0 && comes_after(d, p, t);
        lemma_after_more(d, parent(d, s, e1)->Some_0, t, e);
        assert(parent(d, s, e1) matches Some(p) && p.0 < s.0 && comes_after(d, p, u));
    }
}

/// An ancestor is a step before, `n` at least.
pub(crate) proof fn lemma_ancestor_is_before(d: StepGraph, s: StepId, e: EdgeId, n: nat)
    ensures
        ancestor(d, s, e, n) matches Some(t) ==> t.0 + n <= s.0 && comes_after(d, s, t),
    decreases n,
{
    reveal_with_fuel(ancestor, 2);
    if n == 0 {
        reveal_with_fuel(comes_after, 2);
    } else {
        lemma_ancestor_is_before(d, s, e, (n - 1) as nat);
        if let Some(m) = ancestor(d, s, e, (n - 1) as nat) {
            if parent(d, m, e) is Some {
                lemma_after_more(d, s, m, e);
            }
        }
    }
}

/// Member `j` of port `p` at item `x` is a value of the port's node, of an earlier step on the
/// item's own chain.
spec fn shown_is_own(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
    p: nat,
    j: int,
) -> bool {
    match member_id(x.m, x.args, x.names, b.inputs[p as int], x.i, j) {
        Some(v) => v.node == b.inputs[p as int].node && v.step.0 < x.s.0 && comes_after(
            w.step_graph,
            x.s,
            v.step,
        ),
        None => false,
    }
}

/// Where the item goes on: the binding asks it of the port.
proof fn lemma_shown_going_on(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
    p: nat,
    j: int,
)
    requires
        port_in_own_past(w, gi, k, b, x, p),
        0 <= j < member_count(x.m, x.args, k.inputs[p as int], x.i),
    ensures
        shown_is_own(w, k, b, x, p, j),
{
    reveal(port_in_own_past);
    let v = member_id(x.m, x.args, x.names, b.inputs[p as int], x.i, j)->Some_0;
    let n = choose|n: nat|
        n >= 1 && #[trigger] ancestor(w.step_graph, x.s, gi.window.edge, n) == Some(v.step);
    lemma_ancestor_is_before(w.step_graph, x.s, gi.window.edge, n);
}

/// Where the item starts: the port holds the one step of the graph input's window, the one before.
proof fn lemma_shown_starting(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
    p: nat,
    j: int,
)
    requires
        port_members_exact(w, gi, k, b, x, p),
        gi.window.lo == 1 && gi.window.hi == Some(2nat) && gi.window.pick is Each,
        0 <= j < member_count(x.m, x.args, k.inputs[p as int], x.i),
    ensures
        shown_is_own(w, k, b, x, p, j),
{
    reveal(port_members_exact);
    lemma_one_back(w.step_graph, x.s, gi.window);
    assert(ancestor(w.step_graph, x.s, gi.window.edge, 1) == parent(
        w.step_graph,
        x.s,
        gi.window.edge,
    )) by {
        reveal_with_fuel(ancestor, 2);
    }
    lemma_ancestor_is_before(w.step_graph, x.s, gi.window.edge, 1);
    let ws = window_steps(w.step_graph, x.s, gi.window);
    assert(j == 0 && 0 <= j < ws.len());
    assert(member_id(x.m, x.args, x.names, b.inputs[p as int], x.i, j) == Some(
        ValueId { step: ws[j], node: gi.source },
    ));
}

/// What a carry operand asks of its port, whether the item starts there or goes on.
proof fn lemma_carry_shows_own(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
    c: (nat, Affine),
    j: int,
)
    requires
        carry_members_exact(w, gi, k, b, x, c.0, c.1),
        gi.window.lo == 1 && gi.window.hi == Some(2nat) && gi.window.pick is Each,
        0 <= j < member_count(x.m, x.args, k.inputs[c.0 as int], x.i),
    ensures
        shown_is_own(w, k, b, x, c.0, j),
{
    reveal(carry_members_exact);
    if carry_eval(x.m, x.args, k, c.0, c.1, x.i)->Some_0 >= 0 {
        lemma_shown_going_on(w, gi, k, b, x, c.0, j);
    } else {
        lemma_shown_starting(w, gi, k, b, x, c.0, j);
    }
}

/// A carry operand reads one step back, and the port that it starts from holds values of the node
/// that the graph reads there.
proof fn lemma_carry_source(
    gi: Input,
    k: KernelContract,
    b: Binding,
    init: nat,
    body: nat,
    cont: Affine,
)
    requires
        carry_follows(gi, k, b, init, body, cont),
    ensures
        gi.source == b.inputs[init as int].node,
        gi.window.lo == 1 && gi.window.hi == Some(2nat) && gi.window.pick is Each,
{
    reveal(carry_follows);
}

/// **What the port of a carry operand shows an item is of its own past**: each member at the item,
/// whether the item starts there or goes on, is a value of the node that the graph reads there, of
/// a step before the item's own and on its own chain. So a value there that is not finite is one of
/// this request, and no other request's item can fault the item through this port.
/// `lemma_requests_apart` asks for sound ports; this says whose they are.
pub proof fn lemma_start_port_is_own(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    at: (int, int, int),
    j: int,
)
    requires
        binding_ok(w, k, b, ev.args, names, entry(ev)),
        0 <= at.0 < item_count(entry(ev), ev.args, k),
        0 <= at.1 < k.body.len(),
        0 <= at.2 < k.body[at.1].args.len(),
    ensures
        match k.body[at.1].args[at.2] {
            Operand::Carry { init, .. } => 0 <= j < member_count(
                entry(ev),
                ev.args,
                k.inputs[init as int],
                at.0,
            ) ==> match (
                item_step(entry(ev), ev.args, names, b, at.0),
                member_id(entry(ev), ev.args, names, b.inputs[init as int], at.0, j),
            ) {
                (Some(s), Some(v)) => v.node
                    == w.operator_graph.nodes[b.body_nodes[at.1]].inputs[at.2].source && v.step.0
                    < s.0 && comes_after(w.step_graph, s, v.step),
                _ => false,
            },
            Operand::Input(_) | Operand::Body(_) => true,
        },
{
    let (m, args, gi) = (
        entry(ev),
        ev.args,
        w.operator_graph.nodes[b.body_nodes[at.1]].inputs[at.2],
    );
    assert(binding_ok_opaque(w, k, b, args, names, m)) by {
        reveal(binding_ok_opaque);
    }
    lemma_bok_operand(w, k, b, args, names, m, at.1, at.2);
    lemma_bok_members(w, k, b, args, names, m, at.0, at.1, at.2);
    if let Operand::Carry { init, body, cont } = k.body[at.1].args[at.2] {
        lemma_carry_source(gi, k, b, init, body, cont);
        if 0 <= j < member_count(m, args, k.inputs[init as int], at.0) {
            let x = ItemContext {
                args,
                names,
                m,
                i: at.0,
                s: item_step(m, args, names, b, at.0)->Some_0,
            };
            lemma_carry_shows_own(w, gi, k, b, x, (init, cont), j);
        }
    }
}

/// **A bad value of one request never reaches the items of another**, also where a call takes a
/// piece of each request. Items `from..=last` are one request's piece: `from` is not the step after
/// the item before it. If nothing is wrong with the piece's own items, every value of theirs is the
/// one the kernel computed, whatever the rest of the call holds.
pub proof fn lemma_requests_apart(w: EvaluationContext, u: Unit, r: UnitRun, from: int, last: int)
    requires
        r.sem == sem_of(w) && r.b == u.binding,
        binding_ok(w, r.k, r.b, r.ev.args, r.names, entry(r.ev)),
        last < item_count(entry(r.ev), r.ev.args, r.k),
        !follows_the_item_before(w, r.k, r.b, r.ev, r.names, from),
        items_sound(r, from, last),
    ensures
        forall|i: int, bi: int|
            #![trigger body_value_id(entry(r.ev), r.ev.args, r.names, r.b, i, bi)]
            from <= i <= last && 0 <= bi < r.k.body.len() ==> match body_value_id(
                entry(r.ev),
                r.ev.args,
                r.names,
                r.b,
                i,
                bi,
            ) {
                Some(id) => extend(w, u, r.k, r.ev, r.names, r.env)[id] == Outcome::Ok(
                    r.ev.body_values[(i, bi)],
                ),
                None => false,
            },
{
    assert(0 <= from <= last) by {
        reveal(items_sound);
    }
    lemma_piece_starts(w, r.k, r.b, r.ev, r.names, from);
    assert forall|i: int, bi: int|
        #![trigger body_value_id(entry(r.ev), r.ev.args, r.names, r.b, i, bi)]
        from <= i <= last && 0 <= bi < r.k.body.len() implies match body_value_id(
        entry(r.ev),
        r.ev.args,
        r.names,
        r.b,
        i,
        bi,
    ) {
        Some(id) => extend(w, u, r.k, r.ev, r.names, r.env)[id] == Outcome::Ok(
            r.ev.body_values[(i, bi)],
        ),
        None => false,
    } by {
        assert(run_sound(r, from, i)) by {
            reveal(run_sound);
            reveal(items_sound);
        }
        lemma_neighbor_isolation(w, u, r, from, i, bi);
    }
}

/// **A piece in one call is its steps one by one**: for each item of a sound piece and each body
/// node, the value the kernel computed is an acceptable result of the graph's own operator on the
/// values the graph's own edges name, all of them good: the item's inputs, and for a recurrent
/// state the value of the step before, which the item before it computed or port `init` held.
pub proof fn lemma_piece_steps(
    w: EvaluationContext,
    u: Unit,
    r: UnitRun,
    faults: ISet<ValueId>,
    from: int,
    last: int,
)
    requires
        r.sem == sem_of(w) && r.b == u.binding,
        event_chain_ok(r.ev),
        binding_ok(w, r.k, r.b, r.ev.args, r.names, entry(r.ev)),
        words_stable(r.k, r.b, r.ev),
        meets_frame(r.k, w.codecs, r.ev),
        all_int_pre(r.k, r.ev),
        explains(w, faults, r.env),
        inputs_hold(w.codecs, entry(r.ev), r.ev.args, r.names, r.k, r.b, r.env),
        fresh(r.env, r.k, r.b, r.ev, r.names),
        unit_taint(r.sem, r.k, r.b, r.ev, r.names).subset_of(faults),
        last < item_count(entry(r.ev), r.ev.args, r.k),
        !follows_the_item_before(w, r.k, r.b, r.ev, r.names, from),
        items_sound(r, from, last),
    ensures
        forall|i: int, bi: int|
            #![trigger body_value_id(entry(r.ev), r.ev.args, r.names, r.b, i, bi)]
            from <= i <= last && 0 <= bi < r.k.body.len() ==> match body_value_id(
                entry(r.ev),
                r.ev.args,
                r.names,
                r.b,
                i,
                bi,
            ) {
                Some(id) => {
                    let after = extend(w, u, r.k, r.ev, r.names, r.env);
                    let ids = input_ids(w.operator_graph, w.step_graph, id);
                    &&& all_ok(after, ids)
                    &&& (w.policy.rel)(
                        w.operator_graph.nodes[id.node].op,
                        ok_values(after, ids),
                        r.ev.body_values[(i, bi)],
                    )
                },
                None => false,
            },
{
    let (k, b, ev, names) = (r.k, r.b, r.ev, r.names);
    let after = extend(w, u, k, ev, names, r.env);
    lemma_unit_step(w, u, k, ev, names, faults, r.env);
    lemma_requests_apart(w, u, r, from, last);
    assert(binding_ok_opaque(w, k, b, ev.args, names, entry(ev))) by {
        reveal(binding_ok_opaque);
    }
    assert(0 <= from) by {
        reveal(items_sound);
    }
    assert forall|i: int, bi: int|
        #![trigger body_value_id(entry(ev), ev.args, names, b, i, bi)]
        from <= i <= last && 0 <= bi < k.body.len() implies match body_value_id(
        entry(ev),
        ev.args,
        names,
        b,
        i,
        bi,
    ) {
        Some(id) => all_ok(after, input_ids(w.operator_graph, w.step_graph, id)) && (w.policy.rel)(
            w.operator_graph.nodes[id.node].op,
            ok_values(after, input_ids(w.operator_graph, w.step_graph, id)),
            ev.body_values[(i, bi)],
        ),
        None => false,
    } by {
        lemma_bok_inst(w, k, b, ev.args, names, entry(ev), i, bi);
        lemma_bok_body(w, k, b, ev.args, names, entry(ev), bi);
        lemma_extend_at(false, w, u, k, ev, names, r.env, i, bi);
        let id = body_value_id(entry(ev), ev.args, names, b, i, bi).unwrap();
        assert(after.contains_key(id) && after[id] == Outcome::Ok(ev.body_values[(i, bi)]));
        assert(node_ok(w, faults, after, id));
    }
}

/// The pin's candidates are the same at two memories that agree on the words its guards read.
proof fn lemma_hits_kept(m0: Mem, m1: Mem, args: Args, p: Pin, i: int, n: nat)
    requires
        n <= pin_count(args, p),
        forall|q: int|
            0 <= q < n ==> agree_on(
                m0,
                m1,
                #[trigger] guards_reads(args, pin_point(i, 0, q), p.guards),
            ),
    ensures
        pin_hits(m0, args, p, i, n) == pin_hits(m1, args, p, i, n),
    decreases n,
{
    if n > 0 {
        let pt = pin_point(i, 0, n - 1);
        lemma_hits_kept(m0, m1, args, p, i, (n - 1) as nat);
        assert(agree_on(m0, m1, guards_reads(args, pt, p.guards)));
        assert forall|g: int|
            #![trigger eval_affine(m0, args, pt, p.guards[g])]
            #![trigger eval_affine(m1, args, pt, p.guards[g])]
            0 <= g < p.guards.len() implies eval_affine(m0, args, pt, p.guards[g]) == eval_affine(
            m1,
            args,
            pt,
            p.guards[g],
        ) by {
            assert forall|x: Addr| #[trigger]
                affine_reads(args, pt, p.guards[g]).contains(x) implies guards_reads(
                args,
                pt,
                p.guards,
            ).contains(x) by {}
            lemma_agree_sub(
                m0,
                m1,
                guards_reads(args, pt, p.guards),
                affine_reads(args, pt, p.guards[g]),
            );
            lemma_affine_agree(m0, m1, args, pt, p.guards[g]);
        }
        assert(pin_hit(m0, args, p, i, n - 1) == pin_hit(m1, args, p, i, n - 1));
    }
}

/// An item term has one value at two memories that agree on the words it may read (`pin_reads`).
proof fn lemma_item_term_kept(m0: Mem, m1: Mem, args: Args, pin: PinRef, i: int, a: Affine)
    requires
        agree_on(m0, m1, pin_reads(args, pin, i, a)),
    ensures
        pin_eval(m0, args, pin, seq![i], a) == pin_eval(m1, args, pin, seq![i], a),
{
    match pin.get() {
        None => lemma_affine_agree(m0, m1, args, seq![i], a),
        Some(p) => {
            let s = pin_reads(args, pin, i, a);
            assert forall|q: int| 0 <= q < pin_count(args, p) implies agree_on(
                m0,
                m1,
                #[trigger] guards_reads(args, pin_point(i, 0, q), p.guards),
            ) by {
                assert forall|x: Addr| #[trigger]
                    guards_reads(args, pin_point(i, 0, q), p.guards).contains(x) implies s.contains(
                    x,
                ) by {}
                lemma_agree_sub(m0, m1, s, guards_reads(args, pin_point(i, 0, q), p.guards));
            }
            lemma_hits_kept(m0, m1, args, p, i, pin_count(args, p));
            assert(pinned_at(m0, args, p, i) == pinned_at(m1, args, p, i)) by {
                reveal(pinned_at);
            }
            if let Some(q) = pinned_at(m0, args, p, i) {
                lemma_pinned_at(m0, args, p, i, q);
                let pt = pin_point(i, 0, q);
                assert forall|x: Addr| #[trigger]
                    affine_reads(args, pt, a).contains(x) implies s.contains(x) by {
                    assert(mention(guards_reads(args, pin_point(i, 0, q), p.guards).contains(x)));
                }
                lemma_agree_sub(m0, m1, s, affine_reads(args, pt, a));
                lemma_affine_agree(m0, m1, args, pt, a);
            }
        },
    }
}

/// **The call does not change where its items go on**: `cont` has the same value when the unit ends
/// as when it starts, for its words are among the unit's counts, which no event writes
/// (`words_stable`).
pub proof fn lemma_goes_on_kept(
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    i: int,
    bi: int,
    a: int,
)
    requires
        chain_safe(k, ev),
        words_stable(k, b, ev),
        0 <= i < item_count(entry(ev), ev.args, k),
        0 <= bi < k.body.len(),
        0 <= a < k.body[bi].args.len(),
    ensures
        k.body[bi].args[a] matches Operand::Carry { init, cont, .. } ==> init < k.inputs.len()
            ==> carry_eval(exit(ev), ev.args, k, init, cont, i) == carry_eval(
            entry(ev),
            ev.args,
            k,
            init,
            cont,
            i,
        ),
{
    reveal(carry_eval);
    if let Operand::Carry { init, cont, .. } = k.body[bi].args[a] {
        if init >= k.inputs.len() {
            return;
        }
        let s = unit_index_words(entry(ev), ev.args, k, b);
        let own = operand_words(ev.args, k, k.body[bi].args[a], i);
        lemma_entry_exit_agree(k, ev, s);
        assert forall|x: Addr| #[trigger] own.contains(x) implies s.contains(x) by {
            assert(operand_words(ev.args, k, k.body[bi].args[a], i).contains(x));
        }
        lemma_agree_sub(entry(ev), exit(ev), s, own);
        lemma_item_term_kept(entry(ev), exit(ev), ev.args, k.inputs[init as int].pin, i, cont);
    }
}

} // verus!
