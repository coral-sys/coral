//! **A call that takes several steps of each request** (`Operand::Carry`, `Operand::Extended`), one
//! item a step. Five facts about it:
//!
//! - `lemma_piece_steps`: each value of a piece is what the graph's own one-step operator gives for
//!   the graph's own inputs, the state of the step before among them. So a piece in one call says
//!   what its steps one by one say.
//! - `lemma_requests_apart`: a bad value of one request never reaches the items of another.
//! - `lemma_run_own_steps`: the items an item takes values from, and those that they take from, are
//!   steps its own step comes after.
//! - `lemma_start_port_is_own`: what the port of a carry or an extended operand shows an item is of
//!   its own request's steps up to its own, also where the item goes on and the operator does not
//!   take it.
//! - `lemma_goes_on_kept`: the call does not change where its items go on or how many members they
//!   read, since it writes no word that says so.
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::ends_group::lemma_in_order;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::unit_step_proof::evals::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::unit_step_proof::facts::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::unit_step_proof::unit_step::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::{in_item_chain, item_takes_from};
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
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::window::lemma_ancestor_depth;
#[cfg(verus_keep_ghost)]
use crate::optimization::graph::lemma_end_at;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::Pick;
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

/// What an extended operand asks of a world is the window of its graph input alone. It needs no
/// word on the edge, which may be a feed's: a node that reads itself alone (`count` 1 over an empty
/// port) has the window of the step itself.
pub proof fn lemma_extended_moves(
    w1: EvaluationContext,
    w2: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
)
    requires
        window_steps(w1.step_graph, x.s, gi.window) == window_steps(w2.step_graph, x.s, gi.window),
    ensures
        forall|o: Operand| #[trigger]
            extended_members_exact(w1, gi, k, b, x, o) ==> extended_members_exact(
                w2,
                gi,
                k,
                b,
                x,
                o,
            ),
{
    reveal(extended_members_exact);
}

/// **The items from `from` to `last` go on from none before them**: the step of none of them comes
/// after the step of an item before `from`. So the piece of a request that a call takes: what
/// stands before it is of other requests.
#[verifier::opaque]
pub open spec fn starts_a_piece(
    w: EvaluationContext,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    from: int,
    last: int,
) -> bool {
    forall|h: int, g: int|
        #![trigger item_step(entry(ev), ev.args, names, b, h), item_step(entry(ev), ev.args, names, b, g)]
        0 <= g < from <= h <= last ==> match (
            item_step(entry(ev), ev.args, names, b, h),
            item_step(entry(ev), ev.args, names, b, g),
        ) {
            (Some(s), Some(t)) => !comes_after(w.step_graph, s, t),
            _ => true,
        }
}

/// Member `j` of a window that holds each step of its range is an ancestor of the reader, `back`
/// steps before it, and the parent of the member after it.
proof fn lemma_window_at(d: StepGraph, s: StepId, w: DepWindow, j: int) -> (back: nat)
    requires
        w.pick is Each,
        0 <= j < window_steps(d, s, w).len(),
    ensures
        w.lo <= back,
        ancestor(d, s, w.edge, back) == Some(window_steps(d, s, w)[j]),
        j + 1 < window_steps(d, s, w).len() ==> parent(d, window_steps(d, s, w)[j + 1], w.edge)
            == Some(window_steps(d, s, w)[j]),
{
    let back = (window_top(d, s, w) - 1 - j) as nat;
    lemma_ancestor_depth(d, s, w.edge, back);
    if j + 1 < window_steps(d, s, w).len() {
        lemma_ancestor_depth(d, s, w.edge, (back - 1) as nat);
        assert(window_steps(d, s, w)[j + 1] == ancestor(d, s, w.edge, (back - 1) as nat).unwrap());
        reveal_with_fuel(ancestor, 2);
    }
    back
}

/// **Each step of a window is the reader's or one that the reader's comes after**, also where the
/// window has the steps that each end a block. A reader of its whole group ends it.
pub(crate) proof fn lemma_window_is_past(d: StepGraph, s: StepId, w: DepWindow, j: int)
    requires
        0 <= j < window_steps(d, s, w).len(),
        w.pick is Group ==> w.lo == 0 && window_steps(d, s, w).last() == s,
    ensures
        window_steps(d, s, w)[j].0 <= s.0,
        comes_after(d, s, window_steps(d, s, w)[j]),
{
    let back = if let Pick::Ends(k) = w.pick {
        let back = lemma_end_at(d, s, w, k, j);
        lemma_ancestor_depth(d, s, w.edge, back);
        back
    } else {
        let to = lemma_in_order(d, s, w);
        lemma_window_at(d, s, to, j)
    };
    lemma_ancestor_is_before(d, s, w.edge, back);
}

/// Operand `o` of item `i` takes a value that item `h` computed: the item before it, or one of
/// those that it names (`extended_item`).
#[verifier::opaque]
spec fn operand_takes(k: KernelContract, args: Args, m: Mem, o: Operand, i: int, h: int) -> bool {
    match o {
        Operand::Carry { init, cont, .. } => (carry_eval(m, args, k, init, cont, i) matches Some(v)
            && v >= 0) && h == i - 1,
        Operand::Extended { init, count, own, .. } => carry_eval(
            m,
            args,
            k,
            init,
            count,
            i,
        ) matches Some(n) && carry_eval(m, args, k, init, own.last, i) matches Some(last) && exists|
            j: int,
        |
            member_count(m, args, k.inputs[init as int], i) <= j < n && h
                == #[trigger] extended_item(last, own.every, n, j),
        Operand::Input(_) | Operand::Body(_) => false,
    }
}

/// The operand by which item `i` takes a value from item `h`: its body node and its place there.
proof fn lemma_taking_operand(k: KernelContract, args: Args, m: Mem, i: int, h: int) -> (at: (
    int,
    int,
))
    requires
        item_takes_from(k, args, m, i, h),
    ensures
        0 <= h < i,
        0 <= at.0 < k.body.len(),
        0 <= at.1 < k.body[at.0].args.len(),
        operand_takes(k, args, m, k.body[at.0].args[at.1], i, h),
{
    reveal(item_takes_from);
    reveal(operand_takes);
    choose|bi: int, a: int|
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() && operand_takes(
            k,
            args,
            m,
            #[trigger] k.body[bi].args[a],
            i,
            h,
        )
}

/// Where a carry operand goes on, the step of the item before is the parent of the item's own.
proof fn lemma_carry_takes_parent(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
    c: (nat, Affine),
)
    requires
        carry_members_exact(w, gi, k, b, x, c.0, c.1),
        gi.window.lo == 1 && gi.window.hi == Some(2nat) && gi.window.pick is Each,
        carry_eval(x.m, x.args, k, c.0, c.1, x.i) matches Some(v) && v >= 0,
    ensures
        x.i >= 1,
        parent(w.step_graph, x.s, gi.window.edge) is Some,
        parent(w.step_graph, x.s, gi.window.edge) == item_step(x.m, x.args, x.names, b, x.i - 1),
{
    reveal(carry_members_exact);
    lemma_one_back(w.step_graph, x.s, gi.window);
}

/// **No first item of a bound unit goes on**: a carry operand that does needs the item before it.
pub proof fn lemma_first_item_starts(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    at: (int, int),
)
    requires
        binding_ok_opaque(w, k, b, ev.args, names, entry(ev)),
        0 < item_count(entry(ev), ev.args, k),
        0 <= at.0 < k.body.len() && 0 <= at.1 < k.body[at.0].args.len(),
    ensures
        k.body[at.0].args[at.1] matches Operand::Carry { init, cont, .. } ==> !(carry_eval(
            entry(ev),
            ev.args,
            k,
            init,
            cont,
            0,
        ) matches Some(v) && v >= 0),
{
    reveal(operand_follows);
    let (m, args) = (entry(ev), ev.args);
    if let Operand::Carry { init, body, cont } = k.body[at.0].args[at.1] {
        if carry_eval(m, args, k, init, cont, 0) matches Some(v) && v >= 0 {
            lemma_bok_operand(w, k, b, args, names, m, at.0, at.1);
            lemma_bok_members(w, k, b, args, names, m, 0, at.0, at.1);
            let gi = w.operator_graph.nodes[b.body_nodes[at.0]].inputs[at.1];
            let x = ItemContext {
                args,
                names,
                m,
                i: 0,
                s: item_step(m, args, names, b, 0)->Some_0,
            };
            lemma_carry_source(gi, k, b, init, body, cont);
            lemma_carry_takes_parent(w, gi, k, b, x, (init, cont));
        }
    }
}

/// **The items of a request's piece take nothing from an item before it**: an item takes values
/// from steps that its own step comes after, and the piece has none that comes after a step before
/// it.
pub proof fn lemma_piece_starts(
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
        0 <= from,
        i < item_count(entry(ev), ev.args, k),
        starts_a_piece(w, b, ev, names, from, i),
    ensures
        run_closed(k, ev, from, i),
{
    assert forall|h: int, g: int|
        from <= h <= i && #[trigger] item_takes_from(k, ev.args, entry(ev), h, g) implies from
        <= g by {
        lemma_takes_own_steps(w, k, b, ev, names, h, g);
        reveal(starts_a_piece);
    }
    reveal(run_closed);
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

/// **An item takes values from steps of its own past alone**: the step of an item that it takes one
/// from is one that its own step comes after. A carry operand reads the item before, whose step is
/// the parent. An extended operand reads items by their steps, and these are of the window that the
/// graph has from the item's own step back.
pub proof fn lemma_takes_own_steps(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    i: int,
    h: int,
)
    requires
        binding_ok(w, k, b, ev.args, names, entry(ev)),
        0 <= i < item_count(entry(ev), ev.args, k),
        item_takes_from(k, ev.args, entry(ev), i, h),
    ensures
        0 <= h < i,
        item_step(entry(ev), ev.args, names, b, i) is Some,
        item_step(entry(ev), ev.args, names, b, h) is Some,
        comes_after(
            w.step_graph,
            item_step(entry(ev), ev.args, names, b, i)->Some_0,
            item_step(entry(ev), ev.args, names, b, h)->Some_0,
        ),
{
    assert(binding_ok_opaque(w, k, b, ev.args, names, entry(ev))) by {
        reveal(binding_ok_opaque);
    }
    reveal(operand_follows);
    let (m, args) = (entry(ev), ev.args);
    let (bi, a) = lemma_taking_operand(k, args, m, i, h);
    lemma_bok_operand(w, k, b, args, names, m, bi, a);
    lemma_bok_members(w, k, b, args, names, m, i, bi, a);
    let gi = w.operator_graph.nodes[b.body_nodes[bi]].inputs[a];
    let x = ItemContext { args, names, m, i, s: item_step(m, args, names, b, i)->Some_0 };
    reveal(operand_takes);
    match k.body[bi].args[a] {
        Operand::Carry { init, body, cont } => {
            lemma_carry_source(gi, k, b, init, body, cont);
            lemma_carry_takes_parent(w, gi, k, b, x, (init, cont));
            reveal_with_fuel(ancestor, 2);
            assert(ancestor(w.step_graph, x.s, gi.window.edge, 1) == item_step(
                m,
                args,
                names,
                b,
                h,
            ));
            lemma_ancestor_is_before(w.step_graph, x.s, gi.window.edge, 1);
        },
        Operand::Extended { init, count, own, .. } => {
            reveal(extended_follows);
            reveal(extended_members_exact);
            let n = carry_eval(m, args, k, init, count, i)->Some_0;
            let last = carry_eval(m, args, k, init, own.last, i)->Some_0;
            let j = choose|j: int|
                member_count(m, args, k.inputs[init as int], i) <= j < n && h
                    == #[trigger] extended_item(last, own.every, n, j);
            assert(item_step(m, args, names, b, h) == Some(
                window_steps(w.step_graph, x.s, gi.window)[j],
            ));
            lemma_window_is_past(w.step_graph, x.s, gi.window, j);
        },
        Operand::Input(_) | Operand::Body(_) => {},
    }
}

/// **The items that an item takes values from, and those that they take from, are of its own
/// past.** Another request's step is never among them.
pub proof fn lemma_run_own_steps(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    i: int,
    j: int,
)
    requires
        binding_ok(w, k, b, ev.args, names, entry(ev)),
        0 <= i < item_count(entry(ev), ev.args, k),
        item_step(entry(ev), ev.args, names, b, i) is Some,
        in_item_chain(k, ev.args, entry(ev), i, j),
    ensures
        item_step(entry(ev), ev.args, names, b, j) is Some,
        comes_after(
            w.step_graph,
            item_step(entry(ev), ev.args, names, b, i)->Some_0,
            item_step(entry(ev), ev.args, names, b, j)->Some_0,
        ),
    decreases i,
{
    reveal(in_item_chain);
    if j == i {
        reveal_with_fuel(comes_after, 2);
    } else {
        let (m, args) = (entry(ev), ev.args);
        let h = choose|h: int|
            0 <= h < i && #[trigger] item_takes_from(k, args, m, i, h) && in_item_chain(
                k,
                args,
                m,
                h,
                j,
            );
        lemma_takes_own_steps(w, k, b, ev, names, i, h);
        lemma_run_own_steps(w, k, b, ev, names, h, j);
        lemma_after_through(
            w.step_graph,
            item_step(m, args, names, b, i)->Some_0,
            item_step(m, args, names, b, h)->Some_0,
            item_step(m, args, names, b, j)->Some_0,
        );
    }
}

/// What a step before `s` comes after, `s` comes after.
proof fn lemma_after_through(d: StepGraph, s: StepId, t: StepId, u: StepId)
    requires
        comes_after(d, s, t),
        comes_after(d, t, u),
    ensures
        comes_after(d, s, u),
    decreases s.0,
{
    reveal_with_fuel(comes_after, 2);
    if s != t {
        let e = choose|e: EdgeId|
            (#[trigger] parent(d, s, e)) matches Some(p) && p.0 < s.0 && comes_after(d, p, t);
        lemma_after_through(d, parent(d, s, e)->Some_0, t, u);
        assert(parent(d, s, e) matches Some(p) && p.0 < s.0 && comes_after(d, p, u));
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
            if let Some(p) = parent(d, m, e) {
                assert(comes_after(d, m, p)) by {
                    reveal_with_fuel(comes_after, 2);
                    assert(comes_after(d, p, p));
                }
                lemma_after_through(d, s, m, p);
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

/// Where the item starts: the port holds the steps of the graph input's window, all before the
/// item's own.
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
        gi.window.lo >= 1 && gi.window.pick is Each,
        0 <= j < member_count(x.m, x.args, k.inputs[p as int], x.i),
    ensures
        shown_is_own(w, k, b, x, p, j),
{
    reveal(port_members_exact);
    let back = lemma_window_at(w.step_graph, x.s, gi.window, j);
    lemma_ancestor_is_before(w.step_graph, x.s, gi.window.edge, back);
    assert(member_id(x.m, x.args, x.names, b.inputs[p as int], x.i, j) == Some(
        ValueId { step: window_steps(w.step_graph, x.s, gi.window)[j], node: gi.source },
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
    reveal(operand_follows);
    reveal(carry_follows);
}

/// What an extended operand asks of its port: the members are the window's first steps.
proof fn lemma_extended_shows_own(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
    o: Operand,
    j: int,
)
    requires
        extended_members_exact(w, gi, k, b, x, o),
        gi.window.pick is Group ==> gi.window.lo == 0,
        0 <= j < member_count(x.m, x.args, k.inputs[o->Extended_init as int], x.i),
    ensures
        member_id(x.m, x.args, x.names, b.inputs[o->Extended_init as int], x.i, j) matches Some(v)
            && v.node == gi.source && v.step.0 <= x.s.0 && comes_after(w.step_graph, x.s, v.step),
{
    reveal(extended_members_exact);
    lemma_window_is_past(w.step_graph, x.s, gi.window, j);
}

/// **What the port of a carry or an extended operand shows an item is of its own past**: each
/// member at the item, whether the item starts there or goes on, is a value of the node that the
/// graph reads there, of a step before the item's own and on its own chain; with an extended
/// operand the step may be the item's own. So a value there that is not finite is one of this
/// request, and no other request's item can fault the item through this port.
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
            // What an extended operand's port shows: the reader's own step may be among it, where
            // the port holds the whole window.
            Operand::Extended { init, .. } => 0 <= j < member_count(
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
                    <= s.0 && comes_after(w.step_graph, s, v.step),
                _ => false,
            },
            Operand::Input(_) | Operand::Body(_) => true,
        },
{
    reveal(operand_follows);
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
    if let Operand::Extended { init, .. } = k.body[at.1].args[at.2] {
        if 0 <= j < member_count(m, args, k.inputs[init as int], at.0) {
            reveal(extended_follows);
            let x = ItemContext {
                args,
                names,
                m,
                i: at.0,
                s: item_step(m, args, names, b, at.0)->Some_0,
            };
            lemma_extended_shows_own(w, gi, k, b, x, k.body[at.1].args[at.2], j);
        }
    }
}

/// **A bad value of one request never reaches the items of another**, also where a call takes a
/// piece of each request. Items `from..=last` are one request's piece: they go on from
/// no item before it (`starts_a_piece`). If nothing is wrong with the piece's own items, every
/// value of theirs is the one the kernel computed, whatever the rest of the call holds.
pub proof fn lemma_requests_apart(w: EvaluationContext, u: Unit, r: UnitRun, from: int, last: int)
    requires
        r.sem == sem_of(w) && r.b == u.binding,
        binding_ok(w, r.k, r.b, r.ev.args, r.names, entry(r.ev)),
        last < item_count(entry(r.ev), r.ev.args, r.k),
        starts_a_piece(w, r.b, r.ev, r.names, from, last),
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
    lemma_piece_starts(w, r.k, r.b, r.ev, r.names, from, last);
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
            reveal(run_closed);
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
        starts_a_piece(w, r.b, r.ev, r.names, from, last),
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

/// **The call does not change where its items go on, or how many members they read**: `cont` of a
/// carry operand and `count` of an extended one have the same value when the unit ends as when it
/// starts, for their words are among the unit's counts, which no event writes (`words_stable`).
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
        k.body[bi].args[a] matches Operand::Extended { init, count, own, .. } ==> init
            < k.inputs.len() ==> carry_eval(exit(ev), ev.args, k, init, count, i) == carry_eval(
            entry(ev),
            ev.args,
            k,
            init,
            count,
            i,
        ) && carry_eval(exit(ev), ev.args, k, init, own.last, i) == carry_eval(
            entry(ev),
            ev.args,
            k,
            init,
            own.last,
            i,
        ),
{
    reveal(operand_words);
    reveal(carry_eval);
    let o = k.body[bi].args[a];
    let s = unit_index_words(entry(ev), ev.args, k, b);
    let own = operand_words(ev.args, k, o, i);
    lemma_entry_exit_agree(k, ev, s);
    assert forall|x: Addr| #[trigger] own.contains(x) implies s.contains(x) by {
        assert(operand_words(ev.args, k, k.body[bi].args[a], i).contains(x));
    }
    lemma_agree_sub(entry(ev), exit(ev), s, own);
    match o {
        Operand::Carry { init, cont, .. } => {
            if init < k.inputs.len() {
                let pin = k.inputs[init as int].pin;
                lemma_item_term_kept(entry(ev), exit(ev), ev.args, pin, i, cont);
            }
        },
        Operand::Extended { init, count, own: items, .. } => {
            if init < k.inputs.len() {
                let pin = k.inputs[init as int].pin;
                assert(pin_reads(ev.args, pin, i, count).subset_of(own));
                assert(pin_reads(ev.args, pin, i, items.last).subset_of(own));
                lemma_agree_sub(entry(ev), exit(ev), own, pin_reads(ev.args, pin, i, count));
                lemma_agree_sub(entry(ev), exit(ev), own, pin_reads(ev.args, pin, i, items.last));
                lemma_item_term_kept(entry(ev), exit(ev), ev.args, pin, i, count);
                lemma_item_term_kept(entry(ev), exit(ev), ev.args, pin, i, items.last);
            }
        },
        Operand::Input(_) | Operand::Body(_) => {},
    }
}

} // verus!
