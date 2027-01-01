//! The unit step, proved: `lemma_unit_step_proof` has exactly
//! `crate::execution::kernel_contract::lemma_unit_step_at`'s statement.
//!
//! Structure: the extension keeps every old value (`lemma_submap`, `lemma_node_ok_frame`); a new
//! value is the body value of one (item, body node) (`lemma_extend_at`,
//! `lemma_item_and_body_index_unique`), whose inputs are, tensor by tensor, port members and
//! earlier body values (`lemma_takes`, `lemma_ids_taken`), decoded from the ports exactly
//! (`lemma_port_decode`); outputs hold at exit (`lemma_output_point`), their keys read words no
//! event writes. Helpers read the premises through the opaque wrappers of `facts`
//! (`binding_ok_opaque`, `frame_met_opaque`, `inputs_hold_opaque`).
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::elem_point::lemma_elem_point;
use crate::execution::kernel_contract::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::miss::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use super::evals::*;
#[cfg(verus_keep_ghost)]
use super::facts::*;
#[cfg(verus_keep_ghost)]
use super::stored::lemma_stored_point;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::known::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- the defined values
/// Distinct (item, body node) pairs define distinct values.
pub proof fn lemma_item_and_body_index_unique(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    i1: int,
    b1: int,
    i2: int,
    b2: int,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= i1 < item_count(m, args, k),
        0 <= i2 < item_count(m, args, k),
        0 <= b1 < k.body.len(),
        0 <= b2 < k.body.len(),
        body_value_id(m, args, names, b, i1, b1) is Some,
        body_value_id(m, args, names, b, i1, b1) == body_value_id(m, args, names, b, i2, b2),
    ensures
        i1 == i2,
        b1 == b2,
{
    lemma_bok_sizes(w, k, b, args, names, m);
    if b1 != b2 {
        assert(b.body_nodes[b1] != b.body_nodes[b2]);
    }
    if i1 != i2 {
        lemma_bok_distinct(w, k, b, args, names, m, i1, i2);
    }
}

/// A body value that is not a `Fault`: no tensor of an operand is one.
pub proof fn lemma_unfaulted(named: bool, r: UnitRun, i: int, bi: int, a: int, j: int)
    requires
        !body_out_at(named, r, i, bi),
        0 <= a < r.k.body[bi].args.len(),
        0 <= j < taken_count(r.k, r.ev.args, entry(r.ev), i, r.k.body[bi].args[a]),
    ensures
        match taken_at(r.k, r.ev.args, entry(r.ev), i, r.k.body[bi].args[a], j) {
            TakenFrom::Member(p, q) => !member_has_fault(r, i, p as int, q),
            TakenFrom::Value(h, c) => !body_out_at(named, r, h, c as int),
        },
{
    lemma_body_out_at(named, r, i, bi);
    lemma_operand_out_at(named, r, i, bi, r.k.body[bi].args[a]);
    lemma_taken_out(
        named,
        r,
        i,
        bi,
        taken_at(r.k, r.ev.args, entry(r.ev), i, r.k.body[bi].args[a], j),
    );
}

/// The value the extension gives the body value of item `i`, body node `bi`.
pub proof fn lemma_extend_at(
    named: bool,
    w: EvaluationContext,
    u: Unit,
    k: KernelContract,
    ev: UnitEvent,
    names: Names,
    env0: Env,
    i: int,
    bi: int,
)
    requires
        binding_ok_opaque(w, k, u.binding, ev.args, names, entry(ev)),
        0 <= i < item_count(entry(ev), ev.args, k),
        0 <= bi < k.body.len(),
    ensures
        body_value_id(entry(ev), ev.args, names, u.binding, i, bi) is Some,
        defines(
            k,
            u.binding,
            ev,
            names,
            body_value_id(entry(ev), ev.args, names, u.binding, i, bi).unwrap(),
        ),
        extend_at(named, w, u, k, ev, names, env0).contains_key(
            body_value_id(entry(ev), ev.args, names, u.binding, i, bi).unwrap(),
        ),
        extend_at(named, w, u, k, ev, names, env0)[body_value_id(
            entry(ev),
            ev.args,
            names,
            u.binding,
            i,
            bi,
        ).unwrap()] == (if body_out_at(
            named,
            UnitRun { sem: sem_of(w), k, b: u.binding, ev, names, env: env0 },
            i,
            bi,
        ) {
            Outcome::Fault
        } else {
            Outcome::Ok(value_at(named, sem_of(w), k, ev, i, bi))
        }),
{
    let (m, args, b) = (entry(ev), ev.args, u.binding);
    lemma_bok_inst(w, k, b, args, names, m, i, bi);
    let id = body_value_id(m, args, names, b, i, bi).unwrap();
    let ib0 = (i, bi);
    assert(0 <= ib0.0 < item_count(m, args, k) && 0 <= ib0.1 < k.body.len() && body_value_id(
        m,
        args,
        names,
        b,
        ib0.0,
        ib0.1,
    ) == Some(id));
    assert(defines(k, b, ev, names, id));
    let c = item_and_body_index_of(k, b, ev, names, id);
    lemma_item_and_body_index_of(k, b, ev, names, id);
    lemma_item_and_body_index_unique(w, k, b, args, names, m, i, bi, c.0, c.1);
    assert(c == ib0);
}

/// The extension keeps every old value and adds exactly the defined ones.
pub proof fn lemma_submap(
    named: bool,
    w: EvaluationContext,
    u: Unit,
    k: KernelContract,
    ev: UnitEvent,
    names: Names,
    env0: Env,
)
    requires
        fresh(env0, k, u.binding, ev, names),
    ensures
        env0.submap_of(extend_at(named, w, u, k, ev, names, env0)),
        forall|id: ValueId| #[trigger]
            extend_at(named, w, u, k, ev, names, env0).contains_key(id) <==> env0.contains_key(id)
                || defines(k, u.binding, ev, names, id),
        keeps(env0, extend_at(named, w, u, k, ev, names, env0)),
{
    let env1 = extend_at(named, w, u, k, ev, names, env0);
    assert forall|x: ValueId| #[trigger] env0.contains_key(x) implies env1.contains_key(x)
        && env1[x] == env0[x] by {
        if defines(k, u.binding, ev, names, x) {
            assert(!env0.contains_key(x));
        }
    }
    assert forall|id: ValueId| #[trigger]
        env0.dom().contains(id) implies #[trigger] env1.dom().contains(id) && env0[id]
        == env1[id] by {
        if defines(k, u.binding, ev, names, id) {
            assert(!env0.contains_key(id));
        }
    }
}

/// `env1` keeps every value of `env0` (a single-trigger form of `submap_of`).
pub open spec fn keeps(env0: Env, env1: Env) -> bool {
    forall|x: ValueId| #[trigger]
        env0.contains_key(x) ==> env1.contains_key(x) && env1[x] == env0[x]
}

/// `node_ok_named` reads only the value and its inputs, so it survives growing the valuation.
pub proof fn lemma_node_ok_frame(w: EvaluationContext, mk: Marks, env0: Env, env1: Env, id: ValueId)
    requires
        node_ok_named(w, mk, env0, id),
        keeps(env0, env1),
    ensures
        node_ok_named(w, mk, env1, id),
{
    reveal(explains_named);
    reveal(has_a_number);
    let n = w.operator_graph.nodes[id.node];
    let ids = input_ids(w.operator_graph, w.step_graph, id);
    assert(env0.contains_key(id));
    if !is_pad(w.operator_graph, w.step_graph, id.step) && !(
    w.operator_graph.kinds[n.op] is ClientInput) && !(w.operator_graph.kinds[n.op] is Weight) {
        assert forall|a: int, j: int|
            0 <= a < ids.len() && 0 <= j < ids[a].len() implies env1.contains_key(
            #[trigger] ids[a][j],
        ) && env1[ids[a][j]] == env0[ids[a][j]] by {
            assert(env0.contains_key(ids[a][j]));
        }
        assert(all_ok(env1, ids) == all_ok(env0, ids));
        assert(ok_values(env1, ids) =~~= ok_values(env0, ids));
    }
}

// ---------------------------------------------------------------- a new value's inputs
/// Graph input `at.2` of the node that body node `at.1` computes.
pub closed spec fn input_at(w: EvaluationContext, b: Binding, at: (int, int, int)) -> Input {
    w.operator_graph.nodes[b.body_nodes[at.1]].inputs[at.2]
}

/// The value that a tensor of an operand of item `i` is, by where it is taken from.
closed spec fn taken_id(r: UnitRun, i: int, t: TakenFrom) -> Option<ValueId> {
    match t {
        TakenFrom::Member(p, q) => member_id(
            entry(r.ev),
            r.ev.args,
            r.names,
            r.b.inputs[p as int],
            i,
            q,
        ),
        TakenFrom::Value(h, c) => body_value_id(entry(r.ev), r.ev.args, r.names, r.b, h, c as int),
    }
}

/// The place that a tensor is taken from is there before body node `at.1` of item `at.0`: a member
/// of a port of the contract, or a body value of an item before or of an earlier node of the same
/// item.
closed spec fn taken_before(r: UnitRun, at: (int, int, int), t: TakenFrom) -> bool {
    match t {
        TakenFrom::Member(p, q) => p < r.k.inputs.len() && 0 <= q < member_count(
            entry(r.ev),
            r.ev.args,
            r.k.inputs[p as int],
            at.0,
        ),
        TakenFrom::Value(h, c) => 0 <= h <= at.0 && c < r.k.body.len() && (h < at.0 || c < at.1),
    }
}

/// **The tensors of operand `at.2` are the window of its graph input**, one by one and in order:
/// they are as many as the window has steps, and tensor `j` is the value of the input's source at
/// the window's step `j`, taken from a place that is there before.
closed spec fn takes_window(w: EvaluationContext, r: UnitRun, at: (int, int, int), j: int) -> bool {
    let (m, args) = (entry(r.ev), r.ev.args);
    let gi = input_at(w, r.b, at);
    let o = r.k.body[at.1].args[at.2];
    match item_step(m, args, r.names, r.b, at.0) {
        Some(s) => {
            let ws = window_steps(w.step_graph, s, gi.window);
            let t = taken_at(r.k, args, m, at.0, o, j);
            &&& taken_count(r.k, args, m, at.0, o) == ws.len()
            &&& 0 <= j < ws.len() ==> taken_before(r, at, t) && taken_id(r, at.0, t) == Some(
                ValueId { step: ws[j], node: gi.source },
            )
        },
        None => false,
    }
}

/// What the binding says of tensor `j` of a carry operand: where the item goes on, the one step of
/// the window is the step of the item before, else member `j` of the port is of the window's step
/// `j`.
proof fn lemma_carry_member(
    w: EvaluationContext,
    gi: Input,
    r: UnitRun,
    x: ItemContext,
    init: nat,
    cont: Affine,
    j: int,
)
    requires
        carry_members_exact(w, gi, r.k, r.b, x, init, cont),
    ensures
        ({
            let ws = window_steps(w.step_graph, x.s, gi.window);
            let had = member_count(x.m, x.args, r.k.inputs[init as int], x.i);
            let shown = member_id(x.m, x.args, x.names, r.b.inputs[init as int], x.i, j);
            match carry_eval(x.m, x.args, r.k, init, cont, x.i) {
                Some(c) => if c >= 0 {
                    x.i >= 1 && ws.len() == 1 && item_step(x.m, x.args, x.names, r.b, x.i - 1)
                        == Some(ws[0])
                } else {
                    had == ws.len() && (0 <= j < ws.len() ==> shown == Some(
                        ValueId { step: ws[j], node: gi.source },
                    ))
                },
                None => false,
            }
        }),
{
    reveal(carry_members_exact);
    reveal(port_members_exact);
}

/// `takes_window` of a carry operand: the item before is the window's one step, or the port has the
/// window.
proof fn lemma_takes_carry(w: EvaluationContext, r: UnitRun, at: (int, int, int), j: int)
    requires
        binding_ok_opaque(w, r.k, r.b, r.ev.args, r.names, entry(r.ev)),
        0 <= at.0 < item_count(entry(r.ev), r.ev.args, r.k),
        0 <= at.1 < r.k.body.len(),
        0 <= at.2 < r.k.body[at.1].args.len(),
        r.k.body[at.1].args[at.2] is Carry,
    ensures
        takes_window(w, r, at, j),
{
    reveal(operand_follows);
    let (m, args) = (entry(r.ev), r.ev.args);
    let gi = input_at(w, r.b, at);
    if let Operand::Carry { init, body, cont } = r.k.body[at.1].args[at.2] {
        assert(init < r.k.inputs.len() && body < r.k.body.len() && gi.source
            == r.b.body_nodes[body as int]) by {
            lemma_bok_operand(w, r.k, r.b, args, r.names, m, at.1, at.2);
            reveal(carry_follows);
        }
        assert(item_step(m, args, r.names, r.b, at.0) is Some) by {
            lemma_bok_members(w, r.k, r.b, args, r.names, m, at.0, at.1, at.2);
        }
        let s = item_step(m, args, r.names, r.b, at.0)->Some_0;
        let x = ItemContext { args, names: r.names, m, i: at.0, s };
        assert(carry_members_exact(w, gi, r.k, r.b, x, init, cont)) by {
            lemma_bok_members(w, r.k, r.b, args, r.names, m, at.0, at.1, at.2);
        }
        lemma_carry_member(w, gi, r, x, init, cont, j);
    }
}

/// What the binding says of tensor `j` of the extended operand `o`: member `j` of the port is of
/// the window's step `j`, and past the port's members the item that the operand names has that
/// step. That item is one of the launch, and none behind the reader.
pub(crate) proof fn lemma_extended_member(
    w: EvaluationContext,
    gi: Input,
    r: UnitRun,
    x: ItemContext,
    o: Operand,
    j: int,
)
    requires
        extended_members_exact(w, gi, r.k, r.b, x, o),
    ensures
        o matches Operand::Extended { init, count, own, .. } && {
            let ws = window_steps(w.step_graph, x.s, gi.window);
            let had = member_count(x.m, x.args, r.k.inputs[init as int], x.i);
            let shown = member_id(x.m, x.args, x.names, r.b.inputs[init as int], x.i, j);
            match (
                carry_eval(x.m, x.args, r.k, init, count, x.i),
                carry_eval(x.m, x.args, r.k, init, own.last, x.i),
            ) {
                (Some(n), Some(last)) => {
                    let h = extended_item(last, own.every, n, j);
                    &&& 0 <= had <= n == ws.len()
                    &&& 0 <= j < had ==> shown == Some(ValueId { step: ws[j], node: gi.source })
                    &&& had <= j < n ==> 0 <= h <= x.i && item_step(x.m, x.args, x.names, r.b, h)
                        == Some(ws[j])
                },
                _ => false,
            }
        },
{
    reveal(extended_members_exact);
    let (init, own) = (o->Extended_init, o->own);
    let had = member_count(x.m, x.args, r.k.inputs[init as int], x.i);
    let n = carry_eval(x.m, x.args, r.k, init, o->count, x.i)->Some_0;
    let last = carry_eval(x.m, x.args, r.k, init, own.last, x.i)->Some_0;
    if had <= j < n {
        lemma_items_between(last, own.every, n, had, j);
    }
}

/// `takes_window` of an extended operand: the window's first steps are the port's members, and each
/// further one is the step of the item that the operand counts back to.
proof fn lemma_takes_extended(w: EvaluationContext, r: UnitRun, at: (int, int, int), j: int)
    requires
        binding_ok_opaque(w, r.k, r.b, r.ev.args, r.names, entry(r.ev)),
        0 <= at.0 < item_count(entry(r.ev), r.ev.args, r.k),
        0 <= at.1 < r.k.body.len(),
        0 <= at.2 < r.k.body[at.1].args.len(),
        r.k.body[at.1].args[at.2] is Extended,
    ensures
        takes_window(w, r, at, j),
{
    reveal(operand_follows);
    let (m, args) = (entry(r.ev), r.ev.args);
    let gi = input_at(w, r.b, at);
    let o = r.k.body[at.1].args[at.2];
    if let Operand::Extended { init, body, .. } = o {
        assert(init < r.k.inputs.len() && body < r.k.body.len() && body < at.1 && gi.source
            == r.b.body_nodes[body as int]) by {
            lemma_bok_operand(w, r.k, r.b, args, r.names, m, at.1, at.2);
            reveal(extended_follows);
        }
        assert(item_step(m, args, r.names, r.b, at.0) is Some) by {
            lemma_bok_members(w, r.k, r.b, args, r.names, m, at.0, at.1, at.2);
        }
        let s = item_step(m, args, r.names, r.b, at.0)->Some_0;
        let x = ItemContext { args, names: r.names, m, i: at.0, s };
        assert(extended_members_exact(w, gi, r.k, r.b, x, o)) by {
            lemma_bok_members(w, r.k, r.b, args, r.names, m, at.0, at.1, at.2);
        }
        lemma_extended_member(w, gi, r, x, o, j);
    }
}

/// `takes_window` of every operand. These lemmas alone know the kinds of operand.
proof fn lemma_takes(w: EvaluationContext, r: UnitRun, at: (int, int, int), j: int)
    requires
        binding_ok_opaque(w, r.k, r.b, r.ev.args, r.names, entry(r.ev)),
        0 <= at.0 < item_count(entry(r.ev), r.ev.args, r.k),
        0 <= at.1 < r.k.body.len(),
        0 <= at.2 < r.k.body[at.1].args.len(),
    ensures
        takes_window(w, r, at, j),
{
    match r.k.body[at.1].args[at.2] {
        Operand::Carry { .. } => lemma_takes_carry(w, r, at, j),
        Operand::Extended { .. } => lemma_takes_extended(w, r, at, j),
        Operand::Input(_) | Operand::Body(_) => lemma_takes_own(w, r, at, j),
    }
}

/// `takes_window` of an operand that takes from no other item: a port has the window, and a body
/// value of the same item is the step itself.
proof fn lemma_takes_own(w: EvaluationContext, r: UnitRun, at: (int, int, int), j: int)
    requires
        binding_ok_opaque(w, r.k, r.b, r.ev.args, r.names, entry(r.ev)),
        0 <= at.0 < item_count(entry(r.ev), r.ev.args, r.k),
        0 <= at.1 < r.k.body.len(),
        0 <= at.2 < r.k.body[at.1].args.len(),
        r.k.body[at.1].args[at.2] is Input || r.k.body[at.1].args[at.2] is Body,
    ensures
        takes_window(w, r, at, j),
{
    reveal(operand_follows);
    let (m, args) = (entry(r.ev), r.ev.args);
    lemma_bok_operand(w, r.k, r.b, args, r.names, m, at.1, at.2);
    lemma_bok_members(w, r.k, r.b, args, r.names, m, at.0, at.1, at.2);
    let s = item_step(m, args, r.names, r.b, at.0)->Some_0;
    let gi = input_at(w, r.b, at);
    if let Operand::Input(p) = r.k.body[at.1].args[at.2] {
        assert(0 <= j < window_steps(w.step_graph, s, gi.window).len() ==> member_id(
            m,
            args,
            r.names,
            r.b.inputs[p as int],
            at.0,
            j,
        ) is Some);
    } else {
        lemma_own_step(w.step_graph, s, gi.window);
    }
}

/// List `a` of a value's inputs: the graph input's source at the steps of its window.
proof fn lemma_input_list(g: OperatorGraph, d: StepGraph, id: ValueId, a: int)
    requires
        0 <= a < g.nodes[id.node].inputs.len(),
    ensures
        input_ids(g, d, id).len() == g.nodes[id.node].inputs.len(),
        input_ids(g, d, id)[a].len() == window_steps(
            d,
            id.step,
            g.nodes[id.node].inputs[a].window,
        ).len(),
        forall|j: int|
            0 <= j < input_ids(g, d, id)[a].len() ==> #[trigger] input_ids(g, d, id)[a][j] == (
            ValueId {
                step: window_steps(d, id.step, g.nodes[id.node].inputs[a].window)[j],
                node: g.nodes[id.node].inputs[a].source,
            }),
{
}

/// The window `0..1` is the step itself.
proof fn lemma_own_step(d: StepGraph, s: StepId, w: DepWindow)
    requires
        w.lo == 0 && w.hi == Some(1nat) && w.pick is Each,
    ensures
        window_steps(d, s, w).len() == 1 && window_steps(d, s, w)[0] == s,
{
    assert(ancestor(d, s, w.edge, 0) == Some(s));
}

/// The tensors of an operand are the inputs that the graph gives its node there: list `at.2` of the
/// value's inputs has as many values, and value `j` is tensor `j`.
proof fn lemma_ids_taken(w: EvaluationContext, r: UnitRun, at: (int, int, int), j: int)
    requires
        binding_ok_opaque(w, r.k, r.b, r.ev.args, r.names, entry(r.ev)),
        0 <= at.0 < item_count(entry(r.ev), r.ev.args, r.k),
        0 <= at.1 < r.k.body.len(),
        0 <= at.2 < r.k.body[at.1].args.len(),
    ensures
        body_value_id(entry(r.ev), r.ev.args, r.names, r.b, at.0, at.1) is Some,
        ({
            let ids = input_ids(
                w.operator_graph,
                w.step_graph,
                body_value_id(entry(r.ev), r.ev.args, r.names, r.b, at.0, at.1).unwrap(),
            );
            let o = r.k.body[at.1].args[at.2];
            let t = taken_at(r.k, r.ev.args, entry(r.ev), at.0, o, j);
            &&& ids.len() == r.k.body[at.1].args.len()
            &&& ids[at.2].len() == taken_count(r.k, r.ev.args, entry(r.ev), at.0, o)
            &&& 0 <= j < ids[at.2].len() ==> taken_before(r, at, t) && taken_id(r, at.0, t) == Some(
                ids[at.2][j],
            )
        }),
{
    lemma_takes(w, r, at, j);
    lemma_bok_body(w, r.k, r.b, r.ev.args, r.names, entry(r.ev), at.1);
    lemma_input_list(
        w.operator_graph,
        w.step_graph,
        body_value_id(entry(r.ev), r.ev.args, r.names, r.b, at.0, at.1)->Some_0,
        at.2,
    );
}

/// A view point's element coordinate is below its member's length.
pub proof fn lemma_port_elem_bound(m: Mem, args: Args, v: View, i: int, j: int, e: int, pt: Point)
    requires
        at_ije(m, args, v, i, j, e, pt),
        member_len_defined(args, v, i, j),
    ensures
        0 <= e < member_len(args, v, i, j),
{
    lemma_item_member_prefix(pt);
    assert(seq![pt[0], pt[1]] == seq![i, j]);
    lemma_linear_prefix(args, seq![i, j], pt, v.bounds[2]);
    assert(in_box(args, pt, v.rank, v.bounds));
    assert(eval_linear(args, pt, v.bounds[2]) is Some);
}

/// A zero point's member is a padding step, whose value is zero.
pub proof fn lemma_port_elem_zero(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    env0: Env,
    i: int,
    p: int,
    j: int,
    e: int,
    pt: Point,
)
    requires
        binding_ok_opaque(w, k, b, ev.args, names, entry(ev)),
        inputs_hold_opaque(w.codecs, entry(ev), ev.args, names, k, b, env0),
        known(w, env0),
        0 <= i < item_count(entry(ev), ev.args, k),
        0 <= p < k.inputs.len(),
        0 <= j < member_count(entry(ev), ev.args, k.inputs[p], i),
        at_ije(entry(ev), ev.args, k.inputs[p].view, i, j, e, pt),
        zero_at(entry(ev), ev.args, k.inputs[p], pt),
    ensures
        member_id(entry(ev), ev.args, names, b.inputs[p], i, j) is Some,
        0 <= e < ok_value(
            env0[member_id(entry(ev), ev.args, names, b.inputs[p], i, j).unwrap()],
        ).len(),
        ok_value(env0[member_id(entry(ev), ev.args, names, b.inputs[p], i, j).unwrap()])[e]
            == 0real,
{
    reveal(known);
    let (cx, m, args) = (w.codecs, entry(ev), ev.args);
    lemma_bok_cov_port(w, k, b, args, names, m, i, p, j);
    lemma_bok_len_defined(w, k, b, args, names, m, i, p, j);
    lemma_bok_in_elem(w, k, b, args, names, m, p);
    lemma_bok_pin_in(w, k, b, args, names, m, p, pt);
    lemma_target_member(m, args, names, b.inputs[p], pt);
    lemma_bok_zero_point(w, k, b, args, names, m, p, pt);
    lemma_ih_member(cx, m, args, names, k, b, env0, i, p, j);
    lemma_port_elem_bound(m, args, k.inputs[p].view, i, j, e, pt);
    let x = member_id(m, args, names, b.inputs[p], i, j).unwrap();
    assert(value_known(w, env0, x));
}

/// One element of a port member: at a point of `(i, j, e)` the view decodes the member value's
/// element `e`.
pub proof fn lemma_port_elem(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    env0: Env,
    i: int,
    p: int,
    j: int,
    e: int,
    pt: Point,
)
    requires
        binding_ok_opaque(w, k, b, ev.args, names, entry(ev)),
        inputs_hold_opaque(w.codecs, entry(ev), ev.args, names, k, b, env0),
        known(w, env0),
        0 <= i < item_count(entry(ev), ev.args, k),
        0 <= p < k.inputs.len(),
        0 <= j < member_count(entry(ev), ev.args, k.inputs[p], i),
        at_ije(entry(ev), ev.args, k.inputs[p].view, i, j, e, pt),
        env0[member_id(entry(ev), ev.args, names, b.inputs[p], i, j).unwrap()] is Ok,
    ensures
        member_id(entry(ev), ev.args, names, b.inputs[p], i, j) is Some,
        0 <= e < ok_value(
            env0[member_id(entry(ev), ev.args, names, b.inputs[p], i, j).unwrap()],
        ).len(),
        port_scalar(w.codecs, entry(ev), ev.args, k.inputs[p], pt) == Some(
            Scalar::Finite(
                ok_value(env0[member_id(entry(ev), ev.args, names, b.inputs[p], i, j).unwrap()])[e],
            ),
        ),
{
    reveal(known);
    let (cx, m, args) = (w.codecs, entry(ev), ev.args);
    lemma_bok_cov_port(w, k, b, args, names, m, i, p, j);
    lemma_bok_in_elem(w, k, b, args, names, m, p);
    lemma_bok_pin_in(w, k, b, args, names, m, p, pt);
    lemma_target_member(m, args, names, b.inputs[p], pt);
    if zero_at(m, args, k.inputs[p], pt) {
        lemma_port_elem_zero(w, k, b, ev, names, env0, i, p, j, e, pt);
    } else {
        lemma_ih_point(cx, m, args, names, k, b, env0, p, pt);
    }
}

/// A port member that decodes is its value in `env0` exactly, if that value is `Ok` (coverage ties
/// its length to the value's).
pub proof fn lemma_port_decode(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    env0: Env,
    i: int,
    p: int,
    j: int,
)
    requires
        binding_ok_opaque(w, k, b, ev.args, names, entry(ev)),
        inputs_hold_opaque(w.codecs, entry(ev), ev.args, names, k, b, env0),
        known(w, env0),
        0 <= i < item_count(entry(ev), ev.args, k),
        0 <= p < k.inputs.len(),
        0 <= j < member_count(entry(ev), ev.args, k.inputs[p], i),
        member_tensor(w.codecs, entry(ev), ev.args, k.inputs[p], i, j) is Some,
    ensures
        member_id(entry(ev), ev.args, names, b.inputs[p], i, j) is Some,
        env0.contains_key(member_id(entry(ev), ev.args, names, b.inputs[p], i, j).unwrap()),
        env0[member_id(entry(ev), ev.args, names, b.inputs[p], i, j).unwrap()] is Ok ==> ok_value(
            env0[member_id(entry(ev), ev.args, names, b.inputs[p], i, j).unwrap()],
        ) == member_tensor(w.codecs, entry(ev), ev.args, k.inputs[p], i, j).unwrap(),
{
    reveal(known);
    let (cx, m, args) = (w.codecs, entry(ev), ev.args);
    let v = k.inputs[p].view;
    lemma_bok_cov_port(w, k, b, args, names, m, i, p, j);
    lemma_ih_member(cx, m, args, names, k, b, env0, i, p, j);
    let x = member_id(m, args, names, b.inputs[p], i, j).unwrap();
    if env0[x] is Ok {
        let tt = ok_value(env0[x]);
        assert(value_known(w, env0, x));
        let mt = member_tensor(cx, m, args, k.inputs[p], i, j).unwrap();
        let ne = member_len(args, v, i, j);
        assert forall|e: int| 0 <= e < ne implies tt[e] == #[trigger] mt[e] by {
            assert(elem_at(cx, m, args, k.inputs[p], i, j, e) matches Some(Scalar::Finite(_)));
            lemma_bok_ordered(w, k, b, args, names, m, p);
            lemma_elem_point(m, args, v, i, j, e);
            let pt = elem_point(m, args, v, i, j, e).unwrap();
            lemma_port_elem(w, k, b, ev, names, env0, i, p, j, e, pt);
        }
        assert(tt =~= mt);
    }
}

/// A port member whose value is `Ok` decodes (every element has a point, and every point stores the
/// value).
pub proof fn lemma_port_pointed(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    env0: Env,
    i: int,
    p: int,
    j: int,
)
    requires
        binding_ok_opaque(w, k, b, ev.args, names, entry(ev)),
        inputs_hold_opaque(w.codecs, entry(ev), ev.args, names, k, b, env0),
        known(w, env0),
        0 <= i < item_count(entry(ev), ev.args, k),
        0 <= p < k.inputs.len(),
        0 <= j < member_count(entry(ev), ev.args, k.inputs[p], i),
        member_id(entry(ev), ev.args, names, b.inputs[p], i, j) is Some,
        env0[member_id(entry(ev), ev.args, names, b.inputs[p], i, j).unwrap()] is Ok,
    ensures
        member_tensor(w.codecs, entry(ev), ev.args, k.inputs[p], i, j) is Some,
{
    reveal(known);
    let (cx, m, args) = (w.codecs, entry(ev), ev.args);
    let v = k.inputs[p].view;
    lemma_bok_cov_port(w, k, b, args, names, m, i, p, j);
    lemma_ih_member(cx, m, args, names, k, b, env0, i, p, j);
    let x = member_id(m, args, names, b.inputs[p], i, j).unwrap();
    assert(value_known(w, env0, x));
    let ne = member_len(args, v, i, j);
    assert forall|e: int| 0 <= e < ne implies (#[trigger] elem_at(
        cx,
        m,
        args,
        k.inputs[p],
        i,
        j,
        e,
    )) matches Some(Scalar::Finite(_)) by {
        lemma_bok_port_point(w, k, b, args, names, m, i, p, j, e);
        lemma_bok_ordered(w, k, b, args, names, m, p);
        lemma_elem_point(m, args, v, i, j, e);
        let pt = elem_point(m, args, v, i, j, e).unwrap();
        lemma_port_elem(w, k, b, ev, names, env0, i, p, j, e, pt);
    }
}

// ---------------------------------------------------------------- a new value is locally valid
/// The tensors that the contract's relation is judged on for operand `a`, one by one, by where each
/// is taken from.
proof fn lemma_operand_tensors(
    w: EvaluationContext,
    r: UnitRun,
    ins: Seq<Seq<Tensor>>,
    at: (int, int, int),
)
    requires
        binding_ok_opaque(w, r.k, r.b, r.ev.args, r.names, entry(r.ev)),
        0 <= at.0 < item_count(entry(r.ev), r.ev.args, r.k),
        0 <= at.1 < r.k.body.len(),
        0 <= at.2 < r.k.body[at.1].args.len(),
        item_inputs(w.codecs, entry(r.ev), r.ev.args, r.k, at.0) == Some(ins),
    ensures
        ({
            let o = r.k.body[at.1].args[at.2];
            let ts = operand_vals(r.k, r.ev, ins, at.0, o);
            &&& ts.len() == taken_count(r.k, r.ev.args, entry(r.ev), at.0, o)
            &&& forall|j: int|
                0 <= j < ts.len() ==> #[trigger] ts[j] == (match taken_at(
                    r.k,
                    r.ev.args,
                    entry(r.ev),
                    at.0,
                    o,
                    j,
                ) {
                    TakenFrom::Value(h, c) => r.ev.body_values[(h, c as int)],
                    TakenFrom::Member(p, q) => ins[p as int][q],
                })
        }),
{
    reveal(operand_follows);
    let (m, args) = (entry(r.ev), r.ev.args);
    let o = r.k.body[at.1].args[at.2];
    lemma_bok_operand(w, r.k, r.b, args, r.names, m, at.1, at.2);
    match o {
        Operand::Input(p) => {
            assert(port_tensors(w.codecs, m, args, r.k.inputs[p as int], at.0) is Some);
        },
        Operand::Body(_) => {},
        Operand::Carry { init, .. } => {
            reveal(carry_follows);
            assert(port_tensors(w.codecs, m, args, r.k.inputs[init as int], at.0) is Some);
        },
        Operand::Extended { init, .. } => {
            reveal(extended_follows);
            assert(port_tensors(w.codecs, m, args, r.k.inputs[init as int], at.0) is Some);
        },
    }
    lemma_operand_taken(r.k, r.ev, ins, at.0, o);
}

/// For an unfaulted body value, tensor `j` of operand `at.2` is `Ok` in the extension, and unless
/// the item is a named miss it is the number that the contract's relation was judged on.
proof fn lemma_tensor_ok(
    named: bool,
    w: EvaluationContext,
    u: Unit,
    r: UnitRun,
    at: (int, int, int),
    j: int,
)
    requires
        r.sem == sem_of(w) && r.b == u.binding,
        binding_ok_opaque(w, r.k, r.b, r.ev.args, r.names, entry(r.ev)),
        0 <= at.0 < item_count(entry(r.ev), r.ev.args, r.k),
        0 <= at.1 < r.k.body.len(),
        0 <= at.2 < r.k.body[at.1].args.len(),
        inputs_hold_opaque(w.codecs, entry(r.ev), r.ev.args, r.names, r.k, r.b, r.env),
        known(w, r.env),
        fresh(r.env, r.k, r.b, r.ev, r.names),
        !body_out_at(named, r, at.0, at.1),
        item_inputs(w.codecs, entry(r.ev), r.ev.args, r.k, at.0) is Some,
        0 <= j < taken_count(r.k, r.ev.args, entry(r.ev), at.0, r.k.body[at.1].args[at.2]),
    ensures
        ({
            let id = input_ids(
                w.operator_graph,
                w.step_graph,
                body_value_id(entry(r.ev), r.ev.args, r.names, r.b, at.0, at.1).unwrap(),
            )[at.2][j];
            let env1 = extend_at(named, w, u, r.k, r.ev, r.names, r.env);
            let ins = item_inputs(w.codecs, entry(r.ev), r.ev.args, r.k, at.0).unwrap();
            &&& env1.contains_key(id)
            &&& env1[id] is Ok
            &&& !is_named_miss(named, r.sem, r.k, r.ev, at.0) ==> ok_value(env1[id]) == (
            match taken_at(r.k, r.ev.args, entry(r.ev), at.0, r.k.body[at.1].args[at.2], j) {
                TakenFrom::Value(h, c) => r.ev.body_values[(h, c as int)],
                TakenFrom::Member(p, q) => ins[p as int][q],
            })
        }),
{
    let UnitRun { sem, k, b, ev, names, env } = r;
    let (cx, m, args, i) = (w.codecs, entry(ev), ev.args, at.0);
    let o = k.body[at.1].args[at.2];
    lemma_unfaulted(named, r, i, at.1, at.2, j);
    lemma_ids_taken(w, r, at, j);
    match taken_at(k, args, m, i, o, j) {
        TakenFrom::Value(h, c) => {
            lemma_extend_at(named, w, u, k, ev, names, env, h, c as int);
            if h != i {
                lemma_not_carried(sem, k, ev, i, (at.1, at.2), j, (h, c));
            }
        },
        TakenFrom::Member(p, q) => {
            lemma_submap(named, w, u, k, ev, names, env);
            lemma_ih_member(cx, m, args, names, k, b, env, i, p as int, q);
            assert(port_tensors(cx, m, args, k.inputs[p as int], i) is Some);
            assert(member_tensor(cx, m, args, k.inputs[p as int], i, q) is Some);
            lemma_port_decode(w, k, b, ev, names, env, i, p as int, q);
        },
    }
}

/// For an unfaulted body value, operand `a`'s inputs are `Ok` in the extension. Unless the item is
/// a named miss, they are exactly the tensors the contract's relation was judged on.
pub proof fn lemma_operand_ok(
    named: bool,
    w: EvaluationContext,
    u: Unit,
    k: KernelContract,
    ev: UnitEvent,
    names: Names,
    env0: Env,
    i: int,
    bi: int,
    a: int,
)
    requires
        binding_ok_opaque(w, k, u.binding, ev.args, names, entry(ev)),
        inputs_hold_opaque(w.codecs, entry(ev), ev.args, names, k, u.binding, env0),
        known(w, env0),
        fresh(env0, k, u.binding, ev, names),
        0 <= i < item_count(entry(ev), ev.args, k),
        0 <= bi < k.body.len(),
        0 <= a < k.body[bi].args.len(),
        !body_out_at(
            named,
            UnitRun { sem: sem_of(w), k, b: u.binding, ev, names, env: env0 },
            i,
            bi,
        ),
        item_inputs(w.codecs, entry(ev), ev.args, k, i) is Some,
    ensures
        ({
            let ids = input_ids(
                w.operator_graph,
                w.step_graph,
                body_value_id(entry(ev), ev.args, names, u.binding, i, bi).unwrap(),
            );
            let env1 = extend_at(named, w, u, k, ev, names, env0);
            &&& forall|j: int|
                0 <= j < ids[a].len() ==> env1.contains_key(#[trigger] ids[a][j])
                    && env1[ids[a][j]] is Ok
            &&& !is_named_miss(named, sem_of(w), k, ev, i) ==> ok_values(env1, ids)[a] =~= body_ins(
                k,
                ev,
                item_inputs(w.codecs, entry(ev), ev.args, k, i).unwrap(),
                i,
                bi,
            )[a]
        }),
{
    let (cx, m, args, b) = (w.codecs, entry(ev), ev.args, u.binding);
    let env1 = extend_at(named, w, u, k, ev, names, env0);
    let ins = item_inputs(cx, m, args, k, i).unwrap();
    let ids = input_ids(
        w.operator_graph,
        w.step_graph,
        body_value_id(m, args, names, b, i, bi).unwrap(),
    );
    let r = UnitRun { sem: sem_of(w), k, b, ev, names, env: env0 };
    let at = (i, bi, a);
    let ts = operand_vals(k, ev, ins, i, k.body[bi].args[a]);
    assert(body_ins(k, ev, ins, i, bi)[a] == ts);
    lemma_ids_taken(w, r, at, 0);
    lemma_operand_tensors(w, r, ins, at);
    assert forall|j: int| 0 <= j < ids[a].len() implies env1.contains_key(#[trigger] ids[a][j])
        && env1[ids[a][j]] is Ok && (!is_named_miss(named, r.sem, k, ev, i) ==> ok_value(
        env1[ids[a][j]],
    ) == ts[j]) by {
        lemma_tensor_ok(named, w, u, r, at, j);
    }
}

/// A new value that is `Fault` may be one: its item leaves no number, so `mk.faults` holds the
/// value, or one of its inputs is a `Fault`.
pub proof fn lemma_new_fault(
    named: bool,
    w: EvaluationContext,
    u: Unit,
    k: KernelContract,
    ev: UnitEvent,
    names: Names,
    mk: Marks,
    env0: Env,
    i: int,
    bi: int,
)
    requires
        binding_ok_opaque(w, k, u.binding, ev.args, names, entry(ev)),
        fresh(env0, k, u.binding, ev, names),
        has_marks(named, sem_of(w), k, u.binding, ev, names, mk),
        0 <= i < item_count(entry(ev), ev.args, k),
        0 <= bi < k.body.len(),
        body_out_at(
            named,
            UnitRun { sem: sem_of(w), k, b: u.binding, ev, names, env: env0 },
            i,
            bi,
        ),
    ensures
        all_ok(
            extend_at(named, w, u, k, ev, names, env0),
            input_ids(
                w.operator_graph,
                w.step_graph,
                body_value_id(entry(ev), ev.args, names, u.binding, i, bi).unwrap(),
            ),
        ) ==> mk.faults.contains(
            body_value_id(entry(ev), ev.args, names, u.binding, i, bi).unwrap(),
        ),
{
    reveal(unit_taint);
    reveal(unit_lost);
    let (cx, m, args, b) = (w.codecs, entry(ev), ev.args, u.binding);
    let sem = sem_of(w);
    let env1 = extend_at(named, w, u, k, ev, names, env0);
    lemma_bok_inst(w, k, b, args, names, m, i, bi);
    lemma_submap(named, w, u, k, ev, names, env0);
    let id = body_value_id(m, args, names, b, i, bi).unwrap();
    let ids = input_ids(w.operator_graph, w.step_graph, id);
    let r = UnitRun { sem, k, b, ev, names, env: env0 };
    lemma_body_out_at(named, r, i, bi);
    if item_out(named, sem, k, ev, i) {
        let ib0 = (i, bi);
        assert(body_value_id(m, args, names, b, ib0.0, ib0.1) == Some(id));
        if named {
            assert(unit_lost(sem, k, b, ev, names).contains(id));
        } else {
            assert(unit_taint(sem, k, b, ev, names).contains(id));
        }
    } else if all_ok(env1, ids) {
        let a = choose|a: int|
            0 <= a < k.body[bi].args.len() && operand_out(
                named,
                r,
                i,
                bi,
                #[trigger] k.body[bi].args[a],
            );
        let o = k.body[bi].args[a];
        lemma_operand_out_at(named, r, i, bi, o);
        let j = choose|j: int|
            0 <= j < taken_count(k, args, m, i, o) && taken_out(
                named,
                r,
                i,
                bi,
                #[trigger] taken_at(r.k, r.ev.args, entry(r.ev), i, o, j),
            );
        lemma_taken_out(named, r, i, bi, taken_at(r.k, r.ev.args, entry(r.ev), i, o, j));
        lemma_ids_taken(w, r, (i, bi, a), j);
        if let TakenFrom::Value(h, c) = taken_at(k, args, m, i, o, j) {
            lemma_extend_at(named, w, u, k, ev, names, env0, h, c as int);
        }
        assert(env1[ids[a][j]] is Fault);
    }
}

/// Every input of a new value is in the extension (port members are in `env0`; earlier body values
/// are defined).
pub proof fn lemma_new_inputs_in(
    named: bool,
    w: EvaluationContext,
    u: Unit,
    k: KernelContract,
    ev: UnitEvent,
    names: Names,
    env0: Env,
    i: int,
    bi: int,
)
    requires
        binding_ok_opaque(w, k, u.binding, ev.args, names, entry(ev)),
        inputs_hold_opaque(w.codecs, entry(ev), ev.args, names, k, u.binding, env0),
        fresh(env0, k, u.binding, ev, names),
        0 <= i < item_count(entry(ev), ev.args, k),
        0 <= bi < k.body.len(),
    ensures
        ({
            let ids = input_ids(
                w.operator_graph,
                w.step_graph,
                body_value_id(entry(ev), ev.args, names, u.binding, i, bi).unwrap(),
            );
            forall|a: int, j: int|
                0 <= a < ids.len() && 0 <= j < ids[a].len() ==> extend_at(
                    named,
                    w,
                    u,
                    k,
                    ev,
                    names,
                    env0,
                ).contains_key(#[trigger] ids[a][j])
        }),
{
    let (cx, m, args, b) = (w.codecs, entry(ev), ev.args, u.binding);
    let env1 = extend_at(named, w, u, k, ev, names, env0);
    let r = UnitRun { sem: sem_of(w), k, b, ev, names, env: env0 };
    lemma_submap(named, w, u, k, ev, names, env0);
    lemma_bok_inst(w, k, b, args, names, m, i, bi);
    lemma_bok_body(w, k, b, args, names, m, bi);
    let id = body_value_id(m, args, names, b, i, bi).unwrap();
    let ids = input_ids(w.operator_graph, w.step_graph, id);
    assert(ids.len() == k.body[bi].args.len());
    assert forall|a: int, j: int|
        0 <= a < ids.len() && 0 <= j < ids[a].len() implies env1.contains_key(
        #[trigger] ids[a][j],
    ) by {
        lemma_ids_taken(w, r, (i, bi, a), j);
        match taken_at(k, args, m, i, k.body[bi].args[a], j) {
            TakenFrom::Value(h, c) => {
                lemma_extend_at(named, w, u, k, ev, names, env0, h, c as int);
            },
            TakenFrom::Member(p, q) => {
                lemma_ih_member(cx, m, args, names, k, b, env0, i, p as int, q);
            },
        }
    }
}

// ---------------------------------------------------------------- copies of one input agree
/// Element `e` of an `Ok` port member decodes to the value's element, whichever point `elem_at`
/// picks.
proof fn lemma_member_elem(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    env: Env,
    i: int,
    p: int,
    j: int,
    e: int,
)
    requires
        binding_ok_opaque(w, k, b, ev.args, names, entry(ev)),
        inputs_hold_opaque(w.codecs, entry(ev), ev.args, names, k, b, env),
        known(w, env),
        0 <= i < item_count(entry(ev), ev.args, k),
        0 <= p < k.inputs.len(),
        0 <= j < member_count(entry(ev), ev.args, k.inputs[p], i),
        0 <= e < member_len(ev.args, k.inputs[p].view, i, j),
        env[member_id(entry(ev), ev.args, names, b.inputs[p], i, j).unwrap()] is Ok,
    ensures
        elem_at(w.codecs, entry(ev), ev.args, k.inputs[p], i, j, e) == Some(
            Scalar::Finite(
                ok_value(env[member_id(entry(ev), ev.args, names, b.inputs[p], i, j).unwrap()])[e],
            ),
        ),
{
    reveal(known);
    let (m, args, v) = (entry(ev), ev.args, k.inputs[p].view);
    lemma_bok_port_point(w, k, b, args, names, m, i, p, j, e);
    lemma_bok_ordered(w, k, b, args, names, m, p);
    lemma_elem_point(m, args, v, i, j, e);
    let pt = elem_point(m, args, v, i, j, e).unwrap();
    lemma_port_elem(w, k, b, ev, names, env, i, p, j, e, pt);
}

/// An `Ok` port member's tensor: as long as the value, element by element the value.
proof fn lemma_member_value(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    env: Env,
    i: int,
    p: int,
    j: int,
)
    requires
        binding_ok_opaque(w, k, b, ev.args, names, entry(ev)),
        inputs_hold_opaque(w.codecs, entry(ev), ev.args, names, k, b, env),
        known(w, env),
        0 <= i < item_count(entry(ev), ev.args, k),
        0 <= p < k.inputs.len(),
        0 <= j < member_count(entry(ev), ev.args, k.inputs[p], i),
        member_id(entry(ev), ev.args, names, b.inputs[p], i, j) is Some,
        env[member_id(entry(ev), ev.args, names, b.inputs[p], i, j).unwrap()] is Ok,
    ensures
        ({
            let id = member_id(entry(ev), ev.args, names, b.inputs[p], i, j).unwrap();
            member_tensor(w.codecs, entry(ev), ev.args, k.inputs[p], i, j) == Some(
                Seq::new((w.operator_graph.lens)(id), |e: int| ok_value(env[id])[e]),
            )
        }),
{
    reveal(known);
    let (cx, m, args, pp) = (w.codecs, entry(ev), ev.args, k.inputs[p]);
    let id = member_id(m, args, names, b.inputs[p], i, j).unwrap();
    let n = (w.operator_graph.lens)(id);
    lemma_bok_cov_port(w, k, b, args, names, m, i, p, j);
    assert forall|e: int| 0 <= e < n implies #[trigger] elem_at(cx, m, args, pp, i, j, e) == Some(
        Scalar::Finite(ok_value(env[id])[e]),
    ) by {
        lemma_member_elem(w, k, b, ev, names, env, i, p, j, e);
    }
    assert(Seq::new(n, |e: int| finite_val(elem_at(cx, m, args, pp, i, j, e))) =~= Seq::new(
        n,
        |e: int| ok_value(env[id])[e],
    ));
}

/// Port `q`'s members of item `i` are `Ok` when none is a `Fault`.
proof fn lemma_no_fault_ok(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    env: Env,
    i: int,
    q: int,
    j: int,
)
    requires
        inputs_hold_opaque(w.codecs, entry(ev), ev.args, names, k, b, env),
        0 <= i < item_count(entry(ev), ev.args, k),
        0 <= q < k.inputs.len(),
        !input_has_fault(entry(ev), ev.args, names, k, b, env, i, q),
        0 <= j < member_count(entry(ev), ev.args, k.inputs[q], i),
    ensures
        member_id(entry(ev), ev.args, names, b.inputs[q], i, j) is Some,
        env[member_id(entry(ev), ev.args, names, b.inputs[q], i, j).unwrap()] is Ok,
{
    lemma_ih_member(w.codecs, entry(ev), ev.args, names, k, b, env, i, q, j);
}

/// A port none of whose members is a `Fault` has none.
proof fn lemma_no_member_fault(r: UnitRun, i: int, p: int)
    requires
        forall|j: int|
            0 <= j < member_count(entry(r.ev), r.ev.args, r.k.inputs[p], i) ==> !(
            #[trigger] member_has_fault(r, i, p, j)),
    ensures
        !input_has_fault(entry(r.ev), r.ev.args, r.names, r.k, r.b, r.env, i, p),
{
    if input_has_fault(entry(r.ev), r.ev.args, r.names, r.k, r.b, r.env, i, p) {
        let j = choose|j: int|
            #![trigger member_id(entry(r.ev), r.ev.args, r.names, r.b.inputs[p], i, j)]
            0 <= j < member_count(entry(r.ev), r.ev.args, r.k.inputs[p], i) && (match member_id(
                entry(r.ev),
                r.ev.args,
                r.names,
                r.b.inputs[p],
                i,
                j,
            ) {
                Some(id) => r.env.contains_key(id) && r.env[id] is Fault,
                None => false,
            });
        assert(member_has_fault(r, i, p, j));
    }
}

/// A body node that is not a fault rests on ports that are none: a fault passes along the operands,
/// node by node.
proof fn lemma_rests_ok(
    named: bool,
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    env: Env,
    i: int,
    bi: int,
    q: nat,
)
    requires
        0 <= bi < k.body.len(),
        !body_out_at(named, UnitRun { sem: sem_of(w), k, b, ev, names, env }, i, bi),
        body_reads(k, bi, q),
    ensures
        !input_has_fault(entry(ev), ev.args, names, k, b, env, i, q as int),
    decreases bi,
{
    let a = choose|a: int|
        0 <= a < k.body[bi].args.len() && match #[trigger] k.body[bi].args[a] {
            Operand::Input(p) => p == q,
            Operand::Body(c) => c < bi && body_reads(k, c as int, q),
            Operand::Carry { .. } => false,
            Operand::Extended { init, .. } => init == q,
        };
    let r = UnitRun { sem: sem_of(w), k, b, ev, names, env };
    let o = k.body[bi].args[a];
    if let Operand::Body(c) = o {
        assert(taken_at(k, ev.args, entry(ev), i, o, 0) == TakenFrom::Value(i, c));
        lemma_unfaulted(named, r, i, bi, a, 0);
        lemma_rests_ok(named, w, k, b, ev, names, env, i, c as int, q);
    } else {
        assert forall|j: int|
            0 <= j < member_count(entry(ev), ev.args, k.inputs[q as int], i) implies !(
        #[trigger] member_has_fault(r, i, q as int, j)) by {
            assert(taken_at(k, ev.args, entry(ev), i, o, j) == TakenFrom::Member(q, j));
            lemma_unfaulted(named, r, i, bi, a, j);
        }
        lemma_no_member_fault(r, i, q as int);
    }
}

/// A leaf's value is never a fault, whether a node reads it or not (`node_ok`: `Ok` of the weight
/// or of what the client sent, or of zeros at a padding step; a readable miss is a computed value's
/// alone).
proof fn lemma_leaf_no_fault(w: EvaluationContext, r: UnitRun, i: int, q: int)
    requires
        known(w, r.env),
        names_leaf(w.operator_graph.nodes, w.operator_graph.kinds, r.b.inputs[q]),
    ensures
        !input_has_fault(entry(r.ev), r.ev.args, r.names, r.k, r.b, r.env, i, q),
{
    reveal(known);
    let UnitRun { k, b, ev, names, env, .. } = r;
    let (m, args) = (entry(ev), ev.args);
    if input_has_fault(m, args, names, k, b, env, i, q) {
        let j = choose|j: int|
            #![trigger member_id(m, args, names, b.inputs[q], i, j)]
            0 <= j < member_count(m, args, k.inputs[q], i) && (match member_id(
                m,
                args,
                names,
                b.inputs[q],
                i,
                j,
            ) {
                Some(id) => env.contains_key(id) && env[id] is Fault,
                None => false,
            });
        let id = member_id(m, args, names, b.inputs[q], i, j).unwrap();
        assert(id.node == b.inputs[q].node);
        assert(value_known(w, env, id));
    }
}

/// Mirror port `p` agrees with the port it copies when the item has a body value that is not a
/// `Fault`: then no value of the copied port is one (a leaf's never is, `lemma_leaf_no_fault`),
/// and both ports store the same values.
proof fn lemma_mirror_agrees(
    named: bool,
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    env: Env,
    i: int,
    p: int,
    bi: int,
)
    requires
        binding_ok_opaque(w, k, b, ev.args, names, entry(ev)),
        inputs_hold_opaque(w.codecs, entry(ev), ev.args, names, k, b, env),
        known(w, env),
        0 <= i < item_count(entry(ev), ev.args, k),
        0 <= p < k.inputs.len(),
        0 <= bi < k.body.len(),
        !body_out_at(named, UnitRun { sem: sem_of(w), k, b, ev, names, env }, i, bi),
    ensures
        mirror_agrees(w.codecs, k, ev, i, p),
{
    reveal(known);
    let (cx, m, args) = (w.codecs, entry(ev), ev.args);
    if k.inputs[p].mirror is Some {
        let q = k.inputs[p].mirror.unwrap() as int;
        lemma_bok_mirror(w, k, b, args, names, m, p, bi);
        if body_reads(k, bi, q as nat) {
            lemma_rests_ok(named, w, k, b, ev, names, env, i, bi, q as nat);
        } else {
            lemma_leaf_no_fault(w, UnitRun { sem: sem_of(w), k, b, ev, names, env }, i, q);
        }
        assert forall|j: int|
            0 <= j < member_count(m, args, k.inputs[p], i) implies #[trigger] member_tensor(
            cx,
            m,
            args,
            k.inputs[p],
            i,
            j,
        ) == member_tensor(cx, m, args, k.inputs[q], i, j) by {
            lemma_no_fault_ok(w, k, b, ev, names, env, i, q, j);
            lemma_member_value(w, k, b, ev, names, env, i, p, j);
            lemma_member_value(w, k, b, ev, names, env, i, q, j);
        }
        lemma_same_port_tensors(cx, m, args, k.inputs[p], k.inputs[q], i);
    }
}

/// **The copies of one input agree** for an item with a body value that is not a `Fault`.
pub proof fn lemma_item_agrees(
    named: bool,
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    env: Env,
    i: int,
    bi: int,
)
    requires
        binding_ok_opaque(w, k, b, ev.args, names, entry(ev)),
        inputs_hold_opaque(w.codecs, entry(ev), ev.args, names, k, b, env),
        known(w, env),
        0 <= i < item_count(entry(ev), ev.args, k),
        0 <= bi < k.body.len(),
        !body_out_at(named, UnitRun { sem: sem_of(w), k, b, ev, names, env }, i, bi),
    ensures
        mirrors_agree(w.codecs, k, ev, i),
{
    reveal(known);
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] mirror_agrees(
        w.codecs,
        k,
        ev,
        i,
        p,
    ) by {
        lemma_mirror_agrees(named, w, k, b, ev, names, env, i, p, bi);
    }
}

/// Two ports with equal member counts and equal member tensors have equal port tensors.
proof fn lemma_same_port_tensors(cx: CodecEnv, m: Mem, args: Args, p: Port, q: Port, i: int)
    requires
        member_count(m, args, p, i) == member_count(m, args, q, i),
        forall|j: int|
            0 <= j < member_count(m, args, p, i) ==> #[trigger] member_tensor(cx, m, args, p, i, j)
                == member_tensor(cx, m, args, q, i, j),
    ensures
        port_tensors(cx, m, args, p, i) == port_tensors(cx, m, args, q, i),
{
    let n = member_count(m, args, p, i);
    if n >= 0 {
        assert forall|j: int| 0 <= j < n implies (#[trigger] member_tensor(cx, m, args, q, i, j))
            == member_tensor(cx, m, args, p, i, j) by {
            assert(member_tensor(cx, m, args, p, i, j) == member_tensor(cx, m, args, q, i, j));
        }
        assert(Seq::new(n as nat, |j: int| member_tensor(cx, m, args, p, i, j).unwrap())
            =~= Seq::new(n as nat, |j: int| member_tensor(cx, m, args, q, i, j).unwrap()));
    }
}

/// An unfaulted new value: its inputs are all `Ok`, it has its value length, and the relation holds
/// on them unless the item is a named miss.
pub proof fn lemma_new_ok_value(
    named: bool,
    w: EvaluationContext,
    u: Unit,
    k: KernelContract,
    ev: UnitEvent,
    names: Names,
    env0: Env,
    i: int,
    bi: int,
)
    requires
        binding_ok_opaque(w, k, u.binding, ev.args, names, entry(ev)),
        frame_met_opaque(k, sem_of(w), ev),
        all_int_pre(k, ev),
        known(w, env0),
        inputs_hold_opaque(w.codecs, entry(ev), ev.args, names, k, u.binding, env0),
        fresh(env0, k, u.binding, ev, names),
        0 <= i < item_count(entry(ev), ev.args, k),
        0 <= bi < k.body.len(),
        !body_out_at(
            named,
            UnitRun { sem: sem_of(w), k, b: u.binding, ev, names, env: env0 },
            i,
            bi,
        ),
    ensures
        ({
            let id = body_value_id(entry(ev), ev.args, names, u.binding, i, bi).unwrap();
            let ids = input_ids(w.operator_graph, w.step_graph, id);
            let env1 = extend_at(named, w, u, k, ev, names, env0);
            let t = value_at(named, sem_of(w), k, ev, i, bi);
            &&& all_ok(env1, ids)
            &&& !is_named_miss(named, sem_of(w), k, ev, i) ==> (w.policy.rel)(
                w.operator_graph.nodes[id.node].op,
                ok_values(env1, ids),
                t,
            )
            &&& t.len() == (w.operator_graph.lens)(id)
        }),
{
    reveal(known);
    let (cx, m, args, b) = (w.codecs, entry(ev), ev.args, u.binding);
    let env1 = extend_at(named, w, u, k, ev, names, env0);
    lemma_bok_inst(w, k, b, args, names, m, i, bi);
    lemma_bok_body(w, k, b, args, names, m, bi);
    let id = body_value_id(m, args, names, b, i, bi).unwrap();
    let ids = input_ids(w.operator_graph, w.step_graph, id);
    assert(ids.len() == k.body[bi].args.len());
    lemma_body_out_at(named, UnitRun { sem: sem_of(w), k, b, ev, names, env: env0 }, i, bi);
    lemma_item_agrees(named, w, k, b, ev, names, env0, i, bi);
    let missed = is_named_miss(named, sem_of(w), k, ev, i);
    lemma_leaves_numbers(named, sem_of(w), k, ev, i);
    let ins = item_inputs(cx, m, args, k, i).unwrap();
    lemma_bok_body_len(w, k, b, args, names, m, i, bi);
    if missed {
        reveal(stored_value);
    } else {
        assert(ev.body_values.contains_key((i, bi)));
    }
    assert forall|a: int| 0 <= a < ids.len() implies (missed || (#[trigger] ok_values(env1, ids)[a])
        =~= body_ins(k, ev, ins, i, bi)[a]) by {
        lemma_operand_ok(named, w, u, k, ev, names, env0, i, bi, a);
    }
    assert forall|a: int, j: int| 0 <= a < ids.len() && 0 <= j < ids[a].len() implies (
    #[trigger] env1[ids[a][j]]) is Ok by {
        lemma_operand_ok(named, w, u, k, ev, names, env0, i, bi, a);
    }
    if !missed {
        assert(ok_values(env1, ids) =~= body_ins(k, ev, ins, i, bi));
    }
}

/// A new value (item `i`, body node `bi`) is locally valid in the extension.
pub proof fn lemma_new_node_ok(
    named: bool,
    w: EvaluationContext,
    u: Unit,
    k: KernelContract,
    ev: UnitEvent,
    names: Names,
    mk: Marks,
    env0: Env,
    i: int,
    bi: int,
)
    requires
        binding_ok_opaque(w, k, u.binding, ev.args, names, entry(ev)),
        frame_met_opaque(k, sem_of(w), ev),
        all_int_pre(k, ev),
        known(w, env0),
        inputs_hold_opaque(w.codecs, entry(ev), ev.args, names, k, u.binding, env0),
        fresh(env0, k, u.binding, ev, names),
        has_marks(named, sem_of(w), k, u.binding, ev, names, mk),
        0 <= i < item_count(entry(ev), ev.args, k),
        0 <= bi < k.body.len(),
    ensures
        node_ok_named(
            w,
            mk,
            extend_at(named, w, u, k, ev, names, env0),
            body_value_id(entry(ev), ev.args, names, u.binding, i, bi).unwrap(),
        ),
{
    reveal(has_a_number);
    let (cx, m, args, b) = (w.codecs, entry(ev), ev.args, u.binding);
    let sem = sem_of(w);
    lemma_extend_at(named, w, u, k, ev, names, env0, i, bi);
    lemma_bok_inst(w, k, b, args, names, m, i, bi);
    lemma_bok_body(w, k, b, args, names, m, bi);
    lemma_new_inputs_in(named, w, u, k, ev, names, env0, i, bi);
    if body_out_at(named, UnitRun { sem, k, b, ev, names, env: env0 }, i, bi) {
        lemma_new_fault(named, w, u, k, ev, names, mk, env0, i, bi);
    } else {
        lemma_new_ok_value(named, w, u, k, ev, names, env0, i, bi);
        if is_named_miss(named, sem, k, ev, i) {
            reveal(unit_readable_misses);
            let ib0 = (i, bi);
            let id = body_value_id(m, args, names, b, i, bi).unwrap();
            assert(body_value_id(m, args, names, b, ib0.0, ib0.1) == Some(id));
            assert(unit_readable_misses(sem, k, b, ev, names).contains(id));
        }
    }
}

// ---------------------------------------------------------------- a readable miss
/// Item `i` is a readable miss, and the switch names those.
// verus-lint: allow(no-new-open-spec-theorems): a name for one case of the switch
pub open spec fn is_named_miss(
    named: bool,
    sem: Sem,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
) -> bool {
    named && item_readable_miss(sem, k, ev, i)
}

/// An item that leaves numbers decoded its inputs, and it is a named miss or right.
pub proof fn lemma_leaves_numbers(named: bool, sem: Sem, k: KernelContract, ev: UnitEvent, i: int)
    requires
        !item_out(named, sem, k, ev, i),
        mirrors_agree(sem.codecs, k, ev, i),
    ensures
        item_inputs(sem.codecs, entry(ev), ev.args, k, i) is Some,
        !is_named_miss(named, sem, k, ev, i) ==> item_ok(sem, k, ev, i),
{
    reveal(item_tainted);
    reveal(item_lost);
    reveal(item_readable_miss);
}

/// An item that a later one takes a value from is no readable miss: what the later item was judged
/// on is then its own value in the valuation.
pub proof fn lemma_not_carried(
    sem: Sem,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    x: (int, int),
    j: int,
    v: (int, nat),
)
    requires
        0 <= i < item_count(entry(ev), ev.args, k),
        0 <= x.0 < k.body.len(),
        0 <= x.1 < k.body[x.0].args.len(),
        0 <= j < taken_count(k, ev.args, entry(ev), i, k.body[x.0].args[x.1]),
        taken_at(k, ev.args, entry(ev), i, k.body[x.0].args[x.1], j) == TakenFrom::Value(v.0, v.1),
        0 <= v.0 < i,
    ensures
        !item_readable_miss(sem, k, ev, v.0),
        item_takes_from(k, ev.args, entry(ev), i, v.0),
{
    assert(item_takes_from(k, ev.args, entry(ev), i, v.0)) by {
        reveal(item_takes_from);
        let taken_by = k.body[x.0].args[x.1];
    }
    assert(carried_on(k, seen(ev), v.0)) by {
        reveal(carried_on);
        let at = seen(ev);
        assert(item_takes_from(k, at.args, at.m0, i, v.0));
    }
    reveal(item_readable_miss);
}

// ---------------------------------------------------------------- outputs hold at exit
/// The premises the output lemmas read, bundled.
#[verifier::opaque]
pub open spec fn step_pre(
    w: EvaluationContext,
    u: Unit,
    k: KernelContract,
    ev: UnitEvent,
    names: Names,
    env0: Env,
) -> bool {
    &&& chain_safe(k, ev)
    &&& binding_ok_opaque(w, k, u.binding, ev.args, names, entry(ev))
    &&& words_stable(k, u.binding, ev)
    &&& frame_met_opaque(k, sem_of(w), ev)
    &&& all_int_pre(k, ev)
    &&& known(w, env0)
    &&& inputs_hold_opaque(w.codecs, entry(ev), ev.args, names, k, u.binding, env0)
    &&& fresh(env0, k, u.binding, ev, names)
}

/// At every box point, the guards of an output view and the keys of its target have the same values
/// at entry and exit.
pub proof fn lemma_out_stable(k: KernelContract, b: Binding, ev: UnitEvent, o: int, pt: Point)
    requires
        chain_safe(k, ev),
        words_stable(k, b, ev),
        0 <= o < k.outputs.len(),
        in_box(ev.args, pt, k.outputs[o].view.rank, k.outputs[o].view.bounds),
    ensures
        eval_affine(exit(ev), ev.args, pt, b.outputs[o].group) == eval_affine(
            entry(ev),
            ev.args,
            pt,
            b.outputs[o].group,
        ),
        eval_affine(exit(ev), ev.args, pt, b.outputs[o].index) == eval_affine(
            entry(ev),
            ev.args,
            pt,
            b.outputs[o].index,
        ),
        forall|g: int|
            0 <= g < k.outputs[o].view.guards.len() ==> #[trigger] eval_affine(
                exit(ev),
                ev.args,
                pt,
                k.outputs[o].view.guards[g],
            ) == eval_affine(entry(ev), ev.args, pt, k.outputs[o].view.guards[g]),
{
    let (args, v, t) = (ev.args, k.outputs[o].view, b.outputs[o]);
    let s = view_words(args, v, t);
    assert forall|j: int| 0 <= j < k.events.len() implies s.disjoint(
        views_write_bytes(ev.events[j].m0, ev.args, (#[trigger] k.events[j]).writes),
    ) by {
        assert(k.outputs[o] == k.outputs[o]);
    }
    lemma_entry_exit_agree(k, ev, s);
    assert forall|x: Addr| #[trigger]
        affine_reads(args, pt, t.group).contains(x) implies s.contains(x) by {
        assert(target_reads(args, pt, t).contains(x));
    }
    lemma_agree_sub(entry(ev), exit(ev), s, affine_reads(args, pt, t.group));
    lemma_affine_agree(entry(ev), exit(ev), args, pt, t.group);
    assert forall|x: Addr| #[trigger]
        affine_reads(args, pt, t.index).contains(x) implies s.contains(x) by {
        assert(target_reads(args, pt, t).contains(x));
    }
    lemma_agree_sub(entry(ev), exit(ev), s, affine_reads(args, pt, t.index));
    lemma_affine_agree(entry(ev), exit(ev), args, pt, t.index);
    assert forall|g: int| 0 <= g < v.guards.len() implies #[trigger] eval_affine(
        exit(ev),
        args,
        pt,
        v.guards[g],
    ) == eval_affine(entry(ev), args, pt, v.guards[g]) by {
        assert forall|x: Addr| #[trigger]
            affine_reads(args, pt, v.guards[g]).contains(x) implies s.contains(x) by {
            assert(guards_reads(args, pt, v.guards).contains(x));
        }
        lemma_agree_sub(entry(ev), exit(ev), s, affine_reads(args, pt, v.guards[g]));
        lemma_affine_agree(entry(ev), exit(ev), args, pt, v.guards[g]);
    }
}

/// An output point at exit is a point at entry (its guard words are stable), so it belongs to an
/// item below the item count, and its member coordinate is below the number of values the output
/// stores for that item.
pub proof fn lemma_out_item(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    o: int,
    pt: Point,
)
    requires
        binding_ok_opaque(w, k, b, ev.args, names, entry(ev)),
        chain_safe(k, ev),
        words_stable(k, b, ev),
        0 <= o < k.outputs.len(),
        point_ok(exit(ev), ev.args, k.outputs[o].view, pt),
    ensures
        pt.len() >= 3,
        0 <= pt[0] < item_count(entry(ev), ev.args, k),
        0 <= pt[1] < output_member_ids(entry(ev), ev.args, names, k, b, o, pt[0]).len(),
{
    let (m, args, v) = (entry(ev), ev.args, k.outputs[o].view);
    lemma_out_stable(k, b, ev, o, pt);
    assert forall|g: int|
        #![trigger eval_affine(m, args, pt, v.guards[g])]
        0 <= g < v.guards.len() implies match eval_affine(m, args, pt, v.guards[g]) {
        Some(x) => x >= 0,
        None => false,
    } by {
        assert(eval_affine(exit(ev), args, pt, v.guards[g]) == eval_affine(
            m,
            args,
            pt,
            v.guards[g],
        ));
    }
    assert(point_ok(m, args, v, pt));
    lemma_bok_out_point(w, k, b, args, names, m, o, pt);
    lemma_bok_shaped(w, k, b, args, names, m, o);
}

/// A body output's point holds its item's body value (or names a fault).
pub proof fn lemma_output_body(
    named: bool,
    w: EvaluationContext,
    u: Unit,
    k: KernelContract,
    ev: UnitEvent,
    names: Names,
    env0: Env,
    o: int,
    pt: Point,
    bi: nat,
)
    requires
        step_pre(w, u, k, ev, names, env0),
        0 <= o < k.outputs.len(),
        k.outputs[o].source == Operand::Body(bi),
        point_ok(exit(ev), ev.args, k.outputs[o].view, pt),
    ensures
        stores_at(
            w.codecs,
            exit(ev),
            ev.args,
            names,
            k.outputs[o].view,
            u.binding.outputs[o],
            extend_at(named, w, u, k, ev, names, env0),
            pt,
        ),
{
    let (cx, m, args, b) = (w.codecs, entry(ev), ev.args, u.binding);
    let sem = sem_of(w);
    assert(binding_ok_opaque(w, k, b, args, names, m) && chain_safe(k, ev) && words_stable(k, b, ev)
        && frame_met_opaque(k, sem_of(w), ev) && all_int_pre(k, ev)) by {
        reveal(step_pre);
    }
    let env1 = extend_at(named, w, u, k, ev, names, env0);
    lemma_out_item(w, k, b, ev, names, o, pt);
    let i = pt[0];
    lemma_bok_out_follows(w, k, b, args, names, m, o);
    lemma_bok_sizes(w, k, b, args, names, m);
    lemma_extend_at(named, w, u, k, ev, names, env0, i, bi as int);
    lemma_bok_inst(w, k, b, args, names, m, i, bi as int);
    lemma_body_id_step(m, args, names, b, i, bi as int);
    let id = body_value_id(m, args, names, b, i, bi as int).unwrap();
    lemma_target_item(m, args, names, b, bi as int, b.outputs[o], pt);
    lemma_out_stable(k, b, ev, o, pt);
    lemma_target_mems(m, exit(ev), args, names, b.outputs[o], pt);
    if env1[id] is Ok {
        lemma_body_out_at(named, UnitRun { sem, k, b, ev, names, env: env0 }, i, bi as int);
        assert(inputs_hold_opaque(cx, m, args, names, k, b, env0) && known(w, env0)) by {
            reveal(step_pre);
        }
        lemma_item_agrees(named, w, k, b, ev, names, env0, i, bi as int);
        lemma_leaves_numbers(named, sem, k, ev, i);
        if is_named_miss(named, sem, k, ev, i) {
            lemma_stored_point(w, RanUnit { u, k, ev, names }, o, pt, bi);
        } else {
            let ins = item_inputs(cx, m, args, k, i).unwrap();
            assert(output_stored(
                cx,
                exit(ev),
                args,
                k.outputs[o],
                i,
                operand_vals(k, ev, ins, i, k.outputs[o].source),
            ));
            assert(operand_vals(k, ev, ins, i, k.outputs[o].source) == seq![
                ev.body_values[(i, bi as int)],
            ]);
        }
    }
}

/// A copy output's point holds the copied port member's value (or names a fault).
pub proof fn lemma_output_copy(
    named: bool,
    w: EvaluationContext,
    u: Unit,
    k: KernelContract,
    ev: UnitEvent,
    names: Names,
    env0: Env,
    o: int,
    pt: Point,
    p: nat,
)
    requires
        step_pre(w, u, k, ev, names, env0),
        0 <= o < k.outputs.len(),
        k.outputs[o].source == Operand::Input(p),
        point_ok(exit(ev), ev.args, k.outputs[o].view, pt),
    ensures
        stores_at(
            w.codecs,
            exit(ev),
            ev.args,
            names,
            k.outputs[o].view,
            u.binding.outputs[o],
            extend_at(named, w, u, k, ev, names, env0),
            pt,
        ),
{
    let (cx, m, args, b) = (w.codecs, entry(ev), ev.args, u.binding);
    assert(binding_ok_opaque(w, k, b, args, names, m) && chain_safe(k, ev) && words_stable(k, b, ev)
        && frame_met_opaque(k, sem_of(w), ev) && all_int_pre(k, ev) && known(w, env0)
        && inputs_hold_opaque(cx, m, args, names, k, b, env0) && fresh(env0, k, b, ev, names)) by {
        reveal(step_pre);
    }
    let env1 = extend_at(named, w, u, k, ev, names, env0);
    lemma_submap(named, w, u, k, ev, names, env0);
    lemma_out_item(w, k, b, ev, names, o, pt);
    let (i, j) = (pt[0], pt[1]);
    lemma_bok_out_follows(w, k, b, args, names, m, o);
    lemma_bok_sizes(w, k, b, args, names, m);
    let pp = p as int;
    assert(0 <= j < member_count(m, args, k.inputs[pp], i));
    lemma_ih_member(cx, m, args, names, k, b, env0, i, pp, j);
    lemma_bok_in_elem(w, k, b, args, names, m, pp);
    let x = member_id(m, args, names, b.inputs[pp], i, j).unwrap();
    lemma_out_stable(k, b, ev, o, pt);
    lemma_guards_moved(m, exit(ev), args, pt, k.outputs[o].view.guards);
    lemma_bok_pin_copy(w, k, b, args, names, m, o, p, pt);
    lemma_target_member(m, args, names, b.inputs[pp], pt);
    lemma_target_mems(m, exit(ev), args, names, b.outputs[o], pt);
    assert(target_id(exit(ev), args, names, b.outputs[o], pt) == Some((x, pt[2])));
    if env0[x] is Ok {
        lemma_port_pointed(w, k, b, ev, names, env0, i, pp, j);
        lemma_port_decode(w, k, b, ev, names, env0, i, pp, j);
        assert(copy_source(k, o) == pp);
        lemma_mok_copies(k, sem_of(w), ev, i);
        assert(copies_exact(cx, k, ev, i));
        assert(point_ok(exit(ev), ev.args, k.outputs[o].view, pt));
    }
}

/// Every box point of every output: its guards are defined at exit, and where they hold it stores
/// its target.
pub proof fn lemma_output_point(
    named: bool,
    w: EvaluationContext,
    u: Unit,
    k: KernelContract,
    ev: UnitEvent,
    names: Names,
    env0: Env,
    o: int,
    pt: Point,
)
    requires
        step_pre(w, u, k, ev, names, env0),
        0 <= o < k.outputs.len(),
        in_box(ev.args, pt, k.outputs[o].view.rank, k.outputs[o].view.bounds),
    ensures
        guards_defined(exit(ev), ev.args, pt, k.outputs[o].view.guards),
        guards_hold(exit(ev), ev.args, pt, k.outputs[o].view.guards) ==> stores_at(
            w.codecs,
            exit(ev),
            ev.args,
            names,
            k.outputs[o].view,
            u.binding.outputs[o],
            extend_at(named, w, u, k, ev, names, env0),
            pt,
        ),
{
    let v = k.outputs[o].view;
    assert(binding_ok_opaque(w, k, u.binding, ev.args, names, entry(ev)) && chain_safe(k, ev)
        && words_stable(k, u.binding, ev)) by {
        reveal(step_pre);
    }
    lemma_bok_out_defined(w, k, u.binding, ev.args, names, entry(ev), o);
    assert(guards_defined(entry(ev), ev.args, pt, v.guards));
    lemma_out_stable(k, u.binding, ev, o, pt);
    if guards_hold(exit(ev), ev.args, pt, v.guards) {
        match k.outputs[o].source {
            Operand::Body(bi) => lemma_output_body(named, w, u, k, ev, names, env0, o, pt, bi),
            Operand::Input(p) => lemma_output_copy(named, w, u, k, ev, names, env0, o, pt, p),
            Operand::Carry { .. } | Operand::Extended { .. } => lemma_bok_out_follows(
                w,
                k,
                u.binding,
                ev.args,
                names,
                entry(ev),
                o,
            ),
        }
    }
}

/// **The unit step over values of which nobody says how they came about** (`known`): each new value
/// is locally valid, and the outputs hold at exit. The old values are what they were.
pub proof fn lemma_unit_step_known_proof(
    named: bool,
    w: EvaluationContext,
    x: RanUnit,
    mk: Marks,
    env0: Env,
)
    requires
        event_chain_ok(x.ev),
        binding_ok(w, x.k, x.u.binding, x.ev.args, x.names, entry(x.ev)),
        words_stable(x.k, x.u.binding, x.ev),
        meets_frame(x.k, w.codecs, x.ev),
        all_int_pre(x.k, x.ev),
        known(w, env0),
        inputs_hold(w.codecs, entry(x.ev), x.ev.args, x.names, x.k, x.u.binding, env0),
        fresh(env0, x.k, x.u.binding, x.ev, x.names),
        has_marks(named, sem_of(w), x.k, x.u.binding, x.ev, x.names, mk),
    ensures
        env0.submap_of(extend_at(named, w, x.u, x.k, x.ev, x.names, env0)),
        forall|id: ValueId| #[trigger]
            extend_at(named, w, x.u, x.k, x.ev, x.names, env0).contains_key(id)
                <==> env0.contains_key(id) || defines(x.k, x.u.binding, x.ev, x.names, id),
        forall|id: ValueId| #[trigger]
            defines(x.k, x.u.binding, x.ev, x.names, id) ==> node_ok_named(
                w,
                mk,
                extend_at(named, w, x.u, x.k, x.ev, x.names, env0),
                id,
            ),
        outputs_hold(
            w.codecs,
            exit(x.ev),
            x.ev.args,
            x.names,
            x.k,
            x.u.binding,
            extend_at(named, w, x.u, x.k, x.ev, x.names, env0),
        ),
{
    let (u, k, ev, names) = (x.u, x.k, x.ev, x.names);
    let (cx, m, args, b) = (w.codecs, entry(ev), ev.args, u.binding);
    let env1 = extend_at(named, w, u, k, ev, names, env0);
    assert(binding_ok_opaque(w, k, b, args, names, m)) by {
        reveal(binding_ok_opaque);
    }
    assert(frame_met_opaque(k, sem_of(w), ev)) by {
        reveal(frame_met_opaque);
    }
    assert(inputs_hold_opaque(cx, m, args, names, k, b, env0)) by {
        reveal(inputs_hold_opaque);
    }
    lemma_mok_events(k, sem_of(w), ev);
    assert(chain_safe(k, ev));
    lemma_submap(named, w, u, k, ev, names, env0);
    assert forall|id: ValueId| #[trigger] defines(k, b, ev, names, id) implies node_ok_named(
        w,
        mk,
        env1,
        id,
    ) by {
        let ib = choose|ib: (int, int)|
            0 <= ib.0 < item_count(m, args, k) && 0 <= ib.1 < k.body.len()
                && #[trigger] body_value_id(m, args, names, b, ib.0, ib.1) == Some(id);
        lemma_new_node_ok(named, w, u, k, ev, names, mk, env0, ib.0, ib.1);
    }
    assert(step_pre(w, u, k, ev, names, env0)) by {
        reveal(step_pre);
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies holds(
        cx,
        exit(ev),
        args,
        names,
        MemAssert::Stores { view: #[trigger] k.outputs[o].view, target: b.outputs[o] },
        env1,
    ) by {
        let v = k.outputs[o].view;
        assert forall|pt: Point| #[trigger]
            in_box(args, pt, v.rank, v.bounds) implies guards_defined(exit(ev), args, pt, v.guards)
            && (guards_hold(exit(ev), args, pt, v.guards) ==> stores_at(
            cx,
            exit(ev),
            args,
            names,
            v,
            b.outputs[o],
            env1,
            pt,
        )) by {
            lemma_output_point(named, w, u, k, ev, names, env0, o, pt);
        }
    }
}

// ---------------------------------------------------------------- the unit step
/// `crate::execution::kernel_contract::lemma_unit_step_at`'s statement, proved.
pub proof fn lemma_unit_step_proof(
    named: bool,
    w: EvaluationContext,
    x: RanUnit,
    mk: Marks,
    env0: Env,
)
    requires
        event_chain_ok(x.ev),
        binding_ok(w, x.k, x.u.binding, x.ev.args, x.names, entry(x.ev)),
        words_stable(x.k, x.u.binding, x.ev),
        meets_frame(x.k, w.codecs, x.ev),
        all_int_pre(x.k, x.ev),
        explains_named(w, mk, env0),
        inputs_hold(w.codecs, entry(x.ev), x.ev.args, x.names, x.k, x.u.binding, env0),
        fresh(env0, x.k, x.u.binding, x.ev, x.names),
        has_marks(named, sem_of(w), x.k, x.u.binding, x.ev, x.names, mk),
    ensures
        env0.submap_of(extend_at(named, w, x.u, x.k, x.ev, x.names, env0)),
        forall|id: ValueId| #[trigger]
            extend_at(named, w, x.u, x.k, x.ev, x.names, env0).contains_key(id)
                <==> env0.contains_key(id) || defines(x.k, x.u.binding, x.ev, x.names, id),
        explains_named(w, mk, extend_at(named, w, x.u, x.k, x.ev, x.names, env0)),
        outputs_hold(
            w.codecs,
            exit(x.ev),
            x.ev.args,
            x.names,
            x.k,
            x.u.binding,
            extend_at(named, w, x.u, x.k, x.ev, x.names, env0),
        ),
{
    lemma_explained_known(w, mk, env0);
    lemma_unit_step_known_proof(named, w, x, mk, env0);
    reveal(explains_named);
    let env1 = extend_at(named, w, x.u, x.k, x.ev, x.names, env0);
    lemma_submap(named, w, x.u, x.k, x.ev, x.names, env0);
    assert forall|id: ValueId| #[trigger] env1.contains_key(id) implies node_ok_named(
        w,
        mk,
        env1,
        id,
    ) by {
        if env0.contains_key(id) {
            lemma_node_ok_frame(w, mk, env0, env1, id);
        }
    }
}

// ---------------------------------------------------------------- neighbor isolation
/// `crate::execution::kernel_contract::lemma_run_unfaulted`'s statement, proved: down the run, and
/// down the body within an item.
pub proof fn lemma_run_unfaulted_proof(w: EvaluationContext, r: UnitRun, from: int, i: int, bi: int)
    requires
        r.sem == sem_of(w),
        binding_ok(w, r.k, r.b, r.ev.args, r.names, entry(r.ev)),
        run_sound(r, from, i),
        i < item_count(entry(r.ev), r.ev.args, r.k),
        0 <= bi < r.k.body.len(),
    ensures
        !body_faulted_at(r, i, bi),
{
    assert(binding_ok_opaque(w, r.k, r.b, r.ev.args, r.names, entry(r.ev))) by {
        reveal(binding_ok_opaque);
    }
    lemma_unfaulted_from(w, r, from, i, bi);
}

proof fn lemma_unfaulted_from(w: EvaluationContext, r: UnitRun, from: int, i: int, bi: int)
    requires
        r.sem == sem_of(w),
        binding_ok_opaque(w, r.k, r.b, r.ev.args, r.names, entry(r.ev)),
        run_sound(r, from, i),
        i < item_count(entry(r.ev), r.ev.args, r.k),
        0 <= bi < r.k.body.len(),
    ensures
        !body_faulted_at(r, i, bi),
    decreases i, bi,
{
    lemma_body_faulted_at(r, i, bi);
    lemma_run_item(r, from, i, i);
    assert forall|a: int| 0 <= a < r.k.body[bi].args.len() implies !operand_faulted(
        r,
        i,
        bi,
        #[trigger] r.k.body[bi].args[a],
    ) by {
        let o = r.k.body[bi].args[a];
        lemma_operand_out_at(false, r, i, bi, o);
        assert forall|j: int| 0 <= j < taken_count(r.k, r.ev.args, entry(r.ev), i, o) implies !(
        taken_out(false, r, i, bi, #[trigger] taken_at(r.k, r.ev.args, entry(r.ev), i, o, j))) by {
            lemma_taken_out(false, r, i, bi, taken_at(r.k, r.ev.args, entry(r.ev), i, o, j));
            lemma_takes(w, r, (i, bi, a), j);
            match taken_at(r.k, r.ev.args, entry(r.ev), i, o, j) {
                TakenFrom::Value(h, c) => {
                    lemma_run_goes_back(r, from, i, (bi, a), j, (h, c));
                    lemma_unfaulted_from(w, r, from, h, c as int);
                },
                TakenFrom::Member(p, q) => {
                    lemma_run_ports(r, from, i, p as int);
                    assert(member_id(entry(r.ev), r.ev.args, r.names, r.b.inputs[p as int], i, q)
                        == taken_id(r, i, TakenFrom::Member(p, q)));
                },
            }
        }
    }
}

/// The item that an operand of a sound run takes a value from is of the run, and the run up to
/// there is sound: it takes nothing from before its start.
proof fn lemma_run_goes_back(r: UnitRun, from: int, i: int, x: (int, int), j: int, v: (int, nat))
    requires
        run_sound(r, from, i),
        i < item_count(entry(r.ev), r.ev.args, r.k),
        0 <= x.0 < r.k.body.len(),
        0 <= x.1 < r.k.body[x.0].args.len(),
        0 <= j < taken_count(r.k, r.ev.args, entry(r.ev), i, r.k.body[x.0].args[x.1]),
        taken_at(r.k, r.ev.args, entry(r.ev), i, r.k.body[x.0].args[x.1], j) == TakenFrom::Value(
            v.0,
            v.1,
        ),
        0 <= v.0 <= i,
    ensures
        run_sound(r, from, v.0),
{
    reveal(run_sound);
    reveal(run_closed);
    reveal(items_sound);
    if v.0 < i {
        lemma_not_carried(r.sem, r.k, r.ev, i, x, j, v);
    }
}

/// No port of a sound run's item is a `Fault`.
proof fn lemma_run_ports(r: UnitRun, from: int, i: int, p: int)
    requires
        run_sound(r, from, i),
        0 <= p < r.k.inputs.len(),
    ensures
        !input_has_fault(entry(r.ev), r.ev.args, r.names, r.k, r.b, r.env, i, p),
{
    reveal(run_sound);
    reveal(items_sound);
}

/// Neighbor isolation: an item whose run is sound (`run_sound`: the items it goes on from, back to
/// where the run starts, and itself) gets every body value `Ok`, whatever any other item of the
/// unit did (an overflow in one request's items never touches another's).
pub proof fn lemma_neighbor_isolation(
    w: EvaluationContext,
    u: Unit,
    r: UnitRun,
    from: int,
    i: int,
    bi: int,
)
    requires
        r.sem == sem_of(w) && r.b == u.binding,
        binding_ok(w, r.k, r.b, r.ev.args, r.names, entry(r.ev)),
        run_sound(r, from, i),
        i < item_count(entry(r.ev), r.ev.args, r.k),
        0 <= bi < r.k.body.len(),
    ensures
        body_value_id(entry(r.ev), r.ev.args, r.names, r.b, i, bi) is Some,
        extend(w, u, r.k, r.ev, r.names, r.env)[body_value_id(
            entry(r.ev),
            r.ev.args,
            r.names,
            r.b,
            i,
            bi,
        ).unwrap()] == Outcome::Ok(r.ev.body_values[(i, bi)]),
{
    assert(binding_ok_opaque(w, r.k, r.b, r.ev.args, r.names, entry(r.ev))) by {
        reveal(binding_ok_opaque);
    }
    assert(0 <= i) by {
        reveal(run_sound);
        reveal(items_sound);
    }
    lemma_unfaulted_from(w, r, from, i, bi);
    lemma_extend_at(false, w, u, r.k, r.ev, r.names, r.env, i, bi);
}

// ---------------------------------------------------------------- item inputs decode
/// A port member of item `i` whose value is `Ok` in `env` decodes: every element has a point
/// (coverage) and every point stores the value's element (`inputs_hold`). No valuation-length
/// premise: `stores_at` itself bounds `e`.
pub proof fn lemma_member_decodes(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    env: Env,
    i: int,
    p: int,
    j: int,
)
    requires
        binding_ok_opaque(w, k, b, ev.args, names, entry(ev)),
        inputs_hold_opaque(w.codecs, entry(ev), ev.args, names, k, b, env),
        0 <= i < item_count(entry(ev), ev.args, k),
        0 <= p < k.inputs.len(),
        0 <= j < member_count(entry(ev), ev.args, k.inputs[p], i),
        member_id(entry(ev), ev.args, names, b.inputs[p], i, j) is Some,
        env[member_id(entry(ev), ev.args, names, b.inputs[p], i, j).unwrap()] is Ok,
    ensures
        member_tensor(w.codecs, entry(ev), ev.args, k.inputs[p], i, j) is Some,
{
    let (cx, m, args) = (w.codecs, entry(ev), ev.args);
    let v = k.inputs[p].view;
    lemma_bok_cov_port(w, k, b, args, names, m, i, p, j);
    let ne = member_len(args, v, i, j);
    assert(ne >= 0);
    assert forall|e: int| 0 <= e < ne implies (#[trigger] elem_at(
        cx,
        m,
        args,
        k.inputs[p],
        i,
        j,
        e,
    )) matches Some(Scalar::Finite(_)) by {
        lemma_bok_port_point(w, k, b, args, names, m, i, p, j, e);
        lemma_bok_ordered(w, k, b, args, names, m, p);
        lemma_elem_point(m, args, v, i, j, e);
        let pt = elem_point(m, args, v, i, j, e).unwrap();
        if !zero_at(m, args, k.inputs[p], pt) {
            lemma_bok_in_elem(w, k, b, args, names, m, p);
            lemma_bok_pin_in(w, k, b, args, names, m, p, pt);
            lemma_target_member(m, args, names, b.inputs[p], pt);
            lemma_ih_point(cx, m, args, names, k, b, env, p, pt);
        }
    }
}

/// The decode lemma: with the binding and the ports' stores, an item whose port members are all
/// `Ok` in `env` has decoded inputs (`item_inputs` is `Some`).
pub proof fn lemma_item_inputs_some_proof(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    env: Env,
    i: int,
)
    requires
        binding_ok(w, k, b, ev.args, names, entry(ev)),
        inputs_hold(w.codecs, entry(ev), ev.args, names, k, b, env),
        0 <= i < item_count(entry(ev), ev.args, k),
        forall|p: int, j: int|
            #![trigger member_id(entry(ev), ev.args, names, b.inputs[p], i, j)]
            0 <= p < k.inputs.len() && 0 <= j < member_count(entry(ev), ev.args, k.inputs[p], i)
                ==> match member_id(entry(ev), ev.args, names, b.inputs[p], i, j) {
                Some(x) => env.contains_key(x) && env[x] is Ok,
                None => false,
            },
    ensures
        item_inputs(w.codecs, entry(ev), ev.args, k, i) is Some,
{
    let (cx, m, args) = (w.codecs, entry(ev), ev.args);
    assert(binding_ok_opaque(w, k, b, args, names, m)) by {
        reveal(binding_ok_opaque);
    }
    assert(inputs_hold_opaque(cx, m, args, names, k, b, env)) by {
        reveal(inputs_hold_opaque);
    }
    assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] port_tensors(
        cx,
        m,
        args,
        k.inputs[p],
        i,
    )) is Some by {
        lemma_bok_members_defined(w, k, b, args, names, m, i, p);
        assert forall|j: int| 0 <= j < member_count(m, args, k.inputs[p], i) implies (
        #[trigger] member_tensor(cx, m, args, k.inputs[p], i, j)) is Some by {
            assert(member_id(m, args, names, b.inputs[p], i, j) == member_id(
                m,
                args,
                names,
                b.inputs[p],
                i,
                j,
            ));
            lemma_member_decodes(w, k, b, ev, names, env, i, p, j);
        }
    }
}

} // verus!
