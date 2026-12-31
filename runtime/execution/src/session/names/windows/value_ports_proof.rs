//! **The port by which a batch token reads an auxiliary input of its request**: its members are the
//! graph's window, and each names an instantiated value (`lemma_operand_exact`,
//! `lemma_member_held`). The premise is `feeds::value_here`: the port has one member exactly if the
//! batch token's step has a parent on the kind's edge, and the unit that the batch token's word
//! names holds the value of that step. From this follow the graph's window, one step back on that
//! edge, and the stage of the member.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::edges::KeyEdges;
#[cfg(verus_keep_ghost)]
use super::super::feeds::{value_here, value_of};
#[cfg(verus_keep_ghost)]
use super::super::plan_takes::of_value;
#[cfg(verus_keep_ghost)]
use super::super::staged::lemma_rule_edges;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::value_stage;
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_stages::follows_value;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{aux_input_kinds_ok, aux_input_edge};
use vstd::prelude::*;

verus! {

/// The kind that a port's key stands for is one of the session's kinds, and its edge is the kind's.
proof fn lemma_kind_known(x: NamedUnit, rec: InvocationWithGraph, n: KeyParts, p: int, kind: u64)
    requires
        given(x, rec, n),
        of_tokens(rec.kind),
        0 <= p < x.binding.inputs.len(),
        is_const(x.binding.inputs[p].group, value_group(kind)),
    ensures
        kind < rec.step_schema.values@.len(),
        session_edges(rec.step_schema).values.len() == rec.step_schema.values@.len(),
        session_edges(rec.step_schema).values[kind as int] == EdgeId(
            rec.step_schema.values@[kind as int].id as nat,
        ),
{
    reveal(unit_reads);
    assert(of_value(x.binding.inputs[p].group));
    assert(super::super::edges::kind_in(x.binding.inputs[p].group) == kind);
}

/// `value_here` of such a port, in a record of tokens.
proof fn lemma_value_known(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    kind: u64,
)
    requires
        given(x, rec, n),
        of_tokens(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len(),
        keyed(x, n, p, PortReach::Value { kind }),
        kind < rec.step_schema.values@.len(),
    ensures
        value_here(x, rec.step_schema, rec.kind->Tokens_0.held@, p, i, kind as int),
{
    reveal(feeds_held);
    assert(is_const(x.binding.inputs[p].group, value_group((kind as int) as u64)));
}

/// At a port whose key is one word of the batch token, every member of item `i` has the key of the
/// unit that the word names, and names its step.
proof fn lemma_unit_members(x: NamedUnit, p: int, i: int, k: ItemKey)
    requires
        is_const(x.binding.inputs[p].group, k.group) && token_word(x.binding.inputs[p].index),
        x.binding.inputs[p].pin.get() is None,
        eval_affine(x.memory, x.args, seq![i], x.binding.inputs[p].index) == Some(k.index),
        x.names.contains_key(k),
    ensures
        forall|j: int| #[trigger]
            member_of(x, p, i, j) == Some(
                ValueId { step: x.names[k], node: x.binding.inputs[p].node },
            ),
{
    let a = x.binding.inputs[p].index;
    let ix = Affine { linear: a.words[0].1.index, words: Seq::empty() };
    assert forall|j: int| #[trigger]
        member_of(x, p, i, j) == Some(
            ValueId { step: x.names[k], node: x.binding.inputs[p].node },
        ) by {
        lemma_const(x.memory, x.args, seq![i, j], x.binding.inputs[p].group, k.group);
        reveal_with_fuel(sum_words, 2);
        reveal_with_fuel(sum_terms, 2);
        reveal_with_fuel(sum_strides, 1);
        assert(eval_linear(x.args, seq![i, j], ix.linear) == eval_linear(
            x.args,
            seq![i],
            ix.linear,
        ));
        assert(word_value(x.memory, x.args, seq![i, j], a.words[0].1) == word_value(
            x.memory,
            x.args,
            seq![i],
            a.words[0].1,
        ));
    }
}

/// If unit `u` of kind `kind` holds the value of step `e` when the record starts, the record's
/// names say so.
proof fn lemma_unit_named(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    kind: u64,
    u: int,
    e: StepId,
)
    requires
        given(x, rec, n),
        of_tokens(rec.kind),
        0 <= u && rec.kind->Tokens_0.held@.contains_key((kind as nat, u as nat))
            && rec.kind->Tokens_0.held@[(kind as nat, u as nat)] == e,
    ensures
        x.names.contains_key(ItemKey { group: value_group(kind), index: u }) && x.names[(ItemKey {
            group: value_group(kind),
            index: u,
        })] == e,
{
    let bt = rec.kind->Tokens_0;
    lemma_tokens_named(rec.sub, rec.record, bt, rec.prev);
    lemma_over_keys(x.names, bt, frame_names(bt.den(), StepId(0)), rec.prev);
    assert(ItemKey { group: value_group(kind), index: u } == ItemKey {
        group: value_group(kind),
        index: (u as nat) as int,
    });
}

/// If the batch token's step has the parent `e` on the kind's edge, the port has one member, and
/// its count is not the constant 0.
proof fn lemma_value_count(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    kind: u64,
    e: StepId,
)
    requires
        given(x, rec, n),
        of_tokens(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len(),
        keyed(x, n, p, PortReach::Value { kind }),
        kind < rec.step_schema.values@.len(),
        x.step(i) matches Some(s) && value_of(x.world.step_graph, rec.step_schema, s, kind as int)
            == Some(e),
    ensures
        count_of(x, p, i) == 1 && !is_const(x.contract.inputs[p].members, 0),
{
    lemma_value_known(x, rec, n, i, p, kind);
    assert(members_defined(x.memory, x.args, x.contract.inputs[p], i));
    if is_const(x.contract.inputs[p].members, 0) {
        lemma_count_const(x.memory, x.args, x.contract.inputs[p], i, 0);
    }
}

/// Such a port, if its count is not the constant 0, has the key of the kind and one word of the
/// batch token, without a pin.
proof fn lemma_value_port(x: NamedUnit, n: KeyParts, p: int, kind: u64)
    requires
        keyed(x, n, p, PortReach::Value { kind }) && !is_const(x.contract.inputs[p].members, 0),
    ensures
        is_const(x.binding.inputs[p].group, value_group(kind)) && token_word(
            x.binding.inputs[p].index,
        ) && x.binding.inputs[p].pin.get() is None,
{
}

/// The batch token's word names the unit `u` that holds the value of step `e`.
proof fn lemma_value_word(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    kind: u64,
    e: StepId,
) -> (u: int)
    requires
        given(x, rec, n),
        of_tokens(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len(),
        keyed(x, n, p, PortReach::Value { kind }),
        kind < rec.step_schema.values@.len(),
        x.step(i) matches Some(s) && value_of(x.world.step_graph, rec.step_schema, s, kind as int)
            == Some(e),
    ensures
        count_of(x, p, i) == 1,
        is_const(x.binding.inputs[p].group, value_group(kind)) && token_word(
            x.binding.inputs[p].index,
        ) && x.binding.inputs[p].pin.get() is None,
        eval_affine(x.memory, x.args, seq![i], x.binding.inputs[p].index) == Some(u),
        0 <= u && rec.kind->Tokens_0.held@.contains_key((kind as nat, u as nat))
            && rec.kind->Tokens_0.held@[(kind as nat, u as nat)] == e,
{
    lemma_value_known(x, rec, n, i, p, kind);
    lemma_value_count(x, rec, n, i, p, kind, e);
    lemma_value_port(x, n, p, kind);
    eval_affine(x.memory, x.args, seq![i], x.binding.inputs[p].index)->Some_0
}

/// Each of the port's members is step `e`, by the key of the unit that holds its value.
proof fn lemma_value_member(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    kind: u64,
    e: StepId,
) -> (k: ItemKey)
    requires
        given(x, rec, n),
        of_tokens(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len(),
        keyed(x, n, p, PortReach::Value { kind }),
        kind < rec.step_schema.values@.len(),
        x.step(i) matches Some(s) && value_of(x.world.step_graph, rec.step_schema, s, kind as int)
            == Some(e),
    ensures
        count_of(x, p, i) == 1,
        x.names.contains_key(k) && x.names[k] == e,
        forall|j: int| #[trigger]
            member_of(x, p, i, j) == Some(ValueId { step: e, node: x.binding.inputs[p].node }),
{
    hide(given);
    let u = lemma_value_word(x, rec, n, i, p, kind, e);
    lemma_unit_named(x, rec, n, kind, u, e);
    let k = ItemKey { group: value_group(kind), index: u };
    lemma_unit_members(x, p, i, k);
    k
}

/// Where the row's step has the parent `e` on the kind's edge, the window is that one step, and the
/// port has it as its one member.
proof fn lemma_value_one(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    at: (int, int),
    kind: u64,
    gi: Input,
    e: StepId,
)
    requires
        given(x, rec, n) && of_tokens(rec.kind),
        0 <= at.0 < x.items() && 0 <= at.1 < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len(),
        keyed(x, n, at.1, PortReach::Value { kind }) && kind < rec.step_schema.values@.len(),
        gi.window.edge == EdgeId(rec.step_schema.values@[kind as int].id as nat) && gi.window.lo
            == 1 && gi.window.hi == Some(2nat) && gi.window.pick is Each,
        gi.source == x.binding.inputs[at.1].node,
        x.step(at.0) matches Some(s) && parent(x.world.step_graph, s, gi.window.edge) == Some(e),
    ensures
        x.step(at.0) matches Some(s) && exact_at(x, at.0, at.1, s, gi),
{
    let (i, p) = at;
    let s = x.step(i)->Some_0;
    lemma_window_one(x.world.step_graph, s, gi.window);
    let k = lemma_value_member(x, rec, n, i, p, kind, e);
    assert(window_steps(x.world.step_graph, s, gi.window) == seq![e]);
}

/// Where it has none, the window is empty and the port counts no member.
proof fn lemma_value_none(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    at: (int, int),
    kind: u64,
    gi: Input,
)
    requires
        given(x, rec, n) && of_tokens(rec.kind),
        0 <= at.0 < x.items() && 0 <= at.1 < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len(),
        keyed(x, n, at.1, PortReach::Value { kind }) && kind < rec.step_schema.values@.len(),
        gi.window.edge == EdgeId(rec.step_schema.values@[kind as int].id as nat) && gi.window.lo
            == 1 && gi.window.hi == Some(2nat) && gi.window.pick is Each,
        x.step(at.0) matches Some(s) && parent(x.world.step_graph, s, gi.window.edge) is None,
    ensures
        x.step(at.0) matches Some(s) && exact_at(x, at.0, at.1, s, gi),
{
    lemma_window_one(x.world.step_graph, x.step(at.0)->Some_0, gi.window);
    lemma_value_known(x, rec, n, at.0, at.1, kind);
}

/// A port with the key of kind `v` reads an earlier step in a record of token rows alone, and over
/// the edge of that kind.
proof fn lemma_value_edge(e: KeyEdges, kind: InvocationKind, g: Affine, v: u64)
    requires
        is_const(g, value_group(v)) && earlier_step_edge(e, kind, g) is Some,
    ensures
        kind is Tokens && earlier_step_edge(e, kind, g) == Some(e.values[v as int]),
{
    reveal(earlier_step_edge);
    assert(super::super::edges::kind_in(g) == v);
}

/// `lemma_value_exact` where the record and the kind are known: one member or none, as the row's
/// step has a parent on the edge.
proof fn lemma_value_read(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    at: (int, int),
    kind: u64,
    gi: Input,
)
    requires
        given(x, rec, n) && of_tokens(rec.kind),
        0 <= at.0 < x.items() && 0 <= at.1 < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len(),
        x.step(at.0) is Some,
        keyed(x, n, at.1, PortReach::Value { kind }) && kind < rec.step_schema.values@.len(),
        gi.window.edge == EdgeId(rec.step_schema.values@[kind as int].id as nat) && gi.window.lo
            == 1 && gi.window.hi == Some(2nat) && gi.window.pick is Each,
        gi.source == x.binding.inputs[at.1].node,
    ensures
        x.step(at.0) matches Some(s) && exact_at(x, at.0, at.1, s, gi),
{
    match parent(x.world.step_graph, x.step(at.0)->Some_0, gi.window.edge) {
        Some(e) => lemma_value_one(x, rec, n, at, kind, gi, e),
        None => lemma_value_none(x, rec, n, at, kind, gi),
    }
}

/// **The members of such a port** are the steps of the window, one step back on the kind's edge.
pub(super) proof fn lemma_value_exact(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    s: StepId,
    gi: Input,
    r: PortReach,
)
    requires
        given(x, rec, n),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len(),
        x.step(i) == Some(s),
        r is Value && keyed(x, n, p, r) && reaches(n, r, gi.window),
        earlier_step_edge(
            session_edges(rec.step_schema),
            record_kind(rec.kind),
            x.binding.inputs[p].group,
        ) == Some(gi.window.edge),
        gi.source == x.binding.inputs[p].node,
    ensures
        exact_at(x, i, p, s, gi),
{
    let kind = r->Value_kind;
    lemma_value_edge(
        session_edges(rec.step_schema),
        record_kind(rec.kind),
        x.binding.inputs[p].group,
        kind,
    );
    assert(of_tokens(rec.kind));
    lemma_kind_known(x, rec, n, p, kind);
    lemma_value_read(x, rec, n, (i, p), kind, gi);
}

/// Only in a record of tokens does such a port have members.
proof fn lemma_value_tokens(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    r: PortReach,
)
    requires
        given(x, rec, n),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len(),
        r is Value && keyed(x, n, p, r),
    ensures
        of_tokens(rec.kind),
{
    if is_const(x.contract.items, 0) {
        lemma_const(x.memory, x.args, Seq::empty(), x.contract.items, 0);
    }
    reveal(items_fit);
    reveal(ports_fit);
    let g = x.binding.inputs[p].group;
    assert(is_const(g, value_group(r->Value_kind)));
    assert(of_value(g));
    assert(x.binding.inputs[p].group == g);
}

/// A step that computes a value looks back only over the load edge.
pub(super) proof fn lemma_value_reads_load(
    g: OperatorGraph,
    l: LinksV,
    st: StageId,
    node: GraphNodeId,
    i: int,
    k: nat,
)
    requires
        links_ok(g, l) && value_stage(l, st),
        g.stages.contains_key(st) && g.stages[st].contains(node) && g.nodes.contains_key(node),
        0 <= i < g.nodes[node].inputs.len() && reaches_back(g.nodes[node].inputs[i].window, k),
    ensures
        g.nodes[node].inputs[i].window.edge == l.load_edge,
{
    reveal(links_ok);
    reveal(aux_input_kinds_ok);
    let b = choose|b: int|
        0 <= b < l.aux_input_kinds.len() && (#[trigger] l.aux_input_kinds[b]).stage == st;
    assert(looks_back(g.nodes[node].inputs[i]));
    assert(stage_looks_back(g, l.aux_input_kinds[b].stage, g.nodes[node].inputs[i].window.edge));
}

/// **A member of such a port names an instantiated value**: its key, and that the stage of the step
/// that it names serves a batch token's read of a value.
pub(super) proof fn lemma_value_use(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    stages: Seq<StageUses>,
    l: LinksV,
    at: (int, int, int),
    r: PortReach,
) -> (k: ItemKey)
    requires
        given(x, rec, n),
        links_ok(x.world.operator_graph, l) && steps_follow(x.world.step_graph, l),
        session_edges(rec.step_schema) == key_edges(l),
        feeds_served(rec.kind, l, stages),
        0 <= at.0 < x.items() && 0 <= at.1 < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len() && 0 <= at.2 < count_of(x, at.1, at.0),
        r is Value && keyed(x, n, at.1, r),
    ensures
        member_key(x, at.1, at.0, at.2, k),
        serves(x.world, stages, x.names[k], Use::Value),
        names_step_as(
            x.binding,
            x.binding.inputs[at.1].group,
            x.binding.inputs[at.1].index,
            Use::Value,
        ),
{
    let (i, p, j) = at;
    let kind = r->Value_kind;
    lemma_value_tokens(x, rec, n, i, p, r);
    lemma_kind_known(x, rec, n, p, kind);
    assert(x.step(i) is Some);
    let s = x.step(i)->Some_0;
    lemma_value_known(x, rec, n, i, p, kind);
    let e = value_of(x.world.step_graph, rec.step_schema, s, kind as int)->Some_0;
    let k = lemma_value_member(x, rec, n, i, p, kind, e);
    assert(member_of(x, p, i, j) == Some(ValueId { step: e, node: x.binding.inputs[p].node }));
    let edge = l.aux_input_kinds[kind as int].edge;
    assert(key_edges(l).values[kind as int] == edge);
    assert(parent(x.world.step_graph, s, edge) == Some(e));
    assert(aux_input_edge(l, edge));
    lemma_rule_edges(x.world.operator_graph, l);
    assert(e.0 < x.world.step_graph.steps.len() && value_stage(
        l,
        x.world.step_graph.steps[e.0 as int].stage,
    )) by {
        reveal(steps_follow);
        assert(follows_value(l, edge, x.world.step_graph.steps[e.0 as int].stage));
    }
    assert(is_const(x.binding.inputs[p].group, value_group(kind)));
    k
}

} // verus!
