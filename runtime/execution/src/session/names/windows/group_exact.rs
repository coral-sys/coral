//! **The members of the ports that only a plan with groups has**: they are the window that the
//! graph reads, and each names an instantiated value, for three forms of a key.
//!
//! A port that reads the batch token's whole group (`PortReach::Group`): the positions from the
//! first one that the batch token reads to the end of its group are the steps of the graph's window
//! (`lemma_group_window`).
//!
//! A port that reads the chain or its last steps over such a window (`PortReach::Alone`), in a unit
//! whose batch tokens are each alone in their group. There the window with the group and the window
//! without it have the same steps (`lemma_lone_window`), so the read is proved like one of the
//! chain or of its last steps.
//!
//! A port that names the batch token by its request and position (`by_its_place`): the key is that
//! of the batch token's own step.
//!
//! What the words of the batch tokens say is a premise (`groups_held`).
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
use coral_plan_units::bind_graph::body_ok;
#[cfg(verus_keep_ghost)]
use crate::session::names::group_window::{group_at, lemma_group_window};
#[cfg(verus_keep_ghost)]
use crate::session::names::groups_held::{
    reads_group_of_batch_token, lemma_reads_group_of_batch_token, lemma_batch_token_alone_in_group,
    lemma_reads_place_of_batch_token, place_of, reads_place_of_batch_token, reads_from,
    batch_token_in_unit,
};
#[cfg(verus_keep_ghost)]
use crate::session::names::lone_window::{alone, lemma_lone_window, text_window};

verus! {

// ---------------------------------------------------------------- Rows
/// In a record of tokens and a unit whose items are the batch tokens, item `i` has a batched
/// request, an index among its batch tokens, and a position in the request's chain. The chain is
/// the one up to the request's last step on the input edge.
proof fn lemma_group_item(x: NamedUnit, rec: InvocationWithGraph, n: KeyParts, i: int) -> (at: (
    int,
    int,
    int,
))
    requires
        given(x, rec, n) && of_tokens(rec.kind),
        0 <= i < x.items() && x.contract.inputs.len() > 0,
        batch_token_key(x.binding.item_group, x.binding.item_index),
    ensures
        ({
            let b = rec.kind->Tokens_0.den();
            &&& batch_token_in_unit(x, b, at.0, at.1) && first_token_index(b, at.0) + at.1 == i
                && at.2 == place_of(b, at.0, at.1)
            &&& 0 <= at.2 < b[at.0].chain.len() && b[at.0].wf() && rows_named(x.names, b)
            &&& x.step(i) == Some(b[at.0].chain[at.2])
            &&& is_chain_to(
                x.world.step_graph,
                b[at.0].chain.last(),
                session_edges(rec.step_schema).input,
                b[at.0].chain,
            )
        }),
{
    lemma_given_step(x, rec, n, i);
    lemma_given_tokens(x, rec, n);
    let b = rec.kind->Tokens_0.den();
    let k = lemma_item_key(x, i);
    lemma_range_key(x.binding.item_group, x.binding.item_index);
    let at = lemma_batch_token_of_item(x, rec.kind, i, k);
    lemma_batched_requests_lines(x.world.step_graph, rec.step_schema, rec.kind);
    assert(b[at.0].chain.len() > 0);
    (at.0, i - first_token_index(b, at.0), at.1)
}

/// Operand `at.2` of body node `at.1` reads port `p` through a window that includes the batch
/// token's group.
// verus-lint: allow(no-new-open-spec): the premise of the lemmas of this file, which the window lemmas show of an operand
pub(super) open spec fn reads_group_at(
    x: NamedUnit,
    at: (int, int, int),
    p: int,
    gi: Input,
) -> bool {
    let (i, bi, a) = at;
    &&& 0 <= i < x.items() && 0 <= bi < x.contract.body.len() && 0 <= a
        < x.contract.body[bi].args.len()
    &&& 0 <= p < x.contract.inputs.len() && x.binding.inputs.len() == x.contract.inputs.len()
    &&& x.contract.body[bi].args[a] == Operand::Input(p as nat) && gi
        == x.world.operator_graph.nodes[x.binding.body_nodes[bi]].inputs[a]
    &&& gi.source == x.binding.inputs[p].node
}

// ---------------------------------------------------------------- A row's whole group
/// What is given of a port with a key of a group: every item of its unit is a batch token, and what
/// the words of the batch tokens say of their groups is held. For a port of today's form it is held
/// of each batch token alone.
proof fn lemma_group_given(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    p: int,
    r: PortReach,
)
    requires
        given(x, rec, n) && of_tokens(rec.kind),
        0 <= p < x.contract.inputs.len() && x.binding.inputs.len() == x.contract.inputs.len(),
        r is Group || r is Alone,
        keyed(x, n, p, r),
    ensures
        groups_held(x, rec.step_schema, rec.kind),
        batch_token_key(x.binding.item_group, x.binding.item_index),
        is_var(x.binding.inputs[p].group, Var::Dim(DimId(3))),
        x.binding.inputs[p].pin.get() is Some,
        r is Group ==> of_group(x, p),
        r is Alone ==> steps_alone(x.binding),
{
}

/// A port that reads a batch token's group has the members of its window.
proof fn lemma_group_read(
    x: NamedUnit,
    g: StepSchema,
    b: Seq<BatchedRequest>,
    at: (int, int, int),
    p: int,
    gi: Input,
    of: (int, int),
)
    requires
        reads_group_at(x, at, p, gi),
        reads_group_of_batch_token(x, g, b, p, of.0, of.1),
        first_token_index(b, of.0) + of.1 == at.0,
        0 <= of.0 < b.len() && b[of.0].wf() && rows_named(x.names, b),
        0 <= place_of(b, of.0, of.1) < b[of.0].chain.len(),
        is_chain_to(
            x.world.step_graph,
            b[of.0].chain.last(),
            session_edges(g).input,
            b[of.0].chain,
        ),
        is_var(x.binding.inputs[p].group, Var::Dim(DimId(3))) && of_group(x, p),
        gi.window.edge == session_edges(g).input && gi.window.lo == 0 && gi.window.pick is Group,
    ensures
        exact_at(x, at.0, p, b[of.0].chain[place_of(b, of.0, of.1)], gi),
{
    let ((i, bi, a), (s, t)) = (at, of);
    let (c, k) = (b[s].chain, place_of(b, s, t));
    let y = token_first(x.memory, x.args, x.binding.inputs[p], i)->Some_0;
    let (f, z) = choose|f: int, z: int| #[trigger]
        group_at(x.world.step_graph, c, k, f, z) && count_of(x, p, i) == z + 1 - y && reads_from(
            x,
            p,
            k,
            f,
            y,
        );
    assert(x.contract.body[bi].args[a] == Operand::Input(p as nat));
    lemma_group_window(x.world.step_graph, c, gi.window, k, f, z);
    lemma_last_members(x, b, i, p, (s, z), y);
    lemma_members_exact_at(x, i, p, c[k], gi, c.subrange(y, z + 1));
}

/// `Group`: the port has the batch token's request as pin. Its members are the positions from the
/// first one that the window reaches, or the group's first if that is earlier, to the group's last.
pub(super) proof fn lemma_group_exact(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    at: (int, int, int),
    p: int,
    gi: Input,
    r: PortReach,
)
    requires
        given(x, rec, n) && of_tokens(rec.kind),
        reads_group_at(x, at, p, gi),
        looks_back(gi) ==> earlier_step_edge(
            session_edges(rec.step_schema),
            record_kind(rec.kind),
            x.binding.inputs[p].group,
        ) == Some(gi.window.edge),
        r is Group && keyed(x, n, p, r) && reaches(n, r, gi.window),
    ensures
        x.step(at.0) matches Some(s) && exact_at(x, at.0, p, s, gi),
{
    let b = rec.kind->Tokens_0.den();
    lemma_group_given(x, rec, n, p, r);
    let (s, t, k) = lemma_group_item(x, rec, n, at.0);
    assert(gi.window.edge == session_edges(rec.step_schema).input) by {
        reveal(earlier_step_edge);
    }
    lemma_reads_group_of_batch_token(x, rec.step_schema, rec.kind, p, s, t);
    lemma_group_read(x, rec.step_schema, b, at, p, gi, (s, t));
}

/// Where a group's read begins: its request `at.0`, which the port's pin names, and the position
/// `at.1` there. All its members are positions of the request.
proof fn lemma_group_begins(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    r: PortReach,
) -> (at: (int, int))
    requires
        given(x, rec, n) && of_tokens(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len(),
        r is Group && keyed(x, n, p, r),
    ensures
        group_begins(x, rec.kind->Tokens_0.den(), p, i, at),
{
    let b = rec.kind->Tokens_0.den();
    let (s, t, k) = lemma_group_item(x, rec, n, i);
    lemma_reads_group_of_batch_token(x, rec.step_schema, rec.kind, p, s, t);
    let y = token_first(x.memory, x.args, x.binding.inputs[p], i)->Some_0;
    let (f, z) = choose|f: int, z: int| #[trigger]
        group_at(x.world.step_graph, b[s].chain, k, f, z) && count_of(x, p, i) == z + 1 - y
            && reads_from(x, p, k, f, y);
    reveal(group_begins);
    (s, y)
}

/// What `lemma_group_begins` says of one item.
#[verifier::opaque]
spec fn group_begins(x: NamedUnit, b: Seq<BatchedRequest>, p: int, i: int, at: (int, int)) -> bool {
    &&& is_var(x.binding.inputs[p].group, Var::Dim(DimId(3))) && from_token_word(
        x.binding.inputs[p].index,
    )
    &&& x.binding.inputs[p].pin.get() matches Some(pin) && pinned_at(x.memory, x.args, pin, i)
        == Some(at.0)
    &&& token_first(x.memory, x.args, x.binding.inputs[p], i) == Some(at.1) && rows_named(
        x.names,
        b,
    )
    &&& 0 <= at.0 < b.len() && b[at.0].wf() && 0 <= at.1 && at.1 + count_of(x, p, i)
        <= b[at.0].chain.len()
}

/// A member of such a read is a position of the request, which the record names.
proof fn lemma_group_member(
    x: NamedUnit,
    b: Seq<BatchedRequest>,
    p: int,
    of: (int, int),
    at: (int, int),
)
    requires
        group_begins(x, b, p, of.0, at) && 0 <= of.1 < count_of(x, p, of.0),
    ensures
        member_key(x, p, of.0, of.1, ItemKey { group: at.0, index: at.1 + of.1 }) && at.0 >= 0,
{
    reveal(group_begins);
    lemma_position_names_step(b, StepId(0), at.0, at.1 + of.1);
    lemma_rows_named(x.names, b, ItemKey { group: at.0, index: at.1 + of.1 });
    lemma_last_member(x, p, of, at.0, at.1);
}

/// The key of a member of a group's read: a position of the pinned request, which may come after
/// the batch token.
pub(super) proof fn lemma_group_use(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    j: int,
    r: PortReach,
) -> (key: ItemKey)
    requires
        given(x, rec, n) && of_tokens(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len() && 0 <= j < count_of(x, p, i),
        r is Group && keyed(x, n, p, r),
    ensures
        member_key(x, p, i, j, key),
        key.group >= 0,
{
    let (s, y) = lemma_group_begins(x, rec, n, i, p, r);
    lemma_group_member(x, rec.kind->Tokens_0.den(), p, (i, j), (s, y));
    ItemKey { group: s, index: y + j }
}

// ---------------------------------------------------------------- Rows that are alone
/// The reach of an `Alone` port, as a read of the chain up to the batch token.
spec fn as_text(r: PortReach) -> PortReach {
    match r->Alone_window {
        None => PortReach::Chain { block: 1 },
        Some(window) => PortReach::Window { window },
    }
}

/// The key of such a port is that of a read of the chain, or of its last steps.
proof fn lemma_alone_keyed(x: NamedUnit, n: KeyParts, p: int, r: PortReach)
    requires
        r is Alone && keyed(x, n, p, r),
    ensures
        as_text(r) is Chain || as_text(r) is Window,
        keyed(x, n, p, as_text(r)),
{
}

/// The row's step is alone in its group, in a unit that has a port of today's form with a pin.
proof fn lemma_alone_step(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    r: PortReach,
)
    requires
        given(x, rec, n) && of_tokens(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len(),
        r is Alone && keyed(x, n, p, r),
    ensures
        x.step(i) matches Some(s) && alone(x.world.step_graph, s),
{
    lemma_group_given(x, rec, n, p, r);
    let (s, t, k) = lemma_group_item(x, rec, n, i);
    lemma_batch_token_alone_in_group(x, rec.step_schema, rec.kind, s, t);
}

/// So the group's window has the steps of the text's there.
proof fn lemma_alone_window(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    w: DepWindow,
    r: PortReach,
)
    requires
        given(x, rec, n) && of_tokens(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len(),
        r is Alone && keyed(x, n, p, r) && reaches(n, r, w),
    ensures
        x.step(i) matches Some(s) && window_steps(x.world.step_graph, s, w) == window_steps(
            x.world.step_graph,
            s,
            text_window(w),
        ),
{
    lemma_alone_step(x, rec, n, i, p, r);
    let st = x.step(i)->Some_0;
    if w.edge == x.world.step_graph.group {
        lemma_lone_window(x.world.step_graph, st, w);
    } else {
        assert(past_steps(x.world.step_graph, st, w) =~= past_steps(
            x.world.step_graph,
            st,
            text_window(w),
        ));
    }
}

/// The port read as one of the chain or of its last steps: it has the members of the text's window.
proof fn lemma_alone_text(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    gi: Input,
    r: PortReach,
)
    requires
        given(x, rec, n) && of_tokens(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len(),
        gi.source == x.binding.inputs[p].node,
        looks_back(gi) ==> earlier_step_edge(
            session_edges(rec.step_schema),
            record_kind(rec.kind),
            x.binding.inputs[p].group,
        ) == Some(gi.window.edge),
        r is Alone && keyed(x, n, p, r) && reaches(n, r, gi.window),
    ensures
        x.step(i) matches Some(s) && exact_at(
            x,
            i,
            p,
            s,
            Input { window: text_window(gi.window), ..gi },
        ),
{
    lemma_alone_keyed(x, n, p, r);
    lemma_kept_exact(x, rec, n, i, p, Input { window: text_window(gi.window), ..gi }, as_text(r));
}

/// Members that are right for one window are right for another with the same steps.
proof fn lemma_same_window(x: NamedUnit, i: int, p: int, s: StepId, gi: Input, w: DepWindow)
    requires
        exact_at(x, i, p, s, Input { window: w, ..gi }),
        window_steps(x.world.step_graph, s, gi.window) == window_steps(x.world.step_graph, s, w),
    ensures
        exact_at(x, i, p, s, gi),
{
}

/// `Alone`: the batch token is a group of its own, so the window with the group has the steps of
/// the window without it, and the port is read as one of the chain or of its last steps.
pub(super) proof fn lemma_alone_exact(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    gi: Input,
    r: PortReach,
)
    requires
        given(x, rec, n) && of_tokens(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len(),
        gi.source == x.binding.inputs[p].node,
        looks_back(gi) ==> earlier_step_edge(
            session_edges(rec.step_schema),
            record_kind(rec.kind),
            x.binding.inputs[p].group,
        ) == Some(gi.window.edge),
        r is Alone && keyed(x, n, p, r) && reaches(n, r, gi.window),
    ensures
        x.step(i) matches Some(s) && exact_at(x, i, p, s, gi),
{
    lemma_alone_text(x, rec, n, i, p, gi, r);
    lemma_alone_window(x, rec, n, i, p, gi.window, r);
    lemma_same_window(x, i, p, x.step(i)->Some_0, gi, text_window(gi.window));
}

/// The key of a member of such a read.
pub(super) proof fn lemma_alone_use(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    j: int,
    r: PortReach,
) -> (key: ItemKey)
    requires
        given(x, rec, n) && of_tokens(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && 0 <= j < count_of(x, p, i),
        r is Alone && keyed(x, n, p, r),
    ensures
        member_key(x, p, i, j, key),
        key.group >= 0,
{
    lemma_alone_keyed(x, n, p, r);
    let t = as_text(r);
    lemma_kept_use(x, rec, n, i, p, j, t)
}

// ---------------------------------------------------------------- A row named by its place
/// A unit with a port that names batch tokens by position runs only in a record of tokens: some
/// operand of it reads a group, and no other record allows that.
proof fn lemma_place_tokens(x: NamedUnit, rec: InvocationWithGraph, n: KeyParts, i: int, p: int)
    requires
        given(x, rec, n),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len(),
        by_its_place(x, p),
    ensures
        of_tokens(rec.kind),
{
    reveal(operand_follows);
    let ns = x.world.operator_graph.nodes;
    let (bi, a) = choose|bi: int, a: int|
        #![trigger ns[x.binding.body_nodes[bi]].inputs[a]]
        0 <= bi < x.binding.body_nodes.len() && ns.contains_key(x.binding.body_nodes[bi]) && 0 <= a
            < ns[x.binding.body_nodes[bi]].inputs.len()
            && ns[x.binding.body_nodes[bi]].inputs[a].window.pick is Group;
    lemma_given_checked(x, rec, n);
    assert(x.binding.body_nodes.len() == x.contract.body.len()) by {
        reveal(shape_ok);
    }
    assert(ns[x.binding.body_nodes[bi]].inputs.len() == x.contract.body[bi].args.len()) by {
        reveal(graph_ok);
        reveal(body_ok);
        assert(body_ok(ns, x.world.operator_graph.kinds, x.contract, x.binding, bi));
    }
    lemma_graph_ok(x.world.operator_graph, x.contract, x.binding);
    assert(operand_follows(x.world.operator_graph, x.contract, x.binding, bi, a));
    reveal(coral_spec::execution::kernel_contract::carry_follows);
    if x.contract.body[bi].args[a] is Extended {
        let _port = crate::session::names::extends::lemma_extended_port(x, rec, n, (i, bi, a));
    }
    if let Operand::Input(q) = x.contract.body[bi].args[a] {
        lemma_ports_named(x, rec, n, i, q as int);
        let r = lemma_keyed(x, n, record_kind(rec.kind), q as int);
        assert(reaches(n, r, ns[x.binding.body_nodes[bi]].inputs[a].window)) by {
            reveal(read_with);
        }
        lemma_kind_of_port(x, rec, n, i, q as int, r);
    }
}

/// Every member of a port that names the batch token by its position is the batch token's own step.
proof fn lemma_place_member(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    j: int,
)
    requires
        given(x, rec, n),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len(),
        by_its_place(x, p) && x.binding.inputs[p].pin.get() is None,
    ensures
        x.step(i) matches Some(s) && member_of(x, p, i, j) == Some(
            ValueId { step: s, node: x.binding.inputs[p].node },
        ),
{
    lemma_place_tokens(x, rec, n, i, p);
    let b = rec.kind->Tokens_0.den();
    let (s, t, k) = lemma_group_item(x, rec, n, i);
    lemma_reads_place_of_batch_token(x, rec.step_schema, rec.kind, p, s, t);
    lemma_row_word_member(x.memory, x.args, x.binding.inputs[p].group, i, j);
    lemma_row_word_member(x.memory, x.args, x.binding.inputs[p].index, i, j);
    lemma_position_names_step(b, StepId(0), s, k);
    lemma_rows_named(x.names, b, ItemKey { group: s, index: k });
}

/// A term that is one word of the batch token has the same value at each of its members.
proof fn lemma_row_word_member(m: Mem, args: Args, a: Affine, i: int, j: int)
    requires
        token_word(a),
    ensures
        eval_affine(m, args, seq![i, j], a) == eval_affine(m, args, seq![i], a),
{
    let ix = a.words[0].1.index;
    reveal_with_fuel(sum_words, 2);
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    assert(eval_linear(args, seq![i, j], ix) == eval_linear(args, seq![i], ix));
    assert(word_value(m, args, seq![i, j], a.words[0].1) == word_value(
        m,
        args,
        seq![i],
        a.words[0].1,
    ));
}

/// `Same`, by the batch token's position: the port's one member is the batch token's own step.
pub(super) proof fn lemma_place_exact(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    gi: Input,
)
    requires
        given(x, rec, n),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len(),
        by_its_place(x, p) && keyed(x, n, p, PortReach::Same),
        reaches(n, PortReach::Same, gi.window) && gi.source == x.binding.inputs[p].node,
    ensures
        x.step(i) matches Some(s) && exact_at(x, i, p, s, gi),
{
    assert(!by_its_rows(x, n, p)) by {
        reveal(by_its_rows);
    }
    lemma_place_member(x, rec, n, i, p, 0);
    lemma_window_now(x.world.step_graph, x.step(i)->Some_0, gi.window);
    assert(members_defined(x.memory, x.args, x.contract.inputs[p], i));
    lemma_count_const(x.memory, x.args, x.contract.inputs[p], i, 1);
}

/// The use of such a member is the batch token's own, and the stage of its step serves it.
pub(super) proof fn lemma_place_use(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    stages: Seq<StageUses>,
    at: (int, int, int),
    own: ItemKey,
) -> (u: Use)
    requires
        given(x, rec, n) && names_serve(x.world, stages, x.names),
        0 <= at.0 < x.items() && 0 <= at.1 < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len(),
        by_its_place(x, at.1) && keyed(x, n, at.1, PortReach::Same),
        item_key(x, at.0, own),
    ensures
        member_key(x, at.1, at.0, at.2, own),
        names_step_as(x.binding, x.binding.inputs[at.1].group, x.binding.inputs[at.1].index, u),
        serves(x.world, stages, x.names[own], u),
{
    assert(!by_its_rows(x, n, at.1)) by {
        reveal(by_its_rows);
    }
    lemma_place_member(x, rec, n, at.0, at.1, at.2);
    lemma_row_item(x, at.0, own);
    reveal(names_serve);
    Use::BatchToken
}

} // verus!
