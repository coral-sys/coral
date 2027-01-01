//! That a window of a stage names each member once and exactly: the last step's, the one behind it,
//! the past ones and the fed ones.
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::last_step::{
    OneRequestInvocation, last_step_names, lemma_last_step_names,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    StepSchema, chain_window, lemma_chain_take, lemma_window_chain, lemma_window_ends,
};
#[cfg(verus_keep_ghost)]
use coral_math::blocks::closing_place;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
#[cfg(verus_keep_ghost)]
use coral_plan_units::bindings::shape_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_units::before_record::counts_before;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{before_own, block_end, from_token_word, takes_ends};
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_read::{last_members, token_first};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::lemma_window_after;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{*, Args, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{*, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::is_cur;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::edge_chain;
#[cfg(verus_keep_ghost)]
use super::{
    NamedUnit, count_of, exact_at, item_key, lemma_back_member, lemma_count_const,
    lemma_feed_member, lemma_load_member, lemma_members_end, lemma_own_key, lemma_past_member,
    lemma_pinned_member, lemma_pinned_val, member_key, member_of, members_are, pin_at,
};
#[cfg(verus_keep_ghost)]
use super::in_chain::{lemma_ends_members, lemma_ends_window};
#[cfg(verus_keep_ghost)]
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::super::edges::session_edges;
#[cfg(verus_keep_ghost)]
use super::super::feeds::{entry_named, fed_by, feed_at};
#[cfg(verus_keep_ghost)]
use super::super::items::lemma_var;
#[cfg(verus_keep_ghost)]
use super::super::pieces::of_piece;
#[cfg(verus_keep_ghost)]
use super::super::pins::lemma_request_word_pinned;
#[cfg(verus_keep_ghost)]
use super::super::previous_steps::previous_step_member_matches;
use vstd::prelude::*;

verus! {

/// The window that holds only the step itself.
pub(super) proof fn lemma_window_now(d: StepGraph, s: StepId, w: DepWindow)
    requires
        is_cur(w),
    ensures
        window_steps(d, s, w) == seq![s],
{
    assert(ancestor(d, s, w.edge, 0) == Some(s));
    assert(window_steps(d, s, w) =~= seq![s]);
}

/// The window that holds only the step one back.
pub(in crate::session::names) proof fn lemma_window_one(d: StepGraph, s: StepId, w: DepWindow)
    requires
        w.lo == 1 && w.hi == Some(2nat) && w.pick is Each,
    ensures
        window_steps(d, s, w) == match parent(d, s, w.edge) {
            Some(p) => seq![p],
            None => Seq::empty(),
        },
{
    reveal_with_fuel(ancestor, 2);
    reveal_with_fuel(depth, 1);
    let ws = window_steps(d, s, w);
    assert(ancestor(d, s, w.edge, 0) == Some(s));
    match parent(d, s, w.edge) {
        Some(p) => {
            assert(depth(d, s, w.edge) >= 1);
            assert(ancestor(d, s, w.edge, 1) == Some(p));
            assert(ws =~= seq![p]);
        },
        None => {
            assert(depth(d, s, w.edge) == 0);
            assert(ws =~= Seq::empty());
        },
    }
}

/// `Same`: the port has the item's key.
pub(super) proof fn lemma_same_exact(x: NamedUnit, i: int, p: int, k: ItemKey, gi: Input)
    requires
        shape_ok(x.contract, x.binding),
        item_key(x, i, k),
        x.binding.inputs[p].group == x.binding.item_group && x.binding.inputs[p].index
            == x.binding.item_index && x.binding.inputs[p].pin.get() is None,
        is_const(x.contract.inputs[p].members, 1),
        members_defined(x.memory, x.args, x.contract.inputs[p], i),
        is_cur(gi.window),
        gi.source == x.binding.inputs[p].node,
    ensures
        exact_at(x, i, p, x.names[k], gi),
{
    lemma_window_now(x.world.step_graph, x.names[k], gi.window);
    lemma_count_const(x.memory, x.args, x.contract.inputs[p], i, 1);
    lemma_own_key(x, p, i, 0, k);
}

/// `Load`: the port has the load step's key, and the load step is the parent of `s` on the window's
/// edge.
pub(super) proof fn lemma_load_exact(x: NamedUnit, i: int, p: int, s: StepId, gi: Input)
    requires
        load_key(x.binding.inputs[p].group, x.binding.inputs[p].index)
            && x.binding.inputs[p].pin.get() is None,
        is_const(x.contract.inputs[p].members, 1),
        members_defined(x.memory, x.args, x.contract.inputs[p], i),
        x.names.contains_key(ItemKey { group: -1, index: 0 }) && x.names[(ItemKey {
            group: -1,
            index: 0,
        })] == StepId(0),
        gi.window.lo == 1 && gi.window.hi == Some(2nat) && gi.window.pick is Each,
        parent(x.world.step_graph, s, gi.window.edge) == Some(StepId(0)),
        gi.source == x.binding.inputs[p].node,
    ensures
        exact_at(x, i, p, s, gi),
{
    lemma_window_one(x.world.step_graph, s, gi.window);
    lemma_count_const(x.memory, x.args, x.contract.inputs[p], i, 1);
    lemma_load_member(x, p, i, 0);
}

/// The steps that a window takes from a chain's last step back to the first: all of them, or those
/// that end a block of `block`. There are as many as closed blocks, and step `j` is the one that
/// ends block `j`.
pub(super) proof fn lemma_taken_ends(d: StepGraph, c: Seq<StepId>, w: DepWindow, block: u64)
    requires
        c.len() > 0 && is_chain_to(d, c.last(), w.edge, c),
        w.lo == 0 && w.hi is None && takes_ends(w.pick, block),
    ensures
        block >= 1,
        window_steps(d, c.last(), w).len() == c.len() as int / (block as int),
        forall|j: int|
            0 <= j < window_steps(d, c.last(), w).len() ==> #[trigger] window_steps(
                d,
                c.last(),
                w,
            )[j] == c[closing_place(block as int, j)],
{
    let k = block as int;
    vstd::arithmetic::div_mod::lemma_div_basics(c.len() as int);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(c.len() as int, k);
    if w.pick is Each {
        lemma_window_chain(d, c.last(), w, c);
        assert(chain_window(c, w) =~= c);
        assert forall|j: int| 0 <= j < c.len() implies closing_place(1, j) == j by {}
    } else {
        lemma_window_ends(d, c.last(), w, c, block as nat);
    }
}

/// Member `at.1` of item `at.0` of such a port, whose block ends at position `y` of the chain of
/// batched request `s`, is that step's value.
pub(super) proof fn lemma_end_member(
    x: NamedUnit,
    b: Seq<BatchedRequest>,
    p: int,
    block: int,
    at: (int, int),
    s: int,
    n: int,
)
    requires
        is_var(x.binding.inputs[p].group, Var::Dim(DimId(3))) && block_end(
            x.binding.inputs[p].index,
            block,
        ),
        x.binding.inputs[p].pin.get() is Some,
        rows_named(x.names, b),
        0 <= s < b.len() && b[s].wf(),
        0 <= closing_place(block, at.1) < b[s].chain.len(),
        pin_at(x, p, at.0, s, n),
    ensures
        member_of(x, p, at.0, at.1) == Some(
            ValueId {
                step: b[s].chain[closing_place(block, at.1)],
                node: x.binding.inputs[p].node,
            },
        ),
{
    let y = closing_place(block, at.1);
    lemma_position_names_step(b, StepId(0), s, y);
    lemma_rows_named(x.names, b, ItemKey { group: s, index: y });
    lemma_pinned_member(x, p, block, at, s, n);
}

/// `Chain`: the port's key is its batched request `at.0` and the end of the member's block, up to
/// position `at.1` of the request's chain, where `s` is.
pub(super) proof fn lemma_chain_exact(
    x: NamedUnit,
    b: Seq<BatchedRequest>,
    i: int,
    p: int,
    at: (int, int),
    gi: Input,
    block: u64,
)
    requires
        is_var(x.binding.inputs[p].group, Var::Dim(DimId(3))) && block_end(
            x.binding.inputs[p].index,
            block as int,
        ) && !before_own(x.contract.inputs[p].members) && !counts_before(
            x.contract.inputs[p].view,
            x.contract.inputs[p].members,
        ),
        x.binding.inputs[p].pin.get() is Some,
        rows_named(x.names, b),
        0 <= at.0 < b.len() && 0 <= at.1 < b[at.0].chain.len(),
        b[at.0].wf(),
        pin_at(x, p, i, at.0, at.1 + 1),
        gi.window.lo == 0 && gi.window.hi is None && takes_ends(gi.window.pick, block),
        is_chain_to(x.world.step_graph, b[at.0].chain.last(), gi.window.edge, b[at.0].chain),
        gi.source == x.binding.inputs[p].node,
    ensures
        exact_at(x, i, p, b[at.0].chain[at.1], gi),
{
    let (c, k) = (b[at.0].chain, block as int);
    let ws = window_steps(x.world.step_graph, c[at.1], gi.window);
    assert(!of_piece(x, p));
    lemma_ends_window(x.world.step_graph, c, at.1, gi.window, block);
    lemma_members_end(x.binding.inputs[p].index, k, at.1 + 1);
    lemma_ends_members(x, b, (i, p), at, k, ws);
    lemma_members_exact_at(x, i, p, c[at.1], gi, ws);
}

/// A term that is the member's number and a word is their sum.
pub(super) proof fn lemma_member_and_word(m: Mem, args: Args, a: Affine, pt: Point, y: int)
    requires
        from_token_word(a),
        pt.len() >= 2,
        word_value(m, args, pt, a.words[0].1) == Some(y),
    ensures
        eval_affine(m, args, pt, a) == Some(y + pt[1]),
{
    assert(eval_linear(args, pt, a.linear) == Some(pt[1])) by {
        lemma_var(
            m,
            args,
            pt,
            Affine { linear: a.linear, words: Seq::empty() },
            Var::Dim(DimId(1)),
        );
        reveal_with_fuel(sum_words, 1);
    }
    reveal_with_fuel(sum_words, 2);
    assert(a.words.len() == 1 && a.words[0] == (1int, a.words[0].1) && 1 * y == y);
}

/// The value of a term that is the member's number plus a word of the batch token, at member `at.1`
/// of item `at.0`, if the word is `y`.
pub(super) proof fn lemma_from_word(m: Mem, args: Args, a: Affine, at: (int, int, int), y: int)
    requires
        from_token_word(a),
        word_value(m, args, seq![at.0], a.words[0].1) == Some(y),
    ensures
        affine_pinned(a, 2),
        eval_affine(m, args, pin_point(at.0, at.1, at.2), a) == Some(y + at.1),
{
    lemma_request_word_pinned(m, args, a, at);
    lemma_member_and_word(m, args, a, pin_point(at.0, at.1, at.2), y);
    assert(affine_pinned(a, 2)) by {
        assert(a.linear.terms.len() == 1 && a.linear.terms[0] == (1int, Var::Dim(DimId(1))));
        assert(a.words.len() == 1);
    }
}

/// A pinned port whose name counts from a word of the batch token, first position `y`: member `j`
/// has position `y + j` of the pinned request.
pub(super) proof fn lemma_last_member(x: NamedUnit, p: int, at: (int, int), s: int, y: int)
    requires
        is_var(x.binding.inputs[p].group, Var::Dim(DimId(3))) && from_token_word(
            x.binding.inputs[p].index,
        ),
        x.binding.inputs[p].pin.get() matches Some(pin) && pinned_at(x.memory, x.args, pin, at.0)
            == Some(s),
        token_first(x.memory, x.args, x.binding.inputs[p], at.0) == Some(y),
        x.names.contains_key(ItemKey { group: s, index: y + at.1 }),
    ensures
        member_key(x, p, at.0, at.1, ItemKey { group: s, index: y + at.1 }),
{
    let ((i, j), t) = (at, x.binding.inputs[p]);
    lemma_pinned_val(x.memory, x.args, t.pin, t.group, (i, j, s), Var::Dim(DimId(3)));
    lemma_from_word(x.memory, x.args, t.index, (i, j, s), y);
}

/// The first position `y` that item `i` reads at a port that counts from it, for the batch token at
/// position `at.1` of the chain of batched request `at.0`. The port reads the last `window`
/// positions up to that one, or all of them if there are fewer.
pub(super) proof fn lemma_last_from(
    x: NamedUnit,
    p: int,
    i: int,
    at: (int, int),
    window: int,
) -> (y: int)
    requires
        is_var(x.binding.inputs[p].group, Var::Dim(DimId(3))) && from_token_word(
            x.binding.inputs[p].index,
        ) && x.binding.inputs[p].pin.get() is Some,
        pin_at(x, p, i, at.0, at.1 + 1),
        last_members(x.memory, x.args, x.contract.inputs[p], x.binding.inputs[p], i),
        window >= 1 && x.contract.inputs[p].view.bounds.len() >= 2
            && x.contract.inputs[p].view.bounds[1] == lin_c(window)
            && x.contract.inputs[p].members.words.len() == 3,
        0 <= at.1,
    ensures
        token_first(x.memory, x.args, x.binding.inputs[p], i) == Some(y),
        0 <= y <= at.1,
        count_of(x, p, i) == at.1 + 1 - y,
        y == if at.1 + 1 <= window {
            0
        } else {
            at.1 + 1 - window
        },
{
    assert(!of_piece(x, p));
    reveal(last_members);
    token_first(x.memory, x.args, x.binding.inputs[p], i)->Some_0
}

/// The window of the last steps up to position `k` of the chain `c`, if `y` is the first position
/// that it reaches: the steps at positions `y` to `k`.
pub(in crate::session::names) proof fn lemma_last_window(
    d: StepGraph,
    c: Seq<StepId>,
    k: int,
    gi: Input,
    y: int,
)
    requires
        0 <= k < c.len(),
        gi.window.lo == 0 && gi.window.pick is Each,
        gi.window.hi matches Some(w) && w >= 1 && y == if k + 1 <= w {
            0
        } else {
            k + 1 - w
        },
        looks_back(gi) ==> is_chain_to(d, c.last(), gi.window.edge, c),
    ensures
        window_steps(d, c[k], gi.window) == c.subrange(y, k + 1),
{
    if looks_back(gi) {
        lemma_chain_take(d, c.last(), gi.window.edge, c, k);
        lemma_window_chain(d, c[k], gi.window, c.take(k + 1));
        assert(window_steps(d, c[k], gi.window) =~= c.subrange(y, k + 1));
    } else {
        // A window of one step is the step itself, along any edge.
        lemma_window_now(d, c[k], gi.window);
        assert(seq![c[k]] =~= c.subrange(y, k + 1));
    }
}

/// The members of a pinned port that counts from position `y` of the request's chain, up to
/// position `at.1`: the steps at these positions.
pub(super) proof fn lemma_last_members(
    x: NamedUnit,
    b: Seq<BatchedRequest>,
    i: int,
    p: int,
    at: (int, int),
    y: int,
)
    requires
        is_var(x.binding.inputs[p].group, Var::Dim(DimId(3))) && from_token_word(
            x.binding.inputs[p].index,
        ),
        x.binding.inputs[p].pin.get() matches Some(pin) && pinned_at(x.memory, x.args, pin, i)
            == Some(at.0),
        token_first(x.memory, x.args, x.binding.inputs[p], i) == Some(y),
        rows_named(x.names, b),
        0 <= at.0 < b.len() && 0 <= y <= at.1 < b[at.0].chain.len(),
        b[at.0].wf(),
    ensures
        members_are(x, i, p, b[at.0].chain.subrange(y, at.1 + 1)),
{
    let c = b[at.0].chain.subrange(y, at.1 + 1);
    assert forall|j: int| 0 <= j < c.len() implies #[trigger] member_of(x, p, i, j) == Some(
        ValueId { step: c[j], node: x.binding.inputs[p].node },
    ) by {
        lemma_position_names_step(b, StepId(0), at.0, y + j);
        lemma_rows_named(x.names, b, ItemKey { group: at.0, index: y + j });
        lemma_last_member(x, p, (i, j), at.0, y);
    }
    reveal(members_are);
}

/// If a port has as many members as the window has steps, and they are those steps, `exact_at`
/// holds.
pub(super) proof fn lemma_members_exact_at(
    x: NamedUnit,
    i: int,
    p: int,
    s: StepId,
    gi: Input,
    c: Seq<StepId>,
)
    requires
        window_steps(x.world.step_graph, s, gi.window) == c && count_of(x, p, i) == c.len(),
        members_are(x, i, p, c) && gi.source == x.binding.inputs[p].node,
    ensures
        exact_at(x, i, p, s, gi),
{
    reveal(members_are);
}

/// `Window`: the port's key is its batched request `at.0` and the last positions up to position
/// `at.1` of the request's chain, where `s` is.
pub(super) proof fn lemma_last_exact(
    x: NamedUnit,
    b: Seq<BatchedRequest>,
    i: int,
    p: int,
    at: (int, int),
    gi: Input,
)
    requires
        is_var(x.binding.inputs[p].group, Var::Dim(DimId(3))) && from_token_word(
            x.binding.inputs[p].index,
        ),
        x.binding.inputs[p].pin.get() is Some,
        rows_named(x.names, b),
        0 <= at.0 < b.len() && 0 <= at.1 < b[at.0].chain.len(),
        b[at.0].wf(),
        pin_at(x, p, i, at.0, at.1 + 1),
        last_members(x.memory, x.args, x.contract.inputs[p], x.binding.inputs[p], i),
        gi.window.lo == 0 && gi.window.pick is Each,
        gi.window.hi matches Some(w) && w >= 1 && x.contract.inputs[p].view.bounds.len() >= 2
            && x.contract.inputs[p].view.bounds[1] == lin_c(w as int)
            && x.contract.inputs[p].members.words.len() == 3,
        looks_back(gi) ==> is_chain_to(
            x.world.step_graph,
            b[at.0].chain.last(),
            gi.window.edge,
            b[at.0].chain,
        ),
        gi.source == x.binding.inputs[p].node,
    ensures
        exact_at(x, i, p, b[at.0].chain[at.1], gi),
{
    assert(!of_piece(x, p));
    let y = lemma_last_from(x, p, i, at, gi.window.hi->Some_0 as int);
    lemma_last_window(x.world.step_graph, b[at.0].chain, at.1, gi, y);
    lemma_last_members(x, b, i, p, at, y);
    lemma_members_exact_at(x, i, p, b[at.0].chain[at.1], gi, b[at.0].chain.subrange(y, at.1 + 1));
}

/// `Back`: the port's key is the step before the record's one step.
pub(super) proof fn lemma_back_exact(
    x: NamedUnit,
    r: OneRequestInvocation,
    i: int,
    p: int,
    s: StepId,
    gi: Input,
)
    requires
        is_const(x.binding.inputs[p].group, -3) && x.binding.inputs[p].index == x.binding.item_index
            && batch_token_key(x.binding.item_group, x.binding.item_index),
        x.binding.inputs[p].pin.get() is None,
        i == 0,
        x.names == last_step_names(r, StepId(0)),
        count_of(x, p, i) == if r.back is Some {
            1int
        } else {
            0
        },
        gi.window.lo == 1 && gi.window.hi == Some(2nat) && gi.window.pick is Each,
        parent(x.world.step_graph, s, gi.window.edge) == r.back,
        gi.source == x.binding.inputs[p].node,
    ensures
        exact_at(x, i, p, s, gi),
{
    lemma_window_one(x.world.step_graph, s, gi.window);
    lemma_last_step_names(r, StepId(0));
    if r.back is Some {
        lemma_back_member(x, p, i, 0);
    }
}

/// `Back`, in a record of tokens: the port's key is the step before `s`, if the batch token has
/// one.
pub(super) proof fn lemma_carried_exact(
    x: NamedUnit,
    g: StepSchema,
    i: int,
    p: int,
    s: StepId,
    gi: Input,
)
    requires
        is_const(x.binding.inputs[p].group, -3) && x.binding.inputs[p].index == x.binding.item_index
            && batch_token_key(x.binding.item_group, x.binding.item_index),
        x.binding.inputs[p].pin.get() is None,
        x.step(i) == Some(s) && previous_step_member_matches(x, g, p, i),
        session_edges(g).back == gi.window.edge,
        gi.window.lo == 1 && gi.window.hi == Some(2nat) && gi.window.pick is Each,
        gi.source == x.binding.inputs[p].node,
    ensures
        exact_at(x, i, p, s, gi),
{
    lemma_window_one(x.world.step_graph, s, gi.window);
    if parent(x.world.step_graph, s, gi.window.edge) is Some {
        lemma_back_member(x, p, i, 0);
    }
}

/// The window of every step before `s` is the chain `c` of the step before it.
pub(super) proof fn lemma_past_window(d: StepGraph, s: StepId, w: DepWindow, c: Seq<StepId>)
    requires
        w.lo == 1 && w.hi is None && w.pick is Each,
        c.len() > 0 && is_chain_to(d, c.last(), w.edge, c),
        parent(d, s, w.edge) == Some(c.last()),
    ensures
        window_steps(d, s, w) == c,
{
    let whole = DepWindow { edge: w.edge, lo: 0, hi: None, pick: Pick::Each };
    assert(w == DepWindow { edge: w.edge, lo: 1, hi: None, pick: Pick::Each });
    lemma_window_after(d, w.edge, s, c.last());
    reveal(edge_chain);
    lemma_window_chain(d, c.last(), whole, c);
    assert(chain_window(c, whole) =~= c);
}

/// `Past`: the port's key is the positions of the request's input, before the record's one step.
pub(super) proof fn lemma_past_exact(
    x: NamedUnit,
    r: OneRequestInvocation,
    i: int,
    p: int,
    s: StepId,
    gi: Input,
)
    requires
        is_const(x.binding.inputs[p].group, 0) && is_var(
            x.binding.inputs[p].index,
            Var::Dim(DimId(1)),
        ),
        x.binding.inputs[p].pin.get() is None,
        x.names == last_step_names(r, StepId(0)),
        count_of(x, p, i) == r.input.len(),
        gi.window.lo == 1 && gi.window.hi is None && gi.window.pick is Each,
        r.input.len() > 0 && is_chain_to(
            x.world.step_graph,
            r.input.last(),
            gi.window.edge,
            r.input,
        ),
        parent(x.world.step_graph, s, gi.window.edge) == Some(r.input.last()),
        gi.source == x.binding.inputs[p].node,
    ensures
        exact_at(x, i, p, s, gi),
{
    lemma_past_window(x.world.step_graph, s, gi.window, r.input);
    lemma_last_step_names(r, StepId(0));
    assert forall|j: int| 0 <= j < r.input.len() implies #[trigger] member_of(x, p, i, j) == Some(
        ValueId { step: r.input[j], node: gi.source },
    ) by {
        lemma_past_member(x, p, i, j);
    }
}

/// `Feed`: the port's key is the entry that holds the output of the step before `s`, if the batch
/// token reads one on the GPU.
pub(super) proof fn lemma_feed_exact(
    x: NamedUnit,
    g: StepSchema,
    i: int,
    p: int,
    s: StepId,
    gi: Input,
)
    requires
        is_const(x.binding.inputs[p].group, -4) && token_word(x.binding.inputs[p].index),
        x.binding.inputs[p].pin.get() is None,
        x.step(i) == Some(s) && feed_at(x, g, p, i),
        session_edges(g).feed == Some(gi.window.edge),
        gi.window.lo == 1 && gi.window.hi == Some(2nat) && gi.window.pick is Each,
        gi.source == x.binding.inputs[p].node,
    ensures
        exact_at(x, i, p, s, gi),
{
    lemma_window_one(x.world.step_graph, s, gi.window);
    if let Some(q) = parent(x.world.step_graph, s, gi.window.edge) {
        assert(fed_by(x.world.step_graph, g, s) == Some(q));
        let at = choose|at: int| #[trigger] entry_named(x, p, i, at, q);
        lemma_feed_member(x, p, i, 0, at, q);
    }
}

} // verus!
