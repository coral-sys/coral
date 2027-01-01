//! **An operand that continues from the batch token before** (`Operand::Carry`), for the names
//! proof: `carry_members_exact`, the core's clause about it, at each batch token of a request's
//! piece.
//!
//! The operand's term is `t - starts[s] - 1`, for batch token `t` of batched request `s`, by the
//! word in the port's own name (`key_forms::later_token`). At the piece's first batch token it is
//! negative, and the operand has the port's member: the step before the piece, which is the step
//! before that batch token (`lemma_first_starts`). From the second one on it is not negative, and
//! the operand has what the batch token before computed. That one's step is the parent of this
//! one's on the edge between records (`lemma_later_goes_on`). The kernel may still read the port
//! there, but what it finds is of an older step of the same request
//! (`pieces::lemma_piece_ancestor`), so no fault of another request can reach the batch token.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::previous_steps::{carries_chain, lemma_item_row, lemma_row_parent};
#[cfg(verus_keep_ghost)]
use super::edges::session_edges;
#[cfg(verus_keep_ghost)]
use super::pieces::{lemma_piece_ancestor, lemma_piece_member, piece_at};
#[cfg(verus_keep_ghost)]
use super::windows::{lemma_window_one, NamedUnit};
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_plan_units::{
    key_forms::{pinned_word, later_token},
    paged_read::lemma_dims_one,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Item `i` of the unit, and the step that it computes.
// verus-lint: allow(no-new-open-spec): one record, named
pub(super) open spec fn batch_token_item(x: NamedUnit, i: int) -> ItemContext {
    ItemContext { args: x.args, names: x.names, m: x.memory, i, s: x.step(i)->Some_0 }
}

/// The sum of one word, times its coefficient.
proof fn lemma_one_word_sum(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>)
    requires
        ws.len() == 1,
    ensures
        sum_words(m, args, pt, ws, 1) == match word_value(m, args, pt, ws[0].1) {
            Some(y) => Some(ws[0].0 * y),
            None => None::<int>,
        },
{
    reveal_with_fuel(sum_words, 2);
}

/// The value of the operand's term, if the port's index has the value `v`: `i - v - 1`.
proof fn lemma_goes_on_term(m: Mem, args: Args, pin: PinRef, i: int, first: Affine, v: int)
    requires
        pin.get() matches Some(p) && pinned_at(m, args, p, i) is Some,
        pinned_word(first) && pin_eval(m, args, pin, seq![i], first) == Some(v),
    ensures
        pin_eval(m, args, pin, seq![i], later_token(first)) == Some(i - v - 1),
{
    let (c, s) = (later_token(first), pinned_at(m, args, pin.get()->Some_0, i)->Some_0);
    let (pt, w) = (pin_point(i, 0, s), first.words[0].1);
    assert(affine_pinned(c, 1)) by {
        reveal(affine_pinned);
        reveal(linear_pinned);
    }
    lemma_dims_one(args, pt, -1, 1, 0);
    assert(eval_linear(args, pt, first.linear) == Some(0int)) by {
        reveal_with_fuel(sum_terms, 1);
        reveal_with_fuel(sum_strides, 1);
    }
    lemma_one_word_sum(m, args, pt, first.words);
    lemma_one_word_sum(m, args, pt, c.words);
    assert(first.words[0] == (1int, w) && c.words[0] == (-1int, w));
    assert(seq![i][0] == i);
    reveal(pin_eval);
}

/// Batch token `r` of batched request `s` computes the step at its position in the request's chain.
pub(super) proof fn lemma_row_step(x: NamedUnit, bt: Batch, s: int, r: int)
    requires
        bt.wf() && rows_named(x.names, bt.den()),
        batch_token_key(x.binding.item_group, x.binding.item_index),
        0 <= s < bt.den().len() && 0 <= r < bt.den()[s].count,
        x.step(first_token_index(bt.den(), s) + r) is Some,
    ensures
        ({
            let c = bt.den()[s].chain;
            let at = c.len() - bt.den()[s].count + r;
            0 <= at < c.len() && x.step(first_token_index(bt.den(), s) + r) == Some(c[at])
        }),
{
    let (b, item) = (bt.den(), first_token_index(bt.den(), s) + r);
    bt.lemma_batch();
    assert(b[s].wf());
    assert(b[s].count <= b[s].chain.len()) by {
        reveal(BatchedRequest::wf);
    }
    lemma_item_row(x, item);
    lemma_position_names_step(b, StepId(0), s, b[s].chain.len() - b[s].count + r);
    lemma_rows_named(x.names, b, ItemKey { group: -2, index: item });
}

/// At the first batch token of a piece the port has the members that the schema reads.
proof fn lemma_first_starts(x: NamedUnit, g: StepSchema, bt: Batch, at: (int, int), gi: Input)
    requires
        bt.wf() && rows_named(x.names, bt.den()),
        batch_token_key(x.binding.item_group, x.binding.item_index),
        0 <= at.0 && 0 <= at.1 < bt.den().len() && 0 < bt.den()[at.1].count,
        piece_at(x, g, bt.den(), at.0, at.1, 0),
        x.step(first_token_index(bt.den(), at.1)) is Some,
        gi.window.edge == session_edges(g).back && gi.window.lo == 1 && gi.window.hi == Some(2nat)
            && gi.window.pick is Each,
        gi.source == x.binding.inputs[at.0].node,
    ensures
        port_members_exact(
            x.world,
            gi,
            x.contract,
            x.binding,
            batch_token_item(x, first_token_index(bt.den(), at.1)),
            at.0 as nat,
        ),
{
    let ((p, s), b) = (at, bt.den());
    let (i, old) = (first_token_index(b, s), b[s].chain.len() - b[s].count);
    lemma_row_step(x, bt, s, 0);
    lemma_window_one(x.world.step_graph, x.step(i)->Some_0, gi.window);
    reveal(piece_at);
    assert(x.step(i) == Some(b[s].chain[old]));
    assert forall|j: int|
        0 <= j < window_steps(
            x.world.step_graph,
            x.step(i)->Some_0,
            gi.window,
        ).len() implies #[trigger] member_id(x.memory, x.args, x.names, x.binding.inputs[p], i, j)
        == Some(
        ValueId {
            step: window_steps(x.world.step_graph, x.step(i)->Some_0, gi.window)[j],
            node: gi.source,
        },
    ) by {
        assert(j == 0 && old > 0);
    }
    reveal(port_members_exact);
}

/// If all members of a port are one value `one.0`, of the step `one.1` steps back, they are of the
/// item's own past.
proof fn lemma_one_step_past(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    it: ItemContext,
    p: nat,
    one: (ValueId, nat),
)
    requires
        one.1 >= 1,
        member_count(it.m, it.args, k.inputs[p as int], it.i) > 0 ==> ancestor(
            w.step_graph,
            it.s,
            gi.window.edge,
            one.1,
        ) == Some(one.0.step),
        forall|j: int|
            0 <= j < member_count(it.m, it.args, k.inputs[p as int], it.i) ==> #[trigger] member_id(
                it.m,
                it.args,
                it.names,
                b.inputs[p as int],
                it.i,
                j,
            ) == Some(one.0),
    ensures
        port_in_own_past(w, gi, k, b, it, p),
{
    reveal(port_in_own_past);
}

/// The port's member is of the batch token's own past, at every batch token of the piece.
proof fn lemma_port_past(x: NamedUnit, g: StepSchema, bt: Batch, at: (int, int, int), gi: Input)
    requires
        bt.wf() && rows_named(x.names, bt.den()) && batched_requests_in_step_graph(
            x.world.step_graph,
            g,
            SubmittedAs::Tokens(bt),
        ),
        carries_chain(g),
        batch_token_key(x.binding.item_group, x.binding.item_index),
        0 <= at.0 && 0 <= at.1 < bt.den().len() && 0 <= at.2 < bt.den()[at.1].count,
        piece_at(x, g, bt.den(), at.0, at.1, at.2),
        x.step(first_token_index(bt.den(), at.1) + at.2) is Some,
        gi.window.edge == session_edges(g).back,
    ensures
        port_in_own_past(
            x.world,
            gi,
            x.contract,
            x.binding,
            batch_token_item(x, first_token_index(bt.den(), at.1) + at.2),
            at.0 as nat,
        ),
{
    let ((p, s, r), b) = (at, bt.den());
    let i = first_token_index(b, s) + r;
    lemma_row_step(x, bt, s, r);
    lemma_piece_ancestor(x, g, bt, p, (s, r));
    let (it, key) = (batch_token_item(x, i), ItemKey { group: -3, index: first_token_index(b, s) });
    let v = ValueId { step: x.names[key], node: x.binding.inputs[p].node };
    assert(member_count(x.memory, x.args, x.contract.inputs[p], i) > 0 ==> b[s].chain.len()
        - b[s].count > 0) by {
        reveal(piece_at);
    }
    assert forall|j: int|
        0 <= j < member_count(
            it.m,
            it.args,
            x.contract.inputs[p],
            it.i,
        ) implies #[trigger] member_id(it.m, it.args, it.names, x.binding.inputs[p], it.i, j)
        == Some(v) by {
        lemma_piece_member(x, g, b, p, (s, r), j);
    }
    lemma_one_step_past(x.world, gi, x.contract, x.binding, it, p as nat, (v, (r + 1) as nat));
}

/// From the second batch token on, the one before it is the one step that the schema reads.
proof fn lemma_later_goes_on(x: NamedUnit, g: StepSchema, bt: Batch, at: (int, int), gi: Input)
    requires
        bt.wf() && rows_named(x.names, bt.den()) && batched_requests_in_step_graph(
            x.world.step_graph,
            g,
            SubmittedAs::Tokens(bt),
        ),
        carries_chain(g),
        batch_token_key(x.binding.item_group, x.binding.item_index),
        0 <= at.0 < bt.den().len() && 0 < at.1 < bt.den()[at.0].count,
        x.step(first_token_index(bt.den(), at.0) + at.1) is Some && x.step(
            first_token_index(bt.den(), at.0) + at.1 - 1,
        ) is Some,
        gi.window.edge == session_edges(g).back && gi.window.lo == 1 && gi.window.hi == Some(2nat)
            && gi.window.pick is Each,
    ensures
        ({
            let i = first_token_index(bt.den(), at.0) + at.1;
            window_steps(x.world.step_graph, x.step(i)->Some_0, gi.window) == seq![
                x.step(i - 1)->Some_0,
            ]
        }),
{
    let (s, r) = at;
    lemma_row_step(x, bt, s, r);
    lemma_row_step(x, bt, s, r - 1);
    lemma_row_parent(x.world.step_graph, g, bt, s, r);
    lemma_window_one(
        x.world.step_graph,
        x.step(first_token_index(bt.den(), s) + r)->Some_0,
        gi.window,
    );
}

/// **An operand that continues has, at batch token `at.2` of batched request `at.1`, what the
/// schema reads one step back**: the value of the batch token before, or at the piece's first batch
/// token the member of port `at.0`.
pub(super) proof fn lemma_goes_on_exact(
    x: NamedUnit,
    g: StepSchema,
    bt: Batch,
    at: (int, int, int),
    gi: Input,
)
    requires
        bt.wf() && rows_named(x.names, bt.den()) && batched_requests_in_step_graph(
            x.world.step_graph,
            g,
            SubmittedAs::Tokens(bt),
        ),
        carries_chain(g),
        batch_token_key(x.binding.item_group, x.binding.item_index),
        0 <= at.0 && 0 <= at.1 < bt.den().len() && 0 <= at.2 < bt.den()[at.1].count,
        piece_at(x, g, bt.den(), at.0, at.1, at.2) && pinned_word(x.binding.inputs[at.0].index),
        x.step(first_token_index(bt.den(), at.1) + at.2) is Some,
        at.2 > 0 ==> x.step(first_token_index(bt.den(), at.1) + at.2 - 1) is Some,
        gi.window.edge == session_edges(g).back && gi.window.lo == 1 && gi.window.hi == Some(2nat)
            && gi.window.pick is Each,
        gi.source == x.binding.inputs[at.0].node,
    ensures
        carry_members_exact(
            x.world,
            gi,
            x.contract,
            x.binding,
            batch_token_item(x, first_token_index(bt.den(), at.1) + at.2),
            at.0 as nat,
            later_token(x.binding.inputs[at.0].index),
        ),
{
    let ((p, s, r), b) = (at, bt.den());
    let i = first_token_index(b, s) + r;
    let first = x.binding.inputs[p].index;
    assert(pin_eval(x.memory, x.args, x.contract.inputs[p].pin, seq![i], later_token(first))
        == Some(r - 1)) by {
        assert(x.contract.inputs[p].pin.get() is Some && pinned_at(
            x.memory,
            x.args,
            x.contract.inputs[p].pin.get()->Some_0,
            i,
        ) is Some && pin_eval(x.memory, x.args, x.contract.inputs[p].pin, seq![i], first) == Some(
            first_token_index(b, s),
        )) by {
            reveal(piece_at);
        }
        lemma_goes_on_term(
            x.memory,
            x.args,
            x.contract.inputs[p].pin,
            i,
            first,
            first_token_index(b, s),
        );
    }
    if r > 0 {
        assert(first_token_index(b, s) >= 0) by {
            lemma_row_start_low(b, s);
        }
        lemma_later_goes_on(x, g, bt, (s, r), gi);
        lemma_port_past(x, g, bt, at, gi);
    } else {
        lemma_first_starts(x, g, bt, (p, s), gi);
    }
    reveal(carry_eval);
    reveal(carry_members_exact);
}

/// A batched request starts at a batch token whose index is not negative.
pub(super) proof fn lemma_row_start_low(b: Seq<BatchedRequest>, s: int)
    ensures
        first_token_index(b, s) >= 0,
    decreases s,
{
    if s > 0 {
        lemma_row_start_low(b, s - 1);
    }
}

} // verus!
