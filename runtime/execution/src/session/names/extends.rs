//! **An operand that goes on with the record's own values** (`Operand::Extended`), for the names
//! proof: `extended_members_exact`, the core's clause about it, at each batch token of a request's
//! piece.
//!
//! A unit that runs a whole step has a port with the positions that a request had before the record
//! (`PortReach::BeforeRecord`), and computes the values of the record's own positions itself. The
//! operand of batch token `r` of batched request `s` has the port's members, and after them the
//! values of the batch tokens of the same request that follow them, up to `r` (`before_record_at`).
//!
//! The graph reads every step of the request's chain up to the batch token's own, or behind a
//! window the last ones, from step `y` on, or of the whole chain those that each end a block of `k`
//! steps (`lemma_request_window`). One list of steps has all three (`read_steps`). The first of
//! them are the port's members. The others are the record's: the item that computed member `j` is
//! as many items behind the request's first one as its step is behind the first of the record
//! (`lemma_own_items`), so no item of another request is among them. Over blocks an operand may
//! have no member of the record at all, and then nothing is said of an item.
//!
//! The graph of a model that takes images lets the operand read the token's whole group. The unit
//! then says that its batch tokens are each alone in their group (`steps_alone`), and the record's
//! check holds it to that (`groups_held`): so the window has the steps of the text's
//! (`lemma_as_text`), and the token's own is the last.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::edges::{earlier_step_edge, session_edges, unit_reads};
#[cfg(verus_keep_ghost)]
use super::groups_held::{lemma_batch_token_alone_in_group, place_of};
#[cfg(verus_keep_ghost)]
use super::lone_window::{alone, lemma_lone_window, text_window};
#[cfg(verus_keep_ghost)]
use super::goes_on::{batch_token_item, lemma_row_start_low, lemma_row_step};
#[cfg(verus_keep_ghost)]
use super::items::{lemma_const, lemma_items_named, record_kind};
#[cfg(verus_keep_ghost)]
use super::plan_takes::{items_fit, ports_fit};
#[cfg(verus_keep_ghost)]
use super::windows::{
    before_record_at, first_in_window, goes_on_counted, lemma_ends_window, lemma_last_window,
    lemma_step_named, members_are, of_tokens, read_steps, record_given, unit_checked, unit_given,
    InvocationWithGraph, NamedUnit,
};
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{chain_window, lemma_chain_take, lemma_window_chain};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
#[cfg(verus_keep_ghost)]
use coral_plan_units::bind_graph::lemma_graph_ok;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_keys::earlier_in_batch;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::Pick;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::{closing_place, held_members, lemma_held_in_read, lemma_item_of_member};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_whole_parts_within;
#[cfg(verus_keep_ghost)]
use coral_plan_units::before_record::{before_record_port, member_block, port_cut};
#[cfg(verus_keep_ghost)]
use coral_plan_units::counted_rows::{goes_on_from, word_said};
use vstd::prelude::*;

mod told;
#[cfg(verus_keep_ghost)]
use told::*;

verus! {

/// The steps that a window without an end takes up to position `k` of the chain `c`, that position
/// with them: all of them, in order.
proof fn lemma_own_window(d: StepGraph, c: Seq<StepId>, k: int, w: DepWindow)
    requires
        0 <= k < c.len() && is_chain_to(d, c.last(), w.edge, c),
        w.lo == 0 && w.hi is None && w.pick is Each,
    ensures
        window_steps(d, c[k], w) == c.take(k + 1),
{
    let c1 = c.take(k + 1);
    lemma_chain_take(d, c.last(), w.edge, c, k);
    lemma_window_chain(d, c[k], w, c1);
    assert(chain_window(c1, w) =~= c1);
}

/// **The members past the port's are of the request's own batch tokens**: the item that the
/// operand's terms name for such a member computes its step. `k`: how many steps a member stands
/// for, `y`: the first step that the batch token reads.
proof fn lemma_own_items(x: NamedUnit, bt: Batch, at: (int, int), y: int, k: nat)
    requires
        bt.wf() && rows_named(x.names, bt.den()),
        batch_token_key(x.binding.item_group, x.binding.item_index),
        0 <= at.0 < bt.den().len() && 0 <= at.1 < bt.den()[at.0].count
            <= bt.den()[at.0].chain.len(),
        k >= 1 && 0 <= y <= bt.den()[at.0].chain.len() - bt.den()[at.0].count + at.1,
        forall|h: int|
            0 <= h <= first_token_index(bt.den(), at.0) + at.1 ==> (#[trigger] x.step(h)) is Some,
    ensures
        ({
            let (b, c) = (bt.den(), bt.den()[at.0].chain);
            let (first, old) = (first_token_index(b, at.0), c.len() - b[at.0].count);
            let (n, base) = ((old + at.1 + 1 - y) / (k as int), first + y - old);
            forall|j: int|
                held_members(k as int, old - y) <= j < n ==> 0 <= (#[trigger] extended_item(
                    base + k * n - 1,
                    k,
                    n,
                    j,
                )) && x.step(extended_item(base + k * n - 1, k, n, j)) == Some(
                    read_steps(c, y, k as int, old + at.1 + 1 - y)[j],
                )
        }),
{
    let ((s, r), b) = (at, bt.den());
    let c = b[s].chain;
    let (first, old) = (first_token_index(b, s), c.len() - b[s].count);
    let (m, base) = (old + r + 1 - y, first + y - old);
    let n = m / (k as int);
    lemma_row_start_low(b, s);
    assert forall|j: int| held_members(k as int, old - y) <= j < n implies 0 <= (
    #[trigger] extended_item(base + k * n - 1, k, n, j)) && x.step(
        extended_item(base + k * n - 1, k, n, j),
    ) == Some(read_steps(c, y, k as int, m)[j]) by {
        let to = y + closing_place(k as int, j);
        lemma_held_in_read(k as int, old - y, m, j);
        lemma_item_of_member(base, k, n, j);
        assert(old <= to < old + r + 1);
        assert(extended_item(base + k * n - 1, k, n, j) == first + (to - old));
        assert(x.step(first + (to - old)) is Some);
        lemma_row_step(x, bt, s, to - old);
    }
}

/// The input reads its node from the item's own step back, on edge `e` wherever it looks back:
/// every step, or the last `window`. It may read the item's group with them (`text_or_alone`).
pub(super) open spec fn reads_back(gi: Input, e: EdgeId, window: Option<u64>) -> bool {
    &&& looks_back(gi) ==> gi.window.edge == e
    &&& gi.window.lo == 0 && gi.window.hi == match window {
        Some(w) => Some(w as nat),
        None => None::<nat>,
    }
    &&& window matches Some(w) ==> w >= 1
}

/// The window takes the steps that each end a block of `block`, every one where that is 1. Or it
/// picks the reader's group with every step, in a unit whose batch tokens are each alone in their
/// group: then it has no step beside those of the text.
pub(super) open spec fn text_or_alone(x: NamedUnit, w: DepWindow, block: u64) -> bool {
    takes_ends(w.pick, block) || block == 1 && w.pick is Group && steps_alone(x.binding)
}

/// Step `s` reads through window `w` what a read of text has there: the window picks each step, or
/// the step is alone in its group.
proof fn lemma_as_text(d: StepGraph, s: StepId, w: DepWindow)
    requires
        w.lo == 0 && (w.hi matches Some(h) ==> h >= 1),
        w.pick is Each || w.pick is Group && alone(d, s),
    ensures
        window_steps(d, s, w) == window_steps(d, s, text_window(w)),
{
    if w.pick is Group && w.edge == d.group {
        lemma_lone_window(d, s, w);
    } else {
        assert(window_steps(d, s, w) =~= window_steps(d, s, text_window(w)));
    }
}

/// How the name of a port with the positions from before the record, and the sum in the guard that
/// ends them, go with the window and the blocks through which the graph reads it
/// (`key_forms::read_before_record`).
pub(super) open spec fn names_window(
    x: NamedUnit,
    p: int,
    window: Option<u64>,
    block: u64,
) -> bool {
    let (view, index) = (x.contract.inputs[p].view, x.binding.inputs[p].index);
    let words = port_cut(view).words;
    member_block(view) == block && match window {
        None => block_end(index, block as int) && words.len() == 3,
        Some(w) => from_token_word(index) && words.len() == 4 && words[3].1 == index.words[0].1 && w
            >= 1 && view.bounds.len() >= 2 && view.bounds[1] == lin_c(w as int) && block == 1,
    }
}

/// Batch token `at.1` of batched request `at.0` reads, by such a window on the input edge, every
/// step of the request's chain up to its own, or the last `window` of them, or those that each end
/// a block.
proof fn lemma_request_window(
    d: StepGraph,
    g: StepSchema,
    bt: Batch,
    at: (int, int),
    gi: Input,
    (window, block): (Option<u64>, u64),
)
    requires
        bt.wf() && batched_requests_in_step_graph(d, g, SubmittedAs::Tokens(bt)),
        0 <= at.0 < bt.den().len() && 0 <= at.1 < bt.den()[at.0].count,
        reads_back(gi, session_edges(g).input, window),
        block >= 1 && (window is Some ==> block == 1),
        takes_ends(gi.window.pick, block) && (window is Some ==> gi.window.pick is Each) || block
            == 1 && gi.window.pick is Group && alone(
            d,
            bt.den()[at.0].chain[place_of(bt.den(), at.0, at.1)],
        ),
    ensures
        ({
            let c = bt.den()[at.0].chain;
            let old = c.len() - bt.den()[at.0].count;
            let y = first_in_window(old + at.1 + 1, window);
            &&& 0 <= old && old + at.1 < c.len()
            &&& window_steps(d, c[old + at.1], gi.window) == read_steps(
                c,
                y,
                block as int,
                old + at.1 + 1 - y,
            )
        }),
{
    let ((s, r), b) = (at, bt.den());
    let c = b[s].chain;
    assert(b[s].count <= c.len()) by {
        bt.lemma_batch();
        assert(b[s].wf());
        reveal(BatchedRequest::wf);
    }
    assert(is_chain_to(d, c.last(), session_edges(g).input, c)) by {
        lemma_batched_requests_lines(d, g, SubmittedAs::Tokens(bt));
        assert(b[s].chain.len() > 0);
    }
    let k = c.len() - b[s].count + r;
    let y = first_in_window(k + 1, window);
    let steps = read_steps(c, y, block as int, k + 1 - y);
    if window is None && takes_ends(gi.window.pick, block) {
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(k + 1, block as int);
        lemma_ends_window(d, c, k, gi.window, block);
        assert(window_steps(d, c[k], gi.window) =~= steps);
    } else {
        let text = Input { window: text_window(gi.window), ..gi };
        lemma_as_text(d, c[k], gi.window);
        vstd::arithmetic::div_mod::lemma_div_basics(k + 1 - y);
        assert(steps =~= c.subrange(y, k + 1)) by {
            assert forall|j: int| 0 <= j < k + 1 - y implies closing_place(1, j) == j by {}
        }
        if window is None {
            lemma_own_window(d, c, k, text.window);
            assert(c.take(k + 1) =~= c.subrange(0, k + 1));
        } else {
            lemma_last_window(d, c, k, text, y);
        }
    }
}

/// What the schema reads at batch token `at.1` of batched request `at.0`: the steps `read_steps` of
/// the request's chain, from a first step that is not behind the batch token's own, which is the
/// last of them where the group is read.
proof fn lemma_read_by_graph(
    x: NamedUnit,
    g: StepSchema,
    bt: Batch,
    at: (int, int),
    gi: Input,
    (window, block): (Option<u64>, u64),
)
    requires
        bt.wf() && rows_named(x.names, bt.den()) && batched_requests_in_step_graph(
            x.world.step_graph,
            g,
            SubmittedAs::Tokens(bt),
        ),
        batch_token_key(x.binding.item_group, x.binding.item_index),
        0 <= at.0 < bt.den().len() && 0 <= at.1 < bt.den()[at.0].count,
        x.step(first_token_index(bt.den(), at.0) + at.1) is Some,
        block >= 1 && (window is Some ==> block == 1),
        ({
            let old = bt.den()[at.0].chain.len() - bt.den()[at.0].count;
            0 <= first_in_window(old + at.1 + 1, window) < old + at.1 + 1
        }),
        reads_back(gi, session_edges(g).input, window),
        takes_ends(gi.window.pick, block) && (window is Some ==> gi.window.pick is Each) || block
            == 1 && gi.window.pick is Group && alone(
            x.world.step_graph,
            bt.den()[at.0].chain[place_of(bt.den(), at.0, at.1)],
        ),
    ensures
        ({
            let (b, c) = (bt.den(), bt.den()[at.0].chain);
            let old = c.len() - b[at.0].count;
            let y = first_in_window(old + at.1 + 1, window);
            let steps = read_steps(c, y, block as int, old + at.1 + 1 - y);
            let it = batch_token_item(x, first_token_index(b, at.0) + at.1);
            &&& old >= 0 && window_steps(x.world.step_graph, it.s, gi.window) == steps
            &&& steps.len() == (old + at.1 + 1 - y) / (block as int)
            &&& gi.window.pick is Group ==> 0 < steps.len() && steps.last() == it.s
        }),
{
    let ((s, r), b) = (at, bt.den());
    let c = b[s].chain;
    let old = c.len() - b[s].count;
    let y = first_in_window(old + r + 1, window);
    lemma_row_step(x, bt, s, r);
    lemma_request_window(x.world.step_graph, g, bt, at, gi, (window, block));
    lemma_whole_read_ends(c, (y, block as int), old + r + 1 - y, gi.window.pick);
}

/// **What is read, by the steps of the chain**, for `lemma_extends_exact` and with its premises:
/// the window has the steps `read_steps`, the port's name says each of them and the port has the
/// first of them, and the operand's terms count them all.
proof fn lemma_read_known(
    x: NamedUnit,
    g: StepSchema,
    bt: Batch,
    at: (int, int, int),
    gi: Input,
    (window, block): (Option<u64>, u64),
    o: Operand,
)
    requires
        bt.wf() && rows_named(x.names, bt.den()) && batched_requests_in_step_graph(
            x.world.step_graph,
            g,
            SubmittedAs::Tokens(bt),
        ),
        o matches Operand::Extended { init, count, own, .. } && init == at.0 && goes_on_from(
            x.contract,
            at.0,
            count,
            own,
        ) && affine_pinned(count, 1) && affine_pinned(own.last, 1),
        forall|h: int, st: StepId|
            #![trigger x.step(h), earlier_in_batch(bt.den(), st)]
            0 <= h < x.items() && earlier_in_batch(bt.den(), st) ==> x.step(h) != Some(st),
        batch_token_key(x.binding.item_group, x.binding.item_index),
        0 <= at.0 && 0 <= at.1 < bt.den().len() && 0 <= at.2 < bt.den()[at.1].count,
        names_window(x, at.0, window, block),
        before_record_at(
            x,
            bt.den(),
            at.0,
            at.1,
            at.2,
            first_in_window(bt.den()[at.1].chain.len() - bt.den()[at.1].count + at.2 + 1, window),
        ),
        forall|h: int|
            0 <= h <= first_token_index(bt.den(), at.1) + at.2 ==> (#[trigger] x.step(h)) is Some,
        reads_back(gi, session_edges(g).input, window),
        takes_ends(gi.window.pick, block) && (window is Some ==> gi.window.pick is Each) || block
            == 1 && gi.window.pick is Group && alone(
            x.world.step_graph,
            bt.den()[at.1].chain[place_of(bt.den(), at.1, at.2)],
        ),
        gi.source == x.binding.inputs[at.0].node,
    ensures
        ({
            let ((p, s, r), b) = (at, bt.den());
            let (first, c) = (first_token_index(b, s), b[s].chain);
            let (i, old, k) = (first + r, c.len() - b[s].count, block as int);
            let y = first_in_window(old + r + 1, window);
            let (m, base) = (old + r + 1 - y, first + y - old);
            let (steps, had, n) = (read_steps(c, y, k, m), held_members(k, old - y), m / k);
            let it = batch_token_item(x, i);
            &&& first >= 0 && old >= 0 && k >= 1 && 0 <= y < old + r + 1
            &&& window_steps(x.world.step_graph, it.s, gi.window) == steps && steps.len() == n
            &&& gi.window.pick is Group ==> 0 < n && steps.last() == it.s
            &&& 0 <= had <= n && member_count(x.memory, x.args, x.contract.inputs[p], i) == had
            &&& forall|j: int|
                0 <= j < n ==> #[trigger] member_id(
                    x.memory,
                    x.args,
                    x.names,
                    x.binding.inputs[p],
                    i,
                    j,
                ) == Some(ValueId { step: steps[j], node: gi.source })
            &&& o->Extended_own.every == k
            &&& carry_eval(x.memory, x.args, x.contract, o->Extended_init, o->Extended_count, i)
                == Some(n)
            &&& carry_eval(x.memory, x.args, x.contract, o->Extended_init, o->Extended_own.last, i)
                == Some(base + k * n - 1)
        }),
{
    let ((p, s, r), b) = (at, bt.den());
    let (first, c) = (first_token_index(b, s), b[s].chain);
    let (i, old, k) = (first + r, c.len() - b[s].count, block as int);
    let y = first_in_window(old + r + 1, window);
    let (m, base) = (old + r + 1 - y, first + y - old);
    let (steps, had, n) = (read_steps(c, y, k, m), held_members(k, old - y), m / k);
    lemma_row_start_low(b, s);
    assert(x.step(i) is Some);
    lemma_read_by_port(x, b, at, y, o);
    lemma_read_by_graph(x, g, bt, (s, r), gi, (window, block));
}

/// **At batch token `at.2` of batched request `at.1`, the operand that goes on from port `at.0`
/// with the record's own values has exactly the members that the schema reads**, of the request's
/// chain up to the batch token's own step (`read_steps`).
proof fn lemma_extends_exact(
    x: NamedUnit,
    g: StepSchema,
    bt: Batch,
    at: (int, int, int),
    gi: Input,
    (window, block): (Option<u64>, u64),
    o: Operand,
)
    requires
        bt.wf() && rows_named(x.names, bt.den()) && batched_requests_in_step_graph(
            x.world.step_graph,
            g,
            SubmittedAs::Tokens(bt),
        ),
        o matches Operand::Extended { init, count, own, .. } && init == at.0 && goes_on_from(
            x.contract,
            at.0,
            count,
            own,
        ) && affine_pinned(count, 1) && affine_pinned(own.last, 1),
        forall|h: int, st: StepId|
            #![trigger x.step(h), earlier_in_batch(bt.den(), st)]
            0 <= h < x.items() && earlier_in_batch(bt.den(), st) ==> x.step(h) != Some(st),
        batch_token_key(x.binding.item_group, x.binding.item_index),
        0 <= at.0 && 0 <= at.1 < bt.den().len() && 0 <= at.2 < bt.den()[at.1].count,
        names_window(x, at.0, window, block),
        before_record_at(
            x,
            bt.den(),
            at.0,
            at.1,
            at.2,
            first_in_window(bt.den()[at.1].chain.len() - bt.den()[at.1].count + at.2 + 1, window),
        ),
        forall|h: int|
            0 <= h <= first_token_index(bt.den(), at.1) + at.2 ==> (#[trigger] x.step(h)) is Some,
        reads_back(gi, session_edges(g).input, window),
        takes_ends(gi.window.pick, block) && (window is Some ==> gi.window.pick is Each) || block
            == 1 && gi.window.pick is Group && alone(
            x.world.step_graph,
            bt.den()[at.1].chain[place_of(bt.den(), at.1, at.2)],
        ),
        gi.source == x.binding.inputs[at.0].node,
    ensures
        extended_members_exact(
            x.world,
            gi,
            x.contract,
            x.binding,
            batch_token_item(x, first_token_index(bt.den(), at.1) + at.2),
            o,
        ),
{
    let ((p, s, r), b) = (at, bt.den());
    let (first, c) = (first_token_index(b, s), b[s].chain);
    let (i, old, k) = (first + r, c.len() - b[s].count, block as int);
    let y = first_in_window(old + r + 1, window);
    let (m, base) = (old + r + 1 - y, first + y - old);
    let (steps, had, n) = (read_steps(c, y, k, m), held_members(k, old - y), m / k);
    lemma_read_known(x, g, bt, at, gi, (window, block), o);
    lemma_own_told(x, bt, (s, r), y, o->Extended_own.every, (n, base + k * n - 1), steps);
    lemma_older_told(x, b, s, (y, k), (old - y, m), steps);
    lemma_members_from_steps(
        x.world,
        gi,
        (x.contract, x.binding),
        batch_token_item(x, i),
        o,
        (had, base + k * n - 1),
        steps,
    );
}

/// The port and the count of an operand of the form `Operand::Extended`, by the plan's check of the
/// unit alone: the port has the positions before the record, and the graph reads its node at every
/// step of the chain, or at those that each end a block (`read_with`). `read`: the window and the
/// block.
proof fn lemma_extended_key(x: NamedUnit, n: KeyParts, at: (int, int)) -> (read: (Option<u64>, u64))
    requires
        unit_checked(x, n),
        0 <= at.0 < x.contract.body.len(),
        0 <= at.1 < x.contract.body[at.0].args.len(),
        x.contract.body[at.0].args[at.1] is Extended,
    ensures
        ({
            let (o, gi) = (
                x.contract.body[at.0].args[at.1],
                x.world.operator_graph.nodes[x.binding.body_nodes[at.0]].inputs[at.1],
            );
            let p = o->Extended_init as int;
            &&& p < x.contract.inputs.len() && x.binding.inputs.len() == x.contract.inputs.len()
            &&& gi.source == x.binding.inputs[p].node && names_window(x, p, read.0, read.1)
            &&& goes_on_from(x.contract, p, o->Extended_count, o->Extended_own)
            &&& affine_pinned(o->Extended_count, 1) && affine_pinned(o->Extended_own.last, 1)
            &&& before_record_port(x.contract.inputs[p]) && word_said(x.contract, p)
            &&& x.binding.inputs[p].pin.get() is Some
            &&& is_var(x.binding.inputs[p].group, Var::Dim(DimId(3)))
            &&& batch_token_key(x.binding.item_group, x.binding.item_index)
            &&& gi.window.lo == 0 && gi.window.hi == match read.0 {
                Some(w) => Some(w as nat),
                None => None::<nat>,
            }
            &&& text_or_alone(x, gi.window, read.1)
            &&& read.0 is Some ==> !(gi.window.pick is Ends)
        }),
{
    reveal(operand_follows);
    let (bi, a) = at;
    let (g, k, b) = (x.world.operator_graph, x.contract, x.binding);
    let o = k.body[bi].args[a];
    let p = o->Extended_init as int;
    lemma_graph_ok(g, k, b);
    assert(operand_follows(g, k, b, bi, a));
    assert(p < k.inputs.len() && g.nodes[b.body_nodes[bi]].inputs[a].source == b.inputs[p].node && (
    k.inputs[p].pin.get() is Some ==> affine_pinned(o->Extended_count, 1) && affine_pinned(
        o->Extended_own.last,
        1,
    ))) by {
        reveal(extended_follows);
    }
    reveal(unit_keys_ok);
    assert(port_key_ok(g.nodes, n, k, b, p));
    assert(extends(o, p));
    reveal(port_key_ok);
    reveal(read_with);
    let read = choose|read: (Option<u64>, u64)| #[trigger]
        read_before_record(g.nodes, n, k, b, p, read);
    read
}

/// **The port that an operand of the form `Operand::Extended` goes on from, by the plan's check**.
/// It has the positions of its request from before the record, by the key's form, so the record is
/// one of tokens. The graph reads it at every step of the request's chain, on the input edge.
pub(super) proof fn lemma_extended_port(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    at: (int, int, int),
) -> (read: (Option<u64>, u64))
    requires
        unit_given(x, rec, n) && record_given(x.world.step_graph, rec, n),
        0 <= at.0 < x.items(),
        0 <= at.1 < x.contract.body.len(),
        0 <= at.2 < x.contract.body[at.1].args.len(),
        x.contract.body[at.1].args[at.2] is Extended,
    ensures
        ({
            let (o, gi) = (
                x.contract.body[at.1].args[at.2],
                x.world.operator_graph.nodes[x.binding.body_nodes[at.1]].inputs[at.2],
            );
            let p = o->Extended_init as int;
            &&& p < x.contract.inputs.len() && x.binding.inputs.len() == x.contract.inputs.len()
            &&& gi.source == x.binding.inputs[p].node && names_window(x, p, read.0, read.1)
            &&& reads_back(gi, session_edges(rec.step_schema).input, read.0)
            &&& text_or_alone(x, gi.window, read.1)
            &&& read.0 is Some ==> !(gi.window.pick is Ends)
            &&& goes_on_from(x.contract, p, o->Extended_count, o->Extended_own)
            &&& affine_pinned(o->Extended_count, 1) && affine_pinned(o->Extended_own.last, 1)
            &&& before_record_port(x.contract.inputs[p]) && word_said(x.contract, p)
            &&& x.binding.inputs[p].pin.get() is Some
            &&& is_var(x.binding.inputs[p].group, Var::Dim(DimId(3)))
            &&& batch_token_key(x.binding.item_group, x.binding.item_index)
            &&& of_tokens(rec.kind)
        }),
{
    let (i, bi, a) = at;
    let p = x.contract.body[bi].args[a]->Extended_init as int;
    let read = lemma_extended_key(x, n, (bi, a));
    if is_const(x.contract.items, 0) {
        lemma_const(x.memory, x.args, Seq::empty(), x.contract.items, 0);
    }
    assert(of_tokens(rec.kind)) by {
        reveal(items_fit);
        reveal(ports_fit);
        assert(x.binding.inputs[p].group == x.binding.inputs[p].group);
    }
    reveal(unit_reads);
    reveal(earlier_step_edge);
    read
}

/// **C2 for an operand that goes on with the record's own values** (`members_exact`): item `at.0`
/// is batch token `row.1` of batched request `row.0`, and the operand's port has what
/// `before_record_at` says.
pub(super) proof fn lemma_extended_operand(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    at: (int, int, int),
    row: (int, int),
    read: (Option<u64>, u64),
)
    requires
        unit_given(x, rec, n) && record_given(x.world.step_graph, rec, n),
        x.names == rec.sub.names && x.args == rec.sub.args,
        0 <= at.0 < x.items(),
        0 <= at.1 < x.contract.body.len(),
        0 <= at.2 < x.contract.body[at.1].args.len(),
        x.contract.body[at.1].args[at.2] is Extended,
        rec.kind matches SubmittedAs::Tokens(bt) && 0 <= row.0 < bt.den().len() && 0 <= row.1
            < bt.den()[row.0].count && first_token_index(bt.den(), row.0) + row.1 == at.0
            && before_record_at(
            x,
            bt.den(),
            x.contract.body[at.1].args[at.2]->Extended_init as int,
            row.0,
            row.1,
            first_in_window(
                bt.den()[row.0].chain.len() - bt.den()[row.0].count + row.1 + 1,
                read.0,
            ),
        ),
        reads_back(
            x.world.operator_graph.nodes[x.binding.body_nodes[at.1]].inputs[at.2],
            session_edges(rec.step_schema).input,
            read.0,
        ),
        names_window(x, x.contract.body[at.1].args[at.2]->Extended_init as int, read.0, read.1),
        text_or_alone(
            x,
            x.world.operator_graph.nodes[x.binding.body_nodes[at.1]].inputs[at.2].window,
            read.1,
        ),
    ensures
        members_exact(x.world, x.contract, x.binding, x.args, x.names, x.memory, at.0, at.1, at.2),
{
    let (i, bi, a) = at;
    let bt = rec.kind->Tokens_0;
    let gi = x.world.operator_graph.nodes[x.binding.body_nodes[bi]].inputs[a];
    let p = x.contract.body[bi].args[a]->Extended_init as int;
    let _port = lemma_extended_port(x, rec, n, at);
    if gi.window.pick is Group {
        lemma_batch_token_alone_in_group(x, rec.step_schema, rec.kind, row.0, row.1);
    }
    assert(bt.wf() && rows_named(x.names, bt.den())) by {
        lemma_tokens_named(rec.sub, rec.record, bt, rec.prev);
        lemma_named_lines(rec.sub, rec.record, rec.kind, rec.prev);
    }
    lemma_items_named(x.at(), x.names, rec.sub.steps);
    assert forall|h: int| 0 <= h <= i implies (#[trigger] x.step(h)) is Some by {
        assert(item_step(x.at().memory, x.at().args, x.names, x.at().binding, h) is Some);
    }
    // A step of the record is no step that a batched request had before.
    assert forall|h: int, st: StepId|
        #![trigger x.step(h), earlier_in_batch(bt.den(), st)]
        0 <= h < x.items() && earlier_in_batch(bt.den(), st) implies x.step(h) != Some(st) by {
        reveal(none_earlier);
        assert(item_step(x.at().memory, x.at().args, x.names, x.at().binding, h) is Some);
        assert(rec.sub.steps.contains(x.step(h)->Some_0));
    }
    let o = x.contract.body[bi].args[a];
    lemma_extends_exact(x, rec.step_schema, bt, (p, row.0, row.1), gi, read, o);
}

} // verus!
