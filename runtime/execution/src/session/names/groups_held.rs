//! **What a batch token's words say of the group in which it is computed**, for the names proof
//! (`groups_held`).
//!
//! A position of an image reads its whole image, including the positions after it. The port of that
//! read counts its members from the batch token's word `low` to its word `high`. Every position of
//! the image reads the same members, so another port names the batch token by two words, its
//! request and its position there. This file states that these words agree with the step graph.
//!
//! A port of a group (`reads_group_of_batch_token`) is pinned to the batch token's request, starts
//! at the first position that the graph's window reaches from the batch token, and ends with the
//! batch token's group.
//!
//! A port that names the batch token by its position (`reads_place_of_batch_token`) has the batch
//! token's request and position as key.
//!
//! A unit whose ports have only the members up to the batch token (`steps_alone`) runs only for
//! batch tokens that are each alone in their group (`batch_token_alone_in_group`).
//!
//! This follows from the tables in the record's block (`record_aux_inputs`) and from what the
//! session states of each batch token (`feeds::batch_tokens_match_step_graph`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::edges::session_edges;
#[cfg(verus_keep_ghost)]
use super::group_window::{first_read, group_at};
#[cfg(verus_keep_ghost)]
use super::lone_window::alone;
#[cfg(verus_keep_ghost)]
use super::windows::NamedUnit;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::StepSchema;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{from_token_word, place_key, steps_alone};
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_read::token_first;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// The port's name counts from a word of the batch token, and its members are the positions between
/// two words: the first position that the batch token reads and the end of its group.
// verus-lint: allow(no-new-open-spec): a form of a port, by which the names proof tells it from a read that ends at the row
pub open spec fn of_group(x: NamedUnit, p: int) -> bool {
    from_token_word(x.binding.inputs[p].index) && x.contract.inputs[p].members.words.len() == 2
}

/// Batch token `i` of batched request `s` is an item of the unit.
// verus-lint: allow(no-new-open-spec): three comparisons
pub open spec fn batch_token_in_unit(x: NamedUnit, b: Seq<BatchedRequest>, s: int, i: int) -> bool {
    0 <= s < b.len() && 0 <= i < b[s].count && first_token_index(b, s) + i < x.items()
}

/// The position of that batch token in its request's chain.
// verus-lint: allow(no-new-open-spec): one difference
pub open spec fn place_of(b: Seq<BatchedRequest>, s: int, i: int) -> int {
    b[s].chain.len() - b[s].count + i
}

/// Each operand that reads port `p` over a group's window reads from position `y` on, for a batch
/// token at position `k` whose group begins at position `f`.
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which its giver shows
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn reads_from(x: NamedUnit, p: int, k: int, f: int, y: int) -> bool {
    forall|bi: int, a: int|
        #![trigger x.contract.body[bi].args[a]]
        0 <= bi < x.contract.body.len() && 0 <= a < x.contract.body[bi].args.len()
            && x.contract.body[bi].args[a] == Operand::Input(p as nat)
            && x.world.operator_graph.nodes[x.binding.body_nodes[bi]].inputs[a].window.pick is Group
            ==> y == first_read(
            f,
            k,
            x.world.operator_graph.nodes[x.binding.body_nodes[bi]].inputs[a].window.hi,
        )
}

/// **At batch token `i` of batched request `s`, port `p` reads the batch token's group**: it is
/// pinned to the batch token's request, its first position is `y`, and its last one is the last
/// position of the group.
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which its giver shows
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn reads_group_of_batch_token(
    x: NamedUnit,
    g: StepSchema,
    b: Seq<BatchedRequest>,
    p: int,
    s: int,
    i: int,
) -> bool {
    let (c, t, k) = (b[s].chain, first_token_index(b, s) + i, place_of(b, s, i));
    &&& step_graph_wf(x.world.step_graph) && x.world.step_graph.group == session_edges(g).input
    &&& x.binding.inputs[p].pin.get() matches Some(pin) && pinned_at(x.memory, x.args, pin, t)
        == Some(s)
    &&& token_first(x.memory, x.args, x.binding.inputs[p], t) matches Some(y) && 0 <= y <= k
        && exists|f: int, z: int| #[trigger]
        group_at(x.world.step_graph, c, k, f, z) && member_count(
            x.memory,
            x.args,
            x.contract.inputs[p],
            t,
        ) == z + 1 - y && reads_from(x, p, k, f, y)
}

/// **At that batch token, the key of port `p` is the batch token's request and its position in
/// it.**
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which its giver shows
pub open spec fn reads_place_of_batch_token(
    x: NamedUnit,
    b: Seq<BatchedRequest>,
    p: int,
    s: int,
    i: int,
) -> bool {
    let pt = seq![first_token_index(b, s) + i];
    eval_affine(x.memory, x.args, pt, x.binding.inputs[p].group) == Some(s) && eval_affine(
        x.memory,
        x.args,
        pt,
        x.binding.inputs[p].index,
    ) == Some(place_of(b, s, i))
}

/// **The batch token's step is a group of its own.**
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which its giver shows
pub open spec fn batch_token_alone_in_group(
    x: NamedUnit,
    b: Seq<BatchedRequest>,
    s: int,
    i: int,
) -> bool {
    alone(x.world.step_graph, b[s].chain[place_of(b, s, i)])
}

/// **The unit's words about groups agree with the step graph**, in a record of tokens and in a unit
/// whose items are the batch tokens. If the unit's ports have only the members up to the batch
/// token (`steps_alone`), each batch token is alone in its group. Nothing is said of a unit without
/// any such port.
#[verifier::opaque]
pub open spec fn groups_held(x: NamedUnit, g: StepSchema, kind: SubmittedAs) -> bool {
    kind matches SubmittedAs::Tokens(bt) ==> batch_token_key(
        x.binding.item_group,
        x.binding.item_index,
    ) ==> {
        let b = bt.den();
        &&& forall|p: int, s: int, i: int|
            0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && of_group(x, p)
                && is_var(x.binding.inputs[p].group, Var::Dim(DimId(3)))
                && x.binding.inputs[p].pin.get() is Some && batch_token_in_unit(x, b, s, i)
                ==> #[trigger] reads_group_of_batch_token(x, g, b, p, s, i)
        &&& forall|p: int, s: int, i: int|
            0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && place_key(
                x.binding.inputs[p].group,
                x.binding.inputs[p].index,
            ) && x.binding.inputs[p].pin.get() is None && batch_token_in_unit(x, b, s, i)
                ==> #[trigger] reads_place_of_batch_token(x, b, p, s, i)
        &&& steps_alone(x.binding) ==> forall|s: int, i: int|
            batch_token_in_unit(x, b, s, i) ==> #[trigger] batch_token_alone_in_group(x, b, s, i)
    }
}

/// What `groups_held` says of one port of a group at one batch token.
pub(super) proof fn lemma_reads_group_of_batch_token(
    x: NamedUnit,
    g: StepSchema,
    kind: SubmittedAs,
    p: int,
    s: int,
    i: int,
)
    requires
        groups_held(x, g, kind) && kind is Tokens && batch_token_key(
            x.binding.item_group,
            x.binding.item_index,
        ),
        0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && of_group(x, p) && is_var(
            x.binding.inputs[p].group,
            Var::Dim(DimId(3)),
        ) && x.binding.inputs[p].pin.get() is Some,
        batch_token_in_unit(x, kind->Tokens_0.den(), s, i),
    ensures
        reads_group_of_batch_token(x, g, kind->Tokens_0.den(), p, s, i),
{
    reveal(groups_held);
}

/// What `groups_held` says of one port that names the batch token by its position.
pub(super) proof fn lemma_reads_place_of_batch_token(
    x: NamedUnit,
    g: StepSchema,
    kind: SubmittedAs,
    p: int,
    s: int,
    i: int,
)
    requires
        groups_held(x, g, kind) && kind is Tokens && batch_token_key(
            x.binding.item_group,
            x.binding.item_index,
        ),
        0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && place_key(
            x.binding.inputs[p].group,
            x.binding.inputs[p].index,
        ) && x.binding.inputs[p].pin.get() is None,
        batch_token_in_unit(x, kind->Tokens_0.den(), s, i),
    ensures
        reads_place_of_batch_token(x, kind->Tokens_0.den(), p, s, i),
{
    reveal(groups_held);
}

/// What `groups_held` says of one batch token of a unit with `steps_alone`.
pub(super) proof fn lemma_batch_token_alone_in_group(
    x: NamedUnit,
    g: StepSchema,
    kind: SubmittedAs,
    s: int,
    i: int,
)
    requires
        groups_held(x, g, kind) && kind is Tokens && batch_token_key(
            x.binding.item_group,
            x.binding.item_index,
        ),
        steps_alone(x.binding) && batch_token_in_unit(x, kind->Tokens_0.den(), s, i),
    ensures
        batch_token_alone_in_group(x, kind->Tokens_0.den(), s, i),
{
    reveal(groups_held);
}

/// **Two swapped positions are refused**: a batch token whose word has another position than its
/// own fails `groups_held`.
proof fn control_another_place(x: NamedUnit, g: StepSchema, bt: Batch, p: int, s: int, i: int)
    requires
        batch_token_key(x.binding.item_group, x.binding.item_index),
        0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && place_key(
            x.binding.inputs[p].group,
            x.binding.inputs[p].index,
        ) && x.binding.inputs[p].pin.get() is None,
        batch_token_in_unit(x, bt.den(), s, i),
        eval_affine(
            x.memory,
            x.args,
            seq![first_token_index(bt.den(), s) + i],
            x.binding.inputs[p].index,
        ) != Some(place_of(bt.den(), s, i)),
    ensures
        !groups_held(x, g, SubmittedAs::Tokens(bt)),
{
    if groups_held(x, g, SubmittedAs::Tokens(bt)) {
        lemma_reads_place_of_batch_token(x, g, SubmittedAs::Tokens(bt), p, s, i);
    }
}

/// **A position of an image in a unit with `steps_alone` is refused**, even the last one: the
/// position before it ends its group at the same step.
proof fn control_a_place_among_text(
    x: NamedUnit,
    g: StepSchema,
    bt: Batch,
    s: int,
    i: int,
    q: StepId,
)
    requires
        batch_token_key(x.binding.item_group, x.binding.item_index) && steps_alone(x.binding)
            && batch_token_in_unit(x, bt.den(), s, i),
        ({
            let (d, t) = (x.world.step_graph, bt.den()[s].chain[place_of(bt.den(), s, i)]);
            d.steps[t.0 as int].last != t || parent(d, t, d.group) == Some(q)
                && d.steps[q.0 as int].last == t
        }),
    ensures
        !groups_held(x, g, SubmittedAs::Tokens(bt)),
{
    if groups_held(x, g, SubmittedAs::Tokens(bt)) {
        lemma_batch_token_alone_in_group(x, g, SubmittedAs::Tokens(bt), s, i);
    }
}

} // verus!
