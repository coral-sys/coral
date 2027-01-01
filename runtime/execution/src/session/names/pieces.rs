//! **The step before a piece, for every batch token of the piece**, for the names proof. One record
//! may run several batch tokens of a request, its piece. A kernel that takes the whole piece
//! through a recurrent layer starts from the state that the request's step before the piece left.
//! The port that reads it is pinned to the request and has the same member at every batch token of
//! the piece: the key `(-3, starts[r])`, where `starts[r]` is the first batch token of request `r`,
//! and one member or none, as the word `has[r]` says.
//!
//! This file shows what that key names (`piece_at`): the parent, on the edge between records, of
//! the piece's first step. A request's first piece has no step before it, and the port has no
//! member there. This follows from the words in memory when the unit starts (`piece_words`), from
//! the names of the record's batched requests (`frame_names::lemma_back_name`) and from the chain
//! of each request in the run's step graph.
//!
//! **That step is the step before the first batch token only.** For any later one, the step before
//! is that of the batch token before it, a step of this record, which the port does not have. So no
//! operand may read the port by itself (`PortReach::Piece`). At the first batch token, and so in a
//! piece of one, the member is the one that a port with the key `(-3, t)` has
//! (`lemma_piece_first`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::previous_steps::{
    previous_step_member_matches, carries_chain, lemma_item_row, lemma_row_parent,
};
#[cfg(verus_keep_ghost)]
use super::edges::session_edges;
#[cfg(verus_keep_ghost)]
use super::items::lemma_const;
#[cfg(verus_keep_ghost)]
use super::pins::{
    lemma_batch_token_pin, lemma_word_at_pinned_request, pin_form, starts_hold,
    word_at_pinned_request,
};
#[cfg(verus_keep_ghost)]
use super::step_across::{backs_named, lemma_back_key, lemma_own_step};
#[cfg(verus_keep_ghost)]
use super::windows::NamedUnit;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    staged_facts::{
        page_words::table_word,
        record_states::{lemma_start_word, lemma_state_words, room, store_words_at, units_say},
    },
    store_driver::has_words_match_batch,
};
use coral_runtime_table_checks::staged_facts::{
    record_cells::CellTables,
    record_states::{StoreTableSet, SpecUnitWords},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{lemma_chain_back, lemma_chain_take};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{ancestor, parent};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- What the names proof asks
/// **At batch token `i` of batched request `s`, port `p` has the step before the piece**, or no
/// member if the request has no such step. The step is the parent, on the edge between records, of
/// the first step that the record runs for the request. Its key is `(-3, starts[s])`, the same for
/// every `i`. The port's pin is `s` and its index `starts[s]` even if it has no member, since the
/// term that says which batch token of the piece the item is reads both.
#[verifier::opaque]
pub open spec fn piece_at(
    x: NamedUnit,
    g: StepSchema,
    b: Seq<BatchedRequest>,
    p: int,
    s: int,
    i: int,
) -> bool {
    let (item, key) = (
        first_token_index(b, s) + i,
        ItemKey { group: -3, index: first_token_index(b, s) },
    );
    let old = b[s].chain.len() - b[s].count;
    let before = parent(x.world.step_graph, b[s].chain[old], session_edges(g).back);
    &&& x.contract.inputs[p].pin.get() matches Some(pin) && pinned_at(x.memory, x.args, pin, item)
        == Some(s)
    &&& pin_eval(x.memory, x.args, x.contract.inputs[p].pin, seq![item], x.binding.inputs[p].index)
        == Some(first_token_index(b, s))
    &&& before is Some <==> old > 0
    &&& x.names.contains_key(key) <==> old > 0
    &&& member_count(x.memory, x.args, x.contract.inputs[p], item) == if old > 0 {
        1int
    } else {
        0
    }
    &&& old > 0 ==> before == Some(x.names[key]) && member_id(
        x.memory,
        x.args,
        x.names,
        x.binding.inputs[p],
        item,
        0,
    ) == Some(ValueId { step: x.names[key], node: x.binding.inputs[p].node })
}

/// **Every port of the unit that has the step before a piece satisfies `piece_at`**, in a record of
/// tokens and in a unit whose items are the batch tokens. If a batch token has such a port, a
/// request's chain runs along the edge between records.
#[verifier::opaque]
pub open spec fn pieces_held(x: NamedUnit, g: StepSchema, kind: SubmittedAs) -> bool {
    kind matches SubmittedAs::Tokens(bt) ==> batch_token_key(
        x.binding.item_group,
        x.binding.item_index,
    ) ==> forall|p: int, s: int, i: int|
        0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && of_piece(x, p) && 0 <= s
            < bt.den().len() && 0 <= i < bt.den()[s].count && first_token_index(bt.den(), s) + i
            < x.items() ==> #[trigger] piece_at(x, g, bt.den(), p, s, i) && carries_chain(g)
}

/// Port `p` has the key of the step before a piece: group -3, at a pinned request.
// verus-lint: allow(no-new-open-spec): two clauses of a key's form
pub open spec fn of_piece(x: NamedUnit, p: int) -> bool {
    is_const(x.binding.inputs[p].group, -3) && x.binding.inputs[p].pin.get() is Some
}

// ---------------------------------------------------------------- What it rests on
/// The tables that such a port reads, and the words that the store of the states gave for the
/// record.
pub ghost struct PieceTables {
    /// The table of starts, which the pin reads too. Only the starts, their kind and the number of
    /// rows are used of these tables.
    pub cell_tables: CellTables,
    /// The store's tables. The port reads `has`, one word for each request.
    pub recurrent_state: StoreTableSet,
    /// The words that the store gave.
    pub words: SpecUnitWords,
}

/// Port `p` reads these tables: its pin is the batch token's own request, its index the request's
/// first batch token, and its count the request's word `has`.
#[verifier::opaque]
pub open spec fn piece_form(x: NamedUnit, p: int, f: PieceTables, live: int) -> bool {
    let (t, port) = (x.binding.inputs[p], x.contract.inputs[p]);
    &&& is_const(t.group, -3) && t.index == word_at_pinned_request(
        f.cell_tables.starts,
        f.cell_tables.kind,
    )
    &&& port.members == word_at_pinned_request(f.recurrent_state.has, f.recurrent_state.has_kind)
    &&& t.pin.get() == port.pin.get()
    &&& port.pin.get() matches Some(pin) && pin_form(pin, f.cell_tables) && live <= pin_count(
        x.args,
        pin,
    ) <= f.cell_tables.requests
}

/// **The words are the batch's when the unit starts.** For a GPU's copy after the upload that fills
/// it, `stores_there::lemma_words_from_upload` shows this of the store's words with its starts
/// (`units_from_upload`), and the store itself shows it of `has`
/// (`RequestStore::lemma_has`). Before the upload the copy has the words of the record before, so
/// verified startup checks that the upload comes before the unit.
#[verifier::opaque]
pub open spec fn piece_words(m: Mem, args: Args, f: PieceTables, b: Seq<BatchedRequest>) -> bool {
    &&& units_say(
        store_words_at(
            m,
            args,
            f.recurrent_state,
            Some((f.cell_tables.starts, f.cell_tables.kind)),
        ),
        f.words,
        b,
        room(f.recurrent_state),
    )
    &&& f.recurrent_state.requests == f.cell_tables.requests && has_words_match_batch(
        f.words.reads,
        b,
    )
}

// ---------------------------------------------------------------- The lemma
/// The word `has` of batched request `s`, which runs at least one step.
proof fn lemma_has_word(m: Mem, args: Args, f: PieceTables, b: Seq<BatchedRequest>, s: int)
    requires
        piece_words(m, args, f, b),
        0 <= s < b.len() && b[s].count > 0,
    ensures
        table_word(m, args, f.recurrent_state.has, f.recurrent_state.has_kind, s) == Some(
            if b[s].chain.len() > b[s].count {
                1int
            } else {
                0
            },
        ),
{
    reveal(piece_words);
    reveal(has_words_match_batch);
    lemma_state_words(
        m,
        args,
        (f.recurrent_state, Some((f.cell_tables.starts, f.cell_tables.kind))),
        f.words,
        b,
        s,
    );
}

/// The starts that the pin's guards read are the batch's (`starts_hold`), and so is the word of
/// each batched request.
pub(super) proof fn lemma_piece_starts(m: Mem, args: Args, f: PieceTables, bt: Batch)
    requires
        bt.wf(),
        piece_words(m, args, f, bt.den()),
    ensures
        starts_hold(m, args, bt, f.cell_tables),
        forall|s: int|
            0 <= s < bt.den().len() ==> #[trigger] table_word(
                m,
                args,
                f.cell_tables.starts,
                f.cell_tables.kind,
                s,
            ) == Some(first_token_index(bt.den(), s)),
{
    bt.lemma_batch();
    reveal(piece_words);
    lemma_start_word(
        m,
        args,
        (f.recurrent_state, Some((f.cell_tables.starts, f.cell_tables.kind))),
        f.words,
        bt.den(),
    );
    reveal(starts_hold);
    reveal(units_say);
    reveal(store_words_at);
}

/// The port's terms at batch token `i` of batched request `s`: its key and its count.
proof fn lemma_piece_terms(x: NamedUnit, bt: Batch, p: int, f: PieceTables, at: (int, int))
    requires
        bt.wf(),
        piece_form(x, p, f, bt.requests@.len() as int),
        piece_words(x.memory, x.args, f, bt.den()),
        0 <= at.0 < bt.den().len() && 0 <= at.1 < bt.den()[at.0].count,
    ensures
        ({
            let (b, t) = (bt.den(), x.binding.inputs[p]);
            let item = first_token_index(b, at.0) + at.1;
            &&& x.contract.inputs[p].pin.get() matches Some(pin) && pinned_at(
                x.memory,
                x.args,
                pin,
                item,
            ) == Some(at.0)
            &&& pin_eval(x.memory, x.args, x.contract.inputs[p].pin, seq![item], t.index) == Some(
                first_token_index(b, at.0),
            )
            &&& pin_eval(x.memory, x.args, t.pin, seq![item, 0], t.group) == Some(-3int)
            &&& pin_eval(x.memory, x.args, t.pin, seq![item, 0], t.index) == Some(
                first_token_index(b, at.0),
            )
            &&& member_count(x.memory, x.args, x.contract.inputs[p], item) == if b[at.0].chain.len()
                > b[at.0].count {
                1int
            } else {
                0
            }
        }),
{
    hide(eval_affine);
    let (b, s) = (bt.den(), at.0);
    let (t, port) = (x.binding.inputs[p], x.contract.inputs[p]);
    let item = first_token_index(b, s) + at.1;
    reveal(piece_form);
    let pin = port.pin.get()->Some_0;
    bt.lemma_batch();
    lemma_piece_starts(x.memory, x.args, f, bt);
    lemma_batch_token_pin(x.memory, x.args, bt, f.cell_tables, pin, at);
    lemma_has_word(x.memory, x.args, f, b, s);
    lemma_word_at_pinned_request(
        x.memory,
        x.args,
        f.cell_tables.starts,
        f.cell_tables.kind,
        item,
        s,
        first_token_index(b, s),
    );
    lemma_word_at_pinned_request(
        x.memory,
        x.args,
        f.recurrent_state.has,
        f.recurrent_state.has_kind,
        item,
        s,
        if b[s].chain.len() > b[s].count {
            1int
        } else {
            0
        },
    );
    lemma_const(x.memory, x.args, pin_point(item, 0, s), t.group, -3);
    assert(affine_pinned(t.group, 2));
}

/// **`(-3, starts[s])` names the step before the piece of batched request `s`, at each of its batch
/// tokens.** The port has no member if there is no such step: at a request's first piece, whose
/// word `has` is 0.
pub proof fn lemma_piece_names_step(
    x: NamedUnit,
    g: StepSchema,
    bt: Batch,
    p: int,
    f: PieceTables,
    at: (int, int),
)
    requires
        bt.wf() && rows_named(x.names, bt.den()) && batched_requests_in_step_graph(
            x.world.step_graph,
            g,
            SubmittedAs::Tokens(bt),
        ),
        carries_chain(g) && backs_named(
            x.names,
            x.world.step_graph,
            session_edges(g).back,
            batch_steps(bt.den(), bt.den().len() as int),
        ),
        piece_form(x, p, f, bt.requests@.len() as int),
        piece_words(x.memory, x.args, f, bt.den()),
        0 <= at.0 < bt.den().len() && 0 <= at.1 < bt.den()[at.0].count,
    ensures
        piece_at(x, g, bt.den(), p, at.0, at.1),
{
    let (b, s) = (bt.den(), at.0);
    lemma_piece_terms(x, bt, p, f, at);
    lemma_row_parent(x.world.step_graph, g, bt, s, 0);
    let (key, steps) = (
        ItemKey { group: -3, index: first_token_index(b, s) },
        batch_steps(b, b.len() as int),
    );
    lemma_own_step(b, s, 0);
    lemma_back_key(x.names, x.world.step_graph, session_edges(g).back, steps, key);
    reveal(piece_at);
}

/// The port's one member at batch token `at.1` of batched request `at.0`, if it has any: the step
/// that its key names.
pub(super) proof fn lemma_piece_member(
    x: NamedUnit,
    g: StepSchema,
    b: Seq<BatchedRequest>,
    p: int,
    at: (int, int),
    j: int,
)
    requires
        piece_at(x, g, b, p, at.0, at.1),
        0 <= j < member_count(
            x.memory,
            x.args,
            x.contract.inputs[p],
            first_token_index(b, at.0) + at.1,
        ),
    ensures
        ({
            let key = ItemKey { group: -3, index: first_token_index(b, at.0) };
            x.names.contains_key(key) && member_id(
                x.memory,
                x.args,
                x.names,
                x.binding.inputs[p],
                first_token_index(b, at.0) + at.1,
                j,
            ) == Some(ValueId { step: x.names[key], node: x.binding.inputs[p].node })
        }),
{
    hide(member_count);
    hide(member_id);
    hide(pin_eval);
    hide(pinned_at);
    reveal(piece_at);
}

/// **The port's member is a step of the item's own request, at each batch token of the piece**: it
/// is `i + 1` steps back from the step of batch token `i`, on the edge between records. So even
/// where an item continues from the batch token before and does not use the port's value, the value
/// that it reads there is of no other request.
pub proof fn lemma_piece_ancestor(x: NamedUnit, g: StepSchema, bt: Batch, p: int, at: (int, int))
    requires
        bt.wf() && batched_requests_in_step_graph(x.world.step_graph, g, SubmittedAs::Tokens(bt)),
        carries_chain(g),
        0 <= at.0 < bt.den().len() && 0 <= at.1 < bt.den()[at.0].count,
        piece_at(x, g, bt.den(), p, at.0, at.1),
    ensures
        ({
            let (b, (s, i)) = (bt.den(), at);
            let old = b[s].chain.len() - b[s].count;
            old > 0 ==> ancestor(
                x.world.step_graph,
                b[s].chain[old + i],
                session_edges(g).back,
                (i + 1) as nat,
            ) == Some(x.names[ItemKey { group: -3, index: first_token_index(b, s) }])
        }),
{
    hide(member_count);
    hide(member_id);
    hide(pin_eval);
    reveal(piece_at);
    let (b, (s, i), e) = (bt.den(), at, session_edges(g).back);
    let c = b[s].chain;
    let old = c.len() - b[s].count;
    lemma_row_parent(x.world.step_graph, g, bt, s, 0);
    lemma_row_parent(x.world.step_graph, g, bt, s, i);
    if old > 0 {
        assert(is_chain_to(x.world.step_graph, c.last(), e, c)) by {
            lemma_batched_requests_lines(x.world.step_graph, g, SubmittedAs::Tokens(bt));
            assert(b[s].chain.len() > 0);
        }
        lemma_chain_take(x.world.step_graph, c.last(), e, c, old + i);
        lemma_chain_back(x.world.step_graph, c[old + i], e, c.take(old + i + 1), (i + 1) as nat);
    }
}

/// **At the first batch token of a piece the two forms of the key name the same step**: what
/// `piece_at` says there is what `previous_step_member_matches` says of a port with the key
/// `(-3, t)`. In a piece of one batch token the two forms are therefore equal.
pub proof fn lemma_piece_first(x: NamedUnit, g: StepSchema, bt: Batch, p: int, s: int)
    requires
        bt.wf() && rows_named(x.names, bt.den()),
        batch_token_key(x.binding.item_group, x.binding.item_index),
        0 <= s < bt.den().len() && 0 < bt.den()[s].count,
        piece_at(x, g, bt.den(), p, s, 0),
    ensures
        previous_step_member_matches(x, g, p, first_token_index(bt.den(), s)),
{
    hide(member_count);
    hide(member_id);
    hide(pin_eval);
    reveal(piece_at);
    let (b, item) = (bt.den(), first_token_index(bt.den(), s));
    if x.step(item) is Some {
        bt.lemma_batch();
        assert(b[s].wf());
        assert(b[s].count <= b[s].chain.len()) by {
            reveal(BatchedRequest::wf);
        }
        lemma_item_row(x, item);
        lemma_position_names_step(b, StepId(0), s, b[s].chain.len() - b[s].count);
        lemma_rows_named(x.names, b, ItemKey { group: -2, index: item });
    }
}

// ---------------------------------------------------------------- The givers
/// Each port of the unit that has the step before a piece reads tables that have the batch's words.
/// This follows from verified startup's check and from what the session shows of its stores
/// (`pieces_read_by_tables::lemma_unit_pieces`).
#[verifier::opaque]
pub open spec fn pieces_there(x: NamedUnit, bt: Batch) -> bool {
    forall|p: int|
        0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && #[trigger] of_piece(x, p)
            ==> exists|f: PieceTables| #[trigger]
            piece_form(x, p, f, bt.requests@.len() as int) && piece_words(
                x.memory,
                x.args,
                f,
                bt.den(),
            )
}

/// **`pieces_held` of one unit of a record of tokens**, from the words in memory when it starts.
pub proof fn lemma_pieces_held(x: NamedUnit, g: StepSchema, bt: Batch)
    requires
        bt.wf() && rows_named(x.names, bt.den()) && batched_requests_in_step_graph(
            x.world.step_graph,
            g,
            SubmittedAs::Tokens(bt),
        ),
        carries_chain(g) && backs_named(
            x.names,
            x.world.step_graph,
            session_edges(g).back,
            batch_steps(bt.den(), bt.den().len() as int),
        ),
        pieces_there(x, bt),
    ensures
        pieces_held(x, g, SubmittedAs::Tokens(bt)),
{
    reveal(pieces_held);
    assert forall|p: int, s: int, i: int|
        0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && of_piece(x, p) && 0 <= s
            < bt.den().len() && 0 <= i < bt.den()[s].count && first_token_index(bt.den(), s) + i
            < x.items() implies #[trigger] piece_at(x, g, bt.den(), p, s, i) by {
        reveal(pieces_there);
        let f = choose|f: PieceTables| #[trigger]
            piece_form(x, p, f, bt.requests@.len() as int) && piece_words(
                x.memory,
                x.args,
                f,
                bt.den(),
            );
        lemma_piece_names_step(x, g, bt, p, f, (s, i));
    }
}

} // verus!
