//! **A whole block, right as it is written** (`lemma_block_written`): the statements about each
//! table give all that the record check concludes of a finished block (`block_checked`), and no
//! word is read for it.
//!
//! What this needs of a plan is shown once, at its verified startup ([`know_leaves`]). What it
//! needs of a step is said in [`StepGives`] and `batch_fits`: the batch, its pages, what the stores
//! said, the values, and that the batch fits the plan. Whoever makes the batch proves these, so
//! they cost a step nothing here.
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use super::super::opened::{EntryKind, OpenedPlan};
use super::super::record_aux_inputs::TokenAuxiliaryInput;
use super::super::record_cells::BatchPages;
use super::super::record_feed::FeedGiven;
use super::super::record_states::SpecUnitWords;
use super::super::record_check::InvocationPlaces;
use super::super::record_params::ParamNames;
use super::super::record_writer::{LeafWriteSpec, PlanBlockWriter};
use super::leaf::{open_leaf, LeafWithFact, LeafOpen};
#[cfg(verus_keep_ghost)]
use super::{
    beside::beside_written,
    cell_laws::counted,
    cells::{cells_fit, cells_of, lemma_fit_said, write_room},
    const_laws::consts_written,
    leaf_rest::leaf_rest,
    feed::feed_words,
    leaf::{cell_form, leaf_form, leaf_inside, leaf_lies, leaf_written, lemma_leaf_written},
    picks::pick_words,
    placed_words::{
        block_words, cells_place, feed_in, lemma_aux_in, lemma_block_words, lemma_cells_place,
        lemma_placed_table, lemma_state_place, state_place,
    },
    states::{own_state_written, state_fits, states_written, store_words_of},
    block_lists::lists_written,
    aux_inputs::aux_of,
    window_laws::window_written,
};
#[cfg(verus_keep_ghost)]
use super::lows::{lemma_starts_said, lows_placed, token_aux_inputs_match_batch};
#[cfg(verus_keep_ghost)]
use super::super::{
    eval::params_are,
    leaves::{client_fact, leaf_fact_ok, made_env, LeafEnv, LeafCheckInputs},
    record_cells::{cells_say, room_of, words_say},
    record_check::{
        block_aux_say, block_cells_say, block_checked, block_in, block_units_say, bufs_judged,
        carried_outside, leaves_hold, params_counted, parts_inside, parts_judged, parts_apart,
        parts_cover, tokens_are_outputs, steps_all_give, InboxPart, InvocationCheckInputs,
    },
    record_aux_inputs::{aux_say, no_value_read, every_batch_token_alone, of_kind},
    record_feed::feed_say,
    record_picks::{output_count_before, picks_match},
    record_states::{
        all_stated, intermediate_states_match_table, lives_counted, room, units_say, StoreTables,
    },
    record_write_states::{has_state_plan_for, state_for, states_for, StateWritePlan},
    record_writer::has_leaf,
};
#[cfg(verus_keep_ghost)]
use crate::frame_names::BatchedRequest;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, words_of};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use crate::frame_names::{batch_steps, frame_names, lemma_batch_len};
use crate::batch::Batch;
use coral_plan_ir::data::{AssertData, ViewData};
use coral_spec::model::eval::Env;
use coral_plan_ir::terms::kind_eq;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::decodes_word;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::formats::one_word;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, Mem, MemAssert, ParamId};
use vstd::prelude::*;

verus! {

/// What a step's block is made from.
pub ghost struct StepGives {
    /// The batch.
    pub batch: Batch,
    /// For each store of pages, the pages of each batched request.
    pub pages: Seq<BatchPages<'static>>,
    /// For each store of states, what it said of the batch.
    pub words: Seq<SpecUnitWords>,
    /// Which batch tokens the GPU feeds.
    pub fed: Option<FeedGiven>,
    /// What the session says of the auxiliary inputs that each batch token reads.
    pub token_aux_inputs: Seq<TokenAuxiliaryInput>,
    /// The values of the steps.
    pub values: Env,
}

// ---------------------------------------------------------------- The leaves, once a plan
/// The leaf of writer `s`, with its fact `a`.
// verus-lint: allow(no-new-open-spec): one struct
pub open spec fn leaf_of(
    s: LeafWriteSpec,
    open: LeafOpen,
    t: InvocationPlaces,
    a: AssertData,
) -> LeafWithFact {
    LeafWithFact { spec: s, open, picks: t.picks, view: a->view, target: a->target }
}

/// Writer `s` is for a client leaf of the plan: the fact reads what `s` writes (`leaf_form`), a
/// word of the writer's kind, inside the block. The parameter that counts the outputs or the steps
/// counts the leaf's rows.
#[verifier::opaque]
pub open spec fn leaf_known(
    s: LeafWriteSpec,
    open: LeafOpen,
    t: InvocationPlaces,
    o: OpenedPlan,
    names: ParamNames,
) -> bool {
    let x = s.fact_index as int;
    let l = leaf_of(s, open, t, o.facts()[x]);
    &&& x < o.facts().len() && x < o.kinds().len() && o.facts()[x] is Stores && leaf_form(l)
        && leaf_inside(l, t.parts@)
    &&& one_word(l.view.den(), s.kind.den()) && decodes_word(
        o.cx(),
        l.view.den().codec,
        s.kind.den(),
    )
    &&& open.items == if s.picked_only {
        names.picks
    } else {
        names.steps
    }
}

/// **Every client leaf of the plan has a writer whose words its fact reads.**
#[verifier::opaque]
pub open spec fn leaves_known(
    w: PlanBlockWriter,
    opens: Seq<LeafOpen>,
    t: InvocationPlaces,
    o: OpenedPlan,
    names: ParamNames,
) -> bool {
    &&& opens.len() == w.leaves_plan@.len()
    &&& forall|i: int|
        0 <= i < opens.len() ==> leaf_known(w.leaves_plan@[i], #[trigger] opens[i], t, o, names)
    &&& forall|x: int|
        0 <= x < o.facts().len() && client_fact(o.graph(), #[trigger] o.facts()[x]) ==> has_leaf(
            w.leaves_plan@,
            x,
        )
}

/// Reads the form of the leaf that `s` writes; `None` if it is not `leaf_known`.
fn know_leaf(
    s: &LeafWriteSpec,
    t: &InvocationPlaces,
    o: &OpenedPlan,
    facts: &[AssertData],
    names: &ParamNames,
) -> (r: Option<LeafOpen>)
    requires
        o.wf() && o.facts() == facts@,
    ensures
        r matches Some(open) ==> leaf_known(*s, open, *t, *o, *names),
{
    let x = s.fact_index;
    if x >= facts.len() {
        return None;
    }
    proof {
        o.lemma_len();
        o.lemma_kind(x as int);
    }
    let AssertData::Stores { view, target } = &facts[x] else { return None };
    let EntryKind::ClientLeaf { word } = o.kind(x) else { return None };
    let open = open_leaf(s, t.picks.as_ref(), view, target)?;
    if !kind_eq(&word, &s.kind) || open.items != (if s.picked_only {
        names.picks
    } else {
        names.steps
    }) {
        return None;
    }
    let ghost l = leaf_of(*s, open, *t, facts@[x as int]);
    proof {
        assert(leaf_form(l));
        reveal(cell_form);
    }
    if !in_a_part(s, view, t, Ghost(l)) {
        return None;
    }
    proof {
        reveal(leaf_known);
    }
    Some(open)
}

/// Whether the leaf that `s` writes lies in a part of the block, whose buffer is the one that its
/// fact reads.
fn in_a_part(
    s: &LeafWriteSpec,
    view: &ViewData,
    t: &InvocationPlaces,
    l: Ghost<LeafWithFact>,
) -> (r: bool)
    requires
        l@.spec == *s && l@.view == *view && view.cells@.len() == 1,
    ensures
        r ==> leaf_inside(l@, t.parts@),
{
    let mut i: usize = 0;
    while i < t.parts.len()
        invariant
            l@.spec == *s && l@.view == *view && view.cells@.len() == 1,
        decreases t.parts@.len() - i,
    {
        let p = &t.parts[i];
        if p.buffer.0 == view.cells[0].buffer.0 && s.span_start >= p.start && s.span_start - p.start
            == s.base_off && s.span_end <= p.end {
            proof {
                reveal(leaf_inside);
                assert(leaf_lies(l@, t.parts@[i as int]));
            }
            return true;
        }
        i += 1;
    }
    false
}

/// Whether a writer writes the leaf of fact `x`.
fn leaf_writer(leaves: &[LeafWriteSpec], x: usize) -> (r: bool)
    ensures
        r ==> has_leaf(leaves@, x as int),
{
    let mut i: usize = 0;
    while i < leaves.len()
        decreases leaves@.len() - i,
    {
        if leaves[i].fact_index == x {
            proof {
                reveal(has_leaf);
                assert(leaves@[i as int].fact_index == x);
            }
            return true;
        }
        i += 1;
    }
    false
}

/// **Reads the form of every client leaf**, once at verified startup. The error is the entry fact
/// of a leaf that has no writer or a form that the writer's theorem does not cover.
pub fn know_leaves(
    w: &PlanBlockWriter,
    t: &InvocationPlaces,
    o: &OpenedPlan,
    facts: &[AssertData],
    names: &ParamNames,
) -> (r: Result<Vec<LeafOpen>, usize>)
    requires
        o.wf() && o.facts() == facts@,
    ensures
        r matches Ok(opens) ==> leaves_known(*w, opens@, *t, *o, *names),
{
    let mut opens: Vec<LeafOpen> = Vec::new();
    let mut i: usize = 0;
    while i < w.leaves_plan.len()
        invariant
            o.wf() && o.facts() == facts@,
            i == opens@.len() <= w.leaves_plan@.len(),
            forall|j: int|
                0 <= j < i ==> leaf_known(w.leaves_plan@[j], #[trigger] opens@[j], *t, *o, *names),
        decreases w.leaves_plan@.len() - i,
    {
        match know_leaf(&w.leaves_plan[i], t, o, facts, names) {
            Some(open) => opens.push(open),
            None => return Err(w.leaves_plan[i].fact_index),
        }
        i += 1;
    }
    let mut x: usize = 0;
    while x < facts.len()
        invariant
            o.wf() && o.facts() == facts@ && x <= facts@.len(),
            forall|y: int|
                0 <= y < x && client_fact(o.graph(), #[trigger] facts@[y]) ==> has_leaf(
                    w.leaves_plan@,
                    y,
                ),
        decreases facts@.len() - x,
    {
        proof {
            o.lemma_len();
            o.lemma_kind(x as int);
        }
        if let EntryKind::ClientLeaf { .. } = o.kind(x) {
            if !leaf_writer(w.leaves_plan.as_slice(), x) {
                return Err(x);
            }
        }
        x += 1;
    }
    proof {
        reveal(leaves_known);
    }
    Ok(opens)
}

// ---------------------------------------------------------------- The block, a step
/// The tables of store `e` of pages are written: their words say what `words_say` asks.
// verus-lint: allow(bytes, no-new-open-spec): the term that `block_written` is matched on
pub open spec fn store_written(b: Seq<u8>, w: PlanBlockWriter, r: StepGives, e: int) -> bool {
    w.cells_plans@[e].requests < usize::MAX && words_say(
        cells_of(b, w.cells_plans@[e]),
        r.pages[e],
        r.batch,
        write_room(w.cells_plans@[e]),
    )
}

/// Leaf `i` has the values of its steps.
// verus-lint: allow(bytes, no-new-open-spec): the term that `block_written` is matched on
pub open spec fn values_written(b: Seq<u8>, w: PlanBlockWriter, r: StepGives, i: int) -> bool {
    leaf_written(b, w.leaves_plan@[i], r.batch, r.values)
}

/// Leaf `i` is 0 in each row that belongs to no step.
// verus-lint: allow(bytes, no-new-open-spec): the term that `block_written` is matched on
pub open spec fn rest_written(b: Seq<u8>, w: PlanBlockWriter, r: StepGives, i: int) -> bool {
    leaf_rest(b, w.leaves_plan@[i], r.batch)
}

/// **Every table of the plan's block is written for the step `r`.** The writer gives it.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn block_written(b: Seq<u8>, w: PlanBlockWriter, r: StepGives) -> bool {
    &&& b.len() == w.block_len
    &&& forall|e: int| 0 <= e < w.cells_plans@.len() ==> #[trigger] store_written(b, w, r, e)
    &&& w.picks_plan matches Some(k) ==> picks_match(pick_words(b, k), r.batch)
    &&& w.feed_plan matches Some(k) ==> (r.fed matches Some(x) && feed_say(
        feed_words(b, k),
        x.ups,
        x.prev,
    ))
    &&& w.aux_inputs_plan matches Some(k) ==> aux_say(
        aux_of(b, k),
        (k.tokens as int, 0),
        r.token_aux_inputs,
    )
    &&& states_written(b, w.states_plan@, r.words, r.batch.den()) && consts_written(
        b,
        w.consts_plan@,
    )
    &&& w.runs_plan.tables@.len() > 0 ==> lists_written(b, w.runs_plan, r.batch)
    &&& forall|i: int| 0 <= i < w.leaves_plan@.len() ==> #[trigger] values_written(b, w, r, i)
    &&& forall|i: int| 0 <= i < w.leaves_plan@.len() ==> #[trigger] rest_written(b, w, r, i)
    &&& forall|i: int| 0 <= i < w.windows_plan@.len() ==> #[trigger] window_there(b, w, r, i)
    &&& forall|i: int| 0 <= i < w.beside_plan@.len() ==> #[trigger] beside_there(b, w, r, i)
}

/// List `i` of those that split the requests between two kernels is written.
// verus-lint: allow(bytes, no-new-open-spec): the block's bytes, which a writer fills; the term that `block_written` is matched on
pub open spec fn beside_there(b: Seq<u8>, w: PlanBlockWriter, r: StepGives, i: int) -> bool {
    let t = w.beside_plan@[i];
    t.store < r.words.len() && beside_written(b, t, r.words[t.store as int], r.batch)
}

/// The two additional tables of the `i`-th store that is read through a window are written.
// verus-lint: allow(bytes, no-new-open-spec): the block's bytes, which a writer fills; the term that `block_written` is matched on
pub open spec fn window_there(b: Seq<u8>, w: PlanBlockWriter, r: StepGives, i: int) -> bool {
    let x = w.windows_plan@[i];
    x.store < w.cells_plans@.len() && x.store < r.pages.len() && window_written(
        b,
        x,
        w.cells_plans@[x.store as int],
        r.pages[x.store as int],
        r.batch,
    )
}

/// The batch fits store `e` of the plan.
// verus-lint: allow(no-new-open-spec): the term that `batch_fits` is matched on
pub open spec fn store_fits(t: InvocationPlaces, r: StepGives, e: int) -> bool {
    cells_fit(t.cells@[e].at, r.pages[e], r.batch)
}

/// **The batch fits the plan**: each store's pages, and the pick table. If the plan hands every
/// batch token to the host, each step gives an output. If a batch token reads a value or is
/// computed together with others, the plan has tables that say so. Whoever makes the batch gives
/// it.
#[verifier::opaque]
pub open spec fn batch_fits(t: InvocationPlaces, r: StepGives) -> bool {
    &&& r.batch.wf() && t.cells@.len() <= r.pages.len()
    &&& forall|e: int| 0 <= e < t.cells@.len() ==> #[trigger] store_fits(t, r, e)
    &&& t.picks matches Some(k) ==> output_count_before(r.batch, r.batch.requests@.len() as int)
        <= k.entries
    &&& t.every_step ==> steps_all_give(r.batch)
    &&& t.aux_inputs matches Some(x) ==> r.token_aux_inputs.len() <= x.tokens && (
    x.values matches Some(v) ==> of_kind(r.token_aux_inputs, v.kind))
    &&& t.aux_inputs matches Some(x) ==> (x.groups matches Some(g) ==> token_aux_inputs_match_batch(
        r.batch,
        r.token_aux_inputs,
        g,
    ))
    &&& !(t.aux_inputs matches Some(x) && x.values is Some) ==> no_value_read(r.token_aux_inputs)
    &&& !(t.aux_inputs matches Some(x) && x.groups is Some) ==> every_batch_token_alone(
        r.token_aux_inputs,
    )
}

/// What a block is judged for is the step `r`.
// verus-lint: allow(no-new-open-spec): the fields that `judged_for` compares
pub open spec fn judged_as_made(
    made: InvocationCheckInputs,
    t: InvocationPlaces,
    o: OpenedPlan,
    r: StepGives,
    load: StepId,
) -> bool {
    &&& made_places(made, t) && made_leaves(made.leaves, o, r, load)
    &&& made.batch == Some(r.batch) && made.pages == r.pages && made.words == r.words && made.fed
        == r.fed && made.token_aux_inputs == r.token_aux_inputs
    &&& made.carried.len() == 0
}

/// The block is judged at the plan's places.
// verus-lint: allow(no-new-open-spec): the plan's fields that `judged_for` compares
pub open spec fn made_places(made: InvocationCheckInputs, t: InvocationPlaces) -> bool {
    &&& made.parts == t.parts@ && made.cells == t.cells@ && made.picks == t.picks && made.feed
        == t.feed
    &&& made.aux_inputs == t.aux_inputs && made.recurrent_states == t.recurrent_states@
        && made.every_step == t.every_step
}

/// The leaves are the plan's, with the step's values and names.
// verus-lint: allow(no-new-open-spec): the leaves' fields that `judged_for` compares
pub open spec fn made_leaves(
    l: LeafCheckInputs,
    o: OpenedPlan,
    r: StepGives,
    load: StepId,
) -> bool {
    &&& l.facts == o.facts() && l.cx == o.cx() && l.graph == o.graph() && l.values == r.values
    &&& l.names == frame_names(r.batch.den(), load) && l.steps == batch_steps(
        r.batch.den(),
        r.batch.requests@.len() as int,
    )
}

/// The cells of every store, in the block's words.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_stores_written(
    b: Seq<u8>,
    w: PlanBlockWriter,
    t: InvocationPlaces,
    facts: Seq<AssertData>,
    r: StepGives,
)
    requires
        parts_apart(t.parts@),
        w.for_plan(t, facts) && block_written(b, w, r) && batch_fits(t, r),
    ensures
        block_cells_say(b, t.parts@, r.pages, r.batch, t.cells@),
{
    w.lemma_places(t, facts);
    reveal(block_written);
    reveal(batch_fits);
    reveal(block_cells_say);
    assert forall|e: int| 0 <= e < t.cells@.len() implies (cells_place(
        t.parts@,
        (#[trigger] t.cells@[e]).at,
    ) matches Some(x) && cells_say(Some(cells_of(b, x)), r.pages[e], r.batch, t.cells@[e].at)) by {
        assert(store_written(b, w, r, e) && store_fits(t, r, e));
        let x = w.cells_plans@[e];
        lemma_cells_place(t.parts@, t.cells@[e].at, x);
        assert(write_room(x) == room_of(t.cells@[e].at));
        lemma_fit_said(cells_of(b, x), r.pages[e], r.batch, t.cells@[e].at);
    }
}

/// The words of every store that the plan has, in the block's words: those of its writer.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_units_written(
    b: Seq<u8>,
    parts: Seq<InboxPart>,
    ws: Seq<StateWritePlan>,
    at: Seq<Option<StoreTables>>,
    given: (Seq<SpecUnitWords>, Seq<BatchedRequest>),
)
    requires
        parts_apart(parts),
        states_for(ws, at, parts, at.len() as int),
        states_written(b, ws, given.0, given.1),
    ensures
        block_units_say(b, parts, at, given.0, given.1),
{
    reveal(block_units_say);
    let (words, batch) = given;
    assert forall|g: int| 0 <= g < at.len() && #[trigger] at[g] is Some implies {
        let t = at[g]->Some_0;
        &&& g < words.len() && words[g].reads.len() == batch.len()
        &&& state_place(parts, t) matches Some(v) && units_say(
            Some(store_words_of(b, v)),
            words[g],
            batch,
            room(t.inbox),
        )
        &&& intermediate_states_match_table(t.inbox.cut is Some, batch)
    } by {
        reveal(states_for);
        reveal(has_state_plan_for);
        reveal(states_written);
        assert(has_state_plan_for(ws, g));
        let i = choose|i: int| 0 <= i < ws.len() && (#[trigger] ws[i]).store == g;
        let (w, t) = (ws[i], at[g]->Some_0);
        assert(own_state_written(b, w, words, batch));
        assert(state_for(w, t, parts));
        reveal(state_fits);
        reveal(state_for);
        lemma_state_place(parts, t, w);
        let v = state_place(parts, t)->0;
        reveal(store_words_of);
        assert(store_words_of(b, v) == store_words_of(b, w));
    }
}

/// The pick table, the feed table, the tables of auxiliary inputs and the stores' words, in the
/// block's words.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_tables_written(
    b: Seq<u8>,
    w: PlanBlockWriter,
    t: InvocationPlaces,
    facts: Seq<AssertData>,
    r: StepGives,
)
    requires
        parts_apart(t.parts@),
        w.for_plan(t, facts) && block_written(b, w, r) && batch_fits(t, r) && lows_placed(w, t),
    ensures
        t.picks matches Some(k) ==> (block_words(
            t.parts@,
            b,
            k.at,
            k.kind,
            k.entries as nat,
        ) matches Some(ws) && picks_match(ws, r.batch)),
        t.feed matches Some(f) ==> (r.fed matches Some(x) && feed_in(t.parts@, b, f) matches Some(
            fw,
        ) && feed_say(fw, x.ups, x.prev)),
        block_aux_say(b, t.parts@, t.aux_inputs, r.token_aux_inputs),
        block_units_say(b, t.parts@, t.recurrent_states@, r.words, r.batch.den()),
{
    let parts = t.parts@;
    w.lemma_places(t, facts);
    reveal(block_written);
    reveal(batch_fits);
    reveal(block_aux_say);
    if let Some(k) = t.picks {
        let p = w.picks_plan.unwrap();
        lemma_block_words(parts, b, k.at, k.kind, k.entries as nat, p.at as int);
        assert(pick_words(b, p) == words_of(b, column_at(p.at, k.kind, k.entries as int)));
    }
    if let Some(f) = t.feed {
        let (p, kind) = (w.feed_plan.unwrap(), WordKindData::I32);
        lemma_block_words(parts, b, f.has, kind, f.tokens as nat, p.has_at as int);
        lemma_block_words(parts, b, f.src, kind, f.tokens as nat, p.src_at as int);
        assert(feed_words(b, p) == (
            words_of(b, column_at(p.has_at, kind, f.tokens as int)),
            words_of(b, column_at(p.src_at, kind, f.tokens as int)),
        ));
    }
    if let Some(f) = t.aux_inputs {
        let (p, kind, n) = (w.aux_inputs_plan.unwrap(), WordKindData::I32, f.tokens as nat);
        let lows: (Option<Seq<int>>, Option<Seq<int>>) = match f.groups {
            Some(g) => (
                match g.near {
                    Some(x) => block_words(parts, b, x.0, kind, n),
                    None => None,
                },
                match g.whole {
                    Some(x) => block_words(parts, b, x.0, kind, n),
                    None => None,
                },
            ),
            None => (None, None),
        };
        if let Some(g) = f.groups {
            lemma_starts_said(b, w, t, r, f, g);
        }
        lemma_aux_in(parts, b, f, p, lows);
        reveal(aux_say);
    }
    lemma_units_written(b, parts, w.states_plan@, t.recurrent_states@, (r.words, r.batch.den()));
}

/// What the client leaves of a plan rest on.
pub ghost struct ClientLeavesOfPlan {
    /// How the plan's block is written.
    pub w: PlanBlockWriter,
    /// What verified startup found of each leaf.
    pub opens: Seq<LeafOpen>,
    /// The plan's places.
    pub t: InvocationPlaces,
    /// Its entry facts, opened.
    pub o: OpenedPlan,
    /// Which parameter is which count.
    pub names: ParamNames,
}

/// Client fact `x` holds, in a memory that holds the block.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_client_written(
    e: LeafEnv,
    b: Seq<u8>,
    params: Seq<i64>,
    c: ClientLeavesOfPlan,
    r: StepGives,
    lx: (StepId, int),
)
    requires
        block_in(e.mem, e.args, c.t.parts@, b) && parts_inside(c.t.parts@, b.len() as int)
            && parts_apart(c.t.parts@) && params_are(params, e.args),
        c.w.for_plan(c.t, c.o.facts()) && block_written(b, c.w, r) && batch_fits(c.t, r)
            && leaves_known(c.w, c.opens, c.t, c.o, c.names) && lows_placed(c.w, c.t),
        counted(params, c.names, r.batch) && c.names.steps < params.len() && (c.t.picks is Some
            ==> c.names.picks < params.len()),
        e.cx == c.o.cx() && e.env == r.values,
        e.names == frame_names(r.batch.den(), lx.0) && e.steps == batch_steps(
            r.batch.den(),
            r.batch.requests@.len() as int,
        ),
        0 <= lx.1 < c.o.facts().len() && client_fact(c.o.graph(), c.o.facts()[lx.1]),
    ensures
        leaf_fact_ok(e, c.o.facts()[lx.1].den()),
{
    reveal(leaves_known);
    let x = lx.1;
    assert(has_leaf(c.w.leaves_plan@, x));
    reveal(has_leaf);
    let i = choose|i: int|
        0 <= i < c.w.leaves_plan@.len() && (#[trigger] c.w.leaves_plan@[i]).fact_index == x;
    let (s, open, a) = (c.w.leaves_plan@[i], c.opens[i], c.o.facts()[x]);
    assert(leaf_known(s, open, c.t, c.o, c.names));
    reveal(leaf_known);
    let l = leaf_of(s, open, c.t, a);
    assert(values_written(b, c.w, r, i)) by {
        reveal(block_written);
    }
    assert(r.batch.wf()) by {
        reveal(batch_fits);
    }
    assert(s.picked_only ==> c.t.picks is Some) by {
        reveal(super::leaf::name_form);
    }
    lemma_tables_written(b, c.w, c.t, c.o.facts(), r);
    if let Some(k) = c.t.picks {
        lemma_placed_table(e.mem, e.args, c.t.parts@, b, k.at, k.kind, k.entries as nat);
    }
    r.batch.lemma_batch();
    lemma_batch_len(r.batch.den(), r.batch.requests@.len() as int);
    assert(e.args.ints == ints_den(params) && params[open.items as int] == super::leaf::items_used(
        s,
        r.batch,
    )) by {
        reveal(params_are);
        reveal(counted);
    }
    lemma_leaf_written(e, c.t.parts@, b, l, r.batch, lx.0);
    assert(a.den() == MemAssert::Stores { view: l.view.den(), target: l.target.den() }) by {
        reveal(AssertData::den);
    }
}

/// **A block that is written is checked**: all that `block_checked` says of a finished block, from
/// what each table's writer promises.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_block_written(
    b: Seq<u8>,
    made: InvocationCheckInputs,
    c: ClientLeavesOfPlan,
    r: StepGives,
    load: StepId,
)
    requires
        parts_cover(made.parts, b.len() as int) && parts_apart(made.parts) && parts_inside(
            made.parts,
            b.len() as int,
        ),
        parts_judged(
            made.parts,
            made.cells,
            made.picks,
            made.feed,
            made.recurrent_states,
            made.leaf_bufs,
        ) && bufs_judged(made),
        judged_as_made(made, c.t, c.o, r, load),
        c.w.for_plan(c.t, c.o.facts()) && block_written(b, c.w, r) && batch_fits(c.t, r)
            && leaves_known(c.w, c.opens, c.t, c.o, c.names) && lows_placed(c.w, c.t),
        counted(made.params, c.names, r.batch) && c.names.steps < made.params.len() && (
        c.t.picks is Some ==> c.names.picks < made.params.len()),
        params_counted(made) && lives_counted(
            made.recurrent_states,
            made.params,
            r.batch.requests@.len() as int,
        ) && all_stated(made.recurrent_states, r.batch.den()),
    ensures
        block_checked(b, made),
{
    let (parts, l) = (c.t.parts@, made.leaves);
    assert(carried_outside(made)) by {
        reveal(carried_outside);
    }
    assert(made.every_step ==> tokens_are_outputs(made)) by {
        reveal(batch_fits);
        reveal(tokens_are_outputs);
    }
    assert(c.t.cells@.len() <= r.pages.len()) by {
        reveal(batch_fits);
    }
    assert(c.t.feed is Some ==> r.fed is Some) by {
        c.w.lemma_places(c.t, c.o.facts());
        reveal(block_written);
    }
    lemma_stores_written(b, c.w, c.t, c.o.facts(), r);
    lemma_tables_written(b, c.w, c.t, c.o.facts(), r);
    assert(leaves_hold(b, made)) by {
        reveal(leaves_hold);
        assert forall|m: Mem, args: Args, x: int| #[trigger]
            block_in(m, args, made.parts, b) && params_are(made.params, args) && 0 <= x
                < l.facts.len() && client_fact(l.graph, l.facts[x]) && !made.carried.contains(
                x as usize,
            ) implies leaf_fact_ok(made_env(l, m, args), #[trigger] l.facts[x].den()) by {
            lemma_client_written(made_env(l, m, args), b, made.params, c, r, (load, x));
        }
    }
    reveal(block_checked);
}

} // verus!
