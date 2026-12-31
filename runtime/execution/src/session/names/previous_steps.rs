//! **The step before, for a batch token whose flag says that it has one**, for the names proof. A
//! recurrent layer reads the state that the request's previous step left. In a record of tokens the
//! port that reads it has the key `(-3, t)` for batch token `t`, and one member or none, as a flag
//! of the batch token says: a request's first step has no step before it. This file proves that
//! those flags agree with the step graph (`previous_step_ports_held`): the port has a member
//! exactly if the batch token's step has a parent on the edge between records, and that parent is
//! the step that the key names.
//!
//! This follows from three facts. Verified startup checked that the port counts by the word `has`
//! of a store's copy, after the upload that fills it
//! (`record_open_backs::plan_back_ports_use_words`). The session shows that the copy has the words
//! that the store gave, and that `has` is set exactly for a request whose first new step has a
//! parent on the edge between records (`flags_shown`), in the request's chain or not. The record's
//! names name that parent (`step_across::backs_named`).
//!
//! A store has one word for each batched request. That word speaks of a single batch token only if
//! each batched request runs one step, which verified startup requires (`starts` is `None`). So
//! under a plan with such a port, a record has one new batch token for each request.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::edges::session_edges;
#[cfg(verus_keep_ghost)]
use super::items::{lemma_const, lemma_var};
#[cfg(verus_keep_ghost)]
use super::join::{unit_at, NamedRun};
#[cfg(verus_keep_ghost)]
use super::windows::{lemma_token_at, NamedUnit};
#[cfg(verus_keep_ghost)]
use super::step_across::{
    backs_named, has_words_match_graph, lemma_back_key, lemma_own_step, kind_backs_named,
};
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::lemma_back_name;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    is_chain_to, step_graph_links, schema_links, schema_ok, lemma_chain_parent_at,
    lemma_step_graph_links, lemma_input_edge,
};
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use super::{
    pieces::pieces_held,
    pieces_read_by_tables::{lemma_unit_pieces, pieces_read_by_tables},
    plan_takes::lemma_unit,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::parent;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    staged_facts::{
        record_exits::{lemma_picked_word, picked_index},
        record_open_backs::{
            port_uses_has_word, plan_back_ports_use_words, copy_named, has_word_as_picks,
            some_copy_has_word, unit_back_ports_use_words,
        },
        record_states::{
            starts_copy, starts_from_upload, starts_there, state_read_written, state_read_at,
            words_from_upload, words_there,
        },
    },
    state_records::lemma_single_starts,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{
    bounds::{input_bounds_ok, lemma_bounds_unit},
    data::{ContractData, DeploymentData, PlanData},
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_finished_invocations;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{invocation_shape_ok, Deployment, PlanInvocation};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::entry;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_physical;
use coral_runtime_table_checks::staged_facts::record_open_backs::StoresAt;
use coral_runtime_table_checks::staged_facts::record_states::{StoreCopy, SpecUnitWords, StoreTables};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- What the names proof asks
/// **At item `i`, port `p` has the one member that the step graph gives, or none**: the step before
/// the item's on the edge between records, under the key `(-3, i)`.
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which its giver shows
pub open spec fn previous_step_member_matches(x: NamedUnit, g: StepSchema, p: int, i: int) -> bool {
    let k = ItemKey { group: -3, index: i };
    x.step(i) matches Some(s) ==> {
        let up = parent(x.world.step_graph, s, session_edges(g).back);
        &&& member_count(x.memory, x.args, x.contract.inputs[p], i) == if up is Some {
            1int
        } else {
            0
        }
        &&& up matches Some(q) ==> x.names.contains_key(k) && x.names[k] == q
    }
}

/// **Every port of the unit that reads the step before each batch token satisfies
/// `previous_step_member_matches`**, in a record of tokens and in a unit whose items are the batch
/// tokens. A pinned port with a key of group -3 reads the step before a whole piece instead
/// (`pieces::pieces_held`).
#[verifier::opaque]
pub open spec fn previous_step_ports_held(x: NamedUnit, g: StepSchema, kind: SubmittedAs) -> bool {
    kind is Tokens && batch_token_key(x.binding.item_group, x.binding.item_index) ==> forall|
        p: int,
        i: int,
    |
        0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && 0 <= i < x.items()
            && is_const(x.binding.inputs[p].group, -3) && x.binding.inputs[p].pin.get() is None
            ==> #[trigger] previous_step_member_matches(x, g, p, i)
}

/// **`previous_step_ports_held` and `pieces_held` for every unit of records 0 to `k`**, which have
/// finished. These are the two kinds of port with a key of group -3. `lemma_backs_in_place` proves
/// it from the tables that the stores gave.
#[verifier::opaque]
pub open spec fn previous_step_ports_in_place(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    j: NamedRun,
    k: nat,
) -> bool {
    forall|q: int, u: int|
        0 <= q <= k && q < r.invocations.len() && 0 <= u < r.invocations[q].units.len()
            ==> previous_step_ports_held(
            #[trigger] unit_at(cx, d, r, q, u),
            j.step_schema,
            j.kinds[q],
        ) && pieces_held(unit_at(cx, d, r, q, u), j.step_schema, j.kinds[q])
}

// ---------------------------------------------------------------- What the session shows
/// **The kernels of record `st` read the words `w` of store `t` in the copy `y`**, after its own
/// upload. These words say which batched requests continue from an older step, by the edge `on.1`
/// of the step graph `on.0`. The batched requests start where the copy's table of starts says, or
/// run one step each if the store has no such table. The kernels run as many batched requests as
/// the batch has.
#[verifier::opaque]
pub open spec fn flags_shown(
    st: PlanInvocation,
    t: StoreTables,
    y: StoreCopy,
    w: SpecUnitWords,
    b: Seq<BatchedRequest>,
    on: (StepGraph, EdgeId),
) -> bool {
    &&& words_from_upload(st, y.by(), y.at, w)
    &&& starts_from_upload(st, y.by(), starts_copy(t, y), t.inbox.requests, b)
    &&& st.args.ints.contains_key(ParamId(t.live as nat)) && st.args.ints[ParamId(t.live as nat)]
        == b.len()
    &&& has_words_match_graph(w.reads, on, b)
}

/// `flags_shown` for every copy of every store that the record's plan has. `words` gives the words
/// of each store.
#[verifier::opaque]
pub open spec fn stores_flagged(
    st: PlanInvocation,
    s: StoresAt,
    words: spec_fn(int) -> SpecUnitWords,
    b: Seq<BatchedRequest>,
    on: (StepGraph, EdgeId),
) -> bool {
    forall|g: int, c: int| #[trigger]
        copy_named(s, g, c) ==> flags_shown(st, s[g]->0.tables, s[g]->0.copies[c], words(g), b, on)
}

// ---------------------------------------------------------------- The giver
/// A request's chain runs along the edge between records.
// verus-lint: allow(no-new-open-spec): one comparison, which verified startup makes
pub open spec fn carries_chain(g: StepSchema) -> bool {
    input_edge(g) == Some(session_edges(g).back)
}

/// Port `p` has a member at the item of batch token `i` of batched request `s` exactly if its step
/// has one before it on edge `e`.
// verus-lint: allow(no-new-open-spec): a premise of the giver, which the flags' check shows
pub(crate) open spec fn flag_there(
    x: NamedUnit,
    e: EdgeId,
    b: Seq<BatchedRequest>,
    p: int,
    s: int,
    i: int,
) -> bool {
    member_count(x.memory, x.args, x.contract.inputs[p], first_token_index(b, s) + i) == if parent(
        x.world.step_graph,
        b[s].chain[b[s].chain.len() - b[s].count + i],
        e,
    ) is Some {
        1int
    } else {
        0
    }
}

/// `flag_there` at every batch token.
#[verifier::opaque]
spec fn port_flags(x: NamedUnit, e: EdgeId, b: Seq<BatchedRequest>, p: int) -> bool {
    forall|s: int, i: int|
        0 <= s < b.len() && 0 <= i < b[s].count ==> #[trigger] flag_there(x, e, b, p, s, i)
}

/// The flag of batched request `s`, which runs one step: the store's word `has` for it, in the copy
/// that the unit reads.
proof fn lemma_request_flag(
    x: NamedUnit,
    e: EdgeId,
    of: (StoreCopy, SpecUnitWords),
    b: Seq<BatchedRequest>,
    p: int,
    s: int,
)
    requires
        x.contract.inputs[p].pin.get() is None && x.contract.inputs[p].members == picked_index(
            has_word_as_picks(of.0.at),
        ),
        words_there(x.memory, x.args, of.0.at, of.1) && has_words_match_graph(
            of.1.reads,
            (x.world.step_graph, e),
            b,
        ),
        0 <= s < b.len() && b[s].count == 1 && first_token_index(b, s) == s,
    ensures
        flag_there(x, e, b, p, s, 0),
{
    let (y, w) = of;
    reveal(has_words_match_graph);
    reveal(words_there);
    assert(state_read_written(x.memory, x.args, y.at, state_read_at(w.reads, s), s));
    reveal(state_read_written);
    lemma_picked_word(x.memory, x.args, has_word_as_picks(y.at), s);
}

/// **Port `at.1` of unit `at.0` counts by the store's word**, which is in the copy when the unit
/// starts. `of`: the store's tables, the copy, and the store's words for the record.
proof fn lemma_port_flags(
    kd: ContractData,
    st: PlanInvocation,
    of: (StoreTables, StoreCopy, SpecUnitWords),
    b: Seq<BatchedRequest>,
    x: NamedUnit,
    e: EdgeId,
    at: (int, int),
)
    requires
        port_uses_has_word(kd, of.0, of.1, at.0, at.1),
        flags_shown(st, of.0, of.1, of.2, b, (x.world.step_graph, e)),
        0 <= at.0 < st.units.len() && 0 < st.units[at.0].events.len(),
        x.memory == entry(st.units[at.0]) && x.args == st.args && x.contract == kd.den(),
        0 <= at.1,
    ensures
        port_flags(x, e, b, at.1),
{
    let ((u, p), (t, y, w)) = (at, of);
    reveal(port_uses_has_word);
    reveal(flags_shown);
    reveal(port_flags);
    assert(x.contract.inputs[p] == kd.inputs@[p].den()) by {
        reveal(ContractData::den);
    }
    lemma_no_pin();
    assert(words_there(x.memory, x.args, y.at, w)) by {
        reveal(words_from_upload);
        assert(st.units[u].events[0].m0 == x.memory);
    }
    assert(forall|s: int| 0 <= s < b.len() ==> (#[trigger] b[s]).count == 1) by {
        reveal(starts_from_upload);
        assert(st.units[u].events[0].m0 == x.memory);
        assert(starts_there(x.memory, x.args, starts_copy(t, y), t.inbox.requests, b));
        reveal(starts_there);
    }
    assert forall|s: int, i: int|
        0 <= s < b.len() && 0 <= i < b[s].count implies #[trigger] flag_there(x, e, b, p, s, i) by {
        lemma_single_starts(b, s);
        assert(b[s].count > 0);
        lemma_request_flag(x, e, (y, w), b, p, s);
    }
}

/// The step before batch token `r` of batched request `s`, on the edge between records, is the
/// previous one in the request's chain.
pub(super) proof fn lemma_row_parent(
    step_graph: StepGraph,
    g: StepSchema,
    bt: Batch,
    s: int,
    r: int,
)
    requires
        bt.wf() && batched_requests_in_step_graph(step_graph, g, SubmittedAs::Tokens(bt))
            && carries_chain(g),
        0 <= s < bt.den().len() && 0 <= r < bt.den()[s].count,
    ensures
        ({
            let (c, at) = (bt.den()[s].chain, bt.den()[s].chain.len() - bt.den()[s].count + r);
            &&& bt.den()[s].wf() && 0 <= at < c.len()
            &&& parent(step_graph, c[at], session_edges(g).back) == if at > 0 {
                Some(c[at - 1])
            } else {
                None::<StepId>
            }
        }),
{
    let b = bt.den();
    bt.lemma_batch();
    assert(b[s].wf());
    assert(b[s].count <= b[s].chain.len()) by {
        reveal(BatchedRequest::wf);
    }
    let at = b[s].chain.len() - b[s].count + r;
    assert(is_chain_to(step_graph, b[s].chain.last(), session_edges(g).back, b[s].chain)) by {
        lemma_batched_requests_lines(step_graph, g, SubmittedAs::Tokens(bt));
        assert(b[s].chain.len() > 0);
    }
    lemma_chain_parent_at(step_graph, b[s].chain.last(), session_edges(g).back, b[s].chain, at);
}

/// The two keys of batch token `t` in the names of the batched requests: `(-2, t)` names its step,
/// and `(-3, t)` that step's parent on the edge between records, or nothing if there is none.
pub(super) open spec fn batch_token_keys(
    step_graph: StepGraph,
    g: StepSchema,
    names: Names,
    t: int,
) -> bool {
    let (key, back) = (ItemKey { group: -2, index: t }, ItemKey { group: -3, index: t });
    names.contains_key(key) && parent(step_graph, names[key], session_edges(g).back)
        == if names.contains_key(back) {
        Some(names[back])
    } else {
        None::<StepId>
    }
}

/// Under a rule with one edge the keys of batch token `t` satisfy `batch_token_keys`, and `(-3, t)`
/// has a name exactly if its request has a step before it. Returns the batched request and the
/// index in it.
pub(super) proof fn lemma_batch_token_keys(
    step_graph: StepGraph,
    g: StepSchema,
    bt: Batch,
    t: int,
) -> (at: (int, int))
    requires
        bt.wf() && batched_requests_in_step_graph(step_graph, g, SubmittedAs::Tokens(bt))
            && carries_chain(g),
        0 <= t < batch_steps(bt.den(), bt.den().len() as int).len(),
    ensures
        batch_token_keys(step_graph, g, frame_names(bt.den(), StepId(0)), t),
        0 <= at.0 < bt.den().len() && 0 <= at.1 < bt.den()[at.0].count && first_token_index(
            bt.den(),
            at.0,
        ) + at.1 == t,
        frame_names(bt.den(), StepId(0)).contains_key(ItemKey { group: -3, index: t }) == (
        bt.den()[at.0].previous_steps()[at.1] is Some),
{
    let b = bt.den();
    let (s, r) = lemma_token_at(b, b.len() as int, t);
    lemma_row_parent(step_graph, g, bt, s, r);
    lemma_position_names_step(b, StepId(0), s, b[s].chain.len() - b[s].count + r);
    lemma_back_name(b, StepId(0), s, r);
    // A request has no more steps in the record than in its chain, so a later one always has a step
    // before it.
    reveal(BatchedRequest::wf);
    (s, r)
}

/// In a unit whose items are the batch tokens, an item that names a step names that of its own
/// batch token.
pub(super) proof fn lemma_item_row(x: NamedUnit, i: int)
    requires
        batch_token_key(x.binding.item_group, x.binding.item_index),
        x.step(i) is Some,
    ensures
        x.names.contains_key(ItemKey { group: -2, index: i }),
        x.step(i) == Some(x.names[ItemKey { group: -2, index: i }]),
{
    lemma_const(x.memory, x.args, seq![i], x.binding.item_group, -2);
    lemma_var(x.memory, x.args, seq![i], x.binding.item_index, Var::Dim(DimId(0)));
}

/// **In a record that runs no step, no item names one**, if the unit's items are the batch tokens.
/// So nothing is asked of a port at any of them. A copy between the GPU and the host's memory is
/// such a record.
pub(super) proof fn lemma_none_ran(x: NamedUnit, bt: Batch, i: int)
    requires
        runs_none(bt) && rows_named(x.names, bt.den()),
        batch_token_key(x.binding.item_group, x.binding.item_index),
    ensures
        x.step(i) is None,
{
    if x.step(i) is Some {
        lemma_item_row(x, i);
        lemma_rows_named(x.names, bt.den(), ItemKey { group: -2, index: i });
        lemma_batch_token_in(bt.den(), StepId(0), i);
        lemma_runs_no_step(bt);
    }
}

/// So such a record has `previous_step_ports_held` and `pieces_held` by its names alone.
proof fn lemma_none_ran_held(x: NamedUnit, g: StepSchema, bt: Batch)
    requires
        runs_none(bt) && rows_named(x.names, bt.den()),
    ensures
        previous_step_ports_held(x, g, SubmittedAs::Tokens(bt)) && pieces_held(
            x,
            g,
            SubmittedAs::Tokens(bt),
        ),
{
    if batch_token_key(x.binding.item_group, x.binding.item_index) {
        assert forall|p: int, i: int|
            0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && 0 <= i < x.items()
                && is_const(x.binding.inputs[p].group, -3)
                && x.binding.inputs[p].pin.get() is None implies #[trigger] previous_step_member_matches(
        x, g, p, i) by {
            lemma_none_ran(x, bt, i);
        }
    }
    reveal(previous_step_ports_held);
    assert(forall|s: int| 0 <= s < bt.den().len() ==> (#[trigger] bt.den()[s]).count == 0) by {
        reveal(runs_none);
        bt.lemma_batch();
    }
    reveal(pieces_held);
}

/// `previous_step_member_matches` for one batch token, from its step, its key's name and its step's
/// parent.
proof fn lemma_back_at(x: NamedUnit, g: StepSchema, bt: Batch, p: int, i: int)
    requires
        bt.wf() && rows_named(x.names, bt.den()),
        batch_token_key(x.binding.item_group, x.binding.item_index),
        backs_named(
            x.names,
            x.world.step_graph,
            session_edges(g).back,
            batch_steps(bt.den(), bt.den().len() as int),
        ),
        port_flags(x, session_edges(g).back, bt.den(), p),
        0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && is_const(
            x.binding.inputs[p].group,
            -3,
        ),
        0 <= i < x.items(),
    ensures
        previous_step_member_matches(x, g, p, i),
{
    if x.step(i) is Some {
        let b = bt.den();
        lemma_item_row(x, i);
        let (e, steps) = (session_edges(g).back, batch_steps(b, b.len() as int));
        lemma_rows_named(x.names, b, ItemKey { group: -2, index: i });
        lemma_batch_token_in(b, StepId(0), i);
        lemma_token_names(b, StepId(0), i);
        lemma_back_key(x.names, x.world.step_graph, e, steps, ItemKey { group: -3, index: i });
        let (s, r) = lemma_token_at(b, b.len() as int, i);
        bt.lemma_batch();
        assert(b[s].wf());
        lemma_own_step(b, s, r);
        assert(flag_there(x, e, b, p, s, r)) by {
            reveal(port_flags);
        }
    }
}

/// What verified startup checked of a record's plan, and what the session shows of the record.
pub(super) ghost struct Shown {
    /// The plan's index.
    pub(super) plan: int,
    /// The rule's links.
    pub(super) links: LinksV,
    /// The tables of the plan's stores, and the copies of them.
    pub(super) recurrent_states: StoresAt,
    /// The words that each store gave for the record.
    pub(super) words: spec_fn(int) -> SpecUnitWords,
}

/// **`previous_step_ports_held` of one unit of a record of tokens**, from `Shown`.
proof fn lemma_unit_backs(
    dx: DeploymentData,
    h: Shown,
    st: PlanInvocation,
    x: NamedUnit,
    g: StepSchema,
    bt: Batch,
    u: int,
)
    requires
        input_bounds_ok(dx) && 0 <= h.plan < dx.plans@.len(),
        plan_back_ports_use_words(dx, h.plan, h.recurrent_states) && stores_flagged(
            st,
            h.recurrent_states,
            h.words,
            bt.den(),
            (x.world.step_graph, session_edges(g).back),
        ),
        bt.wf() && rows_named(x.names, bt.den()) && backs_named(
            x.names,
            x.world.step_graph,
            session_edges(g).back,
            batch_steps(bt.den(), bt.den().len() as int),
        ),
        0 <= u < st.units.len() == dx.plans@[h.plan].units@.len() && 0 < st.units[u].events.len(),
        x.memory == entry(st.units[u]) && x.args == st.args,
        x.contract == contract_of(dx.den(), h.plan as nat, u) && x.binding == plan_unit(
            dx.den(),
            h.plan as nat,
            u,
        ).binding,
    ensures
        previous_step_ports_held(x, g, SubmittedAs::Tokens(bt)),
{
    lemma_bounds_unit(dx, h.plan, u);
    lemma_unit(dx, h.plan, u);
    let bd = dx.plans@[h.plan].units@[u].binding;
    let kd = dx.contracts@[dx.plans@[h.plan].units@[u].contract.0 as int];
    reveal(previous_step_ports_held);
    assert(unit_back_ports_use_words(kd, bd, h.recurrent_states, u)) by {
        reveal(plan_back_ports_use_words);
    }
    if batch_token_key(x.binding.item_group, x.binding.item_index) {
        assert forall|p: int, i: int|
            0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && 0 <= i < x.items()
                && is_const(x.binding.inputs[p].group, -3)
                && x.binding.inputs[p].pin.get() is None implies #[trigger] previous_step_member_matches(
        x, g, p, i) by {
            assert(x.binding.inputs[p] == bd.inputs@[p].den());
            assert(some_copy_has_word(kd, h.recurrent_states, u, p)) by {
                reveal(unit_back_ports_use_words);
                lemma_no_pin();
                assert(bd.inputs@[p].pin is None) by {
                    if bd.inputs@[p].pin is Some {
                        lemma_pinned(bd.inputs@[p].pin->Some_0.den());
                    }
                }
                assert(is_const(bd.inputs@[p].group.den(), -3));
            }
            reveal(some_copy_has_word);
            let (n, c) = choose|n: int, c: int|
                copy_named(h.recurrent_states, n, c) && #[trigger] port_uses_has_word(
                    kd,
                    h.recurrent_states[n]->0.tables,
                    h.recurrent_states[n]->0.copies[c],
                    u,
                    p,
                );
            reveal(stores_flagged);
            assert(copy_named(h.recurrent_states, n, c));
            lemma_port_flags(
                kd,
                st,
                (h.recurrent_states[n]->0.tables, h.recurrent_states[n]->0.copies[c], (h.words)(n)),
                bt.den(),
                x,
                session_edges(g).back,
                (u, p),
            );
            lemma_back_at(x, g, bt, p, i);
        }
    }
}

/// **`previous_step_ports_in_place` from what the session shows of its stores**: `recurrent_states`
/// gives the store tables of each record's plan and the copies of them, and `words` what each store
/// gave for the record. Nothing is asked of a record that runs no step.
pub proof fn lemma_backs_in_place(
    cx: CodecEnv,
    dx: DeploymentData,
    r: Run,
    j: NamedRun,
    k: nat,
    recurrent_states: spec_fn(int) -> StoresAt,
    words: spec_fn(int) -> spec_fn(int) -> SpecUnitWords,
)
    requires
        input_bounds_ok(dx),
        unfinished_physical(dx.den(), r, k),
        schema_ok(j.step_schema) && schema_links(j.step_schema) == step_graph_links(j.links),
        records_named(r, j.step_schema, j.subs, j.kinds, j.param_names, j.prev, k),
        r.invocations.len() == j.subs.len(),
        forall|n: int|
            0 <= n <= k && n < r.invocations.len() ==> (#[trigger] r.invocations[n]).names
                == j.subs[n].names,
        forall|n: int|
            0 <= n <= k && n < r.invocations.len() ==> ((
            #[trigger] j.kinds[n]) matches SubmittedAs::Tokens(bt) ==> runs_none(bt) || bt.wf()
                && plan_back_ports_use_words(dx, r.invocations[n].plan as int, recurrent_states(n))
                && pieces_read_by_tables(
                dx,
                r.invocations[n].plan as int,
                j.links,
                recurrent_states(n),
            ) && stores_flagged(
                r.invocations[n],
                recurrent_states(n),
                words(n),
                bt.den(),
                (r.step_graph, session_edges(j.step_schema).back),
            )),
        forall|n: int, u: int|
            0 <= n <= k && n < r.invocations.len() && 0 <= u < r.invocations[n].units.len() ==> (
            #[trigger] r.invocations[n].units[u]).events.len() > 0,
    ensures
        previous_step_ports_in_place(cx, dx.den(), r, j, k),
{
    let d = dx.den();
    reveal(previous_step_ports_in_place);
    assert(j.links.across == j.links.input_edge ==> carries_chain(j.step_schema)) by {
        lemma_input_edge(j.step_schema);
        lemma_step_graph_links(j.links);
        reveal(schema_links);
    }
    lemma_finished_invocations(d, r, k);
    assert forall|n: int, u: int|
        0 <= n <= k && n < r.invocations.len() && 0 <= u
            < r.invocations[n].units.len() implies previous_step_ports_held(
        #[trigger] unit_at(cx, d, r, n, u),
        j.step_schema,
        j.kinds[n],
    ) && pieces_held(unit_at(cx, d, r, n, u), j.step_schema, j.kinds[n]) by {
        let x = unit_at(cx, d, r, n, u);
        if let SubmittedAs::Tokens(bt) = j.kinds[n] {
            assert(invocation_physical(d, r.invocations[n]));
            assert(invocation_shape_ok(d, r.invocations[n])) by {
                reveal(invocation_physical);
            }
            assert(d.plans[r.invocations[n].plan as int].units.len()
                == dx.plans@[r.invocations[n].plan as int].units@.len()) by {
                reveal(PlanData::den);
            }
            assert(named_as(j.subs[n], n, j.kinds[n], (j.prev)(n)));
            lemma_tokens_named(j.subs[n], n, bt, (j.prev)(n));
            assert(kind_backs_named(j.kinds[n], j.subs[n], r.step_graph, j.step_schema));
            assert(r.invocations[n].units[u].events.len() > 0);
            if runs_none(bt) {
                lemma_none_ran_held(x, j.step_schema, bt);
            } else {
                let h = Shown {
                    plan: r.invocations[n].plan as int,
                    links: j.links,
                    recurrent_states: recurrent_states(n),
                    words: words(n),
                };
                lemma_unit_backs(dx, h, r.invocations[n], x, j.step_schema, bt, u);
                lemma_unit_pieces(dx, h, r.invocations[n], x, j.step_schema, bt, u);
            }
        } else {
            reveal(previous_step_ports_held);
            reveal(pieces_held);
        }
    }
}

} // verus!
