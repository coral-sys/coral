//! **The outputs that a batch token reads on the GPU**, for the names proof. A step may take its
//! token from the output of the step before it while only the GPU has it. The port that reads it
//! has a key of group -4: the batch token's own words say whether there is an output, and which
//! entry of the kept outputs has it. This file proves that those words agree with the step graph
//! (`feeds_held`): the port has a member exactly if the batch token's step has a parent on the feed
//! edge, and the entry that it reads names that parent.
//!
//! This follows from the check of the feed table against two lists (`check_feed`) and from the
//! table's words in memory when the unit starts (`words_there::lemma_feeds_there`). The session has
//! to show that the two lists are the right ones (`fed_as_linked`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::previous_steps::lemma_none_ran;
#[cfg(verus_keep_ghost)]
use super::edges::session_edges;
#[cfg(verus_keep_ghost)]
use super::groups_held::groups_held;
#[cfg(verus_keep_ghost)]
use super::groups_there::{groups_ground, lemma_groups_none, lemma_groups_there};
#[cfg(verus_keep_ghost)]
use super::items::{lemma_const, lemma_var, record_kind};
#[cfg(verus_keep_ghost)]
use super::join::{kinds_fit, plan_fits, plans_fit, unit_at, NamedRun};
#[cfg(verus_keep_ghost)]
use super::plan_takes::{names_nothing, plan_takes, ports_fit, unit_takes};
#[cfg(verus_keep_ghost)]
use super::values_there::lemma_values_here;
#[cfg(verus_keep_ghost)]
use super::windows::NamedUnit;
#[cfg(verus_keep_ghost)]
use super::words_there::{block_read, feed_there, lemma_feeds_there, SentBlock};
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    record_aux_inputs::TokenAuxiliaryInput, record_check::InvocationCheckInputs,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::value_group;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{parent, EdgeId};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_feed::{feeding_step_of, FeedGiven};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{DeploymentData, PlanData};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_physical;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_finished_invocations;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the names proof asks
/// The step whose output step `s` takes as its token on the GPU: its parent on the feed edge of the
/// session's step schema `g`, if the schema has one.
// verus-lint: allow(no-new-open-spec): one lookup, which the names proof and the session read alike
pub open spec fn fed_by(step_graph: StepGraph, g: StepSchema, s: StepId) -> Option<StepId> {
    match session_edges(g).feed {
        Some(e) => parent(step_graph, s, e),
        None => None,
    }
}

/// At item `i`, port `p` reads entry `at` of the kept outputs, and the record's names give step `q`
/// for that entry.
// verus-lint: allow(no-new-open-spec): a name for one entry, which the statements are triggered on
pub open spec fn entry_named(x: NamedUnit, p: int, i: int, at: int, q: StepId) -> bool {
    let k = ItemKey { group: -4, index: at };
    eval_affine(x.memory, x.args, seq![i], x.binding.inputs[p].index) == Some(at)
        && x.names.contains_key(k) && x.names[k] == q
}

/// **At item `i`, port `p` has the one member that the step graph gives, or none**: the output of
/// the item's parent on the feed edge.
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which its giver shows
pub open spec fn feed_at(x: NamedUnit, g: StepSchema, p: int, i: int) -> bool {
    x.step(i) matches Some(s) ==> {
        &&& member_count(x.memory, x.args, x.contract.inputs[p], i) == if fed_by(
            x.world.step_graph,
            g,
            s,
        ) is Some {
            1int
        } else {
            0
        }
        &&& fed_by(x.world.step_graph, g, s) matches Some(q) ==> exists|at: int| #[trigger]
            entry_named(x, p, i, at, q)
    }
}

/// The step whose value of kind `k` step `s` reads.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn value_of(d: StepGraph, g: StepSchema, s: StepId, k: int) -> Option<StepId> {
    parent(d, s, EdgeId(g.values@[k].id as nat))
}

/// **At item `i`, port `p`, which reads a value of kind `k`, has the one member that the step graph
/// gives, or none**: its key names the unit that holds the value of exactly that step (`held`).
// verus-lint: allow(no-new-open-spec): a premise of the window lemmas, which its giver shows
pub open spec fn value_here(
    x: NamedUnit,
    g: StepSchema,
    held: Map<(nat, nat), StepId>,
    p: int,
    i: int,
    k: int,
) -> bool {
    x.step(i) matches Some(s) ==> {
        &&& member_count(x.memory, x.args, x.contract.inputs[p], i) == if value_of(
            x.world.step_graph,
            g,
            s,
            k,
        ) is Some {
            1int
        } else {
            0
        }
        &&& value_of(x.world.step_graph, g, s, k) matches Some(e) ==> (eval_affine(
            x.memory,
            x.args,
            seq![i],
            x.binding.inputs[p].index,
        ) matches Some(u) && 0 <= u && held.contains_key((k as nat, u as nat)) && held[(
            k as nat,
            u as nat,
        )] == e)
    }
}

/// **Every port of the unit that reads kept outputs satisfies `feed_at`, and every port that reads
/// an auxiliary input satisfies `value_here`**, in a record of tokens and in a unit whose items are
/// the batch tokens.
#[verifier::opaque]
pub open spec fn feeds_held(x: NamedUnit, g: StepSchema, kind: SubmittedAs) -> bool {
    kind matches SubmittedAs::Tokens(bt) ==> batch_token_key(
        x.binding.item_group,
        x.binding.item_index,
    ) ==> {
        &&& forall|p: int, i: int|
            0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && 0 <= i < x.items()
                && is_const(x.binding.inputs[p].group, -4) ==> #[trigger] feed_at(x, g, p, i)
        &&& forall|p: int, i: int, k: int|
            0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && 0 <= i < x.items()
                && 0 <= k < g.values@.len() && is_const(
                x.binding.inputs[p].group,
                value_group(k as u64),
            ) ==> #[trigger] value_here(x, g, bt.held@, p, i, k)
    }
}

/// **`feeds_held` and `groups_held` for every unit of records 0 to `k`**, which have finished.
/// `lemma_feeds_held` proves it from the blocks that the session staged.
#[verifier::opaque]
pub open spec fn feeds_in_place(cx: CodecEnv, d: Deployment, r: Run, j: NamedRun, k: nat) -> bool {
    forall|q: int, u: int|
        0 <= q <= k && q < r.invocations.len() && 0 <= u < r.invocations[q].units.len()
            ==> feeds_held(#[trigger] unit_at(cx, d, r, q, u), j.step_schema, j.kinds[q])
            && groups_held(unit_at(cx, d, r, q, u), j.step_schema, j.kinds[q])
}

// ---------------------------------------------------------------- The giver
/// The entry of `ups` for batch token `t`, as a step.
// verus-lint: allow(no-new-open-spec): one conversion
pub open spec fn up_step(ups: Seq<Option<usize>>, t: int) -> Option<StepId> {
    match feeding_step_of(ups, t) {
        Some(q) => Some(StepId(q as nat)),
        None => None,
    }
}

/// **The two lists against which a record's feed table was checked are the right ones**: for each
/// batch token, the parent of its step on the feed edge; and the steps of the kept outputs that the
/// record's names have. `m` is what the record check concluded, `steps` the record's steps, and
/// `prev` the kept outputs when it starts. The session shows this, since it makes both lists when
/// it builds the record.
#[verifier::opaque]
pub open spec fn fed_as_linked(
    step_graph: StepGraph,
    g: StepSchema,
    steps: Seq<StepId>,
    prev: Seq<StepId>,
    m: InvocationCheckInputs,
) -> bool {
    m.fed matches Some(f) ==> {
        &&& f.prev.map_values(|s: usize| StepId(s as nat)) == prev
        &&& forall|t: int|
            0 <= t < steps.len() ==> #[trigger] up_step(f.ups, t) == fed_by(step_graph, g, steps[t])
    }
}

/// No step of `steps` has a parent on the feed edge: none takes its token on the GPU.
#[verifier::opaque]
pub open spec fn none_fed(step_graph: StepGraph, g: StepSchema, steps: Seq<StepId>) -> bool {
    forall|t: int| 0 <= t < steps.len() ==> fed_by(step_graph, g, #[trigger] steps[t]) is None
}

/// **A record's steps, its feed table and its words about values agree with the step graph.** The
/// table was checked against the two right lists (`fed_as_linked`), and if the plan has no table,
/// no step of the record takes its token on the GPU. If the schema has a kind of value, the words
/// about the values that the batch tokens read agree with it too (`batch_tokens_match_step_graph`).
// verus-lint: allow(no-new-open-spec): two cases, each with a name of its own
pub open spec fn table_linked(
    step_graph: StepGraph,
    g: StepSchema,
    steps: Seq<StepId>,
    prev: Seq<StepId>,
    m: InvocationCheckInputs,
) -> bool {
    &&& match m.feed {
        Some(_) => m.fed is Some && fed_as_linked(step_graph, g, steps, prev, m),
        None => none_fed(step_graph, g, steps),
    }
    &&& g.values@.len() > 0 ==> batch_tokens_match_step_graph(step_graph, g, steps, m)
}

/// Batch token `r` agrees with its step `s` in the step graph. On the edge of each kind of value,
/// `s` has a parent exactly if the batch token reads a value of that kind, and the parent is the
/// step whose value the named unit holds (`held`). The last step that is computed together with `s`
/// is as many steps after it as the batch token says, and the first as many before it. So if a
/// batch token says that it is alone (`first == last`), the step before it does not end its group
/// at the same step. The last position of an image also ends its group at itself, but it is not
/// alone.
// verus-lint: allow(no-new-open-spec): the clause of batch_tokens_match_step_graph
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn batch_token_matches_step_graph(
    step_graph: StepGraph,
    g: StepSchema,
    s: StepId,
    held: Map<(nat, nat), StepId>,
    r: TokenAuxiliaryInput,
) -> bool {
    &&& forall|k: int|
        0 <= k < g.values@.len() ==> parent(
            step_graph,
            s,
            EdgeId((#[trigger] g.values@[k]).id as nat),
        ) == match r.unit {
            Some((kind, u)) if kind == k => Some(held[(k as nat, u as nat)]),
            _ => None::<StepId>,
        }
    &&& r.unit matches Some((kind, u)) ==> kind < g.values@.len() && held.contains_key(
        (kind as nat, u as nat),
    )
    &&& s.0 < step_graph.steps.len() && r.pos <= r.last && step_graph.steps[s.0 as int].last
        == StepId(
        (s.0 + r.last - r.pos) as nat,
    )
    // Where its group begins: as many steps before `s` as the batch token says. That step has the
    // same end, and the step before it another.
    &&& r.first <= r.pos && r.pos - r.first <= s.0 && ({
        let s0 = StepId((s.0 - (r.pos - r.first)) as nat);
        &&& step_graph.steps[s0.0 as int].last == step_graph.steps[s.0 as int].last
        &&& parent(step_graph, s0, EdgeId(g.edges@[g.input as int].id as nat)) matches Some(q)
            ==> q.0 < s0.0 && step_graph.steps[q.0 as int].last != step_graph.steps[s.0 as int].last
    })
}

/// **Batch token `t` says its own position**: `req` is its batched request and `pos` its position
/// in that request's chain, the two words that name it (`reads_place_of_batch_token`). Its group
/// ends within that chain.
// verus-lint: allow(no-new-open-spec): the clause of batch_tokens_match_step_graph
pub open spec fn batch_place_matches(
    b: Seq<BatchedRequest>,
    r: TokenAuxiliaryInput,
    t: int,
) -> bool {
    let s = r.req as int;
    &&& s < b.len() && b[s].chain.len() - b[s].count <= r.pos < b[s].chain.len()
    &&& t == first_token_index(b, s) + r.pos - (b[s].chain.len() - b[s].count)
    &&& r.last < b[s].chain.len()
}

/// **The words about values that a record's block was checked for agree with the step graph.** A
/// record of one request has no such words, and none of its steps reads a value.
#[verifier::opaque]
pub open spec fn batch_tokens_match_step_graph(
    step_graph: StepGraph,
    g: StepSchema,
    steps: Seq<StepId>,
    m: InvocationCheckInputs,
) -> bool {
    match m.batch {
        Some(b) => m.token_aux_inputs.len() == steps.len() && forall|t: int|
            0 <= t < steps.len() ==> batch_token_matches_step_graph(
                step_graph,
                g,
                steps[t],
                b.held@,
                #[trigger] m.token_aux_inputs[t],
            ) && batch_place_matches(b.den(), m.token_aux_inputs[t], t),
        None => forall|t: int, k: int|
            0 <= t < steps.len() && 0 <= k < g.values@.len() ==> parent(
                step_graph,
                #[trigger] steps[t],
                EdgeId((#[trigger] g.values@[k]).id as nat),
            ) is None,
    }
}

/// **`batch_tokens_match_step_graph` also holds in any step graph that has the record's steps
/// unchanged**: one with more steps, or the run's, which ends after them.
pub proof fn lemma_batch_tokens_match_later_step_graph(
    d0: StepGraph,
    d1: StepGraph,
    g: StepSchema,
    steps: Seq<StepId>,
    m: InvocationCheckInputs,
)
    requires
        batch_tokens_match_step_graph(d0, g, steps, m),
        forall|t: int|
            0 <= t < steps.len() ==> (#[trigger] steps[t]).0 < d0.steps.len() && steps[t].0
                < d1.steps.len(),
        forall|i: int|
            0 <= i < d0.steps.len() && i < d1.steps.len() ==> #[trigger] d1.steps[i] == d0.steps[i],
    ensures
        batch_tokens_match_step_graph(d1, g, steps, m),
{
    reveal(batch_tokens_match_step_graph);
    assert forall|t: int, e: EdgeId| 0 <= t < steps.len() implies parent(d1, #[trigger] steps[t], e)
        == #[trigger] parent(d0, steps[t], e) by {}
    if let Some(b) = m.batch {
        assert forall|t: int| 0 <= t < steps.len() implies batch_token_matches_step_graph(
            d1,
            g,
            steps[t],
            b.held@,
            #[trigger] m.token_aux_inputs[t],
        ) && batch_place_matches(b.den(), m.token_aux_inputs[t], t) by {
            assert(batch_token_matches_step_graph(d0, g, steps[t], b.held@, m.token_aux_inputs[t])
                && batch_place_matches(b.den(), m.token_aux_inputs[t], t));
            assert(d1.steps[steps[t].0 as int] == d0.steps[steps[t].0 as int]);
        }
    }
}

/// What `fed_as_linked` says of batch token `t`.
proof fn lemma_linked_row(
    step_graph: StepGraph,
    g: StepSchema,
    steps: Seq<StepId>,
    prev: Seq<StepId>,
    m: InvocationCheckInputs,
    f: FeedGiven,
    t: int,
)
    requires
        m.fed == Some(f) && fed_as_linked(step_graph, g, steps, prev, m),
        0 <= t < steps.len(),
    ensures
        up_step(f.ups, t) == fed_by(step_graph, g, steps[t]),
        prev.len() == f.prev.len(),
        forall|at: int| 0 <= at < prev.len() ==> #[trigger] prev[at] == StepId(f.prev[at] as nat),
{
    reveal(fed_as_linked);
    let old = f.prev.map_values(|s: usize| StepId(s as nat));
    assert(old == prev);
    assert forall|at: int| 0 <= at < prev.len() implies #[trigger] prev[at] == StepId(
        f.prev[at] as nat,
    ) by {
        assert(old[at] == StepId(f.prev[at] as nat));
    }
}

/// In a unit whose items are the batch tokens, item `i` names the record's step `i`, if it names a
/// step.
pub(super) proof fn lemma_row_step(x: NamedUnit, bt: Batch, prev: Seq<StepId>, i: int)
    requires
        batch_over(x.names, bt, frame_names(bt.den(), StepId(0)), prev),
        batch_token_key(x.binding.item_group, x.binding.item_index),
        x.step(i) is Some,
    ensures
        0 <= i < batch_steps(bt.den(), bt.den().len() as int).len(),
        x.step(i) == Some(batch_steps(bt.den(), bt.den().len() as int)[i]),
{
    let b = bt.den();
    let key = ItemKey { group: -2, index: i };
    lemma_const(x.memory, x.args, seq![i], x.binding.item_group, -2);
    lemma_var(x.memory, x.args, seq![i], x.binding.item_index, Var::Dim(DimId(0)));
    lemma_over_keys(x.names, bt, frame_names(b, StepId(0)), prev);
    assert(x.names.contains_key(key) && x.step(i) == Some(x.names[key]));
    lemma_batch_token_in(b, StepId(0), i);
    lemma_token_names(b, StepId(0), i);
}

/// `feed_at` from its parts: the item's step, the step that feeds it, the port's count, and the
/// entry `at` if there is such a step.
proof fn lemma_feed_parts(
    x: NamedUnit,
    g: StepSchema,
    p: int,
    i: int,
    s: StepId,
    up: Option<StepId>,
    at: int,
)
    requires
        x.step(i) == Some(s) && fed_by(x.world.step_graph, g, s) == up,
        member_count(x.memory, x.args, x.contract.inputs[p], i) == if up is Some {
            1int
        } else {
            0
        },
        up matches Some(q) ==> entry_named(x, p, i, at, q),
    ensures
        feed_at(x, g, p, i),
{
    if let Some(q) = up {
        assert(entry_named(x, p, i, at, q));
    }
}

/// If the table says that a batch token reads step `q`'s output, the entry that it gives names step
/// `q`.
proof fn lemma_feed_entry(
    x: NamedUnit,
    f: FeedGiven,
    bt: Batch,
    prev: Seq<StepId>,
    p: int,
    i: int,
    q: usize,
) -> (at: int)
    requires
        feed_there(x, f, p, i) && feeding_step_of(f.ups, i) == Some(q),
        prev.len() == f.prev.len(),
        forall|at: int| 0 <= at < prev.len() ==> #[trigger] prev[at] == StepId(f.prev[at] as nat),
        batch_over(x.names, bt, frame_names(bt.den(), StepId(0)), prev),
    ensures
        entry_named(x, p, i, at, StepId(q as nat)),
{
    reveal(feed_there);
    let at = eval_affine(x.memory, x.args, seq![i], x.binding.inputs[p].index)->Some_0;
    lemma_over_keys(x.names, bt, frame_names(bt.den(), StepId(0)), prev);
    assert(prev[at] == StepId(q as nat));
    at
}

/// The port's member count at an item, from the table.
proof fn lemma_feed_count(x: NamedUnit, f: FeedGiven, p: int, i: int)
    requires
        feed_there(x, f, p, i),
    ensures
        member_count(x.memory, x.args, x.contract.inputs[p], i) == if up_step(f.ups, i) is Some {
            1int
        } else {
            0
        },
{
    reveal(feed_there);
}

/// For one item, what the table says (`feed_there`) agrees with the step graph.
proof fn lemma_feed_at(
    x: NamedUnit,
    g: StepSchema,
    m: InvocationCheckInputs,
    bt: Batch,
    prev: Seq<StepId>,
    p: int,
    i: int,
)
    requires
        m.fed matches Some(f) && feed_there(x, f, p, i),
        fed_as_linked(x.world.step_graph, g, batch_steps(bt.den(), bt.den().len() as int), prev, m),
        batch_over(x.names, bt, frame_names(bt.den(), StepId(0)), prev),
        batch_token_key(x.binding.item_group, x.binding.item_index),
    ensures
        feed_at(x, g, p, i),
{
    if x.step(i) is Some {
        let f = m.fed->Some_0;
        let steps = batch_steps(bt.den(), bt.den().len() as int);
        lemma_row_step(x, bt, prev, i);
        lemma_linked_row(x.world.step_graph, g, steps, prev, m, f, i);
        let up = up_step(f.ups, i);
        lemma_feed_count(x, f, p, i);
        let at = match feeding_step_of(f.ups, i) {
            Some(q) => lemma_feed_entry(x, f, bt, prev, p, i, q),
            None => 0,
        };
        lemma_feed_parts(x, g, p, i, steps[i], up, at);
    }
}

/// **`feeds_in_place` from the blocks that the session staged.** `sent` gives the block of each
/// record of tokens. The record check compared its feed table with two lists, and `fed_as_linked`
/// says that these are the step graph's and the names'. A record that runs no step needs no block.
pub proof fn lemma_feeds_held(
    cx: CodecEnv,
    dx: DeploymentData,
    r: Run,
    j: NamedRun,
    k: nat,
    sent: spec_fn(int) -> SentBlock,
)
    requires
        input_bounds_ok(dx),
        unfinished_physical(dx.den(), r, k),
        records_named(r, j.step_schema, j.subs, j.kinds, j.param_names, j.prev, k),
        r.invocations.len() == j.subs.len(),
        forall|n: int|
            0 <= n <= k && n < r.invocations.len() ==> (#[trigger] r.invocations[n]).names
                == j.subs[n].names,
        forall|n: int|
            0 <= n <= k && n < r.invocations.len() ==> ((
            #[trigger] j.kinds[n]) matches SubmittedAs::Tokens(bt) ==> runs_none(bt) || bt.wf()
                && block_read(dx, r, n, sent(n), bt) && fed_as_linked(
                r.step_graph,
                j.step_schema,
                batch_steps(bt.den(), bt.den().len() as int),
                (j.prev)(n),
                sent(n).made,
            ) && (j.step_schema.values@.len() > 0 ==> batch_tokens_match_step_graph(
                r.step_graph,
                j.step_schema,
                batch_steps(bt.den(), bt.den().len() as int),
                sent(n).made,
            )) && groups_ground(
                r.step_graph,
                j.step_schema,
                batch_steps(bt.den(), bt.den().len() as int),
                sent(n).made,
            )),
        forall|n: int, u: int|
            0 <= n <= k && n < r.invocations.len() && 0 <= u < r.invocations[n].units.len() ==> (
            #[trigger] r.invocations[n].units[u]).events.len() > 0,
    ensures
        feeds_in_place(cx, dx.den(), r, j, k),
{
    let d = dx.den();
    reveal(feeds_in_place);
    lemma_finished_invocations(d, r, k);
    assert forall|n: int, u: int|
        0 <= n <= k && n < r.invocations.len() && 0 <= u
            < r.invocations[n].units.len() implies feeds_held(
        #[trigger] unit_at(cx, d, r, n, u),
        j.step_schema,
        j.kinds[n],
    ) && groups_held(unit_at(cx, d, r, n, u), j.step_schema, j.kinds[n]) by {
        let x = unit_at(cx, d, r, n, u);
        reveal(feeds_held);
        reveal(groups_held);
        if let SubmittedAs::Tokens(bt) = j.kinds[n] {
            assert(invocation_physical(d, r.invocations[n]));
            assert(invocation_shape_ok(d, r.invocations[n]) && invocation_args_ok(
                d,
                r.invocations[n],
            )) by {
                reveal(invocation_physical);
            }
            assert(d.plans[r.invocations[n].plan as int].units.len()
                == dx.plans@[r.invocations[n].plan as int].units@.len()) by {
                reveal(PlanData::den);
            }
            assert(named_as(j.subs[n], n, j.kinds[n], (j.prev)(n)));
            lemma_tokens_named(j.subs[n], n, bt, (j.prev)(n));
            assert(r.invocations[n].units[u].events.len() > 0);
            if runs_none(bt) {
                lemma_groups_none(x, j.step_schema, bt);
            } else {
                lemma_groups_there(dx, r, (k, n), sent(n), bt, j.step_schema, x, u);
            }
            if batch_token_key(x.binding.item_group, x.binding.item_index) {
                assert forall|p: int, i: int|
                    0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && 0 <= i
                        < x.items() && is_const(
                        x.binding.inputs[p].group,
                        -4,
                    ) implies #[trigger] feed_at(x, j.step_schema, p, i) by {
                    if runs_none(bt) {
                        lemma_none_ran(x, bt, i);
                    } else {
                        lemma_feeds_there(dx, r, (k, n), sent(n), bt, x, (u, p));
                        lemma_feed_at(x, j.step_schema, sent(n).made, bt, (j.prev)(n), p, i);
                    }
                }
                if j.step_schema.values@.len() > 0 {
                    assert forall|p: int, i: int, v: int|
                        0 <= p < x.contract.inputs.len() && p < x.binding.inputs.len() && 0 <= i
                            < x.items() && 0 <= v < j.step_schema.values@.len() && is_const(
                            x.binding.inputs[p].group,
                            value_group(v as u64),
                        ) implies #[trigger] value_here(x, j.step_schema, bt.held@, p, i, v) by {
                        if runs_none(bt) {
                            lemma_none_ran(x, bt, i);
                        } else {
                            lemma_values_here(
                                dx,
                                r,
                                (k, n),
                                sent(n),
                                bt,
                                x,
                                (j.step_schema, (j.prev)(n)),
                                (u, p),
                                v,
                            );
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- What is refused
/// **A batch token that reads another request's output is refused**, and so is one that reads an
/// older output of its own request: the entry does not name the step that feeds it.
proof fn lemma_other_output_refused(
    x: NamedUnit,
    g: StepSchema,
    p: int,
    i: int,
    s: StepId,
    up: StepId,
    at: int,
)
    requires
        x.step(i) == Some(s) && fed_by(x.world.step_graph, g, s) == Some(up),
        eval_affine(x.memory, x.args, seq![i], x.binding.inputs[p].index) == Some(at),
        x.names.contains_key(ItemKey { group: -4, index: at }) ==> x.names[(ItemKey {
            group: -4,
            index: at,
        })] != up,
    ensures
        !feed_at(x, g, p, i),
{
    if feed_at(x, g, p, i) {
        let y = choose|y: int| #[trigger] entry_named(x, p, i, y, up);
        assert(y == at);
    }
}

/// **In a record that names no kept output, no batch token may read one**: a step with a parent on
/// the feed edge fails `feed_at` there, whatever the batch token's words are.
proof fn lemma_none_kept_refused(x: NamedUnit, g: StepSchema, bt: Batch, p: int, i: int, s: StepId)
    requires
        batch_over(x.names, bt, frame_names(bt.den(), StepId(0)), Seq::empty()),
        x.step(i) == Some(s) && fed_by(x.world.step_graph, g, s) is Some,
    ensures
        !feed_at(x, g, p, i),
{
    let up = fed_by(x.world.step_graph, g, s)->Some_0;
    lemma_over_keys(x.names, bt, frame_names(bt.den(), StepId(0)), Seq::empty());
    if feed_at(x, g, p, i) {
        let at = choose|at: int| #[trigger] entry_named(x, p, i, at, up);
        assert(x.names.contains_key(ItemKey { group: -4, index: at }));
    }
}

/// **A table checked against the kept outputs of an earlier record is refused**: its list differs
/// from the one that this record's names have.
proof fn lemma_older_table_refused(
    step_graph: StepGraph,
    g: StepSchema,
    steps: Seq<StepId>,
    prev: Seq<StepId>,
    m: InvocationCheckInputs,
    f: FeedGiven,
    at: int,
)
    requires
        m.fed == Some(f),
        f.prev.len() != prev.len() || 0 <= at < prev.len() && StepId(f.prev[at] as nat) != prev[at],
    ensures
        !fed_as_linked(step_graph, g, steps, prev, m),
{
    reveal(fed_as_linked);
    let old = f.prev.map_values(|s: usize| StepId(s as nat));
    if old == prev {
        assert(old[at] == prev[at] && old.len() == prev.len());
    }
}

} // verus!
