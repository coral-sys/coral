//! **The release claim is reached, with everything that it assumes** (`the_claim_is_reached`). A
//! claim "if the devices, the host and the kernels did what they were asked to, every word is
//! right" says nothing where the "if" never holds, or where no word was told. Here is one session
//! for which neither is so: one run `w` that its trace can be, of which the rows about devices and
//! host and the row about kernels hold (`claim_met`); a client that read two words and the end
//! (`read_two`); and each of the two is, in that run, the value that the graph has at the output
//! node of a step of the client's own chain, accepted there by the node's operator on that step's
//! inputs (`client_output_valid_in_run`). No fault and no miss precedes them, so no "if it is
//! clean" is left.
//!
//! The claim comes whole from the session's own theorem (`CheckedExecution::serves`), and no lemma
//! here proves a clause of it: a clause that is added there is in it here.
//!
//! **What a reader must know beside it.** The run `w` is written down, not observed on a GPU: what
//! its devices did is the example's own trace. So this shows that the assumptions can hold
//! together, and not that they hold of a real GPU. And that a session with such a client exists is
//! no theorem: `reached::one_reaches` finds one in a run of the real code on the CPU backend
//! (`tests/session_run.rs`), which rests on that backend's contracts, on the trusted reader of
//! checkpoints, and on kernels that are made up. None of the assumptions is a `requires` here. With
//! one GPU, what the claim says of a group of GPUs holds trivially; no two events of the run
//! overlap; and there is one client, so what the claim says of two is of nobody.
//!
//! **Clauses that hold here for want of a case**, read off the example's data and not proved. A
//! fault in one of them would not show in this example:
//!
//! | Clause | What the example has not |
//! |---|---|
//! | `owned_once` | a second request |
//! | `emissions_apart`, between two outputs of one record | a record with two outputs; that each output has a row that is counted does have cases |
//! | `device_handles_distinct`, `calls_joined`, and in `groups_of` the launches of a collective | a second GPU, a call that names a communicator |
//! | in `table_asked`, the client's own seed | a request that names one |
//! | in `output_chain_reads_own_only` and `steps_in_graph`, padding | a graph that pads; nor is there a shared beginning, or a draft token that was rejected |
//! | in `computed_items_listed`, an item picked by a word of memory, and that no record lists a step twice | a binding that picks; a record of two steps |
//! | the two lines about the reference | a rewrite: every node of the graph is as the model has it |
//! | in `device_respects_waits`, a wait between GPUs | a second GPU |
//!
//! | Part | Shown by |
//! |---|---|
//! | the run, its ten rows, and that nothing in it faulted or missed | `together::lemma_one_run` |
//! | that the session's trace can be this run | the engine's `ExecutionParts::lemma_run_traced` |
//! | that the claim, with these, gives each word of a client's output its value in the graph | the core's `lemma_release_client_output_values_ok` and `lemma_accepted` |
//! | what the client read | `reads_two`, a comparison in running code |
#[cfg(verus_keep_ghost)]
use {
    super::chain::word_bytes,
    super::conditions::conditions_met,
    super::deploy::*,
    super::fits::lemma_parts,
    super::is_run::{session_served, OneParts},
    super::opens::Opens,
    super::reached::One,
    super::records::run_emission,
    super::serves::serves_here,
    super::path_run::run_subs,
    super::together::{all_of_one, lemma_one_run, parts_hold, rows_hold},
    super::world::*,
    coral_runtime_execution::session::{control::PageReusePolicy, producer::ran_physical},
    coral_runtime_session::execution_state::built_of::{
        lemma_parts_of, parts_of, traced::lemma_trace_parts,
    },
    coral_runtime_plugin::plugin::{
        backend::Backend,
        checkpoint::{nats, CheckpointFormat},
    },
    coral_theorems::optimization::eval::expand_lemmas::lemmas::{
        lemma_derive_fields, lemma_derive_node, lemma_expand, lemma_expand_cases,
    },
    coral_theorems::serving::segments::lemma_given_at,
    coral_theorems::serving::client_output_values::{
        lemma_accepted, lemma_release_client_output_values_ok, output_valued, client_output_valued,
    },
    coral_theorems::execution::run::read_back::lemma_seen_rest,
    coral_theorems::execution::run::unfinished_run::lemma_cut_parts,
    coral_theorems::serving::seen_rule::lemma_seen_taint,
    coral_spec::execution::plan_verifier::*,
    coral_spec::model::eval::*,
    coral_spec::model::graph::*,
    coral_spec::serving::links::LinksV,
    coral_spec::execution::memory::decode_word,
    coral_spec::serving::response::giving_steps,
    coral_spec::claim::*,
    coral_spec::execution::session::*,
    coral_spec::serving::session::*,
    coral_spec::serving::request::{ReqId, Served},
    coral_spec::execution::run::unfinished_run::cut_emitted,
    coral_spec::execution::run::*,
    coral_spec::model::value::{numel, TensorCodec, WordKindData},
};
use super::reached::is_u32_tensor;
use coral_runtime_execution::session::control::Stream;
use coral_runtime_plugin::plugin::serving::stream::TokenReader;
use coral_runtime_plugin::plugin::{End, StreamItem};
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What is reached
/// **Everything that the release claim of `t` assumes holds of `w`**, a run that `t` can be: the
/// rows about devices and host, and the one about kernels; and what those rows ask before they
/// promise anything, so none holds for want of its condition. No value of that run faulted or
/// missed, so there is no word of which the claim says nothing. And the run serves: three records,
/// whole, and two tokens that the host read.
#[verifier::opaque]
pub open spec fn claim_met(t: SessionTrace, w: Served) -> bool {
    &&& release_claim(t) && run_of(t, w)
    &&& execution_assumptions(t, w.r) && kernel_assumption(t, w.r)
    &&& conditions_met(w.d, w.r, t.world.ran)
    &&& run_taint(w.sem, w.d, w.r) == ISet::<ValueId>::empty()
    &&& serves_here(w.d, w.r)
}

/// **A client read two words and the end**: the word 0, the word 1, and that the rule ended its
/// request.
pub open spec fn read_two(items: Seq<ItemV>) -> bool {
    &&& items.len() == 3 && items[2] == ItemV::End { done: true }
    &&& items[0] matches ItemV::Chunk(a) && TensorDataV::words(a.data) == seq![0int]
    &&& items[1] matches ItemV::Chunk(b) && TensorDataV::words(b.data) == seq![1int]
}

/// `out`, the output of step `s`, is the value that `env` has at the rule's output node there, and
/// the node's operator accepts it on the values of its inputs.
pub open spec fn word_right(w: Served, l: LinksV, env: Env, s: StepId, out: TensorDataV) -> bool {
    let (world, v) = (evaluation_context_of(w.sem, w.d, w.r), ValueId { step: s, node: l.output });
    let ids = input_ids(world.operator_graph, world.step_graph, v);
    &&& env.contains_key(v) && env[v] is Ok && TensorDataV::meaning(out, w.sem.codecs) == Some(
        ok_value(env[v]),
    )
    &&& all_ok(env, ids) && (w.sem.policy.rel)(
        world.operator_graph.nodes[l.output].op,
        ok_values(env, ids),
        ok_value(env[v]),
    )
}

/// The values `env`, the segments `segs` and their outputs `outs` show that what request `q` was
/// told is right: `env` is right at every node with no fault allowed, `segs` are of the request's
/// own runs and gave two outputs at least, the words told are these outputs' words, in order, and
/// each output is right in `env` at the step that gave it.
pub open spec fn chain_right(
    t: SessionTrace,
    w: Served,
    q: ReqId,
    env: Env,
    segs: Seq<Segment>,
    outs: Seq<TensorDataV>,
) -> bool {
    let k = t.asked[q].rule.0 as int;
    let (l, x) = (t.opened.rules[k].links, rule_run(t, w, k));
    &&& explains(evaluation_context_of(x.sem, x.d, x.r), ISet::empty(), env)
    &&& segments_ok(x, t.opened.rules[k], q, runs_after(t, q), segs, outs)
        && output_tokens_in_order(t.client_outputs[q], outs) && outs.len() >= 2
    &&& forall|i: int|
        0 <= i < outs.len() ==> word_right(x, l, env, #[trigger] giving_steps(segs)[i], outs[i])
}

/// **What request `q` was told is right in the run `w`.** No condition is left in it.
pub open spec fn client_output_valid_in_run(t: SessionTrace, w: Served, q: ReqId) -> bool {
    exists|env: Env, segs: Seq<Segment>, outs: Seq<TensorDataV>| #[trigger]
        chain_right(t, w, q, env, segs, outs)
}

/// **The claim of `t` is reached**: a run of which all holds that it assumes, a client that read
/// two words and the end, and these words right in that run.
pub open spec fn claim_reached(t: SessionTrace) -> bool {
    exists|w: Served, q: ReqId, items: Seq<ItemV>|
        claim_met(t, w) && #[trigger] client_may_have_read(t, q, items) && read_two(items)
            && #[trigger] client_output_valid_in_run(t, w, q)
}

// ---------------------------------------------------------------- The run
/// The rows about devices and host, as the engine asks them of a session's parts, are those that
/// the claim asks of the parts' trace.
proof fn lemma_rows_traced<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    pins: PinnedFiles,
    w: Served,
)
    requires
        rows_hold(x.producer_session_parts(), w.d, w.r) && w.d == x.trace(pins).opened.d,
    ensures
        execution_assumptions(x.trace(pins), w.r),
{
    x.lemma_trace_ran(pins);
    reveal(ran_physical);
}

/// `all_of_one`, shut: who only hands it on need not read it.
#[verifier::opaque]
spec fn example_run<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, w: Served) -> bool {
    all_of_one(x, w)
}

/// The run of such parts, and the few lines of it that are read here.
proof fn lemma_example_run<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend, W>(
    x: OneParts<P, B, W>,
    o: Opens<'a, F, B>,
)
    requires
        parts_hold(x, x.path.opened.1, o),
    ensures
        example_run(x, session_served(x)) && x.is_run(session_served(x)) && x.path.lists.2
            == run_subs(),
        session_served(x).d == one_d() && session_served(x).r.emitted == seq![
            run_emission(1),
            run_emission(2),
        ],
{
    hide(one_d);
    let w = lemma_one_run(x, x.path.opened.1, o);
    reveal(example_run);
    assert(run_emitted() =~= seq![run_emission(1), run_emission(2)]);
}

/// The trace of the parts can be the example's run, and the last record that it says was read is
/// one of that run's.
proof fn lemma_run_here<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, pins: PinnedFiles)
    requires
        x.holds() && !x.stopped && x.path.lists.2 == run_subs() && x.is_run(session_served(x)),
    ensures
        run_of(x.trace(pins), session_served(x)),
        x.trace(pins).upto < session_served(x).r.invocations.len(),
{
    hide(one_d);
    x.lemma_holds();
    x.lemma_run_traced(pins, session_served(x));
    x.lemma_trace_upto(pins);
}

/// All that the claim assumes holds of a run that is the example's, by the trace of its parts.
proof fn lemma_met_here<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    pins: PinnedFiles,
    w: Served,
)
    requires
        example_run(x, w) && run_of(x.trace(pins), w) && release_claim(x.trace(pins)),
    ensures
        claim_met(x.trace(pins), w),
{
    hide(one_d);
    reveal(example_run);
    reveal(claim_met);
    assert(w.d == x.trace(pins).opened.d && w.sem == x.trace(pins).opened.sem) by {
        reveal(run_of);
    }
    lemma_rows_traced(x, pins, w);
    x.lemma_trace_ran(pins);
    x.lemma_producer_session_parts();
}

/// The session's trace can be the example's run, of which all holds that the claim assumes.
pub(crate) proof fn lemma_claim_met<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    o: Opens<'a, F, B>,
    pins: PinnedFiles,
) -> (w: Served)
    requires
        s.holds() && !parts_of(s).stopped && parts_hold(parts_of(s), parts_of(s).path.opened.1, o),
        release_claim(s.trace(pins)),
    ensures
        claim_met(s.trace(pins), w),
        w.d == one_d() && w.r.emitted == seq![run_emission(1), run_emission(2)],
        s.trace(pins).upto < w.r.invocations.len(),
{
    hide(one_d);
    let x = parts_of(s);
    let w = session_served(x);
    lemma_example_run(x, o);
    lemma_parts_of(s);
    lemma_trace_parts(s, pins);
    lemma_run_here(x, pins);
    lemma_met_here(x, pins, w);
    w
}

// ---------------------------------------------------------------- What the graph has at the output
/// The deployment's graph pads nothing, and its node 5 is the sampler's, no input and no weight.
proof fn lemma_output_operator()
    ensures
        ({
            let g = optimized_graph(one_d());
            g.padding.pad is None && !(g.kinds[g.nodes[node(5)].op] is ClientInput) && !(
            g.kinds[g.nodes[node(5)].op] is Weight)
        }),
{
    hide(one_d);
    lemma_parts();
    let (g1, cert, m) = (one_graph(), one_cert(), node(5));
    lemma_derive_fields(g1, cert);
    lemma_derive_node(g1, cert, m);
    assert(base_id(m) == m);
    assert(cert.rewrites[m] is Identity);
    lemma_expand_cases(g1, cert, m, m);
    lemma_expand(g1, cert, m, m);
    assert(g1.nodes[m] == one_nodes()[5]);
    assert(optimized_graph(one_d()).nodes[m].op == OpId(5));
    assert(one_kinds()[5] is Discrete);
}

// ---------------------------------------------------------------- What the run's cut keeps
/// The run up to the last record that was read, which is one of its own, has no taint either, and
/// its outputs are the run's. The same of that run as the claim reads it (`seen_read`).
pub(crate) proof fn lemma_cut_clean(t: SessionTrace, w: Served)
    requires
        run_taint(w.sem, w.d, w.r) == ISet::<ValueId>::empty(),
        t.upto < w.r.invocations.len(),
    ensures
        run_taint(w.sem, w.d, read_run(t, w).r) == ISet::<ValueId>::empty(),
        forall|i: int|
            0 <= i < read_run(t, w).r.emitted.len() ==> w.r.emitted.contains(
                #[trigger] read_run(t, w).r.emitted[i],
            ),
        run_taint(w.sem, w.d, seen_read(t, w).r) == ISet::<ValueId>::empty(),
        seen_read(t, w).r.emitted == read_run(t, w).r.emitted,
{
    let c = read_run(t, w).r;
    lemma_cut_parts(w.r, t.upto);
    reveal(run_taint);
    assert forall|id: ValueId| !#[trigger] run_taint(w.sem, w.d, c).contains(id) by {
        if run_taint(w.sem, w.d, c).contains(id) {
            let k = choose|k: int|
                0 <= k < c.invocations.len() && #[trigger] invocation_taint(
                    w.sem,
                    w.d,
                    c.invocations[k],
                ).contains(id);
            assert(w.r.invocations[k] == c.invocations[k]);
            assert(run_taint(w.sem, w.d, w.r).contains(id));
        }
    }
    assert(run_taint(w.sem, w.d, c) =~= ISet::<ValueId>::empty());
    reveal(cut_emitted);
    let kept = |e: Emission| e.invocation <= t.upto;
    assert(c.emitted == w.r.emitted.filter(kept));
    assert forall|i: int| 0 <= i < c.emitted.len() implies w.r.emitted.contains(
        #[trigger] c.emitted[i],
    ) by {
        assert(w.r.emitted.filter(kept).contains(c.emitted[i]));
        w.r.emitted.lemma_filter_contains_rev(kept, c.emitted[i]);
    }
    lemma_seen_taint(w.sem, w.d, c, word_place(t.opened));
    lemma_seen_rest(c, word_place(t.opened), c.emitted);
}

/// Where nothing faulted or missed, every value is clean.
pub(crate) proof fn lemma_all_clean(w: EvaluationContext, id: ValueId)
    ensures
        clean(w, ISet::empty(), id),
{
    let all = ISet::<ValueId>::full();
    assert(all.contains(id) && ancestor_closed(w, all));
}

// ---------------------------------------------------------------- The words
/// An output that such a run gave is one number, of node 5.
proof fn lemma_gave_one(x: Served, l: LinksV, s: StepId, out: TensorDataV)
    requires
        gave(x, l, s, out),
        forall|i: int|
            0 <= i < x.r.emitted.len() ==> seq![run_emission(1), run_emission(2)].contains(
                #[trigger] x.r.emitted[i],
            ),
    ensures
        l.output == node(5) && TensorDataV::words(out).len() == 1,
{
    reveal(gave);
    reveal(TensorDataV::table_meaning);
    let e = choose|e: int|
        0 <= e < x.r.emitted.len() && (#[trigger] x.r.emitted[e]).value == (ValueId {
            step: s,
            node: l.output,
        }) && TensorDataV::meaning(out, x.sem.codecs) == Some(x.r.emitted[e].out);
    let m = x.r.emitted[e];
    assert(m == run_emission(1) || m == run_emission(2));
    assert(m.out.len() == 1);
}

/// Two words that were told, of outputs of one word each, are of two outputs.
proof fn lemma_two_outputs(x: ClientOutput, outs: Seq<TensorDataV>)
    requires
        output_tokens_in_order(x, outs),
        output_has_token(x, (0int, 0int)) && output_has_token(x, (1int, 0int)),
        forall|i: int| 0 <= i < outs.len() ==> TensorDataV::words(#[trigger] outs[i]).len() == 1,
    ensures
        outs.len() >= 2,
{
    reveal(output_tokens_in_order);
    reveal(tokens_placed);
    let from = choose|from: spec_fn((int, int)) -> (int, int)| #[trigger]
        tokens_placed(x, outs, from);
    let (a, b) = ((0int, 0int), (1int, 0int));
    assert(output_has_token(x, a) && output_has_token(x, b) && comes_before(a, b));
    assert(comes_before(from(a), from(b)));
    assert(TensorDataV::words(outs[from(a).0]).len() == 1 && TensorDataV::words(
        outs[from(b).0],
    ).len() == 1);
}

/// A client that read two words and the end was told two chunks of one word.
pub(crate) proof fn lemma_two_chunks_in_output(t: SessionTrace, q: ReqId, items: Seq<ItemV>)
    requires
        client_may_have_read(t, q, items) && read_two(items),
    ensures
        t.client_outputs.contains_key(q) && t.client_outputs[q].chunks.len() == 2
            && t.client_outputs[q].done,
        output_has_token(t.client_outputs[q], (0int, 0int)) && output_has_token(
            t.client_outputs[q],
            (1int, 0int),
        ),
{
    reveal(client_may_have_read);
    assert(items[0] is Chunk && items[1] is Chunk && items[2] is End);
}

/// Two steps at least gave such a client's words, one output each.
pub(crate) proof fn lemma_two_steps(
    t: SessionTrace,
    w: Served,
    q: ReqId,
    segs: Seq<Segment>,
    outs: Seq<TensorDataV>,
)
    requires
        w.r.emitted == seq![run_emission(1), run_emission(2)],
        run_taint(w.sem, w.d, w.r) == ISet::<ValueId>::empty(),
        t.upto < w.r.invocations.len(),
        output_has_token(t.client_outputs[q], (0int, 0int)) && output_has_token(
            t.client_outputs[q],
            (1int, 0int),
        ),
        output_tokens_in_order(t.client_outputs[q], outs),
        ({
            let k = t.asked[q].rule.0 as int;
            segments_ok(rule_run(t, w, k), t.opened.rules[k], q, runs_after(t, q), segs, outs)
        }),
    ensures
        giving_steps(segs).len() == outs.len() && outs.len() >= 2,
{
    let k = t.asked[q].rule.0 as int;
    let (l, x) = (t.opened.rules[k].links, rule_run(t, w, k));
    lemma_cut_clean(t, w);
    assert(giving_steps(segs).len() == outs.len()) by {
        reveal(segments_ok);
    }
    assert forall|i: int| 0 <= i < outs.len() implies TensorDataV::words(#[trigger] outs[i]).len()
        == 1 by {
        let _p = lemma_given_at(x, t.opened.rules[k], q, runs_after(t, q), segs, outs, i as nat);
        lemma_gave_one(x, l, giving_steps(segs)[i], outs[i]);
    }
    lemma_two_outputs(t.client_outputs[q], outs);
}

/// One output of a rule's run without a taint, valued by the claim, is one word, and the right one.
proof fn lemma_word_right_at(
    x: Served,
    rule: ClaimRule,
    env: Env,
    qs: (ReqId, Seq<ReqId>),
    segs: Seq<Segment>,
    outs: Seq<TensorDataV>,
    i: int,
)
    requires
        x.d == one_d() && run_taint(x.sem, x.d, x.r) == ISet::<ValueId>::empty(),
        forall|e: int|
            0 <= e < x.r.emitted.len() ==> seq![run_emission(1), run_emission(2)].contains(
                #[trigger] x.r.emitted[e],
            ),
        segments_ok(x, rule, qs.0, qs.1, segs, outs) && 0 <= i < outs.len(),
        output_valued(x, rule.links, env, giving_steps(segs)[i], outs[i]),
    ensures
        TensorDataV::words(outs[i]).len() == 1,
        word_right(x, rule.links, env, giving_steps(segs)[i], outs[i]),
{
    hide(one_d);
    let _p = lemma_given_at(x, rule, qs.0, qs.1, segs, outs, i as nat);
    let s = giving_steps(segs)[i];
    lemma_gave_one(x, rule.links, s, outs[i]);
    lemma_output_operator();
    lemma_all_clean(
        evaluation_context_of(x.sem, x.d, x.r),
        ValueId { step: s, node: rule.links.output },
    );
    lemma_accepted(x, rule.links, env, s, outs[i]);
    reveal(output_valued);
}

/// **What was delivered to such a client is right**, by the claim: it holds, with all that it
/// assumes, and there is no taint.
proof fn lemma_client_output_valid(t: SessionTrace, w: Served, q: ReqId, items: Seq<ItemV>)
    requires
        claim_met(t, w),
        w.d == one_d() && w.r.emitted == seq![run_emission(1), run_emission(2)],
        t.upto < w.r.invocations.len(),
        client_may_have_read(t, q, items) && read_two(items),
    ensures
        client_output_valid_in_run(t, w, q),
{
    hide(one_d);
    reveal(claim_met);
    let env = lemma_release_client_output_values_ok(t, w);
    lemma_two_chunks_in_output(t, q, items);
    let k = t.asked[q].rule.0 as int;
    let (rule, x, told) = (t.opened.rules[k], rule_run(t, w, k), t.client_outputs[q]);
    assert(w.d == t.opened.d && w.sem == t.opened.sem) by {
        reveal(run_of);
    }
    lemma_cut_clean(t, w);
    assert(client_output_valued(x, rule, env, runs_after(t, q), q, told));
    reveal(client_output_valued);
    let again = runs_after(t, q);
    let (segs, outs) = choose|segs: Seq<Segment>, outs: Seq<TensorDataV>| #[trigger]
        segments_ok(x, rule, q, again, segs, outs) && output_tokens_in_order(told, outs) && (
        rule.cut)(x.m[q].input, told, outs) && forall|i: int|
            0 <= i < outs.len() ==> output_valued(
                x,
                rule.links,
                env,
                #[trigger] giving_steps(segs)[i],
                outs[i],
            );
    assert forall|i: int| 0 <= i < outs.len() implies TensorDataV::words(#[trigger] outs[i]).len()
        == 1 by {
        assert(output_valued(x, rule.links, env, giving_steps(segs)[i], outs[i]));
        lemma_word_right_at(x, rule, env, (q, again), segs, outs, i);
    }
    lemma_two_outputs(told, outs);
    assert forall|i: int| 0 <= i < outs.len() implies word_right(
        x,
        rule.links,
        env,
        #[trigger] giving_steps(segs)[i],
        outs[i],
    ) by {
        assert(output_valued(x, rule.links, env, giving_steps(segs)[i], outs[i]));
        lemma_word_right_at(x, rule, env, (q, again), segs, outs, i);
    }
    assert(chain_right(t, w, q, env, segs, outs));
}

/// **The claim is reached**: of a session that served the example's request and whose client read
/// its two words, the release claim holds, some run has all that it assumes, and the words that the
/// client read are right in that run.
pub proof fn the_claim_is_reached<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    o: Opens<'a, F, B>,
    pins: PinnedFiles,
    q: ReqId,
    items: Seq<ItemV>,
)
    requires
        s.holds() && !parts_of(s).stopped && parts_hold(parts_of(s), parts_of(s).path.opened.1, o),
        release_claim(s.trace(pins)),
        client_may_have_read(s.trace(pins), q, items) && read_two(items),
    ensures
        claim_reached(s.trace(pins)),
{
    hide(one_d);
    let w = lemma_claim_met(s, o, pins);
    lemma_client_output_valid(s.trace(pins), w, q, items);
}

// ---------------------------------------------------------------- What the client reads
/// The four bytes of a word below 256 are that word.
proof fn lemma_one_word(v: TensorDataV, t: u8)
    requires
        v == (TensorDataV {
            codec: TensorCodec::Int(WordKindData::U32),
            shape: seq![1nat],
            bytes: word_bytes(t),
        }),
    ensures
        TensorDataV::words(v) == seq![t as int],
{
    let (one, none) = (seq![1nat], Seq::<nat>::empty());
    assert(one.drop_last() =~= none);
    assert(numel(none) == 1 && numel(one) == numel(none) * 1);
    assert(v.cell_width() == 4 && v.cell(0) =~= word_bytes(t));
    reveal(decode_word);
    assert(v.words() =~= seq![t as int]);
}

/// Reads one item of `s`: whether it is the word `t`.
fn reads_word<W>(s: &mut Stream<W>, t: u8) -> (b: bool)
    ensures
        final(s).gate() == old(s).gate() && final(s).asks() == old(s).asks() && final(s).req_of()
            == old(s).req_of(),
        b ==> TokenReader::read(final(s)).len() == TokenReader::read(old(s)).len() + 1
            && TokenReader::read(final(s)).drop_last() == TokenReader::read(old(s)) && (
        TokenReader::read(final(s)).last() matches ItemV::Chunk(c) && TensorDataV::words(c.data)
            == seq![t as int]),
{
    let Some(w) = TokenReader::try_next(s) else {
        return false;
    };
    let (_, item) = w.open();
    let StreamItem::Chunk(c) = item else {
        return false;
    };
    let (shape, bytes): ([u64; 1], [u8; 4]) = ([1], [t, 0, 0, 0]);
    let ghost said = c.data@;
    let b = is_u32_tensor(&c.data.into_data(), &shape, &bytes);
    proof {
        if b {
            assert(bytes@ =~= word_bytes(t));
            assert(nats(shape@) =~= seq![1nat]);
            lemma_one_word(said, t);
        }
        assert(TokenReader::read(s).drop_last() =~= TokenReader::read(old(s)));
    }
    b
}

/// **What the client of the example does**: it reads its stream to the end and compares. Nothing
/// was read from `s` before.
pub(crate) fn reads_two<W>(s: &mut Stream<W>) -> (b: bool)
    requires
        TokenReader::read(old(s)).len() == 0,
    ensures
        final(s).gate() == old(s).gate() && final(s).asks() == old(s).asks(),
        b ==> read_two(TokenReader::read(final(s))),
{
    if !reads_word(s, 0) {
        return false;
    }
    let ghost one = TokenReader::read(s);
    if !reads_word(s, 1) {
        return false;
    }
    let ghost two = TokenReader::read(s);
    proof {
        assert(two[0] == two.drop_last()[0] && two[1] == two.last());
        assert(one[0] == one.last());
    }
    let Some(w) = TokenReader::try_next(s) else {
        return false;
    };
    let (_, item) = w.open();
    matches!(item, StreamItem::End(End::Done))
}

} // verus!
