//! **What a session shows for the release claim** (`claim::shown`), of every run that its trace can
//! be (`lemma_shown`). The claim's own theorem
//! (`coral_theorems::end_to_end::release_claim::theorem_release`) takes it from there.
//!
//! Each run of the trace is a run of the session (`lemma_projection`), so `theorem_run` speaks of
//! it. What is left is to say its conclusions in the claim's words, which name no engine, backend
//! or plugin type. A session has one decode rule, and every request names it (`lemma_asked`), so
//! the requests of that rule are the whole table.
//!
//! Beside `shown` the claim asks six things of the trace alone, each shown from any one run that it
//! can be: the records and the graph of steps are of one run (`lemma_steps_one_run`); no unit that
//! computes has an item that its record does not list (`rows_shown::lemma_rows_one_run`); each
//! request of the table was asked, those after the last collected record too
//! (`lemma_whole_table_asked`); each step that gave an output is a table request's own
//! (`lemma_steps_traced`); no step is two requests' own, and no value came back twice
//! (`lemma_steps_apart`); and each step reads the weights that the load made
//! (`lemma_steps_weighted`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::released::*;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::cut_claim::lemma_cut_log;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::startup_gives::lemma_startup_env;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{
    groups::gpu_ids_of,
    joins::{joins_of, lemma_joined_groups, lemma_rows_once},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::leaf_ground;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::lemma_records_ok_through;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::outputs_right;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::{lemma_written_once, readouts_holds};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::{
    lemma_output_owned, lemma_owned_once, lemma_steps_loaded,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::step_records::{
    lemma_name_ran, lemma_record_whole, lemma_same_steps,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::steps_right;
#[cfg(verus_keep_ghost)]
use super::super::proved::readouts_noted::lemma_links_are;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{
    is_client_leaf, leaves_covered, load_stage_ok, stages_ok, weights_loaded,
};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::admissible_data;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::lemma_written_shape;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{in_invocation, step_has_invocation};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::{BodyValues, written};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{
    is_pad, pad_stage_ok, padding_ok, step_graph_pads_ok, step_graph_wf, StepId,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::ItemKey;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::serves::lemma_session_reachable;
#[cfg(verus_keep_ghost)]
use coral_theorems::serving::any_relation::theorem_release_any;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::lemma_derive_fields;
#[cfg(verus_keep_ghost)]
use coral_theorems::end_to_end::release_claim::theorem_release;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::declared::lemma_contracts_declared;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::claimed_by_any;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::{
    lemma_cut_step_graph_wf, lemma_cut_parts, lemma_cut_physical,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::decisions::{emitted_decisions_match, invocation_decisions_match};
#[cfg(verus_keep_ghost)]
use super::super::proved::same_release_decisions::lemma_decided_alike;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::{
    request_map::reach::{lemma_request_dependencies_and_leaves_valid},
    request_map::resumption::{
        request_inputs::{request_inputs_by_run, lemma_request_inputs_by_run},
        is_later, later_of, later_right, numbers_of,
        as_read::{feed_behind, lemma_collecting_keeps_read, lemma_fed_here, lemma_feed_behind},
        client_output::came_below,
    },
    serving::seal::rule_served,
    step_rule::client_output_of,
};
#[cfg(verus_keep_ghost)]
use super::super::preempt::{may_resume, runs_right};
#[cfg(verus_keep_ghost)]
use super::super::proved::{
    readouts_lines::lemma_emitted_lines,
    stitched::{lemma_runs_placed, lemma_stitched_turns},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::emitted_right;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::communicators::handles_cover_collectives;
use coral_spec::execution::session::PinnedFiles;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::pinned_ingress::lemma_starts_loaded;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::{lemma_session_args, plans_accepted};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::invocations_args_ok;
#[cfg(verus_keep_ghost)]
use super::super::clauses::sources_right;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{lemma_chain_rises, request_ok, values_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{chain_of, last_input, input_token_step};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::contracts_declared;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{
    calls_ok, emitted_once, at_output_stage, kernel_assumption, outputs_owned, owned_once,
    device_handles_distinct, run_of, stages_apart, steps_in_graph, steps_read_loaded_weights,
    executions_match_trace, execution_assumptions,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    entry_asked, input_whole, inputs_whole, later_run, resumption_ids_unique_and_fresh, of_rule,
    read_run, reads_own, rule_run, runs_after, table_asked, client_output_valid_in_trace,
    client_output_valid, word_place, ClientOutput,
};
#[cfg(verus_keep_ghost)]
use super::seen_shown::{
    lemma_feed_facts_here, lemma_join_right_here, lemma_own_steps_here, lemma_place_here,
    lemma_reads_here, lemma_tokens_so_here,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::serving::seen_rule::{reads_so, seen_of};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::joins::{feed_facts};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{release_claim, shown};

#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::reach::kept::{lemma_pads_alone, pads_alone};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::as_read::lemma_graph_read;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::read_back::lemma_seen_unfed;

verus! {

/// **Which client asked what a number of the table asked for**: the client whose number it is, or
/// the one of whose request it is a later run.
proof fn lemma_who_asked<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, n: ReqId) -> (c: ReqId)
    requires
        s.state_holds(),
        request_inputs_by_run(s.submitted(), s.later()).contains_key(n),
    ensures
        s.trace(pins).asked.contains_key(c) && request_inputs_by_run(s.submitted(), s.later())[n]
            == s.trace(pins).asked[c],
        n == c || exists|k: int| #[trigger] later_run(s.trace(pins), c, k, n),
{
    let (t, a) = (s.trace(pins), s.later());
    s.lemma_trace_from(pins);
    reveal(trace_from);
    assert(runs_right(
        s.runs,
        s.handle.outputs().client_by_later_run(),
        may_resume(s.links()),
        s.submitted(),
        s.delivery.emitter().next_id(),
    )) by {
        reveal(ExecutionState::state_holds);
    }
    reveal(runs_right);
    // A later run's number belongs to one client, for the host has one client for it.
    lemma_request_inputs_by_run(s.submitted(), a);
    if is_later(a, n) {
        reveal(is_later);
        let (c, k) = choose|c: ReqId, k: int|
            0 <= k < later_of(a, c).len() && (#[trigger] later_of(a, c)[k]).run == n;
        assert(later_of(a, c).len() > 0);
        assert(t.again[c][k] == n);
        assert(later_run(t, c, k, n));
        c
    } else {
        n
    }
}

/// The claim's later runs of request `q` are those that the session noted.
proof fn lemma_runs_noted<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, q: ReqId)
    ensures
        runs_after(s.trace(pins), q) == numbers_of(s.later(), q),
{
    s.lemma_trace_from(pins);
    reveal(trace_from);
    assert(runs_after(s.trace(pins), q) =~= numbers_of(s.later(), q));
}

/// **What the lemmas about a request that was computed again ask of the rule and the graph**
/// (`resumption_premises`), if the session has a later run at all: then the rule allows later runs
/// (`may_resume`).
proof fn lemma_read_again<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, c: Served)
    requires
        s.state_holds() && c.d == s.path.startup().served().d(),
    ensures
        (exists|p: ReqId| #[trigger] later_of(s.later(), p).len() > 0) ==> s.links().fed
            && s.links().input_first && padding_ok(optimized_graph(c.d)) && optimized_graph(
            c.d,
        ).padding.pad is None,
{
    let (d, l, a) = (c.d, s.links(), s.later());
    if exists|p: ReqId| #[trigger] later_of(a, p).len() > 0 {
        assert(may_resume(l)) by {
            reveal(ExecutionState::state_holds);
            reveal(runs_right);
        }
        assert(admissible_data(d.reference_graph, d.cert) && d.reference_graph.padding.pad is None)
            by {
            reveal(ExecutionState::state_holds);
            reveal(engine_right);
            reveal(leaf_ground);
        }
        lemma_derive_fields(d.reference_graph, d.cert);
    }
}

/// **The requests of the one rule are the whole table**: a request in the table was asked, and each
/// that was asked names the rule that the trace has.
proof fn lemma_one_rule<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served, k: int)
    requires
        s.state_holds(),
        s.trace(pins).opened.rules.contains_key(k),
        table_admitted::<L::Ops, R>(
            read_run(s.trace(pins), w).m,
            request_inputs_by_run(s.submitted(), s.later()),
            s.path.startup().step_rule(),
        ),
    ensures
        rule_run(s.trace(pins), w, k) == seen_of(
            read_run(s.trace(pins), w),
            word_place(s.trace(pins).opened),
        ),
{
    let (t, c) = (s.trace(pins), read_run(s.trace(pins), w));
    s.lemma_trace_from(pins);
    assert forall|q: ReqId| #[trigger] c.m.contains_key(q) implies c.m[q].input.rule.0 as int
        == k by {
        reveal(table_admitted);
        let x = lemma_who_asked(s, pins, q);
        lemma_asked(s, pins, x);
        reveal(trace_from);
    }
    assert(of_rule(c.m, k) =~= c.m);
}

/// **What the claim says of a client's table** `m`: each request in it is what its client asked, or
/// a later run of what a client asked, by the rule that it names, with the client's own seed.
proof fn lemma_table_asked<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, m: RequestMap)
    requires
        s.state_holds(),
        table_admitted::<L::Ops, R>(
            m,
            request_inputs_by_run(s.submitted(), s.later()),
            s.path.startup().step_rule(),
        ),
    ensures
        table_asked(s.trace(pins), m),
{
    let t = s.trace(pins);
    reveal(table_asked);
    reveal(entry_asked);
    assert forall|q: ReqId| #[trigger] m.contains_key(q) implies {
        let k = m[q].input.rule.0 as int;
        &&& entry_asked(t, m, q) && t.opened.rules.contains_key(k)
        &&& (t.opened.rules[k].admits)(m[q].input) && ((t.opened.rules[k].seed)(
            m[q].input,
        ) matches Some(x) ==> m[q].resolved_seed == x)
    } by {
        reveal(table_admitted);
        let x = lemma_who_asked(s, pins, q);
        lemma_asked(s, pins, x);
        if q != x {
            let j = choose|j: int| #[trigger] later_run(t, x, j, q);
            assert(later_run(t, x, j, q) && t.asked.contains_key(x) && m[q].input == t.asked[x]);
        }
        reveal(trace_from);
        s.lemma_trace_from(pins);
        lemma_rule_says::<L::Ops, R>(s.path.startup().step_rule());
    }
}

/// **The output of a client is its own**, in every run that the trace can be, whatever the devices
/// did. The session keeps the decode rule's log for every run, stitched where a request was
/// preempted. The log carries over to the run up to the last collected record (`lemma_cut_log`),
/// and the rule says what its log told a client: tokens of the segments that the runs of its text
/// gave (`resumption::as_read::lemma_collecting_keeps_read`). It is said of the run as it is read,
/// in which a step that took its token on the device stands like one that the host fed.
proof fn lemma_session_output_valid_in_trace<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served, q: ReqId)
    requires
        s.holds(),
        startup_facts(s, checkpoint_of(s)),
        run_of(s.trace(pins), w),
        s.trace(pins).client_outputs.contains_key(q),
        s.trace(pins).upto == last_collected(s),
        table_admitted::<L::Ops, R>(
            read_run(s.trace(pins), w).m,
            request_inputs_by_run(s.submitted(), s.later()),
            s.path.startup().step_rule(),
        ),
        // The map of the run as it is read: a page of an answer that another request goes on from
        // has steps that took their token on the device.
        request_map_ok(
            seen_of(read_run(s.trace(pins), w), word_place(s.trace(pins).opened)),
            s.links(),
        ),
    ensures
        client_output_valid_in_trace(s.trace(pins), w, q),
{
    let (t, k, v) = (s.trace(pins), last_collected(s), s.path.startup().served());
    let (c, x, h) = (read_run(t, w), s.path.startup().step_rule(), s.delivery.history());
    let (l, a, y) = (s.links(), s.later(), word_place(t.opened));
    lemma_projection(s, pins, w);
    s.lemma_trace_from(pins);
    assert(s.reads.collected() >= 1 && verified(v.d(), v.pe())) by {
        reveal(ExecutionState::state_holds);
        reveal(numbers_right);
    }
    lemma_session_lines::<P, L, R, F, B, K, W>(s, w, k, checkpoint_of(s));
    lemma_records_ok_through(s.session(), v.pe(), w.d, w.r, k);
    lemma_claim_lines::<P, L, R, F, B, K, W>(s, w, k);
    lemma_emitted_lines::<P, L, R, F, B, K, W>(s, w, k);
    assert(s.run_holds(w));
    lemma_runs_placed::<P, L, R, F, B, K, W>(s, w);
    assert(came_below(w.r, k + 1)) by {
        assert(emitted_right(s.session(), w, s.reads.collected()) && w.r.emitted
            == s.session().emitted) by {
            assert(s.run_holds(w));
            reveal(ExecutionState::run_holds);
            reveal(ExecutionState::is_run);
        }
        reveal(emitted_right);
        reveal(came_below);
    }
    lemma_cut_log::<L::Ops, R>(w, h, x, a, k);
    assert(c == cut_served(w, k));
    lemma_cut_step_graph_wf(w.d, w.r, k);
    assert(links_ok(optimized_graph(w.d), l)) by {
        reveal(startup_facts);
        reveal(coral_runtime_execution::session::premises::rule_checked);
    }
    lemma_read_again(s, c);
    assert(c.m.contains_key(q) ==> x.admits_ok(c.m[q].input)) by {
        reveal(table_admitted);
    }
    lemma_place_here(s, pins);
    if l.feed is Some {
        lemma_group_here(s, pins, w);
        lemma_reads_here(s, pins, w);
        lemma_feed_behind_here(s, pins, w);
    }
    lemma_collecting_keeps_read::<L::Ops, R>(c, y, x, h, a, q);
    lemma_runs_noted(s, pins, q);
    assert(t.asked.contains_key(q) && t.client_outputs[q] == client_output_of(h, q)) by {
        reveal(trace_from);
    }
    lemma_asked(s, pins, q);
    let n = t.asked[q].rule.0 as int;
    lemma_one_rule(s, pins, w, n);
    assert(t.opened.rules[n] == rule_served::<L::Ops, R>(x, l)) by {
        reveal(trace_from);
    }
    assert(client_output_valid(
        seen_of(c, y),
        t.opened.rules[n],
        runs_after(t, q),
        q,
        t.client_outputs[q],
    ));
}

/// **A step of the run that was read took its token on the device from the step before it**, by the
/// claim's own clause (`fed_by_own_steps`): the one rule of the trace is that of each request.
proof fn lemma_feed_behind_here<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served)
    requires
        s.holds() && run_of(s.trace(pins), w),
        startup_facts(s, checkpoint_of(s)),
        s.links().feed is Some,
        reads_so(read_run(s.trace(pins), w), s.links(), word_place(s.trace(pins).opened)),
        table_admitted::<L::Ops, R>(
            read_run(s.trace(pins), w).m,
            request_inputs_by_run(s.submitted(), s.later()),
            s.path.startup().step_rule(),
        ),
    ensures
        feed_behind(read_run(s.trace(pins), w), s.links()),
{
    let (t, c, l) = (s.trace(pins), read_run(s.trace(pins), w), s.links());
    let a = word_place(t.opened);
    lemma_whole_table_asked(s, pins, w);
    lemma_own_steps_here(s, pins, w);
    lemma_fed_here(c, l, a);
    s.lemma_trace_from(pins);
    assert forall|q: ReqId| #[trigger]
        c.m.contains_key(q) implies t.opened.rules[c.m[q].input.rule.0 as int].links == l by {
        reveal(table_admitted);
        let x = lemma_who_asked(s, pins, q);
        lemma_asked(s, pins, x);
        reveal(trace_from);
        reveal(rule_served);
    }
    lemma_feed_behind(t.opened.rules, c, l, a);
}

/// Steps that are computed together follow each other on the rule's input edge.
proof fn lemma_group_here<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served)
    requires
        s.holds(),
        startup_facts(s, checkpoint_of(s)),
        run_of(s.trace(pins), w),
    ensures
        read_run(s.trace(pins), w).r.step_graph.group == s.links().input_edge,
{
    lemma_projection(s, pins, w);
    lemma_steps_one_run(s, pins, w);
    lemma_steps_weighted(s, pins, w);
    s.lemma_trace_from(pins);
    let t = s.trace(pins);
    let i = s.path.startup().spec_rule_index().0 as int;
    assert(t.opened.rules.contains_key(i) && t.opened.rules[i].links == s.links()) by {
        reveal(trace_from);
        reveal(rule_served);
    }
    reveal(steps_read_loaded_weights);
    reveal(run_of);
    lemma_cut_parts(w.r, t.upto);
}

/// **A right request map gives each request's whole input** (`input_whole`). A step that takes in
/// an input token is no padding: it has the input node, and the padding stage of a checked graph
/// holds no client input.
proof fn lemma_input_whole(w: Served, l: LinksV, q: ReqId)
    requires
        request_map_ok(w, l) && w.m.contains_key(q),
        links_ok(optimized_graph(w.d), l) && admissible_data(w.d.reference_graph, w.d.cert),
    ensures
        input_whole(w, l, w.m[q]),
{
    let (g, d, c) = (optimized_graph(w.d), w.r.step_graph, chain_of(w.r, l, w.m[q]));
    reveal(request_map_ok);
    reveal(request_ok);
    assert(request_ok(w, l, w.m[q]));
    // Its auxiliary inputs stand where its prompt has them, by their bytes.
    reveal(values_ok);
    assert(coral_spec::serving::aux_inputs::aux_input_kinds_apart(l)) by {
        reveal(links_ok);
        reveal(coral_spec::serving::aux_inputs::aux_input_kinds_ok);
    }
    // There is at least one input token, so the first output reads what the last input step does.
    lemma_chain_rises(d, l.input_edge, last_input(w.r, l, w.m[q])->0);
    assert(is_client_leaf(g, l.input_node)) by {
        reveal(links_ok);
        reveal(leaves_covered);
    }
    assert forall|i: int| 0 <= i < c.len() implies input_token_step(w, l, #[trigger] c[i])
        && !is_pad(g, d, c[i]) by {
        assert(input_token_step(w, l, c[i]));
        reveal(input_token_step);
        if is_pad(g, d, c[i]) {
            assert(pad_stage_ok(g, d.steps[c[i].0 as int].stage));
        }
    }
    reveal(input_whole);
}

/// **By the graph of steps no request reads another's values** (`reads_own`), **and each took in
/// its whole input** (`inputs_whole`), of the run up to the last collected record. The request map
/// and the rule's leaves are what the session keeps of its steps (`lemma_session_requests`), and
/// the records' own numbers give the padding (`lemma_records_ok_through`): no trust assumption
/// about devices is asked.
proof fn lemma_own_read<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served, n: int)
    requires
        s.holds(),
        startup_facts(s, checkpoint_of(s)),
        run_of(s.trace(pins), w),
        s.trace(pins).opened.rules.contains_key(n),
        s.trace(pins).upto == last_collected(s),
        table_admitted::<L::Ops, R>(
            read_run(s.trace(pins), w).m,
            request_inputs_by_run(s.submitted(), s.later()),
            s.path.startup().step_rule(),
        ),
    ensures
        reads_own(s.trace(pins), w, n),
        inputs_whole(s.trace(pins), w, n),
        // The map itself, for what a client was told.
        request_map_ok(
            seen_of(read_run(s.trace(pins), w), word_place(s.trace(pins).opened)),
            s.links(),
        ),
{
    let (t, k, v) = (s.trace(pins), last_collected(s), s.path.startup().served());
    let (c, x) = (read_run(t, w), s.path.startup().step_rule());
    let l = R::links(x.words());
    lemma_projection(s, pins, w);
    s.lemma_trace_from(pins);
    assert(s.reads.collected() >= 1 && verified(v.d(), v.pe())) by {
        reveal(ExecutionState::state_holds);
        reveal(numbers_right);
    }
    lemma_session_lines::<P, L, R, F, B, K, W>(s, w, k, checkpoint_of(s));
    lemma_records_ok_through(s.session(), v.pe(), w.d, w.r, k);
    lemma_cut_step_graph_wf(w.d, w.r, k);
    assert(c == cut_served(w, k));
    assert(links_ok(optimized_graph(w.d), l)) by {
        reveal(startup_facts);
        reveal(coral_runtime_execution::session::premises::rule_checked);
    }
    // The run as it is read: a step that took its token on the device stands there like one that
    // the host gave it, so an input chain that goes through such steps reads no output.
    let a = word_place(t.opened);
    let z = seen_of(c, a);
    lemma_place_here(s, pins);
    if l.feed is Some {
        lemma_group_here(s, pins, w);
        lemma_reads_here(s, pins, w);
    }
    lemma_tokens_so_here(s, pins, w);
    lemma_session_requests::<P, L, R, F, B, K, W>(s, w, k, checkpoint_of(s), a);
    assert(pads_alone(optimized_graph(z.d), z.r.step_graph)) by {
        lemma_pads_alone(optimized_graph(c.d), c.r.step_graph);
        if l.feed is Some {
            lemma_graph_read(c, l, a);
        } else {
            lemma_seen_unfed(c.r, a, c.r.emitted);
        }
    }
    reveal(rule_requests_ok);
    lemma_request_dependencies_and_leaves_valid(
        z,
        l,
        rule_place::<L::Ops, R>(x),
        rule_request::<L::Ops, R>(x),
    );
    lemma_one_rule(s, pins, w, n);
    lemma_rule_says::<L::Ops, R>(x);
    assert(t.opened.rules[n] == rule_served::<L::Ops, R>(x, l)) by {
        reveal(trace_from);
    }
    assert(admissible_data(w.d.reference_graph, w.d.cert)) by {
        reveal(ExecutionState::state_holds);
        reveal(leaf_ground);
    }
    assert forall|q: ReqId| #[trigger] z.m.contains_key(q) implies input_whole(z, l, z.m[q]) by {
        lemma_input_whole(z, l, q);
    }
    assert(l == s.links());
    assert(rule_run(t, w, n) == z);
    assert(inputs_whole(t, w, n)) by {
        reveal(inputs_whole);
    }
}

/// **Every unit that is no work of the host runs a contract that the library's kernels declare**,
/// of the trace's own deployment and set. This is verified startup's check (`accepted`). The
/// trust assumptions about the world and about kernels are asked after it.
proof fn lemma_all_declared<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles)
    requires
        s.holds(),
        startup_facts(s, checkpoint_of(s)),
    ensures
        contracts_declared(s.trace(pins).opened.d, s.trace(pins).opened.declared),
{
    let (v, rule) = (s.path.startup().served(), s.path.startup().step_rule());
    assert(accepted::<L, R>(v, rule)) by {
        reveal(startup_facts);
    }
    lemma_accepted_lines::<L, R>(v, rule);
    lemma_contracts_declared::<L>(v.raw());
    s.lemma_trace_from(pins);
    reveal(trace_from);
}

/// **What a session shows of every run that its trace can be.**
pub(super) proof fn lemma_shown<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served)
    requires
        s.holds(),
        startup_facts(s, checkpoint_of(s)),
        run_of(s.trace(pins), w),
    ensures
        shown(s.trace(pins), w),
{
    let (t, h, o, ck) = (s.trace(pins), s.session(), s.path.startup(), checkpoint_of(s));
    let (rule, k) = (o.step_rule(), last_collected(s));
    lemma_projection(s, pins, w);
    s.lemma_trace_from(pins);
    assert(s.reads.collected() >= 1) by {
        reveal(ExecutionState::state_holds);
        reveal(numbers_right);
    }
    theorem_run::<P, L, R, F, B, K, W>(s, w, k);
    lemma_session_lines::<P, L, R, F, B, K, W>(s, w, k, ck);
    assert(t.upto == k && t.world.ran == h.sides.ran() && t.opened.d == w.d && t.opened.sem
        == w.sem) by {
        reveal(trace_from);
        reveal(run_of);
    }
    assert(read_run(t, w) == cut_served(w, k));
    // The run that was read cuts no group.
    assert(step_graph_wf(read_run(t, w).r.step_graph)) by {
        assert(verified(o.served().d(), o.served().pe())) by {
            reveal(ExecutionState::state_holds);
        }
        lemma_records_ok_through(h, o.served().pe(), w.d, w.r, k);
        lemma_cut_step_graph_wf(w.d, w.r, k);
    }
    lemma_all_declared(s, pins);
    assert(execution_assumptions(t, w.r) == ran_physical(h, w.d, w.r)) by {
        reveal(ran_physical);
    }
    reveal(run_serves);
    lemma_table_asked(s, pins, read_run(t, w).m);
    assert forall|n: int|
        #![trigger reads_own(t, w, n)]
        #![trigger inputs_whole(t, w, n)]
        t.opened.rules.contains_key(n) implies reads_own(t, w, n) && inputs_whole(t, w, n) by {
        lemma_own_read(s, pins, w, n);
    }
    let i = o.spec_rule_index().0 as int;
    assert(t.opened.rules.contains_key(i)) by {
        reveal(trace_from);
    }
    lemma_own_read(s, pins, w, i);
    assert forall|q: ReqId| #[trigger]
        t.client_outputs.contains_key(q) implies client_output_valid_in_trace(t, w, q) by {
        lemma_session_output_valid_in_trace(s, pins, w, q);
    }
    lemma_args_shown(s, w, k);
    lemma_whole_table_asked(s, pins, w);
    lemma_own_steps_here(s, pins, w);
    if execution_assumptions(t, w.r) {
        lemma_session_physical::<P, L, R, F, B, K, W>(s, w, k, ck);
        lemma_cut_physical(w.d, w.r, k);
        if kernel_assumption(t, w.r) {
            lemma_session_values_facts::<P, L, R, F, B, K, W>(s, w, k, ck);
            assert(accepted::<L, R>(o.served(), rule)
                && o.spec_opened_plans().spec_checked_checkpoint().checked::<F, L::Codecs>(
                o.served().model(),
                o.served().raw(),
                o.opened_from().load_plan,
                ck.files,
                ck.pins,
            )) by {
                reveal(startup_facts);
            }
            lemma_session_reachable::<L, R, B, K, F>(
                o.served(),
                rule,
                h,
                (o.spec_opened_plans().spec_checked_checkpoint(), o.opened_from().load_plan, ck),
                w,
                k,
            );
            lemma_decided_alike::<P, L, R, F, B, K, W>(s, w, k, ck);
            assert(emitted_decisions_match(t, w)) by {
                reveal(emitted_decisions_match);
                let r = read_run(t, w).r;
                lemma_cut_parts(w.r, k);
                assert forall|e: int, j: int|
                    0 <= e < r.emitted.len() && 0 <= j <= (#[trigger] r.emitted[e]).invocation && j
                        < r.invocations.len() implies #[trigger] invocation_decisions_match(
                    t.opened.sem,
                    t.opened.d,
                    r.invocations[j],
                ) by {
                    assert(r.invocations[j] == w.r.invocations[j]);
                }
            }
        }
    }
    reveal(shown);
}

/// The load's stage is neither of the rule's output stages: it has no output.
pub(super) proof fn lemma_load_apart(d: Deployment, l: LinksV)
    requires
        leaf_ground(d, l),
    ensures
        l.load_stage != l.first_stage && l.load_stage != l.stage,
{
    reveal(leaf_ground);
    reveal(links_ok);
    reveal(stages_ok);
    reveal(weights_loaded);
    reveal(load_stage_ok);
}

/// **The records of the trace and its graph of steps are of one run**, from any run `w` that it can
/// be: the records take the steps in turn.
proof fn lemma_steps_one_run<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served)
    requires
        s.holds(),
        run_of(s.trace(pins), w),
    ensures
        steps_in_graph(s.trace(pins)),
        w.r.invocations.len() == s.trace(pins).submitted_invocations.len(),
{
    let (t, r) = (s.trace(pins), w.r);
    lemma_projection(s, pins, w);
    assert(coral_runtime_execution::session::step_records::steps_in_turn(r)) by {
        assert(s.run_holds(w));
        reveal(ExecutionState::run_holds);
        reveal(outputs_right);
        lemma_stitched_turns(w, s.links(), s.later());
    }
    lemma_same_steps(r);
    assert(r.step_graph == t.step_graph && executions_match_trace(t, r)) by {
        reveal(run_of);
    }
    assert(r.invocations.len() == t.submitted_invocations.len() && forall|k: int|
        0 <= k < t.submitted_invocations.len() ==> (#[trigger] t.submitted_invocations[k]).steps
            == r.invocations[k].steps && t.submitted_invocations[k].names == r.invocations[k].names)
        by {
        reveal(executions_match_trace);
        let b = choose|b: BodyValues|
            r.invocations == #[trigger] written(t.opened.d, t.submitted_invocations, r.trace, b);
        lemma_written_shape(t.opened.d, t.submitted_invocations, r.trace, b);
        assert forall|k: int| 0 <= k < t.submitted_invocations.len() implies (
        #[trigger] t.submitted_invocations[k]).steps == r.invocations[k].steps
            && t.submitted_invocations[k].names == r.invocations[k].names by {
            assert(written(t.opened.d, t.submitted_invocations, r.trace, b)[k].steps
                == t.submitted_invocations[k].steps);
        }
    }
    reveal(steps_in_graph);
    assert forall|k: int, x: StepId|
        0 <= k < t.submitted_invocations.len()
            && #[trigger] t.submitted_invocations[k].steps.contains(x) implies x.0
        < t.step_graph.steps.len() by {
        assert(in_invocation(r, k, x));
    }
    assert forall|k: int, x: StepId|
        0 <= k < t.submitted_invocations.len()
            && #[trigger] t.submitted_invocations[k].steps.contains(
            x,
        ) implies t.submitted_invocations[k].steps.contains(
        t.step_graph.steps[x.0 as int].last,
    ) by {
        assert(in_invocation(r, k, x));
        lemma_record_whole(r, k, x);
    }
    assert forall|k: int, x: ItemKey|
        0 <= k < t.submitted_invocations.len()
            && #[trigger] t.submitted_invocations[k].names.contains_key(
            x,
        ) implies t.submitted_invocations[k].names[x].0 < t.step_graph.steps.len() by {
        lemma_name_ran(r, k, x);
    }
    assert forall|k: int, k2: int, x: StepId|
        0 <= k < t.submitted_invocations.len() && 0 <= k2 < t.submitted_invocations.len()
            && #[trigger] t.submitted_invocations[k].steps.contains(x)
            && #[trigger] t.submitted_invocations[k2].steps.contains(x) implies k == k2 by {
        assert(in_invocation(r, k, x) && in_invocation(r, k2, x));
    }
    assert forall|x: StepId|
        x.0 < t.step_graph.steps.len() && !#[trigger] is_pad(
            optimized_graph(t.opened.d),
            t.step_graph,
            x,
        ) implies exists|k: int|
        0 <= k < t.submitted_invocations.len()
            && #[trigger] t.submitted_invocations[k].steps.contains(x) by {
        assert(step_has_invocation(r, x));
        let k = choose|k: int| #[trigger] in_invocation(r, k, x);
        assert(t.submitted_invocations[k].steps.contains(x));
    }
}

/// **Each request of the whole table was asked**, also one that began after the last collected
/// record, from any run `w` that the trace can be: the emitter admitted each of them.
proof fn lemma_whole_table_asked<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served)
    requires
        s.holds(),
        run_of(s.trace(pins), w),
    ensures
        table_asked(s.trace(pins), s.trace(pins).table),
{
    lemma_projection(s, pins, w);
    assert(s.reads.collected() >= 1) by {
        reveal(ExecutionState::state_holds);
        reveal(numbers_right);
    }
    lemma_table_right::<P, L, R, F, B, K, W>(s, w, last_collected(s));
    lemma_table_asked(s, pins, w.m);
    assert(w.m == s.trace(pins).table) by {
        reveal(run_of);
    }
}

/// **Each step of the trace that gave an output is a table request's own**, from any run `w` that
/// it can be: the table has each request whose first output step ran (`table_whole`), the lineage
/// has a request for each step, and verified startup refused a rule whose output stages are not its
/// own.
proof fn lemma_steps_traced<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served)
    requires
        s.holds(),
        startup_facts(s, checkpoint_of(s)),
        run_of(s.trace(pins), w),
        table_asked(s.trace(pins), s.trace(pins).table),
    ensures
        outputs_owned(s.trace(pins)),
{
    let (t, l, st) = (s.trace(pins), s.links(), s.handle.steps());
    lemma_projection(s, pins, w);
    s.lemma_trace_from(pins);
    lemma_links_are(s);
    assert(st.inv() && leaf_ground(s.path.startup().served().d(), l)) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
        s.handle.lemma_steps();
    }
    lemma_load_apart(s.path.startup().served().d(), l);
    assert(stages_apart(l)) by {
        reveal(startup_facts);
    }
    assert(table_whole(w, l, st.requests()) && w.r.step_graph.steps.is_prefix_of(
        st.step_graph().steps,
    ) && coral_runtime_execution::session::request_table::table_right(w, l, st.requests())) by {
        assert(s.run_holds(w));
        reveal(ExecutionState::run_holds);
        reveal(requests_right);
        reveal(steps_right);
    }
    assert(w.r.step_graph == t.step_graph && w.m == t.table) by {
        reveal(run_of);
    }
    assert(forall|k: int| #[trigger]
        t.opened.rules.contains_key(k) ==> t.opened.rules[k].links == l) by {
        reveal(trace_from);
        lemma_rule_says::<L::Ops, R>(s.path.startup().step_rule());
    }
    reveal(outputs_owned);
    assert forall|k: int, x: StepId|
        t.opened.rules.contains_key(k) && x.0 < t.step_graph.steps.len()
            && #[trigger] at_output_stage(t, t.opened.rules[k].links, x) implies exists|q: ReqId|
     #[trigger]
        t.table.contains_key(q) && t.table[q].first_out <= x.0 && t.table[q].own.contains(x) && {
            let y = t.opened.rules[t.table[q].input.rule.0 as int].links;
            t.step_graph.steps[x.0 as int].stage == y.first_stage
                || t.step_graph.steps[x.0 as int].stage == y.stage
        } by {
        let q = lemma_output_owned(st, w, l, x);
        assert(t.table.contains_key(q) && t.table[q].own.contains(x) && t.table[q].first_out
            <= x.0);
        assert(t.opened.rules.contains_key(t.table[q].input.rule.0 as int)) by {
            reveal(table_asked);
        }
    }
}

/// **Every step of the trace reads the weights that the load made, and the last record read is one
/// of its records**, from any run `w` that it can be: the lineage links each step to the load step,
/// the open collects the load's record, and every rule has the session's links.
proof fn lemma_steps_weighted<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served)
    requires
        s.holds(),
        startup_facts(s, checkpoint_of(s)),
        run_of(s.trace(pins), w),
        w.r.invocations.len() == s.trace(pins).submitted_invocations.len(),
    ensures
        steps_read_loaded_weights(s.trace(pins)),
{
    let (t, l, st, k) = (s.trace(pins), s.links(), s.handle.steps(), last_collected(s));
    lemma_projection(s, pins, w);
    s.lemma_trace_from(pins);
    lemma_links_are(s);
    assert(st.inv()) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
        s.handle.lemma_steps();
    }
    assert(s.run_holds(w));
    assert(w.r.step_graph.steps.is_prefix_of(st.step_graph().steps)) by {
        reveal(ExecutionState::run_holds);
        reveal(requests_right);
        reveal(steps_right);
    }
    // They end where a group ends.
    assert(w.r.step_graph.group == st.step_graph().group && st.no_group_crosses(
        w.r.step_graph.steps.len(),
    )) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
        reveal(ExecutionState::is_run);
    }
    assert(s.reads.collected() >= 1) by {
        reveal(ExecutionState::state_holds);
        reveal(numbers_right);
    }
    lemma_session_lines::<P, L, R, F, B, K, W>(s, w, k, checkpoint_of(s));
    assert(t.upto == k) by {
        reveal(trace_from);
    }
    // There is a record, so there is the load's step.
    assert(w.r.step_graph.steps.len() > 0) by {
        reveal(ExecutionState::run_holds);
        reveal(sources_right);
        lemma_starts_loaded(w.r, l, s.path.view().load);
    }
    // The steps that ran end where a group ends.
    assert(w.r.step_graph.group == st.step_graph().group && st.no_group_crosses(
        w.r.step_graph.steps.len(),
    )) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
        reveal(ExecutionState::is_run);
    }
    lemma_steps_loaded(st, w, l);
    assert(w.r.step_graph == t.step_graph) by {
        reveal(run_of);
    }
    assert(forall|n: int| #[trigger]
        t.opened.rules.contains_key(n) ==> t.opened.rules[n].links == l) by {
        reveal(trace_from);
        lemma_rule_says::<L::Ops, R>(s.path.startup().step_rule());
    }
    reveal(steps_read_loaded_weights);
}

/// **The arguments of every record are right**, whatever the devices and the host did: what the
/// submission rules rest on comes from the session's state alone.
proof fn lemma_args_shown<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat)
    requires
        read_at(s, w, k),
        startup_facts(s, checkpoint_of(s)),
    ensures
        invocations_args_ok(w.d, w.r),
{
    let (h, pe, ck) = (s.session(), s.path.startup().served().pe(), checkpoint_of(s));
    lemma_session_lines::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_staging_slots_kept::<P, L, R, F, B, K, W>(s, w, k);
    lemma_submitted_launches_match_plans::<P, L, R, F, B, K, W>(s, w, k);
    lemma_session_reads_waited::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_path_lines::<P, L, R, F, B, K, W>(s, w, k);
    s.path.lemma_view_opened();
    assert(plans_accepted(h.opened.1.raw, pe)) by {
        reveal(startup_facts);
    }
    lemma_session_args(h, pe, w.d, w.r, k);
}

/// **No step of the trace is two requests' own, and no value came back twice**, from any run `w`
/// that it can be. A request's own steps are read off the steps' lines, and a line names one
/// request. Each step that gives an output is noted with its one place among those written down.
proof fn lemma_steps_apart<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served)
    requires
        s.holds(),
        run_of(s.trace(pins), w),
    ensures
        owned_once(s.trace(pins).table),
        resumption_ids_unique_and_fresh(s.trace(pins)),
        emitted_once(s.trace(pins).emitted),
{
    let (t, l, st) = (s.trace(pins), s.links(), s.handle.steps());
    lemma_projection(s, pins, w);
    assert(s.run_holds(w));
    assert(resumption_ids_unique_and_fresh(t)) by {
        s.lemma_trace_from(pins);
        reveal(trace_from);
        let a = s.later();
        assert(later_right(w, l, a)) by {
            reveal(ExecutionState::run_holds);
        }
        assert(runs_right(
            s.runs,
            s.handle.outputs().client_by_later_run(),
            may_resume(l),
            s.submitted(),
            s.delivery.emitter().next_id(),
        )) by {
            reveal(ExecutionState::state_holds);
        }
        reveal(later_right);
        reveal(runs_right);
        assert forall|p: ReqId, k: int, q: ReqId| #[trigger] later_run(t, p, k, q) implies 0 <= k
            < later_of(a, p).len() && later_of(a, p)[k].run == q by {}
        reveal(resumption_ids_unique_and_fresh);
    }
    lemma_links_are(s);
    assert(coral_runtime_execution::session::request_table::table_right(w, l, st.requests())) by {
        reveal(ExecutionState::run_holds);
        reveal(requests_right);
        reveal(steps_right);
    }
    lemma_owned_once(w, l, st.requests());
    assert(readouts_holds(s.reads)) by {
        reveal(ExecutionState::state_holds);
    }
    assert(w.r.emitted == s.reads.emitted()) by {
        reveal(ExecutionState::is_run);
    }
    assert(emitted_once(w.r.emitted)) by {
        lemma_written_once(s.reads);
        reveal(emitted_once);
    }
    assert(w.m == t.table && w.r.emitted == t.emitted) by {
        reveal(run_of);
    }
}

/// What the operators and the number formats of the trace mean is what verified startup's own
/// tables say.
pub(super) proof fn lemma_meanings_opened<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles)
    requires
        s.holds(),
        startup_facts(s, checkpoint_of(s)),
    ensures
        s.trace(pins).opened.d == s.path.startup().served().d(),
        s.trace(pins).opened.sem == sem_of(s.path.startup().served().pe()),
{
    let w0 = lemma_trace_runs(s, pins, arbitrary());
    lemma_projection(s, pins, w0);
    assert(s.reads.collected() >= 1) by {
        reveal(ExecutionState::state_holds);
        reveal(numbers_right);
    }
    theorem_run::<P, L, R, F, B, K, W>(s, w0, last_collected(s));
    s.lemma_trace_from(pins);
    assert(s.trace(pins).opened.d == s.path.startup().served().d() && s.trace(pins).opened.sem
        == sem_of(s.path.startup().served().pe())) by {
        reveal(trace_from);
        reveal(run_of);
    }
}

/// **The release claim, of a session's trace, and the same by every measure of an acceptable
/// result**: the core's two theorems, from what the session shows of every run. The GPUs' group
/// (`world.device_handles`, `world.joins`) and the reference link stand in the claim beside
/// `shown`. `pins` is any: nothing here ties it to the files that the session was opened from.
pub(in crate::execution_state) proof fn theorem_claim<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles)
    requires
        s.holds(),
        startup_facts(s, checkpoint_of(s)),
    ensures
        release_claim(s.trace(pins)) && claimed_by_any(s.trace(pins)),
        serves_checkpoint::<F, L::Codecs>(
            s.trace(pins).opened.d,
            s.trace(pins).opened.weights,
            checkpoint_of(s),
        ),
{
    let (t, v, k) = (s.trace(pins), s.path.startup().served(), last_collected(s));
    let pe = v.pe();
    let w0 = lemma_trace_runs(s, pins, arbitrary());
    assert forall|w: Served| #[trigger] run_of(t, w) implies shown(t, w) by {
        lemma_shown(s, pins, w);
    }
    lemma_projection(s, pins, w0);
    lemma_steps_one_run(s, pins, w0);
    lemma_whole_table_asked(s, pins, w0);
    lemma_steps_traced(s, pins, w0);
    lemma_steps_apart(s, pins, w0);
    lemma_steps_weighted(s, pins, w0);
    super::rows_shown::lemma_rows_one_run(s, pins, w0);
    assert(s.reads.collected() >= 1) by {
        reveal(ExecutionState::state_holds);
        reveal(numbers_right);
    }
    theorem_run::<P, L, R, F, B, K, W>(s, w0, k);
    assert(verified(v.d(), pe)) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_startup_env(pe);
    s.lemma_trace_from(pins);
    assert(t.opened.d == v.d() && t.opened.sem == sem_of(pe) && w0.d == v.d()
        && t.world.device_handles == gpu_ids_of(s.path.view().sides.devices()) && t.world.joins
        == joins_of(s.path.view().sides.devices())) by {
        reveal(trace_from);
        reveal(run_of);
    }
    assert(handles_cover_collectives(t.opened.d, t.world.device_handles, t.world.joins)
        && rewrites_keep_reference(t.opened.sem.policy, t.opened.d.reference_graph, t.opened.d.cert)
        && reference_names_full(t.opened.sem.policy, t.opened.d.reference_graph, t.opened.d.cert))
        by {
        reveal(run_serves);
        lemma_joined_groups(v.d(), s.path.view().sides.devices(), s.path.view().comms);
    }
    assert(device_handles_distinct(t.world.device_handles)) by {
        assert(coral_runtime_execution::session::path::groups::path_state(s.path.view(), v.d())
            && v.raw().den() == v.d()) by {
            reveal(ExecutionState::state_holds);
        }
        lemma_state(s.path.view(), v.d());
        lemma_rows_once(s.path.view().sides, v.d(), v.raw());
    }
    assert(serves_checkpoint::<F, L::Codecs>(t.opened.d, t.opened.weights, checkpoint_of(s))) by {
        reveal(run_serves);
        assert(w0.r.weights == t.opened.weights && w0.d == t.opened.d) by {
            reveal(run_of);
        }
    }
    lemma_all_declared(s, pins);
    lemma_place_here(s, pins);
    lemma_join_right_here(s, pins);
    assert forall|w: Served| #[trigger]
        run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(
            t,
            w.r,
        ) implies feed_facts(t.opened.sem, t.opened.d, read_run(t, w).r, word_place(t.opened)) by {
        assert(shown(t, w));
        reveal(shown);
        lemma_group_here(s, pins, w);
        lemma_feed_facts_here(s, pins, w);
    }
    theorem_release(t, pe);
    theorem_release_any(t, pe);
}

} // verus!
