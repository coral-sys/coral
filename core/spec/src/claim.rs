//! **The parts of the release claim, each under one name.** `release_claim` and `run_serves` say
//! what is claimed of a served session and of one run of it, and `shown` what an engine proves for
//! it; all three are written with the groups here. A group is nothing but its conjuncts.
//!
//! What a client has of its answer is no part of that claim alone: it takes besides that the decode
//! rules fit the graph (`graph_fits`), which verified startup shows (`theorem_served`,
//! coral-runtime-serving).
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use crate::model::eval::{OperatorSemantics, Sem};
#[cfg(verus_keep_ghost)]
use crate::optimization::preservation::{reference_names_full, rewrites_keep_reference};
#[cfg(verus_keep_ghost)]
use crate::model::graph::{OperatorGraph, step_graph_wf};
#[cfg(verus_keep_ghost)]
use crate::optimization::rewrite::RewriteCert;
#[cfg(verus_keep_ghost)]
use crate::execution::communicators::handles_cover_collectives;
#[cfg(verus_keep_ghost)]
use crate::execution::session::{
    SessionTrace, calls_joined, calls_ok, emitted_once, outputs_owned, owned_once,
    computed_items_listed, device_handles_distinct, invocations_sent_and_emissions_read_back,
    steps_in_graph, steps_read_loaded_weights,
};
#[cfg(verus_keep_ghost)]
use crate::serving::session::{
    fed_by_own_steps, fed_tokens_join, one_word_place, read_run, resumption_ids_unique_and_fresh,
    serve_holds_as_read, table_asked,
};
#[cfg(verus_keep_ghost)]
use crate::serving::request::Served;
#[cfg(verus_keep_ghost)]
use crate::execution::run::{
    Run, device_trace_ok, int_carry_ok, ops_in_events, unordered_invocations_disjoint, run_wf,
    startup_ints_ok, invocations_args_ok,
};
#[cfg(verus_keep_ghost)]
use crate::execution::run::calls_ran::calls_ran;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::serve_holds::serve_holds;
#[cfg(verus_keep_ghost)]
use crate::execution::decisions::emitted_decisions_match;
#[cfg(verus_keep_ghost)]
use crate::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use crate::execution::run::{contracts_declared, physical_safety_holds, reachable};
#[cfg(verus_keep_ghost)]
use crate::serving::session::{client_output_valid_in_trace, inputs_whole, reads_own};
#[cfg(verus_keep_ghost)]
use crate::execution::session::{execution_assumptions, kernel_assumption, run_of};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The optimization
/// **The certified rewrites keep the exact values of the reference, and the reference names each of
/// them**, however the model's open choices fall. It speaks of exact arithmetic: a number that a
/// kernel rounded is not said to be equal to anything.
pub open spec fn rewrites_preserve_exact_reference(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
) -> bool {
    &&& rewrites_keep_reference(p, g1, cert) && reference_names_full(p, g1, cert)
}

// ---------------------------------------------------------------- One run
/// **The optimized graph explains the run where nothing faulted or missed** (`serve_holds`), and
/// each call ran in its role: a miss is a declared kernel's, never the server's own (`calls_ran`).
/// A value that was computed from a fault or a miss is not said to be right.
pub open spec fn optimized_graph_explains_run(sem: Sem, d: Deployment, r: Run) -> bool {
    &&& serve_holds(sem, d, r) && calls_ran(sem, d, r)
}

/// What the GPUs were given, and what came back of the invocations that were read: each call on a
/// GPU's log is a launch of the plan, sent once; the run that was read cuts no group of steps; its
/// invocations were sent whole and each value came back from its own, in an item of its own; and
/// the arguments of every invocation are in their ranges and apart, also of one that nobody read
/// yet. It does not say what a GPU did.
pub open spec fn submitted_work_follows_plans(t: SessionTrace, w: Served) -> bool {
    let c = read_run(t, w);
    &&& calls_ok(t.opened.d, w.r)
    &&& step_graph_wf(c.r.step_graph)
    &&& invocations_sent_and_emissions_read_back(t.opened.d, w.r, t.world.ran, t.upto)
        && invocations_args_ok(t.opened.d, w.r)
}

/// What an engine shows of the run up to the last read invocation (`t.upto`), so that it was
/// physically safe up to there.
pub open spec fn physical_safety_obligations(d: Deployment, r: Run) -> bool {
    &&& run_wf(d, r) && device_trace_ok(d, r) && ops_in_events(d, r)
    &&& startup_ints_ok(d, r) && invocations_args_ok(d, r)
    &&& int_carry_ok(d, r) && unordered_invocations_disjoint(d, r)
}

// ---------------------------------------------------------------- The whole trace
/// **What the trace says of its own steps, items, requests and outputs**: its invocations and its
/// graph of steps are of one run; each output step belongs to one request that a client asked for,
/// or to a later run of one that was, and a later run is of one request alone; no value came back
/// twice; and by the graph every step after the load reads the weights that the load made. It holds
/// or fails by the trace alone, whatever the devices did: that a GPU read those weights is assumed
/// elsewhere, and not said here.
pub open spec fn session_trace_consistent(t: SessionTrace) -> bool {
    &&& steps_in_graph(t) && computed_items_listed(t) && steps_read_loaded_weights(t)
    &&& outputs_owned(t) && owned_once(t.table) && emitted_once(t.emitted)
    &&& table_asked(t, t.table) && resumption_ids_unique_and_fresh(t)
}

/// The communicators are whole groups of distinct devices, and each collective went to a GPU that
/// joined its communicator. The last is proved of the logs (`lemma_calls_joined`, coral-theorems),
/// so no theorem asks for this group: each asks for the first two.
pub open spec fn collectives_on_whole_joined_groups(t: SessionTrace) -> bool {
    &&& handles_cover_collectives(t.opened.d, t.world.device_handles, t.world.joins)
        && device_handles_distinct(t.world.device_handles) && calls_joined(t.opened.d, t.world)
}

/// **What is claimed of one run that the trace can be.**
#[verifier::opaque]
pub open spec fn run_serves(t: SessionTrace, w: Served) -> bool {
    let (d, c) = (t.opened.d, read_run(t, w));
    // From the assumptions about devices and host: physical safety, up to the last read invocation
    // (`t.upto`).
    &&& execution_assumptions(t, w.r) ==> physical_safety_holds(
        d,
        c.r,
    )
    // With the assumption about kernels, up to the same invocation: the graph that the server runs,
    // a rewrite of the reference model, explains the values under the allowed rounding, but where
    // they were computed from a fault or a miss; and a miss is a declared kernel's, never the
    // server's own. That in exact arithmetic the two graphs have the same values is
    // `release_claim`'s to say.
    &&& execution_assumptions(t, w.r) && kernel_assumption(t, w.r) ==> optimized_graph_explains_run(
        t.opened.sem,
        d,
        c.r,
    ) && serve_holds_as_read(
        t,
        w,
    )
    // With the same assumptions, up to the same invocation: no output is emitted after devices made
    // one decision differently. By the line above alone it would depend on a miss, and nothing
    // would be said of it.
    &&& execution_assumptions(t, w.r) && kernel_assumption(t, w.r) ==> emitted_decisions_match(
        t,
        w,
    )
    // On no condition, for it is what our invocations hold. That a device did what it was given,
    // and so read what the graph names, is what the assumptions above say. Requests are isolated in
    // the graph: by the graph of steps none reads another's values, but for the steps of a common
    // beginning in its input chain and those that hold an auxiliary input of the same value.
    &&& forall|k: int|
        t.opened.rules.contains_key(k) ==> #[trigger] reads_own(
            t,
            w,
            k,
        )
    // A step takes its token on the device only from the step before it, of its own request. Three
    // lines beside this one (`reads_own`, `client_output_valid_in_trace`, `inputs_whole`) read the
    // run without the edge that such a token went over, once the host has read it (`seen_read`), so
    // they do not see whose it was.
    &&& fed_by_own_steps(
        t,
        w,
    )
    // Responses are delivered by the rule: each client got tokens of its own request, in order, cut
    // as its rule says. Nothing of their values.
    &&& forall|q: ReqId| #[trigger]
        t.client_outputs.contains_key(q) ==> client_output_valid_in_trace(
            t,
            w,
            q,
        )
    // The inputs of requests are complete: each request took in its whole input, by the graph. That
    // a GPU computed those steps is not said.
    &&& forall|k: int|
        t.opened.rules.contains_key(k) ==> #[trigger] inputs_whole(
            t,
            w,
            k,
        )
    // The requests of this run are what clients asked, each by a rule that admits it.
    &&& table_asked(
        t,
        c.m,
    )
    // The submitted work follows the plans: what the GPUs were given, and what came back of the
    // invocations that were read.
    &&& submitted_work_follows_plans(t, w)
}

/// Holds when some run is compatible with the trace and every compatible run satisfies
/// `run_serves`: the guarantees for request inputs, token emission and submitted calls on no
/// condition, physical safety under the execution assumptions, and the value claim under these and
/// the kernel assumption. Safety and values are claimed up to the last read invocation (`t.upto`),
/// and so is that no output is emitted after devices made one decision differently
/// (`emitted_decisions_match`).
///
/// It also asks of the trace: the step graph and invocations describe one run, with every compute
/// item listed. Each output step belongs to one table request that was asked for or is a later run
/// of one that was. Steps and later runs have unique owners, each output value is emitted at most
/// once, and steps read the loaded weights. Communicator membership covers whole groups, with a
/// distinct device at each rank. A GPU receives only collectives on communicators it joined. In
/// exact arithmetic the optimized graph, a certified rewrite of the reference model's graph, has
/// the same values. Each unit of an execution plan runs a contract of the set `declared`, which
/// verified startup fills with the declared kernels' and the checked copies', or all its launches
/// are a host's.
///
/// Of a server whose steps take a token on the device it says two things more: all its rules take
/// it at one place (`one_word_place`), and such a token and the same one from the host give one
/// value there (`fed_tokens_join`). Neither is a condition on a caller: the session proves both.
#[verifier::opaque]
pub open spec fn release_claim(t: SessionTrace) -> bool {
    &&& exists|w: Served| #[trigger] run_of(t, w)
    &&& forall|w: Served| #[trigger] run_of(t, w) ==> run_serves(t, w)
    &&& rewrites_preserve_exact_reference(
        t.opened.sem.policy,
        t.opened.d.reference_graph,
        t.opened.d.cert,
    )
    &&& contracts_declared(t.opened.d, t.opened.declared)
    &&& one_word_place(
        t.opened,
    )
    // A token that a step took on the device and the same token from its leaf give one value.
    &&& fed_tokens_join(t.opened)
    &&& session_trace_consistent(t)
    &&& collectives_on_whole_joined_groups(t)
}

// ---------------------------------------------------------------- What an engine shows for it
/// What an engine shows of one run that its trace can be: the premises of physical safety from the
/// assumptions about devices and host, those of serving with the assumption about kernels, that no
/// output was emitted after devices decided differently, and on no condition that each request
/// reads its own values, whose tokens were emitted and what was sent.
#[verifier::opaque]
pub open spec fn shown(t: SessionTrace, w: Served) -> bool {
    let (d, c) = (t.opened.d, read_run(t, w));
    // For physical safety, from the assumptions about devices and host.
    &&& execution_assumptions(t, w.r) ==> physical_safety_obligations(
        d,
        c.r,
    )
    // For the values, with the assumption about kernels.
    &&& execution_assumptions(t, w.r) && kernel_assumption(t, w.r) ==> reachable(
        t.opened.sem,
        d,
        c.r,
    ) && emitted_decisions_match(
        t,
        w,
    )
    // On no condition, word for word as `run_serves` says it. Requests are isolated in the graph.
    &&& forall|k: int|
        t.opened.rules.contains_key(k) ==> #[trigger] reads_own(
            t,
            w,
            k,
        )
    // A step takes its token on the device only from the step before it, of its own request.
    &&& fed_by_own_steps(t, w)
    // Responses are delivered by the rule.
    &&& forall|q: ReqId| #[trigger]
        t.client_outputs.contains_key(q) ==> client_output_valid_in_trace(
            t,
            w,
            q,
        )
    // The inputs of requests are complete.
    &&& forall|k: int|
        t.opened.rules.contains_key(k) ==> #[trigger] inputs_whole(
            t,
            w,
            k,
        )
    // The requests are what clients asked.
    &&& table_asked(t, c.m)
    // The submitted work follows the plans.
    &&& submitted_work_follows_plans(t, w)
}

} // verus!
