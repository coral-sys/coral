//! The cut run: a run observed while a later invocation is still under way, cut to its invocations
//! `0..=k`, meets the premises of `theorem_physical_safety` and `theorem_serve`, which speak of
//! finished runs. The cut keeps the invocations `0..=k` as they are, the steps below the first step
//! of a later invocation, the trace ops of those invocations (their memories replayed from the kept
//! ops alone), and each device's log up to its first entry about a later invocation, each kept
//! entry's waits and tokens about later invocations dropped.
//!
//! What the unfinished run meets is one premise, `unfinished_physical`; `lemma_cut_physical` gives
//! `theorem_physical_safety`'s premises of the cut from it. For the serving theorems the premise is
//! `unfinished_serving` (`unfinished_physical` and the serving assumptions and duties of the run);
//! `lemma_cut_serving` gives `reachable` of the cut from it. The proof's parts, one file each:
//! `trace` (the kept ops consult the same bytes; the cut trace and invocations replay), `event`
//! (the kept ops keep their contracts), `logs` (the cut logs against `r`'s: entries, waits, fences,
//! tokens), `prefix_a`, `prefix_b`, `prefix_c` (the submitter's rules, in three parts), `records`
//! (`invocations_ok` of the cut), `device_assumptions` (the device assumptions: logged calls,
//! device order, true tokens), `steps` (the premises that read only the invocations), `owner`
//! (ownership, and every invocation of the cut complete), `serving_a` (the serving assumptions),
//! `serving_b` (the serving duties).
//!
//! What this does not show: that a run under way is safe. `unfinished_physical` takes
//! `unordered_invocations_disjoint` of the whole run, the invocation under way included, and
//! `lemma_ownership_live` is what gives it. From what is assumed of the devices the engine shows
//! both premises of a session's run (`lemma_cut_ready` in `runtime/session`). The small run with a
//! half-submitted invocation in `tests/skeleton` (`unfinished_run`) meets `unfinished_physical`
//! too, but there `unordered_invocations_disjoint`, `int_carry_ok_through`, `startup_ints_ok` and
//! `completion_reports_truthful` hold because they have nothing to say.
//!
//! The integer carry, the engine-built units' contracts, ingress and runtime duties are asked of
//! invocations `0..=k` only (`int_carry_ok_through`, `host_built_ok_through`, `ingress_ok_through`,
//! `engine_protocol_ok_through`): nothing fixes the memories of an invocation under way, and the
//! cut drops it. The arguments, ownership and the host-built ops' events are asked of the whole
//! run.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
mod event;
mod finished_ops;
mod logs;
mod owner;
mod prefix_a;
mod prefix_b;
mod prefix_c;
mod records;
mod device_assumptions;
mod serving_a;
mod serving_b;
mod steps;
mod trace;

use coral_spec::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use crate::optimization::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
#[cfg(verus_keep_ghost)]
use crate::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
pub use event::lemma_ints_back;
#[cfg(verus_keep_ghost)]
pub use finished_ops::{lemma_finished_loads, lemma_finished_ordered};
#[cfg(verus_keep_ghost)]
pub use prefix_a::{entry_right, lemma_entries_right};
use vstd::prelude::*;

verus! {

/// **Engine ingress for invocations `0..=k`, from its two halves** (`lemma_engine_ingress`
/// bounded): the pinned and padding leaves (nodes that are no input node) and the words the engine
/// fed back into input nodes.
pub proof fn lemma_engine_ingress_upto(cx: CodecEnv, d: Deployment, r: Run, k: nat)
    requires
        leaf_ingress_ok_through(
            cx,
            d,
            r,
            |n: GraphNodeId| !input_node(d, n),
            |id: ValueId| !input_node(d, id.node),
            k,
        ),
        leaf_ingress_ok_through(
            cx,
            d,
            r,
            |n: GraphNodeId| input_node(d, n),
            |id: ValueId| input_node(d, id.node) && r.engine_fed.contains(id),
            k,
        ),
    ensures
        leaf_ingress_ok_through(
            cx,
            d,
            r,
            |n: GraphNodeId| true,
            |id: ValueId| !client_value(d, r, id),
            k,
        ),
{
    reveal(leaf_ingress_ok_through);
    let env = leaf_env(d, r);
    let w = |id: ValueId| !input_node(d, id.node);
    let f = |id: ValueId| input_node(d, id.node) && r.engine_fed.contains(id);
    let e = |id: ValueId| !client_value(d, r, id);
    assert forall|id: ValueId| #[trigger] env.contains_key(id) && e(id) implies ok_value(
        env[id],
    ).len() == (optimized_graph(d).lens)(id) by {
        assert(w(id) || f(id));
    }
    assert forall|k2: int, x: int|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= x < entry_of(d, r, k2).len()
            && is_ingress_assert(d, #[trigger] entry_of(d, r, k2)[x]) && arrives(
            d,
            r,
            k2,
            entry_of(d, r, k2)[x],
        ) implies holds_for(
        cx,
        invocation_entry(#[trigger] r.invocations[k2]),
        r.invocations[k2].args,
        r.invocations[k2].names,
        entry_of(d, r, k2)[x],
        env,
        e,
    ) by {
        let st = r.invocations[k2];
        let a = entry_of(d, r, k2)[x];
        let g = if input_node(d, assert_node(a)) {
            f
        } else {
            w
        };
        assert(holds_for(cx, invocation_entry(st), st.args, st.names, a, env, g));
        assert forall|id: ValueId| id.node == assert_node(a) && #[trigger] e(id) implies g(id) by {}
        lemma_holds_widen(cx, invocation_entry(st), st.args, st.names, a, env, g, e);
    }
}

/// The whole-run duties give their forms for invocations `0..=k`.
pub proof fn lemma_whole_upto(sem: Sem, d: Deployment, r: Run, k: nat)
    ensures
        int_carry_ok(d, r) ==> int_carry_ok_through(d, r, k),
        host_built_ok(sem, d, r) ==> host_built_ok_through(sem, d, r, k),
        ingress_ok(sem.codecs, d, r) ==> ingress_ok_through(sem.codecs, d, r, k),
        runtime_ok(sem.codecs, d, r) ==> engine_protocol_ok_through(sem.codecs, d, r, k),
{
    reveal(int_carry_ok_through);
    reveal(host_built_ok_through);
    reveal(leaf_ingress_ok_through);
    reveal(engine_protocol_ok_through);
}

// ---------------------------------------------------------------- Opening the definitions
/// The cut's fields.
pub proof fn lemma_cut_parts(r: Run, k: nat)
    ensures
        cut(r, k).step_graph == (StepGraph {
            steps: r.step_graph.steps.take(invocations_floor(r, k + 1) as int),
            group: r.step_graph.group,
        }),
        cut(r, k).invocations == r.invocations.take((k + 1) as int),
        cut(r, k).ingress == r.ingress,
        cut(r, k).weights == r.weights,
        cut(r, k).engine_fed == r.engine_fed,
        cut(r, k).emitted == cut_emitted(r, k),
        cut(r, k).trace == cut_device_trace(r, k),
        cut(r, k).logs == cut_logs(r, k),
        cut(r, k).sid == r.sid,
        cut(r, k).captured == r.captured,
        cut(r, k).given == r.given,
{
    reveal(cut);
}

/// `steps_floor(ss, cap)` is at most `cap` and every step id in `ss`, and is `cap` or one of them.
pub proof fn lemma_steps_floor(ss: Seq<StepId>, cap: nat)
    ensures
        steps_floor(ss, cap) <= cap,
        forall|j: int| 0 <= j < ss.len() ==> steps_floor(ss, cap) <= (#[trigger] ss[j]).0,
        steps_floor(ss, cap) == cap || exists|j: int|
            0 <= j < ss.len() && (#[trigger] ss[j]).0 == steps_floor(ss, cap),
    decreases ss.len(),
{
    reveal(steps_floor);
    if ss.len() > 0 {
        let a = ss.drop_last();
        lemma_steps_floor(a, cap);
        assert forall|j: int| 0 <= j < ss.len() implies steps_floor(ss, cap) <= (
        #[trigger] ss[j]).0 by {
            if j < a.len() {
                assert(ss[j] == a[j]);
            }
        }
        if steps_floor(ss, cap) != cap {
            if ss.last().0 < steps_floor(a, cap) {
                assert(ss[ss.len() - 1] == ss.last());
            } else {
                let j = choose|j: int|
                    0 <= j < a.len() && (#[trigger] a[j]).0 == steps_floor(a, cap);
                assert(ss[j] == a[j]);
            }
        }
    }
}

/// **The cut step graph's length**: at most the step graph's; at most every step an invocation from
/// `j` on runs; and the step graph's length or one of those steps.
pub proof fn lemma_invocations_floor(r: Run, j: nat)
    ensures
        invocations_floor(r, j) <= r.step_graph.steps.len(),
        forall|k2: int, i: int|
            j <= k2 < r.invocations.len() && 0 <= i < r.invocations[k2].steps.len()
                ==> invocations_floor(r, j) <= (#[trigger] r.invocations[k2].steps[i]).0,
        invocations_floor(r, j) == r.step_graph.steps.len() || exists|k2: int, i: int|
            j <= k2 < r.invocations.len() && 0 <= i < r.invocations[k2].steps.len() && (
            #[trigger] r.invocations[k2].steps[i]).0 == invocations_floor(r, j),
    decreases r.invocations.len() - j,
{
    reveal(invocations_floor);
    if j < r.invocations.len() {
        let f = invocations_floor(r, j + 1);
        lemma_invocations_floor(r, j + 1);
        let ss = r.invocations[j as int].steps;
        lemma_steps_floor(ss, f);
        assert forall|k2: int, i: int|
            j <= k2 < r.invocations.len() && 0 <= i
                < r.invocations[k2].steps.len() implies invocations_floor(r, j) <= (
        #[trigger] r.invocations[k2].steps[i]).0 by {
            if k2 == j {
                assert(ss[i] == r.invocations[k2].steps[i]);
            }
        }
        if invocations_floor(r, j) != r.step_graph.steps.len() && invocations_floor(r, j) != f {
            let i = choose|i: int| 0 <= i < ss.len() && (#[trigger] ss[i]).0 == steps_floor(ss, f);
            assert(r.invocations[j as int].steps[i] == ss[i]);
        }
    }
}

/// **It goes by the invocations' own lists and by how many steps there are**, whatever stands
/// before a step.
pub proof fn lemma_floor_same(r: Run, r2: Run, j: nat)
    requires
        r.invocations == r2.invocations && r.step_graph.steps.len() == r2.step_graph.steps.len(),
    ensures
        invocations_floor(r, j) == invocations_floor(r2, j),
    decreases r.invocations.len() - j,
{
    reveal(invocations_floor);
    if j < r.invocations.len() {
        lemma_floor_same(r, r2, j + 1);
    }
}

/// The length of the kept prefix of a log: every entry in the prefix names only invocations
/// `0..=k`, and the entry right after it (if any) names a later one.
pub proof fn lemma_kept_lead(log: SubmitLog, k: nat, n: nat)
    requires
        n <= log.len(),
    ensures
        kept_lead(log, k, n) <= n,
        forall|j: int| 0 <= j < kept_lead(log, k, n) ==> entry_kept(#[trigger] log[j], k),
        kept_lead(log, k, n) < n ==> !entry_kept(log[kept_lead(log, k, n) as int], k),
    decreases n,
{
    reveal(kept_lead);
    if n > 0 {
        lemma_kept_lead(log, k, (n - 1) as nat);
    }
}

/// The cut log of a device: the entries before the first one about a later invocation, each with
/// its waits and tokens about later invocations dropped.
pub proof fn lemma_cut_logs(r: Run, k: nat, dev: DeviceId)
    ensures
        cut_logs(r, k).contains_key(dev) == r.logs.contains_key(dev),
        r.logs.contains_key(dev) ==> {
            let p = kept_lead(r.logs[dev], k, r.logs[dev].len());
            &&& p <= r.logs[dev].len()
            &&& cut_logs(r, k)[dev].len() == p
            &&& forall|n: int|
                0 <= n < p ==> #[trigger] cut_logs(r, k)[dev][n] == entry_through(r.logs[dev][n], k)
                    && entry_kept(r.logs[dev][n], k)
            &&& p < r.logs[dev].len() ==> !entry_kept(r.logs[dev][p as int], k)
        },
{
    reveal(cut_logs);
    if r.logs.contains_key(dev) {
        lemma_kept_lead(r.logs[dev], k, r.logs[dev].len());
    }
}

/// `unfinished_physical` says that invocations `0..=k` ran to their end. By itself, so that a wrong
/// last invocation is refused here at once.
proof fn lemma_unfinished_complete(d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
    ensures
        invocations_complete(d, r, k as int),
{
    reveal(unfinished_physical);
}

/// `unfinished_physical`, opened, with what follows from it about `r`'s trace: it is well formed,
/// its ops name events of their plans, it linearizes happens-before, and happens-before points
/// forward.
pub proof fn lemma_unfinished(d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
    ensures
        k < r.invocations.len(),
        seal_physical(d),
        submission_prefix_rules(d, r),
        invocations_complete(d, r, k as int),
        run_wf_through(d, r, k),
        invocations_ok_through(d, r, k),
        invocations_replay_through(d, r, k),
        device_trace_wf_ok(d, r),
        back_to_back(d, r),
        host_back_to_back(d, r),
        device_ran_logged_calls(d, r),
        staged_ops_ok(d, r),
        device_respects_waits(d, r),
        completion_reports_truthful(d, r),
        ops_in_events(d, r),
        host_built_physical_ok(d, r),
        startup_ints_ok(d, r),
        invocations_args_ok(d, r),
        int_carry_ok_through(d, r, k),
        contracts_apart(d, r),
        unordered_invocations_disjoint(d, r),
        device_trace_wf(r.trace),
        device_trace_ops_wf(d, r.trace),
        device_trace_linearizes_hb(d, r),
        hb_forward(d, run_fences(r)),
{
    lemma_unfinished_complete(d, r, k);
    reveal(ops_in_events);
    reveal(unfinished_physical);
    reveal(run_wf_through);
    lemma_ops_name_events(d, r);
    lemma_prefix_waits(d, r);
    lemma_hb_forward(d, r);
    lemma_device_trace_linearizes_hb(d, r);
    lemma_device_trace_wf(d, r);
}

/// The submitter's rule about where waits point: forward.
pub proof fn lemma_prefix_waits(d: Deployment, r: Run)
    requires
        submission_prefix_rules(d, r),
    ensures
        fences_forward(r),
{
    reveal(submission_prefix_rules);
}

/// An occurrence of an invocation in `0..=k` is the same event in the cut as in `r`, with the same
/// participants; an event of the cut is of an invocation in `0..=k`.
pub proof fn lemma_cut_events(d: Deployment, r: Run, k: nat, e: EventRef)
    requires
        k < r.invocations.len(),
    ensures
        is_event(d, cut(r, k), e) ==> e.step <= k,
        e.step <= k ==> is_event(d, cut(r, k), e) == is_event(d, r, e),
        e.step <= k ==> event_of(d, cut(r, k), e) == event_of(d, r, e),
        e.step <= k ==> parts(d, cut(r, k), e) == parts(d, r, e),
{
    lemma_cut_parts(r, k);
    if e.step <= k {
        assert(cut(r, k).invocations[e.step as int] == r.invocations[e.step as int]);
        assert(parts(d, cut(r, k), e) =~= parts(d, r, e));
    }
}

// ---------------------------------------------------------------- The lemma
/// **The cut lemma, physical half**: a run observed while an invocation after `k` may be under way,
/// cut to invocations `0..=k`, meets the premises of `theorem_physical_safety`.
pub proof fn lemma_cut_physical(d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
    ensures
        seal_physical(d),
        run_wf(d, cut(r, k)),
        device_trace_ok(d, cut(r, k)),
        ops_in_events(d, cut(r, k)),
        host_built_physical_ok(d, cut(r, k)),
        startup_ints_ok(d, cut(r, k)),
        invocations_args_ok(d, cut(r, k)),
        int_carry_ok(d, cut(r, k)),
        unordered_invocations_disjoint(d, cut(r, k)),
{
    lemma_unfinished(d, r, k);
    records::lemma_cut_invocations_ok(d, r, k);
    trace::lemma_cut_invocations_replay(d, r, k);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies (
    #[trigger] r.trace.ops[i]).unfinished.subset_of(parts(d, r, op_ref(r.trace.ops[i]))) by {
        reveal(unfinished_in_parts);
    }
    trace::lemma_cut_device_trace_wf_ok(d, r, k);
    event::lemma_cut_ops_in_events(d, r, k);
    steps::lemma_cut_steps(d, r, k);
    prefix_a::lemma_run_prefix_entries_and_order(d, r, k);
    prefix_b::lemma_run_prefix_resources_and_host_order(d, r, k);
    prefix_c::lemma_run_prefix_waits_and_early_parts(d, r, k);
    device_assumptions::lemma_cut_device_assumptions(d, r, k);
    owner::lemma_cut_owner(d, r, k);
    reveal(submission_prefix_rules);
}

/// **Every finished invocation of a run with an invocation still under way** met its contracts'
/// physical half and its plan's integer facts: the cut run's invocations are the run's.
/// `unfinished_physical` holds the carry of integer facts from invocation to record
/// (`int_carry_ok_through`), so a proof that leads to that carry must not use this lemma.
pub proof fn lemma_finished_invocations(d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
    ensures
        forall|k2: int| 0 <= k2 <= k ==> invocation_physical(d, #[trigger] r.invocations[k2]),
{
    lemma_cut_physical(d, r, k);
    lemma_cut_parts(r, k);
    assert(k < r.invocations.len()) by {
        reveal(unfinished_physical);
    }
    let c = cut(r, k);
    assert forall|k2: int| 0 <= k2 <= k implies invocation_physical(
        d,
        #[trigger] r.invocations[k2],
    ) by {
        assert(c.invocations[k2] == r.invocations[k2]);
        crate::execution::run::physical_safety::lemma_invocation_physical(d, c, k2);
    }
}

/// `unfinished_serving`, opened.
pub proof fn lemma_unfinished_serving(sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        unfinished_serving(sem, d, r, k),
    ensures
        unfinished_physical(d, r, k),
        kernel_units_ok(sem, d, r),
        host_built_ok_through(sem, d, r, k),
        ingress_ok_through(sem.codecs, d, r, k),
        engine_protocol_ok_through(sem.codecs, d, r, k),
{
    reveal(unfinished_serving);
}

/// **The cut lemma, serving half**: the cut run is reachable.
pub proof fn lemma_cut_serving(sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        unfinished_serving(sem, d, r, k),
    ensures
        reachable(sem, d, cut(r, k)),
{
    lemma_unfinished_serving(sem, d, r, k);
    lemma_cut_physical(d, r, k);
    serving_a::lemma_cut_serving_assumptions(sem, d, r, k);
    serving_b::lemma_cut_serving_duties(sem, d, r, k);
    reveal(reachable);
}

/// **The cut step graph is a prefix of the run's, and holds every step an invocation of the cut
/// runs.**
pub proof fn lemma_cut_step_graph(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
    ensures
        step_graph_extends(cut(r, k).step_graph, r.step_graph),
        forall|k2: int, s: StepId| #[trigger]
            in_invocation(cut(r, k), k2, s) ==> s.0 < cut(r, k).step_graph.steps.len(),
        forall|k2: int, s: StepId|
            k + 1 <= k2 && #[trigger] in_invocation(r, k2, s) ==> s.0 >= cut(
                r,
                k,
            ).step_graph.steps.len(),
{
    lemma_cut_parts(r, k);
    serving_b::lemma_floor(d, r, k);
    lemma_invocations_floor(r, k + 1);
    assert forall|k2: int, s: StepId| k + 1 <= k2 && #[trigger] in_invocation(r, k2, s) implies s.0
        >= cut(r, k).step_graph.steps.len() by {
        let i = choose|i: int|
            0 <= i < r.invocations[k2].steps.len() && r.invocations[k2].steps[i] == s;
        assert(invocations_floor(r, k + 1) <= r.invocations[k2].steps[i].0);
    }
    assert forall|k2: int, s: StepId| #[trigger] in_invocation(cut(r, k), k2, s) implies s.0 < cut(
        r,
        k,
    ).step_graph.steps.len() by {
        assert(cut(r, k).invocations[k2] == r.invocations[k2]);
        assert(in_invocation(r, k2, s));
    }
}

/// **The cut step graph is well formed and pads where the graph says**, whatever the devices did.
pub proof fn lemma_cut_step_graph_wf(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        invocations_ok_through(d, r, k),
    ensures
        step_graph_wf(cut(r, k).step_graph),
        step_graph_pads_ok(optimized_graph(d), cut(r, k).step_graph),
{
    records::lemma_cut_step_graph_clauses(d, r, k);
}

// ---------------------------------------------------------------- A finished run
/// A filter every element passes keeps the sequence.
proof fn lemma_filter_all<A>(s: Seq<A>, f: spec_fn(A) -> bool)
    requires
        forall|i: int| 0 <= i < s.len() ==> f(#[trigger] s[i]),
    ensures
        s.filter(f) == s,
    decreases s.len(),
{
    reveal_with_fuel(Seq::filter, 1);
    if s.len() > 0 {
        let a = s.drop_last();
        assert forall|i: int| 0 <= i < a.len() implies f(#[trigger] a[i]) by {
            assert(a[i] == s[i]);
        }
        lemma_filter_all(a, f);
        assert(f(s[s.len() - 1]));
        assert(a.push(s.last()) =~= s);
    }
}

/// A log whose every entry names only invocations `0..=k` keeps all of them.
proof fn lemma_kept_lead_all(log: SubmitLog, k: nat, n: nat)
    requires
        n <= log.len(),
        forall|i: int| 0 <= i < log.len() ==> entry_kept(#[trigger] log[i], k),
    ensures
        kept_lead(log, k, n) == n,
    decreases n,
{
    reveal(kept_lead);
    if n > 0 {
        lemma_kept_lead_all(log, k, (n - 1) as nat);
        assert(entry_kept(log[n - 1], k));
    }
}

/// An entry whose waits and tokens are all about invocations `0..=k` is its own cut.
proof fn lemma_entry_upto_same(s: Submission, k: nat)
    requires
        forall|w: Wait| #[trigger] entry_waits(s).contains(w) ==> wait_ref(w).step <= k,
        forall|t: Know| #[trigger] entry_known(s).contains(t) ==> token_event(t).step <= k,
    ensures
        entry_through(s, k) == s,
{
    broadcast use vstd::iset::group_iset_lemmas;

    reveal(entry_through);
    let ws = entry_waits(s);
    let ks = entry_known(s);
    assert forall|w: Wait| waits_through(ws, k).contains(w) == ws.contains(w) by {
        if ws.contains(w) {
            assert(wait_ref(w).step <= k);
        }
    }
    assert forall|t: Know| tokens_through(ks, k).contains(t) == ks.contains(t) by {
        if ks.contains(t) {
            assert(token_event(t).step <= k);
        }
    }
    assert(waits_through(ws, k) =~= ws);
    assert(tokens_through(ks, k) =~= ks);
}

/// An occurrence a log entry holds is an event of the run.
proof fn lemma_logged_event(d: Deployment, r: Run, dev: DeviceId, n: int, e: EventRef)
    requires
        submitted_launches_ok(d, r),
        logged(r.logs, dev, n, e),
    ensures
        is_event(d, r, e),
{
    reveal(entry_has);
    let s = r.logs[dev][n];
    assert(entry_has(s, e));
    match s {
        Submission::Op { at, .. } => {
            assert(at == e);
        },
        Submission::Replay { launches, .. } => {
            let j = choose|j: int| 0 <= j < launches.len() && (#[trigger] launches[j]).0 == e;
            assert(is_event(d, r, launches[j].0));
        },
        Submission::Saw { .. } => {},
    }
}

/// **With no invocation after `k`, the cut keeps every log**: each entry's occurrences, waits and
/// tokens are events of the run's invocations.
proof fn lemma_cut_logs_whole(d: Deployment, r: Run, k: nat)
    requires
        submission_prefix_rules(d, r),
        r.invocations.len() <= k + 1,
    ensures
        cut_logs(r, k) == r.logs,
{
    reveal(cut_logs);
    broadcast use vstd::imap::group_imap_lemmas, vstd::iset::group_iset_lemmas;

    lemma_submission_prefix_rules(d, r);
    reveal(logs_ordered);
    reveal(waits_named);
    reveal(tokens_ok);
    assert forall|dev: DeviceId| #[trigger] r.logs.contains_key(dev) implies cut_logs(r, k)[dev]
        == r.logs[dev] by {
        let log = r.logs[dev];
        assert forall|i: int| 0 <= i < log.len() implies entry_kept(#[trigger] log[i], k) by {
            reveal(entry_kept);
            assert(r.logs[dev][i] == log[i]);
            match log[i] {
                Submission::Op { at, .. } => {},
                Submission::Replay { launches, .. } => {
                    assert forall|j: int| 0 <= j < launches.len() implies (
                    #[trigger] launches[j]).0.step <= k by {}
                },
                Submission::Saw { refs, .. } => {
                    assert forall|e: EventRef| #[trigger] refs.contains(e) implies e.step <= k by {
                        assert(entry_saw(r.logs[dev][i]).contains(e));
                        let (dev2, n2) = choose|dev2: DeviceId, n2: int| #[trigger]
                            logged(r.logs, dev2, n2, e);
                        lemma_logged_event(d, r, dev2, n2, e);
                    }
                },
            }
        }
        lemma_kept_lead_all(log, k, log.len());
        assert forall|i: int| 0 <= i < log.len() implies entry_through(#[trigger] log[i], k)
            == log[i] by {
            assert(r.logs[dev][i] == log[i]);
            assert forall|w: Wait| #[trigger] entry_waits(log[i]).contains(w) implies wait_ref(
                w,
            ).step <= k by {
                assert(entry_waits(r.logs[dev][i]).contains(w));
            }
            assert forall|t: Know| #[trigger] entry_known(log[i]).contains(t) implies token_event(
                t,
            ).step <= k by {
                assert(knew(r, dev, i, t));
                match t {
                    Know::Submitted(_, _, e, x) => {
                        let n0 = choose|n0: int| #[trigger]
                            logged(r.logs, x, n0, e) && entry_num(r.logs[x][n0]) == t->Submitted_1;
                        lemma_logged_event(d, r, x, n0, e);
                    },
                    Know::Done(_, _, e, x) => {
                        let n0 = choose|n0: int| #[trigger]
                            logged(r.logs, x, n0, e) && entry_num(r.logs[x][n0]) == t->Done_1;
                        lemma_logged_event(d, r, x, n0, e);
                    },
                }
            }
            lemma_entry_upto_same(log[i], k);
        }
        assert(log.take(log.len() as int).map_values(|s: Submission| entry_through(s, k)) =~= log);
    }
    assert(cut_logs(r, k) =~= r.logs);
}

/// **A finished run is its own cut after its last invocation**: the step graph, the invocations,
/// the emissions (each of an invocation), the trace (every op is of an invocation) and the logs
/// (every occurrence, wait and token is of an invocation) are all kept.
pub proof fn lemma_cut_whole(sem: Sem, d: Deployment, r: Run)
    requires
        reachable(sem, d, r),
        seal_physical(d),
        r.invocations.len() > 0,
    ensures
        cut(r, (r.invocations.len() - 1) as nat) == r,
{
    reveal(invocations_floor);
    reveal(reachable);
    let k = (r.invocations.len() - 1) as nat;
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    assert(invocations_floor(r, k + 1) == r.step_graph.steps.len());
    assert(c.step_graph.steps =~= r.step_graph.steps);
    assert(c.invocations =~= r.invocations);
    assert forall|i: int| 0 <= i < r.emitted.len() implies (|e: Emission| e.invocation <= k)(
        #[trigger] r.emitted[i],
    ) by {
        assert(emission_backed(sem.codecs, d, r, r.emitted[i]));
    }
    reveal(cut_emitted);
    lemma_filter_all(r.emitted, |e: Emission| e.invocation <= k);
    lemma_submission_prefix_rules(d, r);
    lemma_device_trace_wf(d, r);
    lemma_ops_name_events(d, r);
    trace::lemma_cut_device_trace_whole(r, k);
    lemma_cut_logs_whole(d, r, k);
}

/// **A finished run meets the live run's premise at its last invocation.** So the theorem for a
/// running server says of a finished run what the theorem for a finished run says
/// (`lemma_cut_whole`).
pub proof fn lemma_reachable_unfinished(sem: Sem, d: Deployment, r: Run)
    requires
        reachable(sem, d, r),
        seal_physical(d),
        r.invocations.len() > 0,
    ensures
        unfinished_serving(sem, d, r, (r.invocations.len() - 1) as nat),
{
    let k = (r.invocations.len() - 1) as nat;
    lemma_reachable_int_carry(sem, d, r);
    lemma_reachable_open(sem, d, r);
    lemma_whole_upto(sem, d, r, k);
    lemma_device_trace_ops_wf(d, r);
    lemma_wf_upto(d, r, k);
    assert(unfinished_physical(d, r, k)) by {
        reveal(unfinished_physical);
    }
    reveal(unfinished_serving);
}

/// `reachable`, opened, with the submission rules and the last invocation complete.
proof fn lemma_reachable_open(sem: Sem, d: Deployment, r: Run)
    requires
        reachable(sem, d, r),
    ensures
        run_wf(d, r),
        device_trace_wf_ok(d, r),
        back_to_back(d, r),
        host_back_to_back(d, r),
        device_ran_logged_calls(d, r),
        staged_ops_ok(d, r),
        device_respects_waits(d, r),
        completion_reports_truthful(d, r),
        submission_prefix_rules(d, r),
        invocations_complete(d, r, r.invocations.len() - 1),
        contracts_apart(d, r),
        kernel_units_ok(sem, d, r),
        ops_in_events(d, r),
        host_built_ok(sem, d, r),
        host_built_physical_ok(d, r),
        ingress_ok(sem.codecs, d, r),
        runtime_ok(sem.codecs, d, r),
        startup_ints_ok(d, r),
        unordered_invocations_disjoint(d, r),
        invocations_args_ok(d, r),
{
    reveal(reachable);
}

/// A well-formed run is well formed up to any invocation.
proof fn lemma_wf_upto(d: Deployment, r: Run, k: nat)
    requires
        run_wf(d, r),
        device_trace_ops_wf(d, r.trace),
    ensures
        run_wf_through(d, r, k),
{
    assert(invocations_ok_through(d, r, k)) by {
        reveal(invocations_ok_through);
        reveal(names_below_later);
    }
    assert(invocations_replay_through(d, r, k)) by {
        reveal(invocations_replay_through);
    }
    reveal(run_wf_through);
}

} // verus!
