//! The cut run: a run observed while a later invocation is still under way, cut to its invocations
//! `0..=k`, meets the unchanged premises of `theorem_physical_safety` and `theorem_serve`. The cut
//! keeps the invocations `0..=k` as they are, the steps below the first step of a later invocation,
//! the trace ops of those invocations (their memories replayed from the kept ops alone), and each
//! device's log up to its first entry about a later invocation, each kept entry's waits and tokens
//! about later invocations dropped.
//!
//! What the unfinished run meets is one premise, `unfinished_physical`; for the serving theorems it
//! is `unfinished_serving` (`unfinished_physical` and the serving assumptions and duties of the
//! run). That the cut then meets the theorems' premises is proved in coral-theorems, in the module
//! of this name.
//!
//! `unfinished_physical` takes `unordered_invocations_disjoint` of the stopped run as a premise;
//! `lemma_ownership_live` (coral-theorems) proves it of a run with work in flight. The integer
//! carry, the engine-built units' contracts, ingress and runtime duties are asked of invocations
//! `0..=k` only (`int_carry_ok_through`, `host_built_ok_through`, `ingress_ok_through`,
//! `engine_protocol_ok_through`): nothing fixes the memories of an invocation under way, and the
//! cut drops it. The arguments, ownership and the host-built ops' events are asked of the whole
//! run.
//!
//! The example of a run with a half-submitted invocation (`unfinished_run` of `tests/skeleton`) is
//! shown to meet `unfinished_physical`, not `unfinished_serving`, and its
//! `unordered_invocations_disjoint`, `int_carry_ok_through`, `startup_ints_ok` and
//! `completion_reports_truthful` hold because they have nothing to say.
pub mod trace;

#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use crate::model::graph::*;
#[cfg(verus_keep_ghost)]
use crate::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
pub use trace::cut_device_trace;
use vstd::prelude::*;
verus! {

// ---------------------------------------------------------------- The cut step graph
/// The smallest of `cap` and the step ids in `ss`.
#[verifier::opaque]
pub open spec fn steps_floor(ss: Seq<StepId>, cap: nat) -> nat
    decreases ss.len(),
{
    if ss.len() == 0 {
        cap
    } else {
        let f = steps_floor(ss.drop_last(), cap);
        if ss.last().0 < f {
            ss.last().0
        } else {
            f
        }
    }
}

/// The smallest step id that an invocation from `j` on runs, or the step graph's length if none
/// runs one: the length of the cut step graph for `j = k + 1`. Every real step below it is run by
/// an invocation before `j`, and every step those invocations run or name is below it
/// (`invocations_ok_through`).
#[verifier::opaque]
pub open spec fn invocations_floor(r: Run, j: nat) -> nat
    decreases r.invocations.len() - j,
{
    if j >= r.invocations.len() {
        r.step_graph.steps.len()
    } else {
        steps_floor(r.invocations[j as int].steps, invocations_floor(r, j + 1))
    }
}

// ---------------------------------------------------------------- The cut logs
/// Every occurrence entry `s` names is of an invocation in `0..=k`.
#[verifier::opaque]
pub open spec fn entry_kept(s: Submission, k: nat) -> bool {
    match s {
        Submission::Op { at, .. } => at.step <= k,
        Submission::Replay { launches, .. } => forall|j: int|
            0 <= j < launches.len() ==> (#[trigger] launches[j]).0.step <= k,
        Submission::Saw { refs, .. } => forall|e: EventRef| #[trigger]
            refs.contains(e) ==> e.step <= k,
    }
}

/// The length of the longest prefix of `log`'s first `n` entries that names only invocations
/// `0..=k`.
#[verifier::opaque]
pub open spec fn kept_lead(log: SubmitLog, k: nat, n: nat) -> nat
    decreases n,
{
    if n == 0 {
        0
    } else {
        let p = kept_lead(log, k, (n - 1) as nat);
        if p == n - 1 && entry_kept(log[n - 1], k) {
            n
        } else {
            p
        }
    }
}

/// The occurrence a token is about.
pub open spec fn token_event(t: Know) -> EventRef {
    match t {
        Know::Submitted(_, _, e, _) => e,
        Know::Done(_, _, e, _) => e,
    }
}

/// The tokens of `known` about invocations `0..=k`.
pub open spec fn tokens_through(known: ISet<Know>, k: nat) -> ISet<Know> {
    ISet::new(|t: Know| known.contains(t) && token_event(t).step <= k)
}

/// The waits of `waits` on invocations `0..=k`. (An entry holding a part waits only on earlier
/// occurrences, so only an entry holding none, an empty replay, can lose a wait.)
pub open spec fn waits_through(waits: ISet<Wait>, k: nat) -> ISet<Wait> {
    ISet::new(|w: Wait| waits.contains(w) && wait_ref(w).step <= k)
}

/// Entry `s` with its waits and tokens about invocations after `k` dropped.
#[verifier::opaque]
pub open spec fn entry_through(s: Submission, k: nat) -> Submission {
    match s {
        Submission::Op { at, num, stream, sent, staged, waits, known } => Submission::Op {
            at,
            num,
            stream,
            sent,
            staged,
            waits: waits_through(waits, k),
            known: tokens_through(known, k),
        },
        Submission::Replay {
            launches,
            num,
            stream,
            graph,
            node_of,
            edges,
            waits,
            known,
        } => Submission::Replay {
            launches,
            num,
            stream,
            graph,
            node_of,
            edges,
            waits: waits_through(waits, k),
            known: tokens_through(known, k),
        },
        Submission::Saw { refs, num, known } => Submission::Saw {
            refs,
            num,
            known: tokens_through(known, k),
        },
    }
}

/// Each device's log up to its first entry about an invocation after `k`, each entry's waits and
/// tokens about later invocations dropped. (`logs_ordered` lists a log's occurrences in increasing
/// order, so no entry about `0..=k` comes after that point.)
#[verifier::opaque]
pub open spec fn cut_logs(r: Run, k: nat) -> IMap<DeviceId, SubmitLog> {
    IMap::new(
        |dev: DeviceId| r.logs.contains_key(dev),
        |dev: DeviceId|
            r.logs[dev].take(kept_lead(r.logs[dev], k, r.logs[dev].len()) as int).map_values(
                |s: Submission| entry_through(s, k),
            ),
    )
}

// ---------------------------------------------------------------- The cut run
/// The emissions of the cut: those of invocations `0..=k`, in `r`'s order.
#[verifier::opaque]
pub open spec fn cut_emitted(r: Run, k: nat) -> Seq<Emission> {
    let kept = r.emitted.filter(|e: Emission| e.invocation <= k);
    kept
}

/// Run `r` cut to its invocations `0..=k`.
#[verifier::opaque]
pub open spec fn cut(r: Run, k: nat) -> Run {
    Run {
        step_graph: StepGraph {
            steps: r.step_graph.steps.take(invocations_floor(r, k + 1) as int),
            group: r.step_graph.group,
        },
        invocations: r.invocations.take((k + 1) as int),
        ingress: r.ingress,
        weights: r.weights,
        engine_fed: r.engine_fed,
        emitted: cut_emitted(r, k),
        trace: cut_device_trace(r, k),
        logs: cut_logs(r, k),
        sid: r.sid,
        captured: r.captured,
        given: r.given,
    }
}

// ---------------------------------------------------------------- What the unfinished run meets
/// `invocations_ok`'s clauses for a run whose invocations after `k` may be under way: the step
/// graph and the step-to-invocation map in full (an invocation's steps are numbered when it is
/// built, and a step an invocation names, padding included, is numbered below every step of a later
/// invocation), and the shape, the chaining and the names of invocations `0..=k` only.
#[verifier::opaque]
pub open spec fn invocations_ok_through(d: Deployment, r: Run, k: nat) -> bool {
    &&& step_graph_wf(r.step_graph)
    &&& step_graph_pads_ok(optimized_graph(d), r.step_graph)
    &&& groups_in_one_invocation(optimized_graph(d), r)
    &&& forall|s: StepId|
        s.0 < r.step_graph.steps.len() && !is_pad(optimized_graph(d), r.step_graph, s)
            ==> #[trigger] step_has_invocation(r, s)
    &&& forall|k2: int, s: StepId| #[trigger]
        in_invocation(r, k2, s) ==> !is_pad(optimized_graph(d), r.step_graph, s)
    &&& forall|k2: int, k3: int, s: StepId| #[trigger]
        in_invocation(r, k2, s) && #[trigger] in_invocation(r, k3, s) ==> k2 == k3
    &&& forall|k2: int, s: StepId| #[trigger]
        in_invocation(r, k2, s) ==> s.0 < r.step_graph.steps.len() && parents_not_later(r, k2, s)
    &&& forall|k2: int, k3: int, s: StepId, s2: StepId| #[trigger]
        in_invocation(r, k2, s) && #[trigger] in_invocation(r, k3, s2) && k2 < k3 ==> s.0 < s2.0
    &&& forall|k2: int, key: ItemKey, k3: int, s2: StepId|
        0 <= k2 < k3 && #[trigger] r.invocations[k2].names.contains_key(key)
            && #[trigger] in_invocation(r, k3, s2) ==> r.invocations[k2].names[key].0 < s2.0
    &&& forall|k2: int|
        0 <= k2 <= k && k2 < r.invocations.len() ==> invocation_shape_ok(
            d,
            #[trigger] r.invocations[k2],
        )
    &&& forall|k2: int|
        0 <= k2 < k && k2 < r.invocations.len() - 1 ==> invocation_exit(
            #[trigger] r.invocations[k2],
        ) == invocation_entry(r.invocations[k2 + 1])
    &&& forall|k2: int, key: ItemKey|
        0 <= k2 <= k && k2 < r.invocations.len() && #[trigger] r.invocations[k2].names.contains_key(
            key,
        ) ==> is_pad(optimized_graph(d), r.step_graph, r.invocations[k2].names[key]) || exists|
            k3: int,
        |
            k3 <= k2 && #[trigger] in_invocation(r, k3, r.invocations[k2].names[key])
}

/// `invocations_replay` for the ops of invocations `0..=k`: the trace starts from the first
/// invocation's entry memory, and every op of invocations `0..=k` has its invocation event's loads
/// and stores and ends in that event's start memory with its stores applied.
#[verifier::opaque]
pub open spec fn invocations_replay_through(d: Deployment, r: Run, k: nat) -> bool {
    &&& r.invocations.len() > 0 ==> r.trace.mem0 == invocation_entry(r.invocations[0])
    &&& forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() && r.trace.ops[i].step <= k && r.trace.ops[i].step
            < r.invocations.len() && r.trace.ops[i].unit
            < r.invocations[r.trace.ops[i].step as int].units.len() && r.trace.ops[i].local
            < r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events.len()
            ==> {
            let e =
                r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events[r.trace.ops[i].local as int];
            &&& e.loads == r.trace.ops[i].event.loads
            &&& e.stores == r.trace.ops[i].event.stores
            &&& e.m1 == apply(e.m0, r.trace.ops[i].event)
        }
}

/// The run is well formed up to record `k`: invocations `0..=k` are valid
/// (`invocations_ok_through`) and replay the trace (`invocations_replay_through`); of the later
/// invocations, only their ops in the trace are asked to name events of their plans (a
/// half-submitted invocation has no op for its other units).
#[verifier::opaque]
pub open spec fn run_wf_through(d: Deployment, r: Run, k: nat) -> bool {
    &&& invocations_ok_through(d, r, k)
    &&& invocations_replay_through(d, r, k)
    &&& forall|i: int| 0 <= i < r.trace.ops.len() ==> op_in_plan(d, #[trigger] r.trace.ops[i])
}

/// `int_carry_ok` for invocations `0..=k`: every integer entry fact of an invocation in `1..=k` is
/// carried from an earlier invocation's exit fact. A later invocation is not asked: nothing fixes
/// its memories while it may be under way.
#[verifier::opaque]
pub open spec fn int_carry_ok_through(d: Deployment, r: Run, k: nat) -> bool {
    forall|k2: int, x: int|
        0 < k2 <= k && k2 < r.invocations.len() && 0 <= x < entry_of(d, r, k2).len() && !((
        #[trigger] entry_of(d, r, k2)[x]) is Stores) ==> exists|j: int, y: int|
            0 <= j < k2 && 0 <= y < exit_of(d, r, j).len() && #[trigger] carried(d, r, j, y, k2, x)
}

/// `host_built_ok` for invocations `0..=k`: host-built ops stay in their events over the whole run,
/// and every finished host-built or staged unit of an invocation in `0..=k` meets its contract and,
/// if it computes, stores numbers from numbers. A fill or upload of a later invocation finishes
/// long before its invocation does, and until then nothing ties that invocation's memories.
#[verifier::opaque]
pub open spec fn host_built_ok_through(sem: Sem, d: Deployment, r: Run, k: nat) -> bool {
    &&& host_built_physical_ok(d, r)
    &&& forall|k2: int, u: int|
        #![trigger r.invocations[k2].units[u]]
        {
            let c = contract_of(d, r.invocations[k2].plan, u);
            let right = meets(c, sem, r.invocations[k2].units[u]) && numbers_stay(
                sem,
                c,
                r.invocations[k2].units[u],
            );
            0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len()
                && unit_engine_built(d, r, k2, u) && unit_finished(r, k2, u) ==> right
        }
}

/// `leaf_ingress_ok` for the arrivals at invocations `0..=k`: every leaf value `of` picks has its
/// length (a fact of the values, not of memory), and every leaf entry assertion of an invocation in
/// `0..=k`, on a node that `on` picks, holds of the values that `of` picks at the invocation where
/// it arrives.
#[verifier::opaque]
pub open spec fn leaf_ingress_ok_through(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    on: spec_fn(GraphNodeId) -> bool,
    of: spec_fn(ValueId) -> bool,
    k: nat,
) -> bool {
    &&& forall|id: ValueId| #[trigger]
        leaf_env(d, r).contains_key(id) && of(id) ==> ok_value(leaf_env(d, r)[id]).len() == (
        optimized_graph(d).lens)(id)
    &&& forall|k2: int, x: int|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= x < entry_of(d, r, k2).len()
            && is_ingress_assert(d, #[trigger] entry_of(d, r, k2)[x]) && on(
            assert_node(entry_of(d, r, k2)[x]),
        ) && arrives(d, r, k2, entry_of(d, r, k2)[x]) ==> holds_for(
            cx,
            invocation_entry(#[trigger] r.invocations[k2]),
            r.invocations[k2].args,
            r.invocations[k2].names,
            entry_of(d, r, k2)[x],
            leaf_env(d, r),
            of,
        )
}

/// `ingress_ok` for the arrivals at invocations `0..=k`, both halves.
pub open spec fn ingress_ok_through(cx: CodecEnv, d: Deployment, r: Run, k: nat) -> bool {
    &&& leaf_ingress_ok_through(
        cx,
        d,
        r,
        |n: GraphNodeId| input_node(d, n),
        |id: ValueId| client_value(d, r, id),
        k,
    )
    &&& leaf_ingress_ok_through(
        cx,
        d,
        r,
        |n: GraphNodeId| true,
        |id: ValueId| !client_value(d, r, id),
        k,
    )
}

/// `runtime_ok` for invocations `0..=k`: every entry fact of an invocation in `0..=k` has a source,
/// every emission of an invocation in `0..=k` is backed, and every invocation in `0..=k` names its
/// values; the first invocation's integer facts, ownership and the invocations' arguments over the
/// whole run (an invocation's arguments are fixed when its submission starts, and the operations
/// under way need them).
#[verifier::opaque]
pub open spec fn engine_protocol_ok_through(cx: CodecEnv, d: Deployment, r: Run, k: nat) -> bool {
    &&& forall|k2: int, x: int|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= x < entry_of(d, r, k2).len()
            ==> #[trigger] entry_sourced(d, r, k2, x)
    &&& startup_ints_ok(d, r)
    &&& forall|e: int|
        0 <= e < r.emitted.len() && r.emitted[e].invocation <= k ==> emission_backed(
            cx,
            d,
            r,
            #[trigger] r.emitted[e],
        )
    &&& unordered_invocations_disjoint(d, r)
    &&& invocations_args_ok(d, r)
    &&& forall|k2: int|
        0 <= k2 <= k && k2 < r.invocations.len() ==> invocation_names_ok(
            EvaluationContext {
                operator_graph: optimized_graph(d),
                step_graph: r.step_graph,
                policy: arbitrary(),
                codecs: cx,
                ingress: r.ingress,
                weights: r.weights,
            },
            d,
            #[trigger] r.invocations[k2],
        )
}

/// The run has an invocation `k`: the last one that the premises below ask to be complete exists.
pub open spec fn invocation_exists(r: Run, k: nat) -> bool {
    k < r.invocations.len()
}

/// The last invocation that `unfinished_physical` asks to be complete: `k`.
pub open spec fn last_complete_invocation(k: nat) -> int {
    let last = k as int;
    last
}

/// What a run observed while an invocation after `k` may be under way meets, for the physical
/// theorem: the submitter's rules over every entry made so far, the sealed plans, invocations
/// `0..=k` ran to the end, the run is well formed up to `k`, the device and host assumptions about
/// what ran and what they give, and the engine's duties (the first invocation's integer facts and
/// the integer carry of invocations `0..=k`; the arguments, no data race between the contracts of
/// its calls, and ownership, of the whole run).
#[verifier::opaque]
pub open spec fn unfinished_physical(d: Deployment, r: Run, k: nat) -> bool {
    &&& invocation_exists(r, k)
    &&& seal_physical(d)
    &&& submission_prefix_rules(d, r)
    &&& invocations_complete(d, r, last_complete_invocation(k))
    &&& run_wf_through(d, r, k)
    &&& device_trace_wf_ok(d, r)
    &&& back_to_back(d, r)
    &&& host_back_to_back(d, r)
    &&& device_ran_logged_calls(d, r)
    &&& staged_ops_ok(d, r)
    &&& device_respects_waits(d, r)
    &&& completion_reports_truthful(d, r)
    &&& ops_in_events(d, r)
    &&& startup_ints_ok(d, r)
    &&& invocations_args_ok(d, r)
    &&& int_carry_ok_through(d, r, k)
    &&& contracts_apart(d, r)
    &&& unordered_invocations_disjoint(d, r)
}

/// What a run observed while an invocation after `k` may be under way meets, for the serving
/// theorem: the physical premises, the kernel units (`kernel_units_ok`), and the engine-built
/// units, ingress and runtime duties of invocations `0..=k` (`host_built_ok_through`,
/// `ingress_ok_through`, `engine_protocol_ok_through`).
#[verifier::opaque]
pub open spec fn unfinished_serving(sem: Sem, d: Deployment, r: Run, k: nat) -> bool {
    &&& unfinished_physical(d, r, k)
    &&& kernel_units_ok(sem, d, r)
    &&& host_built_ok_through(sem, d, r, k)
    &&& ingress_ok_through(sem.codecs, d, r, k)
    &&& engine_protocol_ok_through(sem.codecs, d, r, k)
}

} // verus!
