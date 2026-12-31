//! **What a session did, as data that anyone outside can check** (`ExecutionState::trace`): the
//! release claim's own `SessionTrace`, read off the fields. Each field that `is_run` fixes is
//! copied; what the clients asked and were told is beside it.
//!
//! | Lemma | What it says |
//! | --- | --- |
//! | `lemma_projection` | whatever run the trace can be is a run of the session |
//! | `lemma_trace_runs` | there is one, over any device trace, so "every run of the trace" is never said of none |
//! | `lemma_trace_output` | what a stream of the session read is of the client's output in the trace |
//! | `lemma_asked` | each request that was asked names a rule that the trace has |
//!
//! **The way back needs one condition more.** `is_run` lets a run have more captured graphs than
//! the devices made; the trace has exactly those. So the claim speaks of fewer runs, and each of
//! them is the session's. A run with those captures is one that the trace can be; only an example
//! asks for that (`ExecutionParts::lemma_run_traced`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        unused_imports,
        reason = "specifications and proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::clauses::{asked_opened_rule, queue_right};
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{
    groups::{lemma_state, gpu_ids_of},
    joins::joins_of,
    run_half::lemma_path_run,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::{captures_of, given_of};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::host_values::{
    inner_of, lemma_host_values_exist, lemma_inner_named,
};
use coral_runtime_output_streams::stream::Stream;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::stream_reads_sent_chunks;
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::{
    request_map::{rule_place, rule_request},
    serving::seal::{declared_of, rule_served, DeclaredContracts},
    step_rule::{log_of, sent, client_output_of},
};
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::execution::session::{
    ClaimRule, PinnedFiles, PinnedStartup, SessionTrace, SubmissionRecords,
};
use coral_spec::serving::session::{ItemV, ClientOutput};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{host_unit_values_match, run_of, executions_match_trace};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::client_may_have_read;
use coral_spec::serving::request::{ChunkV, ReqId, ReqInput};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::{plans_run, written, BodyValues};
use coral_spec::execution::run::DeviceTrace;
use coral_spec::model::value::{RuleIx, TensorDataV};

use coral_runtime_plugin::plugin::request_map::resumption::{ResumedRun, ResumedRuns};

verus! {

/// What the claim reads of a rule, for a proof that does not see `rule_served`.
pub(super) proof fn lemma_rule_says<O: OpList, R: StepRule<O>>(rule: R)
    ensures
        ({
            let v = rule_served::<O, R>(rule, R::links(rule.words()));
            &&& v.links == R::links(rule.words()) && v.valid == rule.valid_set()
            &&& v.place == rule_place::<O, R>(rule) && v.request == rule_request::<O, R>(rule)
            &&& forall|q: ReqInput| #[trigger] (v.admits)(q) == rule.admits_ok(q)
            &&& forall|q: ReqInput| #[trigger] (v.seed)(q) == rule.client_seed(q)
            &&& forall|q: ReqInput, x: ClientOutput, outs: Seq<TensorDataV>| #[trigger]
                (v.cut)(q, x, outs) == rule.output_cut_ok(q, x, outs)
        }),
{
    reveal(rule_served);
    let v = rule_served::<O, R>(rule, R::links(rule.words()));
    assert(v.place =~= rule_place::<O, R>(rule));
    assert(v.request =~= rule_request::<O, R>(rule));
}

/// What stream `x` read, as the claim says it: its chunks, and then its end, if it read one.
pub closed spec fn read_items<W: Send + Sync>(x: Stream<W>) -> Seq<ItemV> {
    let chunks = x.chunks_read().map_values(|c: ChunkV| ItemV::Chunk(c));
    if x.end_was_read() {
        chunks.push(ItemV::End { done: x.end() == Some(End::Done) })
    } else {
        chunks
    }
}

/// **What a session with these parts did**: a session's own (`ExecutionState::trace`) and an
/// example's (`ExecutionParts::trace`) are this one text. `o`: the deployment, what the library's
/// kernels declare of it (`declared_of`), and the rule with its number. `x`: what the steps took
/// in, and the request table. `c`: the clients' streams, and how many records were collected.
#[verifier::opaque]
pub(super) open spec fn trace_from<O: OpList, R: StepRule<O>, B: Backend, K: HostKernel<B>, W>(
    h: SessionParts<'static, B, K>,
    o: (Deployment, DeclaredContracts, RuleIx, R),
    x: (TookIn, RequestMap, ResumedRuns),
    c: (Delivery<R::ReqState, W>, nat),
    pins: PinnedFiles,
) -> SessionTrace {
    let asked = c.0.emitter().submitted();
    SessionTrace {
        opened: PinnedStartup {
            d: o.0,
            sem: h.fixed_at_startup.sem,
            declared: o.1.0,
            placing: o.1.1,
            weights: h.fixed_at_startup.weights,
            rules: IMap::<int, ClaimRule>::empty().insert(
                o.2.0 as int,
                rule_served::<O, R>(o.3, R::links(o.3.words())),
            ),
            pins,
        },
        world: SubmissionRecords {
            sid: h.sides.sid(),
            logs: h.sides.logs(),
            captured: captures_of(&h.sides),
            given: given_of(&h.sides),
            ran: h.sides.ran(),
            device_handles: gpu_ids_of(h.sides.devices()),
            joins: joins_of(h.sides.devices()),
        },
        submitted_invocations: h.lists.2,
        inner: |q: nat, u: int| inner_of(h, q, u),
        // Not the whole lineage: a step that was linked and went out in no record did not run.
        step_graph: StepGraph {
            steps: h.steps.step_graph().steps.take(steps_ran(h.lists.2) as int),
            ..h.steps.step_graph()
        },
        ingress: x.0.values,
        engine_fed: x.0.fed,
        emitted: h.emitted,
        table: x.1,
        // What the server noted as asked. That these are the bytes that the client sent is for the
        // gate to say.
        asked,
        // One for each time that a request was preempted (`ExecutionState::preempt`).
        again: x.2.map_values(|runs: Seq<ResumedRun>| runs.map_values(|x: ResumedRun| x.run)),
        client_outputs: IMap::new(
            |q: ReqId| asked.contains_key(q),
            |q: ReqId| client_output_of(c.0.history(), q),
        ),
        upto: (c.1 - 1) as nat,
    }
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    /// **What this session did.** `pins`: which published files it was opened from, which the
    /// session itself does not know.
    pub closed spec fn trace(&self, pins: PinnedFiles) -> SessionTrace {
        let o = self.path.startup();
        trace_from::<L::Ops, R, B, K, W>(
            self.session(),
            (
                o.served().d(),
                declared_of::<L>(o.served().raw()),
                o.spec_rule_index(),
                o.step_rule(),
            ),
            (self.took@, self.table@, self.runs.later@),
            (self.delivery, self.reads.collected()),
            pins,
        )
    }

    /// The trace, from the session's parts, for the parts of an example.
    pub(super) proof fn lemma_trace_from(&self, pins: PinnedFiles)
        ensures
            self.trace(pins) == trace_from::<L::Ops, R, B, K, W>(
                self.session(),
                (
                    self.path.startup().served().d(),
                    declared_of::<L>(self.path.startup().served().raw()),
                    self.path.startup().spec_rule_index(),
                    self.path.startup().step_rule(),
                ),
                (self.took@, self.table@, self.runs.later@),
                (self.delivery, self.reads.collected()),
                pins,
            ),
    {
    }
}

/// The host values that the trace names are the session's.
proof fn lemma_inner<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, r: Run)
    requires
        s.state_holds(),
    ensures
        host_unit_values_match(s.trace(pins).inner, r) == host_values_named(s.session(), r),
{
    assert(path_state(s.path.view(), s.path.startup().served().d())) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_state(s.path.view(), s.path.startup().served().d());
    reveal(trace_from);
    lemma_inner_named(s.session(), s.trace(pins).inner, r);
}

/// **Whatever run the trace can be is a run of the session.**
pub(super) proof fn lemma_projection<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served)
    requires
        s.state_holds(),
        run_of(s.trace(pins), w),
    ensures
        s.is_run(w),
{
    let (p, d) = (s.path.view(), s.path.startup().served().d());
    assert(path_state(p, d)) by {
        reveal(ExecutionState::state_holds);
    }
    reveal(trace_from);
    reveal(run_of);
    assert(is_run_of_path(p, d, w.r)) by {
        reveal(executions_match_trace);
        let b = choose|b: BodyValues|
            w.r.invocations == #[trigger] written(d, p.lists.2, w.r.trace, b);
        lemma_path_run(p, d, w.r, b);
    }
    lemma_inner(s, pins, w.r);
    reveal(ExecutionState::is_run);
}

/// **There is a run that the trace can be, over any device trace `t`**: whatever the devices did,
/// the session can be that run. Its records are the submitted ones, with the values that the host
/// kernel's own `body` gives each host unit.
pub(super) proof fn lemma_trace_runs<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, t: DeviceTrace) -> (w: Served)
    requires
        s.state_holds(),
    ensures
        run_of(s.trace(pins), w),
        w.r.trace == t,
{
    reveal(trace_from);
    let (x, l) = (s.trace(pins), s.path.view().lists.2);
    let d = x.opened.d;
    assert(path_state(s.path.view(), d)) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_state(s.path.view(), d);
    let bodies = lemma_host_values_exist(s.session(), d, t);
    let r = Run {
        step_graph: x.step_graph,
        invocations: written(d, l, t, bodies),
        ingress: x.ingress,
        weights: x.opened.weights,
        engine_fed: x.engine_fed,
        emitted: x.emitted,
        trace: t,
        logs: x.world.logs,
        sid: x.world.sid,
        captured: x.world.captured,
        given: x.world.given,
    };
    assert(host_values_named(s.session(), r));
    lemma_inner(s, pins, r);
    assert(executions_match_trace(x, r)) by {
        reveal(executions_match_trace);
        assert(x.submitted_invocations == l && plans_run(d, l));
        assert(r.invocations == written(x.opened.d, x.submitted_invocations, r.trace, bodies));
    }
    reveal(run_of);
    Served { sem: x.opened.sem, d, r, m: x.table }
}

/// **What a stream of this session read is what the trace says that its client was told**: its
/// chunks are the first of those, and the trace has the request that the client asked.
pub proof fn lemma_trace_output<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, x: Stream<W>)
    requires
        stream_reads_sent_chunks(x, s.submitted(), s.history()),
    ensures
        client_may_have_read(s.trace(pins), x.req(), read_items(x)),
        s.trace(pins).client_outputs.contains_key(x.req()) && x.chunks_read().is_prefix_of(
            s.trace(pins).client_outputs[x.req()].chunks,
        ),
        s.trace(pins).asked[x.req()] == x.request(),
{
    reveal(trace_from);
    reveal(client_may_have_read);
    let log = log_of(sent(s.delivery.history()), x.req());
    assert forall|i: int| 0 <= i < x.chunks_read().len() implies #[trigger] x.chunks_read()[i]
        == log[i] by {
        assert(x.chunks_read()[i] == log.take(x.chunks_read().len() as int)[i]);
    }
}

/// **The trace says of each request that was asked what its client was told**, also when that is
/// nothing yet.
pub(super) proof fn lemma_asked_has_client_output<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, q: ReqId)
    requires
        s.trace(pins).asked.contains_key(q),
    ensures
        s.trace(pins).client_outputs.contains_key(q),
{
    reveal(trace_from);
}

/// **Each request that was asked names a rule that the trace has**, so what its client was told is
/// judged by the rule that it asked for.
pub(super) proof fn lemma_asked<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, q: ReqId)
    requires
        s.state_holds(),
        s.trace(pins).asked.contains_key(q),
    ensures
        s.trace(pins).opened.rules.contains_key(s.trace(pins).asked[q].rule.0 as int),
{
    reveal(trace_from);
    s.delivery.emitter().lemma_submitted(q);
    reveal(ExecutionState::state_holds);
    reveal(queue_right);
    reveal(asked_opened_rule);
}

} // verus!
