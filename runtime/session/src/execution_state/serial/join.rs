//! **All ten rows about what ran hold together of a run of the session** (`theorem_state_rows`): of
//! any state whose last hand-over did not fail, if somebody gives a result for each kernel's unit
//! that is right there (`results_right`) and that the host read (`host_reads_match_run`,
//! `kept_slots_match_run`).
//!
//! The ten rows are what is trusted of the devices and of the host (`producer::ran_physical` has
//! nine of them, `device_ok` is the tenth). The theorem does not say that they are true. It says
//! that they do not contradict each other in such a state, nor anything that is proved of it. The
//! results may be what a GPU left, or what somebody wrote down. And it says nothing about numbers:
//! a kernel may meet its contract by storing a NaN.
//!
//! The run is the serial one of `scene::device_trace_of`, from a first memory that holds the
//! sources of the host's work and nothing else (`sources_mem`). This file takes what the other
//! files need of it from the session's invariant (`lemma_scene`) and puts their conclusions
//! together.
use super::build::*;
use super::host::*;
use super::received::*;
use super::records::*;
use super::rows::*;
use super::scene::*;
use super::staged::*;
use super::units::*;
#[cfg(verus_keep_ghost)]
use super::super::has_run::lemma_run_over;
#[cfg(verus_keep_ghost)]
use super::super::proved::launches::lemma_submitted_launches_match_plans;
#[cfg(verus_keep_ghost)]
use super::super::proved::lines::lemma_session_lines;
#[cfg(verus_keep_ghost)]
use super::super::proved::slots::lemma_staging_slots_kept;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::staging_order_facts::staging_order_facts;
#[cfg(verus_keep_ghost)]
use super::super::theorem::lemma_session_physical;
use super::super::steps::lines::*;
use super::*;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_sources::all_sources_in;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::lemma_planned_copies;
use coral_runtime_execution::session::host_built::*;
use coral_runtime_execution::session::host_rows::*;
use coral_runtime_execution::session::opened_ok::*;
use coral_runtime_execution::session::opened_plans::OpenedPlans;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::startup_gives::sem_of;
use coral_runtime_execution::session::path::groups::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::run_half::lemma_path_run;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::first::at_most_once::lemma_session_at_most_once;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::replays_match::lemma_session_replays_match;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::uploads_staged::lemma_session_uploads_staged;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::host_values::{
    lemma_host_value_at, lemma_host_values_exist,
};
use coral_runtime_runner::host_units::*;
use coral_runtime_runner::runner::sides::ran::*;
use coral_runtime_plugin::plugin::backend::*;
use coral_runtime_plugin::plugin::host::*;
use coral_spec::execution::host::*;
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::host_buffers_have_one_use;
use coral_runtime_execution::session::host_work_facts::*;
use coral_runtime_execution::session::serves::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_unfinished;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_physical;
use coral_theorems::execution::run::past_run::*;
use coral_spec::execution::run::past_run::*;
use coral_theorems::execution::run::written::bodies::*;
use coral_theorems::execution::run::written::*;
use coral_spec::execution::run::written::*;

verus! {

/// The first memory: each source of the host's work, and nothing else.
// verus-lint: allow(no-new-open-spec): opaque, and open in serial/ alone, where join, later and told read its body.
#[verifier::opaque]
pub open(super) spec fn sources_mem(ran: IMap<(DeviceId, int), HostWorkEntry>) -> Mem {
    let at = |a: Addr|
        choose|k: (DeviceId, int)| ran.contains_key(k) && #[trigger] source_byte(ran[k], a) is Some;
    Mem {
        bytes: IMap::new(
            |a: Addr|
                exists|k: (DeviceId, int)|
                    ran.contains_key(k) && #[trigger] source_byte(ran[k], a) is Some,
            |a: Addr| source_byte(ran[at(a)], a)->0,
        ),
    }
}

/// The first memory holds the sources of the host's work.
proof fn lemma_sources_mem(d: Deployment, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        names_honest(ran),
        forall|k: (DeviceId, int), a: Addr|
            ran.contains_key(k) && #[trigger] source_byte(ran[k], a) is Some ==> is_host(
                d.devices,
                a.device,
            ),
    ensures
        holds_sources(d, ran, sources_mem(ran)),
{
    let m = sources_mem(ran);
    reveal(sources_mem);
    reveal(holds_sources);
    reveal(names_honest);
    assert forall|k: (DeviceId, int), a: Addr|
        ran.contains_key(k) && #[trigger] source_byte(
            ran[k],
            a,
        ) is Some implies m.bytes.contains_key(a) && Some(m.bytes[a]) == source_byte(ran[k], a) by {
        let k2 = choose|k: (DeviceId, int)|
            ran.contains_key(k) && #[trigger] source_byte(ran[k], a) is Some;
        assert(source_byte(ran[k2], a) is Some);
    }
}

/// The session as the files of `serial/` read it: its deployment and meaning, a run of it for the
/// logs and records, the host's work, and the results that are given.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where join, later and told read its body.
pub open(super) spec fn job_of<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    w0: Served,
    given: GivenResults,
) -> SerialRunInputs {
    SerialRunInputs { d: w0.d, sem: w0.sem, r: w0.r, ran: h.sides.ran(), given }
}

/// The inner values: a kernel's unit has those of its given result, every other unit those of `b`.
spec fn values_with(c: SerialRunInputs, l: Seq<SubmittedInvocation>, b: BodyValues) -> BodyValues {
    |k: nat, u: int|
        if is_kernel_unit(c.d, l[k as int].plan, u) {
            c.given[(k, u as nat)].body
        } else {
            b(k, u)
        }
}

/// **The host's values stay**: no kernel's unit is one that the host kernel runs.
proof fn lemma_values_with<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    c: SerialRunInputs,
    t: DeviceTrace,
    b: BodyValues,
    r: Run,
)
    requires
        opened_ok::<B, K>(h.opened.0, h.opened.1, h.host.0) && h.opened.1.deployment == c.d,
        plans_run(c.d, h.lists.2),
        forall|r: Run|
            r.invocations == written(c.d, h.lists.2, t, b) ==> #[trigger] host_values_named(h, r),
        r.invocations == written(c.d, h.lists.2, t, values_with(c, h.lists.2, b)),
    ensures
        host_values_named(h, r),
{
    reveal(is_kernel_unit);
    let (l, d) = (h.lists.2, c.d);
    let v = values_with(c, l, b);
    let (a, z) = (written(d, l, t, b), written(d, l, t, v));
    lemma_written_shape(d, l, t, b);
    lemma_written_shape(d, l, t, v);
    lemma_written_bodies(d, l, t, b);
    lemma_written_bodies(d, l, t, v);
    let r1 = Run { invocations: a, ..r };
    assert(host_values_named(h, r1));
    assert forall|k: int, i: int, u: int, x: K::Unit|
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len()
            && r.invocations[k].plan < h.opened.0.spec_plans().len() && 0 <= i
            < h.opened.0.spec_plans()[r.invocations[k].plan as int].spec_host_units().len()
            && #[trigger] h.opened.0.spec_plans()[r.invocations[k].plan as int].spec_host_units()[i].has(
        u, HostWork::Kernel(x)) implies r.invocations[k].units[u].body_values == h.host.0.body(
        x,
        h.fixed_at_startup.sem,
        entry(r.invocations[k].units[u]),
        r.invocations[k].args,
    ) by {
        assert(z[k].plan == l[k].plan && a[k].plan == l[k].plan && z[k].args == l[k].args
            && a[k].args == l[k].args);
        assert(invocation_shape_ok(d, a[k]) && invocation_shape_ok(d, z[k]));
        lemma_host_kernel_built::<B, K>(
            h.opened.0,
            h.opened.1,
            h.host.0,
            l[k].plan as int,
            i,
            u,
            x,
        );
        lemma_written_events(d, l, t, b, v, k, u);
        assert(z[k].units[u].body_values == v(k as nat, u) && a[k].units[u].body_values == b(
            k as nat,
            u,
        ));
        assert(z[k].units[u].events == a[k].units[u].events);
        lemma_host_value_at(h, r1, k, i, u, x);
    }
    lemma_host_values_of(h, r);
}

/// A unit that the host kernel runs is host-built.
proof fn lemma_host_kernel_built<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    p: int,
    i: int,
    u: int,
    x: K::Unit,
)
    requires
        opened_ok::<B, K>(o, c, k),
        0 <= p < o.spec_plans().len() && 0 <= i < o.spec_plans()[p].spec_host_units().len(),
        o.spec_plans()[p].spec_host_units()[i].has(u, HostWork::Kernel(x)),
    ensures
        unit_host_built(c.deployment, p as nat, u),
{
    let (hv, hosts) = (o.spec_plans()[p].spec_host_units(), o.spec_hosts());
    assert(plan_ok::<B, K>(o.spec_plans()[p], c, k, hosts, p)) by {
        reveal(opened_ok);
    }
    assert(hv[i].deployment() == c.deployment && hv[i].plan() == p as nat && host_units_ok::<B, K>(
        hv[i],
        k,
    )) by {
        reveal(plan_ok);
    }
    assert(on_host(c.deployment, p as nat, u, hv[i].host())) by {
        reveal(host_units_ok);
    }
    reveal(on_host);
    let k = contract_of(c.deployment, p as nat, u);
    assert(k.events[0].launches.len() > 0);
    assert(is_host(c.deployment.devices, k.events[0].launches[0].device));
}

/// **All ten rows hold together of a run of this session**, if (a) each result of `given` is right
/// where its unit starts (`results_right`), (b) the bytes that the host reads brought back are the
/// ones that the run of these results had there (`host_reads_match_run`), (c) so are those of each
/// kept slot (`kept_slots_match_run`), and the last hand-over did not fail. Nothing is asked of the
/// logs.
///
/// **No row holds for want of its condition**: our own duties hold of the run, every operation met
/// its integer facts, and so do the conditions about the host's work.
pub(super) proof fn theorem_state_rows<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    ck: Checkpoint<F>,
    w0: Served,
    given: GivenResults,
) -> (w: Served)
    requires
        s.holds() && startup_facts(s, ck) && s.is_run(w0) && w0.r.captured == captures_of(
            &s.session().sides,
        ),
        last_record_placed(s.session().lists.0),
        results_right(job_of(s.session(), w0, given), sources_mem(s.session().sides.ran())),
        host_reads_match_run(job_of(s.session(), w0, given), sources_mem(s.session().sides.ran())),
        kept_slots_match_run(job_of(s.session(), w0, given), sources_mem(s.session().sides.ran())),
    ensures
        s.is_run(w) && w.r.captured == w0.r.captured && w.r.trace == device_trace_of(
            job_of(s.session(), w0, given),
            sources_mem(s.session().sides.ran()),
        ),
        ran_physical(s.session(), w.d, w.r) && device_ok(w.sem, w.d, w.r),
        engine_duties(w.d, w.r) && contracts_apart(w.d, past_run(w.d, w.r))
            && entry_facts_hold_below(w.d, past_run(w.d, w.r), w.r.trace.ops.len() as int),
        host_conditions(w.d, w.r, s.session().sides.ran()),
{
    let w = lemma_trust_assumptions_setup::<P, L, R, F, B, K, W>(s, ck, w0, given);
    lemma_duties_here::<P, L, R, F, B, K, W>(s, ck, w);
    w
}

/// The ten rows, where each given result is right, and what else the proof has shown by then.
pub(super) proof fn lemma_trust_assumptions_setup<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    ck: Checkpoint<F>,
    w0: Served,
    given: GivenResults,
) -> (w: Served)
    requires
        s.holds() && startup_facts(s, ck) && s.is_run(w0) && w0.r.captured == captures_of(
            &s.session().sides,
        ),
        last_record_placed(s.session().lists.0),
        results_right(job_of(s.session(), w0, given), sources_mem(s.session().sides.ran())),
        host_reads_match_run(job_of(s.session(), w0, given), sources_mem(s.session().sides.ran())),
        kept_slots_match_run(job_of(s.session(), w0, given), sources_mem(s.session().sides.ran())),
    ensures
        s.is_run(w) && w.r.captured == w0.r.captured,
        w.r.trace == device_trace_of(
            job_of(s.session(), w0, given),
            sources_mem(s.session().sides.ran()),
        ),
        ran_physical(s.session(), w.d, w.r),
        device_ok(w.sem, w.d, w.r),
        w.d == w0.d && w.sem == w0.sem && units_trace_setup(
            job_of(s.session(), w0, given),
            w.r,
            sources_mem(s.session().sides.ran()),
        ),
{
    let (h, pe, ran) = (s.session(), s.path.startup().served().pe(), s.session().sides.ran());
    let (c, mem0) = (job_of(h, w0, given), sources_mem(ran));
    let k = (s.reads.collected() - 1) as nat;
    let w = lemma_run_with(s, ck, w0, given, mem0);
    lemma_scene(s, ck, w0, given, w, mem0);
    let (d, r) = (w.d, w.r);
    lemma_received(c, r, mem0);
    lemma_host_did(c, r, mem0);
    lemma_kernels(c, r, mem0);
    assert(stayed_in(d, r)) by {
        reveal(stayed_in);
        assert forall|i: int| 0 <= i < r.trace.ops.len() implies #[trigger] op_stayed(d, r, i) by {
            lemma_engine_op(c, r, mem0, i);
        }
    }
    assert(kept_left(d, r)) by {
        reveal(kept_slots_match_run);
        assert(over(c, r, mem0));
    }
    theorem_all_rows(w.sem, d, r, ran);
    reveal(ran_physical);
    w
}

/// **A run that the theorem may start from is there**: the session's own logs and captures, over a
/// trace of no operation. The theorem reads its logs and records alone.
pub(super) proof fn lemma_plain_run<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>) -> (w: Served)
    requires
        s.holds(),
    ensures
        s.is_run(w) && w.r.captured == captures_of(&s.session().sides),
{
    let (p, h, startup) = (s.path.view(), s.session(), s.path.startup());
    let d = startup.served().d();
    let t = DeviceTrace { mem0: Mem { bytes: IMap::empty() }, ops: Seq::empty() };
    assert(path_state(p, d)) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_state(p, d);
    let bodies = lemma_host_values_exist(h, d, t);
    let r = Run {
        step_graph: StepGraph {
            steps: s.handle.steps().step_graph().steps.take(s.ran() as int),
            ..s.handle.steps().step_graph()
        },
        invocations: written(d, p.lists.2, t, bodies),
        ingress: s.took@.values,
        weights: startup.spec_opened_plans().spec_checked_checkpoint().weights(),
        engine_fed: s.took@.fed,
        emitted: s.reads.emitted(),
        trace: t,
        logs: p.sides.logs(),
        sid: p.sides.sid(),
        captured: captures_of(&p.sides),
        given: given_of(&p.sides),
    };
    lemma_path_run(p, d, r, bodies);
    assert(host_values_named(h, r));
    let w = Served { sem: sem_of(startup.served().pe()), d, r, m: s.table@ };
    reveal(ExecutionState::is_run);
    w
}

/// What the two rows about the host, and `device_trace_logged`, ask beside the duties (which have
/// `submissions_at_most_once`, `submitted_launches_ok`, `replays_match` and `comm_ordered`).
// verus-lint: allow(no-new-open-spec): opaque; six named conditions, which the theorem says of its run to whoever calls it.
#[verifier::opaque]
pub open spec fn host_conditions(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    &&& host_buffers_have_one_use(d) && host_entries_own(d, r) && host_works_in_views(d, r, ran)
    &&& names_honest(ran) && sources_apart(ran) && sources_kept(d, r, ran)
}

/// `unfinished_physical` of any run of the session that meets the rows
/// (`theorem::lemma_session_physical`), with the intermediate facts that `lemma_duties_here` reads.
pub(super) proof fn lemma_physical_here<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>)
    requires
        s.holds() && s.is_run(w) && k + 1 == s.reads.collected() && startup_facts(s, ck),
        ran_physical(s.session(), w.d, w.r),
    ensures
        unfinished_physical(w.d, w.r, k) && open_physical(s.session(), w.d, w.r, k),
        session_runs(s.session(), s.path.startup().served().pe(), w.d, w.r) && w.d
            == s.path.startup().served().d(),
        host_work_physical_facts(s.session(), w.d, w.r),
{
    lemma_session_lines::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_session_physical::<P, L, R, F, B, K, W>(s, w, k, ck);
    reveal(physical_facts);
    reveal(open_physical);
    lemma_unfinished(w.d, w.r, k);
}

/// The duties and the integer facts, of any run of the session that meets the rows
/// (`lemma_physical_here` and `producer::lemma_runs_physical`).
pub(super) proof fn lemma_duties_here<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, ck: Checkpoint<F>, w: Served)
    requires
        s.holds() && s.is_run(w) && startup_facts(s, ck),
        ran_physical(s.session(), w.d, w.r),
    ensures
        engine_duties(w.d, w.r) && contracts_apart(w.d, past_run(w.d, w.r))
            && entry_facts_hold_below(w.d, past_run(w.d, w.r), w.r.trace.ops.len() as int),
        host_conditions(w.d, w.r, s.session().sides.ran()),
{
    let (h, o, v) = (s.session(), s.path.startup(), s.path.startup().served());
    let k = (s.reads.collected() - 1) as nat;
    assert(s.reads.collected() >= 1) by {
        reveal(ExecutionState::state_holds);
        reveal(numbers_right);
    }
    lemma_physical_here::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_session_lines::<P, L, R, F, B, K, W>(s, w, k, ck);
    assert(accepted::<L, R>(v, o.step_rule())
        && o.spec_opened_plans().spec_checked_checkpoint().checked::<F, L::Codecs>(
        v.model(),
        v.raw(),
        o.opened_from().load_plan,
        ck.files,
        ck.pins,
    )) by {
        reveal(startup_facts);
    }
    lemma_opened_for::<L, R, B, K, F>(
        v,
        o.step_rule(),
        h,
        (o.spec_opened_plans().spec_checked_checkpoint(), o.opened_from().load_plan, ck),
        w.r,
    );
    lemma_runs_physical(h, v.pe(), w.d, w.r, k);
    let ran = h.sides.ran();
    assert(host_works_fit(w.d, w.r, ran) && names_honest(ran) && sources_apart(ran) && sources_kept(
        w.d,
        w.r,
        ran,
    )) by {
        reveal(host_work_physical_facts);
    }
    lemma_works_in_views(w.d, w.r, ran);
    assert(host_buffers_have_one_use(w.d)) by {
        reveal(plans_accepted);
        lemma_session_runs(h, v.pe(), w.d, w.r);
    }
    reveal(host_conditions);
}

/// An op of the engine's own stayed in its bytes.
proof fn lemma_engine_op(c: SerialRunInputs, w: Run, mem0: Mem, i: int)
    requires
        0 <= i < w.trace.ops.len(),
        units_trace_setup(c, w, mem0) && over(c, w, mem0),
        works_fit(c.d, w, c.ran) && host_units_launch_once(c.d) && host_units_unmixed(c.d),
        forall|h: DeviceId, n: int, e: EventRef|
            is_host(c.d.devices, h) && #[trigger] logged(w.logs, h, n, e) ==> c.ran.contains_key(
                (h, n),
            ),
        !op_engine_built(c.d, w.trace.ops[i]) ==> op_stayed(c.d, w, i),
    ensures
        op_stayed(c.d, w, i),
{
    let o = w.trace.ops[i];
    if unit_host_built(c.d, o.plan, o.unit as int) {
        lemma_host_stayed(c, w, mem0, i);
    } else if o.staged is Some {
        assert(uploads_staged(c.d, w)) by {
            reveal(units_trace_setup);
        }
        lemma_staged_stayed(c, w, mem0, i);
    }
}

/// The run over that trace, with the inner values of the given results.
proof fn lemma_run_with<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    ck: Checkpoint<F>,
    w0: Served,
    given: GivenResults,
    mem0: Mem,
) -> (w: Served)
    requires
        s.holds() && startup_facts(s, ck) && s.is_run(w0) && w0.r.captured == captures_of(
            &s.session().sides,
        ),
    ensures
        s.is_run(w) && w.d == w0.d && w.sem == w0.sem,
        w.r.trace == device_trace_of(job_of(s.session(), w0, given), mem0),
        w.r.captured == w0.r.captured,
        written_so(w.d, w.r) && bodies_fit(job_of(s.session(), w0, given), w.r),
{
    let (p, h, startup) = (s.path.view(), s.session(), s.path.startup());
    let (c, d) = (job_of(h, w0, given), startup.served().d());
    let t = device_trace_of(c, mem0);
    assert(w0.d == d && w0.sem == sem_of(startup.served().pe())) by {
        reveal(ExecutionState::is_run);
    }
    assert(path_state(p, d)) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_state(p, d);
    let b = lemma_host_values_exist(h, d, t);
    let bodies = values_with(c, p.lists.2, b);
    let r = Run {
        step_graph: StepGraph {
            steps: s.handle.steps().step_graph().steps.take(s.ran() as int),
            ..s.handle.steps().step_graph()
        },
        invocations: written(d, p.lists.2, t, bodies),
        ingress: s.took@.values,
        weights: startup.spec_opened_plans().spec_checked_checkpoint().weights(),
        engine_fed: s.took@.fed,
        emitted: s.reads.emitted(),
        trace: t,
        logs: p.sides.logs(),
        sid: p.sides.sid(),
        captured: captures_of(&p.sides),
        given: given_of(&p.sides),
    };
    lemma_path_run(p, d, r, bodies);
    lemma_values_with::<B, K>(h, c, t, b, r);
    let w = Served { sem: sem_of(startup.served().pe()), d, r, m: s.table@ };
    assert(s.is_run(w)) by {
        reveal(ExecutionState::is_run);
    }
    assert(written_so(w.d, w.r)) by {
        reveal(written_so);
        assert(plans_run(d, p.lists.2) && w.r.invocations == written(
            d,
            p.lists.2,
            w.r.trace,
            bodies,
        ));
    }
    lemma_written_shape(d, p.lists.2, t, bodies);
    lemma_written_bodies(d, p.lists.2, t, bodies);
    assert(bodies_fit(c, w.r)) by {
        reveal(bodies_fit);
        assert forall|k: int, u: int|
            0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && is_kernel_unit(
                d,
                r.invocations[k].plan,
                u,
            ) implies (#[trigger] r.invocations[k].units[u]).body_values == c.given[(
            k as nat,
            u as nat,
        )].body by {
            assert(r.invocations[k].plan == p.lists.2[k].plan);
            assert(r.invocations[k].units[u].body_values == bodies(k as nat, u));
        }
    }
    w
}

/// What each run of the session gives of its logs and records, with no row about what ran.
// verus-lint: allow(no-new-open-spec): opaque, and open in serial/ alone, where join and later read its body.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn run_facts(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    &&& log_rules(d, r) && tokens_ok(r) && submissions_at_most_once(r) && replays_match(d, r)
        && uploads_staged(d, r) && args_right(d, r)
    &&& works_fit(d, r, ran)
}

pub(in crate::execution_state) proof fn lemma_run_facts<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, ck: Checkpoint<F>, w: Served)
    requires
        s.holds() && startup_facts(s, ck) && s.is_run(w),
    ensures
        run_facts(w.d, w.r, s.session().sides.ran()),
        session_runs(s.session(), s.path.startup().served().pe(), w.d, w.r) && session_logs(
            s.session(),
            w.d,
            w.r,
        ),
        plans_accepted(s.session().opened.1.raw, s.path.startup().served().pe()),
        names_honest(s.session().sides.ran()),
        sources_unwritten(w.d, w.r, s.session().sides.ran()),
{
    let (h, pe, d, r) = (s.session(), s.path.startup().served().pe(), w.d, w.r);
    let k = (s.reads.collected() - 1) as nat;
    assert(s.reads.collected() >= 1) by {
        reveal(ExecutionState::state_holds);
        reveal(numbers_right);
    }
    lemma_session_lines::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_submitted_launches_match_plans::<P, L, R, F, B, K, W>(s, w, k);
    lemma_session_logs(h, pe, d, r);
    lemma_session_runs(h, pe, d, r);
    lemma_holds_run(&h.sides, &h.steps, d, r);
    lemma_session_at_most_once(&h.sides, &h.steps, d, r);
    lemma_session_replays_match(h, pe, d, r);
    assert(log_rules(d, r)) by {
        reveal(session_logs);
    }
    lemma_planned_copies(d, r, h.sides, h.host, h.opened.0, h.lists);
    // What each use of a host cache slot knew of the ones before it, who else writes one, and that
    // a copy sends a whole one.
    lemma_staging_slots_kept(s, w, k);
    reveal(staging_order_facts);
    lemma_session_uploads_staged(&h.sides, &h.steps, d, r, h.host, h.lists);
    assert(args_right(d, r)) by {
        reveal(record_physical_facts);
        lemma_records_args(d, r);
        reveal(args_right);
        assert forall|q: int| 0 <= q < r.invocations.len() implies args_ok(
            d,
            (#[trigger] r.invocations[q]).plan,
            r.invocations[q].args,
        ) && r.invocations[q].plan < d.plans.len() by {
            assert(invocation_args_ok(d, r.invocations[q]));
        }
    }
    assert(plans_accepted(h.opened.1.raw, pe)) by {
        reveal(startup_facts);
        reveal(opened_with);
    }
    assert(sources_right(h, w)) by {
        assert(s.run_holds(w));
        reveal(ExecutionState::run_holds);
    }
    reveal(sources_right);
    reveal(run_facts);
}

/// The order of the run, from its logs.
proof fn lemma_order_scene(c: SerialRunInputs, w: Run, mem0: Mem)
    requires
        over(c, w, mem0) && tokens_ok(w),
        // Nothing is left out of the trace that was handed over.
        forall|e: EventRef| #[trigger] any_part(c.r)(e) ==> can_run(c.d, c.r)(e),
    ensures
        order_facts(c.d, w),
{
    let (d, pick) = (c.d, can_run(c.d, c.r));
    let act = does(c);
    lemma_does_whole(c);
    assert(log_rules(d, c.r) && log_rules(d, w) && alike(c.r, w) && w.trace == serial_device_trace(
        c.r,
        pick,
        act,
        mem0,
    )) by {
        reveal(over);
    }
    theorem_over_device_trace(d, c.r, w, act, mem0);
    lemma_serial_memory(d, c.r, pick, act, mem0);
    lemma_ran(c.r, pick);
    assert(in_ref_order(w)) by {
        reveal(in_ref_order);
        assert forall|i: int| 0 <= i < w.trace.ops.len() implies op_ref(#[trigger] w.trace.ops[i])
            == ran(c.r, pick)[i] && w.trace.ops[i].unfinished == ISet::<DeviceId>::empty() by {
            lemma_op(c.r, pick, act, mem0, i);
        }
    }
    assert(dones_ran(d, w)) by {
        reveal(dones_ran);
        assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
            logged(w.logs, x, n, e) implies op_present(w, e) by {
            lemma_is_logged(c.r.logs, x, n, e);
            assert(any_part(c.r)(e));
            assert(pick(e));
        }
        assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
            knew_done(w, x, n, e, y) implies op_present(w, e) by {
            reveal(knew_done);
            reveal(tokens_ok);
            let num = choose|num: nat| #[trigger] knew(w, x, n, Know::Done(w.sid, num, e, y));
            assert(knew(w, x, n, Know::Done(w.sid, num, e, y)));
            let n0 = choose|n0: int| #[trigger]
                logged(w.logs, y, n0, e) && entry_num(w.logs[y][n0]) == num;
            assert(logged(w.logs, y, n0, e));
        }
    }
    reveal(order_facts);
}

/// Everything that the lemmas of `serial/` take, from the invariant and verified startup.
proof fn lemma_scene<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    ck: Checkpoint<F>,
    w0: Served,
    given: GivenResults,
    w: Served,
    mem0: Mem,
)
    requires
        s.holds() && startup_facts(s, ck) && s.is_run(w0) && s.is_run(w),
        last_record_placed(s.session().lists.0) && results_right(
            job_of(s.session(), w0, given),
            mem0,
        ),
        w.d == w0.d && w.sem == w0.sem && w.r.trace == device_trace_of(
            job_of(s.session(), w0, given),
            mem0,
        ) && w.r.captured == w0.r.captured,
        written_so(w.d, w.r) && bodies_fit(job_of(s.session(), w0, given), w.r),
        mem0 == sources_mem(s.session().sides.ran()),
    ensures
        ({
            let (c, r, ran) = (job_of(s.session(), w0, given), w.r, s.session().sides.ran());
            &&& over(c, r, mem0) && units_trace_setup(c, r, mem0) && order_facts(c.d, r)
            &&& replays_match(c.d, r) && replays_match(c.d, c.r) && host_units_launch_once(c.d)
                && names_honest(ran) && holds_sources(c.d, ran, mem0)
            &&& works_fit(c.d, r, ran) && host_units_unmixed(c.d)
            &&& forall|h: DeviceId, n: int, e: EventRef|
                is_host(c.d.devices, h) && #[trigger] logged(r.logs, h, n, e) ==> ran.contains_key(
                    (h, n),
                )
            &&& forall|k: (DeviceId, int)| #[trigger] ran.contains_key(k) ==> slot_filled(ran[k])
        }),
{
    let (h, pe) = (s.session(), s.path.startup().served().pe());
    let (c, d, r, ran) = (job_of(h, w0, given), w.d, w.r, h.sides.ran());
    lemma_run_facts::<P, L, R, F, B, K, W>(s, ck, w0);
    lemma_run_facts::<P, L, R, F, B, K, W>(s, ck, w);
    lemma_alike(h, d, w0.r, r);
    lemma_session_runs(h, pe, d, r);
    lemma_session_runs(h, pe, d, w0.r);
    lemma_records_are(h.lists.2, r);
    lemma_records_are(h.lists.2, w0.r);
    reveal(run_facts);
    lemma_whole_runs::<P, L, R, F, B, K, W>(s, ck, w0, given);
    lemma_over_from(h, c, w0, w, mem0);
    lemma_order_scene(c, r, mem0);
    assert(host_units_launch_once(d) && copies_checked(d)) by {
        reveal(plans_accepted);
    }
    assert(seal_physical(d)) by {
        reveal(plans_accepted);
    }
    lemma_uploads_alone(d);
    assert(units_trace_setup(c, r, mem0)) by {
        reveal(units_trace_setup);
    }
    lemma_host_trace_setup(h, pe, d, r);
    assert(holds_sources(d, ran, mem0)) by {
        assert forall|k: (DeviceId, int), a: Addr|
            ran.contains_key(k) && #[trigger] source_byte(ran[k], a) is Some implies is_host(
            d.devices,
            a.device,
        ) by {
            reveal(sources_unwritten);
            reveal(all_sources_in);
        }
        lemma_sources_mem(d, ran);
    }
}

/// **Every event of a whole state that has a part in a log can run**, a unit without host code runs
/// whole, and the facts of `w0` that this takes.
pub(super) proof fn lemma_whole_runs<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, ck: Checkpoint<F>, w0: Served, given: GivenResults)
    requires
        s.holds() && startup_facts(s, ck) && s.is_run(w0) && last_record_placed(
            s.session().lists.0,
        ),
    ensures
        forall|e: EventRef| #[trigger] any_part(w0.r)(e) ==> can_run(w0.d, w0.r)(e),
        session_runs(s.session(), s.path.startup().served().pe(), w0.d, w0.r) && session_logs(
            s.session(),
            w0.d,
            w0.r,
        ),
        plans_accepted(s.session().opened.1.raw, s.path.startup().served().pe()) && seal_physical(
            w0.d,
        ),
        units_whole(job_of(s.session(), w0, given)),
{
    let (h, pe, d) = (s.session(), s.path.startup().served().pe(), w0.d);
    lemma_run_facts::<P, L, R, F, B, K, W>(s, ck, w0);
    lemma_session_runs(h, pe, d, w0.r);
    let all = |e: EventRef| true;
    assert(log_rules(d, w0.r)) by {
        reveal(run_facts);
    }
    assert forall|e: EventRef| #[trigger] all(e) && any_part(w0.r)(e) implies all_parts(
        d,
        w0.r,
        e,
    ) by {
        lemma_whole_events(h, pe, d, w0.r, e);
    }
    lemma_all_can_run(d, w0.r, all);
    assert forall|e: EventRef| #[trigger] any_part(w0.r)(e) implies can_run(d, w0.r)(e) by {
        assert(all(e));
    }
    assert(seal_physical(d)) by {
        reveal(plans_accepted);
    }
    lemma_units_whole(h, pe, job_of(h, w0, given));
}

/// `over`, from what it says.
proof fn lemma_over_from<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    c: SerialRunInputs,
    w0: Served,
    w: Served,
    mem0: Mem,
)
    requires
        c == job_of(h, w0, c.given) && w.d == w0.d,
        w.r.trace == device_trace_of(c, mem0) && w.r.captured == w0.r.captured && alike(w0.r, w.r)
            && written_so(w.d, w.r),
        log_rules(w.d, w0.r) && log_rules(w.d, w.r) && submissions_at_most_once(w.r),
        forall|k: int|
            0 <= k < w.r.invocations.len() ==> (#[trigger] w.r.invocations[k]).args
                == w0.r.invocations[k].args,
    ensures
        over(c, w.r, mem0),
{
    lemma_does_whole(c);
    theorem_over_device_trace(c.d, c.r, w.r, does(c), mem0);
    reveal(over);
}

/// A unit without host code runs whole, where the last hand-over did not fail: each of its parts is
/// on a GPU, and each was handed over.
proof fn lemma_units_whole<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    c: SerialRunInputs,
)
    requires
        plans_accepted(h.opened.1.raw, pe) && session_runs(h, pe, c.d, c.r) && session_logs(
            h,
            c.d,
            c.r,
        ) && last_record_placed(h.lists.0),
        forall|e: EventRef| #[trigger] any_part(c.r)(e) ==> can_run(c.d, c.r)(e),
        seal_physical(c.d),
    ensures
        units_whole(c),
{
    reveal(units_whole);
    lemma_can_run_closed(c.d, c.r);
    assert forall|e: EventRef, e2: EventRef| #[trigger]
        can_run(c.d, c.r)(e) && #[trigger] in_range(c.r.invocations, e2) && e2.step == e.step
            && e2.unit == e.unit && !unit_host_built(
            c.d,
            c.r.invocations[e.step as int].plan,
            e.unit as int,
        ) implies can_run(c.d, c.r)(e2) by {
        let (q, u) = (c.r.invocations[e.step as int].plan, e.unit as int);
        let k = contract_of(c.d, q, u);
        assert(is_event(c.d, c.r, e));
        assert(is_event(c.d, c.r, e2)) by {
            reveal(session_logs);
            lemma_steps_shape(c.d, c.r);
        }
        lemma_event_launched_here(c.d, q, u, e2.local as int);
        let x = k.events[e2.local as int].launches[0].device;
        assert(launched_on(event_of(c.d, c.r, e2), x));
        assert(parts(c.d, c.r, e2).contains(x));
        assert(!is_host(c.d.devices, x));
        lemma_gpu_part_logged(h, pe, c.d, c.r, e2, x);
        assert(any_part(c.r)(e2));
    }
}

/// A sealed plan's event has a launch.
pub(super) proof fn lemma_event_launched_here(d: Deployment, q: nat, u: int, j: int)
    requires
        seal_physical(d) && q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= j
            < contract_of(d, q, u).events.len(),
    ensures
        contract_of(d, q, u).events[j].launches.len() > 0,
{
    lemma_launched_int(d, q as int, u, j);
}

/// The same over an `int` plan index, as the seal says it.
proof fn lemma_launched_int(d: Deployment, q: int, u: int, j: int)
    requires
        events_touch_own_devices(d) && 0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len()
            && 0 <= j < contract_of(d, q as nat, u).events.len(),
    ensures
        contract_of(d, q as nat, u).events[j].launches.len() > 0,
{
}

/// The host's entries and their work.
pub(super) proof fn lemma_host_trace_setup<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
)
    requires
        session_runs(h, pe, d, r),
    ensures
        host_units_unmixed(d),
        forall|x: DeviceId, n: int, e: EventRef|
            is_host(d.devices, x) && #[trigger] logged(r.logs, x, n, e)
                ==> h.sides.ran().contains_key((x, n)),
        forall|k: (DeviceId, int)| #[trigger]
            h.sides.ran().contains_key(k) ==> slot_filled(h.sides.ran()[k]),
{
    lemma_session_runs(h, pe, d, r);
    lemma_holds_run(&h.sides, &h.steps, d, r);
    let s = h.sides;
    assert forall|x: DeviceId, n: int, e: EventRef|
        is_host(d.devices, x) && #[trigger] logged(r.logs, x, n, e) implies s.ran().contains_key(
        (x, n),
    ) by {
        let j = lemma_host_row(s, d, r.logs, x);
        s.lemma_ran_logged(r.logs, j, n, e);
    }
    assert forall|k: (DeviceId, int)| #[trigger] s.ran().contains_key(k) implies slot_filled(
        s.ran()[k],
    ) by {
        let j = s.lemma_ran_only(k);
        s.lemma_owner_ran_len(j);
        s.lemma_owner_filled(j, k.1);
    }
}

/// The host side whose log stands at host `x`.
pub(super) proof fn lemma_host_row<B: Backend>(
    s: Sides<B>,
    d: Deployment,
    logs: IMap<DeviceId, SubmitLog>,
    x: DeviceId,
) -> (j: int)
    requires
        s.logs_are(logs) && logs.contains_key(x) && is_host(d.devices, x),
        forall|i: int|
            0 <= i < s.devices().len() ==> is_device(d, (#[trigger] s.devices()[i]).view().device),
    ensures
        0 <= j < s.hosts().len() && s.hosts()[j].host() == x,
{
    reveal(Sides::logs_are);
    assert forall|i: int| 0 <= i < s.devices().len() implies (
    #[trigger] s.devices()[i]).view().device != x by {
        assert(is_device(d, s.devices()[i].view().device));
    }
    choose|j: int| 0 <= j < s.hosts().len() && #[trigger] s.hosts()[j].host() == x
}

} // verus!
