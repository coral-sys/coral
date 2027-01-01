//! **The claim with the device's own story in it** (`theorem_story_is_a_run`), for a session over
//! any device that tells its story by its driver's calls ([`TellsItsStory`]).
//!
//! `release_claim` holds of every session, but its lines on safety and values begin with "if the
//! assumptions about devices, host and kernels hold of the run". Here all ten assumptions, about
//! devices, the host and the kernels, are shown, of the run that the device's story writes down:
//! there is such a run, the trace can be it, and it was physically safe. What a program computed
//! inside is left to whoever knows it: the statement is about every choice of these values.
//!
//! `story_is_a_run` is the one function here that is running code. It runs nothing and no server
//! calls it. It is there because a type invariant, the session's own, can be asked for by running
//! code alone (`CheckedExecution::known_by_invariant`); what it finds there it hands to the
//! theorem.
//!
//! What stays a condition of the statement, and who has to give it: `on_one_device` and
//! `none_sent_back`, the start of the target; `programs_believed`, the assumptions
//! `xla-program-contract` and `xla-program-kinds`; `ends_were_told`, the assumption `observe-done`,
//! and `reads_were_of_slots`, the assumption `record-op`, each as a formula about the logs; and
//! `copies_checked`, which is no belief: that no program copies floats is a fact of the plans'
//! data, for the start to check.
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::declared::{programs_declared, receives};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::exact::{copies_checked, copies_declared, theorem_copies_by_did};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::history::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::keeps_events::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::kinds::{all_kinds_true, did_by, theorem_declared_by_did};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::known::{known_ends_told, reads_give_what_was_put};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::mem_of;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::noted::{calls_in_log, log_tells, theorem_noted};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::told::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::whole::*;
use coral_backend_compiled_records::tells::TellsItsStory;
use coral_runtime_execution::session::control::PageReusePolicy;
use coral_runtime_table_checks::session_library::SessionLibrary;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::by_invariant::{
    can_run_over, invariant_says, log_rules_kept,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::serial::can::none_sent_back;
use coral_runtime_session::execution_state::checked_execution::CheckedExecution;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::ExecutionState;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::Device;
use coral_runtime_plugin::plugin::backend::HostKernel;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::eager::EagerBackend;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::seen::{log_and_in_flight, of_gpu, of_host, world_is};
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{
    optimized_graph_explains_run, release_claim, run_serves, submitted_work_follows_plans,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::decisions::emitted_decisions_match;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{host_entries_own, host_works_in_views};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::item_ok;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use coral_spec::execution::session::PinnedFiles;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{
    calls_ok, execution_assumptions, executions_match_trace, kernel_assumption, run_of,
    SessionTrace,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::{written, BodyValues};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Env};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::all_runs::all_answered;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqId, Served};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::all_clients_on;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    client_output_valid_in_trace, fed_by_own_steps, inputs_whole, read_run, reads_own,
    serve_holds_as_read, table_asked,
};
#[cfg(verus_keep_ghost)]
use crate::copies::*;
#[cfg(verus_keep_ghost)]
use crate::host_work::*;
#[cfg(verus_keep_ghost)]
use crate::kernels::{lemma_kernels_ok, units_ground, Ground};
#[cfg(verus_keep_ghost)]
use crate::lone::lemma_logged_lone;
#[cfg(verus_keep_ghost)]
use crate::made::*;
#[cfg(verus_keep_ghost)]
use crate::one_device::*;
#[cfg(verus_keep_ghost)]
use crate::own_values::*;
#[cfg(verus_keep_ghost)]
use crate::reads::*;
#[cfg(verus_keep_ghost)]
use crate::replayed::{lemma_names_events, written_over};
#[cfg(verus_keep_ghost)]
use crate::rows::*;
#[cfg(verus_keep_ghost)]
use crate::uploads::*;
use vstd::prelude::*;

verus! {

// verus-lint: allow(bytes): a file is named by its digest
// verus-lint: allow(no-new-open-spec): a function of the device's trait, as the value that the model asks for
/// What the driver's word of an end carries: if the arrays were of the kinds that the file takes,
/// the file did what it does.
pub open spec fn did_of<X: TellsItsStory>() -> spec_fn(Seq<u8>, RanLists) -> bool {
    did_by(
        |file: Seq<u8>| X::file_takes(file),
        |file: Seq<u8>, ran: RanLists| X::file_ran(file, ran),
    )
}

/// **What is believed of the programs of the device's table**: each keeps to every event that
/// launches it (assumption `xla-program-contract`), hands on whole numbers exactly
/// (a part of `kernel-contracts`), and its data name the kinds that its file takes
/// (`xla-program-kinds`). `cx`: what the plans' number formats mean.
#[verifier::opaque]
pub open spec fn programs_believed<X: TellsItsStory>(
    d: Deployment,
    table: Seq<ProgramData>,
    cx: CodecEnv,
) -> bool {
    &&& programs_declared(d, table, |file: Seq<u8>, ran: RanLists| X::file_ran(file, ran))
    &&& copies_declared(d, table, cx, |file: Seq<u8>, ran: RanLists| X::file_ran(file, ran))
    &&& all_kinds_true(table, |file: Seq<u8>| X::file_takes(file))
}

/// **Run `w` is the one that the device's story writes down**, as the history `h`: the session's
/// trace can be it, `h` follows the story and has the whole of the logs that can be written down,
/// the host's work stands in it as the session noted it, and what the hosts' units were given to
/// read lay there from the start.
#[verifier::opaque]
pub open spec fn told_run<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    X: TellsItsStory,
    K: HostKernel<EagerBackend<X>>,
    W: Send + Sync,
>(
    s: ExecutionState<'a, P, L, R, F, EagerBackend<X>, K, W>,
    pins: PinnedFiles,
    w: Served,
    h: History,
) -> bool {
    let (t, b) = (s.trace(pins), s.devices()[0].inner().told());
    &&& run_of(t, w)
    &&& written_down(t.opened.d, b, w.r, h) && written_in_full(t.opened.d, b, w.r, h)
    &&& host_work_noted(t.opened.d, w.r, h, t.world.ran) && sources_lie(
        t.opened.d,
        w.r,
        t.world.ran,
        mem_of(h.start),
    )
}

/// The session has one device, and the plan's table has that one beside hosts.
#[verifier::opaque]
pub open spec fn on_one_device<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    X: TellsItsStory,
    K: HostKernel<EagerBackend<X>>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, EagerBackend<X>, K, W>, pins: PinnedFiles) -> bool {
    &&& s.devices().len() == 1
    &&& one_device_table(s.trace(pins).opened.d, s.devices()[0].view().device)
}

/// **Whatever a log of the session knows to have ended on the device, the driver told of**
/// (`known_ends_told`): assumption `observe-done`, of this device.
#[verifier::opaque]
pub open spec fn ends_were_told<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    X: TellsItsStory,
    K: HostKernel<EagerBackend<X>>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, EagerBackend<X>, K, W>, pins: PinnedFiles) -> bool {
    forall|w: Served| #[trigger]
        run_of(s.trace(pins), w) ==> known_ends_told(w.r, s.devices()[0].inner().told())
}

/// **What the host read out of a slot is what was last put there** (`reads_give_what_was_put`):
/// assumption `record-op`, of this session.
#[verifier::opaque]
pub open spec fn reads_were_of_slots<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    X: TellsItsStory,
    K: HostKernel<EagerBackend<X>>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, EagerBackend<X>, K, W>, pins: PinnedFiles) -> bool {
    forall|w: Served| #[trigger]
        run_of(s.trace(pins), w) ==> reads_give_what_was_put(
            w.r,
            s.devices()[0].inner().told(),
            s.trace(pins).world.ran,
        )
}

/// **What holds of run `w`, which the story writes down: all ten assumptions, and with them all
/// that the claim says under them** (`run_serves`): it was physically safe; the graph that the
/// server runs explains its values, also as the claim reads the run where a step took its token on
/// the device; and no output was emitted after devices decided differently. Nothing that the claim
/// says under an "if" is left out: `lemma_claim_follows` is red as soon as the claim says more.
// verus-lint: allow(no-new-open-spec): what the theorem concludes; a reader of it has to see it
pub open spec fn assumed_and_safe(t: SessionTrace, w: Served) -> bool {
    &&& execution_assumptions(t, w.r) && kernel_assumption(t, w.r) && physical_safety_holds(
        t.opened.d,
        read_run(t, w).r,
    )
    &&& optimized_graph_explains_run(t.opened.sem, t.opened.d, read_run(t, w).r)
    &&& serve_holds_as_read(t, w) && emitted_decisions_match(t, w)
}

/// **What the clients of the session read** (`all_clients_on`), said of every run that the story
/// writes down, with no "if" about its devices, host or kernels: there is one number for each value
/// of the served graph that a clean output was computed from, and what any client read of such
/// outputs lies on them. As in the claim, nothing is said of an output that was computed from a
/// miss or a fault.
#[verifier::opaque]
pub open spec fn clients_answered<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    X: TellsItsStory,
    K: HostKernel<EagerBackend<X>>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, EagerBackend<X>, K, W>, pins: PinnedFiles) -> bool {
    forall|w: Served, h: History| #[trigger]
        told_run(s, pins, w, h) ==> exists|env: Env| #[trigger]
            all_clients_on(s.trace(pins), w, env)
}

/// **The device's story is written down as `h`, and each run over it is right**, whatever its
/// programs computed on the way to their outputs: for every choice of the units' inner values that
/// is the host's own where the host computes (`hosts_own`), the run with these values
/// (`run_with`) is the one that `h` writes down, meets all ten assumptions, was physically safe,
/// and is explained. There is such a choice, so this is said of at least one run.
#[verifier::opaque]
pub open spec fn written_as<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    X: TellsItsStory,
    K: HostKernel<EagerBackend<X>>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, EagerBackend<X>, K, W>, pins: PinnedFiles, h: History) -> bool {
    let t = s.trace(pins);
    &&& exists|v: BodyValues| #[trigger] hosts_own(t, trace_of(h), v)
    &&& forall|v: BodyValues| #[trigger]
        hosts_own(t, trace_of(h), v) ==> told_run(s, pins, run_with(t, trace_of(h), v), h)
            && assumed_and_safe(t, run_with(t, trace_of(h), v))
}

/// **What the theorem concludes** (`theorem_story_is_a_run`): the device's story can be written
/// down, and every run over it meets all ten assumptions, was physically safe, and is explained
/// (`written_as`). No condition about these runs is left.
#[verifier::opaque]
pub open spec fn told_and_safe<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    X: TellsItsStory,
    K: HostKernel<EagerBackend<X>>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, EagerBackend<X>, K, W>, pins: PinnedFiles) -> bool {
    exists|h: History| #[trigger] written_as(s, pins, h)
}

// ---------------------------------------------------------------- What is known, and what is open
/// What `CheckedExecution::known_by_invariant` says of a session, as one name: its handles are well
/// formed and hold what its trace says, its hosts are hosts, its plans are sealed, its logs keep
/// the rules, and its trace can be a run over any device trace.
#[verifier::opaque]
pub open spec fn known<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    X: TellsItsStory,
    K: HostKernel<EagerBackend<X>>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, EagerBackend<X>, K, W>, pins: PinnedFiles) -> bool {
    let (t, x) = (s.trace(pins), s.startup().served().raw());
    &&& forall|i: int| 0 <= i < s.devices().len() ==> (#[trigger] s.devices()[i]).wf()
    &&& world_is(t.world, t.world.sid, s.devices(), s.host_rows())
    &&& forall|j: int|
        0 <= j < s.host_rows().len() ==> is_host(
            t.opened.d.devices,
            (#[trigger] s.host_rows()[j]).host(),
        ) && s.host_rows()[j].wf()
    &&& t.opened.d == x.den() && seal_physical(x.den()) && copies_ok(x) && input_bounds_ok(x)
    &&& host_static::host_units_launch_once(x.den())
    &&& forall|w: Served| #[trigger] run_of(t, w) ==> log_rules_kept(t.opened.d, w.r, t.world.ran)
    &&& forall|over: DeviceTrace| #[trigger] can_run_over(t, over)
}

/// All that this file asks of a session is in what its invariant says (`invariant_says`).
pub proof fn lemma_known<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    X: TellsItsStory,
    K: HostKernel<EagerBackend<X>>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, EagerBackend<X>, K, W>, pins: PinnedFiles)
    requires
        invariant_says(s),
    ensures
        s.holds() && known(s, pins) && release_claim(s.trace(pins)),
{
    reveal(invariant_says);
    reveal(known);
}

/// Call `i` of the history, a program, received what its event's launch receives at the memory
/// where it began.
proof fn lemma_call_received(d: Deployment, t: ToldDevice, r: Run, h: History, i: int)
    requires
        calls_ok(d, r),
        seal_physical(d),
        written_down(d, t, r, h),
        !is_host(d.devices, t.dev),
        0 <= i < h.acts.len(),
        h.acts[i].work is Program,
    ensures
        receives(
            h.acts[i].event,
            h.acts[i].args,
            LaunchAt {
                dev: t.dev,
                m: mem_of(laid_before(h, i)),
                sent: t.story.entries[entries_before(h, i)].sent,
            },
        ),
{
    lemma_call_words(d, t, r, h, i, mem_of(laid_before(h, i)));
}

/// **Each launch received what its event's launch receives** (`launches_received`): its words are
/// the launch's, and no word of them hangs on memory. So no promise of the backend is needed.
proof fn lemma_received(d: Deployment, t: ToldDevice, r: Run, h: History)
    requires
        calls_ok(d, r),
        seal_physical(d),
        written_down(d, t, r, h),
        !is_host(d.devices, t.dev),
    ensures
        launches_received(t, h),
{
    reveal(launches_received);
    assert forall|i: int|
        0 <= i < h.acts.len() && (#[trigger] h.acts[i]).work is Program implies receives(
        h.acts[i].event,
        h.acts[i].args,
        LaunchAt {
            dev: t.dev,
            m: mem_of(laid_before(h, i)),
            sent: t.story.entries[entries_before(h, i)].sent,
        },
    ) by {
        lemma_call_received(d, t, r, h, i);
    }
}

/// The story is right by the driver's calls.
// verus-lint: allow(no-new-open-spec): a name for one part of `keeps_story`
pub open spec fn story_is_right(t: ToldDevice) -> bool {
    coral_backend_compiled_model::story::story_right(t.table, t.calls, t.dev, t.story)
}

// ---------------------------------------------------------------- The composition
/// What the session's world says of its one device: its log is the handle's, and nothing was
/// captured.
proof fn lemma_one_log<X: TellsItsStory>(
    d: Deployment,
    w: coral_spec::execution::session::SubmissionRecords,
    devs: Seq<EagerBackend<X>>,
    hosts: Seq<coral_runtime_plugin::plugin::host::HostSide>,
    r: Run,
)
    requires
        world_is(w, w.sid, devs, hosts),
        devs.len() == 1,
        devs[0].wf(),
        forall|j: int| 0 <= j < hosts.len() ==> is_host(d.devices, (#[trigger] hosts[j]).host()),
        one_device_table(d, devs[0].view().device),
        launches_in_table(d),
        r.logs == w.logs && r.captured == w.captured,
    ensures
        one_queue(d, r, devs[0].view().device),
        r.logs.contains_key(devs[0].view().device),
        r.logs[devs[0].view().device] == log_and_in_flight(devs[0].view()),
{
    let dev = devs[0].view().device;
    devs[0].lemma_inner();
    reveal(world_is);
    reveal(of_gpu);
    reveal(of_host);
    assert forall|x: DeviceId| #[trigger] r.logs.contains_key(x) && !is_host(d.devices, x) implies x
        == dev by {
        assert(of_gpu(devs, x) || of_host(hosts, x));
    }
    assert(r.captured =~= IMap::<(DeviceId, nat), RecordedGraph>::empty()) by {
        assert forall|k: (DeviceId, nat)| !#[trigger] r.captured.contains_key(k) by {
            if r.captured.contains_key(k) {
                assert(of_gpu(devs, k.0));
                assert(k == (devs[0].view().device, k.1));
            }
        }
    }
    lemma_plans_on_one_device(d, dev);
    assert(!is_host(d.devices, dev)) by {
        reveal(one_device_table);
    }
    lemma_one_queue(d, r, dev);
}

/// **The session noted the work of each entry of a host's log, and each unit's slot lies on that
/// host.** The side of a host keeps both.
proof fn lemma_hosts_noted<X: TellsItsStory>(
    d: Deployment,
    w: coral_spec::execution::session::SubmissionRecords,
    devs: Seq<EagerBackend<X>>,
    hosts: Seq<coral_runtime_plugin::plugin::host::HostSide>,
    r: Run,
)
    requires
        world_is(w, w.sid, devs, hosts),
        devs.len() == 1,
        !is_host(d.devices, devs[0].view().device),
        forall|j: int| 0 <= j < hosts.len() ==> (#[trigger] hosts[j]).wf(),
        r.logs == w.logs,
    ensures
        host_logs_noted(d, r, w.ran),
{
    reveal(host_logs_noted);
    reveal(world_is);
    reveal(of_gpu);
    reveal(of_host);
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) && is_host(d.devices, x) implies w.ran.contains_key((x, n))
        && match w.ran[(x, n)] {
        coral_spec::execution::host::HostWorkEntry::Unit { dst, after, .. } => dst.device() == x
            && after.len() == dst.len,
        _ => true,
    } by {
        assert(of_gpu(devs, x) || of_host(hosts, x));
        let j = choose|j: int| 0 <= j < hosts.len() && (#[trigger] hosts[j]).host() == x;
        let side = hosts[j];
        side.lemma_ran_len();
        assert(w.logs[x] == side.log() && 0 <= n < side.ran().len());
        assert(w.ran.contains_key((side.host(), n)));
        assert(w.ran[(side.host(), n)] == side.ran()[n]);
        side.lemma_ran_filled(n);
        side.lemma_ran_here(n);
    }
}

/// Each launch of a sealed plan is on a device of its table.
proof fn lemma_launches_in_table(d: Deployment)
    requires
        seal_physical(d),
    ensures
        launches_in_table(d),
{
    assert(devices_ok(d));
    reveal(devices_ok);
    reveal(launches_in_table);
}

/// What of the device's log and handles both halves of the statement start from.
proof fn lemma_grounds<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    X: TellsItsStory,
    K: HostKernel<EagerBackend<X>>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, EagerBackend<X>, K, W>, pins: PinnedFiles, w: Served)
    requires
        known(s, pins),
        on_one_device(s, pins),
        run_of(s.trace(pins), w),
    ensures
        ({
            let (t, x) = (s.trace(pins), s.startup().served().raw());
            let (b, dev) = (s.devices()[0].inner().told(), s.devices()[0].view().device);
            &&& b.dev == dev && w.r.logs.contains_key(dev)
            &&& keeps_story(b, w.r.logs[dev], did_of::<X>())
            &&& one_queue(t.opened.d, w.r, dev) && !is_host(t.opened.d.devices, dev)
            &&& t.opened.d == x.den() && seal_physical(x.den()) && plans_have_contracts(x.den())
            &&& copies_ok(x) && input_bounds_ok(x)
        }),
{
    let t = s.trace(pins);
    reveal(on_one_device);
    reveal(known);
    s.devices()[0].lemma_inner();
    s.devices()[0].inner().lemma_told();
    assert(w.r.logs == t.world.logs && w.r.captured == t.world.captured) by {
        reveal(run_of);
    }
    lemma_launches_in_table(t.opened.d);
    lemma_one_log(t.opened.d, t.world, s.devices(), s.host_rows(), w.r);
    reveal(one_queue);
}

/// **The story can be written down**, and each run over it, with any inner values that are the
/// host's own where the host computes, is one that the trace can be.
proof fn lemma_told_history<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    X: TellsItsStory,
    K: HostKernel<EagerBackend<X>>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, EagerBackend<X>, K, W>, pins: PinnedFiles) -> (h: History)
    requires
        s.holds(),
        known(s, pins),
        release_claim(s.trace(pins)),
        on_one_device(s, pins),
        ends_were_told(s, pins),
    ensures
        exists|v: BodyValues| #[trigger] hosts_own(s.trace(pins), trace_of(h), v),
        forall|v: BodyValues| #[trigger]
            hosts_own(s.trace(pins), trace_of(h), v) ==> told_run(
                s,
                pins,
                run_with(s.trace(pins), trace_of(h), v),
                h,
            ),
{
    let (t, b) = (s.trace(pins), s.devices()[0].inner().told());
    let d = t.opened.d;
    assert(exists|w: Served| #[trigger] run_of(t, w)) by {
        reveal(release_claim);
    }
    let w0 = choose|w: Served| #[trigger] run_of(t, w);
    lemma_grounds(s, pins, w0);
    assert(w0.r.logs == t.world.logs) by {
        reveal(run_of);
    }
    assert(host_logs_noted(d, w0.r, t.world.ran)) by {
        reveal(known);
        reveal(on_one_device);
        reveal(one_device_table);
        lemma_hosts_noted(d, t.world, s.devices(), s.host_rows(), w0.r);
    }
    assert(calls_ok(d, w0.r)) by {
        reveal(release_claim);
        reveal(run_serves);
    }
    assert(host_static::host_units_launch_once(d) && submitted_launches_ok(d, w0.r)
        && host_entries_own(d, w0.r)) by {
        reveal(known);
        reveal(log_rules_kept);
    }
    assert(log_tells(b, w0.r.logs[b.dev])) by {
        reveal(keeps_story);
    }
    lemma_logged_lone(d, b, w0.r);
    assert(can_be_written(d, b, w0.r, t.world.ran)) by {
        reveal(known);
        reveal(log_rules_kept);
        reveal(can_be_written);
        reveal(keeps_story);
        reveal(ends_were_told);
    }
    let h = lemma_history_made(d, b, w0.r, t.world.ran);
    assert(can_run_over(t, trace_of(h))) by {
        reveal(known);
    }
    let _own = lemma_own_values(t, trace_of(h));
    assert forall|v: BodyValues| #[trigger] hosts_own(t, trace_of(h), v) implies told_run(
        s,
        pins,
        run_with(t, trace_of(h), v),
        h,
    ) by {
        reveal(run_with);
        let w = run_with(t, trace_of(h), v);
        lemma_run_with(t, w0, trace_of(h), v);
        lemma_one_trace_names(t, w0, w);
        reveal(told_run);
    }
    h
}

/// **The ten assumptions hold of the run that the story writes down.**
proof fn lemma_told_run_assumed<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    X: TellsItsStory,
    K: HostKernel<EagerBackend<X>>,
    W: Send + Sync,
>(
    s: ExecutionState<'a, P, L, R, F, EagerBackend<X>, K, W>,
    pins: PinnedFiles,
    w: Served,
    h: History,
)
    requires
        s.holds(),
        known(s, pins),
        release_claim(s.trace(pins)),
        on_one_device(s, pins),
        programs_believed::<X>(
            s.trace(pins).opened.d,
            s.devices()[0].inner().told().table,
            s.trace(pins).opened.sem.codecs,
        ),
        copies_checked(s.trace(pins).opened.d, s.devices()[0].inner().told().table),
        reads_were_of_slots(s, pins),
        none_sent_back(s.trace(pins).opened.d),
        told_run(s, pins, w, h),
    ensures
        execution_assumptions(s.trace(pins), w.r),
        kernel_assumption(s.trace(pins), w.r),
        run_serves(s.trace(pins), w),
{
    let (t, x) = (s.trace(pins), s.startup().served().raw());
    let (d, r, dev) = (t.opened.d, w.r, s.devices()[0].view().device);
    let b = s.devices()[0].inner().told();
    reveal(told_run);
    lemma_grounds(s, pins, w);
    assert(run_serves(t, w)) by {
        reveal(release_claim);
    }
    assert(calls_ok(d, r) && invocations_args_ok(d, r)) by {
        reveal(run_serves);
    }
    assert(submissions_at_most_once(r)) by {
        reveal(calls_ok);
    }
    assert(tells(d, r, h) && follows(b, h) && calls_in_log(b, r, h)) by {
        reveal(written_down);
    }
    theorem_trace_logged(d, r, h);
    assert(uploads_staged(d, r) && host_works_in_views(d, r, t.world.ran)) by {
        reveal(known);
        reveal(log_rules_kept);
    }
    lemma_received(d, b, r, h);
    assert(story_is_right(b)) by {
        reveal(keeps_story);
    }
    lemma_read_words(b);
    assert(submitted_launches_ok(d, r)) by {
        reveal(known);
        reveal(log_rules_kept);
    }
    lemma_uploads_named(d, b, r, h);
    lemma_reads_copied(x, b, r, h);
    let sources = |i: int| read_source(b, h, i);
    theorem_noted(d, b, r, h);
    lemma_uploads_stay(x, r, h, dev);
    lemma_reads_keep_events(x, r, h, sources);
    lemma_host_work_stays(d, r, h, t.world.ran);
    assert(programs_declared(d, b.table, did_of::<X>())) by {
        reveal(programs_believed);
        theorem_declared_by_did(
            d,
            b.table,
            |file: Seq<u8>| X::file_takes(file),
            |file: Seq<u8>, ran: RanLists| X::file_ran(file, ran),
        );
    }
    theorem_told_device(d, b, r, h, did_of::<X>());
    assert(hosts_written(d, b, r, h, t.world.ran)) by {
        lemma_hosts_written(s, pins, w, h);
    }
    assert(reads_give_what_was_put(r, b, t.world.ran)) by {
        reveal(reads_were_of_slots);
    }
    lemma_thread_logged(d, b, r, h, t.world.ran);
    lemma_memory_truthful(d, b, r, h, t.world.ran);
    lemma_no_page_back(d, r, t.world.ran);
    let cx = t.opened.sem.codecs;
    assert(copies_declared(d, b.table, cx, did_of::<X>())) by {
        reveal(programs_believed);
        theorem_copies_by_did(
            d,
            b.table,
            cx,
            |file: Seq<u8>| X::file_takes(file),
            |file: Seq<u8>, ran: RanLists| X::file_ran(file, ran),
        );
    }
    let l = t.submitted_invocations;
    assert(executions_match_trace(t, r)) by {
        reveal(run_of);
    }
    reveal(executions_match_trace);
    let v = choose|v: BodyValues| r.invocations == #[trigger] written(d, l, r.trace, v);
    assert(written_over(d, r, l, v)) by {
        lemma_names_events(d, r, h);
        reveal(written_over);
    }
    assert(ends_mean(b.calls, did_of::<X>())) by {
        reveal(keeps_story);
    }
    assert(units_ground(x, b, r, h, l, v, did_of::<X>())) by {
        reveal(units_ground);
    }
    let all = Ground { x, t: b, r, h, l, b: v, file_ran: did_of::<X>() };
    lemma_kernels_ok(t.opened.sem, all);
}

/// The hosts' logs stand whole in the history, as the session noted them.
proof fn lemma_hosts_written<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    X: TellsItsStory,
    K: HostKernel<EagerBackend<X>>,
    W: Send + Sync,
>(
    s: ExecutionState<'a, P, L, R, F, EagerBackend<X>, K, W>,
    pins: PinnedFiles,
    w: Served,
    h: History,
)
    requires
        known(s, pins),
        on_one_device(s, pins),
        told_run(s, pins, w, h),
    ensures
        hosts_written(
            s.trace(pins).opened.d,
            s.devices()[0].inner().told(),
            w.r,
            h,
            s.trace(pins).world.ran,
        ),
{
    let t = s.trace(pins);
    let d = t.opened.d;
    assert(run_of(t, w)) by {
        reveal(told_run);
    }
    lemma_grounds(s, pins, w);
    assert(w.r.logs == t.world.logs) by {
        reveal(run_of);
    }
    assert(host_logs_noted(d, w.r, t.world.ran)) by {
        reveal(known);
        reveal(on_one_device);
        reveal(one_device_table);
        lemma_hosts_noted(d, t.world, s.devices(), s.host_rows(), w.r);
    }
    assert(log_rules_kept(d, w.r, t.world.ran)) by {
        reveal(known);
    }
    reveal(log_rules_kept);
    reveal(told_run);
    reveal(written_down);
    reveal(hosts_written);
}

/// **What a session over such a device did is a run of which nothing about the device is assumed
/// any more.** `s` is the session's state, of which its claim holds and which its invariant speaks
/// of (`known`).
///
/// The device's story can be written down as a run that the trace can be, with any inner values
/// that are the host's own where the host computes. All ten assumptions hold of each such run, it
/// was physically safe up to the last read record, and the graph that the server runs explains its
/// values.
///
/// **The programs' numbers are not its matter.** None of the ten assumptions reads an inner value;
/// the last part, that the graph explains the values, says nothing of what was computed from an
/// item that is wrong by them (`item_missed`). So it holds for values that no program made too
/// (`lemma_numbers_are_not_its_matter`). That a program computes what its contract's operators say
/// is believed of its text: assumption `xla-program-contract`, `xla-emitted-text`.
///
/// **What a host reads out of a slot is what was put there: that is believed** (`record-op`). From
/// it, and from the history, `host_memory_truthful` follows; so that one of the ten is no more
/// certain than this belief, as far as it speaks of a read.
///
/// What is believed stands in front, and speaks of the programs, of the logs and of what the driver
/// told; of the run that is written down nothing is asked. `none_sent_back` and `copies_checked`
/// are facts of the plans' data.
pub proof fn theorem_story_is_a_run<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    X: TellsItsStory,
    K: HostKernel<EagerBackend<X>>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, EagerBackend<X>, K, W>, pins: PinnedFiles)
    requires
        s.holds(),
        known(s, pins),
        release_claim(s.trace(pins)),
        on_one_device(s, pins),
        programs_believed::<X>(
            s.trace(pins).opened.d,
            s.devices()[0].inner().told().table,
            s.trace(pins).opened.sem.codecs,
        ),
        copies_checked(s.trace(pins).opened.d, s.devices()[0].inner().told().table),
        ends_were_told(s, pins),
        reads_were_of_slots(s, pins),
        none_sent_back(s.trace(pins).opened.d),
    ensures
        told_and_safe(s, pins),
{
    reveal(told_and_safe);
    reveal(written_as);
    let t = s.trace(pins);
    let h = lemma_told_history(s, pins);
    assert forall|v: BodyValues| #[trigger] hosts_own(t, trace_of(h), v) implies told_run(
        s,
        pins,
        run_with(t, trace_of(h), v),
        h,
    ) && assumed_and_safe(t, run_with(t, trace_of(h), v)) by {
        let w = run_with(t, trace_of(h), v);
        lemma_told_run_assumed(s, pins, w, h);
        reveal(run_serves);
    }
    assert(written_as(s, pins, h));
}

/// **What the clients read has no "if" left either** (`clients_answered`): the claim says it of
/// each run of which the assumptions hold (`all_answered`), and they hold of each run that the
/// story writes down. The premises are those of `theorem_story_is_a_run`, and what the session says
/// of its clients (`CheckedExecution::answers`).
pub proof fn theorem_clients_answered<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    X: TellsItsStory,
    K: HostKernel<EagerBackend<X>>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, EagerBackend<X>, K, W>, pins: PinnedFiles)
    requires
        s.holds(),
        known(s, pins),
        release_claim(s.trace(pins)),
        all_answered(s.trace(pins)),
        on_one_device(s, pins),
        programs_believed::<X>(
            s.trace(pins).opened.d,
            s.devices()[0].inner().told().table,
            s.trace(pins).opened.sem.codecs,
        ),
        copies_checked(s.trace(pins).opened.d, s.devices()[0].inner().told().table),
        reads_were_of_slots(s, pins),
        none_sent_back(s.trace(pins).opened.d),
    ensures
        clients_answered(s, pins),
{
    reveal(clients_answered);
    let t = s.trace(pins);
    assert forall|w: Served, h: History| #[trigger] told_run(s, pins, w, h) implies exists|env: Env|
     #[trigger]
        all_clients_on(t, w, env) by {
        lemma_told_run_assumed(s, pins, w, h);
        assert(run_of(t, w)) by {
            reveal(told_run);
        }
        reveal(all_answered);
    }
}

/// Control: **what is concluded says no less than the claim does under its "if"**. The claim's word
/// for one run follows from ours and from the lines that it says on no condition, which stand in
/// front one by one. So a claim that gets a line more turns this red, whichever kind it is.
proof fn lemma_claim_follows(t: SessionTrace, w: Served)
    requires
        assumed_and_safe(t, w),
        forall|k: int| t.opened.rules.contains_key(k) ==> #[trigger] reads_own(t, w, k),
        fed_by_own_steps(t, w),
        forall|q: ReqId| #[trigger]
            t.client_outputs.contains_key(q) ==> client_output_valid_in_trace(t, w, q),
        forall|k: int| t.opened.rules.contains_key(k) ==> #[trigger] inputs_whole(t, w, k),
        table_asked(t, read_run(t, w).m),
        submitted_work_follows_plans(t, w),
    ensures
        run_serves(t, w),
{
    reveal(run_serves);
}

/// Control: what the theorem concludes is said of at least one run.
proof fn lemma_says_it_of_a_run<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    X: TellsItsStory,
    K: HostKernel<EagerBackend<X>>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, EagerBackend<X>, K, W>, pins: PinnedFiles)
    requires
        told_and_safe(s, pins),
    ensures
        exists|w: Served, h: History| #[trigger]
            told_run(s, pins, w, h) && assumed_and_safe(s.trace(pins), w),
{
    reveal(told_and_safe);
    reveal(written_as);
    let t = s.trace(pins);
    let h = choose|h: History| #[trigger] written_as(s, pins, h);
    let v = choose|v: BodyValues| #[trigger] hosts_own(t, trace_of(h), v);
    assert(told_run(s, pins, run_with(t, trace_of(h), v), h));
}

/// Control: **that the programs' numbers are right is not said.** Take any unit that computes
/// something and that the host does not compute. One of the runs that the theorem speaks of has no
/// inner values there, so none of the unit's items is right (`item_ok`), whatever bytes it left;
/// and the theorem holds of that run as of every other.
proof fn lemma_numbers_are_not_its_matter<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    X: TellsItsStory,
    K: HostKernel<EagerBackend<X>>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, EagerBackend<X>, K, W>, pins: PinnedFiles, k: int, u: int)
    requires
        told_and_safe(s, pins),
        0 <= k < s.trace(pins).submitted_invocations.len(),
        ({
            let (t, q) = (s.trace(pins), s.trace(pins).submitted_invocations[k].plan);
            0 <= u < t.opened.d.plans[q as int].units.len() && (t.inner)(q, u) is None
                && contract_of(t.opened.d, q, u).body.len() > 0
        }),
    ensures
        exists|w: Served, h: History|
            {
                let (t, q) = (s.trace(pins), s.trace(pins).submitted_invocations[k].plan);
                &&& #[trigger] told_run(s, pins, w, h) && assumed_and_safe(t, w)
                &&& forall|i: int|
                    !#[trigger] item_ok(
                        t.opened.sem,
                        contract_of(t.opened.d, q, u),
                        w.r.invocations[k].units[u],
                        i,
                    )
            },
{
    reveal(told_and_safe);
    reveal(written_as);
    reveal(run_with);
    let t = s.trace(pins);
    let h = choose|h: History| #[trigger] written_as(s, pins, h);
    let over = trace_of(h);
    let v = choose|v: BodyValues| #[trigger] hosts_own(t, over, v);
    assert(run_of(t, run_with(t, over, v))) by {
        assert(told_run(s, pins, run_with(t, over, v), h));
        reveal(told_run);
    }
    let v2 = lemma_free_elsewhere(t, run_with(t, over, v), over, v, (k, u), IMap::empty());
    let w = run_with(t, over, v2);
    assert(told_run(s, pins, w, h) && assumed_and_safe(t, w));
    let c = contract_of(t.opened.d, t.submitted_invocations[k].plan, u);
    assert forall|i: int| !#[trigger] item_ok(t.opened.sem, c, w.r.invocations[k].units[u], i) by {
        assert(!w.r.invocations[k].units[u].body_values.contains_key((i, 0int)));
    }
}

/// **What the session did is a run of which nothing about the device is assumed any more**
/// (`told_and_safe`), beside its release claim. It changes nothing and gives nothing back.
///
/// It asks: the session has the one device of its plan, no plan sends a page back from the host,
/// and no program copies floats; and three things that are believed: of the programs
/// (`programs_believed`), of the evidence of an end (`ends_were_told`), and of what the host reads
/// out of a slot (`reads_were_of_slots`).
pub fn story_is_a_run<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    X: TellsItsStory,
    K: HostKernel<EagerBackend<X>>,
    W: Send + Sync,
>(session: &CheckedExecution<'a, P, L, R, F, EagerBackend<X>, K, W>, pins: Ghost<PinnedFiles>)
    requires
        on_one_device(session.execution_state(), pins@),
        programs_believed::<X>(
            session.execution_state().trace(pins@).opened.d,
            session.execution_state().devices()[0].inner().told().table,
            session.execution_state().trace(pins@).opened.sem.codecs,
        ),
        copies_checked(
            session.execution_state().trace(pins@).opened.d,
            session.execution_state().devices()[0].inner().told().table,
        ),
        ends_were_told(session.execution_state(), pins@),
        reads_were_of_slots(session.execution_state(), pins@),
        none_sent_back(session.execution_state().trace(pins@).opened.d),
    ensures
        release_claim(session.execution_state().trace(pins@)),
        told_and_safe(session.execution_state(), pins@),
{
    session.serves();
    session.facts();
    session.known_by_invariant();
    proof {
        let s = session.execution_state();
        assert(release_claim(s.trace(pins@)));
        assert(known(s, pins@)) by {
            reveal(known);
            reveal(invariant_says);
        }
        theorem_story_is_a_run(s, pins@);
    }
}

} // verus!
