//! **What the session's type invariant says, handed to a proof above the session**
//! (`CheckedExecution::known_by_invariant`).
//!
//! It is running code, and not a proof function, for one reason: only running code can ask for a
//! type invariant, the session's own and that of verified startup. It reads `&self`, changes
//! nothing, gives nothing back and cannot fail. No server calls it. Its one caller is the theorem
//! of a claim (`std/backends/compiled-skeleton`), which shows of one kind of device what the
//! release claim's rows ask of it.
//!
//! Each line is proved in this crate already. None says what a device or a host did, and none rests
//! on an assumption: they speak of the logs, the plans and the handles.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::checked_execution::CheckedExecution;
#[cfg(verus_keep_ghost)]
use super::clauses::{lemma_host_works_fit, sources_unwritten, works_fit};
#[cfg(verus_keep_ghost)]
use super::released::{lemma_projection, lemma_trace_runs, trace_from};
#[cfg(verus_keep_ghost)]
use super::serial::join::{lemma_run_facts, run_facts};
use super::theorem::startup_known;
#[cfg(verus_keep_ghost)]
use super::theorem::{checkpoint_of, lemma_each_run_shown};
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_work_facts::lemma_works_in_views;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_sources::all_sources_in;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_state, path_state};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::plans_accepted;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::first::host_entries::lemma_host_entries_own;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::{copy::copies_ok, outputs::outputs_in_writes};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::lemma_plan_rule_facts;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::startup_gives::lemma_startup_env;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{is_device, Device};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::{
    record::between::{handles_match_deployment, lemma_runs_on, runs_on},
    sides::Sides,
};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{release_claim, shown};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::seen::world_is;
#[cfg(verus_keep_ghost)]
use super::serial::log_rules;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{host_entries_own, host_works_in_views, source_byte, HostWorkEntry};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use coral_spec::execution::session::PinnedFiles;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{execution_assumptions, kernel_assumption, run_of, SessionTrace};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Sem;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::{request::Served, session::read_run};

verus! {

/// **The rules that the session kept in its logs**, for run `r` of deployment `d`: each entry is
/// right for its launch, names one occurrence once, holds tokens of earlier entries, and an upload
/// staged just what its event writes. A log lists its occurrences in the order of the records. The
/// host's work keeps to its events' views, if each op of the trace is in a log, and what it was
/// given to read lies on hosts. `ran`: the work of each entry of a host's log.
// verus-lint: allow(no-new-open-spec): names of the core, which a theorem above the session reads
#[verifier::opaque]
pub open spec fn log_rules_kept(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    &&& submitted_launches_ok(d, r) && host_entries_own(d, r)
    &&& tokens_ok(r) && submissions_at_most_once(r) && logs_ordered(r) && uploads_staged(d, r)
    &&& device_trace_logged(d, r) ==> host_works_in_views(d, r, ran)
    &&& sources_on_hosts(d, ran)
}

/// Each byte that a unit of a host was given to read lies on a host.
// verus-lint: allow(no-new-open-spec): what a theorem above the session reads
#[verifier::opaque]
pub open spec fn sources_on_hosts(
    d: Deployment,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    forall|k: (DeviceId, int), a: Addr|
        ran.contains_key(k) && #[trigger] source_byte(ran[k], a) is Some ==> is_host(
            d.devices,
            a.device,
        )
}

/// **The handles `devs` are of devices of the table of `d` that run kernels, no two of one
/// device**, and there is one at least. So a table with one such device makes one handle, and that
/// device's (`lemma_one_handle`).
// verus-lint: allow(no-new-open-spec): what a theorem above the session reads
#[verifier::opaque]
pub open spec fn handles_of_table<B: Device>(d: Deployment, devs: Seq<B>) -> bool {
    &&& devs.len() >= 1
    &&& forall|i: int| 0 <= i < devs.len() ==> is_device(d, (#[trigger] devs[i]).view().device)
    &&& forall|i: int, j: int|
        0 <= i < devs.len() && 0 <= j < devs.len() && i != j ==> (#[trigger] devs[i]).view().device
            != (#[trigger] devs[j]).view().device
}

/// **Over a table with the one device `dev` beside hosts the session has one handle, of `dev`.**
pub proof fn lemma_one_handle<B: Device>(d: Deployment, devs: Seq<B>, dev: DeviceId)
    requires
        handles_of_table(d, devs),
        forall|x: DeviceId| x.0 < d.devices.len() && !#[trigger] is_host(d.devices, x) ==> x == dev,
    ensures
        devs.len() == 1,
        devs[0].view().device == dev,
{
    reveal(handles_of_table);
    assert(is_device(d, devs[0].view().device));
    if devs.len() > 1 {
        assert(is_device(d, devs[1].view().device));
        assert(devs[0].view().device != devs[1].view().device);
    }
}

/// Control: with two handles the table has two devices that run kernels.
proof fn lemma_two_handles_two_devices<B: Device>(d: Deployment, devs: Seq<B>)
    requires
        handles_of_table(d, devs),
        devs.len() == 2,
    ensures
        exists|x: DeviceId, y: DeviceId|
            x != y && #[trigger] is_device(d, x) && #[trigger] is_device(d, y),
{
    reveal(handles_of_table);
    assert(devs[0].view().device != devs[1].view().device);
    assert(is_device(d, devs[0].view().device) && is_device(d, devs[1].view().device));
}

/// **The plans were sealed against `pe`, and the trace's `sem` means the same**: what a proof about
/// one unit of a run asks beside `reachable`. Each output of a contract lies in what its events may
/// write.
// verus-lint: allow(no-new-open-spec): names of the core and of the plan verifier, for a proof above
#[verifier::opaque]
pub open spec fn sealed_for(d: Deployment, pe: SemanticsEnv, sem: Sem) -> bool {
    seal_data(d, pe) && policy_env_ok(pe) && env_matches(pe, sem) && outputs_in_writes(d)
}

/// The session's trace can be a run over the device trace `over`.
#[verifier::opaque]
pub open spec fn can_run_over(t: SessionTrace, over: DeviceTrace) -> bool {
    exists|w: Served| #[trigger] run_of(t, w) && w.r.trace == over
}

/// **What the invariant says of session `s`, for a theorem above it**, under one name: whoever has
/// the session behind a guard passes on just this (`CheckedExecution::known_by_invariant`).
/// Opaque: a proof that takes it apart reveals it.
// verus-lint: allow(no-new-open-spec): the promise itself, which each reader above takes apart
#[verifier::opaque]
pub open spec fn invariant_says<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>) -> bool {
    let v = s.startup().served();
    &&& s.holds()
    &&& forall|pins: PinnedFiles|
        release_claim(
            #[trigger] s.trace(pins),
        )
    // The handles and the host rows, and that the trace holds what they do.
    &&& handles_of_table(v.d(), s.devices())
    &&& forall|i: int|
        0 <= i < s.devices().len() ==> (#[trigger] s.devices()[i]).wf() && (
        s.devices()[i].view().usable ==> s.devices()[i].view().maybe_in_flight.len() == 0)
    &&& forall|j: int|
        0 <= j < s.host_rows().len() ==> is_host(
            v.d().devices,
            (#[trigger] s.host_rows()[j]).host(),
        ) && s.host_rows()[j].wf()
    &&& forall|pins: PinnedFiles|
        (#[trigger] s.trace(pins)).opened.d == v.d() && world_is(
            s.trace(pins).world,
            s.trace(pins).world.sid,
            s.devices(),
            s.host_rows(),
        )
    // The plans.
    &&& v.raw().den() == v.d() && seal_physical(v.d()) && copies_ok(v.raw())
    &&& input_bounds_ok(v.raw()) && host_static::host_units_launch_once(v.d())
    &&& forall|pins: PinnedFiles|
        sealed_for(
            (#[trigger] s.trace(pins)).opened.d,
            v.pe(),
            s.trace(pins).opened.sem,
        )
    // Each run that the trace can be, and that there is one over any device trace.
    &&& forall|pins: PinnedFiles, w: Served| #[trigger]
        run_of(s.trace(pins), w) ==> log_rules_kept(
            s.trace(pins).opened.d,
            w.r,
            s.trace(pins).world.ran,
        )
    &&& forall|pins: PinnedFiles, w: Served| #[trigger]
        run_of(s.trace(pins), w) && execution_assumptions(s.trace(pins), w.r) && kernel_assumption(
            s.trace(pins),
            w.r,
        ) ==> reachable(
            s.trace(pins).opened.sem,
            s.trace(pins).opened.d,
            read_run(s.trace(pins), w).r,
        )
    &&& forall|pins: PinnedFiles, over: DeviceTrace| #[trigger] can_run_over(s.trace(pins), over)
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
> CheckedExecution<'a, P, L, R, F, B, K, W> {
    /// **What the session's invariant says of its logs, its handles and its plans, whatever the
    /// devices did.** It is running code only because no proof function can ask for a type
    /// invariant. Nothing is asked, and nothing happens at run time.
    ///
    /// It holds after each call of the session, one that gave an error too, and it stands with the
    /// invariant and the release claim of the same state, so a theorem has all from one place.
    pub fn known_by_invariant(&self)
        ensures
            invariant_says(self.execution_state()),
    {
        let s = self.state_ref();
        self.facts();
        self.serves();
        startup_known(s);
        s.path.startup_ref().facts();
        s.path.startup_ref().deployment().rule_facts();
        proof {
            let ck = checkpoint_of(*s);
            let (p, d) = (s.path.view(), s.path.startup().served().d());
            assert(path_state(p, d) && copies_ok(s.startup().served().raw())) by {
                reveal(ExecutionState::state_holds);
            }
            lemma_state(p, d);
            p.sides.lemma_handles_well_formed();
            lemma_handles_of_table(p.sides, d);
            reveal(plans_accepted);
            assert(outputs_in_writes(d)) by {
                lemma_plan_rule_facts::<L>(s.startup().served().raw(), s.startup().served().keys());
            }
            assert forall|pins: PinnedFiles|
                sealed_for(
                    (#[trigger] s.trace(pins)).opened.d,
                    s.startup().served().pe(),
                    s.trace(pins).opened.sem,
                ) by {
                lemma_each_run_shown(*s, pins);
                lemma_startup_env(s.startup().served().pe());
                reveal(sealed_for);
            }
            assert forall|pins: PinnedFiles, w: Served| #[trigger]
                run_of(s.trace(pins), w) && execution_assumptions(s.trace(pins), w.r)
                    && kernel_assumption(s.trace(pins), w.r) implies reachable(
                s.trace(pins).opened.sem,
                s.trace(pins).opened.d,
                read_run(s.trace(pins), w).r,
            ) by {
                lemma_each_run_shown(*s, pins);
                assert(shown(s.trace(pins), w));
                reveal(shown);
            }
            assert forall|pins: PinnedFiles|
                (#[trigger] s.trace(pins)).opened.d == d && world_is(
                    s.trace(pins).world,
                    s.trace(pins).world.sid,
                    s.devices(),
                    s.host_rows(),
                ) && s.trace(pins).world.ran == s.session().sides.ran() by {
                s.lemma_trace_world(pins);
                s.lemma_trace_from(pins);
                reveal(trace_from);
            }
            assert forall|pins: PinnedFiles, w: Served| #[trigger]
                run_of(s.trace(pins), w) implies log_rules_kept(
                s.trace(pins).opened.d,
                w.r,
                s.trace(pins).world.ran,
            ) by {
                lemma_projection(*s, pins, w);
                assert(w.d == s.trace(pins).opened.d) by {
                    reveal(run_of);
                }
                lemma_run_facts(*s, ck, w);
                lemma_rules_from(w.d, w.r, s.session().sides.ran());
            }
            assert forall|pins: PinnedFiles, over: DeviceTrace| #[trigger]
                can_run_over(s.trace(pins), over) by {
                reveal(can_run_over);
                let w = lemma_trace_runs(*s, pins, over);
                assert(run_of(s.trace(pins), w) && w.r.trace == over);
            }
            reveal(invariant_says);
        }
    }
}

/// The handles are the table's, from what the sides keep.
proof fn lemma_handles_of_table<B: Backend>(sides: Sides<B>, d: Deployment)
    requires
        sides.inv() && runs_on(sides, d) && handles_match_deployment(sides.devices()),
    ensures
        handles_of_table(d, sides.devices()),
{
    lemma_runs_on(sides, d);
    sides.lemma_owners_apart();
    reveal(handles_of_table);
}

/// The rules, from what each run of the session gives of its logs.
proof fn lemma_rules_from(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        run_facts(d, r, ran),
        sources_unwritten(d, r, ran),
        seal_physical(d),
        host_static::host_buffers_have_one_use(d),
    ensures
        log_rules_kept(d, r, ran),
{
    reveal(run_facts);
    lemma_host_entries_own(d, r);
    if device_trace_logged(d, r) {
        lemma_host_works_fit(d, r, ran);
        lemma_works_in_views(d, r, ran);
    }
    assert(sources_on_hosts(d, ran)) by {
        reveal(sources_unwritten);
        reveal(all_sources_in);
        reveal(sources_on_hosts);
    }
    reveal(log_rules_kept);
}

} // verus!
