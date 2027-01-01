//! **What a session of the served root did is a run of which nothing about its device is assumed**
//! ([`v6e_session_is_a_run`], [`v5e_session_is_a_run`], [`deepseek4_session_is_a_run`], each a case
//! of [`mesh_session_is_a_run`]): `device_safe` and `device_ok` are among what is concluded here,
//! and no premise.
//!
//! The general theorem is `theorem_story_is_a_run` (coral-backend-compiled-skeleton), of any device
//! that tells its story. Here the device is the served one, and what the theorem asks of the start
//! and of the session is given by the start and by the session. What stays in front is believed:
//! of the programs (`programs_believed`), that the driver told of each end that a log knows
//! (`ends_were_told`, assumption `observe-done`), and that a host reads what was last put into a
//! slot (`reads_were_of_slots`, assumption `record-op`).
//!
//! The functions run nothing, and no server calls them. They are functions because a type
//! invariant, the session's own, can be asked for by running code alone.
#[cfg(verus_keep_ghost)]
use crate::theorem_programs_fit;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::named::{copies_named, has_data_of, is_data_of, lemma_copies_checked};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::plans::plans_fit;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::sent_back::no_kept_source;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::exact::copies_checked;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_records::tells::TellsItsStory;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_skeleton::claim::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_skeleton::one_device::one_device_table;
use coral_device_tpu::vendor::ProgramVendor;
use coral_device_tpu::{CheckedPrograms, ChipKind, MeshDevices, MeshOpeners, MeshTarget, V5e, V6e};
#[cfg(verus_keep_ghost)]
use coral_device_tpu::{data_held, mesh_fits};
#[cfg(verus_keep_ghost)]
use coral_device_tpu_vendor::lemma_held_files;
#[cfg(verus_keep_ghost)]
use coral_device_tpu_vendor::TpuPlugin;
use coral_device_tpu_vendor::TpuVendor;
use coral_plan_ir::data::DeploymentData;
use coral_plan_schema::open::OpenConfig;
use coral_runtime_execution::session::control::PageReusePolicy;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::open::ended::same_devices;
use coral_runtime_plugin::plugin::backend::HostKernel;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::Device;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::eager::EagerBackend;
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_runtime_serving::opened::{devices_from, opened_by, plan_suits, table_opened};
use coral_runtime_serving::RootPicks;
#[cfg(verus_keep_ghost)]
use coral_runtime_serving::RunningSession;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::by_invariant::invariant_says;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::serial::can::none_sent_back;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::ExecutionState;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_shared_tpu::{LmRunningSession, MeshV5e};
use coral_shared_tpu_v6e::MeshV6e;
use coral_deepseek4_tpu_session::MeshDeepSeek4;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
use coral_spec::execution::session::PinnedFiles;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::all_runs::{all_answered, all_answered_by_any};
use vstd::prelude::*;

verus! {

/// The mesh of the kind `C`, as one device: `CompiledDevice` over the PJRT driver.
pub type MeshDevice<C> = <TpuVendor<C> as ProgramVendor>::D;

/// The four that a mesh was opened with for a plan: its target, the checked files, the openers and
/// the devices as they were opened.
pub type OpenedMesh<C> = (
    MeshTarget<TpuVendor<C>, C>,
    CheckedPrograms,
    MeshOpeners<TpuVendor<C>>,
    MeshDevices<TpuVendor<C>>,
);

/// **The start's check of the copies speaks of the device as it is now** (`copies_checked`): it
/// was made of the programs that the mesh was opened with, and no call changes these.
proof fn lemma_copies_of_now<C: ChipKind>(
    x: OpenedMesh<C>,
    now: MeshDevices<TpuVendor<C>>,
    d: DeploymentData,
    c: OpenConfig,
    i: int,
)
    requires
        opened_by::<MeshTarget<TpuVendor<C>, C>>(x.0, x.1, x.2, x.3, d, c),
        same_devices(x.3, now),
        0 <= i < now.len(),
        now[i].wf(),
    ensures
        copies_checked(d.den(), now[i].inner().told().table),
{
    theorem_programs_fit::<C>(x.0, x.1, x.2, x.3, d, c);
    assert(x.3.len() == now.len()) by {
        reveal(same_devices);
    }
    let (was, is) = (x.3[i].inner(), now[i].inner());
    assert(was.files() == is.files()) by {
        reveal(same_devices);
        x.3[i].lemma_view();
        now[i].lemma_view();
        was.lemma_files_shown();
        is.lemma_files_shown();
    }
    now[i].lemma_inner();
    is.lemma_told_table();
    lemma_held_files::<TpuPlugin<C>>(&was);
    let ps = data_held(TpuVendor::<C>::held(&was));
    let table = is.told().table;
    assert(has_data_of(table, ps)) by {
        reveal(has_data_of);
        reveal(is_data_of);
        assert forall|k: int| 0 <= k < ps.len() implies is_data_of(#[trigger] table[k], *ps[k]) by {
            assert(TpuVendor::<C>::held(&was)[k].wire == was.files()[k].0);
        }
    }
    assert(mesh_fits::<TpuVendor<C>>(d, x.3[i]));
    assert(plans_fit(d, ps) && copies_named(d, ps));
    lemma_copies_checked(d, ps, table);
}

/// **The mesh is one device, the plan's table has that one beside hosts, and no plan sends a page
/// back from the host**: what the start checked, said of the devices as they are now.
proof fn lemma_one_mesh_now<C: ChipKind>(
    x: OpenedMesh<C>,
    now: MeshDevices<TpuVendor<C>>,
    d: DeploymentData,
    c: OpenConfig,
)
    requires
        opened_by::<MeshTarget<TpuVendor<C>, C>>(x.0, x.1, x.2, x.3, d, c),
        table_opened(d.den(), x.3),
        same_devices(x.3, now),
    ensures
        now.len() == 1,
        one_device_table(d.den(), now[0].view().device),
        none_sent_back(d.den()),
{
    reveal(devices_from);
    reveal(plan_suits);
    x.0.theorem_one_mesh(&x.1, x.3.len(), &d);
    let dev = x.3[0].view().device;
    assert(now.len() == 1 && now[0].view().device == dev) by {
        reveal(same_devices);
    }
    assert(one_device_table(d.den(), dev)) by {
        reveal(table_opened);
        reveal(one_device_table);
    }
    reveal(no_kept_source);
    reveal(none_sent_back);
}

/// The two conclusions, of the state of a session over a mesh that was opened for `c`.
proof fn lemma_story_of_session<
    'a,
    C: ChipKind,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    K: HostKernel<EagerBackend<MeshDevice<C>>>,
    W: Send + Sync,
>(
    s: ExecutionState<'a, P, L, R, F, EagerBackend<MeshDevice<C>>, K, W>,
    pins: PinnedFiles,
    x: OpenedMesh<C>,
    c: OpenConfig,
)
    requires
        invariant_says(s),
        all_answered(s.trace(pins)),
        opened_by::<MeshTarget<TpuVendor<C>, C>>(x.0, x.1, x.2, x.3, s.startup().served().raw(), c),
        same_devices(x.3, s.devices()),
        table_opened(s.startup().served().d(), x.3),
        programs_believed::<MeshDevice<C>>(
            s.trace(pins).opened.d,
            s.devices()[0].inner().told().table,
            s.trace(pins).opened.sem.codecs,
        ),
        ends_were_told(s, pins),
        reads_were_of_slots(s, pins),
    ensures
        told_and_safe(s, pins),
        clients_answered(s, pins),
{
    let raw = s.startup().served().raw();
    assert(s.trace(pins).opened.d == raw.den() && raw.den() == s.startup().served().d() && forall|
        i: int,
    |
        0 <= i < s.devices().len() ==> (#[trigger] s.devices()[i]).wf()) by {
        reveal(invariant_says);
    }
    lemma_one_mesh_now::<C>(x, s.devices(), raw, c);
    assert(on_one_device(s, pins)) by {
        reveal(on_one_device);
    }
    lemma_copies_of_now::<C>(x, s.devices(), raw, c, 0);
    lemma_known(s, pins);
    theorem_story_is_a_run(s, pins);
    theorem_clients_answered(s, pins);
}

/// **What a session of any root on a mesh did is a run of which nothing about its device is
/// assumed**: the one proof behind the cases below, which say what it means. Beside the mesh `C`
/// the root picks what it likes: its model's operators and laws, its number formats, its token
/// rule, its host kernel and its prefix cache. Nothing is asked of these picks but what `RootPicks`
/// asks of every root.
pub fn mesh_session_is_a_run<C: ChipKind, P: RootPicks<Target = MeshTarget<TpuVendor<C>, C>>>(
    s: &LmRunningSession<P>,
    c: Ghost<OpenConfig>,
)
    requires
        s.opened_for(c@),
        programs_believed::<MeshDevice<C>>(
            s.session().trace().opened.d,
            s.session().execution_state().devices()[0].inner().told().table,
            s.session().trace().opened.sem.codecs,
        ),
        ends_were_told(s.session().execution_state(), s.session().pins()),
        reads_were_of_slots(s.session().execution_state(), s.session().pins()),
    ensures
        release_claim(s.session().trace()),
        told_and_safe(s.session().execution_state(), s.session().pins()),
        clients_answered(s.session().execution_state(), s.session().pins()),
{
    s.known_by_invariant();
    s.answers();
    proof {
        s.lemma_session();
        let x = s.session().lemma_opened_from(c@);
        reveal(RunningSession::known_by_invariant_says);
        reveal(RunningSession::answers_says);
        reveal(all_answered_by_any);
        lemma_story_of_session::<C, _, _, _, _, _, _>(
            s.session().execution_state(),
            s.session().pins(),
            x,
            c@,
        );
        lemma_known(s.session().execution_state(), s.session().pins());
    }
}

/// **What a session of the served root on v6e chips did, at any moment of its life, is a run of
/// which nothing about its device is assumed.** The session was opened for `c`. Its device's own
/// story can be written down as a run that the trace can be; all ten assumptions of the release
/// claim hold of that run, and so does all that the claim says under them (`told_and_safe`); and
/// what all clients read lies on one valuation of the served graph (`clients_answered`), but for
/// outputs that were computed from a miss or a fault.
///
/// What a host reads out of a slot is what was put there: that is believed (`record-op`). From it,
/// and from the history, `host_memory_truthful` follows.
///
/// Three things are believed and stand in front. That the programs' numbers are right is not said.
pub fn v6e_session_is_a_run(s: &LmRunningSession<MeshV6e>, c: Ghost<OpenConfig>)
    requires
        s.opened_for(c@),
        programs_believed::<MeshDevice<V6e>>(
            s.session().trace().opened.d,
            s.session().execution_state().devices()[0].inner().told().table,
            s.session().trace().opened.sem.codecs,
        ),
        ends_were_told(s.session().execution_state(), s.session().pins()),
        reads_were_of_slots(s.session().execution_state(), s.session().pins()),
    ensures
        release_claim(s.session().trace()),
        told_and_safe(s.session().execution_state(), s.session().pins()),
        clients_answered(s.session().execution_state(), s.session().pins()),
{
    mesh_session_is_a_run::<V6e, MeshV6e>(s, c);
}

/// The same of a session on v5e chips.
pub fn v5e_session_is_a_run(s: &LmRunningSession<MeshV5e>, c: Ghost<OpenConfig>)
    requires
        s.opened_for(c@),
        programs_believed::<MeshDevice<V5e>>(
            s.session().trace().opened.d,
            s.session().execution_state().devices()[0].inner().told().table,
            s.session().trace().opened.sem.codecs,
        ),
        ends_were_told(s.session().execution_state(), s.session().pins()),
        reads_were_of_slots(s.session().execution_state(), s.session().pins()),
    ensures
        release_claim(s.session().trace()),
        told_and_safe(s.session().execution_state(), s.session().pins()),
        clients_answered(s.session().execution_state(), s.session().pins()),
{
    mesh_session_is_a_run::<V5e, MeshV5e>(s, c);
}

/// The same of a session of DeepSeek-V4's root, on v6e chips. **It claims nothing of a server
/// today**: V4's target, which stands on that root, is not served, and no plan was
/// ever opened with it on chips.
pub fn deepseek4_session_is_a_run(s: &LmRunningSession<MeshDeepSeek4>, c: Ghost<OpenConfig>)
    requires
        s.opened_for(c@),
        programs_believed::<MeshDevice<V6e>>(
            s.session().trace().opened.d,
            s.session().execution_state().devices()[0].inner().told().table,
            s.session().trace().opened.sem.codecs,
        ),
        ends_were_told(s.session().execution_state(), s.session().pins()),
        reads_were_of_slots(s.session().execution_state(), s.session().pins()),
    ensures
        release_claim(s.session().trace()),
        told_and_safe(s.session().execution_state(), s.session().pins()),
        clients_answered(s.session().execution_state(), s.session().pins()),
{
    mesh_session_is_a_run::<V6e, MeshDeepSeek4>(s, c);
}

} // verus!
