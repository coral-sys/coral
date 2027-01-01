//! **What a session of the served root on v6e did, from the texts of its programs**
//! ([`v6e_session_by_its_texts`], and [`deepseek4_session_by_its_texts`] of DeepSeek-V4's root,
//! each a case of [`mesh_session_by_its_texts`]). `v6e_session_is_a_run` believes of each program
//! that it keeps to the events that launch it, and hands whole numbers on exactly
//! (`programs_believed`; the rows `xla-program-contract` and `xla-copies-exact`). For texts that
//! the check of the emitter's crate took, both follow from the text (`theorem_served_lines_right`).
//! In their place stands what is believed of texts: that a file was compiled from its text and
//! holds what the lines of the text say, one by one, and that the pinned kernels keep their
//! statements.
//!
//! **Each premise speaks of named things**: the texts are those that the session was opened with
//! (`texts_of`), the modules those that the check made of them, and the lines those of the texts.
//! The check ran outside the server, over texts that it names by their digests; the start compared
//! the same digests with the strings that it held (`files_say`). That the strings of the two are
//! the same is the one place where a digest carries anything: it is what is believed of SHA-256. A
//! premise of every text with the same digests would be another thing: there are different texts
//! with one digest (`lemma_a_digest_names_no_one_text`, coral-backend-compiled-texts).
//!
//! The facts that a program asks for before it runs are no premise. They come from the launches
//! before it, each of which kept to its event: `theorem_physical_safety` goes over the run in its
//! order, and `v6e_session_is_a_run` brings the two together.
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::said::{files_say, ProgramText};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::kinds::all_kinds_true;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_records::tells::TellsItsStory;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_skeleton::claim::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_texts::program_lines::{
    files_hold_lines, lines_of_texts, theorem_served_lines_right,
};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_texts::whole_plan::{
    kernels_keep_texts, lemma_dense_tables_are_read, table_of, tables_are_read, texts_checked,
};
use coral_deepseek4_tpu_session::MeshDeepSeek4;
use coral_device_tpu::{ChipKind, MeshDevices, MeshTarget, V6e};
use coral_device_tpu_vendor::TpuVendor;
use coral_lowering_stablehlo::ir::Module;
use coral_lowering_stablehlo::meaning::KernelResults;
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::proofs::{table_reads::reading_of, unknown_filled::known_of};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::{from_wire::plan_is, verify::library_facts};
use coral_plan_ir::data::DeploymentData;
use coral_plan_schema::open::OpenConfig;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::ProgramWire;
use coral_runtime_execution::session::control::PageReusePolicy;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::open::ended::same_devices;
use coral_runtime_plugin::plugin::backend::HostKernel;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::Device;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::eager::EagerBackend;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::open::{files_kept, BackendOpener};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::target::ServedTarget;
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_runtime_serving::opened::{devices_from, opened_by, plan_suits};
use coral_runtime_serving::{RootPicks, RunningSession};
#[cfg(verus_keep_ghost)]
use coral_runtime_serving::LibraryOf;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::env_matches;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::by_invariant::invariant_says;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_shared_tpu::LmRunningSession;
use coral_shared_tpu_v6e::MeshV6e;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
use vstd::prelude::*;
use crate::story::*;
#[cfg(verus_keep_ghost)]
use crate::deepseek4::lemma_deepseek4_tables_are_read;

verus! {

/// **The programs that the session's own device goes by**: the data that the start works with and
/// the file, each. No call changes them, and the table of the device's story is just theirs
/// (`lemma_table_of_view`), so what is said of them is said of what `v6e_session_is_a_run` speaks
/// of.
// verus-lint: allow(bytes): a file is named by the bytes of its digest
// verus-lint: allow(no-new-open-spec): the words of a premise, which a reader has to see
pub open spec fn programs_of<C: ChipKind, P: RootPicks<Target = MeshTarget<TpuVendor<C>, C>>>(
    s: LmRunningSession<P>,
) -> Seq<(ProgramWire, Seq<u8>)> {
    s.session().execution_state().devices()[0].view().programs
}

/// **The texts that the session was opened with**, the strings themselves: those of the files that
/// its target checked, one for each program and in the programs' order.
// verus-lint: allow(no-new-open-spec): the words of a premise, which a reader has to see
pub open spec fn texts_of<C: ChipKind, P: RootPicks<Target = MeshTarget<TpuVendor<C>, C>>>(
    s: LmRunningSession<P>,
) -> Seq<ProgramText> {
    s.session().checked_files().texts()
}

/// **Of Llama's root the two say what they said when they were of it alone**: the right sides are
/// the old texts of `programs_of` and `texts_of`, which took a session of `MeshV6e` and no other.
proof fn lemma_the_same_of_llama(s: LmRunningSession<MeshV6e>)
    ensures
        programs_of(s) == s.session().execution_state().devices()[0].view().programs,
        texts_of(s) == s.session().checked_files().texts(),
{
}

/// What the runs of a file on these chips are, by the driver's word.
// verus-lint: allow(bytes): a file is named by its digest
// verus-lint: allow(no-new-open-spec): the words of a premise, which a reader has to see
pub open spec fn ran_on<C: ChipKind>() -> spec_fn(Seq<u8>, RanLists) -> bool {
    |file: Seq<u8>, ran: RanLists| <MeshDevice<C> as TellsItsStory>::file_ran(file, ran)
}

/// The story's table is the programs that the device's view names.
proof fn lemma_table_of_view<C: ChipKind>(b: EagerBackend<MeshDevice<C>>)
    requires
        b.wf(),
    ensures
        b.inner().told().table == table_of(b.view().programs),
{
    b.lemma_inner();
    let d = b.inner();
    d.lemma_files_shown();
    d.lemma_told_table();
    assert(d.told().table =~= table_of(b.view().programs));
}

/// **The mesh is one device, and the texts of the files that it was opened with say its
/// programs**, also of the device as it is now.
proof fn lemma_texts_of_now<C: ChipKind>(
    x: OpenedMesh<C>,
    now: MeshDevices<TpuVendor<C>>,
    d: DeploymentData,
    c: OpenConfig,
)
    requires
        opened_by::<MeshTarget<TpuVendor<C>, C>>(x.0, x.1, x.2, x.3, d, c),
        same_devices(x.3, now),
    ensures
        now.len() == 1,
        files_say(now[0].view().programs, x.1.texts()),
{
    reveal(devices_from);
    reveal(plan_suits);
    x.0.theorem_one_mesh(&x.1, x.3.len(), &d);
    assert(x.2.len() == 1 && x.2[0].opener.files_in(&x.3[0])) by {
        reveal(files_kept);
    }
    assert(x.0.opens(&x.1, &x.2[0].opener));
    x.0.theorem_files_say(&x.1, x.3.len(), &d, &x.2[0].opener, &x.3[0]);
    reveal(same_devices);
}

/// **What the start checked and what runs now is one list**: the texts that the session was opened
/// with are, one by one, those of the programs that its device goes by at any later moment.
pub proof fn lemma_texts_are_of_the_programs<
    C: ChipKind,
    P: RootPicks<Target = MeshTarget<TpuVendor<C>, C>>,
>(s: &LmRunningSession<P>, c: OpenConfig)
    requires
        s.opened_for(c),
    ensures
        files_say(programs_of(*s), texts_of(*s)),
{
    s.lemma_session();
    let x = s.session().lemma_opened_from(c);
    let e = s.session().execution_state();
    lemma_texts_of_now::<C>((x.0, x.1, x.2, x.3), e.devices(), e.startup().served().raw(), c);
}

/// The start took the session's plan from `c`, by the server's own lists `L`: what each case below
/// needs to show that its lists read the plan's tables.
proof fn lemma_plan_of_session<
    C: ChipKind,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    K: HostKernel<EagerBackend<MeshDevice<C>>>,
    P: PageReusePolicy,
>(s: &RunningSession<L, R, F, MeshTarget<TpuVendor<C>, C>, K, P>, c: OpenConfig) -> (raw:
    DeploymentData)
    requires
        s.opened_for(c) && s.all_claimed(),
    ensures
        plan_is(c.plan, raw) && library_facts::<L>(raw),
        env_matches(L::env(raw), s.trace().opened.sem),
{
    let x = s.lemma_opened_from(c);
    s.lemma_plan_by_library(c);
    s.lemma_all_claimed();
    s.execution_state().startup().served().raw()
}

/// **What `mesh_session_is_a_run` believes of the programs follows from their texts**, for a
/// session whose lists read the tables of its plan.
proof fn lemma_programs_by_texts<
    C: ChipKind,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    K: HostKernel<EagerBackend<MeshDevice<C>>>,
    P: PageReusePolicy,
>(
    s: &RunningSession<L, R, F, MeshTarget<TpuVendor<C>, C>, K, P>,
    c: OpenConfig,
    (modules, lines): (Seq<Module>, Seq<Module>),
    kernels: KernelResults,
)
    requires
        s.opened_for(c),
        s.all_claimed(),
        invariant_says(s.execution_state()),
        s.trace() == s.execution_state().trace(s.pins()),
        ({
            let files = s.execution_state().devices()[0].view().programs;
            let cx = s.trace().opened.sem.codecs;
            let rd = reading_of(cx, c.plan.policy.codecs@, kernels);
            &&& tables_are_read(c.plan, s.trace().opened.sem, known_of(kernels))
            &&& texts_checked(c.plan, files, s.checked_files().texts(), modules)
            &&& kernels_keep_texts(c.plan, files, modules, rd)
            &&& lines_of_texts(c.plan, files, s.checked_files().texts(), modules, lines)
            &&& files_hold_lines(c.plan, files, lines, rd, ran_on::<C>())
        }),
        all_kinds_true(
            s.execution_state().devices()[0].inner().told().table,
            |file: Seq<u8>| <MeshDevice<C> as TellsItsStory>::file_takes(file),
        ),
    ensures
        programs_believed::<MeshDevice<C>>(
            s.trace().opened.d,
            s.execution_state().devices()[0].inner().told().table,
            s.trace().opened.sem.codecs,
        ),
{
    let x = s.lemma_opened_from(c);
    let e = s.execution_state();
    let raw = e.startup().served().raw();
    let sem = s.trace().opened.sem;
    lemma_texts_of_now::<C>((x.0, x.1, x.2, x.3), e.devices(), raw, c);
    s.lemma_plan_has_contracts(c);
    s.lemma_all_claimed();
    assert(s.trace().opened.d == raw.den() && e.devices()[0].wf()) by {
        reveal(invariant_says);
    }
    lemma_table_of_view::<C>(e.devices()[0]);
    theorem_served_lines_right(
        c.plan,
        raw,
        e.devices()[0].view().programs,
        x.1.texts(),
        (modules, lines),
        (sem, kernels),
        ran_on::<C>(),
    );
    reveal(programs_believed);
}

/// **What a session of any root on a mesh did, from the texts of its programs**: the one proof
/// behind the cases below, which say what its premises mean. Of the root it asks one thing more
/// than they do, and each of them shows it: that its lists of operators and formats read the tables
/// of the plan (`tables_are_read`).
pub fn mesh_session_by_its_texts<C: ChipKind, P: RootPicks<Target = MeshTarget<TpuVendor<C>, C>>>(
    s: &LmRunningSession<P>,
    c: Ghost<OpenConfig>,
    modules: Ghost<Seq<Module>>,
    lines: Ghost<Seq<Module>>,
    kernels: Ghost<KernelResults>,
)
    requires
        s.opened_for(c@),
        // The root's lists, which each case below shows.
        tables_are_read(c@.plan, s.session().trace().opened.sem, known_of(kernels@)),
        // The check, outside the server: it made `modules`.
        texts_checked(c@.plan, programs_of(*s), texts_of(*s), modules@),
        // The pinned kernels, which compute `kernels`.
        kernels_keep_texts(
            c@.plan,
            programs_of(*s),
            modules@,
            reading_of(s.session().trace().opened.sem.codecs, c@.plan.policy.codecs@, kernels@),
        ),
        // The lines of the texts.
        lines_of_texts(c@.plan, programs_of(*s), texts_of(*s), modules@, lines@),
        // The compiler, the library and the chips.
        files_hold_lines(
            c@.plan,
            programs_of(*s),
            lines@,
            reading_of(s.session().trace().opened.sem.codecs, c@.plan.policy.codecs@, kernels@),
            ran_on::<C>(),
        ),
        // The kinds of the arrays that a file takes.
        all_kinds_true(
            s.session().execution_state().devices()[0].inner().told().table,
            |file: Seq<u8>| <MeshDevice<C> as TellsItsStory>::file_takes(file),
        ),
        // The logs.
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
        // It says that the session's state is there, without which the two calls say nothing.
        let x = s.session().lemma_opened_from(c@);
        reveal(RunningSession::known_by_invariant_says);
        reveal(RunningSession::answers_says);
        lemma_programs_by_texts::<C, _, _, _, _, _>(&s.session(), c@, (modules@, lines@), kernels@);
    }
    mesh_session_is_a_run::<C, P>(s, c);
}

/// **What a session on v6e chips did is a run of which nothing about its device is assumed**
/// (`v6e_session_is_a_run`), and of its programs only this is believed or was checked outside.
///
/// **It is said of a root and of no model**: of every session of `MeshV6e`, opened for any plan. A
/// target whose programs name v6e chips is opened by that root (`open_v6e`, called by
/// coral-server-device-tpu), unless its model has one of its own, as DeepSeek-V4 has. Whether the
/// premises hold is asked of each target's own plan and programs:
/// - the check of the emitter's crate said yes to each text that the session was opened with
///   (`texts_of`), for every unit that launches it, over this very plan `c.plan`, and `modules` are
///   those that it made. It ran outside the server, over texts that it names by their digests. That
///   its texts are the session's own is so by digest: the tool names what it read by SHA-256, and
///   the start compared the same digests with the strings that it held. That it was run over this
///   plan, and said yes, is the word of the tool; nothing in the server looks;
/// - the pinned kernels compute `kernels`, and each that one of these modules calls keeps its
///   written statement. One and the same `kernels` stands in this line and in the next, and the
///   reader gives it: there has to be one that fits the runs and keeps the statements. Where what a
///   kernel gives hangs on numbers of which nothing is known, `kernels` may say nothing
///   (`Unknown`), and then the file has to hold nothing there; a function that named a number there
///   would be false of the chips;
/// - `lines` are the lines of these texts: each module with every step that stands for several
///   lines written out. The check compared their text with the pinned one, so there are such;
/// - each file was compiled from its text, and each run of it gave arrays that hold what the lines
///   say, of whole numbers and bit patterns (`files_hold_lines`; `xla-text-runs`,
///   `xla-file-of-text`). That the module then says nothing else is proved;
/// - each program's data name the kinds of arrays that its file takes (`xla-program-kinds`).
///
/// Of the logs: the library told of each end that they know (`observe-done`), and what a host reads
/// out of a slot is what was put there (`record-op`). Nothing here says that a chip's rounding is
/// small, nor that a result depends on no byte that a contract does not name
/// (`xla-reads-what-is-named`). And no session is shown for which all of these lines hold together.
pub fn v6e_session_by_its_texts(
    s: &LmRunningSession<MeshV6e>,
    c: Ghost<OpenConfig>,
    modules: Ghost<Seq<Module>>,
    lines: Ghost<Seq<Module>>,
    kernels: Ghost<KernelResults>,
)
    requires
        s.opened_for(c@),
        // The check, outside the server: it made `modules`.
        texts_checked(c@.plan, programs_of(*s), texts_of(*s), modules@),
        // The pinned kernels, which compute `kernels`.
        kernels_keep_texts(
            c@.plan,
            programs_of(*s),
            modules@,
            reading_of(s.session().trace().opened.sem.codecs, c@.plan.policy.codecs@, kernels@),
        ),
        // The lines of the texts.
        lines_of_texts(c@.plan, programs_of(*s), texts_of(*s), modules@, lines@),
        // The compiler, the library and the chips.
        files_hold_lines(
            c@.plan,
            programs_of(*s),
            lines@,
            reading_of(s.session().trace().opened.sem.codecs, c@.plan.policy.codecs@, kernels@),
            ran_on::<V6e>(),
        ),
        // The kinds of the arrays that a file takes.
        all_kinds_true(
            s.session().execution_state().devices()[0].inner().told().table,
            |file: Seq<u8>| <MeshDevice<V6e> as TellsItsStory>::file_takes(file),
        ),
        // The logs.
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
        reveal(RunningSession::known_by_invariant_says);
        reveal(RunningSession::answers_says);
        let x = s.session().lemma_opened_from(c@);
        let raw = lemma_plan_of_session::<V6e, _, _, _, _, _>(&s.session(), c@);
        let sem = s.session().trace().opened.sem;
        lemma_dense_tables_are_read::<LibraryOf<MeshV6e>>(c@.plan, raw, sem, known_of(kernels@));
    }
    mesh_session_by_its_texts::<V6e, MeshV6e>(s, c, modules, lines, kernels);
}

/// **The same of a session of DeepSeek-V4's root, on v6e chips.** Each premise is that of
/// `v6e_session_by_its_texts`, over V4's own operators and formats. Two things are V4's own:
/// - nothing is said of the pinned kernel of the experts: none of its texts is listed, so the check
///   takes no program that calls it;
/// - the check says nothing of a row that is rounded and has, over exact numbers, one of 2^128 or
///   more. Nothing here rests on it: what is taken of a unit are its bytes, as the chips made them.
///
/// **It claims nothing of a server today**: V4's target, which stands on that root, is not served,
/// and no plan was ever opened with it on chips, and the check has not taken all of V4's texts.
pub fn deepseek4_session_by_its_texts(
    s: &LmRunningSession<MeshDeepSeek4>,
    c: Ghost<OpenConfig>,
    modules: Ghost<Seq<Module>>,
    lines: Ghost<Seq<Module>>,
    kernels: Ghost<KernelResults>,
)
    requires
        s.opened_for(c@),
        // The check, outside the server: it made `modules`.
        texts_checked(c@.plan, programs_of(*s), texts_of(*s), modules@),
        // The pinned kernels, which compute `kernels`.
        kernels_keep_texts(
            c@.plan,
            programs_of(*s),
            modules@,
            reading_of(s.session().trace().opened.sem.codecs, c@.plan.policy.codecs@, kernels@),
        ),
        // The lines of the texts.
        lines_of_texts(c@.plan, programs_of(*s), texts_of(*s), modules@, lines@),
        // The compiler, the library and the chips.
        files_hold_lines(
            c@.plan,
            programs_of(*s),
            lines@,
            reading_of(s.session().trace().opened.sem.codecs, c@.plan.policy.codecs@, kernels@),
            ran_on::<V6e>(),
        ),
        // The kinds of the arrays that a file takes.
        all_kinds_true(
            s.session().execution_state().devices()[0].inner().told().table,
            |file: Seq<u8>| <MeshDevice<V6e> as TellsItsStory>::file_takes(file),
        ),
        // The logs.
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
        reveal(RunningSession::known_by_invariant_says);
        reveal(RunningSession::answers_says);
        let x = s.session().lemma_opened_from(c@);
        let raw = lemma_plan_of_session::<V6e, _, _, _, _, _>(&s.session(), c@);
        let sem = s.session().trace().opened.sem;
        lemma_deepseek4_tables_are_read::<LibraryOf<MeshDeepSeek4>>(
            c@.plan,
            raw,
            sem,
            known_of(kernels@),
        );
    }
    mesh_session_by_its_texts::<V6e, MeshDeepSeek4>(s, c, modules, lines, kernels);
}

} // verus!
