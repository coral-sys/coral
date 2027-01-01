//! **All premises of the theorem over a plan's texts hold together** (`theorem_texts_right`), for
//! this plan, these texts and these files: that is the yes of [`check_witness`]. A premise that no
//! session could meet, or two that rule each other out, would make the theorem say nothing, and a
//! yes here for one plan shows that it is not so.
//!
//! What a yes means is proved. That there is a yes is shown by a run of this checked code, on a
//! small unit and on the plan that is served, and by no proof that ends inside the prover: the
//! digest of a text is a computation, which code is proved to make.
//!
//! **The runs are there.** `file_ran` is no set that somebody assumes: it is that of just those
//! runs that the modules mean (`runs_meant`), and for every launch of the plan, and whatever its
//! program is given, there is one (`each_launch_has_a_run`). So the yes is not that of a plan that
//! launches nothing, nor that of files that never run.
//!
//! **And they hold with the formats of numbers that the server has** (`any_formats`): a served
//! session does not choose how its bytes are read, so the example may not choose it either. For
//! whatever formats are given, there are results of the pinned kernels, runs of the files and kinds
//! of arrays with which all that is believed of the programs holds together.
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented accessors for the data of each variant"
    )
)]
#[cfg(verus_keep_ghost)]
use crate::{
    kinds_alike::{kinds_meant, lemma_kinds_meant, takes_alike},
    program_lines::together::*,
    whole_plan::*,
};
use crate::kinds_alike::has_takes_alike;
use coral_backend_compiled_fit::data::has_ports;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::{
    data::data_of,
    said::{files_say, ProgramText},
};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::{calls::*, kinds::*};
use coral_lowering_stablehlo::builder::finished::NotedModule;
use coral_lowering_stablehlo::checked::{
    alike::check_runs,
    unit::{
        text::{check_module, check_text, TextRefusal},
        WhoHasWhat,
    },
};
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::{
    checked::{tables::reads_the_tables, unit::text::*},
    ir::Module,
    meaning::{believed::*, border::*, ops::is_own, KernelResults, RunsOwn},
    proofs::{
        a_run::*, attended::decoded_by, fitting::kernels_fit, known_kernels::*, table_reads::*,
    },
};
#[cfg(verus_keep_ghost)]
use crate::right::{gave, holds_of};
use coral_plan_ir::data::DeploymentData;
use coral_plan_program_head::check_head;
use coral_plan_schema::{
    data::{ContractWire, DeploymentWire},
    program::ProgramWire,
};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::from_wire::*;
use coral_plan_verifier::from_wire::deployment_of;
#[cfg(verus_keep_ghost)]
use coral_spec::{
    execution::plan_verifier::plans_have_contracts,
    model::eval::{CodecEnv, Sem},
};
use coral_tcb::digest::sha256;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What is taken
// verus-lint: allow(bytes): a text is bytes, and a file is named by those of its digest
/// One program of the plan.
pub struct MadeProgram {
    /// Its data, as the start works with them.
    pub data: ProgramWire,
    /// By what its compiled file is known.
    pub file: Vec<u8>,
    /// Its text.
    pub text: Vec<u8>,
    /// The module that the emitter makes of it.
    pub made: NotedModule,
}

/// Of each unit of one plan, where its nodes are in the module of the program that it launches.
pub struct PlanWalks {
    /// By the unit's number; none where nobody says it.
    pub units: Vec<Option<WhoHasWhat>>,
}

// verus-lint: allow(bytes): a text is bytes, and a file is named by those of its digest
/// The programs' data and files, as the theorem takes them.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn files_of(programs: Seq<MadeProgram>) -> Seq<(ProgramWire, Seq<u8>)> {
    programs.map_values(|p: MadeProgram| (p.data, p.file@))
}

/// Their texts.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn texts_of(programs: Seq<MadeProgram>) -> Seq<ProgramText> {
    programs.map_values(|p: MadeProgram| ProgramText { bytes: p.text@ })
}

/// Their modules.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn modules_of(programs: Seq<MadeProgram>) -> Seq<Module> {
    programs.map_values(|p: MadeProgram| p.made.it())
}

// ---------------------------------------------------------------- What is promised
/// The run keeps what program `p` means, for something that a run can have of its own.
#[verifier::opaque]
pub open spec fn keeps_one(
    p: Program,
    rd: ByteReading,
    takes: Seq<ChipHolds>,
    gives: Seq<ChipHolds>,
) -> bool {
    exists|own: RunsOwn| #[trigger]
        is_own(own) && forall|c: int, v: int|
            0 <= c < p.chips && 0 <= v < those_on(given_arrays(p), c).len()
                ==> #[trigger] output_kept(p, rd, given_world(p, rd, takes, own), gives, c, v)
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// **The runs that the modules mean**: a file ran so if the run keeps what the module of that file
/// means.
#[verifier::opaque]
pub open spec fn runs_meant(
    files: Seq<(ProgramWire, Seq<u8>)>,
    modules: Seq<Module>,
    rd: ByteReading,
) -> spec_fn(Seq<u8>, RanLists) -> bool {
    |file: Seq<u8>, ran: RanLists|
        forall|k: int|
            0 <= k < files.len() && (#[trigger] files[k]).1 == file ==> keeps_one(
                modules[k].program(),
                rd,
                holds_of(ran.takes),
                holds_of(ran.gives),
            )
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// The file ran, given these arrays.
#[verifier::opaque]
pub open spec fn ran_given(
    file: Seq<u8>,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
    takes: Seq<ChipLists>,
) -> bool {
    exists|ran: RanLists| #[trigger] file_ran(file, ran) && ran.takes == takes
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// **Every launch of the plan has a run, whatever its program is given**, and there is a launch.
#[verifier::opaque]
pub open spec fn each_launch_has_a_run(
    w: DeploymentWire,
    files: Seq<(ProgramWire, Seq<u8>)>,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    &&& exists|l: UnitLaunch| #[trigger] l.is_there(w, files)
    &&& forall|l: UnitLaunch, takes: Seq<ChipLists>|
        #![trigger l.is_there(w, files), ran_given(files[l.k].1, file_ran, takes)]
        l.is_there(w, files) ==> ran_given(files[l.k].1, file_ran, takes)
}

// verus-lint: allow(bytes): a text is bytes, and a file is named by those of its digest
/// **The premises of `theorem_texts_right`, all of them, and beside them that there are runs.**
/// What the pinned kernels compute stands in both beliefs, and is one written function here
/// (`known_kernels`), with the kernels that store in it.
#[verifier::opaque]
pub open spec fn premises_hold(
    w: DeploymentWire,
    d: DeploymentData,
    (files, texts, modules): (Seq<(ProgramWire, Seq<u8>)>, Seq<ProgramText>, Seq<Module>),
    (sem, rd): (Sem, ByteReading),
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    &&& plan_is(w, d) && plans_have_contracts(d.den()) && files_say(files, texts)
    &&& texts_checked(w, files, texts, modules)
    &&& reads_the_tables(sem, rd, w.policy.ops@, w.policy.codecs@) && f32_row_is_its_format(
        w.policy.codecs@,
        rd,
    )
    &&& kernels_keep_texts(w, files, modules, rd) && rd.kernels == known_kernels(decoded_by(rd))
    &&& files_keep_texts(w, files, modules, rd, file_ran)
    &&& each_launch_has_a_run(w, files, file_ran)
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// **All that `theorem_served_texts_right` takes as given of what the programs of a session do**,
/// and the kinds of arrays that a file takes: the pinned kernels keep to their statements and each
/// file keeps what its module means; and beside them that there are runs. What a session by its
/// texts believes of the lines instead is `lines_together` ([`crate::program_lines::together`]).
/// What the kernels compute is one written function (`known_kernels`), with those that store in it,
/// which names no number where none is known.
#[verifier::opaque]
pub open spec fn beliefs_hold(
    w: DeploymentWire,
    (files, modules): (Seq<(ProgramWire, Seq<u8>)>, Seq<Module>),
    rd: ByteReading,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
    file_takes: spec_fn(Seq<u8>) -> Seq<ArrayKind>,
) -> bool {
    &&& kernels_keep_texts(w, files, modules, rd) && rd.kernels == known_kernels(decoded_by(rd))
    &&& files_keep_texts(w, files, modules, rd, file_ran)
    &&& all_kinds_true(table_of(files), file_takes)
    &&& each_launch_has_a_run(w, files, file_ran)
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// They can hold together where bytes are read by the formats `cx`, and by nothing else.
#[verifier::opaque]
pub open spec fn beliefs_can_hold(
    w: DeploymentWire,
    files: Seq<(ProgramWire, Seq<u8>)>,
    modules: Seq<Module>,
    cx: CodecEnv,
) -> bool {
    exists|
        kernels: KernelResults,
        file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
        file_takes: spec_fn(Seq<u8>) -> Seq<ArrayKind>,
    | #[trigger]
        beliefs_hold(
            w,
            (files, modules),
            reading_of(cx, w.policy.codecs@, kernels),
            file_ran,
            file_takes,
        )
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// **Whatever the formats are**: they are given first, and the kernels' results, the runs and the
/// kinds are found for them.
#[verifier::opaque]
pub open spec fn any_formats(
    w: DeploymentWire,
    files: Seq<(ProgramWire, Seq<u8>)>,
    modules: Seq<Module>,
) -> bool {
    forall|cx: CodecEnv| #[trigger] beliefs_can_hold(w, files, modules, cx)
}

/// Why there is no yes.
#[derive(Debug)]
pub enum NoWitness {
    /// A unit of a plan names a contract that is not there.
    NoContract(usize, usize),
    /// The text of this program does not begin with its data, or has another digest.
    OtherText(usize),
    /// This program has a value without a port.
    NoPort(usize),
    /// Two programs have one file.
    OneFile(usize, usize),
    /// This program takes other kinds of arrays on one chip than on another.
    OtherKinds(usize),
    /// A run of this program's file is not shown to be there.
    NoRun(usize),
    /// The unit launches this program, and nobody says where its nodes are.
    NoWalk(usize, usize),
    /// The unit is not shown, by the module of the text.
    Unit(usize, usize, TextRefusal),
    /// This program's text is not shown.
    Text(usize, Vec<TextRefusal>),
    /// No unit launches a program.
    NothingLaunched,
}

// ---------------------------------------------------------------- The runs are there
// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// No two programs have one file.
#[verifier::opaque]
pub open spec fn files_differ(files: Seq<(ProgramWire, Seq<u8>)>) -> bool {
    forall|k: int, j: int|
        0 <= k < files.len() && 0 <= j < files.len() && (#[trigger] files[k]).1 == (
        #[trigger] files[j]).1 ==> k == j
}

/// Bytes on chips as the backend writes them down, each array of the kind that the program's data
/// name.
pub(crate) open spec fn lists_for(
    gives: Seq<ChipHolds>,
    kinds: spec_fn(int, int) -> ArrayKind,
) -> Seq<ChipLists> {
    Seq::new(
        gives.len(),
        |c: int|
            ChipLists {
                arrays: Seq::new(
                    gives[c].arrays.len(),
                    |v: int|
                        ChipBytes { chip: c, kind: kinds(c, v), bytes: gives[c].arrays[v].bytes },
                ),
            },
    )
}

/// They hold just those bytes.
pub(crate) proof fn lemma_lists_for(gives: Seq<ChipHolds>, kinds: spec_fn(int, int) -> ArrayKind)
    ensures
        holds_of(lists_for(gives, kinds)) == gives,
{
    let lists = holds_of(lists_for(gives, kinds));
    assert forall|c: int| 0 <= c < gives.len() implies #[trigger] lists[c] == gives[c] by {
        assert(lists[c].arrays =~= gives[c].arrays);
    }
    assert(lists =~= gives);
}

/// **By the runs that the modules mean each file keeps its module's meaning**, and there is a run
/// of each, whatever it is given.
proof fn lemma_runs_meant(
    w: DeploymentWire,
    files: Seq<(ProgramWire, Seq<u8>)>,
    modules: Seq<Module>,
    rd: ByteReading,
    l: UnitLaunch,
)
    requires
        modules.len() == files.len() && files_differ(files) && l.is_there(w, files),
        kernels_fit(rd.kernels),
        forall|k: int|
            0 <= k < modules.len() ==> has_runs(#[trigger] modules[k]) && modules[k].right(),
    ensures
        files_keep_texts(w, files, modules, rd, runs_meant(files, modules, rd)),
        each_launch_has_a_run(w, files, runs_meant(files, modules, rd)),
{
    let file_ran = runs_meant(files, modules, rd);
    assert forall|l: UnitLaunch| #[trigger] l.is_there(w, files) implies file_keeps_meaning(
        modules[l.k].program(),
        rd,
        files[l.k].1,
        gave(file_ran),
    ) by {
        reveal(UnitLaunch::is_there);
        reveal(file_keeps_meaning);
        reveal(keeps_one);
        reveal(runs_meant);
        reveal(gave);
        assert forall|takes: Seq<ChipHolds>, gives: Seq<ChipHolds>| #[trigger]
            gave(file_ran)(files[l.k].1, takes, gives) implies keeps_one(
            modules[l.k].program(),
            rd,
            takes,
            gives,
        ) by {
            let ran = choose|ran: RanLists| #[trigger]
                file_ran(files[l.k].1, ran) && takes == holds_of(ran.takes) && gives == holds_of(
                    ran.gives,
                );
            assert(files[l.k].1 == files[l.k].1);
        }
    }
    assert(files_keep_texts(w, files, modules, rd, file_ran)) by {
        reveal(files_keep_texts);
    }
    assert forall|l: UnitLaunch, takes: Seq<ChipLists>|
        #![trigger l.is_there(w, files), ran_given(files[l.k].1, file_ran, takes)]
        l.is_there(w, files) implies ran_given(files[l.k].1, file_ran, takes) by {
        let ran = lemma_a_launch_ran(w, files, modules, rd, l, takes);
        assert(file_ran(files[l.k].1, ran) && ran.takes == takes);
        reveal(ran_given);
    }
    assert(l.is_there(w, files));
    reveal(each_launch_has_a_run);
}

/// The run of one launch that was given `takes`.
proof fn lemma_a_launch_ran(
    w: DeploymentWire,
    files: Seq<(ProgramWire, Seq<u8>)>,
    modules: Seq<Module>,
    rd: ByteReading,
    l: UnitLaunch,
    takes: Seq<ChipLists>,
) -> (ran: RanLists)
    requires
        modules.len() == files.len() && files_differ(files) && l.is_there(w, files),
        kernels_fit(rd.kernels),
        forall|k: int|
            0 <= k < modules.len() ==> has_runs(#[trigger] modules[k]) && modules[k].right(),
    ensures
        runs_meant(files, modules, rd)(files[l.k].1, ran) && ran.takes == takes,
{
    let k = l.k;
    assert(0 <= k < files.len()) by {
        reveal(UnitLaunch::is_there);
    }
    let (m, data) = (modules[k], data_of(files[k].0, files[k].1));
    let (own, gives) = lemma_a_run_is_there(m, rd, holds_of(takes));
    let kinds = |c: int, v: int| data.gives[those_on(given_arrays(m.program()), c)[v]].kind;
    let ran = RanLists { takes, gives: lists_for(gives, kinds) };
    lemma_lists_for(gives, kinds);
    assert(keeps_one(m.program(), rd, holds_of(ran.takes), holds_of(ran.gives))) by {
        reveal(keeps_one);
    }
    assert(runs_meant(files, modules, rd)(files[k].1, ran)) by {
        reveal(runs_meant);
        reveal(files_differ);
    }
    ran
}

// ---------------------------------------------------------------- The rest of the premises
/// **The model, the reading and the runs**: with them the believed premises hold too.
proof fn lemma_all_hold(
    w: DeploymentWire,
    d: DeploymentData,
    programs: Seq<MadeProgram>,
    l: UnitLaunch,
)
    requires
        plan_is(w, d) && plans_have_contracts(d.den()),
        files_say(files_of(programs), texts_of(programs)) && files_differ(files_of(programs)),
        texts_checked(w, files_of(programs), texts_of(programs), modules_of(programs)),
        l.is_there(w, files_of(programs)),
        forall|k: int|
            0 <= k < programs.len() ==> has_runs(#[trigger] modules_of(programs)[k]) && modules_of(
                programs,
            )[k].right(),
    ensures
        exists|sem: Sem, rd: ByteReading, file_ran: spec_fn(Seq<u8>, RanLists) -> bool| #[trigger]
            premises_hold(
                w,
                d,
                (files_of(programs), texts_of(programs), modules_of(programs)),
                (sem, rd),
                file_ran,
            ),
{
    let (files, modules) = (files_of(programs), modules_of(programs));
    let (ops, codecs, c) = (w.policy.ops@, w.policy.codecs@, l.contract(w));
    assert(module_checked(modules[l.k], texts_of(programs)[l.k].bytes, c, ops, codecs)) by {
        reveal(texts_checked);
    }
    let (sem, rd) = lemma_a_reading_for_checked(
        modules[l.k],
        texts_of(programs)[l.k].bytes,
        c,
        ops,
        codecs,
    );
    assert(kernels_keep_texts(w, files, modules, rd)) by {
        reveal(kernels_keep_texts);
        assert forall|l: UnitLaunch| #[trigger] l.is_there(w, files) implies calls_keep(
            modules[l.k],
            rd,
        ) by {
            lemma_a_modules_calls_keep(modules[l.k], rd);
        }
    }
    let file_ran = runs_meant(files, modules, rd);
    lemma_runs_meant(w, files, modules, rd, l);
    assert(premises_hold(w, d, (files, texts_of(programs), modules), (sem, rd), file_ran)) by {
        reveal(premises_hold);
    }
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// Of each program every chip takes the same kinds.
pub(crate) open spec fn kinds_are_alike(files: Seq<(ProgramWire, Seq<u8>)>) -> bool {
    forall|k: int| 0 <= k < files.len() ==> takes_alike((#[trigger] files[k]).0)
}

/// Whether they do.
fn check_kinds(programs: &[MadeProgram]) -> (r: Result<(), NoWitness>)
    ensures
        r is Ok ==> kinds_are_alike(files_of(programs@)),
{
    let ghost files = files_of(programs@);
    let mut k: usize = 0;
    while k < programs.len()
        invariant
            k <= programs@.len() && files == files_of(programs@),
            forall|j: int| 0 <= j < k ==> takes_alike((#[trigger] files[j]).0),
        decreases programs@.len() - k,
    {
        if !has_takes_alike(&programs[k].data) {
            return Err(NoWitness::OtherKinds(k));
        }
        assert(files[k as int].0 == programs@[k as int].data);
        k += 1;
    }
    Ok(())
}

/// **What is believed holds together by the reading of any formats.** The kernels' results are
/// found for that very reading, and the runs behind them.
proof fn lemma_beliefs_can_hold(
    w: DeploymentWire,
    programs: Seq<MadeProgram>,
    l: UnitLaunch,
    cx: CodecEnv,
)
    requires
        files_differ(files_of(programs)) && l.is_there(w, files_of(programs)),
        kinds_are_alike(files_of(programs)),
        forall|k: int|
            0 <= k < programs.len() ==> has_runs(#[trigger] modules_of(programs)[k]) && modules_of(
                programs,
            )[k].right(),
    ensures
        beliefs_can_hold(w, files_of(programs), modules_of(programs), cx),
{
    let (files, modules) = (files_of(programs), modules_of(programs));
    let kernels = lemma_kernels_by_the_table(cx, w.policy.codecs@);
    let rd = reading_of(cx, w.policy.codecs@, kernels);
    assert(kernels_keep_texts(w, files, modules, rd)) by {
        reveal(kernels_keep_texts);
        assert forall|l: UnitLaunch| #[trigger] l.is_there(w, files) implies calls_keep(
            modules[l.k],
            rd,
        ) by {
            lemma_a_modules_calls_keep(modules[l.k], rd);
        }
    }
    let file_ran = runs_meant(files, modules, rd);
    lemma_runs_meant(w, files, modules, rd, l);
    lemma_kinds_meant(files);
    assert(beliefs_hold(w, (files, modules), rd, file_ran, kinds_meant(files))) by {
        reveal(beliefs_hold);
    }
    reveal(beliefs_can_hold);
}

// ---------------------------------------------------------------- The parts that code sees
/// The two are the same bytes.
fn same_list(a: &[u8], b: &[u8]) -> (r: bool)
    ensures
        r == (a@ == b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len() && a@.len() == b@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] a@[j] == b@[j],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    proof {
        assert(a@ =~= b@);
    }
    true
}

/// Whether each program's text says its data and has its digest, and each has its ports and runs.
fn check_programs(programs: &[MadeProgram]) -> (r: Result<(), NoWitness>)
    ensures
        r is Ok ==> files_say(files_of(programs@), texts_of(programs@)) && forall|k: int|
            0 <= k < programs@.len() ==> has_runs(#[trigger] modules_of(programs@)[k])
                && modules_of(programs@)[k].right(),
{
    let ghost (files, texts) = (files_of(programs@), texts_of(programs@));
    let mut k: usize = 0;
    while k < programs.len()
        invariant
            k <= programs@.len() && files == files_of(programs@) && texts == texts_of(programs@),
            forall|h: int|
                #![trigger files[h]]
                #![trigger texts[h]]
                0 <= h < k ==> coral_plan_program_head::text_says(texts[h].bytes, files[h].0)
                    && files[h].0.text_sha256@ == coral_tcb::digest::spec_sha256(texts[h].bytes)
                    && coral_backend_compiled_fit::data::ported(files[h].0),
            forall|h: int|
                0 <= h < k ==> has_runs(#[trigger] modules_of(programs@)[h]) && modules_of(
                    programs@,
                )[h].right(),
        decreases programs@.len() - k,
    {
        let p = &programs[k];
        let digest = sha256(p.text.as_slice());
        if !check_head(p.text.as_slice(), &p.data) || !same_digest(&digest, &p.data.text_sha256) {
            return Err(NoWitness::OtherText(k));
        }
        if !has_ports(&p.data) {
            return Err(NoWitness::NoPort(k));
        }
        if !check_runs(&p.made) {
            return Err(NoWitness::NoRun(k));
        }
        k += 1;
    }
    proof {
        reveal(files_say);
    }
    Ok(())
}

/// The two digests are the same.
fn same_digest(a: &[u8; 32], b: &[u8; 32]) -> (r: bool)
    ensures
        r == (a@ == b@),
{
    let mut i: usize = 0;
    while i < 32
        invariant
            i <= 32,
            forall|j: int| 0 <= j < i ==> #[trigger] a@[j] == b@[j],
        decreases 32 - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    proof {
        assert(a@ =~= b@);
    }
    true
}

/// Whether no two programs have one file.
fn check_files(programs: &[MadeProgram]) -> (r: Result<(), NoWitness>)
    ensures
        r is Ok ==> files_differ(files_of(programs@)),
{
    let ghost files = files_of(programs@);
    let mut k: usize = 0;
    while k < programs.len()
        invariant
            k <= programs@.len() && files == files_of(programs@),
            forall|h: int, j: int|
                0 <= j < h < k ==> #[trigger] files[h].1 != #[trigger] files[j].1,
        decreases programs@.len() - k,
    {
        let mut j: usize = 0;
        while j < k
            invariant
                j <= k < programs@.len() && files == files_of(programs@),
                forall|i: int| 0 <= i < j ==> files[k as int].1 != (#[trigger] files[i]).1,
            decreases k - j,
        {
            if same_list(programs[k].file.as_slice(), programs[j].file.as_slice()) {
                return Err(NoWitness::OneFile(j, k));
            }
            j += 1;
        }
        k += 1;
    }
    proof {
        reveal(files_differ);
    }
    Ok(())
}

// ---------------------------------------------------------------- The units
/// What was found of launch `l`: the module of its program meets the contract of its unit, and the
/// program is noted as one that is launched.
spec fn launch_shown(
    w: DeploymentWire,
    programs: Seq<MadeProgram>,
    launched: Seq<Option<(usize, usize)>>,
    l: UnitLaunch,
) -> bool {
    l.is_there(w, files_of(programs)) ==> launched[l.k] is Some && module_is_right(
        modules_of(programs)[l.k],
        l.contract(w),
        w.policy.ops@,
        w.policy.codecs@,
    )
}

/// The first unit that launches each program, where one does, is a unit of the plan.
spec fn are_units(w: DeploymentWire, launched: Seq<Option<(usize, usize)>>) -> bool {
    forall|k: int|
        0 <= k < launched.len() ==> ((#[trigger] launched[k]) matches Some(at) ==> has_unit(
            w,
            at.0 as int,
            at.1 as int,
        ))
}

/// The contract of a unit that is there.
fn contract_there(w: &DeploymentWire, q: usize, u: usize) -> (c: &ContractWire)
    requires
        has_unit(*w, q as int, u as int),
    ensures
        *c == contract_at(*w, q as int, u as int),
{
    // The list is no longer than an index counts, and the number is below its length.
    let (at, many) = (w.plans[q].units[u].contract.0, w.contracts.len());
    assert(at < many);
    &w.contracts[at as usize]
}

/// Below the first plan, unit or event there is no launch.
proof fn lemma_none_below(w: DeploymentWire, files: Seq<(ProgramWire, Seq<u8>)>)
    ensures
        forall|l: UnitLaunch| l.q < 0 || l.u < 0 || l.j < 0 ==> !#[trigger] l.is_there(w, files),
{
    reveal(UnitLaunch::is_there);
}

/// One launch of a unit.
spec fn launch_at((q, u, j): (int, int, int), k: int) -> UnitLaunch {
    UnitLaunch { q, u, j, k }
}

/// More that is noted takes nothing back.
spec fn notes_more(a: Seq<Option<(usize, usize)>>, b: Seq<Option<(usize, usize)>>) -> bool {
    a.len() == b.len() && forall|k: int|
        0 <= k < a.len() && a[k] is Some ==> (#[trigger] b[k]) is Some
}

/// One event of a unit: every program that it launches.
fn check_event(
    w: &DeploymentWire,
    programs: &[MadeProgram],
    (q, u, j): (usize, usize, usize),
    walk: &Option<WhoHasWhat>,
    launched: &mut Vec<Option<(usize, usize)>>,
) -> (r: Result<(), NoWitness>)
    requires
        has_unit(*w, q as int, u as int) && old(launched)@.len() == programs@.len(),
        j < contract_at(*w, q as int, u as int).events@.len() && are_units(*w, old(launched)@),
    ensures
        r is Ok ==> notes_more(old(launched)@, final(launched)@) && are_units(*w, final(launched)@)
            && forall|k: int|
            launch_shown(
                *w,
                programs@,
                final(launched)@,
                #[trigger] launch_at((q as int, u as int, j as int), k),
            ),
{
    let contract = contract_there(w, q, u);
    let ghost here = (q as int, u as int, j as int);
    let ghost files = files_of(programs@);
    let event = &contract.events[j];
    if event.launches.len() != 1 {
        proof {
            assert forall|k: int| !(#[trigger] launch_at(here, k)).is_there(*w, files) by {
                reveal(UnitLaunch::is_there);
            }
        }
        return Ok(());
    }
    let mut k: usize = 0;
    while k < programs.len()
        invariant
            k <= programs@.len() && launched@.len() == programs@.len(),
            files == files_of(programs@) && has_unit(*w, q as int, u as int),
            *contract == contract_at(*w, q as int, u as int) && j < contract.events@.len(),
            *event == contract.events@[j as int] && event.launches@.len() == 1,
            here == (q as int, u as int, j as int),
            notes_more(old(launched)@, launched@) && are_units(*w, launched@),
            forall|h: int|
                0 <= h < k ==> launch_shown(
                    *w,
                    programs@,
                    launched@,
                    #[trigger] launch_at(here, h),
                ),
        decreases programs@.len() - k,
    {
        let p = &programs[k];
        let ghost was = launched@;
        if same_list_and_digest(event.launches[0].digest.as_slice(), &p.data.text_sha256) {
            let Some(who) = walk else {
                return Err(NoWitness::NoWalk(q, u));
            };
            let policy = &w.policy;
            match check_module(&p.made, who, contract, policy.ops.as_slice(), &policy.codecs) {
                Ok(()) => {},
                Err(why) => return Err(NoWitness::Unit(q, u, why)),
            }
            launched.set(k, Some((q, u)));
        } else {
            proof {
                assert(!launch_at(here, k as int).is_there(*w, files)) by {
                    reveal(UnitLaunch::is_there);
                }
            }
        }
        proof {
            assert forall|h: int| 0 <= h < k + 1 implies launch_shown(
                *w,
                programs@,
                launched@,
                #[trigger] launch_at(here, h),
            ) by {
                if h < k {
                    assert(launch_shown(*w, programs@, was, launch_at(here, h)));
                    reveal(UnitLaunch::is_there);
                }
            }
        }
        k += 1;
    }
    proof {
        assert forall|k: int|
            launch_shown(*w, programs@, launched@, #[trigger] launch_at(here, k)) by {
            if !(0 <= k < programs@.len()) {
                reveal(UnitLaunch::is_there);
            }
        }
    }
    Ok(())
}

/// The bytes of the list are those of the digest.
fn same_list_and_digest(a: &[u8], b: &[u8; 32]) -> (r: bool)
    ensures
        r == (a@ == b@),
{
    if a.len() != 32 {
        proof {
            assert(b@.len() == 32);
        }
        return false;
    }
    let mut i: usize = 0;
    while i < 32
        invariant
            i <= 32 && a@.len() == 32,
            forall|j: int| 0 <= j < i ==> #[trigger] a@[j] == b@[j],
        decreases 32 - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    proof {
        assert(a@ =~= b@);
    }
    true
}

/// One unit: every event of it.
fn check_unit(
    w: &DeploymentWire,
    programs: &[MadeProgram],
    (q, u): (usize, usize),
    walk: &Option<WhoHasWhat>,
    launched: &mut Vec<Option<(usize, usize)>>,
) -> (r: Result<(), NoWitness>)
    requires
        has_unit(*w, q as int, u as int) && old(launched)@.len() == programs@.len(),
        are_units(*w, old(launched)@),
    ensures
        r is Ok ==> notes_more(old(launched)@, final(launched)@) && are_units(*w, final(launched)@)
            && forall|l: UnitLaunch|
            l.q == q && l.u == u ==> #[trigger] launch_shown(*w, programs@, final(launched)@, l),
{
    let contract = contract_there(w, q, u);
    proof {
        lemma_none_below(*w, files_of(programs@));
    }
    let mut j: usize = 0;
    while j < contract.events.len()
        invariant
            launched@.len() == programs@.len() && has_unit(*w, q as int, u as int),
            *contract == contract_at(*w, q as int, u as int) && j <= contract.events@.len(),
            notes_more(old(launched)@, launched@) && are_units(*w, launched@),
            forall|l: UnitLaunch|
                l.q == q && l.u == u && l.j < j ==> #[trigger] launch_shown(
                    *w,
                    programs@,
                    launched@,
                    l,
                ),
        decreases contract.events@.len() - j,
    {
        let ghost was = launched@;
        check_event(w, programs, (q, u, j), walk, launched)?;
        proof {
            assert forall|l: UnitLaunch|
                l.q == q && l.u == u && l.j < j + 1 implies #[trigger] launch_shown(
                *w,
                programs@,
                launched@,
                l,
            ) by {
                if l.j < j {
                    assert(launch_shown(*w, programs@, was, l));
                    reveal(UnitLaunch::is_there);
                } else {
                    let own = launch_at((q as int, u as int, j as int), l.k);
                    assert(l == own);
                    assert(launch_shown(*w, programs@, launched@, own));
                }
            }
        }
        j += 1;
    }
    proof {
        assert forall|l: UnitLaunch| l.q == q && l.u == u implies #[trigger] launch_shown(
            *w,
            programs@,
            launched@,
            l,
        ) by {
            if l.j >= contract.events@.len() {
                reveal(UnitLaunch::is_there);
            }
        }
    }
    Ok(())
}

/// What is found of the units of all plans.
spec fn units_shown(
    w: DeploymentWire,
    programs: Seq<MadeProgram>,
    launched: Seq<Option<(usize, usize)>>,
) -> bool {
    &&& launched.len() == programs.len() && are_units(w, launched)
    &&& forall|l: UnitLaunch| #[trigger] launch_shown(w, programs, launched, l)
    &&& forall|q: int, u: int|
        0 <= q < w.plans@.len() && 0 <= u < w.plans@[q].units@.len() ==> #[trigger] has_unit(
            w,
            q,
            u,
        )
}

/// The units of one plan.
fn check_plan(
    w: &DeploymentWire,
    programs: &[MadeProgram],
    q: usize,
    walks: &[Option<WhoHasWhat>],
    launched: &mut Vec<Option<(usize, usize)>>,
) -> (r: Result<(), NoWitness>)
    requires
        q < w.plans@.len() && old(launched)@.len() == programs@.len(),
        are_units(*w, old(launched)@),
    ensures
        r is Ok ==> notes_more(old(launched)@, final(launched)@) && are_units(*w, final(launched)@)
            && (forall|l: UnitLaunch|
            l.q == q ==> #[trigger] launch_shown(*w, programs@, final(launched)@, l)) && (forall|
            u: int,
        |
            0 <= u < w.plans@[q as int].units@.len() ==> #[trigger] has_unit(*w, q as int, u)),
{
    let units = &w.plans[q].units;
    let none: Option<WhoHasWhat> = None;
    proof {
        lemma_none_below(*w, files_of(programs@));
    }
    let mut u: usize = 0;
    while u < units.len()
        invariant
            q < w.plans@.len() && *units == w.plans@[q as int].units && u <= units@.len(),
            launched@.len() == programs@.len() && none is None,
            notes_more(old(launched)@, launched@) && are_units(*w, launched@),
            forall|l: UnitLaunch|
                l.q == q && l.u < u ==> #[trigger] launch_shown(*w, programs@, launched@, l),
            forall|v: int| 0 <= v < u ==> #[trigger] has_unit(*w, q as int, v),
        decreases units@.len() - u,
    {
        if units[u].contract.0 >= w.contracts.len() as u64 {
            return Err(NoWitness::NoContract(q, u));
        }
        let walk = if u < walks.len() {
            &walks[u]
        } else {
            &none
        };
        let ghost was = launched@;
        proof {
            assert(has_unit(*w, q as int, u as int));
        }
        check_unit(w, programs, (q, u), walk, launched)?;
        proof {
            assert forall|l: UnitLaunch| l.q == q && l.u < u + 1 implies #[trigger] launch_shown(
                *w,
                programs@,
                launched@,
                l,
            ) by {
                if l.u < u {
                    assert(launch_shown(*w, programs@, was, l));
                    reveal(UnitLaunch::is_there);
                }
            }
        }
        u += 1;
    }
    proof {
        assert forall|l: UnitLaunch| l.q == q implies #[trigger] launch_shown(
            *w,
            programs@,
            launched@,
            l,
        ) by {
            if l.u >= units@.len() {
                reveal(UnitLaunch::is_there);
            }
        }
    }
    Ok(())
}

/// The units of all plans.
fn check_plans(w: &DeploymentWire, programs: &[MadeProgram], walks: &[PlanWalks]) -> (r: Result<
    Vec<Option<(usize, usize)>>,
    NoWitness,
>)
    ensures
        r matches Ok(launched) ==> units_shown(*w, programs@, launched@),
{
    let mut launched: Vec<Option<(usize, usize)>> = Vec::new();
    while launched.len() < programs.len()
        invariant
            launched@.len() <= programs@.len(),
            forall|k: int| 0 <= k < launched@.len() ==> (#[trigger] launched@[k]) is None,
        decreases programs@.len() - launched@.len(),
    {
        launched.push(None);
    }
    let none: Vec<Option<WhoHasWhat>> = Vec::new();
    proof {
        lemma_none_below(*w, files_of(programs@));
    }
    let mut q: usize = 0;
    while q < w.plans.len()
        invariant
            q <= w.plans@.len() && launched@.len() == programs@.len(),
            are_units(*w, launched@),
            forall|l: UnitLaunch| l.q < q ==> #[trigger] launch_shown(*w, programs@, launched@, l),
            forall|p: int, u: int|
                0 <= p < q && 0 <= u < w.plans@[p].units@.len() ==> #[trigger] has_unit(*w, p, u),
        decreases w.plans@.len() - q,
    {
        let own = if q < walks.len() {
            walks[q].units.as_slice()
        } else {
            none.as_slice()
        };
        let ghost was = launched@;
        check_plan(w, programs, q, own, &mut launched)?;
        proof {
            assert forall|l: UnitLaunch| l.q < q + 1 implies #[trigger] launch_shown(
                *w,
                programs@,
                launched@,
                l,
            ) by {
                if l.q < q {
                    assert(launch_shown(*w, programs@, was, l));
                    reveal(UnitLaunch::is_there);
                }
            }
        }
        q += 1;
    }
    proof {
        assert forall|l: UnitLaunch| #[trigger] launch_shown(*w, programs@, launched@, l) by {
            if l.q >= w.plans@.len() {
                reveal(UnitLaunch::is_there);
            }
        }
    }
    Ok(launched)
}

/// The text of each launched program is that of its module, which calls listed kernels, and the
/// codecs have one row a format.
spec fn texts_shown(
    w: DeploymentWire,
    programs: Seq<MadeProgram>,
    launched: Seq<Option<(usize, usize)>>,
    from: int,
) -> bool {
    forall|k: int|
        from <= k < programs.len() && launched[k] is Some ==> text_shown(w, #[trigger] programs[k])
}

/// It is that of its module, for some contract.
spec fn text_shown(w: DeploymentWire, p: MadeProgram) -> bool {
    exists|c: ContractWire| #[trigger]
        module_checked(p.made.it(), p.text@, c, w.policy.ops@, w.policy.codecs@)
}

/// Whether each is.
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
fn check_texts(
    w: &DeploymentWire,
    programs: Vec<MadeProgram>,
    launched: &[Option<(usize, usize)>],
    walks: &[PlanWalks],
) -> (r: Result<(), NoWitness>)
    requires
        launched@.len() == programs@.len() && are_units(*w, launched@),
    ensures
        r is Ok ==> texts_shown(*w, programs@, launched@, 0),
{
    let ghost all = programs@;
    let mut left = programs;
    while !left.is_empty()
        invariant
            left@.len() <= all.len() && left@ == all.take(left@.len() as int),
            launched@.len() == all.len() && are_units(*w, launched@),
            texts_shown(*w, all, launched@, left@.len() as int),
        decreases left@.len(),
    {
        let ghost was = left@;
        let Some(p) = left.pop() else {
            return Ok(());
        };
        let k = left.len();
        proof {
            assert(p == all[k as int]);
            assert(left@ =~= all.take(k as int));
        }
        if let Some((q, u)) = launched[k] {
            proof {
                assert(has_unit(*w, q as int, u as int));
            }
            let contract = contract_there(w, q, u);
            if q >= walks.len() || u >= walks[q].units.len() {
                return Err(NoWitness::NoWalk(q, u));
            }
            let Some(who) = &walks[q].units[u] else {
                return Err(NoWitness::NoWalk(q, u));
            };
            let MadeProgram { data: _, file: _, text, made } = p;
            let policy = &w.policy;
            let no = check_text(
                text.as_slice(),
                made,
                who,
                contract,
                policy.ops.as_slice(),
                &policy.codecs,
            );
            if !no.is_empty() {
                return Err(NoWitness::Text(k, no));
            }
            proof {
                assert(text_shown(*w, all[k as int]));
            }
        }
        proof {
            assert forall|h: int| k <= h < all.len() && launched@[h] is Some implies text_shown(
                *w,
                #[trigger] all[h],
            ) by {}
        }
    }
    Ok(())
}

/// Each unit's contract is there in the checked data as well.
proof fn lemma_contracts_there(w: DeploymentWire, d: DeploymentData)
    requires
        plan_is(w, d),
        forall|q: int, u: int|
            0 <= q < w.plans@.len() && 0 <= u < w.plans@[q].units@.len() ==> #[trigger] has_unit(
                w,
                q,
                u,
            ),
    ensures
        plans_have_contracts(d.den()),
{
    lemma_same_units(w, d);
    assert forall|q: int, u: int|
        0 <= q < d.den().plans.len() && 0 <= u
            < d.den().plans[q].units.len() implies d.den().contracts.contains_key(
        #[trigger] d.den().plans[q].units[u].contract,
    ) by {
        assert(d.den().plans[q].units.len() == w.plans@[q].units@.len());
        assert(has_unit(w, q, u));
        lemma_contract_there(w, d, q, u);
    }
}

/// **Whether all premises of `theorem_texts_right` hold together for this plan** and these
/// programs, with runs that are there. `walks` says of each unit where its nodes are in the module
/// of the program that it launches. The checked data of the plan come back.
///
/// The second promise is that of a served session, whose formats of numbers are given and not
/// chosen: what is believed of its programs can hold together with them.
///
/// # Errors
/// What is not shown, the first that is met.
pub fn check_witness(w: DeploymentWire, programs: Vec<MadeProgram>, walks: &[PlanWalks]) -> (r:
    Result<DeploymentData, NoWitness>)
    ensures
        r matches Ok(d) ==> exists|
            sem: Sem,
            rd: ByteReading,
            file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
        | #[trigger]
            premises_hold(
                w,
                d,
                (files_of(programs@), texts_of(programs@), modules_of(programs@)),
                (sem, rd),
                file_ran,
            ),
        r is Ok ==> any_formats(w, files_of(programs@), modules_of(programs@)),
        r is Ok ==> any_formats_by_lines(
            w,
            files_of(programs@),
            texts_of(programs@),
            modules_of(programs@),
        ),
{
    let ghost all = programs@;
    check_programs(programs.as_slice())?;
    check_files(programs.as_slice())?;
    check_kinds(programs.as_slice())?;
    let launched = check_plans(&w, programs.as_slice(), walks)?;
    let mut first: Option<usize> = None;
    let mut k: usize = 0;
    while k < launched.len()
        invariant
            k <= launched@.len(),
            first matches Some(h) ==> h < launched@.len() && launched@[h as int] is Some,
        decreases launched@.len() - k,
    {
        if launched[k].is_some() {
            first = Some(k);
        }
        k += 1;
    }
    let Some(one) = first else {
        return Err(NoWitness::NothingLaunched);
    };
    if !launches_it(&w, programs.as_slice(), launched.as_slice(), one) {
        return Err(NoWitness::NothingLaunched);
    }
    check_texts(&w, programs, launched.as_slice(), walks)?;
    let d = deployment_of(w);
    proof {
        let (files, texts, modules) = (files_of(all), texts_of(all), modules_of(all));
        lemma_contracts_there(w, d);
        assert(texts_checked(w, files, texts, modules)) by {
            reveal(texts_checked);
            assert forall|l: UnitLaunch| #[trigger] l.is_there(w, files) implies module_checked(
                modules[l.k],
                texts[l.k].bytes,
                l.contract(w),
                w.policy.ops@,
                w.policy.codecs@,
            ) by {
                assert(launch_shown(w, all, launched@, l));
                assert(0 <= l.k < all.len()) by {
                    reveal(UnitLaunch::is_there);
                }
                assert(text_shown(w, all[l.k]));
                reveal(module_checked);
            }
        }
        let l = lemma_some_launch(w, files);
        lemma_all_hold(w, d, all, l);
        assert forall|cx: CodecEnv| #[trigger] beliefs_can_hold(w, files, modules, cx) by {
            lemma_beliefs_can_hold(w, all, l, cx);
        }
        reveal(any_formats);
        assert forall|cx: CodecEnv| #[trigger] lines_can_hold(w, files, texts, modules, cx) by {
            lemma_lines_can_hold(w, (files, texts), modules, l, cx);
        }
        reveal(any_formats_by_lines);
    }
    Ok(d)
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// One of the launches that are there.
proof fn lemma_some_launch(w: DeploymentWire, files: Seq<(ProgramWire, Seq<u8>)>) -> (l: UnitLaunch)
    requires
        exists|l: UnitLaunch| #[trigger] l.is_there(w, files),
    ensures
        l.is_there(w, files),
{
    choose|l: UnitLaunch| #[trigger] l.is_there(w, files)
}

/// Whether the unit that is noted for program `k` launches it: so there is a launch.
fn launches_it(
    w: &DeploymentWire,
    programs: &[MadeProgram],
    launched: &[Option<(usize, usize)>],
    k: usize,
) -> (r: bool)
    requires
        launched@.len() == programs@.len() && k < programs@.len() && are_units(*w, launched@),
    ensures
        r ==> exists|l: UnitLaunch| #[trigger] l.is_there(*w, files_of(programs@)),
{
    let Some((q, u)) = launched[k] else {
        return false;
    };
    proof {
        assert(has_unit(*w, q as int, u as int));
    }
    let contract = contract_there(w, q, u);
    let mut j: usize = 0;
    while j < contract.events.len()
        invariant
            j <= contract.events@.len() && *contract == contract_at(*w, q as int, u as int),
            has_unit(*w, q as int, u as int) && k < programs@.len(),
        decreases contract.events@.len() - j,
    {
        let event = &contract.events[j];
        if event.launches.len() == 1 && same_list_and_digest(
            event.launches[0].digest.as_slice(),
            &programs[k].data.text_sha256,
        ) {
            proof {
                let l = UnitLaunch { q: q as int, u: u as int, j: j as int, k: k as int };
                assert(l.is_there(*w, files_of(programs@))) by {
                    reveal(UnitLaunch::is_there);
                }
            }
            return true;
        }
        j += 1;
    }
    false
}

} // verus!
