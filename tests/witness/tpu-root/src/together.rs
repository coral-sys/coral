//! **What a session's theorem believes of the programs can hold together, over the root's own
//! lists.** `texts::deepseek4_session_by_its_texts` believes of the pinned kernels, of the files
//! and of their arrays five things at once. If two of them ruled each other out, the theorem would
//! say nothing. Here they stand in one line (`programs_together`), with two things beside them:
//! each launch has a run, whatever its program is given, and the root's lists read the plan's
//! tables.
//!
//! **The server's own formats of numbers come first**, and V4's are not those of a dense model: a
//! scale is a power of two, a weight a code with the scale of its block. For them, and for no
//! others that an example would like better, there are results of the kernels, lines, runs and
//! kinds of arrays with which all of it holds (`lemma_deepseek4_programs_together`). Runs over
//! exact numbers are among those that a kernel's statement speaks of.
//!
//! **What it rests on is the yes of a run**: that the check took the texts (`texts_checked`), and
//! that `coral_backend_compiled_texts::witness::check_witness` said yes to the plan, which means
//! `any_formats_by_lines`. Nobody has that yes for V4's plan yet, and none of the texts of the
//! experts' kernel is listed: so the check takes no program that calls it, and nothing is shown of
//! that kernel here. What a file does on the chips stays the driver's word, and no example can make
//! it.
#[cfg(verus_keep_ghost)]
use crate::deepseek4::lemma_deepseek4_tables_are_read;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::said::ProgramText;
use coral_backend_compiled_model::calls::{ArrayKind, RanLists};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::kinds::all_kinds_true;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_texts::{
    program_lines::{files_hold_lines, lines_of_texts, together::*},
    whole_plan::{
        kernels_keep_texts, lemma_dense_tables_are_read, table_of, tables_are_read, texts_checked,
    },
    witness::each_launch_has_a_run,
};
#[cfg(verus_keep_ghost)]
use coral_format_tensor::lists::{DenseCodecs, WithFp4ExpertCodecs};
use coral_lowering_stablehlo::{ir::Module, meaning::KernelResults};
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::proofs::{table_reads::reading_of, unknown_filled::known_of};
#[cfg(verus_keep_ghost)]
use coral_op_dense::operators::DenseOperators;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::{data::DeploymentWire, program::ProgramWire};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::{from_wire::plan_is, verify::library_facts, ServedLibrary};
#[cfg(verus_keep_ghost)]
use coral_rewrite_deepseek4::lists::V4MeshOperators;
#[cfg(verus_keep_ghost)]
use coral_spec::{execution::plan_verifier::env_matches, model::eval::Sem};
use vstd::prelude::*;

verus! {

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// What is chosen for a plan, its texts and its formats: the lines of each text, what the pinned
/// kernels compute, which runs a file has and which kinds of arrays it takes.
pub ghost struct BelievedPrograms {
    /// The lines.
    pub lines: Seq<Module>,
    /// The kernels' results.
    pub kernels: KernelResults,
    /// The runs of a file.
    pub file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
    /// The kinds of arrays that it takes.
    pub file_takes: spec_fn(Seq<u8>) -> Seq<ArrayKind>,
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// **Every line of the theorem that speaks of programs, in its order**, for the formats of `sem`,
/// and beside them that each launch has a run. The last line is what the root's lists show of the
/// plan's tables, for the kernels' results and for those of them that are known.
#[verifier::opaque]
pub open spec fn programs_together(
    w: DeploymentWire,
    sem: Sem,
    (files, texts): (Seq<(ProgramWire, Seq<u8>)>, Seq<ProgramText>),
    modules: Seq<Module>,
    x: BelievedPrograms,
) -> bool {
    let rd = reading_of(sem.codecs, w.policy.codecs@, x.kernels);
    &&& texts_checked(w, files, texts, modules)
    &&& kernels_keep_texts(w, files, modules, rd)
    &&& lines_of_texts(w, files, texts, modules, x.lines)
    &&& files_hold_lines(w, files, x.lines, rd, x.file_ran)
    &&& all_kinds_true(table_of(files), x.file_takes)
    &&& each_launch_has_a_run(w, files, x.file_ran)
    &&& tables_are_read(w, sem, x.kernels) && tables_are_read(w, sem, known_of(x.kernels))
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// **They hold together for any root whose lists read the tables of its plan**, if the check took
/// the texts and the example for any formats got its yes.
pub proof fn lemma_programs_together(
    w: DeploymentWire,
    sem: Sem,
    (files, texts): (Seq<(ProgramWire, Seq<u8>)>, Seq<ProgramText>),
    modules: Seq<Module>,
) -> (x: BelievedPrograms)
    requires
        texts_checked(w, files, texts, modules),
        any_formats_by_lines(w, files, texts, modules),
        forall|kernels: KernelResults| #[trigger] tables_are_read(w, sem, kernels),
    ensures
        programs_together(w, sem, (files, texts), modules, x),
{
    assert(lines_can_hold(w, files, texts, modules, sem.codecs)) by {
        reveal(any_formats_by_lines);
    }
    reveal(lines_can_hold);
    let (lines, kernels, file_ran, file_takes) = choose|
        lines: Seq<Module>,
        kernels: KernelResults,
        file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
        file_takes: spec_fn(Seq<u8>) -> Seq<ArrayKind>,
    | #[trigger]
        lines_together(
            w,
            (files, texts),
            (modules, lines),
            reading_of(sem.codecs, w.policy.codecs@, kernels),
            file_ran,
            file_takes,
        );
    let x = BelievedPrograms { lines, kernels, file_ran, file_takes };
    assert(tables_are_read(w, sem, kernels) && tables_are_read(w, sem, known_of(kernels)));
    assert(programs_together(w, sem, (files, texts), modules, x)) by {
        reveal(lines_together);
        reveal(programs_together);
    }
    x
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// **So for DeepSeek-V4's root**: for a plan that its start took, and the model and the formats
/// that its own lists give.
pub proof fn lemma_deepseek4_programs_together<
    L: ServedLibrary<Ops = V4MeshOperators, Codecs = WithFp4ExpertCodecs<DenseCodecs>>,
>(
    (w, d): (DeploymentWire, DeploymentData),
    (files, texts): (Seq<(ProgramWire, Seq<u8>)>, Seq<ProgramText>),
    modules: Seq<Module>,
) -> (r: (Sem, BelievedPrograms))
    requires
        plan_is(w, d) && library_facts::<L>(d),
        texts_checked(w, files, texts, modules),
        any_formats_by_lines(w, files, texts, modules),
    ensures
        env_matches(L::env(d), r.0),
        programs_together(w, r.0, (files, texts), modules, r.1),
{
    let sem = Sem { policy: L::env(d).policy, codecs: L::env(d).codecs };
    assert forall|kernels: KernelResults| #[trigger] tables_are_read(w, sem, kernels) by {
        lemma_deepseek4_tables_are_read::<L>(w, d, sem, kernels);
    }
    (sem, lemma_programs_together(w, sem, (files, texts), modules))
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// And for the root of the dense models.
pub proof fn lemma_dense_programs_together<
    L: ServedLibrary<Ops = DenseOperators, Codecs = DenseCodecs>,
>(
    (w, d): (DeploymentWire, DeploymentData),
    (files, texts): (Seq<(ProgramWire, Seq<u8>)>, Seq<ProgramText>),
    modules: Seq<Module>,
) -> (r: (Sem, BelievedPrograms))
    requires
        plan_is(w, d) && library_facts::<L>(d),
        texts_checked(w, files, texts, modules),
        any_formats_by_lines(w, files, texts, modules),
    ensures
        env_matches(L::env(d), r.0),
        programs_together(w, r.0, (files, texts), modules, r.1),
{
    let sem = Sem { policy: L::env(d).policy, codecs: L::env(d).codecs };
    assert forall|kernels: KernelResults| #[trigger] tables_are_read(w, sem, kernels) by {
        lemma_dense_tables_are_read::<L>(w, d, sem, kernels);
    }
    (sem, lemma_programs_together(w, sem, (files, texts), modules))
}

} // verus!
