//! **The programs of a session are right, if each file holds what the lines of its text say**
//! (`theorem_served_lines_right`).
//!
//! It is `theorem_served_texts_right` ([`crate::whole_plan`]) from a weaker belief: not that a file
//! keeps the meaning of the module, whose steps may stand for several lines, but that it holds what
//! the lines say, one by one (`file_holds_lines`). That the module then says nothing else is proved
//! (`theorem_file_keeps_meaning` of the emitter's proofs).
//!
//! **What is believed of a pinned kernel is said of the kernel**, in the lines' reading. The
//! modules' reading has of it what it gives whatever the numbers are that nobody knows
//! (`known_of`), and the statements hold there too (`lemma_calls_keep_known`).
#[cfg(verus_keep_ghost)]
use crate::{right::gave, whole_plan::*};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::said::{files_say, ProgramText};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::{
    calls::RanLists, declared::programs_declared, exact::copies_declared,
};
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::{
    checked::unit::text::*,
    ir::Module,
    meaning::{
        believed::*,
        border::ByteReading,
        lines::is_written_out,
        text::{text_of, writes},
        KernelResults,
    },
    proofs::{
        named_text::lemma_says_its_data,
        table_reads::*,
        text::file_lines::{known, theorem_file_keeps_meaning},
        unknown_filled::known_of,
    },
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::{data::DeploymentWire, program::ProgramWire};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::from_wire::*;
#[cfg(verus_keep_ghost)]
use coral_spec::{execution::plan_verifier::plans_have_contracts, model::eval::Sem};
use vstd::prelude::*;

pub mod together;

verus! {

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// **`lines[k]` has the lines of `texts[k]`**, for each launched text: they are those of the module
/// that the check made of it, with each abbreviation written out, and the text is theirs.
#[verifier::opaque]
pub open spec fn lines_of_texts(
    w: DeploymentWire,
    files: Seq<(ProgramWire, Seq<u8>)>,
    texts: Seq<ProgramText>,
    modules: Seq<Module>,
    lines: Seq<Module>,
) -> bool {
    forall|l: UnitLaunch| #[trigger]
        l.is_there(w, files) ==> is_written_out(modules[l.k], lines[l.k]) && writes(lines[l.k])
            && texts[l.k].bytes == text_of(lines[l.k])
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// **Believed of the compiler, the vendor's library and the chips**, in the place of
/// `files_keep_texts`: the runs of each launched program's file hold what the lines of its text
/// say (`file_holds_lines`; assumptions `xla-text-runs` and `xla-file-of-text`). A line gives one
/// number to all who read it, where a compiler may work a number out twice: so of each clamp it is
/// believed for texts alone in which its result, and each value made of it, is read once
/// (`clamps_read_once`), and the check of a text asks that. Of every other whole number that a line
/// makes of one of which nothing is said, it is believed of every text that all who read it find
/// the same one: in the 26 texts of Llama's served target there are 542 such numbers with two
/// readers or more, in 17 of them; in the 16 texts of Gemma's target, which is not served, 362. A
/// model whose texts come later says its own number on its page.
#[verifier::opaque]
pub open spec fn files_hold_lines(
    w: DeploymentWire,
    files: Seq<(ProgramWire, Seq<u8>)>,
    lines: Seq<Module>,
    rd: ByteReading,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    forall|l: UnitLaunch| #[trigger]
        l.is_there(w, files) ==> file_holds_lines(lines[l.k], rd, files[l.k].1, gave(file_ran))
}

/// **So each file keeps what its module means**, and the kernels keep to their statements, in the
/// modules' reading.
pub proof fn theorem_lines_keep_texts(
    w: DeploymentWire,
    files: Seq<(ProgramWire, Seq<u8>)>,
    texts: Seq<ProgramText>,
    (modules, lines): (Seq<Module>, Seq<Module>),
    rd: ByteReading,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        texts_checked(w, files, texts, modules),
        lines_of_texts(w, files, texts, modules, lines),
        kernels_keep_texts(w, files, modules, rd),
        files_hold_lines(w, files, lines, rd, file_ran),
    ensures
        kernels_keep_texts(w, files, modules, known(rd)),
        files_keep_texts(w, files, modules, known(rd), file_ran),
{
    assert forall|l: UnitLaunch| #[trigger] l.is_there(w, files) implies calls_keep(
        modules[l.k],
        known(rd),
    ) by {
        reveal(kernels_keep_texts);
        lemma_calls_keep_known(modules[l.k], rd);
    }
    assert forall|l: UnitLaunch| #[trigger] l.is_there(w, files) implies file_keeps_meaning(
        modules[l.k].program(),
        known(rd),
        files[l.k].1,
        gave(file_ran),
    ) by {
        let (m, n) = (modules[l.k], lines[l.k]);
        assert(m.right()) by {
            reveal(texts_checked);
            reveal(module_checked);
            assert(module_checked(
                m,
                texts[l.k].bytes,
                l.contract(w),
                w.policy.ops@,
                w.policy.codecs@,
            ));
            lemma_says_its_data(m, texts[l.k].bytes);
        }
        reveal(lines_of_texts);
        reveal(files_hold_lines);
        theorem_file_keeps_meaning(m, n, rd, files[l.k].1, gave(file_ran));
    }
    reveal(kernels_keep_texts);
    reveal(files_keep_texts);
}

/// **The programs of a served session are right for the events that launch them, and copy whole
/// numbers exactly**: shown by the start and by the check of the texts, but for what is believed of
/// the lines (`files_hold_lines`) and of the pinned kernels (`kernels_keep_texts`), both in the
/// reading that the codecs' own table gives.
pub proof fn theorem_served_lines_right(
    w: DeploymentWire,
    d: DeploymentData,
    files: Seq<(ProgramWire, Seq<u8>)>,
    texts: Seq<ProgramText>,
    (modules, lines): (Seq<Module>, Seq<Module>),
    (sem, kernels): (Sem, KernelResults),
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        plan_is(w, d) && plans_have_contracts(d.den()) && files_say(files, texts),
        tables_are_read(w, sem, known_of(kernels)),
        texts_checked(w, files, texts, modules),
        lines_of_texts(w, files, texts, modules, lines),
        ({
            let rd = reading_of(sem.codecs, w.policy.codecs@, kernels);
            &&& kernels_keep_texts(w, files, modules, rd)
            &&& files_hold_lines(w, files, lines, rd, file_ran)
        }),
    ensures
        programs_declared(d.den(), table_of(files), file_ran),
        copies_declared(d.den(), table_of(files), sem.codecs, file_ran),
        units_met(w, d.den(), files, texts, modules),
{
    let rd = reading_of(sem.codecs, w.policy.codecs@, kernels);
    theorem_lines_keep_texts(w, files, texts, (modules, lines), rd, file_ran);
    lemma_reading_known(sem.codecs, w.policy.codecs@, kernels);
    let s = CheckedTexts { files, texts, modules };
    theorem_served_texts_right(w, d, s, sem, known_of(kernels), file_ran);
}

} // verus!
