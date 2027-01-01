//! **What is believed of the lines of a session's texts holds together, with runs**, for whatever
//! formats of numbers the server has (`any_formats_by_lines`): it is part of the yes of
//! [`crate::witness::check_witness`].
//!
//! The formats are given first, since a session does not choose how its bytes are read. For them
//! there are results of the pinned kernels, the lines of each text, runs of the files and kinds of
//! arrays with which the kernels keep to their statements, each file holds what its lines say, and
//! every launch has a run, whatever its program is given (`lines_together`). The modules' own
//! reading needs no example of its own: that the statements hold there is proved for every kernel
//! that keeps to them (`theorem_lines_keep_texts`).
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::{kinds_alike::*, right::holds_of, witness::*};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::data_of;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::{calls::*, kinds::*};
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::{
    meaning::{border::*, lines_say::LinePicks, RunsOwn},
    proofs::{
        a_run::has_runs, fitting::kernels_fit, known_kernels::*, module::*,
        named_text::text_has_runs, text::lines_run::*,
    },
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
use vstd::prelude::*;

verus! {

/// The run holds what the lines of `l` say, for something that a run can have of its own and some
/// integers that the lines find.
#[verifier::opaque]
pub open spec fn holds_lines(
    l: Module,
    rd: ByteReading,
    takes: Seq<ChipHolds>,
    gives: Seq<ChipHolds>,
) -> bool {
    exists|own: RunsOwn, picks: LinePicks| #[trigger] lines_held(l, rd, (own, picks), takes, gives)
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// Whichever program has the file, the run holds what the lines of that program's text say.
#[verifier::opaque]
pub open spec fn ran_by_lines(
    files: Seq<(ProgramWire, Seq<u8>)>,
    lines: Seq<Module>,
    rd: ByteReading,
    file: Seq<u8>,
    ran: RanLists,
) -> bool {
    forall|k: int|
        0 <= k < files.len() && (#[trigger] files[k]).1 == file ==> holds_lines(
            lines[k],
            rd,
            holds_of(ran.takes),
            holds_of(ran.gives),
        )
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// **The runs that the lines mean.**
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn runs_by_lines(
    files: Seq<(ProgramWire, Seq<u8>)>,
    lines: Seq<Module>,
    rd: ByteReading,
) -> spec_fn(Seq<u8>, RanLists) -> bool {
    |file: Seq<u8>, ran: RanLists| ran_by_lines(files, lines, rd, file, ran)
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// **All that is believed of the programs of a session, by the lines of their texts**, and beside
/// it that there are runs.
#[verifier::opaque]
pub open spec fn lines_together(
    w: DeploymentWire,
    (files, texts): (Seq<(ProgramWire, Seq<u8>)>, Seq<ProgramText>),
    (modules, lines): (Seq<Module>, Seq<Module>),
    rd: ByteReading,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
    file_takes: spec_fn(Seq<u8>) -> Seq<ArrayKind>,
) -> bool {
    &&& kernels_keep_texts(w, files, modules, rd)
    &&& lines_of_texts(w, files, texts, modules, lines)
    &&& files_hold_lines(w, files, lines, rd, file_ran)
    &&& all_kinds_true(table_of(files), file_takes)
    &&& each_launch_has_a_run(w, files, file_ran)
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// It can hold together where bytes are read by the formats `cx`.
#[verifier::opaque]
pub open spec fn lines_can_hold(
    w: DeploymentWire,
    files: Seq<(ProgramWire, Seq<u8>)>,
    texts: Seq<ProgramText>,
    modules: Seq<Module>,
    cx: CodecEnv,
) -> bool {
    exists|
        lines: Seq<Module>,
        kernels: KernelResults,
        file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
        file_takes: spec_fn(Seq<u8>) -> Seq<ArrayKind>,
    | #[trigger]
        lines_together(
            w,
            (files, texts),
            (modules, lines),
            reading_of(cx, w.policy.codecs@, kernels),
            file_ran,
            file_takes,
        )
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// **Whatever the formats are**: they are given first, and all else is found for them.
#[verifier::opaque]
pub open spec fn any_formats_by_lines(
    w: DeploymentWire,
    files: Seq<(ProgramWire, Seq<u8>)>,
    texts: Seq<ProgramText>,
    modules: Seq<Module>,
) -> bool {
    forall|cx: CodecEnv| #[trigger] lines_can_hold(w, files, texts, modules, cx)
}

// verus-lint: allow(bytes): a text is bytes, as its digest takes them
/// The module has the text, by these lines, and they have runs.
#[verifier::opaque]
spec fn has_lines(m: Module, text: Seq<u8>, l: Module) -> bool {
    is_written_out(m, l) && writes(l) && text == text_of(l) && has_runs(l)
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// The lines of each launched text have runs.
#[verifier::opaque]
spec fn lines_have_runs(
    w: DeploymentWire,
    files: Seq<(ProgramWire, Seq<u8>)>,
    lines: Seq<Module>,
) -> bool {
    forall|l: UnitLaunch| #[trigger] l.is_there(w, files) ==> has_runs(lines[l.k])
}

/// The lines of each text that is launched.
proof fn lemma_lines_there(
    w: DeploymentWire,
    files: Seq<(ProgramWire, Seq<u8>)>,
    texts: Seq<ProgramText>,
    modules: Seq<Module>,
) -> (lines: Seq<Module>)
    requires
        texts_checked(w, files, texts, modules) && modules.len() == files.len(),
    ensures
        lines_of_texts(w, files, texts, modules, lines) && lines_have_runs(w, files, lines),
{
    let lines = Seq::new(
        modules.len(),
        |k: int| choose|l: Module| #[trigger] has_lines(modules[k], texts[k].bytes, l),
    );
    assert forall|l: UnitLaunch| #[trigger] l.is_there(w, files) implies is_written_out(
        modules[l.k],
        lines[l.k],
    ) && writes(lines[l.k]) && texts[l.k].bytes == text_of(lines[l.k]) && has_runs(lines[l.k]) by {
        let (m, text) = (modules[l.k], texts[l.k].bytes);
        assert(text_has_runs(m, text) && 0 <= l.k < modules.len()) by {
            reveal(texts_checked);
            reveal(module_checked);
            assert(module_checked(m, text, l.contract(w), w.policy.ops@, w.policy.codecs@));
            lemma_launched_file(w, files, l);
        }
        assert(exists|n: Module| #[trigger] has_lines(m, text, n)) by {
            reveal(text_has_runs);
            reveal(has_lines);
            let n = choose|n: Module| #[trigger]
                is_written_out(m, n) && writes(n) && text == text_of(n) && has_runs(n);
            assert(has_lines(m, text, n));
        }
        assert(has_lines(m, text, lines[l.k]));
        reveal(has_lines);
    }
    reveal(lines_of_texts);
    reveal(lines_have_runs);
    lines
}

/// One launch has a run, whatever it is given.
proof fn lemma_a_launch_runs(
    w: DeploymentWire,
    files: Seq<(ProgramWire, Seq<u8>)>,
    texts: Seq<ProgramText>,
    (modules, lines): (Seq<Module>, Seq<Module>),
    rd: ByteReading,
    l: UnitLaunch,
    takes: Seq<ChipLists>,
) -> (ran: RanLists)
    requires
        files_differ(files) && l.is_there(w, files) && kernels_fit(rd.kernels),
        lines_of_texts(w, files, texts, modules, lines),
        lines_have_runs(w, files, lines) && modules[l.k].right(),
    ensures
        runs_by_lines(files, lines, rd)(files[l.k].1, ran) && ran.takes == takes,
{
    let (m, n) = (modules[l.k], lines[l.k]);
    assert(is_written_out(m, n) && writes(n)) by {
        reveal(lines_of_texts);
    }
    assert(has_runs(n)) by {
        reveal(lines_have_runs);
    }
    let (own, gives) = lemma_a_run_of_lines(m, n, rd, holds_of(takes));
    let data = data_of(files[l.k].0, files[l.k].1);
    let kinds = |c: int, v: int| data.gives[those_on(given_arrays(m.program()), c)[v]].kind;
    let ran = RanLists { takes, gives: lists_for(gives, kinds) };
    lemma_lists_for(gives, kinds);
    assert(holds_lines(n, rd, holds_of(ran.takes), holds_of(ran.gives))) by {
        reveal(holds_lines);
    }
    assert(runs_by_lines(files, lines, rd)(files[l.k].1, ran)) by {
        lemma_launched_file(w, files, l);
        reveal(files_differ);
        reveal(ran_by_lines);
    }
    ran
}

/// **With the runs that the lines mean each file holds its lines**, and each launch has a run.
proof fn lemma_runs_by_lines(
    w: DeploymentWire,
    files: Seq<(ProgramWire, Seq<u8>)>,
    texts: Seq<ProgramText>,
    (modules, lines): (Seq<Module>, Seq<Module>),
    rd: ByteReading,
    one: UnitLaunch,
)
    requires
        files_differ(files) && one.is_there(w, files) && kernels_fit(rd.kernels),
        lines_of_texts(w, files, texts, modules, lines) && modules.len() == files.len(),
        lines_have_runs(w, files, lines),
        forall|k: int| 0 <= k < modules.len() ==> (#[trigger] modules[k]).right(),
    ensures
        files_hold_lines(w, files, lines, rd, runs_by_lines(files, lines, rd)),
        each_launch_has_a_run(w, files, runs_by_lines(files, lines, rd)),
{
    let file_ran = runs_by_lines(files, lines, rd);
    assert forall|l: UnitLaunch| #[trigger] l.is_there(w, files) implies file_holds_lines(
        lines[l.k],
        rd,
        files[l.k].1,
        gave(file_ran),
    ) by {
        lemma_launched_file(w, files, l);
        reveal(file_holds_lines);
        reveal(gave);
        assert forall|takes: Seq<ChipHolds>, gives: Seq<ChipHolds>| #[trigger]
            gave(file_ran)(files[l.k].1, takes, gives) implies exists|
            own: RunsOwn,
            picks: LinePicks,
        | #[trigger]
            lines_held(lines[l.k], rd, (own, picks), takes, gives) by {
            let ran = choose|ran: RanLists| #[trigger]
                file_ran(files[l.k].1, ran) && takes == holds_of(ran.takes) && gives == holds_of(
                    ran.gives,
                );
            assert(holds_lines(lines[l.k], rd, takes, gives)) by {
                reveal(ran_by_lines);
                assert(files[l.k].1 == files[l.k].1);
            }
            reveal(holds_lines);
        }
    }
    reveal(files_hold_lines);
    assert forall|l: UnitLaunch, takes: Seq<ChipLists>|
        #![trigger l.is_there(w, files), ran_given(files[l.k].1, file_ran, takes)]
        l.is_there(w, files) implies ran_given(files[l.k].1, file_ran, takes) by {
        lemma_launched_file(w, files, l);
        let ran = lemma_a_launch_runs(w, files, texts, (modules, lines), rd, l, takes);
        assert(file_ran(files[l.k].1, ran) && ran.takes == takes);
        reveal(ran_given);
    }
    reveal(each_launch_has_a_run);
}

/// A launch names one of the files.
proof fn lemma_launched_file(w: DeploymentWire, files: Seq<(ProgramWire, Seq<u8>)>, l: UnitLaunch)
    requires
        l.is_there(w, files),
    ensures
        0 <= l.k < files.len(),
{
    reveal(UnitLaunch::is_there);
}

/// **What is believed of the lines can hold together**, for these programs and any formats.
pub(crate) proof fn lemma_lines_can_hold(
    w: DeploymentWire,
    (files, texts): (Seq<(ProgramWire, Seq<u8>)>, Seq<ProgramText>),
    modules: Seq<Module>,
    one: UnitLaunch,
    cx: CodecEnv,
)
    requires
        files_differ(files) && one.is_there(w, files) && modules.len() == files.len(),
        kinds_are_alike(files) && texts_checked(w, files, texts, modules),
        forall|k: int| 0 <= k < modules.len() ==> (#[trigger] modules[k]).right(),
    ensures
        lines_can_hold(w, files, texts, modules, cx),
{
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
    let lines = lemma_lines_there(w, files, texts, modules);
    let file_ran = runs_by_lines(files, lines, rd);
    lemma_runs_by_lines(w, files, texts, (modules, lines), rd, one);
    lemma_kinds_meant(files);
    assert(lines_together(w, (files, texts), (modules, lines), rd, file_ran, kinds_meant(files)))
        by {
        reveal(lines_together);
    }
    reveal(lines_can_hold);
}

} // verus!
