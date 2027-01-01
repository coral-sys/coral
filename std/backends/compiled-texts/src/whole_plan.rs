//! **From one unit to the plan that a server runs**: what the check read of the plan's plain data
//! is what the start judges, for each unit of each plan (`lemma_unit_contract`), and the operators
//! and number formats that it took for granted are those of the server's own lists
//! (`lemma_served_tables`). Then every run of a file that a unit launches keeps to the unit's
//! event, and every launched text meets its unit's contract (`theorem_texts_right`).
//!
//! It says nothing of which plan the check read: a check that runs beside the server reads its own,
//! and that the two are one is the word of whoever ran it.
use coral_backend_compiled_fit::said::ProgramText;
use coral_lowering_stablehlo::ir::Module;
use coral_plan_schema::program::ProgramWire;
#[cfg(verus_keep_ghost)]
use crate::{
    codecs::*,
    copies::theorem_copies_right,
    reading::lemma_contract,
    readings::lemma_dense_lists_no_made_format,
    right::{gave, lemma_module_program, theorem_program_right},
};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::{
    data::{data_of, ported},
    said::files_say,
};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::{
    calls::{ProgramData, RanLists},
    declared::{allowed_by, any_args, lemma_right_for_fewer, program_right, programs_declared},
    exact::{copies_declared, copies_right, launched_by},
};
#[cfg(verus_keep_ghost)]
use coral_format_tensor::{
    lists::DenseCodecs,
    numeric::{Bf16, F32, I32, I64, U32, U8},
    place::FormatAt,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::{
    data::RegisteredSpec,
    plugin::{
        list::{IdList, Named},
        op::attr_words,
    },
};
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::{
    checked::{
        tables::{f32_is_its_format, reads_the_tables, same_rows},
        unit::text::{calls_keep, draws_tokens, module_checked, module_is_right},
    },
    ir::Element,
    meaning::{
        believed::file_keeps_meaning,
        border::ByteReading,
        num::width,
        unit::meets_unit,
        wire::{read_contract, read_event, read_launch},
        KernelResults,
    },
    proofs::{
        bytes::new_named_whole,
        floats::{decodes_float, layout_of_float},
        named_text::*,
        operators::{lemma_dense_table_read, lemma_policy_of_table, reads_operators},
        table_reads::*,
        words::word_in,
    },
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::operators::DenseOperators;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{
    data::{DeploymentData, PlanData},
    plugin::library::{codecs_of, decodes_word},
};
#[cfg(verus_keep_ghost)]
use coral_plan_program_head::text_says;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::{
    data::{ContractWire, DeploymentWire, RegisteredSpecWire},
};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::{from_wire::*, model_wire::*, verify::library_facts, ServedLibrary};
#[cfg(verus_keep_ghost)]
use coral_spec::{
    execution::{
        kernel_contract::{ContractId, KernelContract},
        memory::{decode_word, word_width},
        plan_verifier::{contract_of, env_matches, plans_have_contracts, Deployment},
    },
    model::eval::{CodecEnv, CodecId, Scalar, Sem},
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The contract of each unit
/// Unit `u` of plan `q` is there, and so is the contract that it names.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn has_unit(w: DeploymentWire, q: int, u: int) -> bool {
    &&& 0 <= q < w.plans@.len() && 0 <= u < w.plans@[q].units@.len()
    &&& w.plans@[q].units@[u].contract.0 < w.contracts@.len()
}

/// The contract of that unit in the plan's plain data.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn contract_at(w: DeploymentWire, q: int, u: int) -> ContractWire {
    w.contracts@[w.plans@[q].units@[u].contract.0 as int]
}

/// The checked data has the plans and units of the plain one.
pub proof fn lemma_same_units(w: DeploymentWire, d: DeploymentData)
    requires
        plan_is(w, d),
    ensures
        d.den().plans.len() == w.plans@.len(),
        forall|q: int|
            0 <= q < w.plans@.len() ==> (#[trigger] d.den().plans[q]).units.len()
                == w.plans@[q].units@.len(),
{
    reveal(plan_is);
    reveal(same_list);
    assert forall|q: int| 0 <= q < w.plans@.len() implies (#[trigger] d.den().plans[q]).units.len()
        == w.plans@[q].units@.len() by {
        assert(same_plan(w.plans@[q], d.plans@[q]));
        reveal(same_plan);
        reveal(PlanData::den);
    }
}

/// **The contract that the core names for a unit is the one that the check read**, where the
/// checked plan is what the plain one says (`plan_is`, which the start's own conversion promises).
pub proof fn lemma_unit_contract(w: DeploymentWire, d: DeploymentData, q: int, u: int)
    requires
        plan_is(w, d),
        has_unit(w, q, u),
    ensures
        contract_of(d.den(), q as nat, u) == read_contract(contract_at(w, q, u)),
{
    let c = w.plans@[q].units@[u].contract.0 as int;
    reveal(plan_is);
    reveal(same_list);
    assert(same_plan(w.plans@[q], d.plans@[q]) && same_contract(w.contracts@[c], d.contracts@[c]));
    assert(same_unit(w.plans@[q].units@[u], d.plans@[q].units@[u])) by {
        reveal(same_plan);
    }
    assert(d.plans@[q].units@[u].contract.0 == c) by {
        reveal(same_unit);
        reveal(same_contract_ix);
    }
    assert(d.plans@[q].units@.len() == w.plans@[q].units@.len()) by {
        reveal(same_plan);
    }
    assert(d.den().plans[q].units[u].contract == ContractId(c as nat)) by {
        reveal(PlanData::den);
    }
    assert(d.den().contracts.dom().contains(ContractId(c as nat)));
    lemma_contract(w.contracts@[c], d.contracts@[c]);
}

/// And it is there in the checked data.
pub proof fn lemma_contract_there(w: DeploymentWire, d: DeploymentData, q: int, u: int)
    requires
        plan_is(w, d),
        has_unit(w, q, u),
    ensures
        d.den().contracts.contains_key(d.den().plans[q].units[u].contract),
{
    let c = w.plans@[q].units@[u].contract.0 as int;
    reveal(plan_is);
    reveal(same_list);
    assert(same_plan(w.plans@[q], d.plans@[q]));
    assert(same_unit(w.plans@[q].units@[u], d.plans@[q].units@[u])) by {
        reveal(same_plan);
    }
    assert(d.plans@[q].units@[u].contract.0 == c) by {
        reveal(same_unit);
        reveal(same_contract_ix);
    }
    assert(d.plans@[q].units@.len() == w.plans@[q].units@.len()) by {
        reveal(same_plan);
    }
    assert(d.den().plans[q].units[u].contract == ContractId(c as nat)) by {
        reveal(PlanData::den);
    }
    assert(d.den().contracts.dom().contains(ContractId(c as nat)));
}

// ---------------------------------------------------------------- The tables
/// The rows of the two tables are those of the plain ones.
pub proof fn lemma_same_rows(w: DeploymentWire, d: DeploymentData)
    requires
        plan_is(w, d),
    ensures
        same_rows(w.policy.ops@, d.policy.ops@),
        same_rows(w.policy.codecs@, d.policy.codecs@),
{
    assert(same_policy(w.policy, d.policy)) by {
        reveal(plan_is);
    }
    reveal(same_policy);
    reveal(same_list);
    reveal(same_registered_spec);
    reveal(same_rows);
}

/// The id of a format of whole numbers.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn word_id(e: Element) -> Seq<char> {
    match e {
        Element::I32 => I32::id(),
        Element::U32 => U32::id(),
        Element::U8 => U8::id(),
        _ => I64::id(),
    }
}

/// **A row named `coral/i32`, `coral/u32`, `coral/i64` or `coral/u8` reads a cell as the core reads
/// that word**, in what a table means over any list that holds the four.
pub proof fn lemma_words_read<
    C: FormatAt<I32, I> + FormatAt<U32, J> + FormatAt<I64, K> + FormatAt<U8, L>,
    I,
    J,
    K,
    L,
>(codecs: Seq<RegisteredSpec>, n: int, e: Element)
    requires
        is_first::<C, I32, I>() && is_first::<C, U32, J>() && is_first::<C, I64, K>() && is_first::<
            C,
            U8,
            L,
        >(),
        word_in(e) is Some && 0 <= n < codecs.len() && codecs[n].id@ == word_id(e),
    ensures
        decodes_word(codecs_of::<C>(codecs), CodecId(n as nat), word_in(e)->0),
{
    let (cx, c, w) = (codecs_of::<C>(codecs), CodecId(n as nat), attr_words(codecs[n].attributes@));
    let k = word_in(e)->0;
    if e is I32 {
        lemma_row_is_format::<C, I32, I>(codecs, n);
    } else if e is U32 {
        lemma_row_is_format::<C, U32, J>(codecs, n);
    } else if e is U8 {
        lemma_row_is_format::<C, U8, L>(codecs, n);
    } else {
        lemma_row_is_format::<C, I64, K>(codecs, n);
    }
    reveal(is_format);
    reveal(decodes_word);
    assert forall|b: Seq<u8>| b.len() == word_width(k) implies #[trigger] (cx.decode)(c, 0, seq![b])
        == Scalar::Finite(decode_word(k, b) as real) by {
        assert(seq![b][0] == b && seq![b].len() == 1);
    }
}

/// **The same with no condition left, for the list that the servers of dense models link**: in it
/// i32 is the third entry, i64 the fourth, u32 the fifth and u8 the sixth.
pub proof fn lemma_dense_words(codecs: Seq<RegisteredSpec>, n: int, e: Element)
    requires
        word_in(e) is Some && 0 <= n < codecs.len() && codecs[n].id@ == word_id(e),
    ensures
        decodes_word(codecs_of::<DenseCodecs>(codecs), CodecId(n as nat), word_in(e)->0),
{
    lemma_dense_places();
    lemma_words_read::<DenseCodecs, _, _, _, _>(codecs, n, e);
}

/// Each of the four is the first entry with its id.
proof fn lemma_dense_places()
    ensures
        is_first::<DenseCodecs, I32, _>(),
        is_first::<DenseCodecs, I64, _>(),
        is_first::<DenseCodecs, U32, _>(),
        is_first::<DenseCodecs, U8, _>(),
{
    reveal_strlit("coral/bf16");
    reveal_strlit("coral/f32");
    reveal_strlit("coral/i32");
    reveal_strlit("coral/i64");
    reveal_strlit("coral/u32");
    reveal_strlit("coral/u8");
    // The letter before the number of bits, or how long the name is, tells each from those before.
    assert(Bf16::id().len() == 10 && F32::id().len() == 9 && I32::id().len() == 9);
    assert(I64::id().len() == 9 && U32::id().len() == 9 && U8::id().len() == 8);
    assert(F32::id()[6] == 'f' && I32::id()[6] == 'i' && I64::id()[6] == 'i' && U32::id()[6]
        == 'u');
    assert(I32::id()[7] == '3' && I64::id()[7] == '6');
}

/// The rows of whole numbers of the plain table read words, if those of the plan's own do.
proof fn lemma_plain_words(cx: CodecEnv, wire: Seq<RegisteredSpecWire>, own: Seq<RegisteredSpec>)
    requires
        same_rows(wire, own),
        forall|n: int, e: Element|
            word_in(e) is Some && 0 <= n < own.len() && (#[trigger] own[n]).id@
                == #[trigger] word_id(e) ==> decodes_word(cx, CodecId(n as nat), word_in(e)->0),
    ensures
        reads_words(cx, wire),
{
    reveal(same_rows);
    reveal(reads_words);
    assert forall|n: int| 0 <= n < wire.len() implies {
        let id = (#[trigger] wire[n]).id@;
        &&& id == "coral/i32"@ ==> decodes_word(cx, CodecId(n as nat), word_in(Element::I32)->0)
        &&& id == "coral/u32"@ ==> decodes_word(cx, CodecId(n as nat), word_in(Element::U32)->0)
        &&& id == "coral/i64"@ ==> decodes_word(cx, CodecId(n as nat), word_in(Element::I64)->0)
        &&& id == "coral/u8"@ ==> decodes_word(cx, CodecId(n as nat), word_in(Element::U8)->0)
    } by {
        assert(own[n].id@ == wire[n].id@);
        assert(word_id(Element::I32) == "coral/i32"@ && word_id(Element::U32) == "coral/u32"@
            && word_id(Element::I64) == "coral/i64"@ && word_id(Element::U8) == "coral/u8"@);
    }
}

/// **What the check took for granted of the plan's tables holds in the served session**, for every
/// plan that the start said yes to and any pinned kernels: of the reading that the codecs' own
/// table gives. `L` is the server's lists, whose number formats are those of a dense model; that
/// its operators read the plan's table is `lemma_table_read`, where the list is known, and for the
/// dense list `lemma_dense_table_read`.
pub proof fn lemma_served_tables<L: ServedLibrary<Codecs = DenseCodecs>>(
    w: DeploymentWire,
    d: DeploymentData,
    sem: Sem,
    kernels: KernelResults,
)
    requires
        plan_is(w, d) && library_facts::<L>(d) && env_matches(L::env(d), sem),
        reads_operators(L::env(d).policy, d.policy.ops@),
        has_one_row_of_each(w.policy.codecs@),
    ensures
        reads_the_tables(
            sem,
            reading_of(sem.codecs, w.policy.codecs@, kernels),
            w.policy.ops@,
            w.policy.codecs@,
        ),
        f32_row_is_its_format(w.policy.codecs@, reading_of(sem.codecs, w.policy.codecs@, kernels)),
{
    let own = d.policy.codecs@;
    lemma_same_rows(w, d);
    assert(sem.codecs == codecs_of::<DenseCodecs>(own));
    assert forall|n: int, e: Element|
        word_in(e) is Some && 0 <= n < own.len() && (#[trigger] own[n]).id@ == #[trigger] word_id(
            e,
        ) implies decodes_word(sem.codecs, CodecId(n as nat), word_in(e)->0) by {
        lemma_dense_words(own, n, e);
    }
    lemma_dense_lists_no_made_format();
    lemma_without_made_rows::<DenseCodecs>(
        reading_of(sem.codecs, w.policy.codecs@, kernels),
        w.policy.codecs@,
        d,
    );
    assert(reads_made_rows(sem.codecs, w.policy.codecs@, kernels)) by {
        reveal(reads_made_rows);
        reveal(has_no_made_row);
    }
    assert forall|n: int|
        0 <= n < own.len() && (#[trigger] own[n]).id@ == "coral/f32"@ implies decodes_float(
        sem.codecs,
        CodecId(n as nat),
        layout_of_float(Element::F32),
        width(Element::F32),
    ) by {
        lemma_dense_floats(own, n, Element::F32);
    }
    lemma_tables_by_their_rows(w, d, sem, kernels);
}

/// **The same for any list of formats, if each of its rows is read as its name says**: a row of
/// whole numbers as the core reads a word, one whose numbers are made of an element as its reading
/// says, and that of an f32 as its format is. What a list gives of it is shown of each by itself.
pub(crate) proof fn lemma_tables_by_their_rows(
    w: DeploymentWire,
    d: DeploymentData,
    sem: Sem,
    kernels: KernelResults,
)
    requires
        plan_is(w, d) && reads_operators(sem.policy, d.policy.ops@),
        has_one_row_of_each(w.policy.codecs@),
        forall|n: int, e: Element|
            word_in(e) is Some && 0 <= n < d.policy.codecs@.len() && (
            #[trigger] d.policy.codecs@[n]).id@ == #[trigger] word_id(e) ==> decodes_word(
                sem.codecs,
                CodecId(n as nat),
                word_in(e)->0,
            ),
        reads_made_rows(sem.codecs, w.policy.codecs@, kernels),
        forall|n: int|
            0 <= n < d.policy.codecs@.len() && (#[trigger] d.policy.codecs@[n]).id@ == "coral/f32"@
                ==> decodes_float(
                sem.codecs,
                CodecId(n as nat),
                layout_of_float(Element::F32),
                width(Element::F32),
            ),
    ensures
        reads_the_tables(
            sem,
            reading_of(sem.codecs, w.policy.codecs@, kernels),
            w.policy.ops@,
            w.policy.codecs@,
        ),
        f32_row_is_its_format(w.policy.codecs@, reading_of(sem.codecs, w.policy.codecs@, kernels)),
{
    let own = d.policy.codecs@;
    lemma_same_rows(w, d);
    lemma_plain_words(sem.codecs, w.policy.codecs@, own);
    lemma_reads_the_tables(sem, w.policy.ops@, d.policy.ops@, w.policy.codecs@, kernels);
    lemma_f32_by_its_row(
        sem,
        reading_of(sem.codecs, w.policy.codecs@, kernels),
        w.policy.ops@,
        w.policy.codecs@,
        own,
    );
}

// ---------------------------------------------------------------- The programs of a start
// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// The programs as the backend has them.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn table_of(files: Seq<(ProgramWire, Seq<u8>)>) -> Seq<ProgramData> {
    files.map_values(|f: (ProgramWire, Seq<u8>)| data_of(f.0, f.1))
}

/// A launch of a plan: event `j` of unit `u` of plan `q`, which launches program `k` of the start.
pub ghost struct UnitLaunch {
    /// The plan.
    pub q: int,
    /// The unit.
    pub u: int,
    /// The event of its contract.
    pub j: int,
    /// The program.
    pub k: int,
}

impl UnitLaunch {
    /// Its contract in the plan's plain data.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn contract(self, w: DeploymentWire) -> ContractWire {
        contract_at(w, self.q, self.u)
    }

    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    /// There is such a launch: the event is one launch, and it names the program's text.
    #[verifier::opaque]
    pub open spec fn is_there(self, w: DeploymentWire, files: Seq<(ProgramWire, Seq<u8>)>) -> bool {
        let events = self.contract(w).events@;
        &&& has_unit(w, self.q, self.u) && 0 <= self.j < events.len() && 0 <= self.k < files.len()
        &&& events[self.j].launches@.len() == 1
        &&& events[self.j].launches@[0].digest@ == files[self.k].0.text_sha256@
    }
}

// verus-lint: allow(bytes): a text is bytes, as its digest takes them
/// **What the check shows**: for every launch, the module of the program's text is right for the
/// unit's contract, can be written, has just that text, and calls listed kernels alone
/// (`module_checked`). `modules[k]` is the module that the check made for `texts[k]`.
///
/// **One module a text, and not one a launch**: a file is one program, and what is believed of its
/// runs has to be said of one meaning. The check runs once a unit, so for a text that several units
/// launch it judges the one module against the contract of each.
#[verifier::opaque]
pub open spec fn texts_checked(
    w: DeploymentWire,
    files: Seq<(ProgramWire, Seq<u8>)>,
    texts: Seq<ProgramText>,
    modules: Seq<Module>,
) -> bool {
    &&& modules.len() == texts.len()
    &&& forall|l: UnitLaunch| #[trigger]
        l.is_there(w, files) ==> module_checked(
            modules[l.k],
            texts[l.k].bytes,
            l.contract(w),
            w.policy.ops@,
            w.policy.codecs@,
        )
}

// ---------------------------------------------------------------- What is said of files and
// kernels
// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// **Each file keeps what its module means**: the runs of each launched program's file hold what
/// the module says that the check made for the program's text (`file_keeps_meaning`). It is said of
/// this module and of no other that may have the same text.
///
/// **Taken as a premise here, and proved from the lines** (`theorem_lines_keep_texts`,
/// [`crate::program_lines`]): what is believed of the compiler, the vendor's library and the chips
/// is that each file holds what the lines of its text say (`files_hold_lines`; assumptions
/// `xla-text-runs` and `xla-file-of-text`).
///
/// **No text stands in it.** That this module is the one of that text is what the check shows
/// (`texts_checked`), and nothing here: without the check it does not say that a file does what its
/// text says.
///
/// **One and the same `kernels` stands in both premises**, this one and `kernels_keep_texts`: it is
/// in the reading `rd`, and the reader gives it. There has to be one that fits the runs and keeps
/// the statements. Where what a kernel gives hangs on numbers of which nothing is known, `kernels`
/// may say nothing (`HloNum::Unknown`), and then the file has to hold nothing there; a function
/// that named a number there would be false of the chips.
#[verifier::opaque]
pub open spec fn files_keep_texts(
    w: DeploymentWire,
    files: Seq<(ProgramWire, Seq<u8>)>,
    modules: Seq<Module>,
    rd: ByteReading,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    forall|l: UnitLaunch| #[trigger]
        l.is_there(w, files) ==> file_keeps_meaning(
            modules[l.k].program(),
            rd,
            files[l.k].1,
            gave(file_ran),
        )
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// **Believed of the pinned kernels**: each that the module of a launched text calls keeps to its
/// written statement (`calls_keep`).
#[verifier::opaque]
pub open spec fn kernels_keep_texts(
    w: DeploymentWire,
    files: Seq<(ProgramWire, Seq<u8>)>,
    modules: Seq<Module>,
    rd: ByteReading,
) -> bool {
    forall|l: UnitLaunch| #[trigger] l.is_there(w, files) ==> calls_keep(modules[l.k], rd)
}

// ---------------------------------------------------------------- What follows
/// **The module meets the contract `k`**, in bytes and over exact numbers, for every model and
/// every reading of bytes that the tables stand for. How a bf16 is read stays free: with the
/// reading of the chips alone next to no run would leave exact numbers, and the half about numbers
/// would say nothing. How an f32 is read stays free too, but for a module that draws tokens: that
/// one works on the bits of its f32 numbers, and of it this is said where an f32 is read as its
/// format is.
#[verifier::opaque]
pub open spec fn meets_as_read(
    m: Module,
    k: KernelContract,
    ops: Seq<RegisteredSpecWire>,
    codecs: Seq<RegisteredSpecWire>,
) -> bool {
    forall|s: Sem, v: ByteReading| #[trigger]
        reads_the_tables(s, v, ops, codecs) && calls_keep(m, v) && (draws_tokens(m)
            ==> f32_is_its_format(v)) ==> meets_unit(m.program(), k, s, v, ops)
}

// verus-lint: allow(bytes): a text is bytes, as its digest takes them
/// **Each launched text is that of the module that the check made for it, and this one meets the
/// contract that the core names for the unit.**
#[verifier::opaque]
pub open spec fn units_met(
    w: DeploymentWire,
    d: Deployment,
    files: Seq<(ProgramWire, Seq<u8>)>,
    texts: Seq<ProgramText>,
    modules: Seq<Module>,
) -> bool {
    forall|l: UnitLaunch| #[trigger]
        l.is_there(w, files) ==> is_text_of(modules[l.k], texts[l.k].bytes) && meets_as_read(
            modules[l.k],
            contract_of(d, l.q as nat, l.u),
            w.policy.ops@,
            w.policy.codecs@,
        )
}

/// The unit that the core names is one of the plain plan, with a contract that is there.
proof fn lemma_unit_there(w: DeploymentWire, d: DeploymentData, q: int, u: int)
    requires
        plan_is(w, d) && plans_have_contracts(d.den()),
        0 <= q < d.den().plans.len() && 0 <= u < d.den().plans[q].units.len(),
    ensures
        has_unit(w, q, u),
{
    lemma_same_units(w, d);
    reveal(plan_is);
    reveal(same_list);
    assert(same_plan(w.plans@[q], d.plans@[q]));
    assert(d.den().plans[q].units.len() == w.plans@[q].units@.len());
    assert(same_unit(w.plans@[q].units@[u], d.plans@[q].units@[u])) by {
        reveal(same_plan);
    }
    assert(d.plans@[q].units@.len() == w.plans@[q].units@.len()) by {
        reveal(same_plan);
    }
    let c = d.den().plans[q].units[u].contract;
    assert(c == ContractId(w.plans@[q].units@[u].contract.0 as nat)) by {
        reveal(same_unit);
        reveal(same_contract_ix);
        reveal(PlanData::den);
    }
    assert(d.den().contracts.contains_key(c));
}

/// A launch that the core names is one of the plain plan.
proof fn lemma_launch_there(
    w: DeploymentWire,
    d: DeploymentData,
    files: Seq<(ProgramWire, Seq<u8>)>,
    l: UnitLaunch,
)
    requires
        plan_is(w, d) && has_unit(w, l.q, l.u) && 0 <= l.k < files.len(),
        ({
            let events = contract_of(d.den(), l.q as nat, l.u).events;
            &&& 0 <= l.j < events.len() && events[l.j].launches.len() == 1
            &&& events[l.j].launches[0].digest == table_of(files)[l.k].text
        }),
    ensures
        l.is_there(w, files),
{
    lemma_unit_contract(w, d, l.q, l.u);
    let c = l.contract(w);
    reveal(read_contract);
    assert(contract_of(d.den(), l.q as nat, l.u).events[l.j] == read_event(c.events@[l.j]));
    reveal(read_event);
    reveal(read_launch);
    reveal(UnitLaunch::is_there);
}

/// A program that the core says a unit launches is launched in the plain plan.
proof fn lemma_launched_there(
    w: DeploymentWire,
    d: DeploymentData,
    files: Seq<(ProgramWire, Seq<u8>)>,
    (q, u, t): (nat, int, int),
) -> (l: UnitLaunch)
    requires
        plan_is(w, d) && plans_have_contracts(d.den()),
        launched_by(d.den(), table_of(files), q, u, t),
    ensures
        l.is_there(w, files) && l.q == q && l.u == u && l.k == t,
        0 <= t < files.len(),
{
    reveal(launched_by);
    let events = contract_of(d.den(), q, u).events;
    let j = choose|j: int|
        0 <= j < events.len() && (#[trigger] events[j]).launches.len() == 1
            && events[j].launches[0].digest == table_of(files)[t].text;
    let l = UnitLaunch { q: q as int, u, j, k: t };
    lemma_unit_there(w, d, q as int, u);
    lemma_launch_there(w, d, files, l);
    l
}

/// **What the start and the check have of a plan's programs**: the files with the plain data that
/// they are launched by, the texts that the start read, and the modules that the check made, one a
/// text.
pub ghost struct CheckedTexts {
    /// The files, each with its plain data.
    pub files: Seq<(ProgramWire, Seq<u8>)>,
    /// The text of each.
    pub texts: Seq<ProgramText>,
    /// The module that each text says.
    pub modules: Seq<Module>,
}

/// **One launch**: the program is right for the unit's event, by the module of its text, and in
/// what it copies.
proof fn lemma_launch_right(
    w: DeploymentWire,
    d: DeploymentData,
    s: CheckedTexts,
    sem: Sem,
    rd: ByteReading,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
    l: UnitLaunch,
)
    requires
        plan_is(w, d) && files_say(s.files, s.texts),
        texts_checked(w, s.files, s.texts, s.modules),
        reads_the_tables(sem, rd, w.policy.ops@, w.policy.codecs@) && f32_row_is_its_format(
            w.policy.codecs@,
            rd,
        ),
        kernels_keep_texts(w, s.files, s.modules, rd) && files_keep_texts(
            w,
            s.files,
            s.modules,
            rd,
            file_ran,
        ),
        l.is_there(w, s.files),
    ensures
        program_right(
            data_of(s.files[l.k].0, s.files[l.k].1),
            contract_of(d.den(), l.q as nat, l.u).events[l.j],
            any_args(),
            file_ran,
        ),
        copies_right(
            data_of(s.files[l.k].0, s.files[l.k].1),
            contract_of(d.den(), l.q as nat, l.u),
            sem.codecs,
            file_ran,
        ),
{
    let (files, texts, modules) = (s.files, s.texts, s.modules);
    let (text, c, k, m) = (
        texts[l.k].bytes,
        l.contract(w),
        read_contract(l.contract(w)),
        modules[l.k],
    );
    assert(has_unit(w, l.q, l.u) && 0 <= l.k < files.len() && 0 <= l.j < c.events@.len()) by {
        reveal(UnitLaunch::is_there);
    }
    lemma_unit_contract(w, d, l.q, l.u);
    assert(module_checked(m, text, c, w.policy.ops@, w.policy.codecs@)) by {
        reveal(texts_checked);
    }
    reveal(module_checked);
    lemma_says_its_data(m, text);
    assert(text_says(text, files[l.k].0) && ported(files[l.k].0) && l.k < texts.len()) by {
        reveal(files_say);
    }
    assert(calls_keep(m, rd)) by {
        reveal(kernels_keep_texts);
    }
    assert(file_keeps_meaning(m.program(), rd, files[l.k].1, gave(file_ran))) by {
        reveal(files_keep_texts);
    }
    let ops = w.policy.ops@;
    assert(meets_unit(m.program(), k, sem, rd, ops) && new_named_whole(m.program(), k)) by {
        reveal(f32_row_is_its_format);
        reveal(module_is_right);
    }
    lemma_module_program(text, files[l.k].0, files[l.k].1, m);
    let data = data_of(files[l.k].0, files[l.k].1);
    assert(data.file == files[l.k].1);
    theorem_program_right(data, m.program(), k, sem, rd, ops, file_ran);
    theorem_copies_right(data, m.program(), k, sem, rd, ops, file_ran);
    assert(rd.codecs == sem.codecs) by {
        reveal(meets_unit);
    }
    assert(l.j == 0) by {
        reveal(meets_unit);
        reveal(read_contract);
    }
}

/// **Every run of a file that a unit launches keeps to the unit's event, and every launched text
/// meets its unit's contract**, for a plan that the start took and texts that the check took. The
/// first is word for word what the theorem over the backend takes as given of the programs
/// (`theorem_told_device`). What the files copy in whole numbers they copy exactly.
///
/// Each premise about a module speaks of one that the check made of these texts (`s`), and of no
/// other that may have the same text.
///
/// Shown by the start: the plan, its contracts and the programs' data. Shown by the check: each
/// text. Taken as a premise: what the files keep (`files_keep_texts`), which is proved from what is
/// believed of the texts' lines ([`crate::program_lines`]). Believed: the pinned kernels'
/// statements (`kernels_keep_texts`). That the tables are read as they are written, and an f32 as
/// its format is, is proved for the served session (`lemma_served_tables`).
///
/// Both are asked of the one reading `rd`, by which the runs of the files are read. They narrow
/// nothing of the half about numbers: that one is `units_met`, which speaks of every reading of
/// its own, and fixes that of f32 only for a module that draws tokens (`meets_as_read`).
pub proof fn theorem_texts_right(
    w: DeploymentWire,
    d: DeploymentData,
    s: CheckedTexts,
    sem: Sem,
    rd: ByteReading,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        plan_is(w, d) && plans_have_contracts(d.den()) && files_say(s.files, s.texts),
        texts_checked(w, s.files, s.texts, s.modules),
        reads_the_tables(sem, rd, w.policy.ops@, w.policy.codecs@) && f32_row_is_its_format(
            w.policy.codecs@,
            rd,
        ),
        kernels_keep_texts(w, s.files, s.modules, rd) && files_keep_texts(
            w,
            s.files,
            s.modules,
            rd,
            file_ran,
        ),
    ensures
        programs_declared(d.den(), table_of(s.files), file_ran),
        copies_declared(d.den(), table_of(s.files), sem.codecs, file_ran),
        units_met(w, d.den(), s.files, s.texts, s.modules),
{
    let (files, texts, modules) = (s.files, s.texts, s.modules);
    let core = d.den();
    let table = table_of(files);
    reveal(programs_declared);
    assert forall|q: nat, u: int, j: int, k: int|
        0 <= q < core.plans.len() && 0 <= u < core.plans[q as int].units.len() && 0 <= j
            < contract_of(core, q, u).events.len() && 0 <= k < table.len() && (
        #[trigger] contract_of(core, q, u).events[j]).launches.len() == 1 && contract_of(
            core,
            q,
            u,
        ).events[j].launches[0].digest == (#[trigger] table[k]).text implies program_right(
        table[k],
        contract_of(core, q, u).events[j],
        allowed_by(core, q),
        file_ran,
    ) by {
        let l = UnitLaunch { q: q as int, u, j, k };
        lemma_unit_there(w, d, q as int, u);
        lemma_launch_there(w, d, files, l);
        lemma_launch_right(w, d, s, sem, rd, file_ran, l);
        lemma_right_for_fewer(
            table[k],
            contract_of(core, q, u).events[j],
            any_args(),
            allowed_by(core, q),
            file_ran,
        );
    }
    reveal(copies_declared);
    assert forall|q: nat, u: int, t: int| #[trigger]
        launched_by(core, table, q, u, t) implies copies_right(
        table[t],
        contract_of(core, q, u),
        sem.codecs,
        file_ran,
    ) by {
        let l = lemma_launched_there(w, d, files, (q, u, t));
        lemma_launch_right(w, d, s, sem, rd, file_ran, l);
    }
    theorem_units_met(w, d, files, texts, modules);
}

/// The second half needs nothing that is believed.
pub proof fn theorem_units_met(
    w: DeploymentWire,
    d: DeploymentData,
    files: Seq<(ProgramWire, Seq<u8>)>,
    texts: Seq<ProgramText>,
    modules: Seq<Module>,
)
    requires
        plan_is(w, d) && texts_checked(w, files, texts, modules),
    ensures
        units_met(w, d.den(), files, texts, modules),
{
    reveal(units_met);
    assert forall|l: UnitLaunch| #[trigger] l.is_there(w, files) implies is_text_of(
        modules[l.k],
        texts[l.k].bytes,
    ) && meets_as_read(
        modules[l.k],
        contract_of(d.den(), l.q as nat, l.u),
        w.policy.ops@,
        w.policy.codecs@,
    ) by {
        assert(has_unit(w, l.q, l.u)) by {
            reveal(UnitLaunch::is_there);
        }
        lemma_unit_contract(w, d, l.q, l.u);
        assert(module_checked(
            modules[l.k],
            texts[l.k].bytes,
            l.contract(w),
            w.policy.ops@,
            w.policy.codecs@,
        )) by {
            reveal(texts_checked);
        }
        reveal(module_checked);
        reveal(module_is_right);
        reveal(meets_as_read);
    }
}

/// **What the check took for granted of the plan's tables holds**, in the reading that the codecs'
/// own table gives with these pinned kernels. The check took no text over a table that says one
/// format twice, so of such a table nothing is asked. Each list of operators and formats shows it
/// for itself: the dense one by `lemma_dense_tables_are_read`.
// verus-lint: allow(no-new-open-spec): the words of a condition, which a server's lists have to show
pub open spec fn tables_are_read(w: DeploymentWire, sem: Sem, kernels: KernelResults) -> bool {
    let rd = reading_of(sem.codecs, w.policy.codecs@, kernels);
    has_one_row_of_each(w.policy.codecs@) ==> reads_the_tables(
        sem,
        rd,
        w.policy.ops@,
        w.policy.codecs@,
    ) && f32_row_is_its_format(w.policy.codecs@, rd)
}

/// It holds of every plan that a server of dense models said yes to.
pub proof fn lemma_dense_tables_are_read<
    L: ServedLibrary<Ops = DenseOperators, Codecs = DenseCodecs>,
>(w: DeploymentWire, d: DeploymentData, sem: Sem, kernels: KernelResults)
    requires
        plan_is(w, d) && library_facts::<L>(d) && env_matches(L::env(d), sem),
    ensures
        tables_are_read(w, sem, kernels),
{
    if has_one_row_of_each(w.policy.codecs@) {
        lemma_policy_of_table::<L>(d);
        lemma_dense_table_read(L::env(d).policy, d.policy.ops@, d.reference_graph);
        lemma_served_tables::<L>(w, d, sem, kernels);
    }
}

/// **The same for a served session, with nothing left to believe of the plan's tables**: the
/// server's lists read them (`tables_are_read`). What is believed is said of the reading that the
/// codecs' own table gives (`reading_of`), whatever the pinned kernels compute.
pub proof fn theorem_served_texts_right(
    w: DeploymentWire,
    d: DeploymentData,
    s: CheckedTexts,
    sem: Sem,
    kernels: KernelResults,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        plan_is(w, d) && plans_have_contracts(d.den()) && files_say(s.files, s.texts),
        tables_are_read(w, sem, kernels),
        texts_checked(w, s.files, s.texts, s.modules),
        ({
            let rd = reading_of(sem.codecs, w.policy.codecs@, kernels);
            &&& kernels_keep_texts(w, s.files, s.modules, rd)
            &&& files_keep_texts(w, s.files, s.modules, rd, file_ran)
        }),
    ensures
        programs_declared(d.den(), table_of(s.files), file_ran),
        copies_declared(d.den(), table_of(s.files), sem.codecs, file_ran),
        units_met(w, d.den(), s.files, s.texts, s.modules),
{
    let (files, texts, modules) = (s.files, s.texts, s.modules);
    let rd = reading_of(sem.codecs, w.policy.codecs@, kernels);
    if exists|l: UnitLaunch| #[trigger] l.is_there(w, files) {
        let l = choose|l: UnitLaunch| #[trigger] l.is_there(w, files);
        assert(has_one_row_of_each(w.policy.codecs@)) by {
            reveal(texts_checked);
            reveal(module_checked);
            assert(module_checked(
                modules[l.k],
                texts[l.k].bytes,
                l.contract(w),
                w.policy.ops@,
                w.policy.codecs@,
            ));
        }
        theorem_texts_right(w, d, s, sem, rd, file_ran);
    } else {
        lemma_nothing_launched(w, d, files, sem.codecs, file_ran);
        theorem_units_met(w, d, files, texts, modules);
    }
}

/// A plan that launches none of the programs says nothing of them.
proof fn lemma_nothing_launched(
    w: DeploymentWire,
    d: DeploymentData,
    files: Seq<(ProgramWire, Seq<u8>)>,
    cx: CodecEnv,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        plan_is(w, d) && plans_have_contracts(d.den()),
        forall|l: UnitLaunch| !#[trigger] l.is_there(w, files),
    ensures
        programs_declared(d.den(), table_of(files), file_ran),
        copies_declared(d.den(), table_of(files), cx, file_ran),
{
    let core = d.den();
    let table = table_of(files);
    reveal(programs_declared);
    assert forall|q: nat, u: int, j: int, k: int|
        0 <= q < core.plans.len() && 0 <= u < core.plans[q as int].units.len() && 0 <= j
            < contract_of(core, q, u).events.len() && 0 <= k < table.len() && (
        #[trigger] contract_of(core, q, u).events[j]).launches.len() == 1 && contract_of(
            core,
            q,
            u,
        ).events[j].launches[0].digest == (#[trigger] table[k]).text implies program_right(
        table[k],
        contract_of(core, q, u).events[j],
        allowed_by(core, q),
        file_ran,
    ) by {
        let l = UnitLaunch { q: q as int, u, j, k };
        lemma_unit_there(w, d, q as int, u);
        lemma_launch_there(w, d, files, l);
        assert(l.is_there(w, files));
    }
    reveal(copies_declared);
    assert forall|q: nat, u: int, t: int| #[trigger]
        launched_by(core, table, q, u, t) implies copies_right(
        table[t],
        contract_of(core, q, u),
        cx,
        file_ran,
    ) by {
        let l = lemma_launched_there(w, d, files, (q, u, t));
        assert(l.is_there(w, files));
    }
}

} // verus!
