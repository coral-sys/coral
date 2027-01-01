//! **The plan's tables are read as they are written** (`lemma_reads_the_tables`): what the check of
//! a unit takes for granted of the model and of the reading of bytes
//! (`crate::checked::tables::reads_the_tables`) holds of the reading that the codecs' own table
//! gives (`reading_of`), if the policy reads the operators' table and the rows of whole numbers
//! read a word as the core does. What a server's lists of operators and formats give of it is shown
//! where they are linked (`coral-backend-compiled-texts`, `whole_plan`).
#[cfg(verus_keep_ghost)]
use crate::checked::tables::*;
#[cfg(verus_keep_ghost)]
use crate::compose::formats::{
    has_row_of, lemma_row_of_format, names_format, one_row_each, row_of_format,
};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::{element_of, little_endian, ByteReading},
    num::{width, HloNum},
    readings::*,
    KernelResults,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::decoded_by, fitting::kernels_fit, floats::*, known_kernels::*, operators::*,
    text::file_lines::known, unknown_filled::known_of, words::word_in,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::{data::RegisteredSpec, plugin::op::attr_words};
#[cfg(verus_keep_ghost)]
use coral_math::field::field_val;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{
    data::DeploymentData,
    plugin::{
        codec::CodecList,
        library::{codec_spec_ok, codecs_ok, decodes_word},
    },
};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::RegisteredSpecWire;
#[cfg(verus_keep_ghost)]
use coral_spec::{
    execution::memory::WordKind,
    model::{
        eval::{CodecEnv, CodecId, OperatorSemantics, Sem},
        graph::OpId,
    },
};
use vstd::prelude::*;

verus! {

/// **The reading of bytes that the codecs' table gives**: each type of numbers is read by the row
/// of its format. What the pinned kernels compute is no matter of a table.
pub closed spec fn reading_of(
    cx: CodecEnv,
    codecs: Seq<RegisteredSpecWire>,
    kernels: KernelResults,
) -> ByteReading {
    ByteReading { codecs: cx, codec: |e: Element| row_of_format(codecs, e), kernels }
}

/// The reading that a module has beside its lines is that of the same tables, with what the kernels
/// give whatever is not known.
pub proof fn lemma_reading_known(
    cx: CodecEnv,
    codecs: Seq<RegisteredSpecWire>,
    kernels: KernelResults,
)
    ensures
        known(reading_of(cx, codecs, kernels)) == reading_of(cx, codecs, known_of(kernels)),
{
}

/// **The table has at most one row of each format that a program has** (`one_row_each`), by a name
/// for a reader outside this crate. Of a table with two no reading is right.
// verus-lint: allow(no-new-open-spec): the words of a condition, which a reader has to see
pub open spec fn has_one_row_of_each(codecs: Seq<RegisteredSpecWire>) -> bool {
    one_row_each(codecs)
}

/// Row by row, a format of whole numbers reads a cell as the core reads that word.
#[verifier::opaque]
pub open spec fn reads_words(cx: CodecEnv, codecs: Seq<RegisteredSpecWire>) -> bool {
    forall|n: int|
        0 <= n < codecs.len() ==> {
            let id = (#[trigger] codecs[n]).id@;
            &&& id == "coral/i32"@ ==> decodes_word(cx, CodecId(n as nat), WordKind::I32)
            &&& id == "coral/u32"@ ==> decodes_word(cx, CodecId(n as nat), WordKind::U32)
            &&& id == "coral/i64"@ ==> decodes_word(cx, CodecId(n as nat), WordKind::I64)
            &&& id == "coral/u8"@ ==> decodes_word(cx, CodecId(n as nat), WordKind::U8)
        }
}

/// Two tables with the rows of one plain table are read alike.
proof fn lemma_rows_read_alike(
    p: OperatorSemantics,
    ops: Seq<RegisteredSpecWire>,
    a: Seq<RegisteredSpec>,
    b: Seq<RegisteredSpec>,
)
    requires
        same_rows(ops, a) && same_rows(ops, b),
        reads_operators(p, a),
    ensures
        reads_operators(p, b),
{
    reveal(ProvedOperator::stands);
    reveal(ProvedOperator::id);
    reveal(same_rows);
    reveal(reads_operators);
    assert forall|k: ProvedOperator, n: int|
        0 <= n < b.len() && b[n].id@ == k.id() implies #[trigger] k.stands(
        p,
        OpId(n as nat),
        attr_words(b[n].attributes@),
    ) by {
        let _ = ops[n];
        assert(a[n].id@ == b[n].id@ && a[n].attributes@ == b[n].attributes@);
        assert(k.stands(p, OpId(n as nat), attr_words(a[n].attributes@)));
    }
}

/// **The rows of formats whose numbers are made of an element give the numbers of their readings**,
/// for the reading that the table itself gives: the last two lines of `reads_codecs`.
// verus-lint: allow(no-new-open-spec): the premise by name, which a server's list has to show
#[verifier::opaque]
pub open spec fn reads_made_rows(
    cx: CodecEnv,
    codecs: Seq<RegisteredSpecWire>,
    kernels: KernelResults,
) -> bool {
    let rd = reading_of(cx, codecs, kernels);
    &&& forall|n: int, r: CellReading|
        0 <= n < codecs.len() && #[trigger] is_value_row(codecs[n], r) ==> reads_by(
            rd,
            CodecId(n as nat),
            r,
        )
    &&& has_row_of(codecs, Element::F8E4M3Fn) && has_row_of(codecs, Element::F32) ==> forall|n: int|

        0 <= n < codecs.len() && #[trigger] is_weight_row(codecs[n]) ==> reads_by(
            rd,
            CodecId(n as nat),
            CellReading::Weighed,
        )
}

/// What the table's own reading is made of.
pub proof fn lemma_reading_of(cx: CodecEnv, codecs: Seq<RegisteredSpecWire>, kernels: KernelResults)
    ensures
        reading_of(cx, codecs, kernels).codecs == cx,
        reading_of(cx, codecs, kernels).kernels == kernels,
{
}

/// The product of what the two elements are read as is the number of the two cells.
proof fn lemma_product_of_cells(rd: ByteReading, c: CodecId)
    requires
        decodes_scaled(rd.codecs, c),
        reads_by(rd, (rd.codec)(Element::F8E4M3Fn), CellReading::Code),
        decodes_float(rd.codecs, (rd.codec)(Element::F32), layout_of_float(Element::F32), 4),
    ensures
        reads_by(rd, c, CellReading::Weighed),
{
    reveal(reads_by);
    reveal(decodes_scaled);
    reveal(decodes_float);
    let (r, code) = (CellReading::Weighed, CellReading::Code);
    assert forall|bytes: Seq<Seq<u8>>|
        bytes.len() == r.cells().len() && (forall|k: int|
            0 <= k < bytes.len() ==> (#[trigger] bytes[k]).len() == width(
                r.cells()[k],
            )) implies #[trigger] (rd.codecs.decode)(c, 0, bytes) == r.number(
        Seq::new(r.cells().len(), |k: int| element_of(rd, r.cells()[k], bytes[k])),
    ) by {
        let (a, b) = (bytes[0], bytes[1]);
        assert(a.len() == width(r.cells()[0]) && b.len() == width(r.cells()[1]));
        assert(element_of(rd, Element::U8, a) == HloNum::Int(a[0] as int)) by {
            reveal_with_fuel(little_endian, 2);
            assert(a.drop_first().len() == 0);
        }
        let one = seq![a];
        assert(one.len() == code.cells().len() && one[0].len() == width(code.cells()[0]));
        assert((rd.codecs.decode)((rd.codec)(Element::F8E4M3Fn), 0, one) == code_number(
            HloNum::Int(a[0] as int),
        ));
        assert((rd.codecs.decode)((rd.codec)(Element::F32), 0, seq![b]) == field_val(
            layout_of_float(Element::F32),
            little_endian(b) as nat,
        ));
    }
}

/// **Rows whose numbers are made of an element give them** (`reads_made_rows`), if those of one
/// value give their readings' numbers, and if those of a weight read the pair as code times scale
/// and the rows of its two elements read a code and an f32 as their formats say.
pub proof fn lemma_made_rows_by_their_formats(
    cx: CodecEnv,
    codecs: Seq<RegisteredSpecWire>,
    kernels: KernelResults,
)
    requires
        has_one_row_of_each(codecs),
        forall|n: int, r: CellReading|
            0 <= n < codecs.len() && #[trigger] is_value_row(codecs[n], r) ==> reads_by(
                reading_of(cx, codecs, kernels),
                CodecId(n as nat),
                r,
            ),
        forall|n: int|
            0 <= n < codecs.len() && #[trigger] is_weight_row(codecs[n]) ==> decodes_scaled(
                cx,
                CodecId(n as nat),
            ),
        forall|y: int|
            0 <= y < codecs.len() && (#[trigger] codecs[y]).id@ == "coral/f32"@ ==> decodes_float(
                cx,
                CodecId(y as nat),
                layout_of_float(Element::F32),
                4,
            ),
    ensures
        reads_made_rows(cx, codecs, kernels),
{
    reveal(reads_made_rows);
    let (code, scale) = (Element::F8E4M3Fn, Element::F32);
    if has_row_of(codecs, code) && has_row_of(codecs, scale) {
        reveal(has_row_of);
        let x = choose|x: int|
            0 <= x < codecs.len() && #[trigger] names_format(codecs[x].id@, code);
        let y = choose|y: int|
            0 <= y < codecs.len() && #[trigger] names_format(codecs[y].id@, scale);
        lemma_row_of_format(codecs, x, code);
        lemma_row_of_format(codecs, y, scale);
        assert(codecs[y].id@ == "coral/f32"@ && is_value_row(codecs[x], CellReading::Code));
        assert forall|n: int|
            0 <= n < codecs.len() && #[trigger] is_weight_row(codecs[n]) implies reads_by(
            reading_of(cx, codecs, kernels),
            CodecId(n as nat),
            CellReading::Weighed,
        ) by {
            lemma_product_of_cells(reading_of(cx, codecs, kernels), CodecId(n as nat));
        }
    }
}

/// **What `reads_codecs` gives of a row whose numbers are made of an element**: where the row gives
/// a number, it is the one of its reading. For a weight the table has to say how each of its two
/// elements is read.
pub(crate) proof fn lemma_made_row(
    rd: ByteReading,
    codecs: Seq<RegisteredSpecWire>,
    n: int,
    r: CellReading,
)
    requires
        reads_codecs(rd, codecs) && 0 <= n < codecs.len(),
        is_value_row(codecs[n], r) || (r is Weighed && is_weight_row(codecs[n]) && has_row_of(
            codecs,
            Element::F8E4M3Fn,
        ) && has_row_of(codecs, Element::F32)),
    ensures
        reads_by(rd, CodecId(n as nat), r) && numbers_by(rd, CodecId(n as nat), r),
{
    reveal(reads_codecs);
    lemma_numbers_by(rd, CodecId(n as nat), r);
}

/// **The list has none of the formats whose numbers are made of an element**: of each name of one
/// it says that it is at no place.
#[verifier::opaque]
pub open spec fn lists_no_made_format<C: CodecList>() -> bool {
    forall|id: Seq<char>, words: Seq<nat>, r: CellReading|
        (is_of_a_value(r) || r is Weighed) && #[trigger] names_reading(id, words, r)
            ==> C::index_of(id) >= C::len()
}

/// The table has no row of them.
#[verifier::opaque]
pub open spec fn has_no_made_row(codecs: Seq<RegisteredSpecWire>) -> bool {
    &&& forall|n: int, r: CellReading|
        0 <= n < codecs.len() ==> !#[trigger] is_value_row(codecs[n], r)
    &&& forall|n: int| 0 <= n < codecs.len() ==> !#[trigger] is_weight_row(codecs[n])
}

/// **Of a table that a start took over a list without those formats `reads_codecs` says what it
/// said before it spoke of them**, both ways: a start takes only a table whose every row is a
/// format of its own list (`codecs_ok`, which it hands on in its `library_facts`), so the table has
/// no such row. The words of that time stand here written out, so that they do not move with its
/// own.
pub proof fn lemma_without_made_rows<C: CodecList>(
    rd: ByteReading,
    codecs: Seq<RegisteredSpecWire>,
    d: DeploymentData,
)
    requires
        codecs_ok::<C>(d) && same_rows(codecs, d.policy.codecs@),
        lists_no_made_format::<C>(),
    ensures
        has_no_made_row(codecs),
        reads_codecs(rd, codecs) <==> (forall|n: int, e: Element|
            0 <= n < codecs.len() && #[trigger] names_format(codecs[n].id@, e) ==> {
                &&& (rd.codec)(e) == CodecId(n as nat)
                &&& word_in(e) matches Some(k) ==> decodes_word(rd.codecs, CodecId(n as nat), k)
            }),
{
    reveal(reads_codecs);
    reveal(same_rows);
    reveal(codecs_ok);
    reveal(lists_no_made_format);
    reveal(has_no_made_row);
    assert forall|n: int| 0 <= n < codecs.len() implies C::index_of((#[trigger] codecs[n]).id@)
        < C::len() by {
        assert(codec_spec_ok::<C>(d, n));
        assert(codecs[n].id@ == d.policy.codecs@[n].id@);
    }
}

/// The codecs' half.
proof fn lemma_reads_codecs(cx: CodecEnv, codecs: Seq<RegisteredSpecWire>, kernels: KernelResults)
    requires
        has_one_row_of_each(codecs) && reads_words(cx, codecs),
        reads_made_rows(cx, codecs, kernels),
    ensures
        reads_codecs(reading_of(cx, codecs, kernels), codecs),
{
    let rd = reading_of(cx, codecs, kernels);
    assert forall|n: int, e: Element|
        0 <= n < codecs.len() && #[trigger] names_format(codecs[n].id@, e) implies (rd.codec)(e)
        == CodecId(n as nat) && (word_in(e) matches Some(k) ==> decodes_word(
        rd.codecs,
        CodecId(n as nat),
        k,
    )) by {
        lemma_row_of_format(codecs, n, e);
        reveal(reads_words);
        let _ = codecs[n];
    }
    reveal(reads_codecs);
    reveal(reads_made_rows);
}

/// **The model and the reading of bytes are those of these tables.** `table` is the plan's own
/// table of the operators, whose rows are those of the plain one.
pub proof fn lemma_reads_the_tables(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    table: Seq<RegisteredSpec>,
    codecs: Seq<RegisteredSpecWire>,
    kernels: KernelResults,
)
    requires
        same_rows(ops, table) && reads_operators(sem.policy, table),
        has_one_row_of_each(codecs) && reads_words(sem.codecs, codecs),
        reads_made_rows(sem.codecs, codecs, kernels),
    ensures
        reads_the_tables(sem, reading_of(sem.codecs, codecs, kernels), ops, codecs),
        reading_of(sem.codecs, codecs, kernels).kernels == kernels,
{
    reveal(reads_the_tables);
    lemma_reads_codecs(sem.codecs, codecs, kernels);
    assert forall|other: Seq<RegisteredSpec>| #[trigger]
        same_rows(ops, other) implies reads_operators(sem.policy, other) by {
        lemma_rows_read_alike(sem.policy, ops, table, other);
    }
}

/// **An f32 is read as its format is, if the table has a row for it.** A text that draws tokens
/// works on the bits of its f32 numbers, and the check takes one only where the table has the row.
#[verifier::opaque]
pub open spec fn f32_row_is_its_format(codecs: Seq<RegisteredSpecWire>, rd: ByteReading) -> bool {
    has_row_of(codecs, Element::F32) ==> f32_is_its_format(rd)
}

/// It is, if the codec that the plan's own table has in that row reads so.
pub proof fn lemma_f32_by_its_row(
    sem: Sem,
    rd: ByteReading,
    ops: Seq<RegisteredSpecWire>,
    codecs: Seq<RegisteredSpecWire>,
    table: Seq<RegisteredSpec>,
)
    requires
        reads_the_tables(sem, rd, ops, codecs) && same_rows(codecs, table),
        forall|n: int|
            0 <= n < table.len() && (#[trigger] table[n]).id@ == "coral/f32"@ ==> decodes_float(
                sem.codecs,
                CodecId(n as nat),
                layout_of_float(Element::F32),
                width(Element::F32),
            ),
    ensures
        f32_row_is_its_format(codecs, rd),
{
    reveal(f32_row_is_its_format);
    if has_row_of(codecs, Element::F32) {
        reveal(has_row_of);
        let n = choose|n: int|
            0 <= n < codecs.len() && #[trigger] names_format(codecs[n].id@, Element::F32);
        assert(rd.codecs == sem.codecs && (rd.codec)(Element::F32) == CodecId(n as nat)) by {
            reveal(reads_the_tables);
            reveal(reads_codecs);
        }
        assert(table[n].id@ == "coral/f32"@ && table.len() == codecs.len()) by {
            reveal(same_rows);
            let _ = codecs[n];
        }
    }
}

/// **For any formats of numbers there are pinned kernels that keep to their statements**: those of
/// [`known_kernels`], by the reading that the codecs' own table gives. So what is believed of the
/// kernels can hold with the formats that a server has, and not only with some that are chosen for
/// it.
pub proof fn lemma_kernels_by_the_table(cx: CodecEnv, codecs: Seq<RegisteredSpecWire>) -> (kernels:
    KernelResults)
    ensures
        kernels == known_kernels(decoded_by(reading_of(cx, codecs, kernels))),
        reading_of(cx, codecs, kernels).kernels == kernels,
        every_call_keeps(reading_of(cx, codecs, kernels)),
        kernels_fit(reading_of(cx, codecs, kernels).kernels),
{
    // What the kernels give does not come into how bits are read.
    let silent = known_kernels(|e: Element, n: int| HloNum::Unknown);
    let decode = decoded_by(reading_of(cx, codecs, silent));
    let kernels = known_kernels(decode);
    let rd = reading_of(cx, codecs, kernels);
    assert(decoded_by(rd) =~= decode);
    lemma_every_call_keeps(rd);
    lemma_known_kernels_fit(decode);
    kernels
}

} // verus!
