//! **Each number format of the library reads its cells as the emitter's statement says**
//! (`reads_by`): a byte that names a power of two, a byte, a byte or an i64 within bounds, and a
//! code with the scale of its block, both bytes or, for a weight, a code that is an f8E4M3FN
//! element. Each from the format's own definition in `coral-format-tensor`; the premise is that the
//! row of the plan's table is that format, which `lemma_row_is_format` gives of a linked list. So
//! for V4's list the last two lines of what the check takes for granted of the codecs' table hold
//! (`lemma_expert_list_reads_made_rows`), and the list of the dense models' servers has none of
//! these formats (`lemma_dense_lists_no_made_format`).
#[cfg(verus_keep_ghost)]
use crate::codecs::{is_first, is_format, lemma_floats_read, lemma_one_number, lemma_row_is_format};
#[cfg(verus_keep_ghost)]
use coral_format_tensor::{
    bounded::U8Within,
    bounded_words::I64Within,
    lists::{DenseCodecs, WithFp4ExpertCodecs},
    numeric::{bits_of, f32_layout, Bf16, F32, I32, I64, U32, U8},
    place::FormatAt,
    powers::Ue8m0,
    quant::{e4m3_layout, Fp8E4m3, Fp8E4m3Blk},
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
    checked::tables::same_rows,
    ir::Element,
    meaning::{border::*, num::*, readings::*, KernelResults},
    proofs::{
        floats::{decodes_float, decodes_scaled, layout_of_float},
        table_reads::*,
        words::lemma_word_is_element,
    },
};
#[cfg(verus_keep_ghost)]
use coral_math::field::{field_val, lemma_field_digits};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::{
    codec::{scalar_mul, CodecList, CodecSpec},
    library::codecs_of,
};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::RegisteredSpecWire;
#[cfg(verus_keep_ghost)]
use coral_spec::{execution::memory::WordKind, model::eval::CodecId};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::{lemma2_to64, pow2};
use vstd::prelude::*;

verus! {

/// One byte is its own number, for a program that has it as a u8.
proof fn lemma_one_byte(rd: ByteReading, b: Seq<u8>)
    requires
        b.len() == 1,
    ensures
        element_of(rd, Element::U8, b) == HloNum::Int(b[0] as int),
{
    reveal_with_fuel(little_endian, 2);
    assert(b.drop_first().len() == 0);
}

/// **A scale kept by itself**: the byte names a power of two.
pub proof fn lemma_power_is_read(rd: ByteReading, c: CodecId, words: Seq<nat>)
    requires
        is_format::<Ue8m0>(rd.codecs, c, words),
    ensures
        reads_by(rd, c, CellReading::Power),
{
    reveal(is_format);
    reveal(reads_by);
    let r = CellReading::Power;
    assert forall|bytes: Seq<Seq<u8>>|
        bytes.len() == r.cells().len() && (forall|k: int|
            0 <= k < bytes.len() ==> (#[trigger] bytes[k]).len() == width(
                r.cells()[k],
            )) implies #[trigger] (rd.codecs.decode)(c, 0, bytes) == r.number(
        Seq::new(r.cells().len(), |k: int| element_of(rd, r.cells()[k], bytes[k])),
    ) by {
        assert(bytes[0].len() == width(r.cells()[0]));
        lemma_one_byte(rd, bytes[0]);
        assert((rd.codecs.decode)(c, 0, bytes) == Ue8m0::decode(words, 0, bytes));
    }
}

/// **A byte.**
pub proof fn lemma_byte_is_read(rd: ByteReading, c: CodecId, words: Seq<nat>)
    requires
        is_format::<U8>(rd.codecs, c, words),
    ensures
        reads_by(rd, c, CellReading::Byte),
{
    reveal(is_format);
    reveal(reads_by);
    let r = CellReading::Byte;
    assert forall|bytes: Seq<Seq<u8>>|
        bytes.len() == r.cells().len() && (forall|k: int|
            0 <= k < bytes.len() ==> (#[trigger] bytes[k]).len() == width(
                r.cells()[k],
            )) implies #[trigger] (rd.codecs.decode)(c, 0, bytes) == r.number(
        Seq::new(r.cells().len(), |k: int| element_of(rd, r.cells()[k], bytes[k])),
    ) by {
        assert(bytes[0].len() == width(r.cells()[0]));
        lemma_one_byte(rd, bytes[0]);
        assert((rd.codecs.decode)(c, 0, bytes) == U8::decode(words, 0, bytes));
    }
}

/// **A byte within bounds.**
pub proof fn lemma_byte_within_is_read(rd: ByteReading, c: CodecId, words: Seq<nat>)
    requires
        words.len() == 2 && is_format::<U8Within>(rd.codecs, c, words),
    ensures
        reads_by(rd, c, CellReading::ByteWithin(words[0] as int, words[1] as int)),
{
    reveal(is_format);
    reveal(reads_by);
    let r = CellReading::ByteWithin(words[0] as int, words[1] as int);
    assert forall|bytes: Seq<Seq<u8>>|
        bytes.len() == r.cells().len() && (forall|k: int|
            0 <= k < bytes.len() ==> (#[trigger] bytes[k]).len() == width(
                r.cells()[k],
            )) implies #[trigger] (rd.codecs.decode)(c, 0, bytes) == r.number(
        Seq::new(r.cells().len(), |k: int| element_of(rd, r.cells()[k], bytes[k])),
    ) by {
        assert(bytes[0].len() == width(r.cells()[0]));
        lemma_one_byte(rd, bytes[0]);
        assert((rd.codecs.decode)(c, 0, bytes) == U8Within::decode(words, 0, bytes));
    }
}

/// **An i64 within bounds.**
pub proof fn lemma_within_is_read(rd: ByteReading, c: CodecId, words: Seq<nat>)
    requires
        words.len() == 2 && is_format::<I64Within>(rd.codecs, c, words),
    ensures
        reads_by(rd, c, CellReading::Within(words[0] as int, words[1] as int)),
{
    reveal(is_format);
    reveal(reads_by);
    let r = CellReading::Within(words[0] as int, words[1] as int);
    assert forall|bytes: Seq<Seq<u8>>|
        bytes.len() == r.cells().len() && (forall|k: int|
            0 <= k < bytes.len() ==> (#[trigger] bytes[k]).len() == width(
                r.cells()[k],
            )) implies #[trigger] (rd.codecs.decode)(c, 0, bytes) == r.number(
        Seq::new(r.cells().len(), |k: int| element_of(rd, r.cells()[k], bytes[k])),
    ) by {
        assert(bytes[0].len() == width(r.cells()[0]));
        lemma_word_is_element(rd, Element::I64, WordKind::I64, bytes[0]);
        assert((rd.codecs.decode)(c, 0, bytes) == I64Within::decode(words, 0, bytes));
    }
}

/// The number of a code by whole numbers is the one of the format's table.
proof fn lemma_code_number(b: u8)
    ensures
        field_val(e4m3_layout(), b as nat) == code_number(HloNum::Int(b as int)),
{
    lemma2_to64();
    let (l, k) = (e4m3_layout(), (b % 128) as int);
    let (s, e, m) = ((b / 128) as nat, (k / 8) as nat, (k % 8) as nat);
    assert(pow2(l.exp_bits) == 16 && pow2(l.man_bits) == 8);
    assert(b as nat == (s * 16 + e) * 8 + m);
    lemma_field_digits(l, b as nat, s, e, m);
}

/// **A code with the scale of its block**, both bytes: the contract's number is the exact product
/// of the two that they stand for.
pub proof fn lemma_scaled_is_read(rd: ByteReading, c: CodecId)
    requires
        is_format::<Fp8E4m3Blk>(rd.codecs, c, seq![1nat]),
    ensures
        reads_by(rd, c, CellReading::Scaled),
{
    reveal(is_format);
    reveal(reads_by);
    let (r, words) = (CellReading::Scaled, seq![1nat]);
    assert forall|bytes: Seq<Seq<u8>>|
        bytes.len() == r.cells().len() && (forall|k: int|
            0 <= k < bytes.len() ==> (#[trigger] bytes[k]).len() == width(
                r.cells()[k],
            )) implies #[trigger] (rd.codecs.decode)(c, 0, bytes) == r.number(
        Seq::new(r.cells().len(), |k: int| element_of(rd, r.cells()[k], bytes[k])),
    ) by {
        assert(bytes[0].len() == width(r.cells()[0]) && bytes[1].len() == width(r.cells()[1]));
        lemma_one_byte(rd, bytes[0]);
        lemma_one_byte(rd, bytes[1]);
        lemma_code_number(bytes[0][0]);
        assert(bytes[0].drop_first().len() == 0);
        reveal_with_fuel(bits_of, 2);
        assert((rd.codecs.decode)(c, 0, bytes) == Fp8E4m3Blk::decode(words, 0, bytes));
    }
}

/// **A row of a weight's numbers reads a code and the f32 behind it as their exact product**, in
/// what a table means over any list that holds the format.
pub proof fn lemma_weights_read<C: FormatAt<Fp8E4m3Blk, I>, I>(codecs: Seq<RegisteredSpec>, n: int)
    requires
        is_first::<C, Fp8E4m3Blk, I>(),
        0 <= n < codecs.len() && codecs[n].id@ == Fp8E4m3Blk::id(),
        attr_words(codecs[n].attributes@) == seq![0nat],
    ensures
        decodes_scaled(codecs_of::<C>(codecs), CodecId(n as nat)),
{
    let cx = codecs_of::<C>(codecs);
    lemma_row_is_format::<C, Fp8E4m3Blk, I>(codecs, n);
    reveal(is_format);
    reveal(decodes_scaled);
    assert(layout_of_float(Element::F32) == f32_layout());
    assert forall|cells: Seq<Seq<u8>>|
        cells.len() == 2 && cells[0].len() == 1 && cells[1].len() == 4 implies #[trigger] (
    cx.decode)(CodecId(n as nat), 0, cells) == scalar_mul(
        code_number(HloNum::Int(cells[0][0] as int)),
        field_val(layout_of_float(Element::F32), little_endian(cells[1]) as nat),
    ) by {
        lemma_bits_of_a_byte(cells[0]);
        lemma_code_number(cells[0][0]);
        lemma_one_number(cells[1]);
    }
}

/// **A code kept by itself**: the byte is the number of its code.
pub proof fn lemma_code_is_read(rd: ByteReading, c: CodecId, words: Seq<nat>)
    requires
        is_format::<Fp8E4m3>(rd.codecs, c, words),
    ensures
        reads_by(rd, c, CellReading::Code),
{
    reveal(is_format);
    reveal(reads_by);
    let r = CellReading::Code;
    assert forall|bytes: Seq<Seq<u8>>|
        bytes.len() == r.cells().len() && (forall|k: int|
            0 <= k < bytes.len() ==> (#[trigger] bytes[k]).len() == width(
                r.cells()[k],
            )) implies #[trigger] (rd.codecs.decode)(c, 0, bytes) == r.number(
        Seq::new(r.cells().len(), |k: int| element_of(rd, r.cells()[k], bytes[k])),
    ) by {
        assert(bytes[0].len() == width(r.cells()[0]));
        lemma_one_byte(rd, bytes[0]);
        lemma_code_number(bytes[0][0]);
        lemma_bits_of_a_byte(bytes[0]);
        assert((rd.codecs.decode)(c, 0, bytes) == Fp8E4m3::decode(words, 0, bytes));
    }
}

/// The bits of one byte are the byte.
proof fn lemma_bits_of_a_byte(b: Seq<u8>)
    requires
        b.len() == 1,
    ensures
        bits_of(b) == b[0],
{
    reveal_with_fuel(bits_of, 2);
    assert(b.drop_first().len() == 0);
}

/// **A server whose list has the formats of a model in codes reads each row whose numbers are made
/// of an element as its name and words say** (`reads_made_rows`): the last two lines of what the
/// check takes for granted of the codecs' table, from the list and from nothing else.
pub proof fn lemma_list_reads_made_rows<
    C: FormatAt<Fp8E4m3Blk, I> + FormatAt<Fp8E4m3, J> + FormatAt<Ue8m0, P> + FormatAt<
        U8Within,
        B,
    > + FormatAt<I64Within, W> + FormatAt<Bf16, H> + FormatAt<F32, K>,
    I,
    J,
    P,
    B,
    W,
    H,
    K,
>(wire: Seq<RegisteredSpecWire>, own: Seq<RegisteredSpec>, kernels: KernelResults)
    requires
        is_first::<C, Fp8E4m3Blk, I>() && is_first::<C, Fp8E4m3, J>() && is_first::<C, Ue8m0, P>(),
        is_first::<C, U8Within, B>() && is_first::<C, I64Within, W>(),
        is_first::<C, Bf16, H>() && is_first::<C, F32, K>(),
        same_rows(wire, own) && has_one_row_of_each(wire),
    ensures
        reads_made_rows(codecs_of::<C>(own), wire, kernels),
{
    let cx = codecs_of::<C>(own);
    let rd = reading_of(cx, wire, kernels);
    lemma_reading_of(cx, wire, kernels);
    reveal(same_rows);
    assert forall|n: int, r: CellReading|
        0 <= n < wire.len() && #[trigger] is_value_row(wire[n], r) implies reads_by(
        rd,
        CodecId(n as nat),
        r,
    ) by {
        let (c, words) = (CodecId(n as nat), attr_words(own[n].attributes@));
        assert(own[n].id@ == wire[n].id@ && own[n].attributes@ == wire[n].attributes@);
        match r {
            CellReading::Power => {
                lemma_row_is_format::<C, Ue8m0, P>(own, n);
                lemma_power_is_read(rd, c, words);
            },
            CellReading::Code => {
                lemma_row_is_format::<C, Fp8E4m3, J>(own, n);
                lemma_code_is_read(rd, c, words);
            },
            CellReading::ByteWithin(..) => {
                lemma_row_is_format::<C, U8Within, B>(own, n);
                lemma_byte_within_is_read(rd, c, words);
            },
            _ => {
                lemma_row_is_format::<C, I64Within, W>(own, n);
                lemma_within_is_read(rd, c, words);
            },
        }
    }
    assert forall|y: int|
        0 <= y < wire.len() && (#[trigger] wire[y]).id@ == "coral/f32"@ implies decodes_float(
        cx,
        CodecId(y as nat),
        layout_of_float(Element::F32),
        4,
    ) by {
        assert(own[y].id@ == wire[y].id@);
        lemma_floats_read::<C, H, K>(own, y, Element::F32);
    }
    assert forall|n: int|
        0 <= n < wire.len() && #[trigger] is_weight_row(wire[n]) implies decodes_scaled(
        cx,
        CodecId(n as nat),
    ) by {
        assert(own[n].id@ == wire[n].id@ && own[n].attributes@ == wire[n].attributes@);
        lemma_weights_read::<C, I>(own, n);
    }
    lemma_made_rows_by_their_formats(cx, wire, kernels);
}

/// **The same with no condition left on the list, for that of DeepSeek-V4's servers**: in it each
/// of those formats is the first entry with its id.
pub proof fn lemma_expert_list_reads_made_rows(
    wire: Seq<RegisteredSpecWire>,
    own: Seq<RegisteredSpec>,
    kernels: KernelResults,
)
    requires
        same_rows(wire, own) && has_one_row_of_each(wire),
    ensures
        reads_made_rows(codecs_of::<WithFp4ExpertCodecs<DenseCodecs>>(own), wire, kernels),
{
    reveal_strlit("coral/fp8-e4m3-blk");
    reveal_strlit("coral/fp8-e4m3");
    reveal_strlit("coral/ue8m0");
    reveal_strlit("coral/u8-within");
    reveal_strlit("coral/i64-within");
    reveal_strlit("coral/bf16");
    reveal_strlit("coral/f32");
    // Each of the seven names has its own length.
    assert(Fp8E4m3Blk::id().len() == 18 && Fp8E4m3::id().len() == 14 && Ue8m0::id().len() == 11);
    assert(U8Within::id().len() == 15 && I64Within::id().len() == 16);
    assert(Bf16::id().len() == 10 && F32::id().len() == 9);
    lemma_list_reads_made_rows::<WithFp4ExpertCodecs<DenseCodecs>, _, _, _, _, _, _, _>(
        wire,
        own,
        kernels,
    );
}

/// **The list of the servers of dense models has none of these formats**: each of its names is
/// shorter than the shortest of theirs. So for a table that such a server's start took,
/// `reads_codecs` says what it said before it spoke of them (`lemma_without_made_rows`).
pub proof fn lemma_dense_lists_no_made_format()
    ensures
        lists_no_made_format::<DenseCodecs>(),
{
    reveal(lists_no_made_format);
    reveal_strlit("coral/fp8-e4m3-blk");
    reveal_strlit("coral/fp8-e4m3");
    reveal_strlit("coral/ue8m0");
    reveal_strlit("coral/u8-within");
    reveal_strlit("coral/i64-within");
    assert("coral/fp8-e4m3-blk"@.len() == 18 && "coral/fp8-e4m3"@.len() == 14);
    assert("coral/ue8m0"@.len() == 11 && "coral/u8-within"@.len() == 15);
    assert("coral/i64-within"@.len() == 16);
    assert forall|id: Seq<char>, words: Seq<nat>, r: CellReading|
        (is_of_a_value(r) || r is Weighed) && #[trigger] names_reading(
            id,
            words,
            r,
        ) implies DenseCodecs::index_of(id) >= DenseCodecs::len() by {
        lemma_dense_names_are_short(id);
    }
}

/// Of a name with more than ten letters that list says that it is at no place.
proof fn lemma_dense_names_are_short(id: Seq<char>)
    requires
        id.len() > 10,
    ensures
        DenseCodecs::index_of(id) == DenseCodecs::len(),
{
    reveal_strlit("coral/bf16");
    reveal_strlit("coral/f32");
    reveal_strlit("coral/i32");
    reveal_strlit("coral/i64");
    reveal_strlit("coral/u32");
    reveal_strlit("coral/u8");
    assert(Bf16::id().len() == 10 && F32::id().len() == 9 && I32::id().len() == 9);
    assert(I64::id().len() == 9 && U32::id().len() == 9 && U8::id().len() == 8);
    assert(DenseCodecs::len() == 6 && DenseCodecs::index_of(id) == 6);
}

} // verus!
