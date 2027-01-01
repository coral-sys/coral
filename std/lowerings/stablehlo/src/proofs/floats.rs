//! **The bits of a float are one number for a contract and for a program.** A contract reads the
//! bytes of a float by a codec of the plan's table, and a program that works on the bits, as the
//! choice of a token does, reads them as sign, exponent and fraction. The two are the same where
//! the codec reads a cell so (`decodes_float`). The linked library shows that of its bf16 and its
//! f32 (`coral-backend-compiled-texts`); here it goes on to what a run knows of an integer's bits
//! (`lemma_run_reads_floats`).
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, readings::code_number};
#[cfg(verus_keep_ghost)]
use crate::checked::tables::reads_codecs;
#[cfg(verus_keep_ghost)]
use crate::compose::formats::names_format;
#[cfg(verus_keep_ghost)]
use crate::proofs::{attended::decoded_by, compose::*};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::RegisteredSpecWire;
#[cfg(verus_keep_ghost)]
use coral_math::field::{field_val, FieldLayout, Special};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::scalar_mul;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, CodecId, Scalar};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_multiply_divide_lt},
    power::pow,
};
use vstd::prelude::*;

verus! {

/// Where a bf16 or an f32 keeps its sign, exponent and fraction. Asked of no other type.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn layout_of_float(e: Element) -> FieldLayout {
    FieldLayout {
        exp_bits: 8,
        man_bits: if e is Bf16 {
            7
        } else {
            23
        },
        bias: 127,
        special: Special::Ieee,
    }
}

/// **Codec `c` reads a cell of `n` bytes as the number that its bits are in the layout `l`**, and
/// as no number where they are none.
#[verifier::opaque]
pub open spec fn decodes_float(cx: CodecEnv, c: CodecId, l: FieldLayout, n: nat) -> bool {
    forall|b: Seq<u8>|
        b.len() == n ==> #[trigger] (cx.decode)(c, 0, seq![b]) == field_val(
            l,
            little_endian(b) as nat,
        )
}

/// **Codec `c` reads a code and the f32 behind it as their exact product**, and as no number where
/// one of the two is none.
#[verifier::opaque]
pub open spec fn decodes_scaled(cx: CodecEnv, c: CodecId) -> bool {
    forall|cells: Seq<Seq<u8>>|
        cells.len() == 2 && cells[0].len() == 1 && cells[1].len() == 4 ==> #[trigger] (cx.decode)(
            c,
            0,
            cells,
        ) == scalar_mul(
            code_number(HloNum::Int(cells[0][0] as int)),
            field_val(layout_of_float(Element::F32), little_endian(cells[1]) as nat),
        )
}

/// The bytes of a number are that number again.
proof fn lemma_bytes_back(p: int, n: nat)
    requires
        0 <= p < pow(256, n),
    ensures
        bytes_of(p, n).len() == n,
        little_endian(bytes_of(p, n)) == p,
    decreases n,
{
    reveal(pow);
    if n > 0 {
        let m = (n - 1) as nat;
        lemma_fundamental_div_mod(p, 256);
        assert(0 <= p / 256 < pow(256, m)) by {
            lemma_div_pos_is_pos(p, 256);
            lemma_multiply_divide_lt(p, 256, pow(256, m));
        }
        lemma_bytes_back(p / 256, m);
        let b = bytes_of(p, n);
        assert(b[0] == (p % 256) as u8);
        assert(b.drop_first() =~= bytes_of(p / 256, m));
    }
}

/// **A byte that a program casts to the chip's own 8-bit float is the number that the plan's row
/// for that format reads in it**, and not known where that is none. So a program may take codes as
/// whole numbers of 8 bits and cast them: what it then has is the contract's number of the byte.
pub proof fn lemma_cast_is_read(
    rd: ByteReading,
    codecs: Seq<RegisteredSpecWire>,
    n: int,
    b: Seq<u8>,
)
    requires
        reads_codecs(rd, codecs) && b.len() == 1,
        0 <= n < codecs.len() && names_format(codecs[n].id@, Element::F8E4M3Fn),
    ensures
        rebitten(decoded_by(rd), element_of(rd, Element::U8, b), Element::U8, Element::F8E4M3Fn)
            == match (rd.codecs.decode)(CodecId(n as nat), 0, seq![b]) {
            Scalar::Finite(r) => HloNum::Real(r),
            Scalar::NonFinite => HloNum::Unknown,
        },
{
    reveal(rebitten);
    reveal(reads_codecs);
    reveal_with_fuel(little_endian, 2);
    reveal_with_fuel(bytes_of, 2);
    let p = b[0] as int;
    assert(b.drop_first().len() == 0 && little_endian(b) == p);
    assert(element_of(rd, Element::U8, b) == HloNum::Int(p));
    assert(pattern(Element::U8, p) == p);
    assert(bytes_of(p, 1) =~= b);
}

/// What a pattern is as a float: the number of the layout, not known where it is none.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn number_of_bits(e: Element, p: nat) -> HloNum {
    match field_val(layout_of_float(e), p) {
        Scalar::Finite(r) => HloNum::Real(r),
        Scalar::NonFinite => HloNum::Unknown,
    }
}

/// The codec's reading of a pattern's bytes.
proof fn lemma_pattern_read(rd: ByteReading, e: Element, p: nat)
    requires
        e is Bf16 || e is F32,
        decodes_float(rd.codecs, (rd.codec)(e), layout_of_float(e), width(e)),
        p < patterns(e),
    ensures
        float_of(rd, e, bytes_of(p as int, width(e))) == number_of_bits(e, p),
{
    assert(pow(256, 2) == 0x1_0000 && pow(256, 4) == 0x1_0000_0000) by (compute);
    lemma_bytes_back(p as int, width(e));
    reveal(decodes_float);
}

/// **In each run of a unit the bits of a bf16 or an f32 are the number that the layout says**, and
/// not known where they are no number.
pub proof fn lemma_run_reads_floats(u: Lowered, r: ProgramLaunch, e: Element)
    requires
        e is Bf16 || e is F32,
        decodes_float(u.rd.codecs, (u.rd.codec)(e), layout_of_float(e), width(e)),
    ensures
        forall|p: nat|
            p < patterns(e) ==> #[trigger] (u.start(r).decode)(e, p as int) == number_of_bits(e, p),
{
    reveal(world);
    assert forall|p: nat| p < patterns(e) implies #[trigger] (u.start(r).decode)(e, p as int)
        == number_of_bits(e, p) by {
        lemma_pattern_read(u.rd, e, p);
    }
}

} // verus!
