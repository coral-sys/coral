//! A third-party number format: IEEE 754's 16-bit float, as many published checkpoints store their
//! weights.
#[cfg(verus_keep_ghost)]
use coral_math::field::{field_val, lemma_field_digits, FieldLayout, Special};
use coral_plan_ir::data::RealData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::{cell_at, cells_finite};
use coral_plan_ir::plugin::codec::{as_stored, CodecSpec, Finite, NumberFormat};
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::operator::attr_words;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::{lemma2_to64, pow2};
use vstd::prelude::*;

verus! {

/// `external.example/f16`: one cell of two bytes, least significant byte first. No words.
pub struct Half;

/// 5 exponent bits, 10 fraction bits, bias 15.
pub open spec fn half_layout() -> FieldLayout {
    FieldLayout { exp_bits: 5, man_bits: 10, bias: 15, special: Special::Ieee }
}

/// The number in a cell. A cell of another width holds none.
pub open spec fn half_in(b: Seq<u8>) -> Scalar {
    if b.len() == 2 {
        field_val(half_layout(), b[0] as nat + 256 * (b[1] as nat))
    } else {
        Scalar::NonFinite
    }
}

impl Named for Half {
    open spec fn id() -> Seq<char> {
        "external.example/f16"@
    }

    fn id_exec() -> (s: &'static str) {
        "external.example/f16"
    }
}

impl CodecSpec for Half {
    // The trait asks for a digest of the text of `decode`. `cargo coral meanings` computes it for
    // Coral's own plugins and reads none from outside, so nobody compares this one with the text.
    fn meaning_exec() -> [u8; 32] {
        [
            0x95,
            0xae,
            0x88,
            0x3a,
            0x8f,
            0x60,
            0xb6,
            0xae,
            0xbc,
            0x7a,
            0x84,
            0xd6,
            0x8e,
            0x95,
            0xa4,
            0xb8,
            0xf5,
            0x23,
            0x8c,
            0x42,
            0xd1,
            0x6c,
            0x5b,
            0x7d,
            0xf8,
            0xc3,
            0xf6,
            0x36,
            0x88,
            0x62,
            0xcb,
            0x5d,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 0
    }

    /// The largest is 65504, `2047 * 2^5`.
    open spec fn format(w: Seq<nat>) -> NumberFormat {
        NumberFormat::Float { bits: 16, largest: RealData { num: 2047, den: 1, exp2: 5 } }
    }

    fn format_exec(w: &[u64]) -> (f: NumberFormat) {
        NumberFormat::Float { bits: 16, largest: RealData { num: 2047, den: 1, exp2: 5 } }
    }

    open spec fn cells(w: Seq<nat>) -> Seq<nat> {
        seq![2]
    }

    fn cells_exec(w: &[u64]) -> (c: Vec<u64>) {
        let c = vec![2];
        assert(attr_words(c@) =~= seq![2nat]);
        c
    }

    open spec fn decode(w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>) -> Scalar {
        if lane == 0 && cells.len() == 1 {
            half_in(cells[0])
        } else {
            Scalar::NonFinite
        }
    }

    proof fn lemma_word(w: Seq<nat>) {
    }

    proof fn lemma_float(w: Seq<nat>) -> (at: (Seq<Seq<u8>>, Seq<Seq<u8>>)) {
        let (inf, zero) = (seq![0u8, 0x7C], seq![0u8, 0]);
        lemma2_to64();
        lemma_field_digits(half_layout(), 0x7C00, 0, 31, 0);
        lemma_field_digits(half_layout(), 0, 0, 0, 0);
        assert(seq![inf].map_values(|c: Seq<u8>| c.len()) =~= seq![2nat]);
        assert(seq![zero].map_values(|c: Seq<u8>| c.len()) =~= seq![2nat]);
        (seq![inf], seq![zero])
    }

    open spec fn loaded(w: Seq<nat>) -> Seq<nat> {
        w
    }

    fn loaded_exec(w: &[u64]) -> (r: Vec<u64>) {
        as_stored(w)
    }

    fn loaded_scales(w: &[u64], bytes: &[u8]) -> (r: Option<Vec<u8>>) {
        None
    }

    fn check(w: &[u64]) -> (ok: bool) {
        w.is_empty()
    }

    #[allow(
        clippy::manual_is_multiple_of,
        reason = "Verus specifies %, which the proofs read"
    )]
    fn all_finite(w: &[u64], bytes: &[u8]) -> (r: Finite) {
        if bytes.len() % 2 != 0 {
            proof {
                reveal(cells_finite);
                assert(bytes@.len() != 2 * (bytes@.len() as int / 2));
            }
            return Finite::No;
        }
        let count = bytes.len() / 2;
        let mut e: usize = 0;
        while e < count
            invariant
                e <= count,
                bytes@.len() == 2 * count,
                forall|k: int| 0 <= k < e ==> half_ends(#[trigger] cell_at(bytes@, 2, k)),
            decreases count - e,
        {
            if bytes[2 * e + 1] % 128 / 4 == 31 {
                proof {
                    let c = cell_at(bytes@, 2, e as int);
                    assert(c[1] == bytes@[2 * e + 1]);
                    lemma_half_finite(c);
                    assert(seq![c][0] == c);
                    reveal(cells_finite);
                    assert(bytes@.len() as int / 2 == count);
                    assert(!(Self::decode(
                        attr_words(w@),
                        0,
                        seq![cell_at(bytes@, 2, e as int)],
                    ) is Finite));
                }
                return Finite::No;
            }
            assert(cell_at(bytes@, 2, e as int)[1] == bytes@[2 * e + 1]);
            e += 1;
        }
        proof {
            reveal(cells_finite);
            assert forall|k: int| 0 <= k < count implies Self::decode(
                attr_words(w@),
                0,
                seq![#[trigger] cell_at(bytes@, 2, k)],
            ) is Finite by {
                lemma_half_finite(cell_at(bytes@, 2, k));
            }
        }
        Finite::Yes
    }
}

/// The exponent bits of a cell of two bytes, all in the last one, are not all ones.
pub open spec fn half_ends(b: Seq<u8>) -> bool {
    b.len() == 2 && b[1] % 128 / 4 != 31
}

/// Such a cell of two bytes holds a number, and no other does.
pub proof fn lemma_half_finite(b: Seq<u8>)
    requires
        b.len() == 2,
    ensures
        half_ends(b) <==> half_in(b) is Finite,
{
    lemma2_to64();
    let (lo, hi) = (b[0] as nat, b[1] as nat);
    // The last byte is the sign, 5 exponent bits and the top 2 of the 10 fraction bits.
    let (sign, rest) = (hi / 128, hi % 128);
    let (exp, top) = (rest / 4, rest % 4);
    assert(hi == 128 * sign + 4 * exp + top);
    let l = half_layout();
    assert(pow2(l.exp_bits) == 32 && pow2(l.man_bits) == 1024);
    assert((sign * pow2(l.exp_bits) + exp) * pow2(l.man_bits) == (sign * 32 + exp) * 1024);
    assert((sign * 32 + exp) * 1024 == 32768 * sign + 1024 * exp);
    assert(lo + 256 * hi == (sign * pow2(l.exp_bits) + exp) * pow2(l.man_bits) + (256 * top + lo));
    lemma_field_digits(l, lo + 256 * hi, sign, exp, 256 * top + lo);
}

} // verus!
