//! **E8M0 alone** ([`Ue8m0`]): a byte that is the power of two `2^(b - 127)`, and no number at 255
//! (MX section 5.4.1). It is the format of a buffer that holds only scales, such as those of kept
//! FP8 rows. A scale that is stored beside codes in one element belongs to a format of
//! [`crate::quant`].
#[cfg(verus_keep_ghost)]
use crate::finite::lemma_bad_cell;
use crate::numeric::one_cell;
#[cfg(verus_keep_ghost)]
use crate::quant::{ue8m0_in, ue8m0_val};
#[cfg(verus_keep_ghost)]
use coral_math::field::pow2_real;
use coral_plan_ir::data::RealData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::{cell_at, cells_finite};
use coral_plan_ir::plugin::codec::{as_stored, CodecSpec, Finite, NumberFormat};
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
use vstd::prelude::*;

verus! {

/// Powers of two, one byte each.
pub struct Ue8m0;

impl Named for Ue8m0 {
    open spec fn id() -> Seq<char> {
        "coral/ue8m0"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/ue8m0"
    }
}

impl CodecSpec for Ue8m0 {
    fn meaning_exec() -> [u8; 32] {
        [
            0xe9,
            0x50,
            0xd5,
            0xb6,
            0x5b,
            0xe5,
            0x1b,
            0x8d,
            0x9e,
            0x97,
            0x5c,
            0xce,
            0xed,
            0x3c,
            0x4b,
            0x93,
            0xf6,
            0x7d,
            0x4a,
            0xe6,
            0x0d,
            0x0b,
            0xd7,
            0x53,
            0x68,
            0x87,
            0x59,
            0x70,
            0x21,
            0xf2,
            0xae,
            0x2d,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 0
    }

    /// The largest is `2^127`. Trust assumption `number-formats`.
    open spec fn format(w: Seq<nat>) -> NumberFormat {
        NumberFormat::Float { bits: 8, largest: RealData { num: 1, den: 1, exp2: 127 } }
    }

    fn format_exec(w: &[u64]) -> (f: NumberFormat) {
        NumberFormat::Float { bits: 8, largest: RealData { num: 1, den: 1, exp2: 127 } }
    }

    open spec fn cells(w: Seq<nat>) -> Seq<nat> {
        seq![1]
    }

    fn cells_exec(w: &[u64]) -> (c: Vec<u64>) {
        one_cell(1)
    }

    // verus-lint: allow(bytes): a number format says what stored bytes mean
    open spec fn decode(w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>) -> Scalar {
        if lane == 0 && cells.len() == 1 {
            ue8m0_in(cells[0])
        } else {
            Scalar::NonFinite
        }
    }

    proof fn lemma_word(w: Seq<nat>) {
    }

    proof fn lemma_float(w: Seq<nat>) -> (at: (Seq<Seq<u8>>, Seq<Seq<u8>>)) {
        let (bad, good) = (seq![seq![255u8]], seq![seq![127u8]]);
        assert(bad[0] == seq![255u8] && good[0] == seq![127u8]);
        assert(bad.map_values(|c: Seq<u8>| c.len()) =~= seq![1nat]);
        assert(good.map_values(|c: Seq<u8>| c.len()) =~= seq![1nat]);
        (bad, good)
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

    fn all_finite(w: &[u64], bytes: &[u8]) -> (r: Finite) {
        let ghost read = |c: Seq<u8>| Self::decode(attr_words(w@), 0, seq![c]);
        assert forall|c: Seq<u8>| c.len() == 1 implies #[trigger] read(c) == ue8m0_val(c[0]) by {
            assert(seq![c][0] == c);
        }
        let mut ok = true;
        // The index of a byte that is no number, once one was found.
        let ghost mut bad: int = 0;
        let mut i: usize = 0;
        while i < bytes.len()
            invariant
                i <= bytes@.len(),
                ok ==> forall|k: int| 0 <= k < i ==> #[trigger] bytes@[k] != 255,
                !ok ==> 0 <= bad < i && bytes@[bad] == 255,
            decreases bytes@.len() - i,
        {
            if bytes[i] == 255 {
                ok = false;
                proof {
                    bad = i as int;
                }
            }
            i += 1;
        }
        if !ok {
            proof {
                let c = cell_at(bytes@, 1, bad);
                assert(c.len() == 1 && c[0] == bytes@[bad]);
                lemma_bad_cell(bytes@, 1, bytes@.len() as int, read, bad);
            }
            return Finite::No;
        }
        proof {
            reveal(cells_finite);
            assert forall|e: int| 0 <= e < bytes@.len() implies read(
                #[trigger] cell_at(bytes@, 1, e),
            ) is Finite by {
                let c = cell_at(bytes@, 1, e);
                assert(c.len() == 1 && c[0] == bytes@[e]);
            }
        }
        Finite::Yes
    }
}

/// What the format reads at the edges: the least power, one, the greatest power, and no number.
proof fn lemma_powers_at_their_edges()
    ensures
        Ue8m0::decode(Seq::empty(), 0, seq![seq![0u8]]) == Scalar::Finite(pow2_real(-127)),
        Ue8m0::decode(Seq::empty(), 0, seq![seq![127u8]]) == Scalar::Finite(1real),
        Ue8m0::decode(Seq::empty(), 0, seq![seq![254u8]]) == Scalar::Finite(pow2_real(127)),
        Ue8m0::decode(Seq::empty(), 0, seq![seq![255u8]]) is NonFinite,
        Ue8m0::decode(Seq::empty(), 1, seq![seq![127u8]]) is NonFinite,
{
    assert(pow2_real(0) == 1real) by {
        vstd::arithmetic::power2::lemma2_to64();
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{CodecSpec, Finite, NumberFormat, Ue8m0};
    use crate::quant::ue8m0_exponent;

    /// The format has 8 bits, and its largest number is that of the byte 254: no byte that is a
    /// number stands for a higher power.
    #[test]
    fn its_largest_number_is_that_of_its_largest_byte() {
        let NumberFormat::Float { bits, largest } = Ue8m0::format_exec(&[]) else {
            panic!("a format of powers")
        };
        assert_eq!((bits, largest.num, largest.den), (8, 1, 1));
        let most = (0..=u8::MAX).filter_map(ue8m0_exponent).max();
        assert_eq!(
            (most, i32::try_from(largest.exp2).ok()),
            (Some(127), Some(127))
        );
        assert_eq!(ue8m0_exponent(254), most);
    }

    /// Only 255 is no number, and it is found at any place. An empty array has only numbers. The
    /// format takes no words.
    #[test]
    fn one_byte_is_no_number() {
        let all: Vec<u8> = (0..255).collect();
        assert!(matches!(Ue8m0::all_finite(&[], &all), Finite::Yes));
        assert!(matches!(Ue8m0::all_finite(&[], &[]), Finite::Yes));
        for at in [0, 100, 254] {
            let mut bad = all.clone();
            bad[at] = 255;
            assert!(
                matches!(Ue8m0::all_finite(&[], &bad), Finite::No),
                "at {at}"
            );
        }
        assert!(Ue8m0::check(&[]) && !Ue8m0::check(&[0]));
    }
}
