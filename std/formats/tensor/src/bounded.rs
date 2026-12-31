//! **A byte between two bounds** ([`U8Within`]): it is read as the integer that it holds, and a
//! byte outside the bounds is no number. So an array whose values must stay in a range is refused
//! when the numbers of a file are read, by the same rule that refuses a NaN. The scales of
//! DeepSeek-V4's experts use it, since the kernels accept only some of the 256 bytes.
#[cfg(verus_keep_ghost)]
use crate::finite::lemma_bad_cell;
use crate::numeric::one_cell;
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

/// `coral/u8-within`. Words: the least and the greatest byte that is a number.
pub struct U8Within;

/// The number that byte `b` is for the bounds `least` and `most`, both included.
// verus-lint: allow(no-new-open-spec): what a stored byte means, which the proofs of its readers unfold
pub open spec fn u8_within(least: nat, most: nat, b: u8) -> Scalar {
    if least <= b <= most {
        Scalar::Finite(b as real)
    } else {
        Scalar::NonFinite
    }
}

impl Named for U8Within {
    open spec fn id() -> Seq<char> {
        "coral/u8-within"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/u8-within"
    }
}

impl CodecSpec for U8Within {
    fn meaning_exec() -> [u8; 32] {
        [
            0x59,
            0x51,
            0xa7,
            0xec,
            0x53,
            0x20,
            0x1f,
            0x9b,
            0x2f,
            0xcf,
            0x07,
            0x60,
            0x90,
            0x03,
            0xcd,
            0x6e,
            0xba,
            0xac,
            0xff,
            0x37,
            0xef,
            0x5a,
            0x82,
            0xeb,
            0x17,
            0x98,
            0xb3,
            0x32,
            0x16,
            0xe3,
            0x8c,
            0xd6,
        ]
    }

    /// At least one byte is a number and at least one is not: the format in which every byte is a
    /// number is `coral/u8`.
    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 2 && w[0] <= w[1] && w[1] <= 255 && (w[0] > 0 || w[1] < 255)
    }

    /// The largest is the upper bound. Trust assumption `number-formats`.
    open spec fn format(w: Seq<nat>) -> NumberFormat {
        NumberFormat::Float {
            bits: 8,
            largest: RealData {
                num: if w.len() == 2 && w[1] <= 255 {
                    w[1] as i64
                } else {
                    0
                },
                den: 1,
                exp2: 0,
            },
        }
    }

    fn format_exec(w: &[u64]) -> (f: NumberFormat) {
        let num = if w.len() == 2 && w[1] <= 255 {
            w[1] as i64
        } else {
            0
        };
        NumberFormat::Float { bits: 8, largest: RealData { num, den: 1, exp2: 0 } }
    }

    open spec fn cells(w: Seq<nat>) -> Seq<nat> {
        seq![1]
    }

    fn cells_exec(w: &[u64]) -> (c: Vec<u64>) {
        one_cell(1)
    }

    // verus-lint: allow(bytes): a number format says what stored bytes mean
    open spec fn decode(w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>) -> Scalar {
        if lane == 0 && cells.len() == 1 && cells[0].len() == 1 && w.len() == 2 {
            u8_within(w[0], w[1], cells[0][0])
        } else {
            Scalar::NonFinite
        }
    }

    proof fn lemma_word(w: Seq<nat>) {
    }

    proof fn lemma_float(w: Seq<nat>) -> (at: (Seq<Seq<u8>>, Seq<Seq<u8>>)) {
        let none = if w[1] < 255 {
            255u8
        } else {
            0u8
        };
        let (bad, good) = (seq![seq![none]], seq![seq![w[0] as u8]]);
        assert(bad[0] == seq![none] && good[0] == seq![w[0] as u8]);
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
        w.len() == 2 && w[0] <= w[1] && w[1] <= 255 && (w[0] > 0 || w[1] < 255)
    }

    fn all_finite(w: &[u64], bytes: &[u8]) -> (r: Finite) {
        if w.len() != 2 || w[1] > 255 || w[0] > 255 {
            return Finite::Unsupported;
        }
        let (least, most) = (w[0] as u8, w[1] as u8);
        let ghost read = |c: Seq<u8>| Self::decode(attr_words(w@), 0, seq![c]);
        assert forall|c: Seq<u8>| c.len() == 1 implies #[trigger] read(c) == u8_within(
            least as nat,
            most as nat,
            c[0],
        ) by {
            assert(seq![c][0] == c);
        }
        let mut ok = true;
        // The index of a byte that is no number, once one was found.
        let ghost mut bad: int = 0;
        let mut i: usize = 0;
        while i < bytes.len()
            invariant
                i <= bytes@.len(),
                ok ==> forall|k: int| 0 <= k < i ==> least <= #[trigger] bytes@[k] <= most,
                !ok ==> 0 <= bad < i && !(least <= bytes@[bad] <= most),
            decreases bytes@.len() - i,
        {
            if bytes[i] < least || bytes[i] > most {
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

/// What the format reads at the edges, with the bounds of the scales of DeepSeek-V4's experts: the
/// bounds themselves are numbers, and the bytes just outside them are not.
proof fn lemma_bounds_at_their_edges()
    ensures
        U8Within::decode(seq![118nat, 129nat], 0, seq![seq![118u8]]) == Scalar::Finite(118real),
        U8Within::decode(seq![118nat, 129nat], 0, seq![seq![129u8]]) == Scalar::Finite(129real),
        U8Within::decode(seq![118nat, 129nat], 0, seq![seq![117u8]]) is NonFinite,
        U8Within::decode(seq![118nat, 129nat], 0, seq![seq![130u8]]) is NonFinite,
        U8Within::decode(seq![118nat, 129nat], 0, seq![seq![255u8]]) is NonFinite,
        U8Within::decode(seq![118nat, 129nat], 0, seq![seq![0u8]]) is NonFinite,
        U8Within::decode(seq![118nat, 129nat], 1, seq![seq![118u8]]) is NonFinite,
{
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{CodecSpec, Finite, NumberFormat, U8Within};

    /// The bounds of the scales of DeepSeek-V4's experts.
    const SCALES: [u64; 2] = [118, 129];

    /// **A byte outside the bounds is found at any place**: 117, 130, 255 and 0, each among bytes
    /// that are all numbers.
    #[test]
    fn a_byte_outside_is_no_number() {
        let all: Vec<u8> = (118..=129).collect();
        assert!(matches!(U8Within::all_finite(&SCALES, &all), Finite::Yes));
        assert!(matches!(U8Within::all_finite(&SCALES, &[]), Finite::Yes));
        for wrong in [117, 130, 255, 0] {
            for at in [0, 5, all.len() - 1] {
                let mut bytes = all.clone();
                bytes[at] = wrong;
                assert!(
                    matches!(U8Within::all_finite(&SCALES, &bytes), Finite::No),
                    "{wrong} at {at}"
                );
            }
        }
    }

    /// Bounds that leave no number, or that exclude none, are not a format. Neither is any count of
    /// words but two.
    #[test]
    fn its_words() {
        for good in [[118, 129], [0, 254], [1, 255], [7, 7]] {
            assert!(U8Within::check(&good), "{good:?}");
        }
        let wrong: [&[u64]; 6] = [&[0, 255], &[9, 8], &[1, 256], &[118], &[], &[118, 129, 0]];
        for w in wrong {
            assert!(!U8Within::check(w), "{w:?}");
        }
        assert!(matches!(
            U8Within::all_finite(&[1, 256], &[1]),
            Finite::Unsupported
        ));
    }

    #[test]
    fn its_largest_number_is_the_upper_bound() {
        let NumberFormat::Float { bits, largest } = U8Within::format_exec(&SCALES) else {
            panic!("a format with bounds")
        };
        assert_eq!(
            (bits, largest.num, largest.den, largest.exp2),
            (8, 129, 1, 0)
        );
    }
}
