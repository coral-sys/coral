//! **A 64-bit integer between two bounds** ([`I64Within`]); one outside the bounds is no number. It
//! is [`U8Within`](crate::bounded::U8Within) for eight bytes. DeepSeek-V4 has a table that names
//! the experts of each token by their numbers: with this format, a table that names an expert that
//! does not exist is refused when the numbers of the file are read.
#[cfg(verus_keep_ghost)]
use crate::finite::{lemma_bad_cell, lemma_cell, lemma_part_cell};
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
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{decode_word, le_u32, le_u64, WordKind};
use vstd::prelude::*;

verus! {

/// `coral/i64-within`. Words: the least and the greatest integer that is a number, neither below 0.
pub struct I64Within;

/// The number that the eight bytes `c` are for the bounds `least` and `most`, both included: the
/// signed integer that the core reads in them, or no number.
// verus-lint: allow(no-new-open-spec): what stored bytes mean, which the proofs of its readers unfold
// verus-lint: allow(bytes): a number format says what stored bytes mean
pub open spec fn i64_within(least: nat, most: nat, c: Seq<u8>) -> Scalar {
    if c.len() == 8 && least <= decode_word(WordKind::I64, c) <= most {
        Scalar::Finite(decode_word(WordKind::I64, c) as real)
    } else {
        Scalar::NonFinite
    }
}

/// The four bytes of a 32-bit number, least significant first.
spec fn four_bytes(x: nat) -> Seq<u8> {
    let (a, b, c) = (x / 256, x / 65536, x / 16777216);
    seq![(x % 256) as u8, (a % 256) as u8, (b % 256) as u8, c as u8]
}

/// `four_bytes(x)` are read as `x`.
proof fn lemma_four(x: nat)
    requires
        x < 0x1_0000_0000,
    ensures
        four_bytes(x).len() == 4,
        le_u32(four_bytes(x)) == x,
{
    let (a, b, c) = (x / 256, x / 65536, x / 16777216);
    assert(b == a / 256 && c == b / 256 && c < 256);
    assert(x == 256 * a + x % 256 && a == 256 * b + a % 256 && b == 256 * c + b % 256);
}

/// Eight bytes are read as the number that their two halves of four bytes make together.
proof fn lemma_halves(lo: Seq<u8>, hi: Seq<u8>)
    requires
        lo.len() == 4,
        hi.len() == 4,
    ensures
        (lo + hi).len() == 8,
        le_u64(lo + hi) == le_u32(lo) + 4294967296 * le_u32(hi),
{
    assert((lo + hi).subrange(0, 4) =~= lo && (lo + hi).subrange(4, 8) =~= hi);
}

/// Eight bytes that are read as `x`.
proof fn lemma_some_bytes(x: nat) -> (b: Seq<u8>)
    requires
        x < 0x8000_0000_0000_0000,
    ensures
        b.len() == 8,
        decode_word(WordKind::I64, b) == x,
{
    let (lo, hi) = (x % 4294967296, x / 4294967296);
    assert(hi < 0x1_0000_0000 && x == lo + 4294967296 * hi);
    lemma_four(lo);
    lemma_four(hi);
    lemma_halves(four_bytes(lo), four_bytes(hi));
    four_bytes(lo) + four_bytes(hi)
}

/// Cell `k` of `bytes` holds a number between the bounds.
spec fn within_at(bytes: Seq<u8>, k: int, least: nat, most: nat) -> bool {
    i64_within(least, most, cell_at(bytes, 8, k)) is Finite
}

/// The eight bytes from `at` on, which are cell `k`, read as an unsigned number.
fn word_at(bytes: &[u8], at: usize, k: Ghost<int>, count: Ghost<int>) -> (v: u64)
    requires
        0 <= k@ < count@,
        bytes@.len() == 8 * count@,
        at == 8 * k@,
    ensures
        cell_at(bytes@, 8, k@).len() == 8,
        v == le_u64(cell_at(bytes@, 8, k@)),
{
    proof {
        lemma_cell(bytes@, 8, count@, k@);
        let c = cell_at(bytes@, 8, k@);
        let (lo, hi) = (c.subrange(0, 4), c.subrange(4, 8));
        assert(lo[0] == c[0] && lo[1] == c[1] && lo[2] == c[2] && lo[3] == c[3]);
        assert(hi[0] == c[4] && hi[1] == c[5] && hi[2] == c[6] && hi[3] == c[7]);
    }
    let lo = bytes[at] as u64 + 256 * bytes[at + 1] as u64 + 65536 * bytes[at + 2] as u64 + 16777216
        * bytes[at + 3] as u64;
    let hi = bytes[at + 4] as u64 + 256 * bytes[at + 5] as u64 + 65536 * bytes[at + 6] as u64
        + 16777216 * bytes[at + 7] as u64;
    lo + 4294967296 * hi
}

impl Named for I64Within {
    open spec fn id() -> Seq<char> {
        "coral/i64-within"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/i64-within"
    }
}

impl CodecSpec for I64Within {
    fn meaning_exec() -> [u8; 32] {
        [
            0x62,
            0x6f,
            0x50,
            0x6e,
            0xfe,
            0x62,
            0x15,
            0xf1,
            0x6b,
            0x26,
            0x9e,
            0x0f,
            0x1d,
            0x6a,
            0xa4,
            0xb4,
            0x83,
            0xda,
            0x8b,
            0xa7,
            0x2f,
            0x6a,
            0xab,
            0xe5,
            0x11,
            0xe3,
            0x91,
            0x02,
            0xf2,
            0xb1,
            0xb4,
            0x83,
        ]
    }

    /// Both bounds are below `2^63`, so a negative number is always outside them.
    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 2 && w[0] <= w[1] && w[1] < 0x8000_0000_0000_0000
    }

    /// The largest is the upper bound. Trust assumption `number-formats`.
    open spec fn format(w: Seq<nat>) -> NumberFormat {
        NumberFormat::Float {
            bits: 64,
            largest: RealData {
                num: if w.len() == 2 && w[1] < 0x8000_0000_0000_0000 {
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
        let num = if w.len() == 2 && w[1] < 0x8000_0000_0000_0000 {
            w[1] as i64
        } else {
            0
        };
        NumberFormat::Float { bits: 64, largest: RealData { num, den: 1, exp2: 0 } }
    }

    open spec fn cells(w: Seq<nat>) -> Seq<nat> {
        seq![8]
    }

    fn cells_exec(w: &[u64]) -> (c: Vec<u64>) {
        one_cell(8)
    }

    // verus-lint: allow(bytes): a number format says what stored bytes mean
    open spec fn decode(w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>) -> Scalar {
        if lane == 0 && cells.len() == 1 && w.len() == 2 {
            i64_within(w[0], w[1], cells[0])
        } else {
            Scalar::NonFinite
        }
    }

    proof fn lemma_word(w: Seq<nat>) {
    }

    proof fn lemma_float(w: Seq<nat>) -> (at: (Seq<Seq<u8>>, Seq<Seq<u8>>)) {
        // The two readings: -1 is no number, and the lower bound is one.
        let (half, least) = (seq![255u8, 255u8, 255u8, 255u8], lemma_some_bytes(w[0]));
        let minus = half + half;
        assert(le_u32(half) == 4294967295);
        lemma_halves(half, half);
        assert(decode_word(WordKind::I64, minus) == -1);
        let (bad, good) = (seq![minus], seq![least]);
        assert(bad[0] == minus && good[0] == least);
        assert(bad.map_values(|c: Seq<u8>| c.len()) =~= seq![8nat]);
        assert(good.map_values(|c: Seq<u8>| c.len()) =~= seq![8nat]);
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
        w.len() == 2 && w[0] <= w[1] && w[1] < 0x8000_0000_0000_0000
    }

    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    fn all_finite(w: &[u64], bytes: &[u8]) -> (r: Finite) {
        if w.len() != 2 || w[1] >= 0x8000_0000_0000_0000 {
            return Finite::Unsupported;
        }
        let (least, most) = (w[0], w[1]);
        let ghost read = |c: Seq<u8>| Self::decode(attr_words(w@), 0, seq![c]);
        assert forall|c: Seq<u8>| #[trigger]
            read(c) == i64_within(least as nat, most as nat, c) by {
            assert(seq![c][0] == c);
        }
        if bytes.len() % 8 != 0 {
            proof {
                lemma_part_cell(bytes@, 8, read);
            }
            return Finite::No;
        }
        let count = bytes.len() / 8;
        let mut ok = true;
        // The index of a cell that is no number, once one was found.
        let ghost mut bad: int = 0;
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                bytes@.len() == 8 * count,
                most < 0x8000_0000_0000_0000,
                ok ==> forall|k: int|
                    0 <= k < i ==> #[trigger] within_at(bytes@, k, least as nat, most as nat),
                !ok ==> 0 <= bad < i && !within_at(bytes@, bad, least as nat, most as nat),
            decreases count - i,
        {
            assert(bytes.len() == bytes@.len());
            // The cell read as an unsigned number: a negative one is `2^63` or more there, so it is
            // above the upper bound.
            let v = word_at(bytes, 8 * i, Ghost(i as int), Ghost(count as int));
            if v < least || v > most {
                ok = false;
                proof {
                    bad = i as int;
                }
            }
            i += 1;
        }
        if !ok {
            proof {
                lemma_bad_cell(bytes@, 8, count as int, read, bad);
            }
            return Finite::No;
        }
        proof {
            reveal(cells_finite);
            assert forall|e: int| 0 <= e < count implies read(
                #[trigger] cell_at(bytes@, 8, e),
            ) is Finite by {
                assert(within_at(bytes@, e, least as nat, most as nat));
            }
        }
        Finite::Yes
    }
}

/// What the format with the bounds 0 and 255 reads in eight bytes, given as two halves of four.
proof fn lemma_expert(a: Seq<u8>, b: Seq<u8>)
    requires
        a.len() == 4,
        b.len() == 4,
        0 <= le_u32(a),
        0 <= le_u32(b) < 0x1_0000_0000,
        le_u32(a) < 0x1_0000_0000,
    ensures
        I64Within::decode(seq![0nat, 255nat], 0, seq![a + b]) == if le_u32(b) == 0 && le_u32(a)
            <= 255 {
            Scalar::Finite(le_u32(a) as real)
        } else {
            Scalar::NonFinite
        },
{
    lemma_halves(a, b);
    assert(seq![a + b][0] == a + b);
}

/// What the format reads at the edges, with the bounds of 256 experts. The numbers are given by
/// their two halves: 0 and 255 are numbers; 256, -1 and 0 with its highest byte set to 1 are not,
/// and neither are four bytes.
proof fn lemma_word_bounds_at_their_edges()
    ensures
        I64Within::decode(
            seq![0nat, 255nat],
            0,
            seq![seq![0u8, 0u8, 0u8, 0u8] + seq![0u8, 0u8, 0u8, 0u8]],
        ) == Scalar::Finite(0real),
        I64Within::decode(
            seq![0nat, 255nat],
            0,
            seq![seq![255u8, 0u8, 0u8, 0u8] + seq![0u8, 0u8, 0u8, 0u8]],
        ) == Scalar::Finite(255real),
        I64Within::decode(
            seq![0nat, 255nat],
            0,
            seq![seq![0u8, 1u8, 0u8, 0u8] + seq![0u8, 0u8, 0u8, 0u8]],
        ) is NonFinite,
        I64Within::decode(
            seq![0nat, 255nat],
            0,
            seq![seq![255u8, 255u8, 255u8, 255u8] + seq![255u8, 255u8, 255u8, 255u8]],
        ) is NonFinite,
        I64Within::decode(
            seq![0nat, 255nat],
            0,
            seq![seq![0u8, 0u8, 0u8, 0u8] + seq![0u8, 0u8, 0u8, 1u8]],
        ) is NonFinite,
        I64Within::decode(seq![0nat, 255nat], 0, seq![seq![7u8, 0u8, 0u8, 0u8]]) is NonFinite,
{
    let (none, most, over, ones, high) = (
        seq![0u8, 0u8, 0u8, 0u8],
        seq![255u8, 0u8, 0u8, 0u8],
        seq![0u8, 1u8, 0u8, 0u8],
        seq![255u8, 255u8, 255u8, 255u8],
        seq![0u8, 0u8, 0u8, 1u8],
    );
    lemma_expert(none, none);
    lemma_expert(most, none);
    lemma_expert(over, none);
    lemma_expert(ones, ones);
    lemma_expert(none, high);
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{CodecSpec, Finite, I64Within, NumberFormat};

    /// The bounds of the numbers of 256 experts.
    const EXPERTS: [u64; 2] = [0, 255];

    fn table(ids: &[i64]) -> Vec<u8> {
        ids.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// **A number outside the bounds is found at any place**: 256, -1, `2^32`, and the least and
    /// the greatest of 64 bits. An incomplete number at the end is found too.
    #[test]
    fn a_number_outside_is_none() {
        let all: Vec<i64> = (0..=255).collect();
        assert!(matches!(
            I64Within::all_finite(&EXPERTS, &table(&all)),
            Finite::Yes
        ));
        assert!(matches!(I64Within::all_finite(&EXPERTS, &[]), Finite::Yes));
        for wrong in [256, -1, i64::MIN, i64::MAX, 1 << 32] {
            for at in [0, 100, 255] {
                let mut ids = all.clone();
                ids[at] = wrong;
                assert!(
                    matches!(I64Within::all_finite(&EXPERTS, &table(&ids)), Finite::No),
                    "{wrong} at {at}"
                );
            }
        }
        assert!(matches!(
            I64Within::all_finite(&EXPERTS, &table(&all)[..2047]),
            Finite::No
        ));
        assert!(matches!(
            I64Within::all_finite(&[7, 9], &table(&[7, 8, 9])),
            Finite::Yes
        ));
        assert!(matches!(
            I64Within::all_finite(&[7, 9], &table(&[7, 6, 9])),
            Finite::No
        ));
    }

    #[test]
    fn its_words() {
        let most = i64::MAX.unsigned_abs();
        for good in [[0, 255], [0, 0], [0, most], [most, most]] {
            assert!(I64Within::check(&good), "{good:?}");
        }
        let wrong: [&[u64]; 5] = [&[9, 8], &[0, most + 1], &[0], &[], &[0, 255, 0]];
        for w in wrong {
            assert!(!I64Within::check(w), "{w:?}");
        }
        assert!(matches!(
            I64Within::all_finite(&[0, most + 1], &[]),
            Finite::Unsupported
        ));
    }

    #[test]
    fn its_largest_number_is_the_upper_bound() {
        let NumberFormat::Float { bits, largest } = I64Within::format_exec(&EXPERTS) else {
            panic!("a format with bounds")
        };
        assert_eq!(
            (bits, largest.num, largest.den, largest.exp2),
            (64, 255, 1, 0)
        );
    }
}
