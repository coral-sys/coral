//! **The sampler's draw, in `f64`** ([`draw`]): the race
//! `std/kernels/mi210/kernels/gfx90a/src/sample.cuh` runs over the candidates. Token `j` draws word
//! `j mod 4` of the Philox4x32-10 block at counter `(j / 4, position low, position high, seeded)`
//! under key `(stream low, stream high)`, `V = (word + 1/2) 2^-32`, and the largest `(l_j - l_max)
//! / T - ln(-ln(1
//! - V))` wins, the lower index among equals.
//!
//! The op claims nothing about the draw, so the judge never reads this file, and a kernel's own
//! picks are never compared with it. It chooses a case's stream (a row where the token near the cut
//! wins if it is kept, `near_cut`), and it draws for the dry run's stand-ins. The controls of a dry
//! run are then planted into picks it drew. Of those only the mirror control asks that a pick
//! moves; the planted pick and the restored bytes are refused whatever was drawn, and a sampler has
//! no neighbour control (its contract reads nothing through an index word).
use super::sample::{f32_value, first_max, kept, SampleSettings, NO_PICK};

/// The words of a draw that the settings do not hold: the Philox stream, the seeded flag and the
/// position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrawWords {
    /// The stream's low and high halves (settings words 4 and 5): the key.
    pub key: [u32; 2],
    /// The seeded flag (settings word 6).
    pub seeded: u32,
    /// The position.
    pub position: u64,
}

/// Philox4x32-10 of counter `c` under key `k`.
#[must_use]
pub fn philox(mut c: [u32; 4], mut k: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let p0 = 0xD251_1F53_u64 * u64::from(c[0]);
        let p1 = 0xCD9E_8D57_u64 * u64::from(c[2]);
        c = [
            (p1 >> 32) as u32 ^ c[1] ^ k[0],
            p1 as u32,
            (p0 >> 32) as u32 ^ c[3] ^ k[1],
            p0 as u32,
        ];
        k = [
            k[0].wrapping_add(0x9E37_79B9),
            k[1].wrapping_add(0xBB67_AE85),
        ];
    }
    c
}

/// **The winner of the race** over the tokens of `row` that `keep` admits at temperature `t`, and
/// by how much it beats the next one (infinite for a single candidate); `None` when none is kept.
#[must_use]
pub fn winner(
    row: &[f64],
    t: f64,
    at: DrawWords,
    keep: &dyn Fn(usize) -> bool,
) -> Option<(usize, f64)> {
    let top = row[first_max(row)?];
    let mut best: Option<(usize, f64)> = None;
    let mut next = f64::NEG_INFINITY;
    for q in 0..row.len().div_ceil(4) {
        let mut words = None;
        for j in (4 * q..row.len().min(4 * q + 4)).filter(|&j| keep(j)) {
            let counter = [
                q as u32,
                at.position as u32,
                (at.position >> 32) as u32,
                at.seeded,
            ];
            let w = words.get_or_insert_with(|| philox(counter, at.key))[j % 4];
            let v = (f64::from(w) + 0.5) * 2f64.powi(-32);
            let score = (row[j] - top) / t - (-(-v).ln_1p()).ln();
            match best {
                Some((_, b)) if score <= b => next = next.max(score),
                _ => {
                    next = best.map_or(next, |(_, b)| b);
                    best = Some((j, score));
                }
            }
        }
    }
    best.map(|(j, b)| (j, b - next))
}

/// **The pick of a sampler with no rounding**: greedy and no-candidate rows as the op states them,
/// else the race over the tokens the cuts keep at band 0.
#[must_use]
pub fn draw(s: SampleSettings, row: &[f64], at: DrawWords) -> i64 {
    if s.greedy() {
        return first_max(row).map_or(NO_PICK, |m| m as i64);
    }
    if s.no_candidate() {
        return NO_PICK;
    }
    let kept = kept(s, row, 0.0);
    winner(row, f32_value(s.temperature), at, &|j| kept[j]).map_or(NO_PICK, |(j, _)| j as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The known answers of Random123's `kat_vectors` for philox4x32-10.
    #[test]
    fn philox_gives_its_published_answers() {
        assert_eq!(
            philox([0; 4], [0; 2]),
            [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
        );
        assert_eq!(
            philox([u32::MAX; 4], [u32::MAX; 2]),
            [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]
        );
        let pi = philox(
            [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344],
            [0xa409_3822, 0x299f_31d0],
        );
        assert_eq!(pi, [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1]);
    }

    /// Two tokens of weights 3/4 and 1/4 are drawn about that often over 4000 streams, and the
    /// margin is what the winner's removal shows: the other one is next.
    #[test]
    fn the_race_draws_by_weight() {
        let row = [0.0, (1.0f64 / 3.0).ln()];
        let mut second = 0;
        for k in 0..4000 {
            let at = DrawWords {
                key: [k, 0],
                seeded: 0,
                position: 9,
            };
            let (j, margin) = winner(&row, 1.0, at, &|_| true).expect("a pick");
            assert!(margin >= 0.0);
            assert_eq!(winner(&row, 1.0, at, &|t| t != j).map(|w| w.0), Some(1 - j));
            second += j;
        }
        assert!(
            (900..1100).contains(&second),
            "{second} of 4000 at weight 1/4"
        );
    }
}
