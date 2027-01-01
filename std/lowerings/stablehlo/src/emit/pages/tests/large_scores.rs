//! The attention where scores are large and near each other.
use super::*;
use crate::tests::near::{BF16, F32_, FUNCTION};

/// Numbers a head of Llama 3.1 8B.
const HEAD: usize = 128;

/// Queries, keys and values whose scores are about `greatest`: four query heads over one key head,
/// one request of 7 positions, the last two of them this step's.
struct LargeScores {
    q: Vec<f64>,
    /// By position.
    keys: Vec<Vec<f64>>,
    values: Vec<Vec<f64>>,
}

/// How many of the 7 positions the first of the two rows sees; the other one sees one more.
const FIRST_SEES: usize = 6;

/// The dot product and the sum of its products' sizes. Every product is exact in f64, and so is
/// their sum: bf16 numbers of these sizes are multiples of `2^-8`.
fn dot(q: &[f64], k: &[f64]) -> (f64, f64) {
    let products = || q.iter().zip(k).map(|(a, b)| a * b);
    (products().sum(), products().map(f64::abs).sum())
}

impl LargeScores {
    /// `middle`: the size of most numbers of a query and of a key, in steps of a quarter as bf16
    /// has them from 32 to 64. `greatest`: about what each query head's greatest score has to be.
    /// The numbers at one place have the same sign in all of them, so all products are positive: no
    /// other keys have so large a score with a smaller sum of sizes, on which the limit rests.
    ///
    /// Where `uneven`, every eighth number is a small one of 8 digits of its own, and the sums are
    /// rounded in f32. Else every product is a multiple of 1 / 16 and every partial sum is below
    /// `2^19`, so that f32 has all of them exactly.
    fn new(middle: f64, greatest: [f64; 4], uneven: bool) -> Self {
        let hash = |seed: usize, e: usize| {
            let h = ((e * 193 + seed * 6151 + 11) as u32).wrapping_mul(2_654_435_761) >> 12;
            h as usize
        };
        let is_small = |e: usize| uneven && e % 8 == 7;
        let number = |seed: usize, e: usize, middle: f64| {
            let h = hash(seed, e);
            let size = if is_small(e) {
                (128 + h % 128) as f64 / 128.0 * [0.5, 1.0, 2.0][h / 128 % 3]
            } else {
                middle + (h % 17) as f64 / 4.0 - 2.0
            };
            if hash(99, e) % 2 == 0 {
                size
            } else {
                -size
            }
        };
        let row = |seed: usize, middle: f64| -> Vec<f64> {
            (0..HEAD).map(|e| number(seed, e, middle)).collect()
        };
        // `x` with the number at `e` larger by `by` in size.
        let changed = |x: &[f64], e: usize, by: f64| {
            let mut x = x.to_vec();
            x[e] += by * x[e].signum();
            x
        };
        let first = row(50, middle);
        let root = (HEAD as f64).sqrt();
        let mut q = vec![];
        for (h, target) in greatest
            .into_iter()
            .enumerate()
            .chain(greatest.into_iter().enumerate())
        {
            let mut own = row(h + 4 * (q.len() / (4 * HEAD)), middle);
            // A quarter more or less at one place after the other moves the score by about 1.
            for e in (0..HEAD).cycle().filter(|e| !is_small(*e)) {
                let off = target - dot(&own, &first).0 / root;
                if off.abs() < 0.7 {
                    break;
                }
                own = changed(&own, e, 0.25 * off.signum());
            }
            q.extend(own);
        }
        // Four keys whose scores lie within 2 of each other, and three far below them.
        let far = |seed: usize| row(seed, middle - 8.0);
        let keys = vec![
            far(60),
            first.clone(),
            far(61),
            changed(&first, 0, -0.25),
            changed(&changed(&first, 1, 0.25), 2, -0.25),
            far(62),
            changed(&changed(&first, 3, -0.25), 4, 0.25),
        ];
        let values = (0..7).map(|j| (0..HEAD).map(|e| small(21, j * HEAD + e)).collect());
        LargeScores {
            q,
            keys,
            values: values.collect(),
        }
    }

    /// What `coral/attention` gives, and how far the program's numbers may be from it. The last one
    /// is the largest limit, as a part of the larger of 1 and the number's size.
    ///
    /// **The limit.** With `u = 2^-24`, half a step of f32:
    /// - A product of two bf16 numbers has 16 digits and is exact. Their sum of 128 is rounded 127
    ///   times at the most, in whatever order: by `127 u` of the sum of the products' sizes, which
    ///   is the sum itself here. Over the root of 128 that is 0.12 for a score of 16,000 and 0.25
    ///   for one of 33,000. Where the numbers are even the sum is exact and this is 0.
    /// - The root and the quotient round the score by `2 u` more, 0.004 at 33,000.
    /// - The greatest score is taken off every score, whatever number it is: one factor for all
    ///   weights, which their sum takes away again. So its own error counts for nothing, and each
    ///   weight is off by the factor `exp(e)` with its own score's error `e`; the difference, near
    ///   0, and the exponential add `u` of it and [`FUNCTION`].
    /// - Two weights may so move against each other by `exp(2 e)`. How far the mean of the values
    ///   moves at the most, with each weight off by its factor either way, [`moved`] says; that is
    ///   no estimate but the largest.
    /// - Each weight is rounded to bf16, by [`BF16`] of itself, wherever it lies: a weight near the
    ///   middle of two bf16 numbers may go to either, and both are within that. The products with
    ///   the values are summed in f32.
    /// - The result is rounded to bf16.
    fn attended(&self, uneven: bool) -> (Vec<f64>, f64) {
        let (root, mut out, mut limit) = ((HEAD as f64).sqrt(), vec![], 0.0_f64);
        for (h, q) in self.q.chunks(HEAD).enumerate() {
            let sees = FIRST_SEES + h / 4;
            let scores: Vec<(f64, f64)> = (self.keys[..sees].iter())
                .map(|k| {
                    let (sum, sizes) = dot(q, k);
                    let of_sum = if uneven { 127.0 * F32_ * sizes } else { 0.0 };
                    (sum / root, (of_sum + 3.0 * F32_ * sum) / root)
                })
                .collect();
            let most = scores.iter().map(|s| s.0).fold(f64::MIN, f64::max);
            let near = scores.iter().filter(|s| most - s.0 < 2.0).count();
            assert_eq!(near, sees - 3, "{scores:?}");
            let weights: Vec<f64> = scores.iter().map(|s| (s.0 - most).exp()).collect();
            let all: f64 = weights.iter().sum();
            let weights: Vec<f64> = weights.iter().map(|w| w / all).collect();
            let off: Vec<f64> = scores
                .iter()
                .map(|s| s.1 + (most - s.0) * F32_ + FUNCTION)
                .collect();
            let widest = off[1];
            let mut own = 0.0_f64;
            for e in 0..HEAD {
                let values: Vec<f64> = self.values[..sees].iter().map(|v| v[e]).collect();
                let sizes: Vec<f64> = values.iter().map(|v| v.abs()).collect();
                let mean = |x: &[f64]| weights.iter().zip(x).map(|(w, x)| w * x).sum::<f64>();
                let exact = mean(&values);
                let most = mean(&sizes) + moved(&weights, &sizes, &off);
                let rounded = most * (BF16 + (sees + 3) as f64 * F32_);
                let by = moved(&weights, &values, &off) + rounded;
                let by = by + BF16 * (exact.abs() + by);
                own = own.max(by / exact.abs().max(1.0));
                out.push(exact);
            }
            println!("row {}, head {}: greatest score {most:.2}, bf16 has {} next to it; {near} within 2 of it, weights {:.4?}; a score is off by {widest:.4} at the most, a result by {own:.4}", h / 4, h % 4, near_bf16(most), weights);
            limit = limit.max(own);
        }
        (out, limit)
    }

    /// The case `name`, and its limit.
    fn case(&self, name: &str, uneven: bool) -> f64 {
        let bf16 = Element::Bf16;
        // Position `j` lies on page 2 and then on page 1; every other place of the pool is a NaN.
        let mut pool = vec![f64::from(0x7fc0); 3 * 4 * 2 * HEAD];
        for (j, (k, v)) in self.keys.iter().zip(&self.values).enumerate() {
            let at = ([2, 1][j / 4] * 4 + j % 4) * 2 * HEAD;
            for (e, x) in k.iter().chain(v).enumerate() {
                pool[at + e] = bits(bf16, *x);
            }
        }
        let head = HEAD as u64;
        let arrays = [
            array(kept(bf16), &[3, 4, 2, 1, head]),
            array(bf16, &[2, 4 * head]),
            array(Element::I32, &[1, 2]),
            array(Element::I32, &[1]),
            array(Element::I32, &[2]),
        ];
        let none = crate::calls::plain();
        let m = module(&arrays, false, |b| {
            let words = [1, 4, 1, head, 1, 0, 0, 0];
            Ok(vec![attend(b, &words, Val(1), OVER, &none)?.0])
        });
        let (out, limit) = self.attended(uneven);
        let given = [
            pool,
            self.q.clone(),
            vec![2.0, 1.0],
            vec![7.0],
            vec![0.0, 2.0],
        ];
        write_case(
            name,
            &m.expect("fits"),
            &given.map(|x| vec![x]),
            &[vec![out]],
            limit,
        );
        println!("{name}: limit {limit:.5}");
        limit
    }
}

/// The bf16 number next to `x`.
fn near_bf16(x: f64) -> f64 {
    let step = (x.log2().floor() - 7.0).exp2();
    (x / step).round_ties_even() * step
}

/// How far the mean of `x` by the weights `w` moves at the most, if each weight is off by its own
/// factor between `exp(-off)` and `exp(off)`. The farthest mean has every number above it weighed
/// most and every one below it least, or the other way round: from the mean on, each round weighs
/// them by the last one's result, which only goes on in its direction and ends after as many rounds
/// as there are numbers.
fn moved(w: &[f64], x: &[f64], off: &[f64]) -> f64 {
    let mean = |w: &[f64]| {
        let sum: f64 = w.iter().zip(x).map(|(w, x)| w * x).sum();
        sum / w.iter().sum::<f64>()
    };
    let from = mean(w);
    let mut most = 0.0_f64;
    for side in [1.0, -1.0] {
        let mut at = from;
        for _ in 0..=x.len() {
            let own =
                |((w, x), off): ((&f64, &f64), &f64)| w * (side * (x - at).signum() * off).exp();
            let weighed: Vec<f64> = w.iter().zip(x).zip(off).map(own).collect();
            at = mean(&weighed);
        }
        most = most.max((at - from).abs());
    }
    most
}

/// **Large scores.** Llama's queries and keys give scores of tens of thousands, whose differences
/// decide. Near 16,000 the numbers of bf16 lie 64 apart and near 33,000 256, and those of f32 0.001
/// and 0.004: so a program that had a score or the greatest one in bf16 on the way would be far off
/// or give no number. The greatest scores of the second set lie about 110 from a bf16 number, on
/// both sides, since the exponential of 88 and more is infinite in f32 and that of -104 and less
/// is 0.
#[test]
fn large_scores_leave_the_weights_right() {
    let (low, high) = (
        [15_980.0, 16_010.0, 16_000.0, 15_970.0],
        [32_880.0, 32_912.0, 32_900.0, 32_876.0],
    );
    for (name, middle, greatest, shift) in [
        ("16000", [37.5, 40.25], low, 0.0..=32.5),
        ("33000", [54.0, 57.5], high, 100.0..=128.0),
    ] {
        for g in greatest {
            let off = (g - near_bf16(g)).abs();
            assert!(shift.contains(&off), "{g}: {off} from a bf16 number");
        }
        for uneven in [false, true] {
            let numbers = if uneven { "uneven" } else { "even" };
            let middle = middle[usize::from(uneven)];
            let limit = LargeScores::new(middle, greatest, uneven)
                .case(&format!("attend-large-scores-{name}-{numbers}"), uneven);
            assert!(limit < 1.0, "{name}: a limit of {limit} says nothing");
        }
    }
}
