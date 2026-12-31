//! Latent attention on a case worked by hand, with the mistakes a kernel or a graph could make:
//! each gives numbers the judge refuses, or a test says why the case cannot see it. Then the served
//! sizes with made-up numbers.
use super::super::tests::wrong_oracle_refused;
use crate::judge::stored::Elem;
use crate::judge::{judge_by, Observed};
use super::*;

const ID: &str = "coral/mla-attend-latent";

/// Owned operands, to change one of them.
#[derive(Clone)]
struct Case {
    op: LatentAttention,
    qn: Vec<f64>,
    qr: Vec<f64>,
    weight: Vec<f64>,
    latents: Vec<Vec<f64>>,
    keys: Vec<Vec<f64>>,
}

impl Case {
    fn run(&self) -> Result<Value, String> {
        let latents: Vec<&[f64]> = self.latents.iter().map(|x| &x[..]).collect();
        let keys: Vec<&[f64]> = self.keys.iter().map(|x| &x[..]).collect();
        let x = LatentOperands {
            qn: &self.qn,
            qr: &self.qr,
            weight: &self.weight,
            latents: &latents,
            keys: &keys,
        };
        attend_latent(&self.op, &x)
    }

    fn value(&self) -> Value {
        self.run().expect("a well-formed case")
    }

    /// The case after `change`.
    fn but(&self, change: impl FnOnce(&mut Case)) -> Case {
        let mut c = self.clone();
        change(&mut c);
        c
    }

    /// The case with its scores multiplied by `by` (through the gain, whose square they carry).
    fn scores_times(&self, by: f64) -> Case {
        self.but(|c| {
            let gain = c.op.gain_num as f64 / c.op.gain_den as f64 * by.sqrt();
            (c.op.gain_num, c.op.gain_den) = ((gain * 2f64.powi(50)).round() as u64, 1 << 50);
        })
    }

    /// The case with the key rows of every head's weight read by columns.
    fn key_by_columns(&self) -> Case {
        let (made, latent, nope) = (self.op.nope + self.op.value, self.op.latent, self.op.nope);
        self.but(|c| {
            for h in 0..self.op.heads {
                let at = h * made * latent;
                for i in 0..nope * latent {
                    c.weight[at + i] = self.weight[at + i / latent + i % latent * nope];
                }
            }
        })
    }

    /// The case with the latents turned by their place, as queries and keys are.
    fn latents_turned(&self) -> Case {
        let mut place = 0;
        self.but(|c| {
            for x in c
                .latents
                .iter_mut()
                .flat_map(|m| m.chunks_mut(self.op.latent))
            {
                turn(x, place as f64);
                place += 1;
            }
        })
    }
}

/// `x` turned to `position`, each entry paired with the one half a row further.
fn turn(x: &mut [f64], position: f64) {
    let half = x.len() / 2;
    for i in 0..half {
        let (s, c) = (position * 10_000f64.powf(-(i as f64) / half as f64)).sin_cos();
        (x[i], x[i + half]) = (x[i] * c - x[i + half] * s, x[i] * s + x[i + half] * c);
    }
}

/// One head; nope, rope, latent and value 2; gain 1; two steps of one place. The second key is
/// `(1, 0)`, so its score is 1.
fn by_hand() -> Case {
    Case {
        op: LatentAttention {
            places: 1,
            heads: 1,
            nope: 2,
            rope: 2,
            latent: 2,
            value: 2,
            gain_num: 1,
            gain_den: 1,
        },
        qn: vec![2.0, 0.0],
        qr: vec![0.0; 2],
        weight: [[0.0, 1.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]].concat(),
        latents: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        keys: vec![vec![0.0; 2]; 2],
    }
}

fn close(got: &Value, want: &[f64], by: f64) {
    assert_eq!(got.values.len(), want.len());
    assert!(
        got.values
            .iter()
            .zip(want)
            .all(|(g, w)| (g - w).abs() <= by),
        "{:?} vs {want:?}",
        got.values
    );
}

/// The hand case: the shares of a score of 0 and of 1.
#[test]
fn the_hand_case_gives_the_two_shares() {
    let v = by_hand().value();
    let e = 1f64.exp();
    close(&v, &[1.0 / (1.0 + e), e / (1.0 + e)], 1e-15);
    close(&v, &[0.2689, 0.7311], 1e-4);
    assert!(
        v.bounds.iter().all(|b| *b > 0.0 && *b < 1e-12),
        "{:?}",
        v.bounds
    );
}

/// The planted mistakes of the hand case, each at its own numbers and refused.
#[test]
fn the_mistakes_of_the_hand_case_are_refused() {
    let (good, right) = (by_hand(), by_hand().value());
    let root_of_nope = good.scores_times(2f64.sqrt()).value();
    close(&root_of_nope, &[0.1956, 0.8044], 1e-4);
    let turned = good.latents_turned().value();
    close(&turned, &[-0.1636, 0.3414], 1e-4);
    let transposed = good.key_by_columns().value();
    close(&transposed, &[0.5, 0.5], 1e-15);
    // A step reads another page, or its own latent is not there yet.
    let stale = good.but(|c| c.latents[1] = vec![0.0, 0.0]).value();
    for wrong in [&root_of_nope, &turned, &transposed, &stale] {
        wrong_oracle_refused(ID, &right, wrong);
    }
}

/// What hides a mistake, so a case for a kernel must not be of these forms.
#[test]
fn what_hides_a_mistake() {
    let good = by_hand();
    // The scale is not seen with one key, or with equal scores.
    let one = good.but(|c| {
        c.latents.truncate(1);
        c.keys.truncate(1);
    });
    assert_eq!(one.value().values, one.scores_times(3.0).value().values);
    assert_eq!(
        one.value().values,
        vec![1.0, 0.0],
        "one key gives its value"
    );
    let zero_query = good.but(|c| c.qn = vec![0.0; 2]);
    assert_eq!(
        zero_query.value().values,
        zero_query.scores_times(3.0).value().values
    );
    assert_eq!(
        zero_query.value().values,
        vec![0.5, 0.5],
        "a zero query gives the mean of the values"
    );
    // Turning the latents is not seen at place 0.
    assert_eq!(one.value().values, one.latents_turned().value().values);
    // Reading the weight by columns is not seen when its key rows are symmetric.
    let symmetric = good.but(|c| c.weight[..4].copy_from_slice(&[0.0, 1.0, 1.0, 0.0]));
    assert_eq!(
        symmetric.value().values,
        symmetric.key_by_columns().value().values
    );
    // Two steps' latents exchanged are not seen where the steps' keys are equal: a head sums over
    // its steps.
    assert_eq!(
        good.value().values,
        good.but(|c| c.latents.swap(0, 1)).value().values
    );
    // The root of latent + rope is the right one here, since nope equals latent; the served sizes
    // tell them apart.
    assert_eq!(good.op.nope, good.op.latent);
}

/// A step of two places in one member: each query sees the places up to its own, and the second
/// gets what two steps of one place give it.
#[test]
fn a_query_sees_the_places_up_to_its_own() {
    let both = by_hand().but(|c| {
        c.op.places = 2;
        c.qn = vec![2.0, 0.0, 2.0, 0.0];
        c.qr = vec![0.0; 4];
        c.latents = vec![c.latents.concat()];
        c.keys = vec![c.keys.concat()];
    });
    let (v, last) = (both.value(), by_hand().value());
    assert_eq!(
        v.values[..2],
        [1.0, 0.0],
        "the first place sees its own latent alone"
    );
    assert_eq!(v.values[2..], last.values[..]);
    let unmasked = Value::of(
        [&last.values[..], &last.values[..]].concat(),
        v.bounds.clone(),
    );
    wrong_oracle_refused(ID, &v, &unmasked);
}

/// Scores near the largest a stored value allows do not overflow, and a zero latent gives a zero
/// value.
#[test]
fn large_scores_and_zero_latents() {
    let large = by_hand().but(|c| c.qn = vec![2f64.powi(120), 0.0]);
    assert_eq!(
        large.value().values,
        vec![0.0, 1.0],
        "the larger score takes all"
    );
    let zero = by_hand().but(|c| c.latents = vec![vec![0.0; 2]; 2]);
    assert_eq!(zero.value().values, vec![0.0; 2]);
}

/// **Equal cells give an exact mean, however large the scores are**: numbers of 2^14 make scores
/// near 2^50, whose own rounding is more than 1/16; the cell that is a unit in the last place
/// smaller has no weight.
#[test]
fn equal_cells_have_equal_weights_at_any_size() {
    let big = 2f64.powi(14);
    let c = served().but(|c| {
        c.qn.fill(big);
        c.qr.fill(big);
        c.weight.fill(big);
        c.latents = vec![vec![big; 512]; 3];
        c.keys = vec![vec![big; 64]; 3];
        c.latents[1].fill(big * (1.0 - 2f64.powi(-8)));
    });
    let v = c.value();
    let want = 512.0 * big * big;
    assert!(v.values.iter().all(|x| *x == want), "{:?}", &v.values[..2]);
    assert!(
        v.bounds.iter().all(|b| *b < 1e-9 * want),
        "{:?}",
        &v.bounds[..2]
    );
}

#[test]
fn malformed_operands_are_refused() {
    let good = by_hand();
    let refused = |what: &str, why: &str, change: &dyn Fn(&mut Case)| {
        let e = good.but(change).run().expect_err(what);
        assert!(e.contains(why), "{what}: {e}");
    };
    refused("a query too long", "queries without position", &|c| {
        c.qn.push(0.0)
    });
    refused("a query too short", "queries with position", &|c| {
        c.qr.truncate(1)
    });
    refused("a weight without its value rows", "weight", &|c| {
        c.weight.truncate(4)
    });
    refused("a latent too long", "member of latents", &|c| {
        c.latents[1].push(0.0)
    });
    refused("a key too short", "member of keys", &|c| {
        c.keys[0].truncate(1)
    });
    refused(
        "fewer keys than latents",
        "2 members of latents, 1 of keys",
        &|c| c.keys.truncate(1),
    );
    refused("no member", "0 members", &|c| {
        (c.latents, c.keys) = (Vec::new(), Vec::new())
    });
    refused("no gain", "a word is 0", &|c| c.op.gain_num = 0);
    refused("a gain over nothing", "a word is 0", &|c| c.op.gain_den = 0);
    refused("an infinite latent", "not finite", &|c| {
        c.latents[0][0] = f64::INFINITY
    });
    refused("a NaN in a key that gets no weight", "not finite", &|c| {
        c.keys[0][1] = f64::NAN
    });
}

/// `n` numbers of about normal spread, each of 8 significant bits as a bf16's.
fn made_up(seed: &mut u64, n: usize, scale: f64) -> Vec<f64> {
    let mut unit = || {
        *seed = seed
            .wrapping_mul(0x5851_F42D_4C95_7F2D)
            .wrapping_add(0x1405_7B7E_F767_814F);
        (*seed >> 33) as f64 / 2f64.powi(31)
    };
    (0..n)
        .map(|_| {
            let x = ((0..12).map(|_| unit()).sum::<f64>() - 6.0) * scale;
            Elem::Bf16.round(x)
        })
        .collect()
}

/// DeepSeek-V2-Lite's head sizes and gain, with two of its heads and eight steps.
fn served() -> Case {
    let op = LatentAttention {
        places: 1,
        heads: 2,
        nope: 128,
        rope: 64,
        latent: 512,
        value: 128,
        gain_num: 1_419_538_855_528_081,
        gain_den: 1 << 50,
    };
    let g = &mut 7;
    Case {
        op,
        qn: made_up(g, 2 * 128, 1.0),
        qr: made_up(g, 2 * 64, 1.0),
        weight: made_up(g, 2 * 256 * 512, 1.0 / 512f64.sqrt()),
        latents: (0..8).map(|_| made_up(g, 512, 1.0)).collect(),
        keys: (0..8).map(|_| made_up(g, 64, 1.0)).collect(),
    }
}

/// **The authors' order gives the same numbers**: every head's key and value of each latent first,
/// then the attention over them. Computed apart from the reference, it agrees within the
/// reference's bound.
#[test]
fn the_authors_order_agrees() {
    let c = served();
    let (op, v) = (c.op, c.value());
    let made = op.nope + op.value;
    let gain = op.gain_num as f64 / op.gain_den as f64;
    let times = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let sizes = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x * y).abs()).sum::<f64>();
    for h in 0..op.heads {
        let row = |i: usize| &c.weight[(h * made + i) * op.latent..][..op.latent];
        let of: Vec<Vec<f64>> = c
            .latents
            .iter()
            .map(|x| (0..made).map(|i| times(row(i), x)).collect())
            .collect();
        let score = |(kv, k): (&Vec<f64>, &Vec<f64>)| {
            let kept = times(&c.qn[h * op.nope..][..op.nope], &kv[..op.nope]);
            (kept + times(&c.qr[h * op.rope..][..op.rope], k)) * gain * gain / 192f64.sqrt()
        };
        let weights: Vec<f64> = of.iter().zip(&c.keys).map(|x| score(x).exp()).collect();
        let sum: f64 = weights.iter().sum();
        for e in 0..op.value {
            let out: f64 = weights
                .iter()
                .zip(&of)
                .map(|(w, kv)| w / sum * kv[op.nope + e])
                .sum();
            let at = h * op.value + e;
            assert!(
                (out - v.values[at]).abs() <= 2.0 * v.bounds[at],
                "{out} vs {} +- {}",
                v.values[at],
                v.bounds[at]
            );
            // Beside it what the rule adds, by its plain statement: five 256ths of the size. Never
            // more than that, and hardly less.
            let size: f64 = weights
                .iter()
                .zip(&c.latents)
                .map(|(w, x)| w / sum * sizes(row(op.nope + e), x))
                .sum();
            let want = size * 5.0 / 256.0;
            assert!(
                v.also[at] <= want && v.also[at] >= want * (1.0 - 1e-6),
                "{at}: {} of {want}",
                v.also[at]
            );
        }
    }
}

/// **The judge allows a unit and what stands beside the value, and no more**: a result a little
/// nearer than that passes and one a little further is refused, on either side.
#[test]
fn the_judge_takes_the_allowance_and_no_more() {
    let v = served().value();
    let rel = crate::judge::ops::entry(ID)
        .expect("a judged op")
        .rule
        .at(Elem::F32)
        .expect("a floating format");
    let judged = |by: f64| {
        let got: Vec<u8> = v
            .values
            .iter()
            .zip(&v.also)
            .flat_map(|(x, a)| Elem::F32.encode(x + by * (Elem::F32.ulp(x.abs()) + a)))
            .collect();
        let all = Observed::Values {
            got: &got,
            exact: &v.values,
            bounds: &v.bounds,
            also: &v.also,
            other: &[],
            row: 0,
            claimed: None,
        };
        judge_by(rel, &all).admissible
    };
    for side in [1.0, -1.0] {
        assert!(judged(0.99 * side) && !judged(1.01 * side), "{side}");
    }
}

/// At the served sizes the reference is far closer than the judge needs, and each structural
/// mistake is refused.
#[test]
fn the_mistakes_at_the_served_sizes_are_refused() {
    let good = served();
    let right = good.value();
    let swapped_parts = good.but(|c| {
        // The part with position on the first half of the head instead of behind it.
        for h in 0..2 {
            let q = [&good.qr[h * 64..][..64], &good.qn[h * 128..][..128]].concat();
            c.qn[h * 128..][..128].copy_from_slice(&q[..128]);
            c.qr[h * 64..][..64].copy_from_slice(&q[128..]);
        }
    });
    let values_first = good.but(|c| {
        for h in c.weight.chunks_mut(256 * 512) {
            h.rotate_left(128 * 512);
        }
    });
    let heads_swapped = good.but(|c| c.weight.rotate_left(256 * 512));
    let wrong = [
        (
            "the root of latent + rope",
            good.scores_times((192f64 / 576.0).sqrt()),
        ),
        (
            "the root of nope",
            good.scores_times((192f64 / 128.0).sqrt()),
        ),
        (
            "no gain",
            good.but(|c| (c.op.gain_num, c.op.gain_den) = (1, 1)),
        ),
        (
            "the gain once",
            good.scores_times(2f64.powi(50) / 1_419_538_855_528_081.0),
        ),
        ("the latents turned", good.latents_turned()),
        ("the key rows by columns", good.key_by_columns()),
        ("the values' rows before the keys'", values_first),
        ("the other head's rows", heads_swapped),
        ("the part with position on the wrong half", swapped_parts),
        (
            "a page of another request",
            good.but(|c| c.latents[3] = c.latents[4].iter().map(|x| -x).collect()),
        ),
        (
            "two steps' latents exchanged",
            good.but(|c| c.latents.swap(3, 4)),
        ),
        ("no part with position", good.but(|c| c.qr = vec![0.0; 128])),
    ];
    for (what, case) in wrong {
        println!("{what}");
        let v = case.value();
        assert!(
            v.values != right.values,
            "{what}: the plant changed nothing"
        );
        wrong_oracle_refused(ID, &right, &v);
    }
}
