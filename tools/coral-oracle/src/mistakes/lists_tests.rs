//! Every listed mistake is one: over small ordinary operands it gives another output than the
//! operator. And the right output, asked in the same way, is the operator's.
use super::*;
use crate::oracle::race::{draw, DrawWords};
use crate::oracle::sample::SampleSettings;
use crate::oracle::{node, Op, Term};

/// The operands of each item, as tensors.
type Case = Vec<Vec<Vec<f64>>>;

/// The names of the mistakes of `list` that give the output `right` gives at every item of `case`.
fn unseen(
    list: &[Mistake],
    words: &[u64],
    case: &Case,
    right: impl Fn(&[Members<'_>]) -> Vec<f64>,
) -> Vec<&'static str> {
    let tensor = |x| {
        Members(vec![Term {
            values: x,
            bounds: &[],
        }])
    };
    let all: Vec<Operands<'_>> = case
        .iter()
        .map(|i| Operands(i.iter().map(|x| tensor(x)).collect()))
        .collect();
    let numbers: Vec<usize> = (0..all.len()).collect();
    let rights: Vec<Vec<f64>> = all.iter().map(|own| right(&own.0)).collect();
    let same = |m: &&Mistake| {
        let at = |i: usize| {
            let right = &rights[i];
            let items = Items::new(&all, &numbers, i, right).expect("an item");
            let Ok(wrong) = (m.wrong)(words, &items) else {
                return false;
            };
            assert_eq!(wrong.len(), right.len(), "{}", m.name);
            // A number that is none is a wrong output too.
            wrong
                .iter()
                .zip(right)
                .all(|(a, b)| (a - b).abs() <= 1e-9 * b.abs())
        };
        (0..all.len()).all(at)
    };
    list.iter().filter(same).map(|m| m.name).collect()
}

/// What `m` gives of the first item of `case`.
fn wrong_of(m: &Mistake, words: &[u64], case: &Case) -> Vec<f64> {
    let tensor = |x| {
        Members(vec![Term {
            values: x,
            bounds: &[],
        }])
    };
    let all: Vec<Operands<'_>> = case
        .iter()
        .map(|i| Operands(i.iter().map(|x| tensor(x)).collect()))
        .collect();
    let numbers: Vec<usize> = (0..all.len()).collect();
    (m.wrong)(words, &Items::new(&all, &numbers, 0, &[]).expect("an item")).expect("a wrong value")
}

/// The list and what the table asks beside it.
fn every(list: &[Mistake], more: &[Mistake]) -> Vec<Mistake> {
    let all = [list, more].concat();
    let mut names: Vec<_> = all.iter().map(|m| m.name).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), all.len(), "a name stands once");
    all
}

/// `n` numbers from -2 to 2, no two rows alike.
fn plain(n: usize, seed: usize) -> Vec<f64> {
    (0..n)
        .map(|i| ((i * 37 + seed * 101 + 5) % 97) as f64 / 24.0 - 2.0)
        .collect()
}

/// [`unseen`] beside the oracle's own value of `id`.
fn of_the_oracle(list: &[Mistake], id: &str, words: &[u64], case: &Case) -> Vec<&'static str> {
    let (op, _) = Op::from_attributes(id, words).expect("the words");
    unseen(list, words, case, |own| {
        node(&op, own).expect("a value").values
    })
}

#[test]
fn each_mistake_of_a_rotation_shows() {
    let words = [1, 2, 8, 0];
    let case = |rows| {
        (0..rows)
            .map(|r| vec![plain(16, r), plain(8, 7 + r), plain(8, 20 + r)])
            .collect()
    };
    assert_eq!(
        of_the_oracle(
            &every(rotate::MISTAKES, rotate::MORE),
            "coral/rotate",
            &words,
            &case(2)
        ),
        [""; 0]
    );
    assert_eq!(
        of_the_oracle(
            &every(rotate::MISTAKES, rotate::MORE),
            "coral/rotate",
            &words,
            &case(1)
        ),
        [""; 0],
        "one row asks for no other"
    );
    // What hides them: one angle for every row.
    let mut alike: Case = case(2);
    alike[1][1..].clone_from_slice(&case(1)[0][1..]);
    let hidden = ["next-rows-angles", "angles-of-the-pairs-first-row"];
    assert_eq!(
        of_the_oracle(
            &every(rotate::MISTAKES, rotate::MORE),
            "coral/rotate",
            &words,
            &alike
        ),
        hidden
    );
}

#[test]
fn each_mistake_of_a_sum_shows() {
    let case = (0..2)
        .map(|r| vec![plain(8, r), plain(8, 30 + r)])
        .collect();
    assert_eq!(
        of_the_oracle(add::MISTAKES, "coral/add", &[8, 2, 0], &case),
        [""; 0]
    );
}

/// The turn of neighbouring pairs, two heads a row, and its angles.
#[test]
fn each_mistake_of_a_turn_of_pairs_shows() {
    let words = [1, 2, 8, 0];
    let case = (0..2)
        .map(|r| vec![plain(16, r), plain(4, 7 + r), plain(4, 20 + r)])
        .collect();
    assert_eq!(
        of_the_oracle(turn::PAIRS, "coral/rotate-pairs", &words, &case),
        [""; 0]
    );
    let case = (0..2)
        .map(|r| vec![vec![7919.0 + r as f64], vec![1.0, 0.5, 0.25, 0.125]])
        .collect();
    assert_eq!(
        of_the_oracle(turn::COSINES, "coral/turn-cos", &[1, 4, 1], &case),
        [""; 0]
    );
    assert_eq!(
        of_the_oracle(turn::SINES, "coral/turn-sin", &[1, 4, 1], &case),
        [""; 0]
    );
}

/// The best 3 of 8, and their weights, divided by their sum and times two.
#[test]
fn each_mistake_of_a_choice_and_of_its_weights_shows() {
    let logits = |r: usize| {
        (0..8)
            .map(|e| ((e * 5 + 3 * r) % 8) as f64 / 4.0)
            .collect::<Vec<_>>()
    };
    let case: Case = (0..2).map(|r| vec![logits(r)]).collect();
    let best = |r: usize| {
        crate::oracle::experts::best(&logits(r), 3)
            .expect("a choice")
            .values
    };
    assert_eq!(
        unseen(experts::CHOICE, &[8, 3, 0, 1, 1], &case, |own| {
            crate::oracle::experts::best(own[0].0[0].values, 3)
                .expect("a choice")
                .values
        }),
        [""; 0]
    );
    let case = (0..2).map(|r| vec![logits(r), best(r)]).collect();
    assert_eq!(
        of_the_oracle(
            experts::WEIGHTS,
            "coral/expert-weights",
            &[8, 3, 0, 1, 2, 1, 1],
            &case
        ),
        [""; 0]
    );
}

/// The product before the gate, where all experts take the one row, and the one after it, where
/// each takes its own; the weights in one tensor and in two.
#[test]
fn each_mistake_of_the_experts_product_shows() {
    for (own, parts) in [(0, 1), (1, 1), (0, 2), (1, 2)] {
        let words = [4, 2, 8, 6, own, 0, 4, parts, 0];
        let row = |r: usize| {
            let mut all = vec![
                plain(8 * if own == 1 { 2 } else { 1 }, r),
                vec![(3 + r) as f64 % 4.0, 1.0],
            ];
            all.extend(
                plain(4 * 6 * 8, 40)
                    .chunks(4 * 6 * 8 / parts as usize)
                    .map(<[f64]>::to_vec),
            );
            all
        };
        let case = vec![row(0), row(1)];
        assert_eq!(
            of_the_oracle(experts::PRODUCT, "coral/expert-product", &words, &case),
            [""; 0],
            "{words:?}"
        );
    }
}

#[test]
fn each_mistake_of_the_experts_sum_shows() {
    let case = (0..2)
        .map(|r| vec![plain(3, r), plain(3 * 8, 30 + r)])
        .collect();
    assert_eq!(
        of_the_oracle(experts::SUM, "coral/expert-sum", &[3, 8, 0], &case),
        [""; 0]
    );
}

/// A slice of each item's own rows; of a weight that every item shares the next item's is the same.
#[test]
fn each_mistake_of_a_slice_shows() {
    let words = [3, 8, 2, 6];
    let case = (0..2).map(|r| vec![plain(24, r)]).collect();
    assert_eq!(
        of_the_oracle(embed::SLICE, "coral/slice", &words, &case),
        [""; 0]
    );
    let shared = vec![vec![plain(24, 0)], vec![plain(24, 0)]];
    assert_eq!(
        of_the_oracle(embed::SLICE, "coral/slice", &words, &shared),
        ["next-items-row"]
    );
    // One element of the cut that differs is enough.
    let mut one_off = shared;
    one_off[1][0][8 + 2] += 1.0;
    assert_eq!(
        of_the_oracle(embed::SLICE, "coral/slice", &words, &one_off),
        [""; 0]
    );
}

#[test]
fn each_mistake_of_a_norm_shows() {
    let words = [1, 32, 1, 100_000, 0];
    let case = (0..2).map(|r| vec![plain(32, r), plain(32, 40)]).collect();
    let all = every(norm::MISTAKES, norm::MORE);
    assert_eq!(
        of_the_oracle(&all, "coral/rms-norm", &words, &case),
        [""; 0]
    );
    // Three rows an item, each normed by itself: a wrong one is what the row alone gives.
    let heads: Case = (0..2).map(|r| vec![plain(96, r), plain(32, 40)]).collect();
    assert_eq!(
        of_the_oracle(&all, "coral/rms-norm", &[3, 32, 1, 100_000, 0], &heads),
        [""; 0]
    );
    let alone = |row: usize| -> Case {
        heads
            .iter()
            .map(|item| vec![item[0][32 * row..32 * (row + 1)].to_vec(), item[1].clone()])
            .collect()
    };
    for m in &all {
        let by = |places: u64, case: &Case| wrong_of(m, &[places, 32, 1, 100_000, 0], case);
        let rows: Vec<f64> = (0..3).flat_map(|row| by(1, &alone(row))).collect();
        assert_eq!(by(3, &heads), rows, "{}", m.name);
    }
}

#[test]
fn each_mistake_of_a_gated_silu_shows() {
    let row = |r| {
        let mut gate = plain(14_336, r);
        // One past what an `f32` exponential holds, and one in the lower tail.
        (gate[7], gate[8]) = (100.0, -20.0);
        vec![gate, plain(14_336, 50 + r)]
    };
    let case = vec![row(0), row(1)];
    assert_eq!(
        of_the_oracle(
            &every(gated::MISTAKES, gated::MORE),
            "coral/gated-silu",
            &[14_336, 0],
            &case
        ),
        [""; 0]
    );
}

/// Two gates of three values each, so a gate read for the wrong value shows too.
#[test]
fn each_mistake_of_a_sigmoid_gate_shows() {
    let case = (0..2)
        .map(|r| vec![plain(2, r), plain(6, 50 + r)])
        .collect();
    assert_eq!(
        of_the_oracle(
            gated_sigmoid::MISTAKES,
            "coral/gated-sigmoid",
            &[2, 3, 0],
            &case
        ),
        [""; 0]
    );
}

#[test]
fn each_mistake_of_a_norm_by_one_and_the_weight_shows() {
    let words = [1, 32, 1, 1_000_000, 0];
    // Small rows: an epsilon of 1e-5 is none beside ordinary ones.
    let small = |r| plain(32, r).into_iter().map(|x| x / 1024.0).collect();
    let case = (0..2).map(|r| vec![small(r), plain(32, 40)]).collect();
    let all = every(norm_plus_one::MISTAKES, norm_plus_one::MORE);
    assert_eq!(
        of_the_oracle(&all, "coral/rms-norm-plus-one", &words, &case),
        [""; 0]
    );
}

#[test]
fn each_mistake_of_a_gated_gelu_shows() {
    let case = (0..2)
        .map(|r| vec![plain(32, r), plain(32, 50 + r)])
        .collect();
    assert_eq!(
        of_the_oracle(
            gated_gelu::MISTAKES,
            "coral/gated-gelu-tanh",
            &[32, 0],
            &case
        ),
        [""; 0]
    );
}

/// The scale of a row of 5,376 values is 73.5, which bf16 makes of their root.
#[test]
fn each_mistake_of_a_scale_shows() {
    let case = (0..2).map(|r| vec![plain(5376, r)]).collect();
    let all = every(scale::MISTAKES, scale::MORE);
    assert_eq!(
        of_the_oracle(&all, "coral/scale", &[5376, 147, 2, 0], &case),
        [""; 0]
    );
}

/// Each mistake of the sampler moves some pick of 600 rows, and without a mistake the picks are the
/// reference's.
#[test]
fn each_mistake_of_a_sampler_shows() {
    const VOCAB: usize = 1500;
    let bits = |x: f32| f64::from(x.to_bits());
    let settings = [
        [0.0, 0.0, bits(1.0), 0.0],
        // Three scores are equal and largest: a cut after two of them says which.
        [bits(0.5), 2.0, bits(1.0), 0.0],
        [bits(0.5), 0.0, bits(0.6), 0.0],
        [bits(0.5), 0.0, bits(1.0), bits(0.3)],
        // Top-k leaves 3.98 of the weight 4.85; 0.7 of the one ends after the third score, 0.7 of
        // the other after the fourth.
        [bits(0.5), 5.0, bits(0.7), bits(0.01)],
    ];
    let row = |r: usize| {
        // A few large scores, some of them equal, one near the end.
        let mut row = vec![-9.0; VOCAB];
        for (k, x) in [2.0, 2.0, 1.75, 1.5, 1.5, 1.5, 1.0, 2.0]
            .into_iter()
            .enumerate()
        {
            row[(k * 211 + r * 17) % 1000 + if k == 7 { 480 } else { 0 }] = x;
        }
        let mut words = settings[r % settings.len()].to_vec();
        words.extend([r as f64 + 1.0, 3.0, (r % 2) as f64]);
        vec![row, words, vec![40.0 + r as f64]]
    };
    let case: Case = (0..600).map(row).collect();
    let right = |own: &[Members<'_>]| {
        let (row, words) = (own[0].0[0].values, own[1].0[0].values);
        let at = DrawWords {
            key: [words[4] as u32, words[5] as u32],
            seeded: words[6] as u32,
            position: own[2].0[0].values[0] as u64,
        };
        vec![draw(
            SampleSettings::from_integers(words).expect("settings"),
            row,
            at,
        ) as f64]
    };
    assert_eq!(
        unseen(
            &every(sample::MISTAKES, sample::MORE),
            &[VOCAB as u64],
            &case,
            right
        ),
        [""; 0]
    );
    let none = [Mistake {
        name: "none",
        wrong: sample::no_mistake,
    }];
    assert_eq!(
        unseen(&none, &[VOCAB as u64], &case, right),
        ["none"],
        "the sampler here is the reference's"
    );
}

#[test]
fn a_list_is_short_and_a_name_stands_once_in_it() {
    for (id, list) in LISTS {
        let mut names: Vec<_> = list.iter().map(|m| m.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), list.len(), "{id}");
        assert!(
            (1..=8).contains(&names.len()),
            "{id}: {} mistakes",
            names.len()
        );
    }
}
