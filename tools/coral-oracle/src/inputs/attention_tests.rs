//! How far over the one rule each mistake lies in these rows: every listed one and every one that a
//! kernel's tiles allow, at the sizes of the served models.
use super::*;
use crate::inputs::{of, PortNumbers};
use crate::inputs::windows::tests::{
    a_prompt_is_given_once, held, members, prompt, stored, Over, Step, RIGHT,
};
use crate::judge::stored::Elem;
use crate::mistakes::{attend, attention_scaled, Items, Mistake, Operands, LISTS};
use crate::oracle::{node, par_map, Value};
use crate::policy::rule;

/// The models' attentions by their words: Llama 3.1 8B, Qwen3.6, half of it on one of two GPUs,
/// Gemma 3 27B, and the last behind a window, a short one here.
const MODELS: [(&str, &str, &[u64]); 5] = [
    ("llama", "coral/attention", &[1, 32, 8, 128, 1, 0, 0, 0]),
    ("qwen", "coral/attention", &[1, 16, 2, 256, 1, 0, 0, 0]),
    (
        "half of qwen",
        "coral/attention",
        &[1, 8, 1, 256, 1, 0, 0, 0],
    ),
    (
        "gemma",
        "coral/attention-scaled",
        &[1, 32, 16, 128, 1, 0, 0, 0, 168],
    ),
    (
        "gemma behind a window",
        "coral/attention-scaled",
        &[1, 32, 16, 128, 2, WINDOW as u64, 0, 0, 168],
    ),
];
const WINDOW: usize = 32;

/// The numbers of a member at each port.
fn widths(a: &Attention) -> [Option<usize>; 3] {
    [None, Some(a.kv_heads * a.dim), Some(a.kv_heads * a.dim)]
}

/// How far each mistake lies over the rule in the rows of `set`, rows of two requests with `keys`
/// keys each. Beside them the error of a right kernel that rounds each weight to bf16 before it
/// multiplies. `tiled`: with the mistakes that a kernel's tiles allow.
fn over(id: &str, words: &[u64], keys: usize, set: &Set, tiled: bool) -> Over {
    let (op, _) = Op::from_attributes(id, words).expect("the model's words");
    let Op::Attention(a) = op.clone() else {
        panic!("an attention")
    };
    let of: Vec<_> = (0..2).map(|row| stored(set, row, &widths(&a))).collect();
    let all: Vec<Operands<'_>> = of.iter().map(|x| Operands(members(x))).collect();
    let right: Vec<Value> = all
        .iter()
        .map(|x| node(&op, &x.0).expect("a value"))
        .collect();
    let units = f64::from(rule(id).expect("a row of the table").units);
    // The rule of an attention: its units, and what the oracle gives for its terms.
    let far = |at: usize, got: &[f64]| {
        let of = |(i, got): (usize, &f64)| {
            let x = right[at].values[i];
            (Elem::Bf16.round(*got) - x).abs()
                / (units * Elem::Bf16.ulp(x.abs()) + right[at].also[i])
        };
        got.iter().enumerate().map(of).fold(0.0, f64::max)
    };
    let own = LISTS.iter().find(|(of, _)| *of == id).expect("a list").1;
    let (more, off): (&[Mistake], &[Mistake]) = if words.len() == 9 {
        (attention_scaled::MORE, attention_scaled::A_SIXTEENTH_OFF)
    } else {
        (&[], &[])
    };
    // The tiles' mistakes of a scale are those of the root of the head's size.
    let lists: [(&str, &[Mistake]); 6] = [
        ("", own),
        ("", more),
        ("", off),
        ("@16", &attend::every::<16, { attend::UNIFIED }>()),
        ("@64", &attend::every::<64, { attend::UNIFIED }>()),
        ("@32", &attend::every::<32, 8>()),
    ];
    let mut out = Over::default();
    for (at, exact) in right.iter().enumerate() {
        let items = Items::new(&all, &[0, 1], at, &exact.values).expect("two items");
        for (tiles, list) in lists
            .into_iter()
            .filter(|(tiles, _)| tiled || tiles.is_empty())
        {
            // Where no key stands before the window, a window of another length is the right one.
            let asked: Vec<&Mistake> = list
                .iter()
                .filter(|m| !m.name.starts_with("window-") || keys > WINDOW)
                .collect();
            let one = |i: usize| {
                (asked[i].wrong)(words, &items)
                    .ok()
                    .map(|wrong| far(at, &wrong))
            };
            for (m, far) in asked
                .iter()
                .zip(par_map(asked.len(), keys * a.heads * a.dim, &one))
            {
                if let Some(far) = far {
                    out.take(&format!("{}{tiles}", m.name), far);
                }
            }
        }
        for h in 0..a.heads {
            let larger = |(i, x): (usize, &f64)| if i / a.dim == h { 1.05 * x } else { *x };
            let wrong: Vec<f64> = exact.values.iter().enumerate().map(larger).collect();
            out.take(&format!("head-{h}-a-twentieth-larger"), far(at, &wrong));
        }
        let by = attend::weighed(words, &items, &|scores| {
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            scores
                .iter()
                .map(|s| Elem::Bf16.round((s - top).exp()))
                .collect()
        });
        out.take(RIGHT, far(at, &by.expect("weighed")));
    }
    out
}

/// The two kinds of numbers show every mistake to the attention of `model`: two keys, a page and
/// one, a tile and one, some tiles, a long chat. `passes`: whether the orderly numbers alone let
/// some mistake pass at one of these lengths, and whether the random ones alone do. Behind a short
/// window the random ones do not: no key has little weight there.
fn both_kinds_show_every_mistake(model: &str, passes: [bool; 2]) {
    let (_, id, words) = MODELS
        .into_iter()
        .find(|(name, ..)| *name == model)
        .expect("a model");
    let (mut open, mut least) = (Vec::new(), [Over::default(), Over::default()]);
    for keys in [2, 17, 33, 70, 150, 700, 2000] {
        let sets = of(id, words, &Step(vec![(0, keys), (1, keys)])).expect("rows");
        let kinds = [0, 1].map(|kind| over(id, words, keys, &sets[kind], true));
        open.extend(held(
            &format!("{model} {keys}"),
            [ORDERLY, RANDOM],
            &kinds,
            &mut least,
        ));
    }
    for ((kind, least), passes) in ["orderly", "random"].iter().zip(&least).zip(passes) {
        for (name, (low, _)) in least
            .0
            .iter()
            .filter(|(name, _)| !name.contains('@') && !name.starts_with("head-"))
        {
            println!("least {model}, {kind} {name}: {low:.2}");
        }
        let some = least
            .0
            .iter()
            .any(|(name, (low, _))| name != RIGHT && *low <= 1.0);
        assert_eq!(some, passes, "{model}, {kind} numbers alone");
    }
    assert!(open.is_empty(), "{}", open.join("\n"));
}

/// An attention that works in 32 bits, and keeps the sum of a score or that of the weighted values
/// in 16 (f16) where the two say so: one row's result. A score's sum begins with the last number,
/// so that each smaller one is added to the large one.
fn in_fewer_bits(
    a: &Attention,
    of: &[Vec<Vec<f64>>],
    [scores_in_16, values_in_16]: [bool; 2],
) -> Vec<f32> {
    let half = |x: f32, is: bool| {
        if is && x.abs() >= 65_520.0 {
            f32::INFINITY.copysign(x)
        } else {
            x
        }
    };
    let (d, group) = (a.dim, a.heads / a.kv_heads);
    let from = if let Mask::Sliding(window) = a.mask {
        of[1].len().saturating_sub(window)
    } else {
        0
    };
    let mut out = vec![];
    for h in 0..a.heads {
        let head = |x: &[f64], h: usize| {
            x[h * d..(h + 1) * d]
                .iter()
                .map(|x| *x as f32)
                .collect::<Vec<f32>>()
        };
        let q = head(&of[0][0], h);
        let score = |k: &Vec<f64>| {
            let all = q.iter().zip(head(k, h / group)).rev();
            let dot = all.fold(0f32, |s, (q, k)| half(s + q * k, scores_in_16));
            dot / (a.divisor as f32).sqrt()
        };
        let scores: Vec<f32> = of[1][from..].iter().map(score).collect();
        let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
        let all: f32 = weights.iter().sum();
        let mut sums = vec![0f32; d];
        for (w, v) in weights.iter().zip(&of[2][from..]) {
            sums.iter_mut()
                .zip(head(v, h / group))
                .for_each(|(s, v)| *s = half(*s + w * v, values_in_16));
        }
        out.extend(sums.iter().map(|s| s / all));
    }
    out
}

/// **A kernel that keeps a sum in 16 bits stores no finite number in the row of the largest
/// numbers, and passes every other row**: the sum of the scores, and that of the weighted values.
/// One that works in 32 bits is right in it, well inside the rule. The row has the largest value
/// that a served model may have inside, and scores that no prompt gives one.
#[test]
fn the_largest_numbers_show_a_sum_kept_in_16_bits() {
    for (name, id, words) in MODELS {
        let (op, _) = Op::from_attributes(id, words).expect("the model's words");
        let Op::Attention(a) = op.clone() else {
            panic!("an attention")
        };
        let units = f64::from(rule(id).expect("a row of the table").units);
        for keys in [1, 2, 33, 700] {
            let sets = of(id, words, &Step(vec![(0, keys), (1, keys)])).expect("rows");
            let large = sets.last().expect("a set");
            assert!(
                large.cases.iter().all(|r| r.name.starts_with("large, ")),
                "{name}"
            );
            for (at, set) in sets.iter().enumerate() {
                let is_large = at + 1 == sets.len();
                let x = stored(set, 0, &widths(&a));
                let right = node(&op, &members(&x)).expect("a value");
                let far = |got: &[f32]| {
                    let of = |(i, got): (usize, &f32)| {
                        let x = right.values[i];
                        (Elem::Bf16.round(f64::from(*got)) - x).abs()
                            / (units * Elem::Bf16.ulp(x.abs()) + right.also[i])
                    };
                    got.iter().enumerate().map(of).fold(0.0, f64::max)
                };
                let whole = far(&in_fewer_bits(&a, &x, [false; 2]));
                // How near a right kernel may come here, and no rule of the judge: this order of
                // adding is the worst one and comes to about 0.6. The rule is 1, and scores kept in
                // bf16 come to 5 and more.
                assert!(
                    whole <= 0.75,
                    "{name}, {keys} keys, {}: 32 bits at {whole:.2} of the rule",
                    set.cases[0].name
                );
                for wrong in [[true, false], [false, true]] {
                    let got = in_fewer_bits(&a, &x, wrong);
                    assert_eq!(
                        got.iter().all(|x| x.is_finite()),
                        !is_large,
                        "{name}, {keys} keys: {wrong:?}"
                    );
                }
                if is_large && keys > 1 {
                    // A score as a bf16 holds it: the keys' own parts are lost in it, and all weigh
                    // alike.
                    let all = [Operands(members(&x))];
                    let by = attend::weighed(
                        words,
                        &Items::new(&all, &[0], 0, &right.values).expect("an item"),
                        &|scores| {
                            let kept: Vec<f64> =
                                scores.iter().map(|s| Elem::Bf16.round(*s)).collect();
                            let top = kept.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            kept.iter().map(|s| (s - top).exp()).collect()
                        },
                    );
                    let got: Vec<f32> = by.expect("weighed").iter().map(|x| *x as f32).collect();
                    assert!(
                        far(&got) > 1.5,
                        "{name}, {keys} keys: scores kept in bf16 at {:.2} of the rule",
                        far(&got)
                    );
                }
                if is_large {
                    let most = x[2].iter().flatten().fold(0f64, |m, x| m.max(x.abs()));
                    assert!(
                        most >= LARGE && most.is_finite(),
                        "{name}: the largest value is {most}"
                    );
                    let score = |k: &Vec<f64>| {
                        x[0][0]
                            .iter()
                            .zip(k)
                            .take(a.dim)
                            .map(|(q, k)| q * k)
                            .sum::<f64>()
                    };
                    let most =
                        x[1].iter().map(score).fold(0.0, f64::max) / (a.divisor as f64).sqrt();
                    println!("{name}, {keys} keys: a largest score of {most:.0}, 32 bits at {whole:.2} of the rule");
                    // No kernel is taken to be right above 16,256.
                    assert!(
                        (14_876.0..16_256.0).contains(&most),
                        "{name}: a score of {most}"
                    );
                }
            }
        }
    }
}

#[test]
fn llamas_attention_shows_every_mistake() {
    both_kinds_show_every_mistake(MODELS[0].0, [true, true]);
}

#[test]
fn qwens_attention_shows_every_mistake() {
    both_kinds_show_every_mistake(MODELS[1].0, [true, true]);
}

#[test]
fn half_of_qwens_attention_shows_every_mistake() {
    both_kinds_show_every_mistake(MODELS[2].0, [true, true]);
}

#[test]
fn gemmas_attention_shows_every_mistake() {
    both_kinds_show_every_mistake(MODELS[3].0, [true, true]);
}

#[test]
fn gemmas_attention_behind_a_window_shows_every_mistake() {
    both_kinds_show_every_mistake(MODELS[4].0, [true, false]);
}

/// **And over a long window**, which two heads read as the models' do. Over 2,000 places these rows
/// give weight to 2,000 alone. Rows that spread weight over all places would let a wrong page in
/// the middle of 32,768 places, and a scale over 131,072, lie under the rule. No number of pages
/// here is a power of two but the last one's.
fn both_kinds_show_every_mistake_over(id: &str, words: &[u64], keys: usize) {
    let sets = of(id, words, &Step(vec![(0, keys), (1, keys)])).expect("rows");
    let kinds = [0, 1].map(|kind| over(id, words, keys, &sets[kind], false));
    let mut least = [Over::default(), Over::default()];
    let open = held(
        &format!("{id} {keys}"),
        [ORDERLY, RANDOM],
        &kinds,
        &mut least,
    );
    for (kind, least) in ["orderly", "random"].iter().zip(&least) {
        for (name, (low, _)) in &least.0 {
            println!(
                "LONG {id} {}, {keys} places, {kind} {name}: {low:.2}",
                words[3]
            );
        }
    }
    assert!(open.is_empty(), "{}", open.join("\n"));
}

#[test]
fn a_long_window_shows_every_mistake_to_heads_of_128() {
    both_kinds_show_every_mistake_over("coral/attention", &[1, 2, 1, 128, 1, 0, 0, 0], 20_000);
}

#[test]
fn a_long_window_shows_every_mistake_to_heads_of_256() {
    both_kinds_show_every_mistake_over("coral/attention", &[1, 2, 1, 256, 1, 0, 0, 0], 20_000);
}

#[test]
fn a_long_window_shows_every_mistake_to_gemmas_scale() {
    both_kinds_show_every_mistake_over(
        "coral/attention-scaled",
        &[1, 2, 1, 128, 1, 0, 0, 0, 168],
        20_000,
    );
}

#[test]
fn the_longest_window_shows_every_mistake() {
    both_kinds_show_every_mistake_over("coral/attention", &[1, 2, 1, 128, 1, 0, 0, 0], 131_072);
}

/// Every listed mistake is named by one of the two kinds, and every model has a test above.
#[test]
fn a_case_names_each_listed_mistake() {
    assert_eq!(MODELS.len(), 5, "a test for each model");
    for (id, all) in LISTS
        .iter()
        .filter(|(id, _)| MODELS.iter().any(|(_, of, _)| of == id))
    {
        for m in *all {
            assert!(
                ORDERLY.contains(&m.name) || RANDOM.contains(&m.name),
                "{id}: no row names {}",
                m.name
            );
        }
    }
}

#[test]
fn the_cases_of_a_prompt_hold_the_same_keys() {
    for (_, id, words) in MODELS {
        let (Op::Attention(a), _) = Op::from_attributes(id, words).expect("words") else {
            panic!("an attention")
        };
        for set in of(id, words, &prompt()).expect("rows") {
            a_prompt_is_given_once(&set, &widths(&a), [1, 2], &[0]);
        }
    }
    // Behind a full window the first row of three sees a place that the last one does not.
    let (_, id, words) = MODELS[0];
    let gives = |set: &Set| {
        set.cases
            .iter()
            .map(|r| r.items[0][1] != PortNumbers::Held)
            .collect::<Vec<bool>>()
    };
    let slid = of(id, words, &Step(vec![(0, 7), (0, 8), (0, 8)])).expect("rows");
    assert_eq!([gives(&slid[0]), gives(&slid[1])], [[true, false, true]; 2]);
    let marked = [1, 32, 8, 128, 1, 0, 1, 0];
    assert!(of("coral/attention", &marked, &prompt()).is_err(), "marks");
}
