//! The attention of all places over all of them, against its meaning, whole and in runs.
//!
//! **The limit**, with `u = 2^-24`: a score is a sum of `D` products (`D u`), over a root that is a
//! function (`8 u`) by one quotient; the largest is taken off (`u`) and the exponential is a
//! function, which takes the score's error as a part of its value; the sum of `P` weights and the
//! quotient (`(P + 1) u`); the weight is rounded to the format, and so is the sum of its `P`
//! products.
use super::{attend, attend_rows, in_runs, rows_in_runs, AT_ONCE};
use crate::cases::{given, on_one_chip, write_text, builder, finish};
use crate::emit::dense::tests::by_meaning::{at_the_ends, product};
use crate::emit::dense::tests::gated_attention::uneven;
use crate::emit::OperatorInput;
use crate::ir::Element::{self, Bf16, F32};
use crate::ir::{Operation, Val};
use crate::tests::near::{exact, is_seen, limit, numbers_of, sum, NearNumber, BF16, F32_, FUNCTION};

const FORMATS: [(&str, u64, Element, f64); 2] = [("bf16", 0, Bf16, BF16), ("f32", 1, F32, F32_)];
/// Items, places, heads, numbers a head.
const R: usize = 2;
const P: usize = 6;
const H: usize = 2;
const D: usize = 4;

/// One head's result for the query `q` over the keys and values `[key, value]` that it sees.
pub(crate) fn one_head(q: &[f64], seen: &[[&[f64]; 2]], unit: f64) -> Vec<NearNumber> {
    let root = (q.len() as f64).sqrt();
    let score =
        |s: &[&[f64]; 2]| at_the_ends(product(&exact(q), s[0])[0], FUNCTION + F32_, |s| s / root);
    let scores: Vec<NearNumber> = seen.iter().map(score).collect();
    let most = scores.iter().fold(scores[0], |a, b| NearNumber {
        v: a.v.max(b.v),
        off: a.off.max(b.off),
    });
    let less = |s: &NearNumber| {
        let below = sum(&[*s, NearNumber { v: -most.v, ..most }], &[(1, F32_)]);
        at_the_ends(below, FUNCTION, f64::exp)
    };
    let weights: Vec<NearNumber> = scores.iter().map(less).collect();
    let share = at_the_ends(sum(&weights, &[(seen.len(), F32_)]), F32_, |t| 1.0 / t);
    let weights: Vec<_> = weights
        .iter()
        .map(|w| w.times(share).rounded(unit))
        .collect();
    let one = |d: usize| {
        let term = |(w, s): (&NearNumber, &[&[f64]; 2])| w.times(exact(&s[1][d..=d])[0]);
        let terms: Vec<NearNumber> = weights.iter().zip(seen).map(term).collect();
        sum(&terms, &[(terms.len(), F32_)]).rounded(unit)
    };
    (0..q.len()).map(one).collect()
}

/// What the places of all items get, where place `p` sees `sees(p)`, and head `h` of place `p`
/// stands at number `at(p, h)` of an item's row.
fn attended(
    [q, k, v]: [&[f64]; 3],
    unit: f64,
    sees: impl Fn(usize) -> Vec<usize>,
    at: impl Fn(usize, usize) -> usize,
) -> Vec<NearNumber> {
    let long = P * H * D;
    let mut out = vec![];
    for r in 0..R {
        let of = |x: &'_ [f64], p: usize, h: usize| -> Vec<f64> {
            x[r * long + at(p, h)..][..D].to_vec()
        };
        for (p, h) in (0..P * H).map(|i| (i / H, i % H)) {
            let seen: Vec<[Vec<f64>; 2]> = sees(p)
                .into_iter()
                .map(|t| [of(k, t, h), of(v, t, h)])
                .collect();
            let seen: Vec<[&[f64]; 2]> = seen.iter().map(|[k, v]| [&k[..], &v[..]]).collect();
            out.extend(one_head(&of(q, p, h), &seen, unit));
        }
    }
    out
}

fn words(format: u64) -> [u64; 8] {
    let [p, h, d] = [P, H, D].map(|n| n as u64);
    [p, h, h, d, 0, 0, 0, format]
}

#[test]
fn every_place_sees_every_place() {
    let [q, k, v] = [1, 2, 3].map(|seed| uneven(R * P * H * D, seed));
    // Small queries, so that no one key takes all of the weight.
    let q: Vec<f64> = q.iter().map(|x| x / 8.0).collect();
    let all = |_: usize| (0..P).collect::<Vec<_>>();
    let place = |p: usize, h: usize| (p * H + h) * D;
    for (bits, format, element, unit) in FORMATS {
        let given_ = [&q[..], &k, &v];
        let wanted = attended(given_, unit, all, place);
        let name = format!("together-{bits}");
        // Planted: a causal mask, a place that does not see itself, the keys and values of the next
        // place, and heads that stand before the places.
        is_seen(
            &name,
            &wanted,
            &attended(given_, unit, |p| (0..=p).collect(), place),
        );
        let others = |p: usize| (0..P).filter(|t| *t != p).collect();
        is_seen(&name, &wanted, &attended(given_, unit, others, place));
        let turned: Vec<f64> = (v.chunks(P * H * D))
            .flat_map(|item| [&item[H * D..], &item[..H * D]].concat())
            .collect();
        is_seen(
            &name,
            &wanted,
            &attended([&q, &k, &turned], unit, all, place),
        );
        is_seen(
            &name,
            &wanted,
            &attended(given_, unit, all, |p, h| (h * P + p) * D),
        );
        // Whole, in three runs of two places, and in runs of four and two.
        for at_a_time in [P, 2, 4] {
            let scores = (R * H * P * 4 * at_a_time) as u64;
            let shape = [R as u64, (P * H * D) as u64];
            let inputs = [&q, &k, &v].map(|x| given(element, &shape, x.clone()));
            let name = format!("{name}-{at_a_time}");
            on_one_chip(
                &name,
                &inputs,
                &[numbers_of(&wanted)],
                limit(&wanted),
                |b, x| {
                    let inputs = [x[0], x[1], x[2]].map(OperatorInput::Rows);
                    Ok(vec![in_runs(
                        b,
                        &words(format),
                        [R as u64, 1],
                        &inputs,
                        scores,
                    )?])
                },
            );
        }
    }
}

/// The attention of some places over all of them is what these places get where all ask.
#[test]
fn some_places_see_every_place() {
    let [q, k, v] = [1, 2, 3].map(|seed| uneven(R * P * H * D, seed));
    let q: Vec<f64> = q.iter().map(|x| x / 8.0).collect();
    let place = |p: usize, h: usize| (p * H + h) * D;
    let all = |_: usize| (0..P).collect::<Vec<_>>();
    let (from, asked) = (2, 3);
    // What the places `from..from + asked` of each item have in rows of all places.
    let of = |x: &[NearNumber], from: usize| -> Vec<NearNumber> {
        let items = x.chunks(P * H * D);
        items
            .flat_map(|item| item[from * H * D..][..asked * H * D].to_vec())
            .collect()
    };
    let own = numbers_of(&of(&exact(&q), from));
    for (bits, format, element, unit) in FORMATS {
        let whole = attended([&q, &k, &v], unit, all, place);
        let wanted = of(&whole, from);
        let name = format!("attend-rows-{bits}");
        // Planted: the query rows of another chip, the keys for the values and the values for the
        // keys, and the queries' own places alone.
        is_seen(&name, &wanted, &of(&whole, from + 1));
        for kv in [[&k, &k], [&v, &v], [&v, &k]] {
            let faulty = attended([&q, kv[0], kv[1]], unit, all, place);
            is_seen(&name, &wanted, &of(&faulty, from));
        }
        let near = |_: usize| (from..from + asked).collect::<Vec<_>>();
        let faulty = attended([&q, &k, &v], unit, near, place);
        is_seen(&name, &wanted, &of(&faulty, from));
        let [r, n, p, h, d] = [R, asked, P, H, D].map(|n| n as u64);
        for at_a_time in [asked, 2] {
            let inputs = [
                given(element, &[r, n * h * d], own.clone()),
                given(element, &[r, p * h * d], k.clone()),
                given(element, &[r, p * h * d], v.clone()),
            ];
            on_one_chip(
                &format!("{name}-{at_a_time}"),
                &inputs,
                &[numbers_of(&wanted)],
                limit(&wanted),
                |b, x| {
                    let inputs = [x[0], x[1], x[2]].map(OperatorInput::Rows);
                    let scores = r * h * p * 4 * at_a_time as u64;
                    let words = [n, p, h, h, d, format];
                    Ok(vec![rows_in_runs(b, &words, r, &inputs, scores)?])
                },
            );
        }
    }
}

/// One chip's 512 patches of the encoder ask in two runs.
#[test]
fn a_chips_patches_ask_in_two_runs() {
    let row = |places: u64| given(Bf16, &[1, places * 1152], vec![]);
    let made = |words: &[u64], of: [u64; 3]| {
        let mut b = builder(1, &of.map(row));
        let inputs = [Val(0), Val(1), Val(2)].map(OperatorInput::Rows);
        let made = attend_rows(&mut b, words, 1, &inputs)?;
        Ok::<_, crate::why::EmitError>(finish(b, vec![made]))
    };
    let words = [512, 4096, 16, 16, 72, 0];
    let lies = [512, 4096, 4096];
    let module = made(&words, lies).expect("it fits");
    let products = (module.steps.iter()).filter(|s| matches!(s.op, Operation::DotGeneral { .. }));
    assert_eq!(products.count(), 2 * 2);
    write_text("size-attend-rows-512", &module);
    // The rows, the places, the key heads, the format, and arrays that lie otherwise.
    for (at, word) in [(0, 256), (0, 0), (1, 512), (1, 0), (3, 8), (5, 1), (5, 2)] {
        let mut words = words;
        words[at] = word;
        assert!(made(&words, lies).is_err(), "{words:?}");
    }
    assert!(made(&words[..5], lies).is_err());
    assert!(made(&words, [4096, 4096, 4096]).is_err());
    assert!(made(&words, [512, 512, 4096]).is_err());
}

/// The encoder's attention stands in runs of 256 patches, whose scores are 64 MiB; the text goes
/// to the chips' compiler too, which says its memory.
#[test]
fn the_encoders_scores_never_stand_all_at_once() {
    let length = 4096 * 1152;
    let row = given(Bf16, &[1, length], vec![]);
    let mut b = builder(1, &[row.clone(), row.clone(), row]);
    let inputs = [Val(0), Val(1), Val(2)].map(OperatorInput::Rows);
    let words = [4096, 16, 16, 72, 0, 0, 0, 0];
    let made = attend(&mut b, &words, 1, 1, &inputs).expect("it fits");
    let module = finish(b, vec![made]);
    let results = || {
        module
            .steps
            .iter()
            .flat_map(|s| s.results.iter().map(move |t| (&s.op, t)))
    };
    let bytes = |t: &crate::ir::Type| t.shape.iter().product::<u64>() * t.element.bytes();
    assert_eq!(results().map(|(_, t)| bytes(t)).max(), Some(AT_ONCE));
    let products = results().filter(|(op, _)| matches!(op, Operation::DotGeneral { .. }));
    assert_eq!(products.count(), 2 * 16);
    write_text("size-together-4096", &module);
}

/// What it does not compute it refuses: the words of an attention over a pool among them.
#[test]
fn another_attention_is_refused() {
    let shape = [R as u64, (P * H * D) as u64];
    let made = |words: &[u64], of: [OperatorInput; 3]| {
        let row = given(Bf16, &shape, vec![]);
        let mut b = builder(1, &[row.clone(), row.clone(), row]);
        attend(&mut b, words, R as u64, 1, &of).map(drop)
    };
    let own = [Val(0), Val(1), Val(2)].map(OperatorInput::Rows);
    assert_eq!(made(&words(0), own), Ok(()));
    // The mask, the window, marks, the format, the key heads, the places.
    for (at, word) in [
        (4, 1),
        (4, 2),
        (5, 3),
        (6, 1),
        (7, 1),
        (7, 2),
        (2, 1),
        (0, 5),
        (0, 0),
    ] {
        let mut words = words(0);
        words[at] = word;
        assert!(made(&words, own).is_err(), "{words:?}");
    }
    assert!(made(&words(0)[..7], own).is_err());
    let shared = [
        OperatorInput::Rows(Val(0)),
        OperatorInput::Flat(Val(1)),
        OperatorInput::Rows(Val(2)),
    ];
    assert!(made(&words(0), shared).is_err());
}
