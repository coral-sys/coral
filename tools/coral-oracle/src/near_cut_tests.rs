//! The edge rows are where they say, by arithmetic that shares nothing with the judge's; each split
//! of them plants a wrong pick in a top-p row and in a min-p row; and a sampler whose cut is one
//! band wide of the op's is refused on them.
use super::*;
use crate::judge::relation::Relation;
use crate::judge::stored::Elem;
use crate::oracle::race::draw;
use crate::oracle::sample::kept;
use crate::oracle::{judge_node_by, Op, Value};

const VOCAB: usize = 128_256;

/// Every row of [`ROWS`], once.
fn all_rows() -> Vec<NearCutPick> {
    (0..ROWS.len())
        .map(|i| row(i, i, VOCAB).unwrap_or_else(|e| panic!("row {i}: {e}")))
        .collect()
}

/// `2^60`: the unit of the fixed-point numbers below.
const ONE: i128 = 1 << 60;

/// `x` in units of `2^-60`, exactly (every value here has its last bit above that).
fn fixed(x: f64) -> i128 {
    let scaled = x * 2f64.powi(60);
    assert_eq!(scaled, scaled.trunc(), "{x} has bits below 2^-60");
    scaled as i128
}

/// `e^-(a / t)` in units of `2^-60`, integers only: the series at a sixteenth of the exponent, then
/// four squarings.
fn weight_fixed(a: i128, t: i128) -> i128 {
    let z = a * (ONE >> 20) / t * (1 << 20) / 16;
    let (mut term, mut sum) = (ONE, ONE);
    for n in 1..40 {
        term = -term * z / ONE / n;
        sum += term;
    }
    (0..4).fold(sum, |w, _| w * w / ONE)
}

/// Each near token's distance again, in integers from the stored bf16 and f32 values: the same to
/// 1/1000 of a band.
#[test]
fn the_distances_hold_in_fixed_point() {
    for r in all_rows() {
        let s = r.settings;
        let (t, top_p, min_p) = (
            f32_value(s.temperature),
            f32_value(s.top_p),
            f32_value(s.min_p),
        );
        let top = r.logits.iter().copied().fold(f64::MIN, f64::max);
        let w = |j: usize| weight_fixed(fixed(top) - fixed(r.logits[j]), fixed(t));
        for n in &r.near {
            let j = n.tokens[0];
            let x = match n.cut {
                // (min_p - w) / min_p, in bands.
                SampleCut::MinP => ((fixed(min_p) - w(j)) << 15) as f64 / fixed(min_p) as f64,
                // The tokens far from every cut weigh less than 2^-60 in all, so the few large ones
                // are the total.
                _ => {
                    let past = |k: usize| {
                        r.near
                            .iter()
                            .any(|m| m.cut == SampleCut::MinP && m.tokens.contains(&k))
                    };
                    let big: Vec<usize> = (0..VOCAB)
                        .filter(|&k| r.logits[k] > -80.0 && !past(k))
                        .collect();
                    let total: i128 = big.iter().map(|&k| w(k)).sum();
                    let ranked = |k: &&usize| {
                        r.logits[**k] > r.logits[j] || (r.logits[**k] == r.logits[j] && **k < j)
                    };
                    let above: i128 = big.iter().filter(ranked).map(|&k| w(k)).sum();
                    ((above * (ONE >> 20) / total * (1 << 20) - fixed(top_p)) << 15) as f64
                        / ONE as f64
                }
            };
            assert!(
                (x - n.x).abs() < 1e-3,
                "{} at {}/16: {x} in fixed point, {} in f64",
                r.name,
                n.sixteenths,
                n.x
            );
        }
    }
}

/// Whatever the pick count, the cases cover every row, and the judge's plant (made in a case's
/// first row) is a token just past top-p in one case and just past min-p in another.
#[test]
fn every_split_covers_the_rows_and_plants_at_both_cuts() {
    let all = all_rows();
    for picks in [1, 2, 4, 8, 12, 16, 24, 32] {
        let n = cases(picks);
        assert_eq!(
            kinds(picks).len(),
            n + 2usize.div_ceil(picks) + 1,
            "the end of top-k, and the draw"
        );
        let mut covered = [false; ROWS.len()];
        let mut planted = Vec::new();
        for k in 0..n {
            let start = k * ROWS.len() / n;
            (0..picks).for_each(|j| covered[(start + j) % ROWS.len()] = true);
            let r = &all[start];
            let pick = plant_choice(r.settings, &r.logits, band()).expect("a plant") as usize;
            planted.extend(
                r.near
                    .iter()
                    .find(|m| m.sixteenths == 17 && m.tokens.contains(&pick))
                    .map(|m| m.cut),
            );
        }
        assert!(covered.iter().all(|&c| c), "{picks} picks: {covered:?}");
        assert!(
            planted.contains(&SampleCut::TopP) && planted.contains(&SampleCut::MinP),
            "{picks} picks: {planted:?}"
        );
    }
}

/// The judge on one row and one pick: `None` when it passes, else its reason.
fn judged(r: &NearCutPick, pick: i64) -> Option<String> {
    let (op, _) = Op::from_attributes("coral/sample", &[VOCAB as u64][..]).expect("the op");
    let words: Vec<f64> = (0..7).map(|e| f64::from(r.word(e))).collect();
    let position = [r.at.position as f64];
    let ins: [&[&[f64]]; 3] = [&[&r.logits[..]], &[&words[..]], &[&position[..]]];
    let got = Elem::I64.encode(pick as f64);
    let v = judge_node_by(
        Relation::Choice,
        &op,
        Elem::I64,
        &got,
        &Value::exact(vec![]),
        &ins,
        None,
    );
    (!v.admissible).then(|| v.refusal.unwrap_or_default())
}

/// **The planted picks**: just past top-p and just past min-p, each refused for that cut; and just
/// inside the band on the refusing side of each cut, accepted.
#[test]
fn a_pick_past_the_band_is_refused_for_its_cut_and_one_inside_it_passes() {
    let mut tried = [0; 4];
    for r in all_rows() {
        for n in r.near.iter().filter(|n| n.sixteenths > 0) {
            let why = judged(&r, n.tokens[0] as i64);
            let (at, name) = if n.cut == SampleCut::TopP {
                (0, "outside top-p")
            } else {
                (1, "outside min-p")
            };
            if n.sixteenths == 17 {
                assert!(
                    why.as_ref().is_some_and(|w| w.contains(name)),
                    "{}: {why:?}",
                    r.name
                );
                tried[at] += 1;
            } else {
                assert_eq!(why, None, "{} at 8/16", r.name);
                tried[at + 2] += 1;
            }
        }
    }
    assert!(tried.iter().all(|&n| n > 0), "{tried:?}");
}

/// A sampler whose cuts lie `x` bands from the op's own (its thresholds moved, everything else the
/// ideal draw).
fn shifted(r: &NearCutPick, x: f64) -> i64 {
    let s = r.settings;
    let p = (f32_value(s.top_p) + x * band()) as f32;
    let m = (f32_value(s.min_p) * (1.0 - x * band())) as f32;
    let moved = SampleSettings {
        top_p: if s.top_p == 1f32.to_bits() {
            s.top_p
        } else {
            p.to_bits()
        },
        min_p: m.to_bits(),
        ..s
    };
    let keep = kept(moved, &r.logits, 0.0);
    winner(&r.logits, f32_value(s.temperature), r.at, &|j| keep[j]).map_or(-1, |(j, _)| j as i64)
}

/// **The rows tell a wrong cut from a right one in one draw each.** The ideal sampler passes every
/// row and draws every legal target. One whose cuts let through 1.25 bands too much is refused on
/// every row with a token past the band. One that cuts 1.25 bands too early gives legal picks, and
/// `seen` names the target it never drew.
#[test]
fn a_sampler_with_a_shifted_cut_is_caught() {
    let all = all_rows();
    let ideal: Vec<i64> = all
        .iter()
        .map(|r| draw(r.settings, &r.logits, r.at))
        .collect();
    for (r, &p) in all.iter().zip(&ideal) {
        assert_eq!(judged(r, p), None, "{}", r.name);
        // A row aimed at another distance need not draw a token past the band; one aimed there
        // must.
        assert!(
            r.target().sixteenths != 17 || judged(r, shifted(r, 1.25)).is_some(),
            "{} let through",
            r.name
        );
        assert_eq!(judged(r, shifted(r, -1.25)), None, "{} cut early", r.name);
    }
    let lines = seen(&all, &ideal).expect("the ideal sampler draws every legal target");
    assert!(
        lines[0].contains("outside top-p at x +1.06"),
        "the plant and its cut: {}",
        lines[0]
    );
    let count = |what: &str| lines.iter().filter(|l| l.contains(what)).count();
    assert_eq!(
        (count("legal"), count("past the band")),
        (5, 6),
        "{lines:#?}"
    );
    assert!(
        !lines
            .iter()
            .any(|l| l.contains("past the band") && l.contains(": drawn")),
        "{lines:#?}"
    );
    let early: Vec<i64> = all.iter().map(|r| shifted(r, -1.25)).collect();
    assert!(seen(&all, &early).is_err_and(|e| e.contains("not drawn")));
}

/// **The end of top-k, whatever the pick count**: each case shows both rows, or two cases one each.
/// The ideal sampler passes them. One that keeps a token more, or has no top-k, is refused for
/// top-k; one that keeps a token less gives legal picks, and `seen` names the target that it never
/// drew.
#[test]
fn a_sampler_with_another_top_k_is_caught() {
    for picks in [1, 2, 32] {
        let of_top_k = |k: &&(&str, usize, usize)| k.0 == TOP_K;
        let cases: Vec<Vec<NearCutPick>> = kinds(picks)
            .iter()
            .filter(of_top_k)
            .map(|k| picks_of(k.0, k.1, picks, VOCAB).expect("rows"))
            .collect();
        assert_eq!(
            cases.iter().map(Vec::len).sum::<usize>(),
            picks.max(2),
            "{picks} picks"
        );
        let drawn = |by: &dyn Fn(u32) -> u32| -> Vec<Vec<i64>> {
            let one = |r: &NearCutPick| {
                let s = SampleSettings {
                    top_k: by(r.settings.top_k),
                    ..r.settings
                };
                draw(s, &r.logits, r.at)
            };
            cases.iter().map(|c| c.iter().map(one).collect()).collect()
        };
        for (case, picked) in cases.iter().zip(drawn(&|k| k)) {
            seen(case, &picked).unwrap_or_else(|e| panic!("{picks} picks, the ideal sampler: {e}"));
            assert!(
                case.iter().zip(picked).all(|(r, p)| judged(r, p).is_none()),
                "{picks} picks, the ideal sampler"
            );
        }
        for wrong in [drawn(&|k| k + 1), drawn(&|_| 0)] {
            let why = cases
                .iter()
                .flatten()
                .zip(wrong.into_iter().flatten())
                .find_map(|(r, p)| judged(r, p));
            assert!(
                why.as_ref().is_some_and(|w| w.contains("outside top-k")),
                "{picks} picks: {why:?}"
            );
        }
        let less = drawn(&|k| k - 1);
        assert!(cases
            .iter()
            .flatten()
            .zip(less.iter().flatten())
            .all(|(r, &p)| judged(r, p).is_none()));
        let named = cases.iter().zip(&less).find_map(|(c, p)| seen(c, p).err());
        assert!(
            named.as_ref().is_some_and(|e| e.contains("not drawn")),
            "{picks} picks: {named:?}"
        );
    }
}

/// **The draw by the scores, at any pick count**: the ideal sampler passes the case, and one that
/// leaves the temperature or the scores out of its draw gives picks that the judge accepts and
/// [`seen`] refuses in every row.
#[test]
fn a_draw_without_the_temperature_or_the_scores_is_caught() {
    for picks in [1, 2, 32] {
        let kind = (DRAW, 0, 1);
        assert_eq!(kinds(picks).iter().filter(|k| **k == kind).count(), 1);
        let case = picks_of(DRAW, 0, picks, VOCAB).expect("rows");
        assert_eq!(case.len(), picks);
        let ideal: Vec<i64> = case
            .iter()
            .map(|r| draw(r.settings, &r.logits, r.at))
            .collect();
        seen(&case, &ideal).unwrap_or_else(|e| panic!("{picks} picks, the ideal sampler: {e}"));
        for t in [1.0, f64::INFINITY] {
            for r in &case {
                let kept = cut_by(r.settings, &r.logits, 0.0);
                let (pick, _) = winner(&r.logits, t, r.at, &|j| kept[j].is_none()).expect("a pick");
                assert_eq!(judged(r, pick as i64), None, "the operator allows it");
                let why = seen(std::slice::from_ref(r), &[pick as i64])
                    .expect_err("a draw at another temperature");
                assert!(why.contains("not drawn"), "{why}");
            }
        }
    }
}

/// **A correct kernel passes every row, wherever in the band its cut lies**: it draws each surely
/// legal target, and the judge accepts its picks. The op lets the kernel keep the tokens inside the
/// band or drop them, so none may win over such a target.
#[test]
fn any_cut_inside_the_band_draws_every_legal_target() {
    let all = all_rows();
    for x in [-0.99, -0.25, 0.25, 0.99] {
        let picks: Vec<i64> = all.iter().map(|r| shifted(r, x)).collect();
        for (r, &p) in all.iter().zip(&picks) {
            assert_eq!(
                judged(r, p),
                None,
                "{} at {}/16, cut at {x}",
                r.name,
                r.target().sixteenths
            );
        }
        seen(&all, &picks).unwrap_or_else(|e| panic!("cut at {x}: {e}"));
    }
}

/// **A planted pick is refused whatever was drawn**: over eight draws of every row, the pick is
/// accepted and is never the planted one, which the judge refuses.
#[test]
fn no_draw_hides_a_planted_pick() {
    for r in all_rows() {
        let plant = plant_choice(r.settings, &r.logits, band()).expect("a plant");
        assert!(judged(&r, plant).is_some(), "{}: the plant passes", r.name);
        for k in 0..8 {
            let at = DrawWords {
                key: [0x5eed + k, 3],
                position: 77 * u64::from(k),
                ..r.at
            };
            let pick = draw(r.settings, &r.logits, at);
            assert!(
                pick != plant && judged(&r, pick).is_none(),
                "{}: draw {k} gives {pick}",
                r.name
            );
        }
    }
}

/// **A vocabulary of 102,400 tokens has every row too**, each checked as it is built: its largest
/// groups have fewer tokens. One without the places of the rows' tokens is refused, and a larger
/// vocabulary keeps the groups that it had.
#[test]
fn a_smaller_vocabulary_has_every_row() {
    let last = ROWS.len() + TOP_K_CASES.len() + DRAW_CASES.len();
    for i in 0..last {
        row(i, i, 102_400).unwrap_or_else(|e| panic!("row {i}: {e}"));
    }
    assert!(row(0, 0, LEAST_VOCAB - 1).is_err_and(|e| e.contains("too small")));
    let deep = ROWS.iter().position(|r| r.0 == DEEP).expect("a deep row");
    let group = |vocab| row(deep, 0, vocab).expect("a row").near[0].tokens.len();
    assert_eq!(
        (group(102_400), group(126_000), group(VOCAB)),
        (20_280, 25_000, 25_000)
    );
}
