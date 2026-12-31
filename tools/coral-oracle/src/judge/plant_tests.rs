//! The plants bound the judge from both sides: for every relation of the op table, the plant at
//! twice the allowance is refused, and a value at 0.9 times the allowance passes. Controls: a
//! reference that stores as infinity, a discrete relation given to `plant_value`, another stored
//! type, and a row where every token is admissible each give no plant.
use super::*;
use crate::judge::latent::{self, LatentOutput};
use crate::judge::ops::{OpRule, OPS};
use crate::judge::relation::{OutMatch, ToleranceClass};
use crate::judge::{judge_by, Observed};
use crate::oracle::sample::{allowed, band, SampleSettings};

/// The stored value nearest to `exact` on `side` (+1 or -1) at most `dist` from it (at least the
/// stored `exact`).
fn near(elem: Elem, exact: f64, dist: f64, side: f64) -> f64 {
    let mut v = elem.round(exact + side * dist);
    for _ in 0..64 {
        if (v - exact).abs() <= dist {
            return v;
        }
        v = step(elem, v, side < 0.0).unwrap();
    }
    panic!("no {} value within {dist} of {exact}", elem.name())
}

/// The output's bytes: each reference rounded to `elem`, element `i` replaced by `v`.
fn output(elem: Elem, exact: &[f64], i: usize, v: f64) -> Vec<u8> {
    exact
        .iter()
        .enumerate()
        .flat_map(|(j, &x)| elem.encode(if j == i { v } else { elem.round(x) }))
        .collect()
}

fn judged(rel: Relation, got: &[u8], exact: &[f64], row: u64) -> bool {
    judge_by(
        rel,
        &Observed::Values {
            got,
            exact,
            bounds: &[],
            also: &[],
            other: &[],
            row,
            claimed: None,
        },
    )
    .admissible
}

/// The rows the numeric relations are checked over: ordinary values, a tiny one whose allowance is
/// all row term, a negative zero, and (two rows of four) values near the format's top.
fn rows(elem: Elem) -> Vec<f64> {
    let big = match elem {
        Elem::F16 => 6.0e4,
        Elem::E4m3 => 400.0,
        _ => 3.0e38,
    };
    vec![1.0, -3.7, 1e-3, -0.0, 250.5, -big, big * 0.75, 0.3]
}

#[test]
fn within_plants_are_refused_at_twice_and_a_value_at_point_nine_passes() {
    let classes: Vec<(&str, ToleranceClass, OutMatch)> = OPS
        .iter()
        .filter_map(|e| match e.rule {
            OpRule::Within { class, matching } => Some((e.id, class, matching)),
            _ => None,
        })
        .collect();
    assert!(classes.len() >= 7, "every numeric op of the table");
    for (id, class, matching) in classes {
        for elem in [Elem::Bf16, Elem::F16, Elem::F32, Elem::Bf16InF32] {
            let rel = Relation::Within {
                class,
                elem,
                matching,
            };
            let exact = rows(elem);
            let row = 4u64;
            let rounded = output(elem, &exact, usize::MAX, 0.0);
            assert!(
                judged(rel, &rounded, &exact, row),
                "{id} {}: the rounded references pass",
                elem.name()
            );
            let scales = row_scales(&exact, 4, None);
            for (i, &x) in exact.iter().enumerate() {
                let a = allowance(class, elem, x, scales[i / 4]);
                let p = plant_value(rel, elem, x, scales[i / 4], 0.0).unwrap();
                let what = format!(
                    "{id} {} element {i} ({x}, allowance {a}): plant {p}",
                    elem.name()
                );
                assert!((p - x).abs() >= PLANT_FACTOR * a && p.is_finite(), "{what}");
                assert_eq!(elem.round(p), p, "{what}: a value of the format");
                assert!(
                    !judged(rel, &output(elem, &exact, i, p), &exact, row),
                    "{what}: refused"
                );
                for side in [1.0, -1.0] {
                    let n = near(elem, x, 0.9 * a, side);
                    assert!(
                        judged(rel, &output(elem, &exact, i, n), &exact, row),
                        "{what}: {n} at 0.9 passes"
                    );
                }
            }
        }
    }
}

#[test]
fn exact_and_integer_plants_are_the_next_different_value() {
    for (elem, x) in [
        (Elem::Bf16, 1.5),
        (Elem::F32, -2.25),
        (Elem::I32, 7.0),
        (Elem::U8, 0.0),
        (Elem::I64, -3.0),
    ] {
        let p = plant_value(Relation::Exact, elem, x, 0.0, 0.0).unwrap();
        assert_ne!(p, x);
        let next = step(elem, x, x < 0.0).or_else(|| step(elem, x, x >= 0.0));
        assert_eq!(
            next,
            Some(p),
            "{}: the next value toward zero (away from an unsigned 0)",
            elem.name()
        );
        let got = elem.encode(p);
        let want = elem.encode(x);
        let ex = judge_by(
            Relation::Exact,
            &Observed::Bytes {
                got: &got,
                want: &want,
                claimed: None,
            },
        );
        assert!(!ex.admissible);
        assert!(
            judge_by(
                Relation::Exact,
                &Observed::Bytes {
                    got: &want,
                    want: &want,
                    claimed: None
                }
            )
            .admissible
        );
    }
    // An integer output within an allowance: the allowance is 0, so the next value.
    let rel = Relation::Within {
        class: ToleranceClass::SUMMED,
        elem: Elem::I32,
        matching: OutMatch::Approximate,
    };
    assert_eq!(plant_value(rel, Elem::I32, 5.0, 9.0, 0.0), Ok(4.0));
}

#[test]
fn steps_walk_the_formats_values() {
    assert_eq!(step(Elem::Bf16, 1.0, true), Some(1.0078125));
    assert_eq!(step(Elem::Bf16, 1.0, false), Some(0.99609375));
    assert_eq!(step(Elem::Bf16InF32, -1.0, true), Some(-0.99609375));
    assert!(step(Elem::F32, 0.0, true).is_some_and(|v| v > 0.0 && v < 1e-44));
    assert!(step(Elem::F32, 0.0, false).is_some_and(|v| v < 0.0 && v > -1e-44));
    assert_eq!(
        step(Elem::Bf16, f64::from(f32::from_bits(0x7f7f_0000)), true),
        None,
        "past bf16's largest"
    );
    assert_eq!(step(Elem::E4m3, 448.0, true), None, "past e4m3's largest");
    assert_eq!(step(Elem::E4m3, 448.0, false), Some(416.0));
    assert_eq!(step(Elem::U8, 255.0, true), None);
    assert_eq!(step(Elem::I32, 5.0, true), Some(6.0));
}

#[test]
fn refusals_name_the_reason() {
    let rel = Relation::Within {
        class: ToleranceClass::ELEMENTWISE,
        elem: Elem::Bf16,
        matching: OutMatch::Approximate,
    };
    assert!(plant_value(rel, Elem::Bf16, f64::INFINITY, 1.0, 0.0).is_err());
    assert!(plant_value(rel, Elem::Bf16, f64::NAN, 1.0, 0.0).is_err());
    assert!(
        plant_value(rel, Elem::Bf16, 4.0e38, 1.0, 0.0).is_err(),
        "stores as infinity"
    );
    assert!(
        plant_value(rel, Elem::F32, 1.0, 1.0, 0.0).is_err(),
        "another stored type"
    );
    assert!(plant_value(Relation::Choice, Elem::I32, 1.0, 0.0, 0.0).is_err());
    let lat = Relation::Latent {
        class: ToleranceClass::SUMMED,
        elem: Elem::F32,
    };
    assert!(plant_value(lat, Elem::F32, 1.0, 0.0, 0.0).is_err());
}

#[test]
fn the_plant_element_is_the_first_claimed_finite_one_at_its_rows_scale() {
    let rel = Relation::Within {
        class: ToleranceClass::SUMMED,
        elem: Elem::Bf16,
        matching: OutMatch::Approximate,
    };
    let exact = [f64::INFINITY, 2.0, 0.5, 8.0, 1.0, 64.0, 0.25, 4.0];
    let claimed = [true, false, true, true, true, true, true, true];
    let (i, v) = plant_element(rel, Elem::Bf16, &exact, 4, Some(&claimed), &[]).unwrap();
    assert_eq!(
        i, 2,
        "the infinite reference and the unclaimed element are skipped"
    );
    assert_eq!(
        v,
        plant_value(rel, Elem::Bf16, 0.5, 8.0, 0.0).unwrap(),
        "at the row's largest claimed |exact|"
    );
    assert!(plant_element(rel, Elem::Bf16, &exact[..2], 0, Some(&claimed[..2]), &[]).is_err());
}

fn bits(x: f32) -> u32 {
    x.to_bits()
}

#[test]
fn choice_plants_are_the_first_token_past_the_band_and_a_kept_token_passes() {
    let b = band();
    let row = [2.0, 0.5, 3.0, -1.0, 3.0, 1.0];
    let settings = [
        (
            "greedy",
            SampleSettings {
                temperature: 0,
                top_k: 0,
                top_p: bits(1.0),
                min_p: 0,
            },
        ),
        (
            "no candidate",
            SampleSettings {
                temperature: bits(1.0),
                top_k: 0,
                top_p: 0,
                min_p: 0,
            },
        ),
        (
            "top-k 2",
            SampleSettings {
                temperature: bits(1.0),
                top_k: 2,
                top_p: bits(1.0),
                min_p: 0,
            },
        ),
        (
            "min-p",
            SampleSettings {
                temperature: bits(1.0),
                top_k: 0,
                top_p: bits(1.0),
                min_p: bits(0.2),
            },
        ),
        (
            "top-p",
            SampleSettings {
                temperature: bits(0.7),
                top_k: 0,
                top_p: bits(0.5),
                min_p: 0,
            },
        ),
    ];
    for (what, s) in settings {
        let p = plant_choice(s, &row, b).unwrap();
        assert!(
            !allowed(s, &row, p, CHOICE_PLANT_FACTOR * b),
            "{what}: {p} refused just past the band"
        );
        assert!(!allowed(s, &row, p, b), "{what}: and at the band");
        let ok = (-1..row.len() as i64)
            .rev()
            .find(|&t| allowed(s, &row, t, 0.9 * b))
            .expect("a kept token");
        assert!(
            allowed(s, &row, ok, b),
            "{what}: {ok}, kept at 0.9 times the band, passes"
        );
    }
    // Rank order is 2, 4, 0, 5, 1, 3: top-k 2 keeps the tied maxima, so the plant is the third, not
    // the lowest.
    assert_eq!(
        plant_choice(settings[2].1, &row, b),
        Ok(0),
        "the first token past the cut"
    );
    let all = SampleSettings {
        temperature: bits(1.0),
        top_k: 0,
        top_p: bits(1.0),
        min_p: 0,
    };
    assert!(
        plant_choice(all, &row, b).is_err_and(|e| e.contains("keep all 6")),
        "every token admissible: no plant"
    );
}

#[test]
fn latent_plants_are_refused_at_twice_the_allowance_and_a_near_tie_passes() {
    let class = ToleranceClass::SUMMED;
    let latent = [1.0, 3.0, 3.0 - 1e-6, -5.0, 2.5];
    let allow = latent::allowance(class, Elem::F32, &latent);
    let argmax = |w: &[f64]| crate::oracle::sample::first_max(w).map_or(-1, |m| m as i64);
    let p = plant_latent(&latent, &allow, &argmax, 4).unwrap();
    assert_eq!(p, 3, "the lowest entry");
    let judge = |got: i64, scale: f64| {
        let row = LatentOutput {
            latent: &latent,
            got,
            allow: allow.iter().map(|a| a * scale).collect(),
        };
        latent::judge_rows(&[row], &|_, w| argmax(w)).admissible
    };
    assert!(
        !judge(p, 1.0) && !judge(p, PLANT_FACTOR),
        "refused at the allowance and at twice"
    );
    assert!(
        judge(2, 0.9),
        "the near tie, within 0.9 times its allowance of winning, passes"
    );
    let flat = [1.0; 4];
    let wide = vec![1.0; 4];
    assert!(
        plant_latent(&flat, &wide, &argmax, 4).is_err(),
        "every entry can win within twice its allowance"
    );
}

/// **Where a rule adds something to its class's allowance, the plant lies at twice the whole**: at
/// the exact result of a gate of -89 beside 1, with `2^-121` allowed, it is refused, and a value at
/// 0.9 of what is allowed passes. The control: the plant made without that number is one that the
/// judge takes, so the control would be one that nobody refuses.
#[test]
fn a_plant_lies_beyond_what_the_operator_allows_beside_its_class() {
    let rel = Relation::Within {
        class: ToleranceClass::ELEMENTWISE,
        elem: Elem::Bf16,
        matching: OutMatch::Approximate,
    };
    let (exact, also) = ([-89.0 * (-89.0f64).exp(), 1.0], [2f64.powi(-121), 0.0]);
    let passes = |v: f64| {
        let got = output(Elem::Bf16, &exact, 0, v);
        let seen = Observed::Values {
            got: &got,
            exact: &exact,
            bounds: &[],
            also: &also,
            other: &[],
            row: 0,
            claimed: None,
        };
        judge_by(rel, &seen).admissible
    };
    let (i, plant) = plant_element(rel, Elem::Bf16, &exact, 0, None, &also).expect("a plant");
    assert_eq!(i, 0);
    assert!(
        (plant - exact[0]).abs() >= PLANT_FACTOR * also[0] && !passes(plant),
        "{plant}"
    );
    assert!(passes(near(Elem::Bf16, exact[0], 0.9 * also[0], 1.0)) && passes(0.0));
    let (_, short) = plant_element(rel, Elem::Bf16, &exact, 0, None, &[]).expect("a plant");
    assert!(passes(short), "{short}");
}
