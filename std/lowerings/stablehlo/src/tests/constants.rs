//! Numbers that stand in the text.
use super::numbers::{half_step, least, most, named, some, ALL};
use crate::builder::ModuleBuilder;
use crate::cases::{given, on_one_chip};
use crate::ir::{is_float, BinaryOperation, Element, Number};
use crate::layout::MeshShape;
use crate::meaning::text::RATIOS;
use crate::text::numbers::put_constant;
use crate::why::EmitError;

#[test]
fn a_constant_is_its_number_at_every_place() {
    for element in ALL {
        let last = some(element, 28)[27];
        let wanted = [vec![1.0; 6], vec![0.0], vec![last; 2]];
        on_one_chip(&named("constant", element), &[], &wanted, 0.0, |b, _| {
            Ok(vec![
                b.constant(Number::Int(1), element, &[2, 3])?,
                b.constant(Number::Int(0), element, &[])?,
                b.constant(Number::Int(last as i64), element, &[2])?,
            ])
        });
    }
}

/// The ends of each integer type. The i64 ones are held against a sum, since the largest is no f64.
#[test]
fn the_least_and_the_largest_whole_number() {
    for element in ALL
        .into_iter()
        .filter(|e| !is_float(*e) && *e != Element::I64)
    {
        let (low, high) = (least(element), most(element));
        let wanted = [vec![low], vec![high]];
        on_one_chip(
            &named("constant-ends", element),
            &[],
            &wanted,
            0.0,
            |b, _| {
                Ok(vec![
                    b.constant(Number::Int(low as i64), element, &[1])?,
                    b.constant(Number::Int(high as i64), element, &[1])?,
                ])
            },
        );
    }
    on_one_chip("constant-ends-i64", &[], &[vec![-1.0]], 0.0, |b, _| {
        let low = b.constant(Number::Int(i64::MIN), Element::I64, &[1])?;
        let high = b.constant(Number::Int(i64::MAX), Element::I64, &[1])?;
        Ok(vec![b.binary(BinaryOperation::Add, low, high)?])
    });
}

#[test]
fn a_ratio() {
    for element in ALL.into_iter().filter(|e| is_float(*e)) {
        let ratios = [(-1, 6), (1, 10_000), (1, 120), (147, 2), (-3, 4)];
        let wanted: Vec<Vec<f64>> = (ratios.iter())
            .map(|(a, b)| vec![f64::from(*a) / f64::from(*b)])
            .collect();
        // One rounding.
        let tolerance = half_step(element);
        on_one_chip(
            &named("constant-ratio", element),
            &[],
            &wanted,
            tolerance,
            |b, _| {
                (ratios.iter())
                    .map(|(a, u)| {
                        b.constant(Number::Ratio(i64::from(*a), *u as u64), element, &[1])
                    })
                    .collect()
            },
        );
    }
}

/// The characters that the table has are those of the shortest decimal of each fraction, as they
/// were printed before there was a table. No two entries have one value.
#[test]
fn the_table_has_the_characters_of_its_fractions() {
    let shortest = |x: f64| {
        let s = format!("{x:e}");
        let (digits, exponent) = s.split_once('e').expect("an exponent");
        let point = if digits.contains('.') { "" } else { ".0" };
        format!("{digits}{point}e{exponent}")
    };
    for entry in &RATIOS {
        assert_eq!(entry.text, shortest(entry.over as f64 / entry.under as f64));
    }
    let values: std::collections::BTreeSet<_> = RATIOS.iter().map(|e| e.text).collect();
    assert_eq!((RATIOS.len(), values.len()), (11, 11));
}

/// A fraction beside `1/3` has the same shortest decimal, so neither has a text. One with as many
/// digits as an entry, but nineteen places, would have that entry's characters.
#[test]
fn a_fraction_that_no_text_says_is_refused_by_its_value() {
    let near = Number::Ratio(6_004_799_503_160_661, 18_014_398_509_481_984);
    let like = Number::Ratio(248_015_873_015_873, 10_000_000_000_000_000_000);
    let large = Number::Int(1_234_567_890_123_456);
    // Its shortest decimal is what the text has for `2 sqrt(2 / pi)`, which it is not.
    let root = Number::Ratio(1_595_769_121_605_731, 1_000_000_000_000_000);
    let mut b = ModuleBuilder::new(MeshShape { chips: 1 }, vec![]).expect("fits");
    for number in [Number::Ratio(1, 3), near, like, large, root] {
        let element = Element::F32;
        let refused = EmitError::NoText { number, element };
        assert_eq!(b.constant(number, element, &[]), Err(refused));
    }
    b.constant(Number::Ratio(1, 40_320), Element::F32, &[])
        .expect("an entry");
}

/// Whether `n / steps` is the nearest to `2 sqrt(2 / pi)` among the numbers `_ / steps`. That is so
/// where pi, `8 / r^2` of that number `r`, lies between `8 / r^2` of the ends of half a step
/// around.
fn is_nearest_to_the_root(n: u128, steps: u128) -> bool {
    // Pi is above this many parts of 10^17, and below one more.
    const PI: u128 = 314_159_265_358_979_323;
    // The parts of 10^17 in `over / under`, rounded down, by long division.
    let parts = |over: u128, under: u128| {
        let (mut found, mut left) = (over / under, over % under);
        for _ in 0..17 {
            found = found * 10 + left * 10 / under;
            left = left * 10 % under;
        }
        found
    };
    let eight = 8 * (2 * steps).pow(2);
    let (above, below) = (2 * n + 1, 2 * n - 1);
    parts(eight, above * above) < PI && PI < parts(eight, below * below)
}

/// The text has `2 sqrt(2 / pi)` rounded to 16 digits, and the bf16 and the f32 nearest to these
/// are those nearest to the number. One unit more or less in the last place of each is refused.
#[test]
fn the_characters_of_the_root() {
    let root = Number::TwiceRootOfTwoOverPi;
    for element in ALL {
        let mut text = String::new();
        let said = put_constant(&mut text, root, element);
        let mut b = ModuleBuilder::new(MeshShape { chips: 1 }, vec![]).expect("fits");
        assert_eq!(b.constant(root, element, &[]).is_ok(), said);
        assert_eq!(said, matches!(element, Element::Bf16 | Element::F32));
        if !said {
            continue;
        }
        let digits = text
            .strip_suffix("e0")
            .expect("no exponent")
            .replace('.', "");
        assert_eq!(digits.len(), 16);
        let read: f64 = text.parse().expect("a number");
        // The nearest of a format with so many steps between 1 and 2.
        let nearest = |steps: u32| (read * f64::from(steps)).round() as u128;
        for (n, steps) in [
            (digits.parse().expect("digits"), 10u128.pow(15)),
            (nearest(1 << 7), 1 << 7),
            (nearest(1 << 23), 1 << 23),
        ] {
            assert!(is_nearest_to_the_root(n, steps), "{n} of {steps}");
            assert!(!is_nearest_to_the_root(n - 1, steps), "{n} - 1 of {steps}");
            assert!(!is_nearest_to_the_root(n + 1, steps), "{n} + 1 of {steps}");
        }
    }
}

#[test]
fn the_root_on_a_chip() {
    for element in [Element::Bf16, Element::F32] {
        let wanted = [vec![2.0 * std::f64::consts::FRAC_2_PI.sqrt(); 2]];
        on_one_chip(
            &named("constant-root", element),
            &[],
            &wanted,
            half_step(element),
            |b, _| {
                Ok(vec![b.constant(
                    Number::TwiceRootOfTwoOverPi,
                    element,
                    &[2],
                )?])
            },
        );
    }
}

#[test]
fn minus_infinity_is_below_every_number() {
    for element in [Element::Bf16, Element::F32] {
        let low = -(2f64.powi(127));
        let x = given(element, &[2], [low, 5.0]);
        let wanted = [vec![f64::NEG_INFINITY; 2], vec![low, 5.0]];
        on_one_chip(
            &named("minus-infinity", element),
            &[x],
            &wanted,
            0.0,
            |b, v| {
                let below = b.constant(Number::MinusInfinity, element, &[2])?;
                Ok(vec![
                    below,
                    b.binary(BinaryOperation::Maximum, below, v[0])?,
                ])
            },
        );
    }
}
