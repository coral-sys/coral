//! The rounding against its exact rule (`coral/std/ops/quant`: `mx_scale`, `e4m3`), written
//! down in f64 here: the least power of two by doubling, and the nearest of all the format's
//! numbers. Every number is asked to be equal: the limits are 0. A zero's sign is not compared.
use super::super::{operator, OperatorInput};
use crate::cases::{builder, finish, given, on_one_chip, write_text};
use crate::ir::{Element, Order, Val};
use Element::{Bf16, F32};

/// The numbers of E4M3, from 0 up: the even codes at the even places.
fn numbers_of() -> Vec<f64> {
    let e4m3 = |c: i32| match c {
        0..8 => f64::from(c) / 512.0,
        _ => f64::from(8 + c % 8) * 2f64.powi(c / 8 - 10),
    };
    (0..=126).map(e4m3).collect()
}

/// Which of two equally near numbers is taken.
#[derive(Clone, Copy)]
enum Half {
    ToEven,
    /// Planted.
    Up,
}

/// The number of the format nearest to `v`.
fn nearest(of: &[f64], v: f64, half: Half) -> f64 {
    let mut best = 0;
    for k in 1..of.len() {
        let (far, near) = ((v.abs() - of[k]).abs(), (v.abs() - of[best]).abs());
        let tie = far == near && (k % 2 == 0 || matches!(half, Half::Up));
        if far < near || tie {
            best = k;
        }
    }
    of[best].copysign(v)
}

/// The rounded numbers, the codes and the scales of `x`, in groups.
fn exact(x: &[f64], group: usize, least: i32, half: Half) -> [Vec<f64>; 3] {
    let of = numbers_of();
    let largest = *of.last().expect("the largest number");
    let [mut rounded, mut codes, mut scales] = [vec![], vec![], vec![]];
    for g in x.chunks(group) {
        let most = g.iter().fold(0f64, |a, v| a.max(v.abs()));
        let mut scale = 2f64.powi(-least);
        while largest * scale < most {
            scale *= 2.0;
        }
        scales.push(scale);
        for v in g {
            let code = nearest(&of, v / scale, half);
            codes.push(code);
            // 2^128 is none of bf16's numbers, nor of f32's.
            let made = code * scale;
            rounded.push(if made.abs() < 2f64.powi(128) {
                made
            } else {
                f64::INFINITY.copysign(made)
            });
        }
    }
    [rounded, codes, scales]
}

/// Every finite number of bf16 up to `most`, on both sides of 0.
fn all_up_to(most: f64) -> Vec<f64> {
    let of = |bits: u32| f64::from(f32::from_bits(bits << 16));
    let mut all: Vec<f64> = (0..=0xffff).map(of).collect();
    all.retain(|x| x.is_finite() && x.abs() <= most);
    all
}

/// `x` in groups of 128 whose largest number is `most`, at another place in each.
fn beside(x: &[f64], most: f64) -> Vec<f64> {
    let mut made = vec![];
    for (i, some) in x.chunks(127).enumerate() {
        let mut group = some.to_vec();
        group.resize(127, 0.0);
        group.insert((i * 37) % 128, if i % 2 == 0 { most } else { -most });
        made.extend(group);
    }
    // Two groups a row.
    if made.len() % 256 != 0 {
        made.extend([0.0; 128]);
    }
    made
}

/// Case `name`: `rows` rows of `x`, by all three operators.
fn check(name: &str, (element, x, rows): (Element, &[f64], u64), (group, least): (u64, u64)) {
    let length = x.len() as u64 / rows;
    let wanted = exact(x, group as usize, least as i32, Half::ToEven);
    let input = given(element, &[rows, length], x);
    on_one_chip(name, &[input], &wanted, 0.0, |b, v| {
        let mut one = |id| {
            let words = [length, group, 8, least];
            let made = operator(b, id, &words, rows, &[OperatorInput::Rows(v[0])])?;
            Ok(made.expect("an operator of this crate"))
        };
        Ok(vec![
            one("coral/quant-mx")?,
            one("coral/mx-codes")?,
            one("coral/mx-scales")?,
        ])
    });
}

/// Every number alone in its group: so each is the largest once, and each scale that a row of bf16
/// can need is asked for.
#[test]
fn every_number_has_its_scale() {
    let all = all_up_to(f64::MAX);
    assert_eq!(all.len(), 65_280, "the finite numbers of bf16");
    for least in [22, 33, 42, 0, 57] {
        let name = format!("rounding-alone-8-{least}");
        check(&name, (Bf16, &all, 510), (1, least));
    }
}

/// Every number that a group can have beside its largest one: all codes, all halves between two
/// codes, all numbers under the least code.
#[test]
fn every_number_goes_to_the_nearest_and_a_half_to_the_even_one() {
    for (least, scale) in [(22, 0), (33, -33)] {
        let most = 448.0 * 2f64.powi(scale);
        let x = beside(&all_up_to(most), most);
        let wanted = exact(&x, 128, least, Half::ToEven);
        let faulty = exact(&x, 128, least, Half::Up);
        let off = wanted[1].iter().zip(&faulty[1]).filter(|(a, b)| a != b);
        // Half of the halves between two neighbours, on both sides of 0.
        assert_eq!(off.count(), numbers_of().len() / 2 * 2, "halves up");
        let name = format!("rounding-beside-8{scale}");
        let rows = x.len() as u64 / 256;
        check(&name, (Bf16, &x, rows), (128, least as u64));
    }
}

/// In f32 not every number can be asked: each half between two codes, and its two neighbours.
#[test]
fn a_row_of_f32_is_rounded_by_the_same_rule() {
    let mut x = vec![];
    for two in numbers_of().windows(2) {
        let half = ((two[0] + two[1]) / 2.0) as f32;
        for bits in [half.to_bits() - 1, half.to_bits(), half.to_bits() + 1] {
            x.extend([1.0, -1.0].map(|s| s * f64::from(f32::from_bits(bits))));
        }
    }
    let x = beside(&x, 448.0);
    check("rounding-f32-8", (F32, &x, 1), (128, 22));
}

/// A group of zeros, one under the least scale, one whose largest number just fits its scale and
/// one whose largest is the next number, which needs the scale after it; in two rows.
#[test]
fn a_group_is_scaled_by_its_largest_number() {
    let next = |x: f64| f64::from(f32::from_bits((x as f32).to_bits() + 0x1_0000));
    let fits = 448.0 * 2f64.powi(-10);
    let mut x = vec![];
    for most in [0.0, 2f64.powi(-30), fits, next(fits)] {
        // The last one is not 0, so that a scale taken from the next group is seen.
        x.extend([most, 0.0, -most / 2.0, most / 16.0]);
    }
    let scales = &exact(&x, 4, 22, Half::ToEven)[2];
    let wanted = [-22, -22, -10, -9].map(|e| 2f64.powi(e));
    assert_eq!(scales, &wanted, "the scales of the four groups");
    x.extend_from_within(..);
    check("rounding-groups", (Bf16, &x, 2), (4, 22));
}

/// What is no number stays none, and an infinity becomes none. A row beside them is as it was; of
/// the other numbers of their rows nothing is asked.
#[test]
fn a_sick_number_is_not_hidden() {
    let x = [
        f64::NAN,
        1.0,
        f64::INFINITY,
        1.0,
        1.0,
        f64::NEG_INFINITY,
        1.0,
        -2.0,
    ];
    let not = f64::NAN;
    for (at, id) in ["coral/quant-mx", "coral/mx-codes"].iter().enumerate() {
        let input = given(Bf16, &[4, 2], x);
        let wanted = vec![1.0, not, 1.0, not, not, 1.0, 0.0, 0.0];
        let name = format!("rounding-sick-{at}");
        on_one_chip(&name, &[input], &[wanted], 0.0, |b, v| {
            let made = operator(b, id, &[2, 1, 8, 22], 4, &[OperatorInput::Rows(v[0])])?;
            let made = made.expect("an operator of this crate");
            Ok(vec![b.compare(Order::Ne, made, made)?])
        });
    }
}

/// Another format is refused, and so are a least scale that the 183 doublings do not reach from and
/// a row that is no whole number of groups.
#[test]
fn what_is_not_proved_is_refused() {
    for words in [[4, 4, 4, 22], [4, 4, 8, 58], [4, 3, 8, 22]] {
        let mut b = builder(1, &[given(Bf16, &[1, 4], vec![])]);
        let made = operator(
            &mut b,
            "coral/quant-mx",
            &words,
            1,
            &[OperatorInput::Rows(Val(0))],
        );
        assert!(made.is_err(), "{words:?}");
    }
}

/// The texts at V4's own sizes, for the compiler of the real chips.
#[test]
fn the_texts_at_the_published_sizes() {
    for rows in [32, 1024] {
        for id in ["quant-mx", "mx-codes"] {
            let mut b = builder(1, &[given(Bf16, &[rows, 4096], vec![])]);
            let made = operator(
                &mut b,
                &format!("coral/{id}"),
                &[4096, 128, 8, 33],
                rows,
                &[OperatorInput::Rows(Val(0))],
            );
            let made = made.expect("a text").expect("an operator of this crate");
            write_text(&format!("size-{id}-{rows}"), &finish(b, vec![made]));
        }
    }
}
