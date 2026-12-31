//! The experts' value against a case by hand and against the formula that a walk of the model's
//! graph is held by; and a kernel as an H100's makes it, which the rule has to take in every row.
#![allow(clippy::expect_used, reason = "test helpers fail the test loudly")]
use super::*;
use crate::inputs::shown::{coded_weight, Made};
use crate::inputs::{of, PortNumbers};
use crate::judge::ops::relation;
use crate::oracle::cuts::by_unit;
use crate::oracle::{judge_node_by, node, one_tensor, Op};

/// The words of eight experts of which four are here from the third on, two a row: 256 numbers, 128
/// inside, and a product of 128 beside them; in a card's form (1) or the checkpoint's (0).
const fn small(form: u64) -> [u64; 15] {
    [8, 2, 256, 128, 10, 1, 128, 33, 32, 2, 4, 0, form, 117, 128]
}

/// Numbers from 0 up to but not including `below`, in no order.
fn whole(seed: u64, n: usize, below: u64) -> Vec<f64> {
    let one = |i: usize| {
        let z = (seed << 40 ^ i as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % below) as f64
    };
    (0..n).map(one).collect()
}

/// **A unit of the operator with the words `words`**, 14 or 15 of them, with made matrices: every
/// code, and scales side by side that are up to 16 times apart.
pub(crate) fn made(words: &[u64]) -> Made {
    let op = of_words(words).expect("the words");
    let codes = op.count * op.inner * op.width;
    let first = if op.tiled { 4.0 } else { 4.0 + op.shift as f64 };
    let scales = |seed, n| whole(seed, n, 5).iter().map(|x| x + first).collect();
    let mut ports = vec![
        (Elem::Bf16, None),
        (Elem::I32, None),
        (Elem::F32, None),
        (Elem::U8, Some(whole(1, codes, 256))),
        (Elem::U8, Some(scales(2, 2 * codes / op.block))),
        (Elem::U8, Some(whole(3, codes / 2, 256))),
        (Elem::U8, Some(scales(4, codes / op.block))),
    ];
    if let Some(n) = op.shared {
        ports.extend([
            (Elem::Scaled, None),
            (Elem::Scaled, Some(coded_weight(op.width, n, 1.0 / 4096.0))),
        ]);
    }
    Made {
        id: op.id(),
        words: words.to_vec(),
        ports,
        out: Elem::Bf16,
        largest: None,
    }
}

/// What the ports of `unit` hold in each of its rows, as it is read from what is stored, by the
/// row's name.
fn laid(unit: &Made) -> Vec<(String, Vec<Vec<f64>>)> {
    let sets = of(unit.id, &unit.words, unit).expect("rows");
    let port = |(p, x): (usize, &PortNumbers)| match x {
        PortNumbers::Of(x) => x
            .iter()
            .flat_map(|x| unit.ports[p].0.values(&unit.ports[p].0.encode(*x)))
            .collect(),
        _ => unit.ports[p].1.clone().expect("a weight"),
    };
    sets.iter()
        .flat_map(|set| &set.cases)
        .map(|row| {
            let ports = row.items[0].iter().enumerate().map(port).collect();
            (row.name.clone(), ports)
        })
        .collect()
}

fn of_row(row: &[Vec<f64>]) -> Vec<Members<'_>> {
    row.iter().map(|x| one_tensor(x)).collect()
}

/// **By hand**: one expert of two numbers inside, `x = [4, 12]`, the gates `x`, the ups `2 x`, and
/// the last matrix `[1, 1], [1, -1]`. Over the scale `2^-5` both numbers are codes, so nothing is
/// rounded first. Gates `4` and `10` (cut), ups `8` and `10` (cut): `silu(4) 8 = 31.42444`,
/// `silu(10) 10 = 99.99546`. The scale is `99.99546 / 448 = 0.2232042`, the first number is 140.788
/// of them, and the codes there go in steps of 16: 144, which is `32.14140`. With the share a half,
/// `66.06843` and `-33.92703`.
#[test]
fn a_case_worked_out_by_hand() {
    let words = [2, 1, 2, 2, 10, 1, 2, 33, 2, 0, 1, 0, 0, 117];
    // The code 2 is the number 1, 4 is 2 and 10 is -1; the first of a byte is its low half. The
    // scale 127 is 1.
    let both = [0x02, 0x20, 0x04, 0x40].map(f64::from);
    let down = [0x22, 0xa2].map(f64::from);
    let row = |ids: f64, scale: f64| {
        let ports = [
            vec![4.0, 12.0],
            vec![ids],
            vec![0.5],
            both.to_vec(),
            vec![scale; 4],
            down.to_vec(),
            vec![127.0; 2],
        ];
        let op = of_words(&words).expect("the words");
        op.value(&of_row(&ports))
    };
    let value = row(0.0, 127.0).expect("a value").values;
    for (got, want) in value.iter().zip([66.068_43, -33.927_03]) {
        assert!((got - want).abs() < 1e-4, "{value:?}");
    }
    assert_eq!(value.len(), 2);
    // The second expert's matrices are not here.
    assert_eq!(row(1.0, 127.0).expect("a value").values, [0.0, 0.0]);
    // The operator has no value for a choice of no expert, and none for a byte outside of its
    // twelve scales.
    for (ids, scale) in [(2.0, 127.0), (-1.0, 127.0), (0.0, 117.0), (0.0, 130.0)] {
        assert!(row(ids, scale).is_err(), "{ids} {scale}");
    }
    assert!(row(0.0, 118.0).is_ok() && row(0.0, 129.0).is_ok());
}

/// The formula that the walks of the model's graph go by gives the same, in both forms, with and
/// without the product.
#[test]
fn the_value_is_the_one_of_the_graphs_walk() {
    for words in [small(0), small(1)] {
        for words in [&words[..], &words[..14]] {
            let unit = made(words);
            for (name, row) in laid(&unit) {
                let ins: Vec<Vec<&[f64]>> = row.iter().map(|x| vec![&x[..]]).collect();
                let want =
                    coral_operator_values::value(unit.id, words, &ins).expect("the operator");
                let op = of_words(words).expect("the words");
                let got = op.value(&of_row(&row)).expect("a value");
                let largest = want.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                for (got, want) in got.values.iter().zip(&want) {
                    assert!(
                        (got - want).abs() <= 1e-12 * largest,
                        "{} {name}: {got} for {want}",
                        unit.id
                    );
                }
            }
        }
    }
}

/// `x` as 16 bits hold it.
fn short(x: f64) -> f64 {
    Elem::Bf16.round(x)
}

/// **A product as an H100's kernel stores it**: the columns dealt to `parts` blocks, each one's sum
/// by the card's own unit, stored in 16 bits, and one added to the other there.
fn stored_product(w: &[f64], x: &[f64], parts: usize) -> f64 {
    let columns = w.len().div_ceil(128).div_ceil(parts) * 128;
    let sum = |(w, x): (&[f64], &[f64])| {
        let exact = || w.iter().zip(x).map(|(w, x)| w * x).sum();
        short(by_unit(x, w).unwrap_or_else(exact))
    };
    w.chunks(columns)
        .zip(x.chunks(columns))
        .map(sum)
        .reduce(|all, part| short(all + part))
        .unwrap_or(0.0)
}

/// **The whole as the served kernels make it**, launch by launch: gate and up stored in 16 bits,
/// `silu` and the second rounding in 32, each expert's result in 16, their sum, the product beside
/// them, and the sum of both.
fn as_the_card(op: &ExpertsOp, row: &[Vec<f64>], parts: usize) -> Vec<f64> {
    let args = of_row(row);
    let of = op.operands(&args, 0).expect("the operands");
    let x = by_powers(of.x.values, op.group, op.least).expect("numbers");
    let places = op.places(of.ids.values).expect("a choice");
    let mut out = vec![0.0f32; op.width];
    for (place, share) in places.iter().zip(of.shares.values) {
        let Some(place) = *place else { continue };
        let mut w = vec![0.0; op.width];
        let mut product = |r: usize| {
            of.both.row(place, r, &mut w).expect("scales");
            stored_product(&w, &x, parts) as f32
        };
        let limit = op.limit as f32;
        let act: Vec<f32> = (0..op.inner)
            .map(|i| {
                let gate = product(i).min(limit);
                gate / (1.0 + (-gate).exp()) * product(op.inner + i).clamp(-limit, limit)
            })
            .collect();
        let inside: Vec<f64> = act
            .chunks(op.group)
            .flat_map(|g| {
                let top = g.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                let scale = (top * (1.0 / 448.0)).max(1e-30);
                g.iter()
                    .map(move |x| f64::from(e4m3_val(e4m3_bits(x / scale))) * f64::from(scale))
            })
            .collect();
        let mut w = vec![0.0; op.inner];
        for (o, out) in out.iter_mut().enumerate() {
            of.downs.row(place, o, &mut w).expect("scales");
            *out += *share as f32 * stored_product(&w, &inside, parts) as f32;
        }
    }
    let mut out: Vec<f64> = out.into_iter().map(|x| short(f64::from(x))).collect();
    if let Some([row, weight]) = of.shared {
        let weight = weight.values.chunks_exact(row.values.len());
        out.iter_mut()
            .zip(weight)
            .for_each(|(out, w)| *out = short(*out + stored_product(w, row.values, 1)));
    }
    out
}

/// **A kernel as the served ones is right in every row**, and by how much: at a size where
/// thousands of numbers fall beside the middle of two codes, with one block a sum and with eight.
/// Beside it what the rule is for: held to a sum's plain line of two units and a 256th of the row's
/// largest number, the same results are refused.
#[test]
fn a_kernel_as_an_h100s_is_taken_in_every_row() {
    let words = [16, 6, 1024, 512, 10, 1, 128, 33, 32, 4, 8, 0, 1, 117, 512];
    let unit = made(&words);
    let (op, _) = Op::from_attributes(unit.id, &words).expect("the words");
    let experts = of_words(&words).expect("the words");
    let rel = relation(&op, Elem::Bf16).expect("a rule");
    let (mut worst, mut plain) = (0.0f64, 0);
    for (name, row) in laid(&unit) {
        let right = node(&op, &of_row(&row)).expect("a value");
        let largest = right.values.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        for parts in [1, 8] {
            let got = as_the_card(&experts, &row, parts);
            let bytes: Vec<u8> = got.iter().flat_map(|x| Elem::Bf16.encode(*x)).collect();
            let inputs: Vec<[&[f64]; 1]> = row.iter().map(|x| [&x[..]]).collect();
            let inputs: Vec<&[&[f64]]> = inputs.iter().map(|x| &x[..]).collect();
            let said = judge_node_by(rel, &op, Elem::Bf16, &bytes, &right, &inputs, None);
            assert!(said.refusal.is_none(), "{name}, {parts} parts: {said:?}");
            let far = |(got, (v, also)): (&f64, (&f64, &f64))| {
                let unit = 2.0 * v.abs() / 128.0;
                let off = (got - v).abs();
                (
                    off / (also + unit).max(f64::MIN_POSITIVE),
                    off > unit + largest / 256.0,
                )
            };
            let all: Vec<(f64, bool)> = got
                .iter()
                .zip(right.values.iter().zip(&right.also))
                .map(far)
                .collect();
            let most = all.iter().fold(0.0f64, |m, x| m.max(x.0));
            let out = all.iter().filter(|x| x.1).count();
            let share = right.also.iter().sum::<f64>()
                / right
                    .values
                    .iter()
                    .map(|x| x.abs())
                    .sum::<f64>()
                    .max(f64::MIN_POSITIVE);
            println!("{name}, {parts} parts: at most {most:.3} of what is allowed, which is {share:.4} of a number; {out} outside of a sum's plain line");
            worst = worst.max(most);
            plain += out;
        }
    }
    assert!(worst > 0.05 && worst < 0.7, "{worst}");
    assert!(plain > 0);
}
