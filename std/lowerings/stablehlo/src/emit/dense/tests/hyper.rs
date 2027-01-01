//! The copies of the hidden row and their mixing, against the formulas of
//! `coral/std/ops/hyper-connections` in f64. The formats are those of DeepSeek-V4's contracts: the
//! copies in bf16, or in f32 here as well, and the matrix, the scales, the offsets and the weights
//! of the copies in f32.
use super::gated_attention::uneven;
use super::{check, flat, module, result_of, rows, steps, In, Shape, BF16};
use crate::ir::Element::{self, Bf16, F16, F32, I32};
use crate::why::EmitError;

/// The format words with their elements, and the limit of each for an operator that is off by
/// `exact_to` in f32.
fn formats(exact_to: f64) -> [(&'static str, u64, Element, f64); 2] {
    [
        ("bf16", 0, Bf16, BF16 + exact_to),
        ("f32", 1, F32, exact_to),
    ]
}

/// A result by another rule is far outside the limit.
fn is_far(name: &str, wanted: &[f64], other: &[f64], limit: f64) {
    let far = |(a, b): (&f64, &f64)| (a - b).abs() / a.abs().max(1.0) > 10.0 * limit;
    assert!(wanted.iter().zip(other).any(far), "{name}: not seen");
}

/// How many copies, how many numbers each, and how many items.
const SIZES: (usize, usize, usize) = (4, 6, 2);
/// The epsilon under the root, and that of the weights.
const EPSILONS: [f64; 2] = [1.0 / 64.0, 1.0 / 32.0];
/// Their words.
const WORDS: [u64; 4] = [1, 64, 1, 32];

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// The products of an item's copies with the rows of `f`, over the root of their mean square.
fn levels(x: &[f64], f: &[f64]) -> Vec<f64> {
    let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let root = (mean + EPSILONS[0]).sqrt();
    let one = |row: &[f64]| row.iter().zip(x).map(|(a, b)| a * b).sum::<f64>() / root;
    f.chunks(x.len()).map(one).collect()
}

/// Each number over the sum of its column, or of its row, and the epsilon.
fn halved(a: &[f64], k: usize, columns: bool) -> Vec<f64> {
    let sum = |i: usize| -> f64 {
        let along = |j: usize| {
            if columns {
                a[j * k + i % k]
            } else {
                a[i / k * k + j]
            }
        };
        (0..k).map(along).sum()
    };
    (0..k * k).map(|i| a[i] / (sum(i) + EPSILONS[1])).collect()
}

/// The matrix of an item after `rounds` divisions by columns, with one by rows between each two.
fn balanced(levels: &[f64], k: usize, rounds: usize) -> Vec<f64> {
    let mut a = vec![];
    for row in levels.chunks(k) {
        let all: f64 = row.iter().map(|v| v.exp()).sum();
        a.extend(row.iter().map(|v| v.exp() / all + EPSILONS[1]));
    }
    a = halved(&a, k, true);
    for _ in 1..rounds {
        a = halved(&halved(&a, k, false), k, true);
    }
    a
}

/// What `coral/hyper-weights` gives an item.
fn weights(x: &[f64], [f, scale, base]: [&[f64]; 3], k: usize, rounds: usize) -> Vec<f64> {
    let part = |i: usize| (i / k).min(2);
    let z: Vec<f64> = (0..)
        .zip(levels(x, f))
        .map(|(i, v)| v * scale[part(i)] + base[i])
        .collect();
    let mut made: Vec<f64> = z[..k].iter().map(|v| sigmoid(*v) + EPSILONS[1]).collect();
    made.extend(z[k..2 * k].iter().map(|v| 2.0 * sigmoid(*v)));
    made.extend(balanced(&z[2 * k..], k, rounds));
    made
}

/// Numbers between -1 and 1 or so.
fn small(n: usize, seed: usize) -> Vec<f64> {
    uneven(n, seed).iter().map(|v| v / 8.0).collect()
}

#[test]
fn the_weights_of_the_copies_and_their_matrix() {
    let (k, width, items) = SIZES;
    let (all, many) = (k * width, (2 + k) * k);
    let (x, f) = (uneven(items * all, 41), small(many * all, 42));
    let (scale, base) = ([0.5, 0.75, 1.5], small(many, 43));
    let of = |f: &[f64], scale: &[f64], rounds: usize| -> Vec<f64> {
        let one = |x: &[f64]| weights(x, [f, scale, &base], k, rounds);
        x.chunks(all).flat_map(one).collect()
    };
    for rounds in [1, 3, 20] {
        for (bits, format, element, limit) in formats(steps(400)) {
            let wanted = of(&f, &scale, rounds);
            let name = format!("hyper-weights-{rounds}-{bits}");
            if element == F32 {
                is_far(&name, &wanted, &of(&f, &[0.75, 0.5, 1.5], rounds), limit);
                if rounds == 3 {
                    is_far(&name, &wanted, &of(&f, &scale, 2), limit);
                }
            }
            let given = [
                rows(element, items as u64, &x),
                flat(F32, &[many as u64, all as u64], &f),
                flat(F32, &[3], &scale),
                flat(F32, &[many as u64], &base),
            ];
            let [a, b, c, d] = WORDS;
            let words = [k as u64, width as u64, rounds as u64, a, b, c, d, format];
            let id = "coral/hyper-weights";
            check(&name, id, &words, items as u64, &given, wanted, limit);
        }
    }
}

#[test]
fn the_weights_behind_the_last_layer() {
    let (k, width, items) = SIZES;
    let all = k * width;
    let (x, f) = (uneven(items * all, 44), small(k * all, 45));
    let (scale, base) = ([1.25], small(k, 46));
    let last = |x: &[f64]| -> Vec<f64> {
        let one = |(v, b): (f64, &f64)| sigmoid(v * scale[0] + b) + EPSILONS[1];
        levels(x, &f).into_iter().zip(&base).map(one).collect()
    };
    let wanted: Vec<f64> = x.chunks(all).flat_map(last).collect();
    for (bits, format, element, limit) in formats(steps(200)) {
        let given = [
            rows(element, items as u64, &x),
            flat(F32, &[k as u64, all as u64], &f),
            flat(F32, &[1], &scale),
            flat(F32, &[k as u64], &base),
        ];
        let [a, b, c, d] = WORDS;
        let words = [k as u64, width as u64, a, b, c, d, format];
        let (name, wanted) = (format!("hyper-last-{bits}"), wanted.clone());
        let id = "coral/hyper-last";
        check(&name, id, &words, items as u64, &given, wanted, limit);
    }
}

#[test]
fn the_sum_of_the_copies_by_their_weights() {
    let (k, width, items) = SIZES;
    let (x, g) = (uneven(items * k * width, 47), small(items * k, 48));
    let mut wanted = vec![];
    for i in 0..items {
        for e in 0..width {
            let term = |j: usize| g[i * k + j] * x[(i * k + j) * width + e];
            wanted.push((0..k).map(term).sum());
        }
    }
    for (bits, format, element, limit) in formats(steps(64)) {
        let given = [rows(element, items as u64, &x), rows(F32, items as u64, &g)];
        let words = [k as u64, width as u64, format];
        let (name, wanted) = (format!("hyper-in-{bits}"), wanted.clone());
        let id = "coral/hyper-in";
        check(&name, id, &words, items as u64, &given, wanted, limit);
    }
}

#[test]
fn the_copies_behind_a_half_of_a_layer() {
    let (k, width, items) = SIZES;
    let (y, x) = (uneven(items * width, 49), uneven(items * k * width, 50));
    let (g, m) = (small(items * k, 51), small(items * k * k, 52));
    let of = |by_columns: bool| -> Vec<f64> {
        let mut made = vec![];
        for i in 0..items {
            for (p, e) in (0..k).flat_map(|p| (0..width).map(move |e| (p, e))) {
                let number = |j: usize| if by_columns { (j, p) } else { (p, j) };
                let old = |j: usize| {
                    let (a, b) = number(j);
                    m[(i * k + a) * k + b] * x[(i * k + j) * width + e]
                };
                made.push(g[i * k + p] * y[i * width + e] + (0..k).map(old).sum::<f64>());
            }
        }
        made
    };
    for (bits, format, element, limit) in formats(steps(64)) {
        let (name, wanted) = (format!("hyper-out-{bits}"), of(true));
        is_far(&name, &wanted, &of(false), limit);
        let each = |of: Element, numbers: &[f64]| rows(of, items as u64, numbers);
        let given = [
            each(element, &y),
            each(element, &x),
            each(F32, &g),
            each(F32, &m),
        ];
        let words = [k as u64, width as u64, format];
        let id = "coral/hyper-out";
        check(&name, id, &words, items as u64, &given, wanted, limit);
    }
}

/// An epsilon of 0, no round, no copy, a word too few and inputs of another length.
#[test]
fn copies_that_do_not_fit_are_refused() {
    let refused = |id: &str, words: &[u64], inputs: &[In]| {
        let made = module(id, words, 2, inputs);
        assert!(made.is_err(), "{id} {words:?}");
    };
    let row = |n: usize| rows(Bf16, 2, &vec![1.0; 2 * n]);
    let one = |shape: &[u64]| {
        let n: u64 = shape.iter().product();
        flat(Bf16, shape, &vec![1.0; n as usize])
    };
    let read = || [row(6), one(&[8, 6]), one(&[3]), one(&[8])];
    let (weights, into, out) = ("coral/hyper-weights", "coral/hyper-in", "coral/hyper-out");
    assert!(module(weights, &[2, 3, 2, 1, 4, 1, 8, 0], 2, &read()).is_ok());
    refused(weights, &[2, 3, 2, 0, 4, 1, 8, 0], &read());
    refused(weights, &[2, 3, 2, 1, 4, 0, 8, 0], &read());
    refused(weights, &[2, 3, 0, 1, 4, 1, 8, 0], &read());
    refused(weights, &[2, 3, 2, 1, 4, 1, 8, 2], &read());
    refused(weights, &[2, 3, 2, 1, 4, 1, 8], &read());
    refused(weights, &[3, 2, 2, 1, 4, 1, 8, 0], &read());
    refused(into, &[2, 3, 0], &[row(6), row(3)]);
    refused(into, &[2, 3, 0], &[row(5), row(2)]);
    refused(out, &[0, 3, 0], &[row(3), row(0), row(0), row(0)]);
    refused(out, &[2, 3, 0], &[row(3), row(6), row(2), row(2)]);
}

/// One operator as a contract asks it: its id, its words and its inputs, and the length and the
/// format of a row of its result.
type Asked<'a> = (&'a str, &'a [u64], &'a [Shape<'a>], u64, Element);

/// **The operators as DeepSeek-V4's contracts ask them**, by their own words, lengths and formats,
/// at both step sizes: each gives a row of the format that its word names.
#[test]
fn the_sizes_and_formats_of_v4_are_taken() {
    let epsilons = [1, 1_000_000, 1, 1_000_000];
    let [a, b, c, d] = epsilons;
    for items in [32, 1024] {
        let (copies, row) = (&[items, 4 * 4096], &[items, 4096]);
        let (four, matrix) = (&[items, 4], &[items, 16]);
        let asked: [Asked; 4] = [
            (
                "coral/hyper-weights",
                &[4, 4096, 20, a, b, c, d, 1],
                &[
                    (Bf16, Ok(copies)),
                    (F32, Err(&[24, 4 * 4096])),
                    (F32, Err(&[3])),
                    (F32, Err(&[24])),
                ],
                24,
                F32,
            ),
            (
                "coral/hyper-last",
                &[4, 4096, a, b, c, d, 1],
                &[
                    (Bf16, Ok(copies)),
                    (F32, Err(&[4, 4 * 4096])),
                    (F32, Err(&[1])),
                    (F32, Err(&[4])),
                ],
                4,
                F32,
            ),
            (
                "coral/hyper-in",
                &[4, 4096, 0],
                &[(Bf16, Ok(copies)), (F32, Ok(four))],
                4096,
                Bf16,
            ),
            (
                "coral/hyper-out",
                &[4, 4096, 0],
                &[
                    (Bf16, Ok(row)),
                    (Bf16, Ok(copies)),
                    (F32, Ok(four)),
                    (F32, Ok(matrix)),
                ],
                4 * 4096,
                Bf16,
            ),
        ];
        for (id, words, inputs, length, element) in asked {
            let made = result_of(id, words, items, inputs);
            let made = made.unwrap_or_else(|why| panic!("{id} at {items} rows: {why:?}"));
            let made = made.expect("an operator of this family");
            assert_eq!((made.element, made.shape), (element, vec![items, length]));
        }
    }
}

/// A matrix in the format of the copies is taken too; one in a format that no product is made in is
/// refused, and so are copies that are no floats, each by its words.
#[test]
fn copies_and_matrices_of_other_formats() {
    let made = |copies: Element, matrix: Element| {
        let inputs: [Shape; 4] = [
            (copies, Ok(&[2, 6])),
            (matrix, Err(&[8, 6])),
            (F32, Err(&[3])),
            (F32, Err(&[8])),
        ];
        let words = [2, 3, 2, 1, 4, 1, 8, 1];
        result_of("coral/hyper-weights", &words, 2, &inputs)
    };
    for (copies, matrix) in [(Bf16, Bf16), (Bf16, F32), (F32, Bf16), (F32, F32)] {
        assert!(
            matches!(made(copies, matrix), Ok(Some(_))),
            "{copies:?}, {matrix:?}"
        );
    }
    for (copies, matrix) in [(Bf16, F16), (F16, F32), (I32, F32)] {
        match made(copies, matrix) {
            Err(EmitError::Shape { why, .. }) => {
                assert!(why.contains("neither in bf16 nor in f32"), "{why}")
            }
            other => panic!("{copies:?}, {matrix:?}: {other:?}"),
        }
    }
}
