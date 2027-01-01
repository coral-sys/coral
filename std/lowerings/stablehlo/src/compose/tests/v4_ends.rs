//! What stands behind V4's last layer, over eight chips. Each chip mixes its own copy of a row's
//! four copies into one, norms it and multiplies it by its part of the words; the parts stand side
//! by side, and the token stays on chip 0, from which the next step takes it. In a step with
//! prompts the first program ends with the normed rows, and a second one picks the few that a token
//! is asked of: Llama's picked head, whose numbers `ranks.rs` has. Here is its text at V4's sizes.
use super::by_hand::Hand;
use super::feed_word::leave;
use super::ranks::settings_bounds_of;
use super::rows::each_row;
use super::row;
use crate::cases::{shown, write_case, write_text};
use crate::emit::dense::tests::sample::{token, Asked, PLAIN};
use crate::ir::Element::{self, Bf16, F32, I32, I64, U16, U32};
use coral_plan_schema::data::{OpKindWire, OperandWire};
use coral_plan_schema::ids::BufferIxWire;

const CHIPS: usize = 8;
const COPIES: usize = 4;

/// The sizes of an end: items, numbers of a row, a chip's words.
#[derive(Clone, Copy)]
struct Sizes {
    items: usize,
    width: usize,
    own: usize,
}

const SMALL: Sizes = Sizes {
    items: 16,
    width: 6,
    own: 3,
};
/// A step of 32 rows of the model.
const REAL: Sizes = Sizes {
    items: 32,
    width: 4096,
    own: 16_160,
};

fn n(x: usize) -> u64 {
    x as u64
}

/// The epsilons as V4 has them, one over a million: under the root of the mixing and of the norm,
/// and behind the sigmoid.
const EPSILON: f64 = 1e-6;

/// An array of this shape on each chip.
fn each(h: &mut Hand, element: Element, shape: &[u64]) -> Vec<BufferIxWire> {
    let one = |chip| {
        let b = h.array(element, shape);
        h.on_chip(b.0 as usize, chip);
        b
    };
    (0..CHIPS).map(one).collect()
}

/// The arrays that each chip has of the mixing: the copies, their matrix, the scale, the offsets,
/// and the norm's weight.
struct Mixing([Vec<BufferIxWire>; 5]);

fn mixing(h: &mut Hand, z: Sizes) -> Mixing {
    let all = n(COPIES * z.width);
    Mixing([
        each(h, U16, &[n(z.items), all]),
        each(h, F32, &[n(COPIES), all]),
        each(h, F32, &[1]),
        each(h, F32, &[n(COPIES)]),
        each(h, Bf16, &[n(z.width)]),
    ])
}

/// Each chip's normed row: the weights of the copies, their sum, the norm.
fn normed(h: &mut Hand, z: Sizes, of: &Mixing) -> Vec<OperandWire> {
    let (k, w) = (COPIES, z.width);
    let one = |chip: usize| {
        let [copies, matrix, scale, base, weight] = &of.0;
        let copies = h.row(copies[chip], Bf16, (k * w) as i64);
        let args = [
            copies.clone(),
            h.shared(matrix[chip], F32, 0, (k * k * w) as i64),
            h.shared(scale[chip], F32, 0, 1),
            h.shared(base[chip], F32, 0, k as i64),
        ];
        let words = [n(k), n(w), 1, 1_000_000, 1, 1_000_000, 1];
        let by = h.node("coral/hyper-last", &words, &args, k as i64);
        let mixed = h.node("coral/hyper-in", &[n(k), n(w), 0], &[copies, by], w as i64);
        let args = [mixed, h.shared(weight[chip], Bf16, 0, w as i64)];
        h.node(
            "coral/rms-norm",
            &[1, n(w), 1, 1_000_000, 0],
            &args,
            w as i64,
        )
    };
    (0..CHIPS).map(one).collect()
}

/// The end of a first program: it leaves the normed rows, one array a chip.
fn rows_end(z: Sizes, left: Element) -> Hand {
    let mut h = Hand::new(z.items as i64, 0);
    let of = mixing(&mut h, z);
    let out = each(&mut h, left, &[n(z.items), n(z.width)]);
    for (out, row) in out.into_iter().zip(normed(&mut h, z, &of)) {
        h.store(out, Bf16, z.width as i64, row);
    }
    h
}

/// The token of each row, from each chip's part of the words.
fn drawn(h: &mut Hand, z: Sizes, rows: Vec<OperandWire>, asked: [BufferIxWire; 2]) {
    let [settings, position] = asked;
    let weights = each(h, Bf16, &[n(z.own), n(z.width)]);
    let tokens = each(h, I64, &[n(z.items)]);
    let mut parts = vec![];
    for (row, weight) in rows.into_iter().zip(weights) {
        let weight = h.shared(weight, Bf16, 0, (z.own * z.width) as i64);
        let words = [1, n(z.own), n(z.width), 0];
        parts.push(h.node("coral/matmul", &words, &[row, weight], z.own as i64));
    }
    let widths = [vec![1], vec![n(z.own); CHIPS]].concat();
    let all = h.node("coral/concat", &widths, &parts, (CHIPS * z.own) as i64);
    let args = [all, h.row(settings, U32, 7), h.row(position, I64, 1)];
    let one = h.node("coral/sample", &[n(CHIPS * z.own)], &args, 1);
    *h.kinds.last_mut().expect("the choice") = OpKindWire::Discrete;
    leave(h, &tokens, one);
    h.event().int_pre.extend(settings_bounds_of(settings));
}

fn asked_arrays(h: &mut Hand, items: usize) -> [BufferIxWire; 2] {
    [h.array(U32, &[n(items), 7]), h.array(I64, &[n(items)])]
}

/// The end of the one program of a step without prompts.
fn token_end(z: Sizes) -> Hand {
    let mut h = Hand::new(z.items as i64, 0);
    let asked = asked_arrays(&mut h, z.items);
    let of = mixing(&mut h, z);
    let rows = normed(&mut h, z, &of);
    drawn(&mut h, z, rows, asked);
    h
}

/// The second program: the rows that `z.items` picks name out of `from` normed ones.
fn picked_end(z: Sizes, from: usize) -> Hand {
    let mut h = Hand::new(z.items as i64, 0);
    let table = h.array(I32, &[n(z.items)]);
    let asked = asked_arrays(&mut h, z.items);
    let normed = each(&mut h, U16, &[n(from), n(z.width)]);
    let one = |b: BufferIxWire| h.picked(b, Bf16, z.width as i64, table, from as i64);
    let rows = normed.into_iter().map(one).collect();
    drawn(&mut h, z, rows, asked);
    h
}

/// Numbers in eighths between -3 and 3, other ones for each seed: bf16 has each.
fn eighths(count: usize, seed: usize) -> Vec<f64> {
    let one = |i: usize| ((i * i * 7 + i * 13 + seed * 29) % 49) as f64 / 8.0 - 3.0;
    (0..count).map(one).collect()
}

/// The model's end by its formulas: a row's four copies mixed by `sigmoid(z) + epsilon`, `z` the
/// copies' products over the root of their mean square, then the norm.
fn normed_by_formula(x: &[f64], z: Sizes, [f, scale, base, weight]: [&[f64]; 4]) -> Vec<f64> {
    let root = |v: &[f64]| (v.iter().map(|a| a * a).sum::<f64>() / v.len() as f64 + EPSILON).sqrt();
    let under = root(x);
    let by = |c: usize| {
        let product: f64 = row(f, x.len(), c).iter().zip(x).map(|(a, b)| a * b).sum();
        1.0 / (1.0 + (-(product / under * scale[0] + base[c])).exp()) + EPSILON
    };
    let by: Vec<f64> = (0..COPIES).map(by).collect();
    let mixed: Vec<f64> = (0..z.width)
        .map(|e| (0..COPIES).map(|c| by[c] * x[c * z.width + e]).sum())
        .collect();
    let under = root(&mixed);
    mixed
        .iter()
        .zip(weight)
        .map(|(v, w)| v / under * w)
        .collect()
}

/// The numbers of the arrays of [`Mixing`], each the same on all chips, as `f64`.
fn numbers(z: Sizes) -> [Vec<f64>; 5] {
    let all = COPIES * z.width;
    let tenth = |v: Vec<f64>| v.iter().map(|x| x / 16.0).collect();
    [
        eighths(z.items * all, 1),
        tenth(eighths(COPIES * all, 2)),
        vec![0.75],
        eighths(COPIES, 3),
        eighths(z.width, 4).iter().map(|v| v.abs() + 0.5).collect(),
    ]
}

fn bits(x: &[f64]) -> Vec<f64> {
    super::bf16_bits(x)
}

/// **The first program's end**: every row mixed and normed, on each chip from its own copy.
#[test]
fn the_rows_behind_the_last_layer_are_mixed_and_normed() {
    let z = SMALL;
    let module = rows_end(z, Bf16).on(n(CHIPS)).expect("one text");
    let [x, f, scale, base, weight] = numbers(z);
    let all = COPIES * z.width;
    let of = |f: &[f64], scale: &[f64]| {
        each_row(z.items, |t| {
            normed_by_formula(row(&x, all, t), z, [f, scale, &base, &weight])
        })
    };
    let wanted = of(&f, &scale);
    // Three times a number is rounded to eight bits on its way, each by half of a 128th at most:
    // the mixed row, and what the norm gives, whose root moves with the row.
    let limit = 3.0 / 256.0;
    // The copies added alike, or mixed by the matrix of another order, are far off.
    let far = |other: &[f64]| {
        let one = |(a, b): (&f64, &f64)| (a - b).abs() / a.abs().max(1.0) > 4.0 * limit;
        wanted.iter().zip(other).any(one)
    };
    let turned: Vec<f64> = f.iter().rev().copied().collect();
    assert!(far(&of(&f, &[0.0])) && far(&of(&turned, &scale)));
    let on_all = |v: Vec<f64>| vec![v; CHIPS];
    let given = [bits(&x), f, scale, base, weight].map(on_all);
    write_case(
        "unit-v4-rows-end",
        &module,
        &given,
        &[on_all(wanted)],
        limit,
    );
}

/// How far two of a row's largest logits have to be apart for a token to be said: the limit of a
/// logit here, whose product adds one rounding.
const CLOSE: f64 = 1.0 / 16.0;

/// **The end of a step without prompts**: the same rows, and of each the token that the sampler
/// gives, greedy and drawn, on chip 0. The chips share the rows of the choice.
#[test]
fn a_step_without_prompts_ends_with_a_token() {
    let z = SMALL;
    let module = token_end(z).on(n(CHIPS)).expect("one text");
    let text = shown(&module);
    assert_eq!(text.matches("\"stablehlo.all_to_all\"").count(), 1);
    let [x, f, scale, base, weight] = numbers(z);
    let words = eighths(CHIPS * z.own * z.width, 5);
    let all = COPIES * z.width;
    let logits = |t: usize| -> Vec<f64> {
        let of = [&f[..], &scale, &base, &weight];
        let own = normed_by_formula(row(&x, all, t), z, of);
        let one = |w: &[f64]| w.iter().zip(&own).map(|(a, b)| a * b).sum::<f64>();
        words.chunks(z.width).map(one).collect()
    };
    // Every third row is greedy by its temperature, the next by its top-k, the third is drawn from
    // so small a share of the probability that the largest logit alone is left.
    let asked = |t: usize| Asked {
        temperature: [0.0, 1.0, 0.5][t % 3],
        top_k: [0, 1, 0][t % 3],
        top_p: [1.0, 1.0, 0.01][t % 3],
        stream: 50 + t as u64,
        position: 9 * t as i64,
        ..PLAIN
    };
    let mut clear = 0;
    let token_of = |t: usize| {
        let own = logits(t);
        let mut ranked = own.clone();
        ranked.sort_by(|a, b| b.partial_cmp(a).expect("numbers"));
        if ranked[0] - ranked[1] < CLOSE * ranked[0].abs().max(1.0) {
            return f64::NAN;
        }
        clear += 1;
        token(&own, &asked(t))
    };
    let tokens: Vec<f64> = (0..z.items).map(token_of).collect();
    assert!(
        clear >= 12,
        "of {} rows {clear} have a clear token",
        z.items
    );
    let other: std::collections::BTreeSet<u64> = tokens.iter().map(|t| t.to_bits()).collect();
    assert!(other.len() > 3, "the rows have few tokens between them");
    let on_all = |v: Vec<f64>| vec![v; CHIPS];
    let mut given = vec![
        on_all((0..z.items).flat_map(|t| asked(t).words()).collect()),
        on_all((0..z.items).map(|t| asked(t).position as f64).collect()),
    ];
    given.extend([bits(&x), f, scale, base, weight].map(on_all));
    given.push(words.chunks(z.own * z.width).map(<[f64]>::to_vec).collect());
    // The array of tokens goes in for good. What the seven others are left with means nothing.
    given.push(on_all(vec![0.0; z.items]));
    assert_eq!(module.inputs.len(), given.len());
    let mut left = vec![vec![f64::NAN; z.items]; CHIPS];
    left[0] = tokens;
    write_case("unit-v4-token-end", &module, &given, &[left], 0.0);
}

/// The texts at the model's sizes, for the compiler of the real chips: the end of a step of 32
/// rows, that of the first program of 1,024, and the second program behind it.
#[test]
fn the_ends_have_texts_at_the_models_sizes() {
    let long = Sizes {
        items: 1024,
        ..REAL
    };
    for (name, h, choices) in [
        ("text-v4-token-end-32", token_end(REAL), 1),
        ("text-v4-rows-end-1024", rows_end(long, U16), 0),
        ("text-v4-picked-end-32-of-1024", picked_end(REAL, 1024), 1),
    ] {
        let module = h.on(n(CHIPS)).expect(name);
        let text = shown(&module);
        let gathers = text.matches("\"stablehlo.all_to_all\"").count();
        assert_eq!(
            gathers, choices,
            "{name}: the chips share the rows of a choice"
        );
        write_text(name, &module);
    }
}
