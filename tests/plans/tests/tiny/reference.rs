//! The expected tokens, computed again by a straight-line program: every token recomputes the whole
//! sequence in 64 bits, and nothing is shared with the kernels or the plan.
use coral_test_plans::tiny::{weights, StoredTensor, CLIENTS};

const WIDTH: usize = 16;
const HEAD: usize = 8;
const LAYERS: usize = 2;

pub(crate) type Row = Vec<f64>;

/// A change of the model's tensors.
pub(crate) type Change<'c> = &'c dyn Fn(&mut [StoredTensor]);

pub(crate) fn times(w: &[f64], x: &[f64]) -> Row {
    w.chunks(x.len())
        .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

pub(crate) fn normed(x: &[f64], w: &[f64]) -> Row {
    let root = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + 1e-5).sqrt();
    x.iter().zip(w).map(|(v, w)| v * w / root).collect()
}

/// Each head's pairs `(x[i], x[i + 4])`, turned as complex numbers by the angle
/// `place / 10000^(i / 4)`.
fn turned(x: Row, place: usize) -> Row {
    let mut y = x.clone();
    for h in (0..x.len()).step_by(HEAD) {
        for i in 0..HEAD / 2 {
            let (sin, cos) = (place as f64 * 10_000f64.powf(-(i as f64) / 4.0)).sin_cos();
            let (a, b) = (x[h + i], x[h + i + 4]);
            (y[h + i], y[h + i + 4]) = (a * cos - b * sin, b * cos + a * sin);
        }
    }
    y
}

pub(crate) fn sum(a: &[f64], b: &[f64]) -> Row {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

/// One query head over the keys and values of the places up to its own.
fn attend(q: &[f64], keys: &[Row], values: &[Row]) -> Row {
    let e: Row = keys
        .iter()
        .map(|k| (q.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() / (HEAD as f64).sqrt()).exp())
        .collect();
    let total: f64 = e.iter().sum();
    (0..HEAD)
        .map(|i| e.iter().zip(values).map(|(e, v)| e / total * v[i]).sum())
        .collect()
}

/// The row of `token` in the table of tokens.
pub(crate) fn token_row(w: &[Row], token: u32) -> Row {
    w[0][token as usize * WIDTH..][..WIDTH].to_vec()
}

/// The rows `h` of all places, through one layer whose nine tensors are `w`. `without`: which of
/// its two norms are left out.
pub(crate) fn layer(w: &[Row], h: &mut [Row], without: [bool; 2]) {
    layer_from(w, h, without, 0)
}

/// [`layer`], where each place attends to those from place `from` on, or to itself alone before it.
pub(crate) fn layer_from(w: &[Row], h: &mut [Row], without: [bool; 2], from: usize) {
    layer_seeing(w, h, without, |p| from.min(p));
}

/// The same where place `p` attends to those from `from(p)` on.
fn layer_seeing(w: &[Row], h: &mut [Row], without: [bool; 2], from: impl Fn(usize) -> usize) {
    let normed =
        |x: &[f64], w: &[f64], i: usize| if without[i] { x.to_vec() } else { normed(x, w) };
    let n: Vec<Row> = h.iter().map(|x| normed(x, &w[0], 0)).collect();
    let keys: Vec<Row> = n
        .iter()
        .enumerate()
        .map(|(p, x)| turned(times(&w[2], x), p))
        .collect();
    let values: Vec<Row> = n.iter().map(|x| times(&w[3], x)).collect();
    for p in 0..h.len() {
        let q = turned(times(&w[1], &n[p]), p);
        let seen: Row = q
            .chunks(HEAD)
            .flat_map(|q| attend(q, &keys[from(p)..=p], &values[from(p)..=p]))
            .collect();
        let r = sum(&h[p], &times(&w[4], &seen));
        let m = normed(&r, &w[5], 1);
        let act: Row = times(&w[6], &m)
            .iter()
            .zip(times(&w[7], &m))
            .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
            .collect();
        h[p] = sum(&r, &times(&w[8], &act));
    }
}

/// The rows of all places of `tokens` after the last norm. `without`: the norm, counted from the
/// first layer's first, that is left out.
pub(crate) fn last_rows(w: &[Row], tokens: &[u32], without: Option<usize>) -> Vec<Row> {
    let last = &w[1 + 9 * LAYERS];
    layers(w, tokens, without)
        .into_iter()
        .map(|x| {
            if without == Some(2 * LAYERS) {
                x
            } else {
                normed(&x, last)
            }
        })
        .collect()
}

/// The same of the model whose last layer sees the last `steps` places alone, its own among them.
pub(crate) fn last_rows_behind(w: &[Row], tokens: &[u32], steps: usize) -> Vec<Row> {
    let mut h: Vec<Row> = tokens.iter().map(|t| token_row(w, *t)).collect();
    for l in 0..LAYERS {
        let from = |p: usize| {
            if l + 1 == LAYERS {
                (p + 1).saturating_sub(steps)
            } else {
                0
            }
        };
        layer_seeing(&w[1 + 9 * l..], &mut h, [false; 2], from);
    }
    h.iter().map(|x| normed(x, &w[1 + 9 * LAYERS])).collect()
}

/// The `n` greedy tokens of that model after `prompt`.
pub(crate) fn greedy_behind(prompt: &[u32], n: usize, steps: usize) -> Vec<u32> {
    let (w, mut seq) = (numbers(&|_| {}), prompt.to_vec());
    for _ in 0..n {
        let rows = last_rows_behind(&w, &seq, steps);
        let l = times(&w[2 + 9 * LAYERS], &rows[rows.len() - 1]);
        // The kernels compute in 32 bits, which moves a logit by far less.
        seq.push(likeliest(&l, &seq, 1e-3));
    }
    seq.split_off(prompt.len())
}

/// The rows of all places of `tokens` after the two layers.
fn layers(w: &[Row], tokens: &[u32], without: Option<usize>) -> Vec<Row> {
    let mut h: Vec<Row> = tokens.iter().map(|t| token_row(w, *t)).collect();
    for l in 0..LAYERS {
        layer(
            &w[1 + 9 * l..],
            &mut h,
            [0, 1].map(|i| without == Some(2 * l + i)),
        );
    }
    h
}

/// [`last_rows`] of the model that has a short convolution before the last norm, with the numbers
/// `conv`: for each channel three, the oldest input's first.
pub(crate) fn rows_with_convolution(w: &[Row], conv: &[f64], tokens: &[u32]) -> Vec<Row> {
    let h = layers(w, tokens, None);
    let of = |p: usize| -> Row {
        let input = |back: usize, c: usize| p.checked_sub(back).map_or(0.0, |p| h[p][c]);
        let sum = |c: usize| {
            (0..3)
                .map(|i| input(2 - i, c) * conv[3 * c + i])
                .sum::<f64>()
        };
        (0..WIDTH)
            .map(|c| sum(c) / (1.0 + (-sum(c)).exp()))
            .collect()
    };
    (0..h.len())
        .map(|p| normed(&of(p), &w[1 + 9 * LAYERS]))
        .collect()
}

/// The greedy tokens of that model after `prompt`, each with its lead over the next best.
pub(crate) fn greedy_after(w: &[Row], conv: &[f64], prompt: &[u32], n: usize) -> Vec<(u32, f64)> {
    let (mut seq, mut out) = (prompt.to_vec(), vec![]);
    for _ in 0..n {
        let rows = rows_with_convolution(w, conv, &seq);
        let l = times(&w[2 + 9 * LAYERS], &rows[rows.len() - 1]);
        let mut order: Vec<usize> = (0..l.len()).collect();
        order.sort_by(|a, b| l[*b].total_cmp(&l[*a]));
        out.push((order[0] as u32, l[order[0]] - l[order[1]]));
        seq.push(order[0] as u32);
    }
    out
}

/// The logits after `tokens`.
fn logits(w: &[Row], tokens: &[u32], without: Option<usize>) -> Row {
    let rows = last_rows(w, tokens, without);
    times(&w[2 + 9 * LAYERS], &rows[rows.len() - 1])
}

fn numbers(change: Change<'_>) -> Vec<Row> {
    let mut all = weights().expect("weights");
    change(&mut all);
    all.iter()
        .map(|w| w.values.iter().map(|x| f64::from(*x)).collect())
        .collect()
}

/// The token after `seq`: the one with the largest logit, which leads by more than 0.05.
fn next(w: &[Row], seq: &[u32]) -> u32 {
    likeliest(&logits(w, seq, None), seq, 0.05)
}

/// The token with the largest of the logits `l` after `seq`, which leads by more than `lead`.
fn likeliest(l: &[f64], seq: &[u32], lead: f64) -> u32 {
    let mut order: Vec<usize> = (0..l.len()).collect();
    order.sort_by(|a, b| l[*b].total_cmp(&l[*a]));
    assert!(
        l[order[0]] - l[order[1]] > lead,
        "after {seq:?} two tokens are too close"
    );
    order[0] as u32
}

/// The `n` greedy tokens after `prompt`, with the tensors changed by `change`.
pub(crate) fn greedy(prompt: &[u32], n: usize, change: Change<'_>) -> Vec<u32> {
    let (w, mut seq) = (numbers(change), prompt.to_vec());
    for _ in 0..n {
        seq.push(next(&w, &seq));
    }
    seq.split_off(prompt.len())
}

#[test]
fn the_expected_tokens_are_the_models() {
    let w = numbers(&|_| {});
    // The table of cosines and sines comes last and is not used here.
    assert_eq!(w.len(), 4 + 9 * LAYERS);
    for p in &CLIENTS {
        let mut seq = p.prompt.to_vec();
        for want in p.tokens {
            assert_eq!(next(&w, &seq), want, "after {seq:?}");
            seq.push(want);
        }
    }
}

/// The tokens depend on every norm: with any one of the five left out, a token of some client is
/// another one. So a session that gives the expected tokens did not skip one.
#[test]
fn a_norm_left_out_changes_a_token() {
    let w = numbers(&|_| {});
    let top = |l: Row| {
        (0..l.len())
            .max_by(|a, b| l[*a].total_cmp(&l[*b]))
            .expect("a token") as u32
    };
    for norm in 0..=2 * LAYERS {
        let changed = CLIENTS.iter().any(|c| {
            let mut seq = c.prompt.to_vec();
            c.tokens.iter().any(|want| {
                let got = top(logits(&w, &seq, Some(norm)));
                seq.push(got);
                got != *want
            })
        });
        assert!(changed, "norm {norm}");
    }
}
