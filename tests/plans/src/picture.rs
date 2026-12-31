//! **The graph of a picture encoder, run on the CPU** in 64 bits ([`walk`]): each op by its id and
//! words, as the operators' meanings say. It tests which value feeds which op and with which words.
//! It computes what the asked node needs and keeps a value until its last reader has run, so that
//! the published sizes fit in memory too.
#![allow(clippy::panic, reason = "a test helper fails the test loudly")]
use coral_model_gemma3::graph::gemma_ops::RMS_NORM_PLUS_ONE;
use coral_model_gemma3::vision::vision_ops::{AFFINE, GELU_TANH, LAYER_NORM, MEAN_ROWS, SWAP_AXES};
use coral_plan_schema::graph::{ModelGraph, Reach};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::token_step::ops;
use std::collections::BTreeMap;
use std::sync::Arc;

type Row = Vec<f64>;

/// What an op that [`walk`] does not know computes, from its id, its words and its inputs: for a
/// test that plants another operator.
pub type OtherOp<'a> = &'a dyn Fn(&str, &[usize], &[&[f64]]) -> Option<Row>;

/// No other op.
pub fn no_other(_: &str, _: &[usize], _: &[&[f64]]) -> Option<Row> {
    None
}

/// Lanes of a sum that the compiler can keep in registers.
const LANES: usize = 16;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sums = [0.0; LANES];
    let (x, y) = (a.chunks_exact(LANES), b.chunks_exact(LANES));
    let rest: f64 = x
        .remainder()
        .iter()
        .zip(y.remainder())
        .map(|(a, b)| a * b)
        .sum();
    for (x, y) in x.zip(y) {
        for ((s, a), b) in sums.iter_mut().zip(x).zip(y) {
            *s += a * b;
        }
    }
    sums.iter().sum::<f64>() + rest
}

/// `rows` rows of `width`, row `r` written by `f(r, row)`, over the threads that the machine gives.
fn by_rows(rows: usize, width: usize, f: impl Fn(usize, &mut [f64]) + Sync) -> Row {
    let mut out = vec![0.0; rows * width];
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(rows);
    let share = rows.div_ceil(threads);
    std::thread::scope(|s| {
        for (t, part) in out.chunks_mut(share * width).enumerate() {
            let f = &f;
            s.spawn(move || {
                part.chunks_mut(width)
                    .enumerate()
                    .for_each(|(i, row)| f(t * share + i, row))
            });
        }
    });
    out
}

/// `coral/matmul`.
fn matmul(w: &[usize], x: &[f64], weight: &[f64]) -> Row {
    let (places, out, inn) = (w[0], w[1], w[2]);
    assert_eq!(
        (x.len(), weight.len()),
        (places * inn, out * inn),
        "matmul {w:?}"
    );
    by_rows(places, out, |p, row| {
        let x = &x[p * inn..][..inn];
        row.iter_mut()
            .zip(weight.chunks(inn))
            .for_each(|(o, r)| *o = dot(x, r));
    })
}

/// `coral/attention` over the places of one step.
fn attention(w: &[usize], q: &[f64], k: &[f64], v: &[f64]) -> Row {
    let &[places, heads, kv_heads, d, mask, 0, 0, _] = w else {
        panic!("the words of attention: {w:?}")
    };
    assert!(
        mask < 2
            && [q, k, v].map(<[f64]>::len)
                == [
                    places * heads * d,
                    places * kv_heads * d,
                    places * kv_heads * d
                ]
    );
    by_rows(places, heads * d, |p, row| {
        let seen = if mask == 1 { p + 1 } else { places };
        for (h, out) in row.chunks_mut(d).enumerate() {
            let at = |t: usize| (t * kv_heads + h / (heads / kv_heads)) * d;
            let of_q = &q[(p * heads + h) * d..][..d];
            let mut e: Row = (0..seen)
                .map(|t| dot(of_q, &k[at(t)..][..d]) / (d as f64).sqrt())
                .collect();
            let top = e.iter().copied().fold(f64::MIN, f64::max);
            e.iter_mut().for_each(|s| *s = (*s - top).exp());
            let total: f64 = e.iter().sum();
            for (t, e) in e.iter().enumerate() {
                out.iter_mut()
                    .zip(&v[at(t)..][..d])
                    .for_each(|(o, v)| *o += e / total * v);
            }
        }
    })
}

/// `coral/swap-axes`.
fn swap_axes(w: &[usize], x: &[f64]) -> Row {
    let &[a, b, c, d] = w else {
        panic!("the words of swap-axes: {w:?}")
    };
    assert_eq!(x.len(), a * b * c * d, "swap-axes {w:?}");
    let mut out = Vec::with_capacity(x.len());
    for i in 0..a {
        for k in 0..c {
            for j in 0..b {
                out.extend_from_slice(&x[((i * b + j) * c + k) * d..][..d]);
            }
        }
    }
    out
}

/// The mean of the squares.
fn mean_square(x: impl ExactSizeIterator<Item = f64>) -> f64 {
    let n = x.len() as f64;
    x.map(|v| v * v).sum::<f64>() / n
}

/// The value of one node.
fn value(id: &str, w: &[usize], ins: &[&[f64]], other: OtherOp) -> Row {
    let rows_of =
        |x: &[f64], one: &dyn Fn(&[f64]) -> Row| x.chunks(w[1]).flat_map(one).collect::<Row>();
    let norm_fits = |weights: &[&[f64]]| {
        assert_eq!(ins[0].len(), w[0] * w[1], "{id} {w:?}");
        assert!(weights.iter().all(|x| x.len() == w[1]), "{id} {w:?}");
    };
    match id {
        AFFINE => ins[0]
            .iter()
            .map(|x| (w[1] as f64 * x - w[2] as f64) / w[3] as f64)
            .collect(),
        SWAP_AXES => swap_axes(w, ins[0]),
        ops::MATMUL => matmul(w, ins[0], ins[1]),
        ops::REPEAT_SLICE => ins[0][w[1]..][..w[2]].repeat(w[3]),
        ops::ADD => {
            assert_eq!(
                (ins.len(), ins[0].len(), ins[1].len()),
                (2, w[0], w[0]),
                "add {w:?}"
            );
            ins[0].iter().zip(ins[1]).map(|(a, b)| a + b).collect()
        }
        ops::ATTENTION => attention(w, ins[0], ins[1], ins[2]),
        LAYER_NORM => {
            norm_fits(&ins[1..]);
            let one = |x: &[f64]| {
                let mean = x.iter().sum::<f64>() / x.len() as f64;
                let root =
                    (mean_square(x.iter().map(|v| v - mean)) + w[2] as f64 / w[3] as f64).sqrt();
                x.iter()
                    .zip(ins[1])
                    .zip(ins[2])
                    .map(|((v, w), b)| (v - mean) * w / root + b)
                    .collect()
            };
            rows_of(ins[0], &one)
        }
        RMS_NORM_PLUS_ONE => {
            norm_fits(&ins[1..]);
            let one = |x: &[f64]| {
                let root = (mean_square(x.iter().copied()) + w[2] as f64 / w[3] as f64).sqrt();
                x.iter()
                    .zip(ins[1])
                    .map(|(v, w)| v * (1.0 + w) / root)
                    .collect()
            };
            rows_of(ins[0], &one)
        }
        GELU_TANH => {
            let one = |x: &f64| {
                x / (1.0
                    + (-2.0 * std::f64::consts::FRAC_2_PI.sqrt() * (x + 0.044715 * x.powi(3)))
                        .exp())
            };
            ins[0].iter().map(one).collect()
        }
        MEAN_ROWS => {
            let (groups, count, width) = (w[0], w[1], w[2]);
            assert_eq!(ins[0].len(), groups * count * width, "mean-rows {w:?}");
            let mean = |g: &[f64]| {
                let column =
                    |e: usize| (0..count).map(|k| g[k * width + e]).sum::<f64>() / count as f64;
                (0..width).map(column).collect::<Row>()
            };
            ins[0].chunks(count * width).flat_map(mean).collect()
        }
        id => other(id, w, ins).unwrap_or_else(|| panic!("an op the walk does not know: {id}")),
    }
}

/// **The value of node `out` of `g`**, from the numbers of the leaves that it needs, each by its
/// node's number. A node that computes may be given too: it then stands as it is given. A leaf that
/// is missing, a read of another step and a value of another length than the graph says end the
/// walk.
pub fn walk(
    g: &ModelGraph,
    leaves: &BTreeMap<u64, Arc<Row>>,
    out: NodeIxWire,
    other: OtherOp,
) -> Arc<Row> {
    let sources = |n: u64| {
        g.nodes[n as usize].inputs.iter().map(move |(s, r)| {
            assert_eq!(*r, Reach::Now, "node {n} reads another step");
            s.0
        })
    };
    // The last reader of each node that `out` needs.
    let mut last = BTreeMap::from([(out.0, u64::MAX)]);
    for n in (0..=out.0).rev() {
        if last.contains_key(&n) && !leaves.contains_key(&n) {
            for s in sources(n) {
                last.entry(s).or_insert(n);
            }
        }
    }
    let mut values: BTreeMap<u64, Arc<Row>> = BTreeMap::new();
    for &n in last.keys() {
        let (node, op) = (&g.nodes[n as usize], &g.ops[g.nodes[n as usize].op]);
        let value = if let Some(given) = leaves.get(&n) {
            given.clone()
        } else if matches!(&op.id[..], ops::INPUT | ops::WEIGHT) {
            panic!("no numbers for leaf {n}")
        } else {
            let ins: Vec<Arc<Row>> = sources(n).map(|s| values[&s].clone()).collect();
            let ins: Vec<&[f64]> = ins.iter().map(|x| &x[..]).collect();
            let words: Vec<usize> = op.attributes.iter().map(|w| *w as usize).collect();
            Arc::new(value(&op.id, &words, &ins, other))
        };
        assert_eq!(value.len() as u64, node.len, "node {n}, {}", op.id);
        values.insert(n, value);
        for s in sources(n) {
            if last.get(&s) == Some(&n) {
                values.remove(&s);
            }
        }
    }
    values[&out.0].clone()
}
