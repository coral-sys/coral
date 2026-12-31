//! What a model with a planted fault should say, by a straight-line program after the authors'
//! `modeling_deepseek.py` (revision 604d5664): every token computes the whole sequence again in 64
//! bits and keeps nothing, and nothing is shared with the kernels, the plan or the model's graph.
use crate::published::{cases, distance};
use coral_test_plans::deepseek::{weights, LAYERS};
use coral_test_plans::tiny::StoredTensor;
use std::collections::BTreeMap;

const HIDDEN: usize = 10;
const HEADS: usize = 2;
/// A head's numbers without position, with position, and its value; the numbers of a latent.
const NOPE: usize = 4;
const ROPE: usize = 8;
const VALUE: usize = 5;
const LATENT: usize = 6;
/// The experts a token takes, and what their scores are multiplied by.
const CHOSEN: usize = 2;
const FACTOR: f64 = 2.5;

type Row = Vec<f64>;
type Weights = BTreeMap<String, Row>;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn times(w: &[f64], x: &[f64]) -> Row {
    w.chunks(x.len()).map(|r| dot(r, x)).collect()
}

fn sum(a: &[f64], b: &[f64]) -> Row {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

fn normed(x: &[f64], w: &[f64], eps: f64) -> Row {
    let root = (dot(x, x) / x.len() as f64 + eps).sqrt();
    x.iter().zip(w).map(|(v, w)| v * w / root).collect()
}

fn softmax(z: &[f64]) -> Row {
    let top = z.iter().copied().fold(f64::MIN, f64::max);
    let total: f64 = z.iter().map(|x| (x - top).exp()).sum();
    z.iter().map(|x| (x - top).exp() / total).collect()
}

/// Neighbours of `x` turned as complex numbers by the place times their frequency, which the
/// stretch by 40 leaves alone up to the second pair and divides by 40 from the fourth on.
fn turned(x: &[f64], place: usize) -> Row {
    let share = [0.0, 0.0, 0.5, 1.0];
    let pair = |(i, p): (usize, &[f64])| {
        let base = 10_000f64.powf(-(i as f64) / 4.0);
        let frequency = f64::from((base * (1.0 - share[i]) + base / 40.0 * share[i]) as f32);
        let (sin, cos) = (place as f64 * frequency).sin_cos();
        [p[0] * cos - p[1] * sin, p[1] * cos + p[0] * sin]
    };
    x.chunks(2).enumerate().flat_map(pair).collect()
}

/// `down(silu(gate(x)) * up(x))`.
fn block(w: &Weights, name: &str, x: &[f64]) -> Row {
    let of = |part: &str, x: &[f64]| times(&w[&format!("{name}.{part}_proj.weight")], x);
    let act: Row = of("gate", x)
        .iter()
        .zip(of("up", x))
        .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
        .collect();
    of("down", &act)
}

/// The shared experts, and the two best ones by the router's softmax times their scores.
fn experts(w: &Weights, name: &str, x: &[f64]) -> Row {
    let scores = softmax(&times(&w[&format!("{name}.gate.weight")], x));
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
    order[..CHOSEN]
        .iter()
        .fold(block(w, &format!("{name}.shared_experts"), x), |all, e| {
            let one = block(w, &format!("{name}.experts.{e}"), x);
            sum(
                &all,
                &one.iter().map(|v| v * scores[*e] * FACTOR).collect::<Row>(),
            )
        })
}

/// The logits after `tokens`, in the model whose first `dense` layers have no experts.
fn logits(w: &Weights, dense: u64, tokens: &[u32]) -> Row {
    // The gain of the stretch, on the scores twice.
    let gain = 0.1 * 0.707 * 40f64.ln() + 1.0;
    let scale = gain * gain / ((NOPE + ROPE) as f64).sqrt();
    let table = &w["model.embed_tokens.weight"];
    let mut h: Vec<Row> = tokens
        .iter()
        .map(|t| table[*t as usize * HIDDEN..][..HIDDEN].to_vec())
        .collect();
    for l in 0..LAYERS {
        let of = |name: &str| &w[&format!("model.layers.{l}.{name}.weight")];
        let x: Vec<Row> = h
            .iter()
            .map(|x| normed(x, of("input_layernorm"), 0.01))
            .collect();
        // Each place's latent, normed with an epsilon of its own, then its keys and values, and the
        // key's part that all heads share.
        let kept: Vec<(Row, Row)> = (x.iter().enumerate())
            .map(|(p, x)| {
                let both = times(of("self_attn.kv_a_proj_with_mqa"), x);
                let latent = normed(&both[..LATENT], of("self_attn.kv_a_layernorm"), 1e-6);
                (
                    times(of("self_attn.kv_b_proj"), &latent),
                    turned(&both[LATENT..], p),
                )
            })
            .collect();
        for p in 0..h.len() {
            let q = times(of("self_attn.q_proj"), &x[p]);
            let head = |(i, q): (usize, &[f64])| {
                let (plain, placed) = (&q[..NOPE], turned(&q[NOPE..], p));
                let of_head = |k: &(Row, Row)| k.0[i * (NOPE + VALUE)..][..NOPE + VALUE].to_vec();
                let seen = &kept[..=p];
                let score =
                    |k: &(Row, Row)| scale * (dot(plain, &of_head(k)[..NOPE]) + dot(&placed, &k.1));
                let share = softmax(&seen.iter().map(score).collect::<Row>());
                let value = |v: usize| {
                    seen.iter()
                        .zip(&share)
                        .map(|(k, s)| s * of_head(k)[NOPE + v])
                        .sum::<f64>()
                };
                (0..VALUE).map(value).collect::<Row>()
            };
            let attended: Row = q
                .chunks(q.len() / HEADS)
                .enumerate()
                .flat_map(head)
                .collect();
            let r = sum(&h[p], &times(of("self_attn.o_proj"), &attended));
            let m = normed(&r, of("post_attention_layernorm"), 0.01);
            let name = format!("model.layers.{l}.mlp");
            h[p] = sum(
                &r,
                &if l < dense {
                    block(w, &name, &m)
                } else {
                    experts(w, &name, &m)
                },
            );
        }
    }
    times(
        &w["lm_head.weight"],
        &normed(&h[h.len() - 1], &w["model.norm.weight"], 0.01),
    )
}

/// The `n` greedy tokens after `prompt` in the model with its weights changed by `change`, and the
/// logits that chose the last of them.
pub(crate) fn greedy(
    dense: u64,
    prompt: &[u32],
    n: usize,
    change: &dyn Fn(&mut [StoredTensor]),
) -> (Vec<u32>, Row) {
    let mut stored = weights(dense).expect("weights");
    change(&mut stored);
    let w = stored
        .into_iter()
        .map(|t| (t.name, t.values.into_iter().map(f64::from).collect()))
        .collect();
    let (mut all, mut last) = (prompt.to_vec(), vec![]);
    for _ in 0..n {
        last = logits(&w, dense, &all);
        let best = (0..last.len()).fold(0, |b, i| if last[i] > last[b] { i } else { b });
        all.push(best as u32);
    }
    (all.split_off(prompt.len()), last)
}

/// This program is the published one, on the same weights: each token, and the last logits, which
/// are of 32 bits there and of 64 here.
#[test]
fn the_program_is_the_published_one() {
    for dense in [LAYERS, 1] {
        for c in cases(dense) {
            let (tokens, last) = greedy(dense, &c.prompt, c.tokens.len(), &|_| {});
            assert_eq!(tokens, c.tokens, "after {:?}", c.prompt);
            let far = distance(&last, &c.last);
            assert!(
                far < 1e-4,
                "after {:?} the last logits are {far} away",
                c.prompt
            );
        }
    }
}
