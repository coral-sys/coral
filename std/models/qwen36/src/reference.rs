//! The reference graph against the published model (the REF trust row): a tiny Qwen3.6 with a
//! different weight in every role, run two ways over several steps. One way walks the plan data of
//! the graph step by step, each input over the window it names, so a state goes from step to step
//! only if the graph says so. The other way is the authors' forward written out from
//! `modeling_qwen3_5_moe.py` (transformers f49b28ca), each weight by its checkpoint name, over the
//! whole prompt at once. The two give the same logits at every position; with a planted mistake in
//! the weights or in the graph they do not.
//!
//! `tests/plans/tests/qwen36_experts` compiles this file too, for the walk and the forward: there
//! the weights come through the engine's loader.
//!
//! The walk interprets each op by its id and words, as the operators' meanings say: it tests which
//! value feeds which op, not the operators themselves.
use crate::config::{Qwen36Config, LayerKind};
use crate::graph::{own_ops, tensors, MixerNodes, Qwen36Model, RecurrentNodes, StoredLeaf};
use coral_plan_schema::config::ConfigValue;
use coral_plan_schema::data::{GraphWire, PickWire};
use coral_plan_schema::graph::ModelGraph;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::load::LOAD_EDGE;
use coral_plan_schema::read_config::read_config;
use coral_plan_schema::rope::rope_table;
use coral_plan_schema::token_step::{elements, ops, slot, ROPE_TABLE, STAGE_EMIT, STAGE_FILL};
use std::collections::BTreeMap;

pub(crate) type Row = Vec<f64>;

pub(crate) const TOKENS: [u64; 7] = [3, 17, 5, 29, 11, 3, 8];

/// The tiny model and what the published code itself (transformers, on the CPU, in f32) answers on
/// it: its `config.json`, and for each of six prompts the twelve tokens it picks, the lead of each
/// over the next one, and all logits for the last.
/// `tests/hardware/bench/reference/tiny_checkpoint.py` makes the file, with the weights of
/// [`weights`].
const PUBLISHED: &str = include_str!("../../../../tests/hardware/bench/reference/tiny_qwen36.json");

/// `text` with the first string of each pair, which must occur exactly once, replaced by the
/// second.
pub(crate) fn with(text: &str, changes: &[(&str, &str)]) -> String {
    changes.iter().fold(text.to_string(), |text, (from, to)| {
        assert_eq!(text.matches(from).count(), 1, "{from}");
        text.replace(from, to)
    })
}

/// Two recurrent and two attention layers, alternating. The sizes that could be mixed up differ:
/// two key heads and four value heads of 5 and 6 numbers, six query heads on two key heads, five
/// experts of which three are taken, and no square matrix. The setting `rms_norm_eps` is 1/100, so
/// that it is not the constant of the memory.
pub(crate) fn config() -> Qwen36Config {
    config_with(&[])
}

/// The same with more settings changed.
fn config_with(changes: &[(&str, &str)]) -> Qwen36Config {
    let (_, from) = PUBLISHED.split_once("\"config\": ").expect("a config");
    let (config, _) = from.split_once(",\n \"cases\"").expect("its end");
    Qwen36Config::read(&mut read_config(with(config, changes).as_bytes()).expect("config.json"))
        .expect("config")
}

/// A different, deterministic value for every element of every tensor: a hash of the name and the
/// index, in [-0.5, 0.5).
pub(crate) fn weights(c: &Qwen36Config) -> BTreeMap<String, Row> {
    weights_of(c, tensors(c))
}

/// The same for the tensors of `stored`.
pub(crate) fn weights_of(c: &Qwen36Config, stored: Vec<StoredLeaf>) -> BTreeMap<String, Row> {
    let mut out = BTreeMap::new();
    for (name, shape) in stored
        .into_iter()
        .flat_map(|t| t.tensors)
        .map(|t| (t.name, t.shape))
    {
        let seed = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        });
        let value = |i: u64| {
            let mut x = seed ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
            x ^= x >> 33;
            (x % 1_000_000) as f64 / 1_000_000.0 - 0.5
        };
        out.insert(name, (0..elements(&shape)).map(value).collect());
    }
    // The table of angles as its file holds it: row p is the cosines, then the sines, of position
    // p.
    let t = c.attention.turned as usize;
    let angle =
        |p: u64, j: usize| p as f64 / (c.attention.theta as f64).powf(2.0 * j as f64 / t as f64);
    let row = |p: u64| {
        (0..t).map(move |j| {
            if j < t / 2 {
                angle(p, j).cos()
            } else {
                angle(p, j - t / 2).sin()
            }
        })
    };
    let table: Row = (0..c.max_context_tokens).flat_map(row).collect();
    // The table that a target makes by the model's words is this one.
    let mut words = c.rope_attributes();
    (words[0], words[8]) = (c.max_context_tokens, 1);
    let made = rope_table(&words).expect("the words name a rule");
    assert_eq!(
        (made.positions as u64, made.dim, made.entries.len()),
        (c.max_context_tokens, t, table.len())
    );
    assert!(made
        .entries
        .iter()
        .zip(&table)
        .all(|(m, x)| (f64::from(f32::from_bits(*m)) - x).abs() < 1e-7));
    out.insert(ROPE_TABLE.into(), table);
    out
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

fn softplus(x: f64) -> f64 {
    x.exp().ln_1p()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn softmax(x: &[f64]) -> Row {
    let top = x.iter().copied().fold(f64::MIN, f64::max);
    let e: Row = x.iter().map(|v| (v - top).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.iter().map(|v| v / sum).collect()
}

/// `w` times `x`, a row of `w` a result.
fn product(w: &[f64], x: &[f64]) -> Row {
    w.chunks(x.len()).map(|row| dot(row, x)).collect()
}

/// Every number times one over the root of the row's mean square, and times `weight(i)`.
fn normed(x: &[f64], eps: f64, weight: impl Fn(usize) -> f64) -> Row {
    let r = 1.0 / (dot(x, x) / x.len() as f64 + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, v)| v * r * weight(i))
        .collect()
}

/// Rows of whole groups rounded to FP8, by arithmetic: the exponent of each number, then a step of
/// an eighth of its power. `scale_form` is the operator's word: 1 for scales that are powers of
/// two, 2 for the larger least magnitude.
fn rounded(x: &[f64], group: usize, scale_form: usize) -> Row {
    assert_eq!(x.len() % group, 0);
    let round = |g: &[f64]| -> Row {
        let least = if scale_form == 2 { 1.0 / 512.0 } else { 1e-10 };
        let most = g.iter().fold(least, |a: f64, v| a.max(v.abs()));
        let scale = if scale_form == 1 {
            (most / 448.0).max(1e-10).log2().ceil().exp2()
        } else {
            most / 448.0
        };
        let one = |v: &f64| {
            let y = v.abs() / scale;
            let step = (y.log2().floor().max(-6.0) - 3.0).exp2();
            ((y / step).round_ties_even() * step).min(448.0) * scale * v.signum()
        };
        g.iter().map(one).collect()
    };
    x.chunks(group).flat_map(round).collect()
}

// ---------------------------------------------------------------- One way: the graph

/// The ops whose last word is the number format of their result.
const FORMATTED: [&str; 13] = [
    ops::MATMUL,
    ops::ADD,
    ops::RMS_NORM,
    ops::ROTATE,
    ops::ATTENTION,
    own_ops::RMS_NORM_PLUS_ONE,
    own_ops::GATED_SILU,
    own_ops::GATED_SIGMOID,
    own_ops::CONV_STEP,
    own_ops::GATED_DELTA_READ,
    own_ops::EXPERT_WEIGHTS,
    own_ops::EXPERT_PRODUCT,
    own_ops::EXPERT_SUM,
];

/// The value of one op. `ins[i]` has one member for each step of input `i`'s window, the oldest
/// first.
fn value(id: &str, w: &[u64], ins: &[Vec<Row>]) -> Row {
    let word = |i: usize| w[i] as usize;
    let one = |i: usize| -> &Row {
        assert_eq!(ins[i].len(), 1, "{id}: one member for input {i}");
        &ins[i][0]
    };
    // A state of the step before, or zeros when there is none.
    let kept = |len: usize| ins[0].first().cloned().unwrap_or_else(|| vec![0.0; len]);
    let ratio = |i: usize| w[i] as f64 / w[i + 1] as f64;
    let each = |f: &dyn Fn(f64) -> f64| -> Row {
        one(0).iter().zip(one(1)).map(|(g, u)| f(*g) * u).collect()
    };
    if FORMATTED.contains(&id) {
        assert_eq!(w.last(), Some(&1), "{id}: this model's numbers are f32");
    }
    match id {
        ops::LOOKUP => one(1)
            .chunks(word(2))
            .nth(one(0)[0] as usize)
            .expect("a row")
            .to_vec(),
        ops::REPEAT_SLICE => one(0)[word(1)..word(1) + word(2)].repeat(word(3)),
        ops::MATMUL => {
            assert_eq!((one(0).len(), one(1).len()), (word(2), word(1) * word(2)));
            product(one(1), one(0))
        }
        ops::ADD => one(0).iter().zip(one(1)).map(|(a, b)| a + b).collect(),
        ops::RMS_NORM => one(0)
            .chunks(word(1))
            .flat_map(|x| normed(x, ratio(2), |i| one(1)[i]))
            .collect(),
        own_ops::RMS_NORM_PLUS_ONE => one(0)
            .chunks(word(1))
            .flat_map(|x| normed(x, ratio(2), |i| 1.0 + one(1)[i]))
            .collect(),
        own_ops::GATED_SILU => each(&silu),
        own_ops::GATED_SIGMOID => {
            assert_eq!((one(0).len(), one(1).len()), (word(0), word(0) * word(1)));
            one(1)
                .chunks(word(1))
                .zip(one(0))
                .flat_map(|(up, g)| up.iter().map(|u| sigmoid(*g) * u))
                .collect()
        }
        own_ops::SLICE => one(0)
            .chunks(word(1))
            .flat_map(|x| x[word(2)..word(2) + word(3)].to_vec())
            .collect(),
        own_ops::CONCAT => (0..word(0))
            .flat_map(|p| {
                (1..w.len()).flat_map(move |k| (0..word(k)).map(move |i| (k - 1, p * word(k) + i)))
            })
            .map(|(k, at)| one(k)[at])
            .collect(),
        ops::ROTATE => {
            let (d, x) = (word(2), one(0));
            let turned = |i: usize| {
                if i % d < d / 2 {
                    -x[i + d / 2]
                } else {
                    x[i - d / 2]
                }
            };
            (0..x.len())
                .map(|i| x[i] * one(1)[i % d] + turned(i) * one(2)[i % d])
                .collect()
        }
        ops::ATTENTION => {
            let (heads, kv_heads, d) = (word(1), word(2), word(3));
            assert_eq!(
                (w[0], &w[4..7]),
                (1, &[1, 0, 0][..]),
                "one row, every step up to its own, no window, no marks"
            );
            assert_eq!((one(0).len(), ins[1].len()), (heads * d, ins[2].len()));
            assert!(ins[1]
                .iter()
                .chain(&ins[2])
                .all(|x| x.len() == kv_heads * d));
            let head = |x: &Row, h: usize| x[h * d..(h + 1) * d].to_vec();
            (0..heads)
                .flat_map(|h| {
                    let (q, g) = (head(one(0), h), h / (heads / kv_heads));
                    let scores: Row = ins[1]
                        .iter()
                        .map(|k| dot(&q, &head(k, g)) / (d as f64).sqrt())
                        .collect();
                    let share = softmax(&scores);
                    (0..d)
                        .map(|i| {
                            ins[2]
                                .iter()
                                .zip(&share)
                                .map(|(v, s)| s * v[g * d + i])
                                .sum()
                        })
                        .collect::<Row>()
                })
                .collect()
        }
        // The kept inputs are `taps` rows of all channels, the oldest first; the weight is a row of
        // taps a channel.
        own_ops::CONV_SHIFT => {
            let (channels, taps) = (word(0), word(1));
            assert_eq!(one(1).len(), channels);
            [&kept(channels * taps)[channels..], one(1)].concat()
        }
        own_ops::CONV_STEP => {
            let (channels, taps) = (word(0), word(1));
            let inputs = [&kept(channels * taps)[..], one(1)].concat();
            assert_eq!(one(2).len(), channels * (taps + 1));
            let sum = |c: usize| {
                (0..=taps)
                    .map(|k| one(2)[c * (taps + 1) + k] * inputs[k * channels + c])
                    .sum()
            };
            (0..channels).map(|c| silu(sum(c))).collect()
        }
        own_ops::GATED_DELTA => {
            let (heads, v_heads, key, val) = (word(0), word(1), word(2), word(3));
            let old = kept(v_heads * val * key);
            let (y, b, a, a_log, dt) = (one(1), one(2), one(3), one(4), one(5));
            let mut new = vec![];
            for h in 0..v_heads {
                let k = &y[(heads + h / (v_heads / heads)) * key..][..key];
                let long = (dot(k, k) + ratio(4)).sqrt();
                let decay = (-a_log[h].exp() * softplus(a[h] + dt[h])).exp();
                for e in 0..val {
                    let s: Row = old[(h * val + e) * key..][..key]
                        .iter()
                        .map(|x| x * decay)
                        .collect();
                    let v = y[2 * heads * key + h * val + e];
                    let off = sigmoid(b[h]) * (v - dot(&s, k) / long);
                    new.extend(s.iter().zip(k).map(|(s, k)| s + off * k / long));
                }
            }
            new
        }
        own_ops::GATED_DELTA_READ => {
            let (heads, v_heads, key, val) = (word(0), word(1), word(2), word(3));
            // The graph always gives the new memory. Only a planted graph gives none, and then
            // zeros are read.
            let memory = kept(v_heads * val * key);
            let read = |h: usize, e: usize| {
                let q = &one(1)[h / (v_heads / heads) * key..][..key];
                dot(&memory[(h * val + e) * key..][..key], q)
                    / (dot(q, q) + ratio(4)).sqrt()
                    / (key as f64).sqrt()
            };
            (0..v_heads)
                .flat_map(|h| (0..val).map(move |e| (h, e)))
                .map(|(h, e)| read(h, e))
                .collect()
        }
        own_ops::EXPERT_CHOICE => {
            assert_eq!(w[2..], [0, 1, 1], "a softmax and no groups");
            let mut ids: Vec<usize> = (0..word(0)).collect();
            ids.sort_by(|a, b| one(0)[*b].total_cmp(&one(0)[*a]));
            ids[..word(1)].iter().map(|i| *i as f64).collect()
        }
        own_ops::EXPERT_WEIGHTS => {
            assert_eq!(
                w[2..6],
                [0, 1, 1, 1],
                "a softmax, divided by the sum of the chosen"
            );
            let s = softmax(one(0));
            let chosen: Row = one(1).iter().map(|i| s[*i as usize]).collect();
            let sum: f64 = chosen.iter().sum();
            chosen.iter().map(|x| x / sum).collect()
        }
        own_ops::EXPERT_PRODUCT => {
            let (inner, out, own) = (word(2), word(3), word(4));
            assert_eq!(w[5..8], [0, w[0], 1], "all experts, in one tensor");
            let row = |(j, id): (usize, &f64)| {
                let x = if own == 1 {
                    &one(0)[j * inner..(j + 1) * inner]
                } else {
                    &one(0)[..]
                };
                product(&one(2)[*id as usize * out * inner..][..out * inner], x)
            };
            one(1).iter().enumerate().flat_map(row).collect()
        }
        own_ops::EXPERT_SUM => (0..word(1))
            .map(|i| {
                one(0)
                    .iter()
                    .zip(one(1).chunks(word(1)))
                    .map(|(s, y)| s * y[i])
                    .sum()
            })
            .collect(),
        own_ops::QUANT_FP8 => {
            assert_eq!(one(0).len(), word(0) * word(1));
            one(0)
                .chunks(word(1))
                .flat_map(|x| rounded(x, word(2), word(3)))
                .collect()
        }
        // The token is not worked out here: its inputs are the logits, the seven settings and the
        // position.
        ops::SAMPLE => {
            assert_eq!((one(0).len(), one(1).len(), one(2).len()), (word(0), 7, 1));
            vec![0.0]
        }
        own_ops::FIRST_LARGEST => {
            assert_eq!(one(0).len(), word(0));
            let top = one(0).iter().copied().fold(f64::NEG_INFINITY, f64::max);
            vec![one(0).iter().position(|x| *x == top).unwrap_or(0) as f64]
        }
        other => panic!("an op the walk does not know: {other}"),
    }
}

/// The step before each of `n` steps when every step's parent is the one before it.
pub(crate) fn chain(n: usize) -> Vec<Option<usize>> {
    (0..n).map(|p| p.checked_sub(1)).collect()
}

/// Every node's value at every position of `tokens`, walking the plan data `g`. `w` is in
/// [`tensors`] order, and `before[p]` is the step that an input one step back from step `p` reads.
///
/// Steps before `emits` are of the stage that only fills what later steps read. A node that its
/// step's stage does not have has no value there, and to read one is a fault.
pub(crate) fn walk(
    m: &Qwen36Model,
    g: &GraphWire,
    w: &[Row],
    tokens: &[u64],
    before: &[Option<usize>],
    emits: usize,
) -> Vec<Vec<Row>> {
    let input = |of: u64, p: usize| match of {
        slot::TOKEN => Some(vec![tokens[p] as f64]),
        slot::POSITION => Some(vec![p as f64]),
        _ => None,
    };
    walk_with((&m.graph, &m.weights), g, w, before, emits, &input)
}

/// [`walk`] over the steps of `before` in any graph with its weights' nodes. `input` gives the
/// value of an input leaf, by its number, at a position; `None`: zeros.
pub(crate) fn walk_with(
    (graph, weights): (&ModelGraph, &[NodeIxWire]),
    g: &GraphWire,
    w: &[Row],
    before: &[Option<usize>],
    emits: usize,
    input: &dyn Fn(u64, usize) -> Option<Row>,
) -> Vec<Vec<Row>> {
    let leaf: BTreeMap<u64, usize> = weights.iter().enumerate().map(|(i, n)| (n.0, i)).collect();
    // Every node's value at every position so far.
    let mut hist: Vec<Vec<Row>> = vec![vec![]; g.nodes.len()];
    for p in 0..before.len() {
        let line: Vec<usize> = std::iter::successors(Some(p), |q| before[*q]).collect();
        let stage = &g.stages[if p < emits { STAGE_FILL } else { STAGE_EMIT } as usize].nodes;
        for (n, node) in g.nodes.iter().enumerate() {
            if !stage.contains(&(n as u64)) {
                hist[n].push(vec![]);
                continue;
            }
            let op = &graph.ops[node.op as usize];
            let ins: Vec<Vec<Row>> = node
                .inputs
                .iter()
                .map(|i| {
                    let source = i.source.base.0;
                    if i.edge == LOAD_EDGE {
                        return vec![w[leaf[&source]].clone()];
                    }
                    assert_eq!(
                        i.pick,
                        PickWire::Each,
                        "node {n} reads the ends of blocks of {source}"
                    );
                    let far = i.hi.map_or(line.len(), |hi| (hi as usize).min(line.len()));
                    let window = line.get(i.lo as usize..far).unwrap_or_default();
                    let read = |q: &usize| hist[source as usize][*q].clone();
                    let read: Vec<Row> = window.iter().rev().map(read).collect();
                    assert!(
                        read.iter().all(|x| !x.is_empty()),
                        "node {n} reads {source}, which that step does not make"
                    );
                    read
                })
                .collect();
            let v = match (op.id.as_str(), op.attributes[0]) {
                (ops::INPUT, of) => input(of, p).unwrap_or_else(|| vec![0.0; g.lens[n] as usize]),
                (id, _) => value(id, &op.attributes, &ins),
            };
            assert_eq!(v.len() as u64, g.lens[n], "node {n}, {}", op.id);
            hist[n].push(v);
        }
    }
    hist
}

/// The logits at every position of `tokens`, each step after the one before it.
pub(crate) fn by_graph(m: &Qwen36Model, g: &GraphWire, w: &[Row], tokens: &[u64]) -> Vec<Row> {
    walk(m, g, w, tokens, &chain(tokens.len()), 0).swap_remove(m.logits.0 as usize)
}

// ---------------------------------------------------------------- The other way: the authors' code

/// A recurrent layer's state, `[heads, key, value]`.
type Memory = Vec<Vec<Row>>;

/// `Qwen3_5MoeForConditionalGeneration` on text, written out from its code. Every function has the
/// lines it stands for, and takes the whole sequence, as theirs do.
pub(crate) struct Authors<'a> {
    pub(crate) c: &'a Qwen36Config,
    pub(crate) w: &'a BTreeMap<String, Row>,
}

impl Authors<'_> {
    pub(crate) fn t(&self, name: &str) -> &Row {
        &self.w[&Self::whole(name)]
    }

    /// The checkpoint's full name of a part of the model. The drafter's names are full already:
    /// they do not have the model's prefix.
    fn whole(name: &str) -> String {
        if name.starts_with("mtp.") {
            name.to_string()
        } else {
            format!("model.language_model.{name}")
        }
    }

    pub(crate) fn linear(&self, name: &str, x: &[Row]) -> Vec<Row> {
        x.iter()
            .map(|x| product(self.t(&format!("{name}.weight")), &self.given(name, x)))
            .collect()
    }

    /// What a product of module `name` reads. In an FP8 checkpoint every linear and every layer's
    /// experts that the list does not name round their input, a scale for each group
    /// (`integrations/finegrained_fp8.py`, `replace_with_fp8_linear` and `fp8_linear`; the kernel
    /// it calls maps the largest of a group to 448). Each number is rounded to the format's
    /// nearest, ties to even. The kernel divides by at least 1e-12, while this function and the
    /// operator take a group's largest as at least 1e-10: the results differ only for groups whose
    /// largest is below 4.5e-10.
    fn given(&self, name: &str, x: &[f64]) -> Row {
        let Some(q) = &self.c.fp8 else {
            return x.to_vec();
        };
        if q.unconverted_modules.contains(&Self::whole(name)) {
            return x.to_vec();
        }
        let eighths = (0..127u32).map(|code| match (code / 8, code % 8) {
            (0, m) => (f64::from(m) / 512.0, m),
            (e, m) => (f64::from(8 + m) * 2f64.powi(e as i32 - 10), m),
        });
        let format: Vec<(f64, u32)> = eighths.collect();
        let nearest = |y: f64| {
            let far = |(v, m): &(f64, u32)| ((v - y).abs(), m % 2);
            format
                .iter()
                .min_by(|a, b| far(a).partial_cmp(&far(b)).expect("numbers"))
                .expect("a number")
                .0
        };
        let group = |g: &[f64]| -> Row {
            let most = g.iter().map(|v| v.abs()).fold(0.0, f64::max).max(1e-10);
            let scale = most / 448.0;
            g.iter()
                .map(|v| nearest(v.abs() / scale) * scale * v.signum())
                .collect()
        };
        x.chunks(q.scale_block_shape[1] as usize)
            .flat_map(group)
            .collect()
    }

    /// 1011-1025: `x * rsqrt(mean(x^2) + eps) * (1.0 + weight)`.
    pub(crate) fn norm(&self, name: &str, x: &[f64]) -> Row {
        let w = self.t(&format!("{name}.weight"));
        assert_eq!(w.len(), x.len());
        normed(x, self.c.eps.0 as f64 / self.c.eps.1 as f64, |i| 1.0 + w[i])
    }

    /// 615-731, with the convolution of 258-284 and 334-340, and the token loop of 527-549. The
    /// state here is a row a key, `[heads, key, value]`, as theirs. Also returns that state after
    /// the last token.
    fn gated_delta_net(&self, p: &str, x: &[Row]) -> (Vec<Row>, Memory) {
        let r = &self.c.recurrent;
        let (hk, hv, dk, dv) = (
            r.heads as usize,
            r.v_heads as usize,
            r.key_dim as usize,
            r.value_dim as usize,
        );
        let mixed = self.linear(&format!("{p}.in_proj_qkv"), x);
        let z = self.linear(&format!("{p}.in_proj_z"), x);
        let b = self.linear(&format!("{p}.in_proj_b"), x);
        let a = self.linear(&format!("{p}.in_proj_a"), x);
        // nn.Conv1d with groups = channels, padded with kernel - 1 zeros before the first token;
        // then silu.
        let kernel = r.taps as usize + 1;
        let w = self.t(&format!("{p}.conv1d.weight"));
        let conv = |t: usize, c: usize| {
            let at = |k: usize| (t + k + 1).checked_sub(kernel).map_or(0.0, |t| mixed[t][c]);
            silu((0..kernel).map(|k| w[c * kernel + k] * at(k)).sum())
        };
        let (a_log, dt_bias) = (
            self.t(&format!("{p}.A_log")),
            self.t(&format!("{p}.dt_bias")),
        );
        let mut state = vec![vec![vec![0.0; dv]; dk]; hv];
        let mut out = vec![];
        for t in 0..x.len() {
            let mut core = vec![];
            for h in 0..hv {
                // repeat_interleave: the value heads of one key head stand side by side.
                let g = h / (hv / hk);
                let l2norm = |v: Row| {
                    let r = 1.0 / (dot(&v, &v) + 1e-6).sqrt();
                    v.into_iter().map(|x| x * r).collect::<Row>()
                };
                let q = l2norm((0..dk).map(|j| conv(t, g * dk + j)).collect());
                let k = l2norm((0..dk).map(|j| conv(t, hk * dk + g * dk + j)).collect());
                let v: Row = (0..dv).map(|e| conv(t, 2 * hk * dk + h * dv + e)).collect();
                let decay = (-a_log[h].exp() * softplus(a[t][h] + dt_bias[h])).exp();
                let beta = sigmoid(b[t][h]);
                state[h].iter_mut().flatten().for_each(|s| *s *= decay);
                for e in 0..dv {
                    let kv_mem: f64 = (0..dk).map(|j| state[h][j][e] * k[j]).sum();
                    let delta = (v[e] - kv_mem) * beta;
                    (0..dk).for_each(|j| state[h][j][e] += k[j] * delta);
                }
                core.push(
                    (0..dv)
                        .map(|e| {
                            (0..dk)
                                .map(|j| state[h][j][e] * q[j] / (dk as f64).sqrt())
                                .sum()
                        })
                        .collect(),
                );
            }
            out.push(self.gated_norm(&format!("{p}.norm"), &core, &z[t]));
        }
        (self.linear(&format!("{p}.out_proj"), &out), state)
    }

    /// 210-226, a head at a time: the weight is not a distance from 1, and the gate comes after the
    /// norm.
    fn gated_norm(&self, name: &str, heads: &[Row], z: &[f64]) -> Row {
        let w = self.t(&format!("{name}.weight"));
        let eps = self.c.eps.0 as f64 / self.c.eps.1 as f64;
        let rows = heads.iter().flat_map(|x| normed(x, eps, |i| w[i]));
        rows.zip(z).map(|(x, z)| x * silu(*z)).collect()
    }

    /// 754-782: the first `t` numbers of a head rotated by the position, the others passed on.
    fn rotary(&self, x: &[f64], pos: usize) -> Row {
        let t = self.c.attention.turned as usize;
        let row = &self.w[ROPE_TABLE][pos * t..(pos + 1) * t];
        let mut y = x.to_vec();
        for j in 0..t / 2 {
            let (cos, sin) = (row[j], row[j + t / 2]);
            y[j] = x[j] * cos - x[j + t / 2] * sin;
            y[j + t / 2] = x[j + t / 2] * cos + x[j] * sin;
        }
        y
    }

    /// 864-909, with 809-831.
    pub(crate) fn attention(&self, p: &str, x: &[Row]) -> Vec<Row> {
        let a = &self.c.attention;
        let (heads, groups, d) = (
            a.heads as usize,
            (a.heads / a.kv_heads) as usize,
            a.dim as usize,
        );
        let q_gate = self.linear(&format!("{p}.q_proj"), x);
        let k = self.linear(&format!("{p}.k_proj"), x);
        let v = self.linear(&format!("{p}.v_proj"), x);
        let query = |t: usize, h: usize| {
            self.rotary(
                &self.norm(&format!("{p}.q_norm"), &q_gate[t][h * 2 * d..][..d]),
                t,
            )
        };
        let key = |t: usize, h: usize| {
            self.rotary(
                &self.norm(&format!("{p}.k_norm"), &k[t][h / groups * d..][..d]),
                t,
            )
        };
        let mut out = vec![];
        for (t, gate) in q_gate.iter().enumerate() {
            let mut row = vec![];
            for h in 0..heads {
                let q = query(t, h);
                let weights = softmax(
                    &(0..=t)
                        .map(|s| dot(&q, &key(s, h)) * (d as f64).powf(-0.5))
                        .collect::<Row>(),
                );
                for i in 0..d {
                    let sum: f64 = weights
                        .iter()
                        .enumerate()
                        .map(|(s, w)| w * v[s][h / groups * d + i])
                        .sum();
                    row.push(sum * sigmoid(gate[h * 2 * d + d + i]));
                }
            }
            out.push(row);
        }
        self.linear(&format!("{p}.o_proj"), &out)
    }

    /// The weight of a product of expert `i`: a tensor of its own where the checkpoint has one,
    /// else its part of the tensor that has all experts, in which the gate's rows stand before the
    /// up's.
    fn expert(&self, p: &str, i: usize, part: &str) -> &[f64] {
        if let Some(own) = self
            .w
            .get(&Self::whole(&format!("{p}.experts.{i}.{part}.weight")))
        {
            return own;
        }
        let size = self.c.experts.inner as usize * self.c.hidden as usize;
        let (all, at) = match part {
            "gate_proj" => ("gate_up_proj", 2 * i),
            "up_proj" => ("gate_up_proj", 2 * i + 1),
            _ => (part, i),
        };
        &self.t(&format!("{p}.experts.{all}"))[at * size..][..size]
    }

    /// 996-1008, with the router (977-985), the experts (941-965) and the shared expert (921-925).
    pub(crate) fn moe(&self, p: &str, x: &[f64]) -> Row {
        let e = &self.c.experts;
        let h = x.len();
        let linear = |name: &str, x: &[f64]| {
            self.linear(&format!("{p}.{name}"), &[x.to_vec()])
                .swap_remove(0)
        };
        let experts = |x: &[f64]| self.given(&format!("{p}.experts"), x);
        let probs = softmax(&linear("gate", x));
        let mut top: Vec<usize> = (0..probs.len()).collect();
        top.sort_by(|a, b| probs[*b].total_cmp(&probs[*a]));
        top.truncate(e.chosen as usize);
        let sum: f64 = top.iter().map(|i| probs[*i]).sum();
        let mut out = vec![0.0; h];
        for (i, prob) in probs.iter().enumerate().filter(|(i, _)| top.contains(i)) {
            let [gate, up] =
                ["gate_proj", "up_proj"].map(|part| product(self.expert(p, i, part), &experts(x)));
            let act: Row = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
            let down = product(self.expert(p, i, "down_proj"), &experts(&act));
            (0..h).for_each(|j| out[j] += down[j] * prob / sum);
        }
        let (gate, up) = (
            linear("shared_expert.gate_proj", x),
            linear("shared_expert.up_proj", x),
        );
        let act: Row = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
        let shared = linear("shared_expert.down_proj", &act);
        let share = sigmoid(linear("shared_expert_gate", x)[0]);
        out.iter().zip(shared).map(|(x, s)| x + share * s).collect()
    }

    pub(crate) fn logits(&self, tokens: &[u64]) -> Vec<Row> {
        self.logits_and_states(tokens).0
    }

    /// 1454-1468 with the layer of 1054-1088, then 1977 as the class of 2017 has it. Also each
    /// recurrent layer's state after the last token, in layer order.
    fn logits_and_states(&self, tokens: &[u64]) -> (Vec<Row>, Vec<Memory>) {
        let h = self.c.hidden as usize;
        let mut x: Vec<Row> = tokens
            .iter()
            .map(|t| self.t("embed_tokens.weight")[*t as usize * h..][..h].to_vec())
            .collect();
        let add = |a: &[Row], b: &[Row]| -> Vec<Row> {
            a.iter()
                .zip(b)
                .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a + b).collect())
                .collect()
        };
        let mut states = vec![];
        for (l, kind) in self.c.layers.iter().enumerate() {
            let p = |name: &str| format!("layers.{l}.{name}");
            let n: Vec<Row> = x
                .iter()
                .map(|x| self.norm(&p("input_layernorm"), x))
                .collect();
            let mixed = match kind {
                LayerKind::Recurrent => {
                    let (mixed, state) = self.gated_delta_net(&p("linear_attn"), &n);
                    states.push(state);
                    mixed
                }
                LayerKind::Attention => self.attention(&p("self_attn"), &n),
            };
            x = add(&x, &mixed);
            let n = x
                .iter()
                .map(|x| self.norm(&p("post_attention_layernorm"), x));
            let experts: Vec<Row> = n.map(|n| self.moe(&p("mlp"), &n)).collect();
            x = add(&x, &experts);
        }
        (
            x.iter()
                .map(|x| product(&self.w["lm_head.weight"], &self.norm("norm", x)))
                .collect(),
            states,
        )
    }
}

// ---------------------------------------------------------------- The two together

pub(crate) fn worst(a: &[Row], b: &[Row]) -> f64 {
    assert_eq!((a.len(), a[0].len()), (b.len(), b[0].len()));
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// The tiny model, its plan data, its weights by leaf, and the authors' logits.
fn tiny() -> (Qwen36Model, GraphWire, Vec<Row>, Vec<Row>) {
    tiny_of(config())
}

fn tiny_of(c: Qwen36Config) -> (Qwen36Model, GraphWire, Vec<Row>, Vec<Row>) {
    let w = weights(&c);
    let m = Qwen36Model::new(c.clone()).expect("graph");
    let g = m.step().graph_data(&m.graph).expect("plan data");
    let by_leaf = by_leaf(&c, &w);
    let logits = Authors { c: &c, w: &w }.logits(&TOKENS);
    (m, g, by_leaf, logits)
}

/// The numbers of each leaf: those of its tensors, one after another.
fn by_leaf(c: &Qwen36Config, w: &BTreeMap<String, Row>) -> Vec<Row> {
    tensors(c)
        .iter()
        .map(|leaf| {
            leaf.tensors
                .iter()
                .flat_map(|t| w[&t.name].clone())
                .collect()
        })
        .collect()
}

fn recurrent(m: &Qwen36Model, layer: usize) -> RecurrentNodes {
    match m.layers[layer].mixer {
        MixerNodes::Recurrent(n) => n,
        MixerNodes::Attention(_) => panic!("layer {layer} attends"),
    }
}

#[test]
fn the_graph_is_the_published_model_with_a_different_weight_in_every_role() {
    let (m, g, w, logits) = tiny();
    let err = worst(&by_graph(&m, &g, &w, &TOKENS), &logits);
    println!("the graph and the authors' forward differ by {err:e}");
    assert!(err < 1e-9, "{err}");
}

/// A list of numbers in a parsed file.
fn numbers(v: &ConfigValue) -> Row {
    let ConfigValue::List(l) = v else {
        panic!("no list: {v:?}")
    };
    let number = |v: &ConfigValue| match v {
        ConfigValue::Int(n) => *n as f64,
        ConfigValue::Real(x) => *x,
        v => panic!("no number: {v:?}"),
    };
    l.iter().map(number).collect()
}

/// **The published code's own answers**, so that the forward written out above is held against more
/// than one reading of the code: every token, its lead and the last logits, by the forward and by
/// the graph.
#[test]
fn the_published_code_gives_the_same_tokens_and_logits() {
    let (m, g, w, _) = tiny();
    let by_name = weights(&m.config);
    let authors = Authors {
        c: &m.config,
        w: &by_name,
    };
    for far in [
        far_from_published(|all| authors.logits(all)),
        far_from_published(|all| by_graph(&m, &g, &w, all)),
    ] {
        println!("the published code's leads and last logits differ by {far:e}");
        assert!(far < 1e-5, "{far}");
    }
}

/// How far the logits that `run` gives for some tokens are from the published code's: the largest
/// difference of the lead of a published token, which is negative if another token leads, and of
/// the last logits, over all prompts.
pub(crate) fn far_from_published(run: impl Fn(&[u64]) -> Vec<Row>) -> f64 {
    let mut file = read_config(PUBLISHED.as_bytes()).expect("the file");
    let Some(ConfigValue::List(cases)) = file.get("cases") else {
        panic!("no cases")
    };
    assert_eq!(cases.len(), 6);
    let mut far = 0.0f64;
    for case in cases {
        let ConfigValue::Map(case) = case else {
            panic!("no case")
        };
        let [prompt, words, leads, last] =
            ["prompt", "tokens", "margins", "last"].map(|k| numbers(&case[k]));
        assert_eq!((words.len(), leads.len(), last.len()), (12, 12, 32));
        assert!(leads.iter().all(|lead| *lead > 0.0));
        // Each token is picked from the logits at the token before it.
        let all: Vec<u64> = prompt
            .iter()
            .chain(&words[..words.len() - 1])
            .map(|t| *t as u64)
            .collect();
        let logits = run(&all);
        for ((row, word), lead) in logits[prompt.len() - 1..].iter().zip(&words).zip(&leads) {
            let word = *word as usize;
            let next = (0..row.len())
                .filter(|i| *i != word)
                .map(|i| row[i])
                .fold(f64::MIN, f64::max);
            far = far.max((row[word] - next - lead).abs());
        }
        far = far.max(worst(&logits[all.len() - 1..], std::slice::from_ref(&last)));
    }
    far
}

/// Two tensors of one shape, bound the other way round.
#[test]
fn each_swap_of_two_weights_is_caught() {
    let (m, g, w, logits) = tiny();
    let names: Vec<String> = tensors(&m.config)
        .into_iter()
        .flat_map(|t| t.tensors)
        .map(|t| t.name)
        .collect();
    let at = |name: &str| names.iter().position(|n| n.ends_with(name)).expect(name);
    for (a, b) in [
        (
            "layers.1.self_attn.k_proj.weight",
            "layers.1.self_attn.v_proj.weight",
        ),
        (
            "layers.1.self_attn.q_norm.weight",
            "layers.1.self_attn.k_norm.weight",
        ),
        (
            "layers.0.linear_attn.in_proj_a.weight",
            "layers.0.linear_attn.in_proj_b.weight",
        ),
        ("layers.0.linear_attn.A_log", "layers.0.linear_attn.dt_bias"),
        (
            "layers.0.linear_attn.conv1d.weight",
            "layers.2.linear_attn.conv1d.weight",
        ),
        (
            "layers.2.input_layernorm.weight",
            "layers.2.post_attention_layernorm.weight",
        ),
        (
            "layers.3.mlp.shared_expert.gate_proj.weight",
            "layers.3.mlp.shared_expert.up_proj.weight",
        ),
        (
            "layers.0.mlp.experts.down_proj",
            "layers.1.mlp.experts.down_proj",
        ),
        ("embed_tokens.weight", "lm_head.weight"),
    ] {
        let mut w = w.clone();
        w.swap(at(a), at(b));
        let err = worst(&by_graph(&m, &g, &w, &TOKENS), &logits);
        println!("{a} for {b}: {err:.4}");
        assert!(err > 1e-3, "{a} for {b}: {err}");
    }
}

/// The two states: what is read, of which layer, of which step.
#[test]
fn each_mistake_in_a_state_is_caught() {
    let (m, g, w, logits) = tiny();
    let (first, second) = (recurrent(&m, 0), recurrent(&m, 2));
    let input =
        |g: &mut GraphWire, node: NodeIxWire, source: NodeIxWire, window: (u64, Option<u64>)| {
            let i = &mut g.nodes[node.0 as usize].inputs[0];
            (i.source.base, i.lo, i.hi) = (source, window.0, window.1);
        };
    let before = (1, Some(2));
    type Plant = (&'static str, NodeIxWire, NodeIxWire, (u64, Option<u64>));
    let plants: [Plant; 10] = [
        (
            "the memory of the step before the last",
            second.memory,
            second.memory,
            (2, Some(3)),
        ),
        ("no memory", second.memory, second.memory, (1, Some(1))),
        (
            "another layer's memory",
            second.memory,
            first.memory,
            before,
        ),
        (
            "the read of the memory before this step",
            second.read,
            second.memory,
            before,
        ),
        (
            "the kept inputs of the step before the last",
            second.kept_inputs,
            second.kept_inputs,
            (2, Some(3)),
        ),
        (
            "no kept inputs",
            second.conv,
            second.kept_inputs,
            (1, Some(1)),
        ),
        (
            "the kept inputs after this step",
            second.conv,
            second.kept_inputs,
            (0, Some(1)),
        ),
        (
            "another layer's kept inputs, read",
            second.conv,
            first.kept_inputs,
            before,
        ),
        (
            "another layer's kept inputs, moved on",
            second.kept_inputs,
            first.kept_inputs,
            before,
        ),
        (
            "the first layer's memory by the second's",
            first.memory,
            second.memory,
            before,
        ),
    ];
    for (what, node, source, window) in plants {
        let mut g = g.clone();
        input(&mut g, node, source, window);
        let err = worst(&by_graph(&m, &g, &w, &TOKENS), &logits);
        println!("{what}: {err:.4}");
        assert!(err > 1e-3, "{what}: {err}");
    }
}

/// A gate left out, a sum without a part, keys of this step alone.
#[test]
fn each_missing_piece_is_caught() {
    let (m, g, w, logits) = tiny();
    let MixerNodes::Attention(a) = m.layers[1].mixer else {
        panic!("layer 1 attends")
    };
    let (r, e) = (recurrent(&m, 0), m.layers[1].experts);
    let plants = [
        ("attention without its gate", a.out, 0, a.attention),
        ("queries that are not turned", a.attention, 0, a.normed[0]),
        ("keys that are not turned", a.attention, 1, a.normed[1]),
        ("the values for the keys", a.normed[1], 0, a.kv[1]),
        ("the memory's result without its gate", r.out, 0, r.normed),
        (
            "the shared expert without its gate",
            e.out,
            1,
            e.shared_down,
        ),
        ("the shared expert alone", e.out, 0, e.shared),
        (
            "the experts' gates on the row before the norm",
            e.gated.gate,
            0,
            m.layers[1].sum_mixer,
        ),
        (
            "the experts' ups on the row before the norm",
            e.gated.up,
            0,
            m.layers[1].sum_mixer,
        ),
        (
            "the gates' half of the weight for the ups",
            e.gated.up,
            2,
            e.gated.weights[0],
        ),
        (
            "the ups' half of the weight for the gates",
            e.gated.gate,
            2,
            e.gated.weights[1],
        ),
    ];
    for (what, node, input, source) in plants {
        let mut g = g.clone();
        g.nodes[node.0 as usize].inputs[input].source.base = source;
        let err = worst(&by_graph(&m, &g, &w, &TOKENS), &logits);
        println!("{what}: {err:.4}");
        assert!(err > 1e-3, "{what}: {err}");
    }
    let mut g = g.clone();
    g.nodes[a.attention.0 as usize].inputs[1..]
        .iter_mut()
        .for_each(|i| i.hi = Some(1));
    let err = worst(&by_graph(&m, &g, &w, &TOKENS), &logits);
    assert!(err > 1e-3, "attention to its own token alone: {err}");
}

/// The same model with a recurrent layer where one attends and the other way round.
#[test]
fn another_order_of_the_layers_is_caught() {
    let c = config();
    let mut other = c.clone();
    other.layers.swap(0, 1);
    let mut w = weights(&c);
    w.extend(weights(&other));
    let m = Qwen36Model::new(other.clone()).expect("graph");
    let g = m.step().graph_data(&m.graph).expect("plan data");
    let by_leaf = by_leaf(&other, &w);
    let err = worst(
        &by_graph(&m, &g, &by_leaf, &TOKENS),
        &Authors { c: &c, w: &w }.logits(&TOKENS),
    );
    assert!(err > 1e-3, "{err}");
    let right = Authors { c: &other, w: &w }.logits(&TOKENS);
    assert!(
        worst(&by_graph(&m, &g, &by_leaf, &TOKENS), &right) < 1e-9,
        "each order is a model of its own"
    );
}

/// One prompt cut into plan invocations of 7 rows, of 3 and 4, and of one each. Row by row each
/// step follows the one before it, so the logits and the states are the authors' however the prompt
/// is cut. Planted: every row follows the last row of the plan invocation before its own, so the
/// rows before it in its own are forgotten. With one row a plan invocation that mistake does not
/// show.
#[test]
fn the_states_do_not_depend_on_how_a_prompt_is_cut() {
    let (m, g, w, _) = tiny();
    let by_name = weights(&m.config);
    let (logits, states) = Authors {
        c: &m.config,
        w: &by_name,
    }
    .logits_and_states(&TOKENS);
    let r = &m.config.recurrent;
    // The state after the last token, a row a value as the graph has it.
    let as_graph = |s: &Memory| -> Row {
        let at = |h: usize, e: usize| s[h].iter().map(move |k| k[e]);
        (0..r.v_heads as usize)
            .flat_map(|h| (0..r.value_dim as usize).flat_map(move |e| at(h, e)))
            .collect()
    };
    let far = |before: &[Option<usize>]| {
        let hist = walk(&m, &g, &w, &TOKENS, before, 0);
        let state = |(layer, s): (usize, &Memory)| {
            let have = hist[recurrent(&m, layer).memory.0 as usize]
                .last()
                .expect("a step")
                .clone();
            worst(&[have], &[as_graph(s)])
        };
        let states = [0, 2]
            .into_iter()
            .zip(&states)
            .map(state)
            .fold(0.0, f64::max);
        (worst(&hist[m.logits.0 as usize], &logits), states)
    };
    for records in [vec![7usize], vec![3, 4], vec![1; 7]] {
        let starts = records
            .iter()
            .scan(0usize, |at, n| Some(std::mem::replace(at, *at + n)));
        let rows = starts
            .zip(&records)
            .flat_map(|(start, n)| (0..*n).map(move |row| (start, row)));
        // The step before a row: the row before it, and for the first row of a plan invocation the
        // last one of the execution before.
        let chained: Vec<_> = rows
            .clone()
            .map(|(start, row)| (start + row).checked_sub(1))
            .collect();
        assert_eq!(chained, chain(TOKENS.len()));
        let (words, states) = far(&chained);
        assert!(
            words < 1e-9 && states < 1e-9,
            "{records:?}: {words}, {states}"
        );
        let planted: Vec<_> = rows.map(|(start, _)| start.checked_sub(1)).collect();
        let (words, states) = far(&planted);
        println!("records of {records:?}, no row after the one before it: logits {words:.4}, states {states:.4}");
        assert_eq!(
            words > 1e-3 && states > 1e-3,
            records.len() < TOKENS.len(),
            "{records:?}: {words}, {states}"
        );
    }
}

/// The published `rms_norm_eps` is the number that the authors' code has as a constant in the
/// memory, so with it an exchange of the two does not show. Here the setting is 1/100: it belongs
/// to every norm, and the memory keeps its 1/1,000,000.
#[test]
fn the_two_epsilons_are_told_apart() {
    let (m, g, w, logits) = tiny();
    assert_eq!(
        (m.config.eps, m.config.eps_memory()),
        ((1, 100), (1, 1_000_000))
    );
    let plants: [(&str, &[&str], usize, u64); 3] = [
        (
            "the setting in the memory",
            &[own_ops::GATED_DELTA, own_ops::GATED_DELTA_READ],
            5,
            100,
        ),
        (
            "the constant in the memory's norm",
            &[ops::RMS_NORM],
            3,
            1_000_000,
        ),
        (
            "the constant in the other norms",
            &[own_ops::RMS_NORM_PLUS_ONE],
            3,
            1_000_000,
        ),
    ];
    for (what, ids, word, den) in plants {
        let mut m = m.clone();
        let ops = m
            .graph
            .ops
            .iter_mut()
            .filter(|r| ids.contains(&r.id.as_str()));
        let changed = ops
            .map(|r| assert_ne!(std::mem::replace(&mut r.attributes[word], den), den))
            .count();
        assert!(changed >= ids.len(), "{what}: {changed} rows");
        let err = worst(&by_graph(&m, &g, &w, &TOKENS), &logits);
        println!("{what}: {err:.4}");
        assert!(err > 1e-3, "{what}: {err}");
    }
}

/// A prompt whose steps before the last only fill what later steps read gives the same last logits.
/// Planted: a value that is carried or kept is left out of that stage.
#[test]
fn a_step_that_only_fills_makes_all_that_later_steps_read() {
    let (m, g, w, logits) = tiny();
    let last = TOKENS.len() - 1;
    let run = |g: &GraphWire| {
        walk(&m, g, &w, &TOKENS, &chain(TOKENS.len()), last).swap_remove(m.logits.0 as usize)
    };
    let have = run(&g);
    assert!(
        have[..last].iter().all(Vec::is_empty),
        "a step that fills makes no logits"
    );
    assert!(worst(&have[last..], &logits[last..]) < 1e-9);
    let outlive = [m.graph.carried(), m.graph.nodes_read_over_steps()].concat();
    assert_eq!(outlive.len(), 8);
    for node in outlive {
        let mut g = g.clone();
        g.stages[STAGE_FILL as usize].nodes.retain(|n| *n != node.0);
        let read = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&g)));
        assert!(
            read.is_err(),
            "node {} is missing and nobody sees it",
            node.0
        );
    }
}

/// Heads that are turned whole take the graph's other branch, which has no part to pass on.
#[test]
fn heads_turned_whole_are_the_published_model_too() {
    let whole = [
        (
            "\"partial_rotary_factor\": 0.25, \"rms",
            "\"partial_rotary_factor\": 1.0, \"rms",
        ),
        (
            "\"partial_rotary_factor\": 0.25, \"rope",
            "\"partial_rotary_factor\": 1.0, \"rope",
        ),
    ];
    let (m, g, w, logits) = tiny_of(config_with(&whole));
    assert_eq!(m.config.attention.turned, m.config.attention.dim);
    assert!(worst(&by_graph(&m, &g, &w, &TOKENS), &logits) < 1e-9);
}

/// The bf16 model is the same graph: only the format words differ, one in each op that has one. Two
/// ops are f32 in both: the chosen experts' weights, and the product that gives one number, the
/// shared expert's gate.
#[test]
fn a_bf16_checkpoint_changes_the_format_words_alone() {
    let (m, ..) = tiny();
    let half = Qwen36Model::new(config_with(&[(
        "\"float32\", \"eos",
        "\"bfloat16\", \"eos",
    )]))
    .expect("graph");
    assert_eq!(m.graph.nodes, half.graph.nodes);
    assert_eq!(m.graph.ops.len(), half.graph.ops.len());
    for (one, other) in m.graph.ops.iter().zip(&half.graph.ops) {
        let mut want = one.clone();
        let kept =
            one.id == own_ops::EXPERT_WEIGHTS || (one.id == ops::MATMUL && one.attributes[1] == 1);
        if FORMATTED.contains(&one.id.as_str()) && !kept {
            *want.attributes.last_mut().expect("a format word") = 0;
        }
        assert_eq!(&want, other);
    }
    let rows = half.weight_sources();
    assert!(rows
        .iter()
        .all(|r| (r.dtype.as_str(), r.codec.id.as_str()) == ("BF16", "coral/bf16")));
}

// ---------------------------------------------------------------- An FP8 checkpoint

/// The tiny configuration as an FP8 checkpoint's in blocks of 4 by 4: each row that is rounded is a
/// whole number of groups, each matrix of a stack a whole number of blocks, the shared expert is as
/// wide as the others, and the list keeps what the published checkpoint's keeps.
pub(crate) fn fp8_config() -> Qwen36Config {
    let kept = (0..4).flat_map(|l| {
        let own: &[&str] = if l % 2 == 0 {
            &["linear_attn.in_proj_a", "linear_attn.in_proj_b"]
        } else {
            &[]
        };
        let named = move |name: &str| format!("\"model.language_model.layers.{l}.{name}\"");
        ["mlp.gate", "mlp.shared_expert_gate"]
            .iter()
            .chain(own)
            .map(|n| named(n))
            .collect::<Vec<_>>()
    });
    let list = kept
        .chain(["\"lm_head\"".to_string()])
        .collect::<Vec<_>>()
        .join(", ");
    let config = format!(
        "\"quantization_config\": {{\"quant_method\": \"fp8\", \"fmt\": \"e4m3\", \"activation_scheme\": \"dynamic\", \
         \"weight_block_size\": [4, 4], \"modules_to_not_convert\": [{list}]}}, \"image_token_id\""
    );
    config_with(&[
        ("\"image_token_id\"", &config),
        (
            "\"shared_expert_intermediate_size\": 7",
            "\"shared_expert_intermediate_size\": 8",
        ),
    ])
}

/// The tiny model as that checkpoint.
fn tiny_fp8() -> (Qwen36Model, GraphWire, Vec<Row>, Vec<Row>) {
    tiny_of(fp8_config())
}

/// **The matrices of one weight in another order give another model.** Two of one shape exchanged:
/// the keys and the values; the shared expert's gate and up; two routed experts; the shared expert
/// and a routed one, whose tensors no shape tells apart. Where the lengths differ, the whole stack
/// in reverse order.
#[test]
fn another_order_in_a_stack_is_caught() {
    let (m, g, w, logits) = tiny_fp8();
    let by_name = weights(&m.config);
    let off = |by_name: &BTreeMap<String, Row>| {
        worst(
            &by_graph(&m, &g, &by_leaf(&m.config, by_name), &TOKENS),
            &logits,
        )
    };
    // The experts that some token of this run is routed to, by layer.
    let steps = walk(&m, &g, &w, &TOKENS, &chain(TOKENS.len()), 0);
    let mut plants = 0;
    for (l, layer) in m.layers.iter().enumerate() {
        let name = |part: &str| format!("model.language_model.layers.{l}.{part}.weight");
        let ids: Vec<f64> = steps[layer.experts.ids.0 as usize].concat();
        let taken: Vec<String> = (0..m.config.experts.count)
            .filter(|e| ids.contains(&(*e as f64)))
            .map(|e| format!("mlp.experts.{e}"))
            .collect();
        let shared = "mlp.shared_expert".to_string();
        let mut pairs = vec![(
            vec!["mlp.shared_expert.gate_proj".into()],
            vec!["mlp.shared_expert.up_proj".to_string()],
        )];
        if l % 2 == 1 {
            pairs.push((
                vec!["self_attn.k_proj".into()],
                vec!["self_attn.v_proj".into()],
            ));
        }
        let whole = |of: &str| {
            ["gate_proj", "up_proj", "down_proj"]
                .map(|part| format!("{of}.{part}"))
                .to_vec()
        };
        pairs.push((whole(&taken[0]), whole(&taken[1])));
        pairs.extend(taken.iter().map(|e| (whole(&shared), whole(e))));
        for (a, b) in pairs {
            let mut planted = by_name.clone();
            for (a, b) in a.iter().zip(&b).map(|(a, b)| (name(a), name(b))) {
                assert_eq!(by_name[&a].len(), by_name[&b].len());
                planted.extend([(a.clone(), by_name[&b].clone()), (b, by_name[&a].clone())]);
            }
            let err = off(&planted);
            println!("layer {l}, {} for {}: {err:.4}", a[0], b[0]);
            assert!(err > 1e-3, "layer {l}, {a:?} for {b:?}: {err}");
            plants += 1;
        }
    }
    assert!(plants >= 4 * 4 + 2, "{plants}");
    let all = tensors(&m.config);
    let stacks: Vec<usize> = (0..all.len())
        .filter(|i| all[*i].tensors.len() > 1)
        .collect();
    // In each of four layers one for the mixer and two for the experts.
    assert_eq!(stacks.len(), 4 * 3);
    for i in stacks {
        let mut w = w.clone();
        w[i] = all[i]
            .tensors
            .iter()
            .rev()
            .flat_map(|t| by_name[&t.name].clone())
            .collect();
        let err = worst(&by_graph(&m, &g, &w, &TOKENS), &logits);
        assert!(
            err > 1e-3,
            "{} the other way round: {err}",
            all[i].tensors[0].name
        );
    }
}

/// The nodes that round, and for each of them the nodes that read it.
fn roundings(m: &Qwen36Model, g: &GraphWire) -> Vec<(usize, Vec<usize>)> {
    let rounds = |n: &usize| m.graph.ops[g.nodes[*n].op as usize].id == own_ops::QUANT_FP8;
    let reads = |n: usize| {
        let reads = move |k: &usize| {
            g.nodes[*k]
                .inputs
                .iter()
                .any(|i| i.source.base.0 == n as u64 && i.edge != LOAD_EDGE)
        };
        (0..g.nodes.len()).filter(reads).collect()
    };
    (0..g.nodes.len())
        .filter(rounds)
        .map(|n| (n, reads(n)))
        .collect()
}

/// Input `from` of node `node` is `to` instead.
fn rewired(g: &GraphWire, node: usize, from: u64, to: u64) -> GraphWire {
    let mut g = g.clone();
    let mut changed = 0;
    for i in g.nodes[node]
        .inputs
        .iter_mut()
        .filter(|i| i.source.base.0 == from)
    {
        i.source.base = NodeIxWire(to);
        changed += 1;
    }
    assert_eq!(changed, 1, "node {node}");
    g
}

#[test]
fn the_fp8_graph_is_the_published_forward_with_each_product_s_input_rounded() {
    let (m, g, w, logits) = tiny_fp8();
    let err = worst(&by_graph(&m, &g, &w, &TOKENS), &logits);
    println!("the FP8 graph and the authors' forward differ by {err:e}");
    assert!(err < 1e-9, "{err}");
    // Five in every layer: two for the mixer's products, one for the experts and the shared one
    // together, and one after the gates of each.
    let read: Vec<usize> = roundings(&m, &g).iter().map(|(_, by)| by.len()).collect();
    // The experts' row is read by four: the routed gates and ups, and the shared ones, are products
    // of their own.
    assert_eq!(
        read,
        [
            [2, 1, 4, 1, 1],
            [3, 1, 4, 1, 1],
            [2, 1, 4, 1, 1],
            [3, 1, 4, 1, 1]
        ]
        .concat()
    );
}

/// Each product that reads a rounded row reads the row itself instead, one at a time: a site left
/// out.
#[test]
fn each_rounding_left_out_is_caught() {
    let (m, g, w, logits) = tiny_fp8();
    let mut plants = 0;
    for (n, by) in roundings(&m, &g) {
        let exact = g.nodes[n].inputs[0].source.base.0;
        for product in by {
            let err = worst(
                &by_graph(&m, &rewired(&g, product, n as u64, exact), &w, &TOKENS),
                &logits,
            );
            println!("node {product} reads {exact}, not rounded: {err:.6}");
            assert!(err > 1e-6, "node {product}: {err}");
            plants += 1;
        }
    }
    assert_eq!(plants, 38);
}

/// The graph with node `n` moved to the earlier index `to`. The nodes from there on move up by one,
/// and every reader follows.
fn earlier(g: &GraphWire, n: usize, to: usize) -> GraphWire {
    let mut g = g.clone();
    g.nodes[to..=n].rotate_right(1);
    g.lens[to..=n].rotate_right(1);
    for i in g.nodes.iter_mut().flat_map(|node| &mut node.inputs) {
        let at = i.source.base.0 as usize;
        i.source.base = NodeIxWire(if at == n {
            to
        } else {
            at + usize::from((to..n).contains(&at))
        } as u64);
    }
    g
}

/// Each product that the checkpoint keeps reads the rounded row that its neighbours read: a site
/// too many. The experts' row is rounded after their scores are computed, so for these the rounding
/// moves before its new reader; moving it alone changes no number.
#[test]
fn each_rounding_too_many_is_caught() {
    let (m, g, w, logits) = tiny_fp8();
    let (mut plants, mut rows) = (0, vec![]);
    for (n, _) in roundings(&m, &g) {
        let exact = g.nodes[n].inputs[0].source.base.0;
        // Two roundings of one row are the same numbers.
        if rows.contains(&exact) {
            continue;
        }
        rows.push(exact);
        for product in 0..g.nodes.len() {
            let reads = g.nodes[product]
                .inputs
                .iter()
                .any(|i| i.source.base.0 == exact && i.edge != LOAD_EDGE);
            if product == n || !reads || m.graph.ops[g.nodes[product].op as usize].id != ops::MATMUL
            {
                continue;
            }
            let planted = if product > n {
                rewired(&g, product, exact, n as u64)
            } else {
                let moved = earlier(&g, n, product);
                assert!(
                    worst(&by_graph(&m, &moved, &w, &TOKENS), &logits) < 1e-9,
                    "node {n} at {product}"
                );
                rewired(&moved, product + 1, exact, product as u64)
            };
            let err = worst(&by_graph(&m, &planted, &w, &TOKENS), &logits);
            println!("node {product} reads {n}, rounded: {err:.6}");
            assert!(err > 1e-6, "node {product}: {err}");
            plants += 1;
        }
    }
    // The write gate and the decay of two layers; the experts' and the shared expert's gate of
    // four.
    assert_eq!(plants, 2 * 2 + 2 * 4);
}

#[test]
fn another_group_or_another_form_of_scale_is_caught() {
    let (m, g, w, logits) = tiny_fp8();
    for (what, word, value) in [
        ("groups of 2", 2, 2),
        ("scales that are powers of two", 3, 1),
    ] {
        let mut m = m.clone();
        let ops = m
            .graph
            .ops
            .iter_mut()
            .filter(|r| r.id == own_ops::QUANT_FP8);
        let changed = ops
            .map(|r| assert_ne!(std::mem::replace(&mut r.attributes[word], value), value))
            .count();
        assert!(changed > 0);
        let err = worst(&by_graph(&m, &g, &w, &TOKENS), &logits);
        println!("{what}: {err:.6}");
        assert!(err > 1e-6, "{what}: {err}");
    }
}
