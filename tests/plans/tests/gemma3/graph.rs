//! The reference graph against the published model (the REF trust row): a tiny Gemma 3 with another
//! weight in every role, run two ways. One way walks [`Gemma3Model::new`]'s graph node by node and
//! takes each weight by its leaf's place in [`tensors`], so it reads whatever tensor the graph
//! bound there. The other is the authors' forward ([`coral_test_plans::authors::gemma3`]), which
//! takes each weight by its checkpoint name. The logits are equal at every place, and no longer
//! when a tensor is exchanged for another of its shape or a setting is wrong.
//!
//! The walk reads each op by its id and words, as the operators' meanings say: it tests which value
//! feeds which op and with which words, not the operators themselves (those are coral-op-dense's).
//! Both ways compute in 64 bits.
use coral_model_gemma3::config::{Gemma3Config, Sight};
use coral_model_gemma3::graph::{gemma_ops, tensors, Gemma3Model, WHOLE_ANGLES, WINDOW_ANGLES};
use coral_plan_schema::graph::Reach;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::token_step::{ops, slot};
use coral_test_plans::authors::gemma3::{
    by_name, config, greedy, logits, numbers, weights, Numbers, CONFIG,
};
use coral_test_plans::authors::published::gemma3;
use std::collections::BTreeMap;

pub type Row = Vec<f64>;

/// The table that the words of `coral/rope-cos` and `coral/rope-sin` name: a row a position, its
/// cosines and then its sines.
fn table(words: &[u64]) -> Row {
    let &[positions, dim, theta, scaled, factor, low, high, original, _] = words else {
        panic!("nine words")
    };
    let frequency = |i: u64| {
        let f = (theta as f64).powf(-2.0 * i as f64 / dim as f64);
        let turns = original as f64 * f / std::f64::consts::TAU;
        assert!(
            scaled == 0 || (turns < low as f64 && low < high),
            "a frequency that the words spare"
        );
        if scaled == 0 {
            f
        } else {
            f / factor as f64
        }
    };
    let row = |p: u64| {
        let angle = move |i: u64| p as f64 * frequency(i);
        (0..dim / 2)
            .map(move |i| angle(i).cos())
            .chain((0..dim / 2).map(move |i| angle(i).sin()))
    };
    (0..positions).flat_map(row).collect()
}

/// `softmax(scores)` times the values.
fn weighted(scores: &[f64], values: &[&[f64]]) -> Row {
    let top = scores.iter().copied().fold(f64::MIN, f64::max);
    let e: Row = scores.iter().map(|s| (s - top).exp()).collect();
    let total: f64 = e.iter().sum();
    (0..values[0].len())
        .map(|j| e.iter().zip(values).map(|(e, v)| e / total * v[j]).sum())
        .collect()
}

/// Attention by the words of `coral/attention`, the scores over the root of `divisor`: what the
/// query `q` of place `p` gets from the keys and values of the places up to it, of which it is
/// given the last ones.
fn attend(w: &[u64], divisor: u64, p: usize, q: &[f64], keys: &[Row], values: &[Row]) -> Row {
    let &[1, heads, kv_heads, dim, mask, window, 0, _] = w else {
        panic!("the words of attention: {w:?}")
    };
    let d = dim as usize;
    // The first place that is given.
    let first = p + 1 - keys.len();
    let sees = |t: usize| match mask {
        1 => first + t <= p,
        2 => first + t <= p && p < first + t + window as usize,
        _ => panic!("mask {mask}"),
    };
    let at: Vec<usize> = (0..keys.len()).filter(|t| sees(*t)).collect();
    let head = |h: usize| {
        let kv = h / (heads / kv_heads) as usize * d;
        let dot = |t: &usize| {
            q[h * d..][..d]
                .iter()
                .zip(&keys[*t][kv..])
                .map(|(a, b)| a * b)
                .sum::<f64>()
        };
        let scores: Row = at
            .iter()
            .map(|t| dot(t) / (divisor as f64).sqrt())
            .collect();
        weighted(
            &scores,
            &at.iter()
                .map(|t| &values[*t][kv..][..d])
                .collect::<Vec<_>>(),
        )
    };
    (0..heads as usize).flat_map(head).collect()
}

/// The logits at every position of `tokens`, walking the graph. `w` is by leaf, in [`tensors`]
/// order.
pub fn by_graph(m: &Gemma3Model, w: &[Row], tokens: &[u32]) -> Vec<Row> {
    let g = &m.graph;
    let leaf: BTreeMap<u64, usize> = m
        .weights
        .iter()
        .enumerate()
        .map(|(i, n)| (n.0, i))
        .collect();
    // Every computed node's value at every position so far.
    let mut hist: Vec<Vec<Row>> = vec![vec![]; g.nodes.len()];
    let mut logits = vec![];
    for (p, token) in tokens.iter().enumerate() {
        for (n, node) in g.nodes.iter().enumerate() {
            let op = &g.ops[node.op];
            let r = &op.attributes;
            let of = |i: usize| -> &[f64] {
                let NodeIxWire(s) = node.inputs[i].0;
                leaf.get(&s)
                    .map_or_else(|| &hist[s as usize][p][..], |at| &w[*at][..])
            };
            let words = |i: usize| r[i] as usize;
            let norm = |plus: f64| -> Row {
                let (x, weight, eps) = (of(0), of(1), r[2] as f64 / r[3] as f64);
                assert_eq!((x.len(), weight.len()), (words(0) * words(1), words(1)));
                let one = |x: &[f64]| {
                    let root = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + eps).sqrt();
                    x.iter()
                        .zip(weight)
                        .map(|(v, w)| v / root * (w + plus))
                        .collect::<Row>()
                };
                x.chunks(words(1)).flat_map(one).collect()
            };
            let gated = |f: fn(f64) -> f64| {
                of(0)
                    .iter()
                    .zip(of(1))
                    .map(|(g, u)| f(*g) * u)
                    .collect::<Row>()
            };
            let value: Row = match op.id.as_str() {
                ops::INPUT => match r[0] {
                    slot::TOKEN => vec![*token as f64],
                    slot::POSITION => vec![p as f64],
                    _ => vec![0.0; node.len as usize],
                },
                ops::WEIGHT => vec![],
                ops::LOOKUP => of(1)[of(0)[0] as usize * words(2)..][..words(2)].to_vec(),
                ops::REPEAT_SLICE => (0..words(0))
                    .map(|k| of(0)[words(1) + k % words(2)])
                    .collect(),
                gemma_ops::SCALE => of(0)
                    .iter()
                    .map(|x| x * r[1] as f64 / r[2] as f64)
                    .collect(),
                gemma_ops::RMS_NORM_PLUS_ONE => norm(1.0),
                ops::RMS_NORM => norm(0.0),
                ops::MATMUL => {
                    assert_eq!((of(0).len(), of(1).len()), (words(2), words(1) * words(2)));
                    times(of(1), of(0))
                }
                ops::ROTATE => {
                    let (cos, sin, d) = (of(1), of(2), words(2));
                    assert_eq!((cos.len(), sin.len()), (d, d));
                    // Each head's pairs (x[j], x[j + d / 2]).
                    let one = |x: &[f64]| {
                        let half = |j: usize| {
                            if j < d / 2 {
                                -x[j + d / 2]
                            } else {
                                x[j - d / 2]
                            }
                        };
                        (0..d)
                            .map(|j| x[j] * cos[j] + half(j) * sin[j])
                            .collect::<Row>()
                    };
                    of(0).chunks(d).flat_map(one).collect()
                }
                ops::ATTENTION | gemma_ops::ATTENTION_SCALED => {
                    let [reads_q, reads_k, reads_v] = [0, 1, 2].map(|i| node.inputs[i].1);
                    assert!(
                        reads_q == Reach::Now && reads_k == reads_v,
                        "the queries of a step, one window of keys and values"
                    );
                    let (sizes, divisor) = r.split_at(8);
                    let divisor = if op.id == ops::ATTENTION {
                        r[3]
                    } else {
                        divisor[0]
                    };
                    // What the graph lets the node read: of all steps so far, or of the last ones.
                    let read = |i: usize| {
                        let all = &hist[node.inputs[i].0 .0 as usize][..];
                        match node.inputs[i].1 {
                            Reach::Prefix => all,
                            Reach::Last(n) => &all[all.len().saturating_sub(n as usize)..],
                            other => panic!("keys and values read by {other:?}"),
                        }
                    };
                    attend(sizes, divisor, p, of(0), read(1), read(2))
                }
                ops::ADD => of(0).iter().zip(of(1)).map(|(a, b)| a + b).collect(),
                gemma_ops::GATED_GELU_TANH => gated(gelu_tanh),
                ops::GATED_SILU => gated(|x| x / (1.0 + (-x).exp())),
                ops::SAMPLE => {
                    let inputs: Vec<NodeIxWire> = node.inputs.iter().map(|i| i.0).collect();
                    assert_eq!(inputs, [m.step.logits, m.step.settings, m.step.position]);
                    assert_eq!(of(0).len(), words(0), "a logit for each word");
                    vec![0.0]
                }
                other => panic!("an op the walk does not know: {other}"),
            };
            if !leaf.contains_key(&(n as u64)) {
                assert_eq!(value.len(), node.len as usize, "node {n}, {}", op.id);
            }
            hist[n].push(value);
        }
        logits.push(hist[m.step.logits.0 as usize][p].clone());
    }
    logits
}

/// `W x`, `W` with a row for each element of the result.
fn times(w: &[f64], x: &[f64]) -> Row {
    w.chunks(x.len())
        .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

/// `gelu_pytorch_tanh`: `torch.nn.functional.gelu(x, approximate="tanh")`.
fn gelu_tanh(x: f64) -> f64 {
    let z = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3));
    0.5 * x * (1.0 + z.tanh())
}

fn worst(a: &[Row], b: &[Row]) -> f64 {
    assert_eq!((a.len(), a[0].len()), (b.len(), b[0].len()));
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// More places than two windows.
const TOKENS: [u32; 8] = [3, 17, 5, 29, 11, 3, 8, 30];
/// Above it a fault is seen; the two ways agree a thousand times closer.
const SEEN: f64 = 1e-6;

/// The configuration `text`, a `config.json`, and its weights by leaf, by the rule of [`numbers`].
/// The tables of angles are in 64 bits, so that two ways can be compared closely.
pub fn small(text: &str) -> (Gemma3Config, Vec<Row>) {
    let c = Gemma3Config::read(&mut coral_test_plans::config(text).expect("a config.json"))
        .expect("a configuration");
    let values = |t: &coral_plan_schema::token_step::CheckpointTensor| match &t.name[..] {
        WINDOW_ANGLES => table(&c.rope_attributes(Sight::Window)),
        WHOLE_ANGLES => table(&c.rope_attributes(Sight::Whole)),
        name => numbers(name, t.shape.iter().product())
            .into_iter()
            .map(f64::from)
            .collect(),
    };
    let weights = tensors(&c).iter().map(values).collect();
    (c, weights)
}

struct Tiny {
    model: Gemma3Model,
    /// By leaf.
    weights: Vec<Row>,
    authors: Vec<Row>,
}

impl Tiny {
    fn new() -> Tiny {
        Tiny::of(CONFIG)
    }

    /// The model of `text`, a `config.json`, with the weights by the rule of [`numbers`].
    fn of(text: &str) -> Tiny {
        let (c, weights) = small(text);
        let named: Numbers = tensors(&c)
            .into_iter()
            .map(|t| t.name)
            .zip(weights.iter().cloned())
            .collect();
        let authors = logits(text, &named, &TOKENS).expect("the forward");
        Tiny {
            model: Gemma3Model::new(c).expect("a graph"),
            weights,
            authors,
        }
    }

    /// How far the logits of graph `m` over the weights `w` are from the authors'.
    fn off(&self, m: &Gemma3Model, w: &[Row]) -> f64 {
        worst(&by_graph(m, w, &TOKENS), &self.authors)
    }
}

#[test]
fn the_graph_is_the_published_model_with_another_weight_in_every_role() {
    let t = Tiny::new();
    let c = &t.model.config;
    assert!(
        c.q_width() != c.hidden
            && c.query_pre_attn_scalar != c.head_dim
            && c.kv_heads > 1
            && c.kv_heads < c.heads
    );
    let off = t.off(&t.model, &t.weights);
    assert!(
        off < SEEN / 1000.0,
        "the graph and the published forward differ by {off}"
    );
}

/// Sizes that all differ from each other, so that one taken for another is seen: in the published
/// ones the window is as long as the query heads of a key head are many, and a head is as wide as
/// the frequencies' divisor.
#[test]
fn the_graph_is_the_published_model_at_other_sizes() {
    let mut text = CONFIG.to_string();
    for (key, from, to) in [
        ("hidden_size", "24", "30"),
        ("intermediate_size", "28", "26"),
        ("num_attention_heads", "6", "10"),
        ("num_key_value_heads", "2", "5"),
        ("head_dim", "8", "16"),
        ("query_pre_attn_scalar", "12", "11"),
        ("num_hidden_layers", "4", "7"),
        ("sliding_window_pattern", "2", "3"),
        ("sliding_window", "3", "4"),
        ("factor", "8.0", "9.0"),
        ("vocab_size", "32", "31"),
    ] {
        let (from, to) = (format!("\"{key}\":{from},"), format!("\"{key}\":{to},"));
        let (from, to) = if key == "vocab_size" {
            (from.replace(',', "}"), to.replace(',', "}"))
        } else {
            (from, to)
        };
        assert_eq!(text.matches(&from).count(), 1, "{from}");
        text = text.replace(&from, &to);
    }
    let t = Tiny::of(&text);
    let off = t.off(&t.model, &t.weights);
    assert!(
        off < SEEN / 1000.0,
        "the graph and the published forward differ by {off}"
    );
}

/// Each tensor exchanged for the next one of its shape: another role of the layer, the same role of
/// the next layer, or the other table of angles.
#[test]
fn a_tensor_in_the_place_of_another_is_seen() {
    let t = Tiny::new();
    let all = tensors(&t.model.config);
    let mut exchanged = 0;
    for (i, a) in all.iter().enumerate() {
        let Some(j) = (i + 1..all.len()).find(|j| all[*j].shape == a.shape) else {
            continue;
        };
        let mut w = t.weights.clone();
        w.swap(i, j);
        let off = t.off(&t.model, &w);
        assert!(off > SEEN, "{} for {}: {off}", a.name, all[j].name);
        exchanged += 1;
    }
    // Every tensor but the last of each of the nine shapes.
    assert_eq!(exchanged, all.len() - 9);
}

/// `m` with each row of op `id` changed by `change`.
fn with_rows(
    m: &Gemma3Model,
    id: &str,
    change: impl Fn(&mut String, &mut Vec<u64>),
) -> Gemma3Model {
    let mut m = m.clone();
    let ops = m.graph.ops.iter_mut().filter(|r| r.id == id);
    assert!(
        ops.map(|r| change(&mut r.id, &mut r.attributes)).count() > 0,
        "no row {id}"
    );
    m
}

#[test]
fn a_wrong_setting_or_operator_is_seen() {
    let t = Tiny::new();
    let m = &t.model;
    let no_window = || {
        let mut m = with_rows(m, ATTENTION_SCALED, |_, w| (w[4], w[5]) = (1, 0));
        for at in m
            .layers
            .iter()
            .map(|l| l.attention.0 as usize)
            .collect::<Vec<_>>()
        {
            m.graph.nodes[at].inputs[1..]
                .iter_mut()
                .for_each(|(_, reach)| *reach = Reach::Prefix);
        }
        m
    };
    let built = |change: fn(&mut Gemma3Config)| {
        let mut c = m.config.clone();
        change(&mut c);
        Gemma3Model::new(c).expect("a graph")
    };
    use gemma_ops::{ATTENTION_SCALED, GATED_GELU_TANH, RMS_NORM_PLUS_ONE, SCALE};
    let faults = [
        ("a window one place longer", built(|c| c.window = 4)),
        ("a window one place shorter", built(|c| c.window = 2)),
        (
            "another layer sees every place",
            built(|c| c.full_attention_interval = 3),
        ),
        ("no window", no_window()),
        (
            "the head's size under the root",
            built(|c| c.query_pre_attn_scalar = c.head_dim),
        ),
        (
            "no scale of the embedding",
            with_rows(m, SCALE, |_, w| (w[1], w[2]) = (1, 1)),
        ),
        (
            "the scale of a bf16 model",
            with_rows(m, SCALE, |_, w| (w[1], w[2]) = (157, 32)),
        ),
        (
            "the weight without the 1",
            with_rows(m, RMS_NORM_PLUS_ONE, |id, _| *id = ops::RMS_NORM.into()),
        ),
        (
            "another epsilon",
            with_rows(m, RMS_NORM_PLUS_ONE, |_, w| w[3] = 100_000),
        ),
        (
            "SiLU for GELU",
            with_rows(m, GATED_GELU_TANH, |id, _| *id = ops::GATED_SILU.into()),
        ),
    ];
    for (what, wrong) in faults {
        let off = t.off(&wrong, &t.weights);
        assert!(off > SEEN, "{what}: {off}");
    }
    // The angles of the layers that see every place, with their frequencies not divided.
    let mut c = m.config.clone();
    c.rope_scaling_factor = None;
    let mut w = t.weights.clone();
    let last = w.len() - 1;
    w[last] = table(&c.rope_attributes(Sight::Whole));
    let off = t.off(m, &w);
    assert!(off > SEEN, "frequencies not divided: {off}");
}

/// Each attention's reach over its keys and values, by layer.
fn reaches(m: &Gemma3Model) -> Vec<Reach> {
    let of = |l: &coral_model_gemma3::graph::Gemma3Layer| {
        let inputs = &m.graph.nodes[l.attention.0 as usize].inputs;
        assert_eq!(
            inputs[1].1, inputs[2].1,
            "the values of the same steps as the keys"
        );
        inputs[1].1
    };
    m.layers.iter().map(of).collect()
}

/// Each attention reads as many steps as its own tokens let it see: the layers with a window the
/// last ones alone, the others all.
#[test]
fn each_attention_reads_the_steps_that_it_sees() {
    let m = Tiny::new().model;
    let window = Reach::Last(m.config.window);
    assert_eq!(reaches(&m), [window, Reach::Prefix, window, Reach::Prefix]);
    for (l, reach) in m.layers.iter().zip(reaches(&m)) {
        let words = &m.graph.ops[m.graph.nodes[l.attention.0 as usize].op].attributes;
        assert!(if words[4] == 2 {
            reach == Reach::Last(words[5])
        } else {
            reach == Reach::Prefix
        });
    }
}

/// Planted: another reach in one layer, with the attention's words as they are. One step fewer, and
/// any window on a layer that sees every place, change the logits. One step more does not, which is
/// what the proof in `coral-op-dense` says: it only keeps a step that nobody needs. No step is
/// refused.
#[test]
fn a_wrong_reach_is_seen() {
    let t = Tiny::new();
    let right = &t.model;
    let with = |layer: usize, reach: Reach| {
        let mut m = right.clone();
        let at = m.layers[layer].attention.0 as usize;
        m.graph.nodes[at].inputs[1].1 = reach;
        m.graph.nodes[at].inputs[2].1 = reach;
        t.off(&m, &t.weights)
    };
    let (window, places) = (t.model.config.window, TOKENS.len() as u64);
    for layer in [0, 2] {
        assert!(
            with(layer, Reach::Last(window - 1)) > SEEN,
            "layer {layer} reads a step too few"
        );
        assert_eq!(
            with(layer, Reach::Last(window + 1)),
            with(layer, Reach::Last(window))
        );
    }
    for (layer, steps) in [(1, window), (3, window), (1, places - 1), (3, places - 1)] {
        assert!(
            with(layer, Reach::Last(steps)) > SEEN,
            "layer {layer} sees every place and reads {steps} steps"
        );
    }
    let none = Gemma3Config {
        window: 0,
        ..right.config.clone()
    };
    assert!(Gemma3Model::new(none).is_err_and(|e| e.contains("last 0 steps")));
}

/// Every op that has a number format in its words has the checkpoint's. The walk computes in 64
/// bits, so it does not see it.
#[test]
fn every_op_computes_in_the_checkpoints_format() {
    for (dtype, format) in [("float32", 1), ("bfloat16", 0)] {
        let mut reader =
            coral_test_plans::config(&CONFIG.replace("float32", dtype)).expect("a config.json");
        let m = Gemma3Model::new(Gemma3Config::read(&mut reader).expect("a configuration"))
            .expect("a graph");
        for r in &m.graph.ops {
            let word = match r.id.as_str() {
                ops::INPUT | ops::WEIGHT | ops::LOOKUP | ops::REPEAT_SLICE | ops::SAMPLE => {
                    continue
                }
                gemma_ops::ATTENTION_SCALED => r.attributes[7],
                _ => *r.attributes.last().expect("words"),
            };
            assert_eq!(word, format, "{} {:?}", r.id, r.attributes);
        }
    }
}

/// The nodes a plan builder names are where the graph has them: the norms of the outputs come
/// before the sums.
#[test]
fn the_named_nodes_are_in_the_graphs_order() {
    let m = Gemma3Model::new(
        Gemma3Config::read(&mut config().expect("a config.json")).expect("a configuration"),
    )
    .expect("a graph");
    let mut last = m.embed[1];
    for l in &m.layers {
        let [q, k, v] = l.qkv;
        let order = [
            l.norm_in,
            q,
            k,
            v,
            l.normed[0],
            l.normed[1],
            l.angles[0],
            l.angles[1],
            l.rotated[0],
            l.rotated[1],
            l.attention,
            l.o,
        ];
        let rest = [
            l.norm_attn,
            l.sum_attn,
            l.norm_ffn,
            l.gate_up[0],
            l.gate_up[1],
            l.act,
            l.down,
            l.norm_down,
            l.sum_ffn,
        ];
        assert!(order.iter().chain(&rest).map(|n| n.0).is_sorted());
        let reads = |n: NodeIxWire| {
            m.graph.nodes[n.0 as usize]
                .inputs
                .iter()
                .map(|i| i.0)
                .collect::<Vec<_>>()
        };
        assert_eq!(reads(l.sum_attn), [last, l.norm_attn]);
        assert_eq!(reads(l.sum_ffn), [l.sum_attn, l.norm_down]);
        last = l.sum_ffn;
    }
    assert_eq!(m.graph.nodes[m.norm_out.0 as usize].inputs[0].0, last);
    assert_eq!(
        m.graph.nodes_read_over_steps(),
        m.layers
            .iter()
            .flat_map(|l| [l.qkv[2], l.rotated[1]])
            .collect::<Vec<_>>()
    );
}

/// How far a logit may be from the published one, as a share of the largest: 32-bit numbers and
/// their sums.
pub const NEAR: f64 = 1e-4;

/// How far `a` is from the logits `b`, as a share of the largest of them.
pub fn share(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let largest = b.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
        / largest
}

/// The published configuration is the one here.
#[test]
fn the_published_answers_are_of_this_model() {
    let read = |text: &str| serde_json::from_str::<serde_json::Value>(text).expect("JSON");
    let (ours, theirs) = (
        read(CONFIG),
        read(include_str!(
            "../../../hardware/bench/reference/tiny_gemma3.json"
        )),
    );
    let ours = ours.as_object().expect("an object");
    // The version names the tool that wrote the file.
    for (key, value) in ours.iter().filter(|(k, _)| *k != "transformers_version") {
        assert_eq!(theirs["config"].get(key), Some(value), "{key}");
    }
}

/// The published code itself, the forward written by hand and the graph give the same tokens and
/// the same last logits.
#[test]
fn the_published_code_gives_the_same_tokens_and_logits() {
    let t = Tiny::new();
    let w = by_name(&weights().expect("weights"));
    let cases = gemma3().expect("the published answers");
    assert_eq!(cases.len(), 6);
    for case in cases {
        let tokens = greedy(CONFIG, &w, &case.prompt, case.tokens.len())
            .expect("words")
            .0;
        assert_eq!(tokens, case.tokens, "{:?}", case.prompt);
        let tokens = [&case.prompt[..], &case.tokens[..case.tokens.len() - 1]].concat();
        let by_hand = logits(CONFIG, &w, &tokens).expect("the forward");
        for (way, last) in [
            ("the forward", by_hand.last()),
            ("the graph", by_graph(&t.model, &t.weights, &tokens).last()),
        ] {
            let off = share(last.expect("a place"), &case.last);
            assert!(off < NEAR, "{way} after {:?}: {off}", case.prompt);
        }
    }
}

/// **The graph says the published code's tokens**, also after prompts longer than the window. A
/// window that lets the layers see the place that the published code masks, or all of them, says
/// another token there.
#[test]
fn the_graph_says_the_published_tokens_and_a_masked_place_would_not() {
    let t = Tiny::new();
    let c = &t.model.config;
    let cases = gemma3().expect("the published answers");
    // The likeliest token after each place that has a published token.
    let said = |m: &Gemma3Model, prompt: &[u32], tokens: &[u32]| -> Vec<u32> {
        let rows = by_graph(
            m,
            &t.weights,
            &[prompt, &tokens[..tokens.len() - 1]].concat(),
        );
        let best = |row: &Row| {
            (0..row.len())
                .max_by(|a, b| row[*a].total_cmp(&row[*b]))
                .expect("a word") as u32
        };
        rows[prompt.len() - 1..].iter().map(best).collect()
    };
    for case in &cases {
        assert_eq!(
            said(&t.model, &case.prompt, &case.tokens),
            case.tokens,
            "{:?}",
            case.prompt
        );
    }
    let long: Vec<_> = cases
        .iter()
        .filter(|case| case.prompt.len() as u64 > c.window)
        .collect();
    assert_eq!(long.len(), 5, "prompts longer than the window");
    for window in [c.window + 1, 64] {
        let wider = Gemma3Model::new(Gemma3Config {
            window,
            ..c.clone()
        })
        .expect("a graph");
        let other = long
            .iter()
            .filter(|case| said(&wider, &case.prompt, &case.tokens) != case.tokens)
            .count();
        println!(
            "MASKED a window of {window}: other words after {other} of {} prompts",
            long.len()
        );
        assert!(other > 0, "a window of {window} changes no word");
    }
}

/// A wrong model says other tokens after the prompts of 3 and of 14 tokens. Without the 2 in the
/// output norms ([`coral_test_plans::authors::gemma3::numbers`]) most of these faults change no
/// token.
#[test]
fn a_fault_changes_a_token() {
    let w = by_name(&weights().expect("weights"));
    let cases = gemma3().expect("the published answers");
    let said = |config: &str, w: &Numbers| -> Vec<Vec<u32>> {
        [&cases[0], &cases[3]]
            .map(|c| {
                greedy(config, w, &c.prompt, c.tokens.len())
                    .expect("words")
                    .0
            })
            .into()
    };
    let right = said(CONFIG, &w);
    let settings = [
        ("\"sliding_window\":3", "\"sliding_window\":4"),
        ("\"sliding_window\":3", "\"sliding_window\":2"),
        ("\"sliding_window\":3", "\"sliding_window\":64"),
        (
            "\"sliding_window_pattern\":2",
            "\"sliding_window_pattern\":3",
        ),
        (
            "\"query_pre_attn_scalar\":12",
            "\"query_pre_attn_scalar\":8",
        ),
        ("\"factor\":8.0", "\"factor\":1.0"),
        (
            "\"rope_local_base_freq\":10000.0",
            "\"rope_local_base_freq\":1000000.0",
        ),
    ];
    for (from, to) in settings {
        assert_eq!(CONFIG.matches(from).count(), 1, "{from}");
        assert_ne!(said(&CONFIG.replace(from, to), &w), right, "{to}");
    }
    let exchanged = [
        ("self_attn.q_norm", "self_attn.k_norm"),
        ("self_attn.k_proj", "self_attn.v_proj"),
        ("mlp.gate_proj", "mlp.up_proj"),
        ("post_attention_layernorm", "post_feedforward_layernorm"),
        ("input_layernorm", "pre_feedforward_layernorm"),
    ];
    for (a, b) in exchanged {
        let [a, b] = [a, b].map(|role| format!("model.layers.1.{role}.weight"));
        let mut wrong = w.clone();
        let (x, y) = (w[&a].clone(), w[&b].clone());
        wrong.insert(a.clone(), y);
        wrong.insert(b, x);
        assert_ne!(said(CONFIG, &wrong), right, "{a}");
    }
}
