//! The reference graph against the published model (the REF trust row): a tiny DeepSeek-V2 with a
//! different weight in every role, run two ways. One way walks `DeepSeekModel::new`'s graph node by
//! node, taking each weight by its leaf's index into [`tensors`], so it reads whatever tensor the
//! builder bound there. The other way is the authors' forward written out by hand from
//! `modeling_deepseek.py` (DeepSeek-V2-Lite, revision 604d5664), taking each weight by its
//! checkpoint name. The two give the same logits at every position. The controls below show that
//! they differ when any two tensors of one shape are exchanged in the graph, and when one of the
//! words that the controls pick is changed.
//!
//! The walk interprets each op by its id and words, as the operators' meanings say: it tests which
//! value feeds which op, not the operators themselves (coral-op-dense tests those).
use crate::config::{Angles, DeepSeekConfig};
use crate::graph::{own, tensors, DeepSeekModel, LeafTensors, FREQUENCIES};
use crate::tests::{each_tensor, reader};
use coral_plan_schema::config::ConfigValue;
use coral_plan_schema::graph::Reach;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::rope::{rope_table, yarn_frequencies, yarn_rope_table};
use coral_plan_schema::token_step::{elements, ops, slot, ROPE_TABLE};
use std::collections::{BTreeMap, BTreeSet};

type Row = Vec<f64>;

/// What the published program itself gives for the tiny model: the authors' own file, run unchanged
/// by `tests/hardware/bench/reference/tiny_reference.py`. The model has a dense layer and two with
/// five experts, no two sizes that a mistake could confuse, and an epsilon of its own, which the
/// norm of the latent does not read. The second file has the same model with three dense layers.
const PUBLISHED: &str =
    include_str!("../../../../tests/hardware/bench/reference/tiny_deepseek.json");
const PUBLISHED_DENSE: &str =
    include_str!("../../../../tests/hardware/bench/reference/tiny_deepseek_dense.json");

/// The configuration in a file of published answers.
fn config(file: &str) -> DeepSeekConfig {
    let (_, rest) = file.split_once("\"config\": ").expect("a config");
    let (text, _) = rest
        .split_once(",\n \"cases\"")
        .expect("the cases after it");
    DeepSeekConfig::read(&mut reader(text)).expect("config")
}

/// A prompt whose tokens together choose every expert of both layers that have experts.
const TOKENS: [u64; 9] = [3, 17, 5, 29, 11, 3, 24, 8, 1];

/// A different, deterministic value for every element of every tensor: a hash `x` of the name and
/// the index, in [-0.5, 0.5), used as `1 + x / 2` in a norm's weight and `3 x` elsewhere. So every
/// layer influences which token is best, and the tests of this model's plans compare that token.
/// The frequencies are the file's, and so is the table of a model that has one.
fn weights(c: &DeepSeekConfig) -> BTreeMap<String, Row> {
    let value = |seed: u64, i: u64| {
        let mut x = seed ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        (x % 1_000_000) as f64 / 1_000_000.0 - 0.5
    };
    let mut out: BTreeMap<String, Row> = each_tensor(c)
        .into_iter()
        .map(|(name, shape)| {
            let step = |h: u64, b: u8| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
            let seed = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, step);
            let norm = name.ends_with("norm.weight");
            let scaled = |x: f64| if norm { 1.0 + x / 2.0 } else { 3.0 * x };
            (
                name,
                (0..elements(&shape))
                    .map(|i| scaled(value(seed, i)))
                    .collect(),
            )
        })
        .collect();
    let file = yarn_frequencies(&c.yarn_words()).expect("frequencies");
    out.insert(
        FREQUENCIES.into(),
        file.entries
            .iter()
            .map(|&w| f64::from(f32::from_bits(w)))
            .collect(),
    );
    if let Angles::Table { positions } = c.angles {
        let table = yarn_rope_table(&c.table_words(positions)).expect("a table");
        out.insert(ROPE_TABLE.into(), numbers(&table.entries));
    }
    out
}

/// The numbers whose 32-bit words these are.
fn numbers(words: &[u32]) -> Row {
    words
        .iter()
        .map(|&w| f64::from(f32::from_bits(w)))
        .collect()
}

/// What each leaf holds, in the order of [`tensors`]: the numbers of its tensors, one tensor after
/// another.
fn by_leaf(leaves: &[LeafTensors], w: &BTreeMap<String, Row>) -> Vec<Row> {
    leaves
        .iter()
        .map(|leaf| {
            leaf.names
                .iter()
                .flat_map(|name| w[name].iter().copied())
                .collect()
        })
        .collect()
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The product of `x` and the matrix `w`, whose rows have `x.len()` elements.
pub(crate) fn linear(w: &[f64], x: &[f64]) -> Row {
    w.chunks_exact(x.len()).map(|r| dot(r, x)).collect()
}

pub(crate) fn softmax(z: &[f64]) -> Row {
    let top = z.iter().copied().fold(f64::MIN, f64::max);
    let e: Row = z.iter().map(|x| (x - top).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.iter().map(|x| x / sum).collect()
}

pub(crate) fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

pub(crate) fn rms_norm(x: &[f64], w: &[f64], eps: f64) -> Row {
    let r = 1.0 / (dot(x, x) / x.len() as f64 + eps).sqrt();
    x.iter().zip(w).map(|(v, s)| v * r * s).collect()
}

/// The indices of the `k` largest, the first of equal ones first.
fn largest(s: &[f64], k: usize) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..s.len()).collect();
    ids.sort_by(|a, b| s[*b].total_cmp(&s[*a]));
    ids.truncate(k);
    ids
}

/// The logits at every position of `tokens`, walking the graph. `w` is indexed by leaf, in
/// [`tensors`] order.
fn by_graph(m: &DeepSeekModel, w: &[Row], tokens: &[u64]) -> Vec<Row> {
    let g = &m.graph;
    // Every node's value at every position so far.
    let mut hist: Vec<Vec<Row>> = vec![vec![]; g.nodes.len()];
    let leaf: BTreeMap<u64, usize> = m
        .weights
        .iter()
        .enumerate()
        .map(|(i, n)| (n.0, i))
        .collect();
    let mut logits = vec![];
    for (p, token) in tokens.iter().enumerate() {
        for (n, node) in g.nodes.iter().enumerate() {
            let op = &g.ops[node.op];
            let k = |i: usize| op.attributes[i] as usize;
            let all = |i: usize| &hist[node.inputs[i].0 .0 as usize];
            let now = |i: usize| -> &[f64] { &all(i)[p] };
            let elementwise = |f: fn(f64, f64) -> f64| {
                now(0).iter().zip(now(1)).map(|(a, b)| f(*a, *b)).collect()
            };
            let value: Row = match op.id.as_str() {
                ops::INPUT => match op.attributes[0] {
                    slot::TOKEN => vec![*token as f64],
                    slot::POSITION => vec![p as f64],
                    _ => vec![0.0; node.len as usize],
                },
                ops::WEIGHT => w[leaf[&(n as u64)]].clone(),
                ops::LOOKUP => now(1)
                    .chunks_exact(k(2))
                    .nth(now(0)[0] as usize)
                    .expect("a row")
                    .to_vec(),
                ops::MATMUL => linear(now(1), now(0)),
                ops::RMS_NORM => rms_norm(
                    now(0),
                    now(1),
                    op.attributes[2] as f64 / op.attributes[3] as f64,
                ),
                ops::ADD => elementwise(|a, b| a + b),
                own::GATED_SILU => elementwise(|gate, up| silu(gate) * up),
                own::SLICE => now(0)
                    .chunks_exact(k(1))
                    .flat_map(|r| r[k(2)..k(2) + k(3)].to_vec())
                    .collect(),
                own::CONCAT => {
                    let rows = now(0).chunks_exact(k(1)).zip(now(1).chunks_exact(k(2)));
                    rows.flat_map(|(a, b)| [a, b].concat()).collect()
                }
                ops::REPEAT_SLICE if k(3) == 1 => now(0)
                    .chunks_exact(k(0))
                    .flat_map(|r| r[k(1)..k(1) + k(2)].to_vec())
                    .collect(),
                own::TURN_COS => now(1).iter().map(|f| (now(0)[0] * f).cos()).collect(),
                own::TURN_SIN => now(1).iter().map(|f| (now(0)[0] * f).sin()).collect(),
                own::ROTATE_PAIRS => {
                    let (cos, sin) = (now(1), now(2));
                    let turned = |(e, x): (usize, &f64), head: &[f64]| {
                        let other = if e % 2 == 0 {
                            -head[e + 1]
                        } else {
                            head[e - 1]
                        };
                        x * cos[e / 2] + other * sin[e / 2]
                    };
                    let heads = now(0).chunks_exact(k(2));
                    heads
                        .flat_map(|h| h.iter().enumerate().map(|x| turned(x, h)).collect::<Row>())
                        .collect()
                }
                own::ATTEND_LATENT => {
                    let (nope, rope, latent, each) = (k(2), k(3), k(4), k(2) + k(5));
                    let gain = op.attributes[6] as f64 / op.attributes[7] as f64;
                    assert_eq!(
                        (node.inputs[3].1, node.inputs[4].1),
                        (Reach::Prefix, Reach::Prefix)
                    );
                    let mut out = vec![];
                    for h in 0..k(1) {
                        let weight = &now(2)[h * each * latent..(h + 1) * each * latent];
                        let (qn, qr) = (
                            &now(0)[h * nope..(h + 1) * nope],
                            &now(1)[h * rope..(h + 1) * rope],
                        );
                        let made: Vec<Row> = all(3).iter().map(|c| linear(weight, c)).collect();
                        let root = ((nope + rope) as f64).sqrt();
                        let score = |(kv, k): (&Row, &Row)| {
                            (dot(qn, &kv[..nope]) + dot(qr, k)) * gain * gain / root
                        };
                        let share = softmax(&made.iter().zip(all(4)).map(score).collect::<Row>());
                        out.extend((nope..each).map(|e| {
                            made.iter()
                                .zip(&share)
                                .map(|(kv, s)| s * kv[e])
                                .sum::<f64>()
                        }));
                    }
                    out
                }
                own::EXPERT_CHOICE => {
                    assert_eq!(op.attributes[2..], [0, 1, 1]);
                    largest(&softmax(now(0)), k(1))
                        .iter()
                        .map(|e| *e as f64)
                        .collect()
                }
                own::EXPERT_WEIGHTS => {
                    assert_eq!(op.attributes[2..4], [0, 0]);
                    let (s, factor) = (
                        softmax(now(0)),
                        op.attributes[4] as f64 / op.attributes[5] as f64,
                    );
                    now(1).iter().map(|e| factor * s[*e as usize]).collect()
                }
                own::EXPERT_PRODUCT => {
                    let (inn, one) = (k(2), k(2) * k(3));
                    assert_eq!(
                        (&op.attributes[5..8], node.inputs.len()),
                        (&[0, op.attributes[0], 1][..], 3),
                        "all, in one weight"
                    );
                    let product = |(j, e): (usize, &f64)| {
                        let weight = &now(2)[*e as usize * one..(*e as usize + 1) * one];
                        let first = if k(4) == 1 { j * inn } else { 0 };
                        linear(weight, &now(0)[first..first + inn])
                    };
                    now(1).iter().enumerate().flat_map(product).collect()
                }
                own::EXPERT_SUM => {
                    let of = |i: usize| {
                        now(0)
                            .iter()
                            .zip(now(1).chunks_exact(k(1)))
                            .map(|(s, y)| s * y[i])
                            .sum::<f64>()
                    };
                    (0..k(1)).map(of).collect()
                }
                ops::SAMPLE => vec![0.0],
                other => panic!("an op the walk does not know: {other}"),
            };
            assert_eq!(value.len() as u64, node.len, "node {n}, {}", op.id);
            if NodeIxWire(n as u64) == m.step.logits {
                logits.push(value.clone());
            }
            hist[n].push(value);
        }
    }
    logits
}

/// `yarn_find_correction_range`, `yarn_linear_ramp_mask` and `_set_cos_sin_cache` (226-309): the
/// frequencies, held as the authors hold them, in 32 bits.
fn authors_frequencies(c: &DeepSeekConfig) -> Row {
    let (dim, base) = (c.rope_dim as f64, c.theta as f64);
    let place = |rotations: f64| {
        dim * (c.yarn.original as f64 / (rotations * 2.0 * std::f64::consts::PI)).ln()
            / (2.0 * base.ln())
    };
    let (low, high) = (
        place(c.yarn.fast as f64).floor().max(0.0),
        place(c.yarn.slow as f64).ceil().min(dim - 1.0),
    );
    (0..c.rope_dim / 2)
        .map(|i| {
            let mask = 1.0 - ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
            let power = base.powf(2.0 * i as f64 / dim);
            let (extra, inter) = (1.0 / power, 1.0 / (c.yarn.factor as f64 * power));
            f64::from((inter * (1.0 - mask) + extra * mask) as f32)
        })
        .collect()
}

/// `apply_rotary_pos_emb` (331-371) of one head at position `p`: the pairs separated into first and
/// second elements, then `x * cos + rotate_half(x) * sin`.
fn authors_rotary(x: &[f64], frequencies: &[f64], p: usize) -> Row {
    let half = x.len() / 2;
    let apart: Row = x
        .iter()
        .step_by(2)
        .chain(x.iter().skip(1).step_by(2))
        .copied()
        .collect();
    let turned = |i: usize| {
        let rotate_half = if i < half {
            -apart[i + half]
        } else {
            apart[i - half]
        };
        let angle = p as f64 * frequencies[i % half];
        apart[i] * angle.cos() + rotate_half * angle.sin()
    };
    (0..x.len()).map(turned).collect()
}

/// `DeepseekV2MLP` (388-390).
fn authors_mlp(w: &BTreeMap<String, Row>, block: &str, x: &[f64]) -> Row {
    let t = |part: &str| &w[&format!("{block}.{part}.weight")];
    let gate = linear(t("gate_proj"), x);
    let act: Row = gate
        .iter()
        .zip(linear(t("up_proj"), x))
        .map(|(g, u)| silu(*g) * u)
        .collect();
    linear(t("down_proj"), &act)
}

/// The logits at every position of `tokens` by the authors' `DeepseekV2ForCausalLM` forward, and
/// every (layer, expert) that was chosen.
fn by_authors(
    c: &DeepSeekConfig,
    w: &BTreeMap<String, Row>,
    tokens: &[u64],
) -> (Vec<Row>, BTreeSet<(u64, usize)>) {
    let (heads, nope, rope) = (c.heads as usize, c.nope_dim as usize, c.rope_dim as usize);
    let (latent, each, head) = (
        c.latent_dim as usize,
        (c.nope_dim + c.value_dim) as usize,
        (c.nope_dim + c.rope_dim) as usize,
    );
    let (eps, frequencies) = (c.eps.0 as f64 / c.eps.1 as f64, authors_frequencies(c));
    let mut used = BTreeSet::new();
    let embedding = w["model.embed_tokens.weight"].chunks_exact(c.hidden as usize);
    let mut hidden: Vec<Row> = tokens
        .iter()
        .map(|t| embedding.clone().nth(*t as usize).expect("a row").to_vec())
        .collect();
    for l in 0..c.layers {
        let layer = format!("model.layers.{l}");
        let t = |name: &str| &w[&format!("{layer}.{name}.weight")];
        let x: Vec<Row> = hidden
            .iter()
            .map(|h| rms_norm(h, t("input_layernorm"), eps))
            .collect();
        // 822-829, 856 and 858-860: each head's query, its second part rotated.
        let q: Vec<Row> = x.iter().map(|x| linear(t("self_attn.q_proj"), x)).collect();
        let query = |i: usize, h: usize| {
            let (qn, qr) = q[i][h * head..(h + 1) * head].split_at(nope);
            [qn.to_vec(), authors_rotary(qr, &frequencies, i)].concat()
        };
        // 831-846 and 862-864: the keys and values of all heads, with the shared key part rotated.
        // The norm has the default epsilon of its class.
        let made: Vec<(Row, Row)> = x
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let compressed = linear(t("self_attn.kv_a_proj_with_mqa"), x);
                let (c_kv, k_pe) = compressed.split_at(latent);
                let normed = rms_norm(c_kv, t("self_attn.kv_a_layernorm"), 1e-6);
                (
                    linear(t("self_attn.kv_b_proj"), &normed),
                    authors_rotary(k_pe, &frequencies, i),
                )
            })
            .collect();
        // 745-751, with `yarn_get_mscale` (247-250), whose `mscale_all_dim` is 0.707.
        let mscale = 0.1 * 0.707 * (c.yarn.factor as f64).ln() + 1.0;
        let scale = ((nope + rope) as f64).powf(-0.5) * mscale * mscale;
        let step = |i: usize, used: &mut BTreeSet<(u64, usize)>| -> Row {
            let mut attended = vec![];
            for h in 0..heads {
                let q = query(i, h);
                // 871-895 under the causal mask.
                let kv = |j: usize| made[j].0[h * each..(h + 1) * each].split_at(nope);
                let score = |j: usize| dot(&q, &[kv(j).0, &made[j].1].concat()) * scale;
                let share = softmax(&(0..=i).map(score).collect::<Row>());
                attended.extend(
                    (0..each - nope).map(|e| (0..=i).map(|j| share[j] * kv(j).1[e]).sum::<f64>()),
                );
            }
            let o = linear(t("self_attn.o_proj"), &attended);
            // 1253-1273.
            let residual: Row = hidden[i].iter().zip(&o).map(|(a, b)| a + b).collect();
            let y = rms_norm(&residual, t("post_attention_layernorm"), eps);
            let out = if l < c.dense_layers {
                authors_mlp(w, &format!("{layer}.mlp"), &y)
            } else {
                // 420-467 and 568-588: the gate, the chosen experts scaled, the shared experts.
                let scores = softmax(&linear(t("mlp.gate"), &y));
                let mut sum = authors_mlp(w, &format!("{layer}.mlp.shared_experts"), &y);
                for e in largest(&scores, c.experts_per_token as usize) {
                    used.insert((l, e));
                    let factor = scores[e] * (c.expert_factor.0 as f64 / c.expert_factor.1 as f64);
                    let result = authors_mlp(w, &format!("{layer}.mlp.experts.{e}"), &y);
                    sum.iter_mut()
                        .zip(result)
                        .for_each(|(s, r)| *s += r * factor);
                }
                sum
            };
            residual.iter().zip(&out).map(|(a, b)| a + b).collect()
        };
        hidden = (0..hidden.len()).map(|i| step(i, &mut used)).collect();
    }
    let head = |h: &Row| {
        linear(
            &w["lm_head.weight"],
            &rms_norm(h, &w["model.norm.weight"], eps),
        )
    };
    (hidden.iter().map(head).collect(), used)
}

fn worst(a: &[Row], b: &[Row]) -> f64 {
    assert_eq!((a.len(), a[0].len()), (b.len(), b[0].len()));
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// The tiny model, its weights by name, and the authors' logits.
fn both() -> (DeepSeekModel, BTreeMap<String, Row>, Vec<Row>) {
    let c = config(PUBLISHED);
    let w = weights(&c);
    let (authors, used) = by_authors(&c, &w, &TOKENS);
    assert_eq!(
        used.len(),
        10,
        "an expert that no token takes hides a mistake in its weights: {used:?}"
    );
    (DeepSeekModel::new(c).expect("graph"), w, authors)
}

#[test]
fn the_graph_is_the_published_model_with_a_different_weight_in_every_role() {
    let (m, w, authors) = both();
    let error = worst(
        &by_graph(&m, &by_leaf(&tensors(&m.config), &w), &TOKENS),
        &authors,
    );
    assert!(
        error < 1e-9,
        "the graph and the authors' forward differ by {error}"
    );
}

/// Control: any two tensors of one shape exchanged, as by a builder that binds each to the other's
/// leaf.
#[test]
fn every_exchange_of_two_tensors_of_one_shape_is_seen() {
    let (m, w, authors) = both();
    let (all, leaves) = (each_tensor(&m.config), tensors(&m.config));
    let mut tried = 0;
    for (i, (a, shape)) in all.iter().enumerate() {
        for (b, _) in all[i + 1..].iter().filter(|(_, other)| other == shape) {
            let mut swapped = w.clone();
            swapped.insert(a.clone(), w[b].clone());
            swapped.insert(b.clone(), w[a].clone());
            let error = worst(
                &by_graph(&m, &by_leaf(&leaves, &swapped), &TOKENS),
                &authors,
            );
            assert!(error > 1e-6, "{a} and {b} exchanged went unseen ({error})");
            tried += 1;
        }
    }
    assert!(tried > 250, "only {tried} exchanges were tried");
}

/// Control: the experts' lists in orders that another graph could have. Each list has the right
/// tensors, of the right shape, so only the numbers tell.
#[test]
fn another_order_of_the_experts_is_seen() {
    let (m, w, authors) = both();
    let leaves = tensors(&m.config);
    let first = leaves
        .iter()
        .position(|leaf| leaf.names.len() > 1)
        .expect("a list");
    assert_eq!(
        (leaves[first].names.len(), leaves[first + 1].names.len()),
        (10, 5)
    );
    type Change = (&'static str, usize, fn(&mut Vec<String>));
    let changes: [Change; 4] = [
        ("all gates, then all ups", first, |names| {
            names.sort_by_key(|name| name.contains("up_proj"))
        }),
        ("the up before the gate", first, |names| {
            names.chunks_exact_mut(2).for_each(|pair| pair.swap(0, 1))
        }),
        ("the last expert first", first, |names| {
            names.rotate_right(2)
        }),
        ("the last expert's down first", first + 1, |names| {
            names.rotate_right(1)
        }),
    ];
    for (what, leaf, change) in changes {
        let mut other = leaves.clone();
        change(&mut other[leaf].names);
        assert_ne!(other, leaves, "{what}");
        let error = worst(&by_graph(&m, &by_leaf(&other, &w), &TOKENS), &authors);
        assert!(error > 1e-6, "{what} went unseen ({error})");
    }
}

/// Control: one word of one op spec, or the order of two inputs, changed in the graph.
#[test]
fn a_changed_word_or_order_is_seen() {
    let (m, w, authors) = both();
    let w = by_leaf(&tensors(&m.config), &w);
    let row = |m: &DeepSeekModel, n: NodeIxWire| m.graph.nodes[n.0 as usize].op;
    let l = m.layers[2];
    let crate::graph::FeedForward::Experts(x) = l.feed_forward else {
        panic!("layer 2 has no experts")
    };
    // The node whose row is changed, the word, its new value: the gain left out, the latent's
    // epsilon taken from the config, the factor of the experts' weights left out, and the ups read
    // from the gates' half of the weight.
    for (what, n, word, value) in [
        ("the gain", l.attention, 6, m.config.yarn.score_scale.1),
        ("the latent's epsilon", l.latent, 3, 100),
        ("the experts' factor", x.weights, 4, 2),
        (
            "the ups' half of the weight",
            x.gate_and_up_weights[1],
            2,
            0,
        ),
    ] {
        let mut changed = m.clone();
        let at = row(&m, n);
        assert_ne!(changed.graph.ops[at].attributes[word], value, "{what}");
        changed.graph.ops[at].attributes[word] = value;
        let error = worst(&by_graph(&changed, &w, &TOKENS), &authors);
        assert!(error > 1e-6, "{what} went unseen ({error})");
    }
    // Two inputs of one length exchanged: the cosines for the sines, the gate for the up
    // projection.
    for (what, n, a, b) in [
        ("the cosines and the sines of the key", l.key_rope, 1, 2),
        ("the cosines and the sines of the query", l.query_rope, 1, 2),
        (
            "the gate and the up projection of the experts",
            x.routed.act,
            0,
            1,
        ),
        (
            "the gate and the up projection of the shared experts",
            x.shared.act,
            0,
            1,
        ),
    ] {
        let mut changed = m.clone();
        changed.graph.nodes[n.0 as usize].inputs.swap(a, b);
        let error = worst(&by_graph(&changed, &w, &TOKENS), &authors);
        assert!(error > 1e-6, "{what} went unseen ({error})");
    }
    // The key part not rotated.
    let mut changed = m.clone();
    let unturned = m.graph.nodes[l.key_rope.0 as usize].inputs[0].0;
    changed.graph.nodes[l.attention.0 as usize].inputs[4].0 = unturned;
    let error = worst(&by_graph(&changed, &w, &TOKENS), &authors);
    assert!(error > 1e-6, "an unturned key went unseen ({error})");
}

/// One prompt of a file: its tokens, the tokens that the published program gave after it, and the
/// logits from which the last one was chosen.
struct Case {
    prompt: Vec<u64>,
    tokens: Vec<u64>,
    last: Row,
}

fn cases(file: &str) -> Vec<Case> {
    let number = |v: &ConfigValue| match v {
        ConfigValue::Int(n) => *n as f64,
        ConfigValue::Real(x) => *x,
        other => panic!("no number: {other:?}"),
    };
    let Some(ConfigValue::List(cases)) = reader(file).get("cases").cloned() else {
        panic!("no cases")
    };
    let read = |case: ConfigValue| {
        let ConfigValue::Map(case) = case else {
            panic!("no case")
        };
        let row = |key: &str| match &case[key] {
            ConfigValue::List(l) => l.iter().map(number).collect::<Row>(),
            other => panic!("no list: {other:?}"),
        };
        let ids = |key: &str| row(key).iter().map(|x| *x as u64).collect();
        Case {
            prompt: ids("prompt"),
            tokens: ids("tokens"),
            last: row("last"),
        }
    };
    cases.into_iter().map(read).collect()
}

/// The forward by hand and the graph, both against the published program: every token it gave after
/// each prompt, and the logits of the last one.
#[test]
fn the_published_program_gives_the_same_tokens_and_logits() {
    let mut compared = 0;
    for file in [PUBLISHED, PUBLISHED_DENSE] {
        let c = config(file);
        let w = weights(&c);
        let held = by_leaf(&tensors(&c), &w);
        let m = DeepSeekModel::new(c.clone()).expect("graph");
        for case in cases(file) {
            let (last, given) = case.tokens.split_last().expect("tokens");
            let tokens = [&case.prompt[..], given].concat();
            for logits in [by_authors(&c, &w, &tokens).0, by_graph(&m, &held, &tokens)] {
                let best: Vec<u64> = logits[case.prompt.len() - 1..]
                    .iter()
                    .map(|row| largest(row, 1)[0] as u64)
                    .collect();
                assert_eq!(
                    (&best[..given.len()], best[given.len()]),
                    (given, *last),
                    "{:?}",
                    case.prompt
                );
                let error = worst(
                    &logits[tokens.len() - 1..],
                    std::slice::from_ref(&case.last),
                );
                assert!(
                    error < 1e-4,
                    "{:?}: the last logits differ by {error}",
                    case.prompt
                );
            }
            compared += case.tokens.len();
        }
    }
    assert!(compared >= 100, "only {compared} tokens were compared");
}

/// **With its angles from a table the model is the same**: the graph that looks them up gives the
/// authors' logits, up to what 32 bits an entry leave, and the published program's tokens.
/// Controls: the sines in front of the cosines, a table without YaRN's stretch, and one row for all
/// positions are each seen. A table shifted by a position is no fault: attention reads only how far
/// apart two positions are.
#[test]
fn the_graph_with_a_table_is_the_published_model() {
    let mut compared = 0;
    for file in [PUBLISHED, PUBLISHED_DENSE] {
        let c = config(file);
        let positions = c.max_context_tokens;
        let c = c.by_table(positions).expect("a table");
        let w = weights(&c);
        let m = DeepSeekModel::new(c.clone()).expect("graph");
        let held = by_leaf(&tensors(&c), &w);
        let authors = by_authors(&c, &w, &TOKENS).0;
        let error = worst(&by_graph(&m, &held, &TOKENS), &authors);
        assert!(
            error < 1e-5,
            "the graph and the authors' forward differ by {error}"
        );
        for case in cases(file) {
            let (last, given) = case.tokens.split_last().expect("tokens");
            let tokens = [&case.prompt[..], given].concat();
            let best: Vec<u64> = by_graph(&m, &held, &tokens)[case.prompt.len() - 1..]
                .iter()
                .map(|row| largest(row, 1)[0] as u64)
                .collect();
            assert_eq!((&best[..given.len()], best[given.len()]), (given, *last));
            compared += case.tokens.len();
        }
        let table = held.last().expect("the table");
        let rope = c.rope_dim as usize;
        let sines_first: Row = table
            .chunks_exact(rope)
            .flat_map(|r| [&r[rope / 2..], &r[..rope / 2]].concat())
            .collect();
        let plain = [positions, c.rope_dim, c.theta, 0, 0, 0, 0, 0, 1];
        let unstretched = numbers(&rope_table(&plain).expect("a table").entries);
        let one_row = table[..rope].repeat(table.len() / rope);
        for (what, wrong) in [
            ("the sines first", sines_first),
            ("no stretch", unstretched),
            ("one row for all positions", one_row),
        ] {
            let mut held = held.clone();
            *held.last_mut().expect("the table") = wrong;
            let error = worst(&by_graph(&m, &held, &TOKENS), &authors);
            assert!(error > 1e-3, "{what} went unseen ({error})");
        }
    }
    assert!(compared >= 100, "only {compared} tokens were compared");
}
