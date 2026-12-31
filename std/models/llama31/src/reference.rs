//! The reference graph against the published model (the REF trust row): a tiny Llama with a
//! different weight in every role, run two ways. One way walks `Model::new`'s graph node by node,
//! taking each weight by its leaf's index into [`tensors`], so it reads whatever tensor the builder
//! bound there. The other way is Hugging Face's `LlamaForCausalLM` forward written out by hand from
//! its code (`modeling_llama.py`), taking each weight by its checkpoint name. The two give the same
//! logits at every position; with a layer's `k_proj` and `v_proj` swapped they do not.
//!
//! The graph walk interprets each op by its row id and words, as the operators' meanings say: it
//! tests which value feeds which op, not the operators themselves (coral-op-dense tests those).
use super::tests::reader;
use super::{ops, tensors, Config, Model, ModelGraph};
use coral_plan_schema::graph::Reach;
use coral_plan_schema::ids::NodeIxWire;
use std::collections::BTreeMap;

/// The tiny model: two layers, two query heads over one key head (grouped), untied head, a short
/// context.
pub(crate) fn config() -> Config {
    let text = super::tests::eight_b_text()
        .replace("\"hidden_size\":4096", "\"hidden_size\":16")
        .replace("\"intermediate_size\":14336", "\"intermediate_size\":24")
        .replace("\"num_attention_heads\":32", "\"num_attention_heads\":2")
        .replace("\"num_hidden_layers\":32", "\"num_hidden_layers\":2")
        .replace("\"num_key_value_heads\":8", "\"num_key_value_heads\":1")
        .replace("\"vocab_size\":128256", "\"vocab_size\":32")
        .replace(
            "\"max_position_embeddings\":131072",
            "\"max_position_embeddings\":64",
        )
        .replace("\"bfloat16\"", "\"float32\"");
    Config::read(&mut reader(&text)).expect("config")
}

/// A different, deterministic value for every element of `t`: a hash of the name and the index, in
/// [-0.5, 0.5).
pub(crate) fn made_up(t: &super::CheckpointTensor) -> Vec<f64> {
    let n: u64 = t.shape.iter().product();
    let seed = t.name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    (0..n)
        .map(|i| {
            let mut x = seed ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
            x ^= x >> 33;
            (x % 1_000_000) as f64 / 1_000_000.0 - 0.5
        })
        .collect()
}

/// [`made_up`] for every tensor of the model but the table of angles.
fn weights(c: &Config) -> BTreeMap<String, Vec<f64>> {
    let mut out = BTreeMap::new();
    for t in tensors(c) {
        out.insert(t.name.clone(), made_up(&t));
    }
    // The rotary table as the target's file holds it: row p is the cosines, then the sines, of
    // position p's angles (rope_theta, with the config's scaling left out: both ways read the same
    // table).
    let d = c.head_dim() as usize;
    let mut table = vec![];
    for p in 0..c.max_context_tokens {
        let angles: Vec<f64> = (0..d / 2)
            .map(|j| p as f64 / (c.theta as f64).powf(2.0 * j as f64 / d as f64))
            .collect();
        table.extend(angles.iter().map(|a| a.cos()));
        table.extend(angles.iter().map(|a| a.sin()));
    }
    out.insert(super::ROPE_TABLE.to_string(), table);
    out
}

/// The logits at every position of `tokens`, walking the graph. `w` is indexed by leaf, in
/// [`tensors`] order.
fn by_graph(m: &Model, w: &[Vec<f64>], tokens: &[u64]) -> Vec<Vec<f64>> {
    let held = m
        .weights
        .iter()
        .zip(w)
        .map(|(n, w)| (n.0, w.clone()))
        .collect();
    let steps: Vec<_> = tokens
        .iter()
        .enumerate()
        .map(|(p, t)| step(*t, p, &[]))
        .collect();
    walk(&m.graph, &held, &steps)[m.logits.0 as usize].clone()
}

/// What the input leaves of one step hold, by their slots: a token, its position, and `more`.
pub(crate) fn step(
    token: u64,
    position: usize,
    more: &[(u64, Vec<f64>)],
) -> BTreeMap<u64, Vec<f64>> {
    let mut leaves = BTreeMap::from([
        (super::slot::TOKEN, vec![token as f64]),
        (super::slot::POSITION, vec![position as f64]),
    ]);
    leaves.extend(more.iter().cloned());
    leaves
}

/// **Every node's value at every step**, by node, then by step. `w` has the weights by their nodes
/// and `steps` the input leaves of each step; a slot that a step does not name holds zeros.
pub(crate) fn walk(
    g: &ModelGraph,
    w: &BTreeMap<u64, Vec<f64>>,
    steps: &[BTreeMap<u64, Vec<f64>>],
) -> Vec<Vec<Vec<f64>>> {
    let mut hist: Vec<Vec<Vec<f64>>> = vec![vec![]; g.nodes.len()];
    for (p, leaves) in steps.iter().enumerate() {
        for (n, node) in g.nodes.iter().enumerate() {
            let op = &g.ops[node.op];
            let now = |s: NodeIxWire| hist[s.0 as usize][p].clone();
            let ins: Vec<NodeIxWire> = node.inputs.iter().map(|(s, _)| *s).collect();
            let value: Vec<f64> = match op.id.as_str() {
                ops::INPUT => leaves
                    .get(&op.attributes[0])
                    .cloned()
                    .unwrap_or_else(|| vec![0.0; node.len as usize]),
                ops::WEIGHT => w[&(n as u64)].clone(),
                "coral/concat" => ins.iter().flat_map(|s| now(*s)).collect(),
                ops::FIRST_LARGEST => {
                    let x = now(ins[0]);
                    let first =
                        (0..x.len()).fold(0, |best, i| if x[i] > x[best] { i } else { best });
                    vec![first as f64]
                }
                ops::LOOKUP => {
                    let (i, table) = (now(ins[0])[0] as usize, now(ins[1]));
                    let width = op.attributes[2] as usize;
                    table[i * width..(i + 1) * width].to_vec()
                }
                ops::REPEAT_SLICE => {
                    let (x, start, len) = (
                        now(ins[0]),
                        op.attributes[1] as usize,
                        op.attributes[2] as usize,
                    );
                    (0..op.attributes[0] as usize)
                        .map(|k| x[start + k % len])
                        .collect()
                }
                ops::RMS_NORM => {
                    let (x, wt) = (now(ins[0]), now(ins[1]));
                    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
                    let r = 1.0 / (ms + op.attributes[2] as f64 / op.attributes[3] as f64).sqrt();
                    x.iter().zip(&wt).map(|(v, s)| v * r * s).collect()
                }
                ops::MATMUL => {
                    let (x, wt) = (now(ins[0]), now(ins[1]));
                    let (out, inn) = (op.attributes[1] as usize, op.attributes[2] as usize);
                    (0..out)
                        .map(|o| (0..inn).map(|i| wt[o * inn + i] * x[i]).sum())
                        .collect()
                }
                ops::ROTATE => {
                    let (x, cos, sin) = (now(ins[0]), now(ins[1]), now(ins[2]));
                    let d = op.attributes[2] as usize;
                    let mut y = vec![0.0; x.len()];
                    for h in 0..op.attributes[1] as usize {
                        for j in 0..d {
                            // rotate_half: (-x2, x1).
                            let rh = if j < d / 2 {
                                -x[h * d + j + d / 2]
                            } else {
                                x[h * d + j - d / 2]
                            };
                            y[h * d + j] = x[h * d + j] * cos[j] + rh * sin[j];
                        }
                    }
                    y
                }
                ops::ATTENTION => {
                    let q = now(ins[0]);
                    let (heads, kvh, d) = (
                        op.attributes[1] as usize,
                        op.attributes[2] as usize,
                        op.attributes[3] as usize,
                    );
                    // Both name the same steps, and the operator's words say so too.
                    let from = match (
                        node.inputs[1].1,
                        node.inputs[2].1,
                        op.attributes[4],
                        op.attributes[5],
                    ) {
                        (Reach::Prefix, Reach::Prefix, 1, 0) => 0,
                        (Reach::Last(k), Reach::Last(v), 2, w) if k == v && k == w => {
                            (p + 1).saturating_sub(k as usize)
                        }
                        other => panic!("an attention that the walk does not know: {other:?}"),
                    };
                    let keys = &hist[ins[1].0 as usize];
                    let vals = &hist[ins[2].0 as usize];
                    let mut out = vec![0.0; heads * d];
                    for h in 0..heads {
                        let kh = h / (heads / kvh);
                        let scores: Vec<f64> = (from..=p)
                            .map(|t| {
                                (0..d)
                                    .map(|j| q[h * d + j] * keys[t][kh * d + j])
                                    .sum::<f64>()
                                    / (d as f64).sqrt()
                            })
                            .collect();
                        let top = scores.iter().cloned().fold(f64::MIN, f64::max);
                        let e: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                        let z: f64 = e.iter().sum();
                        for (t, et) in (from..).zip(e.iter()) {
                            for j in 0..d {
                                out[h * d + j] += et / z * vals[t][kh * d + j];
                            }
                        }
                    }
                    out
                }
                ops::ADD => {
                    let (a, b) = (now(ins[0]), now(ins[1]));
                    a.iter().zip(&b).map(|(x, y)| x + y).collect()
                }
                ops::GATED_SILU => {
                    let (gt, up) = (now(ins[0]), now(ins[1]));
                    gt.iter()
                        .zip(&up)
                        .map(|(x, u)| x / (1.0 + (-x).exp()) * u)
                        .collect()
                }
                ops::SAMPLE => vec![0.0],
                other => panic!("an op the walk does not know: {other}"),
            };
            hist[n].push(value);
        }
    }
    hist
}

/// The logits at every position, by Hugging Face's `LlamaForCausalLM` forward, written out from
/// `modeling_llama.py`: embed_tokens; per layer input_layernorm, q/k/v_proj, apply_rotary_pos_emb
/// (rotate_half), repeat_kv, causal softmax of q k^T / sqrt(head_dim), o_proj, residual,
/// post_attention_layernorm, down_proj(act(gate_proj) * up_proj), residual; norm; lm_head. Each
/// weight by its checkpoint name.
fn by_hf(c: &Config, w: &BTreeMap<String, Vec<f64>>, tokens: &[u64]) -> Vec<Vec<f64>> {
    let (h, f, d) = (c.hidden as usize, c.ffn_dim as usize, c.head_dim() as usize);
    let (nh, nkv) = (c.heads as usize, c.kv_heads as usize);
    let eps = c.eps.0 as f64 / c.eps.1 as f64;
    let t = |name: &str| &w[name];
    let linear = |x: &[f64], wt: &[f64], out: usize| -> Vec<f64> {
        let inn = x.len();
        (0..out)
            .map(|o| (0..inn).map(|i| wt[o * inn + i] * x[i]).sum())
            .collect()
    };
    let norm = |x: &[f64], wt: &[f64]| -> Vec<f64> {
        let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + eps).sqrt();
        x.iter().zip(wt).map(|(v, s)| v * r * s).collect()
    };
    let rope = &w[super::ROPE_TABLE];
    let rotary = |x: &[f64], heads: usize, pos: usize| -> Vec<f64> {
        let (cs, sn) = (
            &rope[pos * d..pos * d + d / 2],
            &rope[pos * d + d / 2..pos * d + d],
        );
        let mut y = vec![0.0; x.len()];
        for hh in 0..heads {
            let xs = &x[hh * d..hh * d + d];
            for j in 0..d / 2 {
                let (x1, x2) = (xs[j], xs[j + d / 2]);
                y[hh * d + j] = x1 * cs[j] - x2 * sn[j];
                y[hh * d + j + d / 2] = x2 * cs[j] + x1 * sn[j];
            }
        }
        y
    };
    let n = tokens.len();
    let mut hidden: Vec<Vec<f64>> = tokens
        .iter()
        .map(|tk| t("model.embed_tokens.weight")[*tk as usize * h..(*tk as usize + 1) * h].to_vec())
        .collect();
    for l in 0..c.layers as usize {
        let p = format!("model.layers.{l}.");
        let x: Vec<Vec<f64>> = hidden
            .iter()
            .map(|v| norm(v, t(&format!("{p}input_layernorm.weight"))))
            .collect();
        let q: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                rotary(
                    &linear(&x[i], t(&format!("{p}self_attn.q_proj.weight")), nh * d),
                    nh,
                    i,
                )
            })
            .collect();
        let k: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                rotary(
                    &linear(&x[i], t(&format!("{p}self_attn.k_proj.weight")), nkv * d),
                    nkv,
                    i,
                )
            })
            .collect();
        let v: Vec<Vec<f64>> = (0..n)
            .map(|i| linear(&x[i], t(&format!("{p}self_attn.v_proj.weight")), nkv * d))
            .collect();
        for i in 0..n {
            let mut a = vec![0.0; nh * d];
            for hh in 0..nh {
                let kh = hh / (nh / nkv);
                let s: Vec<f64> = (0..=i)
                    .map(|j| {
                        (0..d)
                            .map(|e| q[i][hh * d + e] * k[j][kh * d + e])
                            .sum::<f64>()
                            / (d as f64).sqrt()
                    })
                    .collect();
                let top = s.iter().cloned().fold(f64::MIN, f64::max);
                let ex: Vec<f64> = s.iter().map(|x| (x - top).exp()).collect();
                let z: f64 = ex.iter().sum();
                for (j, e) in ex.iter().enumerate() {
                    for dd in 0..d {
                        a[hh * d + dd] += e / z * v[j][kh * d + dd];
                    }
                }
            }
            let o = linear(&a, t(&format!("{p}self_attn.o_proj.weight")), h);
            let r: Vec<f64> = hidden[i].iter().zip(&o).map(|(x, y)| x + y).collect();
            let xn = norm(&r, t(&format!("{p}post_attention_layernorm.weight")));
            let g = linear(&xn, t(&format!("{p}mlp.gate_proj.weight")), f);
            let u = linear(&xn, t(&format!("{p}mlp.up_proj.weight")), f);
            let act: Vec<f64> = g
                .iter()
                .zip(&u)
                .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            let down = linear(&act, t(&format!("{p}mlp.down_proj.weight")), h);
            hidden[i] = r.iter().zip(&down).map(|(x, y)| x + y).collect();
        }
    }
    let head = if c.tied_embeddings {
        t("model.embed_tokens.weight")
    } else {
        t("lm_head.weight")
    };
    hidden
        .iter()
        .map(|v| linear(&norm(v, t("model.norm.weight")), head, c.vocab as usize))
        .collect()
}

pub(crate) fn worst(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

#[test]
fn the_graph_is_the_published_model_with_a_different_weight_in_every_role() {
    let c = config();
    assert!(!c.tied_embeddings && c.kv_heads < c.heads);
    let m = Model::new(c.clone()).expect("graph");
    let w = weights(&c);
    let by_leaf: Vec<Vec<f64>> = tensors(&c).iter().map(|t| w[&t.name].clone()).collect();
    let tokens = [3, 17, 5, 29, 11, 3];
    let (graph, hf) = (by_graph(&m, &by_leaf, &tokens), by_hf(&c, &w, &tokens));
    assert_eq!(
        (graph.len(), graph[0].len()),
        (tokens.len(), c.vocab as usize)
    );
    let err = worst(&graph, &hf);
    assert!(
        err < 1e-9,
        "the graph and the published forward differ by {err}"
    );

    // Control: the builder reading layer 1's v_proj where k_proj belongs (and the other way round)
    // is caught.
    let names: Vec<String> = tensors(&c).iter().map(|t| t.name.clone()).collect();
    let k = names
        .iter()
        .position(|n| n == "model.layers.1.self_attn.k_proj.weight")
        .expect("k");
    let v = names
        .iter()
        .position(|n| n == "model.layers.1.self_attn.v_proj.weight")
        .expect("v");
    let mut swapped = by_leaf.clone();
    swapped.swap(k, v);
    let err = worst(&by_graph(&m, &swapped, &tokens), &hf);
    assert!(
        err > 1e-3,
        "a swap of k_proj and v_proj went unseen ({err})"
    );
    // And a swap of gate and up in layer 0, which have one shape.
    let gate = names
        .iter()
        .position(|n| n == "model.layers.0.mlp.gate_proj.weight")
        .expect("gate");
    let up = names
        .iter()
        .position(|n| n == "model.layers.0.mlp.up_proj.weight")
        .expect("up");
    let mut swapped = by_leaf;
    swapped.swap(gate, up);
    let err = worst(&by_graph(&m, &swapped, &tokens), &hf);
    assert!(
        err > 1e-3,
        "a swap of gate_proj and up_proj went unseen ({err})"
    );
}
