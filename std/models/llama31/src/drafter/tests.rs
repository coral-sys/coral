//! The drafter's graph against the authors' forward, written out by hand from `cnets.py`, on a
//! small model with another made-up weight in every role.
use super::*;
use crate::reference::{config, made_up, step, walk, worst};
use std::collections::BTreeMap;

const TOKENS: [u64; 9] = [3, 17, 5, 29, 11, 3, 8, 8, 21];

/// Six layers, so that the three source layers are different ones.
fn small() -> (Config, Eagle3Config) {
    (
        Config {
            layers: 7,
            ..config()
        },
        Eagle3Config {
            ffn: 20,
            vocab: 12,
            eps: (1, 100_000),
            theta: 10_000,
            window: 4,
        },
    )
}

/// Every weight of `all` by its name. The angles are the drafter's own; row `i` of the head stands
/// for token `2 i + 1`.
fn weights(c: &Config, d: &Eagle3Config, all: Vec<CheckpointTensor>) -> BTreeMap<String, Vec<f64>> {
    let half = c.head_dim() as usize / 2;
    let angle = |p: u64, j: usize| p as f64 / (d.theta as f64).powf(j as f64 / half as f64);
    let of = |t: &CheckpointTensor| match t.name.as_str() {
        VOCABULARY => (0..d.vocab).map(|i| (2 * i + 1) as f64).collect(),
        ANGLES => (0..c.max_context_tokens)
            .flat_map(|p| {
                (0..2 * half).map(move |j| {
                    if j < half {
                        angle(p, j).cos()
                    } else {
                        angle(p, j - half).sin()
                    }
                })
            })
            .collect(),
        _ => made_up(t),
    };
    all.iter().map(|t| (t.name.clone(), of(t))).collect()
}

fn linear(x: &[f64], w: &[f64]) -> Vec<f64> {
    w.chunks(x.len())
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

fn norm(x: &[f64], w: &[f64], d: &Eagle3Config) -> Vec<f64> {
    let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    x.iter()
        .zip(w)
        .map(|(v, s)| v * s / (mean + d.eps.0 as f64 / d.eps.1 as f64).sqrt())
        .collect()
}

/// `apply_rotary_pos_emb` for position `p`, head by head.
fn rotary(x: &[f64], p: usize, dim: usize, theta: f64) -> Vec<f64> {
    let half = dim / 2;
    x.chunks(dim)
        .flat_map(|h| {
            (0..dim).map(move |j| {
                let a = p as f64 / theta.powf((j % half) as f64 / half as f64);
                if j < half {
                    h[j] * a.cos() - h[j + half] * a.sin()
                } else {
                    h[j] * a.cos() + h[j - half] * a.sin()
                }
            })
        })
        .collect()
}

/// `Model.forward` of the authors and the decoder layer that it calls, with the mask of a window:
/// for each step its own row, the logits and the draft token. `rows[p]` is what the step at `p`
/// starts from.
fn by_authors(
    c: &Config,
    d: &Eagle3Config,
    w: &BTreeMap<String, Vec<f64>>,
    tokens: &[u64],
    rows: &[Vec<f64>],
) -> Vec<(Vec<f64>, Vec<f64>, f64)> {
    let (h, dim) = (c.hidden as usize, c.head_dim() as usize);
    let own = |name: &str| &w[&format!("{PREFIX}{name}")][..];
    let layer = |name: &str| &w[&format!("{PREFIX}layers.0.{name}.weight")][..];
    let (mut keys, mut values, mut out) = (vec![], vec![], vec![]);
    for (p, (token, row)) in tokens.iter().zip(rows).enumerate() {
        let table = &w["model.embed_tokens.weight"];
        let mut both = norm(
            &table[*token as usize * h..][..h],
            layer("input_layernorm"),
            d,
        );
        both.extend(norm(row, layer("hidden_norm"), d));
        let q = rotary(
            &linear(&both, layer("self_attn.q_proj")),
            p,
            dim,
            d.theta as f64,
        );
        keys.push(rotary(
            &linear(&both, layer("self_attn.k_proj")),
            p,
            dim,
            d.theta as f64,
        ));
        values.push(linear(&both, layer("self_attn.v_proj")));
        let from = (p + 1).saturating_sub(d.window as usize);
        let mut all = vec![];
        for (i, q) in q.chunks(dim).enumerate() {
            let kv = i / (c.heads / c.kv_heads) as usize * dim;
            let share = |k: &Vec<f64>| {
                (q.iter().zip(&k[kv..]).map(|(a, b)| a * b).sum::<f64>() / (dim as f64).sqrt())
                    .exp()
            };
            let shares: Vec<f64> = keys[from..].iter().map(share).collect();
            let sum: f64 = shares.iter().sum();
            all.extend((0..dim).map(|j| {
                shares
                    .iter()
                    .zip(&values[from..])
                    .map(|(s, v): (&f64, &Vec<f64>)| s / sum * v[kv + j])
                    .sum::<f64>()
            }));
        }
        let mid: Vec<f64> = row
            .iter()
            .zip(linear(&all, layer("self_attn.o_proj")))
            .map(|(a, b)| a + b)
            .collect();
        let x = norm(&mid, layer("post_attention_layernorm"), d);
        let (gate, up) = (
            linear(&x, layer("mlp.gate_proj")),
            linear(&x, layer("mlp.up_proj")),
        );
        let act: Vec<f64> = gate
            .iter()
            .zip(&up)
            .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
            .collect();
        let made: Vec<f64> = mid
            .iter()
            .zip(linear(&act, layer("mlp.down_proj")))
            .map(|(a, b)| a + b)
            .collect();
        let logits = linear(&norm(&made, own("norm.weight"), d), own("lm_head.weight"));
        let largest = (0..logits.len())
            .rev()
            .max_by(|a, b| logits[*a].total_cmp(&logits[*b]))
            .expect("a row");
        out.push((made, logits, w[VOCABULARY][largest]));
    }
    out
}

/// By the graph, with the weights that `named` gives to each leaf's name.
fn by_graph(
    g: &Eagle3Step,
    all: &[CheckpointTensor],
    w: &BTreeMap<String, Vec<f64>>,
    tokens: &[u64],
    rows: &[Vec<f64>],
) -> Vec<(Vec<f64>, Vec<f64>, f64)> {
    let held = g
        .weights
        .iter()
        .zip(all)
        .map(|(n, t)| (n.0, w[&t.name].clone()))
        .collect();
    let steps: Vec<_> = tokens
        .iter()
        .zip(rows)
        .enumerate()
        .map(|(p, (t, r))| step(*t, p, &[(ROW, r.clone())]))
        .collect();
    let v = walk(&g.graph, &held, &steps);
    let at = |n: NodeIxWire, p: usize| v[n.0 as usize][p].clone();
    (0..tokens.len())
        .map(|p| (at(g.made, p), at(g.logits, p), at(g.draft_token, p)[0]))
        .collect()
}

fn apart(a: &[(Vec<f64>, Vec<f64>, f64)], b: &[(Vec<f64>, Vec<f64>, f64)]) -> f64 {
    let all = |x: &[(Vec<f64>, Vec<f64>, f64)]| {
        x.iter()
            .map(|(m, l, t)| [&m[..], l, &[*t]].concat())
            .collect::<Vec<_>>()
    };
    worst(&all(a), &all(b))
}

/// The rows that the steps start from: the model's up to `from`, and then each step's own of the
/// one before, as for the second draft token and those after it.
fn rows(c: &Config, n: usize) -> Vec<Vec<f64>> {
    let t = |p: usize| CheckpointTensor {
        name: format!("row {p}"),
        shape: vec![c.hidden],
    };
    (0..n).map(|p| made_up(&t(p))).collect()
}

#[test]
fn the_graph_is_the_authors_step_with_a_different_weight_in_every_role() {
    let (c, d) = small();
    let (all, g) = (
        Eagle3Step::tensors(&c, &d),
        Eagle3Step::new(&c, &d).expect("graph"),
    );
    let w = weights(&c, &d, all.clone());
    let rows = rows(&c, TOKENS.len());
    let by_hand = by_authors(&c, &d, &w, &TOKENS, &rows);
    assert!(apart(&by_graph(&g, &all, &w, &TOKENS, &rows), &by_hand) < 1e-9);
    assert!(
        by_hand.iter().any(|x| x.2 != by_hand[0].2),
        "one draft token at every step shows nothing"
    );

    // Controls: two leaves of one shape that have each other's weights are caught, whichever they
    // are; so is another window, and the sum over the normalized row.
    let mut pairs = 0;
    for i in 0..all.len() {
        for j in (i + 1..all.len()).filter(|j| all[*j].shape == all[i].shape) {
            let mut swapped = all.clone();
            swapped.swap(i, j);
            let off = apart(&by_graph(&g, &swapped, &w, &TOKENS, &rows), &by_hand);
            assert!(
                off > 1e-3,
                "{} and {} have each other's weights, and it went unseen ({off})",
                all[i].name,
                all[j].name
            );
            pairs += 1;
        }
    }
    assert!(pairs >= 8, "{pairs} pairs of one shape");
    let wide = Eagle3Step::new(
        &c,
        &Eagle3Config {
            window: 5,
            ..d.clone()
        },
    )
    .expect("graph");
    assert!(
        apart(&by_graph(&wide, &all, &w, &TOKENS, &rows), &by_hand) > 1e-6,
        "a window of five steps for one of four went unseen"
    );
}

/// The key and value that [`Eagle3Keep`] makes are, number for number, those that the step makes of
/// the same row and token.
#[test]
fn what_is_kept_of_a_row_is_what_the_step_makes_there() {
    let (c, d) = small();
    let (all, keep, g) = (
        Eagle3Step::tensors(&c, &d),
        Eagle3Keep::new(&c, &d).expect("graph"),
        Eagle3Step::new(&c, &d).expect("graph"),
    );
    assert_eq!(Eagle3Keep::tensors(&c, &d), all[..keep.weights.len()]);
    assert_eq!(keep.graph.emitting, keep.kept);
    let (w, rows) = (weights(&c, &d, all.clone()), rows(&c, TOKENS.len()));
    let steps: Vec<_> = TOKENS
        .iter()
        .zip(&rows)
        .enumerate()
        .map(|(p, (t, r))| step(*t, p, &[(ROW, r.clone())]))
        .collect();
    let run = |graph: &ModelGraph, leaves: &[NodeIxWire], kept: [NodeIxWire; 2]| {
        let held = leaves
            .iter()
            .zip(&all)
            .map(|(n, t)| (n.0, w[&t.name].clone()))
            .collect();
        let v = walk(graph, &held, &steps);
        kept.map(|n| v[n.0 as usize].clone())
    };
    let kept = run(&keep.graph, &keep.weights, keep.kept);
    assert_eq!(kept, run(&g.graph, &g.weights, g.kept));
    assert_ne!(kept[0], kept[1]);
}

/// The row that the drafter starts from: the three source rows in the order of the layers, by the
/// projection. No node of the model reads an added one.
#[test]
fn the_start_joins_the_rows_into_three_layers() {
    let (c, d) = small();
    assert_eq!(
        (source_layers(32), source_layers(c.layers), d.window),
        ([2, 16, 29], [2, 3, 4], 4)
    );
    let plain = Model::new(c.clone()).expect("graph");
    let mut m = plain.clone();
    let s = Eagle3Start::append(&mut m, plain.weights.len() as u64).expect("start");
    assert_eq!(
        m.graph.nodes[..plain.graph.nodes.len()],
        plain.graph.nodes[..]
    );
    assert_eq!(m.graph.emitting, plain.graph.emitting);

    let mut held: BTreeMap<u64, Vec<f64>> = m
        .weights
        .iter()
        .zip(crate::tensors(&c))
        .map(|(n, t)| (n.0, made_up(&t)))
        .collect();
    let fc = made_up(&Eagle3Start::tensor(&c));
    held.insert(s.weight.0, fc.clone());
    let steps: Vec<_> = TOKENS
        .iter()
        .enumerate()
        .map(|(p, t)| step(*t, p, &[]))
        .collect();
    let v = walk(&m.graph, &held, &steps);
    for p in 0..TOKENS.len() {
        // What goes into layer l is what comes out of the one before it: the row that its norm
        // reads.
        let into = |l: u64| {
            let from = m.graph.nodes[m.layers[l as usize].norm_in.0 as usize].inputs[0].0;
            v[from.0 as usize][p].clone()
        };
        let three: Vec<f64> = source_layers(c.layers).into_iter().flat_map(into).collect();
        assert!(
            worst(&[linear(&three, &fc)], &[v[s.row.0 as usize][p].clone()]) < 1e-9,
            "step {p}"
        );
    }
}

/// The settings of the published drafter that Coral reads (nebius/EAGLE3-Llama-3.1-8B-Instruct on
/// Hugging Face, at debc7c5b), in a text of ours.
pub(crate) const NEBIUS: &str = r#"{"model_type":"llama","hidden_act":"silu","num_hidden_layers":1,"hidden_size":4096,"intermediate_size":14336,"num_attention_heads":32,"num_key_value_heads":8,"vocab_size":128256,"draft_vocab_size":32000,"rms_norm_eps":1e-05,"tie_word_embeddings":false}"#;

#[test]
fn the_published_settings_are_read_whole_and_others_are_refused_by_name() {
    let c = crate::tests::eight_b().config;
    // The drafter's own keys stand in one object of the served file.
    let read = |own: &str| {
        let mut source = crate::tests::reader(&format!("{{\"drafter\":{own}}}"));
        Eagle3Config::read(&mut source, &c, 2_048).and_then(|d| source.finish().map(|()| d))
    };
    let d = read(NEBIUS).expect("config");
    assert_eq!(
        d,
        Eagle3Config {
            ffn: 14_336,
            vocab: 32_000,
            eps: (1, 100_000),
            theta: 10_000,
            window: 2_048
        }
    );
    let g = Eagle3Step::new(&c, &d).expect("graph");
    assert_eq!(g.weights.len(), Eagle3Step::tensors(&c, &d).len());
    let mut kept = g.kept;
    kept.sort();
    assert_eq!(
        g.graph.nodes_read_over_steps(),
        kept,
        "what later steps read"
    );
    for (key, was, is) in [
        (
            "num_hidden_layers",
            "\"num_hidden_layers\":1",
            "\"num_hidden_layers\":2",
        ),
        (
            "hidden_size",
            "\"hidden_size\":4096",
            "\"hidden_size\":2048",
        ),
        (
            "draft_vocab_size",
            "\"draft_vocab_size\":32000",
            "\"draft_vocab_size\":128257",
        ),
        ("hidden_act", "\"silu\"", "\"gelu\""),
        (
            "attention_bias",
            "\"hidden_act\":\"silu\"",
            "\"hidden_act\":\"silu\",\"attention_bias\":true",
        ),
    ] {
        assert!(NEBIUS.contains(was), "{was}");
        let why = format!("{:?}", read(&NEBIUS.replace(was, is)).expect_err(key));
        assert!(why.contains(key), "{key}: {why}");
    }
}
