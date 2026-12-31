//! The reference graph of the picture part against the published model (the REF trust row): a tiny
//! encoder with another weight in every role, run two ways. One walks [`Vision::alone`]'s graph
//! node by node and takes each weight by its leaf's place in [`tensors`]. The other is the authors'
//! forward ([`image_rows`]), which takes each weight by its checkpoint name. The rows are equal,
//! and no longer when a tensor is exchanged for another of its shape, a bias is left out, or an
//! operator, an order of numbers or a setting is wrong.
use coral_model_gemma3::graph::gemma_ops::RMS_NORM_PLUS_ONE;
use coral_model_gemma3::vision::vision_ops::{AFFINE, GELU_TANH, LAYER_NORM, SWAP_AXES};
use coral_model_gemma3::vision::{tensors, Biased, Vision, VisionConfig, PICTURE};
use coral_plan_schema::graph::{ModelGraph, Reach};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::token_step::ops;
use coral_test_plans::authors::gemma3::{numbers, Numbers};
use coral_test_plans::authors::siglip::{config_text, image_rows, made_up_picture};
use coral_test_plans::picture::{no_other, walk, OtherOp};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Above it a fault is seen; the two ways agree a thousand times closer. Both compute in 64 bits.
const SEEN: f64 = 1e-6;
/// How far a row of the published code may be, as a share of its largest number: it computes in 32
/// bits.
const NEAR: f64 = 1e-4;
/// The leaves of the graph and the numbers that they hold.
type Leaves = BTreeMap<u64, Arc<Vec<f64>>>;

struct Tiny {
    graph: ModelGraph,
    vision: Vision,
    leaves: Leaves,
    stored: Numbers,
    authors: Vec<f64>,
}

impl Tiny {
    fn new() -> Tiny {
        Tiny::of(&config_text())
    }

    /// The picture part of `text`, a `config.json`, over the weights by the rule of [`numbers`] and
    /// a made-up picture.
    fn of(text: &str) -> Tiny {
        let c = VisionConfig::read(&mut coral_test_plans::config(text).expect("a config.json"))
            .expect("a picture part");
        let (graph, vision) = Vision::alone(c).expect("a graph");
        let bytes = made_up_picture(0, vision.config.pixels());
        let mut leaves = Leaves::from([(
            vision.picture.0,
            Arc::new(bytes.iter().map(|b| f64::from(*b)).collect()),
        )]);
        let mut stored = Numbers::new();
        for (t, n) in tensors(&vision.config).into_iter().zip(&vision.weights) {
            let of_it: Vec<f64> = numbers(&t.name, t.shape.iter().product())
                .into_iter()
                .map(f64::from)
                .collect();
            leaves.insert(n.0, Arc::new(of_it.clone()));
            stored.insert(t.name, of_it);
        }
        let authors = image_rows(text, &stored, &bytes)
            .expect("the forward")
            .concat();
        Tiny {
            graph,
            vision,
            leaves,
            stored,
            authors,
        }
    }

    /// How far the rows of graph `g` over `leaves` are from the authors'.
    fn off(&self, g: &ModelGraph, leaves: &Leaves, other: OtherOp) -> f64 {
        let rows = walk(g, leaves, self.vision.rows, other);
        assert_eq!(rows.len(), self.authors.len());
        rows.iter()
            .zip(&self.authors)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    }

    /// The graph changed by `change`, over the right numbers.
    fn changed(&self, other: OtherOp, change: impl Fn(&mut ModelGraph)) -> f64 {
        let mut g = self.graph.clone();
        change(&mut g);
        assert_ne!(
            (&g.ops, &g.nodes),
            (&self.graph.ops, &self.graph.nodes),
            "the fault is not in the graph"
        );
        self.off(&g, &self.leaves, other)
    }
}

/// The row of node `n` alone gets other words, or another op.
fn change_node_op(g: &mut ModelGraph, n: NodeIxWire, change: impl Fn(&mut String, &mut Vec<u64>)) {
    let mut op = g.ops[g.nodes[n.0 as usize].op].clone();
    change(&mut op.id, &mut op.attributes);
    g.ops.push(op);
    g.nodes[n.0 as usize].op = g.ops.len() - 1;
}

/// Every reader of `from` reads `to`.
fn instead(g: &mut ModelGraph, from: NodeIxWire, to: NodeIxWire) {
    for input in g
        .nodes
        .iter_mut()
        .flat_map(|n| &mut n.inputs)
        .filter(|i| i.0 == from)
    {
        input.0 = to;
    }
}

#[test]
fn the_graph_is_the_published_encoder_with_another_weight_in_every_role() {
    let t = Tiny::new();
    let c = &t.vision.config;
    // No size stands for another: patches 64, a row of 12 numbers in, 15 wide, 20 inside, 24 out.
    assert_eq!(
        (
            c.patches(),
            c.patch_numbers(),
            c.hidden,
            c.ffn_dim,
            c.text_hidden,
            c.places()
        ),
        (64, 12, 15, 20, 24, 4)
    );
    let all: Vec<&Vec<f64>> = t.stored.values().collect();
    assert!(
        (1..all.len()).all(|i| !all[i..].contains(&all[i - 1])),
        "two tensors are equal"
    );
    let largest = t.authors.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
    assert!(largest > 0.1, "rows of nothing: {largest}");
    let off = t.off(&t.graph, &t.leaves, &no_other);
    println!(
        "tiny: the graph and the forward differ by {off:.2e}, the largest number is {largest:.2}"
    );
    assert!(
        off < SEEN / 1000.0,
        "the graph and the published forward differ by {off}"
    );
}

/// One channel, patches of 3 x 3, blocks of 2 x 2, nine places, two heads of 7, one layer.
#[test]
fn the_graph_is_the_published_encoder_at_other_sizes() {
    let mut text = config_text();
    for (key, from, to) in [
        ("mm_tokens_per_image", "4", "9"),
        ("hidden_size", "15", "14"),
        ("hidden_size", "24", "11"),
        ("image_size", "16", "18"),
        ("intermediate_size", "20", "17"),
        ("num_attention_heads", "3", "2"),
        ("num_channels", "3", "1"),
        ("num_hidden_layers", "2", "1"),
        ("patch_size", "2", "3"),
    ] {
        let (from, to) = (format!("\"{key}\":{from}"), format!("\"{key}\":{to}"));
        assert_eq!(text.matches(&from).count(), 1, "{from}");
        text = text.replace(&from, &to);
    }
    let t = Tiny::of(&text);
    let off = t.off(&t.graph, &t.leaves, &no_other);
    assert!(
        off < SEEN / 1000.0,
        "the graph and the published forward differ by {off}"
    );
}

/// The picture part after other nodes: its leaves are the model's further weights, and its rows are
/// the same.
#[test]
fn the_encoder_stands_in_a_graph_with_other_nodes() {
    let t = Tiny::new();
    let mut g = ModelGraph::default();
    let r = g
        .op_index(ops::WEIGHT, &[0, 5], coral_plan_schema::graph::Kind::Weight)
        .expect("a row");
    g.node(r, &[], 5).expect("a leaf of the text");
    let v = Vision::add_to(&mut g, t.vision.config.clone(), 1).expect("the picture part");
    assert_eq!(g.ops[g.nodes[v.weights[0].0 as usize].op].attributes[0], 1);
    let leaves: Leaves = t.leaves.iter().map(|(n, x)| (n + 1, x.clone())).collect();
    let rows = walk(&g, &leaves, v.rows, &no_other);
    assert_eq!(rows, walk(&t.graph, &t.leaves, t.vision.rows, &no_other));
}

/// Each tensor exchanged for the next one of its shape: another role of the layer, or the same role
/// of the next layer.
#[test]
fn a_tensor_in_the_place_of_another_is_seen() {
    let t = Tiny::new();
    let all = tensors(&t.vision.config);
    let mut exchanged = 0;
    for (i, a) in all.iter().enumerate() {
        let Some(j) = (i + 1..all.len()).find(|j| all[*j].shape == a.shape) else {
            continue;
        };
        let mut leaves = t.leaves.clone();
        let [x, y] = [i, j].map(|k| t.vision.weights[k].0);
        leaves.insert(x, t.leaves[&y].clone());
        leaves.insert(y, t.leaves[&x].clone());
        let off = t.off(&t.graph, &leaves, &no_other);
        assert!(off > SEEN, "{} for {}: {off}", a.name, all[j].name);
        exchanged += 1;
    }
    // Every tensor but the last of each of the eight shapes.
    assert_eq!((all.len(), exchanged), (39, 39 - 8));
}

/// Each of the products' biases left out alone, by its place. **That of the keys shows in no row,
/// whatever its numbers**: it adds one number to all scores of a query, and a softmax over all of
/// them does not see that. So the keys that the attention reads are held against the authors'
/// `k_proj` themselves.
#[test]
fn a_bias_left_out_is_seen() {
    let t = Tiny::new();
    let mut all: Vec<(String, Biased)> = vec![("the patches'".into(), t.vision.patch_out)];
    for (l, n) in t.vision.layers.iter().enumerate() {
        let [q, k, v] = n.qkv;
        let of = [
            ("q", q),
            ("v", v),
            ("out", n.out),
            ("fc1", n.fc1),
            ("fc2", n.fc2),
        ];
        all.extend(of.map(|(name, b)| (format!("layer {l}'s {name}"), b)));

        let off = t.changed(&no_other, |g| instead(g, k.sum, k.product));
        assert!(
            off < SEEN / 1000.0,
            "layer {l}'s keys without their bias: {off}"
        );
        assert_eq!(
            t.graph.nodes[n.attention.0 as usize].inputs[1],
            (k.sum, Reach::Now),
            "the keys that are read"
        );
        let of_k = |role: &str| {
            &t.stored
                [&format!("vision_tower.vision_model.encoder.layers.{l}.self_attn.k_proj.{role}")]
        };
        let (weight, bias) = (of_k("weight"), of_k("bias"));
        let at = |n: NodeIxWire| walk(&t.graph, &t.leaves, n, &no_other);
        let (x, keys, h) = (at(n.norm_attn), at(k.sum), bias.len());
        let mut far = [0.0_f64; 2];
        for (i, key) in keys.iter().enumerate() {
            let product: f64 = (0..h)
                .map(|j| x[i / h * h + j] * weight[i % h * h + j])
                .sum();
            far[0] = far[0].max((product + bias[i % h] - key).abs());
            far[1] = far[1].max((product - key).abs());
        }
        assert!(
            far[0] < SEEN / 1000.0 && far[1] > SEEN,
            "layer {l}'s keys with and without their bias: {far:?}"
        );
    }
    assert_eq!(all.len(), 11);
    for (name, b) in all {
        let off = t.changed(&no_other, |g| instead(g, b.sum, b.product));
        assert!(off > SEEN, "{name} bias left out: {off}");
    }
}

/// `x` times the Gaussian distribution function of `x`, by Simpson's rule: the GELU with the error
/// function.
fn gelu_exact(x: f64) -> f64 {
    let density = |t: f64| (-t * t / 2.0).exp() / std::f64::consts::TAU.sqrt();
    let (steps, h) = (2000, x / 2000.0);
    let inner: f64 = (1..steps)
        .map(|i| density(f64::from(i) * h) * if i % 2 == 1 { 4.0 } else { 2.0 })
        .sum();
    x * (0.5 + (density(0.0) + inner + density(x)) * h / 3.0)
}

/// Operators that are near the right ones, each under an id of its own.
fn planted(id: &str, w: &[usize], ins: &[&[f64]]) -> Option<Vec<f64>> {
    let eps = || w[2] as f64 / w[3] as f64;
    let by_row =
        |one: &dyn Fn(&[f64]) -> Vec<f64>| Some(ins[0].chunks(w[1]).flat_map(one).collect());
    // `(x - centre) * weight / root + bias`, the variance over `n - less`.
    let normed = |x: &[f64], centred: bool, less: f64, eps_outside: bool| -> Vec<f64> {
        let n = x.len() as f64;
        let mean = if centred {
            x.iter().sum::<f64>() / n
        } else {
            0.0
        };
        let variance = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - less);
        let root = if eps_outside {
            variance.sqrt() + eps()
        } else {
            (variance + eps()).sqrt()
        };
        x.iter()
            .zip(ins[1])
            .zip(ins[2])
            .map(|((v, w), b)| (v - mean) * w / root + b)
            .collect()
    };
    match id {
        "planted/gelu-exact" => Some(ins[0].iter().map(|x| gelu_exact(*x)).collect()),
        "planted/silu" => Some(ins[0].iter().map(|x| x / (1.0 + (-x).exp())).collect()),
        "planted/norm-not-centred" => by_row(&|x| normed(x, false, 0.0, false)),
        "planted/norm-by-n-less-1" => by_row(&|x| normed(x, true, 1.0, false)),
        "planted/norm-epsilon-outside" => by_row(&|x| normed(x, true, 0.0, true)),
        "planted/rms-plain-weight" => by_row(&|x| {
            let root = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + eps()).sqrt();
            x.iter().zip(ins[1]).map(|(v, w)| v * w / root).collect()
        }),
        "planted/max-rows" => {
            let (count, width) = (w[1], w[2]);
            let most = |g: &[f64], e: usize| {
                (0..count)
                    .map(|k| g[k * width + e])
                    .fold(f64::MIN, f64::max)
            };
            Some(
                ins[0]
                    .chunks(count * width)
                    .flat_map(|g| (0..width).map(move |e| most(g, e)))
                    .collect(),
            )
        }
        _ => None,
    }
}

/// The planted operators at the right ones' limits: the exact GELU of 1 is 0.8413 and that of -1 is
/// -0.1587, which the `tanh` form misses by over 1e-5.
#[test]
fn the_planted_gelu_is_the_exact_one() {
    for (x, y) in [
        (1.0, 0.841_344_746_068_543),
        (-1.0, -0.158_655_253_931_457),
        (0.0, 0.0),
        (2.5, 2.484_475_836_685_56),
    ] {
        assert!((gelu_exact(x) - y).abs() < 1e-9, "{x}: {}", gelu_exact(x));
    }
}

/// Another operator, or a right one with other words.
#[test]
fn a_wrong_operator_or_setting_is_seen() {
    let t = Tiny::new();
    let v = &t.vision;
    let id = |to: &'static str| move |id: &mut String, _: &mut Vec<u64>| *id = to.into();
    let first = &v.layers[0];
    let faults: Vec<(&str, f64)> = vec![
        (
            "bytes not moved to the middle",
            t.changed(&no_other, |g| change_node_op(g, v.scaled, |_, w| w[2] = 0)),
        ),
        (
            "bytes over 256",
            t.changed(&no_other, |g| {
                change_node_op(g, v.scaled, |_, w| w[3] = 256)
            }),
        ),
        (
            "the exact GELU",
            t.changed(&planted, |g| {
                change_node_op(g, first.act, id("planted/gelu-exact"))
            }),
        ),
        (
            "SiLU for GELU",
            t.changed(&planted, |g| {
                change_node_op(g, first.act, id("planted/silu"))
            }),
        ),
        (
            "a layer norm without the mean",
            t.changed(&planted, |g| {
                change_node_op(g, first.norm_attn, id("planted/norm-not-centred"))
            }),
        ),
        (
            "a variance over n - 1",
            t.changed(&planted, |g| {
                change_node_op(g, first.norm_ffn, id("planted/norm-by-n-less-1"))
            }),
        ),
        (
            "epsilon beside the root",
            t.changed(&planted, |g| {
                change_node_op(g, v.norm_out, id("planted/norm-epsilon-outside"))
            }),
        ),
        (
            "the text's epsilon in a layer norm",
            t.changed(&no_other, |g| {
                change_node_op(g, first.norm_attn, |_, w| w[3] = 1_000_000)
            }),
        ),
        (
            "the text's epsilon in the last norm",
            t.changed(&no_other, |g| {
                change_node_op(g, v.norm_out, |_, w| w[3] = 1_000_000)
            }),
        ),
        (
            "the text's epsilon in the projector",
            t.changed(&no_other, |g| {
                change_node_op(g, v.normed, |_, w| w[3] = 1_000_000)
            }),
        ),
        (
            "the projector's weight without the 1",
            t.changed(&planted, |g| {
                change_node_op(g, v.normed, id("planted/rms-plain-weight"))
            }),
        ),
        (
            "the greatest of a block, not the mean",
            t.changed(&planted, |g| {
                change_node_op(g, v.pooled, id("planted/max-rows"))
            }),
        ),
        (
            "a patch sees those before it alone",
            t.changed(&no_other, |g| {
                change_node_op(g, first.attention, |_, w| w[4] = 1)
            }),
        ),
        (
            "five heads of 3",
            t.changed(&no_other, |g| {
                change_node_op(g, first.attention, |_, w| (w[1], w[2], w[3]) = (5, 5, 3))
            }),
        ),
    ];
    for (what, off) in &faults {
        println!("{what}: {off:.2e}");
    }
    for (what, off) in faults {
        assert!(off > SEEN, "{what}: {off}");
    }
}

/// Numbers in another order: each exchange of axes alone, and the picture turned.
#[test]
fn a_wrong_order_of_numbers_is_seen() {
    let t = Tiny::new();
    let v = &t.vision;
    let words = |n: NodeIxWire, to: [u64; 4]| {
        t.changed(&no_other, |g| {
            change_node_op(g, n, |id, w| {
                assert_eq!(id, SWAP_AXES);
                assert_eq!(
                    w.iter().product::<u64>(),
                    to.iter().product::<u64>(),
                    "as many numbers"
                );
                *w = to.to_vec();
            });
        })
    };
    let faults = [
        (
            "channels not brought together",
            words(v.rows_apart, [1, 1, 1, 768]),
        ),
        (
            "a patch's rows not brought together",
            words(v.patches, [1, 1, 1, 768]),
        ),
        // Rows of 2 numbers taken 8 apart, as if the patch lay the other way.
        (
            "columns of a patch for its rows",
            words(v.patches, [8, 48, 2, 1]),
        ),
        (
            "sixteen patches in a line for a block",
            words(v.blocks, [1, 1, 1, 960]),
        ),
        ("blocks of 2 x 8", words(v.blocks, [4, 2, 2, 60])),
        ("blocks of 8 x 2", words(v.blocks, [1, 8, 4, 30])),
        (
            "the projection not turned",
            words(v.projection, [1, 1, 1, 360]),
        ),
    ];
    for (what, off) in faults {
        println!("{what}: {off:.2e}");
        assert!(off > SEEN, "{what}: {off}");
    }
    // Rows for columns in the whole picture, and the channels last.
    let (c, n) = (v.config.channels as usize, v.config.image as usize);
    let right = &t.leaves[&v.picture.0];
    let given = |order: &dyn Fn(usize, usize, usize) -> usize| {
        let mut wrong = vec![0.0; right.len()];
        for (i, x) in right.iter().enumerate() {
            wrong[order(i / (n * n), i / n % n, i % n)] = *x;
        }
        let mut leaves = t.leaves.clone();
        leaves.insert(v.picture.0, Arc::new(wrong));
        t.off(&t.graph, &leaves, &no_other)
    };
    assert!(
        given(&|k, y, x| (k * n + y) * n + x) < SEEN / 1000.0,
        "the right order"
    );
    assert!(
        given(&|k, y, x| (k * n + x) * n + y) > SEEN,
        "rows for columns"
    );
    assert!(
        given(&|k, y, x| (y * n + x) * c + k) > SEEN,
        "the channels last"
    );
    assert!(
        given(&|k, y, x| ((c - 1 - k) * n + y) * n + x) > SEEN,
        "blue for red"
    );
}

/// The norms before their parts, and what each residual adds to.
#[test]
fn a_part_in_another_place_is_seen() {
    let t = Tiny::new();
    let v = &t.vision;
    let first = v.layers[0];
    let set = |g: &mut ModelGraph, n: NodeIxWire, input: usize, to: NodeIxWire| {
        g.nodes[n.0 as usize].inputs[input] = (to, Reach::Now);
    };
    let x = v.embedded;
    let faults = [
        (
            "attention reads what was not normed",
            t.changed(&no_other, |g| {
                first.qkv.iter().for_each(|b| set(g, b.product, 0, x));
            }),
        ),
        (
            "the residual is of the normed",
            t.changed(&no_other, |g| set(g, first.sum_attn, 0, first.norm_attn)),
        ),
        (
            "fc1 reads what was not normed",
            t.changed(&no_other, |g| set(g, first.fc1.product, 0, first.sum_attn)),
        ),
        (
            "no residual of the attention behind the MLP",
            t.changed(&no_other, |g| set(g, first.sum_ffn, 0, x)),
        ),
        (
            "the norm after the parts: layer 1 reads the sum normed",
            t.changed(&no_other, |g| {
                // The first layer's norms leave their places; what they do is done to nothing.
                first.qkv.iter().for_each(|b| set(g, b.product, 0, x));
                set(g, first.norm_ffn, 0, first.sum_attn);
                set(g, first.sum_ffn, 0, first.norm_ffn);
            }),
        ),
        (
            "no last norm",
            t.changed(&no_other, |g| instead(g, v.norm_out, v.layers[1].sum_ffn)),
        ),
        (
            "no positions",
            t.changed(&no_other, |g| instead(g, v.embedded, v.patch_out.sum)),
        ),
        (
            "no projector norm",
            t.changed(&no_other, |g| instead(g, v.normed, v.pooled)),
        ),
        (
            "the queries for the keys",
            t.changed(&no_other, |g| set(g, first.attention, 1, first.qkv[0].sum)),
        ),
        (
            "the keys for the values",
            t.changed(&no_other, |g| set(g, first.attention, 2, first.qkv[1].sum)),
        ),
    ];
    for (what, off) in faults {
        println!("{what}: {off:.2e}");
        assert!(off > SEEN, "{what}: {off}");
    }
}

/// The graph as a step of its own: one leaf that a client fills, no read of another step, and the
/// rows last.
#[test]
fn the_picture_is_the_one_leaf_of_its_step() {
    let t = Tiny::new();
    let given: Vec<_> = (0..t.graph.nodes.len() as u64)
        .filter(|n| t.graph.kind(NodeIxWire(*n)) == coral_plan_schema::graph::Kind::ClientInput)
        .collect();
    assert_eq!(given, [t.vision.picture.0]);
    assert_eq!(
        t.graph.ops[t.graph.nodes[given[0] as usize].op].attributes,
        [PICTURE]
    );
    assert!(t
        .graph
        .nodes
        .iter()
        .flat_map(|n| &n.inputs)
        .all(|i| i.1 == Reach::Now));
    assert_eq!(t.vision.rows.0 as usize, t.graph.nodes.len() - 1);
    assert!(
        t.graph.nodes_read_over_steps().is_empty()
            && t.graph.carried().is_empty()
            && t.graph.fed().is_empty()
    );
}

/// Every op that has a number format in its words has the checkpoint's. The walk computes in 64
/// bits, so it does not see it.
#[test]
fn every_op_computes_in_the_checkpoints_format() {
    for (dtype, format) in [("float32", 1), ("bfloat16", 0)] {
        let mut reader = coral_test_plans::config(&config_text().replace("float32", dtype))
            .expect("a config.json");
        let (g, _) = Vision::alone(VisionConfig::read(&mut reader).expect("a picture part"))
            .expect("a graph");
        let mut seen = 0;
        for r in &g.ops {
            if matches!(
                &r.id[..],
                ops::INPUT | ops::WEIGHT | ops::REPEAT_SLICE | SWAP_AXES
            ) {
                continue;
            }
            assert_eq!(
                r.attributes.last(),
                Some(&format),
                "{} {:?}",
                r.id,
                r.attributes
            );
            seen += 1;
        }
        assert!([
            AFFINE,
            LAYER_NORM,
            GELU_TANH,
            RMS_NORM_PLUS_ONE,
            ops::ATTENTION
        ]
        .iter()
        .all(|id| g.ops.iter().any(|r| r.id == *id)));
        assert_eq!(seen, 13, "rows with a format");
    }
}

/// The published code itself (`tiny_picture_reference.py`), the forward written by hand and the
/// graph give the same rows for two pictures.
#[test]
fn the_published_code_gives_the_same_rows() {
    let t = Tiny::new();
    let file: serde_json::Value = serde_json::from_str(include_str!(
        "../../../hardware/bench/reference/tiny_gemma3_picture.json"
    ))
    .expect("JSON");
    let ours: serde_json::Value = serde_json::from_str(&config_text()).expect("JSON");
    assert_eq!(
        file["config"], ours,
        "the published configuration is the one here"
    );
    let cases = file["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 2);
    let mut largest_of_other = 0.0_f64;
    for case in cases {
        let bytes = made_up_picture(
            case["seed"].as_u64().expect("a seed"),
            t.vision.config.pixels(),
        );
        let rows = case["rows"]
            .as_array()
            .expect("rows")
            .iter()
            .flat_map(|r| r.as_array().expect("a row"));
        let published: Vec<f64> = rows.map(|x| x.as_f64().expect("a number")).collect();
        let largest = published.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
        let mut leaves = t.leaves.clone();
        leaves.insert(
            t.vision.picture.0,
            Arc::new(bytes.iter().map(|b| f64::from(*b)).collect()),
        );
        let by_hand = image_rows(&config_text(), &t.stored, &bytes)
            .expect("the forward")
            .concat();
        let by_graph = walk(&t.graph, &leaves, t.vision.rows, &no_other);
        for (way, rows) in [("the forward", &by_hand), ("the graph", &*by_graph)] {
            assert_eq!(rows.len(), published.len());
            let off = rows
                .iter()
                .zip(&published)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max)
                / largest;
            println!(
                "picture {}: {way} is {off:.2e} of the largest number away from the published code",
                case["seed"]
            );
            assert!(off < NEAR, "{way}: {off}");
        }
        largest_of_other = largest_of_other.max(
            t.authors
                .iter()
                .zip(&published)
                .map(|(a, b)| (a - b).abs() / largest)
                .fold(0.0, f64::max),
        );
    }
    assert!(
        largest_of_other > 100.0 * NEAR,
        "two pictures give the same rows: {largest_of_other}"
    );
}
