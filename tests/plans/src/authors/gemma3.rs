//! A tiny Gemma 3: its `config.json`, its weights, and Hugging Face's `Gemma3ForCausalLM` forward
//! written out by hand from `modeling_gemma3.py` (transformers 5.12.1), in 64 bits. Every token
//! computes the whole sequence again. It reads the sizes from the JSON by itself, takes each weight
//! by its checkpoint name and computes its own angles. What the published code itself answers for
//! this configuration and these weights is in [`super::published`].
use coral_plan_schema::config::{reference_of, ConfigReader, ModelError};
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::rope::rope_table;
use crate::checkpoint::one_name;
use crate::tiny::StoredTensor;
use coral_model_gemma3::config::{Gemma3Config, Sight};
use coral_model_gemma3::graph::{Gemma3Window, WHOLE_ANGLES, WINDOW_ANGLES};
use std::collections::BTreeMap;

/// Four layers, by turns with a window of 3 places and with none; six query heads over two key
/// heads, together 48 wide in a model 24 wide; scores under the root of 12 where a head has 8; the
/// second kind's frequencies divided by 8.
pub const CONFIG: &str = r#"{"architectures":["Gemma3ForCausalLM"],"attention_bias":false,"attention_dropout":0.0,"attn_logit_softcapping":null,"bos_token_id":2,"eos_token_id":31,"final_logit_softcapping":null,"head_dim":8,"hidden_activation":"gelu_pytorch_tanh","hidden_size":24,"initializer_range":0.02,"intermediate_size":28,"max_position_embeddings":64,"model_type":"gemma3_text","num_attention_heads":6,"num_hidden_layers":4,"num_key_value_heads":2,"pad_token_id":0,"query_pre_attn_scalar":12,"rms_norm_eps":1e-06,"rope_local_base_freq":10000.0,"rope_scaling":{"factor":8.0,"rope_type":"linear"},"rope_theta":1000000.0,"sliding_window":3,"sliding_window_pattern":2,"torch_dtype":"float32","transformers_version":"5.12.1","use_cache":true,"vocab_size":32}"#;

type Row = Vec<f64>;
/// The numbers of each checkpoint tensor, by its name.
pub type Numbers = BTreeMap<String, Row>;

/// A reader of [`CONFIG`].
pub fn config() -> Result<ConfigReader, String> {
    crate::config(CONFIG)
}

/// The reference model of [`CONFIG`].
pub fn model() -> Result<ReferenceModelWire, ModelError> {
    let mut reader = config().map_err(ModelError::WrongType)?;
    reference_of(&Gemma3Window, &mut reader)
}

/// The `n` numbers of checkpoint tensor `name`: a hash of the name and the index, in [-0.5, 0.5),
/// and 2 more for the norms of a layer's two outputs. Without the 2 the model mostly repeats its
/// last token, since the head is the embedding table and the embedding is scaled; then a wrong
/// layer changes no token.
pub fn numbers(name: &str, n: u64) -> Vec<f32> {
    let hash = |h: u64, b: u8| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
    let seed = name.bytes().fold(0xcbf2_9ce4_8422_2325, hash);
    let of_output = ["post_attention_layernorm", "post_feedforward_layernorm"]
        .iter()
        .any(|r| name.contains(r));
    let more = if of_output { 2.0 } else { 0.0 };
    let number = |i: u64| {
        let mut x = seed ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        ((x % 1_000_000) as f64 / 1_000_000.0 - 0.5 + more) as f32
    };
    (0..n).map(number).collect()
}

/// Every weight the graph reads, in its order: the checkpoint's by [`numbers`], and the two tables
/// of angles as their files hold them, in 32 bits.
pub fn weights() -> Result<Vec<StoredTensor>, String> {
    let settings = Gemma3Config::read(&mut config()?).map_err(|e| format!("{e:?}"))?;
    let table = |sight| -> Result<Vec<f32>, String> {
        let t = rope_table(&settings.rope_attributes(sight)).map_err(|e| format!("{e:?}"))?;
        Ok(t.entries.into_iter().map(f32::from_bits).collect())
    };
    let rows = model().map_err(|e| format!("{e:?}"))?.data.weights;
    let stored = rows.into_iter().map(|row| {
        let name = one_name(&row.tensors);
        let values = match &name[..] {
            WINDOW_ANGLES => table(Sight::Window)?,
            WHOLE_ANGLES => table(Sight::Whole)?,
            name => numbers(name, row.tensors[0].shape.iter().product()),
        };
        Ok(StoredTensor {
            name,
            node: row.node.0,
            values,
        })
    });
    stored.collect()
}

/// The sizes and settings that the forward reads.
struct Sizes(serde_json::Value);

impl Sizes {
    fn real(&self, key: &str) -> f64 {
        self.0[key].as_f64().unwrap_or(f64::NAN)
    }

    fn size(&self, key: &str) -> usize {
        self.0[key].as_u64().map_or(0, |n| n as usize)
    }
}

/// `W x`, `W` with a row for each number of the result.
fn times(w: &[f64], x: &[f64]) -> Row {
    w.chunks(x.len())
        .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

fn add(a: &[f64], b: &[f64]) -> Row {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

/// `gelu_pytorch_tanh`: `torch.nn.functional.gelu(x, approximate="tanh")`.
fn gelu_tanh(x: f64) -> f64 {
    let z = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3));
    0.5 * x * (1.0 + z.tanh())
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

/// `Gemma3ForCausalLM.forward`: the logits at every place of `tokens`. In order:
/// `Gemma3TextScaledWordEmbedding`; for each layer `input_layernorm`, then `Gemma3Attention`
/// (`q_proj`, `k_proj`, `v_proj`, `q_norm` and `k_norm` of each head, `apply_rotary_pos_emb`,
/// `repeat_kv`, the scores times `query_pre_attn_scalar ** -0.5`, the mask of the layer's type,
/// `softmax`, `o_proj`), `post_attention_layernorm`, the residual, `pre_feedforward_layernorm`,
/// `Gemma3MLP`, `post_feedforward_layernorm`, the residual; `norm`; `lm_head`, which is
/// `embed_tokens`.
pub fn logits(config: &str, w: &Numbers, tokens: &[u32]) -> Result<Vec<Row>, String> {
    let s = Sizes(serde_json::from_str(config).map_err(|e| e.to_string())?);
    let (h, d, heads) = (
        s.size("hidden_size"),
        s.size("head_dim"),
        s.size("num_attention_heads"),
    );
    let (groups, eps) = (
        heads / s.size("num_key_value_heads").max(1),
        s.real("rms_norm_eps"),
    );
    let (window, pattern) = (
        s.size("sliding_window"),
        s.size("sliding_window_pattern").max(1),
    );
    let scaling = s.real("query_pre_attn_scalar").powf(-0.5);
    let t = |name: String| {
        w.get(&format!("model.{name}.weight"))
            .map(|w| &w[..])
            .ok_or(format!("no tensor {name}"))
    };
    // Gemma3RMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + weight).
    let norm = |x: &[f64], weight: &[f64]| -> Row {
        let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + eps).sqrt();
        x.iter()
            .zip(weight)
            .map(|(v, w)| v * r * (1.0 + w))
            .collect()
    };
    let table = t("embed_tokens".into())?;
    // embed_scale: a tensor of 32 bits, then `.to(self.weight.dtype)`, which is 32 bits here.
    let scale = f64::from((h as f64).sqrt() as f32);
    let mut hidden: Vec<Row> = tokens
        .iter()
        .map(|id| {
            table[*id as usize * h..][..h]
                .iter()
                .map(|x| x * scale)
                .collect()
        })
        .collect();
    for l in 0..s.size("num_hidden_layers") {
        let of = |role: &str| t(format!("layers.{l}.{role}"));
        // layer_types: "sliding_attention" if bool((i + 1) % sliding_window_pattern) else
        // "full_attention".
        let sliding = !(l + 1).is_multiple_of(pattern);
        // Gemma3RotaryEmbedding, by the layer's type; then apply_rotary_pos_emb: x * cos +
        // rotate_half(x) * sin.
        let (base, factor) = if sliding {
            (s.real("rope_local_base_freq"), 1.0)
        } else {
            (
                s.real("rope_theta"),
                s.0["rope_scaling"]["factor"].as_f64().unwrap_or(1.0),
            )
        };
        let rotary = |x: &[f64], place: usize| -> Row {
            let mut y = x.to_vec();
            for i in 0..d / 2 {
                let frequency = 1.0 / base.powf((2 * i) as f64 / d as f64) / factor;
                let (sin, cos) = (place as f64 * frequency).sin_cos();
                y[i] = x[i] * cos - x[i + d / 2] * sin;
                y[i + d / 2] = x[i + d / 2] * cos + x[i] * sin;
            }
            y
        };
        let before = of("input_layernorm")?;
        let x: Vec<Row> = hidden.iter().map(|x| norm(x, before)).collect();
        // For each place and head: projected, normed as one head, then turned.
        let turned = |proj: &[f64], by: &[f64]| -> Vec<Vec<Row>> {
            let heads = |(p, x): (usize, &Row)| {
                times(proj, x)
                    .chunks(d)
                    .map(|q| rotary(&norm(q, by), p))
                    .collect()
            };
            x.iter().enumerate().map(heads).collect()
        };
        let q = turned(of("self_attn.q_proj")?, of("self_attn.q_norm")?);
        let k = turned(of("self_attn.k_proj")?, of("self_attn.k_norm")?);
        let (v_proj, o_proj) = (of("self_attn.v_proj")?, of("self_attn.o_proj")?);
        let v: Vec<Row> = x.iter().map(|x| times(v_proj, x)).collect();
        let [after_attn, before_mlp, after_mlp] = [
            of("post_attention_layernorm")?,
            of("pre_feedforward_layernorm")?,
            of("post_feedforward_layernorm")?,
        ];
        let [gate_proj, up_proj, down_proj] = [
            of("mlp.gate_proj")?,
            of("mlp.up_proj")?,
            of("mlp.down_proj")?,
        ];
        for p in 0..tokens.len() {
            // create_causal_mask, and create_sliding_window_causal_mask: kv_idx > q_idx -
            // sliding_window.
            let seen: Vec<usize> = (0..=p)
                .filter(|j| !sliding || *j as i64 > p as i64 - window as i64)
                .collect();
            let head = |of_q: usize| {
                let of_k = of_q / groups;
                let dot = |j: &usize| {
                    q[p][of_q]
                        .iter()
                        .zip(&k[*j][of_k])
                        .map(|(a, b)| a * b)
                        .sum::<f64>()
                };
                let scores: Row = seen.iter().map(|j| dot(j) * scaling).collect();
                weighted(
                    &scores,
                    &seen
                        .iter()
                        .map(|j| &v[*j][of_k * d..][..d])
                        .collect::<Vec<_>>(),
                )
            };
            let attn: Row = (0..heads).flat_map(head).collect();
            let sum = add(&hidden[p], &norm(&times(o_proj, &attn), after_attn));
            let x = norm(&sum, before_mlp);
            let act: Row = times(gate_proj, &x)
                .iter()
                .zip(times(up_proj, &x))
                .map(|(g, u)| gelu_tanh(*g) * u)
                .collect();
            hidden[p] = add(&sum, &norm(&times(down_proj, &act), after_mlp));
        }
    }
    let last = t("norm".into())?;
    Ok(hidden
        .iter()
        .map(|x| times(table, &norm(x, last)))
        .collect())
}

/// The first `n` greedy tokens after `prompt` of the model `config` with the weights `w`, and the
/// least lead of one of them over the next best.
pub fn greedy(
    config: &str,
    w: &Numbers,
    prompt: &[u32],
    n: usize,
) -> Result<(Vec<u32>, f64), String> {
    let (mut seq, mut lead) = (prompt.to_vec(), f64::INFINITY);
    for _ in 0..n {
        let all = logits(config, w, &seq)?;
        let l = all.last().ok_or("no token")?;
        let mut order: Vec<usize> = (0..l.len()).collect();
        order.sort_by(|a, b| l[*b].total_cmp(&l[*a]));
        lead = lead.min(l[order[0]] - l[order[1]]);
        seq.push(order[0] as u32);
    }
    Ok((seq.split_off(prompt.len()), lead))
}

/// The weights of [`weights`] by name, in 64 bits. The forward computes its own angles and never
/// reads the two tables.
pub fn by_name(stored: &[StoredTensor]) -> Numbers {
    stored
        .iter()
        .map(|w| {
            (
                w.name.clone(),
                w.values.iter().map(|x| f64::from(*x)).collect(),
            )
        })
        .collect()
}
