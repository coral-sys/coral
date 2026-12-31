//! The picture part of a tiny Gemma 3: its `config.json`, and Hugging Face's
//! `Gemma3Model.get_image_features` written out by hand from `modeling_siglip.py` and
//! `modeling_gemma3.py` (transformers 5.12.1), in 64 bits. It reads the sizes from the JSON by
//! itself and takes each weight by its checkpoint name. It shares no line with the graph's
//! evaluator ([`crate::picture`]).
use super::gemma3::Numbers;

type Row = Vec<f64>;

/// The keys that a tiny model with pictures has beside its `text_config`: 64 patches of 2 x 2,
/// blocks of 4 x 4 patches, 4 places a picture, which is one more than the tiny text model's
/// window. Three heads of 5, and an epsilon that is not the text's.
pub const PICTURE_KEYS: &str = r#""mm_tokens_per_image":4,"vision_config":{"attention_dropout":0.0,"hidden_act":"gelu_pytorch_tanh","hidden_size":15,"image_size":16,"intermediate_size":20,"layer_norm_eps":1e-05,"model_type":"siglip_vision_model","num_attention_heads":3,"num_channels":3,"num_hidden_layers":2,"patch_size":2,"torch_dtype":"float32","vision_use_head":false}"#;

/// The part of a tiny `config.json` that the picture part reads: [`PICTURE_KEYS`] and the text's
/// width.
pub fn config_text() -> String {
    format!(r#"{{"model_type":"gemma3","text_config":{{"hidden_size":24}},{PICTURE_KEYS}}}"#)
}

/// The bytes of a made-up picture of `n` numbers: a hash of `seed` and the index, over all 256
/// values.
pub fn made_up_picture(seed: u64, n: u64) -> Vec<u8> {
    let byte = |i: u64| {
        let mut x =
            (seed + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ i.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        (x >> 56) as u8
    };
    (0..n).map(byte).collect()
}

fn size(c: &serde_json::Value, key: &str) -> Result<usize, String> {
    c[key]
        .as_u64()
        .map(|n| n as usize)
        .ok_or(format!("no size {key}"))
}

/// `nn.Linear`: `x W^T + b`.
fn linear(x: &[f64], weight: &[f64], bias: &[f64]) -> Row {
    let one = |(r, b): (usize, &f64)| {
        x.iter()
            .enumerate()
            .map(|(i, v)| v * weight[r * x.len() + i])
            .sum::<f64>()
            + b
    };
    bias.iter().enumerate().map(one).collect()
}

/// `nn.LayerNorm` over the last axis: the variance is over `n`, not `n - 1`.
fn layer_norm(x: &[f64], weight: &[f64], bias: &[f64], eps: f64) -> Row {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let deviation = (x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n + eps).sqrt();
    x.iter()
        .zip(weight)
        .zip(bias)
        .map(|((v, w), b)| (v - mean) / deviation * w + b)
        .collect()
}

/// `torch.nn.functional.gelu(x, approximate="tanh")`, which is what `gelu_pytorch_tanh` names.
fn gelu(x: f64) -> f64 {
    0.5 * x * (1.0 + (std::f64::consts::FRAC_2_PI.sqrt() * (x + 0.044715 * x * x * x)).tanh())
}

/// `Gemma3Model.get_image_features` of the picture `bytes`, channel by channel and each row by row.
/// In order: the image processor's rescaling and normalizing; `SiglipVisionEmbeddings`
/// (`patch_embedding`, a convolution whose stride is its kernel, and `position_embedding`); for
/// each layer `layer_norm1`, `SiglipAttention` without a mask, the residual, `layer_norm2`,
/// `SiglipMLP`, the residual; `post_layernorm`; `Gemma3MultiModalProjector` (`avg_pool`,
/// `mm_soft_emb_norm`, `mm_input_projection_weight`). A row of the text's width for each place.
pub fn image_rows(config: &str, w: &Numbers, bytes: &[u8]) -> Result<Vec<Row>, String> {
    let c: serde_json::Value = serde_json::from_str(config).map_err(|e| e.to_string())?;
    let v = &c["vision_config"];
    let (h, heads, channels) = (
        size(v, "hidden_size")?,
        size(v, "num_attention_heads")?,
        size(v, "num_channels")?,
    );
    let (image, patch) = (size(v, "image_size")?, size(v, "patch_size")?);
    let eps = v["layer_norm_eps"].as_f64().ok_or("no epsilon")?;
    let (text, places) = (
        size(&c["text_config"], "hidden_size")?,
        size(&c, "mm_tokens_per_image")?,
    );
    if bytes.len() != channels * image * image {
        return Err(format!("a picture of {} numbers", bytes.len()));
    }
    let t = |name: &str| {
        w.get(name)
            .map(|w| &w[..])
            .ok_or(format!("no tensor {name}"))
    };
    let tower = |name: &str| t(&format!("vision_tower.vision_model.{name}"));
    // rescale by 1/255, then (x - image_mean) / image_std, both 0.5 for each channel.
    let pixel = |c: usize, y: usize, x: usize| {
        (f64::from(bytes[(c * image + y) * image + x]) / 255.0 - 0.5) / 0.5
    };

    // Conv2d with weight [h, channels, patch, patch]; then flatten(2).transpose(1, 2): the patches
    // row by row.
    let (kernel, kernel_bias) = (
        tower("embeddings.patch_embedding.weight")?,
        tower("embeddings.patch_embedding.bias")?,
    );
    let positions = tower("embeddings.position_embedding.weight")?;
    let grid = image / patch;
    let mut hidden: Vec<Row> = vec![];
    for py in 0..grid {
        for px in 0..grid {
            let mut row = vec![];
            for out in 0..h {
                let mut sum = kernel_bias[out];
                for c in 0..channels {
                    for y in 0..patch {
                        for x in 0..patch {
                            let k = kernel[((out * channels + c) * patch + y) * patch + x];
                            sum += k * pixel(c, py * patch + y, px * patch + x);
                        }
                    }
                }
                row.push(sum + positions[(py * grid + px) * h + out]);
            }
            hidden.push(row);
        }
    }

    let d = h / heads;
    for l in 0..size(v, "num_hidden_layers")? {
        let of = |role: &str| tower(&format!("encoder.layers.{l}.{role}"));
        let both = |role: &str| -> Result<(&[f64], &[f64]), String> {
            Ok((of(&format!("{role}.weight"))?, of(&format!("{role}.bias"))?))
        };
        let (norm1, norm2) = (both("layer_norm1")?, both("layer_norm2")?);
        let (q, k, value) = (
            both("self_attn.q_proj")?,
            both("self_attn.k_proj")?,
            both("self_attn.v_proj")?,
        );
        let (out, fc1, fc2) = (
            both("self_attn.out_proj")?,
            both("mlp.fc1")?,
            both("mlp.fc2")?,
        );
        let x: Vec<Row> = hidden
            .iter()
            .map(|x| layer_norm(x, norm1.0, norm1.1, eps))
            .collect();
        let by = |p: (&[f64], &[f64])| x.iter().map(|x| linear(x, p.0, p.1)).collect::<Vec<Row>>();
        let (q, k, value) = (by(q), by(k), by(value));
        for (p, residual) in hidden.iter_mut().enumerate() {
            // eager_attention_forward: the scores times head_dim ** -0.5, softmax over every patch.
            let mut attended = vec![];
            for head in 0..heads {
                let of = head * d..(head + 1) * d;
                let dot = |k: &Row| {
                    q[p][of.clone()]
                        .iter()
                        .zip(&k[of.clone()])
                        .map(|(a, b)| a * b)
                        .sum::<f64>()
                };
                let scores: Row = k.iter().map(|k| dot(k) * (d as f64).powf(-0.5)).collect();
                let top = scores.iter().copied().fold(f64::MIN, f64::max);
                let e: Row = scores.iter().map(|s| (s - top).exp()).collect();
                let total: f64 = e.iter().sum();
                attended.extend(
                    of.map(|j| e.iter().zip(&value).map(|(e, v)| e * v[j]).sum::<f64>() / total),
                );
            }
            for (r, o) in residual.iter_mut().zip(linear(&attended, out.0, out.1)) {
                *r += o;
            }
            let x = layer_norm(residual, norm2.0, norm2.1, eps);
            let act: Row = linear(&x, fc1.0, fc1.1).into_iter().map(gelu).collect();
            for (r, o) in residual.iter_mut().zip(linear(&act, fc2.0, fc2.1)) {
                *r += o;
            }
        }
    }
    let (last, last_bias) = (
        tower("post_layernorm.weight")?,
        tower("post_layernorm.bias")?,
    );
    let hidden: Vec<Row> = hidden
        .iter()
        .map(|x| layer_norm(x, last, last_bias, eps))
        .collect();

    // Gemma3MultiModalProjector: the patches as a grid again, AvgPool2d with kernel and stride
    // patches_per_image // tokens_per_side.
    let side = (places as f64).sqrt() as usize;
    let kernel = grid / side;
    let norm = t("multi_modal_projector.mm_soft_emb_norm.weight")?;
    let projection = t("multi_modal_projector.mm_input_projection_weight")?;
    let place = |at: usize| -> Row {
        let (by, bx) = (at / side, at % side);
        let mut mean = vec![0.0; h];
        for y in 0..kernel {
            for x in 0..kernel {
                let from = &hidden[(by * kernel + y) * grid + bx * kernel + x];
                mean.iter_mut()
                    .zip(from)
                    .for_each(|(m, v)| *m += v / (kernel * kernel) as f64);
            }
        }
        // Gemma3RMSNorm with the epsilon of the vision part; then torch.matmul(x, weight), the
        // weight [h, text].
        let r = 1.0 / (mean.iter().map(|v| v * v).sum::<f64>() / h as f64 + eps).sqrt();
        let normed: Row = mean
            .iter()
            .zip(norm)
            .map(|(v, w)| v * r * (1.0 + w))
            .collect();
        (0..text)
            .map(|j| {
                normed
                    .iter()
                    .enumerate()
                    .map(|(i, v)| v * projection[i * text + j])
                    .sum()
            })
            .collect()
    };
    Ok((0..places).map(place).collect())
}
