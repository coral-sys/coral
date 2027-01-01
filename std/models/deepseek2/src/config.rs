//! The configuration of DeepSeek-V2-Lite, read from its `config.json`. Every key is read or
//! refused, and a setting that the graph does not compute is refused by its name. That is how the
//! larger models are refused: DeepSeek-V2 (236B) has a latent query (`q_lora_rank`) and groups of
//! experts (`topk_method`, `n_group`, `topk_group`); DeepSeek-V3 is another `model_type` and has,
//! beside those, sigmoid scores with a bias (`scoring_func`), expert weights that are normalized
//! and then scaled (`norm_topk_prob`), FP8 weights (`quantization_config`) and layers that draft
//! tokens (`num_nextn_predict_layers`).
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError};
use coral_plan_schema::rope::yarn_frequencies;

/// What the graph is built from: the sizes and settings of a `config.json`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DeepSeekConfig {
    /// `num_hidden_layers`.
    pub layers: u64,
    /// `first_k_dense_replace`: the number of layers, the first ones, that have a dense
    /// feed-forward block. The layers after them have experts.
    pub dense_layers: u64,
    /// `hidden_size`.
    pub hidden: u64,
    /// `intermediate_size`: the width inside a dense feed-forward block.
    pub ffn_dim: u64,
    /// `num_attention_heads`.
    pub heads: u64,
    /// `qk_nope_head_dim`: entries of a head's query and key without position.
    pub nope_dim: u64,
    /// `qk_rope_head_dim`: entries of a head's query and key with position.
    pub rope_dim: u64,
    /// `kv_lora_rank`: entries of the latent, from which every head's key and value are made.
    pub latent_dim: u64,
    /// `v_head_dim`: entries of a head's value.
    pub value_dim: u64,
    /// `n_routed_experts`.
    pub experts: u64,
    /// `num_experts_per_tok`.
    pub experts_per_token: u64,
    /// `moe_intermediate_size`: the width inside one expert.
    pub expert_ffn: u64,
    /// `n_shared_experts`: the experts that every token takes. They are one block, this many times
    /// as wide as one expert.
    pub shared_experts: u64,
    /// `routed_scaling_factor` as a fraction: every expert's weight is multiplied by it.
    pub expert_factor: (u64, u64),
    /// `vocab_size`.
    pub vocab: u64,
    /// `rms_norm_eps` as a fraction `(numerator, denominator)`.
    pub eps: (u64, u64),
    /// `rope_theta`.
    pub theta: u64,
    /// `rope_scaling`, of type `yarn`.
    pub yarn: Yarn,
    /// `max_position_embeddings`: the longest context.
    pub max_context_tokens: u64,
    /// `torch_dtype` as the ops' format word: 0 bf16, 1 f32.
    pub format: u64,
    /// `eos_token_id`, one or more.
    pub eos: Vec<u64>,
    /// Where a step's cosines and sines come from. No key of a `config.json` says it: it is the
    /// form in which a target runs the model.
    pub angles: Angles,
}

/// **Where the cosines and sines of a position come from.** Both forms are the authors' angles. The
/// first is their own way, and the second reads what the first computes from a pinned file.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Angles {
    /// Every layer computes them from the frequencies, a leaf of `rope / 2` numbers.
    Computed,
    /// The step looks them up once, in a table with a row for each of the first positions, a leaf
    /// of `rope` columns.
    Table {
        /// The table's rows. No text is longer.
        positions: u64,
    },
}

/// How YaRN changes the frequencies and the scores for a context longer than the one the model was
/// first trained on.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Yarn {
    /// `factor`: the slow frequencies are divided by it.
    pub factor: u64,
    /// `beta_fast`: a frequency that makes at least this many turns over the original context is
    /// unchanged.
    pub fast: u64,
    /// `beta_slow`: a frequency that makes at most this many turns is divided by the whole factor.
    pub slow: u64,
    /// `original_max_position_embeddings`.
    pub original: u64,
    /// `yarn_get_mscale(factor, mscale_all_dim)` as the authors' code computes it in 64-bit floats,
    /// exactly, as a fraction. Attention's scores are multiplied by its square.
    pub score_scale: (u64, u64),
}

impl DeepSeekConfig {
    /// The epsilon of the norm of the latent. The authors' code gives it no epsilon
    /// (`DeepseekV2RMSNorm(config.kv_lora_rank)`), so it has the class's own, 1e-6, whatever
    /// `rms_norm_eps` says.
    pub const LATENT_EPS: (u64, u64) = (1, 1_000_000);

    /// The words of `coral/yarn-frequency` for this model. The pinned file of its `rope / 2`
    /// frequencies, 32-bit floats, is made and tested with them.
    pub fn yarn_words(&self) -> Vec<u64> {
        yarn_words(self.rope_dim, self.theta, &self.yarn)
    }

    /// The configuration `config` holds.
    pub fn read(config: &mut ConfigReader) -> Result<DeepSeekConfig, ModelError> {
        let (int, no) = (ConfigValue::Int, ConfigValue::Bool(false));
        required(config, "model_type", &[text("deepseek_v2")])?;
        config.expect(
            "architectures",
            &[ConfigValue::List(vec![text("DeepseekV2ForCausalLM")])],
        )?;
        required(config, "hidden_act", &[text("silu")])?;
        required(config, "attention_bias", std::slice::from_ref(&no))?;
        required(config, "tie_word_embeddings", std::slice::from_ref(&no))?;
        config.expect("attention_dropout", &[ConfigValue::Real(0.0), int(0)])?;
        config.expect("pretraining_tp", &[int(1)])?;
        // The query comes straight from the hidden state. If the key is missing, the authors' code
        // uses a latent query of rank 1,536.
        required(config, "q_lora_rank", &[ConfigValue::Null])?;
        required(config, "moe_layer_freq", &[int(1)])?;
        required(config, "scoring_func", &[text("softmax")])?;
        required(config, "topk_method", &[text("greedy")])?;
        config.expect("n_group", &[int(1), ConfigValue::Null])?;
        config.expect("topk_group", &[int(1), ConfigValue::Null])?;
        required(config, "norm_topk_prob", &[no])?;
        // These do not change the graph: names of the authors' classes, settings of the training
        // loss, and what the frontend and the loader read.
        config.ignore(&[
            "auto_map.AutoConfig",
            "auto_map.AutoModel",
            "auto_map.AutoModelForCausalLM",
        ]);
        config.ignore(&["aux_loss_alpha", "seq_aux", "initializer_range"]);
        config.ignore(&["transformers_version", "use_cache", "bos_token_id"]);

        let layers = size(config, "num_hidden_layers")?;
        let dense_layers = config.size("first_k_dense_replace")?;
        if dense_layers > layers {
            return Err(unsupported("first_k_dense_replace", dense_layers));
        }
        let heads = size(config, "num_attention_heads")?;
        // Every head has its own key, since the latent makes the keys of all heads.
        required(config, "num_key_value_heads", &[int(heads as i64)])?;
        let experts = size(config, "n_routed_experts")?;
        let chosen = size(config, "num_experts_per_tok")?;
        if chosen > experts {
            return Err(unsupported("num_experts_per_tok", chosen));
        }
        let format = match config.get("torch_dtype") {
            Some(ConfigValue::Text(t)) if t == "bfloat16" => 0,
            Some(ConfigValue::Text(t)) if t == "float32" => 1,
            Some(v) => return Err(ModelError::Unsupported("torch_dtype".into(), v.clone())),
            None => return Err(ModelError::Missing("torch_dtype".into())),
        };
        let eos = match config.get("eos_token_id") {
            Some(ConfigValue::Int(_)) => vec![config.size("eos_token_id")?],
            Some(ConfigValue::List(l)) => l
                .iter()
                .map(|v| match v {
                    ConfigValue::Int(n) if *n >= 0 => Ok(*n as u64),
                    _ => Err(ModelError::WrongType("eos_token_id".into())),
                })
                .collect::<Result<_, _>>()?,
            Some(_) => return Err(ModelError::WrongType("eos_token_id".into())),
            None => return Err(ModelError::Missing("eos_token_id".into())),
        };
        let (rope, theta) = (
            size(config, "qk_rope_head_dim")?,
            config.whole("rope_theta")?,
        );
        let yarn = yarn(config)?;
        if rope % 2 != 0 {
            return Err(unsupported("qk_rope_head_dim", rope));
        }
        if theta < 2 {
            return Err(unsupported("rope_theta", theta)); // no frequencies, or all of them the same
        }
        // Only `rope_scaling` can still be wrong: a factor of 0, a `beta_slow` that is 0 or not
        // below `beta_fast`, or a range of frequencies without a length, where the authors' code
        // divides by a thousandth or by a negative number.
        if yarn_frequencies(&yarn_words(rope, theta, &yarn)).is_err() {
            return Err(ModelError::Unsupported(
                "rope_scaling".into(),
                ConfigValue::Null,
            ));
        }
        Ok(DeepSeekConfig {
            layers,
            dense_layers,
            hidden: size(config, "hidden_size")?,
            ffn_dim: size(config, "intermediate_size")?,
            heads,
            nope_dim: size(config, "qk_nope_head_dim")?,
            rope_dim: rope,
            latent_dim: size(config, "kv_lora_rank")?,
            value_dim: size(config, "v_head_dim")?,
            experts,
            experts_per_token: chosen,
            expert_ffn: size(config, "moe_intermediate_size")?,
            shared_experts: size(config, "n_shared_experts")?,
            expert_factor: config.fraction("routed_scaling_factor")?,
            vocab: size(config, "vocab_size")?,
            eps: config.fraction("rms_norm_eps")?,
            theta,
            yarn,
            max_context_tokens: size(config, "max_position_embeddings")?,
            format,
            eos,
            angles: Angles::Computed,
        })
    }

    /// The model whose step looks its cosines and sines up, in a table of `positions` rows. Its
    /// texts are no longer than the table.
    ///
    /// # Errors
    /// Without a row, or with more rows than the model has positions.
    pub fn by_table(self, positions: u64) -> Result<DeepSeekConfig, ModelError> {
        if positions == 0 || positions > self.max_context_tokens {
            return Err(unsupported("max_position_embeddings", positions));
        }
        Ok(DeepSeekConfig {
            max_context_tokens: positions,
            angles: Angles::Table { positions },
            ..self
        })
    }

    /// The words of the table of `positions` rows: that number, then
    /// [`DeepSeekConfig::yarn_words`].
    pub fn table_words(&self, positions: u64) -> Vec<u64> {
        std::iter::once(positions)
            .chain(self.yarn_words())
            .collect()
    }
}

fn yarn_words(rope: u64, theta: u64, y: &Yarn) -> Vec<u64> {
    vec![rope, theta, y.factor, y.fast, y.slow, y.original, 1]
}

/// `rope_scaling`, which must be of type `yarn` and leave the cosines and sines as they are. The
/// authors multiply them by the gain of `mscale` divided by the gain of `mscale_all_dim`, so both
/// keys must be there and be equal.
fn yarn(config: &mut ConfigReader) -> Result<Yarn, ModelError> {
    if let Some(v @ (ConfigValue::Null | ConfigValue::Text(_))) =
        config.get("rope_scaling").cloned()
    {
        return Err(ModelError::Unsupported("rope_scaling".into(), v));
    }
    required(config, "rope_scaling.type", &[text("yarn")])?;
    let factor = config.whole("rope_scaling.factor")?;
    let (cosines, scores) = (
        config.real("rope_scaling.mscale")?,
        config.real("rope_scaling.mscale_all_dim")?,
    );
    if cosines != scores {
        return Err(ModelError::Unsupported(
            "rope_scaling.mscale".into(),
            ConfigValue::Real(cosines),
        ));
    }
    let gain = if factor <= 1 {
        1.0
    } else {
        0.1 * scores * (factor as f64).ln() + 1.0
    };
    let Some(gain) = exact_fraction(gain) else {
        return Err(ModelError::Unsupported(
            "rope_scaling.mscale_all_dim".into(),
            ConfigValue::Real(scores),
        ));
    };
    Ok(Yarn {
        factor,
        fast: config.whole("rope_scaling.beta_fast")?,
        slow: config.whole("rope_scaling.beta_slow")?,
        original: size(config, "rope_scaling.original_max_position_embeddings")?,
        score_scale: gain,
    })
}

/// The number `x` itself as a fraction whose denominator is a power of two, in lowest terms, for
/// `x` from 1 up to `2^53`. `None` for any other.
fn exact_fraction(x: f64) -> Option<(u64, u64)> {
    let mut den = 1u64;
    if !(1.0..9.0e15).contains(&x) {
        return None;
    }
    while (x * den as f64).fract() != 0.0 {
        den *= 2; // at most 52 times: `x` is at least 1, so its last bit is worth at least 2^-52
    }
    Some(((x * den as f64) as u64, den))
}

pub(crate) fn text(s: &str) -> ConfigValue {
    ConfigValue::Text(s.to_string())
}

pub(crate) fn unsupported(key: &str, n: u64) -> ModelError {
    ModelError::Unsupported(key.into(), ConfigValue::Int(n as i64))
}

/// `key` must be there and hold one of `accepted`. If it is missing, the authors' code uses a
/// default that is another setting.
pub(crate) fn required(
    config: &mut ConfigReader,
    key: &str,
    accepted: &[ConfigValue],
) -> Result<(), ModelError> {
    if config.get(key).is_none() {
        return Err(ModelError::Missing(key.into()));
    }
    config.expect(key, accepted)
}

/// A size of at least 1.
pub(crate) fn size(config: &mut ConfigReader, key: &str) -> Result<u64, ModelError> {
    match config.size(key)? {
        0 => Err(unsupported(key, 0)),
        n => Ok(n),
    }
}
