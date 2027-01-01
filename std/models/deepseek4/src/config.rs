//! The configuration of DeepSeek-V4-Flash, read from its `config.json`. Every key is read or
//! refused, and a setting that the graph does not compute is refused by its name.
//!
//! The settings and tensors of the checkpoint's drafter (`num_nextn_predict_layers`, `dspark_*`,
//! the tensors `mtp.*`) are not part of this configuration: the drafter proposes tokens and changes
//! none. [`crate::graph::drafter`] reads them.
use crate::graph::INDEX_RUN;
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError};
use coral_plan_schema::rope::yarn_frequencies;

/// The side of a block of codes that one scale covers in an FP8 weight, and the number of elements
/// of a row that are rounded with one scale before an FP8 or an FP4 product (`block_size` of the
/// authors' `model.py`).
pub const FP8_BLOCK: u64 = 128;
/// The columns of codes that one scale covers in an FP4 weight, and the number of elements that are
/// rounded with one scale in the authors' index (`fp4_block_size`).
pub const FP4_BLOCK: u64 = 32;
/// The number of elements that are rounded with one scale in a kept row of attention (the literal
/// 64 in `Attention.forward` and `Compressor.forward`).
pub const KEPT_BLOCK: u64 = 64;

/// What an attention layer reads beside the window of the last tokens.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EntrySight {
    /// Nothing.
    Window,
    /// The best few entries, chosen by an index. Each entry stands for this many tokens and is made
    /// from its own block and the block before it.
    Chosen(u64),
    /// Every entry, each of this many tokens.
    Every(u64),
}

/// How the frequencies are stretched for a context longer than the one the model was first trained
/// on.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Stretched {
    /// `factor`.
    pub factor: u64,
    /// `beta_fast`.
    pub fast: u64,
    /// `beta_slow`.
    pub slow: u64,
    /// `original_max_position_embeddings`.
    pub original: u64,
}

/// Which steps the graph names for a node that uses only the last rows: attention over the rows of
/// its window, and an entry over the raw rows that it is made of. The operators take the last ones
/// of the rows they get, so both forms give the same numbers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WindowReads {
    /// All steps so far. A store that keeps every page can state this read.
    AllSteps,
    /// Only the last ones, as many as the operator takes: for a store that gives old pages back.
    LastSteps,
}

/// What the graph is built from.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DeepSeek4Config {
    /// The layers in their order, by what their attention reads: `compress_ratios`, 0, 4 or another
    /// number of tokens.
    pub layers: Vec<EntrySight>,
    /// `num_hash_layers`: the number of layers, the first ones, whose experts are looked up in a
    /// table by the token. In the other layers a router chooses them.
    pub hash_layers: u64,
    /// `hidden_size`.
    pub hidden: u64,
    /// `hc_mult`: the number of copies of the hidden row.
    pub copies: u64,
    /// `hc_sinkhorn_iters`: how often the matrix that mixes the copies is balanced.
    pub rounds: u64,
    /// `hc_eps` as a fraction.
    pub mix_eps: (u64, u64),
    /// `num_attention_heads`.
    pub heads: u64,
    /// `head_dim`: the numbers of a head's query, and of the one key and value that all heads
    /// share.
    pub head_dim: u64,
    /// `qk_rope_head_dim`: how many of them, the last ones, are rotated by the position.
    pub rope_dim: u64,
    /// `q_lora_rank`.
    pub q_rank: u64,
    /// `o_groups`: the number of parts of attention's result, each with a small matrix of its own.
    pub groups: u64,
    /// `o_lora_rank`.
    pub o_rank: u64,
    /// `sliding_window`.
    pub window: u64,
    /// `index_n_heads`.
    pub index_heads: u64,
    /// `index_head_dim`.
    pub index_head_dim: u64,
    /// `index_topk`.
    pub index_chosen: u64,
    /// `n_routed_experts`.
    pub experts: u64,
    /// `num_experts_per_tok`.
    pub experts_per_token: u64,
    /// `moe_intermediate_size`.
    pub inner: u64,
    /// The width inside the expert that every token takes: equal to [`inner`](Self::inner) when the
    /// file is read. A model cut to what one GPU of several holds has a smaller one.
    pub shared_expert_dim: u64,
    /// How many experts, the first ones, the graph has the weights of: all of them when the file is
    /// read. A model cut to one GPU of several has fewer. There a chosen expert that is not among
    /// them adds nothing, so the tokens of such a model mean nothing.
    pub loaded_experts: u64,
    /// `routed_scaling_factor` as a fraction.
    pub expert_factor: (u64, u64),
    /// `swiglu_limit` as a fraction: the gate is clamped from above at it, and the up projection to
    /// within it on both sides of 0.
    pub limit: (u64, u64),
    /// `vocab_size`.
    pub vocab: u64,
    /// `rms_norm_eps` as a fraction.
    pub eps: (u64, u64),
    /// `rope_theta`: of the layers that read the window alone. Their frequencies are not stretched.
    pub theta: u64,
    /// `compress_rope_theta`: of the other layers, whose frequencies are stretched.
    pub entry_theta: u64,
    /// `rope_scaling`.
    pub yarn: Stretched,
    /// `max_position_embeddings`: the rows of the two tables of angles.
    pub max_context_tokens: u64,
    /// The tokens of the longest sequence that a server takes: equal to `max_context_tokens` when
    /// the file is read, and never more than the tables have rows.
    pub max_request_tokens: u64,
    /// `eos_token_id`.
    pub eos: u64,
    /// `torch_dtype` as the operators' format word: 0 bf16, as published. 1, 32-bit floats, is a
    /// form for a device that has no other format: every element of the weights is stored as such a
    /// float, the codes and scales of the experts too, and the roundings to FP8 and FP4 stay as
    /// they are.
    pub format: u64,
    /// Not in the file: [`WindowReads::AllSteps`] when it is read.
    pub reads: WindowReads,
    /// Not in the file: the chips that share one program
    /// ([`DeepSeek4::chips`](crate::graph::DeepSeek4::chips)), and `None` when it is read.
    pub chips: Option<usize>,
}

impl DeepSeek4Config {
    /// The words of `coral/yarn-frequency` for the layers that read the window alone (`plain`) and
    /// for the others. A factor of 1 stretches nothing: the authors give the `plain` layers no
    /// original context, which leaves their frequencies as they are.
    pub fn yarn_words(&self, plain: bool) -> Vec<u64> {
        let y = &self.yarn;
        let (theta, factor) = if plain {
            (self.theta, 1)
        } else {
            (self.entry_theta, y.factor)
        };
        vec![self.rope_dim, theta, factor, y.fast, y.slow, y.original, 1]
    }

    /// Whether the graph has an index over entries of `block` tokens: whether the longest sequence
    /// completes more blocks than the index chooses. Where it does not, attention reads every
    /// entry: 512 entries of 4 tokens are all entries of a sequence of up to 2,051 tokens.
    pub fn leaves_entries_out(&self, block: u64) -> bool {
        self.max_request_tokens / block > self.index_chosen
    }

    /// The most entries, each of `block` tokens, that one of `parts` parts of a text has: whole
    /// runs of the longest text.
    pub fn places_of_a_part(&self, block: u64, parts: u64) -> u64 {
        let entries = self.max_request_tokens.div_ceil(block);
        entries.div_ceil(INDEX_RUN * parts) * INDEX_RUN
    }

    /// The configuration that `config` holds.
    ///
    /// # Errors
    /// The first key that is missing, of another type, or holds a setting the graph does not
    /// compute.
    pub fn read(config: &mut ConfigReader) -> Result<DeepSeek4Config, ModelError> {
        fixed(config)?;
        let hidden = blocks(config, "hidden_size", FP8_BLOCK)?;
        let (heads, head) = (
            size(config, "num_attention_heads")?,
            size(config, "head_dim")?,
        );
        let rope = size(config, "qk_rope_head_dim")?;
        let index_head_dim = blocks(config, "index_head_dim", FP4_BLOCK)?;
        if rope % 2 != 0
            || rope >= head
            || rope >= index_head_dim
            || (head - rope) % KEPT_BLOCK != 0
        {
            return Err(unsupported("qk_rope_head_dim", rope));
        }
        let (groups, o_rank) = (size(config, "o_groups")?, size(config, "o_lora_rank")?);
        if (heads * head) % groups != 0 {
            return Err(unsupported("o_groups", groups));
        }
        // Attention's whole result is rounded with a scale for each block.
        if (heads * head) % FP8_BLOCK != 0 {
            return Err(unsupported("head_dim", head));
        }
        if (groups * o_rank) % FP8_BLOCK != 0 {
            return Err(unsupported("o_lora_rank", o_rank));
        }
        let (experts, chosen) = (
            size(config, "n_routed_experts")?,
            size(config, "num_experts_per_tok")?,
        );
        if chosen > experts {
            return Err(unsupported("num_experts_per_tok", chosen));
        }
        let layers = sights(config)?;
        let hash_layers = config.size("num_hash_layers")?;
        if hash_layers > layers.len() as u64 {
            return Err(unsupported("num_hash_layers", hash_layers));
        }
        let inner = blocks(config, "moe_intermediate_size", FP8_BLOCK)?;
        let context = size(config, "max_position_embeddings")?;
        let c = DeepSeek4Config {
            layers,
            hash_layers,
            hidden,
            copies: size(config, "hc_mult")?,
            rounds: size(config, "hc_sinkhorn_iters")?,
            mix_eps: config.fraction("hc_eps")?,
            heads,
            head_dim: head,
            rope_dim: rope,
            q_rank: blocks(config, "q_lora_rank", FP8_BLOCK)?,
            groups,
            o_rank,
            window: size(config, "sliding_window")?,
            index_heads: size(config, "index_n_heads")?,
            index_head_dim,
            index_chosen: size(config, "index_topk")?,
            experts,
            experts_per_token: chosen,
            inner,
            shared_expert_dim: inner,
            loaded_experts: experts,
            expert_factor: config.fraction("routed_scaling_factor")?,
            limit: config.fraction("swiglu_limit")?,
            vocab: size(config, "vocab_size")?,
            eps: config.fraction("rms_norm_eps")?,
            theta: config.whole("rope_theta")?,
            entry_theta: config.whole("compress_rope_theta")?,
            yarn: Stretched {
                factor: config.whole("rope_scaling.factor")?,
                fast: config.whole("rope_scaling.beta_fast")?,
                slow: config.whole("rope_scaling.beta_slow")?,
                original: size(config, "rope_scaling.original_max_position_embeddings")?,
            },
            max_context_tokens: context,
            max_request_tokens: context,
            eos: config.size("eos_token_id")?,
            format: match config.get("torch_dtype") {
                Some(ConfigValue::Text(t)) if t == "bfloat16" => 0,
                Some(ConfigValue::Text(t)) if t == "float32" => 1,
                Some(v) => return Err(ModelError::Unsupported("torch_dtype".into(), v.clone())),
                None => return Err(ModelError::Missing("torch_dtype".into())),
            },
            reads: WindowReads::AllSteps,
            chips: None,
        };
        // The authors read a limit of 0 as no limit, and this graph always clamps.
        if c.limit.0 == 0 {
            return Err(ModelError::Unsupported(
                "swiglu_limit".into(),
                ConfigValue::Real(0.0),
            ));
        }
        let y = &c.yarn;
        for (key, wrong) in [
            ("rope_scaling.factor", y.factor == 0),
            ("rope_scaling.beta_slow", y.slow == 0 || y.slow >= y.fast),
        ] {
            if wrong {
                return Err(unsupported(
                    key,
                    if key.ends_with("factor") {
                        y.factor
                    } else {
                        y.slow
                    },
                ));
            }
        }
        // What is refused here is a theta below 2, or a range of frequencies without a length.
        for (plain, key) in [(true, "rope_theta"), (false, "compress_rope_theta")] {
            if yarn_frequencies(&c.yarn_words(plain)).is_err() {
                return Err(unsupported(
                    key,
                    if plain { c.theta } else { c.entry_theta },
                ));
            }
        }
        Ok(c)
    }
}

/// Checks the settings that the graph has in one form only, and skips the keys that do not affect
/// it.
fn fixed(config: &mut ConfigReader) -> Result<(), ModelError> {
    let (int, no) = (ConfigValue::Int, ConfigValue::Bool(false));
    required(config, "model_type", &[text("deepseek_v4")])?;
    config.expect(
        "architectures",
        &[ConfigValue::List(vec![text("DeepseekV4ForCausalLM")])],
    )?;
    required(config, "hidden_act", &[text("silu")])?;
    required(config, "attention_bias", std::slice::from_ref(&no))?;
    required(config, "tie_word_embeddings", &[no])?;
    config.expect("attention_dropout", &[ConfigValue::Real(0.0), int(0)])?;
    required(config, "num_key_value_heads", &[int(1)])?;
    required(config, "n_shared_experts", &[int(1)])?;
    required(config, "scoring_func", &[text("sqrtsoftplus")])?;
    required(config, "norm_topk_prob", &[ConfigValue::Bool(true)])?;
    required(config, "topk_method", &[text("noaux_tc")])?;
    required(config, "rope_scaling.type", &[text("yarn")])?;
    // How the weights are stored, and that the input of each product with them is rounded.
    required(config, "expert_dtype", &[text("fp4")])?;
    required(config, "quantization_config.quant_method", &[text("fp8")])?;
    required(config, "quantization_config.fmt", &[text("e4m3")])?;
    required(config, "quantization_config.scale_fmt", &[text("ue8m0")])?;
    required(
        config,
        "quantization_config.activation_scheme",
        &[text("dynamic")],
    )?;
    let block = int(FP8_BLOCK as i64);
    required(
        config,
        "quantization_config.weight_block_size",
        &[ConfigValue::List(vec![block.clone(), block])],
    )?;
    config.ignore(&[
        "initializer_range",
        "transformers_version",
        "use_cache",
        "bos_token_id",
    ]);
    config.ignore(&[
        "num_nextn_predict_layers",
        "dspark_block_size",
        "dspark_noise_token_id",
        "dspark_target_layer_ids",
        "dspark_markov_rank",
    ]);
    Ok(())
}

/// `compress_ratios`, an entry for each layer: the model's own, then those of the drafter's layers,
/// which read the window alone. The file gives the number of the drafter's layers nowhere else:
/// `num_nextn_predict_layers` is 1 in the release that has three.
fn sights(config: &mut ConfigReader) -> Result<Vec<EntrySight>, ModelError> {
    let own = size(config, "num_hidden_layers")? as usize;
    let key = "compress_ratios";
    let all = match config.get(key) {
        Some(ConfigValue::List(all)) => all.clone(),
        Some(_) => return Err(ModelError::WrongType(key.into())),
        None => return Err(ModelError::Missing(key.into())),
    };
    let of = |v: &ConfigValue| match v {
        ConfigValue::Int(0) => Ok(EntrySight::Window),
        // The authors choose among entries of 4 tokens, and of no other number.
        ConfigValue::Int(4) => Ok(EntrySight::Chosen(4)),
        ConfigValue::Int(n) if *n >= 2 => Ok(EntrySight::Every(*n as u64)),
        other => Err(ModelError::Unsupported(key.into(), other.clone())),
    };
    let all = all.iter().map(of).collect::<Result<Vec<_>, _>>()?;
    let count = all.len();
    if count < own || all[own..].iter().any(|s| *s != EntrySight::Window) {
        return Err(unsupported(key, count as u64));
    }
    Ok(all[..own].to_vec())
}

fn text(s: &str) -> ConfigValue {
    ConfigValue::Text(s.to_string())
}

fn unsupported(key: &str, n: u64) -> ModelError {
    ModelError::Unsupported(key.into(), ConfigValue::Int(n as i64))
}

/// `key` must be there and hold one of `accepted`. If it is missing, the authors' code uses a
/// default that may be another setting.
fn required(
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
fn size(config: &mut ConfigReader, key: &str) -> Result<u64, ModelError> {
    match config.size(key)? {
        0 => Err(unsupported(key, 0)),
        n => Ok(n),
    }
}

/// A size that is a whole number of `block`s, since a row of it is rounded a block at a time.
fn blocks(config: &mut ConfigReader, key: &str, block: u64) -> Result<u64, ModelError> {
    match size(config, key)? {
        n if n % block == 0 => Ok(n),
        n => Err(unsupported(key, n)),
    }
}
