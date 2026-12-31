//! The settings of a Qwen3.6 `config.json`. Every key is read, named here as one that says nothing
//! about the text model, or refused.
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError};

/// What a layer does with the tokens before it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LayerKind {
    /// `linear_attention`: a convolution and a memory, both kept from step to step.
    Recurrent,
    /// `full_attention`: attention over every token so far.
    Attention,
}

/// What the graph is built from.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Qwen36Config {
    /// `layer_types`, one a layer.
    pub layers: Vec<LayerKind>,
    /// `hidden_size`.
    pub hidden: u64,
    /// `vocab_size`.
    pub vocab: u64,
    /// `rms_norm_eps` as a fraction `(numerator, denominator)`.
    pub eps: (u64, u64),
    /// `max_position_embeddings`: the longest context.
    pub max_context_tokens: u64,
    /// `dtype` as the ops' format word: 0 bf16, 1 f32.
    pub format: u64,
    /// `eos_token_id`.
    pub eos: u64,
    /// The attention layers.
    pub attention: AttentionSizes,
    /// The recurrent layers.
    pub recurrent: RecurrentSizes,
    /// The experts of every layer.
    pub experts: ExpertSizes,
    /// `quantization_config`, of an FP8 checkpoint.
    pub fp8: Option<Fp8Config>,
    /// Whether the checkpoint has the drafter that [`crate::graph::drafter`] describes: one layer
    /// (`mtp_num_hidden_layers`), over the model's own embedding table
    /// (`mtp_use_dedicated_embeddings`).
    pub drafter: bool,
}

/// The sizes of an attention layer.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct AttentionSizes {
    /// `num_attention_heads`.
    pub heads: u64,
    /// `num_key_value_heads`.
    pub kv_heads: u64,
    /// `head_dim`.
    pub dim: u64,
    /// The elements of each head that are rotated by the position, the first ones: `head_dim *
    /// partial_rotary_factor`.
    pub turned: u64,
    /// `rope_theta`.
    pub theta: u64,
}

/// The sizes of a recurrent layer.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RecurrentSizes {
    /// `linear_num_key_heads`.
    pub heads: u64,
    /// `linear_num_value_heads`: each key head serves the same number of value heads, one after
    /// another.
    pub v_heads: u64,
    /// `linear_key_head_dim`.
    pub key_dim: u64,
    /// `linear_value_head_dim`.
    pub value_dim: u64,
    /// `linear_conv_kernel_dim - 1`: the inputs that the convolution keeps.
    pub taps: u64,
}

impl RecurrentSizes {
    /// The channels of the convolution: the queries, the keys, the values.
    pub fn channels(&self) -> u64 {
        2 * self.heads * self.key_dim + self.values()
    }

    /// The values of all heads.
    pub fn values(&self) -> u64 {
        self.v_heads * self.value_dim
    }
}

/// The sizes of a layer's experts.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ExpertSizes {
    /// `num_experts`.
    pub count: u64,
    /// `num_experts_per_tok`.
    pub chosen: u64,
    /// `moe_intermediate_size`.
    pub inner: u64,
    /// `shared_expert_intermediate_size`.
    pub shared_inner: u64,
}

/// An FP8 checkpoint: most products read their input rounded to 8 bits, and their weights are
/// stored so.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Fp8Config {
    /// `weight_block_size`: the rows and the columns of a weight that have one scale. An input is
    /// rounded in groups as wide as a block's columns.
    pub scale_block_shape: [u64; 2],
    /// `modules_to_not_convert`: what stays as the unquantized model has it.
    pub unconverted_modules: Vec<String>,
}

impl Fp8Config {
    /// The list keeps `module` as it is: by its name, by the name of a module around it, or by an
    /// end of its name. That is the published rule (transformers f49b28ca, `quantizers_utils.py`,
    /// `should_convert_module`) for names without a pattern.
    pub fn keeps(&self, module: &str) -> bool {
        let around = |k: &String| {
            module
                .strip_prefix(k.as_str())
                .is_some_and(|rest| rest.starts_with('.'))
        };
        self.unconverted_modules
            .iter()
            .any(|k| module.ends_with(k.as_str()) || around(k))
    }

    /// The list names a part of `module`, which the published code would convert whole.
    pub fn splits(&self, module: &str) -> bool {
        self.unconverted_modules.iter().any(|k| {
            k.strip_prefix(module)
                .is_some_and(|rest| rest.starts_with('.'))
        })
    }
}

/// `key` holds one of `accepted`. The authors' code reads it, or its default is another value, so
/// its absence is refused too.
fn must(config: &mut ConfigReader, key: &str, accepted: ConfigValue) -> Result<(), ModelError> {
    if config.get(key).is_none() {
        return Err(ModelError::Missing(key.into()));
    }
    config.expect(key, &[accepted])
}

fn text(s: &str) -> ConfigValue {
    ConfigValue::Text(s.to_string())
}

fn refused(key: &str, n: u64) -> ModelError {
    ModelError::Unsupported(key.into(), ConfigValue::Int(n as i64))
}

/// A size that is not zero.
fn size(config: &mut ConfigReader, key: &str) -> Result<u64, ModelError> {
    match config.size(key)? {
        0 => Err(refused(key, 0)),
        n => Ok(n),
    }
}

impl Qwen36Config {
    /// The words of `coral/rope-cos` and `coral/rope-sin` for the rotated part of a head, without
    /// scaling: what the rotary table is made from and checked against. The first word, the number
    /// of positions, is 1 here; whoever makes the table sets it to the context.
    pub fn rope_attributes(&self) -> Vec<u64> {
        vec![
            1,
            self.attention.turned,
            self.attention.theta,
            0,
            0,
            0,
            0,
            0,
            self.format,
        ]
    }

    /// The epsilon under the root that normalizes a query or a key of the memory to length 1, as a
    /// fraction. The configuration does not name it: it is a constant of the authors' code (line
    /// 522), separate from `rms_norm_eps`.
    pub fn eps_memory(&self) -> (u64, u64) {
        (1, 1_000_000)
    }

    /// The configuration `config` holds.
    pub fn read(config: &mut ConfigReader) -> Result<Qwen36Config, ModelError> {
        must(config, "model_type", text("qwen3_5_moe"))?;
        must(
            config,
            "architectures",
            ConfigValue::List(vec![text("Qwen3_5MoeForConditionalGeneration")]),
        )?;
        must(config, "tie_word_embeddings", ConfigValue::Bool(false))?;
        // The vision tower and the tokens that stand for an image or a video: text alone reads none
        // of them.
        config.ignore(&["transformers_version", "image_token_id", "video_token_id"]);
        config.ignore(&["vision_start_token_id", "vision_end_token_id"]);
        config.ignore(
            &[
                "deepstack_visual_indexes",
                "depth",
                "hidden_act",
                "hidden_size",
                "in_channels",
                "initializer_range",
                "intermediate_size",
                "model_type",
                "num_heads",
                "num_position_embeddings",
                "out_hidden_size",
                "patch_size",
                "spatial_merge_size",
                "temporal_patch_size",
            ]
            .map(|k| format!("vision_config.{k}"))
            .each_ref()
            .map(|k| k.as_str()),
        );
        Qwen36Config::read_text(config)
    }

    /// The keys of `text_config`.
    fn read_text(config: &mut ConfigReader) -> Result<Qwen36Config, ModelError> {
        let key = |k: &str| format!("text_config.{k}");
        must(config, &key("model_type"), text("qwen3_5_moe_text"))?;
        must(config, &key("hidden_act"), text("silu"))?;
        must(config, &key("attention_bias"), ConfigValue::Bool(false))?;
        config.expect(
            &key("attention_dropout"),
            &[ConfigValue::Real(0.0), ConfigValue::Int(0)],
        )?;
        config.expect(&key("attn_output_gate"), &[ConfigValue::Bool(true)])?;
        config.expect(&key("tie_word_embeddings"), &[ConfigValue::Bool(false)])?;
        config.expect(&key("mamba_ssm_dtype"), &[text("float32")])?;
        // The first and the padding token are the prompt's; the rest is for training and for
        // the authors' own cache.
        config.ignore(
            &[
                "bos_token_id",
                "pad_token_id",
                "initializer_range",
                "output_router_logits",
                "router_aux_loss_coef",
                "use_cache",
            ]
            .map(key)
            .each_ref()
            .map(|k| k.as_str()),
        );
        let format = match config.get(&key("dtype")) {
            Some(ConfigValue::Text(t)) if t == "bfloat16" => 0,
            Some(ConfigValue::Text(t)) if t == "float32" => 1,
            Some(v) => return Err(ModelError::Unsupported(key("dtype"), v.clone())),
            None => return Err(ModelError::Missing(key("dtype"))),
        };
        Ok(Qwen36Config {
            layers: layers(config)?,
            hidden: size(config, &key("hidden_size"))?,
            vocab: size(config, &key("vocab_size"))?,
            eps: config.fraction(&key("rms_norm_eps"))?,
            max_context_tokens: size(config, &key("max_position_embeddings"))?,
            format,
            eos: config.size(&key("eos_token_id"))?,
            attention: attention(config)?,
            recurrent: recurrent(config)?,
            experts: experts(config)?,
            fp8: fp8(config)?,
            drafter: matches!(
                config.get(&key("mtp_num_hidden_layers")),
                Some(ConfigValue::Int(1))
            ) & matches!(
                config.get(&key("mtp_use_dedicated_embeddings")),
                Some(ConfigValue::Bool(false))
            ),
        })
    }
}

/// `layer_types`. The authors' code reads the list and never `full_attention_interval`, so an
/// interval that says something else is refused.
fn layers(config: &mut ConfigReader) -> Result<Vec<LayerKind>, ModelError> {
    let (types, count) = ("text_config.layer_types", "text_config.num_hidden_layers");
    let kinds: Vec<LayerKind> = match config.get(types) {
        Some(ConfigValue::List(l)) => l
            .iter()
            .map(|v| match v {
                ConfigValue::Text(t) if t == "linear_attention" => Ok(LayerKind::Recurrent),
                ConfigValue::Text(t) if t == "full_attention" => Ok(LayerKind::Attention),
                v => Err(ModelError::Unsupported(types.into(), v.clone())),
            })
            .collect::<Result<_, _>>()?,
        Some(_) => return Err(ModelError::WrongType(types.into())),
        None => return Err(ModelError::Missing(types.into())),
    };
    let n = size(config, count)?;
    if kinds.len() as u64 != n {
        return Err(refused(count, n));
    }
    let interval = "text_config.full_attention_interval";
    if config.get(interval).is_some() {
        let every = size(config, interval)?;
        let attends = |l: usize| (l as u64 + 1).is_multiple_of(every);
        if kinds
            .iter()
            .enumerate()
            .any(|(l, k)| (*k == LayerKind::Attention) != attends(l))
        {
            return Err(refused(interval, every));
        }
    }
    Ok(kinds)
}

/// The attention layers. Text has one position for time, height and width, so how `mrope_section`
/// deals the angles out among the three changes nothing.
fn attention(config: &mut ConfigReader) -> Result<AttentionSizes, ModelError> {
    let heads = size(config, "text_config.num_attention_heads")?;
    let kv_heads = size(config, "text_config.num_key_value_heads")?;
    if !heads.is_multiple_of(kv_heads) {
        return Err(refused("text_config.num_key_value_heads", kv_heads));
    }
    let dim = size(config, "text_config.head_dim")?;
    must(
        config,
        "text_config.rope_parameters.rope_type",
        text("default"),
    )?;
    config.ignore(&[
        "text_config.rope_parameters.mrope_interleaved",
        "text_config.rope_parameters.mrope_section",
    ]);
    let share = "text_config.rope_parameters.partial_rotary_factor";
    let part = config.real(share)?;
    config.expect(
        "text_config.partial_rotary_factor",
        &[ConfigValue::Real(part)],
    )?;
    let turned = dim as f64 * part;
    if !(turned >= 2.0 && turned <= dim as f64 && turned % 2.0 == 0.0) {
        return Err(ModelError::Unsupported(
            share.into(),
            ConfigValue::Real(part),
        ));
    }
    let theta = config.whole("text_config.rope_parameters.rope_theta")?;
    if theta == 0 {
        return Err(refused("text_config.rope_parameters.rope_theta", theta));
    }
    Ok(AttentionSizes {
        heads,
        kv_heads,
        dim,
        turned: turned as u64,
        theta,
    })
}

fn recurrent(config: &mut ConfigReader) -> Result<RecurrentSizes, ModelError> {
    let heads = size(config, "text_config.linear_num_key_heads")?;
    let v_heads = size(config, "text_config.linear_num_value_heads")?;
    if !v_heads.is_multiple_of(heads) {
        return Err(refused("text_config.linear_num_value_heads", v_heads));
    }
    let window = size(config, "text_config.linear_conv_kernel_dim")?;
    if window < 2 {
        return Err(refused("text_config.linear_conv_kernel_dim", window));
    }
    Ok(RecurrentSizes {
        heads,
        v_heads,
        key_dim: size(config, "text_config.linear_key_head_dim")?,
        value_dim: size(config, "text_config.linear_value_head_dim")?,
        taps: window - 1,
    })
}

fn experts(config: &mut ConfigReader) -> Result<ExpertSizes, ModelError> {
    let count = size(config, "text_config.num_experts")?;
    let chosen = size(config, "text_config.num_experts_per_tok")?;
    if chosen > count {
        return Err(refused("text_config.num_experts_per_tok", chosen));
    }
    Ok(ExpertSizes {
        count,
        chosen,
        inner: size(config, "text_config.moe_intermediate_size")?,
        shared_inner: size(config, "text_config.shared_expert_intermediate_size")?,
    })
}

/// `quantization_config`. Without a method there is none, and a key that stands there all the same
/// is left unread, so refused.
fn fp8(config: &mut ConfigReader) -> Result<Option<Fp8Config>, ModelError> {
    if config.get("quantization_config.quant_method").is_none() {
        return Ok(None);
    }
    must(config, "quantization_config.quant_method", text("fp8"))?;
    must(config, "quantization_config.fmt", text("e4m3"))?;
    must(
        config,
        "quantization_config.activation_scheme",
        text("dynamic"),
    )?;
    let key = "quantization_config.weight_block_size";
    let block = match config.get(key) {
        Some(ConfigValue::List(l)) => match l[..] {
            [ConfigValue::Int(rows), ConfigValue::Int(cols)] if rows > 0 && cols > 0 => {
                [rows as u64, cols as u64]
            }
            _ => {
                return Err(ModelError::Unsupported(
                    key.into(),
                    ConfigValue::List(l.clone()),
                ))
            }
        },
        Some(_) => return Err(ModelError::WrongType(key.into())),
        None => return Err(ModelError::Missing(key.into())),
    };
    let key = "quantization_config.scale_fmt";
    // Scales that are powers of two (`ue8m0`) have another floor in the published kernel than in
    // the operator, and no checkpoint of this model has them.
    match config.get(key) {
        None => {}
        Some(ConfigValue::Text(t)) if t == "float" => {}
        Some(v) => return Err(ModelError::Unsupported(key.into(), v.clone())),
    }
    let key = "quantization_config.modules_to_not_convert";
    let kept = match config.get(key) {
        Some(ConfigValue::List(l)) => l
            .iter()
            .map(|v| match v {
                ConfigValue::Text(t) => Ok(t.clone()),
                _ => Err(ModelError::WrongType(key.into())),
            })
            .collect::<Result<_, _>>()?,
        Some(_) => return Err(ModelError::WrongType(key.into())),
        None => return Err(ModelError::Missing(key.into())),
    };
    Ok(Some(Fp8Config {
        scale_block_shape: block,
        unconverted_modules: kept,
    }))
}
