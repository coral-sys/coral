//! What the graph is built from: the sizes and settings of a Gemma 3 `config.json`. Every key is
//! read or refused, and a setting that the graph does not compute is refused by name.
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError};

/// The keys of the image part. They say nothing about the text model.
const IMAGE_KEYS: [&str; 17] = [
    "boi_token_index",
    "eoi_token_index",
    "image_token_index",
    "mm_tokens_per_image",
    "vision_config.attention_dropout",
    "vision_config.hidden_act",
    "vision_config.hidden_size",
    "vision_config.image_size",
    "vision_config.intermediate_size",
    "vision_config.layer_norm_eps",
    "vision_config.model_type",
    "vision_config.num_attention_heads",
    "vision_config.num_channels",
    "vision_config.num_hidden_layers",
    "vision_config.patch_size",
    "vision_config.torch_dtype",
    "vision_config.vision_use_head",
];

/// How far back a layer's attention sees, and which steps it reads.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sight {
    /// The last `sliding_window` positions, its own among them. The graph lets such a layer read
    /// these steps alone, so that a server may free older keys and values; the published code reads
    /// all steps and masks the older ones. Our own attention operator is proved to give the same
    /// value over these steps as over all steps with its window's mask (`coral-op-dense`,
    /// `attention::window`). That the graph gives what the published code gives is tested, not
    /// proved.
    Window,
    /// Every position up to its own.
    Whole,
}

/// The sizes and settings.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Gemma3Config {
    /// What the checkpoint writes before the name of a text tensor.
    pub prefix: &'static str,
    /// `num_hidden_layers`.
    pub layers: u64,
    /// `hidden_size`.
    pub hidden: u64,
    /// `intermediate_size`.
    pub ffn_dim: u64,
    /// `num_attention_heads`.
    pub heads: u64,
    /// `num_key_value_heads`.
    pub kv_heads: u64,
    /// `head_dim`: elements of one head. The heads together need not be as wide as `hidden_size`.
    pub head_dim: u64,
    /// `query_pre_attn_scalar`: the scores are divided by its root. It need not be `head_dim`.
    pub query_pre_attn_scalar: u64,
    /// `vocab_size`.
    pub vocab: u64,
    /// `rms_norm_eps` as a fraction `(numerator, denominator)`.
    pub eps: (u64, u64),
    /// `rope_theta`: the base of the angles in the layers that attend to every position.
    pub theta: u64,
    /// `rope_scaling` of type `linear`: what those layers' frequencies are divided by. `None` for
    /// no scaling.
    pub rope_scaling_factor: Option<u64>,
    /// `rope_local_base_freq`: the base of the angles in the layers with a window.
    pub window_theta: u64,
    /// `sliding_window`: how many positions those layers attend to.
    pub window: u64,
    /// `sliding_window_pattern`: each layer whose number, from 1, is a multiple of it attends to
    /// every position.
    pub full_attention_interval: u64,
    /// `max_position_embeddings`: the longest context.
    pub max_context_tokens: u64,
    /// `torch_dtype` as the ops' format word: 0 bf16, 1 f32.
    pub format: u64,
    /// `eos_token_id`, one or more.
    pub eos: Vec<u64>,
}

impl Gemma3Config {
    /// What layer `layer`, from 0, sees.
    pub fn sight(&self, layer: u64) -> Sight {
        if (layer + 1).is_multiple_of(self.full_attention_interval) {
            Sight::Whole
        } else {
            Sight::Window
        }
    }

    /// Elements of all query heads.
    pub fn q_width(&self) -> u64 {
        self.heads * self.head_dim
    }

    /// Elements of all key heads.
    pub fn kv_width(&self) -> u64 {
        self.kv_heads * self.head_dim
    }

    /// The words of `coral/rope-cos` and `coral/rope-sin` for the table of the layers with `sight`,
    /// one row per position of the context. The table is made from these words and checked against
    /// them.
    ///
    /// The words can only state a scaling that leaves fast frequencies alone. Its bounds here are 1
    /// and 2 turns over a context of 1 position, and no frequency makes one turn there, since none
    /// is above 1. So every frequency is divided, as `linear` says.
    pub fn rope_attributes(&self, sight: Sight) -> Vec<u64> {
        let (theta, factor) = match sight {
            Sight::Window => (self.window_theta, None),
            Sight::Whole => (self.theta, self.rope_scaling_factor),
        };
        let [scaled, factor, low, high, original] = match factor {
            Some(f) => [1, f, 1, 2, 1],
            None => [0; 5],
        };
        vec![
            self.max_context_tokens,
            self.head_dim,
            theta,
            scaled,
            factor,
            low,
            high,
            original,
            self.format,
        ]
    }

    /// What an embedded token is multiplied by, as a fraction: the root of `hidden_size`, first
    /// rounded to 32 bits and then to the checkpoint's format, as `Gemma3TextScaledWordEmbedding`
    /// does. In bf16 it is 73.5 for a width of 5,376, and not 73.32.
    pub fn embed_scale(&self) -> (u64, u64) {
        let mut root = (self.hidden as f64).sqrt() as f32;
        if self.format == 0 {
            let (kept, rest) = (root.to_bits() >> 16, root.to_bits() & 0xffff);
            // Round to nearest, ties to even.
            let up = rest > 0x8000 || (rest == 0x8000 && kept % 2 == 1);
            root = f32::from_bits((kept + u32::from(up)) << 16);
        }
        let (mut numerator, mut denominator) = (f64::from(root), 1);
        while numerator.fract() != 0.0 {
            numerator *= 2.0;
            denominator *= 2;
        }
        (numerator as u64, denominator)
    }

    /// The configuration `config` holds: of the text model alone (`gemma3_text`), or of the model
    /// with images (`gemma3`), whose text part lies under `text_config`.
    pub fn read(config: &mut ConfigReader) -> Result<Gemma3Config, ModelError> {
        let images = match config.get("model_type") {
            Some(ConfigValue::Text(t)) if t == "gemma3" => true,
            Some(ConfigValue::Text(t)) if t == "gemma3_text" => false,
            Some(v) => return Err(ModelError::Unsupported("model_type".into(), v.clone())),
            None => return Err(ModelError::Missing("model_type".into())),
        };
        let (under, prefix, class) = if images {
            (
                "text_config.",
                "language_model.",
                "Gemma3ForConditionalGeneration",
            )
        } else {
            ("", "", "Gemma3ForCausalLM")
        };
        let key = |k: &str| format!("{under}{k}");
        config.expect("architectures", &[ConfigValue::List(vec![text(class)])])?;
        config.expect(&key("model_type"), &[text("gemma3_text")])?;
        config.expect(&key("hidden_activation"), &[text("gelu_pytorch_tanh")])?;
        config.expect(&key("attention_bias"), &[ConfigValue::Bool(false)])?;
        config.expect(
            &key("attention_dropout"),
            &[ConfigValue::Real(0.0), ConfigValue::Int(0)],
        )?;
        config.expect(&key("attn_logit_softcapping"), &[ConfigValue::Null])?;
        config.expect(&key("final_logit_softcapping"), &[ConfigValue::Null])?;
        config.expect(
            &key("use_bidirectional_attention"),
            &[ConfigValue::Bool(false)],
        )?;
        // The class ties the head to the embedding table unless the file says otherwise.
        config.expect("tie_word_embeddings", &[ConfigValue::Bool(true)])?;
        config.expect(&key("tie_word_embeddings"), &[ConfigValue::Bool(true)])?;
        // `bos` and `pad` matter only when the prompt is built. The others name a tool, say how the
        // weights were initialized, or configure the authors' own cache.
        let none = [
            "bos_token_id",
            "pad_token_id",
            "initializer_range",
            "transformers_version",
            "unsloth_fixed",
        ];
        config.ignore(&none);
        config.ignore(&[
            &key("cache_implementation"),
            &key("initializer_range"),
            &key("use_cache"),
        ]);
        if images {
            config.ignore(&IMAGE_KEYS);
        }

        // A width of 1 has the root 1, which is no scale, and `coral/scale` refuses that.
        let hidden = config.size(&key("hidden_size"))?;
        if hidden < 2 {
            return Err(refused(&key("hidden_size"), hidden));
        }
        let format = match config.get(&key("torch_dtype")).cloned() {
            Some(ConfigValue::Text(t)) if t == "bfloat16" => 0,
            Some(ConfigValue::Text(t)) if t == "float32" => 1,
            Some(v) => return Err(ModelError::Unsupported(key("torch_dtype"), v)),
            None => return Err(ModelError::Missing(key("torch_dtype"))),
        };
        config.expect(
            "torch_dtype",
            &[text(if format == 0 { "bfloat16" } else { "float32" })],
        )?;
        let head_dim = positive(config, &key("head_dim"))?;
        if head_dim % 2 != 0 {
            return Err(refused(&key("head_dim"), head_dim));
        }
        let (heads, kv_heads) = (
            positive(config, &key("num_attention_heads"))?,
            positive(config, &key("num_key_value_heads"))?,
        );
        if heads % kv_heads != 0 {
            return Err(refused(&key("num_key_value_heads"), kv_heads));
        }
        let (layers, pattern) = (
            positive(config, &key("num_hidden_layers"))?,
            positive(config, &key("sliding_window_pattern"))?,
        );
        // Both kinds of layer, so that the graph reads both tables of angles.
        if pattern < 2 || pattern > layers {
            return Err(refused(&key("sliding_window_pattern"), pattern));
        }
        let scaling = key("rope_scaling");
        let factor = match config.get(&scaling).cloned() {
            Some(ConfigValue::Null) => None,
            Some(v) => return Err(ModelError::Unsupported(scaling, v)),
            None if config.get(&format!("{scaling}.rope_type")).is_none() => None,
            None => {
                config.expect(&format!("{scaling}.rope_type"), &[text("linear")])?;
                let at = format!("{scaling}.factor");
                match config.whole(&at)? {
                    0 => return Err(refused(&at, 0)),
                    f => Some(f),
                }
            }
        };
        let whole = |config: &mut ConfigReader, k: &str| match config.whole(&key(k))? {
            0 => Err(refused(&key(k), 0)),
            n => Ok(n),
        };
        Ok(Gemma3Config {
            prefix,
            layers,
            hidden,
            ffn_dim: positive(config, &key("intermediate_size"))?,
            heads,
            kv_heads,
            head_dim,
            query_pre_attn_scalar: whole(config, "query_pre_attn_scalar")?,
            vocab: positive(config, &key("vocab_size"))?,
            eps: config.fraction(&key("rms_norm_eps"))?,
            theta: whole(config, "rope_theta")?,
            rope_scaling_factor: factor,
            window_theta: whole(config, "rope_local_base_freq")?,
            window: positive(config, &key("sliding_window"))?,
            full_attention_interval: pattern,
            max_context_tokens: positive(config, &key("max_position_embeddings"))?,
            format,
            eos: ids(config, "eos_token_id")?,
        })
    }
}

fn text(s: &str) -> ConfigValue {
    ConfigValue::Text(s.to_string())
}

fn refused(key: &str, value: u64) -> ModelError {
    ModelError::Unsupported(key.into(), ConfigValue::Int(value as i64))
}

/// A size that is not 0.
fn positive(config: &mut ConfigReader, key: &str) -> Result<u64, ModelError> {
    match config.size(key)? {
        0 => Err(refused(key, 0)),
        n => Ok(n),
    }
}

/// One token id, or a list of them.
fn ids(config: &mut ConfigReader, key: &str) -> Result<Vec<u64>, ModelError> {
    let wrong = || ModelError::WrongType(key.into());
    let id = |v: &ConfigValue| match v {
        ConfigValue::Int(n) => u64::try_from(*n).map_err(|_| wrong()),
        _ => Err(wrong()),
    };
    match config.get(key) {
        Some(ConfigValue::List(all)) => all.iter().map(id).collect(),
        Some(one) => Ok(vec![id(one)?]),
        None => Err(ModelError::Missing(key.into())),
    }
}
