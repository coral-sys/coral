//! **The one model that the target serves** ([`published`]), by its whole configuration. The
//! programs of the mesh are made for its sizes, and a model with others is refused before a plan is
//! made of it, by the first setting that differs.
use coral_model_deepseek2::config::{Angles, DeepSeekConfig, Yarn};
use coral_plan_schema::config::ConfigReader;

/// **The configuration of the published DeepSeek-V2-Lite-Chat**, on 16-bit weights.
#[must_use]
pub fn published() -> DeepSeekConfig {
    DeepSeekConfig {
        layers: 27,
        dense_layers: 1,
        hidden: 2_048,
        ffn_dim: 10_944,
        heads: 16,
        nope_dim: 128,
        rope_dim: 64,
        latent_dim: 512,
        value_dim: 128,
        experts: 64,
        experts_per_token: 6,
        expert_ffn: 1_408,
        shared_experts: 2,
        expert_factor: (1, 1),
        vocab: 102_400,
        eps: (1, 1_000_000),
        theta: 10_000,
        yarn: Yarn {
            factor: 40,
            fast: 32,
            slow: 1,
            original: 4_096,
            score_scale: (1_419_538_855_528_081, 1 << 50),
        },
        max_context_tokens: 163_840,
        format: 0,
        eos: vec![100_001],
        // What a file is read as. The mesh gives the model its table behind this check.
        angles: Angles::Computed,
    }
}

/// What `c` says, a sentence for each of its fields.
fn said(c: &DeepSeekConfig) -> Vec<String> {
    vec![
        format!("{} layers", c.layers),
        format!("{} dense layers", c.dense_layers),
        format!("the hidden size {}", c.hidden),
        format!("the width {} inside a dense layer", c.ffn_dim),
        format!("{} heads", c.heads),
        format!("{} numbers of a head without position", c.nope_dim),
        format!("{} numbers of a head with position", c.rope_dim),
        format!("a latent of {}", c.latent_dim),
        format!("a head's value of {}", c.value_dim),
        format!("{} experts", c.experts),
        format!("{} experts a token", c.experts_per_token),
        format!("the width {} inside an expert", c.expert_ffn),
        format!("{} shared experts", c.shared_experts),
        format!("the experts' factor {:?}", c.expert_factor),
        format!("the vocabulary {}", c.vocab),
        format!("the epsilon {:?} of the norms", c.eps),
        format!("the rotary base {}", c.theta),
        format!("{:?}", c.yarn),
        format!("the longest context {}", c.max_context_tokens),
        format!("the number format {}", c.format),
        format!("the last tokens {:?}", c.eos),
    ]
}

/// Refuses every configuration but the published one, by the first of its fields that differs.
///
/// # Errors
/// Another configuration, or one that this model does not read.
pub(crate) fn is_published(mut source: ConfigReader) -> Result<(), String> {
    let has = DeepSeekConfig::read(&mut source).map_err(|e| format!("config.json: {e:?}"))?;
    let want = published();
    if has == want {
        return Ok(());
    }
    let mut differs = said(&has).into_iter().zip(said(&want));
    let (has, want) = differs.find(|(a, b)| a != b).unwrap_or_default();
    Err(format!(
        "config.json: the model has {has}, and this target serves the published DeepSeek-V2-Lite-Chat alone, which has {want}: its programs are made for those sizes"
    ))
}
