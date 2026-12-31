//! What is read of the picture part of a `config.json`, what is refused, and the graph's rows and
//! tensors for the published sizes.
use super::{tensors, vision_ops, Vision, VisionConfig};
use crate::graph::gemma_ops::RMS_NORM_PLUS_ONE;
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError};
use coral_plan_schema::graph::ModelGraph;
use coral_plan_schema::read_config::read_config;
use coral_plan_schema::token_step::{elements, ops};

/// The published settings of Gemma 3 27B that Coral reads (`std/models/configs/README.md`).
const LARGE: &str = include_str!("../../../configs/gemma3_27b.config.json");

fn reader(text: &str) -> ConfigReader {
    read_config(text.as_bytes()).expect("a config.json")
}

fn large() -> (ModelGraph, Vision) {
    Vision::alone(VisionConfig::read(&mut reader(LARGE)).expect("a picture part")).expect("a graph")
}

#[test]
fn the_large_configs_picture_part_is_read() {
    let c = VisionConfig::read(&mut reader(LARGE)).expect("a picture part");
    let want = VisionConfig {
        layers: 27,
        hidden: 1152,
        ffn_dim: 4304,
        heads: 16,
        channels: 3,
        image: 896,
        patch: 14,
        tokens_per_side: 16,
        eps: (1, 1_000_000),
        text_hidden: 5376,
        format: 0,
    };
    assert_eq!(
        (
            c.patches(),
            c.block(),
            c.places(),
            c.pixels(),
            c.patch_numbers()
        ),
        (4096, 4, 256, 2_408_448, 588)
    );
    assert_eq!(c, want);
}

/// The sizes that the checkpoint's own files hold: 439 tensors of 846,120,672 bytes in bf16.
#[test]
fn the_large_models_tensors_are_the_checkpoints() {
    let (_, v) = large();
    let all = tensors(&v.config);
    assert_eq!(all.len(), 439);
    assert_eq!(
        all.iter().map(|t| 2 * elements(&t.shape)).sum::<u64>(),
        846_120_672
    );
    let shape = |name: &str| all.iter().find(|t| t.name == name).map(|t| &t.shape[..]);
    assert_eq!(
        shape("vision_tower.vision_model.embeddings.patch_embedding.weight"),
        Some(&[1152, 3, 14, 14][..])
    );
    assert_eq!(
        shape("vision_tower.vision_model.encoder.layers.26.mlp.fc1.weight"),
        Some(&[4304, 1152][..])
    );
    assert_eq!(
        shape("multi_modal_projector.mm_input_projection_weight"),
        Some(&[1152, 5376][..])
    );
    let rows = v.weight_sources();
    assert_eq!(rows.len(), 439);
    assert!(rows
        .iter()
        .all(|r| r.dtype == "BF16" && r.codec.id == "coral/bf16"));
    assert_eq!(
        (v.leaf_codec().node, &v.leaf_codec().codec.id[..]),
        (v.picture, "coral/u8")
    );
}

#[test]
fn the_large_model_has_the_rows_of_its_config() {
    let (g, v) = large();
    let words = |id: &str| {
        g.ops
            .iter()
            .filter(|r| r.id == id)
            .map(|r| &r.attributes[..])
            .collect::<Vec<_>>()
    };
    assert_eq!(words(vision_ops::AFFINE), [[2_408_448, 2, 255, 255, 0]]);
    assert_eq!(
        words(vision_ops::SWAP_AXES),
        [
            [1, 3, 64, 12_544],
            [64, 42, 64, 14],
            [16, 4, 16, 4608],
            [1, 1152, 5376, 1]
        ]
    );
    assert_eq!(
        words(vision_ops::LAYER_NORM),
        [[4096, 1152, 1, 1_000_000, 0]]
    );
    assert_eq!(words(ops::ATTENTION), [[4096, 16, 16, 72, 0, 0, 0, 0]]);
    assert_eq!(words(vision_ops::GELU_TANH), [[4096 * 4304, 0]]);
    assert_eq!(words(vision_ops::MEAN_ROWS), [[256, 16, 1152, 0]]);
    assert_eq!(words(RMS_NORM_PLUS_ONE), [[256, 1152, 1, 1_000_000, 0]]);
    assert_eq!(
        words(ops::MATMUL),
        [
            [4096, 1152, 588, 0],
            [4096, 1152, 1152, 0],
            [4096, 4304, 1152, 0],
            [4096, 1152, 4304, 0],
            [256, 5376, 1152, 0]
        ]
    );
    // 440 leaves; 3 and 4 nodes to the patches with their positions, 24 a layer, the last norm and
    // 5 to the rows.
    assert_eq!(g.nodes.len(), 440 + 7 + 27 * 24 + 6);
    assert_eq!(g.nodes[v.rows.0 as usize].len, 256 * 5376);
}

/// The refusal for the published settings with `from` replaced by `to`.
fn refusal(from: &str, to: &str) -> ModelError {
    assert_eq!(LARGE.matches(from).count(), 1, "{from}");
    VisionConfig::read(&mut reader(&LARGE.replace(from, to))).expect_err(to)
}

#[test]
fn a_setting_that_the_graph_does_not_compute_is_refused_by_name() {
    let int = |key: &str, n: i64| ModelError::Unsupported(key.into(), ConfigValue::Int(n));
    let text =
        |key: &str, s: &str| ModelError::Unsupported(key.into(), ConfigValue::Text(s.into()));
    assert_eq!(
        refusal(
            "\"hidden_act\": \"gelu_pytorch_tanh\"",
            "\"hidden_act\": \"gelu\""
        ),
        text("vision_config.hidden_act", "gelu")
    );
    assert_eq!(
        refusal("siglip_vision_model", "clip_vision_model"),
        text("vision_config.model_type", "clip_vision_model")
    );
    assert_eq!(
        refusal("\"vision_use_head\": false", "\"vision_use_head\": true"),
        ModelError::Unsupported(
            "vision_config.vision_use_head".into(),
            ConfigValue::Bool(true)
        )
    );
    // 15 is not a square, a side of 5 does not divide 64 patches, 13 does not divide 896, and 7
    // heads do not divide 1,152.
    assert_eq!(
        refusal(
            "\"mm_tokens_per_image\": 256",
            "\"mm_tokens_per_image\": 15"
        ),
        int("mm_tokens_per_image", 15)
    );
    assert_eq!(
        refusal(
            "\"mm_tokens_per_image\": 256",
            "\"mm_tokens_per_image\": 25"
        ),
        int("mm_tokens_per_image", 25)
    );
    assert_eq!(
        refusal("\"patch_size\": 14", "\"patch_size\": 13"),
        int("vision_config.patch_size", 13)
    );
    assert_eq!(
        refusal("\"num_attention_heads\": 16", "\"num_attention_heads\": 7"),
        int("vision_config.num_attention_heads", 7)
    );
    assert_eq!(
        refusal("\"patch_size\": 14", "\"patch_size\": 0"),
        int("vision_config.patch_size", 0)
    );
    assert_eq!(
        refusal("\"mm_tokens_per_image\": 256,", ""),
        ModelError::Missing("mm_tokens_per_image".into())
    );
}
