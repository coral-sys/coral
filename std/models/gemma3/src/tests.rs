//! What is read of a `config.json`, what is refused, and the graph's rows for the published sizes.
use crate::config::{Gemma3Config, Sight};
use crate::graph::{gemma_ops, tensors, Gemma3Model, Gemma3Window, WHOLE_ANGLES, WINDOW_ANGLES};
use coral_plan_schema::graph::Reach;
use coral_plan_schema::config::{reference_of, ConfigReader, ConfigValue, ModelError};
use coral_plan_schema::read_config::read_config;
use coral_plan_schema::token_step::{
    elements, ops, PromptForm, TokenFamily, STAGE_EMIT, STAGE_FILL, STAGE_LOAD,
};

/// The published settings of Gemma 3 27B that Coral reads (`std/models/configs/README.md`).
const LARGE: &str = include_str!("../../configs/gemma3_27b.config.json");

/// Settings written here for a model of text alone, with the sizes of the one with 1 billion
/// weights.
const SMALL: &str = r#"{"model_type":"gemma3_text","hidden_activation":"gelu_pytorch_tanh","num_hidden_layers":26,"sliding_window_pattern":6,"sliding_window":512,"hidden_size":1152,"intermediate_size":6912,"num_attention_heads":4,"num_key_value_heads":1,"head_dim":256,"query_pre_attn_scalar":256,"vocab_size":262144,"max_position_embeddings":32768,"rms_norm_eps":1e-06,"rope_theta":1000000,"rope_local_base_freq":10000,"rope_scaling":null,"attention_bias":false,"attn_logit_softcapping":null,"final_logit_softcapping":null,"eos_token_id":106,"use_cache":true,"torch_dtype":"bfloat16"}"#;

fn reader(text: &str) -> ConfigReader {
    read_config(text.as_bytes()).expect("a config.json")
}

fn model(text: &str) -> Gemma3Model {
    Gemma3Model::new(Gemma3Config::read(&mut reader(text)).expect("a configuration"))
        .expect("a graph")
}

/// The words of each row of op `id`, in the order the graph names them.
fn words<'a>(m: &'a Gemma3Model, id: &str) -> Vec<&'a [u64]> {
    m.graph
        .ops
        .iter()
        .filter(|r| r.id == id)
        .map(|r| &r.attributes[..])
        .collect()
}

#[test]
fn the_large_config_is_read_whole() {
    let c = Gemma3Config::read(&mut reader(LARGE)).expect("a configuration");
    let want = Gemma3Config {
        prefix: "language_model.",
        layers: 62,
        hidden: 5376,
        ffn_dim: 21504,
        heads: 32,
        kv_heads: 16,
        head_dim: 128,
        query_pre_attn_scalar: 168,
        vocab: 262_208,
        eps: (1, 1_000_000),
        theta: 1_000_000,
        rope_scaling_factor: Some(8),
        window_theta: 10_000,
        window: 1024,
        full_attention_interval: 6,
        max_context_tokens: 131_072,
        format: 0,
        eos: vec![106],
    };
    assert_eq!(c, want);
    assert!(
        reference_of(&Gemma3Window, &mut reader(LARGE)).is_ok(),
        "a key is left unread"
    );
}

#[test]
fn the_large_model_has_the_rows_of_its_config() {
    let m = model(LARGE);
    // The published numbers: 73.5 for the root of 5,376, 168 under the root of the scores, and ten
    // layers that attend to every position.
    assert_eq!(words(&m, gemma_ops::SCALE), [[5376, 147, 2, 0]]);
    assert_eq!(
        words(&m, gemma_ops::ATTENTION_SCALED),
        [
            [1, 32, 16, 128, 2, 1024, 0, 0, 168],
            [1, 32, 16, 128, 1, 0, 0, 0, 168]
        ]
    );
    assert_eq!(words(&m, ops::ATTENTION), [[0; 0]; 0]);
    assert_eq!(
        words(&m, gemma_ops::RMS_NORM_PLUS_ONE),
        [
            [1, 5376, 1, 1_000_000, 0],
            [32, 128, 1, 1_000_000, 0],
            [16, 128, 1, 1_000_000, 0]
        ]
    );
    let whole: Vec<u64> = (0..62)
        .filter(|l| m.config.sight(*l) == Sight::Whole)
        .collect();
    assert_eq!(whole, [5, 11, 17, 23, 29, 35, 41, 47, 53, 59]);
    assert_eq!(
        m.config.rope_attributes(Sight::Window),
        [131_072, 128, 10_000, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        m.config.rope_attributes(Sight::Whole),
        [131_072, 128, 1_000_000, 1, 8, 1, 2, 1, 0]
    );
}

#[test]
fn a_small_model_uses_plain_attention_and_its_own_scale() {
    let m = model(SMALL);
    assert_eq!(words(&m, gemma_ops::SCALE), [[1152, 34, 1, 0]]);
    assert_eq!(
        words(&m, ops::ATTENTION),
        [[1, 4, 1, 256, 2, 512, 0, 0], [1, 4, 1, 256, 1, 0, 0, 0]]
    );
    assert_eq!(words(&m, gemma_ops::ATTENTION_SCALED), [[0; 0]; 0]);
    assert_eq!(
        m.config.rope_attributes(Sight::Whole)[2..8],
        [1_000_000, 0, 0, 0, 0, 0]
    );
    // The middle size: 50.5 for the root of 2,560.
    let mut c = m.config;
    c.hidden = 2560;
    assert_eq!(c.embed_scale(), (101, 2));
    // In 32 bits the root is rounded once.
    c.format = 1;
    let (n, d) = c.embed_scale();
    assert_eq!((n as f64 / d as f64) as f32, 2560f32.sqrt());
}

/// The names and shapes that the published checkpoints have.
#[test]
fn the_tensors_are_the_checkpoints() {
    let named = |text: &str| -> Vec<(String, Vec<u64>)> {
        tensors(&Gemma3Config::read(&mut reader(text)).expect("a configuration"))
            .into_iter()
            .map(|t| (t.name, t.shape))
            .collect()
    };
    let small = named(SMALL);
    let want: [(&str, &[u64]); 14] = [
        ("model.embed_tokens.weight", &[262_144, 1152]),
        ("model.layers.0.input_layernorm.weight", &[1152]),
        ("model.layers.0.self_attn.q_proj.weight", &[1024, 1152]),
        ("model.layers.0.self_attn.k_proj.weight", &[256, 1152]),
        ("model.layers.0.self_attn.v_proj.weight", &[256, 1152]),
        ("model.layers.0.self_attn.q_norm.weight", &[256]),
        ("model.layers.0.self_attn.k_norm.weight", &[256]),
        ("model.layers.0.self_attn.o_proj.weight", &[1152, 1024]),
        ("model.layers.0.post_attention_layernorm.weight", &[1152]),
        ("model.layers.0.pre_feedforward_layernorm.weight", &[1152]),
        ("model.layers.0.mlp.gate_proj.weight", &[6912, 1152]),
        ("model.layers.0.mlp.up_proj.weight", &[6912, 1152]),
        ("model.layers.0.mlp.down_proj.weight", &[1152, 6912]),
        ("model.layers.0.post_feedforward_layernorm.weight", &[1152]),
    ];
    for ((name, shape), (n, s)) in small.iter().zip(want) {
        assert_eq!((&name[..], &shape[..]), (n, s));
    }
    // 340 tensors of the checkpoint, then the two tables.
    assert_eq!(small.len(), 342);
    assert_eq!(small[339], ("model.norm.weight".into(), vec![1152]));
    assert_eq!(small[340], (WINDOW_ANGLES.into(), vec![32_768, 256]));
    assert_eq!(small[341], (WHOLE_ANGLES.into(), vec![32_768, 256]));
    let large = named(LARGE);
    assert_eq!(large.len(), 1 + 13 * 62 + 1 + 2);
    assert_eq!(
        large[0],
        (
            "language_model.model.embed_tokens.weight".into(),
            vec![262_208, 5376]
        )
    );
    assert_eq!(
        large[2],
        (
            "language_model.model.layers.0.self_attn.q_proj.weight".into(),
            vec![4096, 5376]
        )
    );
}

#[test]
fn the_stages_and_rows_fit_the_graph() {
    let r = reference_of(&Gemma3Window, &mut reader(LARGE)).expect("a reference");
    let g = &r.data.graph;
    assert_eq!(
        (g.nodes.len(), r.data.ops.len()),
        (g.lens.len(), g.kinds.len())
    );
    let [emit, fill, load] = [STAGE_EMIT, STAGE_FILL, STAGE_LOAD].map(|s| &g.stages[s as usize]);
    assert_eq!(emit.outputs, [r.data.decode[0].attributes[8]]);
    assert_eq!(
        (emit.nodes.len(), fill.outputs.len()),
        (fill.nodes.len() + 3, 0)
    );
    assert_eq!(load.nodes.len(), r.data.weights.len());
    for w in &r.data.weights {
        assert_eq!(
            g.lens[w.node.0 as usize],
            elements(&w.tensors[0].shape),
            "{:?}",
            w.tensors
        );
    }
}

/// `text` with `from`, which must be there once, changed to `to`.
fn changed(text: &str, from: &str, to: &str) -> String {
    assert_eq!(text.matches(from).count(), 1, "{from}");
    text.replace(from, to)
}

fn refusal(text: &str) -> ModelError {
    reference_of(&Gemma3Window, &mut reader(text)).expect_err("a refusal")
}

#[test]
fn a_setting_the_graph_does_not_compute_is_refused_by_name() {
    let real = ConfigValue::Real;
    let int = ConfigValue::Int;
    let text = |s: &str| ConfigValue::Text(s.into());
    let cases = [
        (
            r#""hidden_activation":"gelu_pytorch_tanh""#,
            r#""hidden_activation":"gelu""#,
            "hidden_activation",
            text("gelu"),
        ),
        (
            "\"attn_logit_softcapping\":null",
            "\"attn_logit_softcapping\":50.0",
            "attn_logit_softcapping",
            real(50.0),
        ),
        (
            "\"final_logit_softcapping\":null",
            "\"final_logit_softcapping\":30.0",
            "final_logit_softcapping",
            real(30.0),
        ),
        (
            "\"attention_bias\":false",
            "\"attention_bias\":true",
            "attention_bias",
            ConfigValue::Bool(true),
        ),
        (
            "\"use_cache\":true",
            "\"tie_word_embeddings\":false",
            "tie_word_embeddings",
            ConfigValue::Bool(false),
        ),
        (
            "\"use_cache\":true",
            "\"use_bidirectional_attention\":true",
            "use_bidirectional_attention",
            ConfigValue::Bool(true),
        ),
        (
            "\"torch_dtype\":\"bfloat16\"",
            "\"torch_dtype\":\"float16\"",
            "torch_dtype",
            text("float16"),
        ),
        (
            "\"rope_scaling\":null",
            "\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":8.0}",
            "rope_scaling.rope_type",
            text("yarn"),
        ),
        (
            "\"rope_theta\":1000000",
            "\"rope_theta\":1000000.5",
            "rope_theta",
            real(1_000_000.5),
        ),
        (
            "\"query_pre_attn_scalar\":256",
            "\"query_pre_attn_scalar\":0",
            "query_pre_attn_scalar",
            int(0),
        ),
        (
            "\"num_key_value_heads\":1",
            "\"num_key_value_heads\":3",
            "num_key_value_heads",
            int(3),
        ),
        ("\"head_dim\":256", "\"head_dim\":255", "head_dim", int(255)),
        (
            "\"rope_theta\":1000000",
            "\"rope_theta\":0",
            "rope_theta",
            int(0),
        ),
        (
            "\"rope_local_base_freq\":10000",
            "\"rope_local_base_freq\":0",
            "rope_local_base_freq",
            int(0),
        ),
        (
            "\"rope_scaling\":null",
            "\"rope_scaling\":{\"rope_type\":\"linear\",\"factor\":0}",
            "rope_scaling.factor",
            int(0),
        ),
        (
            "\"hidden_size\":1152",
            "\"hidden_size\":1",
            "hidden_size",
            int(1),
        ),
        (
            "\"hidden_size\":1152",
            "\"hidden_size\":0",
            "hidden_size",
            int(0),
        ),
        // One kind of layer only: every layer attends to all positions, or none does.
        (
            "\"sliding_window_pattern\":6",
            "\"sliding_window_pattern\":1",
            "sliding_window_pattern",
            int(1),
        ),
        (
            "\"sliding_window_pattern\":6",
            "\"sliding_window_pattern\":27",
            "sliding_window_pattern",
            int(27),
        ),
        (
            "\"sliding_window\":512",
            "\"sliding_window\":0",
            "sliding_window",
            int(0),
        ),
    ];
    for (from, to, key, value) in cases {
        assert_eq!(
            refusal(&changed(SMALL, from, to)),
            ModelError::Unsupported(key.into(), value),
            "{to}"
        );
    }
    let unread = changed(
        SMALL,
        "\"use_cache\":true",
        "\"layer_types\":[\"full_attention\"]",
    );
    assert_eq!(
        refusal(&unread),
        ModelError::Unread(vec!["layer_types".into()])
    );
    let missing = changed(SMALL, "\"sliding_window\":512,", "");
    assert_eq!(
        refusal(&missing),
        ModelError::Missing("sliding_window".into())
    );
}

/// A checkpoint's own file has more keys, which say nothing of the graph: with them, their values
/// made up here, the model is the same.
#[test]
fn what_else_a_checkpoints_file_says_changes_nothing() {
    let outer = r#"{"architectures":["Gemma3ForConditionalGeneration"],"boi_token_index":1,"eoi_token_index":2,"image_token_index":3,"bos_token_id":4,"pad_token_id":5,"initializer_range":0.5,"transformers_version":"0.0.0","unsloth_fixed":false,"#;
    let inner = r#""text_config": {"attention_dropout":0.0,"cache_implementation":"none","initializer_range":0.5,"use_cache":false,"#;
    let whole = changed(LARGE, "\"text_config\": {", inner).replacen('{', outer, 1);
    let read = |text: &str| Gemma3Config::read(&mut reader(text)).expect("a configuration");
    assert_eq!(read(&whole), read(LARGE));
    reference_of(&Gemma3Window, &mut reader(&whole)).expect("every key is read");
}

#[test]
fn the_text_part_and_the_whole_name_one_format() {
    let mixed = changed(
        LARGE,
        "{\n  \"torch_dtype\": \"bfloat16\"",
        "{\n  \"torch_dtype\": \"float32\"",
    );
    assert_eq!(
        refusal(&mixed),
        ModelError::Unsupported("torch_dtype".into(), ConfigValue::Text("float32".into()))
    );
}

/// What a server gets for the large model: 62 layers with pages, numbered in their order, each of
/// which keeps 2,048 elements of keys and as many of values, two bytes each. **The layers with a
/// window have a store of their own**: 52 of the 62, all but every sixth, are in store 1, which
/// reads 1,024 steps back, and the other ten in store 0, which keeps all. A key that no part of the
/// model reads is refused here too.
#[test]
fn a_server_gets_the_pages_of_every_layer_and_a_store_for_the_window() {
    let m = Gemma3Window.read(reader(LARGE)).expect("a model");
    assert_eq!(
        (m.max_context_tokens, m.prompt),
        (131_072, PromptForm::Pieces)
    );
    let told: Vec<_> = m
        .stores
        .iter()
        .map(|s| (s.cells, s.steps_read, s.in_place))
        .collect();
    assert_eq!(told, [(None, None, false), (None, Some(1024), false)]);
    let lie: Vec<_> = m.regions.iter().map(|r| (r.store, r.cell_bytes)).collect();
    assert_eq!(
        lie,
        (1..=62)
            .map(|layer| (u64::from(layer % 6 != 0), 2 * 2048 * 2))
            .collect::<Vec<_>>()
    );
    assert_eq!(lie.iter().filter(|(store, _)| *store == 1).count(), 52);
    let layers: Vec<Option<u64>> = m
        .graph
        .nodes_read_over_steps()
        .iter()
        .map(|n| m.region_of[n.0 as usize])
        .collect();
    assert_eq!(
        layers,
        (0..62).flat_map(|l| [Some(l); 2]).collect::<Vec<_>>()
    );
    let outside = m.region_of.iter().filter(|l| l.is_none()).count();
    assert_eq!(
        outside,
        3 + 810 + 2 + 3,
        "the inputs, the weights, the embedding, and the last norm with the head and the choice"
    );
    let unread = changed(
        SMALL,
        "\"use_cache\":true",
        "\"layer_types\":[\"full_attention\"]",
    );
    assert_eq!(
        Gemma3Window.read(reader(&unread)).err(),
        Some(ModelError::Unread(vec!["layer_types".into()]))
    );
    assert_eq!(
        Gemma3Window.tables(reader(&unread)).err().as_deref(),
        Some(r#"config.json: Unread(["layer_types"])"#)
    );
}

/// **The attentions of the 52 layers with a window read the last 1,024 steps of their keys and
/// values, and the other ten read all steps**, each as its own words say. Nothing else reads an
/// older step.
#[test]
fn each_attention_reads_as_far_as_it_sees() {
    let m = model(LARGE);
    let mut read = vec![];
    for node in &m.graph.nodes {
        let kept: Vec<Reach> = node
            .inputs
            .iter()
            .map(|(_, reach)| *reach)
            .filter(|reach| *reach != Reach::Now)
            .collect();
        let op = &m.graph.ops[node.op];
        if op.id != gemma_ops::ATTENTION_SCALED {
            assert_eq!(kept, [], "{}", op.id);
            continue;
        }
        let reach = if op.attributes[4] == 2 {
            Reach::Last(op.attributes[5])
        } else {
            Reach::Prefix
        };
        assert_eq!(kept, [reach; 2], "the keys and the values");
        read.push(reach);
    }
    let want = |layer: u64| {
        if layer.is_multiple_of(6) {
            Reach::Prefix
        } else {
            Reach::Last(1024)
        }
    };
    assert_eq!(read, (1..=62).map(want).collect::<Vec<_>>());
}

/// **Each kind of layer gets its own table.** With one base for both and a factor of 8 for the
/// layers without a window, their angles at position 8 are those of the others at position 1, and
/// their angles at position 1 are not. The tables have the names, shapes and format of the weights
/// that the graph reads.
#[test]
fn the_two_tables_of_angles_are_not_swapped() {
    let one_base = changed(SMALL, "\"rope_theta\":1000000", "\"rope_theta\":10000");
    let factor = changed(
        &one_base,
        "\"rope_scaling\":null",
        "\"rope_scaling\":{\"rope_type\":\"linear\",\"factor\":8.0}",
    );
    let text = changed(
        &factor,
        "\"max_position_embeddings\":32768",
        "\"max_position_embeddings\":16",
    );
    let tables = Gemma3Window.tables(reader(&text)).expect("the tables");
    let [window, whole] = &tables[..] else {
        panic!("{} tables", tables.len())
    };
    let rows = reference_of(&Gemma3Window, &mut reader(&text))
        .expect("a reference")
        .data
        .weights;
    for (table, row) in tables.iter().zip(&rows[rows.len() - 2..]) {
        assert_eq!(
            (table.name, table.dtype, &table.shape),
            (
                &row.tensors[0].name[..],
                &row.dtype[..],
                &row.tensors[0].shape
            )
        );
        assert_eq!(table.bytes.len(), 16 * 256 * 2);
    }
    let place = |p: usize| p * 256 * 2..(p + 1) * 256 * 2;
    assert_eq!(whole.bytes[place(8)], window.bytes[place(1)]);
    assert_ne!(whole.bytes[place(1)], window.bytes[place(1)]);
}

/// **The token that starts an image is the one in the tokenizer's golden file**,
/// `tests/fixtures/text/gemma3/golden.json`, which the authors' tokenizer and vLLM's template
/// wrote. The file does not contain the other tokens.
#[test]
fn the_image_start_token_is_the_tokenizers() {
    let golden = include_str!("../../../../tests/fixtures/text/gemma3/golden.json");
    let marked = format!("\"image_marker\": \"{}\"", crate::pictures::IMAGE_START);
    let all = golden.matches("\"image_marker\":").count();
    assert!(
        all > 0 && golden.matches(&marked).count() == all,
        "{marked} is not the start token of all {all} chats"
    );
}
