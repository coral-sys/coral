use super::*;
use coral_plan_schema::config::reference_of;

pub(crate) fn reader(text: &str) -> ConfigReader {
    coral_plan_schema::read_config::read_config(text.as_bytes()).expect("config.json")
}

/// The 8B graph, for other modules' tests.
pub(crate) fn eight_b() -> Model {
    Model::new(Config::read(&mut reader(EIGHT_B)).expect("config")).expect("graph")
}

/// The text of the 8B config, for tests that cut it down.
pub(crate) fn eight_b_text() -> String {
    EIGHT_B.to_string()
}

/// Llama 3.1 8B's settings, word for word as in `std/models/configs/llama31_8b.config.json`: a file
/// of ours with the published settings that Coral reads, not Meta's `config.json`.
const EIGHT_B: &str = r#"{"model_type":"llama","hidden_act":"silu","num_hidden_layers":32,"hidden_size":4096,"intermediate_size":14336,"num_attention_heads":32,"num_key_value_heads":8,"vocab_size":128256,"max_position_embeddings":131072,"rms_norm_eps":1e-05,"rope_theta":500000.0,"rope_scaling":{"factor":8.0,"low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":8192,"rope_type":"llama3"},"attention_bias":false,"mlp_bias":false,"tie_word_embeddings":false,"eos_token_id":128001,"torch_dtype":"bfloat16"}"#;

#[test]
fn the_8b_config_is_read_whole() {
    let c = Config::read(&mut reader(EIGHT_B)).expect("config");
    assert_eq!(
        c,
        Config {
            layers: 32,
            hidden: 4096,
            ffn_dim: 14336,
            heads: 32,
            kv_heads: 8,
            vocab: 128256,
            eps: (1, 100_000),
            theta: 500_000,
            scaling: Some((8, 1, 4, 8192)),
            max_context_tokens: 131_072,
            format: 0,
            tied_embeddings: false,
            eos: vec![128001],
        }
    );
    let r = reference_of(&Llama31, &mut reader(EIGHT_B)).expect("graph");
    assert_eq!(r.data.graph.nodes.len(), r.data.graph.lens.len());
    assert_eq!(r.data.ops.len(), r.data.graph.kinds.len());
    assert_eq!(r.data.decode.len(), 1);
    assert_eq!(
        (
            r.data.decode[0].id.as_str(),
            r.data.decode[0].attributes.len()
        ),
        (ops::SAMPLE_ONE, 17)
    );
    // The output link word names the node the emit stage emits; the input node is the token leaf.
    assert_eq!(
        r.data.graph.stages[STAGE_EMIT as usize].outputs,
        vec![r.data.decode[0].attributes[8]]
    );
    assert_eq!(r.data.decode[0].attributes[16], 128_256);
    // A frontend reads the vocabulary back from them, and from no other number of words.
    assert_eq!(Model::vocab_of(&r.data.decode[0].attributes), Some(128_256));
    assert_eq!(Model::vocab_of(&r.data.decode[0].attributes[1..]), None);
    assert_eq!(Model::vocab_of(&[0; 17]), None, "a vocabulary of no token");
    // The fill stage computes all but the logits, the sample and the settings leaf, and emits
    // nothing; the load stage holds the 292 weight leaves (291 tensors and the rotary table), which
    // no other stage instantiates.
    let (emit, fill, load) = (
        &r.data.graph.stages[STAGE_EMIT as usize],
        &r.data.graph.stages[STAGE_FILL as usize],
        &r.data.graph.stages[STAGE_LOAD as usize],
    );
    assert!(fill.outputs.is_empty() && load.outputs.is_empty());
    assert_eq!(load.nodes.len(), 292);
    assert_eq!(emit.nodes.len() + 292, r.data.graph.nodes.len());
    assert_eq!(fill.nodes.len() + 3 + 292, r.data.graph.nodes.len());
    // A weight is read on the load edge through the window 1..2.
    let head = &r.data.graph.nodes[r.data.decode[0].attributes[8] as usize - 1];
    assert_eq!(
        (head.inputs[1].edge, head.inputs[1].lo, head.inputs[1].hi),
        (1, 1, Some(2))
    );
}

/// A checkpoint's own file has more keys, which say nothing of the graph: with them, their values
/// made up here, the model is the same.
#[test]
fn what_else_a_checkpoints_file_says_changes_nothing() {
    let more = r#"{"architectures":["LlamaForCausalLM"],"attention_dropout":0.0,"pretraining_tp":1,"initializer_range":0.5,"transformers_version":"0.0.0","use_cache":false,"bos_token_id":7,"#;
    let whole = EIGHT_B.replacen('{', more, 1);
    let read = |text: &str| Config::read(&mut reader(text)).expect("config");
    assert_eq!(read(&whole), read(EIGHT_B));
    reference_of(&Llama31, &mut reader(&whole)).expect("every key is read");
}

#[test]
fn an_unread_or_unsupported_key_is_refused() {
    let extra = EIGHT_B.replacen('{', "{\"sliding_window\":4096,", 1);
    assert_eq!(
        reference_of(&Llama31, &mut reader(&extra)).err(),
        Some(ModelError::Unread(vec!["sliding_window".into()]))
    );
    let gelu = EIGHT_B.replace("\"silu\"", "\"gelu\"");
    assert_eq!(
        reference_of(&Llama31, &mut reader(&gelu)).err(),
        Some(ModelError::Unsupported(
            "hidden_act".into(),
            ConfigValue::Text("gelu".into())
        ))
    );
    let yarn = EIGHT_B.replace("\"llama3\"", "\"yarn\"");
    assert!(
        matches!(reference_of(&Llama31, &mut reader(&yarn)), Err(ModelError::Unsupported(k, _)) if k == "rope_scaling.rope_type")
    );
    let bias = EIGHT_B.replace("\"attention_bias\":false", "\"attention_bias\":true");
    assert!(reference_of(&Llama31, &mut reader(&bias)).is_err());
}

#[test]
fn the_8b_graph_has_every_node_once() {
    let m = Model::new(Config::read(&mut reader(EIGHT_B)).expect("config")).expect("graph");
    let g = &m.graph;
    // The checkpoint's 291 tensors and the rotary table.
    assert_eq!(m.weights.len(), 1 + 32 * 9 + 2 + 1);
    // 3 inputs, 292 leaves, lookup, the table row, cos, sin, 15 a layer, final norm, head, sample.
    assert_eq!(g.nodes.len(), 3 + 292 + 4 + 32 * 15 + 3);
    assert_eq!(g.computed().len(), 4 + 32 * 15 + 3);
    assert_eq!(g.kind(m.sample), Kind::Discrete);
    // Only the rotated k and the v of each layer are read by later steps.
    let mut kept: Vec<NodeIxWire> = m
        .layers
        .iter()
        .flat_map(|l| [l.rotated[1], l.qkv[2]])
        .collect();
    kept.sort_by_key(|n| n.0);
    assert_eq!(g.nodes_read_over_steps(), kept);
    // 15 compute rows: q and o share one matmul row, gate and up another; two lookups and two
    // repeat-slices.
    assert_eq!(
        g.ops.iter().filter(|r| r.kind == Kind::Continuous).count(),
        15
    );
    let (cos, sin) = (
        &g.nodes[m.angles[0].0 as usize],
        &g.nodes[m.angles[1].0 as usize],
    );
    assert_eq!(
        (
            g.ops[cos.op].attributes.clone(),
            g.ops[sin.op].attributes.clone()
        ),
        (vec![128, 0, 64, 2], vec![128, 64, 64, 2])
    );
    let row = &g.nodes[cos.inputs[0].0 .0 as usize];
    assert_eq!(
        (row.inputs[0].0, g.ops[row.op].attributes.clone()),
        (m.position, vec![1, 131_072, 128])
    );
    assert_eq!(g.lens()[m.logits.0 as usize], 128256);
    let c = &m.config;
    let w: u64 = tensors(c)
        .iter()
        .filter(|t| !t.name.starts_with("rope."))
        .map(|t| elements(&t.shape))
        .sum();
    assert_eq!(w, 8_030_261_248);
    let names = tensors(c);
    // k and v of a layer have one size but their own names; o is square, so only its shape says it
    // is [out, in].
    assert_eq!(names[3].shape, vec![1024, 4096]);
    assert_eq!(names[9].shape, vec![4096, 14336]);
    let rows = m.weight_sources();
    assert_eq!(rows.len(), m.weights.len());
    assert_eq!(
        (
            rows[3].node,
            rows[3].tensors[0].name.as_str(),
            rows[3].tensors[0].shape.clone()
        ),
        (m.weights[3], names[3].name.as_str(), vec![1024, 4096])
    );
    assert_eq!(
        (rows[3].dtype.as_str(), rows[3].codec.id.as_str()),
        ("BF16", "coral/bf16")
    );
}

/// A tied two-layer f32 model with Llama's keys.
pub(crate) fn tiny() -> Model {
    Model::new(Config::read(&mut reader(&tiny_config())).expect("config")).expect("graph")
}

fn tiny_config() -> String {
    EIGHT_B
        .replace("\"hidden_size\":4096", "\"hidden_size\":16")
        .replace("\"intermediate_size\":14336", "\"intermediate_size\":24")
        .replace("\"num_attention_heads\":32", "\"num_attention_heads\":2")
        .replace("\"num_hidden_layers\":32", "\"num_hidden_layers\":2")
        .replace("\"num_key_value_heads\":8", "\"num_key_value_heads\":1")
        .replace("\"vocab_size\":128256", "\"vocab_size\":32")
        .replace(
            "\"tie_word_embeddings\":false",
            "\"tie_word_embeddings\":true",
        )
        .replace("\"bfloat16\"", "\"float32\"")
}

#[test]
fn a_tied_tiny_config_reads_the_table_twice() {
    let m = tiny();
    assert_eq!(m.weights.len(), 1 + 2 * 9 + 1 + 1);
    let head = &m.graph.nodes[m.logits.0 as usize];
    assert_eq!(head.inputs[1].0, m.weights[0]);
    assert_eq!(m.graph.ops[head.op].attributes, vec![1, 32, 16, 1]);
}
