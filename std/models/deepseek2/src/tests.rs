//! Tests that the configuration is read whole, that each setting of the larger models is refused by
//! its name, and that the graph has the expected nodes.
use crate::config::{Angles, DeepSeekConfig, Yarn};
use crate::graph::{
    own, tensors, DeepSeek, DeepSeekByTable, DeepSeekLayer, DeepSeekModel, FeedForward, LeafTensors,
};
use coral_plan_schema::config::{reference_of, ConfigReader, ConfigValue, ModelError};
use coral_plan_schema::graph::Kind;
use coral_plan_schema::rope::{check_yarn_frequencies, yarn_frequencies, TableError};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::model::CheckpointTensorWire;
use coral_plan_schema::token_step::{
    elements, ops, MadeTable, PromptForm, StoreWire, TokenFamily, SETTINGS_WORDS, STAGE_EMIT,
    STAGE_FILL, STAGE_LOAD,
};

pub(crate) fn reader(text: &str) -> ConfigReader {
    coral_plan_schema::read_config::read_config(text.as_bytes()).expect("config.json")
}

/// The published settings of DeepSeek-V2-Lite that Coral reads (`std/models/configs/README.md`).
pub(crate) const LITE: &str = include_str!("../../configs/deepseek_v2_lite.config.json");

/// Every tensor that the graph reads, with its shape: the lists of the leaves, one after another.
pub(crate) fn each_tensor(c: &DeepSeekConfig) -> Vec<(String, Vec<u64>)> {
    let named = |leaf: LeafTensors| {
        leaf.names
            .into_iter()
            .map(move |name| (name, leaf.shape.clone()))
    };
    tensors(c).into_iter().flat_map(named).collect()
}

fn read(text: &str) -> Result<DeepSeekConfig, ModelError> {
    DeepSeekConfig::read(&mut reader(text))
}

#[test]
fn the_config_of_v2_lite_is_read_whole() {
    let c = read(LITE).expect("config");
    let want = DeepSeekConfig {
        layers: 27,
        dense_layers: 1,
        hidden: 2048,
        ffn_dim: 10_944,
        heads: 16,
        nope_dim: 128,
        rope_dim: 64,
        latent_dim: 512,
        value_dim: 128,
        experts: 64,
        experts_per_token: 6,
        expert_ffn: 1408,
        shared_experts: 2,
        expert_factor: (1, 1),
        vocab: 102_400,
        eps: (1, 1_000_000),
        theta: 10_000,
        // 0.1 * 0.707 * ln(40) + 1 in 64-bit floats, 1.2608037774058554.
        yarn: Yarn {
            factor: 40,
            fast: 32,
            slow: 1,
            original: 4096,
            score_scale: (1_419_538_855_528_081, 1 << 50),
        },
        max_context_tokens: 163_840,
        format: 0,
        eos: vec![100_001],
        angles: Angles::Computed,
    };
    assert_eq!(c, want);
    assert_eq!(c.yarn_words(), vec![64, 10_000, 40, 32, 1, 4096, 1]);
    let file = yarn_frequencies(&c.yarn_words()).expect("frequencies");
    assert!(check_yarn_frequencies(&c.yarn_words(), &file).is_ok());
    assert_eq!(file.entries.len(), 32);
}

/// Each row: what is replaced in the config, by what, and the key that the refusal names. The first
/// rows are the settings of DeepSeek-V2 (236B) and of V3.
#[test]
fn what_the_graph_does_not_compute_is_refused_by_name() {
    let swaps = [
        (
            "\"q_lora_rank\":null",
            "\"q_lora_rank\":1536",
            "q_lora_rank",
        ),
        (
            "\"topk_method\":\"greedy\"",
            "\"topk_method\":\"group_limited_greedy\"",
            "topk_method",
        ),
        (
            "\"topk_method\":\"greedy\"",
            "\"topk_method\":\"noaux_tc\"",
            "topk_method",
        ),
        ("\"n_group\":1", "\"n_group\":8", "n_group"),
        ("\"topk_group\":1", "\"topk_group\":4", "topk_group"),
        (
            "\"scoring_func\":\"softmax\"",
            "\"scoring_func\":\"sigmoid\"",
            "scoring_func",
        ),
        (
            "\"norm_topk_prob\":false",
            "\"norm_topk_prob\":true",
            "norm_topk_prob",
        ),
        ("\"deepseek_v2\"", "\"deepseek_v3\"", "model_type"),
        (
            "DeepseekV2ForCausalLM\"]",
            "DeepseekV3ForCausalLM\"]",
            "architectures",
        ),
        ("\"mscale\":0.707", "\"mscale\":1.0", "rope_scaling.mscale"),
        (
            "\"type\":\"yarn\"",
            "\"type\":\"linear\"",
            "rope_scaling.type",
        ),
        ("\"beta_slow\":1", "\"beta_slow\":32", "rope_scaling"),
        ("\"factor\":40", "\"factor\":0", "rope_scaling"),
        ("\"rope_theta\":10000", "\"rope_theta\":0", "rope_theta"),
        ("\"rope_theta\":10000", "\"rope_theta\":1", "rope_theta"),
        (
            "\"qk_rope_head_dim\":64",
            "\"qk_rope_head_dim\":63",
            "qk_rope_head_dim",
        ),
        (
            "\"qk_rope_head_dim\":64",
            "\"qk_rope_head_dim\":0",
            "qk_rope_head_dim",
        ),
        (
            "\"qk_nope_head_dim\":128",
            "\"qk_nope_head_dim\":0",
            "qk_nope_head_dim",
        ),
        (
            "\"original_max_position_embeddings\":4096",
            "\"original_max_position_embeddings\":0",
            "rope_scaling.original_max_position_embeddings",
        ),
        (
            "\"rms_norm_eps\":1e-06",
            "\"rms_norm_eps\":0.0",
            "rms_norm_eps",
        ),
        (
            "\"routed_scaling_factor\":1.0",
            "\"routed_scaling_factor\":0.0",
            "routed_scaling_factor",
        ),
        (
            "\"beta_fast\":32,\"beta_slow\":1",
            "\"beta_fast\":4000,\"beta_slow\":3000",
            "rope_scaling",
        ),
        (
            "\"moe_layer_freq\":1",
            "\"moe_layer_freq\":2",
            "moe_layer_freq",
        ),
        (
            "\"num_key_value_heads\":16",
            "\"num_key_value_heads\":8",
            "num_key_value_heads",
        ),
        (
            "\"num_experts_per_tok\":6",
            "\"num_experts_per_tok\":65",
            "num_experts_per_tok",
        ),
        (
            "\"first_k_dense_replace\":1",
            "\"first_k_dense_replace\":28",
            "first_k_dense_replace",
        ),
        (
            "\"n_shared_experts\":2",
            "\"n_shared_experts\":0",
            "n_shared_experts",
        ),
        (
            "\"attention_bias\":false",
            "\"attention_bias\":true",
            "attention_bias",
        ),
        (
            "\"tie_word_embeddings\":false",
            "\"tie_word_embeddings\":true",
            "tie_word_embeddings",
        ),
        ("\"silu\"", "\"gelu\"", "hidden_act"),
        ("\"bfloat16\"", "\"float16\"", "torch_dtype"),
    ];
    for (old, new, key) in swaps {
        assert!(LITE.contains(old), "{old}");
        match read(&LITE.replacen(old, new, 1)) {
            Err(ModelError::Unsupported(k, _)) => assert_eq!(k, key, "{new}"),
            other => panic!("{new}: {other:?}"),
        }
    }
    let whole = "\"rope_scaling\":{\"beta_fast\":32,\"beta_slow\":1,\"factor\":40,\"mscale\":0.707,\"mscale_all_dim\":0.707,\"original_max_position_embeddings\":4096,\"type\":\"yarn\"}";
    let none = LITE.replacen(whole, "\"rope_scaling\":null", 1);
    assert!(
        matches!(read(&none), Err(ModelError::Unsupported(k, ConfigValue::Null)) if k == "rope_scaling")
    );
}

/// A checkpoint's own file has more keys, which say nothing of the graph: with them, their values
/// made up here, the model is the same.
#[test]
fn what_else_a_checkpoints_file_says_changes_nothing() {
    let more = r#"{"auto_map":{"AutoConfig":"a","AutoModel":"b","AutoModelForCausalLM":"c"},"attention_dropout":0.0,"pretraining_tp":1,"aux_loss_alpha":0.5,"seq_aux":false,"initializer_range":0.5,"transformers_version":"0.0.0","use_cache":false,"bos_token_id":7,"#;
    let whole = LITE.replacen('{', more, 1);
    assert_eq!(read(&whole), read(LITE));
    reference_of(&DeepSeek, &mut reader(&whole)).expect("every key is read");
}

/// A key that V3 adds is refused because nothing reads it, and a missing key is refused instead of
/// taking a default.
#[test]
fn a_key_more_or_less_is_refused() {
    for (key, value) in [
        ("num_nextn_predict_layers", "1"),
        ("quantization_config", "{\"quant_method\":\"fp8\"}"),
        ("ep_size", "1"),
    ] {
        let more = LITE.replacen('{', &format!("{{\"{key}\":{value},"), 1);
        let unread = reference_of(&DeepSeek, &mut reader(&more)).err();
        assert!(
            matches!(&unread, Some(ModelError::Unread(k)) if k.len() == 1 && k[0].starts_with(key)),
            "{unread:?}"
        );
    }
    for (line, key) in [
        ("\"q_lora_rank\":null,", "q_lora_rank"),
        ("\"mscale_all_dim\":0.707,", "rope_scaling.mscale_all_dim"),
        ("\"mscale\":0.707,", "rope_scaling.mscale"),
        ("\"topk_method\":\"greedy\",", "topk_method"),
        ("\"norm_topk_prob\":false,", "norm_topk_prob"),
        ("\"routed_scaling_factor\":1.0,", "routed_scaling_factor"),
    ] {
        assert!(LITE.contains(line), "{line}");
        assert_eq!(
            read(&LITE.replacen(line, "", 1)),
            Err(ModelError::Missing(key.into()))
        );
    }
}

#[test]
fn the_graph_of_v2_lite_has_every_node_once() {
    let m = DeepSeekModel::new(read(LITE).expect("config")).expect("graph");
    let (g, c) = (&m.graph, &m.config);
    let names = each_tensor(c);
    // The checkpoint's index has 5,291 tensors; the frequencies are added to them. In 26 layers,
    // 192 experts' tensors form two weights.
    assert_eq!((names.len(), m.weights.len()), (5291 + 1, LEAVES));
    assert_eq!(LEAVES, 5291 + 1 - 26 * (192 - 2));
    let checkpoint = names
        .iter()
        .filter(|(name, _)| name != crate::graph::FREQUENCIES);
    let count: u64 = checkpoint.map(|(_, shape)| elements(shape)).sum();
    assert_eq!(count, 15_706_484_224);
    let held: u64 = m.weights.iter().map(|n| g.nodes[n.0 as usize].len).sum();
    assert_eq!(held, count + 32, "the leaves hold every number once");
    // Token, position and settings; the leaves; the embedding; 20 nodes a layer without its
    // feed-forward part, 4 more in the dense layer, 15 more in one with experts; the last norm, the
    // head and the sample.
    assert_eq!(g.nodes.len(), 3 + LEAVES + 1 + 27 * 20 + 4 + 26 * 15 + 3);
    // Only the latent and the rotated key part of each layer are read by later steps.
    let mut kept: Vec<_> = m
        .layers
        .iter()
        .flat_map(|l| [l.latent, l.key_rope])
        .collect();
    kept.sort_by_key(|n| n.0);
    assert_eq!(g.nodes_read_over_steps(), kept);
    let words = |n: NodeIxWire| {
        let op = &g.ops[g.nodes[n.0 as usize].op];
        (op.id.as_str(), op.attributes.clone())
    };
    let l = &m.layers[1];
    let gain = 1_419_538_855_528_081;
    assert_eq!(
        words(l.attention),
        (
            own::ATTEND_LATENT,
            vec![1, 16, 128, 64, 512, 128, gain, 1 << 50, 0]
        )
    );
    assert_eq!(words(l.query_rope), (own::ROTATE_PAIRS, vec![1, 16, 64, 0]));
    assert_eq!(words(l.key_rope), (own::ROTATE_PAIRS, vec![1, 1, 64, 0]));
    assert!(matches!(m.layers[0].feed_forward, FeedForward::Dense(_)));
    let FeedForward::Experts(x) = l.feed_forward else {
        panic!("layer 1 has no experts")
    };
    assert_eq!(words(x.taken), (own::EXPERT_CHOICE, vec![64, 6, 0, 1, 1]));
    assert_eq!(g.kind(x.taken), Kind::Discrete);
    assert_eq!(
        words(x.weights),
        (own::EXPERT_WEIGHTS, vec![64, 6, 0, 0, 1, 1, 1])
    );
    // The operations between the choice and the sum are next to each other, in the order in which a
    // kernel for all of them takes them.
    let [gates, ups] = x.gate_and_up_weights;
    let routed = [
        gates,
        ups,
        x.routed.gate,
        x.routed.up,
        x.routed.act,
        x.routed.down,
        x.sum,
    ];
    assert_eq!(routed.map(|n| n.0 - x.weights.0), [1, 2, 3, 4, 5, 6, 7]);
    let (both, one) = (2816 * 2048, 1408 * 2048);
    assert_eq!(words(gates), (own::SLICE, vec![64, both, 0, one]));
    assert_eq!(words(ups), (own::SLICE, vec![64, both, one, one]));
    assert_eq!(
        words(x.routed.gate),
        (own::EXPERT_PRODUCT, vec![64, 6, 2048, 1408, 0, 0, 64, 1, 0])
    );
    assert_eq!(words(x.routed.up), words(x.routed.gate));
    assert_eq!(words(x.routed.act), (own::GATED_SILU, vec![8448, 0]));
    assert_eq!(
        words(x.routed.down),
        (own::EXPERT_PRODUCT, vec![64, 6, 1408, 2048, 1, 0, 64, 1, 0])
    );
    assert_eq!(words(x.sum), (own::EXPERT_SUM, vec![6, 2048, 0]));
    let read = |n: NodeIxWire, i: usize| g.nodes[n.0 as usize].inputs[i].0;
    assert_eq!(
        (read(x.routed.gate, 2), read(x.routed.up, 2), read(gates, 0)),
        (gates, ups, read(ups, 0))
    );
    let len = |n: NodeIxWire| g.nodes[n.0 as usize].len;
    assert_eq!(
        (len(read(gates, 0)), len(read(x.routed.down, 2))),
        (64 * both, 64 * 2048 * 1408)
    );
}

/// A layer up to its attention, node by node in the order in which the kernels for one H100 take
/// them: the norm; the two products; the latent cut off and normalized; the angles, the query
/// rotated and joined, and the key rotated, all of which one kernel does; the query's two parts and
/// the attention, which another does.
#[test]
fn a_layer_s_nodes_stand_as_its_kernels_take_them() {
    let m = DeepSeekModel::new(read(LITE).expect("config")).expect("graph");
    let want: [(&str, &[u64]); 16] = [
        (ops::RMS_NORM, &[1, 2048, 1, 1_000_000, 0]),
        (ops::MATMUL, &[1, 3072, 2048, 0]),
        (ops::MATMUL, &[1, 576, 2048, 0]),
        (own::SLICE, &[1, 576, 0, 512]),
        (ops::RMS_NORM, &[1, 512, 1, 1_000_000, 0]),
        (own::TURN_COS, &[1, 32, 1]),
        (own::TURN_SIN, &[1, 32, 1]),
        (own::SLICE, &[16, 192, 0, 128]),
        (own::SLICE, &[16, 192, 128, 64]),
        (own::ROTATE_PAIRS, &[1, 16, 64, 0]),
        (own::CONCAT, &[16, 128, 64]),
        (own::SLICE, &[1, 576, 512, 64]),
        (own::ROTATE_PAIRS, &[1, 1, 64, 0]),
        (own::SLICE, &[16, 192, 0, 128]),
        (own::SLICE, &[16, 192, 128, 64]),
        (
            own::ATTEND_LATENT,
            &[1, 16, 128, 64, 512, 128, 1_419_538_855_528_081, 1 << 50, 0],
        ),
    ];
    for l in &m.layers {
        let nodes = &m.graph.nodes[l.norm_in.0 as usize..=l.attention.0 as usize];
        let held: Vec<_> = nodes
            .iter()
            .map(|n| &m.graph.ops[n.op])
            .map(|r| (&r.id[..], &r.attributes[..]))
            .collect();
        assert_eq!(held, want);
        let read: Vec<NodeIxWire> = nodes[5].inputs.iter().map(|(s, _)| *s).collect();
        assert_eq!(
            read,
            [m.step.position, *m.weights.last().expect("the frequencies")]
        );
    }
}

/// The leaves of the published model: the embedding, the last norm, the head and the frequencies;
/// seven for a layer's attention and norms; three for the dense layer; the router, the two lists
/// and the shared experts' three in each of the 26 others.
const LEAVES: usize = 4 + 27 * 7 + 3 + 26 * 6;

/// **The order of the experts in the two lists**, written out from the authors'
/// `modeling_deepseek.py` and not made by the graph's own rows, since no check can tell two tensors
/// of one shape apart. `DeepseekV2MoE` has `self.experts = nn.ModuleList([DeepseekV2MLP(..) for i
/// in range(config.n_routed_experts)])` (553-560), whose entry `i` a checkpoint calls
/// `experts.{i}`, and gives it the tokens that chose number `i` (634-638). An expert is
/// `down_proj(act_fn(gate_proj(x)) * up_proj(x))` (389). The operator takes block `i` of a weight
/// for number `i`, and the graph takes the first half of each block for the gate. So the order is
/// expert 0 to 63, and in each the gate and then the up.
#[test]
fn the_experts_stand_in_the_authors_order() {
    let rows = DeepSeekModel::new(read(LITE).expect("config"))
        .expect("graph")
        .weight_sources();
    let lists: Vec<_> = rows.iter().filter(|row| row.tensors.len() > 1).collect();
    assert_eq!(lists.len(), 2 * 26);
    for (pair, layer) in lists.chunks_exact(2).zip(1..27) {
        let (mut gates_and_ups, mut downs) = (vec![], vec![]);
        for i in 0..64 {
            gates_and_ups.push(format!(
                "model.layers.{layer}.mlp.experts.{i}.gate_proj.weight"
            ));
            gates_and_ups.push(format!(
                "model.layers.{layer}.mlp.experts.{i}.up_proj.weight"
            ));
            downs.push(format!(
                "model.layers.{layer}.mlp.experts.{i}.down_proj.weight"
            ));
        }
        assert_eq!(
            pair[0].tensors,
            CheckpointTensorWire::alike(gates_and_ups, &[1408, 2048])
        );
        assert_eq!(
            pair[1].tensors,
            CheckpointTensorWire::alike(downs, &[2048, 1408])
        );
        assert!(pair
            .iter()
            .all(|row| (&row.dtype[..], &row.codec.id[..]) == ("BF16", "coral/bf16")));
    }
    // Names written by hand, at places where another order has another name: sorted as strings,
    // expert 10 comes right after expert 1.
    let [first, down] = [0, 1].map(|i| {
        lists[i]
            .tensors
            .iter()
            .map(|t| &t.name[..])
            .collect::<Vec<_>>()
    });
    for (list, at, name) in [
        (&first, 0, "model.layers.1.mlp.experts.0.gate_proj.weight"),
        (&first, 1, "model.layers.1.mlp.experts.0.up_proj.weight"),
        (&first, 2, "model.layers.1.mlp.experts.1.gate_proj.weight"),
        (&first, 5, "model.layers.1.mlp.experts.2.up_proj.weight"),
        (&first, 127, "model.layers.1.mlp.experts.63.up_proj.weight"),
        (&down, 2, "model.layers.1.mlp.experts.2.down_proj.weight"),
        (&down, 63, "model.layers.1.mlp.experts.63.down_proj.weight"),
    ] {
        assert_eq!(list[at], name);
    }
    let mut sorted = down.clone();
    sorted.sort();
    assert_eq!(sorted[2], "model.layers.1.mlp.experts.10.down_proj.weight");
}

/// The plan data: three stages, the weights in the last, and the frequencies as 32-bit floats
/// beside a bf16 checkpoint.
#[test]
fn the_reference_model_as_plan_data() {
    let r = reference_of(&DeepSeek, &mut reader(LITE)).expect("graph");
    let g = &r.data.graph;
    let stage = |s: u64| &g.stages[s as usize];
    assert_eq!((g.stages.len(), stage(STAGE_LOAD).nodes.len()), (3, LEAVES));
    assert_eq!(stage(STAGE_EMIT).nodes.len() + LEAVES, g.nodes.len());
    assert_eq!(
        stage(STAGE_FILL).nodes.len() + 3,
        stage(STAGE_EMIT).nodes.len()
    );
    assert_eq!(r.data.decode[0].attributes.last(), Some(&102_400));
    let (last, rest) = r.data.weights.split_last().expect("weights");
    assert_eq!(
        (
            last.tensors[0].name.as_str(),
            last.dtype.as_str(),
            last.codec.id.as_str()
        ),
        ("rope.inv_freq", "F32", "coral/f32")
    );
    assert_eq!(last.tensors[0].shape, vec![32]);
    assert!(rest
        .iter()
        .all(|w| w.dtype == "BF16" && w.codec.id == "coral/bf16"));
}

/// The lengths of a node's inputs and of its result, and the number format it stores, as the words
/// of its op give them. The walk of `reference.rs` reads the values but not all of the words.
/// `None`: the words do not have the op's form.
fn by_words(id: &str, w: &[u64]) -> Option<(Vec<u64>, u64, Option<u64>)> {
    Some(match (id, w) {
        (ops::LOOKUP, &[1, rows, width]) => (vec![1, rows * width], width, None),
        (ops::MATMUL, &[1, out, inn, f]) => (vec![inn, out * inn], out, Some(f)),
        (ops::RMS_NORM, &[1, width, _, _, f]) => (vec![width, width], width, Some(f)),
        (ops::ADD, &[n, 2, f]) | (own::GATED_SILU, &[n, f]) => (vec![n, n], n, Some(f)),
        (own::SLICE, &[rows, columns, first, count]) if first + count <= columns => {
            (vec![rows * columns], rows * count, None)
        }
        (own::CONCAT, &[rows, a, b]) => (vec![rows * a, rows * b], rows * (a + b), None),
        (own::ROTATE_PAIRS, &[1, heads, dim, f]) => {
            (vec![heads * dim, dim / 2, dim / 2], heads * dim, Some(f))
        }
        (ops::REPEAT_SLICE, &[row, from, half, 1]) if from + half <= row => (vec![row], half, None),
        (own::TURN_COS | own::TURN_SIN, &[1, half, f]) => (vec![1, half], half, Some(f)),
        (own::ATTEND_LATENT, &[1, h, nope, rope, latent, value, _, _, f]) => (
            vec![
                h * nope,
                h * rope,
                h * (nope + value) * latent,
                latent,
                rope,
            ],
            h * value,
            Some(f),
        ),
        (own::EXPERT_CHOICE, &[experts, chosen, 0, 1, 1]) => (vec![experts], chosen, None),
        (own::EXPERT_WEIGHTS, &[experts, chosen, 0, 0, _, _, f]) => {
            (vec![experts, chosen], chosen, Some(f))
        }
        (own::EXPERT_PRODUCT, &[experts, chosen, inn, out, a_row_each, 0, count, 1, f])
            if count == experts =>
        {
            let row = if a_row_each == 1 { chosen * inn } else { inn };
            (
                vec![row, chosen, experts * out * inn],
                chosen * out,
                Some(f),
            )
        }
        (own::EXPERT_SUM, &[chosen, width, f]) => (vec![chosen, chosen * width], width, Some(f)),
        (ops::SAMPLE, &[vocab]) => (vec![vocab, SETTINGS_WORDS, 1], 1, None),
        _ => return None,
    })
}

/// Every node of the published model, of the same model in 32-bit floats, and of the one with a
/// table of angles: its inputs and its
/// result have the lengths that its words give. It stores the model's format, except for the
/// router, the experts' weights, the cosines and the sines, which are 32-bit floats in both.
#[test]
fn the_words_of_every_node_fit_its_inputs() {
    for (text, format, table) in [
        (LITE.to_string(), 0, false),
        (LITE.replacen("bfloat16", "float32", 1), 1, false),
        (LITE.to_string(), 0, true),
    ] {
        let mut c = read(&text).expect("config");
        if table {
            c = c.by_table(131_072).expect("a table");
        }
        let m = DeepSeekModel::new(c).expect("graph");
        let g = &m.graph;
        let wide = |n: NodeIxWire| {
            let of = |l: &DeepSeekLayer| match l.feed_forward {
                FeedForward::Experts(x) => x.router == n || x.weights == n,
                FeedForward::Dense(_) => false,
            };
            m.layers.iter().any(|l| l.angles.contains(&n) || of(l))
        };
        for n in g.computed() {
            let node = &g.nodes[n.0 as usize];
            let op = &g.ops[node.op];
            let (inputs, len, stored) = by_words(&op.id, &op.attributes)
                .unwrap_or_else(|| panic!("{} {:?}", op.id, op.attributes));
            let held: Vec<u64> = node
                .inputs
                .iter()
                .map(|(s, _)| g.nodes[s.0 as usize].len)
                .collect();
            assert_eq!(
                (held, node.len),
                (inputs, len),
                "{} {:?}",
                op.id,
                op.attributes
            );
            if let Some(stored) = stored {
                assert_eq!(
                    stored,
                    if wide(n) { 1 } else { format },
                    "{} {:?}",
                    op.id,
                    op.attributes
                );
            }
        }
        // The sample reads the logits, then the request's settings, then the position.
        let read: Vec<NodeIxWire> = g.nodes[m.step.sample.0 as usize]
            .inputs
            .iter()
            .map(|(s, _)| *s)
            .collect();
        assert_eq!(read, vec![m.step.logits, m.step.settings, m.step.position]);
    }
}

/// What a server is told of the published model: 27 layers with pages, numbered in their order,
/// each of which keeps 512 numbers of the latent and 64 of the rotated key, in two bytes each. A
/// key that no part of the model reads is refused here too, also one inside `rope_scaling`.
#[test]
fn a_server_gets_the_pages_of_every_layer() {
    let m = DeepSeek.read(reader(LITE)).expect("a model");
    assert_eq!(
        (m.max_context_tokens, m.prompt),
        (163_840, PromptForm::Pieces)
    );
    assert_eq!(
        m.stores,
        [StoreWire {
            cells: None,
            steps_read: None,
            in_place: false
        }]
    );
    let bytes: Vec<_> = m.regions.iter().map(|r| (r.store, r.cell_bytes)).collect();
    assert_eq!(bytes, [(0, 1152); 27]);
    let kept = m.graph.nodes_read_over_steps();
    let layers: Vec<Option<u64>> = kept.iter().map(|n| m.region_of[n.0 as usize]).collect();
    assert_eq!(
        layers,
        (0..27).flat_map(|l| [Some(l); 2]).collect::<Vec<_>>()
    );
    let numbers: Vec<u64> = kept
        .iter()
        .map(|n| m.graph.nodes[n.0 as usize].len)
        .collect();
    assert_eq!(numbers, [512, 64].repeat(27));
    let outside = m.region_of.iter().filter(|l| l.is_none()).count();
    assert_eq!(
        outside,
        3 + LEAVES + 1 + 3,
        "the inputs, the weights, the embedding, and the last norm, the head and the choice"
    );
    assert!(m.graph.carried().is_empty());
    let wide = DeepSeek
        .read(reader(&LITE.replacen("bfloat16", "float32", 1)))
        .expect("a model");
    assert!(wide.regions.iter().all(|r| r.cell_bytes == 2304));
    let more = LITE.replacen("\"beta_fast\"", "\"attention_factor\":1.0,\"beta_fast\"", 1);
    let unread = ModelError::Unread(vec!["rope_scaling.attention_factor".into()]);
    assert_eq!(DeepSeek.read(reader(&more)).err(), Some(unread));
    assert!(DeepSeek
        .tables(reader(&more))
        .is_err_and(|why| why.contains("Unread([\"rope_scaling.attention_factor\"])")));
}

/// The 32 frequencies of the published program, as the bits of 32-bit floats: `inv_freq` of
/// `DeepseekV2YarnRotaryEmbedding` in the authors' `modeling_deepseek.py`
/// (huggingface.co/deepseek-ai/DeepSeek-V2-Lite, revision 604d5664, SHA-256 7d8e5221..), the
/// unchanged class made with the settings of the published `config.json` by torch 2.14.0 on a CPU.
/// It computes them in 32-bit floats step by step, and its gain on the cosines is 1.0.
const AUTHORS: [u32; 32] = [
    0x3f800000, 0x3f3ff911, 0x3f0ff59a, 0x3ed7e89b, 0x3ea1e89b, 0x3e72d423, 0x3e361887,
    0x3e088d77, //
    0x3dcccccd, 0x3d99940d, 0x3d6655c2, 0x3d1fc5ba, 0x3cdc321b, 0x3c968dc3, 0x3c4bf283,
    0x3c088d77, //
    0x3bb43959, 0x3b697066, 0x3b136a16, 0x3ab3a2cd, 0x3a4f3e37, 0x39d99312, 0x393a7753,
    0x380bd471, //
    0x37d1b717, 0x379d43a3, 0x376bdcf0, 0x3730df51, 0x3704a2b3, 0x36c6ecdd, 0x36952c42, 0x365fba4f,
];

/// The indices of the entries of `held` that are more than one unit in the last place from the
/// authors'. All are positive, so their bits are ordered as the numbers are.
fn far_from_the_authors(held: &[u32]) -> Vec<usize> {
    assert_eq!(held.len(), AUTHORS.len());
    (0..held.len())
        .filter(|i| held[*i].abs_diff(AUTHORS[*i]) > 1)
        .collect()
}

/// The entries of a table, as the bits of 32-bit floats.
fn entries(t: &MadeTable) -> Vec<u32> {
    t.bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().expect("four bytes")))
        .collect()
}

/// **The table is the published program's**, and it has the name, the shape and the format of the
/// weight that the graph reads. Ours is each exact number rounded once; the authors' also carries
/// the roundings of the steps before, so the two may differ by a unit.
#[test]
fn the_table_is_the_published_program_s() {
    let tables = DeepSeek.tables(reader(LITE)).expect("the table");
    let [table] = &tables[..] else {
        panic!("{} tables", tables.len())
    };
    let rows = reference_of(&DeepSeek, &mut reader(LITE))
        .expect("a reference")
        .data
        .weights;
    let row = rows.last().expect("weights");
    assert_eq!(
        (table.name, table.dtype, &table.shape),
        (
            &row.tensors[0].name[..],
            &row.dtype[..],
            &row.tensors[0].shape
        )
    );
    assert_eq!(
        (table.name, table.dtype, &table.shape[..], table.bytes.len()),
        ("rope.inv_freq", "F32", &[32][..], 128)
    );
    assert_eq!(far_from_the_authors(&entries(table)), Vec::<usize>::new());
}

/// Frequencies stretched by the authors' formula, written out here, times `gain`: the stretch
/// begins at entry `none` and is complete at entry `whole`.
fn stretched(none: f64, whole: f64, gain: f64) -> Vec<u32> {
    let at = |i: u32| {
        let (f, share) = (
            10_000f64.powf(-f64::from(i) / 32.0),
            ((f64::from(i) - none) / (whole - none)).clamp(0.0, 1.0),
        );
        ((gain * ((1.0 - share) * f + share * f / 40.0)) as f32).to_bits()
    };
    (0..32).map(at).collect()
}

/// Control: each wrong table is seen at every entry where it differs, by the authors' numbers and,
/// at the first one, by the check that a made table goes through. The published range is from entry
/// 10 to entry 23. With the two betas exchanged the authors' formula has it from 22 down to 11, and
/// a `config.json` that says so is refused.
#[test]
fn a_wrong_table_is_seen_where_it_differs() {
    let words = read(LITE).expect("config").yarn_words();
    let mut held = yarn_frequencies(&words).expect("frequencies");
    assert_eq!(
        far_from_the_authors(&stretched(10.0, 23.0, 1.0)),
        Vec::<usize>::new()
    );
    let plain: Vec<u32> = (0..32)
        .map(|i| (10_000f64.powf(-f64::from(i) / 32.0) as f32).to_bits())
        .collect();
    for (what, wrong, differs) in [
        ("no stretch", plain, 11..32),
        ("the betas exchanged", stretched(22.0, 11.0, 1.0), 0..32),
        (
            "the gain of the scores in the table",
            stretched(10.0, 23.0, 1.260_803_777_405_855_4),
            0..32,
        ),
    ] {
        assert_eq!(
            far_from_the_authors(&wrong),
            differs.clone().collect::<Vec<_>>(),
            "{what}"
        );
        held.entries = wrong;
        let refused = check_yarn_frequencies(&words, &held);
        assert!(
            matches!(refused, Err(TableError::Entry { element, .. }) if element == differs.start),
            "{what}: {refused:?}"
        );
    }
    let exchanged = LITE.replacen(
        "\"beta_fast\":32,\"beta_slow\":1",
        "\"beta_fast\":1,\"beta_slow\":32",
        1,
    );
    assert_ne!(exchanged, LITE);
    assert!(DeepSeek
        .tables(reader(&exchanged))
        .is_err_and(|why| why.contains("rope_scaling")));
}

/// What each of several ranks has whole: of each layer the product that gives the latent with its
/// key, the two parts cut out of it, the norm and the turn, and nothing of the queries.
#[test]
fn a_rank_has_the_latents_and_the_turned_keys_whole() {
    let m = DeepSeekModel::new(read(LITE).expect("config")).expect("graph");
    let whole = crate::ranks::whole_latents(&m.graph);
    let first = |n: NodeIxWire| m.graph.nodes[n.0 as usize].inputs[0].0;
    let of = |l: &DeepSeekLayer| {
        [
            l.latent_and_key,
            first(l.latent),
            l.latent,
            first(l.key_rope),
            l.key_rope,
        ]
    };
    let mut want: Vec<_> = m.layers.iter().flat_map(of).collect();
    want.sort_unstable();
    assert_eq!(whole, want);
    assert_eq!(whole.len(), 5 * 27);
}

/// Where the pages of latents are dealt to the ranks, no rank has a part of the attention or of
/// what it is made of: beside the latents and the turned keys the product of the queries, their
/// parts, the turn and the attention itself. The products of its outputs are not among them: they
/// are a word of their own.
#[test]
fn no_rank_has_a_part_of_the_attention_over_dealt_pages() {
    let m = DeepSeekModel::new(read(LITE).expect("config")).expect("graph");
    let whole = crate::ranks::whole_attention(&m.graph);
    let latents = crate::ranks::whole_latents(&m.graph);
    assert!(latents.iter().all(|n| whole.contains(n)));
    let id = |n: &NodeIxWire| m.graph.ops[m.graph.nodes[n.0 as usize].op].id.as_str();
    let products = whole.iter().filter(|n| id(n) == ops::MATMUL).count();
    assert_eq!(products, 2 * 27);
    let attentions = whole.iter().filter(|n| id(n) == own::ATTEND_LATENT);
    assert_eq!(attentions.count(), 27);
    let outputs = crate::ranks::output_products(&m.graph);
    assert_eq!(outputs, m.layers.iter().map(|l| l.o).collect::<Vec<_>>());
    assert!(outputs.iter().all(|n| !whole.contains(n)));
}

/// **The form with a table differs from the other in its angles alone.** Three nodes in front of
/// the layers, the row and its two halves, take the place of two in each layer, and the table that
/// of the frequencies; every other node has the same operator over the same nodes. Its texts are no
/// longer than the table, and the table is made with the name, the shape and the format of that
/// leaf.
#[test]
fn a_table_changes_the_angles_alone() {
    let own = DeepSeekModel::new(read(LITE).expect("config")).expect("graph");
    let c = read(LITE)
        .expect("config")
        .by_table(131_072)
        .expect("a table");
    let m = DeepSeekModel::new(c.clone()).expect("graph");
    assert_eq!(c.max_context_tokens, 131_072);
    assert_eq!(m.graph.nodes.len(), own.graph.nodes.len() - 2 * 27 + 3);
    let angles = m.layers[0].angles;
    assert!(m.layers.iter().all(|l| l.angles == angles));
    // Where each node of the one graph stands in the other.
    let mut there = std::collections::BTreeMap::new();
    let (mut a, mut b) = (0, 0);
    while a < own.graph.nodes.len() {
        let at = NodeIxWire(a as u64);
        if let Some(i) = own
            .layers
            .iter()
            .find_map(|l| l.angles.iter().position(|n| *n == at))
        {
            there.insert(at, angles[i]);
            a += 1;
            continue;
        }
        if NodeIxWire(b as u64) == NodeIxWire(angles[0].0 - 1) {
            b += 3;
        }
        there.insert(at, NodeIxWire(b as u64));
        let (x, y) = (&own.graph.nodes[a], &m.graph.nodes[b]);
        let (p, q) = (&own.graph.ops[x.op], &m.graph.ops[y.op]);
        if at == own.weights[LEAVES - 1] {
            assert_eq!((x.len, y.len), (32, 131_072 * 64));
        } else {
            assert_eq!((&p.id, &p.attributes, x.len), (&q.id, &q.attributes, y.len));
        }
        let read: Vec<_> = x.inputs.iter().map(|(n, r)| (there[n], *r)).collect();
        assert_eq!(read, y.inputs, "node {a}");
        (a, b) = (a + 1, b + 1);
    }
    assert_eq!(b, m.graph.nodes.len());
    let family = DeepSeekByTable { positions: 131_072 };
    let served = family.read(reader(LITE)).expect("a model");
    assert_eq!(served.max_context_tokens, 131_072);
    let row = served.reference.data.weights.last().expect("weights");
    let tables = family.tables(reader(LITE)).expect("the table");
    let [table] = &tables[..] else {
        panic!("{} tables", tables.len())
    };
    assert_eq!(
        (table.name, table.dtype, &table.shape[..], table.bytes.len()),
        ("rope.cos_sin", "F32", &[131_072, 64][..], 33_554_432)
    );
    assert_eq!(
        (table.name, table.dtype, &table.shape),
        (
            &row.tensors[0].name[..],
            &row.dtype[..],
            &row.tensors[0].shape
        )
    );
    for rows in [0, 163_841] {
        let refused = Err(ModelError::Unsupported(
            "max_position_embeddings".into(),
            ConfigValue::Int(rows),
        ));
        assert_eq!(read(LITE).expect("config").by_table(rows as u64), refused);
    }
    assert_eq!(Angles::Table { positions: 131_072 }, c.angles);
}
