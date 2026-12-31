//! The published configuration and checkpoint: what is read, which tensors, and what is refused by
//! name.
use crate::config::{Qwen36Config, LayerKind};
use crate::graph::{own_ops, tensors, StoredLeaf, MixerNodes, Qwen36Model};
use crate::reference::{config, fp8_config, with};
use crate::{Qwen36, Qwen36Fp8};
use coral_plan_schema::model::CheckpointTensorWire;
use coral_plan_schema::token_step::TokenFamily;
use coral_plan_schema::config::{model_for, reference_of, ConfigReader, ModelError, ModelSpec};
use coral_plan_schema::data::RegisteredSpecWire;
use coral_plan_schema::graph::ModelGraph;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::read_config::read_config;
use coral_plan_schema::token_step::{
    elements, ops, vocab_of, ROPE_TABLE, STAGE_EMIT, STAGE_FILL, STAGE_LOAD,
};
use std::collections::{BTreeMap, BTreeSet};

/// The published settings of Qwen3.6-35B-A3B that Coral reads (`std/models/configs/README.md`).
fn published() -> &'static str {
    include_str!("../../configs/qwen36_35b_a3b.config.json")
}

fn reader(text: &str) -> ConfigReader {
    read_config(text.as_bytes()).expect("config.json")
}

fn refused(changes: &[(&str, &str)]) -> Option<ModelError> {
    reference_of(&Qwen36, &mut reader(&with(published(), changes))).err()
}

#[test]
fn the_published_configuration_is_read_whole() {
    let c = Qwen36Config::read(&mut reader(published())).expect("config");
    let attends: Vec<usize> = (0..40)
        .filter(|l| c.layers[*l] == LayerKind::Attention)
        .collect();
    assert_eq!(
        (c.layers.len(), attends),
        (40, (0..10).map(|i| 4 * i + 3).collect())
    );
    assert_eq!(
        (
            c.hidden,
            c.vocab,
            c.eps,
            c.max_context_tokens,
            c.format,
            c.eos
        ),
        (2048, 248_320, (1, 1_000_000), 262_144, 0, 248_044)
    );
    let (a, r, e) = (&c.attention, &c.recurrent, &c.experts);
    assert_eq!(
        (a.heads, a.kv_heads, a.dim, a.turned, a.theta),
        (16, 2, 256, 64, 10_000_000)
    );
    assert_eq!(
        (
            r.heads,
            r.v_heads,
            r.key_dim,
            r.value_dim,
            r.taps,
            r.channels()
        ),
        (16, 32, 128, 128, 3, 8192)
    );
    assert_eq!(
        (e.count, e.chosen, e.inner, e.shared_inner),
        (256, 8, 512, 512)
    );
    assert_eq!(c.rope_attributes(), [1, 64, 10_000_000, 0, 0, 0, 0, 0, 0]);

    let found = model_for(&[&Qwen36], &mut reader(published())).map(|m| m.name());
    assert_eq!(found, Ok("Qwen3.6"));
    let r = reference_of(&Qwen36, &mut reader(published())).expect("the reference model");
    let (g, rule) = (&r.data.graph, &r.data.decode[0].attributes);
    assert_eq!(
        (g.nodes.len(), r.data.ops.len(), r.data.weights.len()),
        (g.lens.len(), g.kinds.len(), 694)
    );
    assert_eq!(vocab_of(rule), Some(248_320));
    assert_eq!(g.stages[STAGE_EMIT as usize].outputs, [rule[8]]);
    assert_eq!(
        (
            g.stages[STAGE_FILL as usize].outputs.len(),
            g.stages[STAGE_LOAD as usize].nodes.len()
        ),
        (0, 694)
    );
}

/// The tensors of the bf16 checkpoint, read from the headers of its published files: a recurrent
/// and an attention layer, and those outside the layers.
#[test]
fn the_tensors_are_the_published_checkpoint_s() {
    let outside: &[(&str, &[u64])] = &[
        ("lm_head.weight", &[248_320, 2048]),
        ("model.language_model.embed_tokens.weight", &[248_320, 2048]),
        ("model.language_model.norm.weight", &[2048]),
    ];
    let every: &[(&str, &[u64])] = &[
        ("input_layernorm.weight", &[2048]),
        ("mlp.experts.down_proj", &[256, 2048, 512]),
        ("mlp.experts.gate_up_proj", &[256, 1024, 2048]),
        ("mlp.gate.weight", &[256, 2048]),
        ("mlp.shared_expert.down_proj.weight", &[2048, 512]),
        ("mlp.shared_expert.gate_proj.weight", &[512, 2048]),
        ("mlp.shared_expert.up_proj.weight", &[512, 2048]),
        ("mlp.shared_expert_gate.weight", &[1, 2048]),
        ("post_attention_layernorm.weight", &[2048]),
    ];
    let recurrent: &[(&str, &[u64])] = &[
        ("linear_attn.A_log", &[32]),
        ("linear_attn.conv1d.weight", &[8192, 1, 4]),
        ("linear_attn.dt_bias", &[32]),
        ("linear_attn.in_proj_a.weight", &[32, 2048]),
        ("linear_attn.in_proj_b.weight", &[32, 2048]),
        ("linear_attn.in_proj_qkv.weight", &[8192, 2048]),
        ("linear_attn.in_proj_z.weight", &[4096, 2048]),
        ("linear_attn.norm.weight", &[128]),
        ("linear_attn.out_proj.weight", &[2048, 4096]),
    ];
    let attention: &[(&str, &[u64])] = &[
        ("self_attn.k_norm.weight", &[256]),
        ("self_attn.k_proj.weight", &[512, 2048]),
        ("self_attn.o_proj.weight", &[2048, 4096]),
        ("self_attn.q_norm.weight", &[256]),
        ("self_attn.q_proj.weight", &[8192, 2048]),
        ("self_attn.v_proj.weight", &[512, 2048]),
    ];
    let c = Qwen36Config::read(&mut reader(published())).expect("config");
    let mut want: Vec<(String, Vec<u64>)> = outside
        .iter()
        .map(|(n, s)| (n.to_string(), s.to_vec()))
        .collect();
    for l in 0..40 {
        let own = if l % 4 == 3 { attention } else { recurrent };
        let named =
            |(n, s): &(&str, &[u64])| (format!("model.language_model.layers.{l}.{n}"), s.to_vec());
        want.extend(every.iter().chain(own).map(named));
    }
    want.push((ROPE_TABLE.to_string(), vec![262_144, 64]));
    let one = |t: StoredLeaf| {
        let [t] = <[CheckpointTensorWire; 1]>::try_from(t.tensors).expect("one tensor a leaf");
        (t.name, t.shape)
    };
    assert!(tensors(&c).iter().all(|t| t.scales.is_none()));
    let mut have: Vec<(String, Vec<u64>)> = tensors(&c).into_iter().map(one).collect();
    have.sort();
    want.sort();
    assert_eq!(have, want);
}

/// The table is made from a configuration that is read whole, and a key that nothing reads is
/// refused by name.
#[test]
fn no_table_is_made_beside_a_key_that_nothing_reads() {
    let tables = |text: &str| Qwen36.tables(reader(text)).map(|t| t.len());
    assert_eq!(tables(published()), Ok(1));
    let more = with(
        published(),
        &[("{\"architectures\"", "{\"new_setting\":1,\"architectures\"")],
    );
    assert_eq!(
        tables(&more),
        Err("config.json: Unread([\"new_setting\"])".to_string())
    );
}

/// The chosen experts' weights and the shared expert's gate are 32-bit numbers in the 16-bit model
/// too. The scores that the weights are made from have the model's format, and so has the product
/// that the gate is multiplied into.
#[test]
fn the_experts_weights_and_the_shared_gate_are_f32() {
    let m = Qwen36Model::new(Qwen36Config::read(&mut reader(published())).expect("config"))
        .expect("graph");
    let format = |n: NodeIxWire| {
        m.graph.ops[m.graph.nodes[n.0 as usize].op]
            .attributes
            .last()
            .copied()
    };
    for l in &m.layers {
        assert_eq!(
            (format(l.experts.scores), format(l.experts.weights)),
            (Some(0), Some(1))
        );
        assert_eq!(
            (format(l.experts.shared_gate), format(l.experts.shared)),
            (Some(1), Some(0))
        );
    }
}

/// The operations between the choice of a layer's experts and the sum, side by side in the order in
/// which a kernel for all of them takes them. The gates and the ups are cut out of their one
/// weight, so each product is held to the largest of its own 512 numbers.
#[test]
fn the_experts_multiply_by_each_half_of_their_weight() {
    let m = Qwen36Model::new(Qwen36Config::read(&mut reader(published())).expect("config"))
        .expect("graph");
    let words = |n: NodeIxWire| {
        let op = &m.graph.ops[m.graph.nodes[n.0 as usize].op];
        (&op.id[..], &op.attributes[..])
    };
    let (both, one) = (1024 * 2048, 512 * 2048);
    for l in &m.layers {
        let (e, n) = (&l.experts, &l.experts.gated);
        let order = [
            n.weights[0],
            n.weights[1],
            n.gate,
            n.up,
            n.act,
            e.down,
            e.sum,
        ];
        assert_eq!(order.map(|n| n.0 - e.weights.0), [1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(
            words(n.weights[0]),
            (own_ops::SLICE, &[256, both, 0, one][..])
        );
        assert_eq!(
            words(n.weights[1]),
            (own_ops::SLICE, &[256, both, one, one][..])
        );
        assert_eq!(
            words(n.gate),
            (
                own_ops::EXPERT_PRODUCT,
                &[256, 8, 2048, 512, 0, 0, 256, 1, 0][..]
            )
        );
        assert_eq!(words(n.up), words(n.gate));
        assert_eq!(words(n.act), (own_ops::GATED_SILU, &[4096, 0][..]));
        assert_eq!(
            words(e.down),
            (
                own_ops::EXPERT_PRODUCT,
                &[256, 8, 512, 2048, 1, 0, 256, 1, 0][..]
            )
        );
        assert_eq!(words(e.sum), (own_ops::EXPERT_SUM, &[8, 2048, 0][..]));
    }
}

/// What outlives a step, and how much of it: the rows that a plan has to keep.
#[test]
fn the_kept_values_are_the_two_states_and_the_keys_and_values() {
    let m = Qwen36Model::new(Qwen36Config::read(&mut reader(published())).expect("config"))
        .expect("graph");
    let (mut carried, mut kept) = (vec![], vec![]);
    for l in &m.layers {
        match l.mixer {
            MixerNodes::Recurrent(r) => {
                carried.extend([(r.kept_inputs, 8192 * 3), (r.memory, 32 * 128 * 128)])
            }
            MixerNodes::Attention(a) => kept.extend([(a.kv[1], 512), (a.rotated[1], 512)]),
        }
    }
    let sizes = |nodes: Vec<_>| {
        nodes
            .into_iter()
            .map(|n: NodeIxWire| (n, m.graph.nodes[n.0 as usize].len))
            .collect()
    };
    let have: [Vec<_>; 2] = [
        sizes(m.graph.carried()),
        sizes(m.graph.nodes_read_over_steps()),
    ];
    assert_eq!(have, [carried, kept]);
    let weights: u64 = tensors(&m.config)
        .iter()
        .rev()
        .skip(1)
        .map(StoredLeaf::elements)
        .sum();
    println!(
        "{} nodes, {weights} numbers in the checkpoint's tensors",
        m.graph.nodes.len()
    );
}

/// The bytes that a plan keeps, region by region, from the published configuration: two key heads
/// of 256 numbers, keys and values, in 16 bits; the three older inputs of 8,192 channels in 16
/// bits; and a memory of 32 heads of 128 by 128 numbers in 32 bits. Every fourth layer attends.
#[test]
fn the_regions_are_ten_of_pages_and_sixty_of_states() {
    let m = Qwen36.read(reader(published())).expect("a model");
    let (pages, inputs, memory) = (
        (0, 2 * 2 * 256 * 2),
        (1, 3 * 8192 * 2),
        (1, 32 * 128 * 128 * 4),
    );
    let want: Vec<(u64, u64)> = (0..10)
        .flat_map(|_| [inputs, memory, inputs, memory, inputs, memory, pages])
        .collect();
    assert_eq!(
        m.regions
            .iter()
            .map(|r| (r.store, r.cell_bytes))
            .collect::<Vec<_>>(),
        want
    );
    let [paged, states] = m.stores[..] else {
        panic!("{:?}", m.stores)
    };
    assert_eq!(
        (paged.cells, paged.steps_read, paged.in_place),
        (None, None, false)
    );
    assert_eq!(
        (states.cells, states.steps_read, states.in_place),
        (Some(1), Some(1), true)
    );
    // A region holds what its bytes are counted for, and each node that reads a kept value names
    // the region it lies in.
    let bits = |n: NodeIxWire| {
        if m.graph.carried().contains(&n) && m.graph.nodes[n.0 as usize].len == 32 * 128 * 128 {
            4
        } else {
            2
        }
    };
    let mut held = vec![0; m.regions.len()];
    for n in m
        .graph
        .nodes_read_over_steps()
        .into_iter()
        .chain(m.graph.carried())
    {
        held[m.region_of[n.0 as usize].expect("a region") as usize] +=
            m.graph.nodes[n.0 as usize].len * bits(n);
    }
    assert_eq!(
        held,
        m.regions.iter().map(|r| r.cell_bytes).collect::<Vec<_>>()
    );
}

/// A checkpoint's own file has more keys, which say nothing of the graph: with them, their values
/// made up here, the model is the same.
#[test]
fn what_else_a_checkpoints_file_says_changes_nothing() {
    let read = |text: &str| Qwen36Config::read(&mut reader(text)).expect("config");
    let whole = with(
        published(),
        &[
            (
                "{\"architectures\"",
                r#"{"transformers_version":"0.0.0","image_token_id":1,"video_token_id":2,"vision_start_token_id":3,"vision_end_token_id":4,"vision_config":{"depth":1,"hidden_size":8,"model_type":"none"},"architectures""#,
            ),
            (
                "\"text_config\":{",
                r#""text_config":{"attention_dropout":0.0,"bos_token_id":5,"pad_token_id":null,"initializer_range":0.5,"output_router_logits":true,"router_aux_loss_coef":0.5,"use_cache":false,"#,
            ),
            (
                "\"rope_parameters\":{",
                r#""rope_parameters":{"mrope_interleaved":false,"mrope_section":[1,2,3],"#,
            ),
        ],
    );
    assert_eq!(read(&whole), read(published()));
    reference_of(&Qwen36, &mut reader(&whole)).expect("every key is read");
}

#[test]
fn a_setting_the_graph_does_not_have_is_refused_by_name() {
    let named = |e: Option<ModelError>| match e {
        Some(ModelError::Unsupported(k, _) | ModelError::Missing(k) | ModelError::WrongType(k)) => {
            k
        }
        Some(ModelError::Unread(k)) => k.join(" "),
        other => panic!("{other:?}"),
    };
    let first = |to: &str| [("{\"architectures\"", format!("{{{to}\"architectures\""))];
    let fp8 = first("\"quantization_config\":{\"quant_method\":\"fp8\",\"fmt\":\"e4m3\"},");
    assert_eq!(
        named(refused(&fp8.each_ref().map(|(a, b)| (*a, b.as_str())))),
        "quantization_config.quant_method"
    );
    let new = first("\"new_setting\":1,");
    assert_eq!(
        named(refused(&new.each_ref().map(|(a, b)| (*a, b.as_str())))),
        "new_setting"
    );
    for (from, to, key) in [
        (
            "\"attention_bias\":false",
            "\"attention_bias\":true",
            "text_config.attention_bias",
        ),
        (
            "\"attn_output_gate\":true",
            "\"attn_output_gate\":false",
            "text_config.attn_output_gate",
        ),
        (
            "\"linear_num_value_heads\":32",
            "\"linear_num_value_heads\":24",
            "text_config.linear_num_value_heads",
        ),
        (
            "\"num_key_value_heads\":2",
            "\"num_key_value_heads\":3",
            "text_config.num_key_value_heads",
        ),
        (
            "\"num_experts_per_tok\":8",
            "\"num_experts_per_tok\":257",
            "text_config.num_experts_per_tok",
        ),
        (
            "\"num_experts\":256",
            "\"num_experts\":0",
            "text_config.num_experts",
        ),
        (
            "\"num_hidden_layers\":40",
            "\"num_hidden_layers\":39",
            "text_config.num_hidden_layers",
        ),
        (
            "\"full_attention_interval\":4",
            "\"full_attention_interval\":5",
            "text_config.full_attention_interval",
        ),
        (
            "\"layer_types\":[\"linear_attention\"",
            "\"layer_types\":[\"sliding_attention\"",
            "text_config.layer_types",
        ),
        (
            "\"dtype\":\"bfloat16\"",
            "\"dtype\":\"float16\"",
            "text_config.dtype",
        ),
        (
            "\"rope_theta\":10000000",
            "\"rope_theta\":0",
            "text_config.rope_parameters.rope_theta",
        ),
        (
            "\"rms_norm_eps\":1e-06",
            "\"rms_norm_eps\":1e30",
            "text_config.rms_norm_eps",
        ),
        (
            "\"rope_type\":\"default\"",
            "\"rope_type\":\"yarn\"",
            "text_config.rope_parameters.rope_type",
        ),
        (
            "\"linear_conv_kernel_dim\":4",
            "\"linear_conv_kernel_dim\":1",
            "text_config.linear_conv_kernel_dim",
        ),
        (
            "\"num_experts\":256",
            "\"decoder_sparse_step\":2,\"num_experts\":256",
            "text_config.decoder_sparse_step",
        ),
        (
            "\"tie_word_embeddings\":false,\"text_config\"",
            "\"text_config\"",
            "tie_word_embeddings",
        ),
    ] {
        assert_eq!(named(refused(&[(from, to)])), key, "{from} as {to}");
    }
}

/// The published `config.json` of Qwen3.6-35B-A3B-FP8.
const PUBLISHED_FP8: &str = include_str!("../../configs/qwen36_35b_a3b_fp8.config.json");

fn fp8_graph(text: &str) -> Result<Qwen36Model, String> {
    let mut config = reader(text);
    let c = Qwen36Config::read(&mut config).map_err(|e| format!("{e:?}"))?;
    config.finish().map_err(|e| format!("{e:?}"))?;
    Qwen36Model::new(c)
}

/// The published FP8 checkpoint is the same model with the input of 13 kinds of product rounded,
/// and [`Qwen36`] refuses it at each of its three entry points.
#[test]
fn the_published_fp8_checkpoint_has_its_graph_and_is_not_the_16_bit_one() {
    let m = fp8_graph(PUBLISHED_FP8).expect("graph");
    let base = Qwen36Model::new(Qwen36Config::read(&mut reader(published())).expect("config"))
        .expect("graph");
    let q = m.config.fp8.clone().expect("an FP8 checkpoint");
    assert_eq!(
        (q.scale_block_shape, q.unconverted_modules.len()),
        ([128, 128], 648)
    );
    assert_eq!(
        Qwen36Config {
            fp8: None,
            ..m.config.clone()
        },
        base.config
    );

    // It is the graph of the bf16 checkpoint: a node that rounds stands for what it reads, a cut of
    // a stack for the weights of the bf16 graph that lie there, and every other node for the bf16
    // graph's next one, with the same words and inputs. Where the cut has one such weight, it
    // stands for it; where it has two, as the shared expert's gate and up, it is a stack again.
    let old: BTreeMap<String, NodeIxWire> = tensors(&base.config)
        .into_iter()
        .map(|t| t.tensors[0].name.clone())
        .zip(base.weights.iter().copied())
        .collect();
    // All gates and ups of a layer's experts are one tensor there, and all downs.
    let joined = |name: &str| match name.split_once(".experts.") {
        Some((mlp, one)) if one.ends_with("down_proj.weight") => format!("{mlp}.experts.down_proj"),
        Some((mlp, _)) => format!("{mlp}.experts.gate_up_proj"),
        None => name.to_string(),
    };
    let (mut stands_for, mut stacks) = (
        BTreeMap::new(),
        BTreeMap::<NodeIxWire, Vec<(NodeIxWire, u64)>>::new(),
    );
    for (n, leaf) in m.weights.iter().zip(tensors(&m.config)) {
        let mut parts: Vec<(NodeIxWire, u64)> = vec![];
        for t in &leaf.tensors {
            let (of, len) = (old[&joined(&t.name)], elements(&t.shape));
            match parts.last_mut() {
                Some((last, sum)) if *last == of => *sum += len,
                _ => parts.push((of, len)),
            }
        }
        match parts[..] {
            [(of, _)] => drop(stands_for.insert(*n, of)),
            _ => drop(stacks.insert(*n, parts)),
        }
    }
    assert_eq!(stacks.len(), 40 * 3);
    let is_weight = |g: &ModelGraph, op: usize| g.ops[op].id == ops::WEIGHT;
    let mut rest = (0..)
        .map(NodeIxWire)
        .zip(&base.graph.nodes)
        .filter(|(_, old)| !is_weight(&base.graph, old.op));
    let (mut rounds, mut cuts) = (0, 0);
    for (i, new) in m
        .graph
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, new)| !is_weight(&m.graph, new.op))
    {
        let (n, op) = (NodeIxWire(i as u64), &m.graph.ops[new.op]);
        let old = if op.id == own_ops::QUANT_FP8 {
            rounds += 1;
            stands_for[&new.inputs[0].0]
        } else if let Some(parts) = new.inputs.first().and_then(|(from, _)| stacks.get(from)) {
            cuts += 1;
            let whole = parts.iter().map(|p| p.1).sum::<u64>();
            assert_eq!(
                (&op.id[..], &op.attributes[..2]),
                (own_ops::SLICE, &[1, whole][..]),
                "{n:?}"
            );
            let (first, len) = (op.attributes[2], op.attributes[3]);
            let begins = |k: usize| parts[..k].iter().map(|p| p.1).sum::<u64>();
            let own: Vec<_> = (0..parts.len())
                .filter(|k| begins(*k) >= first && begins(k + 1) <= first + len)
                .collect();
            let own: Vec<(NodeIxWire, u64)> = own.into_iter().map(|k| parts[k]).collect();
            assert_eq!(
                (own.iter().map(|p| p.1).sum::<u64>(), new.len),
                (len, len),
                "{n:?} cuts through a tensor"
            );
            if own.len() > 1 {
                stacks.insert(n, own);
                continue;
            }
            own[0].0
        } else {
            let (old_n, old) = rest.next().expect("a node of the bf16 graph");
            // A node may read its own value of the step before.
            stands_for.insert(n, old_n);
            let inputs: Vec<_> = new
                .inputs
                .iter()
                .map(|(n, reach)| (stands_for[n], *reach))
                .collect();
            assert_eq!((&inputs, new.len), (&old.inputs, old.len), "{n:?}");
            assert_eq!(op, &base.graph.ops[old.op], "{n:?}");
            old_n
        };
        stands_for.insert(n, old);
    }
    assert!(rest.next().is_none());
    // Two cuts in 30 mixers and three in 10; in each layer the routed gates and ups, the shared two
    // and each of these; the routed downs and the shared one.
    assert_eq!((rounds, cuts), (5 * 40, 2 * 30 + 3 * 10 + 6 * 40));
    let mut words: Vec<Vec<u64>> = m
        .graph
        .ops
        .iter()
        .filter(|r| r.id == own_ops::QUANT_FP8)
        .map(|r| r.attributes.clone())
        .collect();
    words.sort();
    assert_eq!(
        words,
        [
            [1, 512, 128, 2],
            [1, 2048, 128, 0],
            [1, 4096, 128, 0],
            [8, 512, 128, 2]
        ]
    );

    let method = |e: ModelError| matches!(e, ModelError::Unsupported(k, _) if k == "quantization_config.quant_method");
    assert!(Qwen36
        .reference(&mut reader(PUBLISHED_FP8))
        .is_err_and(method));
    assert!(Qwen36.read(reader(PUBLISHED_FP8)).is_err_and(method));
    assert!(Qwen36
        .tables(reader(PUBLISHED_FP8))
        .is_err_and(|e| e.contains("quant_method")));
}

/// **[`Qwen36`] and [`Qwen36Fp8`] each take their own checkpoint alone.** The FP8 one has the
/// formats of the other and the two more that its plans store; the 16-bit one has neither of the
/// two. Planted: the 16-bit checkpoint for `Qwen36Fp8`, and a checkpoint quantized by another
/// method.
#[test]
fn the_fp8_value_takes_the_fp8_checkpoint_alone() {
    let ids = |specs: Vec<RegisteredSpecWire>| {
        specs
            .into_iter()
            .map(|r| (r.id, r.attributes))
            .collect::<Vec<_>>()
    };
    let plain = ids(Qwen36
        .reference(&mut reader(published()))
        .expect("16 bits")
        .codecs);
    let coded = ids(Qwen36Fp8
        .reference(&mut reader(PUBLISHED_FP8))
        .expect("8 bits")
        .codecs);
    assert_eq!(coded[..plain.len()], plain);
    let own = [("coral/fp8-e4m3-blk", vec![0]), ("coral/fp8-e4m3", vec![])]
        .map(|(id, words)| (id.to_string(), words));
    assert_eq!(coded[plain.len()..], own);
    assert!(
        Qwen36Fp8.read(reader(PUBLISHED_FP8)).is_ok()
            && Qwen36Fp8.tables(reader(PUBLISHED_FP8)).is_ok()
    );

    let missing = |e: ModelError| matches!(e, ModelError::Missing(k) if k == "quantization_config.quant_method");
    assert!(Qwen36Fp8
        .reference(&mut reader(published()))
        .is_err_and(missing));
    assert!(Qwen36Fp8.read(reader(published())).is_err_and(missing));
    assert!(Qwen36Fp8
        .tables(reader(published()))
        .is_err_and(|e| e.contains("quant_method")));
    let other = PUBLISHED_FP8.replacen("\"quant_method\":\"fp8\"", "\"quant_method\":\"gptq\"", 1);
    assert_ne!(other, PUBLISHED_FP8);
    assert!(Qwen36Fp8.read(reader(&other)).is_err());
}

/// The FP8 checkpoint's rows, against the dtypes in the headers of its published files: `F8_E4M3`
/// for codes and `BF16` for all others, the scales too. The format of a weight of codes says by its
/// word 2 that its scales are bf16. A scale covers the block of the checkpoint's `config.json`.
#[test]
fn the_fp8_rows_have_the_published_formats() {
    let m = fp8_graph(PUBLISHED_FP8).expect("graph");
    let (rows, all) = (m.weight_sources(), tensors(&m.config));
    // 694 tensors but for the experts' own lists, and 170 of them behind another: z of 30 layers, k
    // and v of 10, the shared expert's three of 40.
    assert_eq!((rows.len(), all.len()), (694 - 170, 694 - 170));
    for ((row, t), node) in rows.iter().zip(&all).zip(&m.weights) {
        assert_eq!((row.node, &row.tensors), (*node, &t.tensors));
        let format: (_, _, &[u64]) = if t.scales.is_some() {
            ("F8_E4M3", "coral/fp8-e4m3-blk", &[2])
        } else {
            ("BF16", "coral/bf16", &[])
        };
        assert_eq!(
            (&row.dtype[..], &row.codec.id[..], &row.codec.attributes[..]),
            format,
            "{}",
            t.tensors[0].name
        );
        let scales = row.scales.as_ref().map(|s| {
            assert_eq!(
                (s.dtype.as_str(), s.block_rows, s.block_cols),
                ("BF16", 128, 128)
            );
            s.tensors.clone()
        });
        assert_eq!(scales, t.scales, "{}", t.tensors[0].name);
    }
    assert_eq!(rows.iter().filter(|r| r.scales.is_some()).count(), 40 * 4);
}

/// The nodes of a layer's experts in the FP8 graph, side by side: the row rounded, right after its
/// norm, so that one kernel can give both; the choice and its weights; then the experts with the
/// rounding of their inner numbers and the sum; then the shared expert with its own. A kernel that
/// takes the experts after the choice finds no other node between, and all of them read the one
/// rounded row.
#[test]
fn the_fp8_experts_stand_side_by_side() {
    let m = fp8_graph(PUBLISHED_FP8).expect("graph");
    let id = |n: usize| &m.graph.ops[m.graph.nodes[n].op].id[..];
    let (product, slice, silu, round) = (
        own_ops::EXPERT_PRODUCT,
        own_ops::SLICE,
        own_ops::GATED_SILU,
        own_ops::QUANT_FP8,
    );
    let chosen = [ops::MATMUL, own_ops::EXPERT_CHOICE, own_ops::EXPERT_WEIGHTS];
    let experts = [
        slice,
        slice,
        slice,
        product,
        product,
        silu,
        round,
        slice,
        product,
        own_ops::EXPERT_SUM,
    ];
    let shared = [
        slice,
        slice,
        slice,
        ops::MATMUL,
        ops::MATMUL,
        silu,
        round,
        slice,
        ops::MATMUL,
        ops::MATMUL,
        own_ops::GATED_SIGMOID,
        ops::ADD,
    ];
    let want = [
        &[own_ops::RMS_NORM_PLUS_ONE, round][..],
        &chosen,
        &experts,
        &shared,
    ]
    .concat();
    for l in &m.layers {
        let nodes = l.norm_experts.0 as usize..=l.experts.out.0 as usize;
        assert_eq!(nodes.map(id).collect::<Vec<_>>(), want);
        let rounded = NodeIxWire(l.norm_experts.0 + 1);
        let readers = m
            .graph
            .nodes
            .iter()
            .filter(|n| n.inputs.first().is_some_and(|(from, _)| *from == rounded));
        assert_eq!(
            readers.count(),
            4,
            "gate and up of the routed experts and of the shared one"
        );
    }
}

/// **The stacks of the FP8 graph have the kernels' order**, at the published size: which tensors
/// one weight holds, one after another, the scales in the same order, and which product reads
/// which. A kernel finds its results and its experts by position: `qkv` then `z`; queries with
/// their gate, keys, values; the experts by their numbers, each its gate then its up, and the
/// shared one as number 256. All rows are whole blocks of 128.
#[test]
fn the_fp8_stacks_have_the_kernels_order() {
    let m = fp8_graph(PUBLISHED_FP8).expect("graph");
    let all = tensors(&m.config);
    let node = |n: NodeIxWire| {
        let node = &m.graph.nodes[n.0 as usize];
        let op = &m.graph.ops[node.op];
        (
            &op.id[..],
            &op.attributes[..],
            node.inputs
                .iter()
                .map(|(from, _)| *from)
                .collect::<Vec<_>>(),
        )
    };
    // The position in its weight of the matrix that a product multiplies by, through every cut, and
    // that weight's leaf.
    let place = |product: NodeIxWire| {
        let (mut n, mut first, len) = (
            *node(product).2.last().expect("a factor"),
            0,
            m.graph.nodes[node(product).2.last().expect("a factor").0 as usize].len,
        );
        while node(n).0 == own_ops::SLICE {
            assert_eq!(node(n).1[0], 1, "a cut of a run");
            first += node(n).1[2];
            n = node(n).2[0];
        }
        (
            &all[m.weights.iter().position(|w| *w == n).expect("a leaf")],
            first,
            len,
        )
    };
    // The tensor of `leaf` that begins at `first` and has `len` elements, and its scales.
    let tensor = |(leaf, first, len): (&StoredLeaf, u64, u64)| {
        let begins = |k: usize| {
            leaf.tensors[..k]
                .iter()
                .map(|t| elements(&t.shape))
                .sum::<u64>()
        };
        let k = (0..leaf.tensors.len())
            .find(|k| begins(*k) == first)
            .expect("a tensor begins there");
        assert_eq!(
            elements(&leaf.tensors[k].shape),
            len,
            "{}",
            leaf.tensors[k].name
        );
        (
            k,
            leaf.tensors[k].clone(),
            leaf.scales.as_ref().expect("scales")[k].clone(),
        )
    };
    for (l, layer) in m.layers.iter().enumerate() {
        let (e, shared) = (&layer.experts, |part: &str| {
            format!("mlp.shared_expert.{part}")
        });
        let mut want = match &layer.mixer {
            MixerNodes::Recurrent(n) => {
                vec![
                    (n.qkv, 0, "linear_attn.in_proj_qkv".to_string(), 8192),
                    (n.z, 1, "linear_attn.in_proj_z".into(), 4096),
                ]
            }
            MixerNodes::Attention(n) => vec![
                (n.q_gate, 0, "self_attn.q_proj".to_string(), 8192),
                (n.kv[0], 1, "self_attn.k_proj".into(), 512),
                (n.kv[1], 2, "self_attn.v_proj".into(), 512),
            ],
        };
        want.push((e.shared_gate_up[0], 512, shared("gate_proj"), 512));
        want.push((e.shared_gate_up[1], 513, shared("up_proj"), 512));
        want.push((e.shared_down, 256, shared("down_proj"), 2048));
        for (product, k, name, rows) in want {
            let cols = if name.ends_with("down_proj") {
                512
            } else {
                2048
            };
            let name = format!("model.language_model.layers.{l}.{name}.weight");
            let one = |name: String, shape: [u64; 2]| CheckpointTensorWire {
                name,
                shape: shape.to_vec(),
            };
            let scales = one(format!("{name}_scale_inv"), [rows / 128, cols / 128]);
            assert_eq!(tensor(place(product)), (k, one(name, [rows, cols]), scales));
            assert_eq!(node(product).1, [1, rows, cols, 0]);
        }
        // The routed experts' two parts begin with their weights and end where the shared one
        // begins.
        for (part, len) in [
            (node(e.gated.weights[0]).2[0], 512 * 512 * 2048),
            (*node(e.down).2.last().expect("a factor"), 256 * 2048 * 512),
        ] {
            let whole = m.graph.nodes[node(part).2[0].0 as usize].len;
            assert_eq!(node(part).1, [1, whole, 0, len]);
            assert_eq!(whole, len / 256 * 257);
        }
    }
}

/// **Every product is compared with the checkpoint's list, each once**, in the 16-bit graph and in
/// the FP8 one. The two weights of a layer's experts have one name on that list, so the comparison
/// alone would not notice if one of them were missing: the count does.
fn has_every_product(c: Qwen36Config) -> usize {
    let of = |kind| c.layers.iter().filter(|l| **l == kind).count();
    let (recurrent, attention, layers) = (
        of(LayerKind::Recurrent),
        of(LayerKind::Attention),
        c.layers.len(),
    );
    // A recurrent layer: queries, keys and values, the gate, the write gate, the decay, the output;
    // an attention layer: q, k, v and the output; each layer: the scores, the experts' gates and
    // ups, their downs, the shared expert's three and its gate; and the head.
    let products = 5 * recurrent + 4 * attention + 7 * layers + 1;
    // Not rounded: the write gate and the decay, the scores and the shared expert's gate, the head.
    let exact = 2 * recurrent + 2 * layers + 1;
    let rounded = if c.fp8.is_some() { products - exact } else { 0 };
    let (_, found) = Qwen36Model::with_products(c).expect("graph");
    let names: BTreeSet<&str> = found.iter().map(|(name, _)| &name[..]).collect();
    assert_eq!((found.len(), names.len()), (products, products));
    assert_eq!(
        found.iter().filter(|(_, rounded)| *rounded).count(),
        rounded
    );
    products
}

/// The published checkpoints with 471 products, the tiny models with 47.
#[test]
fn every_product_is_compared_with_the_checkpoints_list() {
    let read = |text: &str| Qwen36Config::read(&mut reader(text)).expect("config");
    let counts = [
        read(published()),
        read(PUBLISHED_FP8),
        config(),
        fp8_config(),
    ]
    .map(has_every_product);
    assert_eq!(counts, [471, 471, 47, 47]);
}

/// The tensors of the FP8 checkpoint but for its experts', read from the headers of its published
/// files (`layers-0`, `layers-3` and `outside`): the shapes, and for codes the shape of their
/// scales. The leaves with scales are the ones whose product reads a rounded row.
#[test]
fn the_fp8_tensors_are_the_published_checkpoint_s() {
    type Stored = (&'static str, &'static [u64], Option<[u64; 2]>);
    let every: &[Stored] = &[
        ("input_layernorm.weight", &[2048], None),
        ("mlp.gate.weight", &[256, 2048], None),
        (
            "mlp.shared_expert.down_proj.weight",
            &[2048, 512],
            Some([16, 4]),
        ),
        (
            "mlp.shared_expert.gate_proj.weight",
            &[512, 2048],
            Some([4, 16]),
        ),
        (
            "mlp.shared_expert.up_proj.weight",
            &[512, 2048],
            Some([4, 16]),
        ),
        ("mlp.shared_expert_gate.weight", &[1, 2048], None),
        ("post_attention_layernorm.weight", &[2048], None),
    ];
    let recurrent: &[Stored] = &[
        ("linear_attn.A_log", &[32], None),
        ("linear_attn.conv1d.weight", &[8192, 1, 4], None),
        ("linear_attn.dt_bias", &[32], None),
        ("linear_attn.in_proj_a.weight", &[32, 2048], None),
        ("linear_attn.in_proj_b.weight", &[32, 2048], None),
        (
            "linear_attn.in_proj_qkv.weight",
            &[8192, 2048],
            Some([64, 16]),
        ),
        (
            "linear_attn.in_proj_z.weight",
            &[4096, 2048],
            Some([32, 16]),
        ),
        ("linear_attn.norm.weight", &[128], None),
        ("linear_attn.out_proj.weight", &[2048, 4096], Some([16, 32])),
    ];
    let attention: &[Stored] = &[
        ("self_attn.k_norm.weight", &[256], None),
        ("self_attn.k_proj.weight", &[512, 2048], Some([4, 16])),
        ("self_attn.o_proj.weight", &[2048, 4096], Some([16, 32])),
        ("self_attn.q_norm.weight", &[256], None),
        ("self_attn.q_proj.weight", &[8192, 2048], Some([64, 16])),
        ("self_attn.v_proj.weight", &[512, 2048], Some([4, 16])),
    ];
    type Row = (String, Vec<u64>, Option<(String, Vec<u64>)>);
    let plain = |name: &str, shape: &[u64]| -> Row { (name.to_string(), shape.to_vec(), None) };
    let mut want: Vec<Row> = vec![
        plain("lm_head.weight", &[248_320, 2048]),
        plain("model.language_model.embed_tokens.weight", &[248_320, 2048]),
        plain("model.language_model.norm.weight", &[2048]),
        plain(ROPE_TABLE, &[262_144, 64]),
    ];
    for l in 0..40 {
        for (name, shape, scales) in
            every
                .iter()
                .chain(if l % 4 == 3 { attention } else { recurrent })
        {
            let name = format!("model.language_model.layers.{l}.{name}");
            let scales = scales.map(|s| (format!("{name}_scale_inv"), s.to_vec()));
            want.push((name, shape.to_vec(), scales));
        }
    }
    let m = fp8_graph(PUBLISHED_FP8).expect("graph");
    let all = tensors(&m.config);
    let each = |t: &StoredLeaf| -> Vec<Row> {
        let scales = |i: usize| {
            t.scales
                .as_ref()
                .map(|s| (s[i].name.clone(), s[i].shape.clone()))
        };
        t.tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), t.shape.clone(), scales(i)))
            .collect()
    };
    let mut have: Vec<Row> = all
        .iter()
        .flat_map(each)
        .filter(|t| !t.0.contains(".experts."))
        .collect();
    have.sort();
    want.sort();
    assert_eq!(have, want);

    let g = &m.graph;
    let rounds = |n: NodeIxWire| g.ops[g.nodes[n.0 as usize].op].id == own_ops::QUANT_FP8;
    let mut products = 0;
    for node in g
        .nodes
        .iter()
        .filter(|n| [ops::MATMUL, own_ops::EXPERT_PRODUCT].contains(&g.ops[n.op].id.as_str()))
    {
        // A cut of a weight is as its weight, and so is a cut of a cut.
        let mut weight = node.inputs.last().expect("a weight").0;
        while g.ops[g.nodes[weight.0 as usize].op].id == own_ops::SLICE {
            weight = g.nodes[weight.0 as usize].inputs[0].0;
        }
        let leaf = m.weights.iter().position(|w| *w == weight).expect("a leaf");
        assert_eq!(
            all[leaf].scales.is_some(),
            rounds(node.inputs[0].0),
            "{}",
            all[leaf].tensors[0].name
        );
        products += 1;
    }
    // The experts' gates and ups are two products of one weight.
    assert_eq!(products, 30 * 5 + 10 * 4 + 40 * 8 + 1);
}

/// **The order of the experts, name by name**, as the authors' code joins them (transformers
/// f49b28ca, `conversion_mapping.py` 1560-1574): `MergeModulelist(dim=0)` puts the experts' tensors
/// one after another in the order of their numbers (`dot_natural_key` in `core_model_loading.py`
/// 1557 sorts 2 before 10), then `Concatenate(dim=1)` the gate and the up of each side by side,
/// gate first; `down_proj` has the first step alone. The scales have the same order by a copy of
/// each of the two rules with `_scale_inv` at its names (`quantizers/base.py` 367-375). The names
/// are written out here and do not come from [`tensors`].
///
/// `Err`: the layer, the list, and the first position where it differs.
fn experts_in_the_authors_order(m: &Qwen36Model, all: &[StoredLeaf]) -> Result<(), String> {
    for (l, layer) in m.layers.iter().enumerate() {
        let name = |e: u32, part: &str, of: &str| {
            format!("model.language_model.layers.{l}.mlp.experts.{e}.{part}.{of}")
        };
        let (mut inside, mut inside_scales, mut down, mut down_scales) =
            (vec![], vec![], vec![], vec![]);
        for e in 0..256 {
            inside.push(name(e, "gate_proj", "weight"));
            inside.push(name(e, "up_proj", "weight"));
            inside_scales.push(name(e, "gate_proj", "weight_scale_inv"));
            inside_scales.push(name(e, "up_proj", "weight_scale_inv"));
            down.push(name(e, "down_proj", "weight"));
            down_scales.push(name(e, "down_proj", "weight_scale_inv"));
        }
        // The shared expert is no part of the authors' lists: the FP8 kernels take it as the one
        // after the last.
        let shared = |part: &str, of: &str| {
            format!("model.language_model.layers.{l}.mlp.shared_expert.{part}.{of}")
        };
        for part in ["gate_proj", "up_proj"] {
            inside.push(shared(part, "weight"));
            inside_scales.push(shared(part, "weight_scale_inv"));
        }
        down.push(shared("down_proj", "weight"));
        down_scales.push(shared("down_proj", "weight_scale_inv"));
        // The list of the leaf that the routed experts' part is cut from, so gate and up are not
        // the list of the down product.
        let read_by = |node: NodeIxWire, input: usize| {
            let part = m.graph.nodes[node.0 as usize].inputs[input].0;
            let weight = m.graph.nodes[part.0 as usize].inputs[0].0;
            &all[m.weights.iter().position(|w| *w == weight).expect("a leaf")]
        };
        for (what, leaf, shape, blocks, names, scales) in [
            (
                "gate and up",
                read_by(layer.experts.gated.weights[0], 0),
                [512, 2048],
                [4, 16],
                inside,
                inside_scales,
            ),
            (
                "down",
                read_by(layer.experts.down, 2),
                [2048, 512],
                [16, 4],
                down,
                down_scales,
            ),
        ] {
            let s = leaf
                .scales
                .as_ref()
                .ok_or(format!("layer {l}, {what}: no scales"))?;
            for (of, have, want, shape) in [
                ("codes", &leaf.tensors, names, &shape[..]),
                ("scales", s, scales, &blocks[..]),
            ] {
                let want = CheckpointTensorWire::alike(want, shape);
                if *have != want {
                    let first = have.iter().zip(&want).position(|(a, b)| a != b);
                    return Err(format!(
                        "layer {l}, {what}, {of}: {} names, place {first:?}",
                        have.len()
                    ));
                }
            }
        }
    }
    Ok(())
}

/// No check of a server can see two experts exchanged in a list: the shapes are the same, and each
/// file has its right digest. This comparison does.
#[test]
fn the_experts_stand_in_the_authors_order() {
    let m = fp8_graph(PUBLISHED_FP8).expect("graph");
    let all = tensors(&m.config);
    assert_eq!(experts_in_the_authors_order(&m, &all), Ok(()));
    // Two lists of experts a layer, and the mixer's stack.
    assert_eq!(all.iter().filter(|t| t.tensors.len() > 1).count(), 3 * 40);

    // Planted, each in one list of one layer.
    let at = |first: &str| {
        all.iter()
            .position(|t| t.tensors[0].name.ends_with(first))
            .expect("a list")
    };
    let (inside, down) = (
        at("layers.7.mlp.experts.0.gate_proj.weight"),
        at("layers.39.mlp.experts.0.down_proj.weight"),
    );
    let refused = |leaf: usize, plant: &dyn Fn(&mut StoredLeaf)| {
        let mut all = all.clone();
        plant(&mut all[leaf]);
        experts_in_the_authors_order(&m, &all).expect_err("another order")
    };
    let scales =
        |t: &mut StoredLeaf, a: usize, b: usize| t.scales.as_mut().expect("scales").swap(a, b);
    assert_eq!(
        refused(down, &|t| t.tensors.swap(2, 10)),
        "layer 39, down, codes: 257 names, place Some(2)"
    );
    assert_eq!(
        refused(down, &|t| scales(t, 254, 255)),
        "layer 39, down, scales: 257 names, place Some(254)"
    );
    assert_eq!(
        refused(inside, &|t| t.tensors.swap(6, 7)),
        "layer 7, gate and up, codes: 514 names, place Some(6)"
    );
    assert_eq!(
        refused(inside, &|t| scales(t, 1, 3)),
        "layer 7, gate and up, scales: 514 names, place Some(1)"
    );
    let gates_first = |t: &mut StoredLeaf| t.tensors.sort_by_key(|t| t.name.contains("up_proj"));
    assert_eq!(
        refused(inside, &gates_first),
        "layer 7, gate and up, codes: 514 names, place Some(1)"
    );
    let by_text = |t: &mut StoredLeaf| t.tensors.sort_by(|a, b| a.name.cmp(&b.name));
    assert_eq!(
        refused(down, &by_text),
        "layer 39, down, codes: 257 names, place Some(2)"
    );
    assert!(refused(down, &|t| t.tensors.truncate(255)).contains("255 names"));
    // The shared expert exchanged with a routed one, in codes and scales, and in the scales alone.
    let both = |t: &mut StoredLeaf| {
        t.tensors.swap(17, 256);
        scales(t, 17, 256);
    };
    assert_eq!(
        refused(down, &both),
        "layer 39, down, codes: 257 names, place Some(17)"
    );
    assert_eq!(
        refused(inside, &|t| scales(t, 8, 512)),
        "layer 7, gate and up, scales: 514 names, place Some(8)"
    );
}

/// The checkpoint's list and the graph have to say the same of every product, and a difference is
/// refused by the module's name.
#[test]
fn another_list_or_another_block_is_refused_by_name() {
    let refused =
        |changes: &[(&str, &str)]| fp8_graph(&with(PUBLISHED_FP8, changes)).expect_err("refused");
    let layer = |l: u32, name: &str| format!("model.language_model.layers.{l}.{name}");
    let kept = |name: String| format!("\"{name}\",");
    // What the list keeps and the graph does not round, taken off the list.
    for name in [
        layer(0, "linear_attn.in_proj_b"),
        layer(7, "mlp.gate"),
        layer(39, "mlp.shared_expert_gate"),
        "lm_head".into(),
    ] {
        assert_eq!(
            refused(&[(&kept(name.clone()), "")]),
            format!("quantization_config.modules_to_not_convert: {name}")
        );
    }
    // What the graph rounds, put on the list: by its name, by a module around it, by an end of its
    // name, and an expert alone.
    let q = layer(3, "self_attn.q_proj");
    for (put, named) in [
        (q.clone(), q.clone()),
        (layer(3, "self_attn"), q),
        (layer(3, "self_attn.v_proj"), layer(3, "self_attn.v_proj")),
        ("in_proj_z".into(), layer(0, "linear_attn.in_proj_z")),
        (
            "shared_expert.gate_proj".into(),
            layer(0, "mlp.shared_expert.gate_proj"),
        ),
        (
            "shared_expert.up_proj".into(),
            layer(0, "mlp.shared_expert.up_proj"),
        ),
        (
            "shared_expert.down_proj".into(),
            layer(0, "mlp.shared_expert.down_proj"),
        ),
        (
            layer(5, "mlp.experts.17.down_proj"),
            layer(5, "mlp.experts"),
        ),
    ] {
        let list = (
            "\"modules_to_not_convert\":[",
            format!("\"modules_to_not_convert\":[{}", kept(put)),
        );
        assert_eq!(
            refused(&[(list.0, &list.1)]),
            format!("quantization_config.modules_to_not_convert: {named}")
        );
    }
    let block = |b: &str| {
        refused(&[(
            "\"weight_block_size\":[128,128]",
            &format!("\"weight_block_size\":{b}"),
        )])
    };
    assert!(
        block("[128,130]").contains("groups of 130"),
        "{}",
        block("[128,130]")
    );
    // The second matrix of a stack would begin inside a block.
    assert_eq!(
        block("[96,128]"),
        format!(
            "quantization_config.weight_block_size: {} has 8192 rows, no whole blocks of 96",
            layer(0, "linear_attn.in_proj_qkv.weight")
        )
    );
    // A shared expert of another width, which no kernel finds by its number.
    let wide = refused(&[(
        "\"shared_expert_intermediate_size\":512",
        "\"shared_expert_intermediate_size\":1024",
    )]);
    assert_eq!(
        wide,
        "shared_expert_intermediate_size: 1024 numbers, and the other experts have 512"
    );
    for b in ["[128]", "[128,0]", "[128,-128]", "128", "null"] {
        assert!(
            block(b).contains("quantization_config.weight_block_size"),
            "{b}: {}",
            block(b)
        );
    }
    for (from, to, key) in [
        (
            "\"fmt\":\"e4m3\"",
            "\"fmt\":\"e5m2\"",
            "quantization_config.fmt",
        ),
        (
            "\"activation_scheme\":\"dynamic\"",
            "\"activation_scheme\":\"static\"",
            "quantization_config.activation_scheme",
        ),
        (
            "\"quant_method\":\"fp8\"",
            "\"quant_method\":\"gptq\"",
            "quantization_config.quant_method",
        ),
        (
            "\"fmt\":\"e4m3\"",
            "\"fmt\":\"e4m3\",\"scale_fmt\":\"e3m4\"",
            "quantization_config.scale_fmt",
        ),
        (
            "\"fmt\":\"e4m3\"",
            "\"fmt\":\"e4m3\",\"scale_fmt\":\"ue8m0\"",
            "quantization_config.scale_fmt",
        ),
        (
            "\"fmt\":\"e4m3\"",
            "\"fmt\":\"e4m3\",\"other\":1",
            "quantization_config.other",
        ),
    ] {
        assert!(
            refused(&[(from, to)]).contains(key),
            "{to}: {}",
            refused(&[(from, to)])
        );
    }
}
