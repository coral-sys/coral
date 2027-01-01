//! Tests of the configuration and of the graph: every key is read, each setting that the graph does
//! not compute is refused by name, and the graph and the stores have the expected form.
use crate::config::{DeepSeek4Config, EntrySight, Stretched, WindowReads};
use crate::graph::drafter::{DraftBlock, DraftChain, DrafterConfig, Keep, Start};
use crate::graph::{tensors, DeepSeek4, DeepSeek4Layer, DeepSeek4Model};
use coral_plan_schema::config::{reference_of, ConfigReader, ModelError};
use coral_plan_schema::graph::Reach;
use coral_plan_schema::token_step::{PromptForm, TokenFamily};
use std::collections::BTreeSet;

fn reader(text: &str) -> ConfigReader {
    coral_plan_schema::read_config::read_config(text.as_bytes()).expect("config.json")
}

/// The published `config.json` of DeepSeek-V4-Flash (the `-0731` release).
const FLASH: &str = include_str!("../../configs/deepseek_v4_flash.config.json");

const WHOLE: DeepSeek4 = DeepSeek4 {
    longest: None,
    max_request_tokens: None,
    reads: WindowReads::AllSteps,
    chips: None,
    floats: true,
};

/// `FLASH` with nothing to choose: blocks of 8 tokens in place of the blocks of 4, whose entries
/// an index chooses, and a table that names the experts in every layer.
fn without_choice() -> String {
    let from = FLASH.find("\"compress_ratios\"").expect("ratios");
    let to = from + FLASH[from..].find(']').expect("their end");
    let ratios = FLASH[from..to].replace("4,", "8,");
    let text = format!("{}{ratios}{}", &FLASH[..from], &FLASH[to..]);
    text.replace("\"num_hash_layers\": 3", "\"num_hash_layers\": 43")
}

fn read(text: &str) -> Result<DeepSeek4Config, ModelError> {
    DeepSeek4Config::read(&mut reader(text))
}

#[test]
fn the_config_of_v4_flash_is_read_whole() {
    // The first two layers read the window alone. Of the others, the even ones choose among the
    // entries of 4 tokens and the odd ones read every entry of 128.
    let layers = (0..43).map(|l| match l {
        0 | 1 => EntrySight::Window,
        l if l % 2 == 0 => EntrySight::Chosen(4),
        _ => EntrySight::Every(128),
    });
    let want = DeepSeek4Config {
        layers: layers.collect(),
        hash_layers: 3,
        hidden: 4096,
        copies: 4,
        rounds: 20,
        mix_eps: (1, 1_000_000),
        heads: 64,
        head_dim: 512,
        rope_dim: 64,
        q_rank: 1024,
        groups: 8,
        o_rank: 1024,
        window: 128,
        index_heads: 64,
        index_head_dim: 128,
        index_chosen: 512,
        experts: 256,
        experts_per_token: 6,
        inner: 2048,
        shared_expert_dim: 2048,
        loaded_experts: 256,
        expert_factor: (15, 10),
        limit: (10, 1),
        vocab: 129_280,
        eps: (1, 1_000_000),
        theta: 10_000,
        entry_theta: 160_000,
        yarn: Stretched {
            factor: 16,
            fast: 32,
            slow: 1,
            original: 65_536,
        },
        max_context_tokens: 1_048_576,
        max_request_tokens: 1_048_576,
        eos: 1,
        format: 0,
        reads: WindowReads::AllSteps,
        chips: None,
    };
    assert_eq!(read(FLASH).expect("config"), want);
    let sight = |s: &EntrySight| {
        if *s == EntrySight::Chosen(4) {
            EntrySight::Every(8)
        } else {
            *s
        }
    };
    let layers = want.layers.iter().map(sight).collect();
    assert_eq!(
        read(&without_choice()).expect("config"),
        DeepSeek4Config {
            layers,
            hash_layers: 43,
            ..want
        }
    );
    for text in [FLASH, &without_choice()] {
        reference_of(&WHOLE, &mut reader(text)).expect("every key is read");
    }
}

/// Each row: what is replaced in the config, by what, and the key that the refusal names.
#[test]
fn what_the_graph_does_not_compute_is_refused_by_name() {
    let named = |text: &str, key: &str| match read(text).expect_err(key) {
        ModelError::Unsupported(named, _)
        | ModelError::Missing(named)
        | ModelError::WrongType(named) => named,
        other => panic!("{key}: {other:?}"),
    };
    let whole = FLASH;
    let swaps = [
        ("\"deepseek_v4\"", "\"deepseek_v3\"", "model_type"),
        (
            "DeepseekV4ForCausalLM",
            "DeepseekV3ForCausalLM",
            "architectures",
        ),
        ("\"sqrtsoftplus\"", "\"sigmoid\"", "scoring_func"),
        (
            "\"norm_topk_prob\": true",
            "\"norm_topk_prob\": false",
            "norm_topk_prob",
        ),
        (
            "\"torch_dtype\": \"bfloat16\"",
            "\"torch_dtype\": \"float16\"",
            "torch_dtype",
        ),
        (
            "\"expert_dtype\": \"fp4\"",
            "\"expert_dtype\": \"fp8\"",
            "expert_dtype",
        ),
        ("\"ue8m0\"", "null", "quantization_config.scale_fmt"),
        (
            "\"n_shared_experts\": 1",
            "\"n_shared_experts\": 2",
            "n_shared_experts",
        ),
        (
            "\"num_key_value_heads\": 1",
            "\"num_key_value_heads\": 64",
            "num_key_value_heads",
        ),
        (
            "\"swiglu_limit\": 10.0",
            "\"swiglu_limit\": 0.0",
            "swiglu_limit",
        ),
        (
            "\"q_lora_rank\": 1024",
            "\"q_lora_rank\": 1000",
            "q_lora_rank",
        ),
        (
            "\"hidden_size\": 4096",
            "\"hidden_size\": 4100",
            "hidden_size",
        ),
        (
            "\"num_hidden_layers\": 43",
            "\"num_hidden_layers\": 47",
            "compress_ratios",
        ),
        (
            "\"num_hidden_layers\": 43",
            "\"num_hidden_layers\": 42",
            "compress_ratios",
        ),
        (
            "\"num_experts_per_tok\": 6",
            "\"num_experts_per_tok\": 257",
            "num_experts_per_tok",
        ),
        (
            "\"beta_slow\": 1",
            "\"beta_slow\": 32",
            "rope_scaling.beta_slow",
        ),
        ("\"factor\": 16", "\"factor\": 0", "rope_scaling.factor"),
        ("\"rope_theta\": 10000", "\"rope_theta\": 1", "rope_theta"),
        (
            "\"num_hash_layers\": 3",
            "\"num_hash_layers\": 44",
            "num_hash_layers",
        ),
        (
            "\"index_head_dim\": 128",
            "\"index_head_dim\": 100",
            "index_head_dim",
        ),
        ("\"index_topk\": 512", "\"index_topk\": 0", "index_topk"),
    ];
    for (from, to, key) in swaps {
        assert_eq!(whole.matches(from).count(), 1, "{from}");
        assert_eq!(named(&whole.replace(from, to), key), key, "{from}");
    }
    // The 576 numbers of one head do not divide into blocks of 128.
    let odd = whole
        .replace("\"num_attention_heads\": 64", "\"num_attention_heads\": 1")
        .replace("\"head_dim\": 512", "\"head_dim\": 576");
    assert_eq!(named(&odd, "head_dim"), "head_dim");
    // A target takes no file in 32-bit floats alone; a test's device does.
    let floats = whole.replace(
        "\"torch_dtype\": \"bfloat16\"",
        "\"torch_dtype\": \"float32\"",
    );
    let target = DeepSeek4 {
        floats: false,
        ..WHOLE
    };
    assert!(
        matches!(reference_of(&target, &mut reader(&floats)), Err(ModelError::Unsupported(key, _)) if key == "torch_dtype")
    );
    reference_of(&WHOLE, &mut reader(&floats)).expect("the form of a test's device");
    let more = whole.replacen('{', "{\"rope_mscale\": 2,", 1);
    let unread = reference_of(&WHOLE, &mut reader(&more)).expect_err("a key that nothing reads");
    assert_eq!(unread, ModelError::Unread(vec!["rope_mscale".into()]));
}

/// What each layer keeps, and how each node reads it: kept rows are read from every step so far,
/// and entries only at the ends of closed blocks. The names of all leaves differ.
#[test]
fn every_kept_row_is_read_whole_and_the_entries_by_their_blocks() {
    for text in [FLASH, &without_choice()] {
        let m = DeepSeek4Model::new(read(text).expect("config")).expect("graph");
        let g = &m.graph;
        let (mut kept, mut ends) = (vec![], std::collections::BTreeMap::new());
        for (layer, sight) in m.layers.iter().zip(&m.config.layers) {
            let a = &layer.attention;
            kept.extend(a.kept);
            assert_eq!(a.entry.is_some(), *sight != EntrySight::Window);
            assert_eq!(a.index.is_some(), matches!(sight, EntrySight::Chosen(_)));
            let (EntrySight::Every(block) | EntrySight::Chosen(block)) = *sight else {
                continue;
            };
            let entry = a.entry.expect("entries");
            kept.extend(entry.raw);
            kept.extend(entry.entry);
            ends.extend(entry.entry.map(|part| (part.0, Reach::Ends(block))));
            if let Some(i) = a.index {
                kept.extend(i.raw);
                kept.extend(i.entry);
                ends.extend(i.entry.map(|part| (part.0, Reach::Ends(block))));
            }
        }
        // In the graph's order: the raw rows of a layer's two entries are made before either entry.
        kept.sort_unstable_by_key(|n| n.0);
        assert_eq!(g.nodes_read_over_steps(), kept);
        assert!(
            g.carried().is_empty(),
            "no step makes a value from its own of the step before"
        );
        for (source, reach) in g.nodes.iter().flat_map(|node| &node.inputs) {
            let whole = if kept.contains(source) {
                Reach::Prefix
            } else {
                Reach::Now
            };
            assert_eq!(*reach, ends.get(&source.0).copied().unwrap_or(whole));
        }
        let mut names = std::collections::BTreeSet::new();
        for leaf in tensors(&m.config) {
            let scales = leaf.scales().unwrap_or_default();
            assert!(leaf
                .tensors
                .into_iter()
                .chain(scales)
                .all(|t| names.insert(t.name)));
        }
    }
}

/// **The two matrices of a pair of products are one weight, in the order of the products**: a
/// kernel that computes both products reads one weight and tells the two parts apart by their
/// positions. So `wkv` comes after `wq_a`, the gates of an entry after its values, and the shared
/// expert's `w3` after its `w1`.
#[test]
fn a_pair_of_products_reads_one_weight() {
    let m = DeepSeek4Model::new(read(FLASH).expect("config")).expect("graph");
    let row = |n: u64| {
        let node = &m.graph.nodes[n as usize];
        let op = &m.graph.ops[node.op];
        (
            &op.id[..],
            &op.attributes[..],
            node.inputs
                .iter()
                .map(|(source, _)| source.0)
                .collect::<Vec<_>>(),
        )
    };
    let mut pairs = 0;
    for (leaf, node) in tensors(&m.config).iter().zip(&m.weights) {
        let [first, second] = &leaf.tensors[..] else {
            continue;
        };
        pairs += 1;
        let ends =
            [&first.name, &second.name].map(|name| name.splitn(3, '.').nth(2).expect("a layer's"));
        let of = [
            ["attn.wq_a.weight", "attn.wkv.weight"],
            ["attn.compressor.wkv.weight", "attn.compressor.wgate.weight"],
            [
                "attn.indexer.compressor.wkv.weight",
                "attn.indexer.compressor.wgate.weight",
            ],
            [
                "ffn.shared_experts.w1.weight",
                "ffn.shared_experts.w3.weight",
            ],
        ];
        assert!(of.contains(&ends), "{ends:?}");
        let readers: Vec<u64> = (0..m.graph.nodes.len() as u64)
            .filter(|n| row(*n).2.contains(&node.0))
            .collect();
        let [a, b] = readers[..] else {
            panic!("{} readers of {ends:?}", readers.len())
        };
        assert_eq!(b, a + 1);
        let (whole, h) = (leaf.numbers(), m.config.hidden);
        let [n, o] = [first, second].map(|t| t.shape[0]);
        assert_eq!(
            row(a),
            ("coral/slice", &[1, whole, 0, n * h][..], vec![node.0])
        );
        assert_eq!(
            row(b),
            ("coral/slice", &[1, whole, n * h, o * h][..], vec![node.0])
        );
        // The two products follow, of one row. The raw rows of an entry are 32-bit floats.
        let format = if ends[0].contains("compressor") {
            1
        } else {
            m.config.format
        };
        let x = row(a + 2).2[0];
        assert_eq!(
            row(a + 2),
            ("coral/matmul", &[1, n, h, format][..], vec![x, a])
        );
        assert_eq!(
            row(a + 3),
            ("coral/matmul", &[1, o, h, format][..], vec![x, b])
        );
    }
    let made = |l: &DeepSeek4Layer| {
        usize::from(l.attention.entry.is_some()) + usize::from(l.attention.index.is_some())
    };
    assert_eq!(
        pairs,
        2 * m.layers.len() + m.layers.iter().map(made).sum::<usize>()
    );
}

/// **If the longest text closes no more blocks than the index chooses, the graph has no index** and
/// attention reads every entry. With one block more, it has one.
#[test]
fn a_short_longest_text_needs_no_index() {
    let of = |longest| {
        let target = DeepSeek4 {
            longest: Some(524_288),
            max_request_tokens: Some(longest),
            ..WHOLE
        };
        DeepSeek4Model::new(target.config(&mut reader(FLASH)).expect("config")).expect("graph")
    };
    for (longest, indexed) in [(2048, false), (2051, false), (2052, true)] {
        let m = of(longest);
        // The tables keep their rows, and the server admits requests by the longest text.
        let rows = m
            .graph
            .ops
            .iter()
            .filter(|r| r.id == "coral/lookup-back")
            .map(|r| r.attributes[0]);
        assert!(rows.clone().count() > 0 && rows.clone().all(|n| n == 524_288));
        assert_eq!(
            m.clone().token_model().expect("model").max_context_tokens,
            longest
        );
        for (layer, sight) in m.layers.iter().zip(&m.config.layers) {
            let a = &layer.attention;
            let chosen = matches!(sight, EntrySight::Chosen(_));
            assert_eq!(a.index.is_some(), chosen && indexed);
            let words = &m.graph.ops[m.graph.nodes[a.attention.0 as usize].op].attributes;
            let want = match sight {
                EntrySight::Window => [0, 0],
                EntrySight::Every(block) => [*block, 0],
                EntrySight::Chosen(block) => [*block, if indexed { 512 } else { 0 }],
            };
            assert_eq!(words[5..7], want);
        }
        assert_eq!(
            tensors(&m.config)
                .iter()
                .any(|l| l.tensors[0].name.contains(".indexer.")),
            indexed
        );
    }
}

/// **The width of the shared expert is a setting of its own**, for a model cut down to what one GPU
/// of four holds: the expert's three matrices and the nodes between them have that width, and
/// nothing else in the graph or among the leaves differs.
#[test]
fn the_shared_expert_may_be_narrower_than_the_others() {
    let whole = read(FLASH).expect("config");
    let of = |shared| {
        DeepSeek4Model::new(DeepSeek4Config {
            shared_expert_dim: shared,
            ..whole.clone()
        })
        .expect("graph")
    };
    let (whole, cut) = (of(2048), of(512));
    let other = tensors(&whole.config)
        .into_iter()
        .zip(tensors(&cut.config))
        .filter(|(a, b)| a != b)
        .map(|(_, b)| b);
    let shapes: Vec<_> = other
        .flat_map(|leaf| leaf.tensors)
        .filter(|t| t.name.starts_with("layers.7."))
        .collect();
    let of_layer = |part: &str| format!("layers.7.ffn.shared_experts.{part}.weight");
    let want = [
        ("w1", [512, 4096]),
        ("w3", [512, 4096]),
        ("w2", [4096, 512]),
    ];
    assert_eq!(
        shapes
            .iter()
            .map(|t| (t.name.clone(), t.shape.clone()))
            .collect::<Vec<_>>(),
        want.map(|(p, s)| (of_layer(p), s.to_vec()))
    );
    let rows = |m: &DeepSeek4Model| -> Vec<_> {
        let row = |n: &coral_plan_schema::graph::Node| m.graph.ops[n.op].clone();
        m.graph
            .nodes
            .iter()
            .map(row)
            .filter(|row| row.id != "coral/weight")
            .collect()
    };
    let (a, b) = (rows(&whole), rows(&cut));
    assert_eq!(a.len(), b.len());
    let changed = a
        .iter()
        .zip(&b)
        .filter(|(a, b)| (&a.id, &a.attributes) != (&b.id, &b.attributes))
        .count();
    // Two cuts of the joined weight, two products, the gate, its rounding, and the sum with the
    // last product, in each of 43 layers.
    assert_eq!(changed, 7 * 43);
}

/// A model cut down to one GPU of four has the weights of its first 64 experts, and still chooses
/// among all 256.
#[test]
fn a_cut_model_has_the_weights_of_its_first_experts() {
    let m = DeepSeek4Model::new(DeepSeek4Config {
        loaded_experts: 64,
        ..read(FLASH).expect("config")
    })
    .expect("graph");
    let row = |n: coral_plan_schema::ids::NodeIxWire| &m.graph.ops[m.graph.nodes[n.0 as usize].op];
    let e = &m.layers[7].experts;
    assert_eq!(
        (
            row(e.ids).attributes[0],
            &row(e.out).attributes[..2],
            &row(e.out).attributes[9..11]
        ),
        (256, &[256, 6][..], &[0, 64][..])
    );
    let of = |t: &&coral_plan_schema::model::CheckpointTensorWire| {
        t.name.starts_with("layers.7.ffn.experts.")
    };
    let leaves = tensors(&m.config);
    let names: Vec<&str> = leaves
        .iter()
        .flat_map(|l| &l.tensors)
        .filter(of)
        .map(|t| &t.name[..])
        .collect();
    // Gate, up and down of each, and a scale for each of the three.
    assert_eq!(
        (names.len(), names.iter().any(|n| n.contains(".64."))),
        (6 * 64, false)
    );
}

/// **The logits are in the model's own format**, 16-bit floats in the published file, as in every
/// model that is served. Two tokens may then have equal logits, and the lower token ID is picked.
/// In a file of 32-bit floats alone the logits are 32-bit floats.
#[test]
fn the_logits_are_in_the_format_of_the_file() {
    for (dtype, format) in [("bfloat16", 0), ("float32", 1)] {
        let text = FLASH.replace(
            "\"torch_dtype\": \"bfloat16\"",
            &format!("\"torch_dtype\": \"{dtype}\""),
        );
        let m = DeepSeek4Model::new(read(&text).expect("config")).expect("graph");
        let op = &m.graph.ops[m.graph.nodes[m.step.logits.0 as usize].op];
        assert_eq!(
            (&op.id[..], &op.attributes[..]),
            ("coral/matmul", &[1, 129_280, 4096, format][..]),
            "{dtype}"
        );
    }
}

/// **Where vLLM rounds differently from the authors' code, the graph names vLLM's rounding.** The
/// result of attention, rotated back, is rounded to FP8 before the grouped product, with one scale
/// for 128 numbers and no scale below `2^-42`. The index's query and entry are rounded to FP8 after
/// their rotation, with one scale for the 128 numbers of a row. No input of a product has a scale
/// below `2^-33`; the authors' least scale is `2^-22`, which holds here for what is kept. The two
/// other differences, an expert's second scale and its share, are part of the operator's meaning.
#[test]
fn a_row_is_rounded_where_vllm_rounds_it() {
    let m = DeepSeek4Model::new(read(FLASH).expect("config")).expect("graph");
    let row = |n: coral_plan_schema::ids::NodeIxWire| {
        let node = &m.graph.nodes[n.0 as usize];
        (
            &m.graph.ops[node.op].id[..],
            &m.graph.ops[node.op].attributes[..],
            node.inputs[0].0,
        )
    };
    let mut indexed = 0;
    for a in m.layers.iter().map(|layer| &layer.attention) {
        let (id, words, turned) = row(row(a.grouped).2);
        assert_eq!(
            (id, words, turned),
            ("coral/quant-mx", &[64 * 512, 128, 8, 42][..], a.unturned)
        );
        let Some(index) = a.index else { continue };
        indexed += 1;
        let (id, words, turned) = row(index.query);
        assert_eq!(
            (id, words, row(turned).0),
            (
                "coral/quant-mx",
                &[64 * 128, 128, 8, 22][..],
                "coral/concat"
            )
        );
        for (part, name) in index
            .entry
            .into_iter()
            .zip(["coral/mx-codes", "coral/mx-scales"])
        {
            let (id, words, turned) = row(part);
            assert_eq!(
                (id, words, row(turned).0),
                (name, &[128, 128, 8, 22][..], "coral/concat")
            );
        }
        for (k, part) in (0..).zip(index.parts()) {
            assert_eq!(
                (row(part).0, row(part).1),
                (
                    "coral/block-choice-part",
                    &[64, 128, 4, 512, 128, 32, 4, k][..]
                )
            );
        }
        assert_eq!(
            (row(index.choice).0, row(index.choice).1),
            ("coral/choice-of-parts", &[4, 512][..])
        );
    }
    assert_eq!(indexed, 21);
    let of = [
        ("coral/quant-mx", 3, &[22, 33, 42][..]),
        // What is kept: the rows, the entries and the entries of the index.
        ("coral/mx-codes", 3, &[22][..]),
        ("coral/mx-scales", 3, &[22][..]),
        ("coral/rounded-experts-and-product", 7, &[33][..]),
    ];
    for (id, word, own) in of {
        let least: std::collections::BTreeSet<u64> = m
            .graph
            .ops
            .iter()
            .filter(|r| r.id == id)
            .map(|r| r.attributes[word])
            .collect();
        assert!(least.iter().eq(own), "{id}: {least:?}");
    }
}

/// **A file may hold only the scales that the experts can compute with**: the format of the scale
/// leaves names the twelve above the shift that the operator names, so verified startup refuses a
/// file with any other byte. The bytes of the codes may have any value.
#[test]
fn the_leaves_of_the_scales_take_the_twelve_that_the_operator_does() {
    let m = DeepSeek4Model::new(read(&without_choice()).expect("config")).expect("graph");
    let rows = m.weight_sources();
    let of = |dtype: &str| rows.iter().filter(|w| w.dtype == dtype).collect::<Vec<_>>();
    let (codes, scales) = (of("I8"), of("F8_E8M0"));
    assert_eq!(
        (codes.len(), scales.len()),
        (2 * m.layers.len(), 2 * m.layers.len())
    );
    let shift = |r: &coral_plan_schema::graph::RegisteredOp| r.attributes[13];
    let shifts: Vec<u64> = m
        .graph
        .ops
        .iter()
        .filter(|r| r.id == "coral/rounded-experts-and-product")
        .map(shift)
        .collect();
    assert_eq!(shifts, [117]);
    assert!(scales
        .iter()
        .all(|w| (&w.codec.id[..], &w.codec.attributes[..])
            == ("coral/u8-within", &[shifts[0] + 1, shifts[0] + 12][..])));
    assert!(codes
        .iter()
        .all(|w| (&w.codec.id[..], w.codec.attributes.len()) == ("coral/u8", 0)));
}

/// **Each layer chooses its experts in one of two ways, and for each it is proved that the choice
/// names an expert** (`choice_names` of `coral-rewrite-deepseek4`): the router chooses by the
/// scores of all experts, or a table is looked up at the step's token, and its numbers are read in
/// a format that allows only the numbers of experts. So the experts' operator has a value for every
/// row. A third way, or other words of one of these two, would need its own proof.
#[test]
fn each_layers_choice_is_one_that_is_proved_to_name_an_expert() {
    let m = DeepSeek4Model::new(read(FLASH).expect("config")).expect("graph");
    let c = &m.config;
    let node = |n: coral_plan_schema::ids::NodeIxWire| &m.graph.nodes[n.0 as usize];
    let row = |n| &m.graph.ops[node(n).op];
    let weights = m.weight_sources();
    let (mut by_router, mut by_table) = (0, 0);
    for (l, layer) in m.layers.iter().enumerate() {
        let experts = &layer.experts;
        // The operator takes that choice, among that many experts.
        assert_eq!(
            (
                row(experts.out).attributes[0],
                node(experts.out).inputs[1].0
            ),
            (c.experts, experts.ids),
            "layer {l}"
        );
        let (made, ins) = (row(experts.ids), &node(experts.ids).inputs);
        match &made.id[..] {
            "coral/routed-choice" => {
                assert_eq!(
                    made.attributes,
                    [c.experts, c.experts_per_token],
                    "layer {l}"
                );
                by_router += 1;
            }
            "coral/lookup" => {
                assert_eq!(
                    made.attributes,
                    [1, c.vocab, c.experts_per_token],
                    "layer {l}"
                );
                let table = weights
                    .iter()
                    .find(|w| w.node == ins[1].0)
                    .expect("the table is a weight");
                assert_eq!(
                    (&table.codec.id[..], &table.codec.attributes[..]),
                    ("coral/i64-within", &[0, c.experts - 1][..])
                );
                by_table += 1;
            }
            other => panic!("layer {l} chooses its experts by {other}, of which nothing is proved"),
        }
    }
    assert_eq!((by_table, by_router), (3, 40));
    assert!(c.experts_per_token >= 1 && c.experts >= 1);
}

/// **A table may name only experts that exist**: 0 up to their number less one. The number format
/// of its leaf says so, and a plan may store it in that format.
#[test]
fn a_table_names_the_experts_that_there_are() {
    let m = DeepSeek4Model::new(read(&without_choice()).expect("config")).expect("graph");
    let tables = m
        .weight_sources()
        .into_iter()
        .filter(|w| w.dtype == "I64")
        .collect::<Vec<_>>();
    assert_eq!(
        tables.len(),
        m.layers.len(),
        "every layer of this config has a table"
    );
    for w in &tables {
        assert_eq!(
            (&w.codec.id[..], &w.codec.attributes[..]),
            ("coral/i64-within", &[0, m.config.experts - 1][..])
        );
    }
    let codecs = m.reference().expect("a model").codecs;
    assert_eq!(
        codecs.iter().filter(|r| **r == tables[0].codec).count(),
        1,
        "a plan's formats have it once"
    );
}

/// The formats in which a plan may store a value. FP8 weights have the format that a GPU reads,
/// with 32-bit scales, while the entry of a weight names the file's format. A model in 32-bit
/// floats alone has no FP8 format.
#[test]
fn a_plan_stores_fp8_codes_with_scales_of_32_bits() {
    let text = without_choice();
    let of = |text: &str| WHOLE.read(reader(text)).expect("model").reference;
    let m = of(&text);
    let of_rows = |id: &str| {
        m.codecs
            .iter()
            .filter(|r| r.id == id)
            .map(|r| r.attributes.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        (of_rows("coral/fp8-e4m3-blk"), of_rows("coral/fp8-e4m3")),
        (vec![vec![0]], vec![vec![]])
    );
    // The scales of kept rows are powers of two, one byte each. The experts' scales are bytes that
    // their operator reads, one of the twelve that it can compute with.
    assert_eq!(
        (of_rows("coral/ue8m0"), of_rows("coral/u8")),
        (vec![vec![]], vec![vec![]])
    );
    let bytes = m.data.weights.iter().filter(|w| w.dtype == "F8_E8M0");
    assert!(
        bytes.clone().count() == 2 * 43 && bytes.clone().all(|w| w.codec.id == "coral/u8-within")
    );
    let stored: Vec<_> = m
        .data
        .weights
        .iter()
        .filter(|w| w.codec.id == "coral/fp8-e4m3-blk")
        .collect();
    assert!(
        !stored.is_empty()
            && stored
                .iter()
                .all(|w| w.codec.attributes == [1] && w.scales.is_some())
    );
    let floats = of(&text.replace(
        "\"torch_dtype\": \"bfloat16\"",
        "\"torch_dtype\": \"float32\"",
    ));
    assert!(!floats.codecs.iter().any(|r| r.id.starts_with("coral/fp8")));
}

/// **A target says how long its longest text is**: the tables have a row for each token of it, and
/// the graph looks up in tables of that many rows. A file that allows fewer tokens keeps its own
/// number.
#[test]
fn a_target_s_longest_text_is_the_rows_of_its_tables() {
    let long = "\"max_position_embeddings\": 1048576";
    let published = without_choice();
    assert_eq!(published.matches(long).count(), 1);
    for (allowed, rows) in [(1_048_576, 700), (512, 512)] {
        let text = published.replace(long, &format!("\"max_position_embeddings\": {allowed}"));
        let target = DeepSeek4 {
            longest: Some(700),
            floats: false,
            ..WHOLE
        };
        let made = target.tables(reader(&text)).expect("tables");
        let model = target.read(reader(&text)).expect("model");
        assert_eq!(model.max_context_tokens, rows);
        for table in made {
            assert_eq!(table.shape, [rows, 64], "{}", table.name);
            let read =
                |w: &&coral_plan_schema::model::WeightSourceWire| w.tensors[0].name == table.name;
            let row = model
                .reference
                .data
                .weights
                .iter()
                .find(read)
                .expect("the leaf of the table");
            assert_eq!(row.tensors[0].shape, table.shape, "{}", table.name);
        }
        let lookups = model
            .graph
            .ops
            .iter()
            .filter(|r| r.id == "coral/lookup-back")
            .map(|r| r.attributes[0]);
        assert!(lookups.clone().count() > 0 && lookups.clone().all(|n| n == rows));
    }
}

/// With reads of all steps a server keeps one store, of pages. A cell of a buffer has room for what
/// one node reads together: the row for the window and the entry; the raw rows; the raw rows of the
/// index; and its entry.
#[test]
fn a_server_keeps_pages_alone() {
    let text = FLASH;
    let t = WHOLE.read(reader(text)).expect("model");
    // A row or an entry: 448 codes and 7 scales of one byte, one unused byte, and 64 numbers of 16
    // bits. Two raw rows of 512 numbers of 32 bits. An entry of 4 tokens has raw rows of twice as
    // many numbers, for its own block and the one before, and so has an entry of the index, whose
    // raw rows have 128 numbers for each block. The index keeps 128 codes and a 32-bit scale for
    // every 4 tokens.
    let layers = &read(text).expect("config").layers;
    let want = layers.iter().flat_map(|sight| match sight {
        EntrySight::Window => vec![584],
        EntrySight::Every(_) => vec![1168, 4096],
        EntrySight::Chosen(_) => vec![1168, 8192, 2048, 33],
    });
    assert_eq!(
        t.regions.iter().map(|r| r.cell_bytes).collect::<Vec<_>>(),
        want.collect::<Vec<_>>()
    );
    assert_eq!((t.stores.len(), t.prompt), (1, PromptForm::Pieces));
    assert!(
        t.stores[0].cells.is_none() && t.stores[0].steps_read.is_none() && !t.stores[0].in_place
    );
    assert!(t.regions.iter().all(|r| r.store == 0));
    // A kept row and each node that reads it are in one buffer. The plan builder refuses a model
    // where they are not.
    let of = |n: coral_plan_schema::ids::NodeIxWire| t.region_of[n.0 as usize];
    for (node, reads) in t.graph.nodes.iter().enumerate() {
        for (source, _) in reads
            .inputs
            .iter()
            .filter(|(_, reach)| reach.reads_many_steps())
        {
            assert!(
                of(*source).is_some() && of(*source) == t.region_of[node],
                "node {node} reads node {}",
                source.0
            );
        }
    }
    // 512 positions, with 64 numbers of 32 bits each.
    let long = "\"max_position_embeddings\": 1048576";
    assert_eq!(text.matches(long).count(), 1);
    let tables = WHOLE
        .tables(reader(
            &text.replace(long, "\"max_position_embeddings\": 512"),
        ))
        .expect("tables");
    assert_eq!(
        tables
            .iter()
            .map(|t| (t.name, &t.shape[..], t.bytes.len()))
            .collect::<Vec<_>>(),
        [
            ("rope.angles.window", &[512, 64][..], 131_072),
            ("rope.angles.entries", &[512, 64], 131_072)
        ]
    );
    // Position 0 rotates nothing. At position 5 the first pair rotates by an angle of 5, in both
    // tables.
    let at = |t: &coral_plan_schema::token_step::MadeTable, row: usize, e: usize| {
        let b = &t.bytes[4 * (64 * row + e)..][..4];
        f32::from_le_bytes([b[0], b[1], b[2], b[3]])
    };
    for t in &tables {
        assert_eq!(
            [at(t, 0, 0), at(t, 0, 31), at(t, 0, 32), at(t, 0, 63)],
            [1.0, 1.0, 0.0, 0.0]
        );
        assert_eq!(
            [at(t, 5, 0), at(t, 5, 32)],
            [5f64.cos() as f32, 5f64.sin() as f32]
        );
    }
}

/// **With reads of the last steps the published model keeps three stores.** The first keeps every
/// page and has the entries and those of the index. The second has the rows for the window and the
/// raw rows of the entries of 128 tokens. The third has the raw rows of the entries of 4 tokens and
/// those of the index. The two stores that give pages back state one number, the farthest read in
/// either. Each buffer has the size that the kernels of an H100 lay out for a page of 128 tokens.
#[test]
fn a_server_keeps_the_rows_of_the_last_steps_in_stores_of_their_own() {
    let family = DeepSeek4 {
        reads: WindowReads::LastSteps,
        ..WHOLE
    };
    let t = family.read(reader(FLASH)).expect("model");
    assert_eq!(
        t.stores
            .iter()
            .map(|s| (s.cells, s.steps_read, s.in_place))
            .collect::<Vec<_>>(),
        [
            (None, None, false),
            (None, Some(128), false),
            (None, Some(128), false),
        ]
    );
    let page = |r: &coral_plan_schema::token_step::RegionWire| (r.store, 128 * r.cell_bytes);
    // The rows for the window; an entry; its raw rows; the index's raw rows and its entries. An
    // entry of 128 tokens has 592 bytes. A page has a whole number of bytes for each of its 128
    // tokens, so it takes 640.
    let (alone, every) = ([(1, 74_752)], [(1, 74_752), (0, 640), (1, 524_288)]);
    let chosen = [
        (1, 74_752),
        (0, 18_688),
        (2, 1_048_576),
        (2, 262_144),
        (0, 4_224),
    ];
    let layers = &read(FLASH).expect("config").layers;
    let want = layers.iter().flat_map(|sight| match sight {
        EntrySight::Window => alone.to_vec(),
        EntrySight::Every(_) => every.to_vec(),
        EntrySight::Chosen(_) => chosen.to_vec(),
    });
    assert_eq!(
        t.regions.iter().map(page).collect::<Vec<_>>(),
        want.collect::<Vec<_>>()
    );
    // Each value of an earlier step lies in a store that keeps enough steps: one that is read over
    // the last steps lies in a store that states as many or more, and an entry in the store that
    // keeps all.
    let of = |n: coral_plan_schema::ids::NodeIxWire| {
        t.region_of[n.0 as usize].map(|r| t.regions[r as usize].store)
    };
    let (mut last, mut ends) = (vec![], 0);
    for (source, reach) in t
        .graph
        .nodes
        .iter()
        .flat_map(|n| &n.inputs)
        .filter(|(_, reach)| reach.reads_many_steps())
    {
        let store = of(*source).expect("a kept row lies in a region");
        match reach {
            Reach::Last(n) => {
                assert!(
                    t.stores[store as usize]
                        .steps_read
                        .is_some_and(|back| back >= *n),
                    "{store}: {n}"
                );
                last.push((store, *n));
            }
            Reach::Ends(_) => ends += u64::from(store == 0),
            other => panic!("{other:?}"),
        }
    }
    last.sort_unstable();
    last.dedup();
    assert_eq!((last, ends > 0), (vec![(1, 128), (2, 8)], true));
    // A longest text that needs no index gives the same stores: a step still reads two blocks of
    // the raw rows of the entries of 4 tokens.
    let short = DeepSeek4 {
        max_request_tokens: Some(2048),
        ..family
    }
    .read(reader(FLASH))
    .expect("model");
    let of_4 = [(1, 74_752), (0, 18_688), (2, 1_048_576)];
    let want = layers.iter().flat_map(|sight| match sight {
        EntrySight::Window => alone.to_vec(),
        EntrySight::Every(_) => every.to_vec(),
        EntrySight::Chosen(_) => of_4.to_vec(),
    });
    assert_eq!(
        (
            short.stores.len(),
            short.regions.iter().map(page).collect::<Vec<_>>()
        ),
        (3, want.collect())
    );
    // Without layers of blocks of 4 tokens there is no third store.
    let two = family.read(reader(&without_choice())).expect("model");
    assert_eq!(two.stores.len(), 2);
}

/// **The drafter's parts read every tensor that the published checkpoint has for it**, 4,705 names
/// under `mtp.*`, except the one that says how sure a draft token is. Beside them they read only
/// tensors of the model.
#[test]
fn the_drafter_reads_all_its_tensors() {
    let c = read(FLASH).expect("the published configuration");
    let d = DrafterConfig::read(&mut reader(FLASH), &c).expect("the drafter's settings");
    assert_eq!(
        (d.each, d.filler, &d.source_layers[..], d.rank),
        (5, 128_799, &[40, 41, 42][..], 256)
    );
    let parts = [
        Start::tensors(&c, &d),
        Keep::tensors(&c),
        DraftBlock::tensors(&c),
        DraftChain::tensors(&c, &d),
    ];
    let names = parts.iter().flatten().flat_map(|leaf| {
        leaf.tensors
            .iter()
            .map(|t| t.name.clone())
            .chain(leaf.scales().into_iter().flatten().map(|t| t.name))
    });
    let (own, others): (BTreeSet<String>, BTreeSet<String>) =
        names.partition(|name| name.starts_with("mtp."));
    assert_eq!(own.len(), 4_705 - 1);
    assert_eq!(
        others.into_iter().collect::<Vec<_>>(),
        ["embed.weight", "head.weight", "rope.angles.window"]
    );
    // A token that is not in the vocabulary, and a block of no draft tokens.
    for (right, wrong) in [
        (
            "\"dspark_noise_token_id\": 128799",
            "\"dspark_noise_token_id\": 129280",
        ),
        ("\"dspark_block_size\": 5", "\"dspark_block_size\": 0"),
    ] {
        assert_eq!(FLASH.matches(right).count(), 1, "{right}");
        assert!(
            DrafterConfig::read(&mut reader(&FLASH.replace(right, wrong)), &c).is_err(),
            "{wrong}"
        );
    }
}
