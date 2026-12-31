use super::*;
use coral_plan_schema::load::LOAD_EDGE;
use coral_plan_schema::config::reference_of;

/// Two layers, a prompt of up to 5 tokens, a block of 3 places filled in 3 rounds.
pub(crate) fn small() -> BlockConfig {
    BlockConfig {
        context: 5,
        block: 3,
        vocab: 7,
        mask: 6,
        schedule: vec![1, 2, 3],
        layers: 2,
        hidden: 8,
        ffn_dim: 12,
        heads: 2,
        eps: (1, 100_000),
        format: 1,
    }
}

fn entries() -> Vec<(&'static str, ConfigValue)> {
    let int = ConfigValue::Int;
    vec![
        ("model_type", text("block_diffusion")),
        ("hidden_act", text("silu")),
        ("torch_dtype", text("float32")),
        ("max_prompt_words", int(5)),
        ("block_length", int(3)),
        ("vocab_size", int(7)),
        ("mask_token_id", int(6)),
        (
            "filled_after_round",
            ConfigValue::List(vec![int(1), int(2), int(3)]),
        ),
        ("num_hidden_layers", int(2)),
        ("hidden_size", int(8)),
        ("intermediate_size", int(12)),
        ("num_attention_heads", int(2)),
        ("rms_norm_eps_numerator", int(1)),
        ("rms_norm_eps_denominator", int(100_000)),
    ]
}

fn reader(change: Option<(&str, ConfigValue)>) -> ConfigReader {
    let mut all: std::collections::BTreeMap<String, ConfigValue> = entries()
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    if let Some((k, v)) = change {
        all.insert(k.to_string(), v);
    }
    ConfigReader::new(all)
}

fn op(m: &BlockModel, n: NodeIxWire) -> &RegisteredSpecWire {
    &m.ops[m.graph.nodes[n.0 as usize].op as usize]
}

#[test]
fn a_configuration_is_read_and_every_key_with_it() {
    assert_eq!(BlockConfig::read(&mut reader(None)), Ok(small()));
    assert!(reference_of(&BlockDiffusion, &mut reader(None)).is_ok());
    let mut extra = reader(Some(("causal", ConfigValue::Bool(true))));
    assert!(
        matches!(reference_of(&BlockDiffusion, &mut extra), Err(ModelError::Unread(k)) if k == ["causal"])
    );
}

#[test]
fn a_setting_the_graph_cannot_have_is_refused_by_name() {
    let int = ConfigValue::Int;
    let list = |x: &[i64]| ConfigValue::List(x.iter().map(|n| ConfigValue::Int(*n)).collect());
    for (key, v) in [
        ("mask_token_id", int(7)),
        ("num_attention_heads", int(3)),
        ("block_length", int(0)),
        ("filled_after_round", list(&[2, 1, 3])),
        ("filled_after_round", list(&[1, 2])),
        ("filled_after_round", list(&[])),
        ("hidden_act", text("gelu")),
    ] {
        match BlockConfig::read(&mut reader(Some((key, v.clone())))) {
            Err(ModelError::Unsupported(k, _)) => assert_eq!(k, key),
            other => panic!("{key} {v:?}: {other:?}"),
        }
    }
}

#[test]
fn the_named_nodes_are_the_ops_the_step_rule_names() {
    for layers in 0..3 {
        let m = BlockModel::new(BlockConfig { layers, ..small() }).expect("a model");
        let n = m.nodes;
        assert_eq!(op(&m, n.prompt).id, ops::INPUT);
        assert_eq!(
            (op(&m, n.ids).id.as_str(), &op(&m, n.ids).attributes[..]),
            (ops::BLOCK_IDS, &[5, 3, 6, 7][..])
        );
        assert_eq!(
            (
                op(&m, n.unmask).id.as_str(),
                &op(&m, n.unmask).attributes[..]
            ),
            (ops::UNMASK, &[8, 3, 7, 6, 1, 2, 3][..])
        );
        assert_eq!(n.unmask.0 as usize, m.graph.nodes.len() - 1);
        assert_eq!(
            m.rule_words(false),
            [0, 5, 7, 3, 7, 6, n.prompt.0, n.ids.0, n.unmask.0, 1, 2, 3]
        );
    }
}

#[test]
fn each_input_reads_its_own_step_a_weight_of_the_load_step_or_is_the_ids() {
    let m = BlockModel::new(small()).expect("a model");
    for (i, node) in m.graph.nodes.iter().enumerate() {
        for (k, x) in node.inputs.iter().enumerate() {
            if x.lo == 0 {
                assert_eq!((x.edge, x.hi), (0, Some(1)));
                assert!(x.source.base.0 < i as u64, "node {i} input {k}");
                assert_ne!(
                    x.source.base, m.nodes.prompt,
                    "a round has no prompt token of its own"
                );
                assert!(!m.graph.stages[STAGE_LOAD as usize]
                    .nodes
                    .contains(&x.source.base.0));
            } else if x.edge == LOAD_EDGE {
                assert_eq!((x.lo, x.hi), (1, Some(2)));
                assert_eq!(op(&m, x.source.base).id, ops::WEIGHT);
            } else {
                assert_eq!(i as u64, m.nodes.ids.0);
            }
        }
    }
    let ids = &m.graph.nodes[m.nodes.ids.0 as usize].inputs;
    let seen = |i: usize| (ids[i].source.base, ids[i].edge, ids[i].lo, ids[i].hi);
    assert_eq!(seen(0), (m.nodes.prompt, EDGE_PROMPT, 1, None));
    assert_eq!(seen(1), (m.nodes.unmask, EDGE_ROUND, 1, Some(2)));
}

#[test]
fn attention_is_full_and_leaves_marked_places_out() {
    let m = BlockModel::new(small()).expect("a model");
    let rows: Vec<_> = m.ops.iter().filter(|r| r.id == ops::ATTENTION).collect();
    assert_eq!(rows.len(), 1);
    // 8 places, 2 heads, 2 key heads, 4 numbers a head; mask 0, window 0, skip 1; f32.
    assert_eq!(rows[0].attributes, [8, 2, 2, 4, 0, 0, 1, 1]);
}

#[test]
fn each_weight_leaf_has_its_tensor() {
    let m = BlockModel::new(small()).expect("a model");
    let rows = m.weight_sources();
    assert_eq!(rows.len(), 2 + 9 * 2 + 2);
    for r in &rows {
        assert_eq!(
            r.tensors[0].shape.iter().product::<u64>(),
            m.graph.lens[r.node.0 as usize],
            "{:?}",
            r.tensors
        );
        assert_eq!(op(&m, r.node).id, ops::WEIGHT);
    }
}

#[test]
fn a_stage_has_every_node_its_nodes_read_at_their_own_step() {
    let m = BlockModel::new(small()).expect("a model");
    for s in &m.graph.stages {
        for n in &s.nodes {
            for x in m.graph.nodes[*n as usize]
                .inputs
                .iter()
                .filter(|x| x.lo == 0)
            {
                assert!(s.nodes.contains(&x.source.base.0));
            }
        }
    }
    let emitting: Vec<_> = m.graph.stages.iter().map(|s| s.outputs.len()).collect();
    assert_eq!(emitting, [0, 1, 0]);
}
