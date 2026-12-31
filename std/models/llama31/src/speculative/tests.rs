use super::*;
use crate::drafter::PREFIX;
use crate::tests::{eight_b_text, reader};
use crate::ROPE_TABLE;
use coral_plan_schema::graph::{Kind, ModelGraph};
use coral_plan_schema::ids::NodeIxWire;
use crate::Llama31;
use coral_plan_schema::token_step::{Proposer, RegionWire, TokenFamily, TokenModel, TokenRule};

/// The two as the plan builder takes them.
fn both(mut source: ConfigReader) -> Result<(TokenModel, Proposer), ModelError> {
    let read = read_with_drafter(&mut source, 2_048)?;
    source.finish()?;
    Ok(read.joined().expect("a graph"))
}

/// The model's `config.json` with the drafter's published settings in it, as a served checkpoint
/// has them.
fn served() -> ConfigReader {
    let own = crate::drafter::tests::NEBIUS;
    reader(&eight_b_text().replacen('{', &format!("{{\"drafter\":{own},"), 1))
}

/// The nodes before the added ones are the model's, node for node, and read no added node; so are
/// its weights, its rule and its regions.
#[test]
fn the_model_with_its_drafter_is_the_model() {
    let alone = Llama31.read(reader(&eight_b_text())).expect("the model");
    let (with, drafter) = both(served()).expect("the model and its drafter");
    let nodes = alone.graph.nodes.len();
    assert_eq!(with.graph.nodes[..nodes], alone.graph.nodes);
    assert_eq!(with.graph.emitting, alone.graph.emitting);
    let behind = |g: &ModelGraph| {
        g.nodes[..nodes]
            .iter()
            .flat_map(|n| &n.inputs)
            .any(|(s, _)| s.0 >= nodes as u64)
    };
    assert!(!behind(&with.graph));
    assert_eq!(with.region_of[..nodes], alone.region_of);
    assert_eq!(with.region_of.len(), with.graph.nodes.len());
    let weights = alone.reference.data.weights.len();
    assert_eq!(
        with.reference.data.weights[..weights],
        alone.reference.data.weights
    );
    assert_eq!(with.reference.data.decode, alone.reference.data.decode);
    // One more region of the same pages: the drafter's layer has the model's heads.
    assert_eq!(with.regions[..alone.regions.len()], alone.regions);
    assert_eq!(with.regions.len(), alone.regions.len() + 1);
    assert_eq!(
        with.regions[32],
        RegionWire {
            has_stated_values: false,
            ..alone.regions[0]
        }
    );

    // Its first row is the last of the added nodes that are no weights, and a row of the model's
    // width.
    let added: Vec<_> = (nodes as u64..with.graph.nodes.len() as u64)
        .map(NodeIxWire)
        .collect();
    let computed: Vec<_> = added
        .iter()
        .filter(|n| with.graph.kind(**n) != Kind::Weight)
        .collect();
    assert_eq!(
        (computed.len(), computed.last()),
        (3, Some(&&drafter.start_node))
    );
    assert_eq!(with.graph.nodes[drafter.start_node.0 as usize].len, 4_096);
}

/// The parts name leaves that the model holds, of the same length. Only the embedding table is the
/// model's own; every other tensor is the drafter's, each once.
#[test]
fn the_parts_read_the_drafters_own_tensors_and_the_models_embedding() {
    let (with, drafter) = both(served()).expect("the model and its drafter");
    let [keep, step] = &drafter.parts[..] else {
        panic!("{} parts", drafter.parts.len())
    };
    assert_eq!(
        (keep.tokens, step.tokens),
        (TokenRule::Every, TokenRule::One)
    );
    assert!(
        keep.pick.is_none()
            && keep.input_node == Some(keep.output_node)
            && keep.stored_nodes.len() == 2
    );
    assert_eq!(step.pick.map(|p| p.vocab), Some(128_256));
    let rows = &with.reference.data.weights;
    let name = |n: NodeIxWire| {
        rows.iter()
            .find(|w| w.node == n)
            .map(|w| &w.tensors[0].name[..])
            .expect("a weight")
    };
    for part in &drafter.parts {
        assert_eq!(
            part.weights.len(),
            part.graph
                .nodes
                .iter()
                .filter(|n| part.graph.ops[n.op].kind == Kind::Weight)
                .count()
        );
        for (leaf, held) in &part.weights {
            assert_eq!(
                part.graph.nodes[leaf.0 as usize].len,
                with.graph.nodes[held.0 as usize].len
            );
            assert!(
                name(*held) == "model.embed_tokens.weight" || name(*held).starts_with(PREFIX),
                "{}",
                name(*held)
            );
        }
        assert_eq!(part.region_by_node.len(), part.graph.nodes.len());
        assert!(part.region_by_node.iter().flatten().all(|r| *r == 32));
    }
    assert!(
        keep.weights
            .iter()
            .zip(&step.weights)
            .all(|(a, b)| a.1 == b.1),
        "the parts share their first leaves"
    );
    let own: Vec<&WeightSourceWire> = rows
        .iter()
        .filter(|w| w.tensors[0].name.starts_with(PREFIX))
        .collect();
    assert_eq!(
        own.len(),
        step.weights.len(),
        "all but the embedding, and the projection beside them"
    );
    assert_eq!(
        own[0].tensors[0].shape,
        Eagle3Start::tensor(&crate::tests::eight_b().config).shape
    );
    let of = |name: &str| {
        own.iter()
            .find(|w| w.tensors[0].name == name)
            .expect("a tensor")
    };
    assert_eq!(
        (&of(VOCABULARY).dtype[..], &of(VOCABULARY).codec.id[..]),
        ("I32", "coral/i32")
    );
    assert_eq!(
        (&of(ANGLES).dtype[..], &of(ANGLES).codec.id[..]),
        ("BF16", "coral/bf16")
    );
    assert_eq!(own.iter().filter(|w| w.dtype != "BF16").count(), 1);
}

/// Every key is read by one of the two: the plain model refuses the drafter's settings, and this
/// one a file without them or with a key that nobody reads. The drafter's table of angles is not
/// the model's.
#[test]
fn a_file_without_a_drafter_or_with_an_unread_key_is_refused() {
    assert!(matches!(Llama31.read(served()), Err(ModelError::Unread(_))));
    let missing = both(reader(&eight_b_text()))
        .map(|_| ())
        .expect_err("no drafter");
    assert_eq!(
        missing,
        ModelError::Missing("drafter.intermediate_size".into())
    );
    let more = eight_b_text().replacen(
        '{',
        &format!(
            "{{\"other\":1,\"drafter\":{},",
            crate::drafter::tests::NEBIUS
        ),
        1,
    );
    assert_eq!(
        both(reader(&more)).map(|_| ()).expect_err("other"),
        ModelError::Unread(vec!["other".into()])
    );

    let short = |text: String| {
        text.replacen(
            "\"max_position_embeddings\":131072",
            "\"max_position_embeddings\":64",
            1,
        )
    };
    let own = crate::drafter::tests::NEBIUS;
    let source = reader(&short(eight_b_text()).replacen('{', &format!("{{\"drafter\":{own},"), 1));
    let angles = drafter_angles(&mut source.clone(), 2_048).expect("a table");
    assert_eq!((angles.name, &angles.shape[..]), (ANGLES, &[64, 128][..]));
    let models = Llama31.tables(source.without(PREFIX)).expect("the model's");
    assert_eq!(
        (models.len(), models[0].name, &models[0].shape[..]),
        (1, ROPE_TABLE, &[64, 128][..])
    );
    assert_ne!(models[0].bytes, angles.bytes);
}
