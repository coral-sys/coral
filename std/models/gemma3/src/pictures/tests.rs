//! The model with both parts at its published sizes: the rule's words, the leaves and the names of
//! the weights, all from the published settings.
use super::{Gemma3Pictures, WithPictures, HALVES_WITH_PICTURES, PICTURE_EDGE};
use crate::graph::{gemma_ops, Gemma3Window, HALVES};
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::graph::Reach;
use coral_plan_schema::read_config::read_config;
use coral_plan_schema::token_step::{elements, ops, vocab_of, TokenFamily, STAGE_VALUE};
use std::collections::BTreeSet;

/// The published settings of Gemma 3 27B that Coral reads (`std/models/configs/README.md`).
const LARGE: &str = include_str!("../../../configs/gemma3_27b.config.json");

fn reader(text: &str) -> ConfigReader {
    read_config(text.as_bytes()).expect("a config.json")
}

fn large() -> WithPictures {
    WithPictures::read(&mut reader(LARGE)).expect("both parts")
}

/// The rule's words are the text's own, then one kind of auxiliary input: the bytes of three
/// channels of 896 rows and columns, at the 256 placeholder tokens after the vocabulary, all
/// computed together.
#[test]
fn the_rule_names_a_picture_behind_its_vocabulary() {
    let (m, text) = (large(), Gemma3Window.read(reader(LARGE)).expect("the text"));
    let (words, own) = (
        &m.text.reference.data.decode[0].attributes,
        &text.reference.data.decode[0].attributes,
    );
    assert_eq!(&words[..own.len()], &own[..]);
    let leaf = m.vision.picture.0;
    let kind = [
        PICTURE_EDGE,
        STAGE_VALUE,
        leaf,
        1,
        0,
        3,
        3,
        896,
        896,
        0,
        1,
        262_208,
        256,
        1,
    ];
    assert_eq!(words[own.len()..], kind);
    // The vocabulary size is read from both, and from words of no other length.
    assert_eq!(
        (vocab_of(words), vocab_of(own)),
        (Some(262_208), Some(262_208))
    );
    assert_eq!(vocab_of(&words[..words.len() - 1]), None);
    let many = |kinds: usize| [&own[..], &kind.repeat(kinds)].concat();
    assert_eq!(
        (vocab_of(&many(4)), vocab_of(&many(5))),
        (Some(262_208), None)
    );
}

/// The text's weights keep their leaves and names, and the picture part's come after them, each
/// once: 439 tensors of 846,120,672 bytes in bf16, as the headers of the published files have them.
#[test]
fn every_weight_has_its_published_name() {
    let (m, text) = (large(), Gemma3Window.read(reader(LARGE)).expect("the text"));
    let (all, own) = (&m.text.reference.data.weights, &text.reference.data.weights);
    let names = |w: &[coral_plan_schema::model::WeightSourceWire]| -> Vec<String> {
        w.iter()
            .flat_map(|r| r.tensors.iter().map(|t| t.name.clone()))
            .collect()
    };
    assert_eq!(names(&all[..own.len()]), names(own));
    let picture = &all[own.len()..];
    let bytes: u64 = picture
        .iter()
        .flat_map(|r| &r.tensors)
        .map(|t| 2 * elements(&t.shape))
        .sum();
    assert_eq!((picture.len(), bytes), (439, 846_120_672));
    assert!(picture.iter().all(|r| r.dtype == "BF16"));
    let found = names(all);
    assert_eq!(
        found.iter().collect::<BTreeSet<_>>().len(),
        found.len(),
        "a name stands twice"
    );
    assert!(names(picture)
        .iter()
        .all(|n| n.starts_with("vision_tower.") || n.starts_with("multi_modal_projector.")));
    assert_eq!(
        Gemma3Pictures.tables(reader(LARGE)),
        Gemma3Window.tables(reader(LARGE))
    );
}

/// **The text differs from that of a checkpoint without pictures in its first operator and in what
/// its attention is given**, and in nothing else.
#[test]
fn the_text_reads_a_picture_in_its_first_operator() {
    let (m, text) = (large(), Gemma3Window.read(reader(LARGE)).expect("the text"));
    let (g, own) = (&m.text.graph, &text.graph);
    let op = |g: &coral_plan_schema::graph::ModelGraph, n: usize| g.ops[g.nodes[n].op].clone();
    let mut others = vec![];
    for n in 0..own.nodes.len() {
        if (op(g, n), &g.nodes[n].inputs) != (op(own, n), &own.nodes[n].inputs) {
            others.push(op(g, n).id);
        }
    }
    let (first, layers) = others.split_first().expect("another first operator");
    assert_eq!(
        (first.as_str(), layers.len()),
        (ops::LOOKUP_OR_AUX_INPUT, 62)
    );
    assert!(layers.iter().all(|id| id == gemma_ops::ATTENTION_SCALED));
    assert_eq!(g.aux_inputs(), [m.vision.rows]);
    let reads = g
        .nodes
        .iter()
        .flat_map(|n| &n.inputs)
        .filter(|(_, r)| *r == Reach::AuxiliaryInput(PICTURE_EDGE))
        .count();
    assert_eq!(reads, 1);
    // Two GPUs compute that operator as they do the two that it replaces: each computes it whole.
    assert_eq!(HALVES_WITH_PICTURES[..HALVES.len()], HALVES);
    assert_eq!(
        HALVES_WITH_PICTURES[HALVES.len()].op,
        ops::LOOKUP_OR_AUX_INPUT
    );
}
