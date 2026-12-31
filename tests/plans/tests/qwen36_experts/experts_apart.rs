//! **The tiny Qwen3.6 with a tensor for each expert's gate, up and down product, from two files to
//! logits**: the lists of [`tensors`](coral_model_qwen36::graph::tensors), the engine's loader,
//! which finds and joins the tensors, and the walk of the graph ([`crate::reference`]), against the
//! authors' forward and the published code's own answers.
//!
//! The numbers are those of the published run, whose checkpoint has all experts of a layer in one
//! tensor: each tensor here is its part of that one. So a list in another order than the authors'
//! gives another model, and nothing but the logits says so.
use coral_plan_ir::each_part::Sequential;
use crate::reference::{
    by_graph, chain, config, far_from_published, walk, weights, worst, Authors, Row, TOKENS,
};
use coral_runtime_runner::loader::check_weights;
use coral_format_tensor::safetensors::Safetensors;
use coral_test_plans::libraries::LmLibrary;
use coral_model_qwen36::config::{Fp8Config, Qwen36Config};
use coral_model_qwen36::graph::{tensors, Qwen36Model, StoredLeaf};
use coral_plan_ir::plugin::Library;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_schema::data::{GraphWire, RegisteredSpecWire};
use coral_plan_schema::model::{ModelWire, CheckpointTensorWire, WeightSourceWire};
use coral_runtime_plugin::plugin::checkpoint::file::{CheckpointFile, StoredWeight};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_test_plans::checkpoint::file_with;
use std::collections::BTreeMap;

/// The model of the published run, its plan data, and a row for each leaf that names the tensors of
/// a checkpoint with its experts apart.
struct Tiny {
    model: Qwen36Model,
    graph: GraphWire,
    rows: Vec<WeightSourceWire>,
    /// The numbers of each tensor, by its name, as 32-bit floats hold them: of the checkpoint with
    /// its experts in one tensor, and of the one with a tensor each.
    joined: BTreeMap<String, Row>,
    apart: BTreeMap<String, Row>,
}

fn tiny() -> Tiny {
    let c = config();
    let model = Qwen36Model::new(c.clone()).expect("graph");
    let graph = model.step().graph_data(&model.graph).expect("plan data");
    // An FP8 checkpoint has its experts apart. The numbers here have no codes, so the scales are
    // left out.
    let own = tensors(&Qwen36Config {
        fp8: Some(Fp8Config {
            scale_block_shape: [8, 4],
            unconverted_modules: vec![],
        }),
        ..c.clone()
    });
    let own: Vec<CheckpointTensorWire> = own.into_iter().flat_map(|t| t.tensors).collect();
    // Each weight of this model with the tensors that hold it there: all experts of a layer in one
    // weight, the gates and ups or the downs.
    let lists = tensors(&c).into_iter().map(|leaf| {
        let all = &leaf.tensors[0].name;
        let Some((mlp, part)) = all.split_once(".experts.") else {
            return leaf;
        };
        let experts = format!("{mlp}.experts.");
        let holds = |t: &&CheckpointTensorWire| {
            t.name.starts_with(&experts) && t.name.contains(".down_proj.") == (part == "down_proj")
        };
        StoredLeaf {
            tensors: own.iter().filter(holds).cloned().collect(),
            scales: None,
        }
    });
    let row = |(t, node): (StoredLeaf, _)| WeightSourceWire {
        node,
        tensors: t.tensors,
        dtype: "F32".to_string(),
        codec: RegisteredSpecWire {
            id: "coral/f32".to_string(),
            attributes: vec![],
        },
        scales: None,
    };
    let rows = lists.zip(model.weights.iter().copied()).map(row).collect();
    let mut joined = weights(&c);
    joined
        .values_mut()
        .flatten()
        .for_each(|x| *x = f64::from(*x as f32));
    let mut apart = BTreeMap::new();
    let one = (c.experts.inner * c.hidden) as usize;
    for (name, all) in &joined {
        let Some((mlp, part)) = name.split_once(".experts.") else {
            apart.insert(name.clone(), all.clone());
            continue;
        };
        // In the joined tensor an expert's gate stands before its up, and the next expert after
        // them.
        for (at, own) in all.chunks(one).enumerate() {
            let (e, part) = match part {
                "gate_up_proj" => (at / 2, ["gate_proj", "up_proj"][at % 2]),
                part => (at, part),
            };
            apart.insert(format!("{mlp}.experts.{e}.{part}.weight"), own.to_vec());
        }
    }
    Tiny {
        model,
        graph,
        rows,
        joined,
        apart,
    }
}

impl Tiny {
    /// The numbers of each leaf as the loader reads them for the rows `asked`. The tensors of
    /// experts 1 and 3 and every up product stand in the second file.
    fn loaded(&self, asked: &[WeightSourceWire]) -> Vec<Row> {
        let model = |weights: &[WeightSourceWire]| {
            model_of(ModelWire {
                graph: self.graph.clone(),
                ops: self.model.graph.registered_specs(),
                decode: vec![],
                weights: weights.to_vec(),
                leaves: vec![],
            })
        };
        let (stored, asked) = (model(&self.rows).weights, model(asked));
        let second = |name: &str| {
            [".experts.1.", ".experts.3.", ".up_proj."]
                .iter()
                .any(|part| name.contains(part))
        };
        let (mut files, mut pins) = (vec![], vec![]);
        for part in [false, true] {
            let numbers = |name: &str| self.apart[name].iter().map(|x| *x as f32).collect();
            let (header, data) = file_with(&stored, |name| second(name) == part, numbers);
            let digest = file_digest(&[&header[..], &data[..]].concat());
            let Ok(file) = CheckpointFile::<Safetensors>::check(header, data, &digest) else {
                panic!("the file does not read")
            };
            files.push(file);
            pins.push(digest);
        }
        let at = check_weights::<Safetensors, <LmLibrary as Library>::Codecs, _>(
            &asked,
            &files,
            &pins,
            &Sequential,
        )
        .expect("the loader refuses nothing");
        let numbers = |i| -> Row {
            let stored =
                StoredWeight::of(&files, &pins, at.list(i)).expect("the places are in the files");
            let bytes = stored.pinned().bytes().to_vec();
            let (words, rest) = bytes.as_chunks::<4>();
            assert!(rest.is_empty());
            words
                .iter()
                .map(|w| f64::from(f32::from_le_bytes(*w)))
                .collect()
        };
        (0..at.count()).map(numbers).collect()
    }

    /// The row of the leaf that has the matrix `part` of expert 0 of layer `l`.
    fn list(&self, l: usize, part: &str) -> usize {
        let first = format!("model.language_model.layers.{l}.mlp.experts.0.{part}.weight");
        self.rows
            .iter()
            .position(|r| r.tensors[0].name == first)
            .expect("a list")
    }

    fn authors(&self) -> Vec<Row> {
        Authors {
            c: &self.model.config,
            w: &self.joined,
        }
        .logits(&TOKENS)
    }
}

#[test]
fn experts_apart_in_two_files_are_the_published_model() {
    let t = tiny();
    let experts = t.model.config.experts.count as usize;
    let long: Vec<usize> = t
        .rows
        .iter()
        .map(|r| r.tensors.len())
        .filter(|n| *n > 1)
        .collect();
    assert_eq!(long, [2 * experts, experts].repeat(4));
    let w = t.loaded(&t.rows);
    let err = worst(&by_graph(&t.model, &t.graph, &w, &TOKENS), &t.authors());
    println!("the loaded lists and the authors' forward differ by {err:e}");
    assert!(err < 1e-9, "{err}");
    let far = far_from_published(|all| by_graph(&t.model, &t.graph, &w, all));
    println!("the published code's leads and last logits differ by {far:e}");
    assert!(far < 1e-5, "{far}");
    // The authors' forward takes each expert's own tensors by their names, and gives the same.
    let by_name = Authors {
        c: &t.model.config,
        w: &t.apart,
    }
    .logits(&TOKENS);
    assert_eq!(by_name, t.authors());
}

/// **Planted: two experts exchanged in a list.** The loader takes it, and the logits are not the
/// model's. This is asked for every two experts of every layer that the words here are routed to:
/// in the gates and ups, in the downs, and in both, which gives each of the two the other's
/// matrices whole.
#[test]
fn two_experts_exchanged_in_a_list_give_other_logits() {
    let t = tiny();
    let right = t.authors();
    let steps = walk(
        &t.model,
        &t.graph,
        &t.loaded(&t.rows),
        &TOKENS,
        &chain(TOKENS.len()),
        0,
    );
    let mut plants = 0;
    for (l, layer) in t.model.layers.iter().enumerate() {
        let taken: Vec<f64> = steps[layer.experts.ids.0 as usize].concat();
        let taken: Vec<usize> = (0..t.model.config.experts.count as usize)
            .filter(|e| taken.contains(&(*e as f64)))
            .collect();
        assert!(
            taken.len() >= 2,
            "layer {l} takes the experts {taken:?} alone"
        );
        let (inside, down) = (t.list(l, "gate_proj"), t.list(l, "down_proj"));
        for (a, b) in taken
            .iter()
            .flat_map(|a| taken.iter().map(move |b| (*a, *b)))
            .filter(|(a, b)| a < b)
        {
            for (what, lists) in [
                ("gate and up", &[inside][..]),
                ("down", &[down]),
                ("all three", &[inside, down]),
            ] {
                let mut sources = t.rows.clone();
                for list in lists {
                    let each = sources[*list].tensors.len() / t.model.config.experts.count as usize;
                    (0..each).for_each(|part| {
                        sources[*list]
                            .tensors
                            .swap(a * each + part, b * each + part)
                    });
                }
                let err = worst(
                    &by_graph(&t.model, &t.graph, &t.loaded(&sources), &TOKENS),
                    &right,
                );
                println!("layer {l}, experts {a} and {b}, {what}: {err:.4}");
                assert!(err > 1e-3, "layer {l}, experts {a} and {b}, {what}: {err}");
                plants += 1;
            }
        }
    }
    assert!(plants >= 4 * 3, "{plants}");
}
