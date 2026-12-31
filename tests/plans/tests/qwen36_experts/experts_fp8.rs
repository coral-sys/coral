//! **The tiny FP8 Qwen3.6 from two files of codes and scales to logits**: the rows of
//! [`Qwen36Model::weight_sources`], the engine's loader and the walk of the graph
//! ([`crate::reference`]), against the authors' forward, which takes each tensor's numbers by its
//! name.
//!
//! **The files say nothing of the rows**: which tensors are codes, their columns, their blocks and
//! the names of their scales are written out here after the authors' modules. So a row with a wrong
//! name or a wrong block reads other numbers than the forward has.
//!
//! An element is its code times the scale of its block, by the loader's own reading of both
//! ([`e4m3_number`], [`scale_index`]); the forward has them by arithmetic written here. The scales
//! are 32-bit floats; the published 16-bit ones are read in `fp8_weights.rs`. No kernel runs.
use coral_plan_ir::each_part::Sequential;
use crate::reference::{by_graph, chain, fp8_config, walk, weights, worst, Authors, Row, TOKENS};
use coral_runtime_runner::loader::{
    check_weights, scale_index, WeightSourceFault, WeightTensorRefusal, CheckpointWeightsRefusal,
};
use coral_format_tensor::numeric::{Bf16, F32};
use coral_format_tensor::quant::{e4m3_number, Fp8E4m3Blk};
use coral_format_tensor::safetensors::Safetensors;
use coral_model_qwen36::config::Qwen36Config;
use coral_model_qwen36::graph::{tensors, Qwen36Model};
use coral_graph_ir::list;
use coral_plan_ir::model::ModelData;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_schema::data::GraphWire;
use coral_plan_schema::model::{ModelWire, WeightSourceWire};
use coral_runtime_plugin::plugin::checkpoint::file::{CheckpointFile, StoredWeight};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use std::collections::BTreeMap;

type Formats = list![Bf16, F32, Fp8E4m3Blk];

/// A stored tensor: its dtype text, shape and bytes.
type Stored = (String, Vec<u64>, Vec<u8>);

/// The rows and the columns of a weight that have one scale: the configuration's
/// `weight_block_size`. The matrices of the lists have 8, 12, 24, 32, 44 and 192 rows, which are
/// whole blocks, as the published ones are: the tensors of a list follow each other block by block.
const BLOCK: [usize; 2] = [4, 4];

/// The columns of an FP8 weight, which are the numbers that its product reads. `None`: the
/// checkpoint has the tensor as floats.
fn columns(c: &Qwen36Config, name: &str) -> Option<usize> {
    let module = name.strip_suffix(".weight")?.rsplit('.').next()?;
    let columns = match module {
        "q_proj" | "k_proj" | "v_proj" | "in_proj_qkv" | "in_proj_z" | "gate_proj" | "up_proj" => {
            c.hidden
        }
        "o_proj" => c.attention.heads * c.attention.dim,
        "out_proj" => c.recurrent.v_heads * c.recurrent.value_dim,
        "down_proj" if name.contains(".shared_expert.") => c.experts.shared_inner,
        "down_proj" => c.experts.inner,
        _ => return None,
    };
    Some(columns as usize)
}

struct Tiny {
    model: Qwen36Model,
    graph: GraphWire,
    rows: Vec<WeightSourceWire>,
    stored: BTreeMap<String, Stored>,
    /// The numbers of each tensor that is no scale, by its name.
    numbers: BTreeMap<String, Row>,
}

fn floats(row: &[f64]) -> Vec<u8> {
    row.iter().flat_map(|x| (*x as f32).to_le_bytes()).collect()
}

/// The code for a number of [-0.5, 0.5): its sign, and a magnitude from 0.5 to 1.875, another for
/// each of 16 parts of the range.
fn coded(x: f64) -> (u8, f64) {
    let part = ((x.abs() * 32.0) as u8).min(15);
    let size = f64::from(8 + part % 8) / 8.0 * if part < 8 { 0.5 } else { 1.0 };
    (
        0x30 + part + if x < 0.0 { 0x80 } else { 0 },
        size.copysign(x),
    )
}

fn tiny() -> Tiny {
    let c = fp8_config();
    let model = Qwen36Model::new(c.clone()).expect("graph");
    let graph = model.step().graph_data(&model.graph).expect("plan data");
    let sources = model.weight_sources();
    assert_eq!(
        c.fp8.as_ref().expect("an FP8 checkpoint").scale_block_shape,
        BLOCK.map(|n| n as u64)
    );
    let (mut stored, mut numbers) = (BTreeMap::new(), BTreeMap::new());
    let made = weights(&c);
    let shapes = tensors(&c)
        .into_iter()
        .flat_map(|t| t.tensors)
        .map(|t| (t.name, t.shape));
    for (name, shape) in shapes {
        let made = &made[&name];
        let Some(cols) = columns(&c, &name) else {
            numbers.insert(
                name.clone(),
                made.iter().map(|x| f64::from(*x as f32)).collect::<Row>(),
            );
            stored.insert(name, ("F32".to_string(), shape, floats(made)));
            continue;
        };
        let [high, wide] = BLOCK;
        let (down, across) = ((made.len() / cols).div_ceil(high), cols.div_ceil(wide));
        // Scales from 0.05 to 0.8, another for each tensor and block.
        let scale = |b: usize| f64::from((0.05 + 0.75 * (made[7 * b % made.len()] + 0.5)) as f32);
        let scales: Row = (0..down * across).map(scale).collect();
        let codes: Vec<(u8, f64)> = made.iter().map(|x| coded(*x)).collect();
        let number = |(k, (_, x)): (usize, &(u8, f64))| {
            x * scales[k / cols / high * across + k % cols / wide]
        };
        numbers.insert(name.clone(), codes.iter().enumerate().map(number).collect());
        let shape_of = |shape: [usize; 2]| shape.map(|n| n as u64).to_vec();
        stored.insert(
            format!("{name}_scale_inv"),
            ("F32".to_string(), shape_of([down, across]), floats(&scales)),
        );
        let codes = codes.iter().map(|c| c.0).collect();
        stored.insert(
            name,
            (
                "F8_E4M3".to_string(),
                shape_of([made.len() / cols, cols]),
                codes,
            ),
        );
    }
    Tiny {
        model,
        graph,
        rows: sources,
        stored,
        numbers,
    }
}

/// The file of the tensors `these`, and its digest.
fn file<'a>(
    these: impl Iterator<Item = (&'a String, &'a Stored)>,
) -> (CheckpointFile<Safetensors>, [u8; 32]) {
    let (mut entries, mut data) = (vec![], vec![]);
    for (name, (dtype, shape, bytes)) in these {
        let at = data.len();
        data.extend(bytes);
        let shape = shape
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        entries.push(format!(
            r#""{name}":{{"dtype":"{dtype}","shape":[{shape}],"data_offsets":[{at},{}]}}"#,
            data.len()
        ));
    }
    let json = format!("{{{}}}", entries.join(",")).into_bytes();
    let header = [&(json.len() as u64).to_le_bytes()[..], &json].concat();
    let digest = file_digest(&[&header[..], &data].concat());
    let Ok(file) = CheckpointFile::check(header, data, &digest) else {
        panic!("the file does not read")
    };
    (file, digest)
}

impl Tiny {
    fn files(&self) -> (Vec<CheckpointFile<Safetensors>>, Vec<[u8; 32]>) {
        let second = |name: &str| {
            [".experts.1.", ".experts.3.", ".up_proj."]
                .iter()
                .any(|part| name.contains(part))
        };
        [false, true]
            .map(|part| file(self.stored.iter().filter(|(n, _)| second(n) == part)))
            .into_iter()
            .unzip()
    }

    fn asks(&self, asked: &[WeightSourceWire]) -> ModelData {
        model_of(ModelWire {
            graph: self.graph.clone(),
            ops: self.model.graph.registered_specs(),
            decode: vec![],
            weights: asked.to_vec(),
            leaves: vec![],
        })
    }

    /// The numbers of each leaf as the loader reads them for the rows `asked`. The tensors of
    /// experts 1 and 3 and every up product stand in the second file, codes and scales.
    fn loaded(&self, asked: &[WeightSourceWire]) -> Vec<Row> {
        let (files, pins) = self.files();
        let model = self.asks(asked);
        let at = check_weights::<Safetensors, Formats, _>(&model, &files, &pins, &Sequential)
            .expect("the loader refuses nothing");
        let bytes = |at: &[(usize, usize)]| {
            StoredWeight::of(&files, &pins, at)
                .expect("the places are in the files")
                .pinned()
                .bytes()
                .to_vec()
        };
        let read = |bytes: &[u8]| -> Row {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| f64::from(f32::from_le_bytes(*w)))
                .collect()
        };
        let leaf = |(i, source): (usize, &coral_plan_ir::model::WeightSourceData)| -> Row {
            let (own, scales) = at.list(i).split_at(source.tensors.len());
            let own = bytes(own);
            let Some(s) = &source.scales else {
                return read(&own);
            };
            let scales: Vec<Row> = scales.iter().map(|place| read(&bytes(&[*place]))).collect();
            // The tensor that each code is of, and its place there: the tensors of a list have rows
            // of their own.
            let places = source.tensors.iter().enumerate();
            let places =
                places.flat_map(|(i, t)| (0..t.shape.iter().product::<u64>()).map(move |k| (i, k)));
            let element = |(code, (i, k)): (&u8, (usize, u64))| {
                let (negative, count, e) = e4m3_number(*code).expect("a number");
                let size = f64::from(count) * 2f64.powi(e);
                (if negative { -size } else { size })
                    * scales[i][scale_index(source, s, i, k) as usize]
            };
            own.iter().zip(places).map(element).collect()
        };
        model.weights.iter().enumerate().map(leaf).collect()
    }
}

#[test]
fn codes_and_scales_from_two_files_are_the_authors_model() {
    let t = tiny();
    let experts = t.model.config.experts.count as usize;
    let long: Vec<usize> = t
        .rows
        .iter()
        .map(|r| r.tensors.len())
        .filter(|n| *n > 1)
        .collect();
    // The mixer's matrices, then the gates and ups of all experts and their downs, the shared one's
    // after the others.
    let layer = |mixer| [mixer, 2 * experts + 2, experts + 1];
    assert_eq!(long, [layer(2), layer(3), layer(2), layer(3)].concat());
    let authors = Authors {
        c: &t.model.config,
        w: &t.numbers,
    }
    .logits(&TOKENS);
    let err = worst(
        &by_graph(&t.model, &t.graph, &t.loaded(&t.rows), &TOKENS),
        &authors,
    );
    println!("the loaded codes and scales and the authors' forward differ by {err:e}");
    assert!(err < 1e-9, "{err}");
}

/// **Planted: two experts exchanged, in a list's codes and scales, and in its scales alone.** The
/// loader takes both, and the logits are not the model's. Every two experts of every layer that the
/// words here are routed to, and each of them with the shared one, in each of the layer's two
/// lists.
#[test]
fn two_experts_exchanged_in_codes_and_scales_or_in_scales_alone_give_other_logits() {
    let t = tiny();
    let authors = Authors {
        c: &t.model.config,
        w: &t.numbers,
    }
    .logits(&TOKENS);
    let steps = walk(
        &t.model,
        &t.graph,
        &t.loaded(&t.rows),
        &TOKENS,
        &chain(TOKENS.len()),
        0,
    );
    let count = t.model.config.experts.count as usize;
    let mut plants = 0;
    for (l, layer) in t.model.layers.iter().enumerate() {
        let taken: Vec<f64> = steps[layer.experts.ids.0 as usize].concat();
        let mut taken: Vec<usize> = (0..count)
            .filter(|e| taken.contains(&(*e as f64)))
            .collect();
        assert!(
            taken.len() >= 2,
            "layer {l} takes the experts {taken:?} alone"
        );
        // The shared expert stands after the last one, with tensors of the same shapes, and every
        // word goes through it.
        taken.push(count);
        for (a, b) in taken
            .iter()
            .flat_map(|a| taken.iter().map(move |b| (*a, *b)))
            .filter(|(a, b)| a < b)
        {
            for (part, codes_too) in [
                ("gate_proj", true),
                ("gate_proj", false),
                ("down_proj", true),
                ("down_proj", false),
            ] {
                let first = format!("model.language_model.layers.{l}.mlp.experts.0.{part}.weight");
                let mut sources = t.rows.clone();
                let source = sources
                    .iter_mut()
                    .find(|r| r.tensors[0].name == first)
                    .expect("a list");
                let each = source.tensors.len() / (count + 1);
                for own in 0..each {
                    source
                        .scales
                        .as_mut()
                        .expect("scales")
                        .tensors
                        .swap(a * each + own, b * each + own);
                    if codes_too {
                        source.tensors.swap(a * each + own, b * each + own);
                    }
                }
                let err = worst(
                    &by_graph(&t.model, &t.graph, &t.loaded(&sources), &TOKENS),
                    &authors,
                );
                let what = format!(
                    "layer {l}, experts {a} and {b}, the list of {part}, codes too: {codes_too}"
                );
                println!("{what}: {err:.4}");
                assert!(err > 1e-3, "{what}: {err}");
                plants += 1;
            }
        }
    }
    assert!(plants >= 4 * 4 * 3, "{plants}");
}

/// The places of the rows of codes.
fn coded_rows(t: &Tiny) -> Vec<usize> {
    let rows: Vec<usize> = (0..t.rows.len())
        .filter(|i| t.rows[*i].scales.is_some())
        .collect();
    // The mixer's stack and its output, the gates and ups of all experts, and their downs.
    assert_eq!(rows.len(), 4 * 4);
    rows
}

/// **Planted: blocks of 8 rows on a list whose first matrix has 12 or 44**, with scales of the
/// shape that such blocks give. It ends inside a block and the next begins there, so the blocks of
/// the list are not those of the one array that a kernel reads. Refused by name, at the first
/// matrix. Control: the same block on the lists that begin with a matrix of 8 or of 192 rows is
/// refused for the file's scales alone, which have another shape.
#[test]
fn a_block_that_the_matrices_of_a_list_do_not_end_with_is_refused() {
    let t = tiny();
    let (files, pins) = t.files();
    let (mut cut, mut whole) = (0, 0);
    for at in coded_rows(&t)
        .into_iter()
        .filter(|i| t.rows[*i].tensors.len() > 1)
    {
        let mut sources = t.rows.clone();
        let high: Vec<u64> = sources[at].tensors.iter().map(|t| t.shape[0]).collect();
        let s = sources[at].scales.as_mut().expect("scales");
        s.block_rows = 8;
        s.tensors
            .iter_mut()
            .zip(&high)
            .for_each(|(t, high)| t.shape[0] = high.div_ceil(8));
        let high = high[0];
        let why =
            check_weights::<Safetensors, Formats, _>(&t.asks(&sources), &files, &pins, &Sequential)
                .err();
        if [12, 44].contains(&high) {
            assert_eq!(
                why,
                Some(CheckpointWeightsRefusal::Source(
                    at,
                    0,
                    WeightSourceFault::Blocks
                ))
            );
            cut += 1;
        } else {
            assert!([8, 192].contains(&high), "{high}");
            assert_eq!(
                why,
                Some(CheckpointWeightsRefusal::Scales(
                    at,
                    0,
                    WeightSourceFault::Tensor(WeightTensorRefusal::Shape)
                ))
            );
            whole += 1;
        }
    }
    assert_eq!(
        (cut, whole),
        (4 + 2, 4 + 2),
        "the downs and `qkv` with `z`; the gates and ups, and queries, keys and values"
    );
}

/// **Planted: a block one column wider than the checkpoint's, or one row higher**, which leaves the
/// tensor as many blocks as it has, so no shape tells. The loader takes the row, and the logits are
/// not the model's. In every row of codes.
#[test]
fn another_block_size_with_as_many_blocks_gives_other_logits() {
    let t = tiny();
    let authors = Authors {
        c: &t.model.config,
        w: &t.numbers,
    }
    .logits(&TOKENS);
    for at in coded_rows(&t) {
        let mut sources = t.rows.clone();
        let source = &mut sources[at];
        let (first, s) = (
            source.tensors[0].clone(),
            source.scales.as_mut().expect("scales"),
        );
        let blocks =
            |[high, wide]: [u64; 2]| [first.shape[0].div_ceil(high), first.shape[1].div_ceil(wide)];
        assert_eq!(
            ([s.block_rows, s.block_cols], &s.tensors[0].shape[..]),
            ([4, 4], &blocks([4, 4])[..])
        );
        let other = [[4, 5], [5, 4]]
            .into_iter()
            .find(|block| blocks(*block) == blocks([4, 4]));
        [s.block_rows, s.block_cols] =
            other.expect("a block that no shape tells from the right one");
        let what = format!("blocks of {other:?} in {}", first.name);
        let err = worst(
            &by_graph(&t.model, &t.graph, &t.loaded(&sources), &TOKENS),
            &authors,
        );
        println!("{what}: {err:.4}");
        assert!(err > 1e-3, "{what}: {err}");
    }
}

/// **Planted: the scales of two matrices of one weight exchanged**, whose tensors no shape tells
/// apart: of the keys and the values, and of the shared expert's gate and up. The experts' are
/// above.
#[test]
fn the_scales_of_two_matrices_of_one_shape_exchanged_give_other_logits() {
    let t = tiny();
    let authors = Authors {
        c: &t.model.config,
        w: &t.numbers,
    }
    .logits(&TOKENS);
    let mut plants = vec![];
    for (a, b) in [
        ("self_attn.k_proj", "self_attn.v_proj"),
        ("shared_expert.gate_proj", "shared_expert.up_proj"),
    ] {
        for at in coded_rows(&t) {
            let mut sources = t.rows.clone();
            let scales = &mut sources[at].scales.as_mut().expect("scales").tensors;
            let place = |of: &str| scales.iter().position(|s| s.name.contains(of));
            let (Some(i), Some(j)) = (place(a), place(b)) else {
                continue;
            };
            assert_eq!(scales[i].shape, scales[j].shape);
            scales.swap(i, j);
            let err = worst(
                &by_graph(&t.model, &t.graph, &t.loaded(&sources), &TOKENS),
                &authors,
            );
            println!("the scales of {a} and {b} in row {at} exchanged: {err:.4}");
            assert!(err > 1e-3, "{a} and {b}, row {at}: {err}");
            plants.push(a);
        }
    }
    assert_eq!(
        plants,
        [
            ["self_attn.k_proj"; 2].to_vec(),
            ["shared_expert.gate_proj"; 4].to_vec()
        ]
        .concat()
    );
}
