//! **The matrices of four experts, each a tensor of its own, as two weights for the kernel that
//! takes experts by number.** The loader finds and joins them;
//! [`expert_product`](coral_cpu_kernels) reads the joined bytes. The results are those of the same
//! numbers stored as two whole tensors, and those of a loop over the experts that a row takes.
//!
//! No plan runs here. A session whose plan reads such weights is the tiny DeepSeek's
//! (`tests/deepseek/session.rs`).
use coral_plan_ir::each_part::Sequential;
use coral_simulated_driver::device::{ArgKind, DeviceMem, KernelArg};
use coral_cpu_kernels::{codes, table};
use coral_runtime_runner::loader::{check_weights, WeightSourceFault, CheckpointWeightsRefusal};
use coral_format_tensor::safetensors::Safetensors;
use coral_test_plans::libraries::LmLibrary;
use coral_graph_ir::data::{GraphData, PaddingSpecData, RegisteredSpec};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::model::{ModelData, CheckpointTensorData, WeightSourceData};
use coral_plan_ir::plugin::Library;
use coral_runtime_plugin::plugin::checkpoint::file::{CheckpointFile, StoredWeight};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_test_plans::checkpoint::file_with;

/// The experts, and those that a row takes.
const EXPERTS: usize = 4;
const TAKEN: usize = 2;
/// The width of a row, and the numbers inside an expert.
const WIDTH: usize = 2;
const INSIDE: usize = 3;
/// Two rows, and the experts that each takes.
const ROWS: [[f32; WIDTH]; 2] = [[3.0, -1.0], [0.5, 2.0]];
const CHOICE: [[i64; TAKEN]; 2] = [[2, 0], [3, 1]];

/// Number `i` of matrix `part` of expert `e`: no two are alike.
fn number(e: usize, part: usize, i: usize) -> f32 {
    ((e * 41 + part * 17 + i * 7) % 29) as f32 / 8.0 - 1.5
}

/// A matrix of `INSIDE * WIDTH` numbers.
fn matrix(e: usize, part: usize) -> Vec<f32> {
    (0..INSIDE * WIDTH).map(|i| number(e, part, i)).collect()
}

fn row(node: u64, names: Vec<String>, shape: [usize; 2]) -> WeightSourceData {
    let codec = RegisteredSpec {
        id: "coral/f32".to_string(),
        attributes: vec![],
    };
    WeightSourceData {
        node: NodeIx(node),
        tensors: names
            .into_iter()
            .map(|name| CheckpointTensorData {
                name,
                shape: shape.map(|n| n as u64).to_vec(),
            })
            .collect(),
        dtype: "F32".to_string(),
        codec,
        scales: None,
    }
}

/// The name of a matrix, as the authors' files have it: the parts are the gate, the up and the down
/// product.
fn name(e: usize, part: usize) -> String {
    format!(
        "mlp.experts.{e}.{}.weight",
        ["gate_proj", "up_proj", "down_proj"][part]
    )
}

/// The gate and the up product of each expert in one list, and the down products in another.
fn lists() -> Vec<WeightSourceData> {
    let inside = (0..EXPERTS)
        .flat_map(|e| [name(e, 0), name(e, 1)])
        .collect();
    let down = (0..EXPERTS).map(|e| name(e, 2)).collect();
    vec![
        row(0, inside, [INSIDE, WIDTH]),
        row(1, down, [WIDTH, INSIDE]),
    ]
}

/// The same numbers as two whole tensors.
fn whole() -> Vec<WeightSourceData> {
    let (inside, down) = (
        vec!["whole.0.inside".to_string()],
        vec!["whole.1.down".to_string()],
    );
    vec![
        row(0, inside, [2 * EXPERTS * INSIDE, WIDTH]),
        row(1, down, [EXPERTS * WIDTH, INSIDE]),
    ]
}

/// The numbers of a tensor of either file.
fn values(of: &str) -> Vec<f32> {
    let all = |parts: &[usize]| {
        (0..EXPERTS)
            .flat_map(|e| parts.iter().flat_map(move |p| matrix(e, *p)))
            .collect()
    };
    match of {
        "whole.0.inside" => all(&[0, 1]),
        "whole.1.down" => all(&[2]),
        _ => {
            let at = |(e, p): &(usize, usize)| name(*e, *p) == of;
            let (e, p) = (0..EXPERTS)
                .flat_map(|e| (0..3).map(move |p| (e, p)))
                .find(at)
                .expect("a matrix");
            matrix(e, p)
        }
    }
}

/// The bytes of each weight of `sources`, whose tensors stand in two files: those of even experts
/// in the second. `asked`: the rows that the model gives.
fn loaded(
    sources: &[WeightSourceData],
    asked: Vec<WeightSourceData>,
) -> Result<Vec<Vec<u8>>, CheckpointWeightsRefusal> {
    let second = |name: &str| name.contains(".0.") || name.contains(".2.");
    let (mut files, mut pins) = (vec![], vec![]);
    for part in [false, true] {
        let (header, data) = file_with(sources, |name| second(name) == part, values);
        let digest = file_digest(&[&header[..], &data[..]].concat());
        let Ok(file) = CheckpointFile::<Safetensors>::check(header, data, &digest) else {
            panic!("the file does not read")
        };
        files.push(file);
        pins.push(digest);
    }
    let graph = GraphData {
        nodes: vec![],
        kinds: vec![],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![],
        padding: PaddingSpecData {
            pad: None,
            padded: vec![],
        },
    };
    let model = ModelData {
        graph,
        ops: vec![],
        decode: vec![],
        weights: asked,
        leaves: vec![],
    };
    let at = check_weights::<Safetensors, <LmLibrary as Library>::Codecs, _>(
        &model,
        &files,
        &pins,
        &Sequential,
    )?;
    let bytes = |i| {
        StoredWeight::of(&files, &pins, at.list(i))
            .expect("the places are in the files")
            .pinned()
            .bytes()
            .to_vec()
    };
    Ok((0..at.count()).map(bytes).collect())
}

fn numbers(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes")))
        .collect()
}

fn bytes(row: &[f32]) -> Vec<u8> {
    row.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// For each expert that a row takes, its block of `weight`, `out` rows of `inner`, times the row,
/// or, when `own`, times the expert's own row.
fn product(x: &[f32], weight: &[u8], [inner, out]: [usize; 2], own: bool) -> Vec<f32> {
    let code = codes()
        .find(|c| c.name == "expert_product")
        .expect("a kernel of this crate");
    let kernel = table()
        .expect("the table")
        .get(&code.digest())
        .expect("in the table");
    let ids = CHOICE
        .iter()
        .flatten()
        .flat_map(|id| id.to_le_bytes())
        .collect::<Vec<u8>>();
    let buffers = [
        bytes(x),
        ids,
        weight.to_vec(),
        vec![0; 4 * ROWS.len() * TAKEN * out],
    ];
    let mut mem = DeviceMem::new();
    let at = buffers.each_ref().map(|b| {
        let at = mem.alloc(b.len()).expect("room");
        mem.write(at, b).expect("in the buffer");
        at
    });
    let words = [TAKEN, inner, out, usize::from(own), 0, EXPERTS].map(|w| w as u64);
    let args: Vec<_> = (at.iter().map(|word| KernelArg {
        kind: ArgKind::Ptr,
        word: *word,
        width: 8,
    }))
    .chain(words.iter().map(|word| KernelArg {
        kind: ArgKind::Scalar,
        word: *word,
        width: 8,
    }))
    .collect();
    kernel([ROWS.len() as u32, 1, 1], [1; 3], &args, &mut mem).expect("it runs");
    numbers(&mem.read(at[3], buffers[3].len()).expect("the results"))
}

/// The gate times the up product, number by number: two halves of what the first weight gives for
/// one expert.
fn between(both: &[f32]) -> Vec<f32> {
    both.chunks(2 * INSIDE)
        .flat_map(|b| (0..INSIDE).map(|i| b[i] * b[INSIDE + i]))
        .collect()
}

/// What the taken experts give, by the kernel over the loaded weights.
fn by_kernel(weights: &[Vec<u8>]) -> Vec<f32> {
    let both = product(&ROWS.concat(), &weights[0], [WIDTH, 2 * INSIDE], false);
    product(&between(&both), &weights[1], [INSIDE, WIDTH], true)
}

/// The same by a loop that takes each expert's matrices by their names.
fn by_name() -> Vec<f32> {
    let times = |w: Vec<f32>, x: &[f32]| -> Vec<f32> {
        w.chunks(x.len())
            .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    };
    let mut out = vec![];
    for (x, taken) in ROWS.iter().zip(CHOICE) {
        for e in taken.map(|e| e as usize) {
            let (gate, up) = (times(values(&name(e, 0)), x), times(values(&name(e, 1)), x));
            let mid: Vec<f32> = gate.iter().zip(up).map(|(a, b)| a * b).collect();
            out.extend(times(values(&name(e, 2)), &mid));
        }
    }
    out
}

#[test]
fn experts_in_a_list_are_the_experts_in_one_tensor() {
    let listed = loaded(&lists(), lists()).expect("the weights are the files'");
    let one = loaded(&whole(), whole()).expect("the weights are the files'");
    assert_eq!(listed, one, "the bytes that the device gets");
    assert_eq!(by_kernel(&listed), by_kernel(&one));
    assert_eq!(by_kernel(&listed), by_name());
}

/// **No guarantee, but what is missing of one**: a list in which experts 1 and 2 have changed
/// places is taken, and its weight has other bytes. The order is the model's word, and only a test
/// against the authors' order can say that it is right.
#[test]
fn two_experts_exchanged_in_a_list_are_refused_by_nothing() {
    let mut exchanged = lists();
    exchanged[1].tensors.swap(1, 2);
    let (right, other) = (loaded(&lists(), lists()), loaded(&lists(), exchanged));
    let (right, other) = (
        right.expect("the weights are the files'"),
        other.expect("nothing to refuse"),
    );
    assert_eq!(right[0], other[0]);
    assert_ne!(right[1], other[1]);
    assert_ne!(by_kernel(&other), by_name());
}

/// Planted: the list has all gates first, then all ups, which is the order of another graph. Every
/// shape is right, so nothing refuses it, and the results are not the experts'. A list with a
/// matrix of another expert named twice is refused, with both places.
#[test]
fn another_order_gives_other_results_and_a_repeated_matrix_is_refused() {
    let mut other = lists();
    let gates_first = [0, 1]
        .into_iter()
        .flat_map(|part| (0..EXPERTS).map(move |e| name(e, part)));
    other[0]
        .tensors
        .iter_mut()
        .zip(gates_first)
        .for_each(|(t, name)| t.name = name);
    assert_ne!(
        by_kernel(&loaded(&lists(), other).expect("nothing to refuse")),
        by_name()
    );
    let mut twice = lists();
    twice[0].tensors[5].name = name(1, 0);
    assert_eq!(
        loaded(&lists(), twice),
        Err(CheckpointWeightsRefusal::Source(
            0,
            5,
            WeightSourceFault::Repeated(2)
        ))
    );
}
