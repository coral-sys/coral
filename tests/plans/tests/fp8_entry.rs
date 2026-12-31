//! The load plan's entry fact about a weight of FP8 codes and scales: one host buffer has the codes
//! and after them the scales as 32-bit floats, and the fact's view reads each code beside the scale
//! of its block. The view is checked against the weight's row, and every other reading is refused
//! by name.
#![allow(clippy::unwrap_used, reason = "test helpers fail the test loudly")]
use coral_plan_ir::each_part::Sequential;
use coral_runtime_runner::loader::check_weights;
use coral_runtime_runner::loader::entry::{check_entry, ArrayLayout, EntryFactRefusal};
use coral_format_tensor::numeric::{Bf16, F32};
use coral_format_tensor::quant::{e4m3_number, Fp8E4m3, Fp8E4m3Blk, Fp8E5m2Blk};
use coral_format_tensor::safetensors::Safetensors;
use coral_graph_ir::data::{GraphData, PaddingSpecData, NodeIdData, RegisteredSpec};
use coral_plan_ir::data::{AffineData, AssertData, CellData, LinearData, TargetData, VarData, ViewData};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::BufferIx;
use coral_graph_ir::list;
use coral_plan_ir::model::{ModelData, WeightScalesData, CheckpointTensorData, WeightSourceData};
use coral_runtime_plugin::plugin::checkpoint::file::{CheckpointFile, StoredWeight};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;

type Formats = list![Bf16, F32, Fp8E4m3, Fp8E4m3Blk, Fp8E5m2Blk];

/// Two tensors of 4 x 6 codes, one after another, with 2 x 2 scales each: blocks of 2 x 3.
const COLS: i64 = 6;
const COUNT: i64 = 48;

/// Tensor `p` of the codes: numbers, both signs, no code twice.
fn codes(p: u8) -> Vec<u8> {
    (0..24)
        .map(|k| 24 * p + k + if k % 2 == 0 { 0x80 } else { 0 })
        .collect()
}

/// The scales of tensor `p`, as 32-bit floats that 16 bits hold.
fn scales(p: usize) -> [f32; 4] {
    [[1.0, -2.5, 0.375, 96.0], [0.5, 3.0, -0.0078125, 7.0]][p]
}

fn scale_bytes(p: usize, wide: bool) -> Vec<u8> {
    let bytes = |x: &f32| {
        if wide {
            x.to_le_bytes().to_vec()
        } else {
            x.to_le_bytes()[2..].to_vec()
        }
    };
    scales(p).iter().flat_map(bytes).collect()
}

/// The file, its digest, and the model whose one weight is the eight rows of codes in two tensors,
/// the first of `first` rows, a number of whole blocks: `wide`, the file has 32-bit scales, else
/// 16-bit ones.
fn stored(wide: bool, first: usize) -> (CheckpointFile<Safetensors>, [u8; 32], ModelData) {
    let dtype = if wide { "F32" } else { "BF16" };
    let (mut entries, mut data) = (vec![], vec![]);
    let (all, theirs) = (
        [codes(0), codes(1)].concat(),
        [scale_bytes(0, wide), scale_bytes(1, wide)].concat(),
    );
    let (of, scales_of) = (
        all.split_at(6 * first),
        theirs.split_at(theirs.len() / 4 * (first / 2)),
    );
    let rows = [first as u64, 8 - first as u64];
    for (p, codes, scales) in [(0, of.0, scales_of.0), (1, of.1, scales_of.1)] {
        let shapes = (format!("{},6", rows[p]), format!("{},2", rows[p] / 2));
        for (name, dtype, shape, bytes) in [
            ("w", "F8_E4M3", shapes.0, codes),
            ("s", dtype, shapes.1, scales),
        ] {
            let at = data.len();
            data.extend(bytes);
            let end = data.len();
            entries.push(format!(
                r#""{name}{p}":{{"dtype":"{dtype}","shape":[{shape}],"data_offsets":[{at},{end}]}}"#
            ));
        }
    }
    let json = format!("{{{}}}", entries.join(",")).into_bytes();
    let header = [(json.len() as u64).to_le_bytes().as_slice(), &json].concat();
    let digest = file_digest(&[header.as_slice(), &data].concat());
    let named = |of: &str, block: u64, cols: u64| {
        let tensor = |p: usize| CheckpointTensorData {
            name: format!("{of}{p}"),
            shape: vec![rows[p] / block, cols],
        };
        vec![tensor(0), tensor(1)]
    };
    let source = WeightSourceData {
        node: NodeIx(0),
        tensors: named("w", 1, 6),
        dtype: "F8_E4M3".to_string(),
        codec: coded(if wide { 0 } else { 2 }),
        scales: Some(WeightScalesData {
            tensors: named("s", 2, 2),
            dtype: dtype.to_string(),
            block_rows: 2,
            block_cols: 3,
        }),
    };
    let hist = PaddingSpecData {
        pad: None,
        padded: vec![],
    };
    let graph = GraphData {
        nodes: vec![],
        kinds: vec![],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![],
        padding: hist,
    };
    let model = ModelData {
        graph,
        ops: vec![],
        decode: vec![],
        weights: vec![source],
        leaves: vec![],
    };
    (
        CheckpointFile::check(header, data, &digest).unwrap(),
        digest,
        model,
    )
}

/// FP8 codes with a scale of this kind for each block: 0 a 32-bit float, 1 a power of two, 2 a
/// 16-bit float.
fn coded(kind: u64) -> RegisteredSpec {
    RegisteredSpec {
        id: "coral/fp8-e4m3-blk".to_string(),
        attributes: vec![kind],
    }
}

fn linear(constant: i64, terms: &[(i64, u64)]) -> LinearData {
    LinearData {
        constant,
        terms: terms.iter().map(|(k, d)| (*k, VarData::Dim(*d))).collect(),
        stride_terms: vec![],
    }
}

fn term(constant: i64, terms: &[(i64, u64)]) -> AffineData {
    AffineData {
        linear: linear(constant, terms),
        words: vec![],
    }
}

/// The view that reads the weight right, with blocks of `rows` x `cols`: element, row and column,
/// the row's block and place, the column's.
fn view(rows: i64, cols: i64) -> ViewData {
    let bounds = [
        1,
        1,
        COUNT,
        COUNT / COLS,
        COLS,
        (COUNT / COLS + rows - 1) / rows,
        rows,
        (COLS + cols - 1) / cols,
        cols,
    ];
    let split = |x, at, size: i64| {
        [
            term(0, &[(1, x), (-size, at), (-1, at + 1)]),
            term(0, &[(-1, x), (size, at), (1, at + 1)]),
        ]
    };
    ViewData {
        rank: 9,
        bounds: bounds.map(|b| linear(b, &[])).to_vec(),
        guards: [split(2, 3, COLS), split(3, 5, rows), split(4, 7, cols)].concat(),
        cells: vec![
            CellData {
                buffer: BufferIx(5),
                offset: term(0, &[(1, 2)]),
                width: 1,
            },
            CellData {
                buffer: BufferIx(5),
                offset: term(COUNT, &[(8, 5), (4, 7)]),
                width: 4,
            },
        ],
        write_units: vec![],
        codec: 1,
        lane: linear(0, &[]),
    }
}

/// What the entry check says of the fact with this view, and the buffer's bytes that go with it.
fn checked(
    wide: bool,
    v: ViewData,
    table: &[RegisteredSpec],
) -> Result<(ArrayLayout, Vec<u8>), EntryFactRefusal> {
    checked_cut(wide, 4, v, table)
}

/// The same with `first` rows of codes in the first tensor.
fn checked_cut(
    wide: bool,
    first: usize,
    v: ViewData,
    table: &[RegisteredSpec],
) -> Result<(ArrayLayout, Vec<u8>), EntryFactRefusal> {
    let (file, pin, model) = stored(wide, first);
    let (files, pins) = ([file], [pin]);
    let at = check_weights::<Safetensors, Formats, _>(&model, &files, &pins, &Sequential).unwrap();
    let target = TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: term(-1, &[]),
        index: term(0, &[]),
        element: term(0, &[(1, 2)]),
        pin: None,
    };
    let entry = [AssertData::Stores { view: v, target }];
    let (_, l) = check_entry::<_, Formats>(&entry, &model, &files, &at, table)
        .map_err(|(_, why)| why)?
        .remove(0);
    let made = &l.scales.as_ref().unwrap().bytes;
    let bytes = StoredWeight::with_made(&files, &pins, &at.list(0)[..2], made.clone())
        .unwrap()
        .pinned()
        .bytes()
        .to_vec();
    Ok((l, bytes))
}

fn refusal(change: impl Fn(&mut ViewData)) -> Option<EntryFactRefusal> {
    let mut v = view(2, 3);
    change(&mut v);
    checked(false, v, &[coded(2), coded(0), coded(1)]).err()
}

/// The buffer has the codes, then the scales as 32-bit floats, whichever form the file has; and at
/// the view's places each element is its code times the scale of its block.
#[test]
fn the_buffer_has_codes_and_32_bit_scales_and_the_view_reads_the_weight() {
    let image = [
        codes(0),
        codes(1),
        scale_bytes(0, true),
        scale_bytes(1, true),
    ]
    .concat();
    for wide in [false, true] {
        let (l, bytes) = checked(wide, view(2, 3), &[coded(2), coded(0)]).unwrap();
        assert_eq!((l.buffer, l.width, l.count, l.key), (5, 1, 48, (-1, 0)));
        assert_eq!(bytes, image, "the file's scales have 32 bits: {wide}");
    }
    let number = |code: u8| {
        let (neg, count, e) = e4m3_number(code).unwrap();
        f64::from(count) * 2f64.powi(e) * if neg { -1.0 } else { 1.0 }
    };
    for e in 0..48 {
        let (row, col) = (e / 6, e % 6);
        // The view's places: code e, and the scale of row block row / 2 and column block col / 3,
        // two scales a row of blocks.
        let at = 48 + 8 * (row / 2) + 4 * (col / 3);
        let read =
            number(image[e]) * f64::from(f32::from_le_bytes(image[at..at + 4].try_into().unwrap()));
        let (p, k) = (e / 24, e % 24);
        let want = number(codes(u8::try_from(p).unwrap())[k])
            * f64::from(scales(p)[k / 6 / 2 * 2 + k % 6 / 3]);
        assert_eq!(read.to_bits(), want.to_bits(), "element {e}");
    }
}

/// **The two tensors may have different numbers of rows**: cut at any whole block, the same eight
/// rows give the same buffer and are read by the same view. Control: a view of six rows, as many as
/// the longer tensor has, is refused.
#[test]
fn tensors_of_different_row_counts_are_one_array() {
    let table = [coded(2), coded(0)];
    let of = |first| {
        checked_cut(false, first, view(2, 3), &table).map(|(l, bytes)| (l.width, l.count, bytes))
    };
    let even = of(4).unwrap();
    assert_eq!((even.0, even.1), (1, 48));
    for first in [2, 6] {
        assert_eq!(of(first).unwrap(), even, "{first} rows first");
        let mut short = view(2, 3);
        short.bounds[2].constant = 36;
        assert_eq!(
            checked_cut(false, first, short, &table).err(),
            Some(EntryFactRefusal::Size)
        );
    }
}

#[test]
fn every_other_reading_of_codes_and_scales_is_refused_by_name() {
    assert_eq!(refusal(|_| {}), None);
    // Blocks as many as the row's, of another size: 4 x 3 and 2 x 4 would give other elements.
    assert_eq!(
        refusal(|v| *v = view(4, 3)),
        Some(EntryFactRefusal::Blocks),
        "other rows of a block"
    );
    assert_eq!(
        refusal(|v| *v = view(2, 4)),
        Some(EntryFactRefusal::Blocks),
        "other columns of a block, as many blocks"
    );
    assert_eq!(
        refusal(|v| v.cells[1].offset.linear.terms[0].0 = 12),
        Some(EntryFactRefusal::Blocks),
        "three scales a row of blocks"
    );
    assert_eq!(
        refusal(|v| v.cells[1].offset.linear.constant = 52),
        Some(EntryFactRefusal::Blocks),
        "one scale late"
    );
    assert_eq!(
        refusal(|v| v.cells[1].offset.linear.constant = 0),
        Some(EntryFactRefusal::Blocks),
        "the codes as scales"
    );
    assert_eq!(
        refusal(|v| v.bounds[2].constant = 47),
        Some(EntryFactRefusal::Size),
        "one element short"
    );
    assert_eq!(
        refusal(|v| v.cells[1].buffer = BufferIx(6)),
        Some(EntryFactRefusal::View),
        "the scales in a buffer of their own"
    );
    assert_eq!(
        refusal(|v| v.cells[1].width = 2),
        Some(EntryFactRefusal::View),
        "half a scale"
    );
    assert_eq!(
        refusal(|v| v.cells[1].offset.linear.terms.swap(0, 1)),
        Some(EntryFactRefusal::View),
        "blocks of rows and columns exchanged"
    );
    assert_eq!(
        refusal(|v| v.guards.truncate(4)),
        Some(EntryFactRefusal::View),
        "a pair without its guards"
    );
    assert_eq!(
        refusal(|v| v.lane.constant = 1),
        Some(EntryFactRefusal::View),
        "another lane"
    );
    assert_eq!(
        refusal(|v| v.codec = 0),
        Some(EntryFactRefusal::Codec),
        "the form that only files have"
    );
    assert_eq!(
        refusal(|v| v.codec = 2),
        Some(EntryFactRefusal::Codec),
        "scales that are powers of two"
    );
    assert_eq!(
        refusal(|v| v.codec = 3),
        Some(EntryFactRefusal::Codec),
        "no such format"
    );
    // The codes alone, as a weight without scales is read.
    let plain = |v: &mut ViewData| {
        v.rank = 3;
        v.bounds.truncate(3);
        v.guards.clear();
        v.cells.truncate(1);
    };
    assert_eq!(
        refusal(plain),
        Some(EntryFactRefusal::View),
        "the codes alone"
    );
}
