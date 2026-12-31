//! A weight in two tensors, FP8 codes and their scales, in safetensors files: what the loader
//! takes, what it refuses by name, and which scale belongs to which code, against a weight of a
//! published checkpoint.
#![allow(clippy::unwrap_used, reason = "test helpers fail the test loudly")]
use coral_plan_ir::each_part::Sequential;
use coral_runtime_runner::loader::{
    check_weights, scale_index, WeightSourceFault, WeightTensorRefusal, CheckpointWeightsRefusal,
};
use coral_format_tensor::numeric::{Bf16, F32};
use coral_format_tensor::quant::{e4m3_number, Fp8E4m3, Fp8E4m3Blk, Fp8E5m2Blk};
use coral_format_tensor::safetensors::Safetensors;
use coral_graph_ir::data::{GraphData, PaddingSpecData, RegisteredSpec};
use coral_graph_ir::ids::NodeIx;
use coral_graph_ir::list;
use coral_plan_ir::model::{ModelData, WeightScalesData, CheckpointTensorData, WeightSourceData};
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;

type Formats = list![Bf16, F32, Fp8E4m3, Fp8E4m3Blk, Fp8E5m2Blk];

/// A stored tensor: its name, dtype text, shape and bytes.
type Stored = (&'static str, &'static str, [u64; 2], Vec<u8>);

fn file(tensors: &[Stored]) -> (CheckpointFile<Safetensors>, [u8; 32]) {
    let (mut entries, mut data) = (vec![], vec![]);
    for (name, dtype, [rows, cols], bytes) in tensors {
        let at = data.len();
        data.extend(bytes);
        let end = data.len();
        entries.push(format!(
            r#""{name}":{{"dtype":"{dtype}","shape":[{rows},{cols}],"data_offsets":[{at},{end}]}}"#
        ));
    }
    let json = format!("{{{}}}", entries.join(",")).into_bytes();
    let header = [(json.len() as u64).to_le_bytes().as_slice(), &json].concat();
    let digest = file_digest(&[header.as_slice(), &data].concat());
    (
        CheckpointFile::check(header, data, &digest).unwrap(),
        digest,
    )
}

fn codec(id: &str) -> RegisteredSpec {
    RegisteredSpec {
        id: id.to_string(),
        attributes: vec![],
    }
}

/// FP8 codes with a scale of this kind for each block: 0 a 32-bit float, 1 a power of two, 2 a
/// 16-bit float.
fn coded(kind: u64) -> RegisteredSpec {
    RegisteredSpec {
        id: "coral/fp8-e4m3-blk".to_string(),
        attributes: vec![kind],
    }
}

fn tensor(name: &str, shape: [u64; 2]) -> CheckpointTensorData {
    CheckpointTensorData {
        name: name.to_string(),
        shape: shape.to_vec(),
    }
}

/// The row of a matrix of codes `w` whose scales `s` are 32-bit floats, one for each block.
fn row(shape: [u64; 2], scales: [u64; 2], block: [u64; 2]) -> WeightSourceData {
    let scales = WeightScalesData {
        tensors: vec![tensor("s", scales)],
        dtype: "F32".to_string(),
        block_rows: block[0],
        block_cols: block[1],
    };
    WeightSourceData {
        node: NodeIx(0),
        tensors: vec![tensor("w", shape)],
        dtype: "F8_E4M3".to_string(),
        codec: coded(0),
        scales: Some(scales),
    }
}

fn check(
    files: &[Vec<Stored>],
    source: WeightSourceData,
) -> Result<Vec<(usize, usize)>, CheckpointWeightsRefusal> {
    let (files, pins): (Vec<_>, Vec<_>) = files.iter().map(|f| file(f)).unzip();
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
    let m = ModelData {
        graph,
        ops: vec![],
        decode: vec![],
        weights: vec![source],
        leaves: vec![],
    };
    check_weights::<Safetensors, Formats, _>(&m, &files, &pins, &Sequential)
        .map(|at| at.list(0).to_vec())
}

/// 3 x 5 codes, all 1.0 but for `at`.
fn codes(at: usize, code: u8) -> Stored {
    codes_of(3, at, code)
}

/// The same with `rows` rows.
fn codes_of(rows: u64, at: usize, code: u8) -> Stored {
    let mut bytes = vec![0x38; 5 * usize::try_from(rows).unwrap()];
    bytes[at] = code;
    ("w", "F8_E4M3", [rows, 5], bytes)
}

/// 2 x 3 scales, all 3.0 but for `at`.
fn scales(at: usize, x: f32) -> Stored {
    let mut all = [3f32; 6];
    all[at] = x;
    (
        "s",
        "F32",
        [2, 3],
        all.iter().flat_map(|x| x.to_le_bytes()).collect(),
    )
}

fn small() -> WeightSourceData {
    row([3, 5], [2, 3], [2, 2])
}

/// A file lists its tensors by name, so `w` comes after `s` in one file. The places are those of
/// the codes, then of the scales.
#[test]
fn a_weight_in_two_tensors_is_taken_from_one_file_or_two() {
    assert_eq!(
        check(&[vec![codes(0, 0), scales(0, 0.0)]], small()),
        Ok(vec![(0, 1), (0, 0)])
    );
    assert_eq!(
        check(&[vec![scales(5, -2.5)], vec![codes(14, 0xfe)]], small()),
        Ok(vec![(1, 0), (0, 0)])
    );
    assert_eq!(
        check(&[vec![codes(0, 0x7e), scales(5, 2f32.powi(119))]], small()),
        Ok(vec![(0, 1), (0, 0)])
    );
}

#[test]
fn a_code_or_a_scale_that_is_no_number_or_too_large_is_refused() {
    for at in [0, 7, 14] {
        for code in [0x7f, 0xff] {
            assert_eq!(
                check(&[vec![codes(at, code), scales(0, 3.0)]], small()),
                Err(CheckpointWeightsRefusal::Source(
                    0,
                    0,
                    WeightSourceFault::NotFinite
                )),
                "{at} {code}"
            );
        }
    }
    let above = f32::from_bits(2f32.powi(119).to_bits() + 1);
    for x in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, above, -above] {
        for at in [0, 5] {
            let got = check(&[vec![codes(0, 0), scales(at, x)]], small());
            assert_eq!(
                got,
                Err(CheckpointWeightsRefusal::Scales(
                    0,
                    0,
                    WeightSourceFault::Above(at)
                )),
                "{x} at {at}"
            );
        }
    }
}

#[test]
fn scales_that_are_not_the_rows_are_refused_by_name() {
    let good = || vec![codes(0, 0), scales(0, 3.0)];
    let with = |change: fn(&mut WeightScalesData)| {
        let mut r = small();
        change(r.scales.as_mut().unwrap());
        check(&[good()], r)
    };
    let (scales_fault, blocks) = (
        |why| Err(CheckpointWeightsRefusal::Scales(0, 0, why)),
        Err(CheckpointWeightsRefusal::Source(
            0,
            0,
            WeightSourceFault::Blocks,
        )),
    );
    assert_eq!(
        with(|s| s.tensors[0].name = "t".to_string()),
        scales_fault(WeightSourceFault::Tensor(WeightTensorRefusal::Missing))
    );
    assert_eq!(
        with(|s| s.dtype = "BF16".to_string()),
        scales_fault(WeightSourceFault::Tensor(WeightTensorRefusal::Format))
    );
    assert_eq!(
        with(|s| s.tensors[0].shape = vec![3, 2]),
        blocks,
        "rows and columns swapped"
    );
    assert_eq!(
        with(|s| s.tensors[0].shape = vec![1, 3]),
        blocks,
        "one row short"
    );
    assert_eq!(
        with(|s| s.tensors[0].shape = vec![6]),
        blocks,
        "a list of scales"
    );
    assert_eq!(with(|s| s.block_rows = 0), blocks, "no block");
    assert_eq!(with(|s| s.block_cols = 1), blocks, "a smaller block");
    assert_eq!(
        with(|s| s.tensors.push(tensor("s", [2, 3]))),
        blocks,
        "more scales than codes"
    );
    assert_eq!(with(|s| s.tensors.clear()), blocks, "no scales");
    // The row is right, and the file holds one row of scales less.
    let short: Stored = ("s", "F32", [1, 3], vec![0; 12]);
    let got = check(&[vec![codes(0, 0), short]], small());
    assert_eq!(
        got,
        scales_fault(WeightSourceFault::Tensor(WeightTensorRefusal::Shape))
    );
    let twice = check(&[good(), vec![scales(0, 3.0)]], small());
    assert_eq!(
        twice,
        scales_fault(WeightSourceFault::Tensor(WeightTensorRefusal::Twice {
            first: 0,
            second: 1
        }))
    );
}

/// The row's codec reads a code and its scale, each of the width that the file has.
#[test]
fn a_codec_that_does_not_read_the_two_tensors_is_refused_by_name() {
    let with = |codec: RegisteredSpec, scales: Stored| {
        let mut r = small();
        r.scales.as_mut().unwrap().dtype = scales.1.to_string();
        r.codec = codec;
        check(&[vec![codes(0, 0), scales]], r)
    };
    let f32s = || scales(0, 3.0);
    // 3.0 in 16 bits, and in the last place `last`.
    let bf16s = |last: u16| {
        let all = [0x4040, 0x4040, 0x4040, 0x4040, 0x4040, last];
        (
            "s",
            "BF16",
            [2, 3],
            all.iter().flat_map(|x: &u16| x.to_le_bytes()).collect(),
        )
    };
    assert_eq!(with(coded(0), f32s()), Ok(vec![(0, 1), (0, 0)]));
    assert_eq!(with(coded(2), bf16s(0xC040)), Ok(vec![(0, 1), (0, 0)]));
    // 2^119 is taken, the next number and a NaN are not.
    assert_eq!(with(coded(2), bf16s(0x7B00)), Ok(vec![(0, 1), (0, 0)]));
    for last in [0x7B01, 0xFB01, 0x7F80, 0x7FC0] {
        assert_eq!(
            with(coded(2), bf16s(last)),
            Err(CheckpointWeightsRefusal::Scales(
                0,
                0,
                WeightSourceFault::Above(5)
            )),
            "{last:#06x}"
        );
    }
    for (codec, scales) in [(coded(2), f32s()), (coded(1), f32s()), (coded(0), bf16s(0))] {
        assert_eq!(
            with(codec, scales),
            Err(CheckpointWeightsRefusal::Scales(
                0,
                0,
                WeightSourceFault::Width
            ))
        );
    }
    assert_eq!(
        with(codec("coral/fp8-e4m3"), f32s()),
        Err(CheckpointWeightsRefusal::Source(
            0,
            0,
            WeightSourceFault::Width
        ))
    );
    assert_eq!(
        with(coded(3), f32s()),
        Err(CheckpointWeightsRefusal::Source(
            0,
            0,
            WeightSourceFault::Codec
        ))
    );
    assert_eq!(
        with(codec("coral/other"), f32s()),
        Err(CheckpointWeightsRefusal::Source(
            0,
            0,
            WeightSourceFault::Codec
        ))
    );
    // A format of two cells that has no check of its pairs: E5M2, whose largest code is 57,344. A
    // scale of 2^119, which E4M3 codes may have, would carry that beyond f32.
    let e5m2 = || RegisteredSpec {
        id: "coral/fp8-e5m2-blk".to_string(),
        attributes: vec![0],
    };
    for scales in [f32s(), scales(0, 2f32.powi(119))] {
        assert_eq!(
            with(e5m2(), scales),
            Err(CheckpointWeightsRefusal::Source(
                0,
                0,
                WeightSourceFault::FinitenessUnknown
            ))
        );
    }
}

/// Two tensors of codes with two of scales, in two files. The scales go by their place in the list:
/// tensor `p` of the codes has tensor `p` of the scales, and nothing refuses a list with the two
/// exchanged.
#[test]
fn each_tensor_of_codes_has_the_scales_of_its_place() {
    let named = |name, (_, dtype, shape, bytes): Stored| (name, dtype, shape, bytes);
    let files = |second| {
        [
            vec![named("s0", scales(0, 1.0)), named("w1", codes(1, 0))],
            vec![
                named("s1", scales(4, second)),
                named("w0", codes_of(4, 0, 0)),
            ],
        ]
    };
    let two = |codes: [&str; 2], scales: [&str; 2]| {
        let mut r = small();
        r.tensors = vec![tensor(codes[0], [4, 5]), tensor(codes[1], [3, 5])];
        r.scales.as_mut().unwrap().tensors = scales.map(|name| tensor(name, [2, 3])).into();
        r
    };
    let right = || two(["w0", "w1"], ["s0", "s1"]);
    assert_eq!(
        check(&files(2.0), right()),
        Ok(vec![(1, 1), (0, 1), (0, 0), (1, 0)])
    );
    assert_eq!(
        check(&files(2.0), two(["w0", "w1"], ["s1", "s0"])),
        Ok(vec![(1, 1), (0, 1), (1, 0), (0, 0)]),
        "the order is the model's word"
    );
    assert_eq!(
        check(&files(f32::NAN), right()),
        Err(CheckpointWeightsRefusal::Scales(
            0,
            1,
            WeightSourceFault::Above(4)
        ))
    );
    assert_eq!(
        check(&files(2.0), two(["w0", "w1"], ["s0", "s0"])),
        Err(CheckpointWeightsRefusal::Scales(
            0,
            1,
            WeightSourceFault::Repeated(0)
        ))
    );
    assert_eq!(
        check(&files(2.0), two(["w0", "w1"], ["s0", "s2"])),
        Err(CheckpointWeightsRefusal::Scales(
            0,
            1,
            WeightSourceFault::Tensor(WeightTensorRefusal::Missing)
        ))
    );
}

/// **The blocks of the tensors one after another are the blocks of the whole array**, or the row is
/// refused: a kernel reads one array of codes and one of scales. Planted: of seven rows of codes
/// the first tensor has three, which ends inside a block of two. It is named as tensor 0. Controls:
/// with four rows first it is taken, and the files of the refused row are whole.
#[test]
fn a_tensor_of_codes_that_ends_inside_a_block_with_another_after_it_is_refused() {
    let named = |name, (_, dtype, shape, bytes): Stored| (name, dtype, shape, bytes);
    let tried = |rows: [u64; 2]| {
        let mut r = small();
        r.tensors = vec![tensor("w0", [rows[0], 5]), tensor("w1", [rows[1], 5])];
        r.scales.as_mut().unwrap().tensors = vec![tensor("s0", [2, 3]), tensor("s1", [2, 3])];
        let files = [
            vec![named("s0", scales(0, 1.0)), named("s1", scales(0, 1.0))],
            vec![
                named("w0", codes_of(rows[0], 0, 0)),
                named("w1", codes_of(rows[1], 0, 0)),
            ],
        ];
        check(&files, r)
    };
    assert_eq!(tried([4, 3]), Ok(vec![(1, 0), (1, 1), (0, 0), (0, 1)]));
    assert_eq!(tried([4, 4]), Ok(vec![(1, 0), (1, 1), (0, 0), (0, 1)]));
    assert_eq!(
        tried([3, 4]),
        Err(CheckpointWeightsRefusal::Source(
            0,
            0,
            WeightSourceFault::Blocks
        ))
    );
}

/// The first FP8 weight of Qwen3.6-35B-A3B-FP8 (`layers.1.mlp.shared_expert.down_proj`, 2,048 x
/// 512, blocks of 128 x 128): its 64 scales as stored, and 72 of its elements, most beside the edge
/// of a block, each with its code and the bits of the f64 that `ml_dtypes` 0.7.0 gives for the code
/// times its `weight_scale_inv`.
const SAMPLE: &str = include_str!("fp8_weights.txt");

/// How many of the sample's elements are what the loader's reading gives, for blocks of `side` x
/// `side`.
fn sample_right(side: u64) -> (usize, usize) {
    let mut lines = SAMPLE.lines();
    let scales: Vec<f64> = lines.next().unwrap().split(' ').skip(1).map(bf16).collect();
    let mut r = row([2048, 512], [16, 4], [side, side]);
    let s = r.scales.take().unwrap();
    let mut counts = (0, 0);
    for line in lines {
        let n: Vec<u64> = line.split(' ').map(|x| x.parse().unwrap()).collect();
        let (neg, count, e) = e4m3_number(u8::try_from(n[2]).unwrap()).unwrap();
        let code = f64::from(count) * 2f64.powi(e) * if neg { -1.0 } else { 1.0 };
        let scale = scales[usize::try_from(scale_index(&r, &s, 0, n[0] * 512 + n[1])).unwrap()];
        counts.0 += usize::from((code * scale).to_bits() == n[3]);
        counts.1 += 1;
    }
    counts
}

/// A stored bf16 as the number it is.
fn bf16(bits: &str) -> f64 {
    f64::from(f32::from_bits(bits.parse::<u32>().unwrap() << 16))
}

#[test]
fn the_elements_of_a_published_weight_are_code_times_the_scale_of_its_block() {
    assert_eq!(sample_right(128), (72, 72));
}

/// Another block size gives other elements, and where the number of blocks stays the same the
/// shapes cannot tell: 130 for 128. (64 for 128 changes the number of blocks of every side above
/// 64.) So the row's block size has to be the checkpoint's own.
#[test]
fn a_wrong_block_size_with_the_same_number_of_blocks_gives_other_elements() {
    let (right, all) = sample_right(130);
    assert!(right < all, "{right} of {all}");
    let refused = |side| {
        let r = row([2048, 512], [16, 4], [side, side]);
        check(
            &[vec![
                ("w", "F8_E4M3", [2048, 512], vec![0; 2048 * 512]),
                ("s", "F32", [16, 4], vec![0; 256]),
            ]],
            r,
        )
    };
    assert_eq!(
        (refused(128), refused(130)),
        (Ok(vec![(0, 1), (0, 0)]), Ok(vec![(0, 1), (0, 0)]))
    );
    assert_eq!(
        (refused(64), refused(127)),
        (
            Err(CheckpointWeightsRefusal::Source(
                0,
                0,
                WeightSourceFault::Blocks
            )),
            Err(CheckpointWeightsRefusal::Source(
                0,
                0,
                WeightSourceFault::Blocks
            ))
        )
    );
}
