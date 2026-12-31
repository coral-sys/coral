//! **The weights of DeepSeek-V4-Flash as its file has them**: experts in FP4, two codes a byte
//! (`I8`), with a scale of a power of two (`F8_E8M0`) for 32 codes of a row. The loader takes the
//! bytes and the scales as two plain arrays, and an element is what this file's [`element`] says,
//! held against what the authors' own code (`inference/convert.py`) unpacks from the published
//! weights.
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "test helpers fail the test loudly"
)]
use coral_plan_ir::each_part::Sequential;
use coral_runtime_runner::loader::{
    check_weights, WeightSourceFault, WeightTensorRefusal, CheckpointWeightsRefusal,
};
use coral_format_tensor::numeric::U8;
use coral_format_tensor::quant::{e2m1_halves, e4m3_number, ue8m0_exponent, Fp8E4m3, Fp8E4m3Blk};
use coral_format_tensor::safetensors::Safetensors;
use coral_op_quant::humming::tiled_bytes::{codes_into, scales_into};
use coral_graph_ir::data::{GraphData, PaddingSpecData, RegisteredSpec};
use coral_graph_ir::ids::NodeIx;
use coral_graph_ir::list;
use coral_plan_ir::model::{ModelData, WeightScalesData, CheckpointTensorData, WeightSourceData};
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_tcb::digest::sha256;
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

type Formats = list![U8, Fp8E4m3, Fp8E4m3Blk];

/// The codes of a row that one scale covers.
const BLOCK: usize = 32;

/// How an element is read, and three ways to read it wrong.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Read {
    /// The low half of a byte is its first code, and the scale is that of the code's own block.
    Right,
    /// The high half is the first code.
    HalvesSwapped,
    /// The scale of the next block, the first one behind the last.
    NextScale,
    /// The scale's byte is read as an FP8 E4M3 number, the other format of one byte.
    ScaleAsE4m3,
}

fn power_of_two(e: i32) -> f64 {
    f64::from_bits(u64::try_from(1023 + e).unwrap() << 52)
}

/// Element `j` of a row whose codes are `bytes` and whose scales are `scales`.
fn element(bytes: &[u8], scales: &[u8], j: usize, how: Read) -> f64 {
    let second = (j % 2 == 1) != (how == Read::HalvesSwapped);
    let code = if second {
        bytes[j / 2] >> 4
    } else {
        bytes[j / 2] & 15
    };
    let (neg, halves) = e2m1_halves(code);
    let at = j / BLOCK + usize::from(how == Read::NextScale);
    let scale = scales[at % scales.len()];
    let scale = match how {
        Read::ScaleAsE4m3 => {
            e4m3_number(scale).map_or(f64::NAN, |(_, n, e)| f64::from(n) * power_of_two(e))
        }
        _ => power_of_two(ue8m0_exponent(scale).unwrap()),
    };
    let size = f64::from(halves) * 0.5 * scale;
    // The authors' table has a plain 0 for the code of minus zero.
    if neg && halves > 0 {
        -size
    } else {
        size
    }
}

/// Four rows of `layers.21.ffn.experts.137.w1` of the published file: the first 64 bytes and 4
/// scales of each, and the f64 bits of the 128 elements that the authors' code gives.
const SAMPLE: &str = include_str!("fp4_weights.txt");

fn hex(text: &str) -> Vec<u8> {
    (0..text.len() / 2)
        .map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

/// How many of the sample's elements `how` reads as the authors' code does, and how many there are.
fn sample_right(how: Read) -> (usize, usize) {
    let mut counts = (0, 0);
    for line in SAMPLE.lines() {
        let words: Vec<&str> = line.split(' ').collect();
        assert_eq!(
            (words[0], words[2], words[4], words[6]),
            ("row", "bytes", "scales", "bits")
        );
        let (bytes, scales, want) = (hex(words[3]), hex(words[5]), &words[7..]);
        assert_eq!((bytes.len(), scales.len(), want.len()), (64, 4, 128));
        for (j, bits) in want.iter().enumerate() {
            let got = element(&bytes, &scales, j, how);
            counts.0 += usize::from(got.to_bits() == u64::from_str_radix(bits, 16).unwrap());
            counts.1 += 1;
        }
    }
    counts
}

#[test]
fn the_elements_of_a_published_expert_are_those_of_the_authors_code() {
    assert_eq!(sample_right(Read::Right), (512, 512));
}

#[test]
fn a_wrong_reading_gives_other_elements() {
    for how in [Read::HalvesSwapped, Read::NextScale, Read::ScaleAsE4m3] {
        let (right, all) = sample_right(how);
        assert!(all == 512 && right < 400, "{how:?}: {right} of {all}");
    }
}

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

fn row(name: &str, shape: [u64; 2], dtype: &str, codec: &str, words: Vec<u64>) -> WeightSourceData {
    WeightSourceData {
        node: NodeIx(0),
        tensors: vec![CheckpointTensorData {
            name: name.to_string(),
            shape: shape.to_vec(),
        }],
        dtype: dtype.to_string(),
        codec: RegisteredSpec {
            id: codec.to_string(),
            attributes: words,
        },
        scales: None,
    }
}

fn check(tensors: &[Stored], source: WeightSourceData) -> Result<usize, CheckpointWeightsRefusal> {
    let (file, pin) = file(tensors);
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
    check_weights::<Safetensors, Formats, _>(&m, &[file], &[pin], &Sequential)
        .map(|at| at.list(0).len())
}

/// 2 x 64 codes in 2 x 32 bytes, and a scale for each 32 codes, of which the last is `last`.
fn expert(scales: &'static str, last: u8) -> Vec<Stored> {
    vec![
        ("s", scales, [2, 2], vec![119, 120, 121, last]),
        ("w", "I8", [2, 32], (0..64).map(|x| x * 3).collect()),
    ]
}

/// The two leaves of an expert are taken, each by its own text and as plain bytes. A file is
/// refused whose scales are of the other format of one byte, or whose shape is another.
#[test]
fn the_bytes_and_the_scales_of_an_expert_are_taken_as_two_arrays() {
    let codes = |dtype, codec| row("w", [2, 32], dtype, codec, vec![]);
    let scales = |shape| row("s", shape, "F8_E8M0", "coral/u8", vec![]);
    let fault = |why| Err(CheckpointWeightsRefusal::Source(0, 0, why));
    assert_eq!(
        check(&expert("F8_E8M0", 122), codes("I8", "coral/u8")),
        Ok(1)
    );
    assert_eq!(check(&expert("F8_E8M0", 122), scales([2, 2])), Ok(1));
    // A byte is a number whatever it names: that 255 is no scale is the operator's to say, and that
    // of the function that lays the scales for the product.
    assert_eq!(check(&expert("F8_E8M0", 255), scales([2, 2])), Ok(1));
    assert_eq!(
        check(&expert("F8_E4M3", 122), scales([2, 2])),
        fault(WeightSourceFault::Tensor(WeightTensorRefusal::Format))
    );
    assert_eq!(
        check(&expert("F8_E8M0", 122), scales([4, 1])),
        fault(WeightSourceFault::Tensor(WeightTensorRefusal::Shape))
    );
    // The shape of the elements is not that of the bytes.
    let elements = row("w", [2, 64], "I8", "coral/u8", vec![]);
    assert_eq!(
        check(&expert("F8_E8M0", 122), elements),
        fault(WeightSourceFault::Tensor(WeightTensorRefusal::Shape))
    );
    assert_eq!(
        check(&expert("F8_E8M0", 122), codes("U8", "coral/u8")),
        fault(WeightSourceFault::Tensor(WeightTensorRefusal::Format))
    );
}

/// The FP8 weights of the same file: codes beside scales of a power of two, up to `2^119`.
#[test]
fn fp8_codes_beside_scales_of_a_power_of_two_are_taken() {
    let tried = |last: u8, dtype: &str| {
        let mut r = row("w", [3, 5], "F8_E4M3", "coral/fp8-e4m3-blk", vec![1]);
        let tensors = vec![CheckpointTensorData {
            name: "s".to_string(),
            shape: vec![2, 3],
        }];
        r.scales = Some(WeightScalesData {
            tensors,
            dtype: dtype.to_string(),
            block_rows: 2,
            block_cols: 2,
        });
        let s = ("s", "F8_E8M0", [2, 3], vec![0, 119, 120, 121, 122, last]);
        check(&[s, ("w", "F8_E4M3", [3, 5], vec![0x7e; 15])], r)
    };
    let refused = |why| Err(CheckpointWeightsRefusal::Scales(0, 0, why));
    assert_eq!(tried(246, "F8_E8M0"), Ok(2));
    assert_eq!(tried(247, "F8_E8M0"), refused(WeightSourceFault::Above(5)));
    assert_eq!(tried(255, "F8_E8M0"), refused(WeightSourceFault::Above(5)));
    assert_eq!(
        tried(246, "I8"),
        refused(WeightSourceFault::Tensor(WeightTensorRefusal::Format))
    );
}

/// The folder with the published file's own bytes, which `DS4_REAL` names: `headers/<file>.header`
/// (the length and the JSON), `sizes` (a file's name and length a line), a real expert's tensors
/// and `authors.txt`, what the authors' code says of them.
fn real() -> PathBuf {
    PathBuf::from(std::env::var_os("DS4_REAL").expect("DS4_REAL names the folder"))
}

fn text(at: &Path) -> String {
    std::fs::read_to_string(at).unwrap()
}

fn sha(bytes: &[u8]) -> String {
    sha256(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// Every header of the published checkpoint opens, and its tensors are as many of each dtype as
/// were counted by another program.
#[test]
#[ignore = "reads the published checkpoint's headers from the folder DS4_REAL"]
fn every_real_header_opens() {
    let (mut files, mut by) = (0, BTreeMap::<String, usize>::new());
    for line in text(&real().join("sizes")).lines() {
        let (name, len) = line.split_once(' ').unwrap();
        let header = std::fs::read(real().join("headers").join(format!("{name}.header"))).unwrap();
        for t in Safetensors::open(&header, len.parse().unwrap())
            .unwrap_or_else(|e| panic!("{name}: {e:?}"))
        {
            *by.entry(String::from_utf8(t.dtype).unwrap()).or_default() += 1;
        }
        files += 1;
    }
    let want = [
        ("BF16", 445),
        ("F32", 433),
        ("F8_E4M3", 390),
        ("F8_E8M0", 35_718),
        ("I64", 3),
        ("I8", 35_328),
    ];
    assert_eq!(
        (files, by),
        (48, want.map(|(d, n)| (d.to_string(), n)).into())
    );
}

/// Every element of a real expert's three matrices, and of one FP8 matrix, is what the authors'
/// code gives: by the SHA-256 of all of them as f64. A wrong reading has another one.
#[test]
#[ignore = "reads a published expert from the folder DS4_REAL"]
fn every_element_of_a_real_expert_is_the_authors() {
    let digest = |of: &mut dyn FnMut(usize, usize) -> f64, rows: usize, cols: usize| {
        sha(&(0..rows * cols)
            .flat_map(|k| of(k / cols, k % cols).to_le_bytes())
            .collect::<Vec<u8>>())
    };
    let mut seen = vec![];
    for line in text(&real().join("authors.txt"))
        .lines()
        .filter(|l| l.starts_with("tensor "))
    {
        let w: Vec<&str> = line.split(' ').collect();
        let (name, rows, cols, want) = (
            w[1],
            w[2].parse::<usize>().unwrap(),
            w[3].parse::<usize>().unwrap(),
            w[9],
        );
        let bytes = |part: &str| std::fs::read(real().join(format!("{name}.{part}"))).unwrap();
        let (codes, scales) = (bytes("weight"), bytes("scale"));
        if name == "wkv" {
            let across = cols / 128;
            let mut of = |i: usize, j: usize| {
                let (neg, n, e) = e4m3_number(codes[i * cols + j]).unwrap();
                let size = f64::from(n)
                    * power_of_two(e)
                    * power_of_two(ue8m0_exponent(scales[i / 128 * across + j / 128]).unwrap());
                if neg {
                    -size
                } else {
                    size
                }
            };
            assert_eq!(digest(&mut of, rows, cols), want, "{name}");
        } else {
            let (wide, across) = (cols / 2, cols / BLOCK);
            for how in [
                Read::Right,
                Read::HalvesSwapped,
                Read::NextScale,
                Read::ScaleAsE4m3,
            ] {
                let mut of = |i: usize, j: usize| {
                    element(
                        &codes[i * wide..(i + 1) * wide],
                        &scales[i * across..(i + 1) * across],
                        j,
                        how,
                    )
                };
                assert_eq!(
                    digest(&mut of, rows, cols) == want,
                    how == Read::Right,
                    "{name} {how:?}"
                );
            }
        }
        seen.push(name.to_string());
    }
    assert_eq!(seen, ["w1", "w2", "w3", "wkv"]);
}

/// The files `parts` of a real expert, one after another.
fn joined(parts: &[&str]) -> Vec<u8> {
    parts
        .iter()
        .flat_map(|p| std::fs::read(real().join(p)).unwrap())
        .collect()
}

/// **A real expert's codes and scales, laid as the card's FP4 product reads them, are the bytes of
/// a second program.** For the codes, that program's bytes are those that Humming's own
/// `weight_repack_nk` writes, run on a host. This expert's least scale byte is 119. One bit of the
/// file more gives other codes, and a scale byte of 118 or 255 is refused by its place.
#[test]
#[ignore = "reads a published expert from the folder DS4_REAL"]
fn a_real_expert_is_laid_as_the_cards_product_reads_it() {
    let gates = (
        ["w1.weight", "w3.weight"].as_slice(),
        ["w1.scale", "w3.scale"].as_slice(),
        4096,
    );
    let down = (["w2.weight"].as_slice(), ["w2.scale"].as_slice(), 2048);
    let want = [
        [
            "70effa896a34b274e31cf526f244428327cd0a586dd6b40e06c23f07f97a8edd",
            "4b77565607afaa7ce1c9d142800399387f6d726195682ae8d3e654162a6b4cc3",
        ],
        [
            "2d6b9a6f405093eabc68ea8ef4b01408a1ebf9ac7c22576d19d0ae52196e78fd",
            "b7440389b9ec79b2e36c04a16df4053192d712c020426960adc8bd2299c70649",
        ],
    ];
    for ((codes, scales, columns), [of_codes, of_scales]) in [gates, down].into_iter().zip(want) {
        let (mut file, mut powers) = (joined(codes), joined(scales));
        let mut out = vec![];
        codes_into(&file, 4096, columns, 1, &mut out).expect("whole tiles");
        assert_eq!(sha(&out), of_codes, "{codes:?}");
        file[12_345] ^= 1;
        codes_into(&file, 4096, columns, 1, &mut out).expect("whole tiles");
        assert_ne!(sha(&out), of_codes, "one bit of {codes:?}");

        let groups = columns as usize / BLOCK;
        let mut out = vec![];
        assert!(
            scales_into(&powers, 4096, groups, 118, &mut out),
            "whole rows"
        );
        assert_eq!(sha(&out), of_scales, "{scales:?}");
        powers[54_321] += 1;
        let mut other = vec![];
        assert!(
            scales_into(&powers, 4096, groups, 118, &mut other),
            "whole rows"
        );
        assert_ne!(sha(&other), of_scales, "one scale of {scales:?}");
    }
}
