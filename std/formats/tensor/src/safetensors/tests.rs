//! The reader on real framing: canonical files read, and each malformed variant is refused for its
//! own reason.
use super::Safetensors;
use coral_runtime_plugin::plugin::checkpoint::{CheckpointFormat, FormatError, TensorEntry};

/// The header bytes (length included) of the JSON text `json`, padded with spaces to a multiple
/// of 8.
fn framed(json: &str) -> Vec<u8> {
    let mut text = json.as_bytes().to_vec();
    while !text.len().is_multiple_of(8) {
        text.push(b' ');
    }
    let mut out = (text.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&text);
    out
}

/// Opens a file of header `json` and `data_len` bytes of data.
fn open(json: &str, data_len: u64) -> Result<Vec<TensorEntry>, FormatError> {
    let header = framed(json);
    let file_len = header.len() as u64 + data_len;
    Safetensors::open(&header, file_len)
}

const TWO: &str = concat!(
    r#"{"__metadata__":{"format":"pt","by":"x"},"#,
    r#""b.weight":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},"#,
    r#""a.codes":{"dtype":"F8_E4M3","shape":[5],"data_offsets":[12,17]}}"#
);

#[test]
fn a_canonical_file_lists_by_name() {
    let v = open(TWO, 17).unwrap();
    let names: Vec<&[u8]> = v.iter().map(|t| t.name.as_slice()).collect();
    assert_eq!(names, [b"a.codes".as_slice(), b"b.weight"]);
    assert_eq!(
        (v[0].dtype.as_slice(), v[0].elem_bytes, v[0].lo, v[0].hi),
        (b"F8_E4M3".as_slice(), 1, 12, 17)
    );
    assert_eq!(
        (v[1].dtype.as_slice(), v[1].elem_bytes, v[1].lo, v[1].hi),
        (b"BF16".as_slice(), 2, 0, 12)
    );
    assert_eq!(v[1].shape, [2, 3]);
}

/// A 32-bit float tensor takes 4 bytes an element. The controls are the same file with another
/// dtype text: each is refused only for its dtype, since 6 elements of 4 bytes are the file's 24
/// bytes.
#[test]
fn a_32_bit_float_tensor_reads() {
    let f32 = r#"{"w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}"#;
    let v = open(f32, 24).unwrap();
    assert_eq!(
        (v[0].dtype.as_slice(), v[0].elem_bytes, v[0].lo, v[0].hi),
        (b"F32".as_slice(), 4, 0, 24)
    );
    for other in ["F64", "f32", "F32 ", "F3", "U32"] {
        assert_eq!(
            open(&f32.replace("F32", other), 24).err(),
            Some(FormatError::Header),
            "{other}"
        );
    }
}

/// The dtypes of a file with 4-bit codes: `I8` for two codes a byte, `F8_E8M0` for their scales,
/// `I64` and `I32` for tables of integers. The controls are similar dtype texts that this format
/// does not read, and data ranges of the wrong length.
#[test]
fn the_dtypes_of_codes_scales_and_integers_read() {
    for (dtype, width) in [("I8", 1), ("F8_E8M0", 1), ("I64", 8), ("I32", 4)] {
        let json = |dtype: &str, end: u64| {
            format!(r#"{{"w":{{"dtype":"{dtype}","shape":[2,3],"data_offsets":[0,{end}]}}}}"#)
        };
        let v = open(&json(dtype, 6 * width), 6 * width).unwrap();
        assert_eq!(
            (v[0].dtype.as_slice(), v[0].elem_bytes, v[0].hi),
            (dtype.as_bytes(), width, 6 * width)
        );
        for other in ["U8", "BOOL", "F4", "F8_E5M2", "U64", "i8", "I"] {
            assert_eq!(
                open(&json(other, 6 * width), 6 * width).err(),
                Some(FormatError::Header),
                "{other}"
            );
        }
        for end in [6 * width - 1, 6 * width + 1, 12 * width] {
            assert_eq!(
                open(&json(dtype, end), end).err(),
                Some(FormatError::Header),
                "{dtype} {end}"
            );
        }
    }
}

#[test]
fn small_files_read() {
    assert!(open("{}", 0).unwrap().is_empty());
    assert!(open(r#"{"__metadata__":{"k":"v"}}"#, 0).unwrap().is_empty());
    let scalar = open(
        r#"{"s":{"dtype":"BF16","shape":[],"data_offsets":[0,2]}}"#,
        2,
    )
    .unwrap();
    assert!(scalar[0].shape.is_empty());
    let empty = r#"{"e":{"dtype":"BF16","shape":[0,18446744073709551615,3],"data_offsets":[0,0]}}"#;
    assert_eq!(open(empty, 0).unwrap()[0].hi, 0);
}

#[test]
fn text_outside_the_grammar_is_refused() {
    let cases = [
        TWO.replace(r#""b.weight":{"#, r#""b.weight": {"#),
        TWO.replace("b.weight", r"b\\weight"),
        TWO.replace("b.weight", "__metadata__"),
        TWO.replace("[2,3]", "[2,03]"),
        TWO.replace("[2,3]", "[2,3,]"),
        TWO.replace("[2,3]", "[2,18446744073709551616]"),
        TWO.replace("BF16", "F32"),
        TWO.replace(
            r#""shape":[2,3],"data_offsets":[0,12]"#,
            r#""data_offsets":[0,12],"shape":[2,3]"#,
        ),
        TWO.replace("[12,17]}}", "[12,17]},}"),
        TWO.replace("[12,17]}}", "[12,17]}"),
        format!("{TWO} x"),
        format!(" {TWO}"),
    ];
    for json in cases {
        assert_eq!(open(&json, 17).err(), Some(FormatError::Header), "{json}");
    }
}

#[test]
fn a_range_that_is_not_its_shapes_bytes_is_refused() {
    for shape in ["[2,4]", "[6]", "[12]", "[4294967296,4294967296,6]"] {
        let json = TWO.replace("[2,3]", shape);
        let expect = (shape == "[6]").then_some(2);
        assert_eq!(open(&json, 17).ok().map(|v| v.len()), expect, "{shape}");
    }
    assert_eq!(
        open(&TWO.replace("[0,12]", "[12,0]"), 17).err(),
        Some(FormatError::Header)
    );
}

#[test]
fn a_gap_an_overlap_or_a_wrong_length_is_refused() {
    let gap = TWO.replace("[12,17]", "[13,18]");
    let overlap = TWO.replace("[12,17]", "[11,16]");
    for (json, data_len) in [(TWO, 16), (TWO, 18), (&gap, 18), (&overlap, 16)] {
        assert_eq!(
            open(json, data_len).err(),
            Some(FormatError::Layout),
            "{json} {data_len}"
        );
    }
    let header = framed(TWO);
    assert_eq!(
        Safetensors::open(&header, header.len() as u64 - 1).err(),
        Some(FormatError::Layout)
    );
}

#[test]
fn a_repeated_name_is_refused() {
    assert_eq!(
        open(&TWO.replace("a.codes", "b.weight"), 17).err(),
        Some(FormatError::DuplicateName)
    );
}

#[test]
fn a_wrong_length_word_is_refused() {
    let mut header = framed(TWO);
    let file_len = header.len() as u64 + 17;
    for (at, bit) in [(0, 8), (4, 1), (7, 0x80)] {
        header[at] ^= bit;
        assert_eq!(
            Safetensors::open(&header, file_len).err(),
            Some(FormatError::Header)
        );
        header[at] ^= bit;
    }
    assert!(Safetensors::open(&header, file_len).is_ok());
    for n in 0..header.len() {
        assert_eq!(
            Safetensors::open(&header[..n], file_len).err(),
            Some(FormatError::Header)
        );
    }
}

/// A header at the size of a mixture-of-experts checkpoint: 61,440 names, in a scrambled order,
/// come back sorted with their own ranges, and one repeated name is still found.
#[test]
fn a_large_header_sorts() {
    let count: u64 = 61_440;
    let name = |i: u64| {
        format!(
            "layers.{}.experts.{}.weight",
            i % 40,
            i.wrapping_mul(7919) % count
        )
    };
    let json = |names: &[String]| {
        let items: Vec<String> = names
            .iter()
            .enumerate()
            .map(|(i, n)| {
                format!(
                    r#""{n}":{{"dtype":"BF16","shape":[1],"data_offsets":[{},{}]}}"#,
                    2 * i,
                    2 * i + 2
                )
            })
            .collect();
        format!("{{{}}}", items.join(","))
    };
    let mut names: Vec<String> = (0..count).map(name).collect();
    let v = open(&json(&names), 2 * count).unwrap();
    assert!(v.is_sorted_by(|a, b| a.name < b.name));
    for t in &v {
        assert_eq!(t.name, names[t.lo as usize / 2].as_bytes());
    }
    names[100] = names[50_000].clone();
    assert_eq!(
        open(&json(&names), 2 * count).err(),
        Some(FormatError::DuplicateName)
    );
}
