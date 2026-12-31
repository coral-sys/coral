//! The served rotary table as a pinned file: the table made once, wrapped once as the one tensor
//! `rope.cos_sin` of a safetensors file (so the loader reads it as it reads every weight file),
//! both digests pinned in `rope_file.sha256`, and every entry of the file's own bytes checked
//! against the angles' meaning. The full-size tests are ignored and run by name:
//! - `CORAL_ROPE_TABLE_OUT=<new file> cargo test -p coral-test-plans --test rope_file
//!   make_the_table -- --ignored` writes the table's bytes and prints their SHA-256;
//! - `CORAL_ROPE_TABLE=<table> CORAL_ROPE_TABLE_OUT=<new file> ... wrap_the_table -- --ignored`
//!   wraps them;
//! - `CORAL_ROPE_TABLE=<file> ... the_pinned_file_passes -- --ignored` reads the served file back
//!   and checks it.
use coral_plan_schema::rope::{check_rope_table, rope_table, RopeTable, TableError};
use coral_tcb::digest::sha256;

/// 131,072 positions, heads of 128, theta 500,000, with Llama 3.1's stretch: an angle that turns
/// less than once in 8,192 positions is slowed 8 times, one that turns more than 4 times in them
/// stays as it is, and those between are in between.
const SERVED: [u64; 9] = [131_072, 128, 500_000, 1, 8, 1, 4, 8192, 0];
const SMALL: [u64; 9] = [16, 8, 10_000, 0, 0, 0, 0, 0, 0];
/// 131,072 rows of 256 bytes.
const TABLE_BYTES: usize = 33_554_432;
/// The pinned digests, one `<SHA-256>  <name>` a line: the table's bytes, made once by
/// `make_the_table`, and the served file, wrapped once by `wrap_the_table`. The plan tests read
/// them too (`tests/plans/tests/llama/worst_case_sizes.rs`).
const PINS: &str = include_str!("rope_file.sha256");
const TABLE: &str = "rope.cos_sin.bf16";
const FILE: &str = "rope.cos_sin.safetensors";
/// The served file: the 8-byte header length, the 88-byte header, then the table's bytes.
const FILE_BYTES: usize = 33_554_528;
/// The tensor's name in the served file.
const NAME: &str = "rope.cos_sin";

/// The pinned SHA-256 of `name`; empty, which no digest equals, when it is not listed.
fn pin(name: &str) -> String {
    let named = |l: &str| {
        l.split_once("  ")
            .filter(|(_, n)| *n == name)
            .map(|(digest, _)| digest.to_string())
    };
    PINS.lines().find_map(named).unwrap_or_default()
}

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// The safetensors prefix of a `positions` x `dim` bf16 table: the little-endian header length,
/// then the compact header (no metadata; keys `dtype`, `shape`, `data_offsets`), padded with spaces
/// so the data starts at a multiple of 8.
fn prefix(positions: usize, dim: usize) -> Vec<u8> {
    let bytes = positions * dim * 2;
    let mut head =
        format!("{{\"{NAME}\":{{\"dtype\":\"BF16\",\"shape\":[{positions},{dim}],\"data_offsets\":[0,{bytes}]}}}}")
            .into_bytes();
    while (8 + head.len()) % 8 != 0 {
        head.push(b' ');
    }
    [&(head.len() as u64).to_le_bytes()[..], &head].concat()
}

/// The table's bytes in a file with exactly [`prefix`]'s header; `None` for any other header or a
/// data length that is not the table's.
fn unwrap(positions: usize, dim: usize, file: &[u8]) -> Option<&[u8]> {
    let data = file.strip_prefix(prefix(positions, dim).as_slice())?;
    (data.len() == positions * dim * 2).then_some(data)
}

/// Makes the table's bytes at `CORAL_ROPE_TABLE_OUT`, which must not exist yet: the maker's last
/// bits follow this machine's cosine, so the table is made once and its digest pinned, never made
/// again.
#[test]
#[ignore = "full size; makes the pinned table once"]
fn make_the_table() -> Result<(), TableError> {
    let out =
        std::env::var("CORAL_ROPE_TABLE_OUT").expect("CORAL_ROPE_TABLE_OUT names the file to make");
    assert!(
        !std::path::Path::new(&out).exists(),
        "{out} exists: the table is made once"
    );
    let bytes = rope_table(&SERVED)?.to_bytes()?;
    assert_eq!(bytes.len(), TABLE_BYTES);
    std::fs::write(&out, &bytes).expect("the file is written");
    println!(
        "rope table: {out} {} bytes sha256 {}",
        bytes.len(),
        hex(&sha256(&bytes))
    );
    Ok(())
}

/// Wraps the pinned table's bytes at `CORAL_ROPE_TABLE` as the served file at
/// `CORAL_ROPE_TABLE_OUT`, which must not exist yet. Nothing is computed: the data is the pinned
/// bytes.
#[test]
#[ignore = "full size; wraps the pinned table once"]
fn wrap_the_table() {
    let path = std::env::var("CORAL_ROPE_TABLE").expect("CORAL_ROPE_TABLE names the pinned table");
    let out =
        std::env::var("CORAL_ROPE_TABLE_OUT").expect("CORAL_ROPE_TABLE_OUT names the file to make");
    assert!(
        !std::path::Path::new(&out).exists(),
        "{out} exists: the file is made once"
    );
    let table = std::fs::read(&path).expect("the table is read");
    assert_eq!(
        (table.len(), hex(&sha256(&table))),
        (TABLE_BYTES, pin(TABLE)),
        "{path}"
    );
    let file = [prefix(131_072, 128), table].concat();
    assert_eq!(file.len(), FILE_BYTES);
    std::fs::write(&out, &file).expect("the file is written");
    println!(
        "rope file: {out} {} bytes sha256 {}",
        file.len(),
        hex(&sha256(&file))
    );
}

/// Reads the served file at `CORAL_ROPE_TABLE` back: it has the pinned digest and exactly the
/// expected header, its data has the pinned table digest, and every entry of the data is the exact
/// value rounded to the nearest 16-bit brain float.
#[test]
#[ignore = "full size; needs the pinned file"]
fn the_pinned_file_passes() -> Result<(), TableError> {
    let path = std::env::var("CORAL_ROPE_TABLE").expect("CORAL_ROPE_TABLE names the pinned file");
    let file = std::fs::read(&path).expect("the file is read");
    assert_eq!(
        (file.len(), hex(&sha256(&file))),
        (FILE_BYTES, pin(FILE)),
        "{path}"
    );
    let data = unwrap(131_072, 128, &file)
        .expect("the header is the one tensor rope.cos_sin, bf16 [131072, 128]");
    assert_eq!(
        hex(&sha256(data)),
        pin(TABLE),
        "{path}: the tensor's bytes are the pinned table"
    );
    let worst = check_rope_table(&SERVED, &RopeTable::from_bytes(131_072, 128, 0, data)?)?;
    println!(
        "rope file: {path} sha256 {}: every entry within {worst} units in the last place",
        pin(FILE)
    );
    assert!(
        (0.499..=0.501).contains(&worst),
        "the worst entry is {worst} units from its exact value"
    );
    Ok(())
}

/// The bytes read back are the table written; a changed byte past the first row is refused at its
/// entry, and a file one byte short or long is refused for its size.
#[test]
fn the_file_reads_back() -> Result<(), TableError> {
    let t = rope_table(&SMALL)?;
    let bytes = t.to_bytes()?;
    assert_eq!(
        (bytes.len(), bytes.get(..2)),
        (16 * 8 * 2, Some(&[0x80, 0x3f][..]))
    );
    assert_eq!(RopeTable::from_bytes(16, 8, 0, &bytes)?, t);
    for at in 16..bytes.len() {
        let mut bad = bytes.clone();
        if let Some(b) = bad.get_mut(at) {
            *b ^= 1;
        }
        let refused = check_rope_table(&SMALL, &RopeTable::from_bytes(16, 8, 0, &bad)?);
        let entry = at / 2;
        assert!(
            matches!(refused, Err(TableError::Entry { position, element, .. }) if (position, element) == (entry / 8, entry % 8)),
            "byte {at} changed: {refused:?}"
        );
    }
    let long = [&bytes[..], &[0]].concat();
    for n in [&bytes[..bytes.len() - 1], &long[..]] {
        assert_eq!(RopeTable::from_bytes(16, 8, 0, n), Err(TableError::Size));
    }
    Ok(())
}

/// A 32-bit table's file has 4 little-endian bytes an entry and reads back; a 16-bit reading of it
/// is refused for its size, and a format word other than 0 or 1 is refused.
#[test]
fn a_32_bit_file_reads_back() -> Result<(), TableError> {
    let words = [16, 8, 10_000, 0, 0, 0, 0, 0, 1];
    let t = rope_table(&words)?;
    let bytes = t.to_bytes()?;
    assert_eq!(
        (bytes.len(), bytes.get(..4)),
        (16 * 8 * 4, Some(&[0, 0, 0x80, 0x3f][..]))
    );
    assert_eq!(RopeTable::from_bytes(16, 8, 1, &bytes)?, t);
    assert_eq!(
        RopeTable::from_bytes(16, 8, 0, &bytes),
        Err(TableError::Size)
    );
    assert_eq!(
        RopeTable::from_bytes(16, 8, 2, &bytes),
        Err(TableError::Words)
    );
    Ok(())
}

/// The wrapper: the served header's exact bytes, the data read back unchanged, and a file whose
/// header differs in any byte, or whose data is one byte short or long, refused.
#[test]
fn the_wrapped_file_reads_back() -> Result<(), TableError> {
    let served = prefix(131_072, 128);
    let head = br#"{"rope.cos_sin":{"dtype":"BF16","shape":[131072,128],"data_offsets":[0,33554432]}}      "#;
    assert_eq!(served, [&88u64.to_le_bytes()[..], &head[..]].concat());
    assert_eq!(served.len() + TABLE_BYTES, FILE_BYTES);
    let bytes = rope_table(&SMALL)?.to_bytes()?;
    let file = [prefix(16, 8), bytes.clone()].concat();
    assert_eq!(prefix(16, 8).len() % 8, 0);
    assert_eq!(unwrap(16, 8, &file), Some(&bytes[..]));
    for at in 0..prefix(16, 8).len() {
        let mut bad = file.clone();
        if let Some(b) = bad.get_mut(at) {
            *b ^= 1;
        }
        assert_eq!(unwrap(16, 8, &bad), None, "header byte {at} changed");
    }
    let long = [&file[..], &[0]].concat();
    for n in [&file[..file.len() - 1], &long[..]] {
        assert_eq!(unwrap(16, 8, n), None);
    }
    Ok(())
}
