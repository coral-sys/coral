//! `row_of` on every manifest of both cards, and on manifests with one fault each.
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]
use coral_backend_gpu::files::rows::{const_of, row_of, BuildSaid, RowFault};
use std::path::{Path, PathBuf};

/// A manifest: its path, its bytes and the table of its structs.
type File = (PathBuf, Vec<u8>, Option<Vec<u8>>);

/// What cuBLASLt takes each word of a launch for a multiple of.
const TAKES: [u64; 6] = [16, 16, 16, 1, 256, 1];

/// The manifests under `dir` whose folder is called `manifests`, each with its struct table.
fn manifests(dir: &Path, out: &mut Vec<File>) {
    for e in std::fs::read_dir(dir).expect("a folder") {
        let p = e.expect("an entry").path();
        if p.is_dir() {
            manifests(&p, out);
        } else if p.extension().is_some_and(|x| x == "manifest") && dir.ends_with("manifests") {
            let stem = p
                .file_stem()
                .expect("a name")
                .to_string_lossy()
                .into_owned();
            let table = dir.join("../structs").join(format!("{stem}.fields"));
            let bytes = std::fs::read(&p).expect("a manifest");
            out.push((p, bytes, std::fs::read(table).ok()));
        }
    }
}

/// The kernels of each card.
const OF_H100: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../kernels/h100/kernels");
const OF_MI210: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../kernels/mi210/kernels");

fn card(name: &str) -> Vec<File> {
    let kernels = if name == "h100" { OF_H100 } else { OF_MI210 };
    let mut out = vec![];
    manifests(Path::new(kernels), &mut out);
    out.sort();
    out
}

/// The manifest of `entry` of card `name`, as text, and its struct table.
fn one(name: &str, entry: &str) -> (String, Option<Vec<u8>>) {
    let file = format!("{entry}.manifest");
    let (_, b, t) = card(name)
        .into_iter()
        .find(|(p, ..)| p.ends_with(&file))
        .expect("the manifest");
    (String::from_utf8(b).expect("text"), t)
}

fn read(text: &str, table: Option<&[u8]>) -> Result<BuildSaid, RowFault> {
    row_of(text.as_bytes(), table, &TAKES)
}

fn names(x: &BuildSaid) -> Vec<String> {
    let of = |n: &Vec<u8>| String::from_utf8(n.clone()).expect("text");
    x.slots.iter().map(|s| of(&s.name)).collect()
}

/// **Every code object and every product of both cards is read**, but for those named here; a
/// collective is none of them.
#[test]
fn every_build_is_read() {
    for name in ["h100", "mi210"] {
        let (mut read, mut collectives, mut not) = (0, 0, vec![]);
        for (p, b, t) in card(name) {
            match row_of(&b, t.as_deref(), &TAKES) {
                Ok(x) => {
                    let stem = p
                        .file_stem()
                        .expect("a name")
                        .to_string_lossy()
                        .into_owned();
                    assert_eq!(String::from_utf8_lossy(&x.entry), stem);
                    assert!(x.block.iter().all(|n| *n > 0), "{stem}");
                    read += 1;
                }
                Err(RowFault::Product) if p.to_string_lossy().contains("ccl/manifests") => {
                    collectives += 1;
                }
                Err(why) => not.push(format!("{}: {why:?}", p.display())),
            }
        }
        println!(
            "{name}: {read} read, {collectives} collectives, {} not read",
            not.len()
        );
        for n in &not {
            println!("  {n}");
        }
        assert!(read > 500, "{name}: only {read}");
        // The table of its struct gives sixteen pointers without the number that each is a multiple
        // of, so nothing is said of it. No declaration names it: RCCL's tuner launches a build of
        // the same source.
        let own = not
            .iter()
            .filter(|n| n.contains("/car_1stage_bf16_w2.manifest: Param(1)"));
        assert_eq!(own.count(), usize::from(name == "mi210"), "{name}: {not:?}");
        assert_eq!(not.len(), usize::from(name == "mi210"), "{name}: {not:?}");
    }
}

/// A product's sizes, its rows and its workspace come from its lines.
#[test]
fn a_product_says_its_sizes() {
    let (text, _) = one("h100", "lt_dsv2_down_m128_5cd9d979");
    let x = read(&text, None).expect("a product");
    let of = |n: &str| const_of(&x.consts, n.as_bytes());
    assert_eq!(
        (of("K"), of("N"), of("WORKSPACE_MAX")),
        (Some(10_944), Some(2_048), Some(2_097_168))
    );
    assert_eq!(
        (x.rows, x.kernel, x.block),
        (Some((64, 128)), false, [1, 1, 1])
    );
    assert_eq!(
        (of("BATCH"), of("WEIGHT_TRANSPOSED"), of("D_BITS")),
        (None, None, None)
    );
    assert_eq!(x.slots[4].multiple_of, 256);
    // Planted, one a time: more rows, less workspace, another width, a C that is not D.
    let other = |from: &str, to: &str| {
        let new = text.replacen(from, to, 1);
        assert_ne!(new, text, "the plant changes {from}");
        read(&new, None)
    };
    assert_eq!(
        other("rows 64 128", "rows 64 256").expect("read").rows,
        Some((64, 256))
    );
    let less = other("workspace-max 2097168", "workspace-max 0").expect("read");
    assert_eq!(const_of(&less.consts, b"WORKSPACE_MAX"), Some(0));
    assert_eq!(less.slots[4].multiple_of, 1);
    for (from, to) in [
        ("lt-matrix a 14 10944", "lt-matrix a 14 10945"),
        ("lt-matrix c 14", "lt-matrix c 0"),
        ("lt-op 68 0 1", "lt-op 68 0 2"),
        ("lt-matrix b 14", "lt-matrix b 1"),
    ] {
        assert_eq!(other(from, to).err(), Some(RowFault::Product), "{from}");
    }
}

/// A code object's arguments and constants: a parameter in another's place, another number, another
/// kind and a constant left out all show in what is said.
#[test]
fn a_code_object_says_its_arguments() {
    let (text, _) = one("h100", "add_rmsnorm_fp8_bf16_h2048");
    let x = read(&text, None).expect("a code object");
    assert_eq!(
        names(&x),
        ["x", "residual", "w", "codes", "scales", "step_g", "step_m", "eps"]
    );
    let widths: Vec<(u8, u64)> = x.slots.iter().map(|s| (s.width, s.most)).collect();
    assert_eq!(
        widths[5..],
        [(8, i64::MAX as u64), (8, i64::MAX as u64), (4, 0)]
    );
    assert_eq!(const_of(&x.consts, b"CORAL_HIDDEN"), Some(2_048));
    assert_eq!((x.rows, x.kernel, x.block), (None, true, [256, 1, 1]));
    let other = |from: &str, to: &str| {
        let new = text.replacen(from, to, 1);
        assert_ne!(new, text, "the plant changes {from}");
        read(&new, None)
    };
    let turned = other(
        "param x ptr 16\nparam residual ptr 16",
        "param residual ptr 16\nparam x ptr 16",
    );
    assert_eq!(names(&turned.expect("read"))[..2], ["residual", "x"]);
    let number = other("param x ptr 16", "param x ptr 8").expect("read");
    assert_eq!(number.slots[0].multiple_of, 8);
    let near = other("param x ptr 16", "param x ptr 16 range32").expect("read");
    assert!(near.slots[0].range32 && !x.slots[0].range32);
    let sign = other("param step_g i64", "param step_g u32").expect("read");
    assert_eq!(
        (sign.slots[5].width, sign.slots[5].most),
        (4, u64::from(u32::MAX))
    );
    let without = other("const CORAL_HIDDEN 2048\n", "").expect("read");
    assert_eq!(const_of(&without.consts, b"CORAL_HIDDEN"), None);
    for (from, to) in [
        ("param x ptr 16", "param x ptr 16 near"),
        ("param step_g i64 1", "param step_g i64 1 range32"),
        ("param x ptr 16", "param x b16 16"),
    ] {
        assert!(matches!(other(from, to), Err(RowFault::Param(_))), "{to}");
    }
}

/// A struct's fields are named under it, a tensor map that is never read and padding take no
/// argument, and a struct without its table or with a line that is not read says nothing.
#[test]
fn a_struct_says_its_fields() {
    let (text, table) = one("h100", "fi_gdn_prefill_rows_bf16");
    let table = String::from_utf8(table.expect("a table")).expect("text");
    let x = read(&text, Some(table.as_bytes())).expect("read");
    assert_eq!(
        names(&x)[..5],
        [
            "g_alpha.ptr",
            "g_beta.ptr",
            "tma_atom_q",
            "tma_tensor_q.rows",
            "tma_atom_k"
        ]
    );
    assert_eq!(x.slots.len(), 27);
    assert!(matches!(read(&text, None), Err(RowFault::Param(0))));
    let bad = table.replacen("field tma_tensor_q 0 i32", "field tma_tensor_q 0 i33", 1);
    assert_ne!(bad, table);
    assert!(matches!(
        read(&text, Some(bad.as_bytes())),
        Err(RowFault::Param(_))
    ));
    let signed = table.replacen("field tma_tensor_q 0 i32", "field tma_tensor_q 0 u32", 1);
    let y = read(&text, Some(signed.as_bytes())).expect("read");
    assert_eq!(
        (x.slots[3].most, y.slots[3].most),
        (0x7fff_ffff, 0xffff_ffff)
    );
}

/// **The constants that are no whole number are read letter for letter**, and one without a value
/// is none: `null` stands in no list.
#[test]
fn a_build_says_its_words() {
    let (text, _) = one("mi210", "fla_gnorm_decode_bf16_hv16_v128");
    let words = |text: &str| -> Vec<(String, String)> {
        let x = read(text, None).expect("a build");
        let of = |b: &[u8]| String::from_utf8(b.to_vec()).expect("a text");
        x.words
            .iter()
            .map(|w| (of(&w.name), of(&w.value)))
            .collect()
    };
    let said = |k: &str, v: &str| (k.to_string(), v.to_string());
    assert!(text.contains("const Mean null") && text.contains("const HAS_BIAS false"));
    assert_eq!(words(&text), [said("ACTIVATION", "\"silu\"")]);
    let more = text.replacen("const B null", "const B -1", 1);
    assert_eq!(
        words(&more),
        [said("ACTIVATION", "\"silu\""), said("B", "-1")]
    );
}
