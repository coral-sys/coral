//! Tests of the checks on the files a device opens (`coral_backend_gpu::files`), on bytes alone.
//! Each refusal has an input that causes it.
use coral_backend_gpu::layout::{map_at, sizes_of, ByValue, ByteRun, Holds, Map, StructBytes};
use coral_backend_gpu::files::{
    by_value_of, kernel_files, pick_files, ManifestFault, ObjectKind, EarlyStart,
};
use coral_plan_devices::shared_need::SharedMemoryNeed;
use coral_plan_devices::slot_asks::{ArgumentRequirement, ArgumentKind};
use coral_runtime_plugin::plugin::pinned::{pinned_files, NamedBytes};
use coral_backend_gpu::table::kernel_digest;
use coral_tcb::digest::sha256;

fn hex(b: &[u8]) -> String {
    sha256(b).iter().map(|x| format!("{x:02x}")).collect()
}

const CODE: &[u8] = b"not really an hsaco";

const FAR: ArgumentKind = ArgumentKind::Pointer { near: false };
const NEAR: ArgumentKind = ArgumentKind::Pointer { near: true };
const FOUR: ArgumentKind = ArgumentKind::Number { width: 4 };
const EIGHT: ArgumentKind = ArgumentKind::Number { width: 8 };
const FLAG: ArgumentKind = ArgumentKind::Bounded {
    width: 4,
    lo: 0,
    hi: 1,
};

/// What is asked of each slot: its kind, and the number that its value is a multiple of.
fn asks<const N: usize>(slots: [(ArgumentKind, u64); N]) -> Vec<ArgumentRequirement> {
    slots
        .into_iter()
        .map(|(kind, multiple)| ArgumentRequirement {
            kind,
            multiple_of: multiple,
        })
        .collect()
}

/// A code-object manifest of entry `k_one` for [`CODE`], with this `abi` size.
fn manifest(size: u64) -> NamedBytes {
    let sha = hex(CODE);
    let text = format!(
        "coral-code-object 1\nentry k_one\nsymbol coral_k\ntarget hip:gfx90a:64\ncode-sha256 {sha}\nblock 256\nshared 16\nparam x ptr 16\nabi 0 {size}\n"
    );
    ("k_one.manifest".into(), text.into_bytes())
}

fn object(name: &str, code: &[u8]) -> Vec<NamedBytes> {
    vec![(name.into(), code.to_vec())]
}

#[test]
fn a_kernel_is_its_manifest_with_the_object_of_its_entry() {
    let got = kernel_files(
        ObjectKind::Hsaco,
        &[manifest(8)],
        &[],
        object("k_one.hsaco", CODE),
    )
    .expect("one kernel");
    assert!(got.missing.is_empty());
    let [k] = got.kernels.as_slice() else {
        panic!("one kernel")
    };
    assert_eq!(
        (k.block, k.smem, k.symbol.as_slice(), k.code.as_slice()),
        ([256, 1, 1], 16, &b"coral_k"[..], CODE)
    );
    assert_eq!(k.abi_sizes, [8], "the abi line's size");
    assert_eq!(
        (&k.slots, k.manifest.as_str()),
        (&asks([(FAR, 16)]), "k_one.manifest"),
        "the param line's kind and number"
    );
    assert_eq!(got.kernels.len(), 1);
    // Its launch digest does not name the block, by which a launch chooses among the kernels of one
    // digest.
    let mut other = k.clone();
    other.block[0] += 1;
    let digest = kernel_digest(k);
    assert!(digest.is_some());
    assert_eq!(kernel_digest(&other), digest);
    other.smem += 1;
    assert_ne!(kernel_digest(&other), digest);
}

/// **A kernel's cluster and early start are those of its manifest's `cluster` and `pdl` lines.**
/// Its launch digest covers the cluster, without which it would run wrongly. It does not cover the
/// early start, which a launch may ask for and none does. Without the lines: a cluster of one
/// block, and no early start.
#[test]
fn the_cluster_and_the_early_start_are_the_manifests() {
    let read = |lines: &str| {
        let (name, text) = manifest(8);
        let text = String::from_utf8(text)
            .expect("text")
            .replace("shared 16\n", &format!("shared 16\n{lines}"));
        kernel_files(
            ObjectKind::Cubin,
            &[(name, text.into_bytes())],
            &[],
            object("k_one.cubin", CODE),
        )
        .map(|x| {
            (
                x.kernels[0].cluster,
                x.kernels[0].pdl,
                kernel_digest(&x.kernels[0]).expect("a digest"),
            )
        })
        .map_err(|e| (e.manifest, e.why))
    };
    let early = |triggers_after_wait| {
        Some(EarlyStart {
            triggers_after_wait,
        })
    };
    let (shape, pdl, plain) = read("").expect("no line");
    assert_eq!((shape, pdl), ([1, 1, 1], None));
    let mut seen = vec![(shape, plain)];
    for (lines, shape, pdl) in [
        ("cluster 2 1 1\n", [2, 1, 1], None),
        ("cluster 1 2 1\n", [1, 2, 1], None),
        ("pdl wait-first\n", [1, 1, 1], early(false)),
        (
            "cluster 8 1 1\npdl wait-first trigger-after-wait\n",
            [8, 1, 1],
            early(true),
        ),
    ] {
        let got = read(lines).unwrap_or_else(|e| panic!("{lines}: {e:?}"));
        assert_eq!((got.0, got.1), (shape, pdl), "{lines}");
        for (other, digest) in &seen {
            assert_eq!(
                *digest == got.2,
                *other == shape,
                "{lines}: one digest a cluster"
            );
        }
        seen.push((shape, got.2));
    }
    assert_eq!(
        read("pdl wait-first trigger-after-wait\n")
            .expect("reads")
            .2,
        plain
    );
    for line in ["2 1", "2 1 1 1", "0 1 1", "9 1 1", "2 1  1", "2 1 x"] {
        let why = read(&format!("cluster {line}\n")).expect_err(line);
        assert!(
            matches!(why.1, ManifestFault::Cluster | ManifestFault::NotAManifest)
                && why.0 == "k_one.manifest",
            "{line}: {why:?}"
        );
    }
    for line in [
        "wait-first-after",
        "wait-first-after params.n params.m",
        "wait-first-afterwards params.n",
        "wait-last",
        "wait-first trigger",
        "wait-first  trigger-after-wait",
        "trigger-after-wait",
    ] {
        let why = read(&format!("pdl {line}\n")).expect_err(line);
        assert!(
            matches!(why.1, ManifestFault::Pdl | ManifestFault::NotAManifest)
                && why.0 == "k_one.manifest",
            "{line}: {why:?}"
        );
    }
    // A kernel that reads what an argument points to before it waits has no early start, and its
    // launch digest is the plain one.
    assert_eq!(
        read("pdl wait-first-after params.n\n"),
        Ok(([1, 1, 1], None, plain))
    );
    assert_eq!(
        read("pdl wait-last\n").map(|_| ()),
        Err(("k_one.manifest".to_string(), ManifestFault::Pdl))
    );
    assert_eq!(
        read("cluster 0 1 1\n").map(|_| ()),
        Err(("k_one.manifest".to_string(), ManifestFault::Cluster))
    );
}

/// Each GPU takes the code objects of its own vendor alone, by their file ending. A file with
/// another ending is not taken, and the manifest is listed as missing its object.
#[test]
fn a_code_object_has_the_ending_of_its_gpu() {
    for (kind, name) in [
        (ObjectKind::Hsaco, "k_one.hsaco"),
        (ObjectKind::Cubin, "k_one.cubin"),
        (ObjectKind::Hsaco, "k_one.cubin"),
        (ObjectKind::Cubin, "k_one.hsaco"),
        (ObjectKind::Cubin, "k_one.cubix"),
        (ObjectKind::Cubin, "k_onecubin"),
    ] {
        let taken = matches!(
            (kind, name),
            (ObjectKind::Hsaco, "k_one.hsaco") | (ObjectKind::Cubin, "k_one.cubin")
        );
        let got = kernel_files(kind, &[manifest(8)], &[], object(name, CODE)).expect("read");
        let missing = if taken {
            vec![]
        } else {
            vec!["k_one.manifest".to_string()]
        };
        assert_eq!(
            (got.kernels.len(), got.missing),
            (usize::from(taken), missing),
            "{kind:?} {name}"
        );
    }
}

#[test]
fn an_object_that_is_not_given_is_listed_and_one_off_its_pin_is_refused() {
    for name in [
        "k_one.hsac",
        "k_two.hsaco",
        "ak_one.hsaco",
        "k_one.hsaco2",
        "",
    ] {
        let got =
            kernel_files(ObjectKind::Hsaco, &[manifest(8)], &[], object(name, CODE)).expect("read");
        assert_eq!(
            (got.kernels.len(), got.missing),
            (0, vec!["k_one.manifest".to_string()]),
            "{name}"
        );
    }
    let why = |m: NamedBytes, code: &[u8]| {
        let Err(e) = kernel_files(ObjectKind::Hsaco, &[m], &[], object("k_one.hsaco", code)) else {
            panic!("taken")
        };
        assert_eq!(e.manifest, "k_one.manifest");
        e.why
    };
    assert_eq!(why(manifest(8), b"other bytes"), ManifestFault::OffItsPin);
    let mut large = manifest(1 << 32);
    large.1 = String::from_utf8(large.1)
        .expect("text")
        .replace("x ptr 16", "x struct 16")
        .into_bytes();
    assert_eq!(why(large, CODE), ManifestFault::AbiSize);
    assert_eq!(
        why(("k_one.manifest".into(), b"no manifest".to_vec()), CODE),
        ManifestFault::NotAManifest
    );
    let mut upper = manifest(8);
    upper.1 = String::from_utf8(upper.1)
        .expect("text")
        .replace(&hex(CODE), &hex(CODE).to_uppercase())
        .into_bytes();
    assert_eq!(why(upper, CODE), ManifestFault::NoPin);
}

/// What is asked of a kernel's arguments, the pointers kept in 32 bits (`range32`) and the
/// multiples, is what its manifest's `param` lines say, in their order. A manifest whose `param`
/// and `abi` lines do not agree, with another hint than `range32`, or with a multiple that does not
/// divide 256, is refused, whether or not its object is there.
#[test]
fn a_kernels_marks_are_the_hints_of_its_param_lines() {
    let with = |lines: &str| {
        let text = String::from_utf8(manifest(8).1).expect("text");
        let head = text.split_once("param ").expect("a parameter").0;
        (
            "k_one.manifest".to_string(),
            format!("{head}{lines}").into_bytes(),
        )
    };
    let lines =
        "param x ptr 16 range32\nparam n i32 1\nparam y ptr 16\nparam s null 1\nabi 0 8\nabi 8 4\nabi 16 8\nabi 24 8\n";
    let got = kernel_files(
        ObjectKind::Hsaco,
        &[with(lines)],
        &[],
        object("k_one.hsaco", CODE),
    )
    .unwrap_or_else(|e| panic!("{:?}", e.why));
    assert_eq!(
        got.kernels[0].slots,
        asks([(NEAR, 16), (FOUR, 1), (FAR, 16), (ArgumentKind::Unused, 1)])
    );
    assert_eq!(got.kernels[0].unread, None);
    // An unsigned number is one argument, as a signed one is.
    let unsigned = lines
        .replace("n i32 1", "n u32 16")
        .replace("s null 1", "s u64 8");
    let got = kernel_files(
        ObjectKind::Hsaco,
        &[with(&unsigned)],
        &[],
        object("k_one.hsaco", CODE),
    )
    .unwrap_or_else(|e| panic!("{:?}", e.why));
    let want = asks([(NEAR, 16), (FOUR, 16), (FAR, 16), (EIGHT, 8)]);
    assert_eq!(
        (&got.kernels[0].slots, got.kernels[0].unread),
        (&want, None)
    );
    // A float, and a signed number of 8 bytes.
    let others = lines
        .replace("n i32 1", "n f32 1")
        .replace("s null 1", "s i64 4");
    let got = kernel_files(
        ObjectKind::Hsaco,
        &[with(&others)],
        &[],
        object("k_one.hsaco", CODE),
    )
    .unwrap_or_else(|e| panic!("{:?}", e.why));
    assert_eq!(
        got.kernels[0].slots,
        asks([(NEAR, 16), (FOUR, 1), (FAR, 16), (EIGHT, 4)])
    );
    // With a kind that does not exist, nothing is said of the parameter, and no plan may launch the
    // kernel.
    for word in ["i16", "u16", "u320", "u"] {
        let made_up = lines.replace("n i32 1", &format!("n {word} 1"));
        let got = kernel_files(
            ObjectKind::Hsaco,
            &[with(&made_up)],
            &[],
            object("k_one.hsaco", CODE),
        )
        .unwrap_or_else(|e| panic!("{word}: {:?}", e.why));
        assert_eq!(
            (got.kernels[0].unread, got.kernels[0].slots.len()),
            (Some(1), 0),
            "{word}"
        );
    }
    // A struct of two pointers passed by value, without a table: the kernel names the first such
    // parameter (`unread`), so that a launch of it is refused.
    let two = lines
        .replace("param s null 1\n", "param s b128 16\n")
        .replace("abi 24 8", "abi 24 16");
    let got = kernel_files(
        ObjectKind::Hsaco,
        &[with(&two)],
        &[],
        object("k_one.hsaco", CODE),
    )
    .unwrap_or_else(|e| panic!("{:?}", e.why));
    let k = &got.kernels[0];
    assert_eq!(
        (k.unread, k.slots.len(), k.abi_sizes.len()),
        (Some(3), 0, 4),
        "nothing is said of its arguments"
    );
    // The multiples of the line before it and of its own line are checked all the same.
    for (from, to, want) in [
        ("y ptr 16", "y ptr 512", ManifestFault::Multiple(2)),
        ("s b128 16", "s b128 24", ManifestFault::Multiple(3)),
    ] {
        assert!(two.contains(from));
        let wrong = [with(&two.replacen(from, to, 1))];
        let Err(e) = kernel_files(ObjectKind::Hsaco, &wrong, &[], object("k_one.hsaco", CODE))
        else {
            panic!("{to}: taken")
        };
        assert_eq!(e.why, want, "{to}");
    }
    for (from, to, want) in [
        ("abi 24 8\n", "", ManifestFault::Slots),
        ("param s null 1\n", "", ManifestFault::Slots),
        ("abi 0 8\nabi 8 4", "abi 0 4\nabi 8 8", ManifestFault::Slots),
        ("abi 8 4", "abi 8 8", ManifestFault::Slots),
        ("abi 24 8", "abi 24 4", ManifestFault::Slots),
        ("range32", "range33", ManifestFault::Hint),
        ("range32", "range3", ManifestFault::Hint),
        ("n i32 1", "n i32 1 range32", ManifestFault::Hint),
        ("s null 1", "s null 1 range32", ManifestFault::Hint),
        ("n i32 1", "n i32 0", ManifestFault::Multiple(1)),
        ("n i32 1", "n i32 24", ManifestFault::Multiple(1)),
        ("y ptr 16", "y ptr 512", ManifestFault::Multiple(2)),
        ("s null 1", "s null 0", ManifestFault::Multiple(3)),
        // The bits of the float 1.0 are a multiple of 16, but 1.0 is not.
        ("n i32 1", "n f32 16", ManifestFault::Multiple(1)),
        ("n i32 1", "n u64 1", ManifestFault::Slots),
        ("s null 1", "s u32 1", ManifestFault::Slots),
    ] {
        assert!(lines.contains(from));
        for objects in [object("k_one.hsaco", CODE), vec![]] {
            let Err(e) = kernel_files(
                ObjectKind::Hsaco,
                &[with(&lines.replacen(from, to, 1))],
                &[],
                objects,
            ) else {
                panic!("{to}: taken")
            };
            assert_eq!(
                (e.manifest.as_str(), e.why),
                ("k_one.manifest", want),
                "{from} -> {to}"
            );
        }
    }
}

/// **A struct's fields and a flag are arguments of their own**, each with the kind and the multiple
/// of its own line; so is the pointer after the struct. Without its table the struct is `unread`,
/// and nothing is said of any argument. Refused: a table that ends before the struct does, with a
/// malformed line, or with no run of this struct; and, by the table's name, a table that no kernel
/// asks for.
#[test]
fn a_struct_and_a_flag_are_arguments_of_their_own() {
    let text = String::from_utf8(manifest(8).1).expect("text");
    let head = text.split_once("param ").expect("a parameter").0;
    let lines =
        "param s b24 1\nparam on bool 1\nparam x ptr 16 range32\nabi 0 24\nabi 24 1\nabi 32 8\n";
    let m = || {
        (
            "k_one.manifest".to_string(),
            format!("{head}{lines}").into_bytes(),
        )
    };
    let table = "field s 0 i32 s.n\npad s 4 4\nfield s 8 ptr s.near 4 range32\nfield s 16 ptr s.far 16 index64\n";
    let with = |name: &str, t: &str| vec![(name.to_string(), t.as_bytes().to_vec())];
    let read = |tables: Vec<NamedBytes>| {
        kernel_files(
            ObjectKind::Cubin,
            &[m()],
            &tables,
            object("k_one.cubin", CODE),
        )
        .map(|x| x.kernels.into_iter().next().expect("one"))
    };
    let k = read(with("k_one.fields", table)).unwrap_or_else(|e| panic!("{:?}", e.why));
    assert_eq!(
        (k.unread, &k.slots),
        (
            None,
            &asks([(FOUR, 1), (NEAR, 4), (FAR, 16), (FLAG, 1), (NEAR, 16)])
        )
    );
    let run = |at, bytes, run| ByteRun { at, bytes, run };
    let ptr = |near, multiple| Holds::Pointer { near, multiple };
    let runs = vec![
        run(0, 4, Holds::Number),
        run(4, 4, Holds::Pad),
        run(8, 8, ptr(true, 4)),
        run(16, 8, ptr(false, 16)),
    ];
    let by_value = |param, bytes, spans| ByValue {
        param,
        fields: StructBytes { bytes, spans },
        steps: vec![],
        maps: vec![],
    };
    assert_eq!(
        k.by_value,
        [
            by_value(0, 24, runs),
            by_value(1, 1, vec![run(0, 1, Holds::Flag)])
        ]
    );
    // `by_value_of` gives the same list from the manifest and the table alone.
    let (_, bytes) = m();
    assert_eq!(by_value_of(&bytes, Some(table.as_bytes())), Ok(k.by_value));
    assert_eq!(by_value_of(&bytes, None), Err(ManifestFault::Table(0)));
    let none = read(vec![]).unwrap_or_else(|e| panic!("{:?}", e.why));
    assert_eq!(
        (none.unread, none.slots.len(), none.by_value.len()),
        (Some(0), 0, 0)
    );
    let why = |tables| read(tables).map(|_| ()).map_err(|e| (e.manifest, e.why));
    let last = "field s 16 ptr s.far 16 index64\n";
    // Tables that end where the struct does: two fields on one byte, bytes in no line, an empty
    // run, and a field at a byte that is not a multiple of its width.
    let first = "field s 0 i32 s.n\npad s 4 4\n";
    for start in [
        "field s 0 i32 s.n\nfield s 0 ptr s.x 1 index64\n",
        "",
        "field s 0 i32 s.n\n",
        "pad s 0 0\nfield s 0 i32 s.n\npad s 4 4\n",
        "pad s 0 2\nfield s 2 i32 s.n\npad s 6 2\n",
    ] {
        let wrong = table.replace(first, start);
        assert_eq!(
            why(with("k_one.fields", &wrong)),
            Err(("k_one.manifest".to_string(), ManifestFault::Table(0))),
            "{start}"
        );
        assert_eq!(
            by_value_of(&bytes, Some(wrong.as_bytes())),
            Err(ManifestFault::Table(0)),
            "{start}"
        );
    }
    // A flag whose line has a multiple over 1: no flag but 0 would meet it.
    let two = format!("{head}{lines}")
        .replace("param on bool 1", "param on bool 2")
        .into_bytes();
    assert_eq!(
        by_value_of(&two, Some(table.as_bytes())),
        Err(ManifestFault::Multiple(1))
    );
    // A flag of two bytes is refused; a struct of one byte is read from its table.
    let of = |lines: &str| format!("{head}{lines}").into_bytes();
    assert_eq!(
        by_value_of(&of("param on bool 1\nabi 0 2\n"), None),
        Err(ManifestFault::Table(0))
    );
    let small = ("k_one.manifest".to_string(), of("param s b1 1\nabi 0 1\n"));
    let read_small = kernel_files(
        ObjectKind::Cubin,
        &[small],
        &with("k_one.fields", "field s 0 bool s.x\n"),
        object("k_one.cubin", CODE),
    );
    assert_eq!(
        read_small
            .map(|x| x.kernels[0].by_value.len())
            .map_err(|e| e.why),
        Ok(1)
    );
    for (from, to) in [
        (last, ""),
        (last, "field s 16 ptr s.far\n"),
        ("field s", "field t"),
        ("s 16 ptr", "s 24 ptr"),
    ] {
        let wrong = table
            .replace(from, to)
            .replace("pad s", if from == "field s" { "pad t" } else { "pad s" });
        assert_eq!(
            why(with("k_one.fields", &wrong)),
            Err(("k_one.manifest".to_string(), ManifestFault::Table(0))),
            "{to}"
        );
    }
    let both = [with("k_one.fields", table), with("k_two.fields", table)].concat();
    assert_eq!(
        why(both),
        Err(("k_two.fields".to_string(), ManifestFault::TableUnasked))
    );
    let plain = kernel_files(
        ObjectKind::Cubin,
        &[manifest(8)],
        &with("k_one.fields", table),
        vec![],
    );
    assert_eq!(
        plain.map(|_| ()).map_err(|e| e.why),
        Err(ManifestFault::TableUnasked),
        "a kernel without a struct"
    );
}

/// **A struct whose one byte is a flag needs a table**, though its run is the same as that of a
/// flag that is a parameter. With the table its argument is a flag; without it the struct is
/// `unread`, so no plan may launch the kernel. A flag that is a parameter asks for no table.
#[test]
fn a_struct_of_one_flag_asks_for_its_table() {
    let text = String::from_utf8(manifest(8).1).expect("text");
    let head = text.split_once("param ").expect("a parameter").0;
    let read = |param: &str, table: Option<&str>| {
        let m = (
            "k_one.manifest".to_string(),
            format!("{head}param s {param} 1\nabi 0 1\n").into_bytes(),
        );
        let tables: Vec<NamedBytes> = table
            .map(|t| ("k_one.fields".to_string(), t.as_bytes().to_vec()))
            .into_iter()
            .collect();
        kernel_files(
            ObjectKind::Cubin,
            &[m],
            &tables,
            object("k_one.cubin", CODE),
        )
        .map(|x| (x.kernels[0].unread, x.kernels[0].slots.clone()))
        .map_err(|e| e.why)
    };
    let table = "field s 0 bool s.on\n";
    assert_eq!(read("b1", Some(table)), Ok((None, asks([(FLAG, 1)]))));
    assert_eq!(read("bool", Some(table)), Err(ManifestFault::TableUnasked));
    assert_eq!(
        read("b1", Some("field s 0 u8 s.on\n")),
        Err(ManifestFault::Table(0)),
        "a number of one byte is no flag"
    );
    assert_eq!(read("b1", None), Ok((Some(0), vec![])));
    assert_eq!(read("bool", None), Ok((None, asks([(FLAG, 1)]))));
}

/// The largest multiple that is taken is 256: the start of a buffer is known to be a multiple of
/// it.
#[test]
fn a_number_of_256_is_taken() {
    let (name, text) = manifest(8);
    let text = String::from_utf8(text)
        .expect("text")
        .replace("x ptr 16", "x ptr 256")
        .into_bytes();
    let got = kernel_files(
        ObjectKind::Hsaco,
        &[(name, text)],
        &[],
        object("k_one.hsaco", CODE),
    )
    .unwrap_or_else(|e| panic!("{:?}", e.why));
    assert_eq!(got.kernels[0].slots, asks([(FAR, 256)]));
}

/// No committed MI210 manifest is refused, so the `param` and `abi` lines of each agree.
/// `kernel_files` takes the code objects' manifests as kernels, and `pick_files` takes the library
/// calls' manifests alone.
#[test]
fn the_committed_manifests_are_kernels_and_picks() {
    let read = |dir: &str| -> Vec<NamedBytes> {
        let files = std::fs::read_dir(dir)
            .expect("the directory")
            .map(|e| e.expect("an entry").path());
        let files = files.filter(|p| p.extension().is_some_and(|x| x == "manifest"));
        files
            .map(|p| {
                (
                    p.display().to_string(),
                    std::fs::read(p).expect("a manifest"),
                )
            })
            .collect()
    };
    let kernels = read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../kernels/mi210/kernels/gfx90a/manifests"
    ));
    let picks = read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../kernels/mi210/kernels/hipblaslt/manifests"
    ));
    let got = kernel_files(ObjectKind::Hsaco, &kernels, &[], vec![])
        .unwrap_or_else(|e| panic!("{}: {:?}", e.manifest, e.why));
    assert!(got.kernels.is_empty() && !got.missing.is_empty());
    assert!(
        pick_files(kernels, [1; 6]).expect("manifests").is_empty(),
        "a code object is no pick"
    );
    let n = picks.len();
    assert!(n > 0);
    assert_eq!(pick_files(picks, [1; 6]).expect("manifests").len(), n);
    let refused =
        pick_files(vec![("x".into(), b"no manifest".to_vec())], [1; 6]).expect_err("no manifest");
    assert_eq!(
        (refused.manifest.as_str(), refused.why),
        ("x", ManifestFault::NotAManifest)
    );
}

/// **Every committed H100 manifest with a tensor map or an unsigned number reads**: an unsigned
/// number is one argument, and a tensor map is a parameter or lies in a struct. As many maps are
/// read as the manifest has `family tmap` lines, and as many are written as have a line that ends
/// in `write`.
#[test]
fn the_committed_h100_manifests_read_with_their_maps() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../kernels/h100/kernels");
    let (mut unsigned, mut kernels, mut maps, mut written) = (0, 0, 0, 0);
    for family in std::fs::read_dir(root)
        .expect("the directory")
        .map(|e| e.expect("an entry").path())
    {
        for file in std::fs::read_dir(family.join("manifests"))
            .into_iter()
            .flatten()
            .map(|e| e.expect("an entry").path())
        {
            let bytes = std::fs::read(&file).expect("a manifest");
            let text = std::str::from_utf8(&bytes).expect("text");
            let params = text.lines().filter_map(|l| l.strip_prefix("param "));
            let kinds: Vec<&str> = params
                .map(|l| l.split(' ').nth(1).expect("a kind"))
                .collect();
            let of_maps: Vec<&str> = text
                .lines()
                .filter(|l| l.starts_with("family tmap "))
                .collect();
            let lines = of_maps.len();
            // The driver refuses a box whose row is longer than the swizzle's span: found here, not
            // first on a GPU.
            for l in &of_maps {
                let words: Vec<&str> = l.split(' ').collect();
                let behind = |k: &str| {
                    words
                        .iter()
                        .position(|w| *w == k)
                        .and_then(|i| words.get(i + 1))
                        .copied()
                };
                let bytes = match words[3] {
                    "u8" => 1,
                    "f32" | "tf32" => 4,
                    _ => 2,
                };
                let row = behind("box")
                    .and_then(|n| n.parse::<u64>().ok())
                    .map(|n| n * bytes);
                let span = behind("swizzle")
                    .and_then(|s| s.strip_suffix('b'))
                    .and_then(|n| n.parse::<u64>().ok());
                assert!(
                    row.zip(span).is_none_or(|(row, span)| row <= span),
                    "{}: {l}",
                    file.display()
                );
            }
            if lines == 0 && !kinds.contains(&"u32") && !kinds.contains(&"u64") {
                continue;
            }
            let stem = file.file_stem().expect("a name").to_str().expect("text");
            let table = std::fs::read(family.join("structs").join(format!("{stem}.fields"))).ok();
            let by_value =
                by_value_of(&bytes, table.as_deref()).unwrap_or_else(|e| panic!("{stem}: {e:?}"));
            assert!(
                by_value
                    .iter()
                    .all(|v| !matches!(kinds[v.param as usize], "u32" | "u64")),
                "{stem}"
            );
            let read: Vec<&Map> = by_value.iter().flat_map(|v| &v.maps).collect();
            assert_eq!(read.len(), lines, "{stem}: each line is one map");
            unsigned += usize::from(kinds.contains(&"u32") || kinds.contains(&"u64"));
            kernels += usize::from(lines > 0);
            maps += lines;
            let stored = read.iter().filter(|m| m.written).count();
            assert_eq!(
                stored,
                of_maps.iter().filter(|l| l.ends_with(" write")).count(),
                "{stem}: a line says that the kernel writes"
            );
            written += stored;
        }
    }
    println!(
        "{kernels} kernels with {maps} maps, {written} written; {unsigned} with an unsigned number"
    );
    assert!(unsigned > 0 && kernels > 0 && maps > written && written > 0);
}

/// The manifest of FlashInfer's FP8 matrix product for 1,024 outputs, and the table of its struct.
#[allow(clippy::expect_used, reason = "a test's files: it fails loudly")]
fn product() -> (String, Vec<u8>) {
    let set = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../kernels/h100/kernels/sm90-fp8-linear");
    let entry = "dgswab_n1024_k2048_b128x16_s8_c1";
    let text = std::fs::read_to_string(set.join(format!("manifests/{entry}.manifest")))
        .expect("the manifest");
    (
        text,
        std::fs::read(set.join(format!("structs/{entry}.fields"))).expect("the table"),
    )
}

/// **The four maps of that product have the sizes that their lines give for the launch's number of
/// rows**: with 5 rows the map of the activations has 5 rows, the map of their scales 8 (rounded up
/// to a multiple of 4), and the box of the result's map 5; with 512 rows that box has 16. `rows` is
/// the first number of the struct, argument 2 of the launch.
#[test]
fn an_fp8_product_has_its_four_maps() {
    let (text, table) = product();
    let by_value = by_value_of(text.as_bytes(), Some(&table)).expect("reads");
    assert_eq!(
        by_value
            .iter()
            .map(|v| (v.param, v.maps.len()))
            .collect::<Vec<_>>(),
        [(2, 0), (3, 1), (4, 1), (5, 1), (6, 1)]
    );
    let at = |i: usize, rows: u64| {
        let v = &by_value[i];
        let args = [None, None, Some(rows), None, None, None, None, None];
        let m = map_at(
            &v.maps[0],
            &sizes_of(&v.steps, &args).expect("numbers"),
            0x1000,
        )
        .expect("the driver may be asked");
        (
            m.elem,
            m.dims,
            m.strides,
            m.tile,
            (m.swizzle, m.l2, m.fill),
            v.maps[0].written,
        )
    };
    assert_eq!(
        at(1, 5),
        (
            0,
            vec![2048, 1024],
            vec![2048],
            vec![128, 128],
            (3, 3, 0),
            false
        )
    );
    assert_eq!(
        at(2, 5),
        (
            0,
            vec![2048, 5],
            vec![2048],
            vec![128, 16],
            (3, 3, 0),
            false
        )
    );
    assert_eq!(
        at(3, 5),
        (7, vec![8, 16], vec![32], vec![16, 1], (0, 3, 0), false)
    );
    assert_eq!(
        at(4, 5),
        (9, vec![1024, 5], vec![2048], vec![128, 5], (0, 3, 0), true)
    );
    assert_eq!(at(4, 512).3, [128, 16]);
}

/// **A manifest that does not describe one of its tensor maps is refused, by the index of the map's
/// parameter.** Refused:
/// - a map with no line or with two, or whose line does not end in `read` or `write`;
/// - a line with an unknown element type, size or keyword;
/// - a size whose name no `carry` line gives, that two lines give (the second in any form), or that
///   stands for a pointer;
/// - two parameters of one name;
/// - a line for a map that the kernel does not have, by the number of parameters;
/// - a map whose `param` line does not ask for a multiple of 16.
#[test]
fn a_map_that_is_not_said_is_refused() {
    let (text, table) = product();
    let why = |from: &str, to: &str| {
        assert!(text.contains(from), "{from}");
        by_value_of(text.replacen(from, to, 1).as_bytes(), Some(&table)).expect_err(to)
    };
    let b = "family tmap tensor_map_b u8 dims 2048 rows strides packed box 128 16 swizzle 128b l2 256b read\n";
    let carry = "family carry rows in problem_input 0\n";
    let at = |line: &str| ManifestFault::Map(if line.contains("tensor_map_b") { 4 } else { 3 });
    assert_eq!(why(b, ""), at(b), "no line");
    assert_eq!(why(b, &b.repeat(2)), at(b), "two lines");
    for (from, to) in [
        (" read\n", "\n"),
        (" read\n", " reads\n"),
        (" read\n", " oob one read\n"),
        (" read\n", " in problem_input 0 read\n"),
        (" u8 ", " u4 "),
        ("dims 2048 rows", "dims 2048"),
        ("dims 2048 rows", "dims 2048 row"),
        ("dims 2048 rows", "dims 2048 mul(rows,2"),
        ("dims 2048 rows", "dims 2048 mul(rows)"),
        ("dims 2048 rows", "dims 2048 ceil(rows,rows)"),
        ("dims 2048 rows", "dims 2048 add(rows,2)"),
        ("strides packed", "strides"),
        ("strides packed", "strides packed packed"),
        ("box 128 16", "box 128"),
        ("swizzle 128b", "swizzle 256b"),
        ("l2 256b", "l2 32b"),
    ] {
        assert!(b.contains(from), "{from}");
        assert_eq!(why(b, &b.replacen(from, to, 1)), at(b), "{from} -> {to}");
    }
    // The first map with `rows` as a size is `tensor_map_b`, so it is the one refused.
    for to in [
        String::new(),
        carry.repeat(2),
        "family carry rows in problem_input 8\n".to_string(),
        "family carry rows in problem_input 4\n".to_string(),
        "family carry rows in gmem_d 0\n".to_string(),
        "family carry rows in nobody 0\n".to_string(),
        "family carry rows problem_input 0\n".to_string(),
        // A correct line, and before or after it one of the same name with a word too few or too
        // many, or with the name alone.
        format!("{carry}family carry rows in problem_input\n"),
        format!("{carry}family carry rows in problem_input 0 0\n"),
        format!("family carry rows in problem_input 0 0\n{carry}"),
        format!("{carry}family carry rows\n"),
    ] {
        assert_eq!(why(carry, &to), at(b), "{to:?}");
    }
    let count = text.lines().filter(|l| l.starts_with("param ")).count();
    let more = b.replace("tensor_map_b", "tensor_map_x");
    assert_eq!(
        why(b, &format!("{b}{more}")),
        ManifestFault::Map(count),
        "a line of a map that there is none of"
    );
    assert_eq!(
        why("param tensor_map_b tmap 16", "param tensor_map_b tmap 1"),
        ManifestFault::Multiple(4)
    );
    assert_eq!(
        why("param tensor_map_b tmap 16", "param problem_input tmap 16"),
        ManifestFault::Name(4),
        "two parameters of one name"
    );
}

/// One digest pins the paths, the bytes, the order and the number of the files in a set.
#[test]
fn a_set_is_taken_only_as_its_list_names_it() {
    let set = |files: &[(&str, &str)]| -> Vec<NamedBytes> {
        files
            .iter()
            .map(|(n, b)| (n.to_string(), b.as_bytes().to_vec()))
            .collect()
    };
    let (a, b) = (("so/a", "alpha"), ("so/b", "beta"));
    let list = format!("so/a {}\nso/b {}\n", hex(b"alpha"), hex(b"beta"));
    let pin = sha256(list.as_bytes());
    let got = pinned_files(set(&[a, b]), &pin).expect("the set");
    assert_eq!((got.len(), got[1].2), (2, sha256(b"beta")));
    let joined = format!("so/a {}\nso/b", hex(b"alpha"));
    let wrong: [&[(&str, &str)]; 7] = [
        &[a],
        &[b, a],
        &[a, b, b],
        &[a, ("so/b", "Beta")],
        &[a, ("so/c", "beta")],
        &[(joined.as_str(), "beta")],
        &[],
    ];
    for files in wrong {
        let back = pinned_files(set(files), &pin).expect_err("another set");
        assert_eq!(back.len(), files.len(), "handed back");
    }
    assert!(
        pinned_files(vec![], &sha256(b"")).is_err(),
        "a set of no file"
    );
}

/// What a launch needs of shared memory is what the one `family shared-need` line of its manifest
/// says: a number of bytes, or that and so many more for each unit of an integer parameter that it
/// names. Without the line nothing is said. A line of another form, or a second one, is refused.
#[test]
fn what_a_launch_needs_is_the_manifests_line() {
    let with = |line: &str| {
        let (name, text) = manifest(8);
        let text = String::from_utf8(text).expect("text");
        let head = text.split_once("param ").expect("a parameter").0;
        let lines =
            "param x ptr 16\nparam err ptr 4\nparam d u32 1\nparam eps f32 1\nabi 0 8\nabi 8 8\nabi 16 4\nabi 20 4\n";
        let files = [(name, format!("{head}{lines}{line}").into_bytes())];
        kernel_files(ObjectKind::Hsaco, &files, &[], object("k_one.hsaco", CODE))
            .map(|x| x.kernels[0].need)
            .map_err(|e| e.why)
    };
    let need = |fixed, item, slot| {
        Ok(Some(SharedMemoryNeed {
            registered_bytes: 16,
            fixed_bytes: fixed,
            bytes_per_argument_unit: item,
            argument: slot,
        }))
    };
    assert_eq!(with(""), Ok(None));
    assert_eq!(with("family other 1 2\n"), Ok(None));
    assert_eq!(with("family shared-need 32\n"), need(32, 0, None));
    assert_eq!(with("family shared-need 32 4 d\n"), need(32, 4, Some(2)));
    for wrong in [
        "family shared-need\n",
        "family shared-need 32 4\n",
        "family shared-need 32 4 d 1\n",
        "family shared-need x\n",
        "family shared-need 4294967296\n",
        "family shared-need 32 4 b\n",
        "family shared-need 32 4 params.b\n",
        "family shared-need 32 4 err\n",
        "family shared-need 32 4 eps\n",
        "family shared-need 32\nfamily shared-need 32\n",
    ] {
        assert_eq!(with(wrong), Err(ManifestFault::Need), "{wrong}");
    }
}

/// A `shared-need` line that names a parameter after a struct is refused, by the manifest's name,
/// with the struct's table and without it: the parameter's index is not its argument's there. One
/// that names a parameter before the struct is read.
#[test]
fn a_need_behind_a_struct_is_refused() {
    let with = |lines: &str, tables: &[NamedBytes]| {
        let (name, text) = manifest(8);
        let text = String::from_utf8(text).expect("text");
        let head = text.split_once("param ").expect("a parameter").0;
        let files = [(
            name,
            format!("{head}{lines}family shared-need 32 4 d\n").into_bytes(),
        )];
        kernel_files(
            ObjectKind::Hsaco,
            &files,
            tables,
            object("k_one.hsaco", CODE),
        )
        .map(|x| x.kernels[0].need)
        .map_err(|e| (e.manifest, e.why))
    };
    let table = [(
        "k_one.fields".to_string(),
        b"field s 0 ptr s.x 16 index64\nfield s 8 ptr s.y 16 index64\n".to_vec(),
    )];
    let behind = "param s b16 1\nparam d u32 1\nabi 0 16\nabi 16 4\n";
    let before = "param d u32 1\nparam s b16 1\nabi 0 4\nabi 8 16\n";
    let named = manifest(8).0;
    for tables in [&table[..], &[]] {
        assert_eq!(
            with(behind, tables),
            Err((named.clone(), ManifestFault::Need))
        );
        assert_eq!(
            with(before, tables),
            Ok(Some(SharedMemoryNeed {
                registered_bytes: 16,
                fixed_bytes: 32,
                bytes_per_argument_unit: 4,
                argument: Some(0)
            }))
        );
    }
}

/// Every committed H100 manifest that says what a launch needs of shared memory reads, and the
/// fixed part of that need, which no argument changes, is no more than the kernel is given.
#[test]
fn the_committed_needs_read() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../kernels/h100/kernels");
    let mut seen = 0;
    for family in std::fs::read_dir(root)
        .expect("the directory")
        .map(|e| e.expect("an entry").path())
    {
        let files = std::fs::read_dir(family.join("manifests"))
            .into_iter()
            .flatten();
        for file in files.map(|e| e.expect("an entry").path()) {
            let text = std::fs::read_to_string(&file).expect("a manifest");
            let Some(line) = text
                .lines()
                .find_map(|l| l.strip_prefix("family shared-need "))
            else {
                continue;
            };
            // A manifest without `param` lines is passed over: device initialization refuses it.
            if !text.lines().any(|l| l.starts_with("param ")) {
                continue;
            }
            let word = |of: &str| {
                of.split(' ')
                    .next()
                    .expect("a word")
                    .parse::<u32>()
                    .expect("a number")
            };
            let shared = text
                .lines()
                .find_map(|l| l.strip_prefix("shared "))
                .map(word)
                .expect("a shared line");
            let name = file
                .file_stem()
                .expect("a name")
                .to_str()
                .expect("text")
                .to_owned();
            // Neither its object nor a struct's table is given: the manifest is read, and listed as
            // missing its object.
            let got = kernel_files(
                ObjectKind::Cubin,
                &[(name.clone(), text.clone().into_bytes())],
                &[],
                vec![],
            );
            assert_eq!(
                got.map(|x| x.missing).map_err(|e| e.why),
                Ok(vec![name.clone()])
            );
            assert!(word(line) <= shared, "{name}: {line} of {shared}");
            seen += 1;
        }
    }
    assert!(seen > 0);
}
