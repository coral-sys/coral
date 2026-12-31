//! The launch digest table against the manifests: the generated file is what the manifests give,
//! and each launch fact the digest covers changes it (controls: another symbol, other shared bytes,
//! another algorithm byte, and a refused cluster line).

use super::*;
use coral_backend_gpu::files::KernelFile;
use coral_backend_gpu::table::{coll_digest, kernel_digest, pick_parts};

fn kernels() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../std/kernels/mi210/kernels")
}

fn read(rel: &str) -> String {
    let p = kernels().join(rel);
    let t = std::fs::read_to_string(&p);
    assert!(t.is_ok(), "cannot read {}", p.display());
    t.unwrap_or_default()
}

const KERNEL: &str = "gfx90a/manifests/embed_gather_bf16.manifest";
const PICK: &str = "hipblaslt/manifests/lt_l31_tp1_down_m1_8c4e3458.manifest";

fn launch_table_entry(text: &str) -> Row {
    let r = code_object_row(text.as_bytes());
    assert!(r.is_ok(), "{r:?}");
    r.unwrap_or_else(|e| panic!("{e}"))
}

fn pick(text: &str) -> Row {
    let r = pick_row(text.as_bytes());
    assert!(r.is_ok(), "{r:?}");
    r.unwrap_or_else(|e| panic!("{e}"))
}

#[test]
fn the_generated_file_is_what_the_manifests_give() {
    let t = table(&kernels());
    assert!(t.is_ok(), "{t:?}");
    let want = render(&t.unwrap_or_default());
    let have = include_str!("../../../std/kernels/mi210/src/launch_digests.rs");
    assert!(
        have == want,
        "std/kernels/mi210/src/launch_digests.rs is stale: regenerate it with `cargo run -p coral-contract-scaffold -- sync`"
    );
}

/// A row stands in one line however long its name is: rustfmt would give each four.
#[test]
fn a_row_is_one_line() {
    let row = |entry: &str| Row {
        entry: entry.into(),
        digest: [0xab; 32],
        ..launch_table_entry(&read(KERNEL))
    };
    let (long, hex) = ("e".repeat(90), "ab".repeat(32));
    let text = render(&[row("a"), row(&long)]);
    let want = format!("#[rustfmt::skip]\npub const LAUNCH_DIGESTS: &[(&str, &str)] = &[\n    (\"a\", \"{hex}\"),\n    (\"{long}\", \"{hex}\"),\n];\n");
    assert!(text.ends_with(&want), "{text}");
}

/// The kernel of manifest `b` as startup has it, without its object. Its digest covers the
/// parameters passed by value.
fn opened(b: &[u8], by_value: Vec<ByValue>) -> KernelFile {
    let m = parse_manifest(b).expect("a manifest");
    let CodeForm::Kernel(k) = m.code else {
        panic!("no kernel")
    };
    KernelFile {
        code: vec![],
        code_sha256: decode_sha256(b, m.code_sha256).expect("a pin"),
        symbol: b[k.symbol.start..k.symbol.end].to_vec(),
        smem: k.shared,
        block: [k.block.x, k.block.y, k.block.z],
        abi_sizes: vec![],
        slots: vec![],
        unread: None,
        need: None,
        by_value,
        cluster: launch_facts_of(b).expect("its cluster").0,
        pdl: launch_facts_of(b).expect("its early start").1,
        manifest: String::new(),
    }
}

/// **Every row of both devices' lists is the digest that startup gives the kernel**, with the
/// struct table that lies with its manifest: a kernel's is `kernel_digest`, a library product's is
/// `pick_parts`. The collectives have no reader but the one that makes the rows. The rows of
/// kernels whose parameters startup does not read are named here, with the parameter: no plan may
/// launch them, and their digest leaves the parameters out.
#[test]
fn every_row_of_both_lists_is_the_openings_digest() {
    let mi210: &[(&str, &str)] = coral_kernel_mi210::launch_digests::LAUNCH_DIGESTS;
    let (mut other, mut unread, mut asked) = (vec![], vec![], [0; 3]);
    for (device, list) in [
        ("mi210", mi210),
        ("h100", coral_kernel_h100::launch_digests::LAUNCH_DIGESTS),
    ] {
        let all = manifests(&kernels().join("../..").join(device).join("kernels"), true)
            .expect("the manifests");
        let before = other.len();
        for (entry, listed) in list {
            let name = format!("manifests/{entry}.manifest");
            let of: Vec<_> = all.iter().filter(|p| p.ends_with(&name)).collect();
            let [path] = of[..] else {
                panic!("{device} {entry}: {of:?}")
            };
            let b = std::fs::read(path).expect("a manifest");
            let library = matches!(
                parse_manifest(&b).expect("a manifest").code,
                CodeForm::Library
            );
            let digest = match (
                library,
                path.parent().is_some_and(|p| {
                    p.ends_with("rccl/manifests") || p.ends_with("nccl/manifests")
                }),
            ) {
                (_, true) => {
                    asked[2] += 1;
                    continue;
                }
                (true, false) => {
                    asked[1] += 1;
                    pick_parts(&b).expect("a product").digest
                }
                (false, false) => {
                    asked[0] += 1;
                    let by_value =
                        by_value_of(&b, struct_table(path).expect("its table").as_deref())
                            .unwrap_or_else(|why| {
                                unread.push(format!("{device} {entry}: {why:?}"));
                                vec![]
                            });
                    kernel_digest(&opened(&b, by_value)).expect("a digest")
                }
            };
            if hex(&digest) != *listed {
                other.push(format!(
                    "{device} {entry}: listed {listed}, opened {}",
                    hex(&digest)
                ));
            }
        }
        println!(
            "{device}: {} rows, {} of another digest",
            list.len(),
            other.len() - before
        );
    }
    println!(
        "{} kernels, {} products, {} collectives; not read: {unread:#?}",
        asked[0], asked[1], asked[2]
    );
    assert!(asked.iter().all(|n| *n > 0), "{asked:?}");
    assert_eq!(other, Vec::<String>::new());
    let known = ["mi210 car_1stage_bf16_w2: Table(1)"];
    assert_eq!(unread, known);
}

#[test]
fn every_entry_is_filed_once_and_has_a_row() {
    let t = table(&kernels()).unwrap_or_default();
    assert!(t.len() > 300, "{} rows", t.len());
    assert!(t.windows(2).all(|w| w[0].entry < w[1].entry));
}

#[test]
fn another_symbol_gives_another_digest() {
    let m = read(KERNEL);
    let other = m.replace("symbol coral_embed_gather\n", "symbol coral_embed_gathex\n");
    assert_ne!(other, m);
    assert_ne!(
        launch_table_entry(&other).digest,
        launch_table_entry(&m).digest
    );
}

#[test]
fn other_shared_bytes_give_another_digest() {
    let m = read(KERNEL);
    let other = m.replace("shared 0\n", "shared 16\n");
    assert_ne!(other, m);
    assert_ne!(
        launch_table_entry(&other).digest,
        launch_table_entry(&m).digest
    );
}

#[test]
fn another_algorithm_byte_gives_another_digest() {
    let m = read(PICK);
    let line = m
        .lines()
        .find(|l| l.starts_with("family lt-algo "))
        .unwrap_or_default()
        .to_string();
    let mut flipped: Vec<u8> = line.clone().into_bytes();
    let last = flipped.len() - 1;
    flipped[last] = if flipped[last] == b'0' { b'1' } else { b'0' };
    let other = m.replace(&line, &String::from_utf8(flipped).unwrap_or_default());
    assert_ne!(other, m);
    assert_ne!(pick(&other).digest, pick(&m).digest);
}

/// A struct's layout is in the digest: without its table the kernel has no row, and another list of
/// fields gives another one. A table that startup does not read counts as one that is not there to
/// it: no plan launches the kernel.
#[test]
fn a_struct_without_its_table_has_no_row_and_another_layout_another_digest() {
    let set = kernels().join("../../h100/kernels/sm90-fa3");
    let entry = "fa3_prepare_varlen_w1";
    let of = |dir: &str, end: &str| {
        std::fs::read_to_string(set.join(dir).join(format!("{entry}.{end}"))).expect("a file")
    };
    let (m, t) = (of("manifests", "manifest"), of("structs", "fields"));
    let why = "parameter blockm_divmod is a struct (b12), and its table is not given";
    assert_eq!(code_object_row(m.as_bytes()), Err(why.to_string()));
    let row = |t: &str| {
        code_object_row_of(m.as_bytes(), Some(t.as_bytes()))
            .expect("a row")
            .digest
    };
    let other = t.replacen(
        "field blockm_divmod 0 i32 ",
        "field blockm_divmod 0 u32 ",
        1,
    );
    assert_ne!(other, t);
    assert_eq!(
        row(&other),
        row(&t),
        "the sign of a number is no part of a layout"
    );
    let runs = |t: &str| {
        by_value_of(m.as_bytes(), Some(t.as_bytes()))
            .map(|all| all.iter().map(|v| v.fields.spans.len()).sum::<usize>())
    };
    let whole = runs(&t).expect("the kernel's own table");
    let halves =
        "field blockm_divmod 0 bool a\nfield blockm_divmod 1 bool b\npad blockm_divmod 2 2\n";
    let line = t
        .lines()
        .find(|l| l.starts_with("field blockm_divmod 0 "))
        .expect("the first field");
    let split = t.replacen(&format!("{line}\n"), halves, 1);
    assert_eq!(
        runs(&split),
        Ok(whole + 2),
        "one run became three, and the table is taken"
    );
    assert_ne!(row(&split), row(&t));
    // A number of one byte is refused, so no layout is in its digest: neither that of the flags nor
    // the kernel's own.
    let number = split.replacen(" bool b", " u8 b", 1);
    assert_ne!(number, split);
    assert!(
        matches!(runs(&number), Err(ManifestFault::Table(_))),
        "{:?}",
        runs(&number)
    );
    assert!(row(&number) != row(&split) && row(&number) != row(&t));
}

/// **A field's kind, multiple and reach are in the digest**: a table that says another one of a
/// pointer is another launch. Each word of one pointer's line is changed alone, in the table of the
/// attention kernel of the H100.
#[test]
fn another_kind_multiple_or_reach_of_a_field_gives_another_digest() {
    let set = kernels().join("../../h100/kernels/sm90-fa3");
    let entry = "fa3_fwd_hd128_bf16_paged_causal_m64";
    let of = |dir: &str, end: &str| {
        std::fs::read_to_string(set.join(dir).join(format!("{entry}.{end}"))).expect("a file")
    };
    let (m, t) = (of("manifests", "manifest"), of("structs", "fields"));
    let row = |t: &str| {
        code_object_row_of(m.as_bytes(), Some(t.as_bytes()))
            .expect("a row")
            .digest
    };
    let line = t
        .lines()
        .find(|l| l.split(' ').nth(3) == Some("ptr"))
        .expect("a pointer");
    let words: Vec<&str> = line.split(' ').collect();
    let [field, param, at, _, path, multiple, reach] = words[..] else {
        panic!("{line}")
    };
    let start = format!("{field} {param} {at}");
    let multiple2 = if multiple == "256" { "128" } else { "256" };
    let reach2 = if reach == "index64" {
        "range32"
    } else {
        "index64"
    };
    let mut digests = vec![row(&t)];
    for (what, other) in [
        ("kind", format!("{start} i64 {path}")),
        (
            "multiple",
            format!("{start} ptr {path} {multiple2} {reach}"),
        ),
        ("reach", format!("{start} ptr {path} {multiple} {reach2}")),
    ] {
        let digest = row(&t.replacen(line, &other, 1));
        assert!(
            !digests.contains(&digest),
            "another {what} gives a digest that is there already"
        );
        digests.push(digest);
    }
    // The path is a name for the reader of the table alone.
    let renamed = format!("{start} ptr {path}x {multiple} {reach}");
    assert_eq!(row(&t.replacen(line, &renamed, 1)), digests[0]);
}

/// A family binder's copy says no parameter's kind. One with a flag or a struct, by the size, has
/// no row, so it is not taken for its original.
#[test]
fn a_copy_that_leaves_a_struct_unsaid_is_refused() {
    let m = read("gfx90a/own/embed/embed_gather_bf16.manifest");
    assert_eq!(
        launch_table_entry(&m).digest,
        launch_table_entry(&read(KERNEL)).digest
    );
    for bytes in [1, 128] {
        let other = m.replacen("abi 48 8\n", &format!("abi 48 {bytes}\n"), 1);
        assert_ne!(other, m);
        let why = format!("parameter 6 has {bytes} bytes, and no `param` line says what it is");
        assert_eq!(code_object_row(other.as_bytes()), Err(why));
    }
}

/// **A row's digest is startup's for each form of the two lines**: a cluster is in it, an early
/// start is not. A line that startup does not take has no row. No kernel of the MI210 has either:
/// its rows are made by a function that refuses both.
#[test]
fn the_cluster_is_in_the_digest_and_the_early_start_is_not() {
    let with = |lines: &str| read(KERNEL).replace("shared 0\n", &format!("shared 0\n{lines}"));
    let plain = launch_table_entry(&with("")).digest;
    let clustered = launch_table_entry(&with("cluster 2 1 1\n")).digest;
    assert_ne!(clustered, plain);
    for lines in [
        "cluster 2 1 1\n",
        "pdl wait-first\n",
        "cluster 2 1 1\npdl wait-first trigger-after-wait\n",
        "pdl wait-first-after params.n\n",
    ] {
        let m = with(lines);
        let d = launch_table_entry(&m).digest;
        assert_eq!(
            d,
            if lines.starts_with("cluster") {
                &clustered
            } else {
                &plain
            }
            .clone(),
            "{lines}"
        );
        let by_value = by_value_of(m.as_bytes(), None).expect("reads");
        assert_eq!(
            kernel_digest(&opened(m.as_bytes(), by_value)),
            Some(d),
            "{lines}"
        );
        assert_eq!(
            gfx90a_row(m.as_bytes(), None),
            Err(
                "a cluster or pdl line (gfx90a launches no cluster, and nothing early)".to_string()
            )
        );
    }
    for (lines, why) in [("cluster 0 1 1\n", "Cluster"), ("pdl wait-last\n", "Pdl")] {
        assert_eq!(
            code_object_row(with(lines).as_bytes()),
            Err(format!("startup refuses it: {why}")),
            "{lines}"
        );
    }
}

#[test]
fn a_pick_is_not_a_kernel_and_a_kernel_is_not_a_pick() {
    assert_eq!(
        code_object_row(read(PICK).as_bytes()),
        Err("not a kernel binary".to_string())
    );
    assert_eq!(
        pick_row(read(KERNEL).as_bytes()),
        Err("not a library call".to_string())
    );
}

#[test]
fn the_collective_set_digest_is_the_codecs_and_the_catalogs() {
    let m = read(SUM);
    let line = m
        .lines()
        .find(|l| l.starts_with("code-sha256 "))
        .unwrap_or_default();
    let mut pin = [0u8; 32];
    for (i, b) in pin.iter_mut().enumerate() {
        *b = u8::from_str_radix(&line[12 + 2 * i..14 + 2 * i], 16).unwrap_or(0);
    }
    let simt = rccl::library_set_digest(pin, rccl::TUNER_SHA256);
    let codec = library_set(&[
        ("librccl.so.1", pin),
        ("coral_tuner.so", rccl::TUNER_SHA256),
    ]);
    assert_eq!(
        codec,
        Some(simt),
        "the backend's file-list digest and the codec's library_set disagree"
    );
    let catalog = "1525e3b6f50841467d31941736da975c7f47b541b714c61f22284b727a621c5d";
    assert_eq!(
        hex(&simt),
        catalog,
        "the RCCL library set the manifests pin"
    );
}

const SUM: &str = "rccl/manifests/rccl_all_reduce_sum_h4096_bf16.manifest";
const NCCL: &str = "../../h100/kernels/nccl/manifests";

/// The text of the manifest of `entry`, a call of NCCL's.
fn nccls(entry: &str) -> String {
    read(&format!("{NCCL}/{entry}.manifest"))
}

/// `text` with its one `from` as `to`.
fn with(text: &str, from: &str, to: &str) -> String {
    assert_eq!(text.matches(from).count(), 1, "{from:?} stands there once");
    text.replace(from, to)
}

#[test]
fn each_collectives_manifest_says_its_call() {
    let of = |text: &str| manifest_call(text.as_bytes()).expect("a call");
    assert_eq!(of(&read(SUM)), (CollOp::AllReduceSum, RCCL_BFLOAT16, 2));
    let cast = read("rccl/manifests/rccl_broadcast_h1_i32.manifest");
    assert_eq!(of(&cast), (CollOp::Broadcast { root: 0 }, RCCL_INT32, 2));
    assert_eq!(
        of(&with(&cast, "broadcast 0 2", "broadcast 1 2")).0,
        CollOp::Broadcast { root: 1 }
    );
    assert_eq!(
        of(&nccls("nccl_all_gather_w2_vh9_f32")),
        (CollOp::AllGather, FLOAT32, 2)
    );
    // The choice of the experts with its weights: numbers of 32 bits, whatever they are.
    assert_eq!(
        of(&nccls("nccl_all_gather_w2_vh17_i32")),
        (CollOp::AllGather, RCCL_INT32, 2)
    );
    assert_eq!(FLOAT32, coral_driver_hip::RCCL_FLOAT32);
    assert_eq!(
        of(&nccls("nccl_all_reduce_sum_w4_h4096_bf16")),
        (CollOp::AllReduceSum, RCCL_BFLOAT16, 4)
    );
    // The name says nothing.
    assert_eq!(
        of(&with(
            &read(SUM),
            "entry rccl_all_reduce_sum_h4096_bf16",
            "entry a_name"
        )),
        of(&read(SUM))
    );
}

/// **One call under two band tables is two launches**: the manifest says the table behind its call,
/// and the digest holds it. A gather is two as well, though both tables run it alike. The table is
/// no part of the call, stands there once, and NCCL has none by that word.
#[test]
fn a_call_under_the_tree_table_is_another_launch() {
    for path in [SUM, "rccl/manifests/rccl_all_gather_w2_vh2_i32.manifest"] {
        let ring = read(path);
        let line = ring
            .lines()
            .find(|l| l.starts_with("family coll "))
            .expect("its call");
        let under = |table: &str| with(&ring, &format!("{line}\n"), &format!("{line} {table}\n"));
        let tree = under("tree");
        let digest = |m: &str| coll_row(m.as_bytes()).expect("a row").digest;
        assert_ne!(digest(&ring), digest(&tree), "{path}");
        assert_eq!(
            manifest_call(ring.as_bytes()),
            manifest_call(tree.as_bytes()),
            "{path}"
        );
        for planted in ["ring", "tree tree", "Tree"] {
            assert!(
                coll_row(under(planted).as_bytes()).is_err(),
                "{path}: {planted}"
            );
        }
    }
    let theirs = with(
        &nccls("nccl_all_reduce_sum_h4096_bf16"),
        "all-reduce-sum 2 bf16",
        "all-reduce-sum 2 bf16 tree",
    );
    let why = coll_row(theirs.as_bytes())
        .map(|r| r.entry)
        .expect_err("NCCL has no tree table");
    assert_eq!(why, "libnccl.so.2: no collective library with a tree table");
}

/// **A collective's manifest that does not say its call, once and in plain words, is refused by its
/// reason**, and by the file's name where a folder is read.
#[test]
fn a_collective_that_does_not_say_its_call_is_refused() {
    let (entry, line) = (
        "nccl_all_gather_w4_vh6_i32",
        "family coll all-gather 4 i32\n",
    );
    let right = nccls(entry);
    let of = |to: &str| with(&right, line, to);
    let no_number = |word: &str| {
        let why =
            format!("`family coll all-gather {word} i32`: `{word}` is no number in plain digits");
        (of(&format!("family coll all-gather {word} i32\n")), why)
    };
    let said = |to: &str, why: &str| {
        (
            of(&format!("family {to}\n")),
            format!("`family {to}`: {why}"),
        )
    };
    let lines =
        |n: usize| format!("{n} `family` lines, where a collective has one, `family coll ..`");
    let mut faults = vec![(of(""), lines(0)), (of(&line.repeat(2)), lines(2))];
    faults.extend(["04", "+4", "-4", "0x4", "4.0", "four", "4294967298", "w4"].map(no_number));
    faults.extend([
        said("coll all-gather i32", "no collective call"),
        said("coll all-gather 4  i32", "no collective call"),
        said("coll all-gather 4 i32 i32", "no collective call"),
        said("coll all-reduce-max 4 i32", "no collective call"),
        said("coll broadcast 4 i32", "no collective call"),
        said("lt-op all-gather 4 i32", "no collective call"),
        said("coll all-gather 4 f16", "no element type `f16`"),
        said("coll broadcast 4 4 i32", "rank 4 is none of a group of 4"),
        said(
            "coll broadcast 00 4 i32",
            "`00` is no number in plain digits",
        ),
        (
            with(&right, "vendor-lib libnccl.so.2", "vendor-lib libmpi.so"),
            "libmpi.so: no collective library".into(),
        ),
    ]);
    // One rank and three have no tuning that was measured, so no digest.
    for ranks in [0, 1, 3] {
        let text = of(&format!("family coll all-gather {ranks} i32\n"));
        faults.push((
            text,
            format!("no tuning is measured for a group of {ranks}"),
        ));
    }
    for (text, why) in &faults {
        assert_eq!(coll_row(text.as_bytes()).map(|r| r.entry), Err(why.clone()));
    }
    let dir = std::env::temp_dir().join(format!("coral-collectives-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a folder");
    let path = dir.join(format!("{entry}.manifest"));
    let read_as = |text: &str| {
        std::fs::write(&path, text).expect("a manifest");
        collectives(&dir).map(|rows| rows.len())
    };
    let (whole, without) = (read_as(&right), read_as(&faults[0].0));
    std::fs::remove_dir_all(&dir).expect("the folder goes");
    assert_eq!(
        (whole, without),
        (Ok(1), Err(format!("{}: {}", path.display(), lines(0))))
    );
}

/// **A gather of four whose line says two has a digest that no group of four has**: the committed
/// table is not its, and none of the calls that a startup of four makes ready is it, so no plan
/// finds it.
#[test]
fn a_call_of_four_that_says_two_is_none_of_a_group_of_four() {
    let right = nccls("nccl_all_gather_w4_vh6_i32");
    let row = |text: &str| coll_row(text.as_bytes()).expect("a row");
    let (four, two) = (
        row(&right),
        row(&with(&right, "all-gather 4", "all-gather 2")),
    );
    assert_eq!(
        two.digest,
        row(&nccls("nccl_all_gather_w2_vh8_i32")).digest,
        "it is the gather of two"
    );
    let committed = coral_kernel_h100::launch_digests::LAUNCH_DIGESTS;
    let committed = committed
        .iter()
        .find(|r| r.0 == four.entry)
        .expect("a line")
        .1;
    assert_eq!(
        (
            hex(&four.digest) == committed,
            hex(&two.digest) == committed
        ),
        (true, false)
    );
    let under = nccl_settings(4).expect("four ranks are tuned");
    let calls = [
        CollOp::AllReduceSum,
        CollOp::AllGather,
        CollOp::Broadcast { root: 0 },
    ];
    let ready: Vec<_> = calls
        .iter()
        .flat_map(|op| under.types.iter().map(|t| (*op, *t)))
        .map(|(op, dtype)| coll_digest(four.code, op, dtype, &under).expect("a digest"))
        .collect();
    assert_eq!(
        (ready.contains(&four.digest), ready.contains(&two.digest)),
        (true, false)
    );
}

#[test]
fn the_two_collectives_differ() {
    let t = table(&kernels()).unwrap_or_default();
    let of = |e: &str| t.iter().find(|r| r.entry == e).map(|r| r.digest);
    let ar = of("rccl_all_reduce_sum_h4096_bf16");
    assert!(ar.is_some());
    assert_ne!(ar, of("rccl_all_gather_w2_vh64128_bf16"));
    // One call at two widths is one digest: the count is a launch argument, not part of the key.
    assert_eq!(ar, of("rccl_all_reduce_sum_h2048_bf16"));
}

/// The H100's collectives: a row for each manifest of NCCL, by the names, settings and pins of its
/// own library, so none is a row of RCCL.
#[test]
fn each_call_of_nccl_has_a_row_of_its_own_library() {
    let dir = kernels().join(NCCL);
    let rows = collectives(&dir).expect("the rows");
    assert_eq!(
        rows.len(),
        manifests(&dir, false).expect("the manifests").len()
    );
    let of = |rows: &[Row], e: &str| {
        rows.iter()
            .find(|r| r.entry == e)
            .map(|r| r.digest)
            .expect("a row")
    };
    let (sum, gather) = ("all_reduce_sum_h4096_bf16", "all_gather_w2_vh64128_bf16");
    let ours = [sum, gather].map(|call| of(&rows, &format!("nccl_{call}")));
    let amd = collectives(&kernels().join("rccl/manifests")).expect("the rows of RCCL");
    let theirs = [sum, gather].map(|call| of(&amd, &format!("rccl_{call}")));
    let mut all = [ours, theirs].concat();
    all.sort_unstable();
    all.dedup();
    assert_eq!(all.len(), 4, "two calls of two libraries");
    // One call at two widths is one digest here too.
    assert_eq!(ours[0], of(&rows, "nccl_all_reduce_sum_h2048_bf16"));

    let b = std::fs::read(dir.join(format!("nccl_{sum}.manifest"))).expect("a manifest");
    let pin = code(&b, parse_manifest(&b).expect("a manifest").code_sha256).expect("a pin");
    let codec_of =
        |world| library_set(&[("libnccl.so.2", pin), ("coral_tuner.so", nccl_tuner(world))]);
    assert_eq!(
        rows.iter().find(|r| r.entry.ends_with(sum)).map(|r| r.code),
        codec_of(2)
    );
    for r in &rows {
        let codec = codec_of(call_of(&r.entry).expect("a call").2);
        assert_eq!(
            (r.how.kind.as_str(), Some(r.code)),
            ("coral.simt/coll-code", codec),
            "{}",
            r.entry
        );
    }
}

/// **The size of the group is in the digest**: a call of four ranks has another row than the same
/// call of two, at the same pin, and its key is of four ranks under the table for four. Controls:
/// two widths of four are one digest, and RCCL, which has no table for four, gives no row.
#[test]
fn a_call_of_four_ranks_has_a_digest_of_its_own() {
    let rows = collectives(&kernels().join(NCCL)).expect("the rows");
    let of = |e: &str| rows.iter().find(|r| r.entry == e).expect("a row");
    for (four, two) in [
        (
            "nccl_all_reduce_sum_w4_h4096_bf16",
            "nccl_all_reduce_sum_h4096_bf16",
        ),
        (
            "nccl_all_gather_w4_vh32320_bf16",
            "nccl_all_gather_w2_vh64128_bf16",
        ),
        ("nccl_all_gather_w4_vh6_i32", "nccl_all_gather_w2_vh8_i32"),
    ] {
        let (a, b) = (of(four), of(two));
        assert_ne!(
            a.code, b.code,
            "{four}: the plug-in of four is a file of its own"
        );
        assert_ne!(a.digest, b.digest, "{four}");
        let (op, dtype, _) = manifest_call(nccls(two).as_bytes()).expect("a call");
        let under = nccl_settings(4).expect("four ranks are tuned");
        assert_eq!(
            a.how,
            coll_code_key(&coll_code(op, dtype, &under).expect("a type")),
            "{four}"
        );
    }
    assert_eq!(
        of("nccl_all_gather_w4_vh6_i32").digest,
        of("nccl_all_gather_w4_vh1024_f32").digest
    );
    let amd = with(&read(SUM), "all-reduce-sum 2", "all-reduce-sum 4");
    assert_eq!(
        coll_row(amd.as_bytes()),
        Err("no tuning is measured for a group of 4".to_string())
    );
}

/// **The library, its tuner and each of its settings are in the digest**: a group that runs under
/// another one of them is another launch.
#[test]
fn another_library_tuner_or_setting_gives_another_digest() {
    let call = manifest_call(nccls("nccl_all_reduce_sum_h4096_bf16").as_bytes()).expect("a call");
    let of = |pin, library: CollLibrary| {
        coll_row_of("a_call".into(), call, pin, &library)
            .expect("a row")
            .digest
    };
    let library = |settings| CollLibrary {
        settings,
        ..coll_library("libnccl.so.2", false).expect("NCCL")
    };
    let mut digests = vec![
        of([7; 32], library(nccl_settings)),
        of([8; 32], library(nccl_settings)),
    ];
    digests.push(of(
        [7; 32],
        CollLibrary {
            tuner: |_| [9; 32],
            ..library(nccl_settings)
        },
    ));
    // The settings are a function without a state, so each change of one variable is asked of the
    // key itself.
    let under = nccl_settings(call.2).expect("two ranks are tuned");
    let key = |under: &CollSettings| {
        let c = coll_code(call.0, call.1, under).expect("bf16");
        launch_digest(&[7; 32], &coll_code_key(&c))
    };
    digests.push(key(&under));
    assert!(under.env.len() > 2, "{:?}", under.env);
    for i in 0..under.env.len() {
        let mut other = under.clone();
        other.env[i].1 = Some("another".into());
        digests.push(key(&other));
        other.env.remove(i);
        digests.push(key(&other));
    }
    let count = digests.len();
    digests.sort_unstable();
    digests.dedup();
    assert_eq!(digests.len(), count, "two of them are one digest");
}

/// A row carries the code digest and the launch key it digests:
/// a code object's is its manifest's `code-sha256` and the `kernel-code` key of its symbol; a
/// pick's the `blaslt` key.
#[test]
fn a_row_carries_the_code_and_the_key_it_digests() {
    let k = launch_table_entry(&read(KERNEL));
    let hex: String = k.code.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(
        hex,
        "8fa05e19a06610e247a3593f738bf0f27d5caf18f700b977faf23df334091ab4"
    );
    assert_eq!(k.how.kind, "coral.simt/kernel-code");
    assert_eq!(pick(&read(PICK)).how.kind, "coral.simt/blaslt");
    assert_ne!(k.code, k.digest, "the launch digest is not the file's hash");
}

/// **A planted kernel is none of the served ones**: the H100's folder
/// (`tests/planted/sm90-qualify`), which has no `own/`: every build there states its fault, and the
/// table of the H100's served launches has none of its names or digests.
#[test]
fn no_planted_kernel_of_the_h100_is_a_served_one() {
    let dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/planted/sm90-qualify/manifests");
    let served = coral_kernel_h100::launch_digests::LAUNCH_DIGESTS;
    let builds = manifests(&dir, true).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(builds.len(), 22);
    for p in &builds {
        let text = std::fs::read_to_string(p).unwrap_or_default();
        let faults = text
            .lines()
            .filter(|l| l.starts_with("const ") && l.contains("_MUT_"))
            .count();
        assert_eq!(faults, 1, "{}: one planted fault", p.display());
        let row = code_object_row_of(
            text.as_bytes(),
            struct_table(p).expect("a table").as_deref(),
        )
        .expect("a kernel");
        let digest: String = row.digest.iter().map(|b| format!("{b:02x}")).collect();
        let right = row
            .entry
            .split("_mut_")
            .next()
            .unwrap_or_default()
            .to_string();
        assert!(
            served.iter().all(|(e, d)| *e != row.entry && *d != digest),
            "{} is served",
            row.entry
        );
        // Of a kernel that is served: the run launches that one first.
        assert!(
            right != row.entry && served.iter().any(|(e, _)| *e == right),
            "{}: {right} is not served",
            row.entry
        );
    }
}

/// **The planted kernels' folder** (`tests/planted/gfx90a-qualify`) holds only objects that are
/// broken on purpose, and the served table has none of them: each build manifest states a `*_MUT_*`
/// constant, and no row of the served kernels has one's digest, code or name. Control: a served
/// kernel's manifest in that folder is refused.
#[test]
fn the_planted_folder_holds_only_planted_kernels_and_the_served_table_none() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/planted/gfx90a-qualify");
    let ok = |r: Result<Vec<Row>, String>| r.unwrap_or_else(|e| panic!("{e}"));
    let files = |sub: &str| manifests(&dir.join(sub), true).unwrap_or_else(|e| panic!("{e}"));
    let planted = |t: &str| {
        t.lines()
            .filter_map(|l| l.strip_prefix("const "))
            .any(|c| c.contains("_MUT_"))
    };
    let builds = files("manifests");
    for p in &builds {
        assert!(
            planted(&std::fs::read_to_string(p).unwrap_or_default()),
            "{}: no planted fault",
            p.display()
        );
    }
    assert!(!planted(&read(KERNEL)), "a served kernel is no planted one");

    let rows = ok(rows_of(&builds, code_object_row_of));
    assert_eq!(rows.len(), 16);
    let served = ok(table(&kernels()));
    for r in &rows {
        assert!(
            served
                .iter()
                .all(|s| s.entry != r.entry && s.code != r.code && s.digest != r.digest),
            "{} is in the served table",
            r.entry
        );
    }
}
