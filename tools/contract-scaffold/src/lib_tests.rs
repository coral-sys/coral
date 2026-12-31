//! The reader of the manifests, each refusal by a real manifest with one thing changed.

use super::*;
use coral_backend_gpu::device::comm::coll_code;
use coral_backend_gpu::lib_words::{self, product_multiples};
use coral_runtime_plugin::plugin::resolve::ResolvedWord;

fn kernels() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../std/kernels/mi210/kernels")
}

fn at(rel: &str) -> String {
    std::fs::read_to_string(kernels().join(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"))
}

/// The all-reduce kernel takes one struct of 16 pointers, with a field table.
const REDUCE: &str = "gfx90a/manifests/car_1stage_bf16_w2.manifest";
const FIELDS: &str = "gfx90a/structs/car_1stage_bf16_w2.fields";
const EMBED: &str = "gfx90a/manifests/embed_gather_bf16.manifest";

/// `text` with one `from` as `to`.
fn with(text: &str, from: &str, to: &str) -> String {
    assert_eq!(text.matches(from).count(), 1, "{from:?} stands there once");
    text.replace(from, to)
}

/// The refusal of `manifest` with `fields`, in words.
fn refusal(manifest: &str, fields: &str) -> String {
    code_object(manifest.as_bytes(), fields).expect_err("the planted fault is refused")
}

#[test]
fn a_struct_is_its_fields_in_order() {
    let e = code_object(at(REDUCE).as_bytes(), &at(FIELDS)).unwrap();
    assert_eq!(e.params.len(), 1 + 16 + 4);
    let f = &e.params[2];
    assert_eq!(
        (f.name.as_str(), f.kind.as_str(), f.bytes, f.field),
        ("sg.signals.1", "Ptr", 8, Some((1, 8)))
    );
    assert_eq!(
        e.structs,
        [Struct {
            param: 1,
            name: "sg".into(),
            bytes: 128,
            gaps: vec![]
        }]
    );
}

/// A struct that nothing describes is refused by its name; the one line `opaque` says that nothing
/// is known, and how large it is.
#[test]
fn a_struct_without_a_field_table_is_refused_or_opaque() {
    let m = at(REDUCE);
    assert_eq!(
        refusal(&m, ""),
        "sg: a struct of 128 bytes, and its field table has no line of it"
    );
    let e = code_object(m.as_bytes(), "opaque sg 128\n").unwrap();
    assert_eq!(
        (e.params[1].kind.as_str(), e.structs.len()),
        ("Opaque { bytes: 128, align: None }", 0)
    );
    assert_eq!(
        refusal(&m, "opaque sg 120\n"),
        "sg: its lines cover 120 bytes, the object takes 128"
    );
    let both = at(FIELDS) + "opaque sg 128\n";
    assert_eq!(
        refusal(&m, &both),
        "sg: its lines cover bytes up to 8, the next one starts at 0"
    );
}

/// A listed run of padding is a gap; the same bytes unlisted are refused by the place where they
/// start.
#[test]
fn padding_is_listed_or_refused() {
    let (m, f) = (at(REDUCE), at(FIELDS));
    let short = with(
        &f,
        "field sg 120 ptr signals[15]",
        "field sg 120 i32 signals[15]",
    );
    assert_eq!(
        refusal(&m, &short),
        "sg: its lines cover 124 bytes, the object takes 128"
    );
    let padded = short + "pad sg 124 4\n";
    assert_eq!(
        code_object(m.as_bytes(), &padded).unwrap().structs[0].gaps,
        [(124, 4)]
    );
}

#[test]
fn a_field_moved_missing_or_too_wide_is_refused() {
    let (m, f) = (at(REDUCE), at(FIELDS));
    let moved = with(
        &f,
        "field sg 24 ptr signals[3]",
        "field sg 28 ptr signals[3]",
    );
    assert_eq!(
        refusal(&m, &moved),
        "sg: its lines cover bytes up to 24, the next one starts at 28"
    );
    let missing = with(&f, "field sg 24 ptr signals[3]\n", "");
    assert_eq!(
        refusal(&m, &missing),
        "sg: its lines cover bytes up to 24, the next one starts at 32"
    );
    let elsewhere = with(
        &f,
        "field sg 24 ptr signals[3]",
        "field sq 24 ptr signals[3]",
    );
    assert_eq!(
        refusal(&m, &elsewhere),
        "the field table's line `field sq 24 ptr signals[3]` is of no parameter"
    );
    let wide = f + "field sg 128 ptr signals[16]\n";
    assert_eq!(
        refusal(&m, &wide),
        "sg: its lines cover 136 bytes, the object takes 128"
    );
}

#[test]
fn a_kind_that_does_not_exist_is_refused() {
    let m = at(EMBED);
    let param = m.lines().find(|l| l.starts_with("param rows i64")).unwrap();
    let other = with(&m, param, &param.replace("i64", "i24"));
    assert_eq!(refusal(&other, ""), "rows: the table has no kind `i24`");
    let field = with(
        &at(FIELDS),
        "field sg 24 ptr signals[3]",
        "field sg 24 half signals[3]",
    );
    assert_eq!(
        refusal(&at(REDUCE), &field),
        "sg.signals.3: the table has no kind `half`"
    );
}

/// The kind of each parameter has the bytes that the compiled object's own record says.
#[test]
fn a_width_that_is_not_the_objects_is_refused() {
    let m = at(EMBED);
    let param = m.lines().find(|l| l.starts_with("param rows i64")).unwrap();
    let narrow = with(&m, param, &param.replace("i64", "i32"));
    assert_eq!(
        refusal(&narrow, ""),
        "rows: `i32` is 4 bytes, the object takes 8"
    );
    let fewer = with(&m, &format!("{param}\n"), "");
    assert_eq!(
        refusal(&fewer, ""),
        "6 parameters stated, the object takes 7"
    );
    let moved = with(&m, "abi 16 8", "abi 12 8");
    assert_eq!(
        refusal(&moved, ""),
        "out: starts at byte 12, inside the parameter before it"
    );
}

/// A pointer that the build reaches with 32-bit offsets is marked; a hint of another word, or on a
/// number, is refused.
#[test]
fn a_pointer_with_32_bit_offsets_is_marked() {
    let m = at("gfx90a/manifests/uattn_bf16_qh16_kvh4_d128_p16_r32.manifest");
    let marked = |m: &str| {
        code_object(m.as_bytes(), "")
            .unwrap()
            .params
            .iter()
            .filter(|p| p.range32)
            .count()
    };
    assert_eq!((marked(&m), m.matches(" range32\n").count()), (8, 8));
    let line = "param query_ptr ptr 16 range32";
    assert_eq!(marked(&with(&m, line, "param query_ptr ptr 16")), 7);
    let other = refusal(&with(&m, line, "param query_ptr ptr 16 range16"), "");
    assert_eq!(
        other,
        "query_ptr: the table has no word for the hint `range16` on `ptr`"
    );
    let number = refusal(
        &with(&m, "param num_seqs i32 1", "param num_seqs i32 1 range32"),
        "",
    );
    assert_eq!(
        number,
        "num_seqs: the table has no word for the hint `range32` on `i32`"
    );
}

/// A tensor map's sizes, a number or the launch's (0), and its element.
#[test]
fn a_tensor_map_is_read_from_its_own_line() {
    let dir = kernels().join("../../h100/kernels");
    let t = h100(&dir, "dg1d2d_n2048_k2048_b128x128_s5_c1").unwrap();
    let kind = |n: &str| {
        t.code[0]
            .params
            .iter()
            .find(|p| p.name == n)
            .map(|p| p.kind.clone())
            .unwrap()
    };
    assert_eq!(
        kind("tensor_map_a"),
        "TensorMap(m(BinaryTensorElem::U8, &[2048, 0]))"
    );
    assert_eq!(
        kind("tensor_map_sfa"),
        "TensorMap(m(BinaryTensorElem::F32, &[0, 16]))"
    );
    let m = std::fs::read_to_string(
        dir.join("sm90-fp8-linear/manifests/dg1d2d_n2048_k2048_b128x128_s5_c1.manifest"),
    );
    let m = m.unwrap();
    assert!(
        t.code[0]
            .params
            .iter()
            .all(|p| p.multiple_of == if p.name == "sfb" { 16 } else { 1 }),
        "no map has one"
    );
    for n in [1, 32] {
        let other = with(
            &m,
            "param tensor_map_a tmap 16",
            &format!("param tensor_map_a tmap {n}"),
        );
        let why =
            format!("tensor_map_a: a tensor map, taken for a multiple of {n}: its base's is 16");
        assert_eq!(refusal(&other, ""), why);
    }
    let other = with(
        &m,
        "family tmap tensor_map_a u8",
        "family tmap tensor_map_a u4",
    );
    assert_eq!(
        refusal(&other, ""),
        "tensor_map_a: the table has no tensor map over Some(\"u4\")"
    );
}

/// A map inside a struct is the one whose line names the field's own place.
#[test]
fn a_tensor_map_in_a_struct_lies_where_both_files_say() {
    let set = kernels().join("../../h100/kernels/sm90-flashmla");
    let read = |f: &str| std::fs::read_to_string(set.join(f)).unwrap();
    let (m, f) = (
        read("manifests/flashmla_decode_bf16_d576.manifest"),
        read("structs/flashmla_decode_bf16_d576.fields"),
    );
    let e = code_object(m.as_bytes(), &f).unwrap();
    let map = e
        .params
        .iter()
        .find(|p| p.name == "tma_params.tma_K.tma_desc")
        .unwrap();
    assert_eq!(
        (map.kind.as_str(), map.field),
        (
            "TensorMap(m(BinaryTensorElem::Bf16, &[576, 64, 0, 0]))",
            Some((1, 512))
        )
    );
    let moved = refusal(&with(&m, "in tma_params 512", "in tma_params 640"), &f);
    assert!(
        moved.starts_with("tma_params.tma_K.tma_desc: its `family tmap` line says"),
        "{moved}"
    );
    // Behind the place stands the map's use, or nothing; no other word is dropped.
    let used = |rest: &str| {
        with(
            &m,
            "in tma_params 512 read",
            &format!("in tma_params 512{rest}"),
        )
    };
    for rest in ["", " write"] {
        assert_eq!(
            code_object(used(rest).as_bytes(), &f).unwrap().params,
            e.params,
            "{rest}"
        );
    }
    for rest in [" reads", " read write", " read 0", " 512"] {
        let why = format!(
            "tma_params.tma_K.tma_desc: `in tma_params 512{rest}` is no struct, a byte of it, and then nothing, `read` or `write`"
        );
        assert_eq!(refusal(&used(rest), &f), why);
    }
}

#[test]
fn a_build_that_no_manifest_is_of_is_refused() {
    let e = h100(
        &kernels().join("../../h100/kernels"),
        "# a comment\nno_such_build\n",
    )
    .unwrap_err();
    assert_eq!(
        e,
        "no_such_build: named in the list of builds, and no manifest is of it"
    );
}

/// The f64 that its manifest gives as 8 bytes: the field table says what they are, and it is no
/// struct.
#[test]
fn a_number_given_as_bytes_is_what_its_field_table_says() {
    let t = h100(
        &kernels().join("../../h100/kernels"),
        "vllm034_topk_softmax_bf16_e64",
    )
    .unwrap();
    let p = t.code[0]
        .params
        .iter()
        .find(|p| p.name == "routed_scaling_factor")
        .unwrap();
    assert_eq!(
        (p.kind.as_str(), p.field, t.code[0].structs.len()),
        ("F64Bits", None, 0)
    );
}

/// Each MI210 collective's op code is the one the backend calls the library with.
#[test]
fn a_collectives_op_code_is_the_backends() {
    let t = mi210(&kernels()).unwrap();
    let manifests = std::fs::read_dir(kernels().join("rccl/manifests"))
        .unwrap()
        .count();
    assert!(manifests > 0);
    assert_eq!(t.coll.len(), manifests);
    let under = coral_backend_hip::rccl::settings(2, &coral_tuning_mi210::TABLES[0]).unwrap();
    for e in &t.coll {
        let (call, dtype, _) = launch_table::call_of(&e.entry).unwrap();
        let code = coll_code(call, dtype, &under).unwrap();
        assert!(
            e.call.contains(&format!("{{ code: {}, ", code.op)),
            "{}: {}",
            e.entry,
            e.call
        );
    }
    // The manifest's line decides and the name says nothing: a broadcast that is named a sum stays
    // one, and a line that says no call is refused.
    let m = at("rccl/manifests/rccl_broadcast_h1_i32.manifest");
    let named =
        collective(with(&m, "entry rccl_broadcast", "entry rccl_all_reduce_sum").as_bytes())
            .unwrap();
    assert_eq!(
        (named.entry.as_str(), named.call),
        ("rccl_all_reduce_sum_h1_i32", BROADCAST)
    );
    let e = collective(with(&m, "coll broadcast", "coll scatter").as_bytes()).unwrap_err();
    assert_eq!(e, "`family coll scatter 0 2 i32`: no collective call");
}

/// A set of kernels in a directory of its own, removed at the end.
struct Set(PathBuf);

impl Set {
    fn new(name: &str, files: &[(&str, &str)]) -> Set {
        let dir =
            std::env::temp_dir().join(format!("coral-scaffold-{name}-{}", std::process::id()));
        for (path, text) in files {
            let to = dir.join(path);
            std::fs::create_dir_all(to.parent().unwrap()).unwrap();
            std::fs::write(to, text).unwrap();
        }
        Set(dir)
    }
}

impl Drop for Set {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap_or_default();
    }
}

#[test]
fn a_copy_that_differs_from_its_original_is_refused() {
    let (m, own) = (at(EMBED), at("gfx90a/own/embed/embed_gather_bf16.manifest"));
    let refused = |name: &str, copy: &str| {
        let (first, second) = (
            "manifests/embed_gather_bf16.manifest",
            "own/embed/embed_gather_bf16.manifest",
        );
        let set = Set::new(name, &[(first, &m), (second, copy)]);
        code_objects(&set.0, &|_| true, &[]).map(|e| e.len())
    };
    assert_eq!(refused("same", &own), Ok(1));
    let word = own
        .lines()
        .find_map(|l| l.strip_prefix("code-sha256 "))
        .unwrap();
    let digest = with(
        &own,
        word,
        &format!(
            "{}{}",
            if word.starts_with('0') { '1' } else { '0' },
            &word[1..]
        ),
    );
    let renamed = with(&own, "family param rows i64", "family param lines i64");
    let kind = with(&own, "family param n i64", "family param n u64");
    let block = with(&own, "block 256x1x1", "block 128x2x1");
    for (name, copy) in [
        ("digest", digest),
        ("renamed", renamed),
        ("kind", kind),
        ("block", block),
    ] {
        let e = refused(name, &copy).unwrap_err();
        assert!(e.ends_with("in digest, block or parameters"), "{name}: {e}");
    }
    // A pointer that the family's launches never pass is `null` in the copy; an original's `null`
    // is a pointer in no copy.
    let none = with(
        &own,
        "family param err buf readwrite u32 contiguous 1",
        "family param err null",
    );
    assert_eq!(refused("null", &none), Ok(1));
    assert_eq!(is_copy(own.as_bytes(), none.as_bytes(), ""), Ok(false));
    let alone = Set::new(
        "alone",
        &[
            ("manifests/x.txt", ""),
            ("own/embed/embed_gather_bf16.manifest", &own),
        ],
    );
    let e = code_objects(&alone.0, &|_| true, &[]).unwrap_err();
    assert!(e.contains("a copy whose original"), "{e}");
}

/// Two manifests under each other's name: each is refused by its file.
#[test]
fn an_entry_exchanged_with_its_neighbour_is_refused() {
    let (a, b) = (
        at(EMBED),
        at("gfx90a/manifests/embed_gather_scaled_bf16_g3.manifest"),
    );
    let names = [
        "manifests/embed_gather_bf16.manifest",
        "manifests/embed_gather_scaled_bf16_g3.manifest",
    ];
    let right = Set::new("right", &[(names[0], &a), (names[1], &b)]);
    assert_eq!(
        code_objects(&right.0, &|_| true, &[]).map(|e| e.len()),
        Ok(2)
    );
    let exchanged = Set::new("exchanged", &[(names[0], &b), (names[1], &a)]);
    let e = code_objects(&exchanged.0, &|_| true, &[]).unwrap_err();
    assert!(
        e.ends_with("embed_gather_bf16.manifest: its entry is embed_gather_scaled_bf16_g3"),
        "{e}"
    );
}

/// An attention build with flags, numbers and words among its constants.
const ATTENTION: &str = "gfx90a/manifests/uattn_bf16_qh16_kvh4_d128_p16_r32.manifest";

/// A flag is a 1 or a 0 that a contract answers for; a value the table cannot hold passes only as
/// the generator names it.
#[test]
fn no_build_constant_is_dropped_in_silence() {
    let m = at(ATTENTION);
    let of = |m: &str, name: &str| {
        let e = code_object(m.as_bytes(), "").unwrap();
        e.consts.iter().find(|c| c.0 == name).map(|c| c.1)
    };
    assert_eq!(
        (
            of(&m, "USE_CAUSAL"),
            of(&m, "IS_3D"),
            of(&m, "alibi_slopes_ptr")
        ),
        (Some(1), Some(0), None)
    );
    assert_eq!(
        of(
            &with(&m, "const USE_CAUSAL true", "const USE_CAUSAL false"),
            "USE_CAUSAL"
        ),
        Some(0)
    );
    assert_eq!(
        of(
            &with(&m, "const USE_CAUSAL true", "const DROP_LAST true"),
            "DROP_LAST"
        ),
        Some(1)
    );
    // A whole number is asked for under any name, also one whose committed value is no whole
    // number.
    assert_eq!(
        of(
            &with(&m, "const CHUNK_SIZE -1", "const CHUNK_SIZE 256"),
            "CHUNK_SIZE"
        ),
        Some(256)
    );
    assert_eq!(
        of(
            &with(&m, "const out_scale 1.0", "const out_scale 3"),
            "out_scale"
        ),
        Some(3)
    );
    for (from, name, word) in [
        ("const CHUNK_SIZE -1", "CHUNK_SIZE", "none"),
        ("const out_scale 1.0", "bias_scale", "1.0"),
        ("const alibi_slopes_ptr null", "HEAD_SIZE_V", "null"),
        ("const num_query_heads 16", "num_query_heads", "0x10"),
        ("const num_query_heads 16", "num_query_heads", "16u"),
        ("const num_query_heads 16", "num_query_heads", "016"),
        ("const CHUNK_SIZE -1", "CHUNK_SIZE", "+256"),
        ("const USE_CAUSAL true", "USE_CAUSAL", "True"),
    ] {
        let why =
            format!("the constant {name}: the table has no word for `{word}`, and the generator does not name it");
        assert_eq!(
            refusal(&with(&m, from, &format!("const {name} {word}")), ""),
            why
        );
    }
}

/// A value that is no whole number stands in the table as the manifest writes it; `null` is no
/// value and is only shown.
#[test]
fn a_value_that_is_no_whole_number_keeps_its_word() {
    let m = at(ATTENTION);
    let has = |m: &str, name: &str, word: &str| {
        code_object(m.as_bytes(), "")
            .unwrap()
            .texts
            .contains(&(name.to_string(), word.to_string()))
    };
    assert!(
        has(&m, "out_scale", "1.0") && has(&m, "CHUNK_SIZE", "-1") && has(&m, "FP8_MIN", "-448.0")
    );
    assert!(has(
        &with(&m, "const out_scale 1.0", "const out_scale 2.0"),
        "out_scale",
        "2.0"
    ));
    let e = code_object(m.as_bytes(), "").unwrap();
    assert!(
        e.shown.contains(&"alibi_slopes_ptr null".to_string())
            && !e.texts.iter().any(|t| t.1 == "null")
    );
}

/// What the build takes for granted of a value stands with the parameter; no other form of it
/// passes.
#[test]
fn a_parameter_has_the_multiple_that_its_build_takes_for_granted() {
    let m = at(EMBED);
    let of = |m: &str, name: &str| {
        let e = code_object(m.as_bytes(), "").unwrap();
        e.params
            .iter()
            .find(|p| p.name == name)
            .map(|p| p.multiple_of)
    };
    assert_eq!(
        (of(&at(ATTENTION), "query_stride_0"), of(&m, "rows")),
        (Some(16), Some(1))
    );
    assert_eq!(
        of(&with(&m, "param rows i64 1", "param rows i64 2"), "rows"),
        Some(2)
    );
    for n in ["0", "12"] {
        let e = refusal(
            &with(&m, "param rows i64 1", &format!("param rows i64 {n}")),
            "",
        );
        assert_eq!(
            e,
            format!("rows: taken for a multiple of {n}, which is no power of two")
        );
    }
    // What is given as bytes and has no fields keeps the multiple of the whole.
    let whole =
        |m: &str| code_object(m.as_bytes(), "opaque sg 128\n").unwrap().params[1].multiple_of;
    assert_eq!(
        (
            whole(&at(REDUCE)),
            whole(&with(&at(REDUCE), "param sg b128 16", "param sg b128 32"))
        ),
        (16, 32)
    );
    // Of a struct with fields nobody says which field it is of: shown for the builds that are
    // named, refused for another.
    let shown = code_object(at(REDUCE).as_bytes(), &at(FIELDS))
        .unwrap()
        .shown;
    assert_eq!(shown, ["sg is taken for a multiple of 16"]);
    let other = refusal(
        &with(
            &at(REDUCE),
            "entry car_1stage_bf16_w2",
            "entry car_2stage_bf16_w2",
        ),
        &at(FIELDS),
    );
    assert_eq!(
        other,
        "sg: a struct with fields, taken for a multiple of 16: of which field?"
    );
}

/// A product that is not the plain one says so in constants, which a contract has to answer:
/// another output format, rows that stand apart, a batch, a weight that is not transposed.
#[test]
fn a_product_says_what_it_does_beside_a_plain_one() {
    let read =
        |m: &str| matmul(m.as_bytes()).map(|e| e.consts.into_iter().skip(3).collect::<Vec<_>>());
    let of = |name: &str| {
        at(&format!(
            "../../h100/kernels/cublaslt/manifests/lt_{name}_m8_5cd9d979.manifest"
        ))
    };
    let is = |all: &[(&str, u64)]| {
        Ok(all
            .iter()
            .map(|(name, v)| (name.to_string(), *v))
            .collect::<Vec<_>>())
    };
    let plain = of("q36_ba_dense");
    assert_eq!(read(&plain), is(&[("K", 2048), ("N", 64)]));
    assert_eq!(
        read(&at(
            "hipblaslt/manifests/lt_l31_tp1_down_m8_8c4e3458.manifest"
        )),
        is(&[("K", 14336), ("N", 4096)])
    );
    assert_eq!(
        read(&of("q36_ba")),
        is(&[("K", 2048), ("N", 64), ("D_ROW", 12352)])
    );
    assert_eq!(
        read(&of("q36_shared_gate")),
        is(&[("K", 2048), ("N", 1), ("D_BITS", 32)])
    );
    let batch = [("BATCH", 16), ("W_STEP", 131_072)];
    let uk = [
        ("K", 128),
        ("N", 512),
        ("X_ROW", 3072),
        ("D_ROW", 8192),
        ("WEIGHT_TRANSPOSED", 0),
        batch[0],
        batch[1],
    ];
    assert_eq!(
        read(&of("dsv2_mla_uk")),
        is(&[&uk[..], &[("X_STEP", 192), ("D_STEP", 512)]].concat())
    );
    let uv = [
        ("K", 512),
        ("N", 128),
        ("X_ROW", 8192),
        ("D_ROW", 2048),
        batch[0],
        batch[1],
    ];
    assert_eq!(
        read(&of("dsv2_mla_uv")),
        is(&[&uv[..], &[("X_STEP", 512), ("D_STEP", 128)]].concat())
    );
    // The same on hipBLASLt, one head a call: the heads' own distance is in the launch's pointers,
    // so no batch stands here.
    let hip = |name: &str| {
        at(&format!(
            "hipblaslt/manifests/lt_dsv2_{name}_m1_8c4e3458.manifest"
        ))
    };
    assert_eq!(read(&hip("mla_uk")), is(&uk[..5]));
    assert_eq!(read(&hip("mla_uv")), is(&uv[..4]));
    assert_eq!(
        read(&hip("router_f32")),
        is(&[("K", 2048), ("N", 64), ("D_BITS", 32)])
    );
    // A wrong transpose there is refused: of the weight by its sizes, of `x` because no word says
    // it.
    for (name, from, to, why) in [
        (
            "mla_uk",
            "2 0 111 111 0",
            "2 0 112 111 0",
            "a weight of 512 x 128, where the product is of 512 x 128",
        ),
        (
            "mla_uv",
            "2 0 112 111 0",
            "2 0 111 111 0",
            "a weight of 512 x 128, where the product is of 128 x 512",
        ),
        (
            "mla_uk",
            "2 0 111 111 0",
            "2 0 111 112 0",
            "`family lt-op` [2, 0, 111, 112, 0]: no word for what it computes",
        ),
    ] {
        assert_eq!(
            read(&with(&hip(name), from, to)),
            Err(why.to_string()),
            "{name}: {to}"
        );
    }
    let added = with(&plain, "family lt-op 68 0 1 0 0", "family lt-op 68 0 1 0 1");
    assert_eq!(
        read(&added),
        is(&[("K", 2048), ("N", 64), ("ADDS_TO_OUT", 1)])
    );
    // What no constant says is refused: another format, another way of computing, a weight of other
    // sizes.
    let formats =
        "a product of other number formats than bf16 to bf16 or f32, or whose C is not its D";
    for (from, to, why) in [
        ("lt-matrix a 14 ", "lt-matrix a 28 ", formats),
        ("lt-matrix d 14 ", "lt-matrix d 0 ", formats),
        (
            "lt-op 68 0 1 0 0",
            "lt-op 68 0 1 1 0",
            "`family lt-op` [68, 0, 1, 1, 0]: no word for what it computes",
        ),
        (
            "lt-op 68 0 1 0 0",
            "lt-op 68 0 0 0 0",
            "a weight of 2048 x 64, where the product is of 64 x 2048",
        ),
        (
            "lt-batch 1 0 0 0 0",
            "lt-batch 1 0 0 4 8",
            "`family lt-batch` [1, 0, 0, 4, 8]: no word for it",
        ),
        (
            "b 14 2048 0 2048 cols",
            "b 14 2048 7 2048 fixed",
            "the `family lt-matrix b` line: 7 columns, `fixed`",
        ),
        (
            "2048 fixed",
            "2048 cols",
            "the `family lt-matrix a` line: 64 columns, `cols`",
        ),
        (
            "family lt-batch 1",
            "family lt-scale 2\nfamily lt-batch 1",
            "`family lt-scale`: a line that no rule here reads",
        ),
    ] {
        assert_eq!(read(&with(&plain, from, to)).unwrap_err(), why);
    }
}

/// cuBLASLt refuses a call by an address that is off its multiple; a build without a workspace has
/// no such address.
#[test]
fn a_librarys_addresses_have_its_multiples() {
    let read = |m: &str| {
        matmul(m.as_bytes()).map(|e| e.params.iter().map(|p| p.multiple_of).collect::<Vec<_>>())
    };
    let of = |rows: &str| {
        at(&format!(
            "../../h100/kernels/cublaslt/manifests/lt_dsv2_o_{rows}_5cd9d979.manifest"
        ))
    };
    let (with_space, without) = (of("m8192"), of("m1024"));
    assert_eq!(
        read(&with_space),
        Ok(vec![16, 16, 16, 1, 256, 1]),
        "weight, x, d, rows, workspace, workspace_bytes"
    );
    assert_eq!(read(&without), Ok(vec![16, 16, 16, 1, 1, 1]));
    assert_eq!(
        read(&with(
            &with_space,
            "family lt-workspace-max 4\n",
            "family lt-workspace-max 0\n"
        )),
        read(&without)
    );
    let amd = at("hipblaslt/manifests/lt_l31_tp1_down_m8_8c4e3458.manifest");
    assert_eq!(
        read(&amd),
        Ok(vec![1; 6]),
        "a workspace, and no multiple of it is measured"
    );
    // Another file is refused, though its name is the same.
    let other = read(&with(
        &without,
        "code-sha256 5cd9d979",
        "code-sha256 5cd9d970",
    ))
    .unwrap_err();
    assert!(
        other.starts_with("libcublasLt.so.13 5cd9d970")
            && other.ends_with("wants its addresses aligned"),
        "{other}"
    );
}

/// The FlashInfer norms write to shared memory by warp, the fused one its whole row: the manifest
/// says how much a launch needs, and its block, its shared bytes and that line have to belong
/// together. The table says the widest row.
#[test]
fn a_norms_shared_memory_fits_its_block_and_bounds_its_row() {
    let norm = |name: &str| {
        at(&format!(
            "../../h100/kernels/sm90-fi-norm/manifests/{name}.manifest"
        ))
    };
    let form = |m: &str, block: &str, shared: u32, need: &str| {
        let line = |start: &str| {
            m.lines()
                .find(|l| l.starts_with(start))
                .unwrap()
                .to_string()
                + "\n"
        };
        let m = with(m, &line("block "), &format!("block {block}\n"));
        let m = with(&m, &line("shared "), &format!("shared {shared}\n"));
        let need = if need.is_empty() {
            String::new()
        } else {
            format!("family shared-need {need}\n")
        };
        code_object(with(&m, &line("family shared-need "), &need).as_bytes(), "").map(|e| e.consts)
    };
    let width = |n: u64| Ok(vec![("WIDTH_MAX".to_string(), n)]);
    let plain = norm("fi_rmsnorm_bf16_v8");
    assert_eq!(
        (
            form(&plain, "32x8", 32, "32"),
            form(&plain, "32x16", 64, "64")
        ),
        (Ok(vec![]), Ok(vec![]))
    );
    // A block of 16 warps with the bytes of 8, whatever the line says and also without one.
    let e = form(&plain, "32x16", 32, "64").unwrap_err();
    assert_eq!(e, "32 shared bytes, and a launch needs 64");
    assert_eq!(form(&plain, "32x16", 32, ""), Err(e));
    let e = form(&plain, "32x16", 32, "32").unwrap_err();
    assert_eq!(
        e,
        "`family shared-need` says (32, None), and its block makes it (64, None)"
    );
    assert_eq!(
        form(&plain, "32x33", 132, "132").unwrap_err(),
        "a block of 33 warps, and the kernel adds up 1 to 32"
    );
    let fused = norm("fi_fused_add_rmsnorm_bf16_v8");
    assert_eq!(
        (
            form(&fused, "32x8", 8224, "32 4 d"),
            form(&fused, "32x8", 16416, "32 4 d")
        ),
        (width(2048), width(4096))
    );
    // Six warps take the room of eight, and more warps leave less of the same bytes to the row.
    assert_eq!(
        (
            form(&fused, "32x6", 8224, "32 4 d"),
            form(&fused, "32x16", 8224, "64 4 d")
        ),
        (width(2048), width(2040))
    );
    let e = form(&fused, "32x8", 32, "32 4 d").unwrap_err();
    assert_eq!(
        e,
        "32 shared bytes in a block of [32, 8] hold no launch: WIDTH_MAX is 0"
    );
    for (need, why) in [
        ("32 4 width", "shared-need: width is no parameter that counts items of 4 bytes"),
        ("32 4 weight", "shared-need: weight is no parameter that counts items of 4 bytes"),
        ("32 0 d", "shared-need: d is no parameter that counts items of 0 bytes"),
        ("32 4", "cannot read `family shared-need 32 4`"),
        ("32 2 d", "`family shared-need` says (32, Some((2, \"d\"))), and its block makes it (32, Some((4, \"d\")))"),
    ] {
        assert_eq!(form(&fused, "32x8", 8224, need).unwrap_err(), why);
    }
    let twice = with(
        &fused,
        "family shared-need 32 4 d\n",
        "family shared-need 32 4 d\nfamily shared-need 32 4 d\n",
    );
    assert_eq!(refusal(&twice, ""), "two `family shared-need` lines");
}

/// The same for the kernels that count experts or requests there; the threads bound the experts
/// too, by a constant of their own.
#[test]
fn shared_memory_bounds_the_experts_and_the_requests() {
    let bound =
        |entry: &str, block: u64, shared: u64| shared_memory(entry, [block, 1], shared, None);
    let both = |most: u64, threads: u64| {
        vec![
            ("EXPERTS_MAX".to_string(), most),
            ("EXPERT_THREADS".to_string(), threads),
        ]
    };
    let requests = |n: u64| vec![("REQUESTS_MAX".to_string(), n)];
    let of = |set: &str, name: &str| {
        let m = at(&format!(
            "../../h100/kernels/{set}/manifests/{name}.manifest"
        ));
        let fields = kernels().join(format!("../../h100/kernels/{set}/structs/{name}.fields"));
        let e = code_object(
            m.as_bytes(),
            &std::fs::read_to_string(fields).unwrap_or_default(),
        )
        .unwrap();
        e.consts
            .into_iter()
            .filter(|c| c.0.starts_with("EXPERT") || c.0 == "REQUESTS_MAX")
            .collect::<Vec<_>>()
    };
    // The builds as they are, then bytes for one item more and one item less.
    let (align, small, meta) = (
        "vllm034_moe_align_i32",
        "vllm034_moe_align_small_i32",
        "flashmla_sched_meta",
    );
    assert_eq!(of("sm90-vllm034-moe", align), both(256, 1023));
    assert_eq!(of("sm90-qwen", "vllm_moe_align_e257_i32"), both(320, 1023));
    assert_eq!(
        (bound(align, 1024, 1028), bound(align, 1024, 1020)),
        (Ok(both(257, 1023)), Ok(both(255, 1023)))
    );
    assert_eq!(of("sm90-vllm034-moe", small), both(64, 64));
    assert_eq!(
        (bound(small, 320, 16896), bound(small, 288, 16900)),
        (Ok(both(63, 64)), Ok(both(124, 32)))
    );
    assert!(
        bound(small, 256, 16900).is_err(),
        "no thread is left to count"
    );
    assert_eq!(of("sm90-flashmla", meta), requests(1024));
    assert_eq!(
        (bound(meta, 32, 20504), bound(meta, 32, 20480)),
        (Ok(requests(1025)), Ok(requests(1023)))
    );
    assert!(bound(meta, 32, 0).is_err());
    // Its need hangs on a count in a struct, for which a line has no word. The planner of the
    // sparse attention says all that it has, and nothing else is taken.
    let sparse =
        |said: Option<SharedNeed>| shared_memory("flashmla_v4_sched_both", [32, 1], 32_772, said);
    assert_eq!(
        (sparse(None), sparse(Some((32_772, None)))),
        (Ok(requests(2048)), Ok(requests(2048)))
    );
    let e = sparse(Some((32_768, None))).unwrap_err();
    assert_eq!(e, "`family shared-need` says (32768, None), and its block makes it (4, Some((16, \"params.b\")))");
    let e =
        shared_memory("vllm034_moe_align_i32", [1024, 1], 1024, Some((1024, None))).unwrap_err();
    assert_eq!(
        e,
        "`family shared-need` says (1024, None), and its block makes it (0, Some((4, \"padded_num_experts\")))"
    );
    // A kernel that no rule knows says its need itself; one that says nothing has no bound.
    let said = |need| shared_memory("another_bf16", [128, 1], 1000, Some(need));
    assert_eq!(
        (said((1000, None)), said((8, Some((4, "d".into()))))),
        (Ok(vec![]), Ok(vec![("WIDTH_MAX".into(), 248)]))
    );
    assert_eq!(
        said((1001, None)).unwrap_err(),
        "1000 shared bytes, and a launch needs 1001"
    );
    assert_eq!(
        said((8, Some((4, "rows".into())))).unwrap_err(),
        "shared-need: no word for the most rows"
    );
    assert_eq!(bound("embed_gather_bf16", 256, 0), Ok(vec![]));
}

/// FlashMLA's attention for DeepSeek-V4 has its heads, their width and the length of a list's block
/// in its text alone: the table says them, and a build for another model is none of these.
#[test]
fn an_attentions_compiled_sizes_are_in_the_table() {
    let entry = "flashmla_v4_sparse_h64";
    let m = at(&format!(
        "../../h100/kernels/sm90-v4-flashmla/manifests/{entry}.manifest"
    ));
    let symbol = m.lines().find_map(|l| l.strip_prefix("symbol ")).unwrap();
    let all = |heads| {
        [("HEADS", heads), ("WIDTH", 512), ("LIST_BLOCK", 64)]
            .map(|(n, v)| (n.to_string(), v))
            .to_vec()
    };
    // The two that no symbol says, where the source has them.
    let config =
        at("../../h100/kernels/sm90-v4-flashmla/src/v4/flashmla/csrc/cuda_kernels/legacy/sm90/decode/sparse/config.h");
    for line in [
        "HEAD_DIM_K = MODEL_TYPE == ModelType::V32 ? 576 : 512;",
        "TOPK_BLOCK_SIZE = 64;",
    ] {
        assert!(config.contains(line), "{line}");
    }
    assert_eq!(compiled_in(entry, symbol), Ok(all(64)));
    let other = |from: &str, to: &str| compiled_in(entry, &with(symbol, from, to));
    assert_eq!(
        other(
            "KernelTemplateIL9ModelType1ELi64E",
            "KernelTemplateIL9ModelType1ELi128E"
        ),
        Ok(all(128))
    );
    let e = other(
        "KernelTemplateIL9ModelType1E",
        "KernelTemplateIL9ModelType0E",
    )
    .unwrap_err();
    assert!(
        e.ends_with("says no number of heads for `ModelType` 1"),
        "{e}"
    );
    assert_eq!(
        compiled_in("flashmla_combine_bf16_s160", symbol),
        Ok(vec![])
    );
}

/// The kernels in front of FlashMLA's prompt attention have their sizes in their texts alone, and
/// that attention in its symbol: the table says each as it stands there.
#[test]
fn the_unpackings_compiled_sizes_are_in_the_table() {
    let of = |all: &[(&str, u64)]| {
        Ok(all
            .iter()
            .map(|(n, v)| (n.to_string(), *v))
            .collect::<Vec<_>>())
    };
    let text = |name: &str| {
        at(&format!(
            "../../h100/kernels/sm90-v4-attention/src/coral/{name}.cu"
        ))
    };
    for (name, rows) in [("v4_unpack_rows", 16), ("v4_unpack_chosen", 32)] {
        let source = text(name);
        // 112 threads take four codes each, the others four numbers of 16 bits behind them; a
        // page's powers of two stand behind all its rows.
        for line in [
            &format!("#define ROWS_A_BLOCK {rows}\n"),
            "* 576;",
            "if (i < 112) {",
            "(row + 448))[i - 112]",
            "page[(long long)each * 576 + (",
            " * 8 + i / 16]",
        ] {
            assert!(source.contains(line), "{name}: {line}");
        }
        let all = [
            ("ROWS_A_BLOCK", rows),
            ("CODES", 448),
            ("ROW", 576),
            ("SCALES", 8),
        ];
        assert_eq!(compiled_in(&format!("{name}_bf16"), ""), of(&all));
    }
    let pages = text("v4_unpack_pages");
    assert!(
        pages.contains("#define REQUESTS 64\n")
            && pages.contains("page_0[REQUESTS], before[REQUESTS + 1]")
    );
    assert_eq!(
        compiled_in("v4_unpack_pages_i32", ""),
        of(&[("REQUESTS", 64)])
    );
    let entry = "flashmla_v4_prompt_four";
    let m = at(&format!(
        "../../h100/kernels/sm90-v4-flashmla-prompt/manifests/{entry}.manifest"
    ));
    let symbol = m.lines().find_map(|l| l.strip_prefix("symbol ")).unwrap();
    let four = |width| of(&[("WIDTH", width), ("HEADS", 16), ("ROWS_A_BLOCK", 4)]);
    assert_eq!(compiled_in(entry, symbol), four(512));
    assert_eq!(
        compiled_in(
            entry,
            &with(symbol, "KernelTemplateILi512E", "KernelTemplateILi576E")
        ),
        four(576)
    );
    assert!(compiled_in(entry, "mhc_post").is_err());
    let text = |name: &str| {
        at(&format!(
            "../../h100/kernels/sm90-v4-flashmla-prompt/src/four/{name}"
        ))
    };
    assert!(
        text("four.cuh").contains("get_AorC_row_idx(row_idx, idx_in_warpgroup) / 16) & 1"),
        "16 heads a row"
    );
    assert!(
        text("four_config.h").contains("static constexpr int B_H = 64;"),
        "four rows of them"
    );
    // Those that are told every size by their launch have none.
    for name in [
        "v4_four_places_i32",
        "v4_unpacked_from_i32",
        "v4_four_chosen_i32",
    ] {
        assert_eq!(compiled_in(name, ""), of(&[]));
    }
}

/// DeepGEMM's product for the hyper-connections has its sizes in its symbol: the table says them of
/// each build, and one whose name says other parts than its symbol is refused, as is another
/// kernel's.
#[test]
fn a_products_compiled_sizes_are_those_of_its_symbol() {
    let symbol = |splits: u64| {
        let m = at(&format!(
            "../../h100/kernels/sm90-vllm034-mhc/manifests/hc_tf32_bf16_h4096_s{splits}.manifest"
        ));
        m.lines()
            .find_map(|l| l.strip_prefix("symbol "))
            .unwrap()
            .to_string()
    };
    for splits in [16, 4, 1] {
        let all = [
            ("N", 24),
            ("K", 16_384),
            ("TILE", 64),
            ("PART", 64),
            ("SPLITS", splits),
        ];
        let all = all.map(|(name, n)| (name.to_string(), n)).to_vec();
        assert_eq!(
            compiled_in(&format!("hc_tf32_bf16_h4096_s{splits}"), &symbol(splits)),
            Ok(all)
        );
    }
    let entry = "hc_tf32_bf16_h4096_s4";
    assert_eq!(
        compiled_in(entry, &symbol(16)),
        Err(format!(
            "{entry}: its template cuts the width into 16 parts"
        ))
    );
    let e = compiled_in(entry, "mhc_post").unwrap_err();
    assert!(
        e.ends_with("is not DeepGEMM's product of the hyper-connections"),
        "{e}"
    );
}

/// The router kernels take six experts a row, and the hyper-connection kernels each size, from
/// their texts alone. **What the table says is held against those texts**, and a text of another
/// size is seen.
#[test]
fn a_routers_and_a_mixings_compiled_sizes_are_those_of_their_texts() {
    let sizes = |entry: &str| compiled_in(entry, "").unwrap();
    let is = |entry: &str, all: &[(&str, u64)]| {
        assert_eq!(
            sizes(entry),
            all.iter()
                .map(|(n, v)| (n.to_string(), *v))
                .collect::<Vec<_>>(),
            "{entry}"
        );
    };
    is("v4_topk6_f32_e256", &[("TOP_K", 6)]);
    is("v4_table_topk6_f32_e256", &[("TOP_K", 6), ("LANES", 4)]);
    is("v4_copies_mean_bf16", &[("LAYERS", 3)]);
    is("act8_mn_bf16_e4m3_g128_ue8m0", &[("PER_BLOCK", 4096)]);
    is("act8_mn_bf16_e4m3_g128", &[]);
    // What a block does follows its threads: a row a warp, and 16 numbers a thread.
    let block = |set: &str, entry: &str| {
        let m = at(&format!(
            "../../h100/kernels/{set}/manifests/{entry}.manifest"
        ));
        m.lines()
            .find_map(|l| l.strip_prefix("block "))
            .unwrap()
            .parse::<u64>()
            .unwrap()
    };
    assert_eq!(block("sm90-v4-router", "v4_table_topk6_f32_e256") / 32, 4);
    assert_eq!(
        block("sm90-fp8-linear", "act8_mn_bf16_e4m3_g128_ue8m0") * 16,
        4096
    );
    is(
        "mhc_pre_norm_bf16_h4096_s8",
        &[
            ("COPIES", 4),
            ("WIDTH", 4096),
            ("SPLITS", 8),
            ("ROUNDS", 20),
        ],
    );
    let router =
        at("../../h100/kernels/sm90-v4-router/src/vllm/csrc/moe/topk_softplus_sqrt_kernels.cuh");
    let choice =
        "../../h100/kernels/sm90-v4-router/src/vllm034_tree/vllm/model_executor/layers/fused_moe/router/dsv4_topk.py";
    assert!(router.contains("if (lane < 6)") && router.contains("token_id * 6 + lane"));
    assert!(at(choice).contains("tl.static_range(6)"));

    // Where a size stands in a text of TileLang's. One split needs no loop over them.
    let shows = |text: &str, (name, n): &(String, u64), all: u64| match &**name {
        "COPIES" | "WIDTH" => text.contains(&format!("((int)blockIdx.x)) * (int64_t){all})")),
        "TILE" => text.contains(&format!("float acc[{n}];")),
        "SPLITS" if *n == 1 => !text.contains("i_split"),
        "SPLITS" => text.contains(&format!("i_split < {n};")),
        "ROUNDS" => text.contains(&format!("__1 < {};", n - 1)),
        other => panic!("{other} is looked for nowhere"),
    };
    let text = |entry: &str| {
        at(&format!(
            "../../h100/kernels/sm90-vllm034-mhc/src/inst/{entry}.cu"
        ))
    };
    let holds = |entry: &str, text: &str| {
        let all = sizes(entry);
        let copies = all[0].1 * all[1].1;
        all.iter()
            .filter(|&size| !shows(text, size, copies))
            .map(|(name, _)| name.clone())
            .collect::<Vec<_>>()
    };
    let none: Vec<String> = vec![];
    let entries = [
        "hc_head_bf16_h4096",
        "hc_prenorm_bf16_h4096_t4",
        "mhc_fused_bf16_h4096_t2",
        "mhc_fused_bf16_h4096_t6",
        "mhc_post_bf16_h4096",
        "mhc_pre_norm_bf16_h4096_s1",
        "mhc_pre_norm_bf16_h4096_s4",
        "mhc_pre_norm_bf16_h4096_s8",
        "mhc_pre_norm_bf16_h4096_s16",
        "mhc_pre_norm_bf16_h4096_s64",
    ];
    for entry in entries {
        assert_eq!(holds(entry, &text(entry)), none, "{entry}");
    }
    // Planted: the text of another build under the name, for each size that a name tells apart.
    assert_eq!(
        holds(
            "mhc_pre_norm_bf16_h4096_s16",
            &text("mhc_pre_norm_bf16_h4096_s8")
        ),
        ["SPLITS"]
    );
    assert_eq!(
        holds(
            "mhc_pre_norm_bf16_h4096_s1",
            &text("mhc_pre_norm_bf16_h4096_s8")
        ),
        ["SPLITS"]
    );
    assert_eq!(
        holds("mhc_fused_bf16_h4096_t6", &text("mhc_fused_bf16_h4096_t2")),
        ["TILE"]
    );
    assert_eq!(
        holds("mhc_post_bf16_h2048", &text("mhc_post_bf16_h4096")),
        ["COPIES", "WIDTH"]
    );
    let fewer = text("mhc_pre_norm_bf16_h4096_s8").replace("__1 < 19;", "__1 < 9;");
    assert_eq!(holds("mhc_pre_norm_bf16_h4096_s8", &fewer), ["ROUNDS"]);
    for (entry, why) in [
        (
            "mhc_fused_bf16_h4096",
            "mhc_fused_bf16_h4096: its name says no size `t`",
        ),
        (
            "mhc_other_bf16_h4096",
            "mhc_other_bf16_h4096: no hyper-connection kernel has this name",
        ),
    ] {
        assert_eq!(compiled_in(entry, ""), Err(why.to_string()));
    }
}

/// The builds of V4's index have their limits in their templates alone: how many rows the plan has
/// room for, how many numbers a choice writes, and by how many blocks.
#[test]
fn an_indexs_compiled_sizes_are_in_the_table() {
    let symbol = |set: &str, entry: &str| {
        let m = at(&format!(
            "../../h100/kernels/{set}/manifests/{entry}.manifest"
        ));
        m.lines()
            .find_map(|l| l.strip_prefix("symbol "))
            .unwrap()
            .to_string()
    };
    let said = |set: &str, entry: &str, all: &[(&str, u64)]| {
        let all: Vec<_> = all.iter().map(|(name, n)| (name.to_string(), *n)).collect();
        assert_eq!(compiled_in(entry, &symbol(set, entry)), Ok(all), "{entry}");
    };
    let (index, best) = ("sm90-v4-index", "sm90-vllm034-topk");
    said(
        index,
        "v4_index_plan_r32",
        &[("ROWS_MAX", 32), ("SPLIT", 256), ("SMS", 132)],
    );
    said(
        index,
        "v4_index_plan_r2048",
        &[("ROWS_MAX", 2048), ("SPLIT", 256), ("SMS", 132)],
    );
    said(
        index,
        "v4_index_score_h64_p32",
        &[("HEADS", 64), ("WIDTH", 128), ("EACH", 32), ("SPLIT", 256)],
    );
    for blocks in [2, 4, 8] {
        said(
            best,
            &format!("topk_cs{blocks}_k512_f32"),
            &[("TOP_K", 512), ("CLUSTER", blocks)],
        );
    }
    said(best, "topk_rows_k512_f32", &[("TOP_K", 512)]);
    // The symbol of another kernel says none of them, and one with fewer arguments is refused.
    let e = compiled_in(
        "v4_index_plan_r32",
        &symbol(index, "v4_index_score_h64_p32"),
    )
    .unwrap_err();
    assert!(e.contains("does not say"), "{e}");
    let short = with(&symbol(index, "v4_index_plan_r32"), "Lj256ELj132ELb0EE", "");
    assert!(compiled_in("v4_index_plan_r32", &short).is_err());
}

/// A family binder's copy has no `param` lines: it names its pointers with a 32-bit index in a line
/// of their own.
#[test]
fn a_family_line_says_a_short_index_too() {
    let m = at("gfx90a/own/kv_write_bf16_kvh8_d128_p16.manifest");
    let short = |m: &str| -> Result<Vec<String>, String> {
        let e = code_object(m.as_bytes(), "")?;
        Ok(e.params
            .into_iter()
            .filter(|p| p.range32)
            .map(|p| p.name)
            .collect())
    };
    let before = m
        .lines()
        .filter(|l| !l.starts_with("family range32 "))
        .map(|l| format!("{l}\n"))
        .collect::<String>();
    let marked = |names: &str| {
        short(&with(
            &before,
            "\nfamily end\n",
            &format!("\nfamily range32 {names}\nfamily end\n"),
        ))
    };
    let both = vec!["key_ptr".into(), "slot_mapping_ptr".into()];
    assert_eq!(
        (short(&before), marked("key_ptr slot_mapping_ptr")),
        (Ok(vec![]), Ok(both))
    );
    // `key_stride` is a number, and nothing is called `x_ptr`.
    for name in ["key_stride", "x_ptr"] {
        let why = format!("{name}: `family range32` names it, and no `family param` line has a pointer of this name");
        assert_eq!(marked(&format!("key_ptr {name}")).unwrap_err(), why);
    }
}

/// A pointer in a struct says what its address is a multiple of and whether its index has 32 bits,
/// or no pointer of it says either.
#[test]
fn a_pointer_in_a_struct_has_its_multiple_and_its_index() {
    let (m, plain) = (at(REDUCE), at(FIELDS));
    let each = |of: &dyn Fn(usize) -> &'static str| {
        let pointers = plain.lines().enumerate().map(|(i, l)| {
            if l.starts_with("field sg ") && l.split_whitespace().nth(3) == Some("ptr") {
                format!("{l}{}\n", of(i))
            } else {
                format!("{l}\n")
            }
        });
        pointers.collect::<String>()
    };
    let first = plain
        .lines()
        .position(|l| l.starts_with("field sg 0 ptr"))
        .unwrap();
    let fields = each(&|i| {
        if i == first {
            " 16 index64"
        } else {
            " 1 range32"
        }
    });
    let e = code_object(m.as_bytes(), &fields).unwrap();
    let of = |p: &Param| (p.multiple_of, p.range32);
    let inside: Vec<_> = e
        .params
        .iter()
        .filter(|p| p.field.is_some())
        .map(of)
        .collect();
    assert_eq!(
        (inside[0], &inside[1..]),
        ((16, false), &vec![(1, true); 15][..])
    );
    assert!(code_object(m.as_bytes(), &plain)
        .unwrap()
        .params
        .iter()
        .filter(|p| p.field.is_some())
        .all(|p| of(p) == (1, false)));
    for (mark, why) in [
        (" 16 index32", "sg.signals.0: `index32` is neither index64 nor range32"),
        (" index64 16", "sg.signals.0: `16` is neither index64 nor range32"),
        (" 12 index64", "sg.signals.0: taken for a multiple of 12, which is no power of two"),
        ("", "sg.signals.0: a pointer without its multiple and its index, where others of the struct have them"),
    ] {
        assert_eq!(refusal(&m, &each(&|i| if i == first { mark } else { " 1 range32" })), why);
    }
    assert!(refusal(&m, &each(&|_| " index64")).starts_with("sg: cannot read `field sg 0 ptr "));
}

/// What a manifest says twice is refused, never read at its first place.
#[test]
fn nothing_is_said_twice() {
    let heads = "const num_query_heads 16";
    let twice = refusal(
        &with(
            &at(ATTENTION),
            heads,
            "const num_query_heads 16\nconst num_query_heads 8",
        ),
        "",
    );
    assert_eq!(twice, "num_query_heads: two constants have this name");
    let one = refusal(&with(&at(EMBED), "param n i64", "param rows i64"), "");
    assert_eq!(one, "rows: two parameters or fields have this name");
    let fields = refusal(&at(REDUCE), &with(&at(FIELDS), "signals[3]", "signals[4]"));
    assert_eq!(
        fields,
        "sg.signals.4: two parameters or fields have this name"
    );
    let both = refusal(
        &with(&at(EMBED), "shared 0", "shared 0\nfamily param rows u64"),
        "",
    );
    assert_eq!(
        both,
        "`param` lines and `family param` lines: the parameters are stated twice"
    );
    let m = at("hipblaslt/manifests/lt_l31_tp1_down_m8_8c4e3458.manifest");
    let space = matmul(
        with(
            &m,
            "family lt-workspace-max 1056768",
            "family lt-workspace-max 1056768\nfamily lt-workspace-max 9",
        )
        .as_bytes(),
    );
    assert_eq!(space.unwrap_err(), "not one `family lt-workspace-max` line");
    let line = m
        .lines()
        .find(|l| l.starts_with("family lt-matrix a "))
        .unwrap();
    let weight = matmul(with(&m, line, &format!("{line}\n{line}")).as_bytes());
    assert_eq!(weight.unwrap_err(), "a: two `family lt-matrix` lines");
}

/// A size of a tensor map is a number or one that the launch says, by a name the manifest declares.
#[test]
fn a_size_that_is_no_number_is_a_name_of_the_launch() {
    let dims = ["rows"];
    assert_eq!(
        (
            size("2048", &dims),
            size("rows", &dims),
            size("mul(ceil(rows,4),4)", &dims)
        ),
        (Ok(2048), Ok(0), Ok(0))
    );
    for (word, why) in [
        ("2O48", "is no number and no size"),
        ("cols", "is no number and no size"),
        ("0", "names no size"),
    ] {
        assert!(size(word, &dims).unwrap_err().contains(why), "{word}");
    }
    let set =
        "../../h100/kernels/sm90-fp8-linear/manifests/dg1d2d_n2048_k2048_b128x128_s5_c1.manifest";
    let line = "family tmap tensor_map_a u8 dims 2048 rows";
    let letter = refusal(
        &with(&at(set), line, "family tmap tensor_map_a u8 dims 2O48 rows"),
        "",
    );
    assert_eq!(
        letter,
        "tensor_map_a: the size `2O48` is no number and no size of the launch"
    );
    let second = refusal(
        &with(
            &at(set),
            line,
            &format!("family tmap tensor_map_a bf16 dims 4 strides 1\n{line}"),
        ),
        "",
    );
    assert_eq!(second, "tensor_map_a: two `family tmap` lines");
    let other = refusal(
        &with(
            &at(set),
            line,
            &format!("family tmap tensor_map_q u8 dims 4 strides 1\n{line}"),
        ),
        "",
    );
    assert_eq!(
        other,
        "tensor_map_q: a `family tmap` line of no parameter that is a tensor map"
    );
}

/// A constant is speed only in the families that have a row for it; in every other build the
/// contract is asked.
#[test]
fn a_constant_is_speed_only_in_the_families_that_say_so() {
    assert!(
        tunes("uattn_bf16", "BLOCK_M")
            && !tunes("uattn_bf16", "BLOCK_Q")
            && !tunes("uattn_bf16", "BLOCK_SIZE")
    );
    assert!(
        tunes("pfx_fwd_bf16", "BLOCK_SIZE")
            && !tunes("pfx_fwd_bf16", "x")
            && tunes("kv_write_bf16", "x")
    );
    assert!(
        tunes("q36_bf16_up_naive_m16", "BLOCK_SIZE_K")
            && !tunes("q36_bf16_up_naive_m16", "BLOCK_SIZE_M")
    );
    assert!(
        tunes("q36tp2_bf16_up_naive_k9_m16", "BLOCK_SIZE_K")
            && !tunes("q36tp2_bf16_up_naive_k9_m16", "top_k")
    );
    assert!(!tunes("uattn_bf16", "SOMETHING_NEW") && !tunes("uattn_bf16", "launch_pdl"));
    // Asked: the tile of the split pair and of the KV write, the units of a grid, the most rows a
    // request.
    for (entry, name) in [
        ("kv_write_", "TILE_SIZE"),
        ("vua_decode_", "TILE_SIZE"),
        ("vua_reduce_", "TILE_SIZE"),
        ("pfx_fwd_", "BLOCK_M"),
        ("conv_rows_fwd_", "BLOCK_M"),
        ("conv_rows_update_", "BLOCK_N"),
        ("sgl_conv1d_", "BLOCK_N"),
        ("gdn_conv_upd_", "BLOCK_N"),
        ("sgl_gdn_rows_", "NP2_T"),
        ("lora_shrink_", "SPLIT_K"),
        ("coral_fmoe_gemm", "BK"),
    ] {
        assert!(!tunes(entry, name), "{entry} {name}");
    }
}

/// No committed build breaks a relation, or says what the reader does not know: every code object
/// of both devices reads, also those that no table lists, so the next build is asked too.
#[test]
fn every_committed_build_reads() {
    let h100 = kernels().join("../../h100/kernels");
    let sets = std::fs::read_dir(&h100).unwrap().map(|d| d.unwrap().path());
    let sets =
        sets.filter(|s| s.join("manifests").is_dir() && !matches!(stem(s), "cublaslt" | "nccl"));
    let declared = of_all_devices(&kernels()).unwrap();
    let mut read = 0;
    for set in sets.chain([kernels().join("gfx90a")]) {
        read += code_objects(&set, &|_| true, &declared)
            .unwrap_or_else(|e| panic!("{e}"))
            .len();
    }
    assert!(read >= 650, "{read} code objects");
}

/// The step over K only sets the speed, but where a launch makes a tensor map its box has to be as
/// deep: there it is asked.
#[test]
fn a_step_that_a_tensor_map_has_too_is_asked() {
    let m = at("../../h100/kernels/sm90/manifests/triton_fp8_block_fused_moe_sm90_m64_n128_k128_g1_w4_s3.manifest");
    let asked = |m: &str| {
        let e = code_object(m.as_bytes(), "").unwrap();
        let has = |of: &[(String, u64)]| of.iter().any(|c| c.0 == "BLOCK_SIZE_K");
        (has(&e.consts), has(&e.tune))
    };
    assert_eq!(asked(&m), (false, true));
    let with_map = |on: &str| {
        with(
            &m,
            "\nconst BLOCK_SIZE_K ",
            &format!("\nconst USE_TMA_B {on}\nconst BLOCK_SIZE_K "),
        )
    };
    assert_eq!(
        (asked(&with_map("false")), asked(&with_map("true"))),
        ((false, true), (true, false))
    );
}

/// Each row of the relations refuses a build that breaks it: a committed manifest with one number
/// changed.
#[test]
fn a_build_that_breaks_a_relation_of_its_own_is_refused() {
    let plants = [
        ("uattn_bf16_qh16_kvh4_d128_p16_r32", "BLOCK_M", "16", "8"),
        ("conv_rows_fwd_bf16_cd4096_w4", "BLOCK_M", "8", "2"),
        ("fla_gnorm_decode_bf16_hv16_v128", "BLOCK_N", "128", "64"),
        (
            "h100:triton_fp8_block_fused_moe_sm90_m64_n128_k128_g1_w4_s3",
            "BLOCK_SIZE_K",
            "128",
            "256",
        ),
        (
            "vua_reduce_bf16_qh16_g4_d128_s16",
            "HEAD_SIZE_PADDED",
            "128",
            "64",
        ),
        (
            "pfx_fwd_bf16_qh16_kvh4_d128_p16",
            "BLOCK_DMODEL_PADDED",
            "128",
            "64",
        ),
        ("uattn_bf16_qh16_kvh4_d128_p16_r32", "K_ALIGN", "1", "2"),
        (
            "vua_decode_bf16_qh16_g4_d128_p16_s16_r32",
            "V_ALIGN",
            "1",
            "2",
        ),
        ("conv_rows_fwd_bf16_cd4096_w4", "NP2_STATELEN", "4", "2"),
        ("conv_rows_update_bf16_cd4096_w4", "NP2_STATELEN", "4", "2"),
        (
            "sgl_conv1d_tree_verify_bf16_cd4096_w4_t8",
            "NP2_SEQLEN",
            "8",
            "4",
        ),
        (
            "pfx_fwd_bf16_qh16_kvh8_d128_p16_w1024",
            "CTX_SKIP_ALIGN",
            "32",
            "8",
        ),
        ("fla_gdn_chain_bf16_h8_hv16_k128", "BK", "128", "64"),
        (
            "kv_write_bf16_kvh8_d128_p16",
            "USE_HEAD_MAJOR_LAYOUT",
            "false",
            "true",
        ),
    ];
    for ((entry, name, from, to), row) in plants.iter().zip(&RELATIONS) {
        let set = match entry.split_once(':') {
            Some((_, h100)) => format!("../../h100/kernels/sm90/manifests/{}.manifest", h100),
            None => format!("gfx90a/manifests/{entry}.manifest"),
        };
        let m = at(&set);
        assert!(
            code_object(m.as_bytes(), "").is_ok(),
            "{entry} as main has it"
        );
        let e = refusal(
            &with(
                &m,
                &format!("const {name} {from}\n"),
                &format!("const {name} {to}\n"),
            ),
            "",
        );
        let must = format!(
            "the constant {} must be {:?} ({}), it is ",
            row.1, row.2, row.3
        );
        assert!(e.starts_with(&must), "{entry}: {e}");
    }
    assert_eq!(plants.len(), RELATIONS.len(), "a plant for each row");
    // Without one of the two constants nothing can be said, and that is no pass.
    let chain = at("gfx90a/manifests/fla_gdn_chain_bf16_h8_hv16_k128.manifest");
    for (line, gone) in [("const K 128\n", "K"), ("const BK 128\n", "BK")] {
        let e = refusal(&with(&chain, line, ""), "");
        let must =
            "the constant BK must be AtLeast(\"K\") (ops/fused_recurrent.py:81), and there is no";
        assert_eq!(e, format!("{must} {gone}"));
    }
    let padded = refusal(
        &with(&at(ATTENTION), "const HEAD_SIZE_PADDED 128\n", ""),
        "",
    );
    assert!(
        padded.ends_with("and there is no HEAD_SIZE_PADDED"),
        "{padded}"
    );
    // An alignment may be missing, as in the older sources.
    assert!(code_object(with(&at(ATTENTION), "const K_ALIGN 1\n", "").as_bytes(), "").is_ok());
    // A product past 64 bits is refused by its name.
    let large = with(
        &at(ATTENTION),
        "const BLOCK_Q 4\n",
        &format!("const BLOCK_Q {}\n", u64::MAX),
    );
    assert!(refusal(&large, "").starts_with("the constant BLOCK_M must be Product(\"BLOCK_Q\""));
}

/// The words of a launch of `e`, as a contract makes them from its parameters: pointer `i` is
/// `256 * (i + 1)`, a number is 7.
fn words_of(e: &BuildEntry) -> Vec<ResolvedWord> {
    let word = |(i, p): (usize, &Param)| match (p.kind.as_str(), p.bytes) {
        ("Ptr", 8) => ResolvedWord::Ptr {
            device: 0,
            offset: 256 * (i as u64 + 1),
        },
        ("I32", 4) | ("I64", 8) => ResolvedWord::Scalar {
            value: 7,
            width: p.bytes,
        },
        k => panic!("{}: a parameter of kind {k:?}", e.entry),
    };
    e.params.iter().enumerate().map(word).collect()
}

/// **The library calls of the tables are read by the server as the tables name them.** The
/// contracts take a build's parameters from here, by name, and the server reads the words of the
/// launch by place (`lib_words`): both are held against each other for every library build of both
/// GPUs, with their kinds, their widths, and what each word is a multiple of.
#[test]
fn the_server_reads_a_library_call_as_its_table_names_it() {
    let h100 = kernels().join("../../h100/kernels");
    for dir in [
        kernels().join("hipblaslt/manifests"),
        h100.join("cublaslt/manifests"),
    ] {
        let all = calls(&dir, &|_| true, matmul).unwrap();
        assert!(!all.is_empty(), "{}", dir.display());
        for e in all {
            let at = |name: &str| {
                256 * (e.params.iter().position(|p| p.name == name).unwrap() as u64 + 1)
            };
            let read = lib_words::product(&words_of(&e), 0)
                .unwrap_or_else(|code| panic!("{}: code {code}", e.entry));
            assert_eq!(
                read.operands,
                [at("weight"), at("x"), at("d"), at("d")],
                "{}",
                e.entry
            );
            assert_eq!(
                (read.rows, read.workspace, read.workspace_len),
                (7, at("workspace"), 7),
                "{}",
                e.entry
            );
            assert_eq!(
                (
                    &*e.params[lib_words::ROWS].name,
                    &*e.params[lib_words::WORKSPACE_LEN].name
                ),
                ("rows", "workspace_bytes")
            );
            let asked: Vec<u64> = e.params.iter().map(|p| p.multiple_of).collect();
            assert_eq!(
                asked,
                product_multiples(asked[lib_words::WEIGHT], asked[lib_words::WORKSPACE]),
                "{}",
                e.entry
            );
        }
    }
    let (mut served, mut other) = (0, 0);
    for dir in [
        kernels().join("rccl/manifests"),
        h100.join("nccl/manifests"),
    ] {
        for e in calls(&dir, &|_| true, collective).unwrap() {
            let (_, code) = e.call.split_once("code: ").unwrap();
            let code: u8 = code.split(',').next().unwrap().parse().unwrap();
            let Ok(read) = lib_words::coll(code, &words_of(&e), 0) else {
                assert_eq!(
                    e.call, BROADCAST,
                    "{}: the one that no server runs",
                    e.entry
                );
                other += 1;
                continue;
            };
            let recv = if e.params.len() == 3 {
                ("send", "recv", 512)
            } else {
                ("buffer", "count", 256)
            };
            assert_eq!(
                (&*e.params[0].name, &*e.params[1].name, read.recv),
                recv,
                "{}",
                e.entry
            );
            assert_eq!(
                (read.send, read.count, &*e.params.last().unwrap().name),
                (256, 7, "count"),
                "{}",
                e.entry
            );
            served += 1;
        }
    }
    assert!(served > 0 && other > 0, "{served} served, {other} not");
}

/// **The MI210's builds with a pointer of which nobody says what it is to.** Their sources write
/// `uint16_t *`, which is a width and no format. The H100 has none among the builds that its
/// contracts launch. No contract of a device launches one: a contract that takes such a build is
/// refused here until its element is known.
const OPEN: [&str; 15] = [
    "argmax_pack_bf16",
    "argmax_pick_u64",
    // vLLM's all-reduce takes two structs of pointers.
    "car_1stage_bf16_w2",
    "fed_store_i64",
    "gate_mul_bf16_qh8_d256",
    "gdn_entry_zero_f32_hv16_k128",
    "guard_argmax",
    "guard_topk",
    "ids_compare",
    "ids_compare_per32",
    "ids_pack_bf16",
    "ids_pack_bf16_per32",
    "mfma_probe_bf16_16x16x16",
    "mfma_probe_bf16_32x32x8",
    "rope_table_bf16",
];

/// Both ways: a build that has an answer may not stand on a list, and one that has none must. So a
/// list only gets shorter, unless a pull request writes a name into it.
#[test]
fn the_builds_that_nobody_types_are_these() {
    let open = |t: &Tables| {
        let open = t
            .code
            .iter()
            .filter(|e| e.params.iter().any(|p| p.kind == elements::UNTYPED));
        open.map(|e| e.entry.clone()).collect::<Vec<_>>()
    };
    let mi210 = open(&mi210(&kernels()).unwrap());
    assert_eq!(mi210, OPEN);
    let crate_ = kernels().join("../../h100");
    let builds = std::fs::read_to_string(crate_.join("builds.txt")).unwrap();
    let h100 = open(&h100(&crate_.join("kernels"), &builds).unwrap());
    assert_eq!(h100, Vec::<String>::new());
    let contracts = [
        (coral_kernel_mi210::contracts::ALL, mi210, 30),
        (coral_kernel_h100::contracts::ALL, h100, 9),
    ];
    for (all, open, least) in contracts {
        let launched: Vec<&str> = all
            .concat()
            .iter()
            .flat_map(|(_, of)| of.concat())
            .map(|b| b.entry)
            .collect();
        assert!(launched.len() >= least, "{launched:?}");
        let taken: Vec<_> = open
            .iter()
            .filter(|e| launched.contains(&e.as_str()))
            .collect();
        assert!(
            taken.is_empty(),
            "a contract launches a build whose pointers nobody types: {taken:?}"
        );
    }
}
