//! What each pointer of a real build is to, and each refusal by a real file with one thing changed.
use super::super::declared::of_build;
use super::super::{code_object, of_all_devices};
use super::*;
use std::path::Path;

fn at(rel: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../std/kernels")
        .join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The MI210's KV write, from Triton: its slots are 64-bit words.
const WRITE: &str = "kv_write_bf16_kvh8_d128_p16";

/// Entry `entry` of the MI210 with its pointers typed by `spec`.
fn typed_by(entry: &str, spec: &str) -> Result<BuildEntry, String> {
    let manifest = at(&format!("mi210/kernels/gfx90a/manifests/{entry}.manifest"));
    let mut e = code_object(manifest.as_bytes(), "").expect("a build");
    typed(&mut e, manifest.as_bytes(), Some(spec), &[])?;
    Ok(e)
}

/// Name and kind of each pointer of `e`.
fn pointers(e: &BuildEntry) -> Vec<(&str, &str)> {
    let all = e.params.iter().filter(|p| p.kind.starts_with("Ptr"));
    all.map(|p| (p.name.as_str(), p.kind.as_str())).collect()
}

fn spec_of(entry: &str) -> String {
    at(&format!("mi210/kernels/gfx90a/specs/{entry}.json"))
}

#[test]
fn a_triton_spec_types_every_pointer() {
    let e = typed_by(WRITE, &spec_of(WRITE)).expect("typed");
    let want = [
        ("key_ptr", "PtrTo(bf16)"),
        ("value_ptr", "PtrTo(bf16)"),
        ("key_cache_ptr", "PtrTo(bf16)"),
        ("value_cache_ptr", "PtrTo(bf16)"),
        ("slot_mapping_ptr", "PtrTo(i64)"),
    ];
    assert_eq!(pointers(&e), want);
}

/// A spec with a number that JSON has no word for is read all the same.
#[test]
fn a_spec_that_python_wrote_reads() {
    let spec = at("h100/kernels/sm90/specs/mamba2_ssd_chunk_cumsum_bf16_h24_bh2_w4_s3.json");
    assert!(spec.contains("\"dt_max\": Infinity"), "{spec}");
    let types = in_spec(&spec).expect("read");
    assert!(
        types.len() == 6 && types.contains(&("dt_ptr".into(), "bf16".into())),
        "{types:?}"
    );
}

/// The spec of a C++ kernel has multiples alone. Without its declaration its pointers stay untyped,
/// and the table says so beside the build.
#[test]
fn a_build_that_no_file_types_is_named() {
    let e = typed_by("embed_gather_bf16", &spec_of("embed_gather_bf16")).expect("read");
    let pointers = pointers(&e);
    assert!(
        pointers.len() == 4 && pointers.iter().all(|p| p.1 == UNTYPED),
        "{pointers:?}"
    );
    assert_eq!(
        e.shown.last().map(String::as_str),
        Some("what its pointers are to")
    );
}

/// The `family` block of a C++ kernel's spec types its buffers, and no tensor map; the symbol of a
/// build is asked beside it.
#[test]
fn a_spec_with_a_family_block_types_its_buffers() {
    let name = "dg1d2d_n2048_k2048_b128x128_s5_c1";
    let file =
        |kind: &str, ext: &str| at(&format!("h100/kernels/sm90-fp8-linear/{kind}/{name}.{ext}"));
    let (manifest, spec) = (file("manifests", "manifest"), file("specs", "json"));
    assert_eq!(in_spec(&spec), Ok(vec![("sfb".into(), "f32".into())]));
    let with = |spec: &str| {
        let mut e = code_object(manifest.as_bytes(), "").expect("a build");
        typed(&mut e, manifest.as_bytes(), Some(spec), &[]).map(|()| e)
    };
    assert_eq!(
        pointers(&with(&spec).expect("typed")),
        [("sfb", "PtrTo(f32)")]
    );
    let line = "param sfb buf read f32 row_major 256";
    assert_eq!(spec.matches(line).count(), 1);
    let other =
        with(&spec.replace(line, "param sfb buf read bf16 row_major 256")).expect_err("refused");
    assert_eq!(other, "sfb: `bf16` by its spec, `f32` by the symbol");
}

/// A pointer in a struct that the build takes by value has no format in the field table: it stays
/// untyped beside the typed ones.
#[test]
fn a_pointer_in_a_struct_is_left_open() {
    let set = |rel: &str| at(&format!("h100/kernels/sm90-fp8-linear/{rel}"));
    let manifest = set("manifests/dgswab_n1024_k2048_b128x16_s8_c1.manifest");
    let fields = set("structs/dgswab_n1024_k2048_b128x16_s8_c1.fields");
    let mut e = code_object(manifest.as_bytes(), &fields).expect("a build");
    let spec = set("specs/dgswab_n1024_k2048_b128x16_s8_c1.json");
    typed(&mut e, manifest.as_bytes(), Some(&spec), &[]).expect("typed");
    let want = [
        ("gmem_d", "PtrTo(bf16)"),
        ("scales_a", "PtrTo(f32)"),
        ("problem_input.grouped_layout", UNTYPED),
    ];
    assert_eq!(pointers(&e), want);
    assert_eq!(
        e.shown.last().map(String::as_str),
        Some("what its pointers are to")
    );
}

/// A pointer to a format that no contract has stays untyped, and the build is named for it; the
/// others keep their types.
#[test]
fn a_pointer_to_64_bit_floats_is_left_open() {
    let slots = "\"slot_mapping_ptr\": \"*i64:16\"";
    let spec = spec_of(WRITE);
    assert!(spec.contains(slots));
    let e = typed_by(
        WRITE,
        &spec.replace(slots, "\"slot_mapping_ptr\": \"*fp64:16\""),
    )
    .expect("read");
    let typed = pointers(&e);
    assert!(
        typed[..4].iter().all(|p| p.1 == "PtrTo(bf16)")
            && typed[4] == ("slot_mapping_ptr", UNTYPED),
        "{typed:?}"
    );
    assert_eq!(
        e.shown.last().map(String::as_str),
        Some("what its pointers are to")
    );
}

/// A spec of another build does not pass for this one's: a pointer too many, one too few, a format
/// without a word.
#[test]
fn a_spec_that_is_not_the_builds_is_refused() {
    let spec = spec_of(WRITE);
    let with = |from: &str, to: &str| {
        assert_eq!(spec.matches(from).count(), 1, "{from}");
        typed_by(WRITE, &spec.replace(from, to)).expect_err("refused")
    };
    let slots = "\"slot_mapping_ptr\": \"*i64:16\"";
    assert_eq!(
        with(slots, "\"slots\": \"*i64:16\""),
        "slots: its spec types it `i64`, and the build takes no such pointer"
    );
    assert_eq!(
        with(slots, "\"slot_mapping_ptr\": \"i64:16\""),
        "slot_mapping_ptr: its spec types the other pointers of the build, and not these"
    );
    assert_eq!(
        with(slots, "\"slot_mapping_ptr\": \"*i128:16\""),
        "slot_mapping_ptr: the table has no format `i128`"
    );
    assert_eq!(
        with("\"num_heads\": 8", "\"num_heads\": \"*i32\""),
        "num_heads: its spec types it `i32`, and the build takes no such pointer"
    );
}

/// A committed build: its device, its set and its entry.
type Place = (&'static str, &'static str, &'static str);
const EMBED: Place = ("mi210", "gfx90a", "embed_gather_bf16");
const PRODUCT: Place = ("mi210", "gfx90a", "wvsplitk_bf16_y2_u1_n1");

/// The build at `place`, typed by the committed declarations and its symbol: its manifest with
/// `from` as `to` where it stands once, and `redeclare` done to every declaration first.
fn from_cpp(
    (device, set, entry): Place,
    (from, to): (&str, &str),
    redeclare: fn(&mut Declaration),
) -> Result<BuildEntry, String> {
    let kernels = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../std/kernels")
        .join(device)
        .join("kernels");
    let manifest = at(&format!(
        "{device}/kernels/{set}/manifests/{entry}.manifest"
    ));
    assert!(
        from.is_empty() || manifest.matches(from).count() == 1,
        "{from}"
    );
    let manifest = if from.is_empty() {
        manifest
    } else {
        manifest.replace(from, to)
    };
    let mut all = of_all_devices(&kernels)?;
    all.iter_mut().for_each(redeclare);
    let mut e = code_object(manifest.as_bytes(), "").expect("a build");
    let names: Vec<String> = e
        .params
        .iter()
        .filter(|p| p.kind == UNTYPED)
        .map(|p| p.name.clone())
        .collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let declared = of_build(&all, &kernels.join(set), entry, manifest.as_bytes(), &names);
    typed(&mut e, manifest.as_bytes(), None, &declared)?;
    Ok(e)
}

const AS_IT_IS: (&str, &str) = ("", "");

/// This project's own kernel, whose symbol is a plain name: its declaration types it. The gathered
/// rows are the same kernel under another entry, and the H100's two are made from the same source.
#[test]
fn a_declaration_types_a_kernel_with_a_plain_name() {
    let want = [
        ("tok", "PtrTo(i32)"),
        ("table", "PtrTo(bf16)"),
        ("out", "PtrTo(bf16)"),
        ("err", "PtrTo(u32)"),
    ];
    let rows = ("mi210", "gfx90a", "head_rows_bf16");
    let h100 = ["embed_gather_bf16", "head_rows_bf16"].map(|e| ("h100", "sm90-qwen", e));
    for place in [EMBED, rows, h100[0], h100[1]] {
        let e = from_cpp(place, AS_IT_IS, |_| ()).expect("typed");
        assert_eq!(pointers(&e), want, "{place:?}");
        assert!(
            !e.shown.contains(&"what its pointers are to".to_string()),
            "{place:?}"
        );
    }
    // Planted: made from another source, it is another kernel, and nobody types it.
    let from = "ffb9dec834e655383bbf655863a5c8d351e1f5b82d6f884c47c8031076fb1126";
    let e = from_cpp(h100[0], (from, &from.replace("ffb9", "ffb8")), |_| ()).expect("read");
    assert!(pointers(&e).iter().all(|p| p.1 == UNTYPED), "{e:?}");
}

/// vLLM's product has both witnesses. The declaration says of `BIAS` that no launch passes it, and
/// the symbol what it would be to.
#[test]
fn a_symbol_types_a_kernel_from_cpp() {
    let want = [
        ("B", "PtrTo(bf16)"),
        ("A", "PtrTo(bf16)"),
        ("BIAS", "PtrTo(bf16)"),
        ("C", "PtrTo(bf16)"),
    ];
    let undeclared = ("mi210", "gfx90a", "wvsplitk_hf_bf16_k2048_y2_u2_n1");
    for place in [PRODUCT, undeclared] {
        assert_eq!(
            pointers(&from_cpp(place, AS_IT_IS, |_| ()).expect("typed")),
            want,
            "{place:?}"
        );
    }
}

/// A C++ type that is a width and no format answers nothing, and neither does a struct that the
/// table does not have.
#[test]
fn a_width_is_no_format() {
    let two_bytes = ("h100", "sm90-hadamard", "hadacore_bf16_n2048");
    let e = from_cpp(two_bytes, AS_IT_IS, |_| ()).expect("read");
    assert!(
        pointers(&e).len() == 2 && pointers(&e).iter().all(|p| p.1 == UNTYPED),
        "{e:?}"
    );
}

/// Planted: a declaration of another format than the symbol's, a symbol with an argument too few, a
/// type that the generator does not know, and a declaration that forgets a pointer. Each stops it,
/// by the pointer's name and by who says what.
#[test]
fn two_witnesses_that_differ_stop_the_generator() {
    let refused = |change, redeclare| from_cpp(PRODUCT, change, redeclare).expect_err("refused");
    let half = |d: &mut Declaration| {
        d.pointers
            .iter_mut()
            .filter(|p| p.0 == "A")
            .for_each(|p| p.1 = Some("f16".into()));
    };
    let said = "A: `f16` by wvsplitk.family of wvsplitk_bf16_y2_u1_n1, `bf16` by the symbol";
    assert_eq!(refused(AS_IT_IS, half), said);
    let last = ("PKT_S3_S3_PS1_ii", "PKT_S3_S3_PS1_i");
    assert_eq!(
        refused(last, |_| ()),
        "the symbol states 11 arguments, the manifest 12"
    );
    let unknown = ("I14__hip_bfloat16Li", "I14__hip_bfloat17Li");
    let said = "B: a pointer to `__hip_bfloat17`, a C++ type that the generator does not know";
    assert_eq!(refused(unknown, |_| ()), said);
    let letter = (
        "ELi1EEviiiiiiPKT_S3_S3_PS1_ii",
        "ELi1EEviiiiiiPKT_S3_S3_Pnii",
    );
    let said = "C: a pointer to `type letter n`, a C++ type that the generator does not know";
    assert_eq!(refused(letter, |_| ()), said);
    let forgets = |d: &mut Declaration| d.pointers.retain(|p| p.0 != "C");
    let said = "C: wvsplitk.family of wvsplitk_bf16_y2_u1_n1 types the other pointers of the build, and not these";
    assert_eq!(refused(AS_IT_IS, forgets), said);
}

/// The error word is an `i32` in the spec that Triton compiled and a `u32` in the declaration:
/// whole numbers of one width, so the two agree. A real number of that width does not.
#[test]
fn a_sign_is_no_difference() {
    assert!(agree("i32", "u32") && agree("u8", "i8") && agree("bf16", "bf16"));
    assert!(!agree("f32", "i32") && !agree("i32", "i64") && !agree("bf16", "f16"));
}
