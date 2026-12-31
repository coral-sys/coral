//! The two CuTe norms, and each refusal by their files with one thing changed.
use super::super::code_object;
use super::*;
use std::path::Path;

const PLAIN: &str = "fi_cute_rmsnorm_wb1_bf16_h2048";
const FUSED: &str = "fi_cute_fused_add_rmsnorm_wb1_bf16_h2048";

const RULE_ENTRY: &str = "fi_gdn_prefill_rows_bf16";

fn at(rel: &str) -> String {
    let set = if rel.contains("fi_gdn_prefill_") {
        "sm90-fi-gdn"
    } else if rel.contains("v4_index_query_") {
        "sm90-v4-query"
    } else {
        "sm90-fi-norm"
    };
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../std/kernels/h100/kernels")
        .join(set)
        .join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Build `entry` with what its call says, where `change` has changed its manifest and its spec.
fn read(entry: &str, change: impl Fn(&mut String, &mut String)) -> Result<BuildEntry, String> {
    let (mut manifest, mut spec) = (
        at(&format!("manifests/{entry}.manifest")),
        at(&format!("specs/{entry}.json")),
    );
    change(&mut manifest, &mut spec);
    let mut e =
        code_object(manifest.as_bytes(), &at(&format!("structs/{entry}.fields"))).expect("a build");
    compiled(&mut e, manifest.as_bytes(), &spec)?;
    Ok(e)
}

/// The refusal with the first `from` of the spec as `to`.
fn refused(entry: &str, from: &str, to: &str) -> String {
    let change = |_: &mut String, spec: &mut String| {
        assert!(spec.contains(from), "{from:?} stands in the spec");
        *spec = spec.replacen(from, to, 1);
    };
    read(entry, change).expect_err("refused")
}

#[test]
fn a_cute_build_says_its_width_its_bias_and_its_formats() {
    for (entry, pointers) in [
        (PLAIN, ["mX.ptr", "mW.ptr", "mY.ptr"]),
        (FUSED, ["mX.ptr", "mR.ptr", "mW.ptr"]),
    ] {
        let e = read(entry, |_, _| {}).expect("read");
        let consts = [("H", 2048), ("weight_bias", 1), ("rows_per_block", 4)];
        assert_eq!(e.consts, consts.map(|(name, n)| (name.to_string(), n)));
        let typed: Vec<_> = e
            .params
            .iter()
            .filter(|p| p.kind == "PtrTo(bf16)")
            .map(|p| p.name.as_str())
            .collect();
        assert_eq!(typed, pointers);
        assert!(e.params.iter().all(|p| p.kind != UNTYPED), "{:?}", e.params);
        // The multiple of each struct stands at its pointer, so the table has nothing left to say
        // of it.
        assert_eq!(e.shown, ["pdl wait-first trigger-after-wait"]);
    }
}

/// The norms' own lines: a call that is not the object's, a word that nobody reads, and each of the
/// lines with one thing changed.
#[test]
fn a_norms_call_that_is_not_the_objects_is_refused() {
    let symbol = "its symbol has no";
    let table = [
        // A width of one tensor, and a format.
        (PLAIN, "64,\n    2048", "64,\n    4096", "`mX` of its call"),
        (
            PLAIN,
            "\"dtype\": \"bfloat16\"",
            "\"dtype\": \"float16\"",
            "`mX` of its call",
        ),
        // Another class of the same module has a width and a bias too. The call names it, and so
        // does the symbol.
        (
            PLAIN,
            "\"kernel\": \"RMSNormKernel\"",
            "\"kernel\": \"QKRMSNormKernel\"",
            symbol,
        ),
        (
            PLAIN,
            "\"flashinfer.norm.kernels.rmsnorm\"",
            "\"flashinfer.norm.kernels.fused_add_rmsnorm\"",
            symbol,
        ),
        // A word that nobody reads could change what the kernel computes. The norm by the weight
        // alone is another build.
        (
            PLAIN,
            "\"enable_pdl\":",
            "\"fp8\":",
            "`fp8`, which none of its own lines reads",
        ),
        (
            PLAIN,
            "\"weight_bias\": 1.0",
            "\"weight_bias\": 0.5",
            "`weight_bias` of its call, 0.5, is no whole number",
        ),
        (
            PLAIN,
            "\"weight_bias\": 1.0",
            "\"weight_bias\": -1.0",
            "`weight_bias` of its call, -1.0, is no whole number",
        ),
        (
            PLAIN,
            "\"weight_bias\": 1.0",
            "\"weight_bias\": 0.0",
            "its call is that of fi_cute_rmsnorm_wb0_bf16_h2048",
        ),
        (
            PLAIN,
            "\"args\"",
            "\"arguments\"",
            "gives 0 tensors by their place",
        ),
        // The lines.
        (
            PLAIN,
            "[\"mX\", \"mW\", \"mY\"]",
            "[\"mW\", \"mX\", \"mY\"]",
            "of its call",
        ),
        (
            PLAIN,
            "[\"mX\", \"mW\", \"mY\"]",
            "[\"mX\", \"mW\"]",
            "gives 3 tensors by their place",
        ),
        (
            PLAIN,
            "[\"mX\", \"mW\", \"mY\"]",
            "[\"mX\", \"mW\", \"mZ\"]",
            "no line for the tensor `mZ`",
        ),
        (PLAIN, "{mX.align}", "{mW.align}", symbol),
        (
            PLAIN,
            "\"bytes\": 2",
            "\"bytes\": 4",
            "16400 shared bytes, and a block of 128 threads with 4 rows_per_block takes 32784",
        ),
        (
            PLAIN,
            "\"threads\": 32",
            "\"threads\": 64",
            "16400 shared bytes, and a block of 128 threads with 2 rows_per_block takes 8200",
        ),
        (PLAIN, "\"threads\": 32", "\"threads\": 0", "does not read"),
        (PLAIN, "\"of\": \"H\"", "\"of\": \"W\"", "does not read"),
        (
            FUSED,
            "[\"mX\", \"mR\", \"mW\"]",
            "[\"mX\", \"mW\", \"mR\"]",
            "of its call",
        ),
    ];
    for (entry, from, to, why) in table {
        let said = refused(entry, from, to);
        assert!(said.contains(why), "{from}: {said}");
    }
    // Every tensor of another width: the lines agree with each other, and the object with none of
    // them.
    let wide = |_: &mut String, spec: &mut String| *spec = spec.replace("    2048\n", "    4096\n");
    let said = read(PLAIN, wide).expect_err("refused");
    assert!(said.contains("16400 shared bytes"), "{said}");
}

/// The object with one thing changed: its class, what is left of the last tensor of the long
/// symbol, and the threads of its block, whose rows the shared memory has to be.
#[test]
fn an_object_that_is_not_the_norms_call_is_refused() {
    for (entry, from, to, why) in [
        (
            PLAIN,
            "rmsnormRMSNormKernel_object",
            "rmsnormQKRMSNormKernel_object",
            "its symbol has no",
        ),
        (
            FUSED,
            "_tensorptrbf16gme_0",
            "_tensorptrf32gme_0",
            "its symbol has no",
        ),
        (
            PLAIN,
            "block 128",
            "block 256",
            "16400 shared bytes, and a block of 256 threads with 8 rows_per_block takes 32800",
        ),
        (
            PLAIN,
            "block 128",
            "block 144",
            "16400 shared bytes, and a block of 144 threads",
        ),
    ] {
        let change = |manifest: &mut String, _: &mut String| {
            assert!(manifest.contains(from), "{from:?} stands in the manifest");
            *manifest = manifest.replace(from, to);
        };
        let said = read(entry, change).expect_err("refused");
        assert!(said.contains(why), "{from}: {said}");
    }
}

/// The spec of another compiler says nothing here.
#[test]
fn another_compilers_build_is_left_alone() {
    let manifest = at("manifests/fi_rmsnorm_bf16_v8.manifest");
    let mut e = code_object(manifest.as_bytes(), "").expect("a build");
    let before = e.clone();
    compiled(
        &mut e,
        manifest.as_bytes(),
        &at("specs/fi_rmsnorm_bf16_v8.json"),
    )
    .expect("nothing to read");
    assert_eq!(e, before);
}

/// FlashInfer's gated delta rule: each pointer has its format by the call, none is left, and what
/// the launch cannot say stands as constants.
#[test]
fn the_delta_rule_says_its_formats_and_its_heads_size() {
    let e = read(RULE_ENTRY, |_, _| {}).expect("read");
    let typed: Vec<_> = e
        .params
        .iter()
        .filter_map(|p| Some((p.name.as_str(), p.kind.strip_prefix("PtrTo(")?)))
        .collect();
    let want = [
        ("g_alpha.ptr", "f32)"),
        ("g_beta.ptr", "f32)"),
        ("g_state.ptr", "f32)"),
        ("g_init_state.ptr", "f32)"),
        ("g_state_indices.ptr", "i32)"),
        ("g_tensormaps.ptr", "i32)"),
        ("g_load_tensormaps.ptr", "i32)"),
        ("cu_seqlens.ptr", "i32)"),
    ];
    assert_eq!(typed, want);
    assert!(e.params.iter().all(|p| p.kind != UNTYPED), "{:?}", e.params);
    let consts = |shared| {
        [("D", 128), ("state_indices", 1), ("SHARED", shared)]
            .map(|(name, n)| (name.to_string(), n))
    };
    assert_eq!(e.consts, consts(185_728));
    // A build of half the shared memory whose spec still says the whole is refused at once.
    let manifest =
        at(&format!("manifests/{RULE_ENTRY}.manifest")).replace("shared 185728", "shared 92864");
    let said = code_object(
        manifest.as_bytes(),
        &at(&format!("structs/{RULE_ENTRY}.fields")),
    );
    assert!(said.is_err_and(|why| why.contains("a launch needs 185728")));
    // One that says the half everywhere has another number here than its contract: two of its
    // blocks could be on one processor.
    let half = read(RULE_ENTRY, |manifest, _| {
        *manifest = manifest.replace("185728", "92864")
    })
    .expect("read");
    assert_eq!(half.consts, consts(92_864));
}

#[test]
fn a_call_of_the_delta_rule_that_is_not_the_objects_is_refused() {
    let table = [
        (
            "\"kernel\": \"_FullyFusedDeltaRuleSm90\"",
            "\"kernel\": \"_FullyFusedDeltaRuleSm80\"",
            "its symbol has no `flashinfergdn_kernels",
        ),
        (
            "\"checkpoint_every_n_tokens\": 0",
            "\"checkpoint_every_n_tokens\": 64",
            "its call says `checkpoint_every_n_tokens` as 64",
        ),
        (
            "\"checkpoint_every_n_tokens\": 0,",
            "",
            "its call says no `checkpoint_every_n_tokens`",
        ),
        (
            "\"dtype\": \"bfloat16\"",
            "\"dtype\": \"float16\"",
            "`o` of its call",
        ),
        (
            "\"dtype\": \"float32\"",
            "\"dtype\": \"bfloat16\"",
            "`g_state` of its call",
        ),
        (
            "\"state_indices\":",
            "\"rows_of_states\":",
            "`state_indices` of its call, null,",
        ),
    ];
    for (from, to, why) in table {
        let said = refused(RULE_ENTRY, from, to);
        assert!(said.contains(why), "{from}: {said}");
    }
}

/// vLLM's kernel for the index's queries, in its two builds: the formats, and the heads that a
/// thread takes at once, which nothing but the rows of the call says.
#[test]
fn the_index_query_says_how_many_heads_it_takes_at_once() {
    for (entry, coarsen) in [
        ("v4_index_query_h64_d128_c1_f32", 1),
        ("v4_index_query_h64_d128_c4_f32", 4),
    ] {
        let e = read(entry, |_, _| {}).expect("read");
        let typed: Vec<_> = e
            .params
            .iter()
            .filter_map(|p| Some((p.name.as_str(), p.kind.strip_prefix("PtrTo(")?)))
            .collect();
        let want = [
            ("positions.ptr", "i64)"),
            ("q.ptr", "bf16)"),
            ("cos_sin_cache.ptr", "f32)"),
            ("weights.ptr", "f32)"),
            ("q_fp8.ptr", "fp8_e4m3)"),
            ("weights_out.ptr", "f32)"),
        ];
        assert_eq!(typed, want);
        assert!(e.params.iter().all(|p| p.kind != UNTYPED), "{:?}", e.params);
        let want = [
            ("num_heads", 64),
            ("head_dim", 128),
            ("rope_dim", 64),
            ("coarsen", coarsen),
        ];
        assert_eq!(e.consts, want.map(|(name, n)| (name.to_string(), n)));
    }
}

#[test]
fn a_call_of_the_index_query_that_is_not_the_objects_is_refused() {
    const ONE: &str = "v4_index_query_h64_d128_c1_f32";
    // The call with the rows of the other build, whose name this is not.
    let rows = |_: &mut String, spec: &mut String| {
        let mut all: Value = serde_json::from_str(spec).expect("a spec");
        for name in ["positions", "q", "weights", "q_fp8", "weights_out"] {
            all["kwargs"][name]["tensor"][0] = 512.into();
        }
        *spec = all.to_string();
    };
    let said = read(ONE, rows).expect_err("refused");
    let four = "its call is that of v4_index_query_h64_d128_c4_f32";
    assert!(said.contains(four), "{said}");
    // One size of one tensor, which another tensor has too, and one that the symbol alone has.
    for (name, at, n, why) in [
        ("weights", 1, 63, "`weights` of its call"),
        ("q_fp8", 2, 128, "`q_fp8` of its call"),
        ("cos_sin_cache", 1, 32, "its symbol has no"),
    ] {
        let size = |_: &mut String, spec: &mut String| {
            let mut all: Value = serde_json::from_str(spec).expect("a spec");
            all["kwargs"][name]["tensor"][at] = n.into();
            *spec = all.to_string();
        };
        let said = read(ONE, size).expect_err("refused");
        assert!(said.contains(why), "{name}: {said}");
    }
    let table = [
        (
            "\"dtype\": \"bfloat16\"",
            "\"dtype\": \"float16\"",
            "`q` of its call",
        ),
        // The kernel's own lines with one word changed.
        ("[\"rows\", 512, 1, 4]", "[\"rows\", 64, 1, 4]", four),
        (
            "[\"rows\", 512, 1, 4]",
            "[\"row\", 512, 1, 4]",
            "`coarsen` is chosen by",
        ),
        (
            "\"weights\": [\"f32\"",
            "\"weights\": [\"bf16\"",
            "`weights` of its call",
        ),
        (
            "\"weights_out\": [",
            "\"weights_all\": [",
            "`weights_all` of its call",
        ),
        (
            "\"head_dim\", \"rope_dim\", \"coarsen\"]",
            "\"head_dim\", \"rope_dims\", \"coarsen\"]",
            "the constant rope_dims",
        ),
        (
            "\"weights_head_scale\":",
            "\"weights_other_scale\":",
            "`weights_other_scale`, which none of its own lines reads",
        ),
    ];
    for (from, to, why) in table {
        let said = refused(ONE, from, to);
        assert!(said.contains(why), "{from}: {said}");
    }
}
