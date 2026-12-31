//! **The contract scaffold**: it writes the generated files of the kernel crates and checks a
//! contract without a GPU (the command `contract-scaffold`, `src/bin/contract_scaffold.rs`;
//! `README.md` has its verbs). [`launch_table`] is the table of launch digests.
//!
//! **The binary tables' facts, from the manifests**: what each build takes ([`BuildEntry`]), read
//! from its manifest and, for a struct passed by value, from the build's field table
//! (`structs/<entry>.fields`). [`sync`] writes them out as the tables of
//! `coral_plan_schema::binary` that contracts are checked against.
//!
//! Nothing is guessed. A parameter kind the table has no word for, a width that is not the compiled
//! object's own `abi` line, a byte of a struct that no field and no `pad` line covers, and a copy
//! under `own/` that is not its original are each an error that names the file. So is a build
//! constant that the table cannot hold, unless it stands in a list of names here, and anything said
//! twice. So is a struct that no line describes; one with the line `opaque NAME BYTES` is `Opaque`,
//! which no launch may give.
#![forbid(unsafe_code)]

mod asks;
mod band_tables;
pub mod calls;
pub mod check;
mod cute;
mod declared;
mod elements;
pub mod launch_table;
mod signature;
mod struct_elements;
pub mod sync;

use coral_driver_ffi::gpu::CollOp;
use coral_kernel_manifest::{parse_manifest, CodeForm, ConstLine, ManifestSpan, ParsedManifest};
use declared::{declarations, of_build, Declaration};
use std::path::{Path, PathBuf};

/// One parameter of a build, or one field of a struct among them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Param {
    /// Its name; a field's is its path, `params.rank`.
    pub name: String,
    /// Its `BinaryParamKind`, as Rust text.
    pub kind: String,
    /// Its bytes.
    pub bytes: u64,
    /// For a field: its struct's place among the parameters, and its first byte there.
    pub field: Option<(usize, u64)>,
    /// Whether the build reaches it with 32-bit offsets, so that nothing past 2 GiB from it is read
    /// or written right.
    pub range32: bool,
    /// What the build takes its value for a multiple of, a power of two; 1: nothing.
    pub multiple_of: u64,
}

/// A struct passed by value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Struct {
    /// Its place among the parameters.
    pub param: usize,
    /// Its name.
    pub name: String,
    /// Its bytes.
    pub bytes: u64,
    /// Each run `(at, bytes)` that no launch fills: the `pad` lines, a tensor map the build never
    /// reads, and what the backend gives ([`calls`]).
    pub gaps: Vec<(u64, u64)>,
}

/// One build.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildEntry {
    /// The manifest's entry.
    pub entry: String,
    /// Its `BinaryCall`, as Rust text.
    pub call: &'static str,
    /// Threads a block.
    pub block: [u32; 3],
    /// The build constants that say what it computes.
    pub consts: Vec<(String, u64)>,
    /// The ones that only set its speed.
    pub tune: Vec<(String, u64)>,
    /// The constants with a value that is no whole number, each with the manifest's own word: a
    /// contract answers for them.
    pub texts: Vec<(String, String)>,
    /// What the table has no field for, shown beside the build: the constants that are `null`, how
    /// the build waits (`pdl ..`), the sizes it divides (`Divides 128 cols`), and the multiple of a
    /// struct that has a field table.
    pub shown: Vec<String>,
    /// The parameters, a struct's fields in its place.
    pub params: Vec<Param>,
    /// The structs among them.
    pub structs: Vec<Struct>,
}

/// The build constants that only set the speed, by the family of the build: an entry's first
/// letters, and the names. A name of a family that no row has is asked of the contract. Where a
/// value could be wrong for the other constants of its build, [`RELATIONS`] refuses it.
const SPEED: [(&[&str], &[&str]); 13] = [
    (
        &["uattn_"],
        &[
            "BLOCK_M",
            "HEAD_SIZE_PADDED",
            "K_ALIGN",
            "TILE_SIZE",
            "V_ALIGN",
        ],
    ),
    (
        &["vua_decode_"],
        &["BLOCK_M", "HEAD_SIZE_PADDED", "K_ALIGN", "V_ALIGN"],
    ),
    (&["vua_reduce_"], &["HEAD_SIZE_PADDED"]),
    (
        &["pfx_fwd_"],
        &[
            "BLOCK_DMODEL_PADDED",
            "BLOCK_N",
            "BLOCK_SIZE",
            "CTX_SKIP_ALIGN",
            "num_unroll_cache",
            "num_unroll_request",
        ],
    ),
    (
        &["conv_rows_fwd_", "conv_rows_update_", "gdn_conv_upd_"],
        &["NP2_STATELEN"],
    ),
    (&["sgl_conv1d_"], &["NP2_SEQLEN", "NP2_STATELEN"]),
    (&["fla_gnorm_"], &["BLOCK_N"]),
    (
        &[
            "fmoe_ep_",
            "q36_bf16_",
            "q36_fp8_",
            "q36tp2_bf16_",
            "q36tp2_fp8_",
            "triton_fp8_block_fused_moe_",
        ],
        &["BLOCK_SIZE_K", "GROUP_SIZE_M", "SPLIT_K"],
    ),
    (
        &[
            "fla_gdn_",
            "gdn_chunk_o_",
            "gdn_kkt_",
            "gdn_post_conv_",
            "gdn_wy_",
            "sgl_gdn_rows_",
        ],
        &["BK"],
    ),
    (&["kv_write_"], &["x"]),
    (&["wvsplitk_"], &["WV_UNRL", "__HIP__MI3XX__"]),
    (
        &["v4_fp4_"],
        &["BLOCK_SHAPE_K", "BLOCK_SHAPE_N", "NUM_STAGES"],
    ),
    (&["vllm034_moe_mul_sum_"], &["BLOCK_K"]),
];

/// Whether constant `name` of `entry` only sets its speed.
fn tunes(entry: &str, name: &str) -> bool {
    SPEED
        .iter()
        .any(|(families, names)| names.contains(&name) && of_family(entry, families))
}

/// Whether `entry` is of one of these families.
fn of_family(entry: &str, families: &[&str]) -> bool {
    families.iter().any(|f| entry.starts_with(f))
}

/// What a build constant must be, given the others of its build.
#[derive(Clone, Copy, Debug)]
enum BuildRelation {
    /// 1.
    One,
    /// At least this constant.
    AtLeast(&'static str),
    /// At least this constant less 1.
    AtLeastLessOne(&'static str),
    /// The product of these two.
    Product(&'static str, &'static str),
    /// A divisor of this constant; of 0 every number is one.
    Divides(&'static str),
    /// A multiple of the first constant, where the second is not 0.
    MultipleWhere(&'static str, &'static str),
    /// Anything, where this flag is off.
    Without(&'static str),
}

/// A row of [`RELATIONS`]: the families, the constant, what it must be, and where the kernel's
/// source needs it.
type RelationRow = (
    &'static [&'static str],
    &'static str,
    BuildRelation,
    &'static str,
);

/// The relations inside one build without which the kernel computes something else: rows left out,
/// a head cut short, a value read from another place. No contract is asked for them, since they are
/// the build's own.
const RELATIONS: [RelationRow; 14] = [
    (
        &["uattn_", "vua_decode_"],
        "BLOCK_M",
        BuildRelation::Product("BLOCK_Q", "num_queries_per_kv"),
        "triton_unified_attention.py:476",
    ),
    (
        &["conv_rows_fwd_"],
        "BLOCK_M",
        BuildRelation::AtLeastLessOne("KERNEL_WIDTH"),
        "mamba/ops/causal_conv1d.py:269",
    ),
    (
        &["fla_gnorm_"],
        "BLOCK_N",
        BuildRelation::AtLeast("N"),
        "layernorm_guard.py:103",
    ),
    (
        &[
            "fmoe_ep_",
            "q36_bf16_",
            "q36_fp8_",
            "q36tp2_bf16_",
            "q36tp2_fp8_",
            "triton_fp8_block_fused_moe_",
        ],
        "BLOCK_SIZE_K",
        BuildRelation::Divides("group_k"),
        "fused_moe.py:540",
    ),
    (
        &["uattn_", "vua_decode_", "vua_reduce_"],
        "HEAD_SIZE_PADDED",
        BuildRelation::AtLeast("HEAD_SIZE"),
        "triton_unified_attention.py:477",
    ),
    (
        &["pfx_fwd_"],
        "BLOCK_DMODEL_PADDED",
        BuildRelation::AtLeast("BLOCK_DMODEL"),
        "prefix_prefill.py:216",
    ),
    // May be missing: the older sources of these kernels have neither.
    (
        &["uattn_", "vua_decode_"],
        "K_ALIGN",
        BuildRelation::One,
        "triton_unified_attention.py:421",
    ),
    (
        &["uattn_", "vua_decode_"],
        "V_ALIGN",
        BuildRelation::One,
        "triton_unified_attention.py:425",
    ),
    (
        &["conv_rows_fwd_"],
        "NP2_STATELEN",
        BuildRelation::AtLeastLessOne("KERNEL_WIDTH"),
        "mamba/ops/causal_conv1d.py:183",
    ),
    (
        &["conv_rows_update_", "gdn_conv_upd_", "sgl_conv1d_"],
        "NP2_STATELEN",
        BuildRelation::AtLeast("state_len"),
        "mamba/ops/causal_conv1d.py:770",
    ),
    (
        &["sgl_conv1d_"],
        "NP2_SEQLEN",
        BuildRelation::AtLeast("seqlen"),
        "causal_conv1d_triton.py:1127",
    ),
    (
        &["pfx_fwd_"],
        "CTX_SKIP_ALIGN",
        BuildRelation::MultipleWhere("PHYSICAL_BLOCK_SIZE", "SLIDING_WINDOW"),
        "prefix_prefill.py:258",
    ),
    (
        &["fla_gdn_", "gdn_post_conv_", "sgl_gdn_rows_"],
        "BK",
        BuildRelation::AtLeast("K"),
        "ops/fused_recurrent.py:81",
    ),
    // May be missing: one H100 build of an older source has no `x`.
    (
        &["kv_write_"],
        "x",
        BuildRelation::Without("USE_HEAD_MAJOR_LAYOUT"),
        "triton_reshape_and_cache_flash.py:77",
    ),
];

/// The constants `all` of `entry` are to one another what [`RELATIONS`] says. A build without one
/// of the two constants of a relation is refused; only a constant that stands for itself (it is 1,
/// or a flag is off) may be missing, as in older sources.
fn related(entry: &str, all: &[(String, u64)]) -> Result<(), String> {
    let of = |name: &str| {
        all.iter()
            .find(|c| c.0 == name)
            .map(|c| c.1)
            .ok_or(name.to_string())
    };
    for (_, name, relation, source) in RELATIONS.iter().filter(|r| of_family(entry, r.0)) {
        let alone = matches!(relation, BuildRelation::One | BuildRelation::Without(_));
        if alone && of(name).is_err() {
            continue;
        }
        let holds = of(name).and_then(|value| match *relation {
            BuildRelation::One => Ok(value == 1),
            BuildRelation::AtLeast(a) => Ok(value >= of(a)?),
            BuildRelation::AtLeastLessOne(a) => Ok(value >= of(a)?.saturating_sub(1)),
            BuildRelation::Product(a, b) => Ok(of(a)?.checked_mul(of(b)?) == Some(value)),
            BuildRelation::Divides(a) => Ok(value != 0 && of(a)?.is_multiple_of(value)),
            BuildRelation::MultipleWhere(a, on) => Ok(of(on)? == 0 || value.is_multiple_of(of(a)?)),
            BuildRelation::Without(flag) => Ok(of(flag)? == 0),
        });
        let must = format!("the constant {name} must be {relation:?} ({source})");
        match (holds, of(name)) {
            (Ok(true), _) => {}
            (Err(gone), _) => return Err(format!("{must}, and there is no {gone}")),
            (_, value) => return Err(format!("{must}, it is {}", value.unwrap_or_default())),
        }
    }
    Ok(())
}

/// The bytes of its shared memory that a launch uses: so many, and for a size that the launch gives
/// so many more an item, by the argument's name. A manifest says it in its line
/// `family shared-need`.
type SharedNeed = (u64, Option<(u64, String)>);

/// What a contract calls the most items of an argument that a build's shared memory holds.
const BOUNDS: [(&str, &str); 4] = [
    ("d", "WIDTH_MAX"),
    ("num_experts", "EXPERTS_MAX"),
    ("padded_num_experts", "EXPERTS_MAX"),
    ("params.b", "REQUESTS_MAX"),
];

/// Manifest `m`'s line `family shared-need <bytes> [<bytes an item> <argument>]`, if it has one.
/// The argument is a parameter that is a whole number.
fn need_said(m: &ParsedManifest, b: &[u8], params: &[Param]) -> Result<Option<SharedNeed>, String> {
    let lines = family(m, b, "shared-need")?;
    let words: Vec<&str> = match lines[..] {
        [] => return Ok(None),
        [line] => line.split_whitespace().collect(),
        _ => return Err("two `family shared-need` lines".into()),
    };
    let (fixed, item) = match words[..] {
        [fixed] => (number(fixed)?, None),
        [fixed, each, name] => (number(fixed)?, Some((number(each)?, name.to_string()))),
        _ => {
            return Err(format!(
                "cannot read `family shared-need {}`",
                words.join(" ")
            ))
        }
    };
    if let Some((each, name)) = &item {
        let whole = |p: &Param| {
            p.name == *name && p.field.is_none() && ["I32", "U32", "I64", "U64"].contains(&&*p.kind)
        };
        if *each == 0 || !params.iter().any(whole) {
            return Err(format!(
                "shared-need: {name} is no parameter that counts items of {each} bytes"
            ));
        }
    }
    Ok(Some((fixed, item)))
}

/// What the source of a kernel needs in a block of `threads` and `warps`, for those whose need
/// follows the block, and the most experts that its threads can take. A line of the manifest that
/// says something else is wrong, or its block is.
fn need_of_block(
    entry: &str,
    [threads, warps]: [u64; 2],
) -> Result<(Option<SharedNeed>, Option<u64>), String> {
    let of = |family: &[&str]| of_family(entry, family);
    Ok(if of(&["fi_rmsnorm_", "fi_fused_add_rmsnorm_"]) {
        // `sm90-fi-norm/src/fi_norm_nf.cu`: each warp writes one f32 (line 54), and one warp alone
        // adds them up, one a thread. The fused norm has its row there too, from the next multiple
        // of 16 bytes on (lines 110 and 140).
        if !(1..=32).contains(&warps) {
            return Err(format!(
                "a block of {warps} warps, and the kernel adds up 1 to 32"
            ));
        }
        let fused = (4 * warps.next_multiple_of(4), Some((4, "d".into())));
        (
            Some(if of(&["fi_rmsnorm_"]) {
                (4 * warps, None)
            } else {
                fused
            }),
            None,
        )
    } else if of(&["vllm034_moe_align_small_"]) {
        // `moe_align_sum_kernels.cu:265`: the experts' ends, then a row of counts for each thread
        // that counts and one more. 256 threads only fill; each other one takes one expert.
        let count = threads.saturating_sub(256);
        (
            Some((4, Some((4 * (count + 2), "num_experts".into())))),
            Some(count),
        )
    } else if of(&["vllm034_moe_align_", "vllm_moe_align_"]) {
        // `moe_align_sum_kernels.cu:144`: a count for each of `padded_num_experts`. The thread
        // after the last expert's writes the end of them all (line 206).
        (
            Some((0, Some((4, "padded_num_experts".into())))),
            Some(threads.saturating_sub(1)),
        )
    } else if of(&["flashmla_sched_meta"]) {
        // `get_decoding_sched_meta.cu:21`: five lists of one number a request, one of them with one
        // more. The count is a field of a struct, which no line can name yet.
        (Some((4, Some((20, "params.b".into())))), None)
    } else if of(&["flashmla_v4_sched_"]) {
        // The planner of the sparse attention, `get_decoding_sched_meta.cu:36`: four such lists.
        (Some((4, Some((16, "params.b".into())))), None)
    } else {
        (None, None)
    })
}

/// The sizes that the source of `entry` fixes and that no line of its manifest says, by the name
/// that a contract calls them. A contract has to say each, with its own number (`built(..)`), since
/// the kernel checks none of them.
///
/// # Errors
/// A symbol that does not say what the family's source has in it.
pub fn compiled_in(entry: &str, symbol: &str) -> Result<Vec<(String, u64)>, String> {
    let of = |family: &[&str]| of_family(entry, family);
    if of(&["v4_topk6_", "v4_table_topk6_"]) {
        // Six experts a row in both sources: `dsv4_topk.py:92`,
        // `topk_softplus_sqrt_kernels.cuh:171`. A warp of the second does a row (its line 92), so
        // its block of 128 threads four.
        let mut out = vec![("TOP_K".to_string(), 6)];
        if of(&["v4_table_topk6_"]) {
            out.push(("LANES".to_string(), 4));
        }
        return Ok(out);
    }
    if entry == "act8_mn_bf16_e4m3_g128_ue8m0" {
        // `per_token_group_quant.cu:196`: a thread of its 256 takes 16 numbers of bf16. The other
        // builds of that source have contracts that count by `block` themselves.
        return Ok(vec![("PER_BLOCK".to_string(), 16 * 256)]);
    }
    if of(&["v4_copies_mean_"]) {
        // `v4_copies_mean.cu`: three inputs, and three rows side by side in the result.
        return Ok(vec![("LAYERS".to_string(), 3)]);
    }
    if of(&["hc_tf32_"]) {
        return product_sizes(entry, symbol);
    }
    if of(&["mhc_", "hc_"]) {
        return hyper_sizes(entry);
    }
    if of(&["v4_index_plan_"]) {
        // `sm90_paged_mqa_logits.cuh:9`: room in shared memory for so many rows, which the kernel
        // fills by the row (lines 69 and 119); the entries of a part; the processors.
        return in_template(
            entry,
            symbol,
            "sm90_paged_mqa_logits_metadata",
            &["ROWS_MAX", "SPLIT", "SMS"],
        );
    }
    if of(&["v4_index_score_"]) {
        // `sm90_fp8_paged_mqa_logits.cuh:22`: the heads, their width, the entries of a page, and
        // behind four more the entries of a part.
        let all = ["", "HEADS", "WIDTH", "EACH", "", "", "", "", "SPLIT"];
        return in_template(entry, symbol, "sm90_fp8_paged_mqa_logits", &all);
    }
    if of(&["topk_cs"]) {
        // `cooperative_topk.cu`: the kernel's name has the blocks of its cluster, and its first
        // argument is how many numbers it writes for a row, whatever a launch asks for.
        let (_, rest) = symbol
            .split_once("cooperative_topk_cs")
            .ok_or(format!("{entry}: `{symbol}` is no such choice"))?;
        let blocks = rest
            .split_once('I')
            .ok_or(format!("{entry}: `{symbol}` has no cluster"))?
            .0;
        let mut all = in_template(
            entry,
            symbol,
            &format!("cooperative_topk_cs{blocks}"),
            &["TOP_K"],
        )?;
        all.push(("CLUSTER".into(), number(blocks)?));
        return Ok(all);
    }
    if of(&["topk_rows_"]) {
        // `persistent_topk.cuh:1081`: the fourth argument is the most numbers that a row's list has
        // room for.
        return in_template(
            entry,
            symbol,
            "FilteredTopKUnifiedKernel",
            &["", "", "", "TOP_K"],
        );
    }
    if entry == "flashmla_v4_prompt_four" {
        // `four_config.h`: the numbers of a head are an argument of its template. The 64 heads that
        // it is written for are four rows with 16 heads each (`four.cuh`, the mask and the two
        // copies).
        let mut all = in_template(entry, symbol, "KernelTemplate", &["WIDTH"])?;
        all.extend([("HEADS".to_string(), 16), ("ROWS_A_BLOCK".to_string(), 4)]);
        return Ok(all);
    }
    if of(&["v4_unpack_pages_"]) {
        // `v4_unpack_pages.cu`: room in shared memory for so many requests.
        return Ok(vec![("REQUESTS".to_string(), 64)]);
    }
    if of(&["v4_unpack_rows_", "v4_unpack_chosen_"]) {
        // `v4_unpack_rows.cu` and `v4_unpack_chosen.cu`: the rows that a block makes, and of a kept
        // row its codes, its bytes without the powers of two, and the bytes of those.
        let rows = if of(&["v4_unpack_rows_"]) { 16 } else { 32 };
        let all = [
            ("ROWS_A_BLOCK", rows),
            ("CODES", 448),
            ("ROW", 576),
            ("SCALES", 8),
        ];
        return Ok(all.map(|(name, n)| (name.to_string(), n)).to_vec());
    }
    if !of(&["flashmla_v4_sparse_"]) {
        return Ok(vec![]);
    }
    // `decode/sparse/config.h`: the heads are the template's second argument (line 15); a head has
    // 512 numbers in every model but `V32`, whose number is 0 (lines 23 and 24); a list is read in
    // whole blocks of 64 (line 33), past the end of a row that has fewer places.
    let heads = symbol
        .split_once("KernelTemplateIL9ModelType1ELi")
        .and_then(|(_, rest)| rest.split_once('E'));
    let (heads, _) = heads.ok_or(format!(
        "{entry}: `{symbol}` says no number of heads for `ModelType` 1"
    ))?;
    let all = [
        ("HEADS", number(heads)?),
        ("WIDTH", 512),
        ("LIST_BLOCK", 64),
    ];
    Ok(all.map(|(name, n)| (name.to_string(), n)).to_vec())
}

/// [`compiled_in`] of DeepGEMM's product for the hyper-connections
/// (`sm90_tf32_hc_prenorm_gemm.cuh`, `sm90_tf32_hc_prenorm_gemm_impl`): the first six numbers of
/// its template, `N`, `K`, the rows and the numbers of the copies in a block's tile, with the
/// numbers of the weights between them, and the parts that the width is cut into. The build's name
/// says the parts too, and has to say the same.
fn product_sizes(entry: &str, symbol: &str) -> Result<Vec<(String, u64)>, String> {
    let of = symbol
        .split_once("sm90_tf32_hc_prenorm_gemm_implI")
        .and_then(|(_, rest)| rest.split_once("EEEvj"));
    let (of, _) = of.ok_or(format!(
        "{entry}: `{symbol}` is not DeepGEMM's product of the hyper-connections"
    ))?;
    let all: Vec<u64> = of
        .split('E')
        .map(|n| number(n.trim_start_matches("Lj")))
        .collect::<Result<_, _>>()?;
    let [n, k, tile, _, part, splits, ..] = all[..] else {
        return Err(format!("{entry}: its template has {} numbers", all.len()));
    };
    if !entry.ends_with(&format!("_s{splits}")) {
        return Err(format!(
            "{entry}: its template cuts the width into {splits} parts"
        ));
    }
    let all = [
        ("N", n),
        ("K", k),
        ("TILE", tile),
        ("PART", part),
        ("SPLITS", splits),
    ];
    Ok(all.map(|(name, n)| (name.to_string(), n)).to_vec())
}

/// [`compiled_in`] of the hyper-connection kernels (`sm90-vllm034-mhc/src/inst/`), whose texts have
/// each size as a number. `mhc_fused` and `hc_prenorm` take so many of the weights' numbers a
/// block, `t6`; `mhc_pre_norm` adds up so many partial sums, `s8`, and balances the matrix in 20
/// rounds, the first of which stands in front of its loop. The names say the sizes, and a test
/// holds them against the texts.
fn hyper_sizes(entry: &str) -> Result<Vec<(String, u64)>, String> {
    let sized = |letter: char| {
        let mut all = entry
            .split('_')
            .filter_map(|w| w.strip_prefix(letter)?.parse::<u64>().ok());
        all.next()
            .ok_or(format!("{entry}: its name says no size `{letter}`"))
    };
    let mut out = vec![("COPIES", 4), ("WIDTH", sized('h')?)];
    if of_family(entry, &["mhc_fused_", "hc_prenorm_"]) {
        out.push(("TILE", sized('t')?));
    } else if of_family(entry, &["mhc_pre_norm_"]) {
        out.extend([("SPLITS", sized('s')?), ("ROUNDS", 20)]);
    } else if !of_family(entry, &["mhc_post_", "hc_head_"]) {
        return Err(format!("{entry}: no hyper-connection kernel has this name"));
    }
    Ok(out
        .into_iter()
        .map(|(name, n)| (name.to_string(), n))
        .collect())
}

/// The arguments of the template `kernel` in `symbol`, as the compiler writes them: whole numbers
/// `Lj32E` or `Li32E`, truths `Lb0E` and types of one letter. `names` says what each is called; one
/// without a name is left out, and those behind the last name are not read.
fn in_template(
    entry: &str,
    symbol: &str,
    kernel: &str,
    names: &[&str],
) -> Result<Vec<(String, u64)>, String> {
    let no = || format!("{entry}: `{symbol}` does not say {names:?} of `{kernel}`");
    let (_, mut rest) = symbol.split_once(&format!("{kernel}I")).ok_or_else(no)?;
    let mut out = vec![];
    for name in names {
        let value = match rest.strip_prefix('L') {
            Some(literal) => {
                let (value, behind) = literal.split_once('E').ok_or_else(no)?;
                rest = behind;
                value.get(1..).ok_or_else(no)?
            }
            None => {
                rest = rest.get(1..).ok_or_else(no)?;
                ""
            }
        };
        if !name.is_empty() {
            out.push((name.to_string(), number(value)?));
        }
    }
    Ok(out)
}

/// **The bounds that a build's shared memory and block set on a launch**, as constants that its
/// contract answers for. No contract sees the `shared` bytes, and a launch that writes a little
/// past them ends without an error and with right values, so no run shows it. What a launch needs
/// is what the manifest says (`said`), held against the block where the need follows it.
fn shared_memory(
    entry: &str,
    block: [u64; 2],
    shared: u64,
    said: Option<SharedNeed>,
) -> Result<Vec<(String, u64)>, String> {
    let (by_block, experts) = need_of_block(entry, block)?;
    // No line has a word for a count in a struct. The manifest of such a build says all that it
    // has, and the block how much of it an item takes.
    let whole = |line: &SharedNeed, block: &SharedNeed| {
        *line == (shared, None) && block.1.as_ref().is_some_and(|(_, name)| name.contains('.'))
    };
    if let (Some(line), Some(block)) = (&said, &by_block) {
        if line != block && !whole(line, block) {
            return Err(format!(
                "`family shared-need` says {line:?}, and its block makes it {block:?}"
            ));
        }
    }
    let mut out = vec![];
    if let Some((fixed, item)) = by_block.or(said) {
        let left = shared
            .checked_sub(fixed)
            .ok_or(format!("{shared} shared bytes, and a launch needs {fixed}"))?;
        if let Some((each, name)) = item {
            let bound = BOUNDS
                .iter()
                .find(|b| b.0 == name)
                .ok_or(format!("shared-need: no word for the most {name}"))?;
            out.push((bound.1.to_string(), left / each));
        }
    }
    // Each expert has a thread of its own: past them all, one would be left out and nothing would
    // say so.
    out.extend(experts.map(|n| ("EXPERT_THREADS".to_string(), n)));
    match out.iter().find(|c| c.1 == 0) {
        Some((name, _)) => Err(format!(
            "{shared} shared bytes in a block of {block:?} hold no launch: {name} is 0"
        )),
        None => Ok(out),
    }
}

/// What is shown of a Triton build whose manifest states no constant: each has some, its tile at
/// least, and a contract would be asked for none. No table takes it.
const SILENT: &str = "it states none of its build constants";

/// The build constants with a value that the table cannot hold, a number below 0, a fraction or a
/// word, each with what it is. A contract answers for them in the manifest's own word; a name that
/// is not here is refused.
const UNSAID: [(&str, &str); 19] = [
    (
        "ACTIVATION",
        "the function of the gate, by its name in the source",
    ),
    (
        "CHUNK_LOOKBACK",
        "below 0: no chunk bounds what a position sees",
    ),
    ("CHUNK_SIZE", "below 0: as CHUNK_LOOKBACK"),
    ("DOT_PRECISION", "how a dot product rounds"),
    (
        "FP8_MAX",
        "the range of a number format that only a build with USE_FP8 reads",
    ),
    ("FP8_MIN", "as FP8_MAX"),
    ("INPUT_DTYPE", "the number format of the input"),
    ("L2NORM_EPS", "what the norm adds under its root"),
    ("PAD_ID", "below 0: the number that stands for no place"),
    (
        "SOFTPLUS_THRESHOLD",
        "from where on softplus is its argument",
    ),
    ("compute_type", "the number format it computes in"),
    ("dot_dtype", "as compute_type, of a dot product"),
    ("dt_max", "the upper bound of a step size"),
    ("dt_min", "the lower bound of a step size"),
    (
        "eps",
        "what the norm adds under its root, or the least a group's largest number counts as",
    ),
    ("fp8_max", "the range of the codes that a build rounds to"),
    ("norm_beta", "a factor on the norm"),
    ("out_scale", "a factor on the output"),
    ("pad_slot_id", "below 0: the number that stands for no slot"),
];

/// The builds whose manifest takes a struct for a multiple of a number, where no file says which of
/// its fields that is of: the strides of a post-conv and the signals of the one-stage all-reduce.
/// The table shows it.
const LAID_MULTIPLES: [&str; 2] = ["car_1stage_bf16_w2", "gdn_mtp_post_conv_"];

/// The ones that are `null`: an argument, or a part of the kernel, that the build was compiled
/// without.
#[rustfmt::skip]
const LEFT_OUT: [&str; 56] = [
    "B", "IN_PRECISION", "Mean", "a_desc",
    "a_scale_ptr", "alibi_slopes_ptr", "b_bias_ptr", "b_desc",
    "b_scale_ptr", "bias_ptr", "bias_vl_ptr", "cache_seqlens_ptr",
    "cu_seqlens_ptr", "final_state_indices_ptr", "final_states_ptr", "g_states_buffer",
    "gk", "h0", "initstates_ptr", "input_ids_ptr",
    "is_padding_ptr", "k_scale", "k_scale_cache_ptr", "k_states_buffer",
    "mm_prefix_range_ptr", "num_accept_tokens_ptr", "num_accepted_tokens", "num_accepted_tokens_ptr",
    "num_valid_tokens_ptr", "per_seq_causal_ptr", "q_scale", "qq_bias_ptr",
    "query_start_loc_ptr", "rand_seed_ptr", "replayssm_beta", "replayssm_g",
    "replayssm_rawk", "replayssm_rawv", "retrieve_next_sibling_ptr", "retrieve_next_token_ptr",
    "retrieve_parent_token_ptr", "segm_expsum_ptr", "segm_max_ptr", "segm_output_ptr",
    "sink_ptr", "sorted_token_ids_ptr", "stride_ks_blk", "stride_ks_head",
    "stride_ks_slot", "stride_vs_blk", "stride_vs_head", "stride_vs_slot",
    "u_states_buffer", "v_scale", "v_scale_cache_ptr", "z_ptr",
];

/// Whether constant `name` may have the value `word`, which is no whole number: by its name and a
/// form that such a value has.
fn unsaid(name: &str, word: &str) -> bool {
    let number = word.parse::<u64>().is_err() && word.parse::<f64>().is_ok();
    let form = number || word.starts_with('"') || word == "bf16";
    if word == "null" {
        LEFT_OUT.contains(&name)
    } else {
        form && UNSAID.iter().any(|u| u.0 == name)
    }
}

/// The table's word for a manifest's parameter kind, and its bytes.
fn kind_of(word: &str) -> Option<(&'static str, u64)> {
    Some(match word {
        "ptr" | "buf" | "opt" => ("Ptr", 8),
        "null" | "unread" => ("NullPtr", 8),
        "i32" => ("I32", 4),
        "u32" => ("U32", 4),
        "i64" => ("I64", 8),
        "u64" => ("U64", 8),
        "f32" | "given32" => ("F32Bits", 4),
        "f64" => ("F64Bits", 8),
        "bool" | "u8" => ("Bool", 1),
        _ => return None,
    })
}

/// A tensor map's bytes.
const TENSOR_MAP: u64 = 128;

/// The bytes of `s` in `b`.
fn text(b: &[u8], s: ManifestSpan) -> Result<&str, String> {
    let part = b.get(s.start..s.end).ok_or("a span past the manifest")?;
    std::str::from_utf8(part).map_err(|_| "a span that is not UTF-8".to_string())
}

/// A whole number.
fn number(word: &str) -> Result<u64, String> {
    word.parse()
        .map_err(|_| format!("`{word}` is no whole number"))
}

/// What follows `key` in each family line that starts with it.
fn family<'a>(m: &ParsedManifest, b: &'a [u8], key: &str) -> Result<Vec<&'a str>, String> {
    let lines = m
        .family
        .iter()
        .map(|s| text(b, *s))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(lines
        .iter()
        .filter_map(|l| l.trim_start().strip_prefix(key))
        .filter(|r| r.starts_with(' '))
        .collect())
}

/// The one of `lines` whose first word is `name`, as words; `key` is what the lines are.
fn line_of<'a>(lines: &[&'a str], key: &str, name: &str) -> Result<Vec<&'a str>, String> {
    let mut all = lines
        .iter()
        .map(|l| l.split_whitespace().collect::<Vec<_>>())
        .filter(|w| w.first() == Some(&name));
    match (all.next(), all.next()) {
        (Some(line), None) => Ok(line),
        (None, _) => Err(format!("{name}: no `family {key}` line")),
        _ => Err(format!("{name}: two `family {key}` lines")),
    }
}

/// A size of a tensor map: a number, or 0 for one the launch says. That is a name of the manifest's
/// `family dims` line, or one rounded up, `mul(ceil(rows,4),4)`.
fn size(word: &str, dims: &[&str]) -> Result<u64, String> {
    if let Ok(n @ 1..) = word.parse() {
        return Ok(n);
    }
    let mut names = 0;
    for part in word.split(['(', ')', ',']).filter(|p| !p.is_empty()) {
        if dims.contains(&part) {
            names += 1;
        } else if !matches!(part, "mul" | "ceil") && part.parse::<u64>().is_err() {
            return Err(format!(
                "the size `{word}` is no number and no size of the launch"
            ));
        }
    }
    if names == 0 {
        Err(format!("the size `{word}` names no size of the launch"))
    } else {
        Ok(0)
    }
}

/// The kind of the tensor map `name`: `family tmap NAME ELEM dims D.. strides ..`, a size that is
/// no number being the launch's. A map inside a struct says where, `in STRUCT BYTE`: `place`.
/// Behind that stands how the kernel uses the map, `read` or `write`, or nothing.
fn tensor_map(
    m: &ParsedManifest,
    b: &[u8],
    name: &str,
    place: Option<(&str, &str)>,
) -> Result<String, String> {
    let map = line_of(&family(m, b, "tmap")?, "tmap", name)?;
    let dims = family(m, b, "dims")?;
    let dims: Vec<&str> = dims.iter().flat_map(|l| l.split_whitespace()).collect();
    let stated = match map.iter().position(|w| *w == "in").map(|i| &map[i + 1..]) {
        None => None,
        Some([of, at] | [of, at, "read" | "write"]) => Some((*of, *at)),
        Some(rest) => {
            let rest = rest.join(" ");
            return Err(format!("{name}: `in {rest}` is no struct, a byte of it, and then nothing, `read` or `write`"));
        }
    };
    if stated != place {
        return Err(format!(
            "{name}: its `family tmap` line says {stated:?}, the field table {place:?}"
        ));
    }
    let elem = match map.get(1) {
        Some(&"u8") => "U8",
        Some(&"bf16") => "Bf16",
        Some(&"f32") => "F32",
        Some(&"tf32") => "Tf32",
        other => {
            return Err(format!(
                "{name}: the table has no tensor map over {other:?}"
            ))
        }
    };
    let sizes = map
        .iter()
        .skip(3)
        .take_while(|w| **w != "strides")
        .map(|w| size(w, &dims));
    let sizes = sizes
        .collect::<Result<Vec<u64>, _>>()
        .map_err(|e| format!("{name}: {e}"))?;
    if map.get(2) != Some(&"dims") || sizes.is_empty() {
        return Err(format!("{name}: its `family tmap` line gives no sizes"));
    }
    Ok(format!(
        "TensorMap(m(BinaryTensorElem::{elem}, &{sizes:?}))"
    ))
}

/// The table's name for the field of parameter `param` that a field table calls `stated`.
fn field_name(param: &str, stated: &str) -> String {
    let path = stated.replace('[', ".").replace(']', "");
    let own = path
        .strip_prefix(param)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'));
    if own {
        path
    } else {
        format!("{param}.{path}")
    }
}

/// The fields and the gaps of struct `name` in a field table, in the struct's order.
type Laid = (Vec<Param>, Vec<(u64, u64)>);

/// Struct `name`, the parameter at `param`, as the lines of `fields` lay it out. A manifest gives a
/// number of 8 bytes by value as a struct too: one field of the parameter's own name is the
/// parameter itself, and one opaque line stands for the whole.
fn laid(
    m: &ParsedManifest,
    b: &[u8],
    fields: &str,
    (param, name, bytes): (usize, &str, u64),
) -> Result<Laid, String> {
    let (mut out, mut gaps, mut marked) = (vec![], vec![], vec![]);
    for line in fields.lines().filter(|l| !l.starts_with('#')) {
        match line.split_whitespace().collect::<Vec<_>>()[..] {
            ["pad", of, at, n] if of == name => gaps.push((number(at)?, number(n)?)),
            ["field", of, at, "tmap_unread", _] if of == name => {
                gaps.push((number(at)?, TENSOR_MAP))
            }
            // A pointer may say what its address is a multiple of and how wide its index is, both
            // or neither.
            ["field", of, at, kind, stated, ref marks @ ..]
                if of == name && (marks.is_empty() || (kind == "ptr" && marks.len() == 2)) =>
            {
                let path = field_name(name, stated);
                let (kind, bytes) = match (kind, kind_of(kind)) {
                    ("tmap", _) => (tensor_map(m, b, stated, Some((of, at)))?, TENSOR_MAP),
                    (_, Some((k, n))) => (k.to_string(), n),
                    _ => return Err(format!("{path}: the table has no kind `{kind}`")),
                };
                let (multiple_of, range32) = match marks {
                    [n, word @ ("index64" | "range32")] => (number(n)?, *word == "range32"),
                    [_, word] => {
                        return Err(format!("{path}: `{word}` is neither index64 nor range32"))
                    }
                    _ => (1, false),
                };
                if !multiple_of.is_power_of_two() {
                    return Err(format!(
                        "{path}: taken for a multiple of {multiple_of}, which is no power of two"
                    ));
                }
                if kind == "Ptr" {
                    marked.push((path.clone(), !marks.is_empty()));
                }
                let field = Some((param, number(at)?));
                out.push(Param {
                    name: path,
                    kind,
                    bytes,
                    field,
                    range32,
                    multiple_of,
                });
            }
            ["opaque", of, n] if of == name => {
                let (kind, bytes) = (format!("Opaque {{ bytes: {n}, align: None }}"), number(n)?);
                out.push(Param {
                    name: name.to_string(),
                    kind,
                    bytes,
                    field: Some((param, 0)),
                    range32: false,
                    multiple_of: 1,
                });
            }
            ["pad" | "field" | "opaque", of, ..] if of == name => {
                return Err(format!("{name}: cannot read `{line}`"))
            }
            _ => {}
        }
    }
    if out.is_empty() && gaps.is_empty() {
        return Err(format!(
            "{name}: a struct of {bytes} bytes, and its field table has no line of it"
        ));
    }
    if let (Some((path, _)), true) = (marked.iter().find(|m| !m.1), marked.iter().any(|m| m.1)) {
        return Err(format!(
            "{path}: a pointer without its multiple and its index, where others of the struct have them"
        ));
    }
    out.sort_by_key(|p| p.field);
    gaps.sort_unstable();
    let mut runs: Vec<(u64, u64)> = out
        .iter()
        .filter_map(|p| Some((p.field?.1, p.bytes)))
        .chain(gaps.clone())
        .collect();
    runs.sort_unstable();
    let mut end = 0;
    for (at, n) in runs {
        if at != end {
            return Err(format!(
                "{name}: its lines cover bytes up to {end}, the next one starts at {at}"
            ));
        }
        end = at + n;
    }
    if end != bytes {
        return Err(format!(
            "{name}: its lines cover {end} bytes, the object takes {bytes}"
        ));
    }
    if let [whole] = &mut out[..] {
        whole.field = whole.field.filter(|_| whole.name != name);
    }
    Ok((out, gaps))
}

/// **A code object's build**, from its manifest `b` and the text of its field table (empty: it has
/// none).
///
/// # Errors
/// What the manifest or the field table says that the table cannot, that they do not agree on, or
/// that breaks a relation inside the build.
pub fn code_object(b: &[u8], fields: &str) -> Result<BuildEntry, String> {
    let mut e = stated(b, fields)?;
    let m = parse_manifest(b).map_err(|e| format!("does not parse: {e:?}"))?;
    if let CodeForm::Kernel(k) = m.code {
        let (said, block) = (
            need_said(&m, b, &e.params)?,
            [k.block.x.into(), k.block.y.into()],
        );
        e.consts
            .extend(shared_memory(&e.entry, block, k.shared.into(), said)?);
        e.consts.extend(compiled_in(&e.entry, text(b, k.symbol)?)?);
    }
    related(
        &e.entry,
        &e.consts.iter().chain(&e.tune).cloned().collect::<Vec<_>>(),
    )?;
    Ok(e)
}

/// What a manifest and its field table state, before the constants are held to one another: a copy
/// under `own/` states none.
fn stated(b: &[u8], fields: &str) -> Result<BuildEntry, String> {
    let m = parse_manifest(b).map_err(|e| format!("does not parse: {e:?}"))?;
    let CodeForm::Kernel(k) = m.code else {
        return Err("not a kernel binary".into());
    };
    let entry = text(b, m.entry)?.to_string();
    // A parameter's name and kind, and for a `blob` its bytes: in its own line, or in the family's.
    let mut stated: Vec<[&str; 3]> = vec![];
    for p in &m.params {
        stated.push([text(b, p.name)?, text(b, p.kind)?, ""]);
    }
    let by_family = family(&m, b, "param")?;
    if !stated.is_empty() && !by_family.is_empty() {
        return Err(
            "`param` lines and `family param` lines: the parameters are stated twice".into(),
        );
    }
    if stated.is_empty() {
        for line in by_family {
            let mut words = line.split_whitespace();
            stated.push([(); 3].map(|()| words.next().unwrap_or_default()));
        }
    }
    // `family range32 NAME ..`: the pointers among its `family param` lines whose index has 32
    // bits. A plain line says it itself.
    let short: Vec<&str> = family(&m, b, "range32")?
        .iter()
        .flat_map(|l| l.split_whitespace())
        .collect();
    if let Some(name) = short
        .iter()
        .find(|n| !m.params.is_empty() || !stated.iter().any(|p| p[0] == **n && p[1] == "buf"))
    {
        return Err(format!(
            "{name}: `family range32` names it, and no `family param` line has a pointer of this name"
        ));
    }
    if stated.len() != m.abis.len() {
        return Err(format!(
            "{} parameters stated, the object takes {}",
            stated.len(),
            m.abis.len()
        ));
    }
    for line in fields
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
    {
        let words: Vec<&str> = line.split_whitespace().collect();
        let of = words
            .get(1)
            .filter(|_| matches!(words[0], "field" | "pad" | "opaque"));
        if !stated.iter().any(|p| of == Some(&p[0])) {
            return Err(format!(
                "the field table's line `{line}` is of no parameter"
            ));
        }
    }
    let (mut params, mut structs, mut end) = (vec![], vec![], 0);
    let (mut shown, mut texts) = (vec![], vec![]);
    for (i, ([name, word, size], abi)) in stated.iter().zip(&m.abis).enumerate() {
        if abi.offset < end {
            return Err(format!(
                "{name}: starts at byte {}, inside the parameter before it",
                abi.offset
            ));
        }
        end = abi.offset + abi.size;
        let blob = if *word == "blob" {
            *size
        } else {
            word.strip_prefix('b').unwrap_or_default()
        };
        let blob = blob.parse::<u64>().ok();
        let (kind, bytes) = match (kind_of(word), blob, *word) {
            (Some((kind, n)), _, _) => (kind.to_string(), n),
            (_, _, "tmap") => (tensor_map(&m, b, name, None)?, TENSOR_MAP),
            (_, Some(n), _) => (String::new(), n),
            _ => return Err(format!("{name}: the table has no kind `{word}`")),
        };
        if bytes != abi.size {
            return Err(format!(
                "{name}: `{word}` is {bytes} bytes, the object takes {}",
                abi.size
            ));
        }
        let range32 = match m
            .params
            .get(i)
            .and_then(|p| p.hint)
            .map(|h| text(b, h))
            .transpose()?
        {
            None => short.contains(name),
            Some("range32") if kind == "Ptr" => true,
            Some(hint) => {
                return Err(format!(
                    "{name}: the table has no word for the hint `{hint}` on `{word}`"
                ))
            }
        };
        let multiple_of = m.params.get(i).map_or(1, |p| p.divisibility);
        if !multiple_of.is_power_of_two() {
            return Err(format!(
                "{name}: taken for a multiple of {multiple_of}, which is no power of two"
            ));
        }
        // The encoder takes a base address that is a multiple of 16, of any map: the server asks
        // it, and the table has no question of it.
        let multiple_of = match (*word, multiple_of) {
            ("tmap", 16) => 1,
            ("tmap", n) => {
                return Err(format!(
                    "{name}: a tensor map, taken for a multiple of {n}: its base's is 16"
                ))
            }
            _ => multiple_of,
        };
        if blob.is_none() {
            if fields
                .lines()
                .any(|l| !l.starts_with('#') && l.split_whitespace().nth(1) == Some(*name))
            {
                return Err(format!(
                    "{name}: `{word}`, and the field table has a line of it"
                ));
            }
            params.push(Param {
                name: name.to_string(),
                kind,
                bytes,
                field: None,
                range32,
                multiple_of,
            });
            continue;
        }
        let (mut fields, gaps) = laid(&m, b, fields, (i, name, bytes))?;
        // The field table may say it of a pointer.
        let said = multiple_of == 1 || fields.iter().any(|f| f.multiple_of >= multiple_of);
        match &mut fields[..] {
            [whole] if whole.field.is_none() => whole.multiple_of = multiple_of,
            _ if said => {}
            _ if of_family(&entry, &LAID_MULTIPLES) => {
                shown.push(format!("{name} is taken for a multiple of {multiple_of}"))
            }
            _ => {
                return Err(format!(
                    "{name}: a struct with fields, taken for a multiple of {multiple_of}: of which field?"
                ));
            }
        }
        if fields.iter().all(|f| f.field.is_some()) {
            structs.push(Struct {
                param: i,
                name: name.to_string(),
                bytes,
                gaps,
            });
        }
        params.extend(fields);
    }
    for line in family(&m, b, "tmap")? {
        let name = line.split_whitespace().next().unwrap_or_default();
        let of = |p: &&Param| {
            p.name == name
                || p.name
                    .strip_suffix(name)
                    .is_some_and(|before| before.ends_with('.'))
        };
        if !params
            .iter()
            .filter(of)
            .any(|p| p.kind.starts_with("TensorMap"))
        {
            return Err(format!(
                "{name}: a `family tmap` line of no parameter that is a tensor map"
            ));
        }
    }
    let twice = |names: Vec<&str>| {
        (1..names.len())
            .find(|&i| names[..i].contains(&names[i]))
            .map(|i| names[i].to_string())
    };
    if let Some(name) = twice(params.iter().map(|p: &Param| p.name.as_str()).collect()) {
        return Err(format!("{name}: two parameters or fields have this name"));
    }
    if let Some(name) = twice(
        m.consts
            .iter()
            .map(|c| text(b, c.name))
            .collect::<Result<_, _>>()?,
    ) {
        return Err(format!("{name}: two constants have this name"));
    }
    let (mut consts, mut tune) = (vec![], vec![]);
    // A tensor map's box is as deep as the step over K, and the launch makes the map: there the
    // step is no matter of speed alone.
    let boxed = |name: &str| {
        let on = |c: &ConstLine| {
            Ok::<_, String>(text(b, c.name)?.starts_with("USE_TMA_") && text(b, c.value)? == "true")
        };
        Ok::<_, String>(
            name == "BLOCK_SIZE_K"
                && m.consts
                    .iter()
                    .map(on)
                    .collect::<Result<Vec<_>, _>>()?
                    .contains(&true),
        )
    };
    for c in &m.consts {
        let name = text(b, c.name)?;
        // A whole number is always asked for, whatever its name; only what is none is looked up.
        let word = text(b, c.value)?;
        let value = match (word, word.parse::<u64>()) {
            ("true", _) => 1,
            ("false", _) => 0,
            (_, Ok(n)) if n.to_string() == word => n,
            _ if unsaid(name, word) => {
                if word == "null" {
                    shown.push(format!("{name} null"));
                } else {
                    texts.push((name.to_string(), word.to_string()));
                }
                continue;
            }
            _ => {
                return Err(format!(
                    "the constant {name}: the table has no word for `{word}`, and the generator does not name it"
                ))
            }
        };
        if tunes(&entry, name) && !boxed(name)? {
            &mut tune
        } else {
            &mut consts
        }
        .push((name.to_string(), value));
    }
    let triton = m
        .provenance
        .iter()
        .map(|p| text(b, *p))
        .collect::<Result<Vec<_>, _>>()?;
    if m.consts.is_empty()
        && triton
            .iter()
            .any(|p| p.trim_start().starts_with("compiler triton "))
    {
        shown.push(SILENT.into());
    }
    if let Some(pdl) = m.optional.pdl {
        shown.push(format!("pdl {}", text(b, pdl)?));
    }
    shown.extend(
        family(&m, b, "rel")?
            .iter()
            .map(|l| l.trim().to_string())
            .filter(|l| l.starts_with("Divides ")),
    );
    Ok(BuildEntry {
        entry,
        call: "Code",
        block: [k.block.x, k.block.y, k.block.z],
        consts,
        tune,
        texts,
        shown,
        params,
        structs,
    })
}

/// A library call's build: its parameters are the call's own, the same for every entry.
fn library(
    entry: &str,
    call: &'static str,
    consts: Vec<(String, u64)>,
    params: &[(&str, &str)],
) -> Result<BuildEntry, String> {
    let param = |(name, word): &(&str, &str)| {
        let (kind, bytes) =
            kind_of(word).ok_or(format!("{name}: the table has no kind `{word}`"))?;
        Ok(Param {
            name: name.to_string(),
            kind: kind.to_string(),
            bytes,
            field: None,
            range32: false,
            multiple_of: 1,
        })
    };
    let params = params.iter().map(param).collect::<Result<_, String>>()?;
    Ok(BuildEntry {
        entry: entry.to_string(),
        call,
        block: [1, 1, 1],
        consts,
        tune: vec![],
        texts: vec![],
        shown: vec![],
        params,
        structs: vec![],
    })
}

/// What a matmul library takes the operands' addresses and its workspace's for multiples of; no
/// manifest says it.
///
/// By the SHA-256 of the library's file, for a name like `libcublasLt.so.13` is many files.
/// cuBLASLt's are measured on that one: `kernels/h100/kernels/cublaslt/README.md`, "Addresses". Of
/// hipBLASLt none is measured, so the table asks for none.
///
/// # Errors
/// Another file: nobody has looked at it.
fn addresses(library: &str, sha256: &str) -> Result<(u64, u64), String> {
    match sha256 {
        // cuBLASLt 13.2.0.9.
        "5cd9d979d72807f61cd22a5583659a3a0e7988a50e9b051416c46d1d8be31cc8" => Ok((16, 256)),
        // The hipBLASLt of the MI210's products.
        "8c4e3458e04d5cc14c7ddcb80200d70422c4647f25e410799928b9bc8e265ec7" => Ok((1, 1)),
        _ => Err(format!(
            "{library} {sha256}: nobody has said how this file wants its addresses aligned"
        )),
    }
}

/// A library product's `K` and `N`, and what it does that a plain one does not, as constants that
/// its contract has to answer. The plain one is `d[rows x n] = x[rows x k] weight[n x k]^T`, bf16
/// in and out, each matrix's rows one after another: it has none. `K` is always what a row of `x`
/// has and `N` what a row of `d` has. Elements lie `.._ROW` apart from one row to the next and
/// `.._STEP` from one product of a batch to the next.
///
/// # Errors
/// A line that does not read, or a form that no constant here says.
fn product(m: &ParsedManifest, b: &[u8]) -> Result<Vec<(String, u64)>, String> {
    let read = [
        "lt-algo",
        "lt-workspace-max",
        "lt-op",
        "lt-matrix",
        "lt-batch",
    ];
    for line in &m.family {
        let head = text(b, *line)?
            .split_whitespace()
            .next()
            .unwrap_or_default();
        if !read.contains(&head) {
            return Err(format!("`family {head}`: a line that no rule here reads"));
        }
    }
    let sides = family(m, b, "lt-matrix")?;
    let one = |key: &str| -> Result<Vec<u64>, String> {
        let [line] = family(m, b, key)?[..] else {
            return Err(format!("not one `family {key}` line"));
        };
        line.split_whitespace().map(number).collect()
    };
    // Its number format, its two sizes as the library has them, column by column, and how far apart
    // its columns are.
    let side = |name: &str| -> Result<[u64; 4], String> {
        let [_, kind, rows, columns, apart, grows] = line_of(&sides, "lt-matrix", name)?[..] else {
            return Err(format!("cannot read the `family lt-matrix {name}` line"));
        };
        // The weight has its two sizes; the other three have a column a row of the launch, so their
        // count stands as 0.
        if (grows, columns == "0")
            != (if name == "a" {
                ("fixed", false)
            } else {
                ("cols", true)
            })
        {
            return Err(format!(
                "the `family lt-matrix {name}` line: {columns} columns, `{grows}`"
            ));
        }
        Ok([
            number(kind)?,
            number(rows)?,
            number(columns)?,
            number(apart)?,
        ])
    };
    let ([a, x], [c, d]) = ([side("a")?, side("b")?], [side("c")?, side("d")?]);
    // The vendors' own codes: bf16 is 14 and f32 is 0 in both. cuBLASLt says a transposed matrix by
    // 0 and 1, hipBLASLt by 111 and 112.
    let bits = match (a[0], x[0], c == d, d[0]) {
        (14, 14, true, 14) => None,
        (14, 14, true, 0) => Some(32),
        _ => return Err(
            "a product of other number formats than bf16 to bf16 or f32, or whose C is not its D"
                .into(),
        ),
    };
    let (op, batch) = (one("lt-op")?, one("lt-batch")?);
    let (transposed, added) = match op[..] {
        [68, 0, 1, 0, added] | [2, 0, 112, 111, added] => (true, added),
        [68, 0, 0, 0, added] | [2, 0, 111, 111, added] => (false, added),
        _ => {
            return Err(format!(
                "`family lt-op` {op:?}: no word for what it computes"
            ))
        }
    };
    let (k, n) = (x[1], d[1]);
    if [a[1], a[2]] != (if transposed { [k, n] } else { [n, k] }) {
        return Err(format!(
            "a weight of {} x {}, where the product is of {n} x {k}",
            a[1], a[2]
        ));
    }
    let [count, strides @ ..] = &batch[..] else {
        return Err("an empty `family lt-batch` line".into());
    };
    let mut out: Vec<(&str, u64)> = vec![("K", k), ("N", n)];
    out.extend(bits.map(|n| ("D_BITS", n)));
    let apart = [
        ("W_ROW", a[3], a[1]),
        ("X_ROW", x[3], k),
        ("D_ROW", d[3], n),
    ];
    out.extend(apart.iter().filter(|p| p.1 != p.2).map(|p| (p.0, p.1)));
    out.extend((!transposed).then_some(("WEIGHT_TRANSPOSED", 0)));
    out.extend((added != 0).then_some(("ADDS_TO_OUT", added)));
    match (count, strides) {
        (1, [0, 0, 0, 0]) => {}
        (_, [a, x, c, d]) if c == d => {
            out.extend([
                ("BATCH", *count),
                ("W_STEP", *a),
                ("X_STEP", *x),
                ("D_STEP", *d),
            ]);
        }
        _ => return Err(format!("`family lt-batch` {batch:?}: no word for it")),
    }
    Ok(out
        .into_iter()
        .map(|(name, v)| (name.to_string(), v))
        .collect())
}

/// **A library matmul's build**: its row range `ROWS_LO < rows <= ROWS_HI`, its workspace, the
/// weight's sizes, and what it does that a plain product does not.
///
/// # Errors
/// What its manifest does not say.
pub fn matmul(b: &[u8]) -> Result<BuildEntry, String> {
    let m = parse_manifest(b).map_err(|e| format!("does not parse: {e:?}"))?;
    let rows = text(
        b,
        m.optional
            .rows
            .ok_or("a library matmul without a `rows` line")?,
    )?;
    let [lo, hi] = rows.split_whitespace().collect::<Vec<_>>()[..] else {
        return Err("a `rows` line of two numbers".into());
    };
    let space = family(&m, b, "lt-workspace-max")?;
    let [space] = space[..] else {
        return Err("not one `family lt-workspace-max` line".into());
    };
    let consts = [
        ("ROWS_LO", lo),
        ("ROWS_HI", hi),
        ("WORKSPACE_MAX", space.trim()),
    ];
    let mut consts = consts
        .iter()
        .map(|(name, v)| Ok((name.to_string(), number(v)?)))
        .collect::<Result<Vec<_>, String>>()?;
    consts.extend(product(&m, b)?);
    let params = [
        ("weight", "ptr"),
        ("x", "ptr"),
        ("d", "ptr"),
        ("rows", "i32"),
        ("workspace", "ptr"),
        ("workspace_bytes", "i64"),
    ];
    let vendor = text(
        b,
        m.optional
            .vendor_lib
            .ok_or("a library matmul without a `vendor-lib` line")?,
    )?;
    let (operand, space) = addresses(vendor, text(b, m.code_sha256)?)?;
    let mut e = library(text(b, m.entry)?, "MatmulLib", consts, &params)?;
    // A build without a workspace takes a null pointer for it.
    let has_space = e
        .consts
        .iter()
        .any(|(name, v)| name == "WORKSPACE_MAX" && *v > 0);
    for p in &mut e.params {
        p.multiple_of = match p.name.as_str() {
            "weight" | "x" | "d" => operand,
            "workspace" if has_space => space,
            _ => 1,
        };
    }
    Ok(e)
}

/// The collectives' `BinaryCall`s. Each barrier is from what NCCL and RCCL document of the call in
/// the same words.
///
/// "Reduces data arrays of length count in sendbuff using op operation, and leaves identical copies
/// of result on each recvbuff": a rank's result has every rank's data in it, so none ends before
/// all began.
const ALL_REDUCE: &str = "Collective(BinaryCollective { code: 0, barrier: Full })";
/// "Each device gathers sendcount values from other GPUs into recvbuff, receiving data from rank i
/// at offset i*sendcount": as the reduce.
const ALL_GATHER: &str = "Collective(BinaryCollective { code: 1, barrier: Full })";
/// "Reduces data in sendbuff using op operation and leaves reduced result scattered over the
/// devices so that recvbuff on rank i will contain the i-th block of the result": as the reduce.
const REDUCE_SCATTER: &str = "Collective(BinaryCollective { code: 3, barrier: Full })";
/// "Copies count values from sendbuff on root to recvbuff on all devices": the root waits for no
/// rank's data.
const BROADCAST: &str = "Collective(BinaryCollective { code: 2, barrier: OneWay })";

/// **A collective's build**, by the call that its manifest says.
///
/// # Errors
/// As [`launch_table::manifest_call`], and a collective that the table has no call of.
pub fn collective(b: &[u8]) -> Result<BuildEntry, String> {
    let (call, _, _) = launch_table::manifest_call(b)?;
    let m = parse_manifest(b).map_err(|e| format!("does not parse: {e:?}"))?;
    let entry = text(b, m.entry)?;
    let one = [("buffer", "ptr"), ("count", "i64")];
    let two = [("send", "ptr"), ("recv", "ptr"), ("count", "i64")];
    match call {
        CollOp::AllReduceSum => library(entry, ALL_REDUCE, vec![], &one),
        CollOp::AllGather => library(entry, ALL_GATHER, vec![], &two),
        CollOp::ReduceScatterSum => library(entry, REDUCE_SCATTER, vec![], &two),
        CollOp::Broadcast { .. } => library(entry, BROADCAST, vec![], &one),
        _ => Err(format!(
            "{call:?}: the table has no call of this collective"
        )),
    }
}

/// The builds of a device, each table sorted by entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tables {
    /// The code objects.
    pub code: Vec<BuildEntry>,
    /// The library matmuls.
    pub matmul: Vec<BuildEntry>,
    /// The collectives.
    pub coll: Vec<BuildEntry>,
}

/// The name a manifest is filed under.
fn stem(path: &Path) -> &str {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
}

/// The file's text; none where there is no such file.
fn read(path: &Path) -> Result<Option<String>, String> {
    match std::fs::read_to_string(path) {
        Ok(t) => Ok(Some(t)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// The entry of one manifest, with every error under the file's name.
fn entry_at(
    path: &Path,
    of: impl Fn(&[u8]) -> Result<BuildEntry, String>,
) -> Result<BuildEntry, String> {
    let named = |e: String| format!("{}: {e}", path.display());
    let e = of(&std::fs::read(path).map_err(|e| named(e.to_string()))?).map_err(named)?;
    if e.entry != stem(path) {
        return Err(named(format!("its entry is {}", e.entry)));
    }
    Ok(e)
}

/// **The code objects under `set`** (a directory with `manifests/`, and `structs/` for builds that
/// take one): those `keep` takes, their pointers typed by what `declared` says of them too. A
/// family binder's copy under `set/own/**` must take what its original in `manifests/` takes, of
/// the same object.
///
/// # Errors
/// A manifest that does not read, by its path; a copy without an original or that differs from it.
fn code_objects(
    set: &Path,
    keep: &dyn Fn(&str) -> bool,
    declared: &[Declaration],
) -> Result<Vec<BuildEntry>, String> {
    let manifests = set.join("manifests");
    let mut out = vec![];
    for path in crate::launch_table::manifests(&manifests, false)?
        .iter()
        .filter(|p| keep(stem(p)))
    {
        let fields =
            read(&set.join("structs").join(format!("{}.fields", stem(path))))?.unwrap_or_default();
        let spec = read(&set.join("specs").join(format!("{}.json", stem(path))))?;
        let elements = read(&set.join("structs").join(format!("{}.elements", stem(path))))?;
        out.push(entry_at(path, |b| {
            let mut e = code_object(b, &fields)?;
            spec.as_deref()
                .map_or(Ok(()), |spec| cute::compiled(&mut e, b, spec))?;
            let pointers = e
                .params
                .iter()
                .filter(|p| p.kind == elements::UNTYPED && p.field.is_none());
            let pointers: Vec<&str> = pointers.map(|p| p.name.as_str()).collect();
            let declared = of_build(declared, set, &e.entry, b, &pointers);
            struct_elements::in_structs(&mut e, elements.as_deref())?;
            elements::typed(&mut e, b, spec.as_deref(), &declared)?;
            // What stands in the text of this very build: a twin of the same source may be built
            // for other sizes.
            for (name, n) in declared
                .iter()
                .filter(|d| d.is_of(set, &e.entry))
                .flat_map(|d| &d.built)
            {
                if e.consts.iter().chain(&e.tune).any(|c| c.0 == *name) {
                    return Err(format!(
                        "{name}: a constant of the manifest, and a `built` line of the family too"
                    ));
                }
                e.consts.push((name.clone(), *n));
            }
            Ok(e)
        })?);
    }
    let own = set.join("own");
    let copies = if own.is_dir() {
        crate::launch_table::manifests(&own, true)?
    } else {
        vec![]
    };
    for path in copies.iter().filter(|p| keep(stem(p))) {
        let original = manifests.join(format!("{}.manifest", stem(path)));
        let fields =
            read(&set.join("structs").join(format!("{}.fields", stem(path))))?.unwrap_or_default();
        let bytes = |p: &Path| {
            std::fs::read(p).map_err(|e| format!("{}: a copy whose original: {e}", path.display()))
        };
        let (a, b) = (bytes(path)?, bytes(&original)?);
        if !is_copy(&a, &b, &fields).map_err(|e| format!("{}: {e}", path.display()))? {
            return Err(format!(
                "{}: differs from {} in digest, block or parameters",
                path.display(),
                original.display()
            ));
        }
    }
    Ok(out)
}

/// Whether manifest `a` is a copy of `b`, whose field table is `fields`: the same entry, code,
/// block and parameters. A copy states no build constants, and it says `null` of a pointer that its
/// family's launches never pass, where the object takes one.
fn is_copy(a: &[u8], b: &[u8], fields: &str) -> Result<bool, String> {
    let structs = (!fields.is_empty()).then_some(fields.as_bytes());
    let digest = |b: &[u8]| crate::launch_table::code_object_row_of(b, structs).map(|r| r.digest);
    let (x, y) = (stated(a, fields)?, stated(b, fields)?);
    let kind = |p: &Param, q: &Param| p.kind == q.kind || (p.kind == "NullPtr" && q.kind == "Ptr");
    let param = |(p, q): (&Param, &Param)| p.name == q.name && kind(p, q);
    let params = x.params.len() == y.params.len() && x.params.iter().zip(&y.params).all(param);
    Ok(digest(a)? == digest(b)? && (x.entry, x.block) == (y.entry, y.block) && params)
}

/// The declarations of both devices, `kernels` being the `kernels/` of one: a kernel of one may be
/// built from a source of the other.
fn of_all_devices(kernels: &Path) -> Result<Vec<Declaration>, String> {
    let of = |device: &str| {
        let dir = Path::new(device).join("kernels");
        if kernels.ends_with(&dir) {
            kernels.to_path_buf()
        } else {
            kernels.join("../..").join(dir)
        }
    };
    declarations(&[&of("mi210"), &of("h100")])
}

/// The calls that `set`, a directory as [`code_objects`] takes it, lists in its `calls.txt` and
/// that `keep` takes; none without that file.
fn calls_of(
    set: &Path,
    keep: &dyn Fn(&str) -> bool,
    declared: &[Declaration],
) -> Result<Vec<BuildEntry>, String> {
    let path = set.join("calls.txt");
    let named = |e: String| format!("{}: {e}", path.display());
    let Some(text) = read(&path)? else {
        return Ok(vec![]);
    };
    let list = calls::listed(&text).map_err(named)?;
    let calls: Vec<&calls::ListedCall> = list.calls.iter().filter(|c| keep(&c.entry)).collect();
    let launched = |e: &str| calls.iter().any(|c| c.launches.iter().any(|l| l == e));
    let code = code_objects(set, &launched, declared)?;
    calls
        .iter()
        .map(|c| calls::built(c, &list.given, &code).map_err(named))
        .collect()
}

/// The library calls under `dir` that `keep` takes.
fn calls(
    dir: &Path,
    keep: &dyn Fn(&str) -> bool,
    of: fn(&[u8]) -> Result<BuildEntry, String>,
) -> Result<Vec<BuildEntry>, String> {
    let files: Vec<PathBuf> = crate::launch_table::manifests(dir, false)?;
    files
        .iter()
        .filter(|p| keep(stem(p)))
        .map(|p| entry_at(p, of))
        .collect()
}

/// **The MI210's builds**, all of them; `kernels` is its crate's `kernels/`.
///
/// # Errors
/// A manifest that does not read, by its path; a copy without an original or that differs from it;
/// two witnesses that do not agree on a pointer.
pub fn mi210(kernels: &Path) -> Result<Tables, String> {
    let declared = of_all_devices(kernels)?;
    Ok(Tables {
        code: code_objects(&kernels.join("gfx90a"), &|_| true, &declared)?,
        matmul: calls(&kernels.join("hipblaslt/manifests"), &|_| true, matmul)?,
        coll: calls(&kernels.join("rccl/manifests"), &|_| true, collective)?,
    })
}

/// **The H100's builds named in `builds`**, manifests' entries and calls of a `calls.txt`, one a
/// line (`#` starts a comment); `kernels` is its directory's `kernels/`.
///
/// # Errors
/// As [`mi210`], and a name that no manifest has.
pub fn h100(kernels: &Path, builds: &str) -> Result<Tables, String> {
    let named: Vec<&str> = builds
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    let keep = |e: &str| named.contains(&e);
    let declared = of_all_devices(kernels)?;
    let mut t = Tables {
        matmul: calls(&kernels.join("cublaslt/manifests"), &keep, matmul)?,
        coll: calls(&kernels.join("nccl/manifests"), &keep, collective)?,
        ..Tables::default()
    };
    for d in std::fs::read_dir(kernels).map_err(|e| format!("{}: {e}", kernels.display()))? {
        let set = d.map_err(|e| format!("{}: {e}", kernels.display()))?.path();
        if set.join("manifests").is_dir() && !matches!(stem(&set), "cublaslt" | "nccl") {
            t.code.extend(code_objects(&set, &keep, &declared)?);
            t.coll.extend(calls_of(&set, &keep, &declared)?);
        }
    }
    t.code.sort_by(|a, b| a.entry.cmp(&b.entry));
    t.coll.sort_by(|a, b| a.entry.cmp(&b.entry));
    let found = |e: &&&str| {
        [&t.code, &t.matmul, &t.coll]
            .iter()
            .any(|l| l.iter().any(|x| x.entry == **e))
    };
    if let Some(e) = named.iter().find(|e| !found(e)) {
        return Err(format!(
            "{e}: named in the list of builds, and no manifest is of it"
        ));
    }
    if let Some(w) = t.code.windows(2).find(|w| w[0].entry == w[1].entry) {
        return Err(format!("{}: two manifests are of it", w[0].entry));
    }
    Ok(t)
}

#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
mod written;
