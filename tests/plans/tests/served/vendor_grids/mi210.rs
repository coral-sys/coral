//! **The blocks of a launch on an MI210**, by the formula of whoever wrote the kernel: vLLM's
//! launch lines, which stand beside the kernel's text in `std/kernels/mi210/kernels/gfx90a/src`,
//! PyTorch's for the kernels that its compiler makes, and for a program of our own one block a row.
//! A kernel that has no rule here is refused, so a new one brings its own.
use super::{constant_of, ArgData, Binary, LaunchData};
use coral_plan_ir::data::{ContractData, VarData};

/// The size of a step: its requests, and the rows or picks that a contract is over.
#[derive(Clone, Copy, Debug)]
pub struct Size {
    pub requests: i64,
    pub items: i64,
    /// The rows that the last product over experts before the launch wrote, in the same contract;
    /// `None` without one.
    pub written: Option<i64>,
    /// The most rows that vLLM's split pair has, where a launch before it in the same contract
    /// parted the rows of the step between the pair and another kernel; `None` where they all are
    /// the pair's.
    pub few: Option<i64>,
    /// The places of the keys that DeepSeek-V2-Lite multiplies out of its latents, where a launch
    /// before it in the same contract dealt them out (`latent_sides`); `None` without one.
    pub room: Option<i64>,
}

/// The most items of `c`, with the parameters of its plan at their largest, `most`.
pub fn items_of(c: &ContractData, most: &[i64]) -> Result<i64, String> {
    let linear = &c.items.linear;
    if !c.items.words.is_empty() || !linear.stride_terms.is_empty() {
        return Err("a number of items that hangs on a word".into());
    }
    linear
        .terms
        .iter()
        .try_fold(linear.constant, |sum, (n, of)| match of {
            VarData::Param(p) => {
                let at = usize::try_from(p.0)
                    .ok()
                    .and_then(|p| most.get(p))
                    .ok_or("no such parameter")?;
                Ok(sum + n * at)
            }
            _ => Err("a number of items over an item".into()),
        })
}

/// The number after `mark` in the entry's name: `qh32` has 32 after `qh`.
pub fn named(entry: &str, mark: &str) -> Result<i64, String> {
    let part = entry
        .split('_')
        .find_map(|p| p.strip_prefix(mark).and_then(|n| n.parse().ok()));
    part.ok_or_else(|| format!("{entry}: no {mark} in its name"))
}

/// The constant `name` that the build was compiled for.
pub fn compiled(build: &Binary, name: &str) -> Result<i64, String> {
    let of = build.consts.iter().chain(build.tune).find(|c| c.0 == name);
    of.and_then(|c| i64::try_from(c.1).ok())
        .ok_or_else(|| format!("{}: not compiled for a {name}", build.entry))
}

/// The number that `launch` gives the parameter `name`.
pub fn given(build: &Binary, launch: &LaunchData, name: &str) -> Result<i64, String> {
    match build
        .params
        .iter()
        .position(|p| p.name == name)
        .and_then(|i| launch.args.get(i))
    {
        Some(ArgData::Scalar { value, .. }) => constant_of(value),
        _ => Err(format!("{}: no number {name}", build.entry)),
    }
}

pub fn up(n: i64, by: i64) -> i64 {
    (n + by - 1) / by
}

/// **The blocks that `build` takes for a step of `size`.**
///
/// # Errors
/// A launch told of other requests or rows than the step's, and a kernel without a rule.
pub fn blocks(build: &Binary, launch: &LaunchData, size: Size) -> Result<Vec<i64>, String> {
    let (
        entry,
        Size {
            requests,
            items,
            few,
            ..
        },
    ) = (build.entry, size);
    let items = few.filter(|_| entry.starts_with("vua_")).unwrap_or(items);
    let is = |name: &str, right: &[i64]| -> Result<i64, String> {
        let told = given(build, launch, name)?;
        if right.contains(&told) {
            Ok(told)
        } else {
            Err(format!(
                "{entry}: told of {name} {told}, in a step of {size:?}"
            ))
        }
    };
    // `triton_unified_attention.py`: `total_num_q_blocks = q.shape[0] // BLOCK_Q + num_seqs`, by
    // the heads of the keys, and by the parts where the keys of a request are cut.
    let tiles =
        || Ok::<_, String>(items / compiled(build, "BLOCK_Q")? + is("num_seqs", &[requests])?);
    Ok(match entry {
        e if e.starts_with("uattn_") => vec![tiles()?, named(e, "kvh")?],
        // One block more where vLLM's number is even, for the card's sake (the kernel crate's
        // `contracts/paged/attention.rs`): a block over the need ends at once.
        e if e.starts_with("vua_decode_") => {
            let own = tiles()?;
            vec![
                own + (own + 1) % 2,
                named(e, "qh")? / named(e, "g")?,
                compiled(build, "NUM_SEGMENTS_PER_SEQ")?,
            ]
        }
        // `reduce_segments[(q.shape[0], num_query_heads)]`.
        e if e.starts_with("vua_reduce_") => vec![items, named(e, "qh")?],
        // `prefix_prefill.py`: `(batch, head, cdiv(max_input_len, BLOCK_M))`. The longest request
        // is all rows only where it is alone.
        e if e.starts_with("pfx_fwd_") && requests == 1 => {
            vec![1, named(e, "qh")?, up(items, compiled(build, "BLOCK_M")?)]
        }
        // `triton_reshape_and_cache_flash.py`: `(slot_mapping.shape[0], cdiv(n, TILE_SIZE))`, `n` a
        // row's numbers.
        e if e.starts_with("kv_write_") => {
            let numbers = compiled(build, "num_heads")? * compiled(build, "head_size")?;
            vec![items, up(numbers, compiled(build, "TILE_SIZE")?)]
        }
        // PyTorch's `Grid1D`, or two kernels in one launch, `SequentialComboKernelGrid`:
        // `cdiv(xnumel, XBLOCK)` of each. A kernel over rows is told of them, one over numbers of a
        // multiple.
        e if e.starts_with("ind_") => {
            let mut all = 0;
            let two = build.params.iter().any(|p| p.name == "xnumel_0");
            for name in if two {
                &["xnumel_0", "xnumel_1"][..]
            } else {
                &["xnumel"]
            } {
                let over = given(build, launch, name)?;
                if over <= 0 || over % items != 0 {
                    return Err(format!("{e}: told of {name} {over}, no multiple of the rows, in a step of {size:?}"));
                }
                all += up(over, compiled(build, "XBLOCK")?);
            }
            vec![all]
        }
        // vLLM's product of a few rows has its blocks by the processors, whatever the rows: the
        // build is chosen by them.
        e if e.starts_with("wvsplitk_") => vec![104],
        // This project's own for few rows: a group for so many outputs and one range of the inputs,
        // whatever the rows; then the ranges added, as many numbers a group as its build says.
        e if e.starts_with("few_rows_by_input_") => {
            is("rows", &[items])?;
            vec![
                given(build, launch, "M")? / compiled(build, "OUTPUTS")?
                    * given(build, launch, "parts")?,
            ]
        }
        "ranges_added" => vec![up(
            is("rows", &[items])? * given(build, launch, "M")?,
            compiled(build, "BLOCK")?,
        )],
        // The two halves of the vocabulary of each row.
        e if e.starts_with("logits_permute_") => vec![items, 2],
        // A program of our own that one thread runs, told of the requests.
        "starts_parted" => is("requests", &[requests]).map(|_| vec![1])?,
        // A program of our own with a thread for each page that it may list of a request.
        "last_pages" => is("requests", &[requests]).and_then(|_| {
            let threads = i64::try_from(build.block[0]).map_err(|e| e.to_string())?;
            Ok(vec![requests, up(given(build, launch, "row")?, threads)])
        })?,
        // One block of threads, and one that lays rows, a block a row.
        "prompts_parted" => is("requests", &[requests]).map(|_| vec![1])?,
        "rows_laid" => is("rows", &[items]).map(|_| vec![items])?,
        // `fmha_batch_prefill_kernel.hpp`, `GridSize`: the heads, the requests, and the blocks of
        // the longest one, of 128 rows. The host knows no request's rows, so each has the blocks of
        // a step of its own.
        e if e.starts_with("ck_paged_") => vec![
            given(build, launch, "heads")?,
            requests,
            up(items, named(e, "m")?),
        ],
        // Programs of our own, a block a row.
        "embed_gather_bf16"
        | "embed_gather_scaled_bf16_g3"
        | "embed_rows_bf16"
        | "rmsnorm_bf16"
        | "rope_rows_gather_bf16"
        | "sample_bf16"
        | "scale_rows_bf16_g3"
        | "vllm_gelu_tanh_mul_bf16_v8" => vec![items],
        e => {
            return Err(format!(
                "{e}: no rule here says how many blocks it takes in a step of {size:?}"
            ))
        }
    })
}
