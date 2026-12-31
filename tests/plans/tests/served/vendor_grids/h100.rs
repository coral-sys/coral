//! **The blocks of a launch on an H100**, by the formula of whoever wrote the kernel, in the form
//! of [`super::mi210`]: from the numbers that the launch itself is told, each held to the step's,
//! and from those that the build was compiled for. A kernel without a rule here is refused.
//! FlashAttention-3 chooses by the number of requests and has its rules one file up.
//!
//! A launch over a list that the host or an earlier launch writes has less than a rule: it has the
//! list's own length, and that this is long enough is asked by the contract's facts at every step
//! (`conv_fwd`, the products of the experts in their order).
use super::mi210::{compiled, given, named, up, Size};
use super::{constant_of, Binary, LaunchData};

/// The numbers of 2 bytes that the sum over the experts takes at once (`moe_sum`: 16 bytes).
const AT_ONCE: i64 = 8;

/// The threads that vLLM's rounding to 8 bits has for a group of 128 numbers where it reads them
/// into registers (`per_token_group_quant.cu`, `REG_THREADS_PER_GROUP`).
const OF_A_GROUP: i64 = 8;
/// The processors of an H100, for which DeepGEMM's products are compiled (`kNumSMs` of
/// `sm90_fp8_gemm_1d2d.cuh`; `kernels/sm90-fp8-linear/README.md`): each has a block, whatever the
/// rows.
pub const PROCESSORS: i64 = 132;

/// The rows that a warp of 32 threads takes in the choice among `experts` by numbers of `bytes`
/// bytes: a thread loads 16 bytes at once, and more than once only where the warp has too few
/// threads for a row (`TopkConstants`).
pub fn rows_of_a_warp(experts: i64, bytes: i64) -> i64 {
    let at_once = 16 / bytes;
    let of_a_thread = (experts / (at_once * 32)).max(1) * at_once;
    32 / (experts / of_a_thread)
}

/// **The blocks that `build` takes for a step of `size`.**
///
/// # Errors
/// A launch told of other requests or rows than the step's, a list that is shorter than its rows,
/// and a kernel without a rule.
pub fn blocks(build: &Binary, launch: &LaunchData, size: Size) -> Result<Vec<i64>, String> {
    let (
        entry,
        Size {
            requests,
            items,
            written,
            room,
            ..
        },
    ) = (build.entry, size);
    let told = |name: &str| given(build, launch, name);
    let is = |name: &str, right: i64| -> Result<i64, String> {
        let told = told(name)?;
        if told == right {
            Ok(told)
        } else {
            Err(format!(
                "{entry}: told of {name} {told}, in a step of {size:?}"
            ))
        }
    };
    // A number that each row has as often as another.
    let of_rows = |name: &str, n: i64| {
        if n > 0 && n % items == 0 {
            Ok(n)
        } else {
            Err(format!(
                "{entry}: {name} {n} is no multiple of the rows, in a step of {size:?}"
            ))
        }
    };
    let over = |name: &str| of_rows(name, told(name)?);
    let threads = i64::try_from(build.block[0]).map_err(|e| e.to_string())?;
    let first = launch
        .grid
        .first()
        .map(constant_of)
        .transpose()?
        .unwrap_or_default();
    Ok(match entry {
        // Programs of our own, a block a row; and vLLM's row write, `(n, cdiv(..))` with one block
        // for all heads, for latents `dim3 grid(num_tokens)` (`concat_and_cache_mla`).
        "embed_gather_bf16" | "rope_rows_gather_bf16" | "head_rows_bf16" | "sample_bf16" => {
            vec![is("rows", items)?]
        }
        e if e.starts_with("gdn_row_compact_") || e.starts_with("moe_pick9_") => {
            vec![is("rows", items)?]
        }
        // DeepSeek's choices of a row (`moe_pick8_live.cu`: `r = blockIdx.x`, and a block at
        // `r >= rows` does nothing).
        e if e.starts_with("moe_pick8_") => vec![is("rows", items)?],
        // Our sum, norm and rounding in one (`add_rmsnorm_fp8.cu`: `m = blockIdx.x`, a row a block,
        // and none looks whether its row is there). It is told of no rows but by where the scales
        // go, `g * step_g + m * step_m`: the rows of a group beside each other, filled up to 4, or
        // the groups of a row.
        e if e.starts_with("add_rmsnorm_fp8_") => {
            if told("step_m")? == 1 {
                is("step_g", up(items, 4) * 4)?;
            } else {
                is("step_g", 1)?;
                is("step_m", compiled(build, "CORAL_HIDDEN")? / 128)?;
            }
            vec![items]
        }
        e if e.starts_with("vllm_kv_write_flash_") => vec![items],
        // DeepSeek's latent: its norm, the turn by position and the store in one, ours
        // (`latent_in.cu`: `r = blockIdx.x`). It is told of no rows.
        "ds_latent_in" | "ds_latent_in_apart" => vec![items],
        // One block that chooses and orders the entries of the whole step (`chosen_order.cu`).
        "chosen_order_e64_k6_s2" => {
            is("rows", items)?;
            vec![1]
        }
        // DeepSeek-V2-Lite's long prompts, ours (`latent_sides.cu`: block 0 writes the lists of the
        // requests, each other one 256 places; `latent_gather.cu` and `latent_keys.cu`:
        // `t = blockIdx.x`, a place a block). The last two are told of no places: the first one was
        // told how many it deals out, and the product between them how many it wrote.
        e if e.starts_with("latent_sides_") => {
            let room = told("room")?;
            if room < items || room % threads != 0 {
                return Err(format!("{e}: {room} places, in a step of {size:?}"));
            }
            is("requests", requests)?;
            vec![1 + room / threads]
        }
        e if e.starts_with("latent_gather_") => {
            vec![room.ok_or_else(|| format!("{e}: nobody dealt out its places"))?]
        }
        e if e.starts_with("latent_keys_") => {
            vec![written
                .filter(|w| Some(*w) == room)
                .ok_or_else(|| format!("{e}: other places than were dealt out"))?]
        }
        "feed_word" => vec![up(is("rows", items)?, threads)],
        // The part of each GPU of the vocabulary of each row: as many as it is told, for a build
        // named after two takes four.
        e if e.starts_with("logits_permute_") => vec![is("rows", items)?, told("world")?],
        // FlashInfer: `rmsnorm.py`, `cdiv(M, rows_per_block)`; `delta_rule_sm90.py`, a block for
        // each head of each run, of which our launch tells one more.
        e if e.starts_with("fi_cute_") => vec![up(items, compiled(build, "rows_per_block")?)],
        e if e.starts_with("fi_gdn_prefill_") => {
            vec![(is("num_seqs", requests + 1)? - 1) * told("num_v_heads")?]
        }
        // vLLM's recurrent layers: `layernorm_guard.py`, `causal_conv1d.py`, `fused_gdn_*.py`; and
        // the program that brings a state.
        e if e.starts_with("fla_gnorm_") => {
            vec![up(over("M")?, compiled(build, "ROWS_PER_BLOCK")?)]
        }
        // `fused_gdn_gated_norm.py`: the rows, then the heads.
        e if e.starts_with("gdn_gated_norm_") => {
            vec![
                up(is("M", items)?, compiled(build, "ROWS_PER_BLOCK")?),
                named(e, "hv")?,
            ]
        }
        // vLLM's rounding to 8 bits: `reg_num_blocks = ceil(num_groups / (REG_BLOCK_THREADS /
        // REG_THREADS_PER_GROUP))`.
        e if e.starts_with("act8_") => vec![up(over("num_groups")?, threads / OF_A_GROUP)],
        // DeepGEMM's product, and FlashInfer's of it with the two factors exchanged, which has its
        // rows in a struct and is not asked for them here.
        e if e.starts_with("dg1d2d_") => {
            is("shape_m", items)?;
            vec![PROCESSORS]
        }
        e if e.starts_with("dgswab_") => vec![PROCESSORS],
        e if e.starts_with("gdn_conv_fwd_") => {
            let rows = compiled(build, "BLOCK_M")?;
            // A block for each `BLOCK_M` rows of a request, the last one perhaps in part.
            if first < (items + (rows - 1) * requests) / rows {
                return Err(format!(
                    "{e}: a list of {first} blocks, in a step of {size:?}"
                ));
            }
            vec![
                first,
                up(compiled(build, "dim")?, compiled(build, "BLOCK_N")?),
            ]
        }
        e if e.starts_with("gdn_conv_upd_") => {
            vec![
                is("batch", requests)?,
                up(compiled(build, "dim")?, compiled(build, "BLOCK_N")?),
            ]
        }
        e if e.starts_with("gdn_packed_") => {
            vec![
                up(compiled(build, "V")?, compiled(build, "BV")?),
                requests * compiled(build, "HV")?,
            ]
        }
        e if e.starts_with("gdn_post_conv_") => {
            vec![
                up(is("L", items)?, compiled(build, "BLOCK_T")?),
                compiled(build, "H")? + compiled(build, "HV")?,
            ]
        }
        // vLLM's step over draft tokens, a cluster of `split` blocks for each head of each request
        // (`fused_gdn_decode_kernel.cu`: `(requests, HV, SplitV)`).
        e if e.starts_with("gdn_mtp_post_conv_") => vec![requests, told("HV")?, named(e, "split")?],
        // Two of our own beside it: a block for each tap of the state after each row and of the old
        // one (`conv_guess_states.hip`), and one that writes the tables of all requests
        // (`gdn_guess_tables.hip`).
        e if e.starts_with("conv_guess_states_") => {
            vec![
                is("n", requests)?,
                compiled(build, "CORAL_STEP")? + 1,
                compiled(build, "CORAL_TAPS")?,
            ]
        }
        e if e.starts_with("gdn_guess_tables_") => {
            is("n", requests)?;
            vec![1]
        }
        e if e.starts_with("state_unit_init_") => {
            vec![is("n", requests)?, compiled(build, "CORAL_SPLIT")?]
        }
        // The turn of queries and keys: a block for each head of each row. The gate after the
        // attention: `cdiv(hidden, BLOCK)` for each row.
        e if e.starts_with("qknr_rope_gate_") => {
            vec![
                items,
                compiled(build, "num_q_heads")? + compiled(build, "num_kv_heads")?,
            ]
        }
        e if e.starts_with("sigmoid_gate_mul_") => {
            vec![items, up(told("hidden")?, compiled(build, "BLOCK")?)]
        }
        // PyTorch's `Grid1D`, or two kernels in one launch.
        e if e.starts_with("ind_") => {
            let two = build.params.iter().any(|p| p.name == "xnumel_0");
            let names = if two {
                &["xnumel_0", "xnumel_1"][..]
            } else {
                &["xnumel"]
            };
            let by = compiled(build, "XBLOCK")?;
            vec![names
                .iter()
                .map(|name| Ok(up(over(name)?, by)))
                .sum::<Result<i64, String>>()?]
        }
        // vLLM's experts. The choice of a row's experts, warp by warp (`topk_softmax_kernels.cu`).
        e if e.starts_with("vllm034_topk_softmax_") => {
            let bytes = match e {
                e if e.contains("_bf16_") => 2,
                e if e.contains("_f32_") => 4,
                e => return Err(format!("{e}: numbers of a format that no rule here knows")),
            };
            let warps = i64::try_from(build.block[1]).map_err(|e| e.to_string())?;
            vec![up(
                up(
                    is("num_rows", items)?,
                    rows_of_a_warp(named(e, "e")?, bytes),
                ),
                warps,
            )]
        }
        // `moe_align_sum_kernels.cu`: one block counts and one fills; `(1, cdiv(numel, 256))`; the
        // sum.
        e if e.starts_with("vllm034_moe_align_") => vec![2],
        // `experts_two.cu`: 132 blocks take the pieces in turn.
        e if e.starts_with("experts_up_fp8_") || e.starts_with("experts_down_fp8_") => vec![132],
        "vllm034_moe_sort_i32" => vec![1, up(over("numel")?, threads)],
        e if e.starts_with("vllm034_moe_sum_") => {
            vec![up(
                is("num_tokens", items)? * (told("d")? / AT_ONCE),
                threads,
            )]
        }
        // A block for each row of its input, which the product before it wrote
        // (`activation_kernels.cu`); after no product over experts, each row of the step.
        e if e.starts_with("vllm034_silu_and_mul_") => vec![written.unwrap_or(items)],
        // `fused_silu_mul_block_quant.cu`, for few: a block for each of its input's rows and each
        // group of 128 numbers of what it writes.
        "vllm034_silu_mul_fp8_bf16_g128_few" => {
            vec![written.unwrap_or(items), told("hidden_size")? / 128]
        }
        // For many: 8 numbers a thread, `ceil(num_tokens * num_groups * (128 / 8) / 256)`; its rows
        // are those that the product before it wrote.
        e if e.starts_with("vllm034_silu_mul_fp8_") => {
            vec![up(
                is("num_tokens", written.unwrap_or(items))? * told("num_groups")? * (128 / AT_ONCE),
                threads,
            )]
        }
        // `fused_moe.py`: `grid = (cdiv(EM, block_m) * cdiv(N, block_n),)`, over the list of `EM`
        // places; without an order each row's experts one by one, `(M * cdiv(N, block_n),)`.
        // DeepSeek's products are other builds of it, and `moe_gated_up_` is the same loop with the
        // activation in it (`fused_moe_gated.py`).
        e if [
            "q36_bf16_",
            "q36_fp8_",
            "q36tp2_bf16_",
            "fmoe_ep_bf16_",
            "moe_gated_up_",
        ]
        .iter()
        .any(|of| e.starts_with(of)) =>
        {
            let wide = up(told("N")?, compiled(build, "BLOCK_SIZE_N")?);
            // Over the places that the unit's first launch dealt out it takes each, however many
            // rows the step has (`latent_rows_long`: 40,960 at every step size).
            let of = room.map_or_else(
                || over("num_valid_tokens"),
                |room| is("num_valid_tokens", room),
            )?;
            if compiled(build, "naive_block_assignment")? == 1 {
                vec![of * wide]
            } else {
                let places = told("EM")?;
                if places < of {
                    return Err(format!(
                        "{e}: a list of {places} places for {of}, in a step of {size:?}"
                    ));
                }
                vec![up(places, compiled(build, "BLOCK_SIZE_M")?) * wide]
            }
        }
        // `triton_unified_attention.py`: `q.shape[0] // BLOCK_Q + num_seqs` tiles, by the heads of
        // the keys and the parts; `reduce_segments[(q.shape[0], num_query_heads)]`.
        e if e.starts_with("vua_decode_") => {
            let tiles = items / compiled(build, "BLOCK_Q")? + is("num_seqs", requests)?;
            vec![
                tiles,
                named(e, "qh")? / named(e, "g")?,
                compiled(build, "NUM_SEGMENTS_PER_SEQ")?,
            ]
        }
        e if e.starts_with("vua_reduce_") => vec![items, named(e, "qh")?],
        _ => return super::deepseek4::blocks(build, launch, size),
    })
}
