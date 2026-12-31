//! **The blocks of the kernels that DeepSeek-V4 brought to an H100**, in the form of
//! [`super::h100`], which asks here for a kernel that it has no rule for. Each rule is the grid
//! that the kernel's own text or its folder's README names, under `std/kernels/h100/kernels`, never
//! the line of our contract. For the two sums of kept rows the number told is the pool's and is
//! held to nothing: their count stands in a word of the step.
use super::h100::PROCESSORS;
use super::mi210::{compiled, given, named, up, Size};
use super::{constant_of, Binary, LaunchData};

/// The heads that a block of FlashMLA's join takes (`combine.cu`:
/// `[batch_size*s_q, 1, h_q/BLOCK_SIZE_M]`, built for 8, a warp each).
const JOIN_HEADS: i64 = 8;
/// The heads that a block of vLLM's turn of the short query takes, the row that is key and value
/// counted as one more (`sm90-v4-attention/README.md`: `ceil(rows x 65 / 8)`). The heads are the 64
/// that it fills the query up to, and not the GPU's own that it is told.
const TURN_HEADS: i64 = 8;
/// The rows of one request that share a block of V4's attention for prompts (`v4_four_places.cu`,
/// `v4_four_chosen.cu`), and the heads of such a block (`four_config.h`: `B_H`).
const TOGETHER: i64 = 4;
const FOUR_HEADS: i64 = 64;
/// The numbers of the index's query that a thread takes of each head, and the threads of a block
/// (`sm90-v4-query`, `fused_indexer_q_cutedsl.py`: `subwarp_size = head_dim // 16`, `tb_size`).
const QUERY_LANES: i64 = 16;
const QUERY_BLOCK: i64 = 128;
/// The experts of a row, and the numbers of each list that a block of `v4_lists_join.cu` copies: a
/// thread each, 32 threads a list.
const EXPERTS_OF_A_ROW: i64 = 6;
const LIST_LANES: i64 = 32;

/// **The blocks that `build` takes for a step of `size`.**
///
/// # Errors
/// A launch told of other rows than the step's, and a kernel without a rule.
pub fn blocks(build: &Binary, launch: &LaunchData, size: Size) -> Result<Vec<i64>, String> {
    let (entry, items) = (build.entry, size.items);
    let told = |name: &str| given(build, launch, name);
    let is = |name: &str, right: i64| {
        let told = told(name)?;
        (told == right)
            .then_some(told)
            .ok_or_else(|| format!("{entry}: told of {name} {told}, in a step of {size:?}"))
    };
    let one_of = |all: &[&str]| all.iter().any(|of| entry.starts_with(of));
    Ok(match entry {
        // A block a row, told of the rows.
        _ if one_of(&["hc_head_", "mhc_post_", "mhc_pre_norm_"]) => vec![is("num_tokens", items)?],
        "topk_rows_k512_f32" => vec![is("num_rows", items)?],
        "v4_last_choice_i32" | "v4_shared_add_bf16_h4096" => vec![is("rows", items)?],
        // A block a row, told of none: a block that is not there is a row that nobody writes.
        "fi_rmsnorm_bf16_v8" | "v4_topk6_f32_e256" | "vllm034_moe_mul_sum_bf16_k6_h4096" => {
            vec![items]
        }
        _ if one_of(&[
            "v4_block_list_",
            "v4_block_rows_",
            "v4_chosen_rows_",
            "v4_copies_bf16",
            "v4_index_rows_",
            "v4_part_entries_",
            "v4_live_choices_",
            "v4_table_rows_",
            "v4_partial_rows_",
            "v4_entry_r4_",
            "v4_entry_store_",
            "v4_index_entry_",
        ]) =>
        {
            vec![items]
        }
        // One block for the whole step: the plans of the attentions, the pages that are read, the
        // first rows of the pieces and the experts' constants.
        _ if one_of(&[
            "flashmla_v4_sched_",
            "v4_index_plan_",
            "v4_unpack_pages_",
            "v4_unpacked_from_",
            "v4_expert_constants_",
        ]) =>
        {
            vec![1]
        }
        // The comparison of the cards' choices: 32 numbers of each list a block
        // (`v4_lists_join.cu`), and one block that counts (`v4_lists_unlike.cu`).
        "v4_lists_join_i32" => vec![up(is("numbers", items * EXPERTS_OF_A_ROW)?, LIST_LANES)],
        "v4_lists_unlike_i32" => vec![is("rows", items)?.min(1)],
        // One for each processor, whatever the rows. FlashMLA has them in the third place.
        e if e.starts_with("flashmla_v4_sparse_") => vec![1, 1, PROCESSORS],
        e if e.starts_with("v4_index_score_") => vec![PROCESSORS],
        e if e.starts_with("v4_fp4_") => vec![PROCESSORS * compiled(build, "NUM_CTAS_PER_SM")?],
        "flashmla_combine_bf16_s160" => {
            vec![
                is("params.b", items)? * told("params.s_q")?,
                1,
                up(told("params.h_q")?, JOIN_HEADS),
            ]
        }
        // Lists for blocks of four rows of one request: a step's rows by four and one more a
        // request, for each may leave a block short; the second in as many equal pieces as the step
        // is cut into.
        e if e.starts_with("v4_four_places_") => {
            vec![up(items, TOGETHER) + is("requests", size.requests)?]
        }
        e if e.starts_with("v4_four_chosen_") => {
            let rows = told("piece_rows")?;
            piece(items, rows)
                .ok_or_else(|| format!("{e}: {rows} rows are no piece, in a step of {size:?}"))?;
            vec![up(items, rows) * (up(rows, TOGETHER) + is("requests", size.requests)?)]
        }
        // The attention over them (`four.cuh`: block `n` has list `n / (h_q / B_H)`): a block for
        // each 64 heads of a list, for the lists of a step or of one piece.
        e if e.starts_with("flashmla_v4_prompt_four") => {
            let lists = told("params.s_q")?;
            let of = |pieces| up(up(items, pieces), TOGETHER) + size.requests == lists;
            if lists <= size.requests || !of(up(items, TOGETHER * (lists - size.requests))) {
                return Err(format!(
                    "{e}: {lists} lists are of no piece, in a step of {size:?}"
                ));
            }
            vec![lists * (told("params.h_q")? / FOUR_HEADS)]
        }
        // The rows by a part of what each has: the copies' products by tiles and splits, two norms,
        // three layers, four groups of heads, the index's heads.
        e if e.starts_with("hc_prenorm_") => vec![is("num_tokens", items)?, products_of(build)?],
        e if e.starts_with("mhc_fused_") => vec![
            is("num_tokens", items)?,
            products_of(build)?,
            told("split_k")?,
        ],
        e if e.starts_with("hc_tf32_") => {
            vec![compiled(build, "SPLITS")? * up(is("shape_m", items)?, compiled(build, "TILE")?)]
        }
        e if e.starts_with("v4_two_norms_") => vec![items, 2],
        e if e.starts_with("v4_copies_mean_") => vec![items, compiled(build, "LAYERS")?],
        // vLLM's rounding of the index's query: a thread for each 16 numbers of as many heads as it
        // turns at once.
        e if e.starts_with("v4_index_query_") => {
            let turns = compiled(build, "num_heads")? / compiled(build, "coarsen")?;
            let threads = turns * (compiled(build, "head_dim")? / QUERY_LANES);
            vec![up(items * threads, QUERY_BLOCK)]
        }
        e if e.starts_with("v4_entry_sums_") => vec![items * compiled(build, "NUM_SPLITS")?],
        // The kernel cuts a row into as many pieces as the launch has, so any second number is
        // right.
        e if e.starts_with("v4_picked_sum_") => {
            vec![items, launch.grid.get(1).map_or(Ok(1), constant_of)?]
        }
        e if e.starts_with("v4_query_and_row_") => {
            vec![up(
                is("num_tokens_full", items)? * (named(e, "h")? + 1),
                TURN_HEADS,
            )]
        }
        // The rows filled up to a multiple of four, which the product in groups takes.
        e if e.starts_with("v4_unturn_quant_") => vec![up(items, 4) * 4, 4],
        // The index's choice, a cluster of blocks for each row; and the table's experts, four rows
        // a block.
        e if e.starts_with("topk_cs") => {
            vec![is("params.num_rows", items)?, compiled(build, "CLUSTER")?]
        }
        e if e.starts_with("v4_table_topk6_") => {
            vec![up(is("num_rows", items)?, compiled(build, "LANES")?)]
        }
        // The rows of the pool that are kept, so many a block.
        _ if one_of(&["v4_unpack_rows_", "v4_unpack_chosen_"]) => {
            vec![up(told("rows")?, compiled(build, "ROWS_A_BLOCK")?)]
        }
        // vLLM's activation and rounding of each choice of each row
        // (`fused_silu_mul_block_quant.cu`).
        e if e.starts_with("v4_silu_fp8_") => {
            let rows = told("num_input_rows")?;
            if rows < items || rows % items != 0 || told("num_output_rows")? != rows {
                return Err(format!("{e}: told of {rows} rows, in a step of {size:?}"));
            }
            vec![
                up(rows, compiled(build, "TOKENS_PER_BLOCK")?) * compiled(build, "BLOCKS_PER_ROW")?,
            ]
        }
        e => {
            return Err(format!(
                "{e}: no rule here says how many blocks it takes in a step of {size:?}"
            ))
        }
    })
}

/// `Some` where a step of `items` rows cut into equal pieces has pieces of `rows`.
fn piece(items: i64, rows: i64) -> Option<()> {
    (rows > 0 && up(items, up(items, rows)) == rows).then_some(())
}

/// The tiles of the products that mix a row's `COPY_QUEUE` copies: one before each layer, one
/// behind it, and one of each copy with each.
fn products_of(build: &Binary) -> Result<i64, String> {
    let copies = compiled(build, "COPIES")?;
    Ok(up(2 * copies + copies * copies, compiled(build, "TILE")?))
}
