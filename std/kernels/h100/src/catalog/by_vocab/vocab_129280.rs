//! 129,280 tokens: DeepSeek-V4-Flash, at the sizes that one GPU of four has: 16 heads, 2 groups, a
//! quarter of the shared expert.
//!
//! **The one list of V4's contracts.** The targets on four H100s (`engines/deepseek4/h100`) make
//! their plans from it and from the joins of `engines/deepseek4/h100-kernels`. One of them is
//! served, by `coral serve h100-deepseek4-drafts`. The plan tests ask it too, beside stand-ins. Its
//! application names the step sizes. A new contract is a line here.
use super::*;
use crate::contracts::paged::drafter;
use crate::contracts::products::{fp8_groups, fp8_many_rows, fp8_matmul, matmul};
use crate::contracts::rows::{
    cut_silu_and_mul, embed as first, experts_fp4_tiled, head_rows as gathered, hyper, norm,
    quantize_mx, router_root_softplus, sample, shared_add, short_rows,
};
use crate::places::{rows, EntrySteps, KEPT_PICKS, ONE_GPU, ONE_GPU_DECODE};

/// Steps of `from` to `to` rows, on one GPU.
const fn of(from: u64, to: u64) -> EntrySteps {
    EntrySteps::of(rows(from, to), PartPatternWire::Whole)
}

/// Those below 16 rows, for which a kernel has another build than for 32: vLLM changes from the one
/// to the other at 16 rows or at 32, and each is right for any number of rows.
const FEW: EntrySteps = of(1, 15);
const MANY: EntrySteps = of(32, 32);
/// The index's choice among few rows, by the numbers of rows at which vLLM changes its build: a
/// cluster of 8 blocks a row up to 8 rows, and of 4 behind them.
const TO_8: EntrySteps = of(1, 8);
const FROM_9: EntrySteps = of(9, 32);
/// 40 and 48 rows have one build, and so have 160 and 192.
const OF_48: EntrySteps = of(40, 48);
const OF_192: EntrySteps = of(160, 192);
/// Those of up to 192 rows, whose attention goes through a plan of parts, and those of prompts,
/// whose attention unpacks the pages first. Over the entries that an index chose the plan of parts
/// is the quicker one at 512 rows still (measured on an H100: 159 us a layer for 164), over the
/// entries of 128 no more (265 for 207). The two layers with the window alone have the plan of
/// parts at every size.
const TO_192: EntrySteps = of(1, 192);
const FROM_512: EntrySteps = of(512, 4_096);
/// Where a row has a word for each of 131,072 entries: at 4,096 rows that list is 2^31 bytes,
/// further than FlashMLA's build reaches from its pointer (`RANGE32_BYTES`), and the contract is
/// refused.
const TO_2048: EntrySteps = of(1, 2_048);
/// The attention over the window has 131,072 bytes a row for the parts of a request, and 16,252
/// rows would pass that reach.
const TO_16251: EntrySteps = of(1, 16_251);
const TO_512: EntrySteps = of(1, 512);
/// Those of up to 32 rows, where vLLM mixes out and in again in one kernel, and the first layer's
/// copies go through the matrix in plain f32.
const UP_TO_32: EntrySteps = of(1, 32);
/// Those above 32 rows, up to the 1,664 for which vLLM cuts the width into 16 parts. From there to
/// 4,224 it takes 4.
const UP_TO_1024: EntrySteps = of(33, 1_024);
/// The experts' tile goes by the choices that a card gets, some 1.5 a token: that of 40 for up to 8
/// of them, which is up to 5 rows, and from 6 rows on that of 8. vLLM took the first at 1 and at 3
/// rows and the second at 6, 7, 8, 32, 48 and 192. The last product beside them has another build
/// from 32 rows on.
const TILE_OF_40: EntrySteps = of(1, 5);
const FROM_6: EntrySteps = of(6, 15);
const OF_128: EntrySteps = of(128, 128);
/// Those of more than 32 rows: over them the index's choice has one build, vLLM's for many rows.
const OVER_32: EntrySteps = of(33, 2_048);
const OF_512: EntrySteps = of(512, 512);
const OF_1024: EntrySteps = of(1_024, 1_024);
const OF_2048: EntrySteps = of(2_048, 2_048);
const OF_4096: EntrySteps = of(4_096, 4_096);
/// Those for which a kernel has one build from 2,048 rows on.
const FROM_2048: EntrySteps = of(2_048, 4_096);

by_rows!(embed, first::embed_alike, for c: Sizes<'_>, 0, ONE_GPU.among(c), "embed_129280_4096");
by_rows!(hyper_copies, hyper::hyper_copies, for c: Sizes<'_>, 0, ONE_GPU.among(c), "hyper_copies");
by_rows!(hyper_in, hyper::hyper_in, for c: Sizes<'_>, 0, UP_TO_32.among(c), "hyper_in");
by_rows!(
    hyper_in_16,
    hyper::hyper_in_by_parts,
    for c: Sizes<'_>,
    0,
    UP_TO_1024.among(c),
    "hyper_in_16_parts"
);
by_rows!(
    hyper_in_4,
    hyper::hyper_in_by_parts,
    for c: Sizes<'_>,
    1,
    FROM_2048.among(c),
    "hyper_in_4_parts"
);
by_rows!(
    hyper_out_in_16,
    hyper::hyper_out_in_by_parts,
    for c: Sizes<'_>,
    0,
    UP_TO_1024.among(c),
    "hyper_out_in_16_parts"
);
by_rows!(
    hyper_out_in_4,
    hyper::hyper_out_in_by_parts,
    for c: Sizes<'_>,
    1,
    FROM_2048.among(c),
    "hyper_out_in_4_parts"
);
by_rows!(
    hyper_out_in_few,
    hyper::hyper_out_in,
    for c: Sizes<'_>,
    0,
    FEW.among(c),
    "hyper_out_in_t2"
);
by_rows!(
    hyper_out_in_many,
    hyper::hyper_out_in,
    for c: Sizes<'_>,
    1,
    MANY.among(c),
    "hyper_out_in_t6"
);
by_rows!(hyper_out, hyper::hyper_out, for c: Sizes<'_>, 0, ONE_GPU.among(c), "hyper_out");
by_rows!(hyper_last, hyper::hyper_last, for c: Sizes<'_>, 0, ONE_GPU.among(c), "hyper_last");
by_rows!(
    rounded_4096,
    quantize_mx::quantize_mx_by_group,
    for c: Sizes<'_>,
    0,
    ONE_GPU.among(c),
    "quantize_mx_4096"
);
by_rows!(
    rounded_1024,
    quantize_mx::quantize_mx_by_group,
    for c: Sizes<'_>,
    1,
    ONE_GPU.among(c),
    "quantize_mx_1024"
);
by_rows!(
    rounded_2048,
    quantize_mx::quantize_mx_by_group,
    for c: Sizes<'_>,
    2,
    ONE_GPU.among(c),
    "quantize_mx_2048"
);
by_rows!(
    rounded_512,
    quantize_mx::quantize_mx_by_group,
    for c: Sizes<'_>,
    3,
    ONE_GPU.among(c),
    "quantize_mx_512"
);
by_rows!(
    query_and_row,
    fp8_matmul::fp8_matmul2,
    for c: Sizes<'_>,
    1,
    FEW.among(c),
    "fp8_wq_a_wkv"
);
by_rows!(
    query_and_row_many,
    fp8_many_rows::fp8_many2,
    for c: Sizes<'_>,
    5,
    MANY.among(c),
    "fp8_wq_a_wkv_32"
);
by_rows!(
    query_and_row_48,
    fp8_many_rows::fp8_many2,
    for c: Sizes<'_>,
    11,
    OF_48.among(c),
    "fp8_wq_a_wkv_48"
);
by_rows!(
    query_and_row_192,
    fp8_many_rows::fp8_many2,
    for c: Sizes<'_>,
    12,
    OF_192.among(c),
    "fp8_wq_a_wkv_192"
);
by_rows!(
    query_and_row_128,
    fp8_many_rows::fp8_many2,
    for c: Sizes<'_>,
    15,
    OF_128.among(c),
    "fp8_wq_a_wkv_128"
);
by_rows!(
    query_and_row_512,
    fp8_many_rows::fp8_many2,
    for c: Sizes<'_>,
    6,
    OF_512.among(c),
    "fp8_wq_a_wkv_512"
);
by_rows!(
    query_and_row_1024,
    fp8_many_rows::fp8_many2,
    for c: Sizes<'_>,
    16,
    OF_1024.among(c),
    "fp8_wq_a_wkv_1024"
);
by_rows!(
    query_and_row_2048,
    fp8_many_rows::fp8_many2,
    for c: Sizes<'_>,
    7,
    OF_2048.among(c),
    "fp8_wq_a_wkv_2048"
);
by_rows!(
    query_and_row_4096,
    fp8_many_rows::fp8_many2,
    for c: Sizes<'_>,
    18,
    OF_4096.among(c),
    "fp8_wq_a_wkv_4096"
);
by_rows!(
    short_norms,
    short_rows::short_norms,
    for c: Sizes<'_>,
    0,
    ONE_GPU.among(c),
    "short_norms"
);
by_rows!(query, fp8_matmul::fp8_matmul1, for c: Sizes<'_>, 1, FEW.among(c), "fp8_wq_b");
by_rows!(query_many, fp8_many_rows::fp8_many1, for c: Sizes<'_>, 7, MANY.among(c), "fp8_wq_b_32");
by_rows!(query_48, fp8_many_rows::fp8_many1, for c: Sizes<'_>, 13, OF_48.among(c), "fp8_wq_b_48");
by_rows!(
    query_192,
    fp8_many_rows::fp8_many1,
    for c: Sizes<'_>,
    14,
    OF_192.among(c),
    "fp8_wq_b_192"
);
by_rows!(
    query_128,
    fp8_many_rows::fp8_many1,
    for c: Sizes<'_>,
    17,
    OF_128.among(c),
    "fp8_wq_b_128"
);
by_rows!(
    query_512,
    fp8_many_rows::fp8_many1,
    for c: Sizes<'_>,
    8,
    OF_512.among(c),
    "fp8_wq_b_512"
);
by_rows!(
    query_1024,
    fp8_many_rows::fp8_many1,
    for c: Sizes<'_>,
    9,
    OF_1024.among(c),
    "fp8_wq_b_1024"
);
by_rows!(
    query_2048,
    fp8_many_rows::fp8_many1,
    for c: Sizes<'_>,
    9,
    FROM_2048.among(c),
    "fp8_wq_b_2048"
);
by_rows!(
    unturned,
    short_rows::unturn_and_round,
    for c: Sizes<'_>,
    0,
    ONE_GPU.among(c),
    "unturn_and_round"
);
by_rows!(groups, fp8_groups::fp8_groups, for c: Sizes<'_>, 0, FEW.among(c), "fp8_wo_a");
by_rows!(groups_many, fp8_groups::fp8_groups, for c: Sizes<'_>, 1, MANY.among(c), "fp8_wo_a_32");
by_rows!(groups_48, fp8_groups::fp8_groups, for c: Sizes<'_>, 2, OF_48.among(c), "fp8_wo_a_48");
by_rows!(
    groups_192,
    fp8_groups::fp8_groups,
    for c: Sizes<'_>,
    5,
    OF_192.among(c),
    "fp8_wo_a_192"
);
by_rows!(
    groups_128,
    fp8_groups::fp8_groups,
    for c: Sizes<'_>,
    6,
    OF_128.among(c),
    "fp8_wo_a_128"
);
by_rows!(
    groups_512,
    fp8_groups::fp8_groups,
    for c: Sizes<'_>,
    3,
    OF_512.among(c),
    "fp8_wo_a_512"
);
by_rows!(
    groups_1024,
    fp8_groups::fp8_groups,
    for c: Sizes<'_>,
    7,
    OF_1024.among(c),
    "fp8_wo_a_1024"
);
by_rows!(
    groups_2048,
    fp8_groups::fp8_groups,
    for c: Sizes<'_>,
    4,
    FROM_2048.among(c),
    "fp8_wo_a_2048"
);
by_rows!(out, fp8_matmul::fp8_matmul1, for c: Sizes<'_>, 2, FEW.among(c), "fp8_wo_b");
by_rows!(out_many, fp8_many_rows::fp8_many1, for c: Sizes<'_>, 10, MANY.among(c), "fp8_wo_b_32");
by_rows!(out_48, fp8_many_rows::fp8_many1, for c: Sizes<'_>, 15, OF_48.among(c), "fp8_wo_b_48");
by_rows!(
    out_192,
    fp8_many_rows::fp8_many1,
    for c: Sizes<'_>,
    16,
    OF_192.among(c),
    "fp8_wo_b_192"
);
by_rows!(
    out_128,
    fp8_many_rows::fp8_many1,
    for c: Sizes<'_>,
    18,
    OF_128.among(c),
    "fp8_wo_b_128"
);
by_rows!(
    out_512,
    fp8_many_rows::fp8_many1,
    for c: Sizes<'_>,
    11,
    OF_512.among(c),
    "fp8_wo_b_512"
);
by_rows!(
    out_1024,
    fp8_many_rows::fp8_many1,
    for c: Sizes<'_>,
    19,
    OF_1024.among(c),
    "fp8_wo_b_1024"
);
by_rows!(
    out_2048,
    fp8_many_rows::fp8_many1,
    for c: Sizes<'_>,
    12,
    FROM_2048.among(c),
    "fp8_wo_b_2048"
);
by_rows!(
    router,
    router_root_softplus::router_by_token,
    for c: Sizes<'_>,
    0,
    ONE_GPU.among(c),
    "router_by_token"
);
by_rows!(
    gate_up,
    fp8_matmul::fp8_matmul2,
    for c: Sizes<'_>,
    2,
    FEW.among(c),
    "fp8_shared_gate_up"
);
by_rows!(
    gate_up_many,
    fp8_many_rows::fp8_many2,
    for c: Sizes<'_>,
    8,
    MANY.among(c),
    "fp8_shared_gate_up_32"
);
by_rows!(
    gate_up_48,
    fp8_many_rows::fp8_many2,
    for c: Sizes<'_>,
    13,
    OF_48.among(c),
    "fp8_shared_gate_up_48"
);
by_rows!(
    gate_up_192,
    fp8_many_rows::fp8_many2,
    for c: Sizes<'_>,
    14,
    OF_192.among(c),
    "fp8_shared_gate_up_192"
);
by_rows!(
    gate_up_128,
    fp8_many_rows::fp8_many2,
    for c: Sizes<'_>,
    13,
    OF_128.among(c),
    "fp8_shared_gate_up_128"
);
by_rows!(
    gate_up_512,
    fp8_many_rows::fp8_many2,
    for c: Sizes<'_>,
    9,
    OF_512.among(c),
    "fp8_shared_gate_up_512"
);
by_rows!(
    gate_up_1024,
    fp8_many_rows::fp8_many2,
    for c: Sizes<'_>,
    17,
    OF_1024.among(c),
    "fp8_shared_gate_up_1024"
);
by_rows!(
    gate_up_2048,
    fp8_many_rows::fp8_many2,
    for c: Sizes<'_>,
    10,
    OF_2048.among(c),
    "fp8_shared_gate_up_2048"
);
by_rows!(
    gate_up_4096,
    fp8_many_rows::fp8_many2,
    for c: Sizes<'_>,
    19,
    OF_4096.among(c),
    "fp8_shared_gate_up_4096"
);
by_rows!(
    act,
    cut_silu_and_mul::cut_silu_and_mul,
    for c: Sizes<'_>,
    0,
    ONE_GPU.among(c),
    "cut_silu_and_mul"
);

/// The most pages of a store of the target, for which a contract over pages is made.
const MOST_PAGES: usize = 49_152;

/// One entry of a contract over one store of kept rows: its row in the text, its name, and where it
/// is for if that is not every step.
macro_rules! over_pages {
    ($name:ident, $($contract:ident)::+, $nth:literal, $called:literal) => {
        over_pages!($name, $($contract)::+, $nth, $called, for c: Sizes<'_>, ONE_GPU.among(c));
    };
    ($name:ident, $($contract:ident)::+, $nth:literal, $called:literal, for $s:ident: $steps:ty, $place:expr) => {
        entries_of!(
            $name,
            $($contract)::+,
            for $s: $steps,
            [$nth, None, [$place], $called],
            |at, variant| {
                let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
                let (pages, slots) = (at.param("pages")?, at.param("slots")?);
                let variant = contract::variant(
                    variant, live, rows, requests, most, pages, MOST_PAGES, slots,
                )?;
                at.page_is(variant.S.PAGE_BYTES as u64)?;
                Ok(variant)
            }
        );
    };
}

// The router's choice, for the layers whose experts no table names.
by_rows!(
    router_choice,
    router_root_softplus::router_root_softplus,
    for c: Sizes<'_>,
    0,
    ONE_GPU.among(c),
    "router_root_softplus"
);
// On several cards the first chooses, the choice is sent, and each makes the weights of its own
// scores.
by_rows!(
    choice_alone,
    router_root_softplus::router_choice,
    for c: Sizes<'_>,
    0,
    ONE_GPU.among(c),
    "router_choice"
);
// Or each chooses by itself, in one unit over all four: [`own_choice`].
by_rows!(
    on_each,
    router_root_softplus::router_on_each,
    for c: Sizes<'_>,
    0,
    OVER_FOUR.among(c),
    "router_on_each"
);
// Then the four lists are held against each other at the step's end, eight layers at once, and one
// by one what eight do not divide.
macro_rules! lists_compared {
    ($name:ident, $contract:ident, $called:literal) => {
        entries_of!(
            $name,
            crate::contracts::rows::lists_alike::$contract,
            for c: Sizes<'_>,
            [0, None, [OVER_FOUR.among(c)], $called],
            |at, variant| {
                let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
                contract::variant(variant, live, rows, requests, most)
            }
        );
    };
}
lists_compared!(alike, lists_alike, "lists_alike");
lists_compared!(one_alike, one_list_alike, "one_list_alike");
by_rows!(
    weights_alone,
    router_root_softplus::router_weights,
    for c: Sizes<'_>,
    0,
    ONE_GPU.among(c),
    "router_weights"
);
over_pages!(
    kept_row,
    crate::contracts::paged::kept_rows::query_and_kept_row,
    0,
    "query_and_kept_row"
);
over_pages!(
    window,
    crate::contracts::paged::window_attention::window_attention,
    0,
    "window_attention",
    for c: Sizes<'_>,
    TO_16251.among(c)
);
over_pages!(
    raw_of_4,
    crate::contracts::paged::entry_rows::keep_raw_rows,
    3,
    "keep_raw_rows_4"
);
over_pages!(
    raw_of_128,
    crate::contracts::paged::entry_rows::keep_raw_rows,
    1,
    "keep_raw_rows_128"
);
over_pages!(
    raw_of_index,
    crate::contracts::paged::entry_rows::keep_raw_rows,
    2,
    "keep_raw_rows_index"
);
// The index's choice, by the build that vLLM takes for the number of rows. The scorer's maps end at
// the last page of its store, so the contract is made for that number of pages alone.
macro_rules! chosen_by {
    ($name:ident, $contract:ident, $nth:literal, $at:ident, $called:literal) => {
        entries_of!(
            $name,
            crate::contracts::paged::index_choice::$contract,
            for c: Sizes<'_>,
            [$nth, None, [$at.among(c)], $called],
            |at, variant| {
                let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
                let (pages, slots) = (at.param("pages")?, at.param("slots")?);
                contract::variant(
                    variant,
                    live,
                    rows,
                    requests,
                    most,
                    pages,
                    crate::pools::V4_INDEX_PAGES,
                    slots,
                )
            }
        );
    };
}
// A line a part of the entries, which one card searches.
chosen_by!(
    choice_few_0,
    index_choice,
    0,
    TO_8,
    "index_choice_cs8_part_0"
);
chosen_by!(
    choice_few_1,
    index_choice,
    1,
    TO_8,
    "index_choice_cs8_part_1"
);
chosen_by!(
    choice_few_2,
    index_choice,
    2,
    TO_8,
    "index_choice_cs8_part_2"
);
chosen_by!(
    choice_few_3,
    index_choice,
    3,
    TO_8,
    "index_choice_cs8_part_3"
);
chosen_by!(
    choice_many_0,
    index_choice,
    4,
    FROM_9,
    "index_choice_cs4_part_0"
);
chosen_by!(
    choice_many_1,
    index_choice,
    5,
    FROM_9,
    "index_choice_cs4_part_1"
);
chosen_by!(
    choice_many_2,
    index_choice,
    6,
    FROM_9,
    "index_choice_cs4_part_2"
);
chosen_by!(
    choice_many_3,
    index_choice,
    7,
    FROM_9,
    "index_choice_cs4_part_3"
);
chosen_by!(
    choice_over_32_0,
    index_choice_many,
    0,
    OVER_32,
    "index_choice_rows_part_0"
);
chosen_by!(
    choice_over_32_1,
    index_choice_many,
    1,
    OVER_32,
    "index_choice_rows_part_1"
);
chosen_by!(
    choice_over_32_2,
    index_choice_many,
    2,
    OVER_32,
    "index_choice_rows_part_2"
);
chosen_by!(
    choice_over_32_3,
    index_choice_many,
    3,
    OVER_32,
    "index_choice_rows_part_3"
);
chosen_by!(
    choice_4096_0,
    index_choice_many,
    4,
    OF_4096,
    "index_choice_rows_part_0_4096"
);
chosen_by!(
    choice_4096_1,
    index_choice_many,
    5,
    OF_4096,
    "index_choice_rows_part_1_4096"
);
chosen_by!(
    choice_4096_2,
    index_choice_many,
    6,
    OF_4096,
    "index_choice_rows_part_2_4096"
);
chosen_by!(
    choice_4096_3,
    index_choice_many,
    7,
    OF_4096,
    "index_choice_rows_part_3_4096"
);

/// One entry of a contract over two stores, first the one that a need names first. Both hold the
/// same requests.
macro_rules! over_two_stores {
    ($name:ident, $($contract:ident)::+, $nth:literal, $called:literal) => {
        over_two_stores!($name, $($contract)::+, $nth, $called, ONE_GPU);
    };
    ($name:ident, $($contract:ident)::+, $nth:literal, $called:literal, $place:expr) => {
        entries_of!(
            $name,
            $($contract)::+,
            for c: Sizes<'_>,
            [$nth, None, [$place.among(c)], $called],
            |at, variant| {
                let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
                let (first, second, slots) =
                    (at.param("pages")?, at.param("pages_2")?, at.param("slots")?);
                contract::variant(
                    variant, live, rows, requests, most, first, MOST_PAGES, second, MOST_PAGES,
                    slots,
                )
            }
        );
    };
}

over_two_stores!(
    entry_of_4,
    crate::contracts::paged::entry_rows::entry_row,
    0,
    "entry_row_4"
);
over_two_stores!(
    entry_of_128,
    crate::contracts::paged::entry_rows::split_entry_row,
    0,
    "entry_row_128"
);
over_two_stores!(
    attended_4,
    crate::contracts::paged::window_attention::entries_attention,
    0,
    "entries_attention_4",
    TO_2048
);
over_two_stores!(
    attended_128,
    crate::contracts::paged::window_attention::entries_attention,
    1,
    "entries_attention_128",
    TO_192
);
over_two_stores!(
    prompt_128,
    crate::contracts::paged::prompt_attention::prompt_entries,
    0,
    "prompt_entries_128",
    FROM_512
);
// Steps that fit in one piece, by blocks of four rows.
entries_of!(
    prompt_chosen_at_once,
    crate::contracts::paged::prompt_attention::prompt_chosen_at_once,
    for c: Sizes<'_>,
    [0, None, [OF_1024.among(c)], "prompt_chosen_at_once"],
    |at, variant| {
        let ((live, rows), (requests, most)) = (at.live_by("ROWS", 4)?, at.live("REQS")?);
        let (first, second, slots) = (at.param("pages")?, at.param("pages_2")?, at.param("slots")?);
        contract::variant(
            variant, live, rows, requests, most, first, MOST_PAGES, second, MOST_PAGES, slots,
        )
    }
);
// In four pieces, each of blocks of four rows.
entries_of!(
    prompt_chosen,
    crate::contracts::paged::prompt_attention::prompt_chosen,
    for c: Sizes<'_>,
    [0, None, [FROM_2048.among(c)], "prompt_chosen"],
    |at, variant| {
        let ((live, rows), (requests, most)) = (at.live_by("ROWS", 16)?, at.live("REQS")?);
        let (first, second, slots) = (at.param("pages")?, at.param("pages_2")?, at.param("slots")?);
        contract::variant(
            variant, live, rows, requests, most, first, MOST_PAGES, second, MOST_PAGES, slots,
        )
    }
);

over_two_stores!(
    entry_of_index,
    crate::contracts::paged::index_entry::index_entry_row,
    0,
    "index_entry_row"
);
over_two_stores!(
    attended_chosen,
    crate::contracts::paged::chosen_attention::chosen_attention,
    0,
    "chosen_attention",
    TO_512
);

// What the vendor library computes: the router's scores, the compressors' values and gates, and a
// quarter of the head.
by_rows!(
    router_scores,
    matmul::matmul1_f32,
    for c: Sizes<'_>,
    2,
    ONE_GPU.among(c),
    "lt_v4_router_f32"
);
// The products of a layer's own row are one: its compressor's, the index's compressor's and the
// weights of the index's heads. On an H100 it takes 10 us less a layer than the three at 8 and at
// 12 rows. Its readers take their numbers from its row.
by_rows!(
    of_one_row,
    matmul::matmul5_f32,
    for c: Sizes<'_>,
    0,
    ONE_GPU.among(c),
    "lt_v4_three_of_a_row_f32"
);
by_rows!(
    compressor_128,
    matmul::matmul2_f32,
    for c: Sizes<'_>,
    1,
    ONE_GPU.among(c),
    "lt_v4_blocks128_f32"
);
// Where each batch token gives logits: at one token a request, and at a block of the drafter.
product!(every_logits, for p: PlaceAmong<'_>, 22, false, p, "lt_v4_head");
product!(logits, for c: Sizes<'_>, 23, true, ONE_GPU.among(c), "lt_v4_head");
// The whole head, for the cut model alone, which has all tokens on its one card.
product!(every_logits_whole, for c: Sizes<'_>, 24, false, ONE_GPU_DECODE.among(c), "lt_v4_head_whole");
product!(logits_whole, for c: Sizes<'_>, 25, true, ONE_GPU.among(c), "lt_v4_head_whole");

/// The experts of one GPU at every size of a step: the contract's row, where it is for, and its
/// name. It reads the rows at which the step's requests start.
macro_rules! experts_of {
    ($name:ident, [$($nth:literal, $place:expr, $called:literal);+]) => {
        entries_of!($name, experts_fp4_tiled::sorted_fp4_experts, for c: Sizes<'_>, [$($nth, None, [$place.among(c)], $called);+], |at, variant| {
            let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
            contract::variant(variant, live, rows, requests, most)
        });
    };
}

// The routed experts, and what stands behind them.
experts_of!(experts, [
    0, TILE_OF_40, "sorted_fp4_experts_5";
    1, FROM_6, "sorted_fp4_experts_8";
    2, MANY, "sorted_fp4_experts_32";
    3, OF_48, "sorted_fp4_experts_48";
    4, OF_128, "sorted_fp4_experts_128";
    5, OF_192, "sorted_fp4_experts_192";
    6, OF_512, "sorted_fp4_experts_512";
    7, OF_1024, "sorted_fp4_experts_1024";
    8, OF_2048, "sorted_fp4_experts_2048";
    36, OF_4096, "sorted_fp4_experts_4096"
]);
// Those of the second, the third and the fourth GPU: their first expert is a word of the operator.
experts_of!(experts_1, [
    9, TILE_OF_40, "sorted_fp4_experts_from_64_5";
    10, FROM_6, "sorted_fp4_experts_from_64_8";
    11, MANY, "sorted_fp4_experts_from_64_32";
    12, OF_48, "sorted_fp4_experts_from_64_48";
    13, OF_128, "sorted_fp4_experts_from_64_128";
    14, OF_192, "sorted_fp4_experts_from_64_192";
    15, OF_512, "sorted_fp4_experts_from_64_512";
    16, OF_1024, "sorted_fp4_experts_from_64_1024";
    17, OF_2048, "sorted_fp4_experts_from_64_2048";
    37, OF_4096, "sorted_fp4_experts_from_64_4096"
]);
experts_of!(experts_2, [
    18, TILE_OF_40, "sorted_fp4_experts_from_128_5";
    19, FROM_6, "sorted_fp4_experts_from_128_8";
    20, MANY, "sorted_fp4_experts_from_128_32";
    21, OF_48, "sorted_fp4_experts_from_128_48";
    22, OF_128, "sorted_fp4_experts_from_128_128";
    23, OF_192, "sorted_fp4_experts_from_128_192";
    24, OF_512, "sorted_fp4_experts_from_128_512";
    25, OF_1024, "sorted_fp4_experts_from_128_1024";
    26, OF_2048, "sorted_fp4_experts_from_128_2048";
    38, OF_4096, "sorted_fp4_experts_from_128_4096"
]);
experts_of!(experts_3, [
    27, TILE_OF_40, "sorted_fp4_experts_from_192_5";
    28, FROM_6, "sorted_fp4_experts_from_192_8";
    29, MANY, "sorted_fp4_experts_from_192_32";
    30, OF_48, "sorted_fp4_experts_from_192_48";
    31, OF_128, "sorted_fp4_experts_from_192_128";
    32, OF_192, "sorted_fp4_experts_from_192_192";
    33, OF_512, "sorted_fp4_experts_from_192_512";
    34, OF_1024, "sorted_fp4_experts_from_192_1024";
    35, OF_2048, "sorted_fp4_experts_from_192_2048";
    39, OF_4096, "sorted_fp4_experts_from_192_4096"
]);
by_rows!(last_norm, norm::norm_by_width, for c: Sizes<'_>, 0, ONE_GPU.among(c), "norm_4096");
// Where every batch token gives a token there is no table of picks. A server that takes prompts in
// token by token has one at every size, one token too: that one may be of a prompt.
entries_of!(
    every_sampler,
    sample::sampler,
    for c: Sizes<'_>,
    [7, Some(false), [ONE_GPU_DECODE.among(c)], "sample_129280"],
    |at, variant| {
        let (emitted, picks) = at.picked(false)?;
        contract::variant(variant, emitted, picks, at.param("rows")?)
    }
);
entries_of!(
    sampler,
    sample::sampler,
    for c: Sizes<'_>,
    [6, Some(true), [ONE_GPU.among(c)], "sample_129280"],
    |at, variant| {
        let (emitted, picks) = at.picked(true)?;
        contract::variant(variant, emitted, picks, at.param("rows")?)
    }
);
entries_of!(
    head_rows,
    gathered::head_rows,
    for c: Sizes<'_>,
    [3, None, [ONE_GPU.among(c)], "head_rows_4096"],
    |at, variant| {
        let ((picks, most), (live, rows)) = (at.live("PICKS")?, at.live("ROWS")?);
        contract::variant(variant, picks, most, live, rows)
    }
);

// The drafter. It keeps a row of each token from the model's own row, so behind every step: the
// means of the four copies of three layers, side by side, their product, its norm, the row.
by_rows!(means, drafter::drafter_means, for c: Sizes<'_>, 0, ONE_GPU.among(c), "drafter_means");
by_rows!(
    rounded_means,
    quantize_mx::quantize_mx_by_group,
    for c: Sizes<'_>,
    4,
    ONE_GPU.among(c),
    "quantize_mx_12288"
);
by_rows!(start, fp8_matmul::fp8_matmul1, for c: Sizes<'_>, 3, FEW.among(c), "fp8_drafter_in");
by_rows!(
    start_32,
    fp8_many_rows::fp8_many1,
    for c: Sizes<'_>,
    20,
    MANY.among(c),
    "fp8_drafter_in_32"
);
by_rows!(
    start_48,
    fp8_many_rows::fp8_many1,
    for c: Sizes<'_>,
    21,
    OF_48.among(c),
    "fp8_drafter_in_48"
);
by_rows!(
    start_192,
    fp8_many_rows::fp8_many1,
    for c: Sizes<'_>,
    22,
    OF_192.among(c),
    "fp8_drafter_in_192"
);
// 128 rows and 1,024 have no build of their own in the list: the next larger one, which is right
// there too.
by_rows!(
    start_128,
    fp8_many_rows::fp8_many1,
    for c: Sizes<'_>,
    22,
    OF_128.among(c),
    "fp8_drafter_in_128"
);
by_rows!(
    start_512,
    fp8_many_rows::fp8_many1,
    for c: Sizes<'_>,
    23,
    OF_512.among(c),
    "fp8_drafter_in_512"
);
by_rows!(
    start_1024,
    fp8_many_rows::fp8_many1,
    for c: Sizes<'_>,
    24,
    OF_1024.among(c),
    "fp8_drafter_in_1024"
);
by_rows!(
    start_2048,
    fp8_many_rows::fp8_many1,
    for c: Sizes<'_>,
    24,
    FROM_2048.among(c),
    "fp8_drafter_in_2048"
);
// From that row the kept rows of its three layers, in one product. Of 128 rows and 1,024 what
// stands above.
by_rows!(three, fp8_matmul::fp8_matmul3, for c: Sizes<'_>, 1, FEW.among(c), "fp8_drafter_kept");
by_rows!(
    three_32,
    fp8_many_rows::fp8_many3,
    for c: Sizes<'_>,
    6,
    MANY.among(c),
    "fp8_drafter_kept_32"
);
by_rows!(
    three_48,
    fp8_many_rows::fp8_many3,
    for c: Sizes<'_>,
    7,
    OF_48.among(c),
    "fp8_drafter_kept_48"
);
by_rows!(
    three_192,
    fp8_many_rows::fp8_many3,
    for c: Sizes<'_>,
    8,
    OF_192.among(c),
    "fp8_drafter_kept_192"
);
by_rows!(
    three_128,
    fp8_many_rows::fp8_many3,
    for c: Sizes<'_>,
    8,
    OF_128.among(c),
    "fp8_drafter_kept_128"
);
by_rows!(
    three_512,
    fp8_many_rows::fp8_many3,
    for c: Sizes<'_>,
    9,
    OF_512.among(c),
    "fp8_drafter_kept_512"
);
by_rows!(
    three_1024,
    fp8_many_rows::fp8_many3,
    for c: Sizes<'_>,
    10,
    OF_1024.among(c),
    "fp8_drafter_kept_1024"
);
by_rows!(
    three_2048,
    fp8_many_rows::fp8_many3,
    for c: Sizes<'_>,
    10,
    OF_2048.among(c),
    "fp8_drafter_kept_2048"
);
by_rows!(
    three_4096,
    fp8_many_rows::fp8_many3,
    for c: Sizes<'_>,
    11,
    OF_4096.among(c),
    "fp8_drafter_kept_4096"
);
by_rows!(kept_norm, drafter::kept_row_norm, for c: Sizes<'_>, 0, ONE_GPU.among(c), "kept_row_norm");
over_pages!(kept_alone, drafter::kept_row_alone, 0, "kept_row_alone");
// Its block of six rows a request, which reads itself whole, and the chain of its draft tokens:
// each moves the logits of the next by a row of a table of 256.
over_pages!(
    block_rows,
    drafter::query_and_block,
    0,
    "query_and_block",
    for p: PlaceAmong<'_>, p
);
over_pages!(
    block_pass,
    drafter::block_attention,
    0,
    "block_attention",
    for p: PlaceAmong<'_>, p
);
by_rows!(draft_embedding, first::embed, for c: Sizes<'_>, 3, ONE_GPU.among(c), "embed_129280_256");
// A row a request: the step that a draft token takes is one of 1, 8 or 32 rows. Its token is the
// draft token before, but for the first; its row of the table is read at every captured row, so the
// token of each is one of the vocabulary.
entries_of!(
    feed_every_row,
    crate::contracts::rows::feed_token::feed,
    for c: Sizes<'_>,
    [4, None, [ONE_GPU_DECODE.among(c)], "feed_word_every_row_129280"],
    |at, variant| {
        let (live, rows) = at.live("ROWS")?;
        contract::variant(
            variant,
            live,
            rows,
            at.param("prev")?,
            KEPT_PICKS,
        )
    }
);
product!(chain_products, for c: Sizes<'_>, 26, false, ONE_GPU_DECODE.among(c), "lt_v4_markov");
entries_of!(
    chain,
    drafter::drafter_chain,
    for c: Sizes<'_>,
    [0, None, [ONE_GPU.among(c)], "drafter_chain"],
    |at, variant| {
        let ((draft_tokens, most), (live, rows)) = (at.live("PICKS")?, at.live("ROWS")?);
        contract::variant(variant, draft_tokens, most, live, rows)
    }
);

by_rows!(
    sum_of_one,
    shared_add::sum_of_one,
    for c: Sizes<'_>,
    0,
    ONE_GPU.among(c),
    "sum_of_one_4096"
);

/// What the cut model has beside [`by_contract`], on its one card: the sum over the one part of its
/// experts. No server has it.
#[must_use]
pub fn of_the_cut_model(sizes: Sizes<'_>) -> NamedEntries {
    vec![("sum_of_one", sum_of_one::entries(sizes))]
}

by_rows!(
    compressor_alone,
    matmul::matmul2_f32,
    for c: Sizes<'_>,
    0,
    ONE_GPU.among(c),
    "lt_v4_blocks4_f32"
);
over_pages!(
    raw_of_4_alone,
    crate::contracts::paged::entry_rows::keep_raw_rows,
    0,
    "keep_raw_rows_4_alone"
);

/// What a layer without an index has in the place of [`ONE_PRODUCT`]: the product of its compressor
/// alone, and the store of its rows. A text of up to 2,051 tokens has no index. No server has texts
/// that short.
#[must_use]
pub fn without_an_index(sizes: Sizes<'_>) -> NamedEntries {
    vec![
        (
            "matmul2_f32, blocks of 4, alone",
            compressor_alone::entries(sizes),
        ),
        (
            "keep_raw_rows, blocks of 4, alone",
            raw_of_4_alone::entries(sizes),
        ),
    ]
}

/// The names in [`by_contract`] of the one product of a layer's own row and of the two stores that
/// read it.
pub const ONE_PRODUCT: [&str; 3] = [
    "matmul5_f32",
    "keep_raw_rows, blocks of 4",
    "keep_raw_rows, the index",
];

/// The contracts, in the order of the model's graph, and behind them those of the drafter. A pass
/// over a block has `block` rows of each request, one for each draft token. With eight and with 32
/// requests such a pass is as large as a step of the model, so an application gives the model's
/// plans and the drafter's each their own kernels.
#[must_use]
pub fn by_contract(sizes: Sizes<'_>, block: u64) -> NamedEntries {
    let of_a_block = EntrySteps::each([block; 2]).among(sizes);
    let each_gives = EntrySteps::each([1, block]).among(sizes);
    vec![
        ("embed_alike", embed::entries(sizes)),
        ("hyper_copies", hyper_copies::entries(sizes)),
        ("hyper_in", hyper_in::entries(sizes)),
        ("hyper_in_by_parts, 16", hyper_in_16::entries(sizes)),
        ("hyper_in_by_parts, 4", hyper_in_4::entries(sizes)),
        ("hyper_out_in_by_parts, 16", hyper_out_in_16::entries(sizes)),
        ("hyper_out_in_by_parts, 4", hyper_out_in_4::entries(sizes)),
        ("hyper_out_in", hyper_out_in_few::entries(sizes)),
        ("hyper_out_in, 32 rows", hyper_out_in_many::entries(sizes)),
        ("hyper_out", hyper_out::entries(sizes)),
        ("hyper_last", hyper_last::entries(sizes)),
        ("quantize_mx_by_group, 4096", rounded_4096::entries(sizes)),
        ("quantize_mx_by_group, 1024", rounded_1024::entries(sizes)),
        ("quantize_mx_by_group, 2048", rounded_2048::entries(sizes)),
        ("quantize_mx_by_group, 512", rounded_512::entries(sizes)),
        ("fp8_matmul2, query and row", query_and_row::entries(sizes)),
        (
            "fp8_matmul2, query and row, 32 rows",
            query_and_row_many::entries(sizes),
        ),
        (
            "fp8_matmul2, query and row, 48 rows",
            query_and_row_48::entries(sizes),
        ),
        (
            "fp8_matmul2, query and row, 192 rows",
            query_and_row_192::entries(sizes),
        ),
        (
            "fp8_matmul2, query and row, 128 rows",
            query_and_row_128::entries(sizes),
        ),
        (
            "fp8_matmul2, query and row, 512 rows",
            query_and_row_512::entries(sizes),
        ),
        (
            "fp8_matmul2, query and row, 1024 rows",
            query_and_row_1024::entries(sizes),
        ),
        (
            "fp8_matmul2, query and row, 2048 rows",
            query_and_row_2048::entries(sizes),
        ),
        (
            "fp8_matmul2, query and row, 4096 rows",
            query_and_row_4096::entries(sizes),
        ),
        ("short_norms", short_norms::entries(sizes)),
        ("fp8_matmul1, query", query::entries(sizes)),
        ("fp8_matmul1, query, 32 rows", query_many::entries(sizes)),
        ("fp8_matmul1, query, 48 rows", query_48::entries(sizes)),
        ("fp8_matmul1, query, 192 rows", query_192::entries(sizes)),
        ("fp8_matmul1, query, 128 rows", query_128::entries(sizes)),
        ("fp8_matmul1, query, 512 rows", query_512::entries(sizes)),
        ("fp8_matmul1, query, 1024 rows", query_1024::entries(sizes)),
        ("fp8_matmul1, query, 2048 rows", query_2048::entries(sizes)),
        ("query_and_kept_row", kept_row::entries(sizes)),
        ("matmul5_f32", of_one_row::entries(sizes)),
        ("matmul2_f32, blocks of 128", compressor_128::entries(sizes)),
        ("keep_raw_rows, blocks of 4", raw_of_4::entries(sizes)),
        ("keep_raw_rows, blocks of 128", raw_of_128::entries(sizes)),
        ("keep_raw_rows, the index", raw_of_index::entries(sizes)),
        ("entry_row, blocks of 4", entry_of_4::entries(sizes)),
        ("entry_row, blocks of 128", entry_of_128::entries(sizes)),
        ("index_entry_row", entry_of_index::entries(sizes)),
        ("index_choice part 0", choice_few_0::entries(sizes)),
        ("index_choice part 1", choice_few_1::entries(sizes)),
        ("index_choice part 2", choice_few_2::entries(sizes)),
        ("index_choice part 3", choice_few_3::entries(sizes)),
        (
            "index_choice part 0, 32 rows",
            choice_many_0::entries(sizes),
        ),
        (
            "index_choice part 1, 32 rows",
            choice_many_1::entries(sizes),
        ),
        (
            "index_choice part 2, 32 rows",
            choice_many_2::entries(sizes),
        ),
        (
            "index_choice part 3, 32 rows",
            choice_many_3::entries(sizes),
        ),
        ("index_choice_many part 0", choice_over_32_0::entries(sizes)),
        ("index_choice_many part 1", choice_over_32_1::entries(sizes)),
        ("index_choice_many part 2", choice_over_32_2::entries(sizes)),
        ("index_choice_many part 3", choice_over_32_3::entries(sizes)),
        (
            "index_choice_many part 0, 4096 rows",
            choice_4096_0::entries(sizes),
        ),
        (
            "index_choice_many part 1, 4096 rows",
            choice_4096_1::entries(sizes),
        ),
        (
            "index_choice_many part 2, 4096 rows",
            choice_4096_2::entries(sizes),
        ),
        (
            "index_choice_many part 3, 4096 rows",
            choice_4096_3::entries(sizes),
        ),
        ("chosen_attention", attended_chosen::entries(sizes)),
        ("window_attention", window::entries(sizes)),
        ("entries_attention, blocks of 4", attended_4::entries(sizes)),
        (
            "entries_attention, blocks of 128",
            attended_128::entries(sizes),
        ),
        ("prompt_entries", prompt_128::entries(sizes)),
        (
            "prompt_chosen_at_once",
            prompt_chosen_at_once::entries(sizes),
        ),
        ("prompt_chosen", prompt_chosen::entries(sizes)),
        ("unturn_and_round", unturned::entries(sizes)),
        ("fp8_groups", groups::entries(sizes)),
        ("fp8_groups, 32 rows", groups_many::entries(sizes)),
        ("fp8_groups, 48 rows", groups_48::entries(sizes)),
        ("fp8_groups, 192 rows", groups_192::entries(sizes)),
        ("fp8_groups, 128 rows", groups_128::entries(sizes)),
        ("fp8_groups, 512 rows", groups_512::entries(sizes)),
        ("fp8_groups, 1024 rows", groups_1024::entries(sizes)),
        ("fp8_groups, 2048 rows", groups_2048::entries(sizes)),
        ("fp8_matmul1, output", out::entries(sizes)),
        ("fp8_matmul1, output, 32 rows", out_many::entries(sizes)),
        ("fp8_matmul1, output, 48 rows", out_48::entries(sizes)),
        ("fp8_matmul1, output, 192 rows", out_192::entries(sizes)),
        ("fp8_matmul1, output, 128 rows", out_128::entries(sizes)),
        ("fp8_matmul1, output, 512 rows", out_512::entries(sizes)),
        ("fp8_matmul1, output, 1024 rows", out_1024::entries(sizes)),
        ("fp8_matmul1, output, 2048 rows", out_2048::entries(sizes)),
        ("router_logits", router_scores::entries(sizes)),
        ("router_by_token", router::entries(sizes)),
        ("router_root_softplus", router_choice::entries(sizes)),
        ("router_choice", choice_alone::entries(sizes)),
        ("router_weights", weights_alone::entries(sizes)),
        ("sorted_fp4_experts", experts::entries(sizes)),
        ("sorted_fp4_experts, from 64", experts_1::entries(sizes)),
        ("sorted_fp4_experts, from 128", experts_2::entries(sizes)),
        ("sorted_fp4_experts, from 192", experts_3::entries(sizes)),
        ("fp8_matmul2, gate and up", gate_up::entries(sizes)),
        (
            "fp8_matmul2, gate and up, 32 rows",
            gate_up_many::entries(sizes),
        ),
        (
            "fp8_matmul2, gate and up, 48 rows",
            gate_up_48::entries(sizes),
        ),
        (
            "fp8_matmul2, gate and up, 192 rows",
            gate_up_192::entries(sizes),
        ),
        (
            "fp8_matmul2, gate and up, 128 rows",
            gate_up_128::entries(sizes),
        ),
        (
            "fp8_matmul2, gate and up, 512 rows",
            gate_up_512::entries(sizes),
        ),
        (
            "fp8_matmul2, gate and up, 1024 rows",
            gate_up_1024::entries(sizes),
        ),
        (
            "fp8_matmul2, gate and up, 2048 rows",
            gate_up_2048::entries(sizes),
        ),
        (
            "fp8_matmul2, gate and up, 4096 rows",
            gate_up_4096::entries(sizes),
        ),
        ("cut_silu_and_mul", act::entries(sizes)),
        ("norm_by_width", last_norm::entries(sizes)),
        ("every_logits", every_logits::entries(each_gives)),
        ("every_sampler", every_sampler::entries(sizes)),
        ("head_rows", head_rows::entries(sizes)),
        ("logits", logits::entries(sizes)),
        ("every_logits, one card", every_logits_whole::entries(sizes)),
        ("logits, one card", logits_whole::entries(sizes)),
        ("sampler", sampler::entries(sizes)),
        ("drafter_means", means::entries(sizes)),
        ("quantize_mx_by_group, 12288", rounded_means::entries(sizes)),
        ("fp8_matmul1, drafter", start::entries(sizes)),
        ("fp8_matmul1, drafter, 32 rows", start_32::entries(sizes)),
        ("fp8_matmul1, drafter, 48 rows", start_48::entries(sizes)),
        ("fp8_matmul1, drafter, 192 rows", start_192::entries(sizes)),
        ("fp8_matmul1, drafter, 128 rows", start_128::entries(sizes)),
        ("fp8_matmul1, drafter, 512 rows", start_512::entries(sizes)),
        (
            "fp8_matmul1, drafter, 1024 rows",
            start_1024::entries(sizes),
        ),
        (
            "fp8_matmul1, drafter, 2048 rows",
            start_2048::entries(sizes),
        ),
        ("fp8_matmul3, drafter", three::entries(sizes)),
        ("fp8_matmul3, drafter, 32 rows", three_32::entries(sizes)),
        ("fp8_matmul3, drafter, 48 rows", three_48::entries(sizes)),
        ("fp8_matmul3, drafter, 192 rows", three_192::entries(sizes)),
        ("fp8_matmul3, drafter, 128 rows", three_128::entries(sizes)),
        ("fp8_matmul3, drafter, 512 rows", three_512::entries(sizes)),
        (
            "fp8_matmul3, drafter, 1024 rows",
            three_1024::entries(sizes),
        ),
        (
            "fp8_matmul3, drafter, 2048 rows",
            three_2048::entries(sizes),
        ),
        (
            "fp8_matmul3, drafter, 4096 rows",
            three_4096::entries(sizes),
        ),
        ("kept_row_norm", kept_norm::entries(sizes)),
        ("kept_row_alone", kept_alone::entries(sizes)),
        ("query_and_block", block_rows::entries(of_a_block)),
        ("block_attention", block_pass::entries(of_a_block)),
        ("embed, 256", draft_embedding::entries(sizes)),
        ("feed, every row", feed_every_row::entries(sizes)),
        ("every_chain_product", chain_products::entries(sizes)),
        ("drafter_chain", chain::entries(sizes)),
    ]
}

/// The model's catalog for an application with a plan on `devices` GPUs for each of `classes`,
/// whose drafter runs passes at the sizes `passes` besides, with `block` rows a request in one over
/// a block. The plan builder refuses a size that no kernel has, by that size. A contract whose text
/// has a fault has no entry here; the crate's test names it.
#[must_use]
pub fn catalog_for(
    devices: u64,
    classes: &[BatchBucketWire],
    passes: &[BatchBucketWire],
    block: u64,
) -> KernelCatalogWire {
    catalog_of(
        devices,
        classes,
        by_contract(&[classes, passes].concat(), block),
    )
}

/// Every step of the model, as one unit over four GPUs.
const OVER_FOUR: EntrySteps =
    EntrySteps::of(rows(1, u64::MAX), PartPatternWire::AllRanks { count: 4 });

/// What a server on four cards has beside [`by_contract`]: each card chooses the experts of a step
/// itself, in place of the first card's choice and its copies, and the lists are compared.
#[must_use]
pub fn own_choice(sizes: Sizes<'_>) -> NamedEntries {
    vec![
        ("router_on_each", on_each::entries(sizes)),
        ("lists_alike", alike::entries(sizes)),
        ("one_list_alike", one_alike::entries(sizes)),
    ]
}
