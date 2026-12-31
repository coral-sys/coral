//! The contracts of DeepSeek-V2-Lite's experts with the shared ones as two more of the routed
//! product: what each kernel gets, written by hand from its manifest and its source, at the rows
//! that a contract takes.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#[path = "hand/given.rs"]
mod given;
mod hand;

use coral_kernel_h100::contracts::rows::experts_halved_live::{
    halved_experts_live, halved_sorted_experts_live,
};
use coral_kernel_h100::contracts::rows::experts_halved_wide::halved_wide_experts_live;
use coral_kernel_h100::contracts::rows::experts_routed::routed_experts_live;
use coral_plan_schema::data::{VarWire, WordKindWire::I32};
use given::{given, sorted, Given};
use hand::*;

/// The sizes: a row's width, an expert's inner numbers, the routed experts, and the choices of the
/// router and of the products.
const HIDDEN: i64 = 2048;
const INNER: i64 = 1408;
const EXPERTS: i64 = 64;
const CHOSEN: i64 = 6;
const PICKS: i64 = 8;
/// The bits of 1.0.
const ONE: i64 = 0x3F80_0000;

/// How many requests the test's contracts take: their starts are one number more, and the last of
/// these says how many rows are live.
const MOST: i64 = 32;

/// The launch that writes each row's choices and weights with the shared experts behind them, and
/// no expert for a row past the live ones (`moe_pick8_live.cu`). It reads the count of the live
/// rows behind the last request's start, four bytes a number.
fn behind(rows: i64) -> [String; 1] {
    [format!(
        "moe_pick8_live_e64_k6 [{rows}, 1, 1] after []: ids=ids weights=weights live=starts+{} picks=picks shares=shares rows={rows}",
        4 * MOST,
    )]
}

/// The four launches of the experts, from `fused_moe.py`, `activation_kernels.cu` and
/// `moe_align_sum_kernels.cu`, behind `before` others: `places` lanes in blocks of `block`, tiles
/// of `tile` outputs, and what a product is given to find an entry's expert.
fn experts(
    builds: [&str; 2],
    rows: i64,
    before: usize,
    [places, block, tile]: [i64; 3],
    by: &str,
) -> [String; 4] {
    let after = |n: usize| format!("{:?}", (0..before + n).collect::<Vec<_>>());
    let entries = PICKS * rows;
    let product = |n: usize, build: &str, [k, out]: [i64; 2], buffers: &str| {
        format!(
            "{build} [{}, 1, 1] after {}: {buffers} {by} N={out} K={k} EM={places} num_valid_tokens={entries} stride_am={k} stride_be={} stride_bn={k} \
             stride_cm={out}",
            places / block * (out / tile),
            after(n),
            out * k,
        )
    };
    [
        product(0, builds[0], [HIDDEN, 2 * INNER], "a_ptr=x b_ptr=gate_up c_ptr=halves"),
        format!(
            "vllm034_silu_and_mul_bf16_v8_b176 [{entries}, 1, 1] after {}: out=inner input=halves d={INNER} alpha={ONE}",
            after(1)
        ),
        product(2, builds[1], [INNER, HIDDEN], "a_ptr=inner b_ptr=down c_ptr=each topk_weights_ptr=shares"),
        format!(
            "vllm034_moe_sum_bf16_k8 [{rows}, 1, 1] after {}: out=out input=each num_tokens={rows} d={HIDDEN} stride_token={} stride_topk={HIDDEN}",
            after(3),
            PICKS * HIDDEN,
        ),
    ]
}

/// The three launches of the experts where the first product takes the gate itself
/// (`fused_moe_gated.py`), behind `before` others: it reads both halves of its weight's rows and
/// writes the inner numbers alone.
fn gated_experts(
    builds: [&str; 2],
    rows: i64,
    before: usize,
    [places, block, tile]: [i64; 3],
) -> [String; 3] {
    let after = |n: usize| format!("{:?}", (0..before + n).collect::<Vec<_>>());
    let by =
        "sorted_token_ids_ptr=order expert_ids_ptr=block_expert num_tokens_post_padded_ptr=padded";
    let entries = PICKS * rows;
    let product = |n: usize, build: &str, [k, wide, out]: [i64; 3], buffers: &str| {
        format!(
            "{build} [{}, 1, 1] after {}: {buffers} {by} N={wide} K={k} EM={places} num_valid_tokens={entries} stride_am={k} stride_be={} stride_bn={k} \
             stride_cm={out}",
            places / block * (wide / tile),
            after(n),
            wide * k,
        )
    };
    [
        product(0, builds[0], [HIDDEN, 2 * INNER, INNER], "a_ptr=x b_ptr=gate_up c_ptr=inner"),
        product(1, builds[1], [INNER, HIDDEN, HIDDEN], "a_ptr=inner b_ptr=down c_ptr=each topk_weights_ptr=shares"),
        format!(
            "vllm034_moe_sum_bf16_k8 [{rows}, 1, 1] after {}: out=out input=each num_tokens={rows} d={HIDDEN} stride_token={} stride_topk={HIDDEN}",
            after(2),
            PICKS * HIDDEN,
        ),
    ]
}

/// The count and the order (`moe_align_sum_kernels.cu`), for 66 experts, whose counts take three
/// warps.
fn order(rows: i64, [places, block]: [i64; 2]) -> [String; 2] {
    let entries = PICKS * rows;
    [
        format!(
            "vllm034_moe_align_i32 [2, 1, 1] after [0]: topk_ids=picks sorted_token_ids=order expert_ids=block_expert total_tokens_post_pad=padded \
             num_experts=66 padded_num_experts=96 experts_per_warp=32 block_size={block} numel={entries} cumsum=ends max_num_tokens_padded={places} topk_num=8"
        ),
        format!(
            "vllm034_moe_sort_i32 [1, {}, 1] after [0, 1]: topk_ids=picks sorted_token_ids=order cumsum_buffer=ends numel={entries} num_experts=66 \
             max_num_tokens_padded={places} topk_num=8",
            (entries + 255) / 256,
        ),
    ]
}

/// The sum as a formula over the buffers: the routed experts, both halves of the shared ones, and
/// what they add up to. A part of a buffer has the byte at which it starts: the halves lie right
/// behind the 64 experts, each half's gate rows, then its up rows.
fn value([ids, weights]: [&str; 2]) -> String {
    let (cut, k) = (INNER * HIDDEN, CHOSEN);
    let routed = |from| {
        let matrices = format!("coral/slice[{EXPERTS} {} {from} {cut}](gate_up)", 2 * cut);
        format!("coral/expert-product[{EXPERTS} {k} {HIDDEN} {INNER} 0 0 {EXPERTS} 1 0](x, {ids}, {matrices})")
    };
    let inner = format!(
        "coral/gated-silu[{} 0]({}, {})",
        k * INNER,
        routed(0),
        routed(cut)
    );
    let each = format!("coral/expert-product[{EXPERTS} {k} {INNER} {HIDDEN} 1 0 {EXPERTS} 1 0]({inner}, {ids}, down)");
    // Two bytes a number.
    let half = |q: i64| {
        let product = |nth: i64| {
            format!(
                "coral/matmul[1 {INNER} {HIDDEN} 0](x, gate_up+{})",
                2 * cut * (2 * EXPERTS + nth)
            )
        };
        let inner = format!(
            "coral/gated-silu[{INNER} 0]({}, {})",
            product(2 * q),
            product(2 * q + 1)
        );
        format!(
            "coral/matmul[1 {HIDDEN} {INNER} 0]({inner}, down+{})",
            2 * cut * (EXPERTS + q)
        )
    };
    let shared = format!("coral/add[{HIDDEN} 2 0]({}, {})", half(0), half(1));
    format!("out = coral/add[{HIDDEN} 2 0](coral/expert-sum[{k} {HIDDEN} 0]({weights}, {each}), {shared})")
}

/// Holds `of` to its launches and to its value; prints both beside each other where they differ.
fn check(of: &Given, launches: &[String], rows: i64) {
    assert_eq!(of.launches(), launches, "{rows} rows");
    assert_eq!(of.values(), [value(["ids", "weights"])], "{rows} rows");
}

#[test]
fn the_folded_experts_of_a_few_rows_are_launched_as_their_sources_say() {
    let builds = [
        "q36tp2_bf16_up_naive_m16_n64_k128_g1_w4_s4",
        "fmoe_ep_bf16_e64_k6_down_m16_n64_k128_g1_w4_s4_naive",
    ];
    for rows in [1, 2] {
        let of = given!(
            halved_experts_live,
            0,
            rows as usize,
            REQUESTS,
            MOST as usize
        )
        .expect("a contract");
        let by = "expert_ids_ptr=picks num_tokens_post_padded_ptr=filled";
        let launches = [
            &behind(rows)[..],
            &experts(builds, rows, 1, [16 * PICKS * rows, 16, 64], by),
        ]
        .concat();
        check(&of, &launches, rows);
    }
    // vLLM's rule: without an order by expert, four times the entries are at most the experts.
    assert_eq!(
        given!(halved_experts_live, 0, 3, REQUESTS, MOST as usize).err(),
        Some("a condition of constants is false, or is none of constants")
    );
}

/// The places that vLLM makes room for (`moe_align_block_size.py`), in whole blocks: a block for
/// each entry, or each expert's last block besides the entries.
#[test]
fn the_folded_experts_in_their_order_are_launched_as_their_sources_say() {
    let few = [
        "moe_gated_up_bf16_m16_n64_k128_w4_s4",
        "fmoe_ep_bf16_e64_k6_down_m16_n64_k128_g1_w4_s4",
    ];
    let many = [
        "moe_gated_up_bf16_m64_n128_k64_w8_s3",
        "fmoe_ep_bf16_e64_k6_down_m64_n128_k64_g1_w8_s3",
    ];
    let most = [
        "moe_gated_up_bf16_m128_n128_k64_w8_s3",
        "fmoe_ep_bf16_e64_k6_down_m128_n128_k64_g1_w8_s3",
    ];
    for (nth, builds, [block, tile], rows, places) in [
        // Each size with the row that the catalog takes for it, and the ends of a row besides. At
        // 16 rows the catalog has the first row, as the timed build: vLLM takes the second there.
        (0, few, [16, 64], 1, 128),
        (0, few, [16, 64], 2, 256),
        (0, few, [16, 64], 3, 384),
        (0, few, [16, 64], 4, 512),
        (0, few, [16, 64], 8, 1024),
        (0, few, [16, 64], 16, 2048),
        (1, few, [16, 64], 9, 1072),
        (1, few, [16, 64], 16, 1120),
        (1, few, [16, 64], 24, 1184),
        (1, few, [16, 64], 32, 1248),
        (1, few, [16, 64], 48, 1376),
        (1, few, [16, 64], 64, 1504),
        (2, many, [64, 128], 96, 4928),
        (2, many, [64, 128], 128, 5184),
        (2, many, [64, 128], 256, 6208),
        (2, many, [64, 128], 512, 8256),
        (3, most, [128, 128], 768, 14592),
        (3, most, [128, 128], 1024, 16640),
        (3, most, [128, 128], 1536, 20736),
        (3, most, [128, 128], 2048, 24832),
    ] {
        let of = given!(
            halved_sorted_experts_live,
            nth,
            rows as usize,
            REQUESTS,
            MOST as usize
        )
        .expect("a contract");
        let launches = [
            &behind(rows)[..],
            &order(rows, [places, block]),
            &gated_experts(builds, rows, 3, [places, block, tile]),
        ]
        .concat();
        check(&of, &launches, rows);
    }
}

/// From 1,024 rows on the same launches, on tiles of 128 rows by 256 columns.
#[test]
fn the_wide_tiles_change_two_builds_and_their_grids_alone() {
    let builds = [
        "moe_gated_up_bf16_m128_n256_k64_w8_s4",
        "q36_bf16_dn_m128_n256_k64_g1_w8_s4",
    ];
    for (rows, places) in [
        (1024, 16640),
        (1536, 20736),
        (2048, 24832),
        (4096, 41216),
        (8192, 73984),
        (16384, 139_520),
    ] {
        let of = given!(
            halved_wide_experts_live,
            0,
            rows as usize,
            REQUESTS,
            MOST as usize
        )
        .expect("a contract");
        let launches = [
            &behind(rows)[..],
            &order(rows, [places, 128]),
            &gated_experts(builds, rows, 3, [places, 128, 256]),
        ]
        .concat();
        check(&of, &launches, rows);
    }
}

/// The launch reads how many rows are live behind the last request's start, and that word has to
/// say no fewer than the record has: with fewer a live row would get no expert.
#[test]
fn the_live_rows_are_asked_for_behind_the_last_start() {
    let rows = 2;
    let of = given!(
        halved_experts_live,
        0,
        rows as usize,
        REQUESTS,
        MOST as usize
    )
    .expect("a contract");
    let count = word(of.buffer("starts"), I32, size(MOST));
    let enough = all(
        &[],
        &[],
        with(sum(0, &[(-1, VarWire::Param(ROWS))]), &[(1, count)]),
    );
    let asked = of.asks(0);
    assert!(
        sorted(&[enough]).iter().all(|f| asked.contains(f)),
        "{asked:#?}"
    );
}

/// The choice of the experts and the experts as one unit: our launch (`chosen_order.cu`) in the
/// place of the router's product, the choice, the lists, the count and the order, and the three
/// behind them as they are. Its value is the same with the choice worked out inside. The scores
/// take 16 tokens and one of four parts of the experts a block, the order all tokens in one.
#[test]
fn the_router_and_the_experts_as_one_unit_are_launched_as_their_sources_say() {
    let few = [
        "moe_gated_up_bf16_m16_n64_k128_w4_s4",
        "fmoe_ep_bf16_e64_k6_down_m16_n64_k128_g1_w4_s4",
    ];
    let many = [
        "moe_gated_up_bf16_m64_n128_k64_w8_s3",
        "fmoe_ep_bf16_e64_k6_down_m64_n128_k64_g1_w8_s3",
    ];
    let logits = "logits";
    let ids = format!("coral/expert-choice[64 6 0 1 1]({logits})");
    let weights = format!("coral/expert-weights[64 6 0 0 1 1 1]({logits}, {ids})");
    for (nth, builds, [block, tile], rows, places) in [
        (0, few, [16, 64], 2, 256),
        (0, few, [16, 64], 3, 384),
        (0, few, [16, 64], 16, 2048),
        (1, few, [16, 64], 17, 1136),
        (1, few, [16, 64], 24, 1184),
        (1, few, [16, 64], 64, 1504),
        (2, many, [64, 128], 96, 4928),
        (2, many, [64, 128], 128, 5184),
    ] {
        let of = given!(
            routed_experts_live,
            nth,
            rows as usize,
            REQUESTS,
            MOST as usize
        )
        .expect("a contract");
        let ours = [
            format!(
                "chosen_order_e64_k6_s2 [1, 1, 1] after []: scores=logits live=starts+{} ids=chosen shares=shares order=order block_expert=block_expert \
                 padded=padded rows={rows} block={block} places={places}",
                4 * MOST,
            ),
        ];
        let launches = [
            &ours[..],
            &gated_experts(builds, rows, 1, [places, block, tile]),
        ]
        .concat();
        assert_eq!(of.launches(), launches, "{rows} rows");
        assert_eq!(
            of.values(),
            [format!("chosen = {ids}"), value([&ids, &weights])],
            "{rows} rows"
        );
        // Room for the last tile of each of the 66 experts, which the order writes without a look
        // at its end.
        assert!(
            places >= PICKS * rows + 66 * (block - 1) || places >= PICKS * rows * block,
            "{rows} rows"
        );
    }
}
