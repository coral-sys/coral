//! Qwen3.6's experts on FP8 weights with the shared one as number 256 of the routed product, on one
//! GPU, as the plans of the FP8 checkpoint run them for up to 4 rows, and in vLLM's order by expert
//! from 8 rows on: what each launch gets, which facts hold, the value in the order of the model's
//! graph, and which scale belongs to which code of the 257 experts' weights, all written here by
//! hand.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#[path = "hand/given.rs"]
mod given;
mod hand;

use coral_kernel_h100::contracts::rows::experts_folded_many_fp8::folded_many_experts_fp8;
use coral_kernel_h100::contracts::rows::experts_in_two_fp8::experts_in_two_fp8;
use coral_kernel_h100::contracts::rows::experts_folded_sorted::folded_sorted_experts;
use coral_kernel_h100::contracts::rows::experts_folded_sorted_fp8::folded_sorted_experts_fp8;
use coral_kernel_h100::contracts::rows::experts_fp8::folded_experts_fp8;
use coral_kernel_h100::contracts::rows::norm_rounded::add_norm_rounded_by_row;
use coral_plan_schema::data::*;
use given::{given, has_its_own_scales, sorted, Given};
use hand::*;
use VarWire::{Dim, Param};
use WordKindWire::I32 as Int;

fn unit(rows: i64) -> Given {
    given!(
        folded_experts_fp8,
        0,
        rows as usize,
        REQUESTS,
        requests(rows) as usize
    )
    .expect("a contract")
}

/// The five launches for `rows` rows, from `moe_pick9_live.cu`, `fused_moe.py`,
/// `fused_silu_mul_block_quant.cu` and `moe_align_sum_kernels.cu`. The row comes rounded. The block
/// of the inner numbers' rounding takes one group of 128, by the row and the group; a product has
/// 257 matrices.
fn launches(rows: i64) -> [String; 5] {
    let entries = 9 * rows;
    let product = |build: &str,
                   after: &str,
                   [k, n]: [i64; 2],
                   [a, w, a_scales, out, share]: [&str; 5]| {
        format!(
            "q36_fp8_{build}_m16_n64_k128_g1_w4_s4_swap_tma [{}, 1, 1] after {after}: a_ptr={a} b_ptr={w} b_desc={w} \
             b_desc_shape_0=257 b_desc_shape_1={n} b_desc_shape_2={k} b_desc_stride_0={} b_desc_stride_1={k} b_desc_stride_2=1 \
             c_ptr={out} a_scale_ptr={a_scales} b_scale_ptr={w}_scales {share}expert_ids_ptr=picks \
             num_tokens_post_padded_ptr=filled N={n} K={k} EM={} num_valid_tokens={entries} stride_am={k} stride_be={} \
             stride_bn={k} stride_cm={n} stride_asm={} stride_bse={} stride_bsn={}",
            entries * (n / 64),
            n * k,
            16 * entries,
            n * k,
            k / 128,
            (n / 128) * (k / 128),
            k / 128,
        )
    };
    [
        format!(
            "moe_pick9_kept_bf16_h2048_e256_k8 [{rows}, 1, 1] after []: x=x gate=share ids=ids weights=weights live=starts+{} picks=picks \
             weights9=shares rows={rows}",
            4 * requests(rows)
        ),
        product("up_naive_k9", "[0]", [2048, 1024], ["codes", "gate_up", "scales", "halves", ""]),
        format!(
            "vllm034_silu_mul_fp8_bf16_g128_few [{entries}, 4, 1] after [0, 1]: out=inner_codes scales=inner_scales input=halves \
             hidden_size=512"
        ),
        product(
            "dn_naive",
            "[0, 1, 2]",
            [512, 2048],
            ["inner_codes", "down", "inner_scales", "each", "topk_weights_ptr=shares "],
        ),
        format!(
            "vllm034_moe_sum_bf16_k9 [{rows}, 1, 1] after [0, 1, 2, 3]: out=out input=each num_tokens={rows} d=2048 \
             stride_token=18432 stride_topk=2048"
        ),
    ]
}

/// The operations in the order of the model's nodes (`experts` in `qwen36/src/graph.rs`). The row
/// is rounded there once, right behind its norm, and that operation is the norm's contract's.
const ORDER: [&str; 22] = [
    "slice",
    "slice",
    "slice",
    "expert-product",
    "expert-product",
    "gated-silu",
    "quant-fp8-e4m3",
    "slice",
    "expert-product",
    "expert-sum",
    "slice",
    "slice",
    "slice",
    "matmul",
    "matmul",
    "gated-silu",
    "quant-fp8-e4m3",
    "slice",
    "matmul",
    "matmul",
    "gated-sigmoid",
    "add",
];

/// The value. Each weight is that of all 257 experts, the shared one last: 2,097,152 codes of gate
/// and up an expert, 1,048,576 of down. Each code stands with its scale; which one,
/// [`each_code_has_the_scale_of_its_own_block`] says.
fn value() -> String {
    let row = "codes * scales";
    let gate_up = |first: i64, count: i64| {
        format!("coral/slice[1 538968064 {first} {count}](gate_up * gate_up_scales)")
    };
    let down = |first: i64, count: i64| {
        format!("coral/slice[1 269484032 {first} {count}](down * down_scales)")
    };
    let half = |from: i64| {
        let of = gate_up(0, 536_870_912);
        format!("coral/expert-product[256 8 2048 512 0 0 256 1 0]({row}, ids, coral/slice[256 2097152 {from} 1048576]({of}))")
    };
    let routed = format!(
        "coral/expert-sum[8 2048 0](weights, coral/expert-product[256 8 512 2048 1 0 256 1 0](coral/quant-fp8-e4m3[8 512 128 2](\
         coral/gated-silu[4096 0]({}, {})), ids, {}))",
        half(0),
        half(1_048_576),
        down(0, 268_435_456)
    );
    let shared = |from: i64| {
        let of = gate_up(536_870_912, 2_097_152);
        format!("coral/matmul[1 512 2048 0]({row}, coral/slice[1 2097152 {from} 1048576]({of}))")
    };
    let inner = format!(
        "coral/gated-silu[512 0]({}, {})",
        shared(0),
        shared(1_048_576)
    );
    let shared = format!(
        "coral/matmul[1 2048 512 0](coral/quant-fp8-e4m3[1 512 128 2]({inner}), {})",
        down(268_435_456, 1_048_576)
    );
    let logit = "coral/matmul[1 1 2048 1](x, share)";
    format!("out = coral/add[2048 2 0]({routed}, coral/gated-sigmoid[1 2048 0]({logit}, {shared}))")
}

/// The buffers that each launch reads and writes.
const TOUCHES: [[&[&str]; 2]; 5] = [
    [
        &["ids", "share", "starts", "weights", "x"],
        &["picks", "shares"],
    ],
    [
        &[
            "codes",
            "filled",
            "gate_up",
            "gate_up_scales",
            "picks",
            "scales",
        ],
        &["halves"],
    ],
    [&["halves"], &["inner_codes", "inner_scales"]],
    [
        &[
            "down",
            "down_scales",
            "filled",
            "inner_codes",
            "inner_scales",
            "picks",
            "shares",
        ],
        &["each"],
    ],
    [&["each"], &["out"]],
];

/// That each of `entries` words of buffer `name` is at least `least` and at most `most`.
fn named(of: &Given, name: &str, entries: i64, [least, most]: [i64; 2]) -> [AssertWire; 2] {
    let id = |by| (by, word(of.buffer(name), Int, sum(0, &[(1, Dim(0))])));
    [
        all(&[size(entries)], &[], with(size(-least), &[id(1)])),
        all(&[size(entries)], &[], with(size(most), &[id(-1)])),
    ]
}

#[test]
fn the_shared_expert_runs_as_number_256_on_fp8_weights() {
    for rows in 1..=7 {
        let of = unit(rows);
        assert_eq!(of.launches(), launches(rows));
        for (n, touched) in TOUCHES.iter().enumerate() {
            assert_eq!(of.touches(n), touched.map(<[_]>::to_vec), "launch {n}");
        }
        let ids: Vec<_> = of
            .contract
            .body
            .iter()
            .map(|n| of.ops[n.op as usize].0)
            .collect();
        assert_eq!(ids, ORDER.map(|id| format!("coral/{id}")));
        assert_eq!(
            of.ops.len(),
            ORDER.len(),
            "an entry of the catalog lists one operation for each node"
        );
        assert_eq!(of.values(), [value()]);
        let live = &[within(ROWS, 0, rows), within(REQUESTS, 0, requests(rows))].concat()[..];
        // A row without a request names no routed expert, so a choice is an expert or -1. The live
        // rows are no more than the step's table says.
        let picks = named(&of, "picks", 9 * rows, [-1, 256]);
        let count = word(of.buffer("starts"), Int, size(requests(rows)));
        let count = all(&[], &[], with(sum(0, &[(-1, Param(ROWS))]), &[(1, count)]));
        let last = word(of.buffer("picks"), Int, sum(8, &[(9, Dim(0))]));
        let last = all(&[size(rows)], &[], with(size(-256), &[(1, last)]));
        assert_eq!(
            of.asks(0),
            sorted(&[live, &named(&of, "ids", 8 * rows, [0, 255]), &[count]].concat())
        );
        let said = sorted(&[&picks[..], std::slice::from_ref(&last)].concat());
        assert_eq!(sorted(&of.contract.events[0].int_post), said);
        let filled = all(
            &[],
            &[],
            with(
                size(-144 * rows),
                &[(1, word(of.buffer("filled"), Int, size(0)))],
            ),
        );
        let product = sorted(&[live, &picks, &[filled, last]].concat());
        assert_eq!([of.asks(1), of.asks(3)], [product.clone(), product]);
        assert_eq!([2, 4].map(|n| of.asks(n)), [(); 2].map(|()| sorted(live)));
    }
    let refused = Some("a condition of constants is false, or is none of constants");
    assert_eq!(
        given!(folded_experts_fp8, 0, 8, REQUESTS, 8).err(),
        refused,
        "8 rows by 9 choices by 4 is over 256"
    );
}

/// **The first product names every captured row of the codes and of their scales as read**, also
/// the rows without a request, whose last choice, the shared expert, reads them; and the norm
/// before it, which makes both, names them as written. The value speaks of the live rows alone.
#[test]
fn the_rows_without_a_request_are_named_too() {
    let norm = |rows: i64| given!(add_norm_rounded_by_row, 0, rows as usize).expect("a contract");
    let of = [
        (unit(7), 7, 1),
        (ordered(8), 8, 3),
        (ordered(32), 32, 3),
        (many(512), 512, 3),
    ];
    for (experts, rows, product) in of {
        for (name, each) in [("codes", 2048), ("scales", 4 * 16)] {
            // The first byte and the end.
            let all = [0, rows * each];
            assert_eq!(
                experts.bytes(product, false, name)[..2],
                all,
                "{rows} rows, {name} read"
            );
            assert_eq!(
                norm(rows).bytes(0, true, name)[..2],
                all,
                "{rows} rows, {name} written"
            );
        }
    }
}

/// Of all 257 matrices of each weight, the shared expert's last.
#[test]
fn each_code_has_the_scale_of_its_own_block() {
    let of = unit(1);
    for (weight, sizes) in [("gate_up", [257 * 1024, 2048]), ("down", [257 * 2048, 512])] {
        has_its_own_scales(&of, [weight, &format!("{weight}_scales")], sizes);
    }
}

/// Planted, one at a time: a shared expert without its matrix or its scales, or with another one's.
/// Each is another list of launches, in its own line alone.
#[test]
fn a_launch_changed_in_one_place_is_named() {
    let good = unit(2);
    let another = |name: &str, at: i64| pointer(good.buffer(name), at);
    let faults: [(usize, &str, ArgWire); 10] = [
        // 256 matrices in the map: the shared one lies outside of it.
        (1, "b_desc_shape_0", int(256)),
        (3, "b_desc_shape_0", int(256)),
        // The scales one expert further on; up's for down.
        (1, "b_scale_ptr", another("gate_up_scales", 512)),
        (3, "b_scale_ptr", another("gate_up_scales", 0)),
        (1, "stride_bse", int(64)),
        // The router's eight for the nine; the router's weights for those with the sigmoid.
        (1, "expert_ids_ptr", another("ids", 0)),
        (3, "expert_ids_ptr", another("ids", 0)),
        (3, "topk_weights_ptr", another("weights", 0)),
        // The row's scales for those of the inner numbers; inner numbers of twice the width at
        // their rounding.
        (3, "a_scale_ptr", another("scales", 0)),
        (2, "hidden_size", int(1024)),
    ];
    let right = good.launches();
    for (event, name, arg) in faults {
        let mut bad = good.clone();
        let at = bad.builds[event]
            .params
            .iter()
            .position(|p| p.name == name)
            .expect("a slot of the build");
        bad.contract.events[event].launches[0].args[at] = arg;
        let differ: Vec<_> = (0..5).filter(|n| bad.launches()[*n] != right[*n]).collect();
        assert_eq!(differ, [event], "{name}");
    }
}

/// The ordered fold at each size: the tile of both products, what the down product's name says
/// more, the tile's outputs and rows, and the rows of the step.
const IN_ORDER: [(&str, &str, i64, i64, i64); 2] = [
    ("m16_n64_k128_g1_w4_s3_swap_tma", "_sf32", 64, 16, 8),
    ("m16_n128_k128_g32_w4_s3_swap_tma", "", 128, 16, 32),
];
/// The same from 65 rows on.
const MANY: [i64; 3] = [96, 512, 8192];
const MANY_TILE: (&str, &str, i64, i64) = (
    "up_k9_m64_n128_k128_g32_w4_s3_tma",
    "dn_m64_n128_k128_g32_w4_s3_tma",
    128,
    64,
);

/// The most requests of a step of `rows` rows: a row each, and 32 at most.
fn requests(rows: i64) -> i64 {
    rows.min(32)
}

fn ordered(rows: i64) -> Given {
    let nth = usize::from(rows > 8);
    given!(
        folded_sorted_experts_fp8,
        nth,
        rows as usize,
        REQUESTS,
        requests(rows) as usize
    )
    .expect("a contract")
}

fn many(rows: i64) -> Given {
    given!(
        folded_many_experts_fp8,
        0,
        rows as usize,
        REQUESTS,
        requests(rows) as usize
    )
    .expect("a contract")
}

/// The same launches from 65 rows on, but for the SiLU with its rounding: vLLM's other kernel for
/// it (`fused_silu_mul_block_quant.cu`) has 16 lanes for each 128 numbers, in blocks of 256.
fn launches_of_many(rows: i64) -> Vec<String> {
    let mut all = launches_in_order(rows, MANY_TILE);
    let entries = 9 * rows;
    all[4] = format!(
        "vllm034_silu_mul_fp8_bf16_g128 [{}, 1, 1] after [0, 1, 2, 3]: out=inner_codes scales=inner_scales input=halves \
         hidden_size=512 num_groups=4 num_tokens={entries}",
        (entries * 4 * 16 + 255) / 256
    );
    all
}

/// The 16-bit fold in the order at 8 or at 32 rows: the tiles of both have 16 rows, as FP8's there,
/// and one rule of room each.
fn ordered_in_16_bits(rows: i64) -> Given {
    let nth = if rows == 8 { 3 } else { 0 };
    given!(
        folded_sorted_experts,
        nth,
        rows as usize,
        REQUESTS,
        requests(rows) as usize
    )
    .expect("a contract")
}

fn once(of: &str, from: &str, to: &str) -> String {
    assert_eq!(of.matches(from).count(), 1, "{from} in {of}");
    of.replacen(from, to, 1)
}

/// How many places the order has for `rows` rows in blocks of `block`: a block an entry at 8 rows,
/// else the entries and `block - 1` more an expert.
fn places(rows: i64, block: i64) -> i64 {
    let need = if rows == 8 {
        block * 9 * rows
    } else {
        9 * rows + 257 * (block - 1)
    };
    (need + block - 1) / block * block
}

/// The seven launches for `rows` rows: `moe_pick9_live.cu`, then the five of [`launches`] but its
/// first, with the count and the order before the products, which read the places of the order in
/// blocks and not the choices.
fn launches_in_order(rows: i64, (up, down, tile, block): (&str, &str, i64, i64)) -> Vec<String> {
    let [_, first, silu_round, second, sum] = launches(rows);
    let (entries, places) = (9 * rows, places(rows, block));
    let after = |of: &str, old: usize, new: usize| {
        let list = |n: usize| format!("after {:?}:", (0..n).collect::<Vec<_>>());
        once(of, &list(old), &list(new))
    };
    let product = |of: &str, build: &str, new: &str, n: i64| {
        let of = once(
            of,
            &format!(
                "{build}_m16_n64_k128_g1_w4_s4_swap_tma [{}, ",
                entries * (n / 64)
            ),
            &format!("{new} [{}, ", places / block * (n / tile)),
        );
        let of = once(
            &of,
            "expert_ids_ptr=picks",
            "sorted_token_ids_ptr=order expert_ids_ptr=block_expert",
        );
        let of = once(&of, "_ptr=filled", "_ptr=padded");
        once(
            &of,
            &format!(" EM={} ", 16 * entries),
            &format!(" EM={places} "),
        )
    };
    let requests = requests(rows);
    vec![
        format!(
            "moe_pick9_live_bf16_h2048_e256_k8 [{rows}, 1, 1] after []: x=x gate=share ids=ids weights=weights live=starts+{} picks=picks \
             weights9=shares rows={rows}",
            4 * requests
        ),
        format!(
            "vllm034_moe_align_i32_e288 [2, 1, 1] after [0]: topk_ids=picks sorted_token_ids=order expert_ids=block_expert \
             total_tokens_post_pad=padded num_experts=257 padded_num_experts=288 experts_per_warp=32 block_size={block} numel={entries} \
             cumsum=ends max_num_tokens_padded={places} topk_num=9"
        ),
        format!(
            "vllm034_moe_sort_i32 [1, {}, 1] after [0, 1]: topk_ids=picks sorted_token_ids=order cumsum_buffer=ends numel={entries} \
             num_experts=257 max_num_tokens_padded={places} topk_num=9",
            (entries + 255) / 256
        ),
        after(&product(&first, "up_naive_k9", up, 1024), 1, 3),
        after(&silu_round, 2, 4),
        after(&product(&second, "dn_naive", down, 2048), 3, 5),
        after(&sum, 4, 6),
    ]
}

/// **In the order: every launch, what each reads and writes, and the value, which is that of a few
/// rows**: the order is no part of it, and a plan takes the same operations in the same order. What
/// the first launch says of the choices, and who asks for it, is the 16-bit fold's, fact for fact.
#[test]
fn the_order_by_expert_changes_the_launches_and_not_the_value() {
    let few = unit(4);
    for (up, wide, tile, block, rows) in IN_ORDER {
        let of = ordered(rows);
        let down = format!("dn_{up}{wide}");
        assert_eq!(
            of.launches(),
            launches_in_order(rows, (&format!("up_k9_{up}"), &down, tile, block)),
            "{rows} rows"
        );
        assert_eq!(of.values(), [value()], "{rows} rows");
        assert_eq!(
            (&of.ops, &of.contract.body),
            (&few.ops, &few.contract.body),
            "{rows} rows"
        );
        let read = |n: usize| of.touches(n)[0].clone();
        assert_eq!(read(0), ["ids", "share", "starts", "weights", "x"]);
        assert_eq!(
            [read(1), read(2)],
            [vec!["picks"], vec!["ends", "order", "picks"]]
        );
        assert_eq!(
            read(3),
            [
                "block_expert",
                "codes",
                "gate_up",
                "gate_up_scales",
                "order",
                "padded",
                "scales"
            ]
        );
        assert_eq!(
            read(5),
            [
                "block_expert",
                "down",
                "down_scales",
                "inner_codes",
                "inner_scales",
                "order",
                "padded",
                "shares"
            ]
        );
        // The last choice of a live row, said once and asked where the choices are read.
        let last = &of.contract.events[0].int_post;
        assert_eq!(last.len(), 1);
        assert!(
            [1, 2]
                .iter()
                .all(|n| of.asks(*n).contains(&sorted(last)[0])),
            "{rows} rows"
        );
        assert!(
            [3, 4, 5, 6]
                .iter()
                .all(|n| !of.asks(*n).contains(&sorted(last)[0])),
            "{rows} rows"
        );
    }
    // Launch for launch: the choices, the count, the order.
    for rows in [8, 32] {
        let (of, dense) = (ordered(rows), ordered_in_16_bits(rows));
        for n in 0..3 {
            assert_eq!(
                of.asks(n).len(),
                dense.asks(n).len(),
                "{rows} rows, launch {n}"
            );
        }
        let words = |of: &Given, n: usize| of.launches()[n].split(": ").nth(1).map(str::to_string);
        for n in 0..3 {
            assert_eq!(words(&of, n), words(&dense, n), "{rows} rows, launch {n}");
        }
    }
}

/// **From 65 rows on: the other kernel for the SiLU and its rounding, and the same value.** It
/// writes the codes and the scales, and nothing else.
#[test]
fn many_rows_take_the_other_kernel_for_the_silu_and_its_rounding() {
    let few = unit(4);
    for rows in MANY {
        let of = many(rows);
        assert_eq!(of.launches(), launches_of_many(rows), "{rows} rows");
        assert_eq!(of.values(), [value()], "{rows} rows");
        assert_eq!(
            (&of.ops, &of.contract.body),
            (&few.ops, &few.contract.body),
            "{rows} rows"
        );
        assert_eq!(of.touches(4)[0], ["halves"], "{rows} rows");
        assert_eq!(
            of.touches(4)[1],
            ["inner_codes", "inner_scales"],
            "{rows} rows"
        );
        assert_eq!(
            of.touches(5)[0],
            [
                "block_expert",
                "down",
                "down_scales",
                "inner_codes",
                "inner_scales",
                "order",
                "padded",
                "shares"
            ]
        );
        let last = &of.contract.events[0].int_post;
        assert_eq!(last.len(), 1);
        assert!(
            [1, 2]
                .iter()
                .all(|n| of.asks(*n).contains(&sorted(last)[0])),
            "{rows} rows"
        );
    }
}

/// Planted in the order, one at a time: each is another list of launches, in its own line alone.
#[test]
fn a_launch_in_the_order_changed_in_one_place_is_named() {
    let good = many(512);
    let another = |name: &str, at: i64| pointer(good.buffer(name), at);
    let faults: [(usize, &str, ArgWire); 10] = [
        // The live rows read one request early: the last request's would name no expert.
        (0, "live", another("starts", 4 * 31)),
        // The router's eight for the nine.
        (1, "topk_ids", another("ids", 0)),
        (5, "topk_weights_ptr", another("weights", 0)),
        // One expert less: the count drops every entry of the shared one, and the map has no matrix
        // for it.
        (1, "num_experts", int(256)),
        (3, "b_desc_shape_0", int(256)),
        // The scales one expert further on; the row's for those of the inner numbers; eight choices
        // rounded and not nine, or two groups of four.
        (3, "b_scale_ptr", another("gate_up_scales", 512)),
        (5, "a_scale_ptr", another("scales", 0)),
        (4, "num_tokens", long(8 * 512)),
        (4, "num_groups", int(2)),
        (6, "stride_token", long(8 * 2048)),
    ];
    let right = good.launches();
    for (event, name, arg) in faults {
        let mut bad = good.clone();
        let at = bad.builds[event]
            .params
            .iter()
            .position(|p| p.name == name)
            .expect("a slot of the build");
        bad.contract.events[event].launches[0].args[at] = arg;
        let differ: Vec<_> = (0..7).filter(|n| bad.launches()[*n] != right[*n]).collect();
        assert_eq!(differ, [event], "{name}");
    }
}

fn in_two(rows: i64) -> Given {
    given!(
        experts_in_two_fp8,
        0,
        rows as usize,
        REQUESTS,
        requests(rows) as usize
    )
    .expect("a contract")
}

/// The six launches: the three that make the lists, in tiles of 128 places, the two of
/// `experts_two.cu`, and the sum of the nine as in the order of many rows. `most` is the room of
/// the lists in tiles, and the codes between the two stand by the places of the order.
fn launches_in_two(rows: i64) -> Vec<String> {
    let tiles = places(rows, 128) / 128;
    let mut all = launches_in_order(
        rows,
        (
            "up_k9_m64_n128_k128_g32_w4_s3_tma",
            "dn_m64_n128_k128_g32_w4_s3_tma",
            128,
            128,
        ),
    );
    let sum = once(
        &all[6],
        "after [0, 1, 2, 3, 4, 5]:",
        "after [0, 1, 2, 3, 4]:",
    );
    all.truncate(3);
    let words = format!("rows={rows} per=9 n_experts=257 most={tiles}");
    all.push(format!(
        "experts_up_fp8_h2048_i512_t128 [132, 1, 1] after [0, 1, 2]: q=codes qs=scales m1=gate_up s1=gate_up_scales places=order \
         experts=block_expert tiles=padded mid=middle mids=middle_scales {words}"
    ));
    all.push(format!(
        "experts_down_fp8_h2048_i512_t128 [132, 1, 1] after [0, 1, 2, 3]: mid=middle mids=middle_scales m2=down s2=down_scales weight=shares \
         places=order experts=block_expert tiles=padded each=each {words}"
    ));
    all.push(sum);
    all
}

/// **Our own two kernels: every launch, and the same value.** What `up` leaves is read by `down`
/// alone, and the results by the sum.
#[test]
fn two_kernels_of_our_own_take_the_place_of_three_and_leave_the_value() {
    let few = unit(4);
    for rows in [512, 768, 8192, 16384] {
        let of = in_two(rows);
        assert_eq!(of.launches(), launches_in_two(rows), "{rows} rows");
        assert_eq!(of.values(), [value()], "{rows} rows");
        assert_eq!(
            (&of.ops, &of.contract.body),
            (&few.ops, &few.contract.body),
            "{rows} rows"
        );
        assert_eq!(
            of.touches(3)[0],
            [
                "block_expert",
                "codes",
                "gate_up",
                "gate_up_scales",
                "order",
                "padded",
                "scales"
            ],
            "{rows} rows"
        );
        assert_eq!(of.touches(3)[1], ["middle", "middle_scales"], "{rows} rows");
        assert_eq!(
            of.touches(4)[0],
            [
                "block_expert",
                "down",
                "down_scales",
                "middle",
                "middle_scales",
                "order",
                "padded",
                "shares"
            ],
            "{rows} rows"
        );
        assert_eq!(of.touches(4)[1], ["each"], "{rows} rows");
        assert_eq!(of.touches(5), [vec!["each"], vec!["out"]], "{rows} rows");
        // The ranges of the three lists by which both find their rows, weights and tiles: asked at
        // each, and said by a launch before it.
        let places = places(rows, 128);
        let count = |by| (by, word(of.buffer("padded"), Int, sum(0, &[])));
        let counted = [
            all(&[], &[], with(size(0), &[count(1)])),
            all(&[], &[], with(size(places), &[count(-1)])),
        ];
        let ranges = [
            named(&of, "order", places, [0, 9 * rows]),
            named(&of, "block_expert", places / 128, [-1, 256]),
            counted,
        ];
        let said: Vec<_> = of.contract.events[..3]
            .iter()
            .flat_map(|e| sorted(&e.int_post))
            .collect();
        for fact in sorted(&ranges.concat()) {
            assert!(said.contains(&fact), "{rows} rows, no launch says {fact}");
            for n in [3, 4] {
                assert!(
                    of.asks(n).contains(&fact),
                    "{rows} rows, launch {n} does not ask {fact}"
                );
            }
        }
    }
}

/// Planted in the two, one at a time: each is another list of launches, in its own line alone.
#[test]
fn a_launch_of_the_two_changed_in_one_place_is_named() {
    let good = in_two(512);
    let another = |name: &str, at: i64| pointer(good.buffer(name), at);
    let faults: [(usize, &str, ArgWire); 9] = [
        // A tile more than the lists have room for; the router's eight for the nine; one expert
        // less: the shared one would be no expert.
        (3, "most", int(292)),
        (3, "per", int(8)),
        (4, "n_experts", int(256)),
        // The scales one expert further on, and the row's for those of the middle.
        (3, "s1", another("gate_up_scales", 512)),
        (4, "mids", another("scales", 0)),
        // The weights of the router's eight; the choices for the order; the rows that `up` read for
        // those that it left.
        (4, "weight", another("weights", 0)),
        (4, "places", another("picks", 0)),
        (4, "mid", another("codes", 0)),
        // Eight results of a token added and not nine.
        (5, "stride_token", long(8 * 2048)),
    ];
    let right = good.launches();
    for (event, name, arg) in faults {
        let mut bad = good.clone();
        let at = bad.builds[event]
            .params
            .iter()
            .position(|p| p.name == name)
            .expect("a slot of the build");
        bad.contract.events[event].launches[0].args[at] = arg;
        let differ: Vec<_> = (0..6).filter(|n| bad.launches()[*n] != right[*n]).collect();
        assert_eq!(differ, [event], "{name}");
    }
}
