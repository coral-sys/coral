//! DeepSeek-V4-Flash's experts on FP4 weights in Humming's stored form, 64 of 256 on this GPU: what
//! each launch gets, which facts hold, the value, and how much of each table of scales is read, all
//! written here by hand.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#[path = "hand/given.rs"]
mod given;
mod hand;

use coral_kernel_h100::contracts::rows::experts_fp4_tiled::sorted_fp4_experts;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};
use coral_plan_schema::once::cut;
use given::{given, offset, sorted, Given};
use hand::*;
use std::collections::BTreeSet;
use VarWire::Dim;
use WordKindWire::I32 as Int;

/// The words that a product's blocks take turns by: 264 blocks, a tenth more, two each.
const LOCKS: i64 = 580;

/// The requests of a captured step.
const REQS: i64 = 32;

/// The contract's rows for one GPU, and the numbers of rows that each is asked at here: the tile of
/// 40 up to 5 rows, 8 from 6 on, 24 at 512, 40 at 1,024, 56 at 2,048, 112 at 4,096. That last row
/// stands behind the others, one a GPU, from [`WIDE`] on.
const SIZES: [(usize, i64); 14] = [
    (0, 1),
    (0, 5),
    (1, 6),
    (1, 8),
    (2, 2),
    (2, 32),
    (2, 53),
    (3, 48),
    (4, 128),
    (5, 192),
    (6, 512),
    (7, 1024),
    (8, 2048),
    (8, 1025),
];
/// The first of the four rows for steps of 4,096.
const WIDE: usize = 36;
/// DeepGEMM's builds for the last product, from the row for 32 on.
const LAST: [&str; 7] = [
    "b32x32_s16_c1",
    "b64x32_s16_c1",
    "b64x64_s13_c1",
    "b64x96_s10_c1",
    "b128x128_s5_c1",
    "b256x128_s3_c1",
    "b256x128_s3_c2a",
];

/// The contract as a plan has it: the launch that runs once a step, and those that run in every
/// unit.
fn both(nth: usize, rows: i64) -> [Given; 2] {
    let whole = given!(
        sorted_fp4_experts,
        nth,
        rows as usize,
        ParamIxWire(1),
        REQS as usize
    )
    .expect("a contract");
    let (first, rest) = cut(whole.contract.clone(), 1).expect("two contracts");
    let of = |contract, builds: &[_], ops| Given {
        contract,
        builds: builds.to_vec(),
        ops,
        ..whole.clone()
    };
    [
        of(first, &whole.builds[..1], vec![]),
        of(rest, &whole.builds[1..], whole.ops.clone()),
    ]
}
fn unit(nth: usize, rows: i64) -> Given {
    let [_, rest] = both(nth, rows);
    rest
}

/// The last number of a tile: the blocks that the step between the products takes for a row.
/// The ten launches of contract row `nth` of a GPU, which holds `inside` of the 2,048 numbers
/// inside the expert that every word takes, at `rows` rows: the one that says which choices count,
/// then seven from `per_token_group_quant.cu`, `moe_align_sum_kernels.cu`, Humming's `launcher.cpp`
/// and `process_input.h`, and `moe_fused_mul_sum.py`; then that expert's last product, by the build
/// that vLLM takes for so many rows, and the sum of both. `nth`: by the size of a step, as `SIZES`.
fn launches(nth: usize, rows: i64, inside: i64) -> [String; 10] {
    let entries = 6 * rows;
    let small = ("m8_n256_k128_s4", 8, "r8", 264, 4);
    // The row for 4,096 stands behind all others: one a GPU.
    let size = if nth >= WIDE { 9 } else { nth };
    let (tile, block, act, blocks, parts) = [
        ("m40_n128_k128_s4", 40, "r4", 264, 4),
        small,
        small,
        small,
        small,
        small,
        ("m24_n256_k128_s4", 24, "r528", 264, 2),
        ("m40_n256_k128_s4", 40, "r528", 132, 2),
        ("m56_n128_k128_s4", 56, "r528", 132, 2),
        ("m112_n128_k128_s4", 112, "r528", 132, 2),
    ][size];
    let places = if nth == 0 {
        40 * entries
    } else {
        (entries + 64 * (block - 1) + block - 1) / block * block
    };
    let behind = "[0, 1, 2, 3, 4, 5, 6, 7]";
    let last = match nth {
        0 | 1 => format!(
            "dgswab_n4096_k{inside}_b128x16_s8_c1 [132, 1, 1] after {behind}: gmem_d=shared scales_a=shared_down_scale problem_input.shape_n={rows} tensor_map_a=shared_down \
             tensor_map_b=shared_row tensor_map_scales_b=shared_row_scale tensor_map_d=shared"
        ),
        _ => format!(
            "dg1d2d_n4096_k{inside}_{} [132, 1, 1] after {behind}: sfb=shared_down_scale shape_m={rows} shape_n=4096 shape_k={inside} tensor_map_a=shared_row \
             tensor_map_b=shared_down tensor_map_d=shared tensor_map_sfa=shared_row_scale",
            LAST[(size - 2).min(6)]
        ),
    };
    let product = |way: &str,
                   after: &str,
                   [a, w, out, scales]: [&str; 4],
                   [count, top_k]: [i64; 2]| {
        format!(
            "v4_fp4_{way}_ix_{tile} [{blocks}, 1, 1] after {after}: A={a} B={w} C={out} AS={scales} BS={w}_scales BS2=factors sorted_ids_ptr=order \
             expert_ids_ptr=block_expert num_tokens_padded_ptr=padded locks=locks shape_m={count} top_k={top_k}"
        )
    };
    [
        format!("v4_live_choices_i32 [{rows}, 1, 1] after []: ids=ids starts=starts chosen=chosen requests={REQS} top_k=6 experts=256"),
        format!(
            "act8_rm_bf16_e4m3_g128_ue8m0 [{rows}, 1, 1] after [0]: input=x output_q=codes output_s=scales num_groups={} eps={} min_8bit={} max_8bit={} scale_num_rows=32 \
             scale_stride=1",
            32 * rows,
            1e-10f32.to_bits(),
            (-448f32).to_bits(),
            448f32.to_bits(),
        ),
        format!(
            "vllm034_moe_align_i32 [2, 1, 1] after [0, 1]: topk_ids=chosen sorted_token_ids=order expert_ids=block_expert total_tokens_post_pad=padded expert_map=own \
             num_experts=256 padded_num_experts=256 experts_per_warp=32 block_size={block} numel={entries} cumsum=ends max_num_tokens_padded={places} topk_num=6 \
             has_expert_map=1"
        ),
        format!(
            "vllm034_moe_sort_i32 [1, {}, 1] after [0, 1, 2]: topk_ids=chosen sorted_token_ids=order cumsum_buffer=ends expert_map=own numel={entries} num_experts=256 \
             max_num_tokens_padded={places} topk_num=6 has_expert_map=1",
            (entries + 255) / 256
        ),
        product("up", "[0, 1, 2, 3]", ["codes", "gate_up", "halves", "scales"], [rows, 6]),
        format!(
            "v4_silu_fp8_d2048_{act} [{}, 1, 1] after [0, 1, 2, 3, 4]: input=halves output=inner_codes output_scales=inner_scales num_input_rows={entries} \
             num_output_rows={entries} group_scale_stride={entries}",
            parts * entries
        ),
        product("down", "[0, 1, 2, 3, 4, 5]", ["inner_codes", "down", "each", "inner_scales"], [entries, 1]),
        format!(
            "vllm034_moe_mul_sum_bf16_k6_h4096 [{rows}, 1, 1] after [0, 1, 2, 3, 4, 5, 6]: inputs_ptr=each topk_weights_ptr=shares outputs_ptr=routed top_ids_ptr=chosen \
             expert_map_ptr=own stride_m=24576"
        ),
        last,
        format!("v4_shared_add_bf16_h4096 [{rows}, 1, 1] after [0, 1, 2, 3, 4, 5, 6, 7, 8]: routed=routed shared=shared out=out rows={rows}"),
    ]
}

/// The buffers that each launch reads and writes.
const TOUCHES: [[&[&str]; 2]; 10] = [
    [&["ids", "starts"], &["chosen"]],
    [&["x"], &["codes", "scales"]],
    [
        &["chosen", "own"],
        &["block_expert", "ends", "order", "padded"],
    ],
    [&["chosen", "ends", "order", "own"], &["ends", "order"]],
    [
        &[
            "block_expert",
            "codes",
            "factors",
            "gate_up",
            "gate_up_scales",
            "locks",
            "order",
            "padded",
            "scales",
        ],
        &["halves", "locks"],
    ],
    [&["halves"], &["inner_codes", "inner_scales"]],
    [
        &[
            "block_expert",
            "down",
            "down_scales",
            "factors",
            "inner_codes",
            "inner_scales",
            "locks",
            "order",
            "padded",
        ],
        &["each", "locks"],
    ],
    [&["chosen", "each", "own", "shares"], &["routed"]],
    [
        &[
            "shared_down",
            "shared_down_scale",
            "shared_row",
            "shared_row_scale",
        ],
        &["shared"],
    ],
    [&["routed", "shared"], &["out"]],
];

/// That each word of buffer `name` is `value`.
fn all_are(of: &Given, name: &str, words: i64, value: i64) -> Vec<String> {
    let id = |by| (by, word(of.buffer(name), Int, sum(0, &[(1, Dim(0))])));
    let bound = |by, least| all(&[size(words)], &[], with(size(least), &[id(by)]));
    sorted(&[bound(1, -value), bound(-1, value)])
}

/// The value of GPU `gpu`: the sum of the experts from its first one on, and of its `inside` inputs
/// of the last product.
fn value(gpu: usize, inside: i64) -> String {
    let from = 64 * gpu;
    format!(
        "out = coral/rounded-experts-and-product[256 6 4096 2048 10 1 128 33 32 {from} 64 0 1 117 {inside}](x, ids, shares, gate_up, gate_up_scales, down, down_scales, \
         shared_row * shared_row_scale, shared_down * shared_down_scale)"
    )
}

#[test]
fn the_experts_of_a_step_run_in_ten_launches() {
    let wide = (0..4).flat_map(|gpu| [4096, 2049].map(|rows| (gpu, WIDE + gpu, WIDE, rows)));
    let sizes = (0..4).flat_map(|gpu| SIZES.map(|(nth, rows)| (gpu, 9 * gpu + nth, nth, rows)));
    for (gpu, row, nth, rows) in sizes.chain(wide) {
        let of = unit(row, rows);
        assert_eq!(of.launches(), launches(nth, rows, 512));
        for (n, touched) in TOUCHES.iter().enumerate() {
            assert_eq!(of.touches(n), touched.map(<[_]>::to_vec), "launch {n}");
        }
        assert_eq!(of.values(), [value(gpu, 512)]);
        assert_eq!(
            of.ops.len(),
            1,
            "one operation: a GPU's part of the experts and of the product is one sum"
        );
    }
}

/// **The words that a product's blocks take turns by are 0 before each of the two products and
/// behind it**, so that the second and the next unit find them so. The factors are `2^-10`, for
/// both.
#[test]
fn the_locks_are_asked_for_and_stated_as_0() {
    let of = unit(2, 8);
    let (locks, factors) = (
        all_are(&of, "locks", LOCKS, 0),
        all_are(&of, "factors", 64, i64::from(2f32.powi(-10).to_bits())),
    );
    assert!(
        locks.iter().all(|f| of.asks(4).contains(f)),
        "{:#?}",
        of.asks(4)
    );
    for n in [4, 6] {
        assert!(
            factors.iter().all(|f| of.asks(n).contains(f)),
            "launch {n} asks {:#?}",
            of.asks(n)
        );
    }
    let stated: Vec<Vec<String>> = (0..10)
        .map(|n| sorted(&of.contract.events[n].int_post))
        .collect();
    assert_eq!([&stated[4], &stated[6]], [&locks; 2]);
    assert!(
        locks.iter().all(|f| of.asks(6).contains(f)),
        "{:#?}",
        of.asks(6)
    );
    assert!(
        (0..10).all(|n| [0, 2, 3, 4, 6].contains(&n) || stated[n].is_empty()),
        "{stated:#?}"
    );
    // Planted: the fact for one word fewer is another fact.
    assert!(all_are(&of, "locks", LOCKS - 1, 0)
        .iter()
        .all(|f| !of.asks(4).contains(f)));
}

/// **Each number that the count and the sort leave has a range, where it is made and at each launch
/// that is given it.** The place where an expert's entries begin is one of the room's, or its end;
/// the order has an entry or their number, which means none; a block has one of this GPU's 64
/// experts, or -1. By the sizes of each build, and no wider: an order that names one entry more is
/// another fact.
#[test]
fn what_the_count_and_the_sort_leave_is_asked_in_range() {
    let wide = (0..4).map(|gpu| (WIDE + gpu, 112, 4096));
    let tiles = [40, 8, 8, 8, 8, 8, 24, 40, 56];
    for (nth, block, rows) in SIZES
        .map(|(nth, rows)| (nth, tiles[nth], rows))
        .into_iter()
        .chain(wide)
    {
        let of = unit(nth, rows);
        let entries = 6 * rows;
        let places = if nth == 0 {
            40 * entries
        } else {
            (entries + 64 * (block - 1) + block - 1) / block * block
        };
        let ranged = |name: &str, words: i64, least: i64, most: i64| {
            let id = |by| (by, word(of.buffer(name), Int, sum(0, &[(1, Dim(0))])));
            let bound = |by, least| all(&[size(words)], &[], with(size(least), &[id(by)]));
            [bound(1, -least), bound(-1, most)]
        };
        let first = |by, least| {
            all(
                &[],
                &[],
                with(
                    size(least),
                    &[(by, word(of.buffer("padded"), Int, sum(0, &[])))],
                ),
            )
        };
        let (ends, order) = (
            ranged("ends", 257, 0, places),
            ranged("order", places, 0, entries),
        );
        let (experts, padded) = (
            ranged("block_expert", places / block, -1, 63),
            [first(1, 0), first(-1, places)],
        );
        let of_all = |all: &[&[AssertWire; 2]]| {
            sorted(
                &all.iter()
                    .flat_map(|two| two.iter().cloned())
                    .collect::<Vec<_>>(),
            )
        };
        let stated = |n: usize| sorted(&of.contract.events[n].int_post);
        assert_eq!(
            stated(2),
            of_all(&[&ends, &order, &experts, &padded]),
            "row {nth}, {rows} rows"
        );
        assert_eq!(stated(3), of_all(&[&order]), "row {nth}, {rows} rows");
        for (n, asked) in [
            (3, of_all(&[&ends, &order])),
            (4, of_all(&[&order, &experts, &padded])),
            (6, of_all(&[&order, &experts, &padded])),
        ] {
            assert!(
                asked.iter().all(|f| of.asks(n).contains(f)),
                "launch {n} of row {nth} asks {:#?}",
                of.asks(n)
            );
        }
        // Planted: one entry more, and an expert that is another GPU's.
        for more in [
            ranged("order", places, 0, entries + 1),
            ranged("block_expert", places / block, -1, 64),
        ] {
            assert!(
                !of.asks(4).contains(&sorted(&more[1..])[0])
                    && !of.asks(6).contains(&sorted(&more[1..])[0])
            );
        }
    }
}

/// The facts of `all` that speak of buffer `name`, with its name for its number: two contracts
/// number their buffers apart.
fn about(of: &Given, all: &[String], name: &str) -> BTreeSet<String> {
    let number = format!("{:?}", BufferIxWire(of.buffer(name)));
    all.iter()
        .filter(|f| f.contains(&number))
        .map(|f| f.replace(&number, name))
        .collect()
}

/// **One launch a step writes the three tables that no step changes, and leaves of each word what
/// the experts' kernels ask of it**: the locks, the place of each expert among this GPU's, the
/// factors. The host sends none of them. It is the same at every size of a step, so the units of a
/// step have one.
#[test]
fn one_launch_a_step_leaves_what_the_experts_ask() {
    let tables = ["locks", "own", "factors"];
    let gives = |gpu: usize| {
        let [first, _] = both(9 * gpu + 2, 8);
        // A number that is 0 is not written in a launch's line.
        let from = if gpu == 0 {
            String::new()
        } else {
            format!("from={} ", 64 * gpu)
        };
        let constants = format!(
            "v4_expert_constants_i32 [1, 1, 1] after []: locks=locks own=own factors=factors num_locks=580 experts=256 {from}count=64 factor={}",
            2f32.powi(-10).to_bits()
        );
        assert_eq!(first.launches(), [constants]);
        assert_eq!(first.touches(0), [vec![], vec!["factors", "locks", "own"]]);
        assert!(
            first.contract.inputs.is_empty()
                && first.contract.outputs.is_empty()
                && first.contract.body.is_empty()
        );
        let left = sorted(&first.contract.events[0].int_post);
        tables.map(|name| about(&first, &left, name))
    };
    let asks = |gpu: usize| {
        let experts = unit(9 * gpu + 2, 8);
        let asked: Vec<String> = (0..10).flat_map(|n| experts.asks(n)).collect();
        tables.map(|name| about(&experts, &asked, name))
    };
    for gpu in 0..4 {
        assert!(asks(gpu).iter().all(|facts| !facts.is_empty()));
        assert_eq!(asks(gpu), gives(gpu), "GPU {gpu}");
        for (nth, rows) in SIZES {
            let [first, _] = both(9 * gpu + nth, rows);
            let left = sorted(&first.contract.events[0].int_post);
            assert_eq!(
                tables.map(|name| about(&first, &left, name)),
                gives(gpu),
                "GPU {gpu} at {rows} rows"
            );
        }
    }
    // Planted: what one GPU's launch leaves is not what the next one's experts ask.
    assert_ne!(asks(1)[1], gives(0)[1]);
}

/// **A scale of the operation is the byte that stands at its number**:
/// `coral_op_quant::humming::card_scales` says which row and group that is, and the kernels read it
/// there.
#[test]
fn each_scale_is_the_byte_at_its_number() {
    let of = unit(2, 2);
    for (name, count) in [
        ("gate_up_scales", 64 * 4096 * 128),
        ("down_scales", 64 * 4096 * 64),
    ] {
        let input = of
            .contract
            .inputs
            .iter()
            .find(|i| of.name(i.view.cells[0].buffer.0) == name)
            .expect("an input");
        assert_eq!(
            input.view.bounds[2].constant, count,
            "{name}: a scale for each group of each row"
        );
        for e in [0, 1, 4097, count - 1] {
            assert_eq!(offset(&input.view.cells[0].offset, &[0, 0, e]), e, "{name}");
        }
    }
}

/// **The choices that come in are asked to be numbers of experts**, 0 to 255, by the one launch
/// that reads them: the operation has no value for a row whose choices all name none. And each
/// number that the launches behind read is one of the 256 experts, or -1 for none. **The rows in
/// use are those before the start behind the last request's**: the contract asks that they are the
/// step's rows, so a row of no request has no expert and each row in use keeps its own.
#[test]
fn the_choices_are_asked_to_be_experts_and_held_in_range() {
    for rows in [1, 8] {
        let of = unit(2, rows);
        let entries = 6 * rows;
        let id = |by| (by, word(of.buffer("chosen"), Int, sum(0, &[(1, Dim(0))])));
        let bound = |by, least| all(&[size(entries)], &[], with(size(least), &[id(by)]));
        let ranged = sorted(&[bound(1, 1), bound(-1, 255)]);
        assert_eq!(sorted(&of.contract.events[0].int_post), ranged);
        for n in [2, 3, 7] {
            assert!(
                ranged.iter().all(|f| of.asks(n).contains(f)),
                "launch {n} asks {:#?}",
                of.asks(n)
            );
        }
        let came = |by| (by, word(of.buffer("ids"), Int, sum(0, &[(1, Dim(0))])));
        let expert = |by, least| all(&[size(entries)], &[], with(size(least), &[came(by)]));
        let experts = sorted(&[expert(1, 0), expert(-1, 255)]);
        assert!(
            experts.iter().all(|f| of.asks(0).contains(f)),
            "{:#?}",
            of.asks(0)
        );
        assert_eq!(about(&of, &of.asks(0), "ids").len(), 2);
        let behind: Vec<String> = (1..10).flat_map(|n| of.asks(n)).collect();
        assert!(
            about(&of, &behind, "ids").is_empty(),
            "a later launch asks of the choices as they came: {behind:#?}"
        );
        let starts = about(&of, &of.asks(0), "starts");
        assert_eq!(
            starts.len(),
            2,
            "the start behind the last request is the number of rows: {starts:#?}"
        );
        let last = format!("constant: {REQS}");
        assert!(starts.iter().all(|f| f.contains(&last)), "{starts:#?}");
    }
}

/// Planted, one at a time: each is another list of launches, in its own line alone.
#[test]
fn a_launch_changed_in_one_place_is_named() {
    let good = unit(2, 8);
    let another = |name: &str| pointer(good.buffer(name), 0);
    let faults: [(usize, &str, ArgWire); 17] = [
        // Up's scales for down; the first rounding's scales for the second's.
        (6, "BS", another("gate_up_scales")),
        (6, "AS", another("scales")),
        (4, "B", another("down")),
        // The second product's rows are a step's choices, and its list has them one by one.
        (6, "shape_m", int(8)),
        (6, "top_k", int(6)),
        (4, "top_k", int(1)),
        // A GPU's own experts without the table that says which they are.
        (2, "expert_map", ArgWire::Null),
        (7, "expert_map_ptr", ArgWire::Null),
        (7, "topk_weights_ptr", another("ids")),
        // The choices as they came; one number more let through; the rows of all requests but the
        // last.
        (2, "topk_ids", another("ids")),
        (7, "top_ids_ptr", another("ids")),
        (0, "experts", int(257)),
        (0, "requests", int(REQS - 1)),
        // The other expert's row where its matrix belongs, and the chosen experts' scales for its
        // own; the sum of one thing twice.
        (8, "tensor_map_b", another("shared_row")),
        (8, "sfb", another("shared_row_scale")),
        (8, "tensor_map_sfa", another("scales")),
        (9, "shared", another("routed")),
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
        let differ: Vec<_> = (0..10)
            .filter(|n| bad.launches()[*n] != right[*n])
            .collect();
        assert_eq!(differ, [event], "{name}");
    }
}
