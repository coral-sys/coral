//! The contracts of Qwen3.6's experts on one GPU: what each kernel gets, written by hand from its
//! manifest and source, at the rows that a contract takes; and that a launch changed in one place
//! is another list.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#[path = "hand/given.rs"]
mod given;
mod hand;

use coral_kernel_h100::contracts::rows::experts::{
    few_rows_experts_034, folded_experts, router, router_bf16,
};
use coral_kernel_h100::contracts::rows::experts_folded_sorted::folded_sorted_experts;
use coral_plan_schema::data::*;
use given::{given, offset, sorted, Given};
use hand::*;
use VarWire::{Dim, Param};
use WordKindWire::I32 as Int;

/// A model's experts, and the builds that run them.
struct Model {
    experts: i64,
    top_k: i64,
    inner: i64,
    /// The products' builds, the outputs of a tile, the activation's build and the sum's.
    products: [&'static str; 2],
    tile: i64,
    silu: &'static str,
    sum: &'static str,
}

const fn qwen36(products: [&'static str; 2], tile: i64) -> Model {
    let (silu, sum) = (
        "vllm034_silu_and_mul_bf16_v8_b64",
        "vllm034_moe_sum_bf16_k8",
    );
    Model {
        experts: 256,
        top_k: 8,
        inner: 512,
        products,
        tile,
        silu,
        sum,
    }
}

const QWEN36: [Model; 3] = [
    qwen36(
        [
            "q36_bf16_up_naive_m16_n32_k64_g1_w4_s4",
            "q36_bf16_dn_naive_m16_n32_k64_g1_w4_s4",
        ],
        32,
    ),
    qwen36(
        [
            "q36_bf16_up_naive_m16_n32_k64_g1_w4_s3",
            "q36_bf16_dn_naive_m16_n32_k64_g1_w4_s3",
        ],
        32,
    ),
    qwen36(
        [
            "q36_bf16_up_naive_m16_n128_k128_g1_w8_s3",
            "q36_bf16_dn_naive_m16_n128_k128_g1_w8_s3",
        ],
        128,
    ),
];

/// A row's width.
const HIDDEN: i64 = 2048;

impl Model {
    /// The four launches for `rows` rows, from `fused_moe.py`, `activation_kernels.cu` and
    /// `moe_align_sum_kernels.cu`.
    fn launches(&self, rows: i64) -> [String; 4] {
        let (entries, inner) = (self.top_k * rows, self.inner);
        let product = |build: &str, after: &str, [k, n]: [i64; 2], buffers: &str| {
            format!(
                "{build} [{}, 1, 1] after {after}: {buffers} num_tokens_post_padded_ptr=filled N={n} K={k} EM={} \
                 num_valid_tokens={entries} stride_am={k} stride_be={} stride_bn={k} stride_cm={n}",
                entries * (n / self.tile),
                16 * entries,
                n * k,
            )
        };
        let up = "a_ptr=x b_ptr=gate_up c_ptr=halves expert_ids_ptr=ids";
        let down = "a_ptr=inner b_ptr=down c_ptr=each topk_weights_ptr=weights expert_ids_ptr=ids";
        [
            product(self.products[0], "[]", [HIDDEN, 2 * inner], up),
            format!(
                "{} [{entries}, 1, 1] after [0]: out=inner input=halves d={inner} alpha={}",
                self.silu,
                1f32.to_bits()
            ),
            product(self.products[1], "[0, 1]", [inner, HIDDEN], down),
            format!(
                "{} [{rows}, 1, 1] after [0, 1, 2]: out=out input=each num_tokens={rows} d={HIDDEN} stride_token={} \
                 stride_topk={HIDDEN}",
                self.sum,
                self.top_k * HIDDEN
            ),
        ]
    }

    /// The sum as a formula over the buffers.
    fn value(&self) -> String {
        let (e, k, m) = (self.experts, self.top_k, self.inner);
        let (pair, cut) = (2 * m * HIDDEN, m * HIDDEN);
        let half = |from| {
            let weights = format!("coral/slice[{e} {pair} {from} {cut}](gate_up)");
            format!("coral/expert-product[{e} {k} {HIDDEN} {m} 0 0 {e} 1 0](x, ids, {weights})")
        };
        let inner = format!("coral/gated-silu[{} 0]({}, {})", k * m, half(0), half(cut));
        let each =
            format!("coral/expert-product[{e} {k} {m} {HIDDEN} 1 0 {e} 1 0]({inner}, ids, down)");
        format!("out = coral/expert-sum[{k} {HIDDEN} 0](weights, {each})")
    }

    /// What both products ask: every entry of the captured rows names one of the experts, the count
    /// is at least all their lanes, and the live rows are among the captured ones.
    fn asks(&self, of: &Given, rows: i64) -> Vec<String> {
        let id = |by| (by, word(of.buffer("ids"), Int, sum(0, &[(1, Dim(0))])));
        let count = (1, word(of.buffer("filled"), Int, size(0)));
        let entries = self.top_k * rows;
        let facts = [
            all(&[size(entries)], &[], with(size(0), &[id(1)])),
            all(
                &[size(entries)],
                &[],
                with(size(self.experts - 1), &[id(-1)]),
            ),
            all(&[], &[], with(size(-16 * entries), &[count])),
        ];
        sorted(&[&within(ROWS, 0, rows)[..], &facts].concat())
    }

    /// Holds `of` to all of it.
    fn check(&self, of: &Given, rows: i64) {
        assert_eq!(of.launches(), self.launches(rows));
        assert_eq!(
            [of.asks(0), of.asks(2)],
            [self.asks(of, rows), self.asks(of, rows)]
        );
        assert_eq!(
            [of.asks(1), of.asks(3)],
            [(); 2].map(|()| sorted(&within(ROWS, 0, rows)))
        );
        assert_eq!(
            of.touches(0),
            [vec!["filled", "gate_up", "ids", "x"], vec!["halves"]]
        );
        assert_eq!(of.touches(1), [vec!["halves"], vec!["inner"]]);
        assert_eq!(
            of.touches(2),
            [
                vec!["down", "filled", "ids", "inner", "weights"],
                vec!["each"]
            ]
        );
        assert_eq!(of.touches(3), [vec!["each"], vec!["out"]]);
        assert_eq!(of.values(), [self.value()]);
    }
}

#[test]
fn the_experts_of_a_few_rows_are_launched_as_their_sources_say() {
    for rows in 1..=8 {
        for (nth, model) in QWEN36.iter().enumerate() {
            model.check(
                &given!(few_rows_experts_034, nth, rows as usize).expect("a contract"),
                rows,
            );
        }
    }
}

/// vLLM's rule: without an order by expert, four times the entries are at most the experts.
#[test]
fn a_row_too_many_has_no_contract() {
    let refused = Some("a condition of constants is false, or is none of constants");
    for nth in 0..QWEN36.len() {
        assert_eq!(given!(few_rows_experts_034, nth, 9).err(), refused);
    }
}

/// The places that vLLM makes room for (`moe_align_block_size.py`), in whole blocks.
fn places(m: &Model, block: i64, rows: i64) -> i64 {
    let picks = m.top_k * rows;
    let most = picks + m.experts * (block - 1);
    let most = if picks < m.experts {
        most.min(picks * block)
    } else {
        most
    };
    (most + block - 1) / block * block
}

/// The six launches of `m` in the order by expert, from `moe_align_sum_kernels.cu`, `fused_moe.py`
/// and `activation_kernels.cu`.
fn in_order(m: &Model, block: i64, rows: i64) -> [String; 6] {
    let (picks, places, inner) = (m.top_k * rows, places(m, block, rows), m.inner);
    let product = |build: &str, after: &str, [k, n]: [i64; 2], [head, weights]: [&str; 2]| {
        format!(
            "{build} [{}, 1, 1] after {after}: {head}{weights} sorted_token_ids_ptr=order expert_ids_ptr=block_expert \
             num_tokens_post_padded_ptr=padded N={n} K={k} EM={places} num_valid_tokens={picks} stride_am={k} stride_be={} \
             stride_bn={k} stride_cm={n}",
            places / block * (n / m.tile),
            n * k,
        )
    };
    let tail = |of: String, from: &str, to: &str| of.replacen(from, to, 1);
    let [_, silu, _, sum] = m.launches(rows);
    [
        format!(
            "vllm034_moe_align_i32 [2, 1, 1] after []: topk_ids=ids sorted_token_ids=order expert_ids=block_expert \
             total_tokens_post_pad=padded num_experts={e} padded_num_experts={e} experts_per_warp=32 block_size={block} \
             numel={picks} cumsum=ends max_num_tokens_padded={places} topk_num={}",
            m.top_k,
            e = m.experts,
        ),
        format!(
            "vllm034_moe_sort_i32 [1, {}, 1] after [0]: topk_ids=ids sorted_token_ids=order cumsum_buffer=ends numel={picks} \
             num_experts={} max_num_tokens_padded={places} topk_num={}",
            (picks + 255) / 256,
            m.experts,
            m.top_k,
        ),
        product(m.products[0], "[0, 1]", [HIDDEN, 2 * inner], ["a_ptr=x b_ptr=gate_up c_ptr=halves", ""]),
        tail(silu, "after [0]", "after [0, 1, 2]"),
        product(
            m.products[1],
            "[0, 1, 2, 3]",
            [inner, HIDDEN],
            ["a_ptr=inner b_ptr=down c_ptr=each", " topk_weights_ptr=weights"],
        ),
        tail(sum, "after [0, 1, 2]", "after [0, 1, 2, 3, 4]"),
    ]
}

/// An expert's entries end in a block of their own, whatever the entries are: the room is enough
/// where every expert has one entry more than whole blocks, and where every entry has an expert of
/// its own.
#[test]
fn the_order_has_room_for_the_worst_step() {
    for (m, block) in &FOLDED_SORTED {
        for rows in 1..=1100 {
            let (picks, blocks) = (m.top_k * rows, |c: i64| (c + block - 1) / block * block);
            // `experts` have entries: one each, and the rest goes in whole blocks to the first;
            // what is left over goes there too.
            let worst = (1..=m.experts.min(picks)).map(|with| {
                let rest = picks - with;
                (with - 1) * blocks(1) + blocks(1 + rest)
            });
            let worst = worst.max().expect("an expert");
            assert!(
                worst <= places(m, *block, rows),
                "{rows} rows need {worst} places"
            );
        }
    }
}

/// What a router leaves: every entry of the captured rows names one of the experts, and those of a
/// row differ.
fn left(of: &Given, rows: i64, [experts, top_k]: [i64; 2]) -> Vec<String> {
    let id = |by| (by, word(of.buffer("ids"), Int, sum(0, &[(1, Dim(0))])));
    let choice = (
        1,
        word(
            of.buffer("ids"),
            Int,
            sum(0, &[(top_k, Dim(0)), (1, Dim(1))]),
        ),
    );
    sorted(&[
        all(&[size(top_k * rows)], &[], with(size(0), &[id(1)])),
        all(
            &[size(top_k * rows)],
            &[],
            with(size(experts - 1), &[id(-1)]),
        ),
        AssertWire::Distinct {
            rank: 2,
            bounds: vec![size(rows), size(top_k)],
            guards: vec![],
            value: with(sum(0, &[(experts, Dim(0))]), &[choice]),
        },
    ])
}

#[test]
fn the_routers_are_launched_as_their_source_says() {
    let one = 1f64.to_bits();
    let check = |of: Given,
                 build: &str,
                 rows: usize,
                 lanes: usize,
                 [experts, top_k, normalized]: [i64; 3]| {
        let renormalize = if normalized == 1 {
            "renormalize=1 "
        } else {
            ""
        };
        assert_eq!(
            of.launches(),
            [format!(
                "{build} [{}, 1, 1] after []: input=logits output=weights num_rows={rows} indices=ids source_rows=source \
                 k={top_k} end_expert={experts} {renormalize}routed_scaling_factor={one}",
                rows.div_ceil(lanes)
            )]
        );
        let ids = format!("coral/expert-choice[{experts} {top_k} 0 1 1](logits)");
        let weights = format!(
            "weights = coral/expert-weights[{experts} {top_k} 0 {normalized} 1 1 1](logits, {ids})"
        );
        assert_eq!(of.values(), [format!("ids = {ids}"), weights]);
        assert_eq!(
            sorted(&of.contract.events[0].int_post),
            left(&of, rows as i64, [experts, top_k])
        );
    };
    for rows in [1, 4, 5, 8, 9, 32, 2048] {
        let of = given!(router, 0, rows).expect("a contract");
        check(of, "vllm034_topk_softmax_f32_e64", rows, 8, [64, 6, 0]);
        let of = given!(router_bf16, 0, rows).expect("a contract");
        check(of, "vllm034_topk_softmax_bf16_e256", rows, 4, [256, 8, 1]);
    }
}

/// Planted, one at a time: what a wrong row, expert, matrix or stale number would come from. Each
/// is another list of launches, in its own line alone.
#[test]
fn a_launch_changed_in_one_place_is_named() {
    let good = given!(few_rows_experts_034, 0, 2).expect("a contract");
    let slot = |of: &Given, event: usize, name: &str| {
        of.builds[event]
            .params
            .iter()
            .position(|p| p.name == name)
            .expect("a slot of the build")
    };
    let another = |of: &Given, name: &str, at: i64| pointer(of.buffer(name), at);
    let faults: [(usize, &str, ArgWire); 7] = [
        // The expert of the next entry; the row's gate weights where the down weights belong;
        // another row's numbers.
        (0, "expert_ids_ptr", another(&good, "ids", 4)),
        (2, "b_ptr", another(&good, "gate_up", 0)),
        (0, "a_ptr", another(&good, "x", 4096)),
        // Up for gate; the share of the next entry; the row itself where the experts' results
        // belong.
        (1, "input", another(&good, "halves", 1024)),
        (2, "topk_weights_ptr", another(&good, "weights", 4)),
        (3, "input", another(&good, "x", 0)),
        // A sum over the wrong entries.
        (3, "stride_token", long(7 * 2048)),
    ];
    let right = good.launches();
    for (event, name, arg) in faults {
        let mut bad = good.clone();
        let at = slot(&bad, event, name);
        bad.contract.events[event].launches[0].args[at] = arg;
        let differ: Vec<_> = (0..4).filter(|n| bad.launches()[*n] != right[*n]).collect();
        assert_eq!(differ, [event], "{name}");
    }
}

/// Planted: the up weights as the gate and the gate weights as the up. The launches are the same,
/// so the value alone can name it.
#[test]
fn gate_and_up_exchanged_is_another_value() {
    for good in [2, 8].map(|rows| given!(few_rows_experts_034, 0, rows).expect("a contract")) {
        let mut bad = good.clone();
        let gated = |n: &&mut BodyNodeWire| good.ops[n.op as usize].0 == "coral/gated-silu";
        bad.contract
            .body
            .iter_mut()
            .find(gated)
            .expect("the activation")
            .args
            .reverse();
        assert_eq!(bad.launches(), good.launches());
        assert_ne!(bad.values(), good.values());
    }
}

/// Qwen3.6's experts with the shared one as number 256 of the same product, for `rows` rows: what
/// differs from [`Model`] by hand.
struct Folded {
    /// The products' builds, and the outputs of a tile.
    products: [&'static str; 2],
    tile: i64,
}

const FOLDED: [Folded; 2] = [
    Folded {
        products: [
            "q36_bf16_up_naive_k9_m16_n32_k64_g1_w4_s4",
            "q36_bf16_dn_naive_m16_n32_k64_g1_w4_s4",
        ],
        tile: 32,
    },
    Folded {
        products: [
            "q36_bf16_up_naive_k9_m16_n32_k64_g1_w4_s3",
            "q36_bf16_dn_naive_m16_n32_k64_g1_w4_s3",
        ],
        tile: 32,
    },
];

/// The most requests of a step of `rows` rows: a row each, and 32 at most.
fn requests(rows: i64) -> i64 {
    rows.min(32)
}

/// The two counts of a step, as every launch asks them.
fn counts(rows: i64) -> Vec<AssertWire> {
    [within(ROWS, 0, rows), within(REQUESTS, 0, requests(rows))].concat()
}

/// That the word behind the starts of the requests is no less than the live rows.
fn no_live_row_left_out(of: &Given, rows: i64) -> AssertWire {
    let count = word(of.buffer("starts"), Int, size(requests(rows)));
    all(&[], &[], with(sum(0, &[(-1, Param(ROWS))]), &[(1, count)]))
}

/// Row `nth` of the folded experts for `rows` rows.
fn folded_at(nth: usize, rows: i64) -> Result<Given, &'static str> {
    given!(
        folded_experts,
        nth,
        rows as usize,
        REQUESTS,
        requests(rows) as usize
    )
}

impl Folded {
    /// The five launches: `moe_pick9_live.cu`, which finds the number of live rows behind the
    /// starts of the requests, then those of [`Model::launches`] with 9 entries a row, the lists
    /// that the first one wrote.
    fn launches(&self, rows: i64) -> Vec<String> {
        let entries = 9 * rows;
        let product = |build: &str, after: &str, [k, n]: [i64; 2], buffers: &str| {
            format!(
                "{build} [{}, 1, 1] after {after}: {buffers} num_tokens_post_padded_ptr=filled N={n} K={k} EM={} \
                 num_valid_tokens={entries} stride_am={k} stride_be={} stride_bn={k} stride_cm={n}",
                entries * (n / self.tile),
                16 * entries,
                n * k,
            )
        };
        vec![
            format!(
                "moe_pick9_kept_bf16_h2048_e256_k8 [{rows}, 1, 1] after []: x=x gate=share ids=ids weights=weights \
                 live=starts+{} picks=picks weights9=shares rows={rows}",
                4 * requests(rows)
            ),
            product(self.products[0], "[0]", [2048, 1024], "a_ptr=x b_ptr=gate_up c_ptr=halves expert_ids_ptr=picks"),
            format!(
                "vllm034_silu_and_mul_bf16_v8_b64 [{entries}, 1, 1] after [0, 1]: out=inner input=halves d=512 alpha={}",
                1f32.to_bits()
            ),
            product(
                self.products[1],
                "[0, 1, 2]",
                [512, 2048],
                "a_ptr=inner b_ptr=down c_ptr=each topk_weights_ptr=shares expert_ids_ptr=picks",
            ),
            format!(
                "vllm034_moe_sum_bf16_k9 [{rows}, 1, 1] after [0, 1, 2, 3]: out=out input=each num_tokens={rows} d=2048 \
                 stride_token=18432 stride_topk=2048"
            ),
        ]
    }

    /// The value: the routed experts' sum as [`Model::value`] has it, and the shared expert's,
    /// whose weights lie behind theirs.
    fn value() -> String {
        // Bytes of bf16: 256 experts of 1024 x 2048, then 512 x 2048; 256 of 2048 x 512.
        let (gates, ups, downs) = (1_073_741_824, 1_073_741_824 + 2_097_152, 536_870_912);
        let routed = QWEN36[0].value();
        let routed = routed.strip_prefix("out = ").expect("a value of `out`");
        let half = |first: i64| format!("coral/matmul[1 512 2048 0](x, gate_up+{first})");
        let inner = format!("coral/gated-silu[512 0]({}, {})", half(gates), half(ups));
        let down = format!("coral/matmul[1 2048 512 0]({inner}, down+{downs})");
        let shared =
            format!("coral/gated-sigmoid[1 2048 0](coral/matmul[1 1 2048 1](x, share), {down})");
        format!("out = coral/add[2048 2 0]({routed}, {shared})")
    }

    /// That each of `entries` words of buffer `name` is at least `least` and at most `most`.
    fn named(of: &Given, name: &str, entries: i64, [least, most]: [i64; 2]) -> [AssertWire; 2] {
        let id = |by| (by, word(of.buffer(name), Int, sum(0, &[(1, Dim(0))])));
        [
            all(&[size(entries)], &[], with(size(-least), &[id(1)])),
            all(&[size(entries)], &[], with(size(most), &[id(-1)])),
        ]
    }

    /// Holds `of` to all of it.
    fn check(&self, of: &Given, rows: i64) {
        assert_eq!(of.launches(), self.launches(rows));
        assert_eq!(of.values(), [Folded::value()]);
        assert_eq!(
            of.contract.body.len(),
            14,
            "the nodes of the model's graph from the cuts of the weights to the last sum"
        );
        let live = &counts(rows)[..];
        // The router's facts, of every captured row, and that no live row is left out; and the one
        // fact of all nine choices, an expert or -1, in the words in which it is asked for.
        let picks = Folded::named(of, "picks", 9 * rows, [-1, 256]);
        let first = [
            live,
            &Folded::named(of, "ids", 8 * rows, [0, 255]),
            &[no_live_row_left_out(of, rows)],
        ]
        .concat();
        assert_eq!(of.asks(0), sorted(&first));
        // And that a row's last choice is the largest: 256, the shared expert.
        let last = word(of.buffer("picks"), Int, sum(8, &[(9, Dim(0))]));
        let last = all(&[size(rows)], &[], with(size(-256), &[(1, last)]));
        assert_eq!(
            sorted(&of.contract.events[0].int_post),
            sorted(&[&picks[..], std::slice::from_ref(&last)].concat())
        );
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
        assert_eq!([of.asks(2), of.asks(4)], [sorted(live), sorted(live)]);
        assert!(
            of.contract.events[1..]
                .iter()
                .all(|e| e.int_post.is_empty()),
            "one launch states a fact"
        );
        // One launch writes the choices and their weights, and each other buffer.
        assert_eq!(
            of.touches(0),
            [
                vec!["ids", "share", "starts", "weights", "x"],
                vec!["picks", "shares"]
            ]
        );
        assert_eq!(
            of.touches(1),
            [vec!["filled", "gate_up", "picks", "x"], vec!["halves"]]
        );
        assert_eq!(of.touches(2), [vec!["halves"], vec!["inner"]]);
        assert_eq!(
            of.touches(3),
            [
                vec!["down", "filled", "inner", "picks", "shares"],
                vec!["each"]
            ]
        );
        assert_eq!(of.touches(4), [vec!["each"], vec!["out"]]);
    }
}

#[test]
fn the_shared_expert_runs_as_number_256_of_the_routed_ones() {
    for rows in 1..=8 {
        for (nth, model) in FOLDED.iter().enumerate() {
            model.check(&folded_at(nth, rows).expect("a contract"), rows);
        }
    }
}

/// Whether `fact`, a bound of one word over one list of places, stands where the word's buffer
/// holds `words`.
fn stands(fact: &AssertWire, words: &[i64]) -> bool {
    let AssertWire::AllHold {
        rank: 1,
        bounds,
        guards,
        conclusion,
    } = fact
    else {
        panic!("another fact: {fact:?}")
    };
    let ([(by, word)], true) = (&conclusion.words[..], guards.is_empty()) else {
        panic!("another fact: {fact:?}")
    };
    (0..bounds[0].constant).all(|r| {
        let at = offset(&with(word.index.clone(), &[]), &[r]);
        conclusion.linear.constant + by * words[at as usize] >= 0
    })
}

/// What the first launch states of the choices, held against what `moe_pick9_live.cu` writes: the
/// router's eight as they are, or -1 in a row without a request, then 256. Planted: the second fact
/// one place further left, where the router's last choice stands, and a kernel that writes another
/// expert at the end.
#[test]
fn the_last_choice_of_a_row_is_the_largest() {
    let rows = 8;
    let of = folded_at(0, rows as i64).expect("a contract");
    let written = |last: i64| -> Vec<i64> {
        // The last three rows have no request.
        let of_row = |r: i64| {
            (0..8)
                .map(move |k| {
                    if r < 5 {
                        255 - (r * 37 + k * 31) % 256
                    } else {
                        -1
                    }
                })
                .chain([last])
        };
        (0..rows as i64).flat_map(of_row).collect()
    };
    let facts = &of.contract.events[0].int_post;
    assert_eq!(
        facts.len(),
        3,
        "both ends of the range, and the last choice"
    );
    assert!(facts.iter().all(|f| stands(f, &written(256))));
    for other in [0, 255, 257] {
        assert!(
            !facts.iter().all(|f| stands(f, &written(other))),
            "the last choice is {other}"
        );
    }
    let mut moved = facts.clone();
    for f in &mut moved {
        let AssertWire::AllHold { conclusion, .. } = f else {
            continue;
        };
        let index = &mut conclusion.words[0].1.index;
        index.constant = if index.constant == 8 {
            7
        } else {
            index.constant
        };
    }
    assert_ne!(moved, *facts);
    assert!(!moved.iter().all(|f| stands(f, &written(256))));
}

/// vLLM's rule by the router's own numbers, 256 and 8: eight rows have a contract, a ninth has
/// none.
#[test]
fn a_ninth_row_of_folded_experts_has_no_contract() {
    for nth in 0..FOLDED.len() {
        assert!(folded_at(nth, 8).is_ok());
        assert_eq!(
            folded_at(nth, 9).err(),
            Some("a condition of constants is false, or is none of constants")
        );
    }
}

/// Planted, one at a time: what would leave the shared expert out, take another one's matrix or
/// weight, or lose a choice. Each is another list of launches, in its own line alone.
#[test]
fn a_folded_launch_changed_in_one_place_is_named() {
    let good = folded_at(0, 2).expect("a contract");
    let another = |name: &str, at: i64| pointer(good.buffer(name), at);
    let faults: [(usize, &str, ArgWire); 10] = [
        // The live rows read one request early: the last request's would name no routed expert.
        (0, "live", another("starts", 4)),
        // The router's eight in place of the nine, for the matrix and for the weight; the next
        // entry's choice.
        (1, "expert_ids_ptr", another("ids", 0)),
        (3, "topk_weights_ptr", another("weights", 0)),
        (3, "expert_ids_ptr", another("picks", 4)),
        // The weights one expert off: number 256 would be the end of the buffer, and 255 the shared
        // one.
        (1, "b_ptr", another("gate_up", 4_194_304)),
        (3, "b_ptr", another("down", 2_097_152)),
        // Past the gate's one row; eight choices a row in the sum; the sum from the second choice
        // on; the router's list one word off.
        (0, "gate", another("share", 4096)),
        (4, "stride_token", long(8 * 2048)),
        (4, "input", another("each", 4096)),
        (0, "ids", another("ids", 4)),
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

/// Planted: two values of the body exchanged. The launches are the same, so the value alone can
/// name it: the shared expert's gate rows for its up rows, which the macros do not see, and the
/// routed ones'; the shared product through the routed down weights.
#[test]
fn pieces_of_the_folded_weights_exchanged_are_another_value() {
    let good = folded_at(1, 8).expect("a contract");
    let of = |id: &str| -> Vec<usize> {
        let nodes = good.contract.body.iter().enumerate();
        nodes
            .filter(|(_, n)| good.ops[n.op as usize].0 == id)
            .map(|(i, _)| i)
            .collect()
    };
    // The products of the shared expert: gate, up, down, and the gate's number.
    let products = of("coral/matmul");
    assert_eq!((products.len(), of("coral/gated-silu").len()), (4, 2));
    let mut faults: Vec<(&str, ContractWire)> = vec![];
    let mut plant = |what, change: &dyn Fn(&mut Vec<BodyNodeWire>)| {
        let mut bad = good.contract.clone();
        change(&mut bad.body);
        faults.push((what, bad));
    };
    for n in of("coral/gated-silu") {
        plant("gate and up exchanged", &|body| body[n].args.reverse());
    }
    plant("the shared gate's rows used for the up rows", &|body| {
        body[products[1]] = body[products[0]].clone()
    });
    plant("the routed sum twice and the shared one never", &|body| {
        let add = body.len() - 1;
        body[add].args[1] = body[add].args[0].clone();
    });
    let down = of("coral/expert-product")[2];
    plant("the shared result from the routed down weights", &|body| {
        body[products[2]].args[1] = body[down].args[2].clone();
    });
    for (what, contract) in faults {
        let bad = Given {
            contract,
            ..good.clone()
        };
        assert_eq!(bad.launches(), good.launches(), "{what}");
        assert_ne!(bad.values(), good.values(), "{what}");
    }
}

/// The folded experts of more rows: the products' builds with 9 choices a row in vLLM's order by
/// expert, 257 matrices, and the lanes of their tiles.
const FOLDED_SORTED: [(Model, i64); 4] = [
    (
        folded(
            [
                "q36_bf16_up_k9_m16_n32_k128_g1_w4_s2",
                "q36_bf16_dn_m16_n32_k128_g1_w4_s2",
            ],
            32,
        ),
        16,
    ),
    (
        folded(
            [
                "q36_bf16_up_k9_m32_n128_k128_g1_w8_s3",
                "q36_bf16_dn_m32_n128_k128_g1_w8_s3",
            ],
            128,
        ),
        32,
    ),
    (
        folded(
            [
                "q36_bf16_up_k9_m128_n128_k64_g16_w8_s3",
                "q36_bf16_dn_m128_n128_k64_g16_w8_s3",
            ],
            128,
        ),
        128,
    ),
    (
        folded(
            [
                "q36_bf16_up_k9_m16_n128_k128_g1_w8_s3",
                "q36_bf16_dn_m16_n128_k128_g1_w8_s3",
            ],
            128,
        ),
        16,
    ),
];

const fn folded(products: [&'static str; 2], tile: i64) -> Model {
    Model {
        experts: 257,
        top_k: 9,
        sum: "vllm034_moe_sum_bf16_k9",
        ..qwen36(products, tile)
    }
}

/// Row `nth` of the folded experts in their order for `rows` rows.
fn ordered_at(nth: usize, rows: i64) -> Result<Given, &'static str> {
    given!(
        folded_sorted_experts,
        nth,
        rows as usize,
        REQUESTS,
        requests(rows) as usize
    )
}

/// What the first launch says of the choices, and each launch that reads them asks: the last one of
/// each live row is 256 or more.
fn last_of_live(of: &Given) -> AssertWire {
    all(
        &[live(ROWS)],
        &[],
        with(
            size(-256),
            &[(1, word(of.buffer("picks"), Int, sum(8, &[(9, Dim(0))])))],
        ),
    )
}

/// The seven launches: `moe_pick9_live.cu`, which finds the number of live rows behind the starts
/// of the requests, then the six of [`in_order`] behind it, for its lists of nine. The count goes
/// by 32 experts a warp, so 257 are counted as 288.
fn folded_in_order(m: &Model, block: i64, rows: i64) -> Vec<String> {
    let once = |of: String, from: &str, to: &str| {
        assert_eq!(of.matches(from).count(), 1, "{from} in {of}");
        of.replacen(from, to, 1)
    };
    let [count, order, up, silu, down, sum] = in_order(m, block, rows);
    let count = once(
        count,
        "vllm034_moe_align_i32 ",
        "vllm034_moe_align_i32_e288 ",
    );
    let count = once(count, "padded_num_experts=257 ", "padded_num_experts=288 ");
    let six = [
        once(count, "topk_ids=ids", "topk_ids=picks"),
        once(order, "topk_ids=ids", "topk_ids=picks"),
        up,
        silu,
        once(down, "topk_weights_ptr=weights", "topk_weights_ptr=shares"),
        sum,
    ];
    let behind = six.into_iter().enumerate().map(|(n, of)| {
        let after = |to: usize| format!("after {:?}:", (0..to).collect::<Vec<_>>());
        once(of, &after(n), &after(n + 1))
    });
    let first = once(
        FOLDED[0].launches(rows)[0].clone(),
        "moe_pick9_kept_",
        "moe_pick9_live_",
    );
    std::iter::once(first).chain(behind).collect()
}

/// Every launch, what it asks and touches, and the value, which is that of the few rows: the order
/// is no part of it, and a plan takes the same operations in the same order.
#[test]
fn the_folded_experts_in_their_order_are_launched_as_their_sources_say() {
    let rows = [
        vec![29, 32, 40],
        vec![32, 385, 512, 768, 8192],
        vec![512, 1793, 2048, 2560],
        vec![1, 7, 8, 12, 28],
    ];
    let few = folded_at(0, 8).expect("a contract");
    for (nth, ((m, block), rows)) in FOLDED_SORTED.iter().zip(rows).enumerate() {
        for rows in rows {
            let of = ordered_at(nth, rows).expect("a contract");
            assert_eq!(
                of.launches(),
                folded_in_order(m, *block, rows),
                "{rows} rows"
            );
            assert_eq!(of.values(), [Folded::value()]);
            assert_eq!(
                (&of.ops, &of.contract.body),
                (&few.ops, &few.contract.body),
                "{rows} rows"
            );
            let live = &counts(rows)[..];
            // The router's facts where its lists are read, and that no live row is left out; no
            // launch asks for a bound of the nine from above.
            let no_fewer = no_live_row_left_out(&of, rows);
            assert_eq!(
                of.asks(0),
                sorted(
                    &[
                        live,
                        &Folded::named(&of, "ids", 8 * rows, [0, 255]),
                        &[no_fewer]
                    ]
                    .concat()
                )
            );
            let last = last_of_live(&of);
            assert_eq!(of.contract.events[0].int_post, std::slice::from_ref(&last));
            let asked = sorted(&[live, &[last]].concat());
            assert_eq!(
                [of.asks(1), of.asks(2)],
                [asked.clone(), asked],
                "{rows} rows"
            );
            for n in 3..7 {
                assert_eq!(of.asks(n), sorted(live), "launch {n}, {rows} rows");
            }
            assert!(
                of.contract.events[1..]
                    .iter()
                    .all(|e| e.int_post.is_empty()),
                "one launch states a fact"
            );
            assert_eq!(
                of.touches(0),
                [
                    vec!["ids", "share", "starts", "weights", "x"],
                    vec!["picks", "shares"]
                ]
            );
            assert_eq!(
                of.touches(1),
                [
                    vec!["picks"],
                    vec!["block_expert", "ends", "order", "padded"]
                ]
            );
            assert_eq!(
                of.touches(2),
                [vec!["ends", "order", "picks"], vec!["ends", "order"]]
            );
            assert_eq!(
                of.touches(3),
                [
                    vec!["block_expert", "gate_up", "order", "padded", "x"],
                    vec!["halves"]
                ]
            );
            assert_eq!(of.touches(4), [vec!["halves"], vec!["inner"]]);
            let read = vec!["block_expert", "down", "inner", "order", "padded", "shares"];
            assert_eq!(of.touches(5), [read, vec!["each"]]);
            assert_eq!(of.touches(6), [vec!["each"], vec!["out"]]);
        }
    }
}

/// Planted, one at a time: what would leave the shared expert out, count it in another's place, or
/// take another weight. Each is another list of launches, in its own line alone.
#[test]
fn a_folded_launch_in_the_order_changed_in_one_place_is_named() {
    let good = ordered_at(1, 512).expect("a contract");
    let places = places(&FOLDED_SORTED[1].0, 32, 512);
    let another = |name: &str, at: i64| pointer(good.buffer(name), at);
    let faults: [(usize, &str, ArgWire); 22] = [
        // The live rows read one request early: the last request's would name no expert.
        (0, "live", another("starts", 4 * 31)),
        // The router's eight in place of the nine, for the count, for the order and for the weight.
        (1, "topk_ids", another("ids", 0)),
        (2, "topk_ids", another("ids", 0)),
        (5, "topk_weights_ptr", another("weights", 0)),
        // One expert less: the count, or the order, drops every entry of the shared one.
        (1, "num_experts", int(256)),
        (2, "num_experts", int(256)),
        // Room for the counts of 256 alone, and for the entries of eight choices.
        (1, "padded_num_experts", int(256)),
        (2, "numel", long(8 * 512)),
        // The weights one expert off, and eight choices a row in the sum.
        (3, "b_ptr", another("gate_up", 4_194_304)),
        (6, "stride_token", long(8 * 2048)),
        // Room for a block less than the count may fill; the product stops a block early.
        (1, "max_num_tokens_padded", int(places - 32)),
        (3, "EM", int(places - 32)),
        // Entries that nobody counts, or that get no place.
        (1, "numel", long(9 * 511)),
        (2, "numel", long(9 * 511)),
        // A filled-up place names a number that the product takes for an entry.
        (3, "num_valid_tokens", int(9 * 512 + 1)),
        // The expert of the next block; the order one place on; the ends for the count of places.
        (5, "expert_ids_ptr", another("block_expert", 4)),
        (5, "sorted_token_ids_ptr", another("order", 4)),
        (3, "num_tokens_post_padded_ptr", another("ends", 0)),
        // Blocks of half the product's: some hold two experts.
        (1, "block_size", int(16)),
        // The matrix of the other product; the share of the next entry; the up half as the gate's.
        (3, "b_ptr", another("down", 0)),
        (5, "topk_weights_ptr", another("shares", 4)),
        (4, "input", another("halves", 1024)),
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

/// What the fold in the order says of its choices, held against what `moe_pick9_live.cu` writes for
/// 5 live rows of 8: the router's eight as they are, then 256, and -1 nine times in the other
/// three. Planted: a live row taken for one without a request, and another expert at a live row's
/// end. A row without a request that keeps its choices breaks nothing: its result is nobody's.
#[test]
fn a_live_row_without_its_choices_breaks_what_the_order_is_told() {
    let of = ordered_at(3, 8).expect("a contract");
    let written = |used: i64, last: i64| -> Vec<i64> {
        let row = |r: i64| {
            (0..8)
                .map(move |k| 255 - (r * 37 + k * 31) % 256)
                .chain([last])
        };
        (0..8)
            .flat_map(|r| row(r).map(move |id| if r < used { id } else { -1 }))
            .collect()
    };
    let AssertWire::AllHold { conclusion, .. } = last_of_live(&of) else {
        panic!("another fact")
    };
    let index = with(conclusion.words[0].1.index.clone(), &[]);
    let stands = |used: i64, words: &[i64]| {
        (0..used).all(|r| conclusion.linear.constant + words[offset(&index, &[r]) as usize] >= 0)
    };
    for used in 0..=8 {
        assert!(
            stands(used, &written(used, 256)) && stands(used, &written(8, 256)),
            "{used} live rows"
        );
    }
    assert!(
        !stands(5, &written(4, 256)),
        "a live row without its choices"
    );
    assert!(
        !stands(5, &written(5, 255)),
        "the last routed expert in the shared one's place"
    );
}
