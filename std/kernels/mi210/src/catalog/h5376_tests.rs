//! Each variant gives the entry that is named here, asked for by name, since the catalog leaves out
//! what gives an error; and a variant is found by its sizes alone.
use super::*;
use crate::catalog::{Chosen, H5376_PLACES, H5376_TEXT, H5376_TEXT_ONLY};
use crate::places::bucket;
use coral_plan_schema::family::KernelChoice;
use coral_plan_schema::borders::{moved, ExpectedFamilyRanges, ExpectedKernelRanges};

/// The step sizes of a model of this width that is not served.
const SIZES: &[BatchBucketWire] = &[
    bucket(1, 1),
    bucket(4, 4),
    bucket(16, 48),
    bucket(32, 1_536),
];

const ANY: BatchBucketRange = BatchBucketRange::ANY;
const PAIR: &str = "vua_decode_bf16_qh16_g2_d128_p16_s16";
const UNIFIED: &str = "uattn_bf16_qh16_kvh8_d128_p16_w1024_r32";
/// What that model takes: another order than Gemma's, and the small-batch kernel for one row alone.
const OTHER: Chosen = H5376_TEXT.chosen(KernelChoice {
    classes: SIZES,
    preferences: &[
        (PAIR, ANY),
        (UNIFIED, ANY),
        ("wvsplitk_g3_tp2_qkv", ANY.with_tokens(1, 1)),
        ("lt_g3_tp2_qkv", ANY),
        ("lt_g3_tp2_o", ANY),
        ("lt_g3_tp2_down", ANY),
    ],
});

/// The name of `e` without the card's.
fn name(e: KernelEntryWire) -> String {
    e.id.trim_start_matches("coral.mi210/").to_string()
}

/// Every row of the list gives its entry: those that stand alone, and those beside others,
/// whichever a target takes.
#[test]
fn each_row_gives_its_entry() {
    assert_eq!(OTHER.faults(), [""; 0]);
    let beside = [
        PAIR,
        "vua_decode_bf16_qh16_g2_d128_p16_s64",
        "prompts_parted",
        "vua_decode_bf16_qh16_g2_d128_p16_s16_w1024_r32",
        "vua_decode_bf16_qh16_g2_d128_p16_s16_w1024_rows_r32",
        UNIFIED,
        "uattn_bf16_qh16_kvh8_d128_p16_w1024_r32_m128",
        "lt_g3_tp2_qkv",
        "wvsplitk_g3_tp2_qkv",
        "few_rows_g3_tp2_qkv",
        "lt_g3_tp2_o",
        "wvsplitk_g3_tp2_o",
        "few_rows_g3_tp2_o",
        "lt_g3_tp2_down",
        "few_rows_g3_tp2_down",
    ];
    let of: Vec<_> = OTHER
        .alternatives()
        .expect("their entries")
        .into_iter()
        .map(|b| name(b.entry))
        .collect();
    assert_eq!(of, beside);
    let alone = [
        "embed_rows_bf16",
        "embed_rows_bf16.second",
        "scale_rows_bf16_g3.copy",
        "kv_write_bf16_kvh8_d128_p16",
        "ind_2e3ec014.copy",
        "rmsnorm_bf16.copy",
        "ind_8694c5e8",
        "rccl_tree_all_reduce_sum_h5376_bf16",
        "ind_e8dd7a8e.copy",
        "ind_1fbd4e9c.copy",
        "lt_g3_tp2_gate_up",
        "vllm_gelu_tanh_mul_bf16_v8",
        "head_rows_bf16.copy",
        "lt_g3_tp2_head",
        "lt_g3_tp2_head_emitting",
        "rccl_tree_all_gather_w2_vh131104_bf16+logits_permute_bf16_w2_vh131104.rows",
        "rccl_tree_all_gather_w2_vh131104_bf16+logits_permute_bf16_w2_vh131104",
        "sample_bf16.rows",
        "sample_bf16",
        "rccl_tree_all_gather_w2_vh2_i32.rows",
        "rccl_tree_all_gather_w2_vh2_i32",
    ];
    let all: Vec<_> = OTHER.catalog().entries.into_iter().map(name).collect();
    assert_eq!(all[..alone.len()], alone);
    let taken = [
        PAIR,
        UNIFIED,
        "lt_g3_tp2_qkv",
        "wvsplitk_g3_tp2_qkv",
        "lt_g3_tp2_o",
        "lt_g3_tp2_down",
    ];
    assert_eq!(all[alone.len()..], taken);
}

/// **The file holds no size and no preference of a model**: one that is not served gets its own
/// sizes, and the kernels that it takes, from the same list.
#[test]
fn another_model_of_this_width_chooses_for_itself() {
    let c = OTHER.catalog();
    assert_eq!(c.classes_on(2), Some(SIZES));
    let at = |entry: &str| {
        let e = c
            .by_id(&format!("coral.mi210/{entry}"))
            .map(|e| e.covers.buckets.clone());
        e.unwrap_or_default()
            .iter()
            .map(|c| c.tokens)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        (at(PAIR), at(UNIFIED)),
        (vec![1, 4, 48, 1_536], vec![1, 4, 48, 1_536])
    );
    assert_eq!(
        (at("wvsplitk_g3_tp2_qkv"), at("lt_g3_tp2_qkv")),
        (vec![1], vec![4, 48, 1_536])
    );
    assert_eq!(at("lt_g3_tp2_o"), [1, 4, 48, 1_536]);
}

/// **Every call that joins two cards is of the band table of the card's pins**, the tree's: of the
/// text, of the two lists of the text beside pictures, and of the encoder.
#[test]
fn the_calls_are_of_the_targets_own_table() {
    const PROMPTS: KernelChoice<'static> = KernelChoice {
        classes: SIZES.split_at(2).1,
        preferences: &[],
    };
    const WORDS: Chosen = H5376_TEXT_ONLY.chosen(KernelChoice {
        preferences: &[("g3_tp2_attention_unified", ANY)],
        ..PROMPTS
    });
    const PLACES: Chosen = H5376_PLACES.chosen(PROMPTS);
    let all = [
        OTHER.catalog(),
        super::super::picture::catalog(),
        WORDS.catalog(),
        PLACES.catalog(),
    ];
    for (of, at_least) in all.into_iter().zip([5, 2, 3, 3]) {
        let calls: Vec<String> = of
            .entries
            .into_iter()
            .map(|e| e.id)
            .filter(|id| id.contains("/rccl_"))
            .collect();
        assert!(
            calls.len() >= at_least && calls.iter().all(|id| id.contains("/rccl_tree_")),
            "{calls:?}"
        );
    }
}

/// The kernels of the products on each side of every border, with the numbers written out.
#[test]
fn the_kernels_change_at_these_rows() {
    let gate_up = |n: u64| GATE_UP.at(bucket(n, n)).unwrap_or("none");
    assert_eq!([1, 2432, 2433].map(gate_up), ["library", "library", "none"]);
    for (o, few) in [(&QKV, 2), (&O, 2), (&DOWN, 1)] {
        let right = |k: usize, n: u64| o.kernels[k].rules.is_supported(bucket(n, n));
        assert_eq!(
            [1, 2432, 2433].map(|n| right(0, n)),
            [true, true, false],
            "the library"
        );
        assert_eq!(
            [1, 16, 17].map(|n| right(few, n)),
            [true, true, false],
            "the kernel for few rows"
        );
    }
    for o in [&QKV, &O] {
        let right = |n: u64| o.kernels[1].rules.is_supported(bucket(n, n));
        assert_eq!(
            [1, 4, 5].map(right),
            [true, true, false],
            "the small-batch kernel"
        );
    }
    let head = |n: u64| HEAD.at(bucket(n, n)).unwrap_or("none");
    assert_eq!(
        [1, 2, 3, 4, 5].map(head),
        ["small", "small", "small", "small", "library"]
    );
    assert_eq!([32, 256, 257].map(head), ["library", "library", "none"]);
    let picks = |n| HEAD_EMITTING.at(bucket(n, 2048)).unwrap_or("none");
    assert_eq!(
        [1, 32, 256, 257].map(picks),
        ["library", "library", "library", "none"]
    );
}

/// **Every family of this file: the steps at which each kernel is right**, by the rows of its
/// builds, or by the requests where it is over the gathered rows. A family that the table lacks is
/// red too.
#[test]
fn every_family_has_the_borders_written_here() {
    const SMALL: ExpectedKernelRanges<'_> = ("small", &[ANY.with_tokens(1, 4)], ANY);
    const LIBRARY: ExpectedKernelRanges<'_> = ("library", &[ANY.with_tokens(1, 2_432)], ANY);
    const OF_HEAD: ExpectedKernelRanges<'_> = ("library", &[ANY.with_tokens(1, 256)], ANY);
    const OF_PICKS: ExpectedKernelRanges<'_> = ("library", &[ANY.with_requests(1, 256)], ANY);
    const PAIR: ExpectedKernelRanges<'_> = ("pair", &[BatchBucketRange::A_TOKEN_A_REQUEST], ANY);
    let families: [ExpectedFamilyRanges<'_>; 4] = [
        (
            "PAIR_WHOLE",
            &PAIR_WHOLE.kernels,
            &[PAIR, ("pair of several rows", &[ANY], ANY)],
        ),
        ("GATE_UP", &GATE_UP.kernels, &[LIBRARY]),
        ("HEAD", &HEAD.kernels, &[SMALL, OF_HEAD]),
        ("HEAD_EMITTING", &HEAD_EMITTING.kernels, &[OF_PICKS]),
    ];
    assert_eq!(moved(include_str!("h5376.rs"), &families), [""; 0]);
}

/// A kernel of a product is right for the rows for which its contract has a build, at every number
/// of rows up to one more than the longest list has.
#[test]
fn a_product_is_right_where_its_contract_has_a_build() {
    use coral_plan_schema::ids::ParamIxWire;
    let (live, all) = (ParamIxWire(0), ParamIxWire(1));
    let one = |small: bool, (k, n0): (usize, usize), rows: usize| {
        if small {
            variant!(skinny1(live, rows, all), |r| !r.PICKED
                && (r.K, r.N0) == (k, n0))
            .is_ok()
        } else {
            variant!(matmul1(live, rows, all), |r| !r.PICKED
                && (r.K, r.N0) == (k, n0))
            .is_ok()
        }
    };
    let by_input = |k: usize, rows: usize| {
        variant!(matmul1_by_input(live, rows), |r| (r.K, r.N0) == (k, WIDTH)).is_ok()
    };
    for rows in 1..=4097_usize {
        let at = bucket(rows as u64, rows as u64);
        let gate_up = variant!(matmul2_by_input(live, rows), |r| (r.K, r.N0)
            == (WIDTH, MLP))
        .is_ok();
        assert_eq!(
            GATE_UP.kernels[0].is_supported(at),
            gate_up,
            "{rows} rows: gate and up"
        );
        assert_eq!(
            DOWN.kernels[0].rules.is_supported(at),
            by_input(MLP, rows),
            "{rows} rows: down"
        );
        // To 16 rows this project's kernel, on the same weights as the library's.
        let few = |k: usize| {
            variant!(few_rows1_by_input(live, rows), |r| (r.K, r.N0)
                == (k, WIDTH))
            .is_ok()
        };
        let few3 = variant!(few_rows3_by_input(live, rows), |r| (r.K, r.N0)
            == (WIDTH, Q))
        .is_ok();
        let right =
            [&QKV.kernels[2], &O.kernels[2], &DOWN.kernels[1]].map(|k| k.rules.is_supported(at));
        assert_eq!(
            right,
            [few3, few(Q), few(MLP)],
            "{rows} rows: the kernel for few rows"
        );
        // To four rows the small-batch kernel, on the weights as their file has them, and the
        // library on those by input.
        let small = variant!(skinny3(live, rows), |r| (r.K, r.N0) == (WIDTH, Q)).is_ok();
        let library = variant!(matmul3_by_input(live, rows), |r| (r.K, r.N0) == (WIDTH, Q)).is_ok();
        assert_eq!(
            [1, 0].map(|k| QKV.kernels[k].rules.is_supported(at)),
            [small, library],
            "{rows} rows: q, k and v"
        );
        let has = [one(true, (Q, WIDTH), rows), by_input(Q, rows)];
        assert_eq!(
            [1, 0].map(|k| O.kernels[k].rules.is_supported(at)),
            has,
            "{rows} rows: o"
        );
        for (nth, small) in [(0, true), (1, false)] {
            let right = HEAD.kernels[nth].is_supported(at);
            assert_eq!(
                right,
                one(small, (WIDTH, LOGITS), rows),
                "{rows} rows, {}: the head",
                HEAD.kernels[nth].name
            );
        }
        // The gathered rows, one a request.
        let picked = variant!(matmul1(live, rows, all), |r| r.PICKED
            && (r.K, r.N0) == (WIDTH, LOGITS))
        .is_ok();
        let right = HEAD_EMITTING.kernels[0].is_supported(bucket(rows as u64, 4_097));
        assert_eq!(right, picked, "{rows} gathered rows: the head");
    }
}

/// Planted: sizes that no variant has, sizes that two variants have, and more rows than the
/// small-batch kernel holds. A variant's number is never asked for, so none can stand for another.
#[test]
fn sizes_of_no_row_and_of_two_rows_are_refused() {
    const NONE: &str = "no row of the contract has these sizes and a build for so many rows";
    let at = |served: Served, of: BatchBucketWire| served.entry_at(HALF_OUT, &[of]).map(|e| e.id);
    let other = served!(&[HALVES], Some(false), |n| one!(
        n,
        skinny1,
        WIDTH + 1,
        LOGITS,
        false
    ));
    assert_eq!(at(other, bucket(4, 4)), Err(NONE));
    let many = served!(&[HALVES], Some(false), |n| one!(
        n, skinny1, WIDTH, LOGITS, false
    ));
    assert_eq!(at(many, bucket(8, 8)), Err(NONE));
    let either = || {
        served!(&[HALVES], Some(true), |n| {
            let (live, most) = n.live("PICKS")?;
            let rows = n.param("rows")?;
            variant!(matmul1(live, most, rows), |r| (r.K, r.N0)
                == (WIDTH, LOGITS))
        })
    };
    const TWO: &str = "two rows of the contract have these sizes";
    assert_eq!(at(either(), bucket(32, 64)), Err(TWO));
}
