//! The places after Llama's with their step sizes written out, and the borders of every family: a
//! rule or a list that moves is red here. Llama's places are in `tests/attention.rs`.
use super::*;
use coral_plan_schema::borders::{moved, ExpectedFamilyRanges};

/// The sizes of a place, `(requests, rows)`.
type Sizes = &'static [(u64, u64)];

const TOKENS_32: Sizes = &[(1, 1), (2, 2), (4, 4), (8, 8), (32, 32)];
const PIECES_OF_TWO: Sizes = &[(32, 512), (32, 2_048)];
const ALL: Sizes = &[
    (1, 1),
    (2, 2),
    (4, 4),
    (8, 8),
    (32, 512),
    (32, 2_048),
    (32, 32),
];
const EMITTING: Sizes = &[(2, 2), (4, 4), (8, 8), (32, 512), (32, 2_048), (32, 32)];

/// The step sizes of Qwen3.6's servers on 16-bit weights, for the places that have none of their
/// own.
const QWEN: [BatchBucketWire; 7] = [
    class(1, 1),
    class(2, 2),
    class(4, 4),
    class(8, 8),
    class(32, 512),
    class(32, 2_048),
    class(32, 32),
];

/// Those of its servers on FP8 weights: every size at which one has kernels, and those of the
/// server that tries draft tokens.
#[rustfmt::skip]
const FP8: [BatchBucketWire; 21] = [
    class(1, 1), class(2, 2), class(3, 3), class(4, 4), class(7, 7), class(8, 8), class(16, 16), class(24, 24), class(32, 32),
    class(32, 64), class(32, 96), class(32, 512), class(32, 768), class(32, 1_024), class(32, 1_280), class(32, 2_048), class(32, 4_096),
    class(32, 6_144), class(32, 8_192), class(32, 12_288), class(32, 16_384),
];

/// The latter with a request's keys in one part from 513 rows on, and with the norm's three builds.
const IN_ONE_PART: KernelChoice<'static> = KernelChoice {
    classes: &FP8,
    preferences: &[
        ("flash_rows", ANY.with_tokens(513, u64::MAX)),
        ("pieces beside draft tokens", ANY.with_tokens(65, u64::MAX)),
        ("recurrent_norm, 1 row a block", ANY.with_tokens(1, 264)),
        ("recurrent_norm, 2 rows a block", ANY.with_tokens(1, 528)),
        ("recurrent_norm, 4 rows a block", ANY),
    ],
};

/// Which of Qwen3.6's step sizes a place of its takes, and a size with a request more than its
/// contracts have room for that none takes.
#[test]
fn each_place_takes_these_of_qwens_step_sizes() {
    #[rustfmt::skip]
    let places: [(&str, EntrySteps, PartPatternWire, Sizes); 6] = [
        ("UP_TO_32_ROWS", UP_TO_32_ROWS, WHOLE, TOKENS_32),
        ("IN_PIECES", IN_PIECES, WHOLE, PIECES_OF_TWO),
        ("UP_TO_32_AND_PIECES", UP_TO_32_AND_PIECES, WHOLE, ALL),
        ("EMITTING_AND_PIECES", EMITTING_AND_PIECES, WHOLE, EMITTING),
        ("ONE_GPU_MIXED", ONE_GPU_MIXED, WHOLE, PIECES_OF_TWO),
        ("TWO_GPU_MIXED_COPY", TWO_GPU_MIXED_COPY, COPY, PIECES_OF_TWO),
    ];
    let more: Vec<_> = QWEN
        .iter()
        .map(|c| class(KEPT_PICKS as u64 + 1, c.tokens.max(33)))
        .collect();
    for (name, place, part, sizes) in places {
        let taken = |of: &[BatchBucketWire]| place.among(of).sizes();
        assert_eq!(
            taken(&QWEN)
                .iter()
                .map(|r| (r.requests, r.tokens))
                .collect::<Vec<_>>(),
            sizes,
            "{name}"
        );
        assert_eq!(taken(&more), [], "{name}");
        let place = place.among(&QWEN[..]);
        assert_eq!(
            place.step_sizes(&|_| Err(NO_BUILD)),
            Ok(vec![]),
            "{name}: a size that its contract has no build for"
        );
        // Any other reason comes back with the first size that it is given for.
        let refused = place.step_sizes(&|c| {
            if c == place.sizes()[0] {
                Err("why")
            } else {
                Ok(())
            }
        });
        assert_eq!(
            refused,
            Err(NoEntry {
                at: Some(place.sizes()[0]),
                why: "why"
            }),
            "{name}"
        );
        assert_eq!(place.part(), part, "{name}");
    }
}

/// Which of the FP8 checkpoint's step sizes each of its kernels takes that has a build or a text
/// for some rows alone, and which have draft tokens beside a prompt.
#[test]
fn each_place_takes_these_of_the_fp8_step_sizes() {
    #[rustfmt::skip]
    let places: [(&str, EntrySteps, Sizes); 11] = [
        ("a row a request", EntrySteps::kernel(FP8_RUNS, "a row a request"), &[(1, 1), (2, 2), (3, 3), (4, 4), (7, 7), (8, 8), (16, 16), (24, 24), (32, 32)]),
        ("pieces", EntrySteps::kernel(FP8_RUNS, "pieces"), &[(32, 64), (32, 96), (32, 512), (32, 768), (32, 1_024), (32, 1_280), (32, 2_048)]),
        ("pieces of 4096 rows", EntrySteps::kernel(FP8_RUNS, "pieces of 4096 rows"), &[(32, 4_096)]),
        ("pieces of 6144 rows", EntrySteps::kernel(FP8_RUNS, "pieces of 6144 rows"), &[(32, 6_144)]),
        ("pieces of 8192 rows", EntrySteps::kernel(FP8_RUNS, "pieces of 8192 rows"), &[(32, 8_192)]),
        ("pieces of 12288 rows", EntrySteps::kernel(FP8_RUNS, "pieces of 12288 rows"), &[(32, 12_288)]),
        ("pieces of 16384 rows", EntrySteps::kernel(FP8_RUNS, "pieces of 16384 rows"), &[(32, 16_384)]),
        ("1 row a block", EntrySteps::kernel(FP8_NORM, "recurrent_norm, 1 row a block"), &[(1, 1), (2, 2), (3, 3), (4, 4), (7, 7), (8, 8), (16, 16), (24, 24), (32, 32), (32, 64), (32, 96)]),
        ("2 rows a block", EntrySteps::kernel(FP8_NORM, "recurrent_norm, 2 rows a block"), &[(32, 512)]),
        ("4 rows a block", EntrySteps::kernel(FP8_NORM, "recurrent_norm, 4 rows a block"), &[(32, 768), (32, 1_024), (32, 1_280), (32, 2_048), (32, 4_096), (32, 6_144), (32, 8_192), (32, 12_288), (32, 16_384)]),
        ("flash_rows", EntrySteps::kernel(FP8_ATTENTION, "flash_rows"), &[(32, 768), (32, 1_024), (32, 1_280), (32, 2_048), (32, 4_096), (32, 6_144), (32, 8_192), (32, 12_288), (32, 16_384)]),
    ];
    for (name, place, sizes) in places {
        let taken = place.among(IN_ONE_PART).sizes();
        assert_eq!(
            taken
                .iter()
                .map(|r| (r.requests, r.tokens))
                .collect::<Vec<_>>(),
            sizes,
            "{name}"
        );
    }
    let beside: Vec<_> = EntrySteps::kernel(FP8_PIECES, "pieces beside draft tokens")
        .among(IN_ONE_PART)
        .sizes()
        .iter()
        .map(|c| c.tokens)
        .collect();
    assert_eq!(
        beside,
        [96, 512, 768, 1_024, 1_280, 2_048, 4_096, 6_144, 8_192, 12_288, 16_384]
    );
}

const ANY: BatchBucketRange = BatchBucketRange::ANY;
const EACH: BatchBucketRange = BatchBucketRange::A_TOKEN_A_REQUEST;

/// **Every family of `places.rs`: the steps at which each kernel is right, and those of them at
/// which it is taken**, by the numbers of its contract and of its builds. FlashAttention-3's
/// schedule has 31 requests on a block of 32 threads and 62 on one of 64.
#[rustfmt::skip]
const FAMILIES: [ExpectedFamilyRanges<'static>; 19] = [
    ("EXPERT_TILES", &EXPERT_TILES.kernels, &[
        ("2 rows", &[rows(1, 3)], ANY),
        ("4 rows", &[rows(4, 6)], ANY),
        ("8 rows", &[rows(7, 8)], ANY),
        ("32 rows", &[rows(29, 40)], ANY),
        ("512 rows", &[rows(385, 768)], ANY),
        ("2048 rows", &[rows(1_793, 2_560)], ANY),
    ]),
    ("FP8_PRODUCT_IN_2", &FP8_PRODUCT_IN_2.kernels, &[
        ("recurrent_in, few rows", &[ANY], ANY),
        ("recurrent_in, 32 rows", &[ANY], ANY),
        ("recurrent_in, 64 rows", &[ANY], ANY),
        ("recurrent_in, 96 rows", &[ANY], ANY),
        ("recurrent_in, 512 rows", &[ANY], ANY),
        ("recurrent_in, 4096 rows", &[ANY], ANY),
    ]),
    ("FP8_PRODUCT_IN_3", &FP8_PRODUCT_IN_3.kernels, &[
        ("attention_in, few rows", &[ANY], ANY),
        ("attention_in, 32 rows", &[ANY], ANY),
        ("attention_in, 64 rows", &[ANY], ANY),
        ("attention_in, 96 rows", &[ANY], ANY),
        ("attention_in, 512 rows", &[ANY], ANY),
        ("attention_in, 2048 rows", &[ANY], ANY),
        ("attention_in, 4096 rows", &[ANY], ANY),
    ]),
    ("FP8_PRODUCT_OUT", &FP8_PRODUCT_OUT.kernels, &[
        ("layer_out, few rows", &[ANY], ANY),
        ("layer_out, 32 rows", &[ANY], ANY),
        ("layer_out, 64 rows", &[ANY], ANY),
        ("layer_out, 96 rows", &[ANY], ANY),
        ("layer_out, 512 rows", &[ANY], ANY),
        ("layer_out, 1024 rows", &[ANY], ANY),
        ("layer_out, 2048 rows", &[ANY], ANY),
        ("layer_out, 4096 rows", &[ANY], ANY),
    ]),
    ("FP8_EXPERTS", &FP8_EXPERTS.kernels, &[
        ("experts, no order", &[rows(1, 7)], ANY),
        ("experts, 8 rows", &[ANY], ANY),
        ("experts, 64 rows", &[ANY], ANY),
        ("experts, more rows", &[ANY], ANY),
    ]),
    ("FP8_RUNS", &FP8_RUNS.kernels, &[
        ("a row a request", &[EACH], ANY),
        ("pieces", &[ANY.with_requests(1, 32).with_tokens(33, 2_048)], ANY),
        ("pieces of 4096 rows", &[ANY.with_requests(1, 32).with_tokens(4_096, 4_096)], ANY),
        ("pieces of 6144 rows", &[ANY.with_requests(1, 32).with_tokens(6_144, 6_144)], ANY),
        ("pieces of 8192 rows", &[ANY.with_requests(1, 32).with_tokens(8_192, 8_192)], ANY),
        ("pieces of 12288 rows", &[ANY.with_requests(1, 32).with_tokens(12_288, 12_288)], ANY),
        ("pieces of 16384 rows", &[ANY.with_requests(1, 32).with_tokens(16_384, 16_384)], ANY),
    ]),
    ("FP8_PIECES", &FP8_PIECES.kernels, &[
        ("pieces alone", &[ANY.with_requests(1, 32).with_tokens(33, 16_384)], ANY),
        ("pieces beside draft tokens", &[ANY.with_requests(1, 32).with_tokens(33, 16_384)], ANY),
    ]),
    ("FP8_BESIDE", &FP8_BESIDE.kernels, &[
        ("conv_beside", &[ANY.with_requests(1, 32).with_tokens(33, 2_048)], ANY),
        ("conv_beside_4096", &[ANY.with_requests(1, 32).with_tokens(4_096, 4_096)], ANY),
        ("conv_beside_6144", &[ANY.with_requests(1, 32).with_tokens(6_144, 6_144)], ANY),
        ("conv_beside_8192", &[ANY.with_requests(1, 32).with_tokens(8_192, 8_192)], ANY),
        ("conv_beside_12288", &[ANY.with_requests(1, 32).with_tokens(12_288, 12_288)], ANY),
        ("conv_beside_16384", &[ANY.with_requests(1, 32).with_tokens(16_384, 16_384)], ANY),
    ]),
    ("FP8_NORM", &FP8_NORM.kernels, &[
        ("recurrent_norm, 1 row a block", &[ANY], ANY),
        ("recurrent_norm, 2 rows a block", &[ANY], ANY),
        ("recurrent_norm, 4 rows a block", &[ANY], ANY),
    ]),
    ("FP8_ATTENTION", &FP8_ATTENTION.kernels, &[
        ("fa3_prepare_varlen_w1.r1", &[ANY.with_requests(1, 1).with_tokens(1, 1)], ANY),
        ("fa3_prepare_varlen_w1.r2", &[ANY.with_requests(2, 2).with_tokens(2, 2)], ANY),
        ("fa3_prepare_varlen_w1.r3", &[ANY.with_requests(3, 31).with_tokens(3, 3)], ANY),
        ("fa3_prepare_varlen_w1.r4", &[ANY.with_requests(3, 31).with_tokens(4, 4)], ANY),
        ("fa3_prepare_varlen_w1.r7", &[ANY.with_requests(3, 31).with_tokens(7, 7)], ANY),
        ("fa3_prepare_varlen_w1.r8", &[ANY.with_requests(3, 31).with_tokens(8, 8)], ANY),
        ("fa3_prepare_varlen_w1.r16", &[ANY.with_requests(3, 31).with_tokens(16, 16)], ANY),
        ("fa3_prepare_varlen_w1.r24", &[ANY.with_requests(3, 31).with_tokens(24, 24)], ANY),
        ("fa3_prepare_varlen_w2.r32", &[ANY.with_requests(3, 62).with_tokens(32, 32)], ANY),
        ("fa3_prepare_varlen_w2.r64", &[ANY.with_requests(3, 62).with_tokens(64, 64)], ANY),
        ("fa3_prepare_varlen_w2.r96", &[ANY.with_requests(3, 62).with_tokens(96, 96)], ANY),
        ("fa3_prepare_varlen_w2.r512", &[ANY.with_requests(3, 62).with_tokens(512, 512)], ANY),
        ("flash_rows", &[ANY.with_requests(1, 62)], ANY),
    ]),
    ("SIX_PIECES_ATTENTION", &SIX_PIECES_ATTENTION.kernels, &[
        ("latent_split_1", &[EACH.with_requests(1, 1).with_tokens(1, 1)], ANY),
        ("latent_split_2", &[EACH.with_requests(2, 2).with_tokens(2, 2)], ANY),
        ("latent_split_3", &[EACH.with_requests(3, 31).with_tokens(3, 3)], ANY),
        ("latent_split_4", &[EACH.with_requests(3, 31).with_tokens(4, 4)], ANY),
        ("latent_split_8", &[EACH.with_requests(3, 31).with_tokens(8, 8)], ANY),
        ("latent_split_16", &[EACH.with_requests(3, 31).with_tokens(16, 16)], ANY),
        ("latent_split_24", &[EACH.with_requests(3, 31).with_tokens(24, 24)], ANY),
        ("latent_split_32", &[EACH.with_requests(3, 62).with_tokens(32, 32)], ANY),
        ("latent_drafts_2", &[ANY.with_requests(1, 1).with_tokens(2, 2)], ANY),
        ("latent_drafts_4", &[ANY.with_requests(3, 31).with_tokens(4, 4)], ANY),
        ("latent_drafts_8", &[ANY.with_requests(3, 31).with_tokens(8, 8)], ANY),
        ("latent_drafts_16", &[ANY.with_requests(3, 31).with_tokens(16, 16)], ANY),
        ("latent_drafts_24", &[ANY.with_requests(3, 31).with_tokens(24, 24)], ANY),
        ("latent_drafts_32", &[ANY.with_requests(3, 31).with_tokens(32, 32)], ANY),
        ("latent_drafts_48", &[ANY.with_requests(3, 62).with_tokens(48, 48)], ANY),
        ("latent_drafts_64", &[ANY.with_requests(3, 62).with_tokens(64, 64)], ANY),
        ("latent_drafts_96", &[ANY.with_requests(3, 62).with_tokens(96, 96)], ANY),
        ("latent_drafts_128", &[ANY.with_requests(3, 62).with_tokens(128, 128)], ANY),
        ("latent_rows_256", &[ANY.with_requests(3, 62).with_tokens(256, 256)], ANY),
        ("latent_rows_512", &[ANY.with_requests(3, 62).with_tokens(512, 512)], ANY),
        ("latent_rows_768", &[ANY.with_requests(3, 62).with_tokens(768, 768)], ANY),
        ("latent_rows_1024", &[ANY.with_requests(3, 62).with_tokens(1_024, 1_024)], ANY),
        ("latent_rows_1536", &[ANY.with_requests(3, 62).with_tokens(1_536, 1_536)], ANY),
        ("latent_rows_2048", &[ANY.with_requests(3, 62).with_tokens(2_048, 2_048)], ANY),
        ("latent_rows_4096", &[ANY.with_requests(3, 62).with_tokens(4_096, 4_096)], ANY),
        ("latent_rows_8192", &[ANY.with_requests(3, 62).with_tokens(8_192, 8_192)], ANY),
        ("latent_rows_16384", &[ANY.with_requests(3, 62).with_tokens(16_384, 16_384)], ANY),
    ]),
    ("SIX_PIECES_ROW", &SIX_PIECES_ROW.kernels, &[
        ("one row", &[rows(1, 512)], ANY),
        ("a row each", &[rows(513, 16_384)], ANY),
    ]),
    ("SIX_PIECES_EXPERTS", &SIX_PIECES_EXPERTS.kernels, &[
        ("halved_experts_live_1", &[rows(1, 1)], ANY),
        ("halved_experts_live_2", &[rows(2, 2)], ANY),
        ("halved_experts_live_3", &[rows(3, 3)], ANY),
        ("halved_experts_live_4", &[rows(4, 4)], ANY),
        ("halved_experts_live_8", &[rows(8, 8)], ANY),
        ("halved_experts_live_16", &[rows(16, 16)], ANY),
        ("halved_experts_live_24", &[rows(24, 24)], ANY),
        ("halved_experts_live_32", &[rows(32, 32)], ANY),
        ("halved_experts_live_48", &[rows(48, 48)], ANY),
        ("halved_experts_live_64", &[rows(64, 64)], ANY),
        ("halved_experts_live_96", &[rows(96, 96)], ANY),
        ("halved_experts_live_128", &[rows(128, 128)], ANY),
        ("halved_experts_live_256", &[rows(256, 256)], ANY),
        ("halved_experts_live_512", &[rows(512, 512)], ANY),
        ("halved_experts_live_768", &[rows(768, 768)], ANY),
        ("halved_experts_live_1024", &[rows(1_024, 1_024)], ANY),
        ("halved_experts_live_1536", &[rows(1_536, 1_536)], ANY),
        ("halved_experts_live_2048", &[rows(2_048, 2_048)], ANY),
        ("halved_experts_live_4096", &[rows(4_096, 4_096)], ANY),
        ("halved_experts_live_8192", &[rows(8_192, 8_192)], ANY),
        ("halved_experts_live_16384", &[rows(16_384, 16_384)], ANY),
    ]),
    ("DRAFT_HEAD_ATTENTION", &DRAFT_HEAD_ATTENTION.kernels, &[
        ("draft_head_split_1", &[EACH.with_requests(1, 1).with_tokens(1, 1)], ANY),
        ("draft_head_split_2", &[EACH.with_requests(2, 2).with_tokens(2, 2)], ANY),
        ("draft_head_split_3", &[EACH.with_requests(3, 31).with_tokens(3, 3)], ANY),
        ("draft_head_split_4", &[EACH.with_requests(3, 31).with_tokens(4, 4)], ANY),
        ("draft_head_split_7", &[EACH.with_requests(3, 31).with_tokens(7, 7)], ANY),
        ("draft_head_split_8", &[EACH.with_requests(3, 31).with_tokens(8, 8)], ANY),
        ("draft_head_split_15", &[EACH.with_requests(3, 31).with_tokens(15, 15)], ANY),
        ("draft_head_split_16", &[EACH.with_requests(3, 31).with_tokens(16, 16)], ANY),
        ("draft_head_split_23", &[EACH.with_requests(3, 31).with_tokens(23, 23)], ANY),
        ("draft_head_split_24", &[EACH.with_requests(3, 31).with_tokens(24, 24)], ANY),
        ("draft_head_split_31", &[EACH.with_requests(3, 31).with_tokens(31, 31)], ANY),
        ("draft_head_split_32", &[EACH.with_requests(3, 62).with_tokens(32, 32)], ANY),
    ]),
    ("DRAFT_DELTA_RULE", &DRAFT_DELTA_RULE.kernels, &[
        ("gated_delta_drafts_2", &[ANY.with_requests(1, 2).with_tokens(4, 128)], ANY),
        ("gated_delta_drafts_4", &[ANY.with_requests(3, 4).with_tokens(4, 128)], ANY),
        ("gated_delta_drafts_32", &[ANY.with_requests(5, 32).with_tokens(4, 128)], ANY),
    ]),
    ("DRAFT_ATTENTION", &DRAFT_ATTENTION.kernels, &[
        ("flash_drafts_4", &[ANY.with_requests(1, 1).with_tokens(4, 4)], ANY),
        ("flash_drafts_8", &[ANY.with_requests(2, 2).with_tokens(8, 8)], ANY),
        ("flash_drafts_16", &[ANY.with_requests(3, 31).with_tokens(16, 16)], ANY),
        ("flash_drafts_32", &[ANY.with_requests(3, 31).with_tokens(32, 32)], ANY),
        ("flash_drafts_64", &[ANY.with_requests(3, 31).with_tokens(64, 64)], ANY),
        ("flash_drafts_96", &[ANY.with_requests(3, 31).with_tokens(96, 96)], ANY),
        ("flash_drafts_128", &[ANY.with_requests(3, 62).with_tokens(128, 128)], ANY),
    ]),
    ("ONE_GPU_ATTENTION", &ONE_GPU_ATTENTION.kernels, &[
        ("fa3_prepare_varlen_w1_split", &[ANY.with_requests(1, 1).with_tokens(1, 1)], ANY),
        ("fa3_prepare_varlen_w1_split_8", &[ANY.with_requests(3, 31).with_tokens(8, 8)], ANY),
        ("fa3_prepare_varlen_w2_split", &[ANY.with_requests(3, 62).with_tokens(32, 32)], ANY),
        ("fa3_prepare_varlen_w1", &[ANY.with_requests(1, 31)], ANY),
        ("fa3_prepare_varlen_w2", &[ANY.with_requests(1, 62)], ANY),
    ]),
    ("SPLIT_ONCE", &SPLIT_ONCE.kernels, &[
        ("fa3_prepare_varlen_w1.r1", &[ANY.with_requests(1, 1).with_tokens(1, 1)], ANY),
        ("fa3_prepare_varlen_w1.r2", &[ANY.with_requests(2, 2).with_tokens(2, 2)], ANY),
        ("fa3_prepare_varlen_w1.r4", &[ANY.with_requests(3, 31).with_tokens(4, 4)], ANY),
        ("fa3_prepare_varlen_w1.r8", &[ANY.with_requests(3, 31).with_tokens(8, 8)], ANY),
        ("fa3_prepare_varlen_w2.r32", &[ANY.with_requests(3, 62).with_tokens(32, 32)], ANY),
        ("fa3_prepare_varlen_w2.r512", &[ANY.with_requests(3, 62).with_tokens(512, 512)], ANY),
    ]),
    ("TWO_GPU_ATTENTION", &TWO_GPU_ATTENTION.kernels, &[
        ("fa3_prepare_varlen_w1_half", &[ANY.with_requests(1, 31)], ANY),
        ("fa3_prepare_varlen_w2_half", &[ANY.with_requests(1, 62)], ANY),
    ]),
];

/// Each kernel is asked at both sides of every border of its numbers. A family that the table lacks
/// is red too.
#[test]
fn every_family_has_the_borders_written_here() {
    assert_eq!(moved(include_str!("places.rs"), &FAMILIES), [""; 0]);
}

/// The kernel of `of` that `choice` has run at the size `at`.
fn runs(
    choice: &KernelChoice<'_>,
    of: &[KernelApplicability],
    at: BatchBucketWire,
) -> &'static str {
    match choice.runs(of, at) {
        Runs::One(k, _) => of[k].name,
        Runs::None => "none",
        Runs::Several => "several",
    }
}

/// Which kernel runs where more than one is right: the lines of the choice decide, and without one
/// none runs.
#[test]
fn the_kernel_runs_that_the_choice_names() {
    // The attention in parts has numbers of one step's sizes. Behind it, one part takes every step.
    #[rustfmt::skip]
    let parts = ["w1.r1", "w1.r2", "w1.r3", "w1.r4", "w1.r7", "w1.r8", "w1.r16", "w1.r24", "w2.r32", "w2.r64", "w2.r96", "w2.r512"];
    let found = FP8.map(|s| {
        runs(&IN_ONE_PART, &FP8_ATTENTION.kernels, s).trim_start_matches("fa3_prepare_varlen_")
    });
    assert_eq!(found[..], [&parts[..], &["flash_rows"; 9]].concat());
    // A token of each request goes to the build without a causal mask, which takes one row a
    // request and no more: beside each such step, one with a request fewer.
    let words = |preferences| {
        let choice = KernelChoice {
            classes: &[],
            preferences,
        };
        move |requests, rows| {
            runs(
                &choice,
                &SIX_PIECES_ATTENTION.kernels,
                class(requests, rows),
            )
        }
    };
    assert_eq!(words(&[])(8, 8), "several");
    let attention = words(&[("latent_split_8", ANY)]);
    let words = [
        attention(1, 1),
        attention(2, 2),
        attention(8, 8),
        attention(32, 32),
    ];
    assert_eq!(
        words,
        [
            "latent_split_1",
            "latent_split_2",
            "latent_split_8",
            "latent_split_32"
        ]
    );
    // So a step with a request fewer than rows goes to the build with the mask: in parts by its
    // numbers.
    let several = [
        attention(1, 2),
        attention(3, 4),
        attention(7, 8),
        attention(31, 32),
        attention(32, 128),
    ];
    let parts = [
        "latent_drafts_2",
        "latent_drafts_4",
        "latent_drafts_8",
        "latent_drafts_32",
        "latent_drafts_128",
    ];
    assert_eq!(several, parts);
    assert_eq!(
        [attention(32, 512), attention(32, 768)],
        ["latent_rows_512", "latent_rows_768"]
    );
    // A size that no list has gets none.
    assert_eq!([attention(2, 4), attention(9, 9)], ["none"; 2]);
}

/// **Where two kernels are right, an application says which runs, and nowhere else does it have
/// to.** The families of a catalog that takes step sizes alone have one right kernel a size at
/// most, asked at every size of this card's applications and beside it; those with a choice are
/// named.
#[test]
fn these_families_alone_leave_a_choice() {
    let none = KernelChoice {
        classes: &[],
        preferences: &[],
    };
    let sizes: Vec<_> = (1..=62)
        .flat_map(|requests| (requests..=520).map(move |rows| class(requests, rows)))
        .chain((521..=16_400).map(|rows| class(32, rows)))
        .collect();
    let open: Vec<_> = FAMILIES
        .iter()
        .filter(|(_, of, _)| sizes.iter().any(|at| none.runs(of, *at) == Runs::Several))
        .map(|f| f.0)
        .collect();
    assert_eq!(
        open,
        [
            "FP8_PRODUCT_IN_2",
            "FP8_PRODUCT_IN_3",
            "FP8_PRODUCT_OUT",
            "FP8_EXPERTS",
            "FP8_PIECES",
            "FP8_NORM",
            "FP8_ATTENTION",
            "SIX_PIECES_ATTENTION",
            "ONE_GPU_ATTENTION",
            "TWO_GPU_ATTENTION"
        ]
    );
}
