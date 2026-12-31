//! Which kernel of Gemma's plans runs at which step size.
use super::*;
use std::collections::BTreeSet;

/// The step sizes as (requests, rows): one row per request, steps with draft tokens, and steps with
/// a prompt.
const DECODE_SIZES: [(u64, u64); 8] = [
    (1, 1),
    (2, 2),
    (3, 3),
    (4, 4),
    (8, 8),
    (12, 12),
    (24, 24),
    (32, 32),
];
const DRAFTS: [(u64, u64); 8] = [
    (1, 2),
    (2, 3),
    (3, 4),
    (7, 8),
    (11, 12),
    (23, 24),
    (31, 32),
    (32, 48),
];
const PROMPTS: [(u64, u64); 6] = [
    (32, 64),
    (32, 128),
    (32, 256),
    (32, 512),
    (32, 1_024),
    (32, 2_048),
];

/// The longest size, of the text's server alone.
const LONGEST_STEP: (u64, u64) = (32, 2_432);

/// The one extra size of the target with pictures, for records (submitted batches) without a
/// picture.
const SHORT_QUESTION: (u64, u64) = (32, 192);

/// The step sizes at which `entry` runs in `c`; none if the catalog has no such entry.
fn at(c: &KernelCatalogWire, entry: &str) -> BTreeSet<(u64, u64)> {
    let of = c.by_id(&format!("coral.mi210/{entry}"));
    of.map(|e| {
        e.covers
            .buckets
            .iter()
            .map(|c| (c.requests, c.tokens))
            .collect()
    })
    .unwrap_or_default()
}

fn set(lists: &[&[(u64, u64)]]) -> BTreeSet<(u64, u64)> {
    lists.concat().into_iter().collect()
}

/// Every row gives its entry, and each kernel that does an operation beside others wherever it is
/// right. That every operation has one kernel at each size is checked as this crate compiles
/// (`KernelChoice::of`).
#[test]
fn every_row_gives_its_entry() {
    for of in [TEXT, WITHOUT_PICTURE, WITH_PICTURE] {
        assert_eq!(of.faults(), [""; 0]);
    }
}

/// **The sizes are sorted by rows, and those with the most requests have 32.** The list for records
/// with a picture has no size for draft tokens.
#[test]
fn the_lists_are_of_32_requests() {
    let sizes = |c: KernelCatalogWire| {
        assert_eq!(
            c.batch_buckets
                .iter()
                .map(|l| l.devices)
                .collect::<Vec<_>>(),
            [2]
        );
        c.batch_buckets[0]
            .buckets
            .iter()
            .map(|c| (c.requests, c.tokens))
            .collect::<Vec<_>>()
    };
    let mut all = [&DECODE_SIZES[..], &DRAFTS, &PROMPTS].concat();
    all.sort_unstable_by_key(|(requests, rows)| (*rows, *requests));
    assert_eq!(sizes(text()), [&all[..], &[LONGEST_STEP]].concat());
    all.push(SHORT_QUESTION);
    all.sort_unstable_by_key(|(requests, rows)| (*rows, *requests));
    assert_eq!(sizes(without_picture()), all);
    assert_eq!(
        sizes(with_picture()),
        [320, 384, 512, 576, 704, 1_024, 2_048].map(|n| (32, n))
    );
}

/// **At each step size each kind of layer has one attention kernel.** In the text's plans, layers
/// over the whole chat use the split pair up to 512 rows, in 64 parts of a request up to twelve
/// rows; layers with a window use it in steps of one row per request up to 24 rows, and with draft
/// tokens up to 48.
#[test]
fn each_kind_of_layer_has_its_steps() {
    let c = text();
    let ((few, rest), (short, long)) = (DECODE_SIZES.split_at(7), PROMPTS.split_at(4));
    assert_eq!(at(&c, PAIR_IN_64), set(&[&DECODE_SIZES[..6], &DRAFTS[..5]]));
    assert_eq!(
        at(&c, PAIR),
        set(&[&DECODE_SIZES[6..], &DRAFTS[5..], short])
    );
    assert_eq!(at(&c, MIXED), set(&[long, &[LONGEST_STEP]]));
    assert_eq!(at(&c, WINDOW_PAIR), set(&[few]));
    assert_eq!(at(&c, WINDOW_PAIR_OF_ROWS), set(&[&DRAFTS]));
    assert_eq!(at(&c, WINDOW_UNIFIED), set(&[rest, short]));
    assert_eq!(at(&c, WINDOW_UNIFIED_WIDE), set(&[long, &[LONGEST_STEP]]));
    let c = without_picture();
    assert_eq!(at(&c, "g3_tp2_attention_pairs"), set(&[few]));
    assert_eq!(at(&c, "g3_tp2_attention_unified_and_pair"), set(&[rest]));
    assert_eq!(
        at(&c, "g3_tp2_attention_pairs_of_several_rows"),
        set(&[&DRAFTS])
    );
    assert_eq!(
        at(&c, "g3_tp2_attention_unified"),
        set(&[short, &[SHORT_QUESTION]])
    );
    assert_eq!(at(&c, "g3_tp2_attention_unified_wide"), set(&[long]));
}

/// **Which kernel the narrow products use**: in the text's plans this project's up to 16 rows and
/// the library above. In the target with pictures, records without a picture use the small-batch
/// kernel up to four rows and the library above.
#[test]
fn the_narrow_products_have_their_steps() {
    let of_text = set(&[&DECODE_SIZES, &DRAFTS, &PROMPTS, &[LONGEST_STEP]]);
    let (to_16, more): (BTreeSet<_>, BTreeSet<_>) = of_text.iter().partition(|c| c.1 <= 16);
    assert_eq!(to_16.len(), 11);
    for (library, few) in [(QKV, QKV_FEW), (O, O_FEW), (DOWN, DOWN_FEW)] {
        assert_eq!(
            (at(&text(), few), at(&text(), library)),
            (to_16.clone(), more.clone())
        );
        assert_eq!(
            (
                at(&without_picture(), few).len(),
                at(&with_picture(), few).len()
            ),
            (0, 0)
        );
    }
    let of_words = set(&[&DECODE_SIZES, &DRAFTS, &PROMPTS, &[SHORT_QUESTION]]);
    let (to_4, above): (BTreeSet<_>, BTreeSet<_>) = of_words.iter().partition(|c| c.1 <= 4);
    assert_eq!(to_4.len(), 7);
    for (library, small) in [(QKV, QKV_SMALL), (O, O_SMALL)] {
        assert_eq!(at(&text(), small), BTreeSet::new());
        let c = without_picture();
        assert_eq!(
            (at(&c, small), at(&c, library)),
            (to_4.clone(), above.clone())
        );
        assert_eq!(
            (
                at(&with_picture(), small).len(),
                at(&with_picture(), library).len()
            ),
            (0, 7)
        );
    }
}

/// **A step with draft tokens gives a token for each row that its table of picks names**, as a step
/// with a prompt does. It never uses the kernels for steps of one row per request.
#[test]
fn a_step_with_draft_tokens_has_a_table_of_picks() {
    for (c, more) in [
        (text(), &[LONGEST_STEP][..]),
        (without_picture(), &[SHORT_QUESTION][..]),
    ] {
        for entry in [
            "lt_g3_tp2_head_emitting",
            "head_rows_bf16.copy",
            "sample_bf16",
        ] {
            assert_eq!(at(&c, entry), set(&[&DRAFTS, &PROMPTS, more]), "{entry}");
        }
        for entry in ["lt_g3_tp2_head", "sample_bf16.rows"] {
            assert_eq!(at(&c, entry), set(&[&DECODE_SIZES]), "{entry}");
        }
    }
}

/// No two entries of a list have the same id, so a lookup by id is unambiguous.
#[test]
fn each_list_joins() {
    for c in [text(), without_picture(), with_picture()] {
        assert_eq!(KernelCatalogWire::join(vec![c]).err(), None);
    }
}
