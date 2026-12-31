//! **The catalogs of Gemma 3 with pictures**: that of the encoder, where a record is one picture
//! and each card computes all of it or half of its rows, and two of the text, for records in which
//! some token stands for a row of a picture and for those without one. The server with pictures
//! opens the plans of all three.
use super::choice::{all, entry, several_rows, KernelList, Operation};
use super::h5376::{
    list, split, split_rows, split_rows_slid, split_slid, store_slid, unified, unified_as,
    unified_slid, unified_slid_as, COMMON, DOWN, EACH as EVERY_CARD, HALVES, IN_WIDE_BLOCKS, O,
    QKV, SLID_IN_WIDE_BLOCKS, WINDOW, WRITE,
};
use super::served::{self, Numbers, Row, Served};
use crate::contracts::paged::attention_group::{uattn_group, uattn_group_slid};
use crate::contracts::picture::attention::attend_picture_rows;
use crate::contracts::picture::generated::{
    bias_add_layer_norm_generated, bias_add_table_layer_norm_generated, bias_gelu_generated,
    bias_generated, mean_generated, norm_plus_one_generated, patches_generated,
};
use crate::contracts::picture::joins::{patches_join, picture_rows_join};
use crate::contracts::picture::products::{
    matmul_picture, matmul_picture_of_part, matmul_picture_turned,
};
use crate::contracts::rows::embed_auxiliary::{embed_auxiliary, embed_none_auxiliary};
use crate::places::{bucket, HALF_OUT, WHOLE};
use crate::pools::{in_range32, MOST_PAGES};
use coral_plan_schema::contract_entry::EntryPlace;
use coral_plan_schema::family::BatchBucketRange;
use coral_plan_schema::kernel::{KernelCatalogWire, PartPatternWire, BatchBucketWire};

/// One picture a record.
const ONE: &[BatchBucketWire] = &[bucket(1, 1)];

/// Each card for itself.
const EACH: EntryPlace = EntryPlace {
    buckets: ONE,
    part: PartPatternWire::Copy { count: 2 },
};

/// Each card for its half of the picture's rows.
const HALF: EntryPlace = EntryPlace {
    buckets: ONE,
    part: HALF_OUT,
};

/// One card for both, or both together.
const ONCE: EntryPlace = EntryPlace {
    buckets: ONE,
    part: WHOLE,
};

/// The served row that is row `$row` of a contract whose one live count is the pictures; each card
/// computes it whole, or it is served at `$places`.
macro_rules! variant {
    ($contract:ident, $variant:literal) => {
        variant!($contract, $variant, &[EACH])
    };
    ($contract:ident, $variant:literal, $places:expr) => {
        served!($places, None, |n| {
            let (live, rows) = n.live("ROWS")?;
            $contract::variant($variant, live, rows)
        })
    };
    // Named `$name` and not after its build, where another variant has that build for the same
    // operation.
    ($contract:ident, $variant:literal, $places:expr, $name:literal) => {
        Served {
            list: Some($name),
            ..variant!($contract, $variant, $places)
        }
    };
}

/// A sum behind a bias, and the norm of it: at the start of the encoder the positions are added, a
/// table of the model, and in each layer the residual, a value of the picture. The kernel is one,
/// and the operations are the same with the same words, so they are one entry: at the start the sum
/// with the bias is the first operand of the second sum, in a layer its second one.
macro_rules! sum_and_norm {
    ($variant:literal, $places:expr) => {{
        fn of(n: &Numbers<'_, '_>) -> Result<Row<'static>, &'static str> {
            let of = if n.reads(2, 0, 1)? {
                variant!(bias_add_table_layer_norm_generated, $variant)
            } else {
                variant!(bias_add_layer_norm_generated, $variant)
            };
            (of.variant)(n)
        }
        Served {
            variant: of,
            picked: None,
            places: $places,
            list: None,
            text: text_of!(of),
        }
    }};
}

/// Each contract, in the order of a picture's step. The products are the output's, which is that of
/// the queries, the keys and the values too, and those of the feed-forward half. Behind them what
/// two cards run that share a picture's rows: card 0 makes the patches and both get them; then each
/// card computes its half, behind a norm whose rows both get.
pub(super) const SERVED: [Served; 22] = [
    variant!(patches_generated, 0, &[EACH, ONCE]),
    variant!(matmul_picture, 0),
    sum_and_norm!(0, &[EACH]),
    variant!(matmul_picture, 1),
    variant!(bias_generated, 0),
    variant!(matmul_picture, 2),
    variant!(bias_gelu_generated, 0),
    variant!(matmul_picture, 3),
    variant!(mean_generated, 0),
    variant!(norm_plus_one_generated, 0),
    variant!(matmul_picture_turned, 0),
    variant!(patches_join, 0, &[ONCE]),
    variant!(
        matmul_picture_of_part,
        0,
        &[HALF],
        "g3v_patch_half_of_card_0"
    ),
    variant!(
        matmul_picture_of_part,
        1,
        &[HALF],
        "g3v_patch_half_of_card_1"
    ),
    sum_and_norm!(1, &[HALF]),
    variant!(picture_rows_join, 0, &[ONCE]),
    variant!(matmul_picture, 4, &[HALF]),
    variant!(bias_generated, 1, &[HALF]),
    variant!(attend_picture_rows, 0, &[HALF]),
    variant!(matmul_picture, 5, &[HALF]),
    variant!(bias_gelu_generated, 1, &[HALF]),
    variant!(matmul_picture, 6, &[HALF]),
];

/// The entries. The classes of a record are the text's to say, so the list has none.
pub(super) fn catalog() -> KernelCatalogWire {
    KernelCatalogWire {
        entries: served::entries(&SERVED),
        weight_relayouts: vec![],
        images: Vec::new(),
        batch_buckets: Vec::new(),
    }
}

/// The unified attention over the whole request where a picture's places are computed together.
fn whole_group(n: &Numbers<'_, '_>) -> Result<uattn_group::Variant, &'static str> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let variant = uattn_group::variant(
        0,
        live,
        rows,
        requests,
        reqs,
        n.param("pages")?,
        MOST_PAGES,
        n.param("slots")?,
    )?;
    n.page_row(&[variant.S.PAGE_BYTES as u64])?;
    Ok(variant)
}

/// The same over a window, in a store whose older pages may have left.
fn window_group(n: &Numbers<'_, '_>) -> Result<uattn_group_slid::Variant, &'static str> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    n.keeps(WINDOW)?;
    let variant = in_range32(
        |most| uattn_group_slid::variant(0, live, rows, requests, reqs, pages, most, slots),
        |r| r.S,
    )?;
    n.page_row(&[variant.S.PAGE_BYTES as u64])?;
    Ok(variant)
}

/// The two kernels of [`groups`], each a variant of its own for who asks a kernel by its name: over
/// the whole request, then over a window.
pub(super) const GROUPS: [Served; 2] = [
    served!(&[HALVES], None, |n| whole_group(n)),
    served!(&[HALVES], None, |n| window_group(n)),
];

/// The attention of a record with a picture, by the store that asks: old pages leave it, or every
/// page stays. The operator's words are the same for both, so they are one entry.
fn groups(n: &Numbers<'_, '_>) -> Result<Row<'static>, &'static str> {
    let [whole, window] = &GROUPS;
    let of = if n.back().is_some() { window } else { whole };
    (of.variant)(n)
}

/// The split pair behind the window where a request may have several rows, for who asks a kernel by
/// its name.
pub(super) const PAIR_OF_ROWS: [Served; 1] = [served!(&[HALVES], None, |n| split_rows_slid(n, 0))];

/// The unified kernel over the whole chat, with 16 rows a block and with 128, for who asks a kernel
/// by its name: the text's list has neither by itself.
pub(super) const WHOLE_CHAT: [Served; 2] = [
    served!(&[HALVES], None, |n| unified(n)),
    served!(&[HALVES], None, |n| unified_as(n, IN_WIDE_BLOCKS)),
];

/// The attention of a record without one, by the store that asks, as [`groups`]: the text's own
/// kernels, one for each two of them that a target may want at a step size. A token is given the
/// keys that it sees, so the operator masks none.
macro_rules! two_stores {
    (|$n:ident| $window:expr, $whole:expr) => {{
        fn of(n: &Numbers<'_, '_>) -> Result<Row<'static>, &'static str> {
            let of = match n.back() {
                Some(_) => served!(&[HALVES], None, |$n| $window),
                None => served!(&[HALVES], None, |$n| $whole),
            };
            (of.variant)(n)
        }
        Served {
            variant: of,
            picked: None,
            places: &[HALVES],
            list: None,
            text: text_of!(of),
        }
    }};
}

/// **The kernels of a record with a picture.** It has its own in place of the text's for the first
/// operator, the attention, and the write of its keys and values. Both attentions count from the
/// first page that a request lists, so the write into either store names that table: 0 for every
/// request where all pages stay. The kernel and its launch are the text's.
pub(super) const PLACES: KernelList = list(
    "catalog/picture.rs, with a picture",
    &[
        &[
            several_rows(served!(&[EVERY_CARD], None, |n| {
                let (live, rows) = n.live("ROWS")?;
                embed_auxiliary::variant(0, live, rows)
            })),
            several_rows(Served {
                variant: groups,
                picked: None,
                places: &[HALVES],
                list: Some("g3_tp2_attention_places"),
                text: text_of!(groups),
            }),
            all(served!(&[HALVES], None, |n| store_slid(n))),
        ],
        COMMON,
    ],
    &[QKV, O, DOWN],
);

/// The attention of a record without a picture.
const ATTENTION: Operation = Operation {
    part: HALF_OUT,
    kernels: &[
        entry(
            "g3_tp2_attention_pairs",
            BatchBucketRange::A_TOKEN_A_REQUEST,
            two_stores!(|n| split_slid(n, 0), split(n)),
        ),
        entry(
            "g3_tp2_attention_unified_and_pair",
            BatchBucketRange::A_TOKEN_A_REQUEST,
            two_stores!(|n| unified_slid(n, 0), split(n)),
        ),
        entry(
            "g3_tp2_attention_pairs_of_several_rows",
            BatchBucketRange::ANY,
            two_stores!(|n| split_rows_slid(n, 0), split_rows(n)),
        ),
        entry(
            "g3_tp2_attention_unified",
            BatchBucketRange::ANY,
            two_stores!(|n| unified_slid(n, 0), unified(n)),
        ),
        entry(
            "g3_tp2_attention_unified_wide",
            BatchBucketRange::ANY,
            two_stores!(
                |n| unified_slid_as(n, 0, SLID_IN_WIDE_BLOCKS),
                unified_as(n, IN_WIDE_BLOCKS)
            ),
        ),
    ],
};

/// **The kernels of a record without one** in a model with pictures.
pub(super) const WORDS: KernelList = list(
    "catalog/picture.rs, without a picture",
    &[
        &[
            all(served!(&[EVERY_CARD], None, |n| {
                let (live, rows) = n.live("ROWS")?;
                embed_none_auxiliary::variant(0, live, rows)
            })),
            all(WRITE),
        ],
        COMMON,
    ],
    &[ATTENTION, QKV, O, DOWN],
);
