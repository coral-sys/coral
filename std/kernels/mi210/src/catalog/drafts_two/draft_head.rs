//! **The kernels of a draft head on two GPUs**, one layer of another checkpoint than the model's,
//! each by its name. A target with such a head lists those of its passes
//! (`KernelList::with_passes`). The first part of a pass has every row of the step and keeps their
//! keys and values; the later ones have one row a request.
use super::super::kv_write_row;
use super::{all, at_any, one_row_each, several_rows, Kernel, Numbers, BOTH, EACH, HALF, REQUESTS};
use crate::catalog::served::Served;
use crate::contracts::paged::attention_last::split_kv_last;
use crate::contracts::products::matmul::{matmul1_by_input, matmul2, matmul3_by_input};
use crate::contracts::products::skinny::{skinny2, WV_1_TO_4};
use crate::contracts::rows::collective::{draft_word_join, head_join};
use crate::contracts::rows::draft_head::{
    draft_head_input, draft_head_pick, draft_head_start, draft_start_rows, rotary_k,
};
use crate::picks::*;
use crate::places::{COPY, HALF_OUT};
use crate::pools::{in_range32, MOST_PAGES};
use coral_plan_schema::family::BuildTokens::OfTokens;
use coral_plan_schema::family::KernelFamily;

// The row that a pass starts from each GPU computes whole. The keys' and values' weights are read
// twice: here as the file has them, a row for each output, and beside the queries' a row for each
// input. So they lie twice on the card, as the model's own do; one layout by input would not do for
// both, since it lays the products of a group beside one another. All others are read by input
// alone, by the library.
const START_BUILDS: &KernelFamily<1> = &at_any(COPY, [("library", OfTokens(LT_L31_DRAFT_START))]);
const KV: &KernelFamily<2> = &at_any(
    HALF_OUT,
    [
        ("small", OfTokens(WV_1_TO_4)),
        ("library", OfTokens(LT_L31_DRAFT_TP2_KV)),
    ],
);
const QKV: &KernelFamily<1> = &at_any(HALF_OUT, [("library", OfTokens(LT_L31_DRAFT_TP2_QKV))]);
const HEAD: &KernelFamily<1> = &at_any(HALF_OUT, [("library", OfTokens(LT_L31_DRAFT_TP2_HEAD))]);

/// The split pair over the last positions of each request, at the most pages that its build
/// reaches.
fn last_positions(n: &Numbers<'_, '_>) -> Result<split_kv_last::Variant, &'static str> {
    let ((live, rows), (requests, _)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    let variant = in_range32(
        |most| split_kv_last::variant(1, live, rows, requests, pages, most, slots),
        |r| r.S,
    )?;
    n.page_row(&[variant.S.PAGE_BYTES as u64])?;
    Ok(variant)
}

/// `served` under the name `name`: another contract of the list begins with the same build, by
/// which an entry is named else.
const fn named(name: &'static str, served: Served) -> Served {
    Served {
        list: Some(name),
        ..served
    }
}

/// Three rows in one: what a head that reads three layers of its model starts from.
pub const THREE_ROWS: Kernel = all(by_rows!(EACH, draft_head_start, 0));

/// The product that makes them the one row that a pass starts from.
pub const START: Kernel = all(
    shared!(START_BUILDS, Some(false), "lt_l31_draft_start", |n| {
        "library" => several!(n, matmul1_by_input, 4),
    }),
);

/// Of those rows the one of each token that emits.
pub const START_ROWS: Kernel = several_rows(named(
    "head_rows_draft_start",
    served!(&[EACH], None, |n| {
        let ((picks, most), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
        draft_start_rows::variant(0, picks, most, live, rows)
    }),
));

/// The token's row and the one before it, each normed, side by side.
pub const INPUT: Kernel = all(by_rows!(EACH, draft_head_input, 0));

/// The key and the value of a row that is only kept.
pub const KEPT: Kernel = all(shared!(KV, None, "lt_l31_draft_tp2_kv", |n| {
    "small" => several!(n, skinny2, 2),
    "library" => several!(n, matmul2, 1),
}));

/// The turn of its key.
pub const KEPT_TURN: Kernel = all(by_rows!(HALF, rotary_k, 1));

/// The write of a key and a value into the cache. The value lies in the row `k | v` where a row is
/// only kept, and in `q | k | v` where a pass looks back: then the attention comes next.
pub const KV_WRITE: Kernel = all(named(
    "kv_write_draft_head",
    served!(&[HALF], None, |n| {
        let looks_back = n.is_followed_by(2, "coral/attention");
        kv_write_row(n, if looks_back { 3 } else { 4 }, MOST_PAGES)
    }),
));

/// The query, the key and the value of a row that looks back.
pub const QUERY: Kernel = one_row_each(shared!(QKV, None, "lt_l31_draft_tp2_qkv", |n| {
    "library" => several!(n, matmul3_by_input, 2),
}));

/// The attention over the last positions of a request.
pub const ATTENTION: Kernel = one_row_each(LAST_POSITIONS);

/// The attentions of the kernels here, for who asks one for its masked cells.
pub(in crate::catalog) const PAGED: [Served; 1] = [LAST_POSITIONS];

const LAST_POSITIONS: Served = served!(&[HALF], None, |n| last_positions(n));

/// The head's logits, half of them on each GPU.
pub const LOGITS: Kernel = one_row_each(shared!(HEAD, Some(false), "lt_l31_draft_tp2_head", |n| {
    "library" => several!(n, matmul1_by_input, 5),
}));

/// Both halves on both GPUs.
pub const LOGITS_JOIN: Kernel = one_row_each(served!(&[BOTH], None, |n| {
    n.joins_its_parts()?;
    let (live, rows) = n.live("ROWS")?;
    head_join::variant(4, live, rows, n.param("rows")?)
}));

/// The draft token of each row.
pub const PICK: Kernel = one_row_each(by_rows!(BOTH, draft_head_pick, 0));

/// The draft tokens on both GPUs. It moves as many words in every class.
pub const TOKEN_JOIN: Kernel = one_row_each(named(
    "draft_word_join",
    served!(&[BOTH], None, |n| {
        let (live, _) = n.live("ROWS")?;
        draft_word_join::variant(0, live, REQUESTS)
    }),
));
