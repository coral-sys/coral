//! The passes of DeepSeek-V2-Lite's draft head on one H100, a trained layer of its own beside the
//! model ([`vocab_102400`]). It runs in two parts: its key and its value for every row of a step,
//! and its whole layer for one row of a request, once for each draft token. The first part has a
//! kernel for every step size of the model's, the second for a row of each request that a step is
//! for.
//!
//! No H100 has run a pass: no server has these entries.
use super::*;
use crate::contracts::paged::flash_split::parts;
use crate::places::{
    EntrySteps, DRAFT_HEAD_ATTENTION, EMITTING_AND_PIECES, KEPT_PICKS, ONE_GPU, ONE_GPU_DECODE,
};
use crate::pools::HEADS_16_16;

by_rows!(start, crate::contracts::rows::draft_head::draft_head_start, for c: Sizes<'_>, 0, ONE_GPU.among(c), "draft_head_start");
by_rows!(rope, crate::contracts::rows::rope_rows::rope, for c: Sizes<'_>, 1, ONE_GPU.among(c));
by_rows!(turn_rows, crate::contracts::rows::draft_head::turn_rows, for c: Sizes<'_>, 0, ONE_GPU.among(c));
by_rows!(add_rows, crate::contracts::rows::draft_head::add_rows, for c: Sizes<'_>, 0, ONE_GPU_DECODE.among(c));
entries_of!(
    kv_write,
    crate::contracts::paged::kv_write::kv_write,
    for c: Sizes<'_>,
    [3, None, [ONE_GPU.among(c)]],
    |at, variant| {
        let pages = all_pages(&HEADS_16_16)?;
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        let variant = contract::variant(
            variant,
            live,
            rows,
            requests,
            most,
            at.param("pages")?,
            pages,
            at.param("slots")?,
        )?;
        at.pool_is(&variant.S, pages)?;
        Ok(variant)
    }
);
// The join of the parts is laid out by the rows and the requests, so each size has its own.
entries_of!(
    head_split,
    crate::contracts::paged::first_row::fa3_split_from,
    for c: Sizes<'_>,
    [
        19, None, [EntrySteps::kernel(DRAFT_HEAD_ATTENTION, "draft_head_split_1").among(c)], "draft_head_split_1";
        20, None, [EntrySteps::kernel(DRAFT_HEAD_ATTENTION, "draft_head_split_2").among(c)], "draft_head_split_2";
        21, None, [EntrySteps::kernel(DRAFT_HEAD_ATTENTION, "draft_head_split_3").among(c)], "draft_head_split_3";
        22, None, [EntrySteps::kernel(DRAFT_HEAD_ATTENTION, "draft_head_split_4").among(c)], "draft_head_split_4";
        27, None, [EntrySteps::kernel(DRAFT_HEAD_ATTENTION, "draft_head_split_7").among(c)], "draft_head_split_7";
        23, None, [EntrySteps::kernel(DRAFT_HEAD_ATTENTION, "draft_head_split_8").among(c)], "draft_head_split_8";
        28, None, [EntrySteps::kernel(DRAFT_HEAD_ATTENTION, "draft_head_split_15").among(c)], "draft_head_split_15";
        24, None, [EntrySteps::kernel(DRAFT_HEAD_ATTENTION, "draft_head_split_16").among(c)], "draft_head_split_16";
        29, None, [EntrySteps::kernel(DRAFT_HEAD_ATTENTION, "draft_head_split_23").among(c)], "draft_head_split_23";
        25, None, [EntrySteps::kernel(DRAFT_HEAD_ATTENTION, "draft_head_split_24").among(c)], "draft_head_split_24";
        30, None, [EntrySteps::kernel(DRAFT_HEAD_ATTENTION, "draft_head_split_31").among(c)], "draft_head_split_31";
        26, None, [EntrySteps::kernel(DRAFT_HEAD_ATTENTION, "draft_head_split_32").among(c)], "draft_head_split_32"
    ],
    |at, variant| {
        let pages = all_pages(&HEADS_16_16)?;
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        let variant = contract::variant(variant, live, rows, requests, most, at.param("pages")?, pages, at.param("slots")?)?;
        if matches!(at, At::Need(_)) && variant.P != parts(rows, most, variant.S.HEADS) {
            return Err("the variant has the parts of a step of another size");
        }
        at.pool_is(&variant.S, pages)?;
        Ok(variant)
    }
);
entries_of!(
    first_largest,
    crate::contracts::rows::draft_head::first_largest_at_once,
    for c: Sizes<'_>,
    [0, Some(false), [ONE_GPU_DECODE.among(c)]],
    |at, variant| {
        let (emitted, picks) = at.picked(false)?;
        contract::variant(variant, emitted, picks)
    }
);

// The rest of its layer has the shapes of the model's own first layer, whose feed-forward part has
// no experts, and takes that one's builds.
product!(projections, for c: Sizes<'_>, 11, false, ONE_GPU.among(c), "lt_dsv2_o");
by_rows!(add_norm, crate::contracts::rows::add_norm::add_norm_split, for c: Sizes<'_>, 1, ONE_GPU_DECODE.among(c));
by_rows!(gate_up, crate::contracts::products::matmul::matmul2, for c: Sizes<'_>, 4, ONE_GPU_DECODE.among(c), "lt_dsv2_gate_up_cat");
by_rows!(act, crate::contracts::rows::silu_and_mul::silu_and_mul, for c: Sizes<'_>, 0, ONE_GPU_DECODE.among(c));
product!(down, for c: Sizes<'_>, 12, false, ONE_GPU_DECODE.among(c), "lt_dsv2_down");
product!(logits, for c: Sizes<'_>, 13, false, ONE_GPU_DECODE.among(c), "lt_dsv2_head");
// The token that a pass goes on from, and the model's row that the first drafting pass begins with.
entries_of!(
    feed,
    crate::contracts::rows::feed_token::feed,
    for c: Sizes<'_>,
    [1, None, [ONE_GPU.among(c)]],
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
entries_of!(
    head_rows,
    crate::contracts::rows::head_rows::head_rows,
    for c: Sizes<'_>,
    [1, None, [EMITTING_AND_PIECES.among(c)]],
    |at, variant| {
        let ((picks, most), (live, rows)) = (at.live("PICKS")?, at.live("ROWS")?);
        contract::variant(variant, picks, most, live, rows)
    }
);

/// The sizes of the head's passes behind steps of the sizes `sizes`: the first pass has the rows of
/// the step, and each later one a row of each request that the step is for. A step with draft
/// tokens is for fewer requests than its rows.
fn passes_behind(sizes: Sizes<'_>) -> Vec<BatchBucketWire> {
    let mut all = sizes.to_vec();
    for c in sizes {
        let later = BatchBucketWire {
            tokens: c.requests,
            ..*c
        };
        if !all.contains(&later) {
            all.push(later);
        }
    }
    all
}

/// **The contracts of the head's passes** behind the steps `sizes` of a server, in the order of its
/// graph.
#[must_use]
pub fn passes(sizes: Sizes<'_>) -> NamedEntries {
    let all = &passes_behind(sizes);
    vec![
        ("feed", feed::entries(all)),
        ("draft_head_start", start::entries(all)),
        ("rope", rope::entries(all)),
        ("projections", projections::entries(all)),
        ("turn_rows", turn_rows::entries(all)),
        ("kv_write", kv_write::entries(all)),
        ("fa3_split_from", head_split::entries(all)),
        ("add_norm", add_norm::entries(all)),
        ("gate_up", gate_up::entries(all)),
        ("act", act::entries(all)),
        ("down", down::entries(all)),
        ("add_rows", add_rows::entries(all)),
        ("head_rows", head_rows::entries(all)),
        ("logits", logits::entries(all)),
        ("first_largest_at_once", first_largest::entries(all)),
    ]
}

/// The catalog of [`passes`], for a plan behind each of `classes`, the server's step sizes. A
/// server takes it beside the catalog of the model's steps ([`vocab_102400::catalog_for`]).
#[must_use]
pub fn catalog_of_passes_for(classes: &[BatchBucketWire]) -> KernelCatalogWire {
    catalog_of(1, classes, passes(classes))
}
