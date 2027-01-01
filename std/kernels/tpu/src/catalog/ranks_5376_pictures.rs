//! **The rows of Gemma 3 27B with pictures over eight ranks**: those of a step in which some token
//! stands for a row of a picture, and those of a step without one. The host gives every token.
//!
//! A step with a picture has 512 or 1,024 rows. Either kind has the sampler, and a twin of it for
//! steps in which nobody draws.
use super::*;
use crate::contracts::ranks::pictures::{
    all_heads_greedy_unfed, all_picked_heads_greedy_unfed_plus_one, all_attend_group,
    all_attend_group_slid, all_embeds_auxiliary, all_embeds_none_auxiliary,
};

/// The first operator of a step without a picture.
const WORDS_ALONE: &[OfferedRow] = &[by_rows!(all_embeds_none_auxiliary, 0, Any)];

/// The first operator of a step with one.
const WORDS_AND_PLACES: &[OfferedRow] = &[by_rows!(all_embeds_auxiliary, 0, Any)];

/// The heads of a step without a picture: with the sampler, and behind them the same for a step in
/// which nobody draws ([`super::super::head_choice_v6e`]).
const HEADS_UNFED: &[OfferedRow] = &[
    by_rows!(all_heads_sampled, 1, OneRowEach),
    picked!(all_picked_heads_plus_one, 0, 128),
    picked!(all_picked_heads_plus_one, 1, 256),
    picked!(all_picked_heads_plus_one, 2, 512),
    picked!(all_picked_heads_plus_one, 3, 1024),
    by_rows!(all_heads_greedy_unfed, 0, OneRowEach),
    picked!(all_picked_heads_greedy_unfed_plus_one, 0, 128),
    picked!(all_picked_heads_greedy_unfed_plus_one, 1, 256),
    picked!(all_picked_heads_greedy_unfed_plus_one, 2, 512),
    picked!(all_picked_heads_greedy_unfed_plus_one, 3, 1024),
];

/// The heads of the sizes of a step with a picture, both kinds.
const HEADS_OF_PLACES: &[OfferedRow] = &[
    picked!(all_picked_heads_plus_one, 2, 512),
    picked!(all_picked_heads_plus_one, 3, 1024),
    picked!(all_picked_heads_greedy_unfed_plus_one, 2, 512),
    picked!(all_picked_heads_greedy_unfed_plus_one, 3, 1024),
];

/// The attention of a step without a picture, by the store that asks: the text's own operators,
/// over the pages of this form. A row is given the keys that it sees, so the operator's words are
/// the same for both kinds of layers and this is one row.
fn attends_row<const WHOLE: usize, const WINDOW: usize>(
    n: RowNumbers<'_, '_>,
) -> Result<RowSaid, &'static str> {
    let whole = over_pages!(n, all_attend_scaled, 1, WHOLE)?;
    let window = over_pages!(n, all_attend_slid, 1, WINDOW)?;
    if n.steps_kept().is_some() {
        n.keeps(window.WINDOW)?;
        said(&window)
    } else {
        said(&whole)
    }
}

/// The store of a step without a picture, by the store that asks: as the text's
/// ([`super::keeps_row`]), over the pages of this form.
fn keeps_words_row<const WHOLE: usize, const WINDOW: usize>(
    n: RowNumbers<'_, '_>,
) -> Result<RowSaid, &'static str> {
    let whole = over_pages!(n, all_keep, 3, WHOLE)?;
    let window = over_pages!(n, all_keep_slid, 0, WINDOW)?;
    if n.steps_kept().is_some() {
        said(&window)
    } else {
        said(&whole)
    }
}

/// The attention of a step with a picture, by the store that asks.
fn attends_group_row<const WHOLE: usize, const WINDOW: usize>(
    n: RowNumbers<'_, '_>,
) -> Result<RowSaid, &'static str> {
    let whole = over_pages!(n, all_attend_group, 0, WHOLE)?;
    let window = over_pages!(n, all_attend_group_slid, 0, WINDOW)?;
    if n.steps_kept().is_some() {
        n.keeps(window.WINDOW)?;
        said(&window)
    } else {
        said(&whole)
    }
}

/// The store of a step with a picture. Both attentions count from the first page that a request
/// lists, so the write into either store names that table.
fn keeps_group_row<const WHOLE: usize, const WINDOW: usize>(
    n: RowNumbers<'_, '_>,
) -> Result<RowSaid, &'static str> {
    let whole = over_pages!(n, all_keep_slid, 1, WHOLE)?;
    let window = over_pages!(n, all_keep_slid, 0, WINDOW)?;
    said(if n.steps_kept().is_some() {
        &window
    } else {
        &whole
    })
}

impl<const WHOLE: usize, const WINDOW: usize> Rows<WHOLE, WINDOW> {
    /// The lists of a step without a picture.
    pub(in crate::catalog) const OF_WORDS: [&'static [OfferedRow]; 5] = [
        WORDS_ALONE,
        BEFORE_THE_STORE,
        &[
            offered!(
                table_digest_of,
                RowSizes::Any,
                keeps_words_row::<WHOLE, WINDOW>
            ),
            offered!(table_digest_of, RowSizes::Any, attends_row::<WHOLE, WINDOW>),
        ],
        BEHIND_ATTENTION,
        HEADS_UNFED,
    ];

    /// Those of a step with one.
    pub(in crate::catalog) const OF_PICTURES: [&'static [OfferedRow]; 5] = [
        WORDS_AND_PLACES,
        BEFORE_THE_STORE,
        &[
            offered!(
                table_digest_of,
                RowSizes::Any,
                keeps_group_row::<WHOLE, WINDOW>
            ),
            offered!(
                table_digest_of,
                RowSizes::Any,
                attends_group_row::<WHOLE, WINDOW>
            ),
        ],
        BEHIND_ATTENTION,
        HEADS_OF_PLACES,
    ];
}

/// **The kernels of a step without a picture**, in a model that takes pictures. Sizes and pages are
/// those of [`catalog_ranks_5376`].
#[must_use]
pub fn catalog_ranks_5376_words<const WHOLE: usize, const WINDOW: usize>(
    sizes: &[BatchBucketWire],
) -> KernelCatalogWire {
    v6e::of_v6e(offer::ranks::catalog(
        &Rows::<WHOLE, WINDOW>::OF_WORDS,
        sizes,
    ))
}

/// Why a row of [`catalog_ranks_5376_words`] gives no entry at `sizes`.
#[must_use]
pub fn faults_ranks_5376_words<const WHOLE: usize, const WINDOW: usize>(
    sizes: &[BatchBucketWire],
) -> Vec<String> {
    offer::ranks::faults(&Rows::<WHOLE, WINDOW>::OF_WORDS, sizes)
}

/// **The kernels of a step with a picture**, for steps of 512 and of 1,024 rows.
#[must_use]
pub fn catalog_ranks_5376_pictures<const WHOLE: usize, const WINDOW: usize>(
    sizes: &[BatchBucketWire],
) -> KernelCatalogWire {
    v6e::of_v6e(offer::ranks::catalog(
        &Rows::<WHOLE, WINDOW>::OF_PICTURES,
        sizes,
    ))
}

/// Why a row of [`catalog_ranks_5376_pictures`] gives no entry at `sizes`.
#[must_use]
pub fn faults_ranks_5376_pictures<const WHOLE: usize, const WINDOW: usize>(
    sizes: &[BatchBucketWire],
) -> Vec<String> {
    offer::ranks::faults(&Rows::<WHOLE, WINDOW>::OF_PICTURES, sizes)
}
