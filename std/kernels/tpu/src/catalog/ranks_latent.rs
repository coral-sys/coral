//! **The rows of DeepSeek-V2-Lite over eight ranks**, each with a chip
//! ([`crate::contracts::ranks`]): its attention over latents with what comes before it, its experts
//! with a shared block that has no gate, and the operators that Llama and Qwen3.6 have too, at its
//! sizes.
use super::*;
use crate::contracts::ranks::experts::{all_experts_shared, all_routes};
use crate::contracts::ranks::latent::{all_attend_latent, all_latent_in};
use crate::contracts::ranks::{
    all_adds, all_embeds, all_gate, all_heads_sampled, all_norms, all_picked_heads_sampled,
    all_products, all_products_summed,
};
use crate::pools::LATENTS_2;

fn products_row(n: RowNumbers<'_, '_>, row: usize) -> Result<all_products::Variant, &'static str> {
    let (live, rows) = n.live("ROWS")?;
    all_products::variant(row, live, rows)
}

fn summed_row(
    n: RowNumbers<'_, '_>,
    row: usize,
) -> Result<all_products_summed::Variant, &'static str> {
    let (live, rows) = n.live("ROWS")?;
    all_products_summed::variant(row, live, rows)
}

fn latent_in_row(n: RowNumbers<'_, '_>) -> Result<all_latent_in::Variant, &'static str> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    let most = LATENTS_2.MAX_PAGES;
    all_latent_in::variant(0, live, rows, requests, reqs, pages, most, slots)
}

fn attends_row(n: RowNumbers<'_, '_>) -> Result<all_attend_latent::Variant, &'static str> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    let most = LATENTS_2.MAX_PAGES;
    all_attend_latent::variant(0, live, rows, requests, reqs, pages, most, slots)
}

/// The rows, in the order of the model: the embedding, a layer's attention, the dense layer, a
/// layer's experts, the head.
pub(super) const ROWS: &[OfferedRow] = &[
    offered!(table_digest_of, RowSizes::Any, |n| {
        let (live, rows) = n.live("ROWS")?;
        all_embeds::variant(1, live, rows)
    }),
    offered!(table_digest_of, RowSizes::Any, |n| {
        let (live, rows) = n.live("ROWS")?;
        all_norms::variant(2, live, rows)
    }),
    offered!(table_digest_of, RowSizes::Any, |n| products_row(n, 14)),
    offered!(table_digest_of, RowSizes::Any, |n| products_row(n, 15)),
    offered!(table_digest_of, RowSizes::Any, |n| latent_in_row(n)),
    offered!(table_digest_of, RowSizes::Any, |n| attends_row(n)),
    offered!(table_digest_of, RowSizes::Any, |n| summed_row(n, 7)),
    offered!(table_digest_of, RowSizes::Any, |n| {
        let (live, rows) = n.live("ROWS")?;
        all_adds::variant(4, live, rows)
    }),
    offered!(table_digest_of, RowSizes::Any, |n| products_row(n, 16)),
    offered!(table_digest_of, RowSizes::Any, |n| {
        let (live, rows) = n.live("ROWS")?;
        all_gate::variant(2, live, rows)
    }),
    offered!(table_digest_of, RowSizes::Any, |n| summed_row(n, 8)),
    offered!(table_digest_of, RowSizes::Any, |n| {
        let (live, rows) = n.live("ROWS")?;
        all_routes::variant(1, live, rows)
    }),
    offered!(table_digest_of, RowSizes::Any, |n| {
        let (live, rows) = n.live("ROWS")?;
        all_experts_shared::variant(0, live, rows)
    }),
    offered!(table_digest_of, RowSizes::OneRowEach, |n| {
        let (live, rows) = n.live("ROWS")?;
        all_heads_sampled::variant(2, live, rows)
    }),
    offered!(table_digest_of, RowSizes::SeveralRows, |n| {
        let ((picked, picks), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
        all_picked_heads_sampled::variant(1, picked, picks, live, rows)
    }),
];

#[cfg(test)]
#[path = "ranks_latent_tests.rs"]
mod tests;
