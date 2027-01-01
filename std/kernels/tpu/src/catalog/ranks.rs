//! The rows of a plan in which each of eight ranks has a chip ([`crate::contracts::ranks`]): an
//! operator over all ranks is one unit.
use super::*;
use crate::contracts::ranks::{
    all_adds, all_angles, all_attend, all_embeds, all_gate, all_keep, all_norms, all_heads_sampled,
    all_turn, all_picked_heads_sampled, all_products, all_products_summed,
};

fn embeds_row(n: RowNumbers<'_, '_>) -> Result<all_embeds::Variant, &'static str> {
    let (live, rows) = n.live("ROWS")?;
    all_embeds::variant(0, live, rows)
}

fn angles_row(n: RowNumbers<'_, '_>) -> Result<all_angles::Variant, &'static str> {
    let (live, rows) = n.live("ROWS")?;
    all_angles::variant(0, live, rows)
}

fn norms_row(n: RowNumbers<'_, '_>) -> Result<all_norms::Variant, &'static str> {
    let (live, rows) = n.live("ROWS")?;
    all_norms::variant(0, live, rows)
}

fn adds_row(n: RowNumbers<'_, '_>) -> Result<all_adds::Variant, &'static str> {
    let (live, rows) = n.live("ROWS")?;
    all_adds::variant(0, live, rows)
}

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

fn head_row(n: RowNumbers<'_, '_>) -> Result<all_heads_sampled::Variant, &'static str> {
    let (live, rows) = n.live("ROWS")?;
    all_heads_sampled::variant(0, live, rows)
}

fn picked_row(n: RowNumbers<'_, '_>) -> Result<all_picked_heads_sampled::Variant, &'static str> {
    let ((picked, picks), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
    all_picked_heads_sampled::variant(0, picked, picks, live, rows)
}

fn turns_row(n: RowNumbers<'_, '_>, row: usize) -> Result<all_turn::Variant, &'static str> {
    let (live, rows) = n.live("ROWS")?;
    all_turn::variant(row, live, rows)
}

fn gates_row(n: RowNumbers<'_, '_>) -> Result<all_gate::Variant, &'static str> {
    let (live, rows) = n.live("ROWS")?;
    all_gate::variant(0, live, rows)
}

fn keeps_row(n: RowNumbers<'_, '_>) -> Result<all_keep::Variant, &'static str> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    all_keep::variant(0, live, rows, requests, reqs, pages, MOST_PAGES, slots)
}

fn attends_row(n: RowNumbers<'_, '_>) -> Result<all_attend::Variant, &'static str> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    all_attend::variant(0, live, rows, requests, reqs, pages, MOST_PAGES, slots)
}

/// The rows of a dense model of width 4,096.
pub(super) const RANKS_4096: &[OfferedRow] = &[
    offered!(table_digest_of, RowSizes::Any, |n| embeds_row(n)),
    offered!(table_digest_of, RowSizes::Any, |n| angles_row(n)),
    offered!(table_digest_of, RowSizes::Any, |n| norms_row(n)),
    offered!(table_digest_of, RowSizes::Any, |n| adds_row(n)),
    offered!(table_digest_of, RowSizes::Any, |n| products_row(n, 0)),
    offered!(table_digest_of, RowSizes::Any, |n| products_row(n, 1)),
    offered!(table_digest_of, RowSizes::Any, |n| products_row(n, 2)),
    offered!(table_digest_of, RowSizes::Any, |n| summed_row(n, 0)),
    offered!(table_digest_of, RowSizes::Any, |n| summed_row(n, 1)),
    offered!(table_digest_of, RowSizes::OneRowEach, |n| head_row(n)),
    offered!(table_digest_of, RowSizes::SeveralRows, |n| picked_row(n)),
    offered!(table_digest_of, RowSizes::Any, |n| turns_row(n, 0)),
    offered!(table_digest_of, RowSizes::Any, |n| turns_row(n, 1)),
    offered!(table_digest_of, RowSizes::Any, |n| gates_row(n)),
    offered!(table_digest_of, RowSizes::Any, |n| keeps_row(n)),
    offered!(table_digest_of, RowSizes::Any, |n| attends_row(n)),
];

/// **The kernels of a dense model of width 4,096 on eight ranks, a chip each, for steps of
/// `sizes`.** A row that gives no entry is left out here, and [`faults_ranks`] names it.
#[must_use]
pub fn catalog_ranks(sizes: &[BatchBucketWire]) -> KernelCatalogWire {
    offer::ranks::catalog(&[RANKS_4096], sizes)
}

/// Why a row of [`catalog_ranks`] gives no entry at `sizes`.
#[must_use]
pub fn faults_ranks(sizes: &[BatchBucketWire]) -> Vec<String> {
    offer::ranks::faults(&[RANKS_4096], sizes)
}

/// Those of DeepSeek-V2-Lite.
pub(super) const RANKS_LATENT: &[&[OfferedRow]] = &[ranks_latent::ROWS];

/// **The kernels of DeepSeek-V2-Lite on eight ranks**, as [`catalog_ranks`].
#[must_use]
pub fn catalog_ranks_latent(sizes: &[BatchBucketWire]) -> KernelCatalogWire {
    offer::ranks::catalog(RANKS_LATENT, sizes)
}

/// Why a row of [`catalog_ranks_latent`] gives no entry at `sizes`.
#[must_use]
pub fn faults_ranks_latent(sizes: &[BatchBucketWire]) -> Vec<String> {
    offer::ranks::faults(RANKS_LATENT, sizes)
}
