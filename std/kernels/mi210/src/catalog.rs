//! The MI210 kernel catalog: one entry per served kernel (or two-launch chain) and row bucket set,
//! each saying what it covers as data ([`CoversWire`]) and building its contract, binding and
//! buffer roles from a [`NeedWire`]. A plan builder asks `KernelCatalogWire::select`; the catalog
//! names no model. The lists are in the files of `catalog/`: at width 4,096 `drafts.rs` for one GPU
//! and `drafts_two.rs` for two, at width 5,376 `h5376.rs` and `picture.rs`.
//!
//! An entry follows from a variant of a contract written with `#[kernel_contract]`
//! (`catalog/served.rs`).
#[macro_use] // `served!` and `shared!`, for the files below it
mod served;
pub mod blocks;
mod drafts;
pub mod drafts_two;
mod by_input;
mod choice;
mod h5376;
mod picture;

use crate::contracts::paged::attention::{split_kv, uattn};
use crate::contracts::paged::{kv_write::kv_write, prefix::pfx_fwd, rotary::rotary_qk};
use crate::places::bucket;
use crate::pools::{in_range32, page_count};
use coral_plan_schema::data::*;
use coral_plan_schema::kernel::*;
use blocks::blocks;
use served::{Numbers, Served};

// Types and no `pub use`, as in `crate::pools`: that would hand on the contract macros too.
/// The kernels for one shape of model on a number of GPUs, each with the steps at which it is
/// right.
pub type KernelList = choice::KernelList;
/// One kernel of a list, with the steps at which it is right.
pub type Kernel = choice::Kernel;
/// The kernels of a list as a target takes them, checked as its crate compiles.
pub type Chosen = choice::Chosen;
/// One of several kernels that do one operation.
pub type AlternativeKernel = choice::AlternativeKernel;

/// The kernels at width 4,096 on one GPU, for a model whose requests may have draft tokens.
pub const H4096_ONE_GPU: &KernelList = &drafts::ONE_GPU;
/// The same on two GPUs.
pub const H4096_TWO_GPUS: &KernelList = &drafts_two::TWO_GPUS;
/// [`H4096_TWO_GPUS`] for a target with a drafter that reads its table at every captured row, so
/// that each has a token of the vocabulary. Its passes have kernels of their own
/// ([`drafts_two::draft_head`]), which the target lists.
pub const H4096_TWO_GPUS_EVERY_ROW_FED: &KernelList = &drafts_two::TWO_GPUS_EVERY_ROW_FED;
/// The kernels at width 5,376 on two GPUs, for a model whose sliding-window layers have a store of
/// their own.
pub const H5376_TEXT: &KernelList = &h5376::TEXT;
/// [`H5376_TEXT`] for a model whose prompt has tokens that stand for the rows of a picture, for
/// records without one. The kernels and their launches are the same; the first operator and both
/// attentions have a contract of their own, since the model's graph says another thing there.
pub const H5376_TEXT_ONLY: &KernelList = &picture::WORDS;
/// The same for records with a picture.
pub const H5376_PLACES: &KernelList = &picture::PLACES;

/// The device kind and architecture every entry runs on.
pub const TARGET: &str = "hip:gfx90a:64";

/// **The table's name for the entry whose launch digest is `digest`**, or none for a digest the
/// table does not hold: the first of the names that share it.
#[must_use]
pub fn entry_of(digest: &[u8]) -> Option<&'static str> {
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    crate::launch_digests::LAUNCH_DIGESTS
        .iter()
        .find(|(_, d)| *d == hex)
        .map(|(name, _)| *name)
}

/// Variant `variant` of the unified attention, at the most pages of its own pool. Refused where the
/// plan's pool has another page.
fn uattn_row(n: &Numbers<'_, '_>, variant: usize) -> Result<uattn::Variant, &'static str> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    let variant = in_range32(
        |most| uattn::variant(variant, live, rows, requests, reqs, pages, most, slots),
        |r| r.S,
    )?;
    n.page_row(&[variant.S.PAGE_BYTES as u64])?;
    Ok(variant)
}

/// Variant `variant` of the split pair, for steps of one row a request, as [`uattn_row`].
fn split_row(n: &Numbers<'_, '_>, variant: usize) -> Result<split_kv::Variant, &'static str> {
    let ((live, rows), (requests, _)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    let variant = in_range32(
        |most| {
            let blocks = blocks(split_kv::LAUNCHES, variant, rows, rows);
            split_kv::variant(variant, live, rows, requests, pages, most, slots, blocks)
        },
        |r| r.S,
    )?;
    n.page_row(&[variant.S.PAGE_BYTES as u64])?;
    Ok(variant)
}

/// Variant `variant` of the rotary turn.
fn rotary_row(n: &Numbers<'_, '_>, variant: usize) -> Result<rotary_qk::Variant, &'static str> {
    let (live, rows) = n.live("ROWS")?;
    rotary_qk::variant(variant, live, rows)
}

/// Variant `variant` of the KV write, at up to `most` pages: its build counts bytes in 64 bits, so
/// its pool has as many as any ([`page_count`]). Refused where the plan's pool has another page.
fn kv_write_row(
    n: &Numbers<'_, '_>,
    variant: usize,
    most: usize,
) -> Result<kv_write::Variant, &'static str> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, most, slots) = (n.param("pages")?, page_count(most)?, n.param("slots")?);
    let variant = kv_write::variant(variant, live, rows, requests, reqs, pages, most, slots)?;
    n.page_row(&[variant.S.PAGE_BYTES as u64])?;
    Ok(variant)
}

/// Variant `variant` of the prefix prefill, at up to `most` pages, as [`kv_write_row`].
fn pfx_row(
    n: &Numbers<'_, '_>,
    variant: usize,
    most: usize,
) -> Result<pfx_fwd::Variant, &'static str> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, most, slots) = (n.param("pages")?, page_count(most)?, n.param("slots")?);
    let variant = pfx_fwd::variant(variant, live, rows, requests, reqs, pages, most, slots)?;
    n.page_row(&[variant.S.PAGE_BYTES as u64])?;
    Ok(variant)
}

/// The catalog of a server on one GPU and on two, by what its target takes for each.
#[must_use]
pub fn catalog(on_one: &Chosen, on_two: &Chosen) -> KernelCatalogWire {
    joined(on_one.catalog(), on_two.catalog())
}

/// [`catalog`] for a target whose steps on two GPUs are followed by the passes of a drafter
/// (`Chosen::catalog_with_passes`).
#[must_use]
pub fn catalog_with_passes(on_one: &Chosen, on_two: &Chosen) -> KernelCatalogWire {
    joined(on_one.catalog(), on_two.catalog_with_passes())
}

fn joined(mut one: KernelCatalogWire, mut two: KernelCatalogWire) -> KernelCatalogWire {
    // One GPU samples on both, so that kernel is asked for alike: at a step that both have it
    // stands once.
    for e in &mut two.entries {
        for o in one.entries.iter().filter(|o| o.id == e.id) {
            if (CoversWire {
                buckets: vec![],
                ..o.covers.clone()
            }) == (CoversWire {
                buckets: vec![],
                ..e.covers.clone()
            }) {
                e.covers.buckets.retain(|c| !o.covers.buckets.contains(c));
            }
        }
    }
    one.entries.extend(two.entries);
    one.batch_buckets.extend(two.batch_buckets);
    one.weight_relayouts.extend(two.weight_relayouts);
    one
}

/// **The contract of paged kernel `entry` at `rows` rows and `reqs` requests, with its masked
/// cells** in that contract's own numbering (`served::masked`), from the lists above: each is that
/// of the row that a plan gets, so that who asks the kernel masks what is served. `None` for a
/// kernel that has no such cell, as most split pairs, and what is no attention.
///
/// # Errors
/// An entry that is no paged kernel's, or not served at that class: its list is not known, which is
/// not an empty list.
pub fn masked_family(
    entry: &str,
    rows: u64,
    reqs: u64,
) -> Result<Option<(ContractWire, Vec<ViewWire>)>, String> {
    let at = bucket(reqs, rows);
    let of = |list: &[Served]| served::masked(list, entry, at);
    let lists = [H4096_ONE_GPU, H4096_TWO_GPUS, H5376_TEXT];
    let (contract, views) = served::masked(lists.into_iter().flat_map(|l| l.rows(at)), entry, at)
        .or_else(|| of(&drafts_two::draft_head::PAGED))
        .or_else(|| of(&picture::GROUPS))
        .or_else(|| of(&picture::PAIR_OF_ROWS))
        .or_else(|| of(&picture::WHOLE_CHAT))
        .ok_or_else(|| format!("paged entry {entry}: no list of its masked cells"))?;
    Ok((!views.is_empty()).then_some((contract, views)))
}

/// `a` and `b`, each by its rows, as one list by the rows. Of two of the same rows the one with
/// fewer requests stands first.
#[must_use]
pub const fn in_order<const N: usize>(
    a: &[BatchBucketWire],
    b: &[BatchBucketWire],
) -> [BatchBucketWire; N] {
    assert!(a.len() + b.len() == N);
    let mut out = [bucket(0, 0); N];
    let (mut i, mut j) = (0, 0);
    while i + j < N {
        let first = j == b.len()
            || (i < a.len()
                && (a[i].tokens < b[j].tokens
                    || (a[i].tokens == b[j].tokens && a[i].requests < b[j].requests)));
        out[i + j] = if first { a[i] } else { b[j] };
        if first {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

/// **The kernels of the encoder of Gemma 3's pictures**, one picture a record. No server opens a
/// plan of theirs yet.
pub fn catalog_picture() -> KernelCatalogWire {
    picture::catalog()
}

/// Why [`catalog_picture`] lacks an entry that a contract's row should give, by the row; none,
/// unless a contract's text or its place is at fault. It is a list and cannot say it. Of what a
/// target takes, `Chosen::faults` says it.
#[must_use]
pub fn faults() -> Vec<String> {
    served::faults("catalog/picture.rs", &picture::SERVED)
}

#[cfg(test)]
#[path = "catalog_tests.rs"]
mod tests;
