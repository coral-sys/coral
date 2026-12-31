//! **The typed `target` line** of a kernel manifest: [`ManifestTarget`], read vendor-neutrally. A
//! target is `<vendor>:<arch>:<warp>`: exactly two `:`, a non-empty vendor and a non-empty
//! architecture kept as spans, and a decimal warp width (the CPU reference device's manifests write
//! `cpu:ref:1`). What a vendor or an architecture name means is the backend plugin's to interpret;
//! this crate names no vendor.
use vstd::prelude::*;

#[allow(
    clippy::wildcard_imports,
    reason = "the byte-level spec and exec readers, most of them ghost-only under plain cargo"
)]
use crate::lex::*;
use crate::ManifestSpan;

verus! {

/// The `:` that separates a target's fields.
pub const TARGET_SEP: u8 = 58;

/// **A kernel binary's target**, from its `target <vendor>:<arch>:<warp>` line.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ManifestTarget {
    /// The vendor field, the bytes before the first `:` (non-empty).
    pub vendor: ManifestSpan,
    /// The architecture field, between the two `:` (non-empty).
    pub arch: ManifestSpan,
    /// The warp (wavefront) width in threads.
    pub warp: u32,
}

/// The target the token `[s, e)` writes: `<vendor>:<arch>:<warp>` with exactly two `:`, both names
/// non-empty and the warp a decimal `u32`.
pub closed spec fn spec_target_of(b: Seq<u8>, s: int, e: int) -> Option<ManifestTarget> {
    let c1 = spec_find(b, s, e, TARGET_SEP);
    let c2 = spec_find(b, c1 + 1, e, TARGET_SEP);
    let c3 = spec_find(b, c2 + 1, e, TARGET_SEP);
    if c1 >= e || c2 >= e || c3 < e || c1 == s || c2 == c1 + 1 {
        None
    } else {
        match spec_number(b, c2 + 1, e, u32::MAX as u64) {
            Some(warp) => Some(
                ManifestTarget {
                    vendor: ManifestSpan { start: s as usize, end: c1 as usize },
                    arch: ManifestSpan { start: (c1 + 1) as usize, end: c2 as usize },
                    warp: warp as u32,
                },
            ),
            None => None,
        }
    }
}

#[allow(clippy::manual_map, reason = "Verus verifies the match form")]
pub(crate) fn target_of(b: &[u8], s: usize, e: usize) -> (r: Option<ManifestTarget>)
    requires
        s <= e <= b@.len(),
    ensures
        r == spec_target_of(b@, s as int, e as int),
{
    let c1 = find(b, s, e, TARGET_SEP);
    let c2 = if c1 < e {
        find(b, c1 + 1, e, TARGET_SEP)
    } else {
        e
    };
    let c3 = if c2 < e {
        find(b, c2 + 1, e, TARGET_SEP)
    } else {
        e
    };
    if c1 >= e || c2 >= e || c3 < e || c1 == s || c2 == c1 + 1 {
        return None;
    }
    let arch_start = c1 + 1;
    match number(b, c2 + 1, e, u32::MAX as u64) {
        Some(warp) => Some(
            ManifestTarget {
                vendor: ManifestSpan { start: s, end: c1 },
                arch: ManifestSpan { start: arch_start, end: c2 },
                warp: warp as u32,
            },
        ),
        None => None,
    }
}

} // verus!
