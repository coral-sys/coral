//! **Picks of the matrix library** (trust assumption `simt-picks`).
use crate::device::Gpu;
use crate::table::PickParts;
use crate::backend::VendorDriver;
use vstd::prelude::*;

verus! {

/// `Gpu::blaslt_digest`: the digest of the BLASLt library the device opened (its pinned tree's), if
/// any.
// Trust assumption `simt-picks`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_blaslt_digest<V: VendorDriver>(dev: &Gpu<V>) -> (r: Option<
    [u8; 32],
>) {
    dev.blaslt_digest()
}

/// `Gpu::admit_blaslt` of the product, the bucket, the algorithm and the workspace bound of
/// `parts`: the pick's index.
// Trust assumption `simt-picks`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_admit_pick<V: VendorDriver>(
    dev: &mut Gpu<V>,
    parts: &PickParts,
) -> (r: Result<u32, i32>) {
    dev.admit_blaslt(&parts.template, parts.rows, &parts.algo, parts.max_workspace).map_err(
        |e| e.code() as i32,
    )
}

} // verus!
