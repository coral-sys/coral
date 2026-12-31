//! The digests of the server: SHA-256, and the one that it pins files by.
use vstd::prelude::*;

verus! {

/// **The SHA-256 digest of `bytes`.**
pub fn sha256(bytes: &[u8]) -> (d: [u8; 32])
    ensures
        d@ == coral_tcb::digest::spec_sha256(bytes@),
{
    coral_tcb::digest::sha256(bytes)
}

/// Whether the sums were compiled for processors with AVX2, and run on no other.
pub fn built_for_avx2() -> bool {
    coral_tcb::digest::built_for_avx2()
}

/// **The digest that a checkpoint's file is pinned by**: the SHA-256 of its pieces' SHA-256s.
pub fn file_digest(bytes: &[u8]) -> (d: [u8; 32])
    ensures
        d@ == coral_tcb::digest::spec_file_digest(bytes@),
{
    coral_runtime_plugin::plugin::checkpoint::pieces::file_digest(bytes)
}

} // verus!
