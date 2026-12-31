//! **The launch digest of code**: what a plan names a kernel or a product of the matrix library by.
//! It is the SHA-256 of bytes that `crate::table` says and hashes from the file, so what the proofs
//! say of it is what the digest is. That two different texts have two digests is SHA-256's to give,
//! and trusted.
//!
//! A kernel's block, a product's rows and the names of both are not in the bytes. Files that differ
//! in these alone have one digest, and a launch chooses among them by its block or its rows.
use super::CodeFile;
#[cfg(verus_keep_ghost)]
use super::CodeContent;
#[cfg(verus_keep_ghost)]
use crate::key::KernelCodeView;
#[cfg(verus_keep_ghost)]
use crate::table::{facts_said, pick_said};
use crate::table::{kernel_digest, pick_parts};
#[cfg(verus_keep_ghost)]
use coral_tcb::digest::spec_sha256;
use vstd::prelude::*;

verus! {

/// **The bytes whose SHA-256 is the launch digest of code that holds `c`**; none for code that no
/// launch can name.
pub(crate) closed spec fn code_said(c: CodeContent) -> Option<Seq<u8>> {
    match c {
        CodeContent::Kernel(sha, symbol, smem, _, cluster, by_value) => facts_said(
            sha,
            KernelCodeView { symbol, smem, cluster, attrs: Seq::empty(), by_value },
        ),
        CodeContent::Pick(manifest) => pick_said(manifest),
    }
}

/// The first 32 bytes of `s`.
spec fn first_32(s: Seq<u8>) -> [u8; 32] {
    [
        s[0],
        s[1],
        s[2],
        s[3],
        s[4],
        s[5],
        s[6],
        s[7],
        s[8],
        s[9],
        s[10],
        s[11],
        s[12],
        s[13],
        s[14],
        s[15],
        s[16],
        s[17],
        s[18],
        s[19],
        s[20],
        s[21],
        s[22],
        s[23],
        s[24],
        s[25],
        s[26],
        s[27],
        s[28],
        s[29],
        s[30],
        s[31],
    ]
}

/// The bytes of a digest are the digest.
proof fn lemma_first_32(d: [u8; 32])
    ensures
        first_32(d@) == d,
{
    assert(first_32(d@)@ =~= d@);
    assert(first_32(d@) =~= d);
}

/// **The launch digest of code that holds `c`**: the SHA-256 of `code_said`.
pub(crate) closed spec fn spec_code_digest(c: CodeContent) -> Option<[u8; 32]> {
    match code_said(c) {
        Some(s) => Some(first_32(spec_sha256(s))),
        None => None,
    }
}

/// **The launch digest of code `c`.** Both what is loaded under a digest and what is asked of a
/// plan by it take the digest from here. `None` for a symbol that is not ASCII, or a pick's
/// manifest that is refused.
pub(crate) fn code_digest(c: &CodeFile<'_>) -> (r: Option<[u8; 32]>)
    ensures
        r matches Some(d) ==> spec_code_digest(c.content()) == Some(d),
{
    let r = match c {
        CodeFile::Kernel(k) => kernel_digest(k),
        CodeFile::Pick(p) => match pick_parts(p.manifest.as_slice()) {
            Ok(x) => Some(x.digest),
            Err(_) => None,
        },
    };
    proof {
        if let Some(d) = r {
            lemma_first_32(d);
        }
    }
    r
}

} // verus!
