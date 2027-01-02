//! Sorted key index over launch digests for `SimtCore::by_digest`.
use vstd::prelude::*;

verus! {

/// The key of a launch digest in `SimtCore::by_digest`: its first eight bytes, most significant
/// first (a shorter digest is padded with zeros). Two digests with one key are told apart by their
/// bytes.
pub(super) fn digest_key(code: &[u8]) -> u64 {
    let mut k: u64 = 0;
    let mut i: usize = 0;
    while i < 8
        invariant
            i <= 8,
        decreases 8 - i,
    {
        let b: u64 = if i < code.len() {
            code[i] as u64
        } else {
            0
        };
        k = (k << 8u64) | b;
        i += 1;
    }
    k
}

/// One entry of `SimtCore::by_digest`: its key, its place in `kernels`, and a kernel's block
/// (`None` for a pick or a collective).
pub(super) type Listed = (u64, usize, Option<[u32; 3]>);

/// The first place in `index` whose key is not below `key`, for an `index` in rising order of key.
/// For any other `index` it is some place in it or its end.
pub(super) fn first_at(index: &[Listed], key: u64) -> (r: usize)
    ensures
        r <= index@.len(),
{
    let (mut lo, mut hi) = (0usize, index.len());
    while lo < hi
        invariant
            lo <= hi <= index@.len(),
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        if index[mid].0 < key {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Inserts `one` into `index` after every entry whose key is not above its own, so the entries of
/// one key stay in the order they were loaded.
pub(super) fn note_kernel(index: &mut Vec<Listed>, one: Listed) {
    let (mut lo, mut hi) = (0usize, index.len());
    while lo < hi
        invariant
            lo <= hi <= index@.len(),
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        if index[mid].0 <= one.0 {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    index.insert(lo, one);
}

} // verus!
