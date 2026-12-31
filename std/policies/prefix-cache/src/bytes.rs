//! The hash of input bytes, which orders a node's children.
use vstd::prelude::*;

verus! {

/// The hash of a run with byte `w` appended, where `h` is the hash of the run before it.
pub(crate) open spec fn mix(h: u64, w: u8) -> u64 {
    ((h as int * 0x9e3779b97f4a7c15 + w as int + 1) % 0x1_0000_0000_0000_0000) as u64
}

/// The hash of a run of bytes. It only orders children: no result depends on two runs having
/// different hashes.
pub(crate) open spec fn hash_of(s: Seq<u8>) -> u64
    decreases s.len(),
{
    if s.len() == 0 {
        0
    } else {
        mix(hash_of(s.drop_last()), s.last())
    }
}

fn mix_byte(h: u64, w: u8) -> (r: u64)
    ensures
        r == mix(h, w),
{
    ((h as u128 * 0x9e3779b97f4a7c15 + w as u128 + 1) % 0x1_0000_0000_0000_0000) as u64
}

/// The hash of `n` bytes of `a` from `i`.
pub(crate) fn hash_bytes(a: &[u8], i: usize, n: usize) -> (h: u64)
    requires
        i + n <= a@.len(),
    ensures
        h == hash_of(a@.subrange(i as int, i + n)),
{
    let mut h: u64 = 0;
    let mut k: usize = 0;
    let len = a.len();
    assert(a@.subrange(i as int, i + 0).len() == 0);
    while k < n
        invariant
            k <= n,
            i + n <= len,
            len == a@.len(),
            h == hash_of(a@.subrange(i as int, i + k)),
        decreases n - k,
    {
        proof {
            let s = a@.subrange(i as int, i + k + 1);
            assert(s.drop_last() =~= a@.subrange(i as int, i + k));
            assert(s.last() == a@[i + k]);
        }
        h = mix_byte(h, a[i + k]);
        k += 1;
    }
    h
}

} // verus!
