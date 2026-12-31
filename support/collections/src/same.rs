//! **Whether two lists are the same**: [`same`] for any list, and [`same_bytes`] for bytes that are
//! nearly always the same. To compare a part of a list, pass `vstd::slice::slice_subrange` of it.
//!
//! `std/kernels/manifest/src/lex.rs` has a `same_bytes` of its own with the same contract, since
//! its crate may depend on vstd alone.
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::std_specs::cmp::PartialEqSpec;

verus! {

/// Whether `a` and `b` are the same list: the same length, and the same value at every place. `==`
/// on `T` must hold exactly for identical values, as it does for every integer type and does not
/// for a float.
pub fn same<T: PartialEq>(a: &[T], b: &[T]) -> (r: bool)
    requires
        T::obeys_eq_spec(),
        forall|x: T, y: T| #[trigger] x.eq_spec(&y) == (x == y),
    ensures
        r == (a@ == b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len() == b@.len(),
            T::obeys_eq_spec(),
            forall|x: T, y: T| #[trigger] x.eq_spec(&y) == (x == y),
            forall|j: int| 0 <= j < i ==> a@[j] == b@[j],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    assert(a@ =~= b@);
    true
}

/// [`same`] for bytes that are nearly always the same, such as the pages of tokens that a prefix
/// cache lookup compares from the start of a prompt. It reads every byte and never leaves the loop
/// early, so the compiler can compare many bytes at once.
pub fn same_bytes(a: &[u8], b: &[u8]) -> (r: bool)
    ensures
        r == (a@ == b@),
{
    let n = a.len();
    if n != b.len() {
        return false;
    }
    let mut apart: u8 = 0;
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n == a@.len() == b@.len(),
            (apart == 0) == (forall|j: int| 0 <= j < i ==> a@[j] == b@[j]),
        decreases n - i,
    {
        let (x, y) = (a[i], b[i]);
        let here = x ^ y;
        proof {
            assert((x ^ y == 0) == (x == y)) by (bit_vector);
            assert((apart | here == 0) == (apart == 0 && here == 0)) by (bit_vector);
        }
        apart |= here;
        i += 1;
    }
    proof {
        if apart == 0 {
            assert(a@ =~= b@);
        }
    }
    apart == 0
}

} // verus!
