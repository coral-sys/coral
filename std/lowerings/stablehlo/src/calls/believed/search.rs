//! **The searches through the lists of digests**, for any list.
//!
//! They stand by themselves and name none of the lists: a proof is given all that its module names,
//! and with some hundred bytes of digests each of these small ones cost over a million.
#[cfg(verus_keep_ghost)]
use super::{is_among, sighted::sight_in};
use super::sighted::Sighted;
use vstd::prelude::*;

verus! {

/// The two are one digest.
fn one_digest(a: &[u8; 32], b: &[u8; 32]) -> (r: bool)
    ensures
        r == (a@ == b@),
{
    let mut i: usize = 0;
    while i < 32
        invariant
            i <= 32,
            forall|j: int| 0 <= j < i ==> #[trigger] a@[j] == b@[j],
        decreases 32 - i,
    {
        if a[i] != b[i] {
            assert(a@[i as int] != b@[i as int]);
            return false;
        }
        i += 1;
    }
    proof {
        assert(a@ =~= b@);
    }
    true
}

/// Whether the digest is one of `list`.
pub(super) fn among(digest: &[u8; 32], list: &[[u8; 32]]) -> (r: bool)
    ensures
        r == is_among(digest@, list@),
{
    let mut j: usize = 0;
    while j < list.len()
        invariant
            j <= list@.len(),
            forall|k: int| 0 <= k < j ==> digest@ != #[trigger] list@[k]@,
        decreases list@.len() - j,
    {
        if one_digest(digest, &list[j]) {
            proof {
                reveal(is_among);
                assert(digest@ == list@[j as int]@);
            }
            return true;
        }
        j += 1;
    }
    proof {
        reveal(is_among);
    }
    false
}

/// From entry `j` on: that entry, if it has the digest, and else what is found behind it.
proof fn lemma_from_entry(digest: Seq<u8>, list: Seq<Sighted>, j: int)
    requires
        0 <= j < list.len(),
    ensures
        sight_in(digest, list.skip(j)) == if list[j].sha256@ == digest {
            Some(list[j])
        } else {
            sight_in(digest, list.skip(j + 1))
        },
{
    let rest = list.skip(j);
    assert(rest[0] == list[j]);
    assert(rest.subrange(1, rest.len() as int) =~= list.skip(j + 1));
}

/// The first entry of `list` with this digest.
pub(super) fn found_in(digest: &[u8; 32], list: &[Sighted]) -> (r: Option<Sighted>)
    ensures
        r == sight_in(digest@, list@),
{
    let mut j: usize = 0;
    let ghost (own, all) = (digest@, list@);
    assert(all.skip(0) =~= all);
    while j < list.len()
        invariant
            own == digest@ && all == list@ && j <= all.len(),
            sight_in(own, all) == sight_in(own, all.skip(j as int)),
        decreases all.len() - j,
    {
        proof {
            lemma_from_entry(own, all, j as int);
        }
        if one_digest(&list[j].sha256, digest) {
            return Some(list[j]);
        }
        j += 1;
    }
    None
}

} // verus!
