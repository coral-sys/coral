//! **A buffer has no negative length** (`lemma_no_less_than_none`), whatever its layout says: a
//! proof that goes over a buffer's bytes needs it, also where nobody has looked whether they fit.
#[cfg(verus_keep_ghost)]
use super::products::*;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::volume;
use vstd::prelude::*;

verus! {

/// The bytes of a buffer are none or more.
pub proof fn lemma_no_less_than_none(b: BufferLayout)
    ensures
        0 <= all_bytes(b),
{
    let (n, each) = (b.blocks as int, block_bytes(b));
    if 0 < n {
        lemma_begins_late(b, b.stretches@.len() as int);
        lemma_signs(n, each);
    } else {
        assert(0 * each == 0);
    }
}

/// No stretch of a block begins before the block.
proof fn lemma_begins_late(b: BufferLayout, k: int)
    requires
        0 < b.blocks,
        0 <= k <= b.stretches@.len(),
    ensures
        0 <= begins(b, k),
    decreases k,
{
    if 0 < k {
        lemma_begins_late(b, k - 1);
        let (l, n) = (b.stretches@[k - 1], b.blocks as int);
        lemma_volume_none(l.digits@);
        let (w, c) = (wide(l), cells(l));
        assert(0 <= c / n) by {
            vstd::arithmetic::div_mod::lemma_div_pos_is_pos(c, n);
        }
        lemma_signs(w, c / n);
    }
}

/// A shape has no negative number of places.
proof fn lemma_volume_none(s: Seq<u64>)
    ensures
        0 <= volume(s),
    decreases s.len(),
{
    reveal(volume);
    if s.len() > 0 {
        lemma_volume_none(s.drop_last());
        let (v, d) = (volume(s.drop_last()), s.last() as int);
        lemma_signs(v, d);
    }
}

} // verus!
