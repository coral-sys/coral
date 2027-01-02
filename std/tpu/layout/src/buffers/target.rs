//! **What a right layout says**, and the lengths of a chip's array, for crates that cannot see the
//! bodies of the definitions.
#[cfg(verus_keep_ghost)]
use super::buffer::*;
#[cfg(verus_keep_ghost)]
use super::part::*;
#[cfg(verus_keep_ghost)]
use super::products::*;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{volume, width};
#[cfg(verus_keep_ghost)]
use coral_tpu_words::{size_of, ArrayKind};
use vstd::prelude::*;

verus! {

/// **No buffer stands twice, and each lies somewhere.**
pub proof fn lemma_right(t: Layout, j: int, k: int)
    requires
        layout_right(t),
        0 <= j < t.lasting@.len(),
        0 <= k < t.lasting@.len(),
    ensures
        all_fit(t.lasting@[k].buffer_layout),
        t.lasting@[j].name == t.lasting@[k].name ==> j == k,
{
    reveal(layout_right);
    let _ = (t.lasting@[j], t.lasting@[k]);
    assert(is_entry(t, j, t.lasting@[j].name as int) && is_entry(t, k, t.lasting@[k].name as int));
}

/// **The lengths of a chip's array**, and its bytes.
pub proof fn lemma_shape(l: StretchLayout)
    ensures
        shape(l).len() == l.array@.len(),
        forall|g: int|
            0 <= g < l.array@.len() ==> #[trigger] shape(l)[g] == match l.array@[g] {
                Some(i) => l.digits@[i as int],
                None => 1,
            },
        array_bytes(l) == width(l.element) * volume(shape(l)),
        buffer_bytes(l) == width(l.element) * volume(l.digits@),
{
}

/// A length times all others, one behind the other.
proof fn lemma_product(w: nat, s: Seq<u64>, d: Seq<nat>)
    requires
        d.len() == s.len(),
        forall|g: int| 0 <= g < s.len() ==> #[trigger] d[g] == s[g],
    ensures
        d.fold_left(w, |n: nat, x: nat| n * x) == w * volume(s),
    decreases s.len(),
{
    reveal(volume);
    reveal(Seq::fold_left);
    if s.len() > 0 {
        let before = s.drop_last();
        lemma_product(w, before, d.drop_last());
        lemma_reorder(w as int, volume(before), s.last() as int);
    }
}

/// **An array of this shape and width has as many bytes as its layout says.**
pub proof fn lemma_size(l: StretchLayout, k: ArrayKind)
    requires
        k.width == width(l.element) && k.dims.len() == shape(l).len(),
        forall|g: int| 0 <= g < k.dims.len() ==> #[trigger] k.dims[g] == shape(l)[g],
    ensures
        size_of(k) == array_bytes(l),
{
    lemma_product(k.width, shape(l), k.dims);
    reveal(size_of);
}

/// **A part is as long as its array.**
pub proof fn lemma_part_len(b: BufferLayout, k: int, c: int, bytes: Seq<u8>)
    requires
        all_fit(b),
        0 <= k < b.stretches@.len(),
    ensures
        fits(b.stretches@[k]),
        part_in(b, k, c, bytes).len() == array_bytes(b.stretches@[k]),
{
    lemma_each(b, k);
    lemma_array_some(b.stretches@[k]);
    reveal(part);
}

/// **What a right block says**, of its pieces as they stand in it.
pub proof fn lemma_block(b: BlockLayout)
    requires
        block_right(b),
    ensures
        forall|k: int|
            0 <= k < b.tables@.len() ==> (#[trigger] b.tables@[k]).bytes == width(
                b.tables@[k].element,
            ) * volume(b.tables@[k].shape@),
        forall|k: int|
            0 <= k < b.tables@.len() ==> (#[trigger] b.tables@[k]).at + b.tables@[k].bytes
                <= b.bytes,
        forall|k: int| 0 <= k < b.words@.len() ==> (#[trigger] b.words@[k]).at + 4 <= b.bytes,
        forall|j: int, k: int|
            0 <= j < k < b.tables@.len() ==> (#[trigger] b.tables@[j]).at + b.tables@[j].bytes <= (
            #[trigger] b.tables@[k]).at || b.tables@[k].at + b.tables@[k].bytes <= b.tables@[j].at,
        forall|j: int, k: int|
            0 <= j < k < b.words@.len() ==> (#[trigger] b.words@[j]).at + 4 <= (
            #[trigger] b.words@[k]).at || b.words@[k].at + 4 <= b.words@[j].at,
        forall|j: int, k: int|
            0 <= j < b.tables@.len() && 0 <= k < b.words@.len() ==> (#[trigger] b.tables@[j]).at
                + b.tables@[j].bytes <= (#[trigger] b.words@[k]).at || b.words@[k].at + 4
                <= b.tables@[j].at,
{
    reveal(block_right);
    assert forall|k: int| 0 <= k < b.tables@.len() implies (#[trigger] b.tables@[k]).bytes == width(
        b.tables@[k].element,
    ) * volume(b.tables@[k].shape@) by {
        assert(has_its_bytes(b.tables@[k]));
    }
    let n = b.tables@.len() as int;
    assert forall|k: int| 0 <= k < n implies piece_of(b, k) == (
        (#[trigger] b.tables@[k]).at as int,
        b.tables@[k].bytes as int,
    ) by {}
    assert forall|k: int| 0 <= k < b.words@.len() implies piece_of(b, n + k) == (
        (#[trigger] b.words@[k]).at as int,
        4int,
    ) by {}
}

} // verus!
