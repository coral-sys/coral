//! The proof of [`crate::contiguous_copy::copy_words`].
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use crate::column::{lemma_only_same, lemma_place, only, word_of, Column};
#[cfg(verus_keep_ghost)]
use crate::word::word_at;
use vstd::prelude::*;

verus! {

/// Without a word there is nothing to write.
// verus-lint: allow(bytes): the block's bytes are what this crate is about
pub(crate) proof fn lemma_none(b: Seq<u8>, c: Column)
    requires
        c.n * c.width() == 0,
    ensures
        only(b, b, c) && c.n == 0,
{
    lemma_only_same(b, c);
    if c.n > 0 {
        vstd::arithmetic::mul::lemma_mul_strictly_positive(c.n as int, c.width());
    }
}

/// The words of a packed column end inside the block.
pub(crate) proof fn lemma_ends(c: Column, len: int)
    requires
        c.wf(len) && c.step == c.width() && c.n * c.width() > 0,
    ensures
        c.n > 0 && c.at + c.n * c.width() <= len,
{
    if c.n == 0 {
        vstd::arithmetic::mul::lemma_mul_basics(c.width());
    }
    vstd::arithmetic::mul::lemma_mul_is_distributive_sub_other_way(c.width(), c.n as int, 1);
}

/// A block whose bytes from `c.at` on are `from`, and that is `old` elsewhere, has the words of
/// `from` as those of `c`.
// verus-lint: allow(bytes): the block's bytes are what this crate is about
pub(crate) proof fn lemma_copied(old: Seq<u8>, new: Seq<u8>, c: Column, from: Seq<u8>)
    requires
        c.wf(old.len() as int) && c.step == c.width() && from.len() == c.n * c.width() && c.at
            + from.len() <= old.len(),
        new.len() == old.len() && new.subrange(c.at as int, c.at + from.len()) =~= from,
        forall|j: int|
            0 <= j < old.len() && !(c.at <= j < c.at + from.len()) ==> #[trigger] new[j] == old[j],
    ensures
        only(old, new, c),
        forall|k: int|
            0 <= k < c.n ==> #[trigger] word_of(new, c, k) == word_at(
                from,
                k * c.width(),
                c.kind.den(),
            ),
{
    let w = c.width();
    assert(only(old, new, c)) by {
        reveal(only);
        assert forall|j: int|
            0 <= j < old.len() && (forall|i: int| !#[trigger] c.has(i, j)) implies #[trigger] new[j]
            == old[j] by {
            if c.at <= j < c.at + from.len() {
                let i = (j - c.at) / w;
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(j - c.at, w);
                vstd::arithmetic::mul::lemma_mul_is_commutative(w, i);
                vstd::arithmetic::div_mod::lemma_div_pos_is_pos(j - c.at, w);
                if i >= c.n {
                    vstd::arithmetic::mul::lemma_mul_inequality(c.n as int, i, w);
                }
                assert(c.has(i, j));
            }
        }
    }
    assert forall|k: int| 0 <= k < c.n implies #[trigger] word_of(new, c, k) == word_at(
        from,
        k * w,
        c.kind.den(),
    ) by {
        reveal(word_of);
        lemma_place(c, old.len() as int, k);
        vstd::arithmetic::mul::lemma_mul_inequality(k + 1, c.n as int, w);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(w, k, 1);
        vstd::arithmetic::mul::lemma_mul_nonnegative(k, w);
        assert(new.subrange(c.first(k), c.first(k) + w) =~= new.subrange(
            c.at as int,
            c.at + from.len(),
        ).subrange(k * w, k * w + w));
    }
}

} // verus!
