//! **A column whose words lie somewhere as they are is written by one copy** ([`copy_words`]):
//! bytes of the column's own kind, one word after the other.
use crate::column::Column;
#[cfg(verus_keep_ghost)]
use crate::column::{only, word_of};
#[cfg(verus_keep_ghost)]
use crate::word::word_at;
use vstd::prelude::*;

verus! {

/// **The words of `c` become those that lie in `from`**, and no other byte changes.
// verus-lint: allow(bytes): the block's bytes are what this crate is about
pub fn copy_words(b: &mut [u8], c: &Column, from: &[u8])
    requires
        c.wf(old(b)@.len() as int) && c.step == c.width() && from@.len() == c.n * c.width(),
    ensures
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
        forall|k: int|
            0 <= k < c.n ==> #[trigger] word_of(final(b)@, *c, k) == word_at(
                from@,
                k * c.width(),
                c.kind.den(),
            ),
{
    let len = from.len();
    if len == 0 {
        proof {
            crate::contiguous_copy_proof::lemma_none(b@, *c);
        }
        return;
    }
    proof {
        crate::contiguous_copy_proof::lemma_ends(*c, b@.len() as int);
    }
    let (_, rest) = b.split_at_mut(c.at);
    let (w, _) = rest.split_at_mut(len);
    w.copy_from_slice(from);
    proof {
        crate::contiguous_copy_proof::lemma_copied(old(b)@, b@, *c, from@);
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::column::put;
    use crate::column::width_of;
    use coral_spec::model::value::WordKindData::{I32, U32, U8};

    /// One copy leaves the same block as a word at a time, the bytes around it untouched.
    #[test]
    fn a_copy_is_the_words_one_by_one() {
        let bytes: Vec<u8> = (0..=255).collect();
        for kind in [U8, U32, I32] {
            let width = width_of(kind);
            let c = Column {
                at: 3,
                step: width,
                n: bytes.len() / width,
                kind,
            };
            let (mut one, mut all) = (vec![7u8; bytes.len() + 8], vec![7u8; bytes.len() + 8]);
            copy_words(&mut all, &c, &bytes);
            for (i, x) in bytes.chunks(width).enumerate() {
                let mut word = [0u8; 4];
                word[..width].copy_from_slice(x);
                let v = if matches!(kind, I32) {
                    i64::from(i32::from_le_bytes(word))
                } else {
                    i64::from(u32::from_le_bytes(word))
                };
                put(&mut one, &c, i, v);
            }
            assert_eq!(all, one);
            assert_eq!(
                (&all[..3], &all[3..259], &all[259..]),
                (&[7u8; 3][..], &bytes[..], &[7u8; 5][..])
            );
        }
    }
}
