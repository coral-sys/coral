//! **The bytes of a chip's array** against the elements of the buffer (`lemma_by_element`).
#[cfg(verus_keep_ghost)]
use super::cell::*;
#[cfg(verus_keep_ghost)]
use super::places::*;
#[cfg(verus_keep_ghost)]
use super::products::*;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{flat, inside, unflat, volume};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse};
use vstd::prelude::*;

verus! {

pub(crate) proof fn lemma_shape_some(l: StretchLayout)
    requires
        fits(l),
    ensures
        all_some(shape(l)),
        0 < wide(l),
{
    lemma_width(l.element);
    assert forall|g: int| 0 <= g < shape(l).len() implies 0 < #[trigger] shape(l)[g] by {
        if let Some(i) = l.array@[g] {
            assert(stands(l, g, i as int));
            reveal(fits);
        }
    }
}

/// An array has bytes.
pub proof fn lemma_array_some(l: StretchLayout)
    requires
        fits(l),
    ensures
        0 < array_bytes(l),
{
    lemma_shape_some(l);
    lemma_volume_some(shape(l));
    let (w, v) = (wide(l), volume(shape(l)));
    lemma_signs(w, v);
}

/// A buffer has bytes.
pub proof fn lemma_buffer_some(l: StretchLayout)
    requires
        fits(l),
    ensures
        0 < buffer_bytes(l),
{
    lemma_width(l.element);
    assert(all_some(l.digits@)) by {
        reveal(fits);
    }
    lemma_volume_some(l.digits@);
    let (w, n) = (wide(l), cells(l));
    lemma_signs(w, n);
}

/// A byte of the array: its element lies inside, and so does the byte of the buffer.
pub(crate) proof fn lemma_byte(l: StretchLayout, c: int, b: int)
    requires
        fits(l),
        0 <= c < CHIPS,
        0 <= b < array_bytes(l),
    ensures
        0 <= b / wide(l) < volume(shape(l)) && 0 <= b % wide(l) < wide(l),
        b == wide(l) * (b / wide(l)) + b % wide(l),
        inside(shape(l), unflat(shape(l), b / wide(l))),
        0 <= byte_at(l, c, b) < buffer_bytes(l),
{
    let (w, v) = (wide(l), volume(shape(l)));
    lemma_shape_some(l);
    lemma_fundamental_div_mod(b, w);
    let (q, r) = (b / w, b % w);
    lemma_digit_below(q, v, r, w);
    lemma_unflat(shape(l), q);
    lemma_back(l, c, unflat(shape(l), q));
    let (n, m) = (cell_at(l, c, unflat(shape(l), q)), cells(l));
    lemma_digit_below(n, m, r, w);
}

/// Byte `k` of the element at place `y` of a part.
pub(crate) proof fn lemma_part_byte(l: StretchLayout, c: int, bytes: Seq<u8>, y: Seq<int>, k: int)
    requires
        fits(l),
        0 <= c < CHIPS,
        inside(shape(l), y),
        0 <= k < wide(l),
    ensures
        0 <= wide(l) * flat(shape(l), y) <= array_bytes(l) - wide(l),
        0 <= wide(l) * cell_at(l, c, y) <= buffer_bytes(l) - wide(l),
        part(l, c, bytes)[wide(l) * flat(shape(l), y) + k] == bytes[wide(l) * cell_at(l, c, y) + k],
{
    let (w, v, f) = (wide(l), volume(shape(l)), flat(shape(l), y));
    lemma_flat(shape(l), y);
    lemma_back(l, c, y);
    let (n, m) = (cell_at(l, c, y), cells(l));
    lemma_digit_below(f, v, 0, w);
    lemma_digit_below(n, m, 0, w);
    lemma_turned(w, f);
    lemma_fundamental_div_mod_converse(w * f + k, w, f, k);
    reveal(part);
}

/// **The chips agree with the buffer exactly if each has the right element at each place.** The one
/// form is of bytes, as an upload has them; the other is of elements, as a program reads them.
pub proof fn lemma_by_element(l: StretchLayout, bytes: Seq<u8>, chips: Seq<ChipArray>)
    requires
        fits(l),
        bytes.len() == buffer_bytes(l),
    ensures
        agree(l, bytes, chips) <==> by_element(l, bytes, chips),
{
    reveal(agree);
    let w = wide(l);
    lemma_array_some(l);
    if agree(l, bytes, chips) {
        assert forall|c: int| 0 <= c < CHIPS implies (#[trigger] chips[c]).bytes.len()
            == array_bytes(l) by {
            reveal(part);
        }
        assert forall|c: int, y: Seq<int>|
            0 <= c < CHIPS && inside(shape(l), y) implies #[trigger] same_element(
            l,
            bytes,
            chips,
            c,
            y,
        ) by {
            lemma_part_element(l, c, bytes, y);
            assert(chips[c].bytes == part(l, c, bytes));
        }
    }
    if by_element(l, bytes, chips) {
        assert forall|c: int| 0 <= c < CHIPS implies (#[trigger] chips[c]).bytes == part(
            l,
            c,
            bytes,
        ) by {
            assert(part(l, c, bytes).len() == array_bytes(l)) by {
                reveal(part);
            }
            assert forall|b: int| 0 <= b < array_bytes(l) implies #[trigger] chips[c].bytes[b]
                == part(l, c, bytes)[b] by {
                lemma_byte(l, c, b);
                let (y, k) = (unflat(shape(l), b / w), b % w);
                lemma_shape_some(l);
                lemma_unflat(shape(l), b / w);
                lemma_part_byte(l, c, bytes, y, k);
                assert(same_element(l, bytes, chips, c, y));
                lemma_flat(shape(l), y);
                lemma_element_byte(chips[c].bytes, w, flat(shape(l), y), k);
                lemma_element_byte(bytes, w, cell_at(l, c, y), k);
            }
            assert(chips[c].bytes =~= part(l, c, bytes));
        }
    }
}

proof fn lemma_element_byte(bytes: Seq<u8>, w: int, n: int, k: int)
    requires
        0 <= k < w,
        0 <= w * n + k < bytes.len(),
        0 <= w * n,
        w * n + w <= bytes.len(),
    ensures
        element(bytes, w, n)[k] == bytes[w * n + k],
{
}

/// The element of a part is the buffer's.
pub proof fn lemma_part_element(l: StretchLayout, c: int, bytes: Seq<u8>, y: Seq<int>)
    requires
        fits(l),
        0 <= c < CHIPS,
        inside(shape(l), y),
        bytes.len() == buffer_bytes(l),
    ensures
        element(part(l, c, bytes), wide(l), flat(shape(l), y)) == element(
            bytes,
            wide(l),
            cell_at(l, c, y),
        ),
{
    lemma_width(l.element);
    let w = wide(l);
    assert(0 < w);
    assert(part(l, c, bytes).len() == array_bytes(l)) by {
        lemma_part_byte(l, c, bytes, y, 0);
        reveal(part);
    }
    lemma_part_byte(l, c, bytes, y, w - 1);
    lemma_part_byte(l, c, bytes, y, 0);
    assert forall|k: int| 0 <= k < w implies #[trigger] element(
        part(l, c, bytes),
        w,
        flat(shape(l), y),
    )[k] == element(bytes, w, cell_at(l, c, y))[k] by {
        lemma_part_byte(l, c, bytes, y, k);
    }
    assert(element(part(l, c, bytes), w, flat(shape(l), y)) =~= element(
        bytes,
        w,
        cell_at(l, c, y),
    ));
}

/// **Chips with one part have the same bytes**; all have, where the whole is one part.
pub proof fn lemma_alike(l: StretchLayout, c: int, d: int, bytes: Seq<u8>)
    requires
        share(l, c) == share(l, d),
    ensures
        part(l, c, bytes) == part(l, d, bytes),
{
    reveal(part);
    assert(part(l, c, bytes) =~= part(l, d, bytes)) by {
        assert forall|b: int| 0 <= b < part(l, c, bytes).len() implies part(l, c, bytes)[b] == part(
            l,
            d,
            bytes,
        )[b] by {
            lemma_one_part(l, c, d, unflat(shape(l), b / wide(l)));
        }
    }
}

/// **A part of zeros is zeros.**
pub proof fn lemma_zeros(l: StretchLayout, c: int)
    requires
        fits(l),
        0 <= c < CHIPS,
    ensures
        part(l, c, zeros(buffer_bytes(l))) == zeros(array_bytes(l)),
{
    reveal(part);
    lemma_array_some(l);
    assert(part(l, c, zeros(buffer_bytes(l))) =~= zeros(array_bytes(l))) by {
        assert forall|b: int| 0 <= b < array_bytes(l) implies part(l, c, zeros(buffer_bytes(l)))[b]
            == 0u8 by {
            lemma_byte(l, c, b);
        }
    }
}

} // verus!
