//! **Two pieces of rows share no byte**, in whole numbers ([`lemma_pieces_apart`]): what
//! [`pieces_apart`] and [`Piece::fits`] say of the bytes of a pool of pages. A page has one row for
//! each of its positions, and page `p` begins at byte `page_bytes * p`.
#[cfg(verus_keep_ghost)]
use super::goes_on::*;
#[cfg(verus_keep_ghost)]
use coral_math::pages::lemma_next_multiple;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_nonnegative;
use vstd::prelude::*;

verus! {

/// The piece of row `i` lies between that of the first row and the end of that of the last.
proof fn lemma_in_page(v: Piece, page: int, page_bytes: int, i: int)
    requires
        v.fits(page, page_bytes) && 0 <= i < page,
    ensures
        v.at <= v.at + v.row * i,
        v.at + v.row * i + v.span <= v.ends(page) <= page_bytes,
{
    lemma_mul_nonnegative(v.row, i);
    if i < page - 1 {
        lemma_next_multiple(v.row, i, page - 1);
    }
}

/// **The piece `v` in row `i` of page `p` and the piece `w` in row `k` of page `q` share no byte**,
/// if the two are pieces that are apart, or if they are one piece in two places.
pub(super) proof fn lemma_pieces_apart(
    page: int,
    page_bytes: int,
    (v, p, i): (Piece, int, int),
    (w, q, k): (Piece, int, int),
)
    requires
        0 <= i < page && 0 <= k < page,
        v.fits(page, page_bytes) && w.fits(page, page_bytes),
        pieces_apart(v, w, page) || (v == w && (p != q || i != k)),
    ensures
        ({
            let (a, b) = (page_bytes * p + v.at + v.row * i, page_bytes * q + w.at + w.row * k);
            a + v.span <= b || b + w.span <= a
        }),
{
    lemma_in_page(v, page, page_bytes, i);
    lemma_in_page(w, page, page_bytes, k);
    if p < q {
        lemma_next_multiple(page_bytes, p, q);
    } else if q < p {
        lemma_next_multiple(page_bytes, q, p);
    } else if i < k {
        lemma_next_multiple(v.row, i, k);
    } else if k < i {
        lemma_next_multiple(w.row, k, i);
    }
}

/// Two pieces of one beginning and one length of a row meet.
pub(super) proof fn lemma_one_place_meets(v: Piece, w: Piece, page: int, page_bytes: int)
    requires
        0 < page && v.fits(page, page_bytes) && w.fits(page, page_bytes),
        v.at == w.at && v.row == w.row,
    ensures
        !pieces_apart(v, w, page),
{
    lemma_in_page(v, page, page_bytes, 0);
    lemma_in_page(w, page, page_bytes, 0);
}

/// **The pages of long text have such pieces**: 128 rows, of which the codes and the floats stand
/// side by side, and behind all of them the scales with a byte that fills each up. By one length of
/// a row for all of them they could not be said.
proof fn lemma_kept_rows_have_pieces()
    ensures
        ({
            let (page, bytes) = (128int, 128 * 584int);
            let codes = Piece { at: 0, row: 576, span: 448 };
            let floats = Piece { at: 448, row: 576, span: 128 };
            let scales = Piece { at: 128 * 576int, row: 8, span: 7 };
            let fill = Piece { at: 128 * 576int + 7, row: 8, span: 1 };
            &&& codes.fits(page, bytes) && floats.fits(page, bytes)
            &&& scales.fits(page, bytes) && fill.fits(page, bytes)
            &&& pieces_apart(codes, floats, page) && pieces_apart(codes, scales, page)
            &&& pieces_apart(codes, fill, page) && pieces_apart(floats, scales, page)
            &&& pieces_apart(floats, fill, page) && pieces_apart(scales, fill, page)
        }),
{
}

} // verus!
