//! **From a cell to its chips and its place, and back** (`lemma_back`, `lemma_there`).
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

/// A digit that some dimension is, is the one that `dimension_of` gives.
proof fn lemma_dimension_of(array: Seq<Option<usize>>, i: int, g: int)
    requires
        0 <= g < array.len(),
        array[g] == Some(i as usize),
    ensures
        0 <= dimension_of(array, i) < array.len(),
        array[dimension_of(array, i)] == Some(i as usize),
    decreases array.len(),
{
    if array.last() != Some(i as usize) {
        assert(array.drop_last()[g] == array[g]);
        lemma_dimension_of(array.drop_last(), i, g);
    }
}

/// The chips come in groups of one size, and each group has one part.
pub(crate) proof fn lemma_group(l: StretchLayout)
    requires
        fits(l),
    ensures
        l.chip < l.digits@.len(),
        0 < l.digits@[l.chip as int],
        0 < CHIPS as int / l.digits@[l.chip as int] as int,
{
    reveal(fits);
    assert(0 < l.digits@[l.chip as int]);
    let (r, all) = (l.digits@[l.chip as int] as int, CHIPS as int);
    lemma_fundamental_div_mod(all, r);
    lemma_factor(r, all / r);
}

/// The first chip that has cell `n`.
pub closed spec fn first_with(l: StretchLayout, n: int) -> int {
    (CHIPS as int / l.digits@[l.chip as int] as int) * part_with(l, n)
}

/// A digit that is a dimension of the array has that dimension's index.
pub(crate) proof fn lemma_digit(l: StretchLayout, c: int, y: Seq<int>, g: int, i: int)
    requires
        fits(l),
        stands(l, g, i),
    ensures
        i < l.digits@.len(),
        digits_at(l, c, y)[i] == y[g],
        shape(l)[g] == l.digits@[i],
{
    reveal(fits);
    assert(l.array@[g] == Some(i as usize));
    lemma_dimension_of(l.array@, i, g);
    assert(stands(l, dimension_of(l.array@, i), i));
}

/// A chip's part is one of the parts.
pub proof fn lemma_share(l: StretchLayout, c: int)
    requires
        fits(l),
        0 <= c < CHIPS,
    ensures
        0 <= share(l, c) < l.digits@[l.chip as int],
        l.digits@[l.chip as int] == CHIPS ==> share(l, c) == c,
        l.digits@[l.chip as int] == 1 ==> share(l, c) == 0,
{
    reveal(fits);
    assert(0 < l.digits@[l.chip as int]);
    let (r, all) = (l.digits@[l.chip as int] as int, CHIPS as int);
    let row = all / r;
    lemma_fundamental_div_mod(all, r);
    lemma_factor(r, row);
    lemma_fundamental_div_mod(c, row);
    let (q, m) = (c / row, c % row);
    if r == 8 {
        assert(r * row == 8 * row) by {
            lemma_equal_times(r, 8, row);
        }
        assert(row * q == 1 * q) by {
            lemma_equal_times(row, 1, q);
        }
    }
    lemma_digit_below(q, r, m, row);
}

/// The digits of a place are in range.
pub(crate) proof fn lemma_digits_inside(l: StretchLayout, c: int, y: Seq<int>)
    requires
        fits(l),
        0 <= c < CHIPS,
        inside(shape(l), y),
    ensures
        inside(l.digits@, digits_at(l, c, y)),
{
    lemma_inside(shape(l), y);
    lemma_inside(l.digits@, digits_at(l, c, y));
    let (s, i) = (l.digits@, digits_at(l, c, y));
    assert forall|k: int| 0 <= k < i.len() implies 0 <= #[trigger] i[k] < s[k] by {
        reveal(fits);
        assert(placed(l, k));
        if !is_chip(l, k) {
            let g = choose|g: int| stands(l, g, k);
            assert(stands(l, g, k));
            lemma_digit(l, c, y, g, k);
            assert(0 <= y[g] < shape(l)[g]);
        } else {
            lemma_share(l, c);
        }
    }
}

/// **From a chip and a place to the cell and back**: the cell is one of the buffer's, the chip has
/// it, and there it lies.
pub proof fn lemma_back(l: StretchLayout, c: int, y: Seq<int>)
    requires
        fits(l),
        0 <= c < CHIPS,
        inside(shape(l), y),
    ensures
        has(l, c, cell_at(l, c, y)),
        place_in_array(l, cell_at(l, c, y)) == y,
{
    lemma_inside(shape(l), y);
    reveal(part_with);
    reveal(place_in_array);
    reveal(cell_at);
    let (s, i) = (l.digits@, digits_at(l, c, y));
    lemma_digits_inside(l, c, y);
    lemma_flat(s, i);
    assert(place_in_array(l, cell_at(l, c, y)) =~= y) by {
        assert forall|g: int| 0 <= g < y.len() implies place_in_array(l, cell_at(l, c, y))[g]
            == #[trigger] y[g] by {
            assert(0 <= y[g] < shape(l)[g]);
            if let Some(k) = l.array@[g] {
                assert(stands(l, g, k as int));
                lemma_digit(l, c, y, g, k as int);
            }
        }
    }
    reveal(fits);
    assert(is_chip(l, l.chip as int));
}

/// **From a cell to its place and back**, on each chip that has it.
pub proof fn lemma_there(l: StretchLayout, c: int, n: int)
    requires
        fits(l),
        has(l, c, n),
    ensures
        inside(shape(l), place_in_array(l, n)),
        cell_at(l, c, place_in_array(l, n)) == n,
{
    lemma_inside(shape(l), place_in_array(l, n));
    lemma_inside(l.digits@, unflat(l.digits@, n));
    reveal(part_with);
    reveal(place_in_array);
    reveal(cell_at);
    let (s, i, y) = (l.digits@, unflat(l.digits@, n), place_in_array(l, n));
    assert(all_some(s)) by {
        reveal(fits);
    }
    lemma_unflat(s, n);
    assert forall|g: int| 0 <= g < y.len() implies 0 <= #[trigger] y[g] < shape(l)[g] by {
        if let Some(k) = l.array@[g] {
            assert(stands(l, g, k as int));
            lemma_digit(l, c, y, g, k as int);
            assert(0 <= i[k as int] < s[k as int]);
        }
    }
    assert(digits_at(l, c, y) =~= i) by {
        assert forall|k: int| 0 <= k < i.len() implies digits_at(l, c, y)[k] == #[trigger] i[k] by {
            reveal(fits);
            assert(placed(l, k));
            if !is_chip(l, k) {
                let g = choose|g: int| stands(l, g, k);
                assert(stands(l, g, k));
                lemma_digit(l, c, y, g, k);
            }
        }
    }
}

/// **Chips with one part are alike**: they have the same cells, each at one place.
pub proof fn lemma_one_part(l: StretchLayout, c: int, d: int, y: Seq<int>)
    requires
        share(l, c) == share(l, d),
    ensures
        cell_at(l, c, y) == cell_at(l, d, y),
{
    reveal(cell_at);
    assert(digits_at(l, c, y) =~= digits_at(l, d, y));
}

/// **Each cell lies somewhere**: some chip has it.
pub proof fn lemma_somewhere(l: StretchLayout, n: int) -> (c: int)
    requires
        fits(l),
        0 <= n < cells(l),
    ensures
        c == first_with(l, n),
        has(l, c, n),
{
    lemma_inside(l.digits@, unflat(l.digits@, n));
    reveal(fits);
    reveal(part_with);
    lemma_unflat(l.digits@, n);
    let (r, all, p) = (l.digits@[l.chip as int] as int, CHIPS as int, part_with(l, n));
    let row = all / r;
    assert(0 <= unflat(l.digits@, n)[l.chip as int] < r);
    lemma_fundamental_div_mod(all, r);
    lemma_factor(r, row);
    lemma_digit_below(p, r, 0, row);
    lemma_fundamental_div_mod_converse(row * p, row, p, 0);
    row * p
}

} // verus!
