//! **The weight that a text makes of codes and scales has their products** (`lemma_weight`). The
//! scales are spread in two steps: each over the columns of its block (`lemma_over_columns`), and
//! then over the rows (`lemma_over_rows`), with an array between the two that has whole rows and
//! only one for each block. The codes stand as they are, and the two are multiplied.
//!
//! What is said of the spread scales (`spreads`) is which number stands at each place, and not in
//! which order they were spread.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::*,
    elements::same_numbers,
    rows::{is_known, typed_as},
    scaled::*,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{div_mod::*, mul::*};
use vstd::prelude::*;

verus! {

/// `shape` is the matrix of so many whole blocks: `blocks[0]` below each other of `block[0]` rows,
/// and `blocks[1]` beside each other of `block[1]` columns.
#[verifier::opaque]
pub open spec fn whole_blocks(shape: Seq<u64>, blocks: Seq<u64>, block: Seq<u64>) -> bool {
    &&& shape.len() == 2 && blocks.len() == 2 && block.len() == 2 && 0 < block[0] && 0 < block[1]
    &&& shape[0] == blocks[0] * block[0] && shape[1] == blocks[1] * block[1]
}

/// **Value `y` has at each place the number of `x` at place `of(i)`**, in a run of exact numbers,
/// and is of f32, of this shape.
#[verifier::opaque]
pub open spec fn spreads(
    y: HloMeaning,
    x: HloMeaning,
    shape: Seq<u64>,
    of: spec_fn(HloIndex) -> HloIndex,
) -> bool {
    forall|w: RunStart|
        w.exact ==> (#[trigger] y(w)).ty == (Ty { element: Element::F32, shape }) && forall|
            c: int,
            i: HloIndex,
        |
            inside(shape, i) ==> #[trigger] (y(w).at)(c, i) == (x(w).at)(c, of(i))
}

/// The block's column of a column.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a lowering names
pub open spec fn over_columns(columns: int) -> spec_fn(HloIndex) -> HloIndex {
    |i: HloIndex| seq![i[0], i[1] / columns]
}

/// The block's row of a row.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a lowering names
pub open spec fn over_rows(rows: int) -> spec_fn(HloIndex) -> HloIndex {
    |i: HloIndex| seq![i[0] / rows, i[1]]
}

/// The place in memory of index `[a, b]` of two sides, and of `[a, b, c]` of three.
pub(crate) proof fn lemma_flat_two(u: Seq<u64>, i: HloIndex)
    requires
        u.len() == 2 && i.len() == 2,
    ensures
        flat(u, i) == i[0] * u[1] + i[1],
{
    reveal_with_fuel(flat, 3);
    assert(i.drop_last() =~= seq![i[0]] && u.drop_last() =~= seq![u[0]]);
    lemma_mul_basics(u[0] as int);
}

proof fn lemma_flat_three(t: Seq<u64>, j: HloIndex)
    requires
        t.len() == 3 && j.len() == 3,
    ensures
        flat(t, j) == (j[0] * t[1] + j[1]) * t[2] + j[2],
{
    reveal_with_fuel(flat, 2);
    let (u, i) = (t.drop_last(), j.drop_last());
    assert(u =~= seq![t[0], t[1]] && i =~= seq![j[0], j[1]]);
    lemma_flat_two(u, i);
}

/// A number below `parts * size` is in one of the parts, and at a place in it.
pub(crate) proof fn lemma_in_part(n: int, parts: int, size: int)
    requires
        0 <= n < parts * size && 0 < size,
    ensures
        0 <= n / size < parts && 0 <= n % size < size && n == n / size * size + n % size,
{
    lemma_fundamental_div_mod(n, size);
    lemma_mul_is_commutative(size, n / size);
    lemma_mul_is_commutative(size, parts);
    lemma_div_pos_is_pos(n, size);
    lemma_multiply_divide_lt(n, size, parts);
    lemma_mod_bound(n, size);
}

/// **The last two of three sides laid as one**: index `[a, k]` stands where `[a, k / r, k % r]`
/// did.
proof fn lemma_last_two(t: Seq<u64>, whole: u64, i: HloIndex)
    requires
        t.len() == 3 && 0 < t[2] && whole == t[1] * t[2] && inside(seq![t[0], whole], i),
    ensures
        ({
            let j = seq![i[0], i[1] / t[2] as int, i[1] % t[2] as int];
            inside(t, j) && unflat(t, flat(seq![t[0], whole], i)) == j
        }),
{
    reveal(inside);
    let (u, q, r) = (seq![t[0], whole], t[1] as int, t[2] as int);
    assert(0 <= i[0] < u[0] && 0 <= i[1] < u[1]);
    let j = seq![i[0], i[1] / r, i[1] % r];
    lemma_in_part(i[1], q, r);
    assert(inside(t, j)) by {
        assert forall|d: int| 0 <= d < 3 implies 0 <= #[trigger] j[d] < t[d] by {
            assert(d == 0 || d == 1 || d == 2);
        }
    }
    lemma_flat_two(u, i);
    lemma_flat_three(t, j);
    lemma_mul_is_associative(i[0], q, r);
    lemma_mul_is_distributive_add_other_way(r, i[0] * q, j[1]);
    lemma_place_of(t, j);
}

/// **The first two laid as one**: index `[n, k]` stands where `[n / q, n % q, k]` did.
proof fn lemma_first_two(t: Seq<u64>, whole: u64, i: HloIndex)
    requires
        t.len() == 3 && 0 < t[1] && whole == t[0] * t[1] && inside(seq![whole, t[2]], i),
    ensures
        ({
            let j = seq![i[0] / t[1] as int, i[0] % t[1] as int, i[1]];
            inside(t, j) && unflat(t, flat(seq![whole, t[2]], i)) == j
        }),
{
    reveal(inside);
    let (u, q) = (seq![whole, t[2]], t[1] as int);
    assert(0 <= i[0] < u[0] && 0 <= i[1] < u[1]);
    let j = seq![i[0] / q, i[0] % q, i[1]];
    lemma_in_part(i[0], t[0] as int, q);
    assert(inside(t, j)) by {
        assert forall|d: int| 0 <= d < 3 implies 0 <= #[trigger] j[d] < t[d] by {
            assert(d == 0 || d == 1 || d == 2);
        }
    }
    lemma_flat_two(u, i);
    lemma_flat_three(t, j);
    lemma_place_of(t, j);
}

/// **Each scale over the columns of its block.** `t`: the blocks and the columns of one; the last
/// two sides are laid as the `whole` row.
pub(crate) proof fn lemma_over_columns(x: HloMeaning, t: Seq<u64>, whole: u64)
    requires
        t.len() == 3 && 0 < t[2] && whole == t[1] * t[2],
    ensures
        ({
            let (wide, laid) = (
                Ty { element: Element::F32, shape: t },
                Ty { element: Element::F32, shape: seq![t[0], whole] },
            );
            let y = means::reshape(means::broadcast(seq![0usize, 1usize], x, wide), laid);
            spreads(y, x, seq![t[0], whole], over_columns(t[2] as int))
        }),
{
    let (wide, laid) = (
        Ty { element: Element::F32, shape: t },
        Ty { element: Element::F32, shape: seq![t[0], whole] },
    );
    let y = means::reshape(means::broadcast(seq![0usize, 1usize], x, wide), laid);
    let of = over_columns(t[2] as int);
    assert forall|w: RunStart, c: int, i: HloIndex|
        w.exact && inside(laid.shape, i) implies #[trigger] (y(w).at)(c, i) == (x(w).at)(
        c,
        of(i),
    ) by {
        lemma_last_two(t, whole, i);
        let j = seq![i[0], i[1] / t[2] as int, i[1] % t[2] as int];
        assert(Seq::new(2, |d: int| j[seq![0usize, 1usize][d] as int]) =~= of(i));
    }
    reveal(spreads);
}

/// **Then over the rows of its block.** `t`: the blocks below each other, the rows of one, and a
/// whole row; the first two sides are laid as all `whole` rows.
pub(crate) proof fn lemma_over_rows(x: HloMeaning, t: Seq<u64>, whole: u64)
    requires
        t.len() == 3 && 0 < t[1] && whole == t[0] * t[1],
    ensures
        ({
            let (wide, laid) = (
                Ty { element: Element::F32, shape: t },
                Ty { element: Element::F32, shape: seq![whole, t[2]] },
            );
            let y = means::reshape(means::broadcast(seq![0usize, 2usize], x, wide), laid);
            spreads(y, x, seq![whole, t[2]], over_rows(t[1] as int))
        }),
{
    let (wide, laid) = (
        Ty { element: Element::F32, shape: t },
        Ty { element: Element::F32, shape: seq![whole, t[2]] },
    );
    let y = means::reshape(means::broadcast(seq![0usize, 2usize], x, wide), laid);
    let of = over_rows(t[1] as int);
    assert forall|w: RunStart, c: int, i: HloIndex|
        w.exact && inside(laid.shape, i) implies #[trigger] (y(w).at)(c, i) == (x(w).at)(
        c,
        of(i),
    ) by {
        lemma_first_two(t, whole, i);
        let j = seq![i[0] / t[1] as int, i[0] % t[1] as int, i[1]];
        assert(Seq::new(2, |d: int| j[seq![0usize, 2usize][d] as int]) =~= of(i));
    }
    reveal(spreads);
}

/// **The two together give each place the scale of its block.** `y` is the array between them.
pub(crate) proof fn lemma_over_both(
    (x, y, z): (HloMeaning, HloMeaning, HloMeaning),
    (shape, blocks, block): (Seq<u64>, Seq<u64>, Seq<u64>),
)
    requires
        whole_blocks(shape, blocks, block),
        spreads(y, x, seq![blocks[0], shape[1]], over_columns(block[1] as int)),
        spreads(z, y, shape, over_rows(block[0] as int)),
    ensures
        spreads(z, x, shape, |i: HloIndex| block_of(i, block[0], block[1])),
{
    reveal(whole_blocks);
    let of = |i: HloIndex| block_of(i, block[0], block[1]);
    let (between, first) = (seq![blocks[0], shape[1]], over_rows(block[0] as int));
    assert forall|w: RunStart, c: int, i: HloIndex| w.exact && inside(shape, i) implies #[trigger] (
    z(w).at)(c, i) == (x(w).at)(c, of(i)) by {
        let j = first(i);
        assert(inside(between, j)) by {
            reveal(inside);
            assert(0 <= i[0] < shape[0] && 0 <= i[1] < shape[1]);
            lemma_in_part(i[0], blocks[0] as int, block[0] as int);
            assert forall|d: int| 0 <= d < 2 implies 0 <= #[trigger] j[d] < between[d] by {
                assert(d == 0 || d == 1);
            }
        }
        reveal(spreads);
        assert((z(w).at)(c, i) == (y(w).at)(c, j));
        assert((y(w).at)(c, j) == (x(w).at)(c, over_columns(block[1] as int)(j)));
        assert(over_columns(block[1] as int)(j) =~= of(i));
    }
    assert forall|w: RunStart| w.exact implies (#[trigger] z(w)).ty == (Ty {
        element: Element::F32,
        shape,
    }) by {
        reveal(spreads);
    }
    reveal(spreads);
}

/// **The weight has the products' numbers.** `codes` and `scales` are floats; `wide` and `kept` are
/// the same numbers in f32, `spread` the scales at each place of the matrix, and `x` has the
/// numbers of the product.
pub(crate) proof fn lemma_weight(
    (codes, scales): (HloMeaning, HloMeaning),
    (wide, kept, spread): (HloMeaning, HloMeaning, HloMeaning),
    (e, f): (Element, Element),
    (shape, blocks, block): (Seq<u64>, Seq<u64>, Seq<u64>),
    x: HloMeaning,
)
    requires
        whole_blocks(shape, blocks, block) && float_format(e) && float_format(f),
        typed_as(codes, Ty { element: e, shape }),
        typed_as(scales, Ty { element: f, shape: blocks }),
        same_numbers(wide, codes) && same_numbers(kept, scales),
        typed_as(wide, Ty { element: Element::F32, shape }),
        spreads(spread, kept, shape, |i: HloIndex| block_of(i, block[0], block[1])),
        typed_as(x, Ty { element: Element::Bf16, shape }),
        same_numbers(
            x,
            means::binary(
                BinaryOperation::Multiply,
                wide,
                spread,
                Ty { element: Element::F32, shape },
            ),
        ),
    ensures
        is_scaled(x, (codes, scales), (block[0], block[1]), shape),
{
    let to = Ty { element: Element::F32, shape };
    let product = means::binary(BinaryOperation::Multiply, wide, spread, to);
    let (rows, columns) = (block[0], block[1]);
    assert forall|w: RunStart| w.exact implies {
        let (v, all) = (#[trigger] x(w), scaled_by(codes, scales, rows, columns)(w));
        &&& float_format(v.ty.element) && v.ty.shape == shape
        &&& forall|c: int, i: HloIndex|
            inside(shape, i) && (all.at)(c, i) is Real ==> #[trigger] (v.at)(c, i) == (all.at)(c, i)
    } by {
        let (v, all) = (x(w), scaled_by(codes, scales, rows, columns)(w));
        assert(codes(w).ty.element == e && scales(w).ty.element == f && wide(w).ty == to && v.ty
            == (Ty { element: Element::Bf16, shape })) by {
            reveal(typed_as);
        }
        assert forall|c: int, i: HloIndex|
            inside(shape, i) && (all.at)(c, i) is Real implies #[trigger] (v.at)(c, i) == (all.at)(
            c,
            i,
        ) by {
            let k = block_of(i, rows, columns);
            let (a, b) = ((codes(w).at)(c, i), (scales(w).at)(c, k));
            assert(a is Real && b is Real && (all.at)(c, i) == HloNum::Real(a->Real_0 * b->Real_0));
            reveal(same_numbers);
            assert((wide(w).at)(c, i) == a && (kept(w).at)(c, k) == b);
            assert((spread(w).at)(c, i) == b && spread(w).ty == to) by {
                reveal(spreads);
            }
            assert((product(w).at)(c, i) == HloNum::Real(a->Real_0 * b->Real_0)) by {
                reveal(two);
                reveal(two_reals);
            }
        }
    }
    reveal(is_scaled);
}

} // verus!
