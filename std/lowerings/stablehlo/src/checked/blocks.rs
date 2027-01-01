//! **What a result of the module is made of** (`made_of`): rectangles of rows and columns, each a
//! value of its own, read backwards from the module's steps. A result is an array under some shape;
//! as rows it is one value, or several one behind the other, along the rows or the columns. The
//! blocks have every number of it, and number by number they are what it is.
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
use super::origin::Steps;
use super::places::NoPlace;
use crate::builder::{count, same_element};
#[cfg(verus_keep_ghost)]
use crate::builder::finished::typed;
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
use crate::ir::{Operation, Type, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::HloNum, ops::*, result, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{array_places::lemma_index_of, rows::cell};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::{lemma_mul_inequality, lemma_mul_is_commutative},
};
use vstd::prelude::*;

verus! {

/// Rows `row .. row + rows` and columns `column .. column + columns` of a result, which are all of
/// `value`, `[rows, columns]`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Block {
    /// The first row.
    pub row: u64,
    /// How many.
    pub rows: u64,
    /// The first column.
    pub column: u64,
    /// How many.
    pub columns: u64,
    /// The value.
    pub value: Val,
}

impl Block {
    /// The number in this row and column of the result is one of the block's.
    pub(crate) open spec fn has(self, r: int, e: int) -> bool {
        &&& self.row <= r < self.row + self.rows
        &&& self.column <= e < self.column + self.columns
    }
}

// ---------------------------------------------------------------- What it says
/// Number `n` that a chip has of a value, one row behind the other.
pub(crate) open spec fn number_of(z: HloValue, c: int, n: int) -> HloNum {
    (z.at)(c, unflat(z.ty.shape, n))
}

/// The run says something of such a value: of floats only the one over the exact reals does.
pub(crate) open spec fn is_said(w: RunStart, z: HloValue) -> bool {
    w.exact || !float_format(z.ty.element)
}

/// **The block's value has these rows and columns of the result**, read as rows of `width`: number
/// by number, on every chip.
#[verifier::opaque]
pub(crate) open spec fn is_block(f: ModuleValues, result: Val, width: int, b: Block) -> bool {
    &&& f.has(result) && f.has(b.value) && f.ty(b.value).element == f.ty(result).element
    &&& f.ty(b.value).shape == seq![b.rows, b.columns] && b.column + b.columns <= width
    &&& (b.row + b.rows) * width <= volume(f.ty(result).shape) && b.row + b.rows <= u64::MAX
    &&& forall|w: RunStart, c: int, r: int, e: int|
        is_said(w, (f.m)(result)(w)) && 0 <= r < b.rows && 0 <= e < b.columns ==> #[trigger] cell(
            (f.m)(b.value)(w),
            c,
            r,
            e,
        ) == number_of((f.m)(result)(w), c, (b.row + r) * width + b.column + e)
}

/// One of the blocks has the number.
pub(crate) open spec fn is_covered(all: Seq<Block>, r: int, e: int) -> bool {
    exists|n: int| 0 <= n < all.len() && (#[trigger] all[n]).has(r, e)
}

/// Each block is one of the result.
#[verifier::opaque]
pub(crate) open spec fn are_blocks(
    f: ModuleValues,
    result: Val,
    width: int,
    all: Seq<Block>,
) -> bool {
    forall|n: int| 0 <= n < all.len() ==> is_block(f, result, width, #[trigger] all[n])
}

/// The result is so many rows, and each number of them is in a block.
#[verifier::opaque]
pub(crate) open spec fn covers_rows(
    f: ModuleValues,
    result: Val,
    width: int,
    all: Seq<Block>,
    rows: int,
) -> bool {
    &&& rows * width == volume(f.ty(result).shape)
    &&& forall|r: int, e: int| 0 <= r < rows && 0 <= e < width ==> #[trigger] is_covered(all, r, e)
}

/// **The result is made of these blocks**: each is one of it, and every number is in one.
#[verifier::opaque]
pub(crate) open spec fn made_of(f: ModuleValues, result: Val, width: int, all: Seq<Block>) -> bool {
    &&& are_blocks(f, result, width, all)
    &&& exists|rows: int| #[trigger] covers_rows(f, result, width, all, rows)
}

/// Each value of a run has its type.
#[verifier::opaque]
pub(crate) open spec fn has_types(f: ModuleValues) -> bool {
    forall|v: Val, w: RunStart| f.has(v) ==> (#[trigger] (f.m)(v)(w)).ty == f.ty(v)
}

/// The steps' values have.
pub(crate) proof fn lemma_has_types(steps: &Steps<'_>)
    requires
        steps.right(),
    ensures
        has_types(steps.values()),
{
    steps.lemma_right();
    reveal(typed);
    reveal(has_types);
    let f = steps.values();
    assert forall|v: Val, w: RunStart| f.has(v) implies (#[trigger] (f.m)(v)(w)).ty == f.ty(v) by {
        let vs = steps.it().all_values(w);
        assert(vs[v.0 as int].ty == steps.kept_types()[v.0 as int].spec());
    }
}

/// **Number `x` of the result is one of a block's.**
pub(crate) proof fn lemma_in_a_block(
    f: ModuleValues,
    result: Val,
    width: int,
    all: Seq<Block>,
    x: int,
) -> (n: int)
    requires
        made_of(f, result, width, all),
        width > 0,
        0 <= x < volume(f.ty(result).shape),
    ensures
        0 <= n < all.len() && all[n].has(x / width, x % width),
        x == (x / width) * width + x % width,
        is_block(f, result, width, all[n]),
{
    reveal(made_of);
    let rows = choose|rows: int| #[trigger] covers_rows(f, result, width, all, rows);
    reveal(covers_rows);
    let (r, e) = (x / width, x % width);
    lemma_fundamental_div_mod(x, width);
    lemma_mul_is_commutative(width, r);
    lemma_mod_bound(x, width);
    lemma_div_pos_is_pos(x, width);
    lemma_mul_is_commutative(rows, width);
    lemma_multiply_divide_lt(x, width, rows);
    assert(is_covered(all, r, e));
    let n = choose|n: int| 0 <= n < all.len() && (#[trigger] all[n]).has(r, e);
    assert(is_block(f, result, width, all[n])) by {
        reveal(are_blocks);
    }
    n
}

// ---------------------------------------------------------------- Under another shape
/// `v` has the numbers of the result in the same order.
#[verifier::opaque]
spec fn same_numbers(f: ModuleValues, result: Val, v: Val) -> bool {
    &&& f.has(result) && f.has(v) && f.ty(v).element == f.ty(result).element
    &&& volume(f.ty(v).shape) == volume(f.ty(result).shape)
    &&& forall|w: RunStart, c: int, n: int|
        is_said(w, (f.m)(result)(w)) && 0 <= n < volume(f.ty(result).shape)
            ==> #[trigger] number_of((f.m)(v)(w), c, n) == number_of((f.m)(result)(w), c, n)
}

/// It is so of a value and what it was before it got its shape.
proof fn lemma_same_numbers(f: ModuleValues, result: Val, v: Val, x: Val)
    requires
        has_types(f),
        same_numbers(f, result, v),
        f.has(x),
        (f.m)(v) == means::reshape((f.m)(x), f.ty(v)),
        f.ty(x).element == f.ty(v).element,
        volume(f.ty(x).shape) == volume(f.ty(v).shape),
    ensures
        same_numbers(f, result, x),
{
    reveal(same_numbers);
    reveal(has_types);
    assert forall|w: RunStart, c: int, n: int|
        is_said(w, (f.m)(result)(w)) && 0 <= n < volume(
            f.ty(result).shape,
        ) implies #[trigger] number_of((f.m)(x)(w), c, n) == number_of((f.m)(result)(w), c, n) by {
        let to = f.ty(v);
        assert((f.m)(result)(w).ty == f.ty(result) && (f.m)(x)(w).ty == f.ty(x));
        lemma_index_of(to.shape, n);
        assert(number_of((f.m)(v)(w), c, n) == number_of((f.m)(result)(w), c, n));
        assert((f.m)(v)(w) == reshape(w, (f.m)(x)(w), to));
    }
}

/// All rows of such a value are one block.
proof fn lemma_whole_block(f: ModuleValues, result: Val, width: int, b: Block)
    requires
        has_types(f),
        same_numbers(f, result, b.value),
        f.ty(b.value).shape == seq![b.rows, b.columns],
        b.row == 0 && b.column == 0 && b.columns == width,
    ensures
        is_block(f, result, width, b),
        b.rows * width == volume(f.ty(result).shape),
{
    reveal(is_block);
    reveal(same_numbers);
    let v = b.value;
    lemma_volume_of_two(b.rows, b.columns);
    assert forall|w: RunStart, c: int, r: int, e: int|
        is_said(w, (f.m)(result)(w)) && 0 <= r < b.rows && 0 <= e
            < b.columns implies #[trigger] cell((f.m)(v)(w), c, r, e) == number_of(
        (f.m)(result)(w),
        c,
        (b.row + r) * width + b.column + e,
    ) by {
        crate::proofs::indices::lemma_two(b.rows, b.columns, r, e);
        assert((f.m)(v)(w).ty == f.ty(v)) by {
            reveal(has_types);
        }
        let n = r * width + e;
        assert(number_of((f.m)(v)(w), c, n) == number_of((f.m)(result)(w), c, n));
    }
}

/// How many numbers rows have.
pub(crate) proof fn lemma_volume_of_two(rows: u64, columns: u64)
    ensures
        volume(seq![rows, columns]) == rows * columns,
{
    let s = seq![rows, columns];
    reveal_with_fuel(volume, 3);
    assert(s.drop_last() =~= seq![rows]);
    assert(seq![rows].drop_last() =~= Seq::<u64>::empty());
    assert(1 * rows == rows);
}

// ---------------------------------------------------------------- One behind the other
/// The sum of the first `n` lengths.
spec fn before(lengths: Seq<int>, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        before(lengths, n - 1) + lengths[n - 1]
    }
}

/// It is the first length and those of the rest.
proof fn lemma_before(lengths: Seq<int>, n: int)
    requires
        0 < n <= lengths.len(),
        forall|k: int| 0 <= k < lengths.len() ==> #[trigger] lengths[k] >= 0,
    ensures
        before(lengths, n) == lengths[0] + before(lengths.drop_first(), n - 1),
        before(lengths.drop_first(), n - 1) >= 0,
    decreases n,
{
    let rest = lengths.drop_first();
    if n > 1 {
        lemma_before(lengths, n - 1);
        assert(rest[n - 2] == lengths[n - 1]);
    } else {
        assert(before(lengths, 0) == 0 && before(rest, 0) == 0);
    }
}

/// Index `i` of values one behind the other is in part `n`, at `q` of it.
proof fn lemma_in_part(
    parts: Seq<HloValue>,
    dim: int,
    lengths: Seq<int>,
    c: int,
    i: HloIndex,
    n: int,
    q: int,
)
    requires
        0 <= dim < i.len() && 0 <= n < parts.len() == lengths.len(),
        forall|k: int|
            0 <= k < parts.len() ==> (#[trigger] parts[k]).ty.shape[dim] == lengths[k] && lengths[k]
                >= 0,
        i[dim] == before(lengths, n) + q && 0 <= q < lengths[n],
    ensures
        behind(parts, dim, c, i) == (parts[n].at)(c, i.update(dim, q)),
    decreases n,
{
    assert forall|k: int| 0 <= k < lengths.len() implies #[trigger] lengths[k] >= 0 by {
        assert(parts[k].ty.shape[dim] == lengths[k]);
    }
    let first = parts[0].ty.shape[dim] as int;
    assert(first == lengths[0]);
    if n == 0 {
        assert(i.update(dim, q) =~= i);
    } else {
        let (rest, less, j) = (
            parts.drop_first(),
            lengths.drop_first(),
            i.update(dim, i[dim] - first),
        );
        lemma_before(lengths, n);
        assert forall|k: int| 0 <= k < rest.len() implies (#[trigger] rest[k]).ty.shape[dim]
            == less[k] && less[k] >= 0 by {
            assert(rest[k] == parts[k + 1]);
        }
        assert(less[n - 1] == lengths[n]);
        lemma_in_part(rest, dim, less, c, j, n - 1, q);
        assert(rest[n - 1] == parts[n]);
        assert(j.update(dim, q) =~= i.update(dim, q));
    }
}

/// The lengths of these values along `dim`.
spec fn lengths_of(f: ModuleValues, parts: Seq<Val>, dim: int) -> Seq<int> {
    Seq::new(parts.len(), |k: int| f.ty(parts[k]).shape[dim] as int)
}

/// What these values are.
pub(crate) open spec fn meanings_of(f: ModuleValues, parts: Seq<Val>) -> Seq<HloMeaning> {
    Seq::new(parts.len(), |k: int| (f.m)(parts[k]))
}

/// Block `part` is part `n` of block `b`, whose value is `parts` one behind the other: in the
/// other dimension it is as long as `b`.
spec fn is_part(f: ModuleValues, b: Block, dim: int, parts: Seq<Val>, n: int, part: Block) -> bool {
    let ahead = before(lengths_of(f, parts, dim), n);
    &&& 0 <= n < parts.len() && part.value == parts[n]
    &&& f.ty(part.value).element == f.ty(b.value).element
    &&& f.ty(part.value).shape == seq![part.rows, part.columns]
    &&& if dim == 0 {
        &&& part.column == b.column && part.columns == b.columns
        &&& part.row == b.row + ahead && part.row + part.rows <= b.row + b.rows
    } else {
        &&& part.row == b.row && part.rows == b.rows
        &&& part.column == b.column + ahead && part.column + part.columns <= b.column + b.columns
    }
}

/// **A part of a block is a block.**
proof fn lemma_part_is_block(
    f: ModuleValues,
    (result, width): (Val, int),
    b: Block,
    dim: int,
    parts: Seq<Val>,
    (n, part): (int, Block),
)
    requires
        has_types(f),
        is_block(f, result, width, b),
        dim == 0 || dim == 1,
        width >= 0,
        forall|k: int| 0 <= k < parts.len() ==> f.has(#[trigger] parts[k]),
        (f.m)(b.value) == means::concatenate(dim, meanings_of(f, parts), f.ty(b.value)),
        is_part(f, b, dim, parts, n, part),
    ensures
        is_block(f, result, width, part),
{
    reveal(is_block);
    lemma_mul_inequality(part.row + part.rows, b.row + b.rows, width);
    let lengths = lengths_of(f, parts, dim);
    let ahead = before(lengths, n);
    assert forall|w: RunStart, c: int, r: int, e: int|
        is_said(w, (f.m)(result)(w)) && 0 <= r < part.rows && 0 <= e
            < part.columns implies #[trigger] cell((f.m)(part.value)(w), c, r, e) == number_of(
        (f.m)(result)(w),
        c,
        (part.row + r) * width + part.column + e,
    ) by {
        reveal(has_types);
        let made = means::all_in(meanings_of(f, parts), w);
        assert forall|k: int| 0 <= k < made.len() implies (#[trigger] made[k]).ty.shape[dim]
            == lengths[k] && lengths[k] >= 0 by {
            assert(made[k] == (f.m)(parts[k])(w));
        }
        assert(made[n] == (f.m)(part.value)(w));
        let own = seq![r, e];
        // Its row and column in `b`.
        let (i, q) = if dim == 0 {
            (seq![ahead + r, e], r)
        } else {
            (seq![r, ahead + e], e)
        };
        lemma_ahead(lengths, n);
        lemma_in_part(made, dim, lengths, c, i, n, q);
        assert(i.update(dim, q) =~= own && i =~= seq![i[0], i[1]]);
        assert((f.m)(b.value)(w).ty == f.ty(b.value) && (f.m)(result)(w).ty == f.ty(result));
        assert(cell((f.m)(b.value)(w), c, i[0], i[1]) == cell((f.m)(part.value)(w), c, r, e));
        let (above, there) = (b.row + i[0], part.row + r);
        assert(above == there && b.column + i[1] == part.column + e);
        assert(above * width == there * width);
    }
}

/// Lengths add up to no less than 0.
proof fn lemma_ahead(lengths: Seq<int>, n: int)
    requires
        0 <= n <= lengths.len(),
        forall|k: int| 0 <= k < lengths.len() ==> #[trigger] lengths[k] >= 0,
    ensures
        before(lengths, n) >= 0,
    decreases n,
{
    if n > 0 {
        lemma_ahead(lengths, n - 1);
    }
}

// ---------------------------------------------------------------- The walk back
/// What `v` was before it got its shape, if a shape is all that made it.
pub(crate) fn reshaped_from(steps: &Steps<'_>, v: Val) -> (r: Option<Val>)
    requires
        steps.right(),
    ensures
        r matches Some(x) ==> x.0 < v.0 && steps.values().has(v) && steps.values().has(x) && (
        steps.values().m)(v) == means::reshape((steps.values().m)(x), steps.values().ty(v)),
{
    match steps.maker(v) {
        Some((Operation::Reshape, from)) if from.len() == 1 => {
            proof {
                let f = steps.values();
                reveal(result);
                assert((f.m)(v) =~= means::reshape((f.m)(from@[0]), f.ty(v)));
            }
            Some(from[0])
        },
        _ => None,
    }
}

/// The values that `v` is one behind the other, and along which dimension.
pub(crate) fn joined_from<'a>(steps: &Steps<'a>, v: Val) -> (r: Option<(usize, &'a [Val])>)
    requires
        steps.right(),
    ensures
        r matches Some((dim, parts)) ==> {
            let f = steps.values();
            &&& f.has(v) && forall|k: int|
                0 <= k < parts@.len() ==> (#[trigger] parts@[k]).0 < v.0 && f.has(parts@[k])
            &&& (f.m)(v) == means::concatenate(dim as int, meanings_of(f, parts@), f.ty(v))
        },
{
    match steps.maker(v) {
        Some((Operation::Concatenate { dim }, parts)) => {
            proof {
                let f = steps.values();
                reveal(result);
                let given = parts@.map_values(|x: Val| steps.it().m(x));
                assert(meanings_of(f, parts@) =~= given);
                assert((f.m)(v) =~= means::concatenate(
                    *dim as int,
                    meanings_of(f, parts@),
                    f.ty(v),
                ));
            }
            Some((*dim, parts))
        },
        _ => None,
    }
}

/// How many rows of `width` numbers a type is, if it is that.
fn rows_of(t: &Type, width: u64) -> (r: Option<u64>)
    ensures
        r matches Some(rows) ==> t.shape@ == seq![rows, width],
{
    if t.shape.len() == 2 && t.shape[1] == width {
        proof {
            assert(t.shape@ =~= seq![t.shape@[0], width]);
        }
        Some(t.shape[0])
    } else {
        None
    }
}

/// The result, which has the numbers of `v`, as rows of `width` numbers: the value that is that,
/// and how many rows.
#[allow(clippy::only_used_in_recursion, reason = "the promise speaks of it")]
fn as_rows(steps: &Steps<'_>, result: Ghost<Val>, v: Val, width: u64) -> (r: Result<
    (Val, u64),
    NoPlace,
>)
    requires
        steps.right(),
        steps.values().has(v) ==> same_numbers(steps.values(), result@, v),
    ensures
        r matches Ok((x, rows)) ==> same_numbers(steps.values(), result@, x) && steps.values().ty(
            x,
        ).shape == seq![rows, width],
    decreases v.0,
{
    let other = "a result that is no rows of the output's width";
    let Some(t) = steps.ty(v) else {
        return Err(other);
    };
    if let Some(rows) = rows_of(t, width) {
        return Ok((v, rows));
    }
    let Some(x) = reshaped_from(steps, v) else {
        return Err(other);
    };
    let Some(from) = steps.ty(x) else {
        return Err(other);
    };
    let (Some(all), Some(own)) = (count(&t.shape), count(&from.shape)) else {
        return Err(other);
    };
    if all != own || !same_element(from.element, t.element) {
        return Err(other);
    }
    proof {
        lemma_has_types(steps);
        lemma_same_numbers(steps.values(), result@, v, x);
    }
    as_rows(steps, result, x, width)
}

/// What is covered stays so when blocks are added.
proof fn lemma_still_covered(all: Seq<Block>, more: Seq<Block>)
    requires
        all.is_prefix_of(more),
    ensures
        forall|r: int, e: int| is_covered(all, r, e) ==> #[trigger] is_covered(more, r, e),
{
    assert forall|r: int, e: int| is_covered(all, r, e) implies #[trigger] is_covered(
        more,
        r,
        e,
    ) by {
        let n = choose|n: int| 0 <= n < all.len() && (#[trigger] all[n]).has(r, e);
        assert(more[n] == all[n]);
    }
}

/// One more of them.
proof fn lemma_one_more(f: ModuleValues, result: Val, width: int, all: Seq<Block>, b: Block)
    requires
        are_blocks(f, result, width, all),
        is_block(f, result, width, b),
    ensures
        are_blocks(f, result, width, all.push(b)),
        all.is_prefix_of(all.push(b)),
        forall|r: int, e: int| b.has(r, e) ==> #[trigger] is_covered(all.push(b), r, e),
{
    reveal(are_blocks);
    let more = all.push(b);
    assert forall|n: int| 0 <= n < more.len() implies is_block(
        f,
        result,
        width,
        #[trigger] more[n],
    ) by {
        if n < all.len() {
            assert(more[n] == all[n]);
        }
    }
    assert(more[all.len() as int] == b);
}

/// Adds block `b` of `result` to `all`, by the values that it is made of: they have to fill it.
#[allow(clippy::only_used_in_recursion, reason = "the promise speaks of it")]
fn add_blocks(
    steps: &Steps<'_>,
    result: Ghost<Val>,
    width: u64,
    b: Block,
    all: &mut Vec<Block>,
) -> (r: Result<(), NoPlace>)
    requires
        steps.right(),
        are_blocks(steps.values(), result@, width as int, old(all)@),
        is_block(steps.values(), result@, width as int, b),
    ensures
        r is Ok ==> {
            &&& are_blocks(steps.values(), result@, width as int, final(all)@)
            &&& old(all)@.is_prefix_of(final(all)@)
            &&& forall|r: int, e: int| b.has(r, e) ==> #[trigger] is_covered(final(all)@, r, e)
        },
    decreases b.value.0,
{
    let ghost f = steps.values();
    let ghost was = all@;
    let Some((dim, parts)) = joined_from(steps, b.value) else {
        proof {
            lemma_one_more(f, result@, width as int, all@, b);
        }
        all.push(b);
        return Ok(());
    };
    if dim > 1 {
        return Err("parts that are one behind the other in no row and no column");
    }
    proof {
        reveal(is_block);
        lemma_has_types(steps);
    }
    let Some(own) = steps.ty(b.value) else {
        return Err("a value that the module has not");
    };
    let ghost lengths = lengths_of(f, parts@, dim as int);
    let (mut row, mut column) = (b.row, b.column);
    let mut i: usize = 0;
    while i < parts.len()
        invariant
            steps.right() && f == steps.values() && has_types(f) && own.spec() == f.ty(b.value),
            dim < 2 && i <= parts@.len() && lengths == lengths_of(f, parts@, dim as int),
            forall|k: int|
                0 <= k < parts@.len() ==> (#[trigger] parts@[k]).0 < b.value.0 && f.has(parts@[k]),
            (f.m)(b.value) == means::concatenate(dim as int, meanings_of(f, parts@), f.ty(b.value)),
            is_block(f, result@, width as int, b),
            b.row + b.rows <= u64::MAX && b.column + b.columns <= width,
            are_blocks(f, result@, width as int, all@) && was.is_prefix_of(all@),
            b.row <= row <= b.row + b.rows && b.column <= column <= b.column + b.columns,
            dim == 0 ==> column == b.column && row == b.row + before(lengths, i as int),
            dim == 1 ==> row == b.row && column == b.column + before(lengths, i as int),
            forall|r: int, e: int|
                b.has(r, e) && (if dim == 0 {
                    r < row
                } else {
                    e < column
                }) ==> #[trigger] is_covered(all@, r, e),
        decreases parts@.len() - i,
    {
        let value = parts[i];
        let Some(t) = steps.ty(value) else {
            return Err("a value that the module has not");
        };
        if t.shape.len() != 2 || !same_element(t.element, own.element) {
            return Err("parts of a result that are no rows");
        }
        let part = Block { row, rows: t.shape[0], column, columns: t.shape[1], value };
        let fits = if dim == 0 {
            part.columns == b.columns && part.rows <= b.row + b.rows - row
        } else {
            part.rows == b.rows && part.columns <= b.column + b.columns - column
        };
        if !fits {
            return Err("parts of a result that do not fit it");
        }
        let ghost had = all@;
        proof {
            assert(t.shape@ =~= seq![part.rows, part.columns]);
            assert(is_part(f, b, dim as int, parts@, i as int, part));
            lemma_part_is_block(
                f,
                (result@, width as int),
                b,
                dim as int,
                parts@,
                (i as int, part),
            );
        }
        add_blocks(steps, result, width, part, all)?;
        proof {
            lemma_still_covered(had, all@);
            assert(before(lengths, i + 1) == before(lengths, i as int) + lengths[i as int]);
            assert forall|r: int, e: int|
                b.has(r, e) && (if dim == 0 {
                    r < row + part.rows
                } else {
                    e < column + part.columns
                }) implies #[trigger] is_covered(all@, r, e) by {
                let earlier = if dim == 0 {
                    r < row
                } else {
                    e < column
                };
                if earlier {
                    assert(is_covered(had, r, e));
                } else {
                    assert(part.has(r, e));
                }
            }
        }
        if dim == 0 {
            row += part.rows;
        } else {
            column += part.columns;
        }
        i += 1;
    }
    let filled = if dim == 0 {
        row == b.row + b.rows
    } else {
        column == b.column + b.columns
    };
    if filled {
        Ok(())
    } else {
        Err("parts of a result that do not fill it")
    }
}

/// **The blocks of `result` as rows of `width` numbers.**
pub(crate) fn blocks(steps: &Steps<'_>, result: Val, width: u64) -> (r: Result<Vec<Block>, NoPlace>)
    requires
        steps.right(),
    ensures
        r matches Ok(all) ==> made_of(steps.values(), result, width as int, all@),
{
    proof {
        reveal(same_numbers);
    }
    let (value, rows) = as_rows(steps, Ghost(result), result, width)?;
    let whole = Block { row: 0, rows, column: 0, columns: width, value };
    let mut all: Vec<Block> = Vec::new();
    proof {
        lemma_has_types(steps);
        lemma_whole_block(steps.values(), result, width as int, whole);
        reveal(are_blocks);
    }
    add_blocks(steps, Ghost(result), width, whole, &mut all)?;
    proof {
        reveal(made_of);
        reveal(covers_rows);
        let f = steps.values();
        assert forall|r: int, e: int| 0 <= r < rows && 0 <= e < width implies #[trigger] is_covered(
            all@,
            r,
            e,
        ) by {
            assert(whole.has(r, e));
        }
        assert(covers_rows(f, result, width as int, all@, rows as int));
    }
    Ok(all)
}

} // verus!
