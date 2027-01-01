//! **Whether a view is that of a weight of codes and scales** (`has_box`): its nine bounds, its six
//! conditions and its two cells, each held against the sum that the box of
//! [`crate::proofs::scaled_view`] wants there, with the terms in any order.
//!
//! A view that says the same in another way is refused: one form is enough, and it is the one that
//! `flat_by_blocks` in plan/contract-builders writes.
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::width, wire::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::array_places::ArrayIn;
#[cfg(verus_keep_ghost)]
use crate::proofs::{scaled_port::ScaledRun, scaled_view::*};
use coral_plan_schema::data::{AffineWire, LinearWire, VarWire, ViewWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

verus! {

// ---------------------------------------------------------------- One sum
/// A factor and the coordinate that it is of.
type Part = (i64, u64);

/// What the part is worth at a point.
spec fn worth(p: Part, pt: Point) -> int {
    p.0 * pt[p.1 as int]
}

/// The term is that part.
fn is_part(t: &(i64, VarWire), p: Part) -> (r: bool)
    ensures
        r ==> t.0 == p.0 && read_var(t.1) == Var::Dim(DimId(p.1 as nat)),
{
    match t.1 {
        VarWire::Dim(d) => t.0 == p.0 && d == p.1,
        _ => false,
    }
}

/// The sum is this number at every point.
fn is_constant(l: &LinearWire, n: i64) -> (r: bool)
    ensures
        r ==> forall|args: Args, pt: Point| #[trigger]
            eval_linear(args, pt, read_linear(*l)) == Some(n as int),
{
    let r = l.constant == n && l.terms.is_empty() && l.stride_terms.is_empty();
    proof {
        if r {
            reveal_with_fuel(sum_terms, 1);
            reveal_with_fuel(sum_strides, 1);
        }
    }
    r
}

/// The sum is `c` and one part.
fn is_one(l: &LinearWire, c: i64, a: Part) -> (r: bool)
    requires
        a.1 < 9,
    ensures
        r ==> forall|args: Args, pt: Point|
            pt.len() == 9 ==> #[trigger] eval_linear(args, pt, read_linear(*l)) == Some(
                c + worth(a, pt),
            ),
{
    let r = l.constant == c && l.stride_terms.is_empty() && l.terms.len() == 1 && is_part(
        &l.terms[0],
        a,
    );
    proof {
        if r {
            reveal_with_fuel(sum_terms, 2);
            reveal_with_fuel(sum_strides, 1);
            let ts = read_linear(*l).terms;
            assert(ts.len() == 1 && ts[0] == (a.0 as int, Var::Dim(DimId(a.1 as nat))));
        }
    }
    r
}

/// The sum is `c` and two parts, in either order.
fn is_two(l: &LinearWire, c: i64, a: Part, b: Part) -> (r: bool)
    requires
        a.1 < 9 && b.1 < 9,
    ensures
        r ==> forall|args: Args, pt: Point|
            pt.len() == 9 ==> #[trigger] eval_linear(args, pt, read_linear(*l)) == Some(
                c + worth(a, pt) + worth(b, pt),
            ),
{
    if l.constant != c || !l.stride_terms.is_empty() || l.terms.len() != 2 {
        return false;
    }
    let (x, y) = (&l.terms[0], &l.terms[1]);
    let r = is_part(x, a) && is_part(y, b) || is_part(x, b) && is_part(y, a);
    proof {
        if r {
            reveal_with_fuel(sum_terms, 3);
            reveal_with_fuel(sum_strides, 1);
            let ts = read_linear(*l).terms;
            assert(ts.len() == 2 && ts[0] == (x.0 as int, read_var(x.1)) && ts[1] == (
                y.0 as int,
                read_var(y.1),
            ));
        }
    }
    r
}

/// The sum is three parts, in any order, and nothing beside them.
fn is_three(l: &LinearWire, a: Part, b: Part, c: Part) -> (r: bool)
    requires
        a.1 < 9 && b.1 < 9 && c.1 < 9,
    ensures
        r ==> forall|args: Args, pt: Point|
            pt.len() == 9 ==> #[trigger] eval_linear(args, pt, read_linear(*l)) == Some(
                worth(a, pt) + worth(b, pt) + worth(c, pt),
            ),
{
    if l.constant != 0 || !l.stride_terms.is_empty() || l.terms.len() != 3 {
        return false;
    }
    let (x, y, z) = (&l.terms[0], &l.terms[1], &l.terms[2]);
    let r = is_part(x, a) && (is_part(y, b) && is_part(z, c) || is_part(y, c) && is_part(z, b))
        || is_part(x, b) && (is_part(y, a) && is_part(z, c) || is_part(y, c) && is_part(z, a))
        || is_part(x, c) && (is_part(y, a) && is_part(z, b) || is_part(y, b) && is_part(z, a));
    proof {
        if r {
            reveal_with_fuel(sum_terms, 4);
            reveal_with_fuel(sum_strides, 1);
            let ts = read_linear(*l).terms;
            assert(ts.len() == 3 && ts[0] == (x.0 as int, read_var(x.1)) && ts[1] == (
                y.0 as int,
                read_var(y.1),
            ) && ts[2] == (z.0 as int, read_var(z.1)));
        }
    }
    r
}

/// The sum reads no word, so it is worth what its terms are.
fn has_no_words(a: &AffineWire) -> (r: bool)
    ensures
        r ==> forall|m: Mem, args: Args, pt: Point| #[trigger]
            eval_affine(m, args, pt, read_affine(*a)) == eval_linear(
                args,
                pt,
                read_linear(a.linear),
            ),
{
    let r = a.words.is_empty();
    proof {
        if r {
            reveal_with_fuel(sum_words, 1);
            assert(read_affine(*a).words.len() == 0);
        }
    }
    r
}

// ---------------------------------------------------------------- The box
/// How the weight is cut: rows and columns of a block, and how many blocks each way; `down` rows of
/// `len` codes, `count` in all.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct BlocksSeen {
    /// All codes.
    pub count: i64,
    /// Rows.
    pub down: i64,
    /// Codes of a row.
    pub len: i64,
    /// Blocks below each other.
    pub blocks: i64,
    /// Rows of a block.
    pub rows: i64,
    /// Blocks beside each other.
    pub across: i64,
    /// Columns of a block.
    pub columns: i64,
}

impl BlocksSeen {
    /// The weight that lies so in these two arrays.
    pub(crate) open spec fn run(self, codes: ArrayIn, scales: ArrayIn) -> ScaledRun {
        ScaledRun {
            codes,
            scales,
            len: self.len as int,
            rows: self.rows as int,
            columns: self.columns as int,
            across: self.across as int,
            count: self.count as nat,
        }
    }
}

/// The cut of `blocks` blocks of `block` numbers each way; `None` if it is no whole one, or if its
/// numbers run over 63 bits.
pub(crate) fn blocks_seen(blocks: [u64; 2], block: [u64; 2]) -> (r: Option<BlocksSeen>)
    ensures
        r matches Some(z) ==> {
            &&& z.blocks == blocks@[0] && z.across == blocks@[1]
            &&& z.rows == block@[0] && z.columns == block@[1]
            &&& z.len == blocks@[1] * block@[1] && z.down == blocks@[0] * block@[0]
            &&& z.count == z.len * z.down && z.count >= 0 && z.len > 0 && z.rows > 0 && z.columns
                > 0
        },
{
    let most = i64::MAX as u64;
    let (down, len) = (blocks[0].checked_mul(block[0])?, blocks[1].checked_mul(block[1])?);
    let count = len.checked_mul(down)?;
    if len == 0 || count > most || down > most || len > most || blocks[0] > most || blocks[1] > most
        || block[0] == 0 || block[0] > most || block[1] == 0 || block[1] > most {
        return None;
    }
    Some(
        BlocksSeen {
            count: count as i64,
            down: down as i64,
            len: len as i64,
            blocks: blocks[0] as i64,
            rows: block[0] as i64,
            across: blocks[1] as i64,
            columns: block[1] as i64,
        },
    )
}

/// By how much equation `k` of the three fails at a point.
spec fn gap(z: BlocksSeen, k: int, pt: Point) -> int {
    if k == 0 {
        pt[2] - z.len * pt[3] - pt[4]
    } else if k == 1 {
        pt[3] - z.rows * pt[5] - pt[6]
    } else {
        pt[4] - z.columns * pt[7] - pt[8]
    }
}

/// What condition `k` of the six is worth at a point: `2 j` that equation `j` does not fall short,
/// `2 j + 1` that it is not over.
spec fn signed(z: BlocksSeen, k: int, pt: Point) -> int {
    if k % 2 == 0 {
        gap(z, k / 2, pt)
    } else {
        -gap(z, k / 2, pt)
    }
}

/// The condition is the `k`-th of the six, at every point and in every memory.
#[verifier::opaque]
spec fn says(g: AffineWire, z: BlocksSeen, k: int) -> bool {
    forall|m: Mem, args: Args, pt: Point|
        pt.len() == 9 ==> #[trigger] eval_affine(m, args, pt, read_affine(g)) == Some(
            signed(z, k, pt),
        )
}

/// Equation `k` of the three: coordinate `x` is `by` times coordinate `p` and the one behind it.
spec fn is_equation(z: BlocksSeen, k: int, (x, by, p): (u64, i64, u64)) -> bool {
    &&& 0 <= k < 3 && x < 9 && by > 0 && p < 8
    &&& forall|pt: Point| #[trigger] gap(z, k, pt) == pt[x as int] - by * pt[p as int] - pt[p + 1]
}

/// Whether the condition is that equation `k` does not fall short: number `2 k`.
fn is_enough(
    g: &AffineWire,
    Ghost(z): Ghost<BlocksSeen>,
    Ghost(k): Ghost<int>,
    (x, by, p): (u64, i64, u64),
) -> (r: bool)
    requires
        is_equation(z, k, (x, by, p)),
    ensures
        r ==> says(*g, z, 2 * k),
{
    let r = has_no_words(g) && is_three(&g.linear, (1, x), (-by, p), (-1, p + 1));
    proof {
        if r {
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() == 9 implies #[trigger] eval_affine(m, args, pt, read_affine(*g)) == Some(
                signed(z, 2 * k, pt),
            ) by {
                lemma_mul_unary_negation(by as int, pt[p as int]);
                assert(signed(z, 2 * k, pt) == gap(z, k, pt));
            }
            reveal(says);
        }
    }
    r
}

/// Whether the condition is that equation `k` is not over: number `2 k + 1`.
fn is_no_more(
    g: &AffineWire,
    Ghost(z): Ghost<BlocksSeen>,
    Ghost(k): Ghost<int>,
    (x, by, p): (u64, i64, u64),
) -> (r: bool)
    requires
        is_equation(z, k, (x, by, p)),
    ensures
        r ==> says(*g, z, 2 * k + 1),
{
    let r = has_no_words(g) && is_three(&g.linear, (-1, x), (by, p), (1, p + 1));
    proof {
        if r {
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() == 9 implies #[trigger] eval_affine(m, args, pt, read_affine(*g)) == Some(
                signed(z, 2 * k + 1, pt),
            ) by {
                assert(signed(z, 2 * k + 1, pt) == -gap(z, k, pt));
            }
            reveal(says);
        }
    }
    r
}

/// Whether the condition is one of the two of equation `k`, and which: `2 k` or `2 k + 1`.
fn of_equation(g: &AffineWire, Ghost(z): Ghost<BlocksSeen>, k: usize, e: (u64, i64, u64)) -> (r:
    Option<usize>)
    requires
        is_equation(z, k as int, e),
    ensures
        r matches Some(n) ==> n < 6 && says(*g, z, n as int),
{
    if is_enough(g, Ghost(z), Ghost(k as int), e) {
        Some(2 * k)
    } else if is_no_more(g, Ghost(z), Ghost(k as int), e) {
        Some(2 * k + 1)
    } else {
        None
    }
}

/// Which condition it is; `None` for any other.
fn condition(g: &AffineWire, z: &BlocksSeen) -> (r: Option<usize>)
    requires
        z.len > 0 && z.rows > 0 && z.columns > 0,
    ensures
        r matches Some(k) ==> k < 6 && says(*g, *z, k as int),
{
    let first = of_equation(g, Ghost(*z), 0, (2, z.len, 3));
    if first.is_some() {
        return first;
    }
    let second = of_equation(g, Ghost(*z), 1, (3, z.rows, 5));
    if second.is_some() {
        return second;
    }
    of_equation(g, Ghost(*z), 2, (4, z.columns, 7))
}

/// Where all six hold, each equation does.
proof fn lemma_six_hold(
    (gs, z, at): (Seq<AffineWire>, BlocksSeen, Seq<usize>),
    (m, args, pt): (Mem, Args, Point),
)
    requires
        gs.len() == 6 && at.len() == 6 && pt.len() == 9,
        forall|k: int| 0 <= k < 6 ==> #[trigger] at[k] < 6 && says(gs[at[k] as int], z, k),
        guards_hold(m, args, pt, read_affines(gs)),
    ensures
        gap(z, 0, pt) == 0 && gap(z, 1, pt) == 0 && gap(z, 2, pt) == 0,
{
    let all = read_affines(gs);
    assert forall|k: int| 0 <= k < 6 implies #[trigger] signed(z, k, pt) >= 0 by {
        let j = at[k] as int;
        assert(all[j] == read_affine(gs[j]));
        assert(eval_affine(m, args, pt, all[j]) is Some);
        reveal(says);
    }
    assert(signed(z, 0, pt) >= 0 && signed(z, 1, pt) >= 0 && signed(z, 2, pt) >= 0 && signed(
        z,
        3,
        pt,
    ) >= 0 && signed(z, 4, pt) >= 0 && signed(z, 5, pt) >= 0);
}

/// Whether the conditions are the six: each is one of them, and none is missing.
fn are_ties(gs: &[AffineWire], z: &BlocksSeen) -> (r: bool)
    requires
        z.len > 0 && z.rows > 0 && z.columns > 0,
    ensures
        r ==> forall|m: Mem, args: Args, pt: Point|
            pt.len() == 9 && #[trigger] guards_hold(m, args, pt, read_affines(gs@)) ==> gap(
                *z,
                0,
                pt,
            ) == 0 && gap(*z, 1, pt) == 0 && gap(*z, 2, pt) == 0,
{
    if gs.len() != 6 {
        return false;
    }
    let mut at: [usize; 6] = [6, 6, 6, 6, 6, 6];
    let mut n: usize = 0;
    while n < 6
        invariant
            n <= 6 && gs@.len() == 6 && at@.len() == 6,
            z.len > 0 && z.rows > 0 && z.columns > 0,
            forall|k: int|
                0 <= k < 6 ==> #[trigger] at@[k] == 6 || at@[k] < n && says(
                    gs@[at@[k] as int],
                    *z,
                    k,
                ),
        decreases 6 - n,
    {
        let Some(k) = condition(&gs[n], z) else {
            return false;
        };
        at[k] = n;
        n += 1;
    }
    let r = at[0] < 6 && at[1] < 6 && at[2] < 6 && at[3] < 6 && at[4] < 6 && at[5] < 6;
    proof {
        if r {
            assert forall|k: int| 0 <= k < 6 implies #[trigger] at@[k] < 6 && says(
                gs@[at@[k] as int],
                *z,
                k,
            ) by {
                assert(k == 0 || k == 1 || k == 2 || k == 3 || k == 4 || k == 5);
            }
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() == 9 && #[trigger] guards_hold(m, args, pt, read_affines(gs@)) implies gap(
                *z,
                0,
                pt,
            ) == 0 && gap(*z, 1, pt) == 0 && gap(*z, 2, pt) == 0 by {
                lemma_six_hold((gs@, *z, at@), (m, args, pt));
            }
        }
    }
    r
}

/// Whether the bounds behind the item are those of the box.
fn has_ends(b: &[LinearWire], z: &BlocksSeen) -> (r: bool)
    requires
        b@.len() == 9,
    ensures
        r ==> forall|args: Args, pt: Point| #[trigger]
            eval_linear(args, pt, read_linear(b@[2])) == Some(z.count as int),
        r ==> forall|args: Args, pt: Point| #[trigger]
            eval_linear(args, pt, read_linear(b@[4])) == Some(z.len as int),
        r ==> forall|args: Args, pt: Point| #[trigger]
            eval_linear(args, pt, read_linear(b@[6])) == Some(z.rows as int),
        r ==> forall|args: Args, pt: Point| #[trigger]
            eval_linear(args, pt, read_linear(b@[8])) == Some(z.columns as int),
{
    is_constant(&b[1], 1) && is_constant(&b[2], z.count) && is_constant(&b[3], z.down)
        && is_constant(&b[4], z.len) && is_constant(&b[5], z.blocks) && is_constant(&b[6], z.rows)
        && is_constant(&b[7], z.across) && is_constant(&b[8], z.columns)
}

/// Whether the code of a number lies at `x` and the scale of its block at `y`, of these widths.
fn has_cells(
    (x, y): (&AffineWire, &AffineWire),
    z: &BlocksSeen,
    (codes, scales): (i64, i64),
    (code, scale): (u64, u64),
) -> (r: bool)
    requires
        code <= 8 && scale <= 8,
    ensures
        r ==> forall|m: Mem, args: Args, pt: Point|
            pt.len() == 9 ==> #[trigger] eval_affine(m, args, pt, read_affine(*x)) == Some(
                codes + pt[2] * code,
            ),
        r ==> forall|m: Mem, args: Args, pt: Point|
            pt.len() == 9 ==> #[trigger] eval_affine(m, args, pt, read_affine(*y)) == Some(
                scales + (pt[5] * z.across + pt[7]) * scale,
            ),
{
    let Some(row) = z.across.checked_mul(scale as i64) else {
        return false;
    };
    let r = has_no_words(x) && has_no_words(y) && is_one(&x.linear, codes, (code as i64, 2))
        && is_two(&y.linear, scales, (row, 5), (scale as i64, 7));
    proof {
        if r {
            let (s, n) = (scale as int, z.across as int);
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() == 9 implies #[trigger] eval_affine(m, args, pt, read_affine(*x)) == Some(
                codes + pt[2] * code,
            ) by {
                lemma_mul_is_commutative(code as int, pt[2]);
            }
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() == 9 implies #[trigger] eval_affine(m, args, pt, read_affine(*y)) == Some(
                scales + (pt[5] * z.across + pt[7]) * scale,
            ) by {
                lemma_mul_is_distributive_add_other_way(s, pt[5] * n, pt[7]);
                lemma_mul_is_associative(pt[5], n, s);
                lemma_mul_is_commutative(row as int, pt[5]);
                lemma_mul_is_commutative(s, pt[7]);
            }
        }
    }
    r
}

/// What the contract's view has where the check reads it: its sizes, its conditions, the four ends
/// that say how the numbers lie, and the two cells.
proof fn lemma_view_read(v: ViewWire)
    requires
        v.bounds.len() == 9 && v.cells.len() == 2,
    ensures
        ({
            let view = read_view(v);
            &&& view.rank == v.rank && view.bounds.len() == 9 && view.cells.len() == 2
            &&& view.lane == read_linear(v.lane) && view.guards == read_affines(v.guards@)
            &&& view.bounds[2] == read_linear(v.bounds@[2])
            &&& view.bounds[4] == read_linear(v.bounds@[4])
            &&& view.bounds[6] == read_linear(v.bounds@[6])
            &&& view.bounds[8] == read_linear(v.bounds@[8])
            &&& view.cells[0].offset == read_affine(v.cells@[0].offset)
            &&& view.cells[1].offset == read_affine(v.cells@[1].offset)
        }),
{
    reveal(read_view);
}

/// **The view is that of the weight**: codes from byte `starts.0` of their buffer on and scales
/// from `starts.1` on, of these widths.
pub(crate) fn has_box(
    v: &ViewWire,
    z: &BlocksSeen,
    (codes, scales): (i64, i64),
    (code, scale): (u64, u64),
) -> (r: bool)
    requires
        z.count >= 0 && z.len > 0 && z.rows > 0 && z.columns > 0,
    ensures
        r ==> forall|a: ArrayIn, b: ArrayIn|
            a.start == codes && b.start == scales && width(a.element) == code && width(b.element)
                == scale ==> is_block_box(read_view(*v), #[trigger] z.run(a, b)),
{
    if v.rank != 9 || v.bounds.len() != 9 || v.cells.len() != 2 || code > 8 || scale > 8 {
        return false;
    }
    if !has_ends(v.bounds.as_slice(), z) || !is_constant(&v.lane, 0) || !are_ties(
        v.guards.as_slice(),
        z,
    ) || !has_cells((&v.cells[0].offset, &v.cells[1].offset), z, (codes, scales), (code, scale)) {
        return false;
    }
    proof {
        let view = read_view(*v);
        lemma_view_read(*v);
        assert forall|a: ArrayIn, b: ArrayIn|
            a.start == codes && b.start == scales && width(a.element) == code && width(b.element)
                == scale implies is_block_box(view, #[trigger] z.run(a, b)) by {
            let at = z.run(a, b);
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() == 9 && #[trigger] guards_hold(m, args, pt, view.guards) implies is_tied(
                at,
                pt,
            ) by {
                assert(gap(*z, 0, pt) == 0 && gap(*z, 1, pt) == 0 && gap(*z, 2, pt) == 0);
            }
            reveal(is_block_box);
        }
    }
    true
}

} // verus!
