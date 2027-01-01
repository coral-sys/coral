//! **The edge is found four bits at a time** (`theorem_step_finds`). What holds of a key, that the
//! measures from it on reach the limit, holds of every smaller one. So of the 15 keys that stand a
//! step apart behind the one found so far, those that reach it are the first ones, and their number
//! says where to go on. The second half of this file has the program's calls for it
//! (`theorem_search_finds`).
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Element, Fold, Order};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning};
use crate::meaning::RunStart;
use crate::proofs::fronts::cut::KeyedRow;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    fronts::{cut::*, lines::*, sums::*},
    greedy::lemma_row_folded,
    rows::cell,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::drawn::{one_each_token, sum_among};
use vstd::prelude::*;

verus! {

/// **`f` is the edge but for less than `size`**: from `f` on the measures reach the limit, if it is
/// not 0, and from `f + size` on they do not.
#[verifier::opaque]
pub(crate) open spec fn is_near_edge(
    row: KeyedRow,
    top: int,
    f: int,
    size: int,
    limit: int,
) -> bool {
    &&& 0 <= f && f + size <= top && (f == 0 || sum_from(row, f) >= limit)
    &&& forall|u: int| f + size <= u < top ==> #[trigger] sum_from(row, u) < limit
}

/// Which of the keys behind `f`, `step` apart, reach the limit.
pub(crate) open spec fn those_held(row: KeyedRow, f: int, step: int, limit: int) -> spec_fn(
    int,
) -> bool {
    |i: int| sum_from(row, f + (i + 1) * step) >= limit
}

/// How many of the first `n` keys do.
pub(crate) open spec fn held_of(row: KeyedRow, f: int, step: int, limit: int, n: int) -> int {
    sum_among(those_held(row, f, step, limit), one_each_token(), n)
}

/// Before anything is known the edge is somewhere below `top`.
pub(crate) proof fn lemma_begins(row: KeyedRow, top: int, limit: int)
    requires
        0 < top,
    ensures
        is_near_edge(row, top, 0, top, limit),
{
    reveal(is_near_edge);
}

/// But for less than 1 it is the edge.
pub(crate) proof fn lemma_ends(row: KeyedRow, top: int, f: int, limit: int)
    requires
        is_near_edge(row, top, f, 1, limit),
    ensures
        is_edge(row, top, f, limit),
{
    reveal(is_near_edge);
    reveal(is_edge);
}

/// Those that reach it are the first ones.
proof fn lemma_held(row: KeyedRow, top: int, f: int, step: int, limit: int, n: int)
    requires
        is_keyed(row, top),
        0 < step && 0 <= n,
        f == 0 || sum_from(row, f) >= limit,
    ensures
        ({
            let h = held_of(row, f, step, limit, n);
            &&& 0 <= h <= n
            &&& f + h * step == 0 || sum_from(row, f + h * step) >= limit
            &&& h < n ==> sum_from(row, f + (h + 1) * step) < limit
        }),
    decreases n,
{
    let h = held_of(row, f, step, limit, n);
    vstd::arithmetic::mul::lemma_mul_basics(step);
    if n > 0 {
        lemma_held(row, top, f, step, limit, n - 1);
        let m = held_of(row, f, step, limit, n - 1);
        let last = those_held(row, f, step, limit)(n - 1);
        assert(last == (sum_from(row, f + n * step) >= limit)) by {
            assert(n - 1 + 1 == n);
        }
        if m < n - 1 {
            vstd::arithmetic::mul::lemma_mul_inequality(m + 1, n, step);
            lemma_falls(row, top, f + (m + 1) * step, f + n * step);
            assert(!last && h == m);
        } else if last {
            assert(h == n);
        } else {
            assert(h == n - 1 && h + 1 == n);
        }
    }
}

/// **One look at 15 keys makes the edge known 16 times as well.**
pub(crate) proof fn theorem_step_finds(row: KeyedRow, top: int, f: int, step: int, limit: int)
    requires
        is_keyed(row, top),
        0 < step,
        is_near_edge(row, top, f, 16 * step, limit),
    ensures
        ({
            let h = held_of(row, f, step, limit, 15);
            &&& 0 <= h <= 15 && 0 <= h * step <= 15 * step
            &&& is_near_edge(row, top, f + h * step, step, limit)
        }),
{
    let h = held_of(row, f, step, limit, 15);
    reveal(is_near_edge);
    lemma_held(row, top, f, step, limit, 15);
    vstd::arithmetic::mul::lemma_mul_inequality(h, 15, step);
    vstd::arithmetic::mul::lemma_mul_nonnegative(h, step);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(step, h, 1);
    let next = f + h * step;
    assert(next + step == f + (h + 1) * step);
    assert forall|u: int| next + step <= u < top implies #[trigger] sum_from(row, u) < limit by {
        if h < 15 {
            lemma_falls(row, top, next + step, u);
        } else {
            assert(f + 16 * step <= u);
        }
    }
}

// ---------------------------------------------------------------- The calls
/// One row of a search: its place, its keys and measures, the limit, and how far keys go.
pub ghost struct SearchAt {
    /// The run.
    pub w: RunStart,
    /// The chip.
    pub c: int,
    /// The row.
    pub r: int,
    /// Its keys and measures.
    pub row: KeyedRow,
    /// Its limit.
    pub limit: int,
    /// The keys are below this.
    pub top: int,
}

/// What a search is given is this row: the measures `of.0`, 0 where a place takes no part, the keys
/// `of.1` and the limit `of.2`. All its measures together fit their type.
#[verifier::opaque]
pub(crate) open spec fn is_searched(
    of: (HloMeaning, HloMeaning, HloMeaning),
    size: (u64, u64),
    e: Element,
    a: SearchAt,
) -> bool {
    let (w, c, r) = (a.w, a.c, a.r);
    &&& w.exact && a.row.n == size.1 && (e is I32 || e is I64)
    &&& a.top == 0x1_0000 || a.top == 0x1_0000_0000
    &&& is_keyed(a.row, a.top)
    &&& sum_among(a.row.among, a.row.measure, a.row.n) <= range(e).1
    &&& forall|k: int|
        0 <= k < size.1 ==> #[trigger] cell(of.0(w), c, r, k) == HloNum::Int(
            if (a.row.among)(k) {
                (a.row.measure)(k)
            } else {
                0
            },
        )
    &&& forall|k: int|
        0 <= k < size.1 ==> #[trigger] cell(of.1(w), c, r, k) == HloNum::Int((a.row.key)(k))
    &&& (of.2(w).at)(c, seq![r]) == HloNum::Int(a.limit)
}

/// A step of the search.
pub(crate) open spec fn is_step(step: int) -> bool {
    ||| step == 1 || step == 0x10 || step == 0x100 || step == 0x1000
    ||| step == 0x1_0000 || step == 0x10_0000 || step == 0x100_0000 || step == 0x1000_0000
}

/// What two integers of 32 bits make, where it is one.
proof fn lemma_of_ints(e: Element, a: int, b: int)
    requires
        e is U32,
    ensures
        0 <= a + b < 0x1_0000_0000 ==> two(BinaryOperation::Add, e, HloNum::Int(a), HloNum::Int(b))
            == HloNum::Int(a + b),
        0 <= a * b < 0x1_0000_0000 ==> two(
            BinaryOperation::Multiply,
            e,
            HloNum::Int(a),
            HloNum::Int(b),
        ) == HloNum::Int(a * b),
{
    reveal(two);
    reveal(two_integers);
}

/// A constant integer of 32 bits.
proof fn lemma_constant(n: int, e: Element, shape: Seq<u64>, w: RunStart, c: int, i: HloIndex)
    requires
        e is U32 || e is I32 || e is I64,
        range(e).0 <= n <= range(e).1,
    ensures
        (same_everywhere(n, crate::ir::Ty { element: e, shape })(w).at)(c, i) == HloNum::Int(n),
{
    reveal(number);
}

/// The bounds stand a step apart behind the key found.
proof fn lemma_bounds(
    found: HloMeaning,
    step: int,
    rows: u64,
    w: RunStart,
    at: (int, int),
    f: int,
    i: int,
)
    requires
        w.exact && is_step(step),
        (found(w).at)(at.0, seq![at.1]) == HloNum::Int(f),
        0 <= f && f + 16 * step <= 0x1_0000_0000,
        0 <= i < 15,
    ensures
        cell(bounds_by(found, step, rows)(w), at.0, at.1, i) == HloNum::Int(f + (i + 1) * step),
        0 < (i + 1) * step <= 15 * step,
{
    let to = long_of(Element::U32, rows, 15);
    let ix = seq![at.1, i];
    let nth = means::binary(BinaryOperation::Add, means::iota(1, to), same_everywhere(1, to), to);
    let ahead = means::binary(BinaryOperation::Multiply, nth, same_everywhere(step, to), to);
    vstd::arithmetic::mul::lemma_mul_inequality(i + 1, 15, step);
    vstd::arithmetic::mul::lemma_mul_strictly_positive(i + 1, step);
    assert((means::iota(1, to)(w).at)(at.0, ix) == HloNum::Int(i)) by {
        reveal(converted);
    }
    lemma_constant(1, Element::U32, to.shape, w, at.0, ix);
    lemma_constant(step, Element::U32, to.shape, w, at.0, ix);
    lemma_of_ints(Element::U32, i, 1);
    lemma_of_ints(Element::U32, i + 1, step);
    assert((ahead(w).at)(at.0, ix) == HloNum::Int((i + 1) * step));
    lemma_spread_line(found, to, w, (at.0, at.1, i));
    lemma_of_ints(Element::U32, f, (i + 1) * step);
}

/// **The sums from a bound on are the row's.**
proof fn lemma_sums(
    of: (HloMeaning, HloMeaning, HloMeaning),
    size: (u64, u64),
    e: Element,
    a: SearchAt,
    bounds: HloMeaning,
    i: int,
    u: int,
)
    requires
        is_searched(of, size, e, a),
        cell(bounds(a.w), a.c, a.r, i) == HloNum::Int(u),
    ensures
        cell(sums_from_by(of.0, of.1, bounds, size, e)(a.w), a.c, a.r, i) == HloNum::Int(
            sum_from(a.row, u),
        ),
{
    let (w, c, r) = (a.w, a.c, a.r);
    let words = deep_of(Element::U32, size.0, 15, size.1);
    let to = deep_of(e, size.0, 15, size.1);
    let counts = means::compare(
        Order::Ge,
        means::broadcast(seq![0usize, 2usize], of.1, words),
        means::broadcast(seq![0usize, 1usize], bounds, words),
        deep_of(Element::Bool, size.0, 15, size.1),
    );
    let measure = means::broadcast(seq![0usize, 2usize], of.0, to);
    let counted = means::select(counts, measure, same_everywhere(0, to), to);
    let g = |k: int| deep(counted(w), c, r, i, k);
    let p = those_from(a.row, u);
    let n = size.1 as int;
    assert(w.exact && (e is I32 || e is I64) && a.row.n == n && (forall|k: int|
        0 <= k < n ==> 0 <= #[trigger] (a.row.measure)(k)) && sum_among(
        a.row.among,
        a.row.measure,
        n,
    ) <= range(e).1) by {
        reveal(is_searched);
        reveal(is_keyed);
    }
    assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == HloNum::Int(
        if p(k) {
            (a.row.measure)(k)
        } else {
            0
        },
    ) by {
        lemma_spread(of.1, words, w, (c, r, i, k));
        lemma_spread(bounds, words, w, (c, r, i, k));
        lemma_spread(of.0, to, w, (c, r, i, k));
        lemma_constant(0, e, to.shape, w, c, seq![r, i, k]);
        reveal(is_searched);
        assert(cell(of.0(w), c, r, k) is Int);
        assert(cell(of.1(w), c, r, k) == HloNum::Int((a.row.key)(k)));
        assert(deep(counts(w), c, r, i, k) == truth((a.row.key)(k) >= u)) by {
            reveal(compared);
        }
        reveal(select);
    }
    lemma_part(p, a.row.among, a.row.measure, n);
    lemma_folded_ints(e, g, p, a.row.measure, n);
    assert(counted(w).ty == to) by {
        reveal(select);
    }
    lemma_last_added(counted, long_of(e, size.0, 15), (size.0, 15, size.1), w, (c, r, i));
}

/// **One round** goes on by as many steps as there are bounds that reach the limit.
proof fn lemma_round(
    of: (HloMeaning, HloMeaning, HloMeaning),
    size: (u64, u64),
    e: Element,
    a: SearchAt,
    found: HloMeaning,
    f: int,
    step: int,
)
    requires
        is_searched(of, size, e, a),
        is_step(step),
        (found(a.w).at)(a.c, seq![a.r]) == HloNum::Int(f),
        is_near_edge(a.row, a.top, f, 16 * step, a.limit),
    ensures
        ({
            let next = f + held_of(a.row, f, step, a.limit, 15) * step;
            &&& (step_by(of.0, of.1, of.2, found, step, size, e)(a.w).at)(a.c, seq![a.r])
                == HloNum::Int(next)
            &&& is_near_edge(a.row, a.top, next, step, a.limit)
        }),
{
    let (w, c, r) = (a.w, a.c, a.r);
    let (word, words) = (short_of(Element::U32, size.0), long_of(Element::U32, size.0, 15));
    let bools = long_of(Element::Bool, size.0, 15);
    let bounds = bounds_by(found, step, size.0);
    let sums = sums_from_by(of.0, of.1, bounds, size, e);
    let limits = means::broadcast(seq![0usize], of.2, long_of(e, size.0, 15));
    let held = means::compare(Order::Ge, sums, limits, bools);
    let ones = means::convert(held, words);
    let g = |i: int| cell(ones(w), c, r, i);
    let p = those_held(a.row, f, step, a.limit);
    assert(w.exact && a.top <= 0x1_0000_0000 && is_keyed(a.row, a.top) && (of.2(w).at)(c, seq![r])
        == HloNum::Int(a.limit) && !float_or_bool(e)) by {
        reveal(is_searched);
    }
    assert(0 <= f && f + 16 * step <= a.top) by {
        reveal(is_near_edge);
    }
    assert forall|i: int| 0 <= i < 15 implies #[trigger] g(i) == HloNum::Int(
        if p(i) {
            one_each_token()(i)
        } else {
            0
        },
    ) by {
        lemma_bounds(found, step, size.0, w, (c, r), f, i);
        lemma_sums(of, size, e, a, bounds, i, f + (i + 1) * step);
        lemma_spread_line(of.2, long_of(e, size.0, 15), w, (c, r, i));
        assert(cell(held(w), c, r, i) == truth(p(i))) by {
            reveal(compared);
        }
        reveal(converted);
    }
    theorem_step_finds(a.row, a.top, f, step, a.limit);
    let h = held_of(a.row, f, step, a.limit, 15);
    lemma_folded_ints(Element::U32, g, p, one_each_token(), 15);
    lemma_row_folded(Fold::Add, ones, word, (size.0, 15), w, (c, r));
    lemma_constant(step, Element::U32, word.shape, w, c, seq![r]);
    lemma_of_ints(Element::U32, h, step);
    lemma_of_ints(Element::U32, f, h * step);
}

/// A type of floats or of truth values.
spec fn float_or_bool(e: Element) -> bool {
    crate::ir::float_format(e) || e is Bool
}

/// **The rounds from `step` on find the edge.**
pub(crate) proof fn theorem_search_finds(
    of: (HloMeaning, HloMeaning, HloMeaning),
    size: (u64, u64),
    e: Element,
    a: SearchAt,
    found: HloMeaning,
    f: int,
    step: int,
) -> (edge: int)
    requires
        is_searched(of, size, e, a),
        is_step(step),
        (found(a.w).at)(a.c, seq![a.r]) == HloNum::Int(f),
        is_near_edge(a.row, a.top, f, 16 * step, a.limit),
    ensures
        (search_by(of.0, of.1, of.2, found, step, size, e)(a.w).at)(a.c, seq![a.r]) == HloNum::Int(
            edge,
        ),
        is_edge(a.row, a.top, edge, a.limit),
    decreases step,
{
    let next = f + held_of(a.row, f, step, a.limit, 15) * step;
    let after = step_by(of.0, of.1, of.2, found, step, size, e);
    lemma_round(of, size, e, a, found, f, step);
    reveal_with_fuel(search_by, 3);
    if step == 1 {
        lemma_ends(a.row, a.top, next, a.limit);
        assert(step / 16 == 0);
        next
    } else {
        assert(is_step(step / 16) && 16 * (step / 16) == step);
        theorem_search_finds(of, size, e, a, after, next, step / 16)
    }
}

} // verus!
