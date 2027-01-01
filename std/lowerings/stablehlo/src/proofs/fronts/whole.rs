//! **The printed lines of a front do what its meaning says** (`theorem_front_lines`): the search
//! finds the edge, the count finds how many stand before a place at the edge, and to compare with
//! the edge is to compare the sum before a place with the limit.
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Element, Fold, Order};
#[cfg(verus_keep_ghost)]
use crate::meaning::{drawn::*, means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    fronts::{count::*, cut::*, lemma_line, lines::*, search::*, sums::*},
    greedy::lemma_row_folded,
    rows::cell,
};
use crate::proofs::fronts::search::SearchAt;
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::drawn::{one_each_token, sum_among};
use vstd::prelude::*;

verus! {

/// One row that a front cuts: its place, its keys and measures, its limit, and how far keys go. No
/// place has a measure of more than `most`, and as many of that as there are places fit the type.
pub ghost struct FrontAt {
    /// The place, the row and the limit.
    pub a: SearchAt,
    /// The bound of a measure.
    pub most: int,
}

/// The operands are, in that row, these integers.
#[verifier::opaque]
spec fn is_cut(of: FrontOperands, size: (u64, u64), bits: int, e: Element, f: FrontAt) -> bool {
    let a = f.a;
    let (w, c, r) = (a.w, a.c, a.r);
    &&& w.exact && a.row.n == size.1 && 1 <= size.1 <= 0x10_0000 && 0 <= r < size.0
    &&& (e is I32 || e is I64) && (bits == 16 || bits == 32)
    &&& a.top == if bits == 16 {
        0x1_0000int
    } else {
        0x1_0000_0000
    }
    &&& is_keyed(a.row, a.top)
    &&& 0 <= f.most && size.1 * f.most <= range(e).1
    &&& forall|k: int| 0 <= k < size.1 ==> #[trigger] (a.row.measure)(k) <= f.most
    &&& forall|k: int| 0 <= k < size.1 && !(a.row.among)(k) ==> #[trigger] (a.row.measure)(k) == 0
    &&& of.0(w).ty == long_of(Element::U32, size.0, size.1)
    &&& of.1(w).ty == long_of(Element::Bool, size.0, size.1)
    &&& of.2(w).ty == long_of(e, size.0, size.1)
    &&& forall|k: int|
        0 <= k < size.1 ==> #[trigger] cell(of.0(w), c, r, k) == HloNum::Int((a.row.key)(k))
    &&& forall|k: int|
        0 <= k < size.1 ==> #[trigger] cell(of.1(w), c, r, k) == truth((a.row.among)(k))
    &&& forall|k: int|
        0 <= k < size.1 && (a.row.among)(k) ==> #[trigger] cell(of.2(w), c, r, k) == HloNum::Int(
            (a.row.measure)(k),
        )
    &&& (of.3(w).at)(c, seq![r]) == HloNum::Int(a.limit)
}

// ---------------------------------------------------------------- The row behind the meaning
/// A place takes part.
spec fn takes_part(v: HloValue, c: int, r: int) -> spec_fn(int) -> bool {
    |k: int| cell(v, c, r, k) == HloNum::Int(1)
}

/// The integers of a row.
spec fn ints_at(v: HloValue, c: int, r: int) -> spec_fn(int) -> int {
    |k: int| cell(v, c, r, k)->Int_0
}

/// The integers of those that take part, and 0 for the others.
spec fn measures_at(among: HloValue, v: HloValue, c: int, r: int) -> spec_fn(int) -> int {
    |k: int|
        if takes_part(among, c, r)(k) {
            cell(v, c, r, k)->Int_0
        } else {
            0
        }
}

/// The row, read off the operands.
spec fn row_at(of: FrontOperands, size: (u64, u64), w: RunStart, c: int, r: int) -> KeyedRow {
    KeyedRow {
        key: ints_at(of.0(w), c, r),
        among: takes_part(of.1(w), c, r),
        measure: measures_at(of.1(w), of.2(w), c, r),
        n: size.1 as int,
    }
}

/// The sum that the meaning speaks of is the row's.
proof fn lemma_ahead_is(
    row: KeyedRow,
    keys: Seq<HloNum>,
    among: Seq<HloNum>,
    ms: Seq<HloNum>,
    t: int,
    n: int,
)
    requires
        0 <= t < keys.len() && n <= keys.len(),
        forall|k: int| 0 <= k < keys.len() ==> #[trigger] keys[k] == HloNum::Int((row.key)(k)),
        forall|k: int|
            0 <= k < keys.len() ==> ((#[trigger] among[k] == HloNum::Int(1)) <==> (row.among)(k)),
        forall|k: int|
            0 <= k < keys.len() && (row.among)(k) ==> (#[trigger] ms[k])->Int_0 == (row.measure)(k),
    ensures
        sum_ahead(keys, among, ms, t, n) == sum_among(those_ahead(row, t), row.measure, n),
    decreases n,
{
    reveal_with_fuel(sum_ahead, 2);
    if n > 0 {
        lemma_ahead_is(row, keys, among, ms, t, n - 1);
        let k = n - 1;
        assert(keys[k] == HloNum::Int((row.key)(k)) && keys[t] == HloNum::Int((row.key)(t)));
        assert(ahead(keys, k, t) == ((row.key)(k) > (row.key)(t) || ((row.key)(k) == (row.key)(t)
            && k < t))) by {
            reveal(compared_keys);
            reveal(compared);
        }
        assert((among[k] == HloNum::Int(1)) <==> (row.among)(k));
        assert((row.among)(k) ==> ms[k]->Int_0 == (row.measure)(k));
    }
}

/// **Where the meaning says something, the row is one that is cut**, and what it says is the sum
/// before the place compared with the limit.
proof fn lemma_known_row(
    of: FrontOperands,
    size: (u64, u64),
    bits: int,
    e: Element,
    w: RunStart,
    at: (int, int, int),
) -> (f: FrontAt)
    requires
        has_integer_keys(of, size, bits, e, w, (at.0, at.1)),
        1 <= size.1 <= 0x10_0000 && (bits == 16 || bits == 32) && (e is I32 || e is I64),
        0 <= at.2 < size.1,
        cell(
            means::front(bits, of, long_of(Element::Bool, size.0, size.1))(w),
            at.0,
            at.1,
            at.2,
        ) is Int,
    ensures
        is_cut(of, size, bits, e, f) && f.a.w == w && f.a.c == at.0 && f.a.r == at.1,
        cell(means::front(bits, of, long_of(Element::Bool, size.0, size.1))(w), at.0, at.1, at.2)
            == truth(
            (f.a.row.among)(at.2) && sum_among(
                those_ahead(f.a.row, at.2),
                f.a.row.measure,
                f.a.row.n,
            ) < f.a.limit,
        ),
{
    let (c, r, t) = at;
    let n = size.1 as int;
    let (key, among, measure, limit) = (of.0(w), of.1(w), of.2(w), of.3(w));
    assert(key.ty == long_of(Element::U32, size.0, size.1) && among.ty == long_of(
        Element::Bool,
        size.0,
        size.1,
    ) && measure.ty == long_of(e, size.0, size.1) && w.exact && 0 <= r < size.0) by {
        reveal(has_integer_keys);
    }
    lemma_line(key, c, r, t, n);
    lemma_line(among, c, r, t, n);
    lemma_line(measure, c, r, t, n);
    let i = seq![r, t];
    let (ks, xs, ms) = (line(key, c, i), line(among, c, i), line(measure, c, i));
    assert(i.drop_last() =~= seq![r] && i.last() == t);
    reveal(front_of);
    reveal(in_front_at);
    let most = (limit.at)(c, seq![r]);
    assert(most is Int && has_front(bits, e, ks, xs, ms));
    let row = row_at(of, size, w, c, r);
    let top = if bits == 16 {
        0x1_0000int
    } else {
        0x1_0000_0000
    };
    let bound = range(e).1 / n;
    let f = FrontAt { a: SearchAt { w, c, r, row, limit: most->Int_0, top }, most: bound };
    assert forall|k: int| 0 <= k < n implies #[trigger] ks[k] == HloNum::Int((row.key)(k)) && 0 <= (
    row.key)(k) < top by {
        assert(ks[k] == cell(key, c, r, k));
        reveal(has_integer_keys);
    }
    assert forall|k: int| 0 <= k < n implies ((#[trigger] xs[k] == HloNum::Int(1)) <==> (row.among)(
        k,
    )) && cell(among, c, r, k) == truth((row.among)(k)) by {
        assert(xs[k] == cell(among, c, r, k));
        reveal(has_front);
    }
    assert forall|k: int| 0 <= k < n implies 0 <= #[trigger] (row.measure)(k) <= bound && ((
    row.among)(k) ==> ms[k] == HloNum::Int((row.measure)(k)) && cell(measure, c, r, k)
        == HloNum::Int((row.measure)(k))) by {
        assert(xs[k] == cell(among, c, r, k) && ms[k] == cell(measure, c, r, k));
        assert(0 <= bound) by {
            vstd::arithmetic::div_mod::lemma_div_pos_is_pos(range(e).1, n);
        }
        if (row.among)(k) {
            reveal(has_front);
            let m = ms[k]->Int_0;
            assert(m * ks.len() <= range(e).1);
            // `m n` is at most the largest number, so `m` is at most its share.
            vstd::arithmetic::div_mod::lemma_div_is_ordered(m * n, range(e).1, n);
            vstd::arithmetic::div_mod::lemma_div_by_multiple(m, n);
        }
    }
    assert(is_keyed(row, top)) by {
        reveal(is_keyed);
        assert forall|j: int, k: int|
            0 <= j < row.n && 0 <= k < row.n && (row.among)(j) && (row.among)(k) && #[trigger] (
            row.key)(j) == #[trigger] (row.key)(k) implies (row.measure)(j) == (row.measure)(k) by {
            assert(ks[j] == HloNum::Int((row.key)(j)) && ks[k] == HloNum::Int((row.key)(k)));
            assert(xs[j] == HloNum::Int(1) && xs[k] == HloNum::Int(1));
            reveal(has_front);
            reveal(one_measure_a_key);
            assert(compared_keys(Order::Eq, ks[j], ks[k]) == HloNum::Int(1)) by {
                reveal(compared_keys);
                reveal(compared);
            }
            assert(ms[j] == ms[k]);
            assert(0 <= (row.measure)(j) && 0 <= (row.measure)(k));
        }
        assert forall|k: int| 0 <= k < row.n implies 0 <= #[trigger] (row.key)(k) < top by {
            assert(ks[k] == HloNum::Int((row.key)(k)));
        }
    }
    assert(n * bound <= range(e).1) by {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(range(e).1, n);
        vstd::arithmetic::div_mod::lemma_mod_bound(range(e).1, n);
    }
    assert(is_cut(of, size, bits, e, f)) by {
        reveal(is_cut);
        assert forall|k: int| 0 <= k < n implies #[trigger] cell(key, c, r, k) == HloNum::Int(
            (row.key)(k),
        ) by {
            assert(ks[k] == cell(key, c, r, k));
        }
        assert forall|k: int| 0 <= k < n implies #[trigger] cell(among, c, r, k) == truth(
            (row.among)(k),
        ) by {
            assert(xs[k] == cell(among, c, r, k));
        }
        assert forall|k: int| 0 <= k < n && (row.among)(k) implies #[trigger] cell(measure, c, r, k)
            == HloNum::Int((row.measure)(k)) by {
            assert(0 <= (row.measure)(k));
        }
    }
    assert forall|k: int| 0 <= k < n && (row.among)(k) implies (#[trigger] ms[k])->Int_0 == (
    row.measure)(k) by {
        assert(0 <= (row.measure)(k));
    }
    lemma_ahead_is(row, ks, xs, ms, t, n);
    assert((xs[t] == HloNum::Int(1)) <==> (row.among)(t));
    f
}

// ---------------------------------------------------------------- The calls, one after the other
/// No more than so many times the largest measure.
proof fn lemma_sum_bounded(p: spec_fn(int) -> bool, f: spec_fn(int) -> int, most: int, n: int)
    requires
        0 <= n,
        forall|k: int| 0 <= k < n ==> 0 <= #[trigger] f(k) <= most,
    ensures
        0 <= sum_among(p, f, n) <= count_of(p, n) * most,
    decreases n,
{
    vstd::arithmetic::mul::lemma_mul_basics(most);
    if n > 0 {
        lemma_sum_bounded(p, f, most, n - 1);
        assert(0 <= f(n - 1) <= most);
        let c = count_of(p, n - 1);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(most, c, 1);
        assert((c + 1) * most == c * most + most);
    }
}

/// At most every place counts.
proof fn lemma_at_most_all(p: spec_fn(int) -> bool, n: int)
    requires
        0 <= n,
    ensures
        0 <= count_of(p, n) <= n,
    decreases n,
{
    if n > 0 {
        lemma_at_most_all(p, n - 1);
    }
}

/// What is above a key, and the places at it that stand before `t`, are together at most all.
proof fn lemma_apart(row: KeyedRow, u: int, t: int)
    requires
        0 <= t <= row.n,
    ensures
        0 <= count_of(those_from(row, u + 1), row.n),
        0 <= count_of(those_at(row, u), t),
        count_of(those_from(row, u + 1), row.n) + count_of(those_at(row, u), t) <= row.n,
{
    let either = |k: int| those_from(row, u + 1)(k) || those_at(row, u)(k);
    let ones = one_each_token();
    lemma_two_parts(either, those_from(row, u + 1), those_at(row, u), ones, row.n);
    lemma_at_most_all(either, row.n);
    lemma_at_most_all(those_from(row, u + 1), row.n);
    lemma_at_most_all(those_at(row, u), t);
    lemma_count_grows(those_at(row, u), t, row.n);
}

/// A longer row has no fewer.
proof fn lemma_count_grows(p: spec_fn(int) -> bool, t: int, n: int)
    requires
        0 <= t <= n,
    ensures
        count_of(p, t) <= count_of(p, n),
    decreases n,
{
    if n > t {
        lemma_count_grows(p, t, n - 1);
    }
}

/// Every sum and product that the lines make fits the type.
proof fn lemma_all_fits(row: KeyedRow, top: int, most: int, u: int, t: int)
    requires
        is_keyed(row, top),
        0 <= most && 0 <= t < row.n,
        forall|k: int| 0 <= k < row.n ==> #[trigger] (row.measure)(k) <= most,
    ensures
        ({
            let product = count_of(those_at(row, u), t) * (row.measure)(t);
            &&& 0 <= sum_from(row, u + 1) && 0 <= product
            &&& sum_from(row, u + 1) + product <= row.n * most
            &&& 0 <= sum_among(row.among, row.measure, row.n) <= row.n * most
        }),
{
    let (a, b) = (count_of(those_from(row, u + 1), row.n), count_of(those_at(row, u), t));
    let m = (row.measure)(t);
    assert forall|k: int| 0 <= k < row.n implies 0 <= #[trigger] (row.measure)(k) <= most by {
        reveal(is_keyed);
    }
    lemma_apart(row, u, t);
    lemma_sum_bounded(those_from(row, u + 1), row.measure, most, row.n);
    lemma_sum_bounded(row.among, row.measure, most, row.n);
    lemma_at_most_all(row.among, row.n);
    vstd::arithmetic::mul::lemma_mul_inequality(count_of(row.among, row.n), row.n, most);
    vstd::arithmetic::mul::lemma_mul_nonnegative(b, m);
    vstd::arithmetic::mul::lemma_mul_inequality(m, most, b);
    vstd::arithmetic::mul::lemma_mul_is_commutative(m, b);
    vstd::arithmetic::mul::lemma_mul_is_commutative(most, b);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(most, a, b);
    vstd::arithmetic::mul::lemma_mul_inequality(a + b, row.n, most);
}

/// One truth value or the other, and both.
proof fn lemma_truths_made(p: bool, q: bool)
    ensures
        two(BinaryOperation::Or, Element::Bool, truth(p), truth(q)) == truth(p || q),
        two(BinaryOperation::And, Element::Bool, truth(p), truth(q)) == truth(p && q),
{
    assert(0u64 | 0u64 == 0u64 && 1u64 | 0u64 == 1u64 && 0u64 | 1u64 == 1u64 && 1u64 | 1u64 == 1u64)
        by (bit_vector);
    assert(0u64 & 0u64 == 0u64 && 1u64 & 0u64 == 0u64 && 0u64 & 1u64 == 0u64 && 1u64 & 1u64 == 1u64)
        by (bit_vector);
    reveal(two);
    reveal(two_integers);
}

/// A sum and a product of integers that fit.
proof fn lemma_made_of_ints(e: Element, a: int, b: int)
    requires
        e is I32 || e is I64,
    ensures
        0 <= a + b <= range(e).1 ==> two(BinaryOperation::Add, e, HloNum::Int(a), HloNum::Int(b))
            == HloNum::Int(a + b),
        0 <= a * b <= range(e).1 ==> two(
            BinaryOperation::Multiply,
            e,
            HloNum::Int(a),
            HloNum::Int(b),
        ) == HloNum::Int(a * b),
{
    reveal(two);
    reveal(two_integers);
}

/// The masked measures and the zeros. A place that takes no part has 0 here, whatever its measure
/// is, and every later line reads these: so no product with a measure that is not known is made.
proof fn lemma_masked(
    of: FrontOperands,
    size: (u64, u64),
    bits: int,
    e: Element,
    f: FrontAt,
    k: int,
)
    requires
        is_cut(of, size, bits, e, f),
        0 <= k < size.1,
    ensures
        cell(masked_by(of, size, e)(f.a.w), f.a.c, f.a.r, k) == HloNum::Int((f.a.row.measure)(k)),
        cell(same_everywhere(0, long_of(e, size.0, size.1))(f.a.w), f.a.c, f.a.r, k) == HloNum::Int(
            0,
        ),
{
    let (w, c, r) = (f.a.w, f.a.c, f.a.r);
    reveal(is_cut);
    assert(cell(of.1(w), c, r, k) == truth((f.a.row.among)(k)));
    assert((f.a.row.among)(k) ==> cell(of.2(w), c, r, k) == HloNum::Int((f.a.row.measure)(k)));
    assert(!(f.a.row.among)(k) ==> (f.a.row.measure)(k) == 0);
    assert((same_everywhere(0, long_of(e, size.0, size.1))(w).at)(c, seq![r, k]) == HloNum::Int(0))
        by {
        reveal(number);
    }
    reveal(select);
}

/// **The search finds the row's edge.**
proof fn lemma_edge_found(
    of: FrontOperands,
    size: (u64, u64),
    bits: int,
    e: Element,
    f: FrontAt,
) -> (edge: int)
    requires
        is_cut(of, size, bits, e, f),
    ensures
        (edge_by(masked_by(of, size, e), of.0, of.3, size, bits, e)(f.a.w).at)(f.a.c, seq![f.a.r])
            == HloNum::Int(edge),
        is_edge(f.a.row, f.a.top, edge, f.a.limit),
{
    let a = f.a;
    let (w, c, r) = (a.w, a.c, a.r);
    let given = (masked_by(of, size, e), of.0, of.3);
    assert(is_searched(given, size, e, a)) by {
        assert forall|k: int| 0 <= k < size.1 implies #[trigger] cell(given.0(w), c, r, k)
            == HloNum::Int(
            if (a.row.among)(k) {
                (a.row.measure)(k)
            } else {
                0
            },
        ) by {
            lemma_masked(of, size, bits, e, f, k);
            reveal(is_cut);
            assert(!(a.row.among)(k) ==> (a.row.measure)(k) == 0);
        }
        reveal(is_cut);
        lemma_all_fits(a.row, a.top, f.most, 0, 0);
        reveal(is_searched);
    }
    let none = same_everywhere(0, short_of(Element::U32, size.0));
    let step = first_step(bits);
    assert((bits == 16 || bits == 32) && a.top == 16 * step && is_step(step)) by {
        reveal(is_cut);
    }
    assert((none(w).at)(c, seq![r]) == HloNum::Int(0)) by {
        reveal(number);
    }
    lemma_begins(a.row, a.top, a.limit);
    theorem_search_finds(given, size, e, a, none, 0, step)
}

/// What stands above the edge.
proof fn lemma_above(
    of: FrontOperands,
    size: (u64, u64),
    bits: int,
    e: Element,
    f: FrontAt,
    above: HloMeaning,
    edge: int,
)
    requires
        is_cut(of, size, bits, e, f),
        above(f.a.w).ty == long_of(Element::Bool, size.0, size.1),
        forall|k: int|
            0 <= k < size.1 ==> #[trigger] cell(above(f.a.w), f.a.c, f.a.r, k) == truth(
                (f.a.row.key)(k) > edge,
            ),
    ensures
        ({
            let to = long_of(e, size.0, size.1);
            let before = means::select(above, masked_by(of, size, e), same_everywhere(0, to), to);
            (means::reduce(Fold::Add, seq![1usize], before, short_of(e, size.0))(f.a.w).at)(
                f.a.c,
                seq![f.a.r],
            ) == HloNum::Int(sum_from(f.a.row, edge + 1))
        }),
{
    let a = f.a;
    let (w, c, r, row) = (a.w, a.c, a.r, a.row);
    let to = long_of(e, size.0, size.1);
    let before = means::select(above, masked_by(of, size, e), same_everywhere(0, to), to);
    let g = |k: int| cell(before(w), c, r, k);
    let p = those_from(row, edge + 1);
    let n = size.1 as int;
    assert(w.exact && row.n == n && n >= 1 && is_keyed(row, a.top) && (e is I32 || e is I64) && 0
        <= f.most && n * f.most <= range(e).1 && (forall|k: int|
        0 <= k < n ==> #[trigger] (row.measure)(k) <= f.most) && (forall|k: int|
        0 <= k < n && !(row.among)(k) ==> #[trigger] (row.measure)(k) == 0)) by {
        reveal(is_cut);
    }
    assert forall|k: int| 0 <= k < n implies 0 <= #[trigger] (row.measure)(k) by {
        reveal(is_keyed);
    }
    assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == HloNum::Int(
        if p(k) {
            (row.measure)(k)
        } else {
            0
        },
    ) by {
        lemma_masked(of, size, bits, e, f, k);
        assert(cell(above(w), c, r, k) == truth((row.key)(k) > edge));
        assert(!(row.among)(k) ==> (row.measure)(k) == 0);
        reveal(select);
    }
    lemma_all_fits(row, a.top, f.most, edge, 0);
    vstd::arithmetic::mul::lemma_mul_basics((row.measure)(0));
    lemma_folded_ints(e, g, p, row.measure, n);
    assert(before(w).ty == to) by {
        reveal(select);
    }
    lemma_row_folded(Fold::Add, before, short_of(e, size.0), size, w, (c, r));
}

// ---------------------------------------------------------------- One place through all the calls
/// The edge of each row, at each of its places.
spec fn edges_by(of: FrontOperands, size: (u64, u64), bits: int, e: Element) -> HloMeaning {
    let found = edge_by(masked_by(of, size, e), of.0, of.3, size, bits, e);
    means::broadcast(seq![0usize], found, long_of(Element::U32, size.0, size.1))
}

/// Which places have a key above the edge.
spec fn above_by(of: FrontOperands, size: (u64, u64), bits: int, e: Element) -> HloMeaning {
    means::compare(
        Order::Gt,
        of.0,
        edges_by(of, size, bits, e),
        long_of(Element::Bool, size.0, size.1),
    )
}

/// Which take part and have the edge's own key.
spec fn tied_by(of: FrontOperands, size: (u64, u64), bits: int, e: Element) -> HloMeaning {
    let on = long_of(Element::Bool, size.0, size.1);
    let at_edge = means::compare(Order::Eq, of.0, edges_by(of, size, bits, e), on);
    means::binary(BinaryOperation::And, of.1, at_edge, on)
}

/// What stands before a place at the edge.
spec fn before_by(of: FrontOperands, size: (u64, u64), bits: int, e: Element) -> HloMeaning {
    let to = long_of(e, size.0, size.1);
    let measure = masked_by(of, size, e);
    let sum = means::select(above_by(of, size, bits, e), measure, same_everywhere(0, to), to);
    let sum = means::reduce(Fold::Add, seq![1usize], sum, short_of(e, size.0));
    let earlier = means::convert(count_by(tied_by(of, size, bits, e), size), to);
    means::binary(
        BinaryOperation::Add,
        means::broadcast(seq![0usize], sum, to),
        means::binary(BinaryOperation::Multiply, earlier, measure, to),
        to,
    )
}

/// `u` is the number that the search found for the row.
spec fn is_found_edge(
    of: FrontOperands,
    size: (u64, u64),
    bits: int,
    e: Element,
    f: FrontAt,
    u: int,
) -> bool {
    let found = edge_by(masked_by(of, size, e), of.0, of.3, size, bits, e);
    (found(f.a.w).at)(f.a.c, seq![f.a.r]) == HloNum::Int(u)
}

/// Which places stand above the edge, and which at it.
proof fn lemma_beside_edge(
    of: FrontOperands,
    size: (u64, u64),
    bits: int,
    e: Element,
    f: FrontAt,
    (u, k): (int, int),
)
    requires
        is_cut(of, size, bits, e, f) && is_found_edge(of, size, bits, e, f, u),
        0 <= k < size.1,
    ensures
        ({
            let (w, c, r, row) = (f.a.w, f.a.c, f.a.r, f.a.row);
            &&& cell(above_by(of, size, bits, e)(w), c, r, k) == truth((row.key)(k) > u)
            &&& cell(tied_by(of, size, bits, e)(w), c, r, k) == truth(those_at(row, u)(k))
            &&& cell(of.1(w), c, r, k) == truth((row.among)(k))
        }),
{
    let (w, c, r, row) = (f.a.w, f.a.c, f.a.r, f.a.row);
    let on = long_of(Element::Bool, size.0, size.1);
    let edge = edges_by(of, size, bits, e);
    let at_edge = means::compare(Order::Eq, of.0, edge, on);
    let found = edge_by(masked_by(of, size, e), of.0, of.3, size, bits, e);
    assert(cell(edge(w), c, r, k) == HloNum::Int(u)) by {
        lemma_spread_line(found, long_of(Element::U32, size.0, size.1), w, (c, r, k));
    }
    assert(cell(of.0(w), c, r, k) == HloNum::Int((row.key)(k)) && cell(of.1(w), c, r, k) == truth(
        (row.among)(k),
    )) by {
        reveal(is_cut);
    }
    assert(cell(at_edge(w), c, r, k) == truth((row.key)(k) == u) && cell(
        above_by(of, size, bits, e)(w),
        c,
        r,
        k,
    ) == truth((row.key)(k) > u)) by {
        reveal(compared);
    }
    lemma_truths_made((row.among)(k), (row.key)(k) == u);
}

/// A count of at most 2^20 comes back as itself from the numbers that it was made in.
proof fn lemma_count_converted(e: Element, n: int)
    requires
        e is I32 || e is I64,
        0 <= n <= 0x10_0000,
    ensures
        converted(HloNum::Real(n as real), e) == HloNum::Int(n),
{
    reveal(converted);
    assert((n as real).floor() == n);
    assert(range(e).0 <= n <= range(e).1);
}

/// How many stand at the edge before place `t`, as the lines have it: an integer of the type.
proof fn lemma_earlier_at_edge(
    of: FrontOperands,
    size: (u64, u64),
    bits: int,
    e: Element,
    f: FrontAt,
    (u, t): (int, int),
)
    requires
        is_cut(of, size, bits, e, f) && is_found_edge(of, size, bits, e, f, u),
        0 <= t < size.1,
    ensures
        ({
            let to = long_of(e, size.0, size.1);
            let earlier = means::convert(count_by(tied_by(of, size, bits, e), size), to);
            cell(earlier(f.a.w), f.a.c, f.a.r, t) == HloNum::Int(count_of(those_at(f.a.row, u), t))
        }),
{
    let (w, c, r, row) = (f.a.w, f.a.c, f.a.r, f.a.row);
    let tied = tied_by(of, size, bits, e);
    assert(w.exact && 1 <= size.1 <= 0x10_0000 && 0 <= r < size.0 && (e is I32 || e is I64)) by {
        reveal(is_cut);
    }
    assert forall|k: int| 0 <= k < size.1 implies #[trigger] cell(tied(w), c, r, k) == truth(
        those_at(row, u)(k),
    ) by {
        lemma_beside_edge(of, size, bits, e, f, (u, k));
    }
    theorem_counts(tied, size, w, (c, r), those_at(row, u), t);
    // What is counted is at most 2^20.
    let (to, many) = (long_of(e, size.0, size.1), count_of(those_at(row, u), t));
    let counted = count_by(tied, size);
    let (x, y) = (cell(counted(w), c, r, t), cell(means::convert(counted, to)(w), c, r, t));
    assert(x == HloNum::Real(many as real));
    assert(y == converted(x, e));
    lemma_count_converted(e, many);
}

/// What stands before place `t`, if it is one at the edge.
proof fn lemma_stands_before(
    of: FrontOperands,
    size: (u64, u64),
    bits: int,
    e: Element,
    f: FrontAt,
    (u, t): (int, int),
)
    requires
        is_cut(of, size, bits, e, f) && is_found_edge(of, size, bits, e, f, u),
        0 <= t < size.1,
    ensures
        cell(before_by(of, size, bits, e)(f.a.w), f.a.c, f.a.r, t) == HloNum::Int(
            sum_from(f.a.row, u + 1) + count_of(those_at(f.a.row, u), t) * (f.a.row.measure)(t),
        ),
{
    let (w, c, r, row, n) = (f.a.w, f.a.c, f.a.r, f.a.row, size.1 as int);
    let (to, above) = (long_of(e, size.0, size.1), above_by(of, size, bits, e));
    let (measure, many) = (masked_by(of, size, e), count_of(those_at(row, u), t));
    let sum = means::select(above, measure, same_everywhere(0, to), to);
    let sum = means::reduce(Fold::Add, seq![1usize], sum, short_of(e, size.0));
    let earlier = means::convert(count_by(tied_by(of, size, bits, e), size), to);
    let of_equals = means::binary(BinaryOperation::Multiply, earlier, measure, to);
    assert(w.exact && row.n == n && is_keyed(row, f.a.top) && (e is I32 || e is I64) && 0 <= f.most
        && n * f.most <= range(e).1 && (forall|k: int|
        0 <= k < n ==> #[trigger] (row.measure)(k) <= f.most)) by {
        reveal(is_cut);
    }
    assert forall|k: int| 0 <= k < n implies #[trigger] cell(above(w), c, r, k) == truth(
        (row.key)(k) > u,
    ) by {
        lemma_beside_edge(of, size, bits, e, f, (u, k));
    }
    lemma_above(of, size, bits, e, f, above, u);
    // Both products are below 2^31 at least.
    lemma_all_fits(row, f.a.top, f.most, u, t);
    lemma_earlier_at_edge(of, size, bits, e, f, (u, t));
    lemma_masked(of, size, bits, e, f, t);
    lemma_made_of_ints(e, many, (row.measure)(t));
    assert(cell(of_equals(w), c, r, t) == HloNum::Int(many * (row.measure)(t)));
    lemma_spread_line(sum, to, w, (c, r, t));
    lemma_made_of_ints(e, sum_from(row, u + 1), many * (row.measure)(t));
}

/// **One place of the row.**
proof fn lemma_one_place(
    of: FrontOperands,
    size: (u64, u64),
    bits: int,
    e: Element,
    f: FrontAt,
    t: int,
)
    requires
        is_cut(of, size, bits, e, f),
        0 <= t < size.1,
    ensures
        cell(front_by(of, size, bits, e)(f.a.w), f.a.c, f.a.r, t) == truth(
            (f.a.row.among)(t) && sum_among(those_ahead(f.a.row, t), f.a.row.measure, f.a.row.n)
                < f.a.limit,
        ),
{
    let a = f.a;
    let (w, c, r, row) = (a.w, a.c, a.r, a.row);
    let (to, on) = (long_of(e, size.0, size.1), long_of(Element::Bool, size.0, size.1));
    let (above, tied) = (above_by(of, size, bits, e), tied_by(of, size, bits, e));
    let limits = means::broadcast(seq![0usize], of.3, to);
    let has_room = means::compare(Order::Lt, before_by(of, size, bits, e), limits, on);
    let u = lemma_edge_found(of, size, bits, e, f);
    assert(w.exact && row.n == size.1 && is_keyed(row, a.top) && (of.3(w).at)(c, seq![r])
        == HloNum::Int(a.limit)) by {
        reveal(is_cut);
    }
    lemma_beside_edge(of, size, bits, e, f, (u, t));
    lemma_stands_before(of, size, bits, e, f, (u, t));
    lemma_spread_line(of.3, to, w, (c, r, t));
    let stands = sum_from(row, u + 1) + count_of(those_at(row, u), t) * (row.measure)(t);
    assert(cell(has_room(w), c, r, t) == truth(stands < a.limit)) by {
        reveal(compared);
    }
    let (p, k) = ((row.among)(t), (row.key)(t));
    assert(cell(above(w), c, r, t) == truth(k > u) && cell(of.1(w), c, r, t) == truth(p));
    assert(cell(tied(w), c, r, t) == truth(p && k == u));
    lemma_truths_made(p, k > u);
    lemma_truths_made(p && k == u, stands < a.limit);
    lemma_truths_made(p && k > u, p && k == u && stands < a.limit);
    if p {
        theorem_edge_cuts(row, a.top, u, a.limit, t);
    }
}

/// Two lists of keys stand in one order.
#[verifier::opaque]
pub(crate) open spec fn stand_alike(keys: Seq<HloNum>, others: Seq<HloNum>) -> bool {
    &&& keys.len() == others.len()
    &&& forall|j: int, k: int|
        0 <= j < keys.len() && 0 <= k < keys.len() ==> #[trigger] compared_keys(
            Order::Eq,
            keys[j],
            keys[k],
        ) == compared_keys(Order::Eq, others[j], others[k]) && compared_keys(
            Order::Gt,
            keys[j],
            keys[k],
        ) == compared_keys(Order::Gt, others[j], others[k])
}

/// The sums before a place are then the same.
proof fn lemma_alike_sums(
    keys: Seq<HloNum>,
    others: Seq<HloNum>,
    among: Seq<HloNum>,
    ms: Seq<HloNum>,
    k: int,
    n: int,
)
    requires
        stand_alike(keys, others),
        0 <= k < keys.len() && n <= keys.len(),
    ensures
        sum_ahead(keys, among, ms, k, n) == sum_ahead(others, among, ms, k, n),
    decreases n,
{
    reveal_with_fuel(sum_ahead, 2);
    if n > 0 {
        lemma_alike_sums(keys, others, among, ms, k, n - 1);
        reveal(stand_alike);
        assert(compared_keys(Order::Eq, keys[n - 1], keys[k]) == compared_keys(
            Order::Eq,
            others[n - 1],
            others[k],
        ));
        assert(ahead(keys, n - 1, k) == ahead(others, n - 1, k));
    }
}

/// **The order of the keys is all that a front takes of them.** So keys that stand in the order of
/// numbers (`HloNum::Ranked`) cut a row as the integers do that stand in the same order, which are
/// what the lines of a key make (`proofs::rank_lines`).
pub(crate) proof fn lemma_order_is_enough(
    bits: int,
    e: Element,
    keys: (Seq<HloNum>, Seq<HloNum>),
    among: Seq<HloNum>,
    ms: Seq<HloNum>,
    limit: HloNum,
    k: int,
)
    requires
        stand_alike(keys.0, keys.1),
        forall|j: int| 0 <= j < keys.0.len() ==> is_key(bits, #[trigger] keys.0[j]),
        forall|j: int| 0 <= j < keys.1.len() ==> is_key(bits, #[trigger] keys.1[j]),
        0 <= k < keys.0.len(),
    ensures
        in_front_at(bits, e, (keys.0, among, ms), limit, k) == in_front_at(
            bits,
            e,
            (keys.1, among, ms),
            limit,
            k,
        ),
{
    lemma_alike_sums(keys.0, keys.1, among, ms, k, keys.0.len() as int);
    assert(keys.0.len() == keys.1.len()) by {
        reveal(stand_alike);
    }
    assert(comparable(keys.0) == comparable(keys.1) && one_measure_a_key(keys.0, among, ms)
        == one_measure_a_key(keys.1, among, ms)) by {
        lemma_alike_comparable(keys.0, keys.1, among, ms);
        lemma_alike_back(keys.0, keys.1);
        lemma_alike_comparable(keys.1, keys.0, among, ms);
    }
    reveal(has_front);
    reveal(in_front_at);
}

/// What stands alike does so both ways.
proof fn lemma_alike_back(keys: Seq<HloNum>, others: Seq<HloNum>)
    requires
        stand_alike(keys, others),
    ensures
        stand_alike(others, keys),
{
    reveal(stand_alike);
    assert forall|j: int, k: int|
        0 <= j < others.len() && 0 <= k < others.len() implies #[trigger] compared_keys(
        Order::Eq,
        others[j],
        others[k],
    ) == compared_keys(Order::Eq, keys[j], keys[k]) && compared_keys(
        Order::Gt,
        others[j],
        others[k],
    ) == compared_keys(Order::Gt, keys[j], keys[k]) by {
        assert(compared_keys(Order::Eq, keys[j], keys[k]) == compared_keys(
            Order::Eq,
            others[j],
            others[k],
        ));
    }
}

/// What is asked of the one list is so of the other.
proof fn lemma_alike_comparable(
    keys: Seq<HloNum>,
    others: Seq<HloNum>,
    among: Seq<HloNum>,
    ms: Seq<HloNum>,
)
    requires
        stand_alike(keys, others),
    ensures
        comparable(keys) ==> comparable(others),
        one_measure_a_key(keys, among, ms) ==> one_measure_a_key(others, among, ms),
{
    reveal(comparable);
    reveal(one_measure_a_key);
    assert forall|j: int, k: int|
        0 <= j < keys.len() && 0 <= k < keys.len() implies #[trigger] compared_keys(
        Order::Eq,
        others[j],
        others[k],
    ) == compared_keys(Order::Eq, keys[j], keys[k]) by {
        reveal(stand_alike);
        assert(compared_keys(Order::Eq, keys[j], keys[k]) == compared_keys(
            Order::Eq,
            others[j],
            others[k],
        ));
    }
    assert(keys.len() == others.len()) by {
        reveal(stand_alike);
    }
}

/// **The printed lines of every front do what its meaning says.**
pub(crate) proof fn theorem_front_lines()
    ensures
        front_lines_are_right(),
{
    assert forall|size: (u64, u64), bits: int, e: Element|
        1 <= size.1 <= 0x10_0000 && (bits == 16 || bits == 32) && (e is I32
            || e is I64) implies #[trigger] lines_do_front(size, bits, e) by {
        reveal(lines_do_front);
        assert forall|of: FrontOperands, w: RunStart, c: int, r: int, t: int|
            #![trigger cell(front_by(of, size, bits, e)(w), c, r, t)]
            has_integer_keys(of, size, bits, e, w, (c, r)) && 0 <= t < size.1 implies ({
            let said = cell(
                means::front(bits, of, long_of(Element::Bool, size.0, size.1))(w),
                c,
                r,
                t,
            );
            said is Int ==> cell(front_by(of, size, bits, e)(w), c, r, t) == said
        }) by {
            let said = cell(
                means::front(bits, of, long_of(Element::Bool, size.0, size.1))(w),
                c,
                r,
                t,
            );
            if said is Int {
                let f = lemma_known_row(of, size, bits, e, w, (c, r, t));
                lemma_one_place(of, size, bits, e, f, t);
            }
        }
    }
}

} // verus!
