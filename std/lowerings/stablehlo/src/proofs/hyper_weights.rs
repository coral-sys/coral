//! `coral/hyper-weights`: the weights of the copies and the matrix that mixes the old ones. The
//! matrix is a softmax of each of its rows, plus an epsilon, and then balanced: its numbers divided
//! by the sums of their columns, and in each round more by those of their rows and of their columns
//! again. **No sum is 0**, since every number of it is positive all the way (`is_matrix`), so each
//! division is one of the real numbers.
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Fold, Number, Ty, UnaryOperation};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    means::{self, all_in},
    num::*,
    ops::*,
    RunStart,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    elements::*,
    experts::{
        places::lemma_last_of_three,
        weights::{lemma_cancel, lemma_powers, powers},
    },
    gated::is_sigmoid,
    greedy::{lemma_folded_largest, lemma_folded_same},
    hyper::*,
    hyper_levels::*,
    indices::lemma_folded_sum,
    moves::copies_shape,
    norm::{lemma_one_place, lines_of, rows_of, OneLine},
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::{lemma_digits, lemma_index_digits, lemma_row, lemma_split_digits, row},
    linalg::{lemma_xcol, xcol},
    sum::{lemma_sum, lemma_sum_range_ext, lemma_sum_range_pos, sum, sum_range},
    vector::{lemma_quotient_pos, softmax, softmax_den},
};
#[cfg(verus_keep_ghost)]
use coral_op_hyper_connections::mixing::{
    balanced, by_columns, by_rows, mix_input, mix_level, mix_start, sigmoid, HyperWeights,
};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::ShapedOp;
#[cfg(verus_keep_ghost)]
use coral_real_axioms::{axiom_exp_pos, exp};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The balancing
/// **Item `i` has the matrix `t`**, row by row, and each of its numbers is positive.
pub(crate) open spec fn is_matrix(v: HloValue, c: int, i: int, k: nat, t: Tensor) -> bool {
    &&& t.len() == k * k
    &&& forall|p: int, q: int|
        0 <= p < k && 0 <= q < k ==> #[trigger] entry(v, c, i, p, q) == HloNum::Real(t[p * k + q])
            && t[p * k + q] > 0real
}

/// A matrix for each of `rows` items.
pub ghost struct MatrixSizes {
    /// The rows, one an item.
    pub rows: u64,
    /// The copies: the rows and the columns of a matrix.
    pub copies: u64,
    /// The epsilon's numerator.
    pub over: i64,
    /// The epsilon's denominator.
    pub under: u64,
}

impl MatrixSizes {
    /// The matrices.
    pub(crate) open spec fn cube(self) -> Ty {
        Ty { element: Element::F32, shape: copies_shape(self.rows, self.copies, self.copies) }
    }

    /// One number for each row or column of a matrix.
    pub(crate) open spec fn sums(self) -> Ty {
        lines_of(self.rows, self.copies)
    }

    /// The matrices as one row an item.
    pub(crate) open spec fn flat(self) -> Ty {
        Ty { element: Element::F32, shape: rows_of(self.rows, self.copies, self.copies) }
    }

    /// The lengths of the matrices.
    pub(crate) open spec fn lengths(self) -> (u64, u64, u64) {
        (self.rows, self.copies, self.copies)
    }

    /// The epsilon.
    pub(crate) open spec fn epsilon(self) -> real {
        self.over as real / self.under as real
    }

    /// They are ones that the lowering takes.
    pub(crate) open spec fn fit(self) -> bool {
        self.copies >= 1 && self.copies * self.copies <= u64::MAX && self.over > 0 && self.under > 0
    }
}

/// The sums, each plus the epsilon.
pub(crate) open spec fn divisors(sums: HloMeaning, z: MatrixSizes) -> HloMeaning {
    means::binary(
        BinaryOperation::Add,
        sums,
        means::constant(Number::Ratio(z.over, z.under), z.sums()),
        z.sums(),
    )
}

/// Each number over the sum of its column and the epsilon.
pub(crate) open spec fn over_columns(a: HloMeaning, z: MatrixSizes) -> HloMeaning {
    let sums = means::reduce(Fold::Add, seq![1usize], a, z.sums());
    means::binary(BinaryOperation::Divide, a, in_lines(divisors(sums, z), z.cube()), z.cube())
}

/// Each number over the sum of its row and the epsilon.
pub(crate) open spec fn over_rows(a: HloMeaning, z: MatrixSizes) -> HloMeaning {
    let sums = means::reduce(Fold::Add, seq![2usize], a, z.sums());
    means::binary(BinaryOperation::Divide, a, for_lines(divisors(sums, z), z.cube()), z.cube())
}

/// The sum of positive numbers is positive.
proof fn lemma_sum_positive(t: Tensor, f: spec_fn(int) -> real)
    requires
        t.len() >= 1,
        forall|j: int| 0 <= j < t.len() ==> #[trigger] f(j) == t[j] && t[j] > 0real,
    ensures
        sum(t) == sum_range(f, 0, t.len() as int),
        sum(t) > 0real,
{
    let g = |j: int| t[j];
    lemma_sum(t);
    assert forall|j: int| 0 <= j < t.len() implies #[trigger] f(j) == g(j) by {}
    lemma_sum_range_ext(f, g, 0, t.len() as int);
    assert(f(0) > 0real);
    lemma_sum_range_pos(f, 0, t.len() as int, 0);
}

/// A number over a sum and the epsilon, where the sum is known and positive.
proof fn lemma_over_sum(
    (a, sums, wide): (HloMeaning, HloMeaning, HloMeaning),
    z: MatrixSizes,
    at: CubePlace,
    line: int,
    (n, s): (real, real),
)
    requires
        z.fit() && at.w.exact && s > 0real && n > 0real,
        at.of(a) == HloNum::Real(n),
        cell(sums(at.w), at.c, at.i, line) == HloNum::Real(s),
        at.of(wide) == cell(divisors(sums, z)(at.w), at.c, at.i, line),
    ensures
        at.of(means::binary(BinaryOperation::Divide, a, wide, z.cube())) == HloNum::Real(
            n / (s + z.epsilon()),
        ),
        n / (s + z.epsilon()) > 0real,
{
    lemma_quotient_pos(z.over as real, z.under as real);
    lemma_quotient_pos(n, s + z.epsilon());
    reveal(number);
    reveal(two);
    reveal(two_reals);
}

/// **By columns**: the operator's half of a balancing, and it leaves the numbers positive.
pub(crate) proof fn lemma_over_columns(
    a: HloMeaning,
    z: MatrixSizes,
    w: RunStart,
    (c, i): (int, int),
    t: Tensor,
)
    requires
        z.fit() && w.exact && 0 <= i < z.rows,
        a(w).ty == z.cube() && is_matrix(a(w), c, i, z.copies as nat, t),
    ensures
        is_matrix(
            over_columns(a, z)(w),
            c,
            i,
            z.copies as nat,
            by_columns(t, z.copies as nat, z.epsilon()),
        ),
{
    let k = z.copies as nat;
    let made = by_columns(t, k, z.epsilon());
    let sums = means::reduce(Fold::Add, seq![1usize], a, z.sums());
    let wide = in_lines(divisors(sums, z), z.cube());
    assert forall|p: int, q: int| 0 <= p < k && 0 <= q < k implies #[trigger] entry(
        over_columns(a, z)(w),
        c,
        i,
        p,
        q,
    ) == HloNum::Real(made[p * k + q]) && made[p * k + q] > 0real by {
        let at = CubePlace { w, c, i, p, q };
        let column = xcol(t, k, k, q as nat);
        let f = |j: int| t[j * k + q];
        lemma_xcol(t, k, k, q as nat);
        assert forall|j: int| 0 <= j < k implies #[trigger] entry(a(w), c, i, j, q) == HloNum::Real(
            f(j),
        ) by {}
        lemma_sum_of_lines(a, z.sums(), z.lengths(), at, f);
        assert forall|j: int| 0 <= j < column.len() implies #[trigger] f(j) == column[j]
            && column[j] > 0real by {
            assert(column[j as nat as int] == t[(j as nat * k + q as nat) as int]);
            assert(entry(a(w), c, i, j, q) == HloNum::Real(t[j * k + q]) && t[j * k + q] > 0real);
        }
        lemma_sum_positive(column, f);
        lemma_spread_out(divisors(sums, z), z.cube(), at);
        assert(entry(a(w), c, i, p, q) == HloNum::Real(t[p * k + q]) && t[p * k + q] > 0real);
        lemma_over_sum((a, sums, wide), z, at, q, (t[p * k + q], sum(column)));
        lemma_digits(p as nat, k, q as nat, k);
        lemma_split_digits(p as nat, q as nat, k);
        assert((p * k + q) % (k as int) == q);
    }
}

/// **By rows**: the other half.
pub(crate) proof fn lemma_over_rows(
    a: HloMeaning,
    z: MatrixSizes,
    w: RunStart,
    (c, i): (int, int),
    t: Tensor,
)
    requires
        z.fit() && w.exact && 0 <= i < z.rows,
        a(w).ty == z.cube() && is_matrix(a(w), c, i, z.copies as nat, t),
    ensures
        is_matrix(
            over_rows(a, z)(w),
            c,
            i,
            z.copies as nat,
            by_rows(t, z.copies as nat, z.epsilon()),
        ),
{
    let k = z.copies as nat;
    let made = by_rows(t, k, z.epsilon());
    let sums = means::reduce(Fold::Add, seq![2usize], a, z.sums());
    let wide = for_lines(divisors(sums, z), z.cube());
    assert forall|p: int, q: int| 0 <= p < k && 0 <= q < k implies #[trigger] entry(
        over_rows(a, z)(w),
        c,
        i,
        p,
        q,
    ) == HloNum::Real(made[p * k + q]) && made[p * k + q] > 0real by {
        let at = CubePlace { w, c, i, p, q };
        let line = row(t, k, p as nat);
        let f = |j: int| t[p * k + j];
        lemma_row(t, k, k, p as nat);
        assert forall|j: int| 0 <= j < k implies #[trigger] entry(a(w), c, i, p, j) == HloNum::Real(
            f(j),
        ) by {}
        lemma_sum_of_line(a, z.sums(), z.lengths(), at, f);
        assert forall|j: int| 0 <= j < line.len() implies #[trigger] f(j) == line[j] && line[j]
            > 0real by {
            assert(line[j] == t[p as nat * k + j]);
            assert(entry(a(w), c, i, p, j) == HloNum::Real(t[p * k + j]) && t[p * k + j] > 0real);
        }
        lemma_sum_positive(line, f);
        lemma_spread_out(divisors(sums, z), z.cube(), at);
        assert(entry(a(w), c, i, p, q) == HloNum::Real(t[p * k + q]) && t[p * k + q] > 0real);
        lemma_over_sum((a, sums, wide), z, at, p, (t[p * k + q], sum(line)));
        lemma_digits(p as nat, k, q as nat, k);
        lemma_split_digits(p as nat, q as nat, k);
        assert((p * k + q) / (k as int) == p);
    }
}

/// **`a` is `start` after `n` rounds**, for each item that has a matrix there.
#[verifier::opaque]
pub(crate) open spec fn balances(a: HloMeaning, start: HloMeaning, z: MatrixSizes, n: nat) -> bool {
    forall|w: RunStart, c: int, i: int, t: Tensor|
        w.exact && 0 <= i < z.rows && #[trigger] is_matrix(start(w), c, i, z.copies as nat, t)
            ==> is_matrix(a(w), c, i, z.copies as nat, balanced(t, z.copies as nat, z.epsilon(), n))
}

/// Before any round it is itself.
pub(crate) proof fn lemma_no_round(start: HloMeaning, z: MatrixSizes)
    ensures
        balances(start, start, z, 0),
{
    reveal(balances);
}

/// A barrier gives the matrices on as they are.
pub(crate) proof fn lemma_behind_a_barrier(a: HloMeaning, start: HloMeaning, z: MatrixSizes, n: nat)
    requires
        balances(a, start, z, n),
    ensures
        balances(means::barrier(a, z.cube()), start, z, n),
{
    let same = means::barrier(a, z.cube());
    reveal(balances);
    assert forall|w: RunStart, c: int, i: int, t: Tensor|
        w.exact && 0 <= i < z.rows && #[trigger] is_matrix(
            start(w),
            c,
            i,
            z.copies as nat,
            t,
        ) implies is_matrix(
        same(w),
        c,
        i,
        z.copies as nat,
        balanced(t, z.copies as nat, z.epsilon(), n),
    ) by {
        assert forall|p: int, q: int| #[trigger]
            entry(same(w), c, i, p, q) == entry(a(w), c, i, p, q) by {}
    }
}

/// **One round more**: by rows, then by columns.
pub(crate) proof fn lemma_round(a: HloMeaning, start: HloMeaning, z: MatrixSizes, n: nat)
    requires
        z.fit() && typed_as(a, z.cube()) && balances(a, start, z, n),
    ensures
        balances(over_columns(over_rows(a, z), z), start, z, n + 1),
{
    let (half, k) = (over_rows(a, z), z.copies as nat);
    let next = over_columns(half, z);
    reveal(balances);
    reveal(typed_as);
    assert forall|w: RunStart, c: int, i: int, t: Tensor|
        w.exact && 0 <= i < z.rows && #[trigger] is_matrix(start(w), c, i, k, t) implies is_matrix(
        next(w),
        c,
        i,
        k,
        balanced(t, k, z.epsilon(), n + 1),
    ) by {
        let before = balanced(t, k, z.epsilon(), n);
        assert(is_matrix(a(w), c, i, k, before));
        lemma_over_rows(a, z, w, (c, i), before);
        assert(half(w).ty == z.cube());
        lemma_over_columns(half, z, w, (c, i), by_rows(before, k, z.epsilon()));
        assert((n + 1 - 1) as nat == n);
    }
}

// ---------------------------------------------------------------- The matrix before it
/// The exponentials of `x`, each less its row's largest number.
pub(crate) open spec fn less_largest(x: HloMeaning, z: MatrixSizes) -> HloMeaning {
    let most = means::reduce(Fold::Maximum, seq![2usize], x, z.sums());
    means::unary(
        UnaryOperation::Exponential,
        means::binary(BinaryOperation::Subtract, x, for_lines(most, z.cube()), z.cube()),
        z.cube(),
    )
}

/// The softmax of each row of the matrices `x`.
pub(crate) open spec fn row_shares(x: HloMeaning, z: MatrixSizes) -> HloMeaning {
    let parts = less_largest(x, z);
    let whole = means::reduce(Fold::Add, seq![2usize], parts, z.sums());
    means::binary(BinaryOperation::Divide, parts, for_lines(whole, z.cube()), z.cube())
}

/// The largest number of row `at.p` of an item's matrix.
proof fn lemma_largest(x: HloMeaning, z: MatrixSizes, at: CubePlace, l: Tensor) -> (m: real)
    requires
        z.fit() && at.w.exact && x(at.w).ty == z.cube() && l.len() == z.copies,
        forall|k: int|
            0 <= k < z.copies ==> #[trigger] entry(x(at.w), at.c, at.i, at.p, k) == HloNum::Real(
                l[k],
            ),
    ensures
        cell(means::reduce(Fold::Maximum, seq![2usize], x, z.sums())(at.w), at.c, at.i, at.p)
            == HloNum::Real(m),
{
    let g = |k: int| entry(x(at.w), at.c, at.i, at.p, k);
    lemma_line_folded(Fold::Maximum, x, z.sums(), z.lengths(), at, g);
    let t = lemma_folded_largest(Element::F32, g, l, z.copies as int);
    l[t]
}

/// **Number `at.q` of the softmax of a row**, `l`, and it is positive.
pub(crate) proof fn lemma_row_shares(x: HloMeaning, z: MatrixSizes, at: CubePlace, l: Tensor)
    requires
        z.fit() && at.is_in(z.lengths()) && x(at.w).ty == z.cube() && l.len() == z.copies,
        forall|k: int|
            0 <= k < z.copies ==> #[trigger] entry(x(at.w), at.c, at.i, at.p, k) == HloNum::Real(
                l[k],
            ),
    ensures
        at.of(row_shares(x, z)) == HloNum::Real(softmax(l)[at.q]),
        softmax(l)[at.q] > 0real,
{
    let (w, c, i, p) = (at.w, at.c, at.i, at.p);
    let m = lemma_largest(x, z, at, l);
    let most = means::reduce(Fold::Maximum, seq![2usize], x, z.sums());
    let parts = less_largest(x, z);
    let whole = means::reduce(Fold::Add, seq![2usize], parts, z.sums());
    let f = powers(l, m);
    assert forall|k: int| 0 <= k < z.copies implies #[trigger] entry(parts(w), c, i, p, k)
        == HloNum::Real(f(k)) by {
        lemma_spread_out(most, z.cube(), CubePlace { q: k, ..at });
        assert(entry(x(w), c, i, p, k) == HloNum::Real(l[k]));
        reveal(two);
        reveal(two_reals);
        reveal(one);
    }
    lemma_sum_of_line(parts, z.sums(), z.lengths(), at, f);
    lemma_spread_out(whole, z.cube(), at);
    lemma_powers(l, m);
    let (u, a, d) = (exp(-m), exp(l[at.q]), softmax_den(l));
    lemma_cancel(u, a, d);
    axiom_exp_pos(l[at.q]);
    lemma_quotient_pos(a, d);
    assert(entry(parts(w), c, i, p, at.q) == HloNum::Real(f(at.q)));
    assert(f(at.q) == u * a);
    reveal(two);
    reveal(two_reals);
}

/// The matrix before it is balanced: the softmax of each row plus the epsilon.
pub(crate) open spec fn begun(x: HloMeaning, z: MatrixSizes) -> HloMeaning {
    means::binary(
        BinaryOperation::Add,
        row_shares(x, z),
        means::constant(Number::Ratio(z.over, z.under), z.cube()),
        z.cube(),
    )
}

/// **It is the operator's**, where `level` has the operator's numbers of the matrix.
proof fn lemma_begun(
    level: HloMeaning,
    z: MatrixSizes,
    at: OneLine,
    words: Seq<nat>,
    ins: Seq<Seq<Tensor>>,
)
    requires
        z.fit() && at.w.exact && 0 <= at.a < z.rows && words[0] == z.copies,
        level(at.w).ty == z.flat(),
        forall|e: int|
            0 <= e < z.copies * z.copies ==> #[trigger] cell(level(at.w), at.c, at.a, e)
                == HloNum::Real(mix_level(words, ins, 2 * z.copies + e)),
    ensures
        is_matrix(
            begun(means::reshape(level, z.cube()), z)(at.w),
            at.c,
            at.a,
            z.copies as nat,
            mix_start(words, ins, z.epsilon()),
        ),
{
    let k = z.copies as nat;
    let (w, c, i) = (at.w, at.c, at.a);
    let x = means::reshape(level, z.cube());
    let start = mix_start(words, ins, z.epsilon());
    assert forall|p: int, q: int| 0 <= p < k && 0 <= q < k implies #[trigger] entry(
        begun(x, z)(w),
        c,
        i,
        p,
        q,
    ) == HloNum::Real(start[p * k + q]) && start[p * k + q] > 0real by {
        let l = Seq::new(k, |j: int| mix_level(words, ins, 2 * k + p * k + j));
        let here = CubePlace { w, c, i, p, q };
        assert forall|j: int| 0 <= j < k implies #[trigger] entry(x(w), c, i, p, j) == HloNum::Real(
            l[j],
        ) by {
            lemma_as_lines(level, z.cube(), z.lengths(), CubePlace { q: j, ..here });
            assert(cell(level(w), c, i, p * k + j) == HloNum::Real(
                mix_level(words, ins, 2 * z.copies + (p * k + j)),
            ));
        }
        lemma_row_shares(x, z, here, l);
        lemma_digits(p as nat, k, q as nat, k);
        lemma_split_digits(p as nat, q as nat, k);
        let e = p * k + q;
        assert(e / (k as int) == p && e % (k as int) == q);
        assert(Seq::new(words[0], |j: int| mix_level(words, ins, 2 * k + e / (k as int) * k + j))
            =~= l);
        lemma_quotient_pos(z.over as real, z.under as real);
        reveal(number);
        reveal(two);
        reveal(two_reals);
    }
}

// ---------------------------------------------------------------- The three parts
/// Three values of these widths one behind the other.
proof fn lemma_three_parts(parts: Seq<HloValue>, (k, n): (int, int), c: int, i: int, e: int)
    requires
        parts.len() == 3 && 0 <= e < 2 * k + n,
        parts[0].ty.shape.len() == 2 && parts[0].ty.shape[1] == k,
        parts[1].ty.shape.len() == 2 && parts[1].ty.shape[1] == k,
        parts[2].ty.shape.len() == 2 && parts[2].ty.shape[1] == n,
    ensures
        behind(parts, 1, c, seq![i, e]) == if e < k {
            cell(parts[0], c, i, e)
        } else if e < 2 * k {
            cell(parts[1], c, i, e - k)
        } else {
            cell(parts[2], c, i, e - 2 * k)
        },
{
    reveal_with_fuel(behind, 4);
    let at = seq![i, e];
    let next = at.update(1, e - k);
    assert(next =~= seq![i, e - k]);
    assert(next.update(1, e - k - k) =~= seq![i, e - 2 * k]);
    assert(parts.drop_first()[0] == parts[1]);
    assert(parts.drop_first().drop_first()[0] == parts[2]);
}

/// The values of the lowering that its proof speaks of, behind what it read, in their order.
pub ghost struct WeightValues {
    /// The sigmoids of the first two parts' numbers.
    pub opens: (HloMeaning, HloMeaning),
    /// The matrices after the last round.
    pub balanced: HloMeaning,
    /// The result.
    pub out: HloMeaning,
}

/// Twice each of the sigmoids.
pub(crate) open spec fn twice(open: HloMeaning, to: Ty) -> HloMeaning {
    means::binary(BinaryOperation::Multiply, means::constant(Number::Int(2), to), open, to)
}

/// Both kinds of weights and the matrices as rows, one behind the other.
pub(crate) open spec fn joined_parts(
    (first, second, matrix): (HloMeaning, HloMeaning, HloMeaning),
    (rows, copies): (u64, u64),
    many: u64,
) -> HloMeaning {
    let flat = Ty { element: Element::F32, shape: rows_of(rows, copies, copies) };
    means::concatenate(1, seq![first, second, means::reshape(matrix, flat)], lines_of(rows, many))
}

impl WeightValues {
    /// The three parts as rows, one behind the other.
    pub(crate) open spec fn joined(self, z: MatrixSizes, many: u64) -> HloMeaning {
        joined_parts(
            (
                opened(self.opens.0, (z.over, z.under), z.sums()),
                twice(self.opens.1, z.sums()),
                self.balanced,
            ),
            (z.rows, z.copies),
            many,
        )
    }

    /// How each value comes from what was read, `v`, and from those before it.
    pub(crate) open spec fn come_so(
        self,
        v: (HloMeaning, HloMeaning, HloMeaning),
        z: MatrixSizes,
        many: u64,
        more: nat,
        to: Ty,
    ) -> bool {
        let k = z.copies;
        let square = (k * k) as u64;
        let level = level_of(v, z.rows, (2, (2 * k) as u64, square));
        let first = begun(means::reshape(level, z.cube()), z);
        &&& z.fit() && many == (2 + k) * k
        &&& is_sigmoid(self.opens.0, level_of(v, z.rows, (0, 0, k)))
        &&& is_sigmoid(self.opens.1, level_of(v, z.rows, (1, k, k)))
        &&& typed_as(self.balanced, z.cube())
        &&& balances(self.balanced, over_columns(first, z), z, more)
        &&& typed_as(self.out, to) && float_format(to.element) && to.shape == seq![z.rows, many]
        &&& same_numbers(self.out, self.joined(z, many))
    }
}

/// How long the parts are.
pub(crate) proof fn lemma_mix(k: int)
    ensures
        (2 + k) * k == 2 * k + k * k,
{
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(k, 2, k);
}

/// **Number `j` of an item's matrix**, as one row: the balanced one's.
proof fn lemma_matrix_number(
    words: Seq<nat>,
    (v, u): ((HloMeaning, HloMeaning, HloMeaning), WeightValues),
    (y, z): (LevelSizes, MatrixSizes),
    to: Ty,
    at: OneLine,
    ins: Seq<Seq<Tensor>>,
    j: int,
)
    requires
        words.len() == 8 && words[0] == z.copies && words[2] >= 1,
        words[3] == y.over && words[4] == y.under && words[5] == z.over && words[6] == z.under,
        y.rows == z.rows && u.come_so(v, z, y.many, (words[2] - 1) as nat, to),
        at.w.exact && 0 <= at.a < z.rows && 0 <= j < z.copies * z.copies,
        reads_item(v, ins, (3, y.epsilon()), y.many, at),
    ensures
        cell(means::reshape(u.balanced, z.flat())(at.w), at.c, at.a, j) == HloNum::Real(
            balanced(
                by_columns(mix_start(words, ins, z.epsilon()), z.copies as nat, z.epsilon()),
                z.copies as nat,
                z.epsilon(),
                (words[2] - 1) as nat,
            )[j],
        ),
{
    let (w, c, i, k) = (at.w, at.c, at.a, z.copies);
    let square = (k * k) as u64;
    lemma_mix(k as int);
    vstd::arithmetic::mul::lemma_mul_nonnegative(k as int, k as int);
    assert(y.epsilon() == words[3] as real / words[4] as real);
    let read = (3u64, y.epsilon());
    let part = (2u64, (2 * k) as u64, square);
    let level = level_of(v, z.rows, part);
    let first = begun(means::reshape(level, z.cube()), z);
    assert forall|n: int| 0 <= n < k * k implies #[trigger] cell(level(w), c, i, n) == HloNum::Real(
        mix_level(words, ins, 2 * k + n),
    ) by {
        lemma_level(v, ins, read, (z.rows, y.many), at, part, n);
    }
    lemma_begun(level, z, at, words, ins);
    let start = mix_start(words, ins, z.epsilon());
    lemma_over_columns(first, z, w, (c, i), start);
    let t = by_columns(start, k as nat, z.epsilon());
    let last = balanced(t, k as nat, z.epsilon(), (words[2] - 1) as nat);
    assert(is_matrix((u.balanced)(w), c, i, k as nat, last)) by {
        reveal(balances);
    }
    lemma_index_digits(j as nat, k as nat, k as nat);
    let here = CubePlace { w, c, i, p: j / (k as int), q: j % (k as int) };
    assert((u.balanced)(w).ty == z.cube()) by {
        reveal(typed_as);
    }
    lemma_as_rows(u.balanced, z.flat(), z.lengths(), here);
    assert(here.of(u.balanced) == HloNum::Real(last[here.p * k + here.q]));
}

/// **Number `e` of an item is the operator's.**
proof fn lemma_weight_number(
    words: Seq<nat>,
    (v, u): ((HloMeaning, HloMeaning, HloMeaning), WeightValues),
    (y, z): (LevelSizes, MatrixSizes),
    to: Ty,
    at: OneLine,
    ins: Seq<Seq<Tensor>>,
    e: int,
)
    requires
        words.len() == 8 && words[0] == z.copies && words[2] >= 1,
        words[3] == y.over && words[4] == y.under && words[5] == z.over && words[6] == z.under,
        y.rows == z.rows && u.come_so(v, z, y.many, (words[2] - 1) as nat, to),
        at.w.exact && 0 <= at.a < z.rows && 0 <= e < y.many,
        reads_item(v, ins, (3, y.epsilon()), y.many, at),
    ensures
        cell(u.joined(z, y.many)(at.w), at.c, at.a, e) == HloNum::Real(
            <HyperWeights as coral_op_shaped::shaped::Meaning>::at(words, ins, e),
        ),
{
    let (w, c, i, k) = (at.w, at.c, at.a, z.copies);
    let parts = seq![
        opened(u.opens.0, (z.over, z.under), z.sums()),
        twice(u.opens.1, z.sums()),
        means::reshape(u.balanced, z.flat()),
    ];
    lemma_mix(k as int);
    vstd::arithmetic::mul::lemma_mul_nonnegative(k as int, k as int);
    assert(y.epsilon() == words[3] as real / words[4] as real);
    assert(z.epsilon() == words[5] as real / words[6] as real);
    let read = (3u64, y.epsilon());
    lemma_three_parts(all_in(parts, w), (k as int, k * k), c, i, e);
    if e < k {
        let part = (0u64, 0u64, k);
        lemma_level(v, ins, read, (z.rows, y.many), at, part, e);
        lemma_opened(
            (u.opens.0, level_of(v, z.rows, part)),
            (z.over, z.under),
            z.sums(),
            at,
            (e, mix_level(words, ins, e)),
        );
    } else if e < 2 * k {
        let part = (1u64, k, k);
        lemma_level(v, ins, read, (z.rows, y.many), at, part, e - k);
        lemma_opened(
            (u.opens.1, level_of(v, z.rows, part)),
            (z.over, z.under),
            z.sums(),
            at,
            (e - k, mix_level(words, ins, e)),
        );
        reveal(number);
        reveal(two);
        reveal(two_reals);
        assert(2i64 as real == 2real);
    } else {
        lemma_matrix_number(words, (v, u), (y, z), to, at, ins, e - 2 * k);
    }
}

/// **The weights and the balanced matrix are the operator's value.**
pub(crate) proof fn lemma_hyper_weights(
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
    v: (HloMeaning, HloMeaning, HloMeaning),
    u: WeightValues,
    (y, z): (LevelSizes, MatrixSizes),
    to: Ty,
)
    requires
        words.len() == 8 && words[0] == z.copies && words[2] >= 1,
        words[3] == y.over && words[4] == y.under && words[5] == z.over && words[6] == z.under,
        y.rows == z.rows && u.come_so(v, z, y.many, (words[2] - 1) as nat, to),
        reads(v, xs, y, 3),
    ensures
        lowers::<ShapedOp<HyperWeights>>(words, z.rows as int, xs, u.out),
{
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < z.rows implies #[trigger] lowers_at::<
        ShapedOp<HyperWeights>,
    >(words, xs, u.out, w, c, i) by {
        reveal(lowers_at);
        let ins = tensors_of(xs, w, c, i);
        if all_known(xs, w, c, i) && ShapedOp::<HyperWeights>::exact(words, ins) is Some {
            let want = ShapedOp::<HyperWeights>::exact(words, ins)->0;
            let at = OneLine { w, c, a: i };
            lemma_has_shapes::<HyperWeights>(words, ins);
            assert(reads_item(v, ins, (3, y.epsilon()), y.many, at)) by {
                reveal(reads);
            }
            assert((u.out)(w).ty == to) by {
                reveal(typed_as);
            }
            assert(want.len() == y.many);
            assert forall|e: int| 0 <= e < want.len() implies #[trigger] cell((u.out)(w), c, i, e)
                == HloNum::Real(want[e]) by {
                lemma_weight_number(words, (v, u), (y, z), to, at, ins, e);
                reveal(same_numbers);
            }
            lemma_row_is((u.out)(w), c, i, want);
        }
    }
}

} // verus!
