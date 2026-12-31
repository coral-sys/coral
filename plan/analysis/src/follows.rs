//! **Does one inequality over whole numbers follow from others?** Each is a row: a constant and a
//! sum of whole coefficients times unknowns, said to be 0 or more. What an unknown stands for (a
//! coordinate of a point, a parameter of the plan, an index word) is the caller's to say; nothing
//! here names it.
//!
//! The answer is a list of factors (`Factors`) that anybody may look for, and that this check adds
//! up: `d` times the goal is the sum of some of the rows, each times a factor of 0 or more, and a
//! rest above `-d`. So the goal is above -1, and a whole number above -1 is 0 or more. The rest is
//! what makes it a rule about whole numbers: from `10 * x <= 10 * b - 1` it gives `x <= b - 1`.
//!
//! A sum that does not fit its numbers, or a factor below 0, is no answer.
#![allow(
    clippy::ptr_arg,
    reason = "the callers hold a Vec, and its view is what the statements read"
)]
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Statements
/// A constant and a sum of coefficients times unknowns; an unknown is its number.
#[derive(Debug)]
pub struct Inequality {
    /// Coefficient and unknown.
    pub terms: Vec<(i128, usize)>,
    /// The constant.
    pub constant: i128,
}

/// The sum of the terms, where unknown `x` has the value `at(x)`.
// verus-lint: allow(no-new-open-spec): the meaning of a row, which every lemma of it unfolds
pub open spec fn terms_value(ts: Seq<(i128, usize)>, at: spec_fn(int) -> int) -> int
    decreases ts.len(),
{
    if ts.len() == 0 {
        0
    } else {
        terms_value(ts.drop_last(), at) + ts.last().0 * at(ts.last().1 as int)
    }
}

impl Inequality {
    /// Its value.
    // verus-lint: allow(no-new-open-spec): one sum
    pub open spec fn value(self, at: spec_fn(int) -> int) -> int {
        self.constant + terms_value(self.terms@, at)
    }
}

/// Every row is 0 or more.
#[verifier::opaque]
pub open spec fn rows_hold(rows: Seq<Inequality>, at: spec_fn(int) -> int) -> bool {
    forall|k: int| 0 <= k < rows.len() ==> (#[trigger] rows[k]).value(at) >= 0
}

/// Why a goal follows: `scale * goal` is the sum of the rows `parts` names, each times its factor,
/// and a rest above `-scale`.
#[derive(Debug)]
pub struct Factors {
    /// How often the goal is taken.
    pub scale: i128,
    /// A row's number and its factor.
    pub parts: Vec<(usize, i128)>,
}

// ---------------------------------------------------------------- Proofs
/// The sum of `cs[x] * at(x)`.
pub(crate) open spec fn dense(cs: Seq<i128>, at: spec_fn(int) -> int) -> int
    decreases cs.len(),
{
    if cs.len() == 0 {
        0
    } else {
        dense(cs.drop_last(), at) + cs.last() * at(cs.len() - 1)
    }
}

/// One coefficient changed.
proof fn lemma_dense_update(cs: Seq<i128>, x: int, v: i128, at: spec_fn(int) -> int)
    requires
        0 <= x < cs.len(),
    ensures
        dense(cs.update(x, v), at) == dense(cs, at) + (v - cs[x]) * at(x),
    decreases cs.len(),
{
    let ds = cs.update(x, v);
    if x == cs.len() - 1 {
        assert(ds.drop_last() =~= cs.drop_last());
        lemma_mul_is_distributive_sub_other_way(at(x), v as int, cs[x] as int);
    } else {
        assert(ds.drop_last() =~= cs.drop_last().update(x, v));
        lemma_dense_update(cs.drop_last(), x, v, at);
    }
}

/// No coefficient but 0.
proof fn lemma_dense_zero(cs: Seq<i128>, at: spec_fn(int) -> int)
    requires
        forall|x: int| 0 <= x < cs.len() ==> #[trigger] cs[x] == 0,
    ensures
        dense(cs, at) == 0,
    decreases cs.len(),
{
    if cs.len() > 0 {
        assert forall|x: int| 0 <= x < cs.len() - 1 implies #[trigger] cs.drop_last()[x] == 0 by {
            assert(cs[x] == 0);
        }
        lemma_dense_zero(cs.drop_last(), at);
        assert(cs.last() == 0);
        lemma_mul_by_zero_is_zero(at(cs.len() - 1));
    }
}

/// The sum so far: what is left of `scale * goal` when the first `n` parts are taken off.
spec fn parts_value(rows: Seq<Inequality>, ps: Seq<(usize, i128)>, at: spec_fn(int) -> int) -> int
    decreases ps.len(),
{
    if ps.len() == 0 {
        0
    } else {
        parts_value(rows, ps.drop_last(), at) + ps.last().1 * rows[ps.last().0 as int].value(at)
    }
}

/// Rows that hold, each times a factor of 0 or more, add up to 0 or more.
proof fn lemma_parts_hold(rows: Seq<Inequality>, ps: Seq<(usize, i128)>, at: spec_fn(int) -> int)
    requires
        rows_hold(rows, at),
        forall|k: int| 0 <= k < ps.len() ==> (#[trigger] ps[k]).0 < rows.len() && ps[k].1 >= 0,
    ensures
        parts_value(rows, ps, at) >= 0,
    decreases ps.len(),
{
    reveal(rows_hold);
    if ps.len() > 0 {
        assert forall|k: int| 0 <= k < ps.len() - 1 implies (#[trigger] ps.drop_last()[k]).0
            < rows.len() && ps.drop_last()[k].1 >= 0 by {
            assert(ps[k].0 < rows.len());
        }
        lemma_parts_hold(rows, ps.drop_last(), at);
        let (r, m) = (ps.last().0 as int, ps.last().1 as int);
        assert(ps[ps.len() - 1] == ps.last());
        let v = rows[r].value(at);
        assert(v >= 0 && m >= 0);
        lemma_mul_nonnegative(m, v);
    }
}

// ---------------------------------------------------------------- The check
/// `cs + by * row`, or nothing where a number does not fit. The constant is separate.
pub(crate) fn add_row(cs: &mut Vec<i128>, constant: i128, row: &Inequality, by: i128) -> (r: Option<
    i128,
>)
    ensures
        final(cs)@.len() == old(cs)@.len(),
        r matches Some(c) ==> forall|at: spec_fn(int) -> int| #[trigger]
            dense(final(cs)@, at) + c == dense(old(cs)@, at) + constant + by * row.value(at),
{
    let mut k: usize = 0;
    let ghost cs0 = cs@;
    while k < row.terms.len()
        invariant
            k <= row.terms@.len(),
            cs@.len() == cs0.len() && cs0 == old(cs)@,
            forall|at: spec_fn(int) -> int| #[trigger]
                dense(cs@, at) == dense(cs0, at) + by * terms_value(row.terms@.take(k as int), at),
        decreases row.terms@.len() - k,
    {
        let (c, x) = row.terms[k];
        if x >= cs.len() {
            return None;
        }
        let add = c.checked_mul(by)?;
        let new = cs[x].checked_add(add)?;
        let ghost before = cs@;
        cs.set(x, new);
        proof {
            assert forall|at: spec_fn(int) -> int| #[trigger]
                dense(cs@, at) == dense(cs0, at) + by * terms_value(row.terms@.take(k + 1), at) by {
                lemma_dense_update(before, x as int, new, at);
                let (s, t) = (row.terms@.take(k + 1), row.terms@.take(k as int));
                assert(s.drop_last() =~= t);
                assert(s.last() == (c, x));
                assert(dense(before, at) == dense(cs0, at) + by * terms_value(t, at));
                let (a, v) = (terms_value(t, at), at(x as int));
                lemma_mul_is_associative(by as int, c as int, v);
                lemma_mul_is_commutative(by as int, c as int);
                lemma_mul_is_distributive_add(by as int, a, c * v);
            }
        }
        k += 1;
    }
    let add = row.constant.checked_mul(by)?;
    let c = constant.checked_add(add)?;
    proof {
        assert(row.terms@.take(row.terms@.len() as int) =~= row.terms@);
        assert forall|at: spec_fn(int) -> int| #[trigger]
            dense(cs@, at) + c == dense(cs0, at) + constant + by * row.value(at) by {
            let a = terms_value(row.terms@, at);
            lemma_mul_is_distributive_add(by as int, row.constant as int, a);
            lemma_mul_is_commutative(by as int, row.constant as int);
        }
    }
    Some(c)
}

/// **The factors add up**: wherever every row holds, the goal does. `unknowns` is how many there
/// are.
pub fn check_factors(
    rows: &Vec<Inequality>,
    goal: &Inequality,
    by: &Factors,
    unknowns: usize,
) -> (ok: bool)
    ensures
        ok ==> forall|at: spec_fn(int) -> int| #[trigger]
            rows_hold(rows@, at) ==> goal.value(at) >= 0,
{
    if by.scale <= 0 {
        return false;
    }
    let mut cs: Vec<i128> = Vec::new();
    while cs.len() < unknowns
        invariant
            cs@.len() <= unknowns,
            forall|x: int| 0 <= x < cs@.len() ==> #[trigger] cs@[x] == 0,
        decreases unknowns - cs@.len(),
    {
        cs.push(0);
    }
    let ghost zero = cs@;
    let mut rest = match add_row(&mut cs, 0, goal, by.scale) {
        Some(c) => c,
        None => return false,
    };
    proof {
        assert forall|at: spec_fn(int) -> int| #[trigger]
            dense(cs@, at) + rest == by.scale * goal.value(at) - parts_value(
                rows@,
                by.parts@.take(0),
                at,
            ) by {
            lemma_dense_zero(zero, at);
        }
    }
    let mut k: usize = 0;
    while k < by.parts.len()
        invariant
            k <= by.parts@.len(),
            cs@.len() == unknowns,
            forall|j: int|
                0 <= j < k ==> (#[trigger] by.parts@[j]).0 < rows@.len() && by.parts@[j].1 >= 0,
            forall|at: spec_fn(int) -> int| #[trigger]
                dense(cs@, at) + rest == by.scale * goal.value(at) - parts_value(
                    rows@,
                    by.parts@.take(k as int),
                    at,
                ),
        decreases by.parts@.len() - k,
    {
        let (r, m) = by.parts[k];
        if r >= rows.len() || m < 0 {
            return false;
        }
        let off = match 0i128.checked_sub(m) {
            Some(x) => x,
            None => return false,
        };
        let ghost before = (cs@, rest);
        rest =
        match add_row(&mut cs, rest, &rows[r], off) {
            Some(c) => c,
            None => return false,
        };
        proof {
            assert forall|at: spec_fn(int) -> int| #[trigger]
                dense(cs@, at) + rest == by.scale * goal.value(at) - parts_value(
                    rows@,
                    by.parts@.take(k + 1),
                    at,
                ) by {
                let (s, t) = (by.parts@.take(k + 1), by.parts@.take(k as int));
                assert(s.drop_last() =~= t);
                assert(s.last() == (r, m));
                assert(dense(before.0, at) + before.1 == by.scale * goal.value(at) - parts_value(
                    rows@,
                    t,
                    at,
                ));
                let v = rows@[r as int].value(at);
                lemma_mul_unary_negation(m as int, v);
            }
        }
        k += 1;
    }
    let mut x: usize = 0;
    while x < cs.len()
        invariant
            x <= cs@.len(),
            forall|y: int| 0 <= y < x ==> #[trigger] cs@[y] == 0,
        decreases cs@.len() - x,
    {
        if cs[x] != 0 {
            return false;
        }
        x += 1;
    }
    let least = match 0i128.checked_sub(by.scale) {
        Some(l) => l,
        None => return false,
    };
    if rest <= least {
        return false;
    }
    proof {
        assert(by.parts@.take(by.parts@.len() as int) =~= by.parts@);
        assert forall|at: spec_fn(int) -> int| #[trigger] rows_hold(rows@, at) implies goal.value(
            at,
        ) >= 0 by {
            lemma_dense_zero(cs@, at);
            lemma_parts_hold(rows@, by.parts@, at);
            assert(dense(cs@, at) + rest == by.scale * goal.value(at) - parts_value(
                rows@,
                by.parts@,
                at,
            ));
            let (d, g) = (by.scale as int, goal.value(at));
            if g <= -1 {
                lemma_mul_inequality(g, -1, d);
                lemma_mul_is_commutative(g, d);
            }
        }
    }
    true
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn row(terms: &[(i128, usize)], constant: i128) -> Inequality {
        Inequality {
            terms: terms.to_vec(),
            constant,
        }
    }

    /// `x` is the quotient of `e` by 10, and `e < 10 * b`: so `x < b`. The same factors do not give
    /// `x < b - 1`, and no factor may be below 0.
    #[test]
    fn a_quotient_stays_below_its_bound() {
        let (x, e, b) = (0, 1, 2);
        let rows = vec![row(&[(1, e), (-10, x)], 0), row(&[(10, b), (-1, e)], -1)];
        let sum = |parts: &[(usize, i128)]| Factors {
            scale: 10,
            parts: parts.to_vec(),
        };
        let below = row(&[(1, b), (-1, x)], -1);
        assert!(check_factors(&rows, &below, &sum(&[(0, 1), (1, 1)]), 3));
        assert!(!check_factors(&rows, &below, &sum(&[(0, 1)]), 3));
        assert!(!check_factors(&rows, &below, &sum(&[(0, 1), (1, 1)]), 2));
        let one_less = row(&[(1, b), (-1, x)], -2);
        assert!(!check_factors(&rows, &one_less, &sum(&[(0, 1), (1, 1)]), 3));
        let above = row(&[(1, x), (-1, b)], 1);
        assert!(!check_factors(&rows, &above, &sum(&[(0, -1), (1, -1)]), 3));
    }
}
