//! **Looks for the factors by which a goal follows from rows** (`follows`). Nothing is proved of
//! what it finds, and nothing needs to be: `check_factors` adds the factors up, and an answer that
//! does not add up is none.
//!
//! `overlap::search` looks by taking away the last unknown first, which is quick, and finds what
//! the overlap rule asks. That a point exists asks more: a page is one that the request lists
//! because the member is below a count that two words bound, and words come after coordinates in
//! its order. The simplex method here finds every answer that sums of rows can give.
//!
//! It works over exact fractions: factors of 0 or more, one a row, whose sum of rows has the goal's
//! coefficients, and among those the ones with the least constant. It stops as soon as the rest is
//! above -1. A number that does not fit, or more than `STEPS` steps, ends it without an answer.
#![allow(
    clippy::ptr_arg,
    reason = "the callers hold a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::collapsible_if,
    clippy::manual_map,
    clippy::vec_init_then_push,
    reason = "verified exec code keeps the forms Verus has specifications for"
)]
use crate::follows::*;
use vstd::prelude::*;

verus! {

/// The most steps of one search. The longest one over the plans that are served takes 40.
const STEPS: u32 = 400;

// ---------------------------------------------------------------- Fractions
/// A fraction in lowest terms; the second number is above 0.
type Fraction = (i128, i128);

/// How far `x` is from 0.
fn size(x: i128) -> (r: Option<u128>) {
    if x < 0 {
        let y = 0i128.checked_sub(x)?;
        Some(y as u128)
    } else {
        Some(x as u128)
    }
}

/// The greatest number that divides both.
fn common(a: u128, b: u128) -> (r: u128)
    ensures
        a > 0 || b > 0 ==> r > 0,
{
    let (mut a, mut b) = (a, b);
    while b > 0
        invariant
            a > 0 || b > 0 || (a == 0 && b == 0),
        decreases b,
    {
        let c = a % b;
        a = b;
        b = c;
    }
    if a == 0 {
        1
    } else {
        a
    }
}

/// `n / d` in lowest terms.
fn fraction(n: i128, d: i128) -> (r: Option<Fraction>) {
    if n == 0 {
        return Some((0, 1));
    }
    let (x, y) = (size(n)?, size(d)?);
    if y == 0 {
        return None;
    }
    let g = common(x, y);
    if g == 0 {
        return None;
    }
    let (p, q) = ((x / g) as i128, (y / g) as i128);
    if (n < 0) != (d < 0) {
        Some((0i128.checked_sub(p)?, q))
    } else {
        Some((p, q))
    }
}

/// `x - a * b`.
fn less_product(x: Fraction, a: Fraction, b: Fraction) -> (r: Option<Fraction>) {
    if a.0 == 0 || b.0 == 0 {
        return Some(x);
    }
    // Whole numbers, as most are.

    if x.1 == 1 && a.1 == 1 && b.1 == 1 {
        return Some((x.0.checked_sub(a.0.checked_mul(b.0)?)?, 1));
    }
    let (n, d) = (a.0.checked_mul(b.0)?, a.1.checked_mul(b.1)?);
    let (p, q) = (x.0.checked_mul(d)?, n.checked_mul(x.1)?);
    fraction(p.checked_sub(q)?, x.1.checked_mul(d)?)
}

/// `x / a`.
fn over(x: Fraction, a: Fraction) -> (r: Option<Fraction>) {
    if x.0 == 0 || (a.0 == 1 && a.1 == 1) {
        return Some(x);
    }
    fraction(x.0.checked_mul(a.1)?, x.1.checked_mul(a.0)?)
}

/// `x < y`.
fn below(x: Fraction, y: Fraction) -> (r: Option<bool>) {
    let (p, q) = (x.0.checked_mul(y.1)?, y.0.checked_mul(x.1)?);
    Some(p < q)
}

// ---------------------------------------------------------------- The table
/// The equations: one line an unknown and two for the costs, over one column a row, one helper an
/// unknown and the right side.
struct Table {
    /// Line after line.
    cells: Vec<Fraction>,
    /// The columns.
    width: usize,
    /// The unknowns: lines `0..height`. The line after them is the first cost, the next the second.
    height: usize,
    /// The columns of rows.
    rows: usize,
    /// The column that each line gives.
    base: Vec<usize>,
}

impl Table {
    fn get(&self, r: usize, c: usize) -> (x: Option<Fraction>) {
        let i = r.checked_mul(self.width)?.checked_add(c)?;
        if i < self.cells.len() {
            Some(self.cells[i])
        } else {
            None
        }
    }

    fn set(&mut self, r: usize, c: usize, x: Fraction) -> (ok: Option<()>)
        ensures
            final(self).width == old(self).width && final(self).height == old(self).height
                && final(self).rows == old(self).rows,
            final(self).base == old(self).base,
    {
        let i = r.checked_mul(self.width)?.checked_add(c)?;
        if i < self.cells.len() {
            self.cells.set(i, x);
            Some(())
        } else {
            None
        }
    }

    /// Line `r` gives column `c` from now on.
    fn pivot(&mut self, r: usize, c: usize) -> (ok: Option<()>)
        ensures
            final(self).width == old(self).width && final(self).height == old(self).height
                && final(self).rows == old(self).rows,
    {
        let by = self.get(r, c)?;
        let mut k: usize = 0;
        while k < self.width
            invariant
                self.width == old(self).width && self.height == old(self).height && self.rows
                    == old(self).rows,
            decreases self.width - k,
        {
            let x = self.get(r, k)?;
            self.set(r, k, over(x, by)?)?;
            k += 1;
        }
        let lines = self.height.checked_add(2)?;
        let mut q: usize = 0;
        while q < lines
            invariant
                self.width == old(self).width && self.height == old(self).height && self.rows
                    == old(self).rows,
            decreases lines - q,
        {
            if q != r {
                let f = self.get(q, c)?;
                if f.0 != 0 {
                    let mut k: usize = 0;
                    while k < self.width
                        invariant
                            self.width == old(self).width && self.height == old(self).height
                                && self.rows == old(self).rows,
                        decreases self.width - k,
                    {
                        let y = self.get(r, k)?;
                        if y.0 != 0 {
                            let x = self.get(q, k)?;
                            self.set(q, k, less_product(x, f, y)?)?;
                        }
                        k += 1;
                    }
                }
            }
            q += 1;
        }
        if r < self.base.len() {
            self.base.set(r, c);
        }
        Some(())
    }

    /// The first column whose cost on `line` is below 0.
    fn column(&self, line: usize) -> (c: Option<usize>) {
        let mut c: usize = 0;
        while c < self.rows
            decreases self.rows - c,
        {
            if self.get(line, c)?.0 < 0 {
                return Some(c);
            }
            c += 1;
        }
        None
    }

    /// The line that column `c` may take: the one that reaches 0 first. A helper that holds 0 is
    /// there already, whatever its line has in the column, and leaves before all others. If it
    /// stayed, a later step could give it something again, and the table would stand at no sum of
    /// rows. No helper comes back, so there is one such step an unknown at the most.
    fn line(&self, c: usize) -> (r: Option<usize>) {
        if self.width == 0 {
            return None;
        }
        let mut best: Option<(usize, Fraction)> = None;
        let mut r: usize = 0;
        while r < self.height
            invariant
                self.width > 0,
                best matches Some(b) ==> b.0 < self.height,
            decreases self.height - r,
        {
            let a = self.get(r, c)?;
            if a.0 != 0 && r < self.base.len() && self.base[r] >= self.rows && self.get(
                r,
                self.width - 1,
            )?.0 == 0 {
                return Some(r);
            }
            if a.0 > 0 {
                let x = over(self.get(r, self.width - 1)?, a)?;
                let better = match best {
                    None => true,
                    Some((b, y)) => below(x, y)? || (!below(y, x)? && r < self.base.len() && b
                        < self.base.len() && self.base[r] < self.base[b]),
                };
                if better {
                    best = Some((r, x));
                }
            }
            r += 1;
        }
        match best {
            Some((r, _)) => Some(r),
            None => None,
        }
    }
}

/// The table of `goal` as a sum of `rows` over `unknowns` unknowns.
fn table_of(rows: &Vec<Inequality>, goal: &Inequality, unknowns: usize) -> (t: Option<Table>) {
    let n = rows.len();
    let width = n.checked_add(unknowns)?.checked_add(1)?;
    let lines = unknowns.checked_add(2)?;
    let all = lines.checked_mul(width)?;
    let mut cells: Vec<Fraction> = Vec::new();
    while cells.len() < all
        decreases all - cells.len(),
    {
        cells.push((0, 1));
    }
    let mut base: Vec<usize> = Vec::new();
    while base.len() < unknowns
        decreases unknowns - base.len(),
    {
        let helper = n.checked_add(base.len())?;
        base.push(helper);
    }
    let mut t = Table { cells, width, height: unknowns, rows: n, base };
    // The goal on the right, each row in its column.
    let mut k: usize = 0;
    while k < goal.terms.len()
        invariant
            width > 0,
        decreases goal.terms.len() - k,
    {
        let (c, x) = goal.terms[k];
        let old = t.get(x, width - 1)?;
        t.set(x, width - 1, (old.0.checked_add(c)?, 1))?;
        k += 1;
    }
    let mut r: usize = 0;
    while r < n
        invariant
            n == rows@.len(),
            lines == unknowns + 2,
        decreases n - r,
    {
        let mut k: usize = 0;
        while k < rows[r].terms.len()
            invariant
                r < rows@.len(),
            decreases rows@[r as int].terms@.len() - k,
        {
            let (c, x) = rows[r].terms[k];
            let old = t.get(x, r)?;
            t.set(x, r, (old.0.checked_add(c)?, 1))?;
            k += 1;
        }
        t.set(lines - 1, r, (rows[r].constant, 1))?;
        r += 1;
    }
    // A right side below 0 changes its line's signs; then the first cost is what the helpers still
    // hold.
    let mut x: usize = 0;
    while x < unknowns
        invariant
            width > 0,
            lines == unknowns + 2,
            n <= width,
        decreases unknowns - x,
    {
        let turned = t.get(x, width - 1)?.0 < 0;
        let mut c: usize = 0;
        while c < width
            invariant
                width > 0,
                lines == unknowns + 2,
                n <= width,
            decreases width - c,
        {
            let mut v = t.get(x, c)?;
            if turned {
                v = (0i128.checked_sub(v.0)?, v.1);
                t.set(x, c, v)?;
            }
            let cost = t.get(unknowns, c)?;
            t.set(unknowns, c, less_product(cost, v, (1, 1))?)?;
            c += 1;
        }
        let helper = n.checked_add(x)?;
        t.set(x, helper, (1, 1))?;
        x += 1;
    }
    Some(t)
}

/// The factors that the table stands at.
fn factors_of(t: &Table) -> (r: Option<Factors>) {
    if t.width == 0 {
        return None;
    }
    let mut scale: i128 = 1;
    let mut r: usize = 0;
    while r < t.height
        invariant
            t.width > 0,
        decreases t.height - r,
    {
        let d = t.get(r, t.width - 1)?.1;
        let g = common(size(scale)?, size(d)?);
        let part = match size(d)?.checked_div(g) {
            Some(q) => q as i128,
            None => 1,
        };
        scale = scale.checked_mul(part)?;
        r += 1;
    }
    let mut parts: Vec<(usize, i128)> = Vec::new();
    let mut r: usize = 0;
    while r < t.height
        invariant
            t.width > 0,
        decreases t.height - r,
    {
        let x = t.get(r, t.width - 1)?;
        if x.0 != 0 && r < t.base.len() {
            let d = size(x.1)?;
            if d == 0 || t.base[r] >= t.rows {
                return None;
            }
            let times = (size(scale)? / d) as i128;
            parts.push((t.base[r], x.0.checked_mul(times)?));
        }
        r += 1;
    }
    Some(Factors { scale, parts })
}

/// The coefficient of each unknown in `goal`.
fn spread(goal: &Inequality, unknowns: usize) -> (r: Option<Vec<i128>>) {
    let mut all: Vec<i128> = Vec::new();
    while all.len() < unknowns
        decreases unknowns - all.len(),
    {
        all.push(0);
    }
    let mut k: usize = 0;
    while k < goal.terms.len()
        decreases goal.terms.len() - k,
    {
        let (c, x) = goal.terms[k];
        if x >= all.len() {
            return None;
        }
        let sum = all[x].checked_add(c)?;
        all.set(x, sum);
        k += 1;
    }
    Some(all)
}

/// The one row that gives the goal by itself, if there is one: most questions of a plan are such.
/// `of` has the goal's coefficients.
fn one_row(rows: &Vec<Inequality>, goal: &Inequality, of: &Vec<i128>) -> (r: Option<Factors>) {
    let mut named: usize = 0;
    let mut x: usize = 0;
    while x < of.len()
        invariant
            named <= x <= of@.len(),
        decreases of@.len() - x,
    {
        if of[x] != 0 {
            named += 1;
        }
        x += 1;
    }
    let mut i: usize = 0;
    while i < rows.len()
        decreases rows.len() - i,
    {
        let a = &rows[i];
        if a.terms.len() == named && goal.constant >= a.constant {
            let mut k: usize = 0;
            while k < a.terms.len() && a.terms[k].1 < of.len() && of[a.terms[k].1] == a.terms[k].0
                decreases a.terms.len() - k,
            {
                k += 1;
            }
            if k == a.terms.len() {
                let mut parts: Vec<(usize, i128)> = Vec::new();
                parts.push((i, 1));
                return Some(Factors { scale: 1, parts });
            }
        }
        i += 1;
    }
    None
}

/// The rows that hang together with the goal, over unknowns with numbers of their own; and which
/// rows they are.
struct Near {
    rows: Vec<Inequality>,
    goal: Inequality,
    unknowns: usize,
    from: Vec<usize>,
}

/// `r` with each unknown by its number in `new`.
fn renamed(r: &Inequality, new: &Vec<usize>) -> (o: Option<Inequality>) {
    let mut terms: Vec<(i128, usize)> = Vec::new();
    let mut k: usize = 0;
    while k < r.terms.len()
        decreases r.terms.len() - k,
    {
        let (c, x) = r.terms[k];
        if x >= new.len() {
            return None;
        }
        terms.push((c, new[x]));
        k += 1;
    }
    Some(Inequality { terms, constant: r.constant })
}

/// See `Near`: the goal's unknowns, those of the rows that name one of them, and so on.
fn near(rows: &Vec<Inequality>, goal: &Inequality, of: &Vec<i128>) -> (r: Option<Near>) {
    let mut seen: Vec<bool> = Vec::new();
    while seen.len() < of.len()
        invariant
            seen@.len() <= of@.len(),
        decreases of@.len() - seen@.len(),
    {
        let named = of[seen.len()] != 0;
        seen.push(named);
    }
    let mut taken: Vec<bool> = Vec::new();
    while taken.len() < rows.len()
        invariant
            taken@.len() <= rows@.len(),
        decreases rows@.len() - taken@.len(),
    {
        taken.push(false);
    }
    let mut rounds = rows.len();
    let mut more = true;
    while more && rounds > 0
        invariant
            taken@.len() == rows@.len(),
        decreases rounds,
    {
        more = false;
        rounds -= 1;
        let mut i: usize = 0;
        while i < rows.len()
            invariant
                taken@.len() == rows@.len(),
            decreases rows@.len() - i,
        {
            if !taken[i] {
                let ts = &rows[i].terms;
                let mut touches = false;
                let mut k: usize = 0;
                while k < ts.len()
                    decreases ts.len() - k,
                {
                    if ts[k].1 < seen.len() && seen[ts[k].1] {
                        touches = true;
                    }
                    k += 1;
                }
                if touches {
                    taken.set(i, true);
                    more = true;
                    let mut k: usize = 0;
                    while k < ts.len()
                        decreases ts.len() - k,
                    {
                        if ts[k].1 < seen.len() {
                            seen.set(ts[k].1, true);
                        }
                        k += 1;
                    }
                }
            }
            i += 1;
        }
    }
    let mut new: Vec<usize> = Vec::new();
    let mut unknowns: usize = 0;
    let mut x: usize = 0;
    while x < seen.len()
        invariant
            unknowns <= x <= seen@.len(),
        decreases seen@.len() - x,
    {
        new.push(unknowns);
        if seen[x] {
            unknowns += 1;
        }
        x += 1;
    }
    let mut some: Vec<Inequality> = Vec::new();
    let mut from: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < rows.len()
        invariant
            taken@.len() == rows@.len(),
        decreases rows@.len() - i,
    {
        if taken[i] {
            some.push(renamed(&rows[i], &new)?);
            from.push(i);
        }
        i += 1;
    }
    Some(Near { rows: some, goal: renamed(goal, &new)?, unknowns, from })
}

/// The factors, under the numbers that the rows had first.
fn back(f: Factors, from: &Vec<usize>) -> (r: Option<Factors>) {
    let mut parts: Vec<(usize, i128)> = Vec::new();
    let mut i: usize = 0;
    while i < f.parts.len()
        decreases f.parts.len() - i,
    {
        let (r, m) = f.parts[i];
        if r >= from.len() {
            return None;
        }
        parts.push((from[r], m));
        i += 1;
    }
    Some(Factors { scale: f.scale, parts })
}

/// Factors by which `goal` may follow from `rows`, or none found.
pub fn find_factors(rows: &Vec<Inequality>, goal: &Inequality, unknowns: usize) -> (r: Option<
    Factors,
>) {
    let of = spread(goal, unknowns)?;
    if let Some(f) = one_row(rows, goal, &of) {
        return Some(f);
    }
    let some = near(rows, goal, &of)?;
    let mut t = table_of(&some.rows, &some.goal, some.unknowns)?;
    let last = t.width.checked_sub(1)?;
    let first = t.height;
    let second = first.checked_add(1)?;
    // First until no helper holds anything, then until the rest is above -1.
    let mut line = first;
    let mut left = STEPS;
    while left > 0
        decreases left,
    {
        left -= 1;
        if line == first && t.get(first, last)?.0 == 0 {
            line = second;
        }
        if line == second {
            let rest = less_product((goal.constant, 1), t.get(second, last)?, (-1, 1))?;
            if below((-1, 1), rest)? {
                return back(factors_of(&t)?, &some.from);
            }
        }
        let c = t.column(line)?;
        let r = t.line(c)?;
        t.pivot(r, c)?;
    }
    None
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

    /// Whether `goal` is found to follow, and the check agrees with what was found.
    fn follows(rows: &Vec<Inequality>, goal: &Inequality, unknowns: usize) -> bool {
        match find_factors(rows, goal, unknowns) {
            Some(by) => {
                assert!(check_factors(rows, goal, &by, unknowns), "{by:?}");
                true
            }
            None => false,
        }
    }

    /// A place `e` below `10 * b` is on a page `x` below `b`, and at a rest `e - 10 * x` below 10:
    /// from the page's two inequalities.
    #[test]
    fn a_place_lies_on_a_page() {
        let (x, e, b) = (0, 1, 2);
        let rows = vec![
            row(&[(1, e), (-10, x)], 0),
            row(&[(10, x), (-1, e)], 9),
            row(&[(10, b), (-1, e)], -1),
            row(&[(1, e)], 0),
        ];
        assert!(follows(&rows, &row(&[(1, b), (-1, x)], -1), 3));
        assert!(follows(&rows, &row(&[(1, x)], 0), 3));
        assert!(follows(&rows, &row(&[(1, b)], -1), 3));
        assert!(!follows(&rows, &row(&[(1, b), (-1, x)], -2), 3));
        assert!(!follows(&rows, &row(&[(1, x)], -1), 3));
        assert!(!follows(&rows, &row(&[(-1, b)], 100), 3));
    }

    /// A card with a token has one: `0 <= t` and `t < own` give `1 <= own`, though `0 <= own` is
    /// known too and gives the goal's unknown by itself.
    #[test]
    fn a_number_above_another_is_not_0() {
        let (own, t, step) = (0, 1, 2);
        let rows = vec![
            row(&[(1, own)], 0),
            row(&[(-1, own)], 12),
            row(&[(1, t)], 0),
            row(&[(1, own), (-1, t)], -1),
            row(&[(1, step), (-1, own)], 0),
        ];
        assert!(follows(&rows, &row(&[(1, own)], -1), 3));
        assert!(follows(&rows, &row(&[(1, step)], -1), 3));
        assert!(!follows(&rows, &row(&[(1, own)], -2), 3));
        assert!(!follows(&rows, &row(&[(-1, own)], 11), 3));
    }

    /// Small tables of all kinds, each held against every point of a grid: what is found to follow
    /// is denied by none, before the check that would refuse it. A goal that is not found though no
    /// point denies it is counted alone: a point beyond the grid may deny it, and an answer that is
    /// not found costs a plan its yes and makes no wrong one.
    #[test]
    fn no_point_denies_what_is_found() {
        const TABLES: usize = 4000;
        const SIDE: i128 = 13;
        let mut seed: u64 = 7;
        let mut next = |n: u64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            i128::from((seed >> 33) % n)
        };
        let mut any = |less: i128| {
            let terms: Vec<(i128, usize)> = (0..3).map(|x| (next(5) - 2, x)).collect();
            Inequality {
                terms: terms.into_iter().filter(|t| t.0 != 0).collect(),
                constant: next(7) - less,
            }
        };
        let at = |r: &Inequality, p: [i128; 3]| {
            r.constant + r.terms.iter().map(|(c, x)| c * p[*x]).sum::<i128>()
        };
        let (mut found, mut denied, mut neither) = (0, 0, 0);
        for _ in 0..TABLES {
            let rows: Vec<Inequality> = (0..5).map(|_| any(2)).collect();
            let goal = any(3);
            let point = (0..SIDE.pow(3))
                .map(|n| [n / SIDE / SIDE, n / SIDE % SIDE, n % SIDE].map(|x| x - SIDE / 2))
                .find(|p| rows.iter().all(|r| at(r, *p) >= 0) && at(&goal, *p) < 0);
            match (find_factors(&rows, &goal, 3), point) {
                (Some(by), Some(p)) => panic!("{p:?} denies {goal:?} of {rows:?}, found by {by:?}"),
                (Some(_), None) => found += 1,
                (None, Some(_)) => denied += 1,
                (None, None) => neither += 1,
            }
        }
        println!("{found} found, {denied} denied, {neither} neither, of {TABLES} tables");
        assert!(
            found > 200 && denied > 200,
            "{found} found, {denied} denied"
        );
    }

    /// Four rows add up: `a <= b <= c <= d <= 7` gives `a <= 7`, and not `a <= 6`.
    #[test]
    fn a_chain_adds_up() {
        let rows = vec![
            row(&[(1, 1), (-1, 0)], 0),
            row(&[(1, 2), (-1, 1)], 0),
            row(&[(1, 3), (-1, 2)], 0),
            row(&[(-1, 3)], 7),
        ];
        assert!(follows(&rows, &row(&[(-1, 0)], 7), 4));
        assert!(!follows(&rows, &row(&[(-1, 0)], 6), 4));
    }
}
