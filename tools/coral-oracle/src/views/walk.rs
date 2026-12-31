//! **The points of a guarded box, without walking the box.** A view's box can be far larger than
//! the points its guards keep: a paged view of rank 6 has about 10^17 box points and a few thousand
//! guarded ones. [`guarded_points`] bounds each coordinate from the guards before it walks it, so
//! the walk visits only coordinates the guards leave open.
//!
//! The walk fixes one coordinate at a time. While a guard waits on a coordinate it reads another
//! way (an index word's, say), the walk fixes one of those first, the one with the fewest values,
//! so the guard can narrow the coordinates it bounds; else it takes the open coordinate with the
//! fewest values. (By count alone, a KV write view of 256 rows over 65 pages would fix the page
//! before the row whose slot word pins it, and walk rows times pages.) Before each choice it
//! narrows every open coordinate `d` from each guard `c_d * x_d + rest >= 0` whose index words read
//! only fixed coordinates and in which the open coordinates appear only as plain terms: `rest` lies
//! in an interval from the open coordinates' intervals, so `x_d >= ceil(-max(rest) / c_d)` for
//! `c_d > 0` and `x_d <= floor(max(rest) / -c_d)` for `c_d < 0`. This never drops a point where
//! every guard holds. A guard whose every coordinate is fixed is checked at once, and a coordinate
//! whose interval is empty ends the branch. The points found are returned in lexicographic order,
//! each once: the same set and order as walking the whole box and keeping the points where the
//! guards hold.
//!
//! [`guarded_stretches`] gives the same points in **stretches**: where the coordinates that are
//! left open are tied to one another by equalities, as a key to its page and its place there, they
//! move together, and the guards give the exact range of the first of them. So a row that reads a
//! quarter of a million keys is a step for each of its pages, and not one for each key.
//!
//! A walk that would visit more than the given number of points is refused, not run. A box with
//! many values of its first coordinate (a view's items) is walked in parts by the threads; the
//! points and their order are the same.
use crate::oracle::par_map;
use coral_plan_analysis::args::{affine_at, RealArgs};
use coral_tester_facts::box_points::Coords;
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_plan_ir::data::{AffineData, LinearData, VarData};
use std::collections::BTreeSet;
use std::ops::Range;

/// How one guard reads the coordinates.
struct GuardForm {
    /// Plain terms `c * x_d`, one per coordinate, coefficients summed, none 0.
    plain: Vec<(usize, i128)>,
    /// Coordinates read any other way: by an index word, a stride term, or the item's division and
    /// remainder.
    other: Vec<usize>,
}

impl GuardForm {
    fn of(g: &AffineData, rank: usize) -> GuardForm {
        let mut coef = vec![0i128; rank];
        let mut other = Vec::new();
        let mut add_other = |d: usize| {
            if !other.contains(&d) {
                other.push(d);
            }
        };
        scan(&g.linear, rank, &mut coef, &mut add_other);
        for (_, w) in &g.words {
            let mut c = vec![0i128; rank];
            scan(&w.index, rank, &mut c, &mut add_other);
            (0..rank).filter(|&d| c[d] != 0).for_each(&mut add_other);
        }
        let plain = (0..rank)
            .filter(|&d| coef[d] != 0)
            .map(|d| (d, coef[d]))
            .collect();
        GuardForm { plain, other }
    }
}

/// Adds `l`'s plain coordinate terms to `coef`; reports every coordinate read another way.
fn scan(l: &LinearData, rank: usize, coef: &mut [i128], other: &mut dyn FnMut(usize)) {
    for (c, v) in &l.terms {
        match v {
            VarData::Dim(x) if (*x as usize) < rank => coef[*x as usize] += i128::from(*c),
            VarData::Dim(x) => other(*x as usize),
            VarData::ItemDiv(_) | VarData::ItemMod(_) if *c != 0 => other(0),
            _ => {}
        }
    }
    for (x, _) in &l.stride_terms {
        other(*x as usize);
    }
}

/// **Points in a straight line**: `n` of them from `at` on, each `step` behind the one before.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PointStretch {
    /// The first point.
    pub at: Vec<i64>,
    /// How far each coordinate goes from a point to the next. The first that goes at all goes up by
    /// one.
    pub step: Vec<i64>,
    /// The points.
    pub n: i64,
}

impl PointStretch {
    /// Point `k`.
    #[must_use]
    pub fn point(&self, k: i64) -> Vec<i64> {
        self.at
            .iter()
            .zip(&self.step)
            .map(|(x, s)| x + s * k)
            .collect()
    }
}

/// What a walk finds.
#[derive(Default)]
struct Found {
    points: Vec<Coords>,
    stretches: Vec<PointStretch>,
}

/// The walk's state.
struct Walk<'a> {
    bounds: &'a [i64],
    /// The values of coordinate 0 this walk takes.
    first: Range<i64>,
    guards: &'a [AffineData],
    forms: &'a [GuardForm],
    args: &'a RealArgs,
    mem: &'a ByteMemory,
    pt: Vec<i64>,
    fixed: Vec<bool>,
    visits: u64,
    cap: u64,
    /// The coordinates that one stretch has one value of, where stretches are asked for.
    hold: Option<&'a [usize]>,
    out: Found,
}

/// `floor(a / b)` for `b > 0`.
fn floor_div(a: i128, b: i128) -> i128 {
    a.div_euclid(b)
}

/// `ceil(a / b)` for `b > 0`.
fn ceil_div(a: i128, b: i128) -> i128 {
    -(-a).div_euclid(b)
}

impl Walk<'_> {
    /// The guard's value at the point, open coordinates read as 0 (only plain terms read them, see
    /// the caller).
    fn value(&self, g: usize) -> Result<i128, String> {
        affine_at(self.mem, self.args, &self.pt, &self.guards[g])
            .map(i128::from)
            .ok_or_else(|| {
                format!(
                    "a guard has no value at {:?}: an index word is not filled",
                    self.pt
                )
            })
    }

    /// The open coordinates' intervals, narrowed by the guards; `None` when a guard fails or an
    /// interval is empty.
    fn intervals(&self) -> Result<Option<Vec<(i128, i128)>>, String> {
        let rank = self.bounds.len();
        let mut iv: Vec<(i128, i128)> = (0..rank)
            .map(|d| {
                if self.fixed[d] {
                    (self.pt[d].into(), self.pt[d].into())
                } else if d == 0 {
                    (self.first.start.into(), i128::from(self.first.end) - 1)
                } else {
                    (0, i128::from(self.bounds[d]) - 1)
                }
            })
            .collect();
        let usable: Vec<usize> = (0..self.forms.len())
            .filter(|&g| self.forms[g].other.iter().all(|&d| self.fixed[d]))
            .collect();
        let mut base = Vec::with_capacity(usable.len());
        for &g in &usable {
            let v = self.value(g)?;
            let open = self.forms[g].plain.iter().any(|(d, _)| !self.fixed[*d]);
            if !open && v < 0 {
                return Ok(None);
            }
            base.push(v);
        }
        // Each round can only narrow; a few rounds reach what one variable at a time can give.
        for _ in 0..=rank {
            let mut changed = false;
            for (k, &g) in usable.iter().enumerate() {
                let plain = &self.forms[g].plain;
                for &(d, c) in plain.iter().filter(|(d, _)| !self.fixed[*d]) {
                    let rest_hi = base[k]
                        + plain
                            .iter()
                            .filter(|(u, _)| *u != d && !self.fixed[*u])
                            .map(|&(u, cu)| (cu * iv[u].0).max(cu * iv[u].1))
                            .sum::<i128>();
                    let (lo, hi) = iv[d];
                    let next = if c > 0 {
                        (lo.max(ceil_div(-rest_hi, c)), hi)
                    } else {
                        (lo, hi.min(floor_div(rest_hi, -c)))
                    };
                    if next.0 > next.1 {
                        return Ok(None);
                    }
                    if next != iv[d] {
                        iv[d] = next;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        Ok(Some(iv))
    }

    /// **The points that the open coordinates have, if they are one stretch**: `None` where some of
    /// them are not tied to the first one that moves, and the walk goes on by a coordinate;
    /// `Some(None)` where there is no point. `iv` are the coordinates' intervals, and every guard
    /// reads the open ones as plain terms alone.
    fn stretch(&self, iv: &[(i128, i128)]) -> Result<Option<Option<PointStretch>>, String> {
        let open: Vec<usize> = (0..self.bounds.len()).filter(|&d| !self.fixed[d]).collect();
        let (moving, still): (Vec<usize>, Vec<usize>) =
            open.into_iter().partition(|&d| iv[d].0 < iv[d].1);
        // Each guard as its value with the moving coordinates at 0, and their coefficients.
        let mut guards: Vec<(i128, Vec<i128>)> = Vec::with_capacity(self.forms.len());
        for (g, form) in self.forms.iter().enumerate() {
            let of = |d: usize| form.plain.iter().find(|p| p.0 == d).map_or(0, |p| p.1);
            let rest = self.value(g)? + still.iter().map(|&d| of(d) * iv[d].0).sum::<i128>();
            guards.push((rest, moving.iter().map(|&d| of(d)).collect()));
        }
        // Each moving coordinate as `slope * first + more`.
        let mut tied = vec![(1i128, 0i128); moving.len()];
        for v in 1..moving.len() {
            let alone = |c: &[i128]| {
                c[v].abs() == 1
                    && c.iter()
                        .enumerate()
                        .all(|(i, x)| i == 0 || i == v || *x == 0)
            };
            let both = |(k, c): &(i128, Vec<i128>)| {
                guards
                    .iter()
                    .any(|(l, e)| *l == -k && e.iter().zip(c).all(|(a, b)| *a == -b))
            };
            let Some((k, c)) = guards.iter().find(|g| alone(&g.1) && both(g)) else {
                return Ok(None);
            };
            tied[v] = (-c[0] * c[v], -k * c[v]);
        }
        let (mut lo, mut hi) = moving.first().map_or((0, 0), |&d| iv[d]);
        // `slope * first + more >= 0`.
        let mut narrow = |slope: i128, more: i128| match slope {
            0 => more >= 0,
            s if s > 0 => {
                lo = lo.max(ceil_div(-more, s));
                true
            }
            s => {
                hi = hi.min(floor_div(more, -s));
                true
            }
        };
        let mut some = true;
        for (&d, &(slope, more)) in moving.iter().zip(&tied) {
            some &= narrow(slope, more - iv[d].0) && narrow(-slope, iv[d].1 - more);
        }
        for (k, c) in &guards {
            let sum = |part: &dyn Fn(&(i128, i128)) -> i128| {
                c.iter().zip(&tied).map(|(x, t)| x * part(t)).sum::<i128>()
            };
            some &= narrow(sum(&|t| t.0), k + sum(&|t| t.1));
        }
        if !some || lo > hi {
            return Ok(Some(None));
        }
        let small = |x: i128| i64::try_from(x).map_err(|_| "a coordinate past i64".to_string());
        let (mut at, mut step) = (self.pt.clone(), vec![0; self.pt.len()]);
        for &d in &still {
            at[d] = small(iv[d].0)?;
        }
        for (&d, &(slope, more)) in moving.iter().zip(&tied) {
            (at[d], step[d]) = (small(slope * lo + more)?, small(slope)?);
        }
        Ok(Some(Some(PointStretch {
            at,
            step,
            n: small(hi - lo + 1)?,
        })))
    }

    fn visit(&mut self) -> Result<(), String> {
        self.visits += 1;
        if self.visits > self.cap {
            return Err(past(self.cap, self.bounds));
        }
        let Some(iv) = self.intervals()? else {
            return Ok(());
        };
        // The coordinates a waiting guard reads another way (an index word's): fixing one lets that
        // guard narrow. Those that a stretch holds come first too.
        let held = |d: &usize| self.hold.is_some_and(|h| h.contains(d));
        let waited: Vec<usize> = (0..self.bounds.len())
            .filter(|&d| {
                !self.fixed[d] && (held(&d) || self.forms.iter().any(|f| f.other.contains(&d)))
            })
            .collect();
        if self.hold.is_some() && waited.is_empty() {
            if let Some(found) = self.stretch(&iv)? {
                self.out.stretches.extend(found);
                return Ok(());
            }
        }
        let width = |d: &usize| (iv[*d].1 - iv[*d].0, *d);
        let open = (0..self.bounds.len()).filter(|&d| !self.fixed[d]);
        let Some(d) = waited
            .iter()
            .copied()
            .min_by_key(width)
            .or_else(|| open.min_by_key(width))
        else {
            // Every coordinate fixed: every guard was checked in `intervals`.
            self.out.points.push(Coords { x: self.pt.clone() });
            return Ok(());
        };
        self.fixed[d] = true;
        for x in iv[d].0..=iv[d].1 {
            self.pt[d] = i64::try_from(x).map_err(|_| "a coordinate past i64")?;
            self.visit()?;
        }
        self.fixed[d] = false;
        self.pt[d] = 0;
        Ok(())
    }
}

/// **The points below `bounds` where every guard holds**, in lexicographic order, each once,
/// visiting at most `cap` points of the walk (see the module text). Index words are read from `mem`
/// at `args`.
///
/// # Errors
/// A guard with no value at a point (an index word not filled), or a walk past `cap` points.
pub fn guarded_points(
    bounds: &[i64],
    guards: &[AffineData],
    args: &RealArgs,
    mem: &ByteMemory,
    cap: u64,
) -> Result<Vec<Coords>, String> {
    guarded_points_but(bounds, guards, args, mem, cap, &BTreeSet::new())
}

/// [`guarded_points`] without the points whose first coordinate (a view's item) is in `but`: none
/// of them is visited.
///
/// # Errors
/// As [`guarded_points`], over the points it visits.
pub fn guarded_points_but(
    bounds: &[i64],
    guards: &[AffineData],
    args: &RealArgs,
    mem: &ByteMemory,
    cap: u64,
    but: &BTreeSet<i64>,
) -> Result<Vec<Coords>, String> {
    Ok(walked(bounds, guards, args, mem, cap, but, None)?.points)
}

/// **[`guarded_points_but`] in stretches**: each point of it is in one of them and no other is, and
/// they come in the order of their first points. Along a stretch each coordinate of `hold` has one
/// value, for whoever reads something by it that is no plain term, such as the index word of a
/// page. A coordinate that a guard reads so has one value in any case. `cap` counts the steps of
/// this walk.
///
/// # Errors
/// As [`guarded_points`].
pub fn guarded_stretches(
    bounds: &[i64],
    guards: &[AffineData],
    args: &RealArgs,
    mem: &ByteMemory,
    cap: u64,
    but: &BTreeSet<i64>,
    hold: &[usize],
) -> Result<Vec<PointStretch>, String> {
    Ok(walked(bounds, guards, args, mem, cap, but, Some(hold))?.stretches)
}

/// The points, or with `hold` the stretches.
fn walked(
    bounds: &[i64],
    guards: &[AffineData],
    args: &RealArgs,
    mem: &ByteMemory,
    cap: u64,
    but: &BTreeSet<i64>,
    hold: Option<&[usize]>,
) -> Result<Found, String> {
    if bounds.iter().any(|b| *b <= 0) {
        return Ok(Found::default());
    }
    let rank = bounds.len();
    let forms = guards
        .iter()
        .map(|g| GuardForm::of(g, rank))
        .collect::<Vec<_>>();
    if let Some(d) = forms
        .iter()
        .flat_map(|f| f.other.iter())
        .find(|&&d| d >= rank)
    {
        return Err(format!(
            "a guard reads coordinate {d} of a box of rank {rank}"
        ));
    }
    let walk = |first: Range<i64>| -> Result<(u64, Found), String> {
        let (pt, fixed) = (vec![0; rank], vec![false; rank]);
        let mut w = Walk {
            bounds,
            first,
            guards,
            forms: &forms,
            args,
            mem,
            pt,
            fixed,
            visits: 0,
            cap,
            hold,
            out: Found::default(),
        };
        w.visit()?;
        let mut out = w.out;
        out.points.sort_unstable_by(|a, b| a.x.cmp(&b.x));
        out.stretches.sort_unstable_by(|a, b| a.at.cmp(&b.at));
        Ok((w.visits, out))
    };
    let n = bounds.first().copied().unwrap_or(1);
    if n < SPLIT && but.is_empty() {
        return walk(0..n).map(|(_, out)| out);
    }
    // The first coordinate's values in parts, one after the other in the order of the points,
    // shared by the threads.
    let part = (n / SPLIT).max(1);
    let parts: Vec<Range<i64>> = kept(n, but)
        .into_iter()
        .flat_map(|r| {
            (r.start..r.end)
                .step_by(part as usize)
                .map(move |k| k..(k + part).min(r.end))
        })
        .collect();
    let found = par_map(parts.len(), 1 << 20, &|k: usize| walk(parts[k].clone()));
    let (mut visits, mut out) = (0u64, Found::default());
    for f in found {
        let (seen, pts) = f?;
        visits = visits.saturating_add(seen);
        if visits > cap {
            return Err(past(cap, bounds));
        }
        out.points.extend(pts.points);
        out.stretches.extend(pts.stretches);
    }
    Ok(out)
}

/// The values below `n` that are not in `but`, as ranges in order.
fn kept(n: i64, but: &BTreeSet<i64>) -> Vec<Range<i64>> {
    let mut out = Vec::new();
    let mut from = 0;
    for &x in but.range(0..n) {
        if from < x {
            out.push(from..x);
        }
        from = x + 1;
    }
    if from < n {
        out.push(from..n);
    }
    out
}

/// The first coordinate's values from which a walk is split over the threads, and into how many
/// parts at least.
const SPLIT: i64 = 128;

/// Why a walk of more than `cap` points is refused.
fn past(cap: u64, bounds: &[i64]) -> String {
    format!("the guarded walk passes {cap} points (box {bounds:?}): the guards do not bound the box enough")
}

#[cfg(test)]
#[path = "walk_tests.rs"]
mod tests;
