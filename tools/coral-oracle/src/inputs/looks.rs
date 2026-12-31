//! **Which places of a long window a step's heads look at.** A result says nothing of a page that
//! has next to no weight in it. Where a head's weight lies on the ends of the window, or on
//! thousands of keys at once, one wrong page among 8,192 is lost in what the rule allows. So here
//! each head of each row has two places of its own, and nearly all its weight on them.
//!
//! **And in each row two heads look at the ends of what the row sees** ([`Looks::ends`]): one at
//! the newest place and at the one behind it, which the row does not see, and one at the oldest
//! place and at the one before it. The other kinds of numbers give those places weight in a
//! request's last row alone. A contract may give the last page of a request to one kernel and the
//! rows before it to another, as Llama's and Gemma's on the MI210 do: the second never has that
//! row, and one that is a key short or a key too far would pass.
//!
//! A head looks at two places and never at three: the scores of two keys in a query that is their
//! sum are the same, whatever the keys, and those of three are not. A place that the row does not
//! see has no weight in the right result, and half of it where a kernel sees it all the same.
use super::attention::AttentionNumbers;
use super::windows::{number, EvenRows, Request};
use crate::oracle::attention::{Attention, Mask};
use std::collections::BTreeSet;

/// The places of the smallest page, and of the smallest tile, of the kernels that we have. A page
/// of more places is looked at in each of its parts.
const PART: usize = 16;
/// How high a head scores the two keys that it looks at. The others lie about 0 by a tenth of that,
/// so 131,072 of them have less than a ten-thousandth of the weight at 128 numbers a head.
pub(super) const PEAK: f64 = 28.0;

/// **How many places of a window have weight in the rows that spread it over all of them**, more or
/// less. What a mistake moves there is a share of the window: over thousands of places the share of
/// one page, or of the newest place, falls under what the rule allows. So in a longer window that
/// many places have weight and no other, and a row shows there what it shows in a window of that
/// length.
const HEARD: usize = 2000;

/// **Whether each of `places` places has weight**: all of them up to [`HEARD`], and else those of
/// as many parts as [`parts`] gives out first, with the parts beside the middle one and the one a
/// third along.
pub(super) fn heard(places: usize) -> Vec<bool> {
    if places <= HEARD {
        return vec![true; places];
    }
    let of = places.div_ceil(PART);
    let mut all = vec![false; of];
    parts(of, HEARD / PART)
        .into_iter()
        .for_each(|part| all[part] = true);
    [of / 2, of / 3]
        .into_iter()
        .for_each(|part| all[part - 1..=part + 1].fill(true));
    (0..places).map(|place| all[place / PART]).collect()
}

/// **The parts that `looks` looks fall on**, of `parts`, in the order in which they are given out:
/// the last and the first, the middle one, those a third and two thirds along, both sides of each
/// power of two from the largest down, where an address of too few bits goes wrong; the rest evenly
/// over all of them.
pub(super) fn parts(parts: usize, looks: usize) -> Vec<usize> {
    let mut all = Vec::with_capacity(looks.min(parts));
    let mut had = vec![false; parts];
    let mut take = |at: usize| {
        if at < parts && all.len() < looks && !std::mem::replace(&mut had[at], true) {
            all.push(at);
        }
        all.len()
    };
    take(parts.saturating_sub(1));
    take(0);
    take(parts / 2);
    take(parts / 3);
    let mut sure = take(2 * parts / 3);
    for k in (0..usize::BITS - 1).rev().map(|k| 1usize << k) {
        take(k);
        sure = take(k - 1);
    }
    let left = looks.min(parts) - sure;
    for i in 0..left {
        // The next one that nobody has, where the even place is taken; there is one, since `left`
        // are.
        let even = (2 * i + 1) * parts / (2 * left);
        let before = take(even);
        let mut at = even;
        while before == take(at) && before < sure + i + 1 {
            at = (at + 1) % parts;
        }
    }
    all
}

/// The places that row `row` of `request` weighs: those that it is given, and behind a window the
/// newest `window` of them. A unit may give a row the places before its window too, and the
/// operator leaves them out.
fn weighs(a: &Attention, request: &Request, row: usize) -> std::ops::Range<usize> {
    let (_, from, to) = request.rows[row];
    let window = if let Mask::Sliding(window) = a.mask {
        window.max(1)
    } else {
        to
    };
    from.max(to.saturating_sub(window))..to
}

/// **Where the heads of `request` look**: parts of the places that its last row weighs, by the
/// number of the part from place 0.
pub(super) struct Looks {
    /// In the order in which they are given out.
    parts: Vec<usize>,
    /// The first part that the last row weighs.
    first: usize,
    /// How many there are.
    pub(super) of: usize,
}

impl Looks {
    pub(super) fn of(a: &Attention, request: &Request) -> Looks {
        let seen = weighs(a, request, request.rows.len() - 1);
        let (first, of) = (
            seen.start / PART,
            seen.end.div_ceil(PART) - seen.start / PART,
        );
        let rows = request.rows.len();
        let given: usize = (0..rows)
            .map(|row| a.heads - Self::at_the_ends(a, row).iter().flatten().count())
            .sum();
        let parts = parts(of, 2 * given.max(1))
            .into_iter()
            .map(|p| first + p)
            .collect();
        Looks { parts, first, of }
    }

    /// **How many of them the rows really look at.** A part that is given to a row before its
    /// places are there is looked at by nobody: the newest one, in a step of many rows of one
    /// request.
    pub(super) fn count(&self, a: &Attention, request: &Request) -> usize {
        let all = (0..request.rows.len()).flat_map(|row| (0..a.heads).map(move |h| (row, h)));
        let at = all
            .flat_map(|(row, h)| self.places(a, request, row, h))
            .map(|place| place / PART);
        // Behind a window an early row may look at a part that the last one leaves out.
        at.filter(|part| (self.first..self.first + self.of).contains(part))
            .collect::<BTreeSet<usize>>()
            .len()
    }

    /// The heads of row `row` that look at the ends of what it sees: at the newest places, and at
    /// the oldest. Other heads in the next row. Of fewer than four heads, which no served model
    /// has, one looks there in every second row, so that some look over the window too.
    fn at_the_ends(a: &Attention, row: usize) -> [Option<usize>; 2] {
        match (a.heads, row % 4) {
            (heads @ 4.., _) => [Some(row % heads), Some((row + heads / 2) % heads)],
            (heads, 1) => [Some(row % heads), None],
            (heads, 3) => [None, Some(row % heads)],
            _ => [None, None],
        }
    }

    /// Where head `h` of row `row` stands among all heads that look over the window, row after row.
    fn of_the_others(&self, a: &Attention, row: usize, h: usize) -> usize {
        let ends = Self::at_the_ends(a, row);
        let before = ends.iter().flatten().filter(|e| **e < h).count();
        row * (a.heads - ends.iter().flatten().count()) + h - before
    }

    /// The two places at an end of what row `row` sees, where head `h` looks there. Beside the
    /// newest one stands the one behind it, which is another row's of the request, and beside the
    /// oldest the one before it, which a window has left behind; where there is none, the first
    /// place of the row's middle page. In a row that ends where the next one does, a row of a
    /// group, it is the group's first place that stands beside the newest: a kernel that leaves
    /// either out, or goes no further than the row's own place, shows in each such row.
    fn ends(&self, a: &Attention, request: &Request, row: usize, h: usize) -> Option<[usize; 2]> {
        let seen = weighs(a, request, row);
        let middle = seen.start + seen.len() / 2 / PART * PART;
        let [newest, oldest] = Self::at_the_ends(a, row);
        if newest == Some(h) {
            let same = |r: &&(usize, usize, usize)| r.2 == request.rows[row].2;
            let of_a_group = request.rows.get(row + 1).is_some_and(|next| same(&next));
            let beside = if of_a_group {
                // The rows of a group stand together, and each has its own place.
                let first = seen.end - request.rows.iter().filter(same).count();
                first.max(seen.start)
            } else if seen.end < request.places {
                seen.end
            } else {
                middle
            };
            return Some([beside, seen.end - 1]);
        }
        (oldest == Some(h)).then(|| {
            let beside = seen.start.checked_sub(1).unwrap_or(middle);
            [seen.start, beside]
        })
    }

    /// The two places that head `h` of row `row` looks at: those of [`Looks::ends`], or two of the
    /// parts that are given out. A row that does not weigh a place of its part takes another one
    /// that it weighs.
    pub(super) fn places(
        &self,
        a: &Attention,
        request: &Request,
        row: usize,
        h: usize,
    ) -> [usize; 2] {
        let seen = weighs(a, request, row);
        if let Some(ends) = self.ends(a, request, row, h) {
            return ends;
        }
        [0, 1].map(|which| {
            let look = 2 * self.of_the_others(a, row, h) + which;
            let (part, within) = (self.parts[look % self.parts.len()], (7 * look + 3) % PART);
            let own = seen.start.max(part * PART)..seen.end.min((part + 1) * PART);
            if own.is_empty() {
                seen.start + (part * PART + within) % seen.len()
            } else {
                own.start + within % own.len()
            }
        })
    }
}

/// **The name of the rows whose heads look so**: how much of the longest window is looked at, and
/// how much where least is.
///
/// # Errors
/// No request.
pub(super) fn named(a: &Attention, requests: &[Request]) -> Result<String, String> {
    let of = |r: &Request| {
        let looks = Looks::of(a, r);
        (looks.count(a, r), looks.of)
    };
    let all: Vec<(usize, usize)> = requests.iter().map(of).collect();
    let (seen, of) = all
        .iter()
        .copied()
        .max_by_key(|(_, of)| *of)
        .ok_or("no request")?;
    // Another request may have fewer rows, and so fewer looks, in a window that is nearly as long.
    let (least, of_it) = all
        .iter()
        .copied()
        .min_by(|(a, m), (b, n)| (a * n).cmp(&(b * m)))
        .ok_or("no request")?;
    Ok(format!(
        "spread, {seen} of {of} parts of 16 places looked at in the longest window, {least} of {of_it} where least are"
    ))
}

/// **The numbers of `request`**: a key is a sign at each element, so that no two are alike, and a
/// query is the sum of the two keys that it looks at. The two get one weight each, and the values
/// have signs and sizes of their own, so a page beside the right one gives another result.
pub(super) fn spread(a: &Attention, request: &Request, seed: u64) -> AttentionNumbers {
    let (dim, member, group) = (
        a.dim,
        a.kv_heads * a.dim,
        (a.heads / a.kv_heads.max(1)).max(1),
    );
    let key = |j: usize, i: usize| {
        if number(&[seed, 11, request.id, j as u64, i as u64]) < 0.0 {
            -1.0
        } else {
            1.0
        }
    };
    let value = |j: usize, i: usize| {
        let x = number(&[seed, 12, request.id, j as u64, i as u64]);
        x.signum() * (0.5 + x.abs())
    };
    let looks = Looks::of(a, request);
    // A score is `sum_e q_e k_e / root`.
    let size = PEAK * (a.divisor as f64).sqrt() / dim as f64;
    let query = |row: usize| -> Vec<f64> {
        let head = |h: usize| {
            let at = looks.places(a, request, row, h);
            (0..dim)
                .map(move |e| size * at.iter().map(|j| key(*j, h / group * dim + e)).sum::<f64>())
        };
        (0..a.heads).flat_map(head).collect()
    };
    AttentionNumbers {
        q: EvenRows::made(request.rows.len(), a.heads * dim, query),
        k: EvenRows::made(request.places, member, |j| {
            (0..member).map(|i| key(j, i)).collect()
        }),
        v: EvenRows::made(request.places, member, |j| {
            (0..member).map(|i| value(j, i)).collect()
        }),
    }
}

#[cfg(test)]
#[path = "looks_tests.rs"]
mod tests;
