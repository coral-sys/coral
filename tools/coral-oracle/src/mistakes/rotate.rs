//! The plain mistakes of `coral/rotate`: heads of width `d`, whose first half is turned with the
//! second by one row of cosines and one of sines.
//!
//! Not listed: another base of the angles and a stretch left out. The kernel takes the cosines and
//! sines as inputs; their table is made and checked entry by entry in `coral_plan_schema::rope`.

use super::{tensor, Items, Mistake};
use crate::oracle::Members;

/// **The list** of mistakes that a test of a kernel must refuse.
pub const MISTAKES: &[Mistake] = &[
    Mistake {
        name: "not-turned",
        wrong: |w, i| turn(w, i.own(), i.own(), |x| x.own),
    },
    Mistake {
        name: "turned-the-other-way",
        wrong: |w, i| turn(w, i.own(), i.own(), |x| x.own * x.cos - x.partner() * x.sin),
    },
    Mistake {
        name: "cosine-and-sine-exchanged",
        wrong: |w, i| turn(w, i.own(), i.own(), |x| x.own * x.sin + x.partner() * x.cos),
    },
    Mistake {
        name: "neighbours-paired",
        wrong: neighbours,
    },
    // The rows of a request stand at successive positions, so this is the next position's angle.
    Mistake {
        name: "next-rows-angles",
        wrong: |w, i| turn(w, i.own(), i.next()?, right),
    },
];

/// What the table of mistakes asks beside the list.
pub const MORE: &[Mistake] = &[
    Mistake {
        name: "sine-term-left-out",
        wrong: |w, i| turn(w, i.own(), i.own(), |x| x.own * x.cos),
    },
    Mistake {
        name: "second-half-subtracts",
        wrong: |w, i| turn(w, i.own(), i.own(), |x| x.own * x.cos - x.other * x.sin),
    },
    Mistake {
        name: "angles-of-the-pairs-first-row",
        wrong: pairs_first,
    },
];

/// One element with what its result takes.
struct At {
    own: f64,
    /// The element half a head away.
    other: f64,
    cos: f64,
    sin: f64,
    /// Whether it lies in the head's first half.
    first: bool,
}

impl At {
    /// What the sine multiplies.
    fn partner(&self) -> f64 {
        if self.first {
            -self.other
        } else {
            self.other
        }
    }
}

/// The right element.
fn right(x: At) -> f64 {
    x.own * x.cos + x.partner() * x.sin
}

/// Every element of the heads of `of` by `f`, with the cosines and sines of `angles`.
fn turn(
    w: &[u64],
    of: &[Members<'_>],
    angles: &[Members<'_>],
    f: fn(At) -> f64,
) -> Result<Vec<f64>, String> {
    let (x, cos, sin, dim) = (
        tensor(of, 0)?,
        tensor(angles, 1)?,
        tensor(angles, 2)?,
        w[2] as usize,
    );
    let half = dim / 2;
    let one = |(i, &own): (usize, &f64)| {
        let (head, d) = (i - i % dim, i % dim);
        f(At {
            own,
            other: x[head + (d + half) % dim],
            cos: cos[d],
            sin: sin[d],
            first: d < half,
        })
    };
    Ok(x.iter().enumerate().map(one).collect())
}

/// Elements `2 k` and `2 k + 1` turned as a pair by angle `k`: the other common order of a head.
fn neighbours(w: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    let of = items.own();
    let (x, cos, sin, dim) = (
        tensor(of, 0)?,
        tensor(of, 1)?,
        tensor(of, 2)?,
        w[2] as usize,
    );
    let one = |(i, &own): (usize, &f64)| {
        let k = i % dim / 2;
        let partner = if i % 2 == 0 { -x[i + 1] } else { x[i - 1] };
        own * cos[k] + partner * sin[k]
    };
    Ok(x.iter().enumerate().map(one).collect())
}

/// A block that holds two rows and reads the angles of its first one for both.
fn pairs_first(w: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    if items.next().is_err() {
        return Err("the case has one judged item, so no block holds two rows".into());
    }
    let first = items
        .item(items.number() & !1)
        .ok_or("the first row of the pair is not judged")?;
    turn(w, items.own(), first, right)
}
