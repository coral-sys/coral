//! **The plain mistakes of the turn of neighbouring pairs**: its cosines and sines from a position
//! and frequencies (`coral/turn-cos`, `coral/turn-sin`), the turn of a head's values `2 i` and
//! `2 i + 1` by angle `i` (`coral/rotate-pairs`), and that turn taken back
//! (`coral/unrotate-pairs`).
use super::{tensor, Items, Mistake};
use crate::oracle::Members;
use crate::policy::mistakes::{Required, When, ALWAYS, ITEMS};

/// The cosines' list.
pub const COSINES: &[Mistake] = &[
    Mistake {
        name: "sine-for-cosine",
        wrong: |_, i| angles(i, 0.0, 0, f64::sin),
    },
    Mistake {
        name: "next-position",
        wrong: |_, i| angles(i, 1.0, 0, f64::cos),
    },
    Mistake {
        name: "frequency-of-the-next-pair",
        wrong: |_, i| angles(i, 0.0, 1, f64::cos),
    },
];

/// The sines' list.
pub const SINES: &[Mistake] = &[
    Mistake {
        name: "cosine-for-sine",
        wrong: |_, i| angles(i, 0.0, 0, f64::cos),
    },
    Mistake {
        name: "next-position",
        wrong: |_, i| angles(i, 1.0, 0, f64::sin),
    },
    Mistake {
        name: "frequency-of-the-next-pair",
        wrong: |_, i| angles(i, 0.0, 1, f64::sin),
    },
];

/// The turn's list.
pub const PAIRS: &[Mistake] = &[
    Mistake {
        name: "not-turned",
        wrong: |_, i| Ok(tensor(i.own(), 0)?.to_vec()),
    },
    Mistake {
        name: "turned-the-other-way",
        wrong: |w, i| turn(w, i.own(), i.own(), 2, |x, y, c, s| x * c - y * s),
    },
    Mistake {
        name: "cosine-and-sine-exchanged",
        wrong: |w, i| turn(w, i.own(), i.own(), 2, |x, y, c, s| x * s + y * c),
    },
    // Value `i` with value `i + dim / 2`, the other common order of a head.
    Mistake {
        name: "halves-paired",
        wrong: |w, i| {
            turn(w, i.own(), i.own(), w[2] as usize, |x, y, c, s| {
                x * c + y * s
            })
        },
    },
    Mistake {
        name: "next-rows-angles",
        wrong: |w, i| turn(w, i.own(), i.next()?, 2, |x, y, c, s| x * c + y * s),
    },
];

/// What a kernel that takes a turn back has to refuse.
pub const BACK_REQUIRED: &[Required] = &[
    ("not-turned", ALWAYS),
    ("turned-the-other-way", ALWAYS),
    ("cosine-and-sine-exchanged", ALWAYS),
    ("halves-paired", &[When::Above(1, 2)]),
    ("next-rows-angles", ITEMS),
];

/// The list of the turn taken back.
pub const BACK: &[Mistake] = &[
    PAIRS[0],
    Mistake {
        name: "turned-the-other-way",
        wrong: |w, i| back(w, i.own(), i.own(), 2, |x, y, c, s| x * c + y * s),
    },
    Mistake {
        name: "cosine-and-sine-exchanged",
        wrong: |w, i| back(w, i.own(), i.own(), 2, |x, y, c, s| x * s - y * c),
    },
    Mistake {
        name: "halves-paired",
        wrong: |w, i| {
            back(w, i.own(), i.own(), w[1] as usize, |x, y, c, s| {
                x * c - y * s
            })
        },
    },
    Mistake {
        name: "next-rows-angles",
        wrong: |w, i| back(w, i.own(), i.next()?, 2, |x, y, c, s| x * c - y * s),
    },
];

/// [`turn`] by the words of a turn taken back, whose heads are those of one place.
fn back(
    words: &[u64],
    of: &[Members<'_>],
    angles: &[Members<'_>],
    run: usize,
    f: fn(f64, f64, f64, f64) -> f64,
) -> Result<Vec<f64>, String> {
    let &[heads, dim, format] = words else {
        return Err("not the words of a turn taken back".into());
    };
    turn(&[1, heads, dim, format], of, angles, run, f)
}

/// `f` of each of the item's positions, `later` more, times each frequency, the one `past` it,
/// after the last the first.
fn angles(
    items: &Items<'_>,
    later: f64,
    past: usize,
    f: fn(f64) -> f64,
) -> Result<Vec<f64>, String> {
    let (positions, by) = (tensor(items.own(), 0)?, tensor(items.own(), 1)?);
    let of = |p: &f64| {
        (0..by.len())
            .map(|i| f((p + later) * by[(i + past) % by.len()]))
            .collect::<Vec<_>>()
    };
    Ok(positions.iter().flat_map(of).collect())
}

/// Each value of the heads of `of` by `f`: from the value, its partner with the partner's sign, and
/// the pair's cosine and sine of `angles`. A head's pairs lie in runs of `run` values, of which the
/// first half pairs with the second: 2 for neighbours.
fn turn(
    words: &[u64],
    of: &[Members<'_>],
    angles: &[Members<'_>],
    run: usize,
    f: fn(f64, f64, f64, f64) -> f64,
) -> Result<Vec<f64>, String> {
    let (x, cos, sin) = (tensor(of, 0)?, tensor(angles, 1)?, tensor(angles, 2)?);
    let &[places, heads, dim, _] = words else {
        return Err("not the words of a turn of pairs".into());
    };
    let (row, dim) = ((heads * dim) as usize, dim as usize);
    if x.len() != places as usize * row
        || cos.len() != places as usize * (dim / 2)
        || cos.len() != sin.len()
    {
        return Err(format!(
            "{} values and {} cosines for words {words:?}",
            x.len(),
            cos.len()
        ));
    }
    let one = |(e, &own): (usize, &f64)| {
        let (d, half) = (e % dim, run / 2);
        let (first, pair) = (d % run < half, d / run * half + d % half);
        let at = e / row * (dim / 2) + pair;
        let partner = if first { -x[e + half] } else { x[e - half] };
        f(own, partner, cos[at], sin[at])
    };
    Ok(x.iter().enumerate().map(one).collect())
}

#[cfg(test)]
#[path = "turn_tests.rs"]
mod tests;
