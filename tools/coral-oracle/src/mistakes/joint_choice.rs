//! **The mistakes of a choice out of what several parts found** (`coral/choice-of-parts`): others
//! are chosen, or the right ones stand in another order.
use super::Mistake;
use crate::oracle::joint_choice::read;
use crate::oracle::Members;
use crate::policy::mistakes::{Required, When, ALWAYS, ITEMS};

/// More parts than one.
const PARTS: &[When] = &[When::Above(0, 1)];

/// What a kernel has to refuse.
pub const REQUIRED: &[Required] = &[
    ("one-too-few-chosen", ALWAYS),
    ("scores-left-out", PARTS),
    ("last-part-left-out", PARTS),
    ("higher-place-of-equal-scores", PARTS),
    ("in-the-order-of-the-scores", &[When::Above(1, 1)]),
    ("a-place-without-an-entry-taken", PARTS),
    ("next-rows-parts", ITEMS),
];

/// The wrong function of each.
pub const MISTAKES: &[Mistake] = &[
    Mistake {
        name: "one-too-few-chosen",
        wrong: |w, i| chosen(w, i.own(), |of| Wrong { fewer: 1, ..of }),
    },
    Mistake {
        name: "scores-left-out",
        wrong: |w, i| {
            chosen(w, i.own(), |of| Wrong {
                score: |_| 0.0,
                ..of
            })
        },
    },
    Mistake {
        name: "last-part-left-out",
        wrong: |w, i| {
            chosen(w, i.own(), |of| Wrong {
                parts: of.parts - 1,
                ..of
            })
        },
    },
    Mistake {
        name: "higher-place-of-equal-scores",
        wrong: |w, i| chosen(w, i.own(), |of| Wrong { higher: true, ..of }),
    },
    Mistake {
        name: "in-the-order-of-the-scores",
        wrong: |w, i| {
            chosen(w, i.own(), |of| Wrong {
                by_place: false,
                ..of
            })
        },
    },
    Mistake {
        name: "a-place-without-an-entry-taken",
        wrong: |w, i| {
            chosen(w, i.own(), |of| Wrong {
                nobodys: true,
                ..of
            })
        },
    },
    Mistake {
        name: "next-rows-parts",
        wrong: |w, i| chosen(w, i.next()?, |of| of),
    },
];

/// How a wrong kernel chooses.
struct Wrong {
    /// The parts that it looks at.
    parts: usize,
    /// What it takes for a score.
    score: fn(f64) -> f64,
    /// Whether the last of equal scores goes first.
    higher: bool,
    /// Whether it leaves the chosen ones in the order of their places.
    by_place: bool,
    /// Whether it takes a place at which no entry stands.
    nobodys: bool,
    /// How many fewer it chooses than it should.
    fewer: usize,
}

/// What a kernel gives that is right but for what `wrong` changes.
fn chosen(
    words: &[u64],
    args: &[Members<'_>],
    wrong: fn(Wrong) -> Wrong,
) -> Result<Vec<f64>, String> {
    let op = read(words)?;
    let how = wrong(Wrong {
        parts: op.parts,
        score: |s| s,
        higher: false,
        by_place: true,
        nobodys: false,
        fewer: 0,
    });
    let told = op.told(args)?;
    let places: Vec<(f64, f64)> = told[..how.parts]
        .iter()
        .flat_map(|part| part[..op.chosen].iter().zip(&part[op.chosen..]))
        .map(|(id, s)| (*id, (how.score)(*s) + 0.0))
        .collect();
    let mut taken: Vec<usize> = (0..places.len())
        .filter(|c| how.nobodys || places[*c].0 >= 0.0)
        .collect();
    taken.sort_by(|a, b| {
        let first = if how.higher { b.cmp(a) } else { a.cmp(b) };
        places[*b].1.total_cmp(&places[*a].1).then(first)
    });
    taken.truncate(op.chosen - how.fewer);
    if how.by_place {
        taken.sort_unstable();
    }
    let mut ids: Vec<f64> = taken.into_iter().map(|c| places[c].0).collect();
    ids.resize(op.chosen, -1.0);
    Ok(ids)
}
