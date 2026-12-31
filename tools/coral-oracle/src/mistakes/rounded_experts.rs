//! **The mistakes of DeepSeek-V4's experts** (`coral/rounded-experts` and the one with a product
//! beside it): each is the operator's own way ([`RIGHT`]) with one step another, or another choice.
use super::{Items, Mistake};
use crate::oracle::rounded_experts::{of_words, ExpertsTaken, ExpertSteps, RIGHT};
use crate::policy::mistakes::{Required, When, ALWAYS, ITEMS};

/// What a kernel has to refuse.
pub const REQUIRED: &[Required] = &[
    ("gate-and-up-exchanged", ALWAYS),
    ("next-experts-matrix", &[When::Above(10, 1)]),
    ("next-rows-input", ITEMS),
    ("absent-expert-counts-as-the-first", &[When::Over(0, 10)]),
    ("share-of-the-next-choice", &[When::Above(1, 1)]),
    ("last-choice-left-out", ALWAYS),
    ("gate-not-cut", ALWAYS),
    ("up-not-cut", ALWAYS),
    ("gate-cut-below-too", ALWAYS),
    ("least-scale-of-the-kept-rows", &[When::Above(7, 22)]),
    ("inner-least-scale-of-the-input", ALWAYS),
    ("weights-scale-of-the-next-block", ALWAYS),
];

/// The row's own choice.
const OWN: ExpertsTaken = |_, places, shares| (places, shares.to_vec());

/// The result of the item's own row by `steps`, with the choice `chosen`.
fn by(
    w: &[u64],
    items: &Items<'_>,
    steps: ExpertSteps,
    chosen: ExpertsTaken,
) -> Result<Vec<f64>, String> {
    of_words(w)?.wrong(items.own(), &steps, chosen, true)
}

/// The wrong function of each.
pub const MISTAKES: &[Mistake] = &[
    Mistake {
        name: "gate-and-up-exchanged",
        wrong: |w, i| {
            let steps = ExpertSteps {
                exchanged: true,
                ..RIGHT
            };
            by(w, i, steps, OWN)
        },
    },
    Mistake {
        name: "next-experts-matrix",
        wrong: |w, i| {
            by(w, i, RIGHT, |op, places, shares| {
                let next = |p: Option<usize>| p.map(|p| (p + 1) % op.count);
                (places.into_iter().map(next).collect(), shares.to_vec())
            })
        },
    },
    Mistake {
        name: "next-rows-input",
        wrong: |w, i| {
            let mut args = i.own().to_vec();
            args[0] = i.next()?[0].clone();
            of_words(w)?.wrong(&args, &RIGHT, OWN, true)
        },
    },
    Mistake {
        name: "absent-expert-counts-as-the-first",
        wrong: |w, i| {
            by(w, i, RIGHT, |_, places, shares| {
                let first = |p: Option<usize>| p.or(Some(0));
                (places.into_iter().map(first).collect(), shares.to_vec())
            })
        },
    },
    Mistake {
        name: "share-of-the-next-choice",
        wrong: |w, i| {
            by(w, i, RIGHT, |_, places, shares| {
                let mut next = shares.to_vec();
                next.rotate_left(1);
                (places, next)
            })
        },
    },
    Mistake {
        name: "last-choice-left-out",
        wrong: |w, i| {
            by(w, i, RIGHT, |_, mut places, shares| {
                if let Some(last) = places.last_mut() {
                    *last = None;
                }
                (places, shares.to_vec())
            })
        },
    },
    Mistake {
        name: "gate-not-cut",
        wrong: |w, i| {
            let steps = ExpertSteps {
                gate: |x, _| x,
                ..RIGHT
            };
            by(w, i, steps, OWN)
        },
    },
    Mistake {
        name: "up-not-cut",
        wrong: |w, i| {
            let steps = ExpertSteps {
                up: |x, _| x,
                ..RIGHT
            };
            by(w, i, steps, OWN)
        },
    },
    // The operator cuts a gate above alone.
    Mistake {
        name: "gate-cut-below-too",
        wrong: |w, i| {
            let steps = ExpertSteps {
                gate: |x, limit| x.clamp(-limit, limit),
                ..RIGHT
            };
            by(w, i, steps, OWN)
        },
    },
    // The one of the rows that are kept, and the authors' for every row: 2^-22.
    Mistake {
        name: "least-scale-of-the-kept-rows",
        wrong: |w, i| {
            let steps = ExpertSteps {
                least: Some(22),
                ..RIGHT
            };
            by(w, i, steps, OWN)
        },
    },
    // The largest number counts as 10^-10 at least, as in the rounding of a row, and not as 448
    // times 10^-30.
    Mistake {
        name: "inner-least-scale-of-the-input",
        wrong: |w, i| {
            let steps = ExpertSteps {
                inner_form: 0,
                ..RIGHT
            };
            by(w, i, steps, OWN)
        },
    },
    Mistake {
        name: "weights-scale-of-the-next-block",
        wrong: |w, i| {
            let steps = ExpertSteps {
                scale_off: 1,
                ..RIGHT
            };
            by(w, i, steps, OWN)
        },
    },
];

/// The result where a loop leaves out as many of its first and last numbers as `lost` says
/// ([`ExpertSteps::lost`]).
fn short(w: &[u64], items: &Items<'_>, lost: [usize; 4]) -> Result<Vec<f64>, String> {
    let steps = ExpertSteps { lost, ..RIGHT };
    by(w, items, steps, OWN)
}

const FIRST_NUMBER: Mistake = Mistake {
    name: "first-number-left-out",
    wrong: |w, i| short(w, i, [1, 0, 0, 0]),
};
const LAST_NUMBER: Mistake = Mistake {
    name: "last-number-left-out",
    wrong: |w, i| short(w, i, [0, 1, 0, 0]),
};
const FIRST_INSIDE: Mistake = Mistake {
    name: "first-inner-number-left-out",
    wrong: |w, i| short(w, i, [0, 0, 1, 0]),
};
const LAST_INSIDE: Mistake = Mistake {
    name: "last-inner-number-left-out",
    wrong: |w, i| short(w, i, [0, 0, 0, 1]),
};

/// Mistakes of a loop's ends, each of one number of thousands: a test of the rows asks them, and no
/// contract is asked. The rows in which they show are laid for each contract all the same, so a
/// kernel with one of them is refused.
pub const LOST: &[Mistake] = &[FIRST_NUMBER, LAST_NUMBER, FIRST_INSIDE, LAST_INSIDE];

/// The same of the operator with a product beside the experts, and the product left out.
pub const LOST_AND_PRODUCT: &[Mistake] = &[
    FIRST_NUMBER,
    LAST_NUMBER,
    FIRST_INSIDE,
    LAST_INSIDE,
    Mistake {
        name: "product-beside-left-out",
        wrong: |w, i| of_words(w)?.wrong(i.own(), &RIGHT, OWN, false),
    },
];
