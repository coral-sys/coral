//! The plain mistakes of `coral/sample`: the pick of a sampler with one fault, drawn as the served
//! one draws ([`crate::oracle::race`]).
//!
//! Every cut keeps the first tokens in rank order, so a wrong cut is another count of them
//! (`Row::kept`).
//!
//! The operator says which tokens a pick may be and not which of them it is. So its judge can
//! refuse a pick that a cut should have left out, and never one that is drawn wrongly among the
//! kept ones. The second kind is refused by the edge cases alone: a token that the row's stream was
//! chosen for must be drawn (the tester's `near_cut`).

use super::{tensor, Items, Mistake};
use crate::oracle::race::{winner, DrawWords};
use crate::oracle::sample::{f32_value, first_max, min_p_value, rank_order, SampleSettings, NO_PICK};
use crate::oracle::{int_at, Members};

/// **The list** of mistakes that a test of a kernel must refuse.
pub const MISTAKES: &[Mistake] = &[
    Mistake {
        name: "temperature-left-out",
        wrong: |_, i| pick(i, |f| (f.cut_temperature, f.draw_temperature) = (1.0, 1.0)),
    },
    Mistake {
        name: "top-k-one-more",
        wrong: |_, i| pick(i, |f| f.top_k = f.top_k.map(|k| k + 1)),
    },
    Mistake {
        name: "top-p-one-entry-late",
        wrong: |_, i| pick(i, |f| f.top_p_moved = 1),
    },
    Mistake {
        name: "min-p-left-out",
        wrong: |_, i| pick(i, |f| f.min_p = 0.0),
    },
    Mistake {
        name: "next-rows-scores",
        wrong: |_, i| drawn(i.next()?, i.own(), i.own(), usize::MAX, |_| ()),
    },
    Mistake {
        name: "next-rows-draw",
        wrong: |_, i| drawn(i.own(), i.own(), i.next()?, usize::MAX, |_| ()),
    },
];

/// What the table of mistakes asks beside the list.
pub const MORE: &[Mistake] = &[
    Mistake {
        name: "temperature-multiplied",
        wrong: |_, i| {
            pick(i, |f| {
                (f.cut_temperature, f.draw_temperature) =
                    (1.0 / f.cut_temperature, 1.0 / f.draw_temperature)
            })
        },
    },
    Mistake {
        name: "top-k-left-out",
        wrong: |_, i| pick(i, |f| f.top_k = None),
    },
    Mistake {
        name: "top-p-left-out",
        wrong: |_, i| pick(i, |f| f.top_p = 1.0),
    },
    Mistake {
        name: "top-p-of-all-tokens",
        wrong: |_, i| pick(i, |f| f.top_p_of_all = true),
    },
    Mistake {
        name: "min-p-one-entry-late",
        wrong: |_, i| pick(i, |f| f.min_p_moved = 1),
    },
    Mistake {
        name: "min-p-of-the-whole-weight",
        wrong: |_, i| pick(i, |f| f.min_p_of_all = true),
    },
    Mistake {
        name: "greedy-takes-the-last-largest",
        wrong: last_largest,
    },
    Mistake {
        name: "ties-cut-from-the-front",
        wrong: |_, i| pick(i, |f| f.ties_from_the_end = true),
    },
    // 1,024 threads step through 128,256 tokens: 125 steps each, and one more for the first 256.
    Mistake {
        name: "last-step-over-the-tokens-left-out",
        wrong: |w, i| pick_over(i, (w[0] - w[0] % THREADS) as usize, |_| ()),
    },
    Mistake {
        name: "next-rows-settings",
        wrong: |_, i| drawn(i.own(), i.next()?, i.own(), usize::MAX, |_| ()),
    },
    Mistake {
        name: "top-k-one-less",
        wrong: |_, i| pick(i, |f| f.top_k = f.top_k.map(|k| k - 1)),
    },
    Mistake {
        name: "top-p-one-entry-early",
        wrong: |_, i| pick(i, |f| f.top_p_moved = -1),
    },
    Mistake {
        name: "min-p-one-entry-early",
        wrong: |_, i| pick(i, |f| f.min_p_moved = -1),
    },
    Mistake {
        name: "temperature-left-out-of-the-draw",
        wrong: |_, i| pick(i, |f| f.draw_temperature = 1.0),
    },
    Mistake {
        name: "always-the-largest",
        wrong: |_, i| pick(i, |f| f.top_k = Some(1)),
    },
    Mistake {
        name: "scores-left-out-of-the-draw",
        wrong: |_, i| pick(i, |f| f.draw_temperature = f64::INFINITY),
    },
    Mistake {
        name: "next-positions-draw",
        wrong: |_, i| pick(i, |f| f.at.position += 1),
    },
    // The seed's low and high half in each other's place: another stream.
    Mistake {
        name: "streams-halves-exchanged",
        wrong: |_, i| pick(i, |f| f.at.key.swap(0, 1)),
    },
];

/// The threads of the served sampler.
const THREADS: u64 = 1024;

/// **What a sampler draws by**, for a mistake to change.
struct Faulty {
    /// The temperature of the weights that the cuts read, and that of the draw.
    cut_temperature: f64,
    draw_temperature: f64,
    /// `None`: no cut.
    top_k: Option<usize>,
    /// 1 and more: no cut. By how many entries its end is moved, where it cuts.
    top_p: f64,
    top_p_moved: isize,
    /// Its mass is a share of all tokens' and not of those that the cuts before it left.
    top_p_of_all: bool,
    /// 0: no cut. As top-p's.
    min_p: f64,
    min_p_moved: isize,
    /// Its threshold is a share of all tokens' weight and not of the largest one.
    min_p_of_all: bool,
    /// Equal scores ranked from the last index on.
    ties_from_the_end: bool,
    at: DrawWords,
}

/// `n` moved by `by`, where the cut leaves some of `of` out; never past them, and 0 at the least.
fn moved(n: usize, of: usize, by: isize) -> usize {
    if n < of {
        n.saturating_add_signed(by).min(of)
    } else {
        n
    }
}

impl Faulty {
    /// How many tokens of `weights`, in rank order, the cuts keep.
    fn kept(&self, weights: &[f64]) -> usize {
        let all: f64 = weights.iter().sum();
        let floor = self.min_p * if self.min_p_of_all { all } else { 1.0 };
        let over = if self.min_p > 0.0 {
            weights.partition_point(|w| *w >= floor)
        } else {
            weights.len()
        };
        let over = moved(over, weights.len(), self.min_p_moved);
        let left = self.top_k.map_or(over, |k| k.min(over));
        if self.top_p >= 1.0 {
            return left;
        }
        let target = self.top_p
            * if self.top_p_of_all {
                all
            } else {
                weights[..left].iter().sum()
            };
        // The tokens whose weight ranked above them is below the target.
        let above = weights[..left].iter().scan(0.0, |sum, w| {
            let before = *sum;
            *sum += w;
            Some(before)
        });
        moved(
            above.take_while(|a| *a < target).count(),
            left,
            self.top_p_moved,
        )
    }
}

/// [`drawn`] with the asked row's own scores, settings and draw.
fn pick(items: &Items<'_>, fault: impl Fn(&mut Faulty)) -> Result<Vec<f64>, String> {
    pick_over(items, usize::MAX, fault)
}

/// **The sampler with no fault**: its test holds it to the reference's own draw. A right kernel's
/// pick is made by it where one has to be stored, since a draw has no one exact value.
pub(crate) fn no_mistake(_: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    pick(items, |_| ())
}

/// [`pick`] over the first `tokens` tokens alone.
fn pick_over(
    items: &Items<'_>,
    tokens: usize,
    fault: impl Fn(&mut Faulty),
) -> Result<Vec<f64>, String> {
    drawn(items.own(), items.own(), items.own(), tokens, fault)
}

/// **The pick of a sampler with `fault`**: the scores of `scores`, the four settings of `settings`,
/// the stream, flag and position of `draw`. A row that is greedy or that has no candidate is as the
/// operator says.
fn drawn(
    scores: &[Members<'_>],
    settings: &[Members<'_>],
    draw: &[Members<'_>],
    tokens: usize,
    fault: impl Fn(&mut Faulty),
) -> Result<Vec<f64>, String> {
    let row = tensor(scores, 0)?;
    let row = &row[..row.len().min(tokens)];
    let s = SampleSettings::from_integers(tensor(settings, 1)?)?;
    let top = first_max(row).ok_or("a row of no score")?;
    if s.greedy() {
        return Ok(vec![top as f64]);
    }
    if s.no_candidate() {
        return Ok(vec![NO_PICK as f64]);
    }
    let words = tensor(draw, 1)?;
    let position = tensor(draw, 2)?.first().copied().ok_or("no position")?;
    let word = |i: usize| -> Result<u32, String> {
        u32::try_from(int_at(words[i])?).map_err(|_| format!("settings word {i} is not 32 bits"))
    };
    let position = u64::try_from(int_at(position)?).map_err(|_| "a position below 0")?;
    let t = f32_value(s.temperature);
    let mut f = Faulty {
        cut_temperature: t,
        draw_temperature: t,
        top_k: (s.top_k > 0 && s.top_k < 0x8000_0000).then_some(s.top_k as usize),
        top_p: f32_value(s.top_p),
        top_p_moved: 0,
        top_p_of_all: false,
        min_p: min_p_value(s.min_p),
        min_p_moved: 0,
        min_p_of_all: false,
        ties_from_the_end: false,
        at: DrawWords {
            key: [word(4)?, word(5)?],
            seeded: word(6)?,
            position,
        },
    };
    fault(&mut f);
    let mut order = rank_order(row);
    if f.ties_from_the_end {
        order.sort_by(|&a, &c| {
            row[c]
                .partial_cmp(&row[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(c.cmp(&a))
        });
    }
    let weights: Vec<f64> = order
        .iter()
        .map(|&j| ((row[j] - row[top]) / f.cut_temperature).exp())
        .collect();
    let mut keep = vec![false; row.len()];
    order[..f.kept(&weights)]
        .iter()
        .for_each(|&j| keep[j] = true);
    let pick = winner(row, f.draw_temperature, f.at, &|j| keep[j])
        .map_or(NO_PICK as f64, |(j, _)| j as f64);
    Ok(vec![pick])
}

/// A greedy pick that goes on to an equal score behind the first one.
fn last_largest(_: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    let (row, s) = (
        tensor(items.own(), 0)?,
        SampleSettings::from_integers(tensor(items.own(), 1)?)?,
    );
    if !s.greedy() {
        return pick(items, |_| ());
    }
    let top = row[first_max(row).ok_or("a row of no score")?];
    Ok(vec![row
        .iter()
        .rposition(|x| *x == top)
        .map_or(NO_PICK as f64, |j| j as f64)])
}
