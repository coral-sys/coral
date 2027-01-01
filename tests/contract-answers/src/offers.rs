//! **Which sizes a contract offers** ([`offers`]). A catalog asks a contract's `variant` at each
//! step size of a server and drops the size without a word where that refuses it, so a size that
//! one form offers and another does not is seen by no plan and no start that has no use for it yet.
//! A size that `variant` takes may still be refused by `contract`, which a plan's kernel is built
//! of: the first form said how far a launch reaches there alone. Such a size is offered and nothing
//! is ever built of it, so each stands with its word on that.
use crate::{beside, digest, name_of, AskedRow, ContractText};
use std::collections::{BTreeMap, BTreeSet};
use std::panic::{catch_unwind, AssertUnwindSafe};

/// The rows of a step, those of every served step among them.
const ROWS: [i64; 40] = [
    1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16, 20, 23, 24, 31, 32, 48, 64, 96, 104, 128, 192, 256, 384,
    512, 640, 768, 1_024, 1_536, 2_048, 3_072, 4_096, 6_144, 8_192, 12_288, 16_384, 24_576, 32_768,
    49_152, 65_536,
];

/// At which sizes a contract is asked beside the numbers of rows, which are always all of `ROWS`.
#[derive(Clone, Copy, Debug)]
pub struct SizeGrid {
    /// The requests of a step.
    requests: &'static [i64],
    /// Whether every other size, as the pages of a pool, is asked at the least that a row takes
    /// too, and not at the most alone.
    least: bool,
}

/// What `contract-judge write` and `hold` ask: some seven minutes of one processor for all
/// contracts.
pub const WHOLE: SizeGrid = SizeGrid {
    requests: &[
        1, 2, 3, 4, 7, 8, 15, 16, 23, 24, 31, 32, 64, 128, 256, 1_024,
    ],
    least: true,
};

/// What the list of this tree has a digest of ([`crate::offered`]): fewer, for a test asks them
/// before a merge.
pub const PINNED: SizeGrid = SizeGrid {
    requests: &[1, 3, 32],
    least: false,
};

/// How many numbers a size takes at the least that goes by the rows, as a count of blocks does.
const WINDOW: usize = 9;

/// The most rows of any step. A size of more goes by the rows, or counts the pages of a pool.
const MOST_ROWS: i64 = 16_384;

/// Each row and its sizes that a contract offers, and whether it can be built there.
pub type Offers = BTreeMap<(u64, Vec<i64>), bool>;

/// Whether a catalog has an entry of `row` of the contract `name` at the step size `args`.
pub fn is_offered(name: &str, row: u64, args: &[i64]) -> bool {
    let asked = || beside::is_offered(name, row, args);
    catch_unwind(AssertUnwindSafe(asked)).unwrap_or(false)
}

/// Whether a contract can be built of `row` of `text` at the step size `args`.
pub fn is_built(text: &ContractText, row: u64, args: &[i64]) -> bool {
    let built = || (text.2)(row, args).is_some();
    catch_unwind(AssertUnwindSafe(built)).unwrap_or(false)
}

/// The numbers of `of` that are no more than the most, and both numbers of `ends`: the most of any
/// row, and that of the row that is asked. A row of a smaller form refuses the first alone.
fn up_to(of: &[i64], (most, own): (i64, i64)) -> impl Iterator<Item = i64> + Clone + '_ {
    let below = of.iter().copied().filter(move |n| *n < most);
    below.chain([most, own.min(most)])
}

/// The rows and the requests of a step in the places `at` of `args`: each number of rows with each
/// of requests, for the first of `at` is the rows of some contracts and the requests of others.
/// `most` has the two ends of each size ([`up_to`]).
fn steps(args: &[i64], at: &[usize], most: &[(i64, i64)], requests: &[i64]) -> BTreeSet<Vec<i64>> {
    let with = |all: &[(usize, i64)]| {
        let mut args = args.to_vec();
        all.iter().for_each(|(i, n)| args[*i] = *n);
        args
    };
    match *at {
        [] => [args.to_vec()].into(),
        [i] => up_to(&ROWS, most[i]).map(|n| with(&[(i, n)])).collect(),
        [i, j, ..] => {
            let pairs = |rows: usize, asking: usize| {
                up_to(&ROWS, most[rows]).flat_map(move |n| {
                    up_to(requests, most[asking]).map(move |m| [(rows, n), (asking, m)])
                })
            };
            let all = pairs(i, j).chain(pairs(j, i));
            all.map(|p| with(&p)).collect()
        }
    }
}

/// **All that `text` offers** at the step sizes of `grid`, with every other size, as the pages of a
/// pool, at the most and the least that the row takes by `asked`. `most` is the most of each size,
/// by the card's table. What `known` says of a size is not asked again.
pub fn offers(
    text: &ContractText,
    most: Option<&[i64]>,
    asked: &[AskedRow],
    known: &Offers,
    grid: SizeGrid,
) -> Offers {
    let rows = (0..text.3).map(|row| offers_of_row(text, row, most, asked, known, grid));
    rows.flatten().collect()
}

/// What `row` of `text` offers, as [`offers()`] has it for all.
pub fn offers_of_row(
    text: &ContractText,
    row: u64,
    most: Option<&[i64]>,
    asked: &[AskedRow],
    known: &Offers,
    grid: SizeGrid,
) -> Offers {
    let name = name_of(text);
    let mut out = Offers::new();
    let taken = asked.iter().filter(|a| a.row == row && a.answer.is_some());
    let taken: Vec<&Vec<i64>> = taken.map(|a| &a.args).collect();
    let Some(first) = taken.first() else {
        return out;
    };
    let ends: Vec<(i64, i64)> = (0..first.len())
        .map(|i| {
            let all = taken.iter().map(|args| args[i]);
            all.fold((i64::MAX, 0), |(a, b), n| (a.min(n), b.max(n)))
        })
        .collect();
    let most = most.map_or_else(|| ends.iter().map(|e| e.1).collect(), <[i64]>::to_vec);
    let of_a_step = (0..first.len()).filter(|i| most[*i] <= MOST_ROWS);
    let of_a_step: Vec<usize> = of_a_step.collect();
    let both: Vec<(i64, i64)> = most.iter().zip(&ends).map(|(m, e)| (*m, e.1)).collect();
    // Blocks are up to two for each row of a step, and the pages of a pool many more.
    let blocks = (0..first.len()).find(|i| (MOST_ROWS + 1..=4 * MOST_ROWS).contains(&most[*i]));
    for low in [false, true].into_iter().take(1 + usize::from(grid.least)) {
        let args: Vec<i64> = ends.iter().map(|e| if low { e.0 } else { e.1 }).collect();
        for args in steps(&args, &of_a_step, &both, grid.requests) {
            let found = match blocks {
                None => is_offered(&name, row, &args).then_some(args),
                Some(blocks) => (1..=most[blocks]).step_by(WINDOW).find_map(|n| {
                    let mut args = args.clone();
                    args[blocks] = n;
                    is_offered(&name, row, &args).then_some(args)
                }),
            };
            let Some(args) = found else {
                continue;
            };
            out.entry((row, args)).or_insert_with_key(|at| {
                known
                    .get(at)
                    .copied()
                    .unwrap_or_else(|| is_built(text, at.0, &at.1))
            });
        }
    }
    out
}

/// What the list of this tree has of the sizes that a contract offers ([`crate::offered`]).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct OfferedSizes {
    /// How many it offers.
    pub offered: usize,
    /// At how many of them it can be built.
    pub built: usize,
    /// The SHA-256 of each with its row and whether it can be built there.
    pub digest: String,
}

/// The two numbers and the digest of `offers`, which [`offers()`] made with the grid [`PINNED`].
pub fn in_short(offers: &Offers) -> OfferedSizes {
    let all = offers
        .iter()
        .map(|((row, args), built)| format!("{row}\t{args:?}\t{built}\n"));
    OfferedSizes {
        offered: offers.len(),
        built: offers.values().filter(|built| **built).count(),
        digest: digest(&all.collect::<String>()),
    }
}

/// A size that is offered no more, or offered and not to be built any more.
#[derive(PartialEq, Eq, Debug)]
pub struct GoneSize {
    /// The row.
    pub row: u64,
    /// The sizes.
    pub args: Vec<i64>,
}

/// What became of the offers of a contract.
#[derive(Default, PartialEq, Eq, Debug)]
pub struct Offered {
    /// How many sizes the old side offers.
    pub asked: usize,
    /// Those that the old side could be built at, and that the new one does not offer or cannot be
    /// built at: a plan may have such a kernel.
    pub gone: Vec<GoneSize>,
    /// Those that the new side does not offer and that nothing was ever built of. They are no
    /// fault: no plan has such a kernel.
    pub never_built: Vec<GoneSize>,
}

/// **Whether each size of `old` is offered still**, by `offered`, and those that could be built can
/// be built still, by `built`: the sizes that a form offers and refuses when a plan's kernel is
/// built of them are seen by no catalog.
pub fn held(
    old: &Offers,
    offered: impl Fn(u64, &[i64]) -> bool,
    built: impl Fn(u64, &[i64]) -> bool,
) -> Offered {
    let mut out = Offered {
        asked: old.len(),
        ..Offered::default()
    };
    for ((row, args), was_built) in old {
        if offered(*row, args) && (!was_built || built(*row, args)) {
            continue;
        }
        let gone = GoneSize {
            row: *row,
            args: args.clone(),
        };
        if *was_built {
            out.gone.push(gone);
        } else {
            out.never_built.push(gone);
        }
    }
    out
}
