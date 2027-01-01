//! **At which sizes a contract is asked** ([`AskedAt::of`]): for each row of its text one size that
//! it takes, and from there, along each size, both ends of what the row takes and of what each of
//! its builds takes, with the first size on the other side of each end. No size is written here for
//! a contract: the ends are found by asking, between the numbers of [`STEPS`]. A build that none of
//! these sizes launches is looked for by itself ([`Row::launching`]).
use super::{beside, name_of, offers::Offers, Text};
use coral_plan_schema::binary::{Binary, ContractBuilds};
use coral_plan_schema::declared::DeclaredFn;
use std::collections::{BTreeMap, BTreeSet};

/// The numbers between which an end is looked for, with the most of the card's table: rows and
/// requests of steps, and blocks.
const STEPS: [i64; 38] = [
    1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16, 20, 23, 24, 31, 32, 48, 64, 96, 128, 192, 256, 384, 512,
    768, 1_024, 1_536, 2_048, 3_072, 4_096, 6_144, 8_192, 12_288, 16_384, 24_576, 32_768, 49_152,
    65_536,
];

/// The same for a number of pages, whose most is over all of [`STEPS`]: a text takes any number up
/// to its own most, or one alone (35,840, the store that DeepSeek V4's index is asked over).
const PAGES: [i64; 3] = [1, 1_024, 35_840];

/// The most of a size of a contract that stands in no card's table, since no plan may run it.
const MOST: i64 = 16_384;

/// The most sizes that a contract has.
const MOST_SIZES: usize = 5;

/// The most requests that the first size of a row is looked for with, before any number of them:
/// some rows begin at two or three.
const FEW: usize = 3;

/// How many numbers a size takes at the most that goes by another one, as a count of blocks does:
/// eight over the need.
const WINDOW: i64 = 9;

/// The builds of the launches of an answer.
type Builds = Vec<&'static str>;

/// Where a contract is asked.
#[derive(Default)]
pub struct AskedAt {
    /// The most of each of its sizes.
    pub most: Vec<i64>,
    /// A row and its sizes. Some are refused: those just past an end, and the most of all sizes at
    /// once.
    pub asked: BTreeSet<(u64, Vec<i64>)>,
    /// The rows of the text that took none of the sizes tried.
    pub without: Vec<u64>,
    /// The builds of all the answers seen.
    pub builds: BTreeSet<&'static str>,
    /// The first size that each row takes, by the row, where the search around it began.
    pub firsts: BTreeMap<u64, Vec<i64>>,
    /// The builds of its lists that no answer seen launches.
    pub never: BTreeSet<&'static str>,
    /// Whether the row can be built at the sizes that were tried and that a plan may ask.
    pub known: Offers,
}

/// Where the search for a contract's sizes begins, by a list: what it gives is what the whole
/// search gives, which is far longer. Empty: the whole search.
#[derive(Clone, Copy, Default, Debug)]
pub struct SearchStart<'a> {
    /// The first size that each row takes. To find one, a row that takes few sizes is built
    /// thousands of times. One that the row does not take any more is looked for again.
    pub firsts: &'a [&'a [i64]],
    /// The builds of its card's list that no answer of the contract launches, since another one
    /// does. Each is looked for at every row before that is said.
    pub never: &'a [&'a str],
}

impl AskedAt {
    /// The sizes for `text`, a contract of the card whose table is `kernels`, and whose lists of
    /// builds are `all`, from `start` on.
    pub fn of(
        text: &Text,
        kernels: &[(&'static str, &'static [i64])],
        all: &[&[ContractBuilds]],
        start: SearchStart<'_>,
    ) -> AskedAt {
        let (_, name, of, rows, _) = *text;
        let full = name_of(text);
        let look = |row: u64, args: &[i64]| beside::is_offered(&full, row, args);
        let listed = kernels.iter().find(|k| k.0 == name).map(|k| k.1.to_vec());
        let most = listed.or_else(|| {
            let tried = (0..=MOST_SIZES).map(|n| vec![MOST; n]);
            tried
                .into_iter()
                .find(|most| (0..rows).any(|row| Row::new(of, &look, row, most).first().is_some()))
        });
        let Some(most) = most else {
            return AskedAt {
                without: (0..rows).collect(),
                ..AskedAt::default()
            };
        };
        let (mut out, mut found) = (AskedAt::default(), vec![]);
        let ends: BTreeSet<i64> = builds_of(all, name).flat_map(picked_by).collect();
        let never: BTreeSet<&str> = start.never.iter().copied().collect();
        let looked_for = || builds_of(all, name).filter(|b| !never.contains(b.entry));
        for nth in 0..rows {
            let mut row = Row::new(of, &look, nth, &most);
            row.ends = &ends;
            let listed = usize::try_from(nth).ok().and_then(|n| start.firsts.get(n));
            let first = listed
                .filter(|args| row.takes(args))
                .map(|args| args.to_vec());
            let first = first.or_else(|| row.first());
            // A row that takes one number alone, as the pages that its programs are built for, may
            // take none of those tried where another row has a larger one: then its own are tried.
            let Some(first) = first.or_else(|| row.first_as_built(builds_of(all, name))) else {
                out.without.push(nth);
                continue;
            };
            row.around(&first);
            // Where each build of a list is for rows and requests of its own, no line along one
            // size leads from one to the next: each that was not seen is a beginning of its own.
            for build in looked_for() {
                if let Some(args) = row.at_build(build, &first) {
                    row.around(&args);
                }
            }
            out.builds
                .extend(row.seen.values().flatten().flatten().copied());
            let within = |args: &[i64]| args.iter().zip(&most).all(|(n, most)| n <= most);
            let seen = row.seen.iter().filter(|(args, _)| within(args));
            out.known
                .extend(seen.map(|(args, said)| ((nth, args.clone()), said.is_some())));
            let kept = std::mem::take(&mut row.kept);
            out.asked.extend(kept.into_iter().map(|a| (nth, a)));
            if nth == 0 {
                // A row that is not there, a size too many and one below 0.
                out.asked.insert((rows, first.clone()));
                out.asked.insert((0, [&first[..], &[1]].concat()));
                out.asked.insert((0, vec![-1; most.len().max(1)]));
            }
            found.push((row, first));
        }
        // A row keeps its answers from build to build: many are picked by one number of rows, and
        // what it says there does not hang on the build that is looked for.
        let missed = looked_for().filter(|b| !out.builds.contains(b.entry));
        for b in missed.collect::<Vec<_>>() {
            let launched = found
                .iter_mut()
                .find_map(|(row, first)| Some((row.row, row.launching(b, first)?)));
            if let Some(launched) = launched {
                out.builds.insert(b.entry);
                out.asked.insert(launched);
            }
        }
        out.firsts = found
            .into_iter()
            .map(|(row, first)| (row.row, first))
            .collect();
        let named = builds_of(all, name).map(|b| b.entry);
        out.never = named.filter(|b| !out.builds.contains(b)).collect();
        out.most = most;
        out
    }
}

/// The builds that `all` has for the contract `name`.
pub fn builds_of<'a>(
    all: &'a [&'a [ContractBuilds]],
    name: &'a str,
) -> impl Iterator<Item = &'static Binary> + 'a {
    let own = all.iter().flat_map(|of| of.iter());
    own.filter(move |c| c.0 == name)
        .flat_map(|c| c.1.iter().flat_map(|l| l.iter().copied()))
}

/// The numbers of rows by which a list picks the build `b`: the last that it takes, and the last
/// that the one before it takes.
fn picked_by(b: &'static Binary) -> impl Iterator<Item = i64> {
    let picked = b.consts.iter().filter(|c| b.picks.contains(&c.0));
    picked.filter_map(|c| i64::try_from(c.1).ok().filter(|n| *n > 0))
}

/// One row of a contract, and what it said so far.
struct Row<'a> {
    of: DeclaredFn,
    /// Whether the contract takes a row at a look. What it refuses there it refuses in every
    /// question, and a look builds nothing.
    look: &'a dyn Fn(u64, &[i64]) -> bool,
    row: u64,
    most: &'a [i64],
    /// Where one build of a list ends and the next begins.
    ends: &'a BTreeSet<i64>,
    seen: BTreeMap<Vec<i64>, Option<Builds>>,
    kept: BTreeSet<Vec<i64>>,
}

impl Row<'_> {
    fn new<'a>(
        of: DeclaredFn,
        look: &'a dyn Fn(u64, &[i64]) -> bool,
        row: u64,
        most: &'a [i64],
    ) -> Row<'a> {
        Row {
            of,
            look,
            row,
            most,
            ends: const { &BTreeSet::new() },
            seen: BTreeMap::new(),
            kept: BTreeSet::new(),
        }
    }

    /// Whether the row takes `args`, which are as many as its sizes.
    fn takes(&self, args: &[i64]) -> bool {
        args.len() == self.most.len()
            && (self.look)(self.row, args)
            && (self.of)(self.row, args).is_some()
    }

    /// The builds that the row launches at `args`; none where it refuses them.
    fn ask(&mut self, args: &[i64]) -> Option<Builds> {
        if let Some(said) = self.seen.get(args) {
            return said.clone();
        }
        let within = args.iter().zip(self.most).all(|(n, most)| n <= most);
        let said = (within && (self.look)(self.row, args))
            .then(|| (self.of)(self.row, args))
            .flatten()
            .map(|d| d.builds);
        self.seen.insert(args.to_vec(), said.clone());
        said
    }

    /// The sizes at which the row launches `build`, which no answer seen so far does: `first` with
    /// the rows that the build is picked by, and in one other size one of its own numbers. `None`:
    /// it is seen already, or launched at none of them.
    fn at_build(&mut self, build: &'static Binary, first: &[i64]) -> Option<Vec<i64>> {
        let mut seen = self.seen.values().flatten().flatten();
        if seen.any(|b| *b == build.entry) {
            return None;
        }
        let own: BTreeSet<i64> = build
            .consts
            .iter()
            .filter_map(|c| c.1.try_into().ok())
            .collect();
        for rows in picked_by(build) {
            for i in 1..first.len() {
                for n in &own {
                    let mut args = first.to_vec();
                    (args[0], args[i]) = (rows, *n);
                    if self
                        .ask(&args)
                        .is_some_and(|said| said.contains(&build.entry))
                    {
                        return Some(args);
                    }
                }
            }
        }
        None
    }

    /// The numbers to try for size `i`, rising.
    fn steps(&self, i: usize) -> Vec<i64> {
        let all: &[i64] = if self.most[i] > STEPS[STEPS.len() - 1] {
            &PAGES
        } else {
            &STEPS
        };
        let below = all.iter().copied().filter(|n| *n < self.most[i]);
        below.chain([self.most[i]]).collect()
    }

    /// The first sizes that the row takes, the last size moving first: with up to [`FEW`] requests
    /// if it takes a step of so many, else with any number.
    fn first(&mut self) -> Option<Vec<i64>> {
        let steps: Vec<Vec<i64>> = (0..self.most.len()).map(|i| self.steps(i)).collect();
        // Most rows that take no small step take none with any number of requests, and a row is
        // built whole to say so.
        let few = steps.iter().enumerate().map(|(i, of)| {
            let is_requests = i > 0 && self.most[i] <= MOST;
            if is_requests {
                &of[..of.len().min(FEW)]
            } else {
                &of[..]
            }
        });
        let few: Vec<&[i64]> = few.collect();
        let any: Vec<&[i64]> = steps.iter().map(Vec::as_slice).collect();
        self.first_of(&few).or_else(|| self.first_of(&any))
    }

    /// The first sizes that the row takes among the numbers that `builds` were made for, where
    /// the listed ones have none that it takes.
    fn first_as_built(
        &mut self,
        builds: impl Iterator<Item = &'static Binary>,
    ) -> Option<Vec<i64>> {
        let own: BTreeSet<i64> = builds
            .flat_map(|b| b.consts.iter().filter_map(|c| i64::try_from(c.1).ok()))
            .filter(|n| *n > 0)
            .collect();
        let steps: Vec<Vec<i64>> = (0..self.most.len())
            .map(|i| {
                let below = own.iter().copied().filter(|n| *n <= self.most[i]);
                below.collect()
            })
            .collect();
        if steps.iter().any(Vec::is_empty) {
            return None;
        }
        self.first_of(&steps.iter().map(Vec::as_slice).collect::<Vec<_>>())
    }

    /// The first of the sizes `steps` that the row takes, the last size moving first.
    fn first_of(&self, steps: &[&[i64]]) -> Option<Vec<i64>> {
        let mut at = vec![0; steps.len()];
        loop {
            let args: Vec<i64> = at.iter().zip(steps).map(|(n, of)| of[*n]).collect();
            if self.takes(&args) {
                return Some(args);
            }
            let i = (0..at.len()).rev().find(|i| at[*i] + 1 < steps[*i].len())?;
            at[i] += 1;
            at[i + 1..].fill(0);
        }
    }

    /// The sizes at which the row launches `b`, whose rows and one other size go together, so that
    /// no line along one of them meets it: the most rows that the list picks it for, with each
    /// number for another size.
    fn launching(&mut self, b: &'static Binary, first: &[i64]) -> Option<Vec<i64>> {
        let rows = picked_by(b).max()?;
        (1..first.len()).find_map(|i| {
            self.steps(i).into_iter().find_map(|n| {
                let mut args = first.to_vec();
                (args[0], args[i]) = (rows, n);
                let said = self.ask(&args)?;
                said.contains(&b.entry).then_some(args)
            })
        })
    }

    /// Finds each end of what is said along size `i` from `at`, keeps the sizes on both sides of
    /// it, and gives the least and the largest number that the row takes there.
    fn line(&mut self, at: &[i64], i: usize) -> (i64, i64) {
        let with = |n: i64| {
            let mut args = at.to_vec();
            args[i] = n;
            args
        };
        let mut steps = self.steps(i);
        steps.push(at[i]);
        if self.most[i] <= STEPS[STEPS.len() - 1] {
            let last = self.most[i];
            steps.extend(self.ends.iter().copied().filter(|n| *n < last));
        }
        steps.sort_unstable();
        steps.dedup();
        let mut pairs: Vec<(i64, i64)> = steps.windows(2).map(|w| (w[0], w[1])).collect();
        while let Some((a, b)) = pairs.pop() {
            if self.ask(&with(a)) == self.ask(&with(b)) {
                continue;
            }
            if b - a == 1 {
                self.kept.extend([with(a), with(b)]);
            } else {
                let mid = a + (b - a) / 2;
                pairs.extend([(a, mid), (mid, b)]);
            }
        }
        let taken = self.seen.iter().filter(|(args, said)| {
            said.is_some() && args.iter().enumerate().all(|(j, n)| j == i || *n == at[j])
        });
        let taken: Vec<i64> = taken.map(|(args, _)| args[i]).collect();
        let (least, most) = taken
            .iter()
            .fold((at[i], at[i]), |(a, b), n| (a.min(*n), b.max(*n)));
        self.kept.extend([with(least), with(most)]);
        (least, most)
    }

    /// Everything that is asked around `first`, which the row takes.
    fn around(&mut self, first: &[i64]) {
        self.ask(first);
        self.kept.insert(first.to_vec());
        self.kept.insert(self.most.to_vec());
        let ends: Vec<(i64, i64)> = (0..first.len()).map(|i| self.line(first, i)).collect();
        // A size that goes by another one, as a count of blocks does, takes a few numbers alone: it
        // moves with the first.
        let tied = (1..first.len())
            .find(|i| ends[*i].1 - ends[*i].0 < WINDOW && self.most[*i] <= STEPS[STEPS.len() - 1]);
        let mut top = tied
            .and_then(|j| self.most_with(first, ends[0].1 + 1, j))
            .unwrap_or(first.to_vec());
        if first.len() > 1 {
            for i in 0..first.len() {
                top[i] = self.line(&top, i).1;
            }
            let mut low = first.to_vec();
            for i in (0..first.len()).rev() {
                low[i] = self.line(&low, i).0;
            }
        }
    }

    /// The sizes with the largest first one that the row takes with some number for size `j`. None:
    /// it does not take `next` with any, so its first size does not go by that one.
    fn most_with(&mut self, first: &[i64], next: i64, j: usize) -> Option<Vec<i64>> {
        let (of, look, row, last) = (self.of, self.look, self.row, self.most[j]);
        // The other size rises with the first one, and no faster than it: `n` rows have as many
        // blocks as their parts.
        let taken = |n: i64, known: &[i64]| {
            let mut args = first.to_vec();
            args[0] = n;
            let times = n / known[0].max(1) + 1;
            let to = (known[j] + WINDOW).saturating_mul(times).min(last);
            let near = (1..=to).step_by(WINDOW as usize);
            near.skip_while(|other| *other < known[j] - WINDOW)
                .find_map(|other| {
                    args[j] = other;
                    let there = look(row, &args) && of(row, &args).is_some();
                    there.then(|| args.clone())
                })
        };
        if next > self.most[0] {
            return None;
        }
        let (mut found, mut past) = (taken(next, first)?, self.most[0] + 1);
        while past - found[0] > 1 {
            let mid = found[0] + (past - found[0]) / 2;
            match taken(mid, &found) {
                Some(args) => found = args,
                None => past = mid,
            }
        }
        Some(found)
    }
}
