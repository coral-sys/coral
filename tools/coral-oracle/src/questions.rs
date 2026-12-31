//! **The questions that a tester asks of a kernel, by their names**: what it goes by a word for,
//! which entries of a table a step uses, and the words by which one check of a unit tells another,
//! or a reader, what a step did not show. A question about whole numbers and index words has its
//! entries behind it: the first page of a request and the 7,000th are two questions.
//!
//! Whoever prints a question and whoever looks for it in what another check said take its name from
//! here. That a step left one open is said and judged by nobody.
use crate::fused::{mistakes_over, PortsSaid, UnitStep};
use crate::mistakes::Mistake;
use std::collections::{BTreeMap, BTreeSet};

/// The question that a line is about: what stands before the first `": "`.
#[must_use]
pub fn question(line: &str) -> &str {
    line.split_once(": ").map_or(line, |x| x.0)
}

/// What an item goes by a word for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum IndexWordUse {
    /// It is a number of a cell.
    Cell,
    /// It places a cell.
    Index,
    /// It says whether a point is there, or which of several requests it is of.
    Guard,
}

/// An input port or an output of a contract, by its number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PortSide {
    /// The port.
    Input(usize),
    /// The output.
    Output(usize),
}

/// Words that the items of a step have: of which input or output, what for, and which of these.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct IndexWords {
    /// Of what.
    pub of: PortSide,
    /// What for.
    pub kind: IndexWordUse,
    /// The cell, or the word's number among those of its kind.
    pub word: usize,
}

impl std::fmt::Display for IndexWords {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.of {
            PortSide::Input(n) => write!(f, "input {n}, ")?,
            PortSide::Output(n) => write!(f, "output {n}, ")?,
        }
        let what = match self.kind {
            IndexWordUse::Cell => "cell",
            IndexWordUse::Index => "index word",
            IndexWordUse::Guard => "guard word",
        };
        write!(f, "{what} {}", self.word)
    }
}

/// **The question about the entries of a table that no item goes by**, the table by the words that
/// items have there. Each table has its own: a step in which all entries of one are in use asks
/// nothing about them, and what it says of another table is no answer.
#[must_use]
pub fn idle_entries(of: &IndexWords) -> String {
    format!("entries that no item goes by, in the table of {of}")
}

/// The question about bytes that no port names and that are no table's.
pub const NAMELESS: &str =
    "what the launches may read, or lies beside the tables, and no port names";
/// The question about bytes that no item was found to go by.
pub const NOBODYS: &str = "what the launches may read, and this check found no item to go by it";

/// The question whether a result follows the words that an earlier unit made for another row, among
/// those that no port reads and the launches go by, such as an attention's schedule. The neighbours
/// check names it. The values check answers it, in a run of the same step, where it found all right
/// under schedules in which every two rows have other words somewhere, and says so by this name.
pub const OTHERS_SCHEDULE: &str =
    "words that an earlier unit made for the launches, another row's in the place of its own";

/// The question of those among them that the entry facts fix to one number for several rows of the
/// step: no schedule could tell there whether a row goes by another one's. The values check names
/// it.
pub const FIXED_SCHEDULE: &str =
    "words that an earlier unit made for the launches, the same for several rows by the entry facts";

/// **The questions whether another item's word reaches a result**, for words by their places: what
/// they are, and which one of an item's there. A line for each unbroken run of entries.
#[must_use]
pub fn index_word_questions(places: &BTreeSet<(IndexWords, usize)>) -> Vec<String> {
    let mut runs = BTreeMap::<IndexWords, Vec<(usize, usize)>>::new();
    for &(of, entry) in places {
        let runs = runs.entry(of).or_default();
        match runs.last_mut() {
            Some((_, last)) if *last + 1 == entry => *last = entry,
            _ => runs.push((entry, entry)),
        }
    }
    let lines = runs
        .iter()
        .flat_map(|(of, runs)| runs.iter().map(move |r| (of, r)));
    lines
        .map(|(of, (first, last))| format!("whole numbers of {of}, entries {first} to {last}"))
        .collect()
}

/// **Each mistake that a kernel for `body` over at most `items` items has to be shown to not make**
/// ([`mistakes_over`]), as a tester names it: the operator, the mistake, and the step where there
/// are several.
///
/// # Errors
/// An operator for which nobody has written which they are.
pub fn mistake_names(
    body: &[UnitStep],
    ports: PortsSaid<'_>,
    items: u64,
) -> Result<Vec<String>, String> {
    let name = |(j, m): (usize, &'static Mistake)| {
        let at = if body.len() > 1 {
            format!(" at step {j}")
        } else {
            String::new()
        };
        format!("{} {}{at}", body[j].id, m.name)
    };
    Ok(mistakes_over(body, ports, items)?
        .into_iter()
        .map(name)
        .collect())
}

/// How the values check begins the question of a row that was made for the mistakes and that no
/// item of the step takes, such as a token of the vocabulary in a step whose every row is a
/// picture's. Another step may lay that row, and says so by the same name.
pub const OF_A_ROW: &str = "the row ";

/// The question of the values check of an attention whether each set of made numbers was judged at
/// the row that sees the most keys. An error may grow with the text's length and with the size of
/// the scores, so that one set alone shows it, and in a long text alone.
pub const SETS_AT_THE_LONGEST: &str = "each set of numbers at the row that sees the most";

/// How the values check begins its line of a kernel that takes the numbers of a request's next row,
/// where a state goes from each row of it to the next.
pub const ROW_BEHIND: &str = "the numbers of the row behind taken";

/// The end of the line of a run whose rows do not reach the pool's last page.
pub const NO_LAST_PAGE: &str = "the last page is not among those of the step";
/// The end of the line of one whose rows do.
pub const LAST_PAGE: &str = "the last page is among those of the step";

/// The end of the line of a run whose rows do not reach the last place of a store of auxiliary
/// inputs: each unit that reads or writes such a store says one of the two for it.
pub const NO_LAST_PLACE: &str =
    "the last place of the store of values is not among those of the step";
/// The end of the line of one whose rows do.
pub const LAST_PLACE: &str = "the last place of the store of values is among those of the step";

/// **Whether some of `steps` say that they reached the page, or the place of a store of values,**
/// that the line `gap` says was not reached: the same pool of the same GPU. No other line of what a
/// step did not reach is ever answered.
#[must_use]
pub fn reached<'a>(gap: &str, steps: impl IntoIterator<Item = &'a str>) -> bool {
    let of = |(no, yes)| {
        Some((
            gap.strip_suffix(no).filter(|p: &&str| p.ends_with(": "))?,
            yes,
        ))
    };
    let pool = [(NO_LAST_PAGE, LAST_PAGE), (NO_LAST_PLACE, LAST_PLACE)]
        .into_iter()
        .find_map(of);
    pool.is_some_and(|(pool, yes)| steps.into_iter().any(|r| r.strip_suffix(yes) == Some(pool)))
}

/// **The memory check's question of the pool's last page**, with the pool behind a comma: a word
/// that leads a launch there took another value, and that was seen. A page number that a kernel
/// cuts short is wrong at the highest page first.
pub const WORD_OF_LAST_PAGE: &str = "a changed word of the last page";

/// **The memory check's question of junk in the pages of the unit's own requests**, behind their
/// last rows. A step in which no request ends inside a page leaves it open; one in which the bytes
/// held junk and nothing else came out names it among what it caught, so it closes it.
pub const JUNK: &str = "junk in its own pages";

/// How the memory check begins its line that each item changed what stood in its output's place;
/// behind it their count.
const IN_PLACE_CHANGED: &str = "outputs in place: every one of ";

/// How the lines of the memory check begin that tell of a fault which was planted: a byte, a word
/// that leads a launch, a pointer that was moved, a launch that was left out, a fact broken by
/// hand, or a row put back. What else it caught only closes a question, such as a fact that some
/// row has at its edge, the unit's buffers at another address, or [`JUNK`].
const PLANTS: [&str; 6] = [
    "a byte planted: ",
    "a changed word of the last page, ",
    "an exit fact broken by hand",
    "launch ",
    IN_PLACE_CHANGED,
    "word ",
];

/// **Whether the line `told`, of what the memory check caught, missed or found idle, is of a
/// planted fault.** Each line that another check caught is. A memory check without one has shown
/// nothing of itself.
#[must_use]
pub fn planted_in_memory(told: &str) -> bool {
    PLANTS.iter().any(|p| told.starts_with(p))
}

/// **Whether the memory check saw a changed word of the last page of a pool on GPU `gpu`**, by the
/// lines of what it caught. Without such a line nobody asked it.
#[must_use]
pub fn saw_last_page<'a>(gpu: u64, caught: impl IntoIterator<Item = &'a str>) -> bool {
    let of = format!("{WORD_OF_LAST_PAGE}, GPU {gpu}, ");
    caught.into_iter().any(|line| line.starts_with(&of))
}

/// **What one run says that bears on a state in the last place of its store**
/// ([`a_state_answers`]).
#[derive(Clone, Copy, Debug)]
pub struct LastPlaceRun<'a> {
    /// Its lines of the last pages that it reached.
    pub reached: &'a [&'a str],
    /// Its lines of those that it did not.
    pub not_reached: &'a [&'a str],
    /// Its items.
    pub items: i64,
    /// What its memory check caught.
    pub memory: &'a [&'a str],
    /// What its values check caught, where that found the run right and missed no mistake; else
    /// nothing.
    pub values: &'a [&'a str],
}

/// **Whether the exact values of a run answer the question of a changed word of the last page** of
/// the pool `pool`, as its lines name it, for a kernel that writes a state where it read it. The
/// facts tie the word that is read to the word that is written, so neither can be another one by
/// itself. But the request in the last place of the store had its own state read there and the new
/// one stored there: from another place it would have another state, and its result would be
/// refused; and had the new state gone elsewhere, the old one would stand there, which is refused
/// in every item. All of it in this one run: it reached the place; its values are right; every
/// item's old state is refused as a result; every item changed what stood there; and `pool` is the
/// one pool that the contract touches. `output` is the output that stores the state, where the
/// caller knows it from the contract.
///
/// A run reaches a place that it only reads too, as in a step from states that stay. `qualify`
/// writes the two lines of outputs in place only for an output that lies where an input lies, so
/// such a run has neither, and answers nothing: what is stored elsewhere says nothing of the last
/// place. And a request that begins in the last place reads nothing there. The memory check does
/// not count it among those that changed what stood there, so "every one" is short of this run's
/// items: that is why they are counted by the run and not by the plan.
///
/// It is no answer for pages of rows. An attention may give the last page no weight, so its results
/// say nothing of it, and it stores nothing there. The question of a border at 2 or 4 GiB is
/// another one, and stays: so a store that reaches it has no answer here.
#[must_use]
pub fn a_state_answers(pool: &str, output: Option<usize>, run: &LastPlaceRun<'_>) -> bool {
    let of = |line: &str, how: &str| {
        line.strip_suffix(how)
            .and_then(|x| x.strip_suffix(": "))
            .map(str::to_string)
    };
    let reached: Vec<String> = run
        .reached
        .iter()
        .filter_map(|x| of(x, LAST_PAGE))
        .collect();
    let not = run
        .not_reached
        .iter()
        .filter_map(|x| of(x, NO_LAST_PAGE))
        .count();
    let refused = |line: &&str| {
        let one = line.strip_prefix("outputs in place: the outputs ");
        let one = one.and_then(|x| x.strip_suffix(" as they were are refused in every item"));
        one.and_then(|x| x.parse().ok())
            .is_some_and(|n: usize| output.is_none_or(|o| o == n))
    };
    let changed = format!(
        "{IN_PLACE_CHANGED}{} items changed what stood there, and one put back by hand was told",
        run.items
    );
    matches!(&reached[..], [one] if one == pool)
        && not == 0
        && run.values.iter().any(refused)
        && run.memory.iter().any(|x| *x == changed)
}

/// The pool that a line's question names, where it asks for a changed word of its last page; none
/// for another question, and for that of a border.
#[must_use]
pub fn pool_of_last_page(question: &str) -> Option<&str> {
    question
        .strip_prefix(WORD_OF_LAST_PAGE)?
        .strip_prefix(", ")
        .filter(|pool| pool.starts_with("GPU "))
}

/// The pools of GPU `gpu` whose last page these lines say was reached.
#[must_use]
pub fn pools_reached<'a>(
    gpu: u64,
    reached: impl IntoIterator<Item = &'a str>,
) -> BTreeSet<&'a str> {
    let on = format!("GPU {gpu}, ");
    let pools = reached
        .into_iter()
        .filter_map(|r| r.strip_suffix(LAST_PAGE)?.strip_suffix(": "));
    pools.filter(|pool| pool.starts_with(&on)).collect()
}

/// The beginning of the line about a table that another unit makes for the launches alone, such as
/// an attention's schedule.
pub const MADE_FOR_LAUNCHES: &str = "words that another unit made for the launches, ";
/// The end of that line where the entry facts allow other words than the step's: then the unit is
/// asked with those too.
pub const MAY_BE_OTHERS: &str = "others are allowed";
/// The line of a step with such words laid by hand; behind it stands the way.
pub const LAID: &str = "the schedule was laid by hand here: ";
/// Those ways, by the names that stand there.
pub const LAID_WAYS: [&str; 4] = ["Least", "Second", "Most", "Turns"];

/// **The ways in which a schedule should have been laid by hand, and no run says that it was**:
/// `own` are the lines of a run, `at_its_sizes` those of all runs of the same plan at the same
/// sizes. None where `own` tells of no table that may have other words.
#[must_use]
pub fn ways_missing(own: &[String], at_its_sizes: &[&String]) -> Vec<&'static str> {
    if !own
        .iter()
        .any(|x| x.starts_with(MADE_FOR_LAUNCHES) && x.ends_with(MAY_BE_OTHERS))
    {
        return vec![];
    }
    let was = |way: &&str| {
        at_its_sizes
            .iter()
            .any(|x| x.strip_prefix(LAID) == Some(way))
    };
    LAID_WAYS.into_iter().filter(|way| !was(way)).collect()
}

/// What `qualify` plants where no launch of a contract can be given a neighbour's bytes, by its
/// name in the log: behind the right run the result of one row stands in the place of another's.
pub const LAID_RESULT: &str =
    "a row's result with that of a row whose inputs were changed, laid over it by hand";

/// Two steps of one contract launched other objects, so what one of them showed says nothing of the
/// other's.
pub const OTHER_LAUNCHES: &str = "two of its runs launched other objects";

#[cfg(test)]
mod tests {
    use super::*;

    /// A line for each unbroken run of entries.
    #[test]
    fn words_are_told_by_their_entries() {
        let [table, cell] = [IndexWordUse::Index, IndexWordUse::Cell].map(|kind| IndexWords {
            of: PortSide::Input(2),
            kind,
            word: 0,
        });
        let length = IndexWords {
            of: PortSide::Output(1),
            kind: IndexWordUse::Guard,
            word: 3,
        };
        let places: BTreeSet<_> = [0, 1, 2, 5, 7, 8]
            .map(|e| (table, e))
            .into_iter()
            .chain([(cell, 0), (length, 0)])
            .collect();
        assert_eq!(
            index_word_questions(&places),
            [
                "whole numbers of input 2, cell 0, entries 0 to 0",
                "whole numbers of input 2, index word 0, entries 0 to 2",
                "whole numbers of input 2, index word 0, entries 5 to 5",
                "whole numbers of input 2, index word 0, entries 7 to 8",
                "whole numbers of output 1, guard word 3, entries 0 to 0",
            ]
        );
        assert!(index_word_questions(&BTreeSet::new()).is_empty());
    }

    /// The last page is reached where a step says so, of that pool, and the last place of a store
    /// of values by its own words: neither answers for the other, nor another card's store.
    #[test]
    fn the_last_page_is_reached_by_a_word() {
        for (no, yes, other) in [
            (NO_LAST_PAGE, LAST_PAGE, LAST_PLACE),
            (NO_LAST_PLACE, LAST_PLACE, LAST_PAGE),
        ] {
            let line = |gpu: usize, end: &str| format!("GPU {gpu}, Pool(0): {end}");
            let (gap, said) = (line(0, no), line(0, yes));
            assert!(reached(&gap, [said.as_str()]));
            for wrong in [line(1, yes), line(0, other), gap.clone()] {
                assert!(!reached(&gap, [wrong.as_str()]), "{wrong}");
            }
            assert!(!reached(&gap, []) && !reached(no, [yes]), "no pool");
        }
        assert!(!reached(
            "the last page was not reached",
            ["the last page was not reached"]
        ));
    }

    /// A line that only closes a question is no planted fault, though the check caught it.
    #[test]
    fn a_closed_question_is_no_planted_fault() {
        for plant in [
            "a byte planted: ",
            "word 3 of slot 1",
            "launch 2 left out",
            "an exit fact broken by hand: 4",
        ] {
            assert!(planted_in_memory(plant), "{plant}");
        }
        assert!(planted_in_memory(&format!(
            "{WORD_OF_LAST_PAGE}, GPU 0, Pool(0)"
        )));
        for closed in [
            JUNK,
            "entry fact 3 of event 0 at its edge",
            "the unit's buffers at another address",
        ] {
            assert!(!planted_in_memory(closed), "{closed}");
        }
    }

    /// The entries that no item goes by are a question of one table, and a line's question stands
    /// before its first colon.
    #[test]
    fn a_table_has_a_question_of_its_own() {
        let of = |word| {
            idle_entries(&IndexWords {
                of: PortSide::Input(1),
                kind: IndexWordUse::Guard,
                word,
            })
        };
        assert_eq!(question(&format!("{}: 28 bytes: here", of(0))), of(0));
        assert_ne!(of(0), of(1));
        assert_eq!(
            of(2),
            "entries that no item goes by, in the table of input 1, guard word 2"
        );
    }

    /// **A state in the last place of its store answers for a changed word there** where the run
    /// reached it, every item changed what stood there, and the old state was refused as a result;
    /// and by none of these alone. A changed word is seen by its GPU.
    #[test]
    fn a_state_in_the_last_place_answers_for_a_changed_word() {
        let pool = "GPU 0, Pool(0)";
        let [yes, no] = [LAST_PAGE, NO_LAST_PAGE].map(|x| format!("{pool}: {x}"));
        let changed = |n: usize| {
            format!(
                "outputs in place: every one of {n} items changed what stood there, and one put back by hand was told"
            )
        };
        let (all, refused) = (
            changed(8),
            "outputs in place: the outputs 1 as they were are refused in every item",
        );
        let run = |reached: &str, not: &str, memory: &str, values: &str, output| {
            let [reached, not, memory, values] =
                [reached, not, memory, values].map(|x| if x.is_empty() { vec![] } else { vec![x] });
            a_state_answers(
                pool,
                output,
                &LastPlaceRun {
                    reached: &reached,
                    not_reached: &not,
                    items: 8,
                    memory: &memory,
                    values: &values,
                },
            )
        };
        assert!(run(&yes, "", &all, refused, Some(1)) && run(&yes, "", &all, refused, None));
        for (what, right) in [
            (
                "the place was not reached",
                run("", "", &all, refused, Some(1)),
            ),
            (
                "another pool was not",
                run(&yes, &no, &all, refused, Some(1)),
            ),
            (
                "an item changed nothing",
                run(&yes, "", &changed(7), refused, Some(1)),
            ),
            ("nobody asked it", run(&yes, "", "", refused, Some(1))),
            ("the old state is taken", run(&yes, "", &all, "", Some(1))),
            (
                "it is another output",
                run(&yes, "", &all, refused, Some(0)),
            ),
        ] {
            assert!(!right, "{what}");
        }
        let told = format!("{WORD_OF_LAST_PAGE}, {pool}");
        assert_eq!(
            (pool_of_last_page(&told), pool_of_last_page(JUNK)),
            (Some(pool), None)
        );
        assert!(
            saw_last_page(0, [told.as_str()])
                && !saw_last_page(1, [told.as_str()])
                && !saw_last_page(0, [JUNK])
        );
        assert_eq!(
            pools_reached(0, [yes.as_str(), no.as_str()]),
            BTreeSet::from([pool])
        );
        assert!(pools_reached(1, [yes.as_str()]).is_empty());
    }

    /// **A run that tells of a schedule which may be another one needs the four laid by hand beside
    /// it**, in any runs of its sizes; one whose words are fixed needs none.
    #[test]
    fn a_schedule_that_may_be_another_is_laid_in_each_way() {
        let line = |end: &str| {
            format!("{MADE_FOR_LAUNCHES}splits: 1 to 7, by the entry facts 1 to 32: {end}")
        };
        let laid = LAID_WAYS.map(|way| format!("{LAID}{way}"));
        let own = [line(MAY_BE_OTHERS)];
        assert_eq!(
            ways_missing(&own, &laid.iter().collect::<Vec<_>>()),
            Vec::<&str>::new()
        );
        for (i, way) in LAID_WAYS.into_iter().enumerate() {
            let others: Vec<&String> = laid
                .iter()
                .enumerate()
                .filter(|x| x.0 != i)
                .map(|x| x.1)
                .collect();
            assert_eq!(ways_missing(&own, &others), [way]);
        }
        assert_eq!(ways_missing(&own, &[]), LAID_WAYS);
        assert_eq!(
            ways_missing(&[line("no other is allowed")], &[]),
            Vec::<&str>::new()
        );
        assert_eq!(ways_missing(&[], &[]), Vec::<&str>::new());
    }
}
