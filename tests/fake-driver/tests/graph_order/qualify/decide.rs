//! **What a run says of a kernel**, decided from what the checks answered: no GPU and no kernel is
//! here. A fault is told with its place. A check whose own planted fault it did not see is told as
//! blind, for its yes is worth nothing. What was not asked is told by name, and a contract that
//! nobody asked is never told as good. Nothing else hangs on the answer: it is for whoever looks at
//! the kernel.
use coral_oracle::questions::{
    a_state_answers, planted_in_memory, pool_of_last_page, pools_reached, question, reached,
    saw_last_page, ways_missing, LastPlaceRun, FIXED_SCHEDULE, LAID, NO_LAST_PLACE,
    OTHERS_SCHEDULE, OTHER_LAUNCHES, SETS_AT_THE_LONGEST, WORD_OF_LAST_PAGE,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;

/// The sizes of a run: a parameter by its number in the contract's normal form, and its value.
pub type Sizes = BTreeMap<u64, i64>;

/// One of the four questions about a unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Check {
    /// It keeps to its contract's memory.
    Memory,
    /// No request's bytes reach another's result.
    Neighbours,
    /// Its results are right.
    Values,
    /// The captured graph does what the launches do, and each GPU holds what it should.
    Graph,
}

/// All of them, in the order in which they are asked.
pub const CHECKS: [Check; 4] = [
    Check::Memory,
    Check::Neighbours,
    Check::Values,
    Check::Graph,
];

/// The planted fault of an exit fact, by the words that the memory check has for it. A fact may
/// speak of a number only where a count allows one: in a step of one request that has nothing left
/// it holds for nothing, and a longer step has to break it.
pub const EXIT_FACT: &str = "an exit fact broken by hand";

/// **Whether the planted fault `told`, which the memory check did not catch, may be one that
/// changes nothing at this size** ([`Found::idle`]): a launch may have no work there, a pointer no
/// number, and an exit fact nothing to speak of. Another run has to catch it then. A changed word
/// of a table shows at each size that has the word.
#[must_use]
pub fn may_be_idle(told: &str) -> bool {
    told.starts_with("launch ") || question(told) == EXIT_FACT
}

/// What a check found on one unit at one setting.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Found {
    /// How many bytes or numbers it compared. With 0 it said nothing.
    pub compared: u64,
    /// How many bytes that the contract gives to two GPUs were held against each other. The graph
    /// check alone counts them; 0 where no output lies on both.
    pub both: u64,
    /// What the kernel did wrong, in words with the place.
    pub faults: Vec<String>,
    /// The planted faults that the check caught, and the questions that it answered on the way.
    pub caught: Vec<String>,
    /// The planted faults that it did not catch: it is blind there, and its yes is worth nothing.
    pub missed: Vec<String>,
    /// Planted faults that change nothing at this size, such as a launch that has no work there.
    /// Another run of the contract has to catch each, by the same words before the first `": "`.
    pub idle: Vec<String>,
    /// What the check did not ask of this unit: the question and, after `": "`, why. No yes covers
    /// it.
    pub open: Vec<String>,
    /// The questions that it asked and that another run of the contract may have to leave open,
    /// each by the words that it stands open with there.
    pub asked: Vec<String>,
}

/// A check's answer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Answer {
    Asked(Found),
    /// There is one item, so there is no neighbour. For [`Check::Neighbours`] alone, and held
    /// against the unit's items.
    OneItem,
    /// The contract states no value, so there is none to judge. For [`Check::Values`] alone, and
    /// held against the contract.
    StatesNoValue,
    /// It could not be asked: why.
    NotAsked(String),
}

/// A contract that a served plan runs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Contract {
    /// Its digest, by which the command names it and every line tells it.
    pub digest: String,
    /// The names of its launches in the launch table, with `+` between.
    pub program: String,
    /// The ids of its operators. A pretend card tells no kernel's name, so there these are its only
    /// names beside the digest.
    pub operators: BTreeSet<String>,
    /// Whether it states a value: it takes, computes or gives one. A drafter's pass does not; it is
    /// asked for its memory alone.
    pub states_value: bool,
    /// The plans that run it.
    pub plans: BTreeSet<usize>,
}

impl Contract {
    /// Whether `x` of the command is it: its digest's first digits, the name of one of its kernels,
    /// or the id of one of its operators.
    #[must_use]
    pub fn is_named(&self, x: &str) -> bool {
        self.digest.starts_with(x)
            || self.program.split('+').any(|kernel| kernel == x)
            || self.operators.contains(x)
    }

    /// The contract as the log lines name it.
    #[must_use]
    pub fn name(&self) -> String {
        format!(
            "{} {}",
            self.digest.get(..12).unwrap_or(&self.digest),
            self.program
        )
    }
}

/// A launch of the unit as the card had it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ran {
    pub event: usize,
    pub place: usize,
    pub rank: u64,
    /// The launch digest of the object that the GPU was given, by its own table and not by the
    /// contract's word; `none` where it has none.
    pub digest: String,
    /// Its name in the launch table.
    pub entry: String,
}

/// One unit of the contract run at one setting.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Try {
    pub plan: usize,
    pub sizes: Sizes,
    pub items: i64,
    /// Whether the step left a part of its plan unused.
    pub part: bool,
    /// What was launched.
    pub ran: Vec<Ran>,
    /// What the run did not reach, whatever the checks say: the last page of the pool, say.
    pub gaps: Vec<String>,
    /// What it reached of what another run may not have: the last page of the pool, by the words of
    /// such a gap.
    pub reached: Vec<String>,
    /// For a unit that reads or writes kept rows of a request: the rows of the step's longest
    /// request, and the most that the server takes of one. No parameter of the contract says it.
    pub window: Option<(u64, u64)>,
    /// Whether that request is the longest one that the session lets in
    /// ([`super::windows::is_the_longest`]): it ends a page before the last row that `window` says.
    #[serde(default)]
    pub longest_text: bool,
    /// Whether the step is one of texts of many lengths ([`super::steps::by_lengths`]), of which
    /// [`OF_LENGTHS`] alone are asked.
    #[serde(default)]
    pub lengths: bool,
    /// Whether an input or an output of the contract lies in a store of pages, where no value
    /// answers for a page.
    pub keeps_pages: bool,
    /// What some unit of the run's step did wrong, and nobody knows which: a write where no unit of
    /// the step may. It counts for each contract that was asked in the step.
    pub around: Vec<String>,
    pub answers: Vec<(Check, Answer)>,
}

/// **What is said of a contract.** Each reason has its check, and the plan and the sizes of its
/// run.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Verdict {
    /// What the kernel did wrong.
    pub faults: Vec<String>,
    /// The planted faults that a check did not see, and the checks that ran and showed nothing.
    pub blind: Vec<String>,
    /// The checks that the command asks and that gave no answer in any run, and why; or that no
    /// step asked the contract.
    pub unasked: Vec<String>,
    /// The single questions that no run of the contract answered, each once. They are told and
    /// counted, and change nothing of the rest.
    pub open: Vec<String>,
    /// How many bytes or numbers each check compared, over all runs.
    pub compared: BTreeMap<Check, u64>,
    /// The checks that the command left out.
    pub left_out: BTreeSet<Check>,
}

/// The answer in the place of a check that the command leaves out.
pub const LEFT_OUT: &str = "left out by --checks";

/// The checks that a step of texts of many lengths is asked: what a kernel reads and writes, and
/// its numbers. Whose words a row goes by, and the graph, are asked beside short texts and the
/// longest, and of such a step where the command asks these steps alone.
pub const OF_LENGTHS: [Check; 2] = [Check::Memory, Check::Values];

/// How the reason begins why a contract that goes by a request's length was not asked: no step with
/// the longest text answered each check.
pub const NO_LONGEST_TEXT: &str = "the longest text";

impl Verdict {
    /// The worst of it, in a word.
    #[must_use]
    pub fn word(&self) -> &'static str {
        match self {
            v if !v.faults.is_empty() => "FAULT",
            v if !v.blind.is_empty() => "BLIND",
            v if !v.unasked.is_empty() => "NOT ASKED",
            _ => "NO FAULT",
        }
    }

    /// **The verdict of a run that has a broken kernel stand in a right one's place**: such a run
    /// takes one full step, to show that the checks see a fault, so that the longest text was not
    /// asked is told and changes nothing.
    #[must_use]
    pub fn of_one_step(mut self) -> Verdict {
        let (text, unasked) = self
            .unasked
            .into_iter()
            .partition(|x| x.starts_with(NO_LONGEST_TEXT));
        self.unasked = unasked;
        self.open.extend::<Vec<String>>(text);
        self
    }

    /// The lines that say it of `c`: the word, each reason for it, and what stayed open.
    #[must_use]
    pub fn lines(&self, c: &Contract) -> Vec<String> {
        let mut out = vec![format!("{} {}", self.word(), c.name())];
        let all = [
            ("FAULT", &self.faults),
            ("BLIND", &self.blind),
            ("NOT ASKED", &self.unasked),
            ("OPEN", &self.open),
        ];
        out.extend(
            all.iter()
                .flat_map(|(word, all)| all.iter().map(move |x| format!("  {word} {x}"))),
        );
        out
    }
}

/// **Which units of a step are asked**, by their places, each with its contract: of the units'
/// `contracts`, in order, the first one of each that is asked. `asked` has the place of a contract
/// in the list, if the run asks it. Two contracts of a plan may have one digest, and are one there.
/// All other units are only run (`Unit::to_pass`), and nothing may be asked of them.
#[must_use]
pub fn asked_units(
    contracts: &[usize],
    asked: impl Fn(usize) -> Option<usize>,
) -> BTreeMap<usize, usize> {
    let mut seen = BTreeSet::new();
    let of = |(place, contract): (usize, &usize)| {
        asked(*contract)
            .filter(|i| seen.insert(*i))
            .map(|i| (place, i))
    };
    contracts.iter().enumerate().filter_map(of).collect()
}

/// **A schedule could not be laid by hand in the step of the last of `tries`**, for `why`: that is
/// told of the run, and of those with other schedules that follow in the step. `gaps` are the lines
/// that these get.
pub fn not_laid(gaps: &mut Vec<String>, tries: &mut [Try], why: &str) {
    let gap = format!("a schedule that the entry facts refuse beside the step's tables was not laid by hand, {why}");
    if let Some(t) = tries.last_mut() {
        t.gaps.push(gap.clone());
    }
    gaps.push(gap);
}

/// Where no kernels ran (`ran`) the way is gone to its end, and what a check says there is worth
/// nothing.
pub fn worth(a: Answer, ran: bool) -> Answer {
    if ran {
        a
    } else {
        Answer::NotAsked(format!("no kernel runs on this GPU; the check said {a:?}"))
    }
}

/// Whether a check compared something, found all right and saw what was planted for it.
fn whole(f: &Found) -> bool {
    f.compared > 0 && f.faults.is_empty() && f.missed.is_empty() && !f.caught.is_empty()
}

/// **What the values' check said by Each**, `said`, a schedule after the other, told in its answer
/// `own` under the step's own schedule. Where all of them are right and saw their planted mistakes,
/// the question [`OTHERS_SCHEDULE`] is asked. The words that the facts fix alike for several rows,
/// `fixed` of them, are left open by a name of their own. One without an answer leaves a question
/// open that nothing closes.
pub fn by_each(own: &mut Found, said: Vec<Answer>, fixed: usize) {
    let (n, mut right) = (said.len(), whole(own));
    for (k, said) in said.into_iter().enumerate() {
        let f = match said {
            Answer::Asked(f) => f,
            other => {
                right = false;
                own.open.push(format!(
                    "{OTHERS_SCHEDULE}, by Each({k}): the values check said {other:?}"
                ));
                continue;
            }
        };
        right &= whole(&f);
        let so = |all: Vec<String>| {
            all.into_iter()
                .map(move |x| format!("{x}, laid by hand, Each({k})"))
        };
        own.compared += f.compared;
        own.faults.extend(so(f.faults));
        own.missed.extend(so(f.missed));
        for x in f.open {
            if !own.open.contains(&x) {
                own.open.push(x);
            }
        }
    }
    own.open
        .extend((fixed > 0).then(|| format!("{FIXED_SCHEDULE}: {} bytes", 4 * fixed)));
    if right {
        own.asked
            .push(format!("{OTHERS_SCHEDULE}: each that may be another one differed from every other, {n} by Each"));
    }
}

/// **What a step left wrong around it is told of each run of the step**, `tries`: which of them
/// wrote it nobody knows, and a broken kernel is held against the first of them
/// ([`by_the_steps_own_schedule`]).
pub fn left_around(tries: &mut [Try], what: &[String]) {
    for t in tries {
        t.around.extend(what.iter().cloned());
    }
}

/// The last of `tries` that went by the schedule which its step made. A broken kernel runs under
/// that one too, so what the right one showed there is what counts, and not what it showed under
/// one laid by hand.
#[must_use]
pub fn by_the_steps_own_schedule(tries: &[Try]) -> Option<&Try> {
    tries
        .iter()
        .rev()
        .find(|t| !t.reached.iter().any(|x| x.starts_with(LAID)))
}

/// Sizes in words.
#[must_use]
pub fn sizes_text(s: &Sizes) -> String {
    let all: Vec<String> = s.iter().map(|(n, v)| format!("{n}={v}")).collect();
    if all.is_empty() {
        "-".into()
    } else {
        all.join(",")
    }
}

/// What the check `check` found in `t`, if it was asked.
fn found(t: &Try, check: Check) -> impl Iterator<Item = &Found> {
    t.answers
        .iter()
        .filter(move |a| a.0 == check)
        .filter_map(|a| match &a.1 {
            Answer::Asked(f) => Some(f),
            _ => None,
        })
}

/// The first run whose exact values answer the question of a changed word of the last page of
/// `pool` ([`a_state_answers`]): never of a contract that keeps pages, since a value says nothing
/// of a page.
fn a_state_of(tries: &[Try], pool: &str) -> bool {
    tries
        .iter()
        .filter(|t| t.window.is_some() && !t.keeps_pages)
        .any(|t| {
            let caught = |by: Check, right: bool| -> Vec<&str> {
                let all = found(t, by).filter(|f| !right || whole(f));
                all.flat_map(|f| &f.caught).map(String::as_str).collect()
            };
            let lines = |x: &'_ [String]| x.iter().map(String::to_string).collect::<Vec<_>>();
            let (had, not) = (lines(&t.reached), lines(&t.gaps));
            let run = LastPlaceRun {
                reached: &had.iter().map(String::as_str).collect::<Vec<_>>(),
                not_reached: &not.iter().map(String::as_str).collect::<Vec<_>>(),
                items: t.items,
                memory: &caught(Check::Memory, false),
                values: &caught(Check::Values, true),
            };
            a_state_answers(pool, None, &run)
        })
}

/// **Whether the question `x`, which run `n` left open to the check `check`, was answered**: by the
/// same check in another run that is whole, which caught a fault under the question's name or says
/// that it asked it; or by another check of the same run, which caught one. No run answers what it
/// left open itself, and none that leaves a part of its plan unused answers for a full step.
/// Whether a row goes by another one's words the values alone can say, for the step's own sizes;
/// and of the pool's last page the exact values of a state in it.
fn answered(tries: &[Try], n: usize, check: Check, x: &str) -> bool {
    let names = |all: &[String]| all.iter().any(|y| question(y) == question(x));
    let t = &tries[n];
    if question(x) == OTHERS_SCHEDULE {
        let alike = tries
            .iter()
            .filter(|o| (o.plan, &o.sizes) == (t.plan, &t.sizes));
        return alike
            .flat_map(|o| found(o, Check::Values))
            .any(|f| whole(f) && names(&f.asked));
    }
    if pool_of_last_page(question(x)).is_some_and(|pool| a_state_of(tries, pool)) {
        return true;
    }
    let beside = CHECKS
        .into_iter()
        .filter(|c| *c != check)
        .flat_map(|c| found(t, c))
        .any(|f| names(&f.caught));
    let others = tries
        .iter()
        .enumerate()
        .filter(|(m, o)| *m != n && (t.part || !o.part))
        .map(|x| x.1);
    beside
        || others
            .flat_map(|o| found(o, check))
            .any(|f| whole(f) && (names(&f.caught) || names(&f.asked)))
}

/// Whether `a` is an answer of the check `by` to a run of `c`: it compared something, or there was
/// nothing to compare by right.
fn answers(c: &Contract, t: &Try, by: Check, a: &Answer) -> bool {
    match a {
        Answer::Asked(f) => f.compared > 0,
        Answer::OneItem => by == Check::Neighbours && (t.items == 1 || !c.states_value),
        Answer::StatesNoValue => by == Check::Values && !c.states_value,
        Answer::NotAsked(_) => false,
    }
}

/// Why `a` is no answer.
fn why_none(t: &Try, a: &Answer) -> String {
    match a {
        Answer::Asked(f) if f.compared > 0 => {
            "asked where the step leaves a part of its plan unused".into()
        }
        Answer::Asked(_) => "it compared nothing".into(),
        Answer::OneItem => format!("told as one item, and it has {}", t.items),
        Answer::StatesNoValue => "told as without a value, and the contract states one".into(),
        Answer::NotAsked(why) => why.clone(),
    }
}

/// **What the runs `tries` say of contract `c`.** Each check that the command does not leave out
/// ([`LEFT_OUT`]) has to compare something in some step that fills its plan: without that it is
/// told as not asked, or as blind where it ran and compared nothing. That a step of one row has no
/// neighbour is the contract's answer only where none of its full steps has more rows.
#[must_use]
pub fn verdict(c: &Contract, tries: &[Try]) -> Verdict {
    let mut out = Verdict::default();
    if tries.is_empty() {
        out.unasked.push("no step of the run asked it".into());
    }
    // A question that several runs leave open is told once, with the first of them; what a plan did
    // not reach, once a plan.
    let mut told = BTreeSet::new();
    let mut open = |t: &Try, x: &str, by: Option<Check>, all: &mut Vec<String>| {
        let of = by.map_or((Some(t.plan), None, x), |c| (None, Some(c), question(x)));
        if told.insert((of.0, of.1, of.2.to_string())) {
            let by = by.map_or(String::new(), |c| format!("{c:?}, "));
            all.push(format!("{by}{}: {x}", describe_try(t)));
        }
    };
    let without = |a: &(Check, Answer)| matches!(&a.1, Answer::NotAsked(why) if why == LEFT_OUT);
    out.left_out = tries
        .iter()
        .flat_map(|t| &t.answers)
        .filter(|a| without(a))
        .map(|a| a.0)
        .collect();
    // The command asked such steps alone: then they stand for the full ones, and what no run of
    // them was asked beside their two checks is left out by it.
    let alone = !tries.is_empty() && tries.iter().all(|t| t.lengths);
    let given = |c: &Check| tries.iter().flat_map(|t| &t.answers).any(|a| a.0 == *c);
    let of_lengths = |c: &Check| OF_LENGTHS.contains(c) || alone && given(c);
    if alone {
        out.left_out
            .extend(CHECKS.into_iter().filter(|c| !of_lengths(c)));
    }
    let full = |t: &Try| !t.part || alone;
    let more = c.states_value && tries.iter().any(|t| full(t) && t.items > 1);
    let asked: Vec<Check> = CHECKS
        .into_iter()
        .filter(|c| !out.left_out.contains(c))
        .collect();
    for &check in asked.iter().filter(|_| !tries.is_empty()) {
        let of = |t: &Try| {
            t.answers
                .iter()
                .filter(|a| a.0 == check)
                .map(|a| a.1.clone())
                .collect::<Vec<_>>()
        };
        out.compared.insert(
            check,
            tries
                .iter()
                .flat_map(|t| found(t, check))
                .map(|f| f.compared)
                .sum(),
        );
        let owes = |t: &Try| !t.lengths || of_lengths(&check);
        let twice = tries.iter().find(|t| of(t).len() != usize::from(owes(t)));
        out.unasked.extend(
            twice.map(|t| format!("{check:?}, {}: {} answers", describe_try(t), of(t).len())),
        );
        let settles = |t: &Try, a: &Answer| {
            answers(c, t, check, a) && !(more && matches!(a, Answer::OneItem))
        };
        if tries
            .iter()
            .any(|t| full(t) && of(t).iter().any(|a| settles(t, a)))
        {
            // A run in which it gave none is one question more.
            for t in tries {
                let none = of(t).into_iter().filter(|a| !answers(c, t, check, a));
                none.for_each(|a| {
                    open(
                        t,
                        &format!("no answer here, {}", why_none(t, &a)),
                        Some(check),
                        &mut out.open,
                    )
                });
            }
            continue;
        }
        let ran = tries
            .iter()
            .any(|t| of(t).iter().any(|a| matches!(a, Answer::Asked(_))));
        // The reason of a run that owed an answer, a full one's first, and not that of one which
        // had nothing to ask.
        let none = |part: bool| {
            let of = |t| {
                of(t)
                    .into_iter()
                    .find(|a| part || !answers(c, t, check, a))
                    .map(|a| (t, a))
            };
            tries.iter().filter(|t| t.part == part).find_map(of)
        };
        let why = none(false)
            .or_else(|| none(true))
            .map(|(t, a)| format!("{}: {}", describe_try(t), why_none(t, &a)));
        let why = format!(
            "{check:?}, no answer in a full step, {}",
            why.unwrap_or("no run asked it".into())
        );
        if ran && out.compared[&check] == 0 {
            &mut out.blind
        } else {
            &mut out.unasked
        }
        .push(why);
    }
    if tries.windows(2).any(|t| t[0].ran != t[1].ran) {
        out.unasked.push(OTHER_LAUNCHES.into());
    }
    for (n, t) in tries.iter().enumerate() {
        out.faults.extend(
            t.around
                .iter()
                .map(|x| format!("around the step, {}: {x}", describe_try(t))),
        );
        // Another step of the same plan may have had the longest request.
        let longest = tries
            .iter()
            .filter(|o| o.plan == t.plan)
            .filter_map(|o| o.window.map(|w| w.0))
            .max();
        if let Some((had, most)) = t
            .window
            .filter(|(had, most)| Some(*had) == longest && had != most)
        {
            open(
                t,
                &format!(
                    "the longest request has {had} rows, and a step of this plan can have {most}"
                ),
                None,
                &mut out.open,
            );
        }
        // The last page of the pool: one step of the plan reaches it, and a smaller one after it
        // need not. So has one the last place of a store of values, which a step without kept rows
        // can have too.
        let had = |x: &String| {
            let of_values = x.ends_with(NO_LAST_PLACE);
            let has = |o: &&Try| {
                o.plan == t.plan && (of_values || o.window.is_some()) && !o.gaps.contains(x)
            };
            reached(
                x,
                tries
                    .iter()
                    .filter(has)
                    .flat_map(|o| &o.reached)
                    .map(String::as_str),
            )
        };
        t.gaps
            .iter()
            .filter(|x| !had(x))
            .for_each(|x| open(t, x, None, &mut out.open));
        let alike = tries
            .iter()
            .filter(|o| o.plan == t.plan && o.sizes == t.sizes)
            .flat_map(|o| &o.reached);
        for way in ways_missing(&t.reached, &alike.collect::<Vec<_>>()) {
            open(
                t,
                &format!("no run has the schedule laid by hand: {way}"),
                None,
                &mut out.open,
            );
        }
        for (check, a) in &t.answers {
            let Answer::Asked(f) = a else { continue };
            let planted = |x: &String| *check != Check::Memory || planted_in_memory(x);
            if f.compared > 0
                && ![&f.caught, &f.missed, &f.idle]
                    .into_iter()
                    .flatten()
                    .any(planted)
            {
                out.blind.push(format!(
                    "{check:?}, {}: no planted fault was tried, so its yes says nothing",
                    describe_try(t)
                ));
            }
            out.faults.extend(
                f.faults
                    .iter()
                    .map(|x| format!("{check:?}, {}: {x}", describe_try(t))),
            );
            out.blind.extend(
                f.missed
                    .iter()
                    .map(|x| format!("{check:?}, {}: did not catch {x}", describe_try(t))),
            );
            let elsewhere = |x: &&String| {
                let all = tries.iter().flat_map(|o| found(o, *check));
                all.flat_map(|f| &f.caught)
                    .any(|y| question(y) == question(x))
            };
            let idle = f.idle.iter().filter(|x| !elsewhere(x));
            let idle = idle.map(|x| {
                format!(
                    "{check:?}, {}: {x} changes nothing here, and no other run caught it",
                    describe_try(t)
                )
            });
            out.blind.extend(idle);
            let left = f.open.iter().filter(|x| !answered(tries, n, *check, x));
            left.for_each(|x| open(t, x, Some(*check), &mut out.open));
        }
    }
    let text = without_the_longest_text(c, tries, &asked);
    if alone {
        out.open.extend(text);
    } else {
        out.unasked.extend(text);
    }
    if asked.contains(&Check::Memory) {
        let never = never_changed(tries).into_iter();
        out.unasked.extend(never.map(|(plan, t)| {
            format!("Memory, plan {plan}: no run went to its end with another word of {t}: each value that was tried was refused, or broke a fact on the way")
        }));
    }
    // Of kept rows some run has to see a changed word of the pool's last page, on each GPU: a page
    // number that a kernel cuts short is wrong there first.
    if asked.contains(&Check::Memory) && tries.iter().any(|t| t.window.is_some()) {
        let caught: Vec<&str> = tries
            .iter()
            .flat_map(|t| found(t, Check::Memory))
            .flat_map(|f| &f.caught)
            .map(String::as_str)
            .collect();
        let gpus: BTreeSet<u64> = tries.iter().flat_map(|t| &t.ran).map(|r| r.rank).collect();
        let by_a_state = |g: u64| {
            let reached = tries.iter().flat_map(|t| &t.reached).map(String::as_str);
            pools_reached(g, reached)
                .into_iter()
                .any(|pool| a_state_of(tries, pool))
        };
        let unseen = gpus
            .into_iter()
            .filter(|g| !saw_last_page(*g, caught.iter().copied()) && !by_a_state(*g));
        out.open
            .extend(unseen.map(|g| format!("Memory: no run saw {WORD_OF_LAST_PAGE} on GPU {g}")));
    }
    out
}

/// **Why no step with the longest text answers for a contract**, `tries` being its runs and `asked`
/// the checks of the command: `None` where one does for each check, or where the contract reads and
/// writes no kept rows. A kernel can be right for each text that a step's own rows make and wrong
/// beyond, for its error may grow with the length, and with the size of the scores at once, as that
/// of AMD's paged attention did. So the values count there only where each set of made numbers was
/// judged at the longest row ([`SETS_AT_THE_LONGEST`]). One plan's step is enough; what the others
/// lack is an open question.
fn without_the_longest_text(c: &Contract, tries: &[Try], asked: &[Check]) -> Option<String> {
    let rows = |t: &Try| t.window.map(|w| w.0);
    let had = tries.iter().filter_map(rows).max()?;
    let longest: Vec<&Try> = tries
        .iter()
        .filter(|t| t.window.is_some() && t.longest_text)
        .collect();
    if longest.is_empty() {
        let most = tries.iter().filter_map(|t| t.window).map(|w| w.1).max()?;
        return Some(format!(
            "{NO_LONGEST_TEXT}: no step has it, the longest had {had} rows of {most}"
        ));
    }
    let short = |f: &Found| f.open.iter().any(|x| question(x) == SETS_AT_THE_LONGEST);
    let by = |t: &Try, check: Check| {
        let mut of = t.answers.iter().filter(|a| a.0 == check).map(|a| &a.1);
        of.any(|a| answers(c, t, check, a) && !matches!(a, Answer::Asked(f) if short(f)))
    };
    let none: Vec<String> = asked
        .iter()
        .filter(|c| !longest.iter().any(|t| by(t, **c)))
        .map(|c| format!("{c:?}"))
        .collect();
    (!none.is_empty()).then(|| {
        let of = longest
            .iter()
            .flat_map(|t| t.answers.iter().map(move |a| (*t, a)));
        let why = |(t, a): (&Try, &(Check, Answer))| match &a.1 {
            Answer::Asked(f) if short(f) => f
                .open
                .iter()
                .find(|x| question(x) == SETS_AT_THE_LONGEST)
                .cloned(),
            a => Some(why_none(t, a)),
        };
        let first = of
            .filter(|(_, a)| none.contains(&format!("{:?}", a.0)))
            .find_map(why)
            .unwrap_or_default();
        format!(
            "{NO_LONGEST_TEXT}: a step has it, and it has no whole answer of {}: {first}",
            none.join(", ")
        )
    })
}

/// Where a run was.
fn describe_try(t: &Try) -> String {
    format!("plan {} at {}", t.plan, sizes_text(&t.sizes))
}

/// **What refused a broken kernel** that stood in a right one's place: the faults that the checks
/// told of it, with the check's name, and whether one of these checks can be believed: it asked the
/// `right` kernel in the same place, compared something, told no fault and saw all of its own
/// planted ones. No fault: nothing refused it. That a check was blind or not asked is no refusal.
#[must_use]
pub fn refused(right: Option<&Try>, broken: &[(Check, Answer)]) -> (Vec<String>, bool) {
    let good = |f: &Found| f.compared > 0 && f.faults.is_empty() && f.missed.is_empty();
    let believable = |c: Check| right.is_some_and(|t| t.around.is_empty() && found(t, c).any(good));
    let (mut by, mut believed) = (vec![], false);
    for (check, a) in broken {
        let Answer::Asked(f) = a else { continue };
        by.extend(f.faults.iter().map(|x| format!("{check:?}: {x}")));
        believed |= !f.faults.is_empty() && believable(*check);
    }
    (by, believed)
}

/// What the name of a table ends with that holds the words of guards which shut a row out: no live
/// row goes by them, so nothing may show another word there.
pub const SHUT: &str = "guards of rows that are not there";

/// The table that a line of the memory check about one word of a table speaks of:
/// `word 3 of buffer 0: Seen(Word(5))`.
fn table_of(line: &str) -> Option<&str> {
    line.strip_prefix("word ")?
        .split_once(" of ")?
        .1
        .rsplit_once(": ")
        .map(|x| x.0)
}

/// **The tables, each by its plan, of which no run went to its end with another word, though the
/// entry facts leave some word another value**: every value that was tried was refused before a
/// launch, or broke a fact on the way so that the launches after it were not made. A kernel that
/// reads such a table one place off gives what the check expects, so the contract is not asked
/// there, whatever else was. A word that the facts fix has no other value, and none is owed. A
/// table's name is a buffer's number of one plan, so another plan's word does not answer for it.
fn never_changed(tries: &[Try]) -> BTreeSet<(usize, &str)> {
    let all = || {
        tries
            .iter()
            .flat_map(|t| found(t, Check::Memory).map(|f| (t.plan, f)))
    };
    let seen: BTreeSet<_> = all()
        .flat_map(|(q, f)| f.caught.iter().filter_map(move |x| Some((q, table_of(x)?))))
        .collect();
    let without = |x: &&String| {
        [": NoCandidateFound(", ": Stopped("]
            .iter()
            .any(|why| x.contains(why))
    };
    let left = all().flat_map(|(q, f)| {
        f.open
            .iter()
            .filter(without)
            .filter_map(move |x| Some((q, table_of(x)?)))
    });
    left.filter(|t| !t.1.ends_with(SHUT) && !seen.contains(t))
        .collect()
}

/// The kinds of open questions, each by what its name begins with.
const KINDS: [(&str, &str); 5] = [
    ("word ", "another word in a table"),
    ("a changed word", "a changed word of a last page"),
    ("no run saw", "a changed word of a last page"),
    ("entry fact ", "an entry fact at its edge"),
    ("launch ", "a moved pointer"),
];

/// How many of the questions `open` are of each kind, as the last line says it: a number alone does
/// not tell whoever reads it what no yes covers.
fn by_kind<'x>(open: impl Iterator<Item = &'x String>) -> String {
    let mut of: BTreeMap<&str, usize> = BTreeMap::new();
    for x in open {
        // Behind the check, the plan and its sizes.
        let name = x.split_once(": ").map_or(x.as_str(), |x| x.1);
        let kind = KINDS
            .iter()
            .find(|k| name.starts_with(k.0))
            .map_or("others", |k| k.1);
        *of.entry(kind).or_default() += 1;
    }
    let all: Vec<String> = of.iter().map(|(kind, n)| format!("{n} {kind}")).collect();
    if all.is_empty() {
        String::new()
    } else {
        format!(" ({})", all.join(", "))
    }
}

/// How a run ends, as the program's exit code. The first that holds counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// No fault in any contract that was named, each asked check gave an answer for each of them
    /// and saw what was planted for it. What was not asked beside that is told, and counted in the
    /// last line.
    NoFault = 0,
    /// A kernel is faulty.
    Fault = 1,
    /// No kernel was found faulty, and a check did not see a fault that was planted for it.
    Blind = 2,
    /// Nothing is wrong, and for some contract a check that the command asks gave no answer, or no
    /// step asked it.
    NotAsked = 3,
    /// The run itself broke: no yes and no no.
    Broken = 4,
}

/// **The contracts that the command names**, by their places in `all`, whether or not a plan that
/// the run takes runs them ([`Contract::is_named`]).
#[must_use]
pub fn wanted(all: &[Contract], only: &[String]) -> BTreeSet<usize> {
    (0..all.len())
        .filter(|i| only.iter().any(|x| all[*i].is_named(x)))
        .collect()
}

/// **Which of the contracts `wanted` the words of the command leave out with their plans**, `asked`
/// being those that a taken plan runs: a kernel's name is that of contracts in many plans, and
/// `--plans` names some. One that is named by its own digits is never left out so, nor are those of
/// a name of which none is asked: they stay, and nobody asked them.
#[must_use]
pub fn beside(
    all: &[Contract],
    only: &[String],
    wanted: &BTreeSet<usize>,
    asked: &BTreeSet<usize>,
) -> BTreeSet<usize> {
    let kept = |i: usize| {
        let of = only.iter().filter(|x| all[i].is_named(x));
        of.into_iter().any(|x| {
            all[i].digest.starts_with(x.as_str()) || !asked.iter().any(|a| all[*a].is_named(x))
        })
    };
    wanted
        .iter()
        .copied()
        .filter(|i| !asked.contains(i) && !kept(*i))
        .collect()
}

/// That no broken kernel stands for the whole run beside those that are asked after the right ones:
/// nobody could tell whose a fault is. A word that is there and names none is refused too: the run
/// would end as if one had been tried.
///
/// # Errors
/// Both, or one without a name.
pub fn apart(broken: Option<&str>, planted: Option<&str>) -> Result<(), String> {
    for (word, value) in [("BROKEN", broken), ("PLANTED", planted)] {
        if value.is_some_and(|v| v.split(',').all(|x| x.trim().is_empty())) {
            return Err(format!("{word} is set and names no broken kernel"));
        }
    }
    match (broken, planted) {
        (Some(b), Some(p)) => Err(format!(
            "BROKEN {b} beside PLANTED {p}: a run has one of the two"
        )),
        _ => Ok(()),
    }
}

/// That a run which is to do nothing wrong on purpose (`--plants none`) asks only what can be asked
/// so: the neighbours' check and the graph's launch a planted fault to show that they see one, and
/// so does a run with a broken kernel. All checks are asked where none is named. A run that only
/// moves no pointer (`--plants unmoved`) may ask them all.
///
/// # Errors
/// One of those is asked.
pub fn without_plants(checks: &[Check], broken: bool) -> Result<(), String> {
    if broken {
        return Err("--plants none beside a broken kernel".into());
    }
    let checks = if checks.is_empty() {
        &CHECKS[..]
    } else {
        checks
    };
    match checks.iter().find(|c| !matches!(c, Check::Memory | Check::Values)) {
        Some(c) => {
            Err(format!("--plants none: the check {c:?} plants a fault on the card: name --checks memory,values"))
        }
        None => Ok(()),
    }
}

/// **What `SHARE_GPU=<GiB>` asks for**: the bytes that this program takes of each GPU, which it
/// shares with others of its kind. None: it has its GPUs alone. What is done wrong on purpose may
/// end a GPU's work, and so that of all on it: on a card (`on_card`) the word goes with
/// `--plants none` alone (`plants_nothing`). A judge opens no GPU.
///
/// # Errors
/// The word is no number of GiB, or it stands where nothing may be shared.
pub fn shared(
    word: Option<&str>,
    on_card: bool,
    plants_nothing: bool,
    judges: bool,
) -> Result<Option<NonZeroU64>, String> {
    let Some(gib) = word else {
        return Ok(None);
    };
    if judges {
        return Err("SHARE_GPU beside --judge, which opens no GPU".into());
    }
    if on_card && !plants_nothing {
        return Err(
            "SHARE_GPU: on a card with --plants none alone, for a planted fault may end the work of all on the GPU"
                .into(),
        );
    }
    let bytes = gib.parse::<u64>().ok().and_then(|n| n.checked_mul(1 << 30));
    let bytes = bytes.and_then(NonZeroU64::new);
    bytes
        .map(Some)
        .ok_or_else(|| format!("SHARE_GPU={gib}: no number of GiB"))
}

/// **The end of a judge's run**: `end`, but for a card's run that did not come to its own end
/// (`ended`), or of which some file could not be judged (`refused`). What was found stands after
/// that.
#[must_use]
pub fn judged(end: (End, String), ended: bool, refused: &[String]) -> (End, String) {
    let mut why = vec![];
    why.extend((!ended).then(|| "the card's run did not come to its end".to_string()));
    why.extend(refused.iter().cloned());
    if why.is_empty() {
        end
    } else {
        (
            End::Broken,
            format!(
                "BROKEN OFF: {}; what was judged says: {}",
                why.join("; "),
                end.1
            ),
        )
    }
}

/// **The end of a run, and its last line**: `said` has the verdict of each contract that the
/// command names. `planted`: a broken kernel stood in a right one's place for the whole run, so
/// that no fault was found is itself the blindness of the checks. `left`: the broken kernels, asked
/// after the right ones, that nothing refused, those that never stood among them.
#[must_use]
pub fn end(said: &[(Contract, Verdict)], planted: Option<&str>, left: &[String]) -> (End, String) {
    let of = |word: &str| {
        said.iter()
            .filter(|x| x.1.word() == word)
            .map(|x| x.0.name())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let has = |word: &str| said.iter().any(|x| x.1.word() == word);
    let names = |all: &[Check]| {
        all.iter()
            .map(|c| format!("{c:?}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let (left_out, checks): (Vec<Check>, Vec<Check>) = CHECKS
        .into_iter()
        .partition(|c| said.iter().any(|x| x.1.left_out.contains(c)));
    let open: usize = said.iter().map(|x| x.1.open.len()).sum();
    let kinds = by_kind(said.iter().flat_map(|x| &x.1.open));
    let mut asked = format!(
        "{} contracts, {open} questions not asked{kinds}",
        said.len()
    );
    if !left_out.is_empty() {
        asked += &format!(
            "; asked: {}; left out by the command: {}",
            names(&checks),
            names(&left_out)
        );
    }
    let compared = |c: &Check| said.iter().filter_map(|x| x.1.compared.get(c)).sum::<u64>();
    let compared: Vec<String> = checks
        .iter()
        .map(|c| format!("{c:?} {}", compared(c)))
        .collect();
    asked += &format!("; compared: {}", compared.join(", "));
    let first = |of: fn(&Verdict) -> &Vec<String>| {
        said.iter()
            .find_map(|x| of(&x.1).first())
            .map_or("", String::as_str)
    };
    let mut blind = vec![];
    blind.extend(has("BLIND").then(|| {
        let first = first(|v| &v.blind);
        format!(
            "a check showed nothing, or did not see what was planted for it, in {}, the first: {first}",
            of("BLIND")
        )
    }));
    blind.extend(
        (!left.is_empty())
            .then(|| format!("nothing refused the broken kernels {}", left.join(", "))),
    );
    if has("FAULT") {
        (
            End::Fault,
            format!(
                "FAULT in {}, the first: {}; {asked}",
                of("FAULT"),
                first(|v| &v.faults)
            ),
        )
    } else if !blind.is_empty() {
        (End::Blind, format!("BLIND: {}; {asked}", blind.join("; ")))
    } else if said.is_empty() {
        (End::NotAsked, format!("NOT ASKED: no contract; {asked}"))
    } else if has("NOT ASKED") {
        (
            End::NotAsked,
            format!(
                "NOT ASKED: {}, the first: {}; {asked}",
                of("NOT ASKED"),
                first(|v| &v.unasked)
            ),
        )
    } else if let Some(what) = planted {
        (End::Blind, format!("BLIND: {what} stood in the place of the right kernel, and no fault was found; {asked}"))
    } else {
        (End::NoFault, format!("NO FAULT FOUND; {asked}"))
    }
}

/// The lines about one run of contract `c` on `gpus` GPUs: where it was, what was launched, and
/// what each check answered. Said as soon as the run has its answers, so that a program whose time
/// is up has told them.
#[must_use]
pub fn run_lines(c: &Contract, gpus: usize, t: &Try) -> Vec<String> {
    let how = match (t.lengths, t.part) {
        (true, _) => "by lengths",
        (_, true) => "part",
        _ => "full",
    };
    let mut out = vec![format!(
        "RUN {}, plan {} {how} at {}, {} items",
        c.name(),
        t.plan,
        sizes_text(&t.sizes),
        t.items
    )];
    out.extend(
        t.window
            .map(|(had, most)| format!("  the longest request has {had} rows of {most}")),
    );
    let launch = |l: &Ran| {
        format!(
            "  launch {}.{} rank {} {} {}",
            l.event, l.place, l.rank, l.digest, l.entry
        )
    };
    out.extend(t.ran.iter().map(launch));
    out.extend(t.gaps.iter().map(|x| format!("  NOT REACHED: {x}")));
    out.extend(t.reached.iter().map(|x| format!("  REACHED: {x}")));
    for (check, a) in &t.answers {
        match a {
            Answer::Asked(f) => {
                out.push(format!("  {check:?}: compared {}", f.compared));
                let two = *check == Check::Graph && gpus > 1;
                out.extend(two.then(|| format!("  both GPUs: compared {}", f.both)));
                let lists = [
                    ("FAULT", &f.faults),
                    ("CAUGHT", &f.caught),
                    ("MISSED", &f.missed),
                    ("IDLE", &f.idle),
                    ("OPEN", &f.open),
                    ("ASKED", &f.asked),
                ];
                for (word, all) in lists {
                    out.extend(all.iter().map(|x| format!("  {check:?} {word} {x}")));
                }
            }
            Answer::OneItem if c.states_value => {
                out.push(format!("  {check:?}: one item, no neighbour"))
            }
            Answer::OneItem => out.push(format!(
                "  {check:?}: the contract names no rows, so no neighbour was asked"
            )),
            Answer::StatesNoValue => out.push(format!("  {check:?}: the contract states no value")),
            Answer::NotAsked(why) => out.push(format!("  {check:?}: NOT ASKED: {why}")),
        }
    }
    out
}
