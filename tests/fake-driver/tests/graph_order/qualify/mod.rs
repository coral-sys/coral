//! **One suspect kernel, asked in its place**: the served target is opened as it is served, takes
//! the steps of the plans that run a contract, on the last pages of its pool, and that contract is
//! asked the four questions on the plan's own buffers. What the answers come to is said in
//! [`decide`]; the steps are [`steps`]. Nothing here judges a number, and no server, build or gate
//! reads what is said.
//!
//! `QUALIFY="--out <folder> --only <digits of a contract, a kernel's name, or an operator's id>,..
//! [--plans <requests>x<rows>,..] [--windows longest|full|lengths] [--lengths <rows>,..]
//! [--slides <rows>] [--plants all|unmoved|none] [--steps all|full] [--checks
//! memory,neighbours,values,graph]"` beside `GRAPH_ORDER`, which has the words of `coral serve`.
//! With `--values later` the values are judged after the card's step, by `QUALIFY="--out <folder>
//! --judge <the card's folder> [--only ..] [--at-once <n>]"`: [`two_steps`].
pub mod broken;
pub mod aux_inputs;
pub mod decide;
pub mod graph;
pub mod graph_on;
pub mod steps;
pub mod two_steps;
pub mod value_rows;
pub mod windows;

use crate::drive::{
    change_places, drafts_alone, ended_keeps_its_pages, on, placed, placed_at, prompt, Fixed,
    Places, Running, GREEDY,
};
use crate::engine::aux_inputs::Kind;
use crate::engine::heads::long_text;
use crate::engine::memory::Marked;
use crate::engine::memory_on;
use crate::engine::ranges::{both, joined, without, Span};
use crate::engine::unit::{states_value, Unit};
use crate::engine::values::{Said, Stop};
use crate::engine::values_on;
use crate::items::us;
use crate::engine::{
    planted, Bytes, Engine, Held, LastPage, Request, Setting, OWN_WORDS, laid, laid_on,
};
use crate::{gpu, say};
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{BodyNodeData, ContractData, DeploymentData, DeviceKindData, PlanData};
use coral_plan_ir::ids::PlanIx;
use coral_plan_devices::contract_bytes::key_bytes;
use coral_oracle::longest::{longest_in, most_rows, LongestIn, PageStore};
use coral_oracle::questions::{LAID, LAST_PAGE, LAST_PLACE, NO_LAST_PAGE, NO_LAST_PLACE};
use coral_tcb::digest::sha256;
use decide::{Answer, Check, Contract, End, Found, Ran, Sizes, Try, Verdict, CHECKS};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::rc::Rc;
use std::sync::OnceLock;

type R<T> = Result<T, String>;

/// **One check**: it finds the unit's inputs as the units before it left them, and puts back every
/// byte that it changed outside the step's storage. An error ends the run as broken.
pub type Ask = fn(&mut Engine<'_, '_>, &Setting, &Unit, &Around) -> R<Answer>;

/// **What outlives a step**: the pool, the tables and the weights. What some unit of the step may
/// write there is held against each unit by the checks; the rest is compared once, around all of
/// them, but for the weights: no step may write those, so they are compared once around all steps
/// ([`run`]).
pub struct Around {
    /// What some unit of the step may write.
    pub near: Vec<Span>,
    /// Other steps of the plan, taken before this one with other requests, which have ended: their
    /// numbers and tables; or why there are none.
    pub others: R<Vec<Setting>>,
    /// Where the values' calls are written down, if they are judged later.
    pub calls: Option<Rc<two_steps::Calls>>,
    /// Of a drafter's passes what their units before the asked one may have written: there nothing
    /// stands any more that the step handed on. Empty of a step.
    pub written: Vec<Span>,
    far: Marked,
}

/// **The weights that the steps of a run have named**, compared once around all of them, each by
/// the name that its plan gives it.
#[derive(Default)]
struct Weights {
    marks: Marked,
    names: BTreeSet<(Span, String)>,
}

impl Weights {
    fn watch(&mut self, e: &mut Engine<'_, '_>, new: Vec<(Span, String)>) -> R<()> {
        self.marks
            .watch(e, &new.iter().map(|x| x.0).collect::<Vec<_>>())?;
        self.names.extend(new);
        Ok(())
    }

    /// What is watched on each GPU: of each kind of name how many, their bytes, and the first of
    /// them.
    fn told(&self) -> Vec<String> {
        let mut of: BTreeMap<(usize, &str), (usize, u64, &str)> = BTreeMap::new();
        for (x, name) in &self.names {
            // The tables go by their whole names: there are few, and a step that writes one is
            // found here.
            let kind = if name.starts_with("Shared") {
                name.as_str()
            } else {
                name.split('(').next().unwrap_or(name)
            };
            let of = of.entry((x.gpu, kind)).or_insert((0, 0, name.as_str()));
            *of = (of.0 + 1, of.1 + x.bytes, of.2);
        }
        of.iter()
            .map(|((gpu, kind), (n, bytes, first))| {
                format!("WATCHED around all steps, GPU {gpu}: {n} of {kind}, {bytes} bytes, the first is {first}")
            })
            .collect()
    }

    /// The names of what lies in `piece`.
    fn names_in(&self, piece: &Span) -> Vec<&str> {
        let meets = |x: &Span| x.gpu == piece.gpu && x.at < piece.end() && piece.at < x.end();
        self.names
            .iter()
            .filter(|x| meets(&x.0))
            .map(|x| x.1.as_str())
            .collect()
    }
}

impl Around {
    /// `weights` gets those that the step's plan names and none of its units may write. What is
    /// held beside the storage, the pool and the tables counts as weights here; a buffer among them
    /// that some unit may write is compared around the step.
    fn before(
        e: &mut Engine<'_, '_>,
        s: &Setting,
        units: &[Unit],
        others: R<Vec<Setting>>,
        weights: &mut Weights,
    ) -> R<Around> {
        let held: Vec<(Held, String, Span)> = e
            .held(s)
            .into_iter()
            .filter(|h| h.0 != Held::Storage)
            .collect();
        let all = joined(held.iter().map(|h| h.2).collect());
        let near = both(
            &joined(
                units
                    .iter()
                    .flat_map(|u| u.classes.may_write.clone())
                    .collect(),
            ),
            &all,
        );
        let still = held
            .into_iter()
            .filter(|h| h.0 == Held::Weight && both(&[h.2], &near).is_empty());
        weights.watch(e, still.map(|h| (h.2, h.1)).collect())?;
        let still = weights.marks.spans();
        // The server's own step has run by now, so nobody could say whose write a change there is.
        if !both(&near, &still).is_empty() {
            return Err(
                "a unit of this step may write what no step before it could, and it is compared around all steps"
                    .into(),
            );
        }
        let mut far = Marked::default();
        far.watch(e, &without(&without(&all, &near), &still))?;
        Ok(Around {
            near,
            others,
            calls: None,
            written: vec![],
            far,
        })
    }

    /// [`Engine::unit_in_its_turn`], with the other steps' tables beside the step's.
    fn in_its_turn(&mut self, e: &mut Engine<'_, '_>, s: &mut Setting, u: &Unit) -> R<Unit> {
        let others = self.others.as_mut().map_or(&mut [][..], |o| &mut o[..]);
        e.unit_in_its_turn(s, others, u)
    }

    /// What changed, by its place ([`Marked::changed`]).
    fn changed_places(&self, e: &mut Engine<'_, '_>, s: &Setting) -> R<Vec<String>> {
        let odd = self.far.changed(e)?;
        let held = e.held(s);
        let name = |x: &Span| {
            let of = held
                .iter()
                .find(|h| h.2.gpu == x.gpu && h.2.at <= x.at && x.at < h.2.end());
            of.map_or("?", |h| h.1.as_str()).to_string()
        };
        Ok(odd
            .iter()
            .map(|x| {
                format!(
                    "GPU {}, {}, in the {} bytes from {:x} on",
                    x.gpu,
                    name(x),
                    x.bytes,
                    x.at
                )
            })
            .collect())
    }
}

/// Of a unit whose results are others than the step's: its contract's place in the list, its
/// number, and how many bytes.
type Unlike = (usize, usize, u64);

/// **What the server's step left, held against what its units leave when each runs alone.** Junk
/// goes first into all that they may write, so that a launch that does nothing is seen: in the
/// storage, in the pages and in the states, which no other check can fill, as a unit reads there
/// what it writes.
struct MadeAgain {
    left: Vec<Bytes>,
    /// Of each unit that ran, its contract's place in the list, and its results that no later unit
    /// may have written over.
    claimed: Vec<(usize, usize, Vec<Span>)>,
    /// The draft tokens of a drafter's passes: a result that no contract of theirs names. Empty for
    /// a step.
    drafts: Vec<Span>,
}

impl MadeAgain {
    fn before(
        e: &mut Engine<'_, '_>,
        s: &Setting,
        units: &[Unit],
        drafts: Vec<Span>,
    ) -> R<MadeAgain> {
        let of = |k: Held| {
            joined(
                e.held(s)
                    .into_iter()
                    .filter(|h| h.0 == k)
                    .map(|h| h.2)
                    .collect(),
            )
        };
        let may = joined(
            units
                .iter()
                .flat_map(|u| u.classes.may_write.clone())
                .collect(),
        );
        let kept = joined([of(Held::Pool), of(Held::Values)].concat());
        let all = joined([of(Held::Storage), both(&may, &kept)].concat());
        let left = e.get(&all)?;
        e.fresh(s, units)?;
        Ok(MadeAgain {
            left,
            claimed: vec![],
            drafts,
        })
    }

    fn ran(&mut self, u: &Unit, contract: usize) {
        for c in &mut self.claimed {
            c.2 = without(&c.2, &u.classes.may_write);
        }
        let named = (0..u.contract().outputs.len())
            .flat_map(|o| u.output(o))
            .copied();
        let results = joined(
            named
                .chain(both(&self.drafts, &u.classes.may_write))
                .collect(),
        );
        self.claimed.push((contract, u.unit, results));
    }

    /// How many bytes were compared, and the units with others. `None`: the units name no result,
    /// and no draft token is theirs.
    fn compare_results(&self, e: &mut Engine<'_, '_>) -> R<Option<(u64, Vec<Unlike>)>> {
        if self.claimed.iter().all(|c| c.2.is_empty()) {
            return Ok(None);
        }
        let places: Vec<Span> = self.left.iter().map(|x| x.at).collect();
        let now = e.get(&places)?;
        let (mut compared, mut unlike) = (0, vec![]);
        for (contract, unit, results) in &self.claimed {
            let mut others = 0;
            for (x, y) in self.left.iter().zip(&now) {
                for part in both(results, &[x.at]) {
                    let lo = usize::try_from(part.at - x.at.at).map_err(|e| e.to_string())?;
                    let hi = lo + usize::try_from(part.bytes).map_err(|e| e.to_string())?;
                    compared += part.bytes;
                    others += x.bytes[lo..hi]
                        .iter()
                        .zip(&y.bytes[lo..hi])
                        .filter(|(a, b)| a != b)
                        .count() as u64;
                }
            }
            if others > 0 {
                unlike.push((*contract, *unit, others));
            }
        }
        if compared == 0 {
            return Err("no byte of a result was held against the server's step".into());
        }
        Ok(Some((compared, unlike)))
    }
}

fn memory(e: &mut Engine<'_, '_>, s: &Setting, u: &Unit, around: &Around) -> R<Answer> {
    Ok(match memory_on::check(e, s, u, &around.near) {
        Err(why) => Answer::NotAsked(why),
        Ok(x) => {
            let (idle, missed) = x.missed.into_iter().partition(|m| decide::may_be_idle(m));
            Answer::Asked(Found {
                compared: x.compared,
                both: 0,
                faults: x.faults,
                caught: x.caught,
                missed,
                idle,
                open: x.open,
                asked: vec![],
            })
        }
    })
}

fn values(e: &mut Engine<'_, '_>, s: &Setting, u: &Unit, around: &Around) -> R<Answer> {
    if !states_value(u.contract()) {
        return Ok(Answer::StatesNoValue);
    }
    let said = match &around.calls {
        Some(calls) => calls.write(e, s, u)?,
        None => values_on::check(e, s, u),
    };
    values_said(u.unit, said)
}

/// What the values' check says of unit `unit`, as an answer.
fn values_said(unit: usize, said: Result<Said, Stop>) -> R<Answer> {
    let x = match said {
        Err(Stop::Broken(why)) => return Err(format!("unit {unit}, values: {why}")),
        Err(Stop::NotAsked(why)) => return Ok(Answer::NotAsked(why)),
        Err(Stop::Later) => return Ok(Answer::NotAsked(two_steps::LATER.into())),
        Ok(x) => x,
    };
    x.left_out
        .iter()
        .for_each(|row| say(&format!("QUALIFY: Values, a row left out: {row}")));
    say(&format!(
        "QUALIFY: Values, nearest to its limit: {:?}",
        x.nearest
    ));
    let (compared, faults, caught, missed) = (x.compared, x.faults, x.caught, x.missed);
    let (open, idle, asked) = (x.open, x.idle, x.asked);
    Ok(Answer::Asked(Found {
        compared,
        faults,
        caught,
        missed,
        idle,
        open,
        asked,
        both: 0,
    }))
}

/// **The check `c` asked of `u`.** Each puts back what it changed, also where it breaks off. One
/// that a word of the unit's own stopped, in a run that was to be right, has no answer of the right
/// kernel. While a broken kernel stands that is what it did wrong: over the same bytes it left a
/// word that breaks the contract's fact.
///
/// # Errors
/// The check's: the run is broken.
fn answered(c: Check, e: &mut Engine<'_, '_>, s: &Setting, u: &Unit, around: &Around) -> R<Answer> {
    if u.to_pass {
        return Err(format!(
            "unit {} is asked, and what it reads was not worked out",
            u.unit
        ));
    }
    by_its_own_words(ask_of(c)(e, s, u, around))
}

fn by_its_own_words(said: R<Answer>) -> R<Answer> {
    match said {
        Ok(Answer::NotAsked(why)) | Err(why) if why.contains(OWN_WORDS) => {
            Ok(if planted::stands() {
                Answer::Asked(Found {
                    faults: vec![why],
                    ..Found::default()
                })
            } else {
                Answer::NotAsked(why)
            })
        }
        said => said,
    }
}

/// The check that answers `c`.
fn ask_of(c: Check) -> Ask {
    match c {
        Check::Memory => memory,
        Check::Neighbours => |e, s, u, around| crate::neighbours::ask(e, s, u, &around.near),
        Check::Values => values,
        Check::Graph => graph_on::check,
    }
}

/// **The answers of the values' check under schedules in which every two rows have other words
/// somewhere** ([`laid::layings`]), one after the other: a kernel that joins a row by another one's
/// words leaves a part out there, or reads the junk of `storage`. Else why one was not laid.
/// [`decide::by_each`] says what they come to. The caller puts the schedule back.
///
/// # Errors
/// The check's, and the GPU's.
fn by_each(
    e: &mut Engine<'_, '_>,
    s: &Setting,
    u: &Unit,
    around: &Around,
    (free, storage): (&[laid::Table], &[Bytes]),
) -> R<Result<Vec<Answer>, String>> {
    let Some(n) = laid::layings(free) else {
        return Ok(Err(
            "Each: a word has too few numbers to differ from every other one in a few layings"
                .into(),
        ));
    };
    // All of them first: in a run of two steps a laying leaves a file, and one without the others
    // is none that the judge knows.
    for way in (0..n).map(laid::Way::Each) {
        if let Some(why) = laid_on::lay(e, s, u, free, way)? {
            return Ok(Err(format!("{way:?}: {why}")));
        }
    }
    let mut out = vec![];
    for k in 0..n {
        let way = laid::Way::Each(k);
        if let Some(why) = laid_on::lay(e, s, u, free, way)? {
            return Err(format!("{way:?}: laid once, and refused now: {why}"));
        }
        say(&format!(
            "QUALIFY: LAID by hand for the values, {way:?}: {:?}",
            laid::words(free, way)
        ));
        around.calls.iter().for_each(|calls| calls.laid(Some(k)));
        let said = answered(Check::Values, e, s, u, around);
        around.calls.iter().for_each(|calls| calls.laid(None));
        out.push(said?);
        e.put(storage)?;
    }
    Ok(Ok(out))
}

/// The words of the command.
struct Words {
    out: PathBuf,
    /// The contracts that are asked, by the first digits of their digests or by a kernel's name
    /// ([`Contract::is_named`]). None, for a judge alone: all of the card's step.
    only: Vec<String>,
    /// The sizes of the plans that are asked, as `32x512`; none: all that run an asked contract.
    plans: Vec<String>,
    /// The last request of each step is as long as the server lets one be. With `--windows full`
    /// the step fills its class alone, and so in a run with BROKEN: a contract that goes by a
    /// request's length is not asked whole then, and its verdict says so.
    longest: bool,
    /// `--windows lengths`: the steps with texts of many lengths ([`steps::by_lengths`]) and no
    /// other. For contracts that a run asked before there were such steps, and for a broken kernel
    /// that is wrong at one length.
    lengths_alone: bool,
    /// `--lengths`: the rows of those texts, in the place of [`steps::LENGTHS`].
    lengths: Vec<usize>,
    /// `--slides`: the window of the asked attentions whose operators name none ([`slides`]).
    slides: Option<usize>,
    /// `--steps full`: no further step of a plan ([`steps::beside`]). Else (`all`) they stand after
    /// its full step.
    parts: bool,
    /// The checks that are asked. One that is left out is told as NOT ASKED.
    checks: Vec<Check>,
    /// `--values later`: the values are judged after this run, from the files that it leaves.
    later: bool,
    /// `--judge`: the folder of such a run, whose values are judged now, without a GPU. What was
    /// asked, and in which steps, is that run's.
    judge: Option<PathBuf>,
    /// How many units are judged side by side; each takes what processors it finds free.
    at_once: usize,
    /// `SHARE_GPU`: the bytes that this program takes of each GPU, beside others of its kind. None:
    /// it is alone.
    share: Option<std::num::NonZeroU64>,
}

/// Whether the program was started to ask a kernel.
pub fn asked() -> bool {
    std::env::var_os("QUALIFY").is_some()
}

/// Whether it asks for steps with the longest text.
pub fn has_long_texts() -> bool {
    asked() && parse_command().is_ok_and(|w| w.longest)
}

fn parse_command() -> R<Words> {
    let all = std::env::var("QUALIFY").map_err(|e| format!("QUALIFY: {e}"))?;
    let (mut out, mut only, mut plans, mut longest) = (None, vec![], vec![], None);
    let (mut checks, mut parts) = (vec![], true);
    let mut lengths_alone = false;
    let mut lengths: Vec<usize> = vec![];
    let (mut later, mut judge, mut at_once, mut slides) = (false, None, 1, None);
    let list = |value: &str| {
        value
            .split(',')
            .filter(|x| !x.is_empty())
            .map(str::to_string)
            .collect::<Vec<_>>()
    };
    let (mut no_plants, mut unmoved) = (false, false);
    let mut left = all.split_whitespace();
    while let Some(name) = left.next() {
        let value = left
            .next()
            .ok_or_else(|| format!("{name} without a word"))?;
        match name {
            "--out" => out = Some(PathBuf::from(value)),
            "--only" => only.extend(list(value)),
            "--plans" => plans.extend(list(value)),
            "--checks" => {
                for x in list(value) {
                    let of = |c: &Check| format!("{c:?}").to_lowercase() == x;
                    checks.push(
                        CHECKS
                            .into_iter()
                            .find(of)
                            .ok_or_else(|| format!("--checks {x}: no such check"))?,
                    );
                }
            }
            "--windows" if value == "longest" => longest = Some(true),
            "--windows" if value == "full" => longest = Some(false),
            "--windows" if value == "lengths" => (longest, lengths_alone) = (Some(false), true),
            "--lengths" => {
                for x in list(value) {
                    lengths.push(x.parse().map_err(|e| format!("--lengths {x}: {e}"))?);
                }
            }
            "--slides" => {
                slides = Some(
                    value
                        .parse()
                        .map_err(|e| format!("--slides {value}: {e}"))?,
                )
            }
            "--steps" if value == "all" => parts = true,
            "--steps" if value == "full" => parts = false,
            "--plants" if value == "none" => (no_plants, unmoved) = (true, false),
            "--plants" if value == "unmoved" => (no_plants, unmoved) = (false, true),
            "--plants" if value == "all" => (no_plants, unmoved) = (false, false),
            "--values" if value == "later" => later = true,
            "--values" if value == "now" => later = false,
            "--judge" => judge = Some(PathBuf::from(value)),
            "--at-once" => {
                at_once = value
                    .parse()
                    .map_err(|e| format!("--at-once {value}: {e}"))?
            }
            _ => {
                let all = "--out, --only, --plans, --checks, --windows longest|full|lengths, --lengths, --slides, --steps all|full, --plants all|unmoved|none, --values now|later, --judge or --at-once";
                return Err(format!("{name} {value}: {all}"));
            }
        }
    }
    let named = |x: &str| match std::env::var_os(x).map(std::ffi::OsString::into_string) {
        Some(Err(v)) => Err(format!("{x} is no text: {}", v.display())),
        Some(Ok(v)) => Ok(Some(v)),
        None => Ok(None),
    };
    decide::apart(named("BROKEN")?.as_deref(), named("PLANTED")?.as_deref())?;
    if (later || judge.is_some()) && planted_words().is_some() {
        return Err("a broken kernel is asked in one step".into());
    }
    if no_plants {
        decide::without_plants(&checks, planted_words().is_some())?;
        planted::plant_none();
    }
    if unmoved {
        if planted_words().is_some() {
            return Err("--plants unmoved beside a broken kernel".into());
        }
        planted::move_none();
    }
    let share = decide::shared(
        named("SHARE_GPU")?.as_deref(),
        gpu::KERNELS_RUN,
        no_plants,
        judge.is_some(),
    )?;
    let given = longest.is_some();
    let longest = longest.unwrap_or(!broken::asked());
    if slides.is_some() && !longest {
        return Err(
            "--slides goes with the longest text, and not with --windows full or BROKEN".into(),
        );
    }
    // One of a single row has no key before its own, and a step ends at a length once.
    let named_twice = lengths.iter().collect::<BTreeSet<_>>().len() < lengths.len();
    if !lengths.is_empty() && (!lengths_alone || named_twice || lengths.iter().any(|l| *l < 2)) {
        return Err(
            "--lengths goes with --windows lengths, and names each length once, of two rows or more"
                .into(),
        );
    }
    if judge.is_some() && (later || !plans.is_empty() || !checks.is_empty() || given || !parts) {
        return Err(
            "--judge takes what is asked from the card's run: --out, --only and --at-once alone"
                .into(),
        );
    }
    if judge.is_none() && only.is_empty() {
        return Err(
            "--only: name a contract, by the first digits of its digest, by a kernel's name, or by an operator's id"
                .into(),
        );
    }
    Ok(Words {
        out: out.ok_or("--out: a folder")?,
        only,
        plans,
        longest,
        lengths_alone,
        lengths: if lengths.is_empty() {
            steps::LENGTHS.to_vec()
        } else {
            lengths
        },
        slides,
        parts: parts && !lengths_alone,
        checks: if checks.is_empty() {
            CHECKS.to_vec()
        } else {
            checks
        },
        later,
        judge,
        at_once,
        share,
    })
}

/// One step that the run takes, and what is asked in it.
struct Turn<'x> {
    /// The number of the plan that takes the step: two plans of a target may have one size.
    plan: usize,
    full: steps::Step,
    /// Why a further step of the plan is not taken.
    parted: Option<&'x str>,
    /// Whether it may get the longest request that the server takes, and where that one ends.
    grows: windows::Longest,
    /// The states of its requests before it stay for others ([`steps::aside`]).
    stays: bool,
    /// The units of the store of states that its requests get, in their order
    /// ([`steps::on_units`]); none: whichever come.
    units: Vec<u64>,
    /// The contracts, by their places in the list of all.
    wanted: BTreeSet<usize>,
    /// Not 0: the step in which a sliding window begins at that one of its edges
    /// ([`windows::edges`]).
    edge: usize,
    /// The step itself, where it has the longest request that the plan can have
    /// ([`windows::beside_fewest`]); `full` is then a short one of as many requests and rows.
    fewest: Option<steps::Step>,
    /// A plan that no step of tokens alone takes: its rows read values, or, with a kind, it makes
    /// something of one.
    aux_input: Option<Option<Kind>>,
    /// What is asked is not the step but the drafter's passes behind it, and whether its requests
    /// want draft tokens: if none does, the first pass goes alone, by a plan of its own.
    behind: Option<bool>,
    /// Its texts have many lengths, and it is asked for them alone ([`steps::by_lengths`]).
    lengths: bool,
}

/// How the run ended and what is said of it, for [`main`].
static RAN: OnceLock<(End, String)> = OnceLock::new();

/// The whole command: its last line is the verdict, and its exit code [`End`].
pub fn main() -> ExitCode {
    let (end, said) = whole().unwrap_or_else(|why| (End::Broken, format!("BROKEN OFF: {why}")));
    say(&format!("QUALIFY: VERDICT {said}"));
    ExitCode::from(end as u8)
}

fn whole() -> R<(End, String)> {
    let words = parse_command()?;
    fresh(&words)?;
    if let Some(folder) = &words.judge {
        return two_steps::judge(&words, folder);
    }
    if let Some(bytes) = words.share {
        crate::run::share(bytes);
    }
    let args = std::env::var("GRAPH_ORDER").unwrap_or_default();
    let args: Vec<String> = args.split_whitespace().map(str::to_string).collect();
    let boot = gpu::boot(&args);
    let found = crate::drive::found();
    match (RAN.get(), &found) {
        // The boot order ends as a refusal, code 2, as nothing is served; a close that failed is in
        // `found`.
        (Some(ran), Some(Ok(()))) if matches!(boot, Ok(2)) => Ok(ran.clone()),
        _ => Err(format!("the server's boot {boot:?}, the run {found:?}")),
    }
}

/// The folder is there and has nothing in it.
fn fresh(w: &Words) -> R<()> {
    let at = |e: std::io::Error| format!("--out {}: {e}", w.out.display());
    std::fs::create_dir_all(&w.out).map_err(at)?;
    match std::fs::read_dir(&w.out).map_err(at)?.next() {
        None => Ok(()),
        Some(_) => Err(format!("--out {}: it has files", w.out.display())),
    }
}

/// Whether a launch of `c` runs a kernel on a GPU: of a copy and a host's work there is nothing to
/// ask.
fn runs_kernel(d: &DeploymentData, c: &ContractData) -> bool {
    c.events.iter().flat_map(|e| &e.launches).any(|l| {
        let on = usize::try_from(l.device)
            .ok()
            .and_then(|i| d.devices.get(i));
        l.peer.is_none() && on.is_some_and(|x| !matches!(x.kind, DeviceKindData::Host))
    })
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The last token of the vocabulary: that of the operator that picks the tokens, by which the
/// session lets a prompt's tokens in. `None` where no plan picks one.
fn last_token_id(d: &DeploymentData) -> R<Option<u32>> {
    let picks = d
        .policy
        .ops
        .iter()
        .filter(|o| o.id == coral_plan_schema::token_step::ops::SAMPLE);
    let words = picks.filter_map(|o| o.attributes.first()).min();
    words
        .map(|n| u32::try_from(n.saturating_sub(1)).map_err(|e| e.to_string()))
        .transpose()
}

/// The name in the launch table of the object with this launch digest: the first, where several
/// have it.
fn entry(digest: &str) -> &'static str {
    let table = gpu::card().card.kernels.digests;
    table
        .iter()
        .find(|(_, d)| *d == digest)
        .map_or("?", |(name, _)| *name)
}

/// The names of the launches of `c` in the launch table.
fn program(c: &ContractData) -> String {
    c.events
        .iter()
        .flat_map(|e| &e.launches)
        .map(|l| entry(&hex(&l.digest)))
        .collect::<Vec<_>>()
        .join("+")
}

/// **What the GPUs launch for `u`**, by each launch's place in the contract: a copy and the host's
/// own read launch no object, and are none of the graph's calls.
fn ran(e: &Engine<'_, '_>, s: &Setting, u: &Unit, first_row: u64) -> R<Vec<Ran>> {
    let mut codes: Vec<_> = e.codes(s, u)?.into_iter().map(Vec::into_iter).collect();
    let mut out = vec![];
    for (event, x) in u.contract().events.iter().enumerate() {
        for (place, l) in x.launches.iter().enumerate() {
            if l.peer.is_some() || (l.grid.is_empty() && l.args.is_empty()) {
                continue;
            }
            let gpu = l
                .device
                .checked_sub(first_row)
                .and_then(|g| usize::try_from(g).ok());
            let code = gpu
                .and_then(|g| codes.get_mut(g))
                .and_then(Iterator::next)
                .ok_or("a launch without its call")?;
            let digest = code.map_or("none".to_string(), |d| hex(&d));
            let entry = entry(&digest).to_string();
            out.push(Ran {
                event,
                place,
                rank: l.rank,
                digest,
                entry,
            });
        }
    }
    if codes.iter_mut().any(|c| c.next().is_some()) {
        return Err(format!(
            "unit {}: a call that is no launch of its contract",
            u.unit
        ));
    }
    Ok(out)
}

/// The numbers of a step that takes plan `plan`, `ints`, each by its place among the plan's
/// parameters: those that another step of the plan may have otherwise.
fn sizes(plan: &PlanData, ints: &[i64]) -> Sizes {
    let more = plan
        .frame
        .params
        .iter()
        .zip(ints)
        .enumerate()
        .filter(|(_, (range, _))| range.0 < range.1);
    more.map(|(p, (_, v))| (p as u64, *v)).collect()
}

/// By a plan's number and a contract's number there, its place in the list.
type PlaceOf = BTreeMap<(usize, usize), usize>;

/// **Every contract that a plan runs on a GPU**, and for each contract number its place among them.
fn contracts(d: &DeploymentData) -> R<(Vec<Contract>, PlaceOf)> {
    let (mut all, mut of): (Vec<Contract>, PlaceOf) = (vec![], BTreeMap::new());
    for (q, plan) in d.plans.iter().enumerate() {
        for u in &plan.units {
            let k = usize::try_from(u.contract.0).map_err(|e| e.to_string())?;
            let c = d.contracts.get(k).ok_or("a unit names no contract")?;
            if of.contains_key(&(q, k)) || !runs_kernel(d, c) {
                continue;
            }
            let digest = hex(&sha256(
                &key_bytes(d, PlanIx(q as u64), c).ok_or("a contract without key bytes")?,
            ));
            let i = all
                .iter()
                .position(|x| x.digest == digest)
                .unwrap_or(all.len());
            if i == all.len() {
                let (program, states_value) = (program(c), states_value(c));
                let of = |n: &BodyNodeData| d.policy.ops.get(usize::try_from(n.op).ok()?);
                all.push(Contract {
                    digest,
                    program,
                    operators: c.body.iter().filter_map(of).map(|r| r.id.clone()).collect(),
                    states_value,
                    plans: BTreeSet::new(),
                });
            }
            all[i].plans.insert(q);
            of.insert((q, k), i);
        }
    }
    Ok((all, of))
}

/// Of a unit that touches the pool, what its rows there lack, and what they have: a page has to be
/// the last. `None` for any other unit.
fn last_page(e: &Engine<'_, '_>, s: &Setting, u: &Unit) -> Option<(Vec<String>, Vec<String>)> {
    let all = e.last_pages(s, u);
    let (has, lacks): (Vec<_>, Vec<_>) = all.iter().partition(|x| x.reached);
    let say =
        |x: Vec<&LastPage>, how: &str| x.iter().map(|x| format!("{}: {how}", x.pool)).collect();
    (!all.is_empty()).then(|| (say(lacks, NO_LAST_PAGE), say(has, LAST_PAGE)))
}

/// The same for the stores of auxiliary inputs of requests: what the unit's rows there lack, and
/// what they have. Both empty for a unit that touches none.
fn last_place(e: &Engine<'_, '_>, s: &Setting, u: &Unit) -> R<(Vec<String>, Vec<String>)> {
    let (has, lacks): (Vec<_>, Vec<_>) = e.last_places(s, u)?.into_iter().partition(|x| x.1);
    let say =
        |x: Vec<(String, bool)>, how: &str| x.iter().map(|x| format!("{}: {how}", x.0)).collect();
    Ok((say(lacks, NO_LAST_PLACE), say(has, LAST_PLACE)))
}

/// The broken kernels that the command names, in whatever way.
fn planted_words() -> Option<String> {
    std::env::var("PLANTED")
        .or_else(|_| std::env::var("BROKEN"))
        .ok()
}

/// What the run runs on.
fn place(d: &DeploymentData, f: &Fixed<'_>) -> R<two_steps::Place> {
    let target = d.devices.iter().find_map(|x| match &x.kind {
        DeviceKindData::Device { backend } => Some(backend.clone()),
        DeviceKindData::Host => None,
    });
    let card = match f.gpus.first() {
        Some(g) => on(g, |b| Ok(b.probe_dev().device_name()))?,
        None => None,
    };
    Ok(two_steps::Place {
        program: two_steps::program()?,
        target: target.ok_or("the plans have no GPU")?,
        gpus: f.gpus.len(),
        card: card.unwrap_or("not told".into()).replace(['\n', ','], " "),
        driver: crate::card::driver(),
    })
}

/// Of each contract that the command names, by its place, its runs so far and the steps that the
/// pool had no room for.
type SoFar = BTreeMap<usize, (Contract, Vec<Try>, Vec<String>)>;

fn so_far(
    all: &[Contract],
    named: &BTreeSet<usize>,
    tries: &[Vec<Try>],
    not: &BTreeMap<usize, Vec<String>>,
) -> SoFar {
    let of = |i: &usize| {
        (
            *i,
            (
                all[*i].clone(),
                tries[*i].clone(),
                not.get(i).cloned().unwrap_or_default(),
            ),
        )
    };
    named.iter().map(of).collect()
}

/// The last line with the `n` contracts of the named kernels that the command leaves out with their
/// plans.
fn with_those_beside((end, said): (End, String), n: usize) -> (End, String) {
    if n == 0 {
        (end, said)
    } else {
        (end, format!("{said}; {n} more contracts of these kernels left out with their plans, by --plans or BROKEN"))
    }
}

/// **What the runs `tries` say of contract `c`**, told line by line. `not_taken`: the steps that
/// would have asked it and that the pool has no room for.
fn conclude(
    c: &Contract,
    tries: &[Try],
    not_taken: &[String],
    tell: &mut dyn FnMut(String) -> R<()>,
) -> R<(Contract, Verdict)> {
    let mut said = decide::verdict(c, tries);
    if broken::asked() {
        said = said.of_one_step();
    }
    said.open.extend(not_taken.iter().cloned());
    said.lines(c).into_iter().try_for_each(tell)?;
    Ok((c.clone(), said))
}

/// **What the steps wrote into the weights that they named**, which no step may: each piece that
/// changed, by its names. Which unit wrote it nobody knows.
fn written(
    weights: &Weights,
    e: &mut Engine<'_, '_>,
    tell: &mut dyn FnMut(String) -> R<()>,
) -> R<Vec<String>> {
    let watched: u64 = weights.marks.spans().iter().map(|x| x.bytes).sum();
    if watched == 0 {
        return Ok(vec![]);
    }
    let odd = weights.marks.changed(e)?;
    tell(format!(
        "AROUND the steps: of {watched} bytes of weights {} pieces have changed",
        odd.len()
    ))?;
    let of = |x: &Span| {
        format!(
            "some step of the run wrote into the weights: {x:x?} holds {:?}",
            weights.names_in(x)
        )
    };
    Ok(odd.iter().map(of).collect())
}

/// Whether something that contract `c` reads or writes lies in what a GPU keeps from step to step,
/// by where the buffers of a plan's step lie: `places`.
fn keeps_rows(c: &ContractData, places: &[Places]) -> bool {
    lies_in(c, places, &|p| p.pools.iter().map(|x| (x.1, x.2)).collect())
}

/// The same for the store of states alone.
fn keeps_states(c: &ContractData, places: &[Places], f: &Fixed<'_>) -> bool {
    lies_in(c, places, &|p| kept(p, f, true))
}

/// The same for the stores of pages alone.
fn keeps_pages(c: &ContractData, places: &[Places], f: &Fixed<'_>) -> bool {
    lies_in(c, places, &|p| kept(p, f, false))
}

/// The regions that a GPU holds of the store of states, or of those of pages.
fn kept(p: &Places, f: &Fixed<'_>, states: bool) -> Vec<(u64, u64)> {
    let of = |l: usize| f.regions.get(l).is_some_and(|r| r.0.is_some() == states);
    p.pools
        .iter()
        .filter(|x| of(x.0))
        .map(|x| (x.1, x.2))
        .collect()
}

/// Whether a view of `c` lies in one of the spans that `spans` names on a GPU: of its inputs and
/// outputs, or of what its launches read and write. A pass of a drafter states no value, so it has
/// the second alone.
fn lies_in(
    c: &ContractData,
    places: &[Places],
    spans: &dyn Fn(&Places) -> Vec<(u64, u64)>,
) -> bool {
    let mut views = c
        .inputs
        .iter()
        .map(|p| &p.view)
        .chain(c.outputs.iter().map(|o| &o.view))
        .chain(
            c.events
                .iter()
                .flat_map(|e| e.reads.iter().chain(&e.writes)),
        );
    let kept = |b: usize| {
        let at = |p: &Places| p.by_number.get(b).copied().flatten();
        places
            .iter()
            .any(|p| at(p).is_some_and(|at| spans(p).iter().any(|x| x.0 <= at && at < x.1)))
    };
    views.any(|v| {
        v.cells
            .iter()
            .any(|x| usize::try_from(x.buffer.0).is_ok_and(kept))
    })
}

/// Whether the longest request, of `rows` rows, says something of `c`: it reads or writes kept
/// rows, or a fact at its entry bounds a word by that length, as the position of a row.
fn by_length(c: &ContractData, places: &[Places], rows: usize) -> bool {
    keeps_rows(c, places) || windows::bounded_by_the_longest(c, rows)
}

/// The window of `c`'s attention, where it slides. A contract that gives each row the positions
/// that it sees, and no other, has an operator without a window: then it is `told`, by the
/// command's `--slides`.
fn slides(d: &DeploymentData, c: &ContractData, told: Option<usize>) -> Option<usize> {
    let rows = || {
        c.body
            .iter()
            .filter_map(|n| d.policy.ops.get(usize::try_from(n.op).ok()?))
    };
    let reads_kept_rows =
        || rows().any(|r| matches!(&r.id[..], "coral/attention" | "coral/attention-scaled"));
    rows()
        .find_map(|r| windows::sliding(&r.id, &r.attributes))
        .or_else(|| told.filter(|_| reads_kept_rows()))
}

/// The seed of the first request's tokens in the other steps of a plan; the step itself begins
/// at 1. With the same tokens the pages of both hold the same keys and values, so a graph that kept
/// the block table would give the right result from the wrong pages.
const OTHER_TOKENS: usize = 1000;

/// Says a line, and writes it into the summary of the folder `out`.
fn teller(out: &Path) -> R<impl FnMut(String) -> R<()>> {
    let mut summary =
        std::fs::File::create(out.join("summary.txt")).map_err(|e| format!("summary.txt: {e}"))?;
    Ok(move |line: String| {
        say(&format!("QUALIFY: {line}"));
        // Each line is on the disk before what it speaks of starts: a GPU's fault can end the
        // process.
        writeln!(summary, "{line}")
            .and_then(|()| summary.sync_data())
            .map_err(|e| format!("summary.txt: {e}"))
    })
}

/// **The run**, on the open server between two of its steps.
pub fn run(s: &mut Running, f: &Fixed<'_>, d: &DeploymentData, first_row: u64) -> R<()> {
    let words = parse_command()?;
    let mut tell = teller(&words.out)?;
    // What each run answered, in full: the output has the faults and what was missed.
    let mut in_full = std::fs::File::create(words.out.join("answers.txt"))
        .map_err(|e| format!("answers.txt: {e}"))?;
    let ran_on = place(d, f)?;
    let (all, of) = contracts(d)?;
    let size = |r: &PlanRole| match r {
        PlanRole::Serving(c) => Some((
            usize::try_from(c.requests).ok()?,
            usize::try_from(c.tokens).ok()?,
        )),
        _ => None,
    };
    let name = |(requests, rows): (usize, usize)| format!("{requests}x{rows}");
    let mut served: Vec<(usize, (usize, usize))> = f
        .plans
        .plans
        .iter()
        .enumerate()
        .filter_map(|(q, p)| Some((q, size(&p.role)?)))
        .collect();
    let mut aux_inputs = aux_inputs::plans(f)?;
    let kind = aux_inputs.iter().find_map(|b| b.makes.clone());
    if !words.plans.is_empty() {
        let is = |x: &String| {
            served.iter().any(|s| name(s.1) == *x) || aux_inputs.iter().any(|b| b.name == *x)
        };
        if let Some(none) = words.plans.iter().find(|x| !is(x)) {
            return Err(format!("--plans {none}: no plan has this size"));
        }
        served.retain(|s| words.plans.contains(&name(s.1)));
        aux_inputs.retain(|b| words.plans.contains(&b.name));
    }
    if let Some(none) = words
        .only
        .iter()
        .find(|x| !all.iter().any(|c| c.is_named(x)))
    {
        // Whoever asks finds the names here.
        all.iter()
            .try_for_each(|c| tell(format!("CONTRACT {}, plans {:?}", c.name(), c.plans)))?;
        return Err(format!(
            "--only {none}: no plan runs such a contract; those that a plan runs stand above"
        ));
    }
    // The plans of a drafter's passes that go behind a step of this size: with all passes, and the
    // first one alone.
    let passes_after = |size: (usize, usize)| -> BTreeSet<usize> {
        let after = |r: &PlanRole| match r {
            PlanRole::Proposes { after_class: c, .. } => (us(c.requests), us(c.tokens)) == size,
            _ => false,
        };
        (0..f.plans.plans.len())
            .filter(|q| after(&f.plans.plans[*q].role))
            .collect()
    };
    let behind: BTreeMap<usize, BTreeSet<usize>> = served
        .iter()
        .map(|(q, size)| (*q, passes_after(*size)))
        .collect();
    let taken = |q: &usize| {
        served.iter().any(|s| s.0 == *q)
            || aux_inputs.iter().any(|b| b.plan == *q)
            || behind.values().any(|of| of.contains(q))
    };
    // Broken kernels are asked after the right ones, so then a contract is asked that launches a
    // right one.
    let rights = if broken::asked() {
        Some(crate::engine::planted::rights()?)
    } else {
        None
    };
    let launches = |k: usize| {
        let of = |r: &Vec<_>| {
            d.contracts[k]
                .events
                .iter()
                .flat_map(|e| &e.launches)
                .any(|l| r.contains(&l.digest))
        };
        rights.as_ref().is_none_or(of)
    };
    let with: BTreeSet<usize> = of
        .iter()
        .filter(|((_, k), _)| launches(*k))
        .map(|x| *x.1)
        .collect();
    // Those that the command names, those of them that it leaves out with their plans, and those
    // that are asked. What is in none of the last two is told as not asked.
    let mut named = decide::wanted(&all, &words.only);
    let wanted: BTreeSet<usize> = named
        .iter()
        .copied()
        .filter(|i| with.contains(i) && all[*i].plans.iter().any(taken))
        .collect();
    let beside = decide::beside(&all, &words.only, &named, &wanted);
    named.retain(|i| !beside.contains(i));
    tell(format!(
        "{} of {} contracts asked, for {}, on {} of {}, driver {}, program {}",
        wanted.len(),
        all.len(),
        ran_on.target,
        ran_on.gpus,
        ran_on.card,
        ran_on.driver,
        ran_on.program
    ))?;
    if !words.plans.is_empty() {
        tell(format!("ONLY the plans of {:?}", words.plans))?;
    }
    let served: Vec<windows::ServedPlan> = served
        .into_iter()
        .map(|(q, size)| (q, (size, f.plans.plans[q].takes_prompts)))
        .collect();
    let served_rows: Vec<usize> = served.iter().map(|x| x.1 .0 .1).collect();
    let cells = usize::try_from(f.cells).map_err(|e| e.to_string())?;
    let units: Vec<usize> = f
        .plans
        .stores
        .iter()
        .map(|s| usize::try_from(s.units).unwrap_or(usize::MAX))
        .collect();
    let spare = |s: &Running| {
        (0..units.len())
            .map(|store| s.spare_of(store))
            .collect::<Vec<usize>>()
    };
    // A store may set its page 0 aside when it opens, for a kernel that loads it whatever its list
    // says: DeepSeek-V4's does.
    let whole_stores = spare(s);
    if whole_stores
        .iter()
        .zip(&units)
        .any(|(free, all)| all - free > 1)
    {
        return Err(format!(
            "{whole_stores:?} of {units:?} pages are free before the first step"
        ));
    }
    let set_aside: Vec<usize> = units
        .iter()
        .zip(&whole_stores)
        .map(|(all, free)| all - free)
        .collect();
    tell(format!(
        "pages that each store set aside when it opened: {set_aside:?}, of {units:?}"
    ))?;
    let aside = set_aside.iter().copied().max().unwrap_or(0);
    let count = usize::try_from(f.count).map_err(|e| e.to_string())? - aside;
    let past = s.past_a_step();
    ended_keeps_its_pages(s, f)?;
    if spare(s) != whole_stores {
        return Err(format!(
            "{:?} of {whole_stores:?} pages are free behind a request that ended in its step",
            spare(s)
        ));
    }
    let mut tries: Vec<Vec<Try>> = vec![vec![]; all.len()];
    let calls = words
        .later
        .then(|| Rc::new(two_steps::Calls::new(&words.out, &ran_on)));
    // The most rows of a request: what its row of the block table names, and never more than the
    // store has. A prompt of so many has one token for an answer, and ends in its step.
    let (_, on_each) = placed(f, "the block table", 1, 1)?;
    let there = on_each.first().ok_or("no GPU")?;
    let request_slots = (gpu::card().card.root.constants)().max_requests.max(1);
    // A store with a sliding window bounds no request: old pages leave it while the request goes
    // on. Of the others each does.
    let whole = f
        .plans
        .stores
        .iter()
        .zip(&there.table)
        .filter(|(s, _)| s.back.is_none());
    let stores: Vec<PageStore> = whole
        .map(|(s, t)| PageStore {
            table_pages: (t.1 - t.0) / 4 / request_slots,
            units: s.units,
            cells: s.cells,
        })
        .collect();
    let places = most_rows(&stores).ok_or("no store keeps all rows of a request")?;
    if places != u64::from(s.longest()) {
        return Err(format!(
            "a request may have {places} rows by {stores:?}, and the session lets it have {}",
            s.longest()
        ));
    }
    let small = |n: u64| usize::try_from(n).map_err(|e| e.to_string());
    let (most, least) = (
        small(places)?,
        small(stores.iter().map(|s| s.units).min().unwrap_or(0))? - aside,
    );
    let by_table = stores.iter().any(|s| s.table_pages * s.cells == places);
    let bound = if by_table {
        "its row of the table"
    } else {
        "the pages of the store"
    };
    tell(format!(
        "a request may have {places} rows in its pages: {bound}, by {stores:?}"
    ))?;
    // A start with a smaller pool than the server's own cannot hold its longest text, so no step of
    // it is one with that text.
    let of_the_table = stores
        .iter()
        .map(|s| s.table_pages * s.cells)
        .min()
        .unwrap_or(places);
    let made_small = !by_table
        && std::env::var("GRAPH_ORDER").is_ok_and(|x| x.split_whitespace().any(|w| w == "--pages"));
    if made_small {
        tell(format!("--pages: this pool is too small for the longest text, of {of_the_table} rows: no contract that goes by a request's length is asked whole"))?;
    }
    // The longest request that a step of the plan can have, and how many others it has beside it.
    let longest_of = |plan: usize| -> R<(LongestIn, usize)> {
        let of = longest_in(&d.plans[plan].frame.params, &stores);
        let of = of.ok_or_else(|| format!("plan {plan} takes no step"))?;
        // A page less than the store has: the session lets no request in whose draft tokens could
        // run past its last place.
        Ok((
            of,
            usize::try_from(of.rows)
                .map_err(|e| e.to_string())?
                .saturating_sub(cells),
        ))
    };
    let recurrent_states = f.regions.iter().any(|r| r.0.is_some());
    // After each full step the further ones of its plan. `grows`: whether it may get the longest
    // request that the session lets be, and where that one ends.
    let steps =
        windows::taken_by_plan(&served, recurrent_states, words.parts, (least, cells, most));
    if broken::asked() && !aux_inputs.is_empty() && steps.is_empty() {
        return Err("BROKEN of a plan that goes with values: nobody wrote that yet".into());
    }
    let of_values = aux_inputs
        .iter()
        .filter(|b| b.makes.is_none())
        .filter_map(|b| Some((kind.as_ref()?, b)));
    let of_values = of_values.flat_map(|(k, b)| {
        value_rows::taken(k.value_rows(), b.size, words.parts, cells)
            .into_iter()
            .map(|x| (b.plan, x))
    });
    let of_values: Vec<(usize, windows::Taken)> = of_values.collect();
    // A page for each request that a draft pass may write behind its rows, the pool's last one, and
    // one more.
    let by_lengths = |full: &steps::Step, rows: usize, uses: bool| {
        let free = least.saturating_sub(full.requests.len() + 2);
        let last = kind.as_ref().filter(|_| uses).map_or(1, |k| k.room(1));
        steps::by_lengths(
            full.size,
            full.running,
            cells,
            (rows, free),
            last,
            &words.lengths,
        )
    };
    let mut turns: Vec<Turn<'_>> = vec![];
    if broken::asked() {
        let [(plan, (full, parted, grows))] = steps.as_slice() else {
            return Err(format!(
                "BROKEN with {} steps: name one plan, and --steps full",
                steps.len()
            ));
        };
        let of_lengths = words
            .lengths_alone
            .then(|| -> R<steps::Step> {
                let (steps, _) = by_lengths(full, longest_of(*plan)?.1, false);
                let first = steps.into_iter().next();
                first.ok_or_else(|| format!("no step of texts of many lengths for {:?}", full.size))
            })
            .transpose()?;
        let full = of_lengths.as_ref().unwrap_or(full);
        // One whose right kernel no unit of the step launches stands in the drafter's passes behind
        // it.
        let in_step = of.iter().any(|((q, _), i)| q == plan && wanted.contains(i));
        turns.push(Turn {
            plan: *plan,
            full: full.clone(),
            parted: *parted,
            grows: *grows,
            stays: false,
            units: vec![],
            wanted: wanted.clone(),
            edge: 0,
            fewest: None,
            aux_input: None,
            behind: (!in_step).then_some(true),
            lengths: words.lengths_alone,
        });
    } else {
        // First the plans that make something of a value, on their store's places in turn: once,
        // for after that the store is not empty.
        let makes = aux_inputs.iter().filter(|b| b.makes.is_some());
        turns.extend(makes.map(|b| Turn {
            plan: b.plan,
            full: aux_inputs::one(b.size),
            parted: None,
            grows: windows::Longest::No,
            stays: false,
            units: vec![],
            wanted: wanted.clone(),
            edge: 0,
            fewest: None,
            aux_input: Some(b.makes.clone()),
            behind: None,
            lengths: false,
        }));
        let of_plans = &of;
        // After all others, since they leave the pages of the pool in another order.
        let mut on_units: Vec<Turn<'_>> = vec![];
        let steps = steps
            .into_iter()
            .map(|x| (x, false))
            .chain(of_values.into_iter().map(|x| (x, true)));
        for ((plan, (full, parted, grows)), uses) in steps {
            let of = |wanted: &BTreeSet<usize>, edge| Turn {
                plan,
                full: full.clone(),
                parted,
                grows,
                stays: false,
                units: vec![],
                wanted: wanted.clone(),
                edge,
                fewest: None,
                aux_input: uses.then_some(None),
                behind: None,
                lengths: false,
            };
            if !words.lengths_alone {
                turns.push(of(&wanted, 0));
            }
            // Behind a full step of the plan the drafter's passes, where one of their contracts is
            // asked. What they are asked is their memory: none states a value.
            let passes = behind.get(&plan).filter(|_| {
                grows.may()
                    && !uses
                    && !words.lengths_alone
                    && (full.requests.len(), full.rows()) == full.size
            });
            let of_passes = |(at, i): &(&(usize, usize), &usize)| {
                wanted.contains(*i) && passes.is_some_and(|p| p.contains(&at.0))
            };
            let named: BTreeSet<usize> = of_plans.iter().filter(of_passes).map(|x| *x.1).collect();
            if !named.is_empty() {
                turns.extend([true, false].map(|wants| Turn {
                    grows: windows::Longest::No,
                    behind: Some(wants),
                    ..of(&named, 0)
                }));
            }
            // Those that go by a request's length once more beside the longest text, half a page
            // short of its page's end. A contract of a pass stands on the buffers of its own plan.
            let mut by_text = BTreeSet::new();
            for ((q, k), i) in of_plans.iter().filter(of_passes) {
                let (_, of_the_pass) = placed_at(f, "a pass behind a step", *q)?;
                if words.longest && by_length(&d.contracts[*k], &of_the_pass, longest_of(plan)?.1) {
                    by_text.insert(*i);
                }
            }
            if !by_text.is_empty() {
                turns.extend([true, false].map(|wants| Turn {
                    grows: windows::Longest::EndsInside,
                    behind: Some(wants),
                    ..of(&by_text, 0)
                }));
            }
            // Where the requests of the full step leave too few pages, one step more has the
            // longest request that the plan can have, for the contracts that go by a request's
            // length ([`by_length`]).
            let (l, rows) = longest_of(plan)?;
            let whole = (full.requests.len(), full.rows()) == full.size;
            let long = windows::longest(&full, rows, least, cells, past);
            let had = long
                .as_ref()
                .unwrap_or(&full)
                .requests
                .iter()
                .map(|r| r.0)
                .max();
            if words.longest && grows.may() && whole && had < Some(rows) {
                let (plan, on_each) = placed_at(f, "the longest request", plan)?;
                let keeps = |(q, k): &(usize, usize)| {
                    *q == plan && by_length(&d.contracts[*k], &on_each, rows)
                };
                let kept = of_plans
                    .iter()
                    .filter(|(at, i)| wanted.contains(*i) && keeps(at))
                    .map(|x| *x.1);
                let mut fewest = (small(l.fewest.0)?, small(l.fewest.1)?);
                if full.running {
                    // Over draft tokens alone no request takes more rows than its last token and as
                    // many draft tokens as the plan takes.
                    let each = small(f.plans.plans[plan].draft_tokens)? + 1;
                    fewest.1 = fewest.1.min(fewest.0 - 1 + each);
                }
                let step = match kind.as_ref().filter(|_| uses) {
                    Some(k) => aux_inputs::beside_fewest(k, full.size, fewest, rows),
                    None => windows::beside_fewest(full.size, full.running, fewest, rows),
                };
                let step = step.ok_or_else(|| {
                    format!(
                        "no step with a request of {rows} rows for the plan of {:?}",
                        full.size
                    )
                })?;
                // The short one, for the other steps of the plan.
                let short = match kind.as_ref().filter(|_| uses) {
                    Some(k) => steps::Step {
                        requests: vec![(k.room(1), 0)],
                        ..step.clone()
                    },
                    None => steps::Step {
                        size: full.size,
                        ..steps::full_of(fewest, full.running, 0, cells)
                    },
                };
                turns.push(Turn {
                    plan,
                    full: short,
                    parted: None,
                    grows: windows::Longest::No,
                    stays: false,
                    units: vec![],
                    wanted: kept.collect(),
                    edge: 0,
                    fewest: Some(step),
                    aux_input: uses.then_some(None),
                    behind: None,
                    lengths: false,
                });
            }
            // A step goes on from a state that stays, and writes the next one elsewhere. For the
            // contracts that read or write a state, in the plans for prompts: one for tokens alone
            // writes a state over the old one, and the server gives it no request whose state
            // stays.
            if words.parts && grows.may() && whole && recurrent_states && !full.running && !uses {
                let (plan, on_each) = placed_at(f, "states that stay", plan)?;
                let with = |(q, k): &(usize, usize)| {
                    *q == plan && keeps_states(&d.contracts[*k], &on_each, f)
                };
                let with = of_plans
                    .iter()
                    .filter(|(at, i)| wanted.contains(*i) && with(at))
                    .map(|x| *x.1)
                    .collect();
                turns.push(Turn {
                    plan,
                    full: steps::aside(full.size, full.running, cells),
                    parted: None,
                    grows: windows::Longest::No,
                    stays: true,
                    units: vec![],
                    wanted: with,
                    edge: 0,
                    fewest: None,
                    aux_input: None,
                    behind: None,
                    lengths: false,
                });
            }
            if words.parts && grows.may() && whole && recurrent_states && !uses {
                let (plan, on_each) = placed_at(f, "the units of the states", plan)?;
                let with = |(q, k): &(usize, usize)| {
                    *q == plan && keeps_states(&d.contracts[*k], &on_each, f)
                };
                let with: BTreeSet<usize> = of_plans
                    .iter()
                    .filter(|(at, i)| wanted.contains(*i) && with(at))
                    .map(|x| *x.1)
                    .collect();
                let there = on_each.first().ok_or("no GPU")?;
                let units = crate::drive::kept_of(there, f)?
                    .recurrent_states
                    .first()
                    .ok_or("a model with states without one")?
                    .units;
                let last = units.checked_sub(1).ok_or("a store without a unit")?;
                on_units.extend(
                    steps::on_units(full.size, full.running, cells, last)
                        .into_iter()
                        .map(|(step, units)| Turn {
                            plan,
                            full: step,
                            parted: None,
                            grows: windows::Longest::No,
                            stays: false,
                            units,
                            wanted: with.clone(),
                            edge: 0,
                            fewest: None,
                            aux_input: None,
                            behind: None,
                            lengths: false,
                        }),
                );
            }
            // The contracts that read or write kept rows, with texts of many lengths.
            if (words.longest || words.lengths_alone) && grows.may() && whole {
                let (plan, on_each) = placed_at(f, "texts of many lengths", plan)?;
                let keeps =
                    |(q, k): &(usize, usize)| *q == plan && keeps_rows(&d.contracts[*k], &on_each);
                let kept: BTreeSet<usize> = of_plans
                    .iter()
                    .filter(|(at, i)| wanted.contains(*i) && keeps(at))
                    .map(|x| *x.1)
                    .collect();
                if !kept.is_empty() {
                    let (steps, left) = by_lengths(&full, rows, uses);
                    if !left.is_empty() {
                        tell(format!(
                            "NO STEP with texts of {left:?} rows for the plan of {:?}: a request has {rows} at the most, and the pool {least} pages",
                            full.size
                        ))?;
                    }
                    turns.extend(steps.into_iter().map(|step| Turn {
                        full: step,
                        grows: windows::Longest::No,
                        lengths: true,
                        ..of(&kept, 0)
                    }));
                }
            }
            // Where a window slides, its attention is asked in up to two steps more: with the
            // window's first row at a page's edge, and in its middle. Which contracts have a
            // question there is told once the plan is known.
            if words.longest && grows.may() {
                turns.extend((1..=windows::EDGES).map(|edge| of(&wanted, edge)));
            }
        }
        turns.extend(on_units);
    }
    let last_token_id = last_token_id(d)?;
    // The broken kernels that nothing refused; `None` while none was asked.
    let mut left_broken: Option<Vec<String>> = None;
    // Of the longest text what every step with it has before its own rows: it comes in once, and
    // stays in for the later ones. Its last pages, and what the largest plan takes, are each step's
    // own.
    let largest = served_rows.iter().copied().max().unwrap_or(0);
    let of_the_text = most.saturating_sub(3 * cells + largest) / cells * cells;
    let last_pages: Vec<u64> = f.plans.stores.iter().map(|s| s.units - 1).collect();
    // The steps that the pool has no room for, by the contracts that they would have asked.
    let mut not_taken: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    // The weights that the steps so far have named: a step that wrote into them is found after the
    // last one.
    let mut weights = Weights::default();
    // Whether the steps with texts of many lengths are asked for more than their two checks.
    let two = [Check::Neighbours, Check::Graph];
    let every = words.lengths_alone && two.iter().any(|c| words.checks.contains(c));
    for Turn {
        plan,
        full,
        parted,
        grows,
        stays,
        units: mut on_units,
        mut wanted,
        edge,
        fewest,
        aux_input,
        behind: asks_passes,
        lengths,
    } in turns
    {
        // A plan that takes draft tokens beside prompts takes its requests in an order of its own.
        let of_plan = &f.plans.plans[plan];
        let most = usize::try_from(of_plan.draft_tokens).map_err(|e| e.to_string())? + 1;
        let mixes = of_plan.takes_prompts && most > 1;
        // A plan of draft tokens alone: its requests take their last token and the draft tokens
        // that they have, and no token of a prompt.
        let drafts = drafts_alone(of_plan);
        let allowed = |o: &steps::Step| {
            !drafts
                || o.requests
                    .iter()
                    .all(|(all, before)| (1..=most).contains(&(all - before)))
        };
        let in_order = |mut o: steps::Step| {
            if mixes {
                o = steps::with_short(&o, most);
                o.requests = steps::short_first(&o.requests, most)
                    .into_iter()
                    .map(|r| o.requests[r])
                    .collect();
            }
            o
        };
        if mixes && on_units.len() == full.requests.len() {
            on_units = steps::short_first(&full.requests, most)
                .into_iter()
                .map(|r| on_units[r])
                .collect();
        }
        let full = if drafts {
            steps::uneven(&full, most, cells)
        } else {
            full
        };
        let (full, fewest) = (in_order(full), fewest.map(in_order));
        // Whether the rows of the step read values, and of which kind it makes something.
        let (uses, makes) = (matches!(aux_input, Some(None)), aux_input.flatten());
        let (plan, on_each) = placed_at(f, "the asked contracts", plan)?;
        // The asked contracts that this plan runs.
        let here: Vec<(usize, &ContractData)> = of
            .iter()
            .filter(|((q, _), i)| (*q == plan || asks_passes.is_some()) && wanted.contains(*i))
            .map(|((_, k), i)| (*i, &d.contracts[*k]))
            .collect();
        if here.is_empty() {
            continue;
        }
        let (mut e, mut at, others, step, places, need) = if let Some(k) = &makes {
            let mut e = Engine::new(s, f, d.clone(), first_row)?;
            let mut all = e.value_steps(k)?;
            let at = all.pop().ok_or("no record of a value")?;
            (e, at, Ok(all), full.clone(), 0, 0)
        } else {
            // Of this plan: beside others a request cannot be as long as alone, where the pool is
            // small.
            let (_, longest) = longest_of(plan)?;
            // The longest request is for those that go by a request's length. It makes each step
            // dearer, and says nothing of the others.
            let goes_by_it =
                || asks_passes.is_some() || here.iter().any(|c| by_length(c.1, &on_each, longest));
            let long = words.longest && grows.may() && goes_by_it();
            let places = (longest + cells) as u64;
            let longer = long
                .then(|| windows::grown(&full, grows, longest, least, cells, past))
                .flatten();
            let mut step = in_order(fewest.or(longer).unwrap_or_else(|| full.clone()));
            if edge > 0 {
                let Some(window) = here.iter().find_map(|c| slides(d, c.1, words.slides)) else {
                    tell(format!("no step at a window's edge in plan {plan}: no operator of the asked contracts names a window, and no --slides does"))?;
                    continue;
                };
                let Some(other) = windows::edges(&step, window, cells)
                    .into_iter()
                    .nth(edge - 1)
                else {
                    continue;
                };
                wanted = here
                    .iter()
                    .filter(|c| slides(d, c.1, words.slides).is_some())
                    .map(|c| c.0)
                    .collect();
                step = in_order(other);
            }
            // The pages of its rows, and with them those that a draft pass behind the step writes
            // on and no row of the step does.
            let (need, with_pass) = (step.pages(cells), step.pages_with_a_pass(cells, past));
            let live = (step.requests.len(), step.rows());
            if with_pass > count || !allowed(&step) {
                let why = if allowed(&step) {
                    format!("it needs {with_pass} pages of {count}")
                } else {
                    format!(
                        "each of its requests takes 1 to {most} rows, and here {:?}",
                        step.requests
                    )
                };
                let none = format!(
                    "NO STEP of {live:?} for {:?}, plan {plan}: {why}",
                    step.size
                );
                here.iter()
                    .for_each(|c| not_taken.entry(c.0).or_default().push(none.clone()));
                tell(none)?;
                continue;
            }
            let begins_with_the_text = Cell::new(false);
            let requests = |step: &steps::Step, seed: usize| {
                let token = |(r, (rows, before)): (usize, &(usize, usize))| {
                    let all = u32::try_from(*rows).map_err(|e| e.to_string())?;
                    let own = || steps::draws_by(step, r).unwrap_or(GREEDY);
                    let settings = if seed == OTHER_TOKENS {
                        steps::draws_elsewhere(r)
                    } else {
                        own()
                    };
                    let tokens = if begins_with_the_text.get() && *before > of_the_text {
                        long_text(*rows)?
                    } else {
                        prompt(seed + r, all)
                    };
                    let (tokens, beside) = match kind.as_ref().filter(|_| uses) {
                        Some(k) => k.laid(tokens, *before)?,
                        None => (tokens, vec![]),
                    };
                    // A prompt that goes on after the step.
                    let part = (tokens.len() > *rows).then_some(rows - before);
                    let stays = stays && seed != OTHER_TOKENS;
                    Ok(Request {
                        tokens,
                        before: *before,
                        settings,
                        stays,
                        beside,
                        part,
                        drafts,
                    })
                };
                step.requests
                    .iter()
                    .enumerate()
                    .map(token)
                    .collect::<R<Vec<_>>>()
            };
            // First other steps of the plan, on the pages after those of this one: so the block
            // table names others too. Where the pool has no more, on the same.
            let others = steps::other(&full).filter(|_| !lengths || every);
            let others = others.map(|o| {
                let mut more = steps::others(&full, cells);
                // Where each request has one row, or one is alone, the tables that say where rows
                // begin and which of them give a token go by the number of rows alone; and of a
                // drafter's passes some go by the number of requests. Under a step of as many they
                // are the same.
                if more.is_empty() || asks_passes.is_some() {
                    more.extend(steps::fewer(&full, cells));
                }
                // With texts of many lengths there is one: a prompt of 100,000 rows takes a minute
                // to come in.
                more.retain(|_| !lengths);
                [vec![o], more].concat()
            });
            let others = others.map(|all| all.into_iter().map(in_order).collect::<Vec<_>>());
            let reads =
                |o: &steps::Step| !uses || kind.as_ref().is_some_and(|k| aux_inputs::holds(k, o));
            let others = others.map(|all| {
                let room = |o: &steps::Step| o.pages_with_a_pass(cells, past) <= count;
                all.into_iter()
                    .filter(|o| room(o) && reads(o) && allowed(o))
                    .collect::<Vec<_>>()
            });
            let aside = others
                .iter()
                .flatten()
                .map(|o| o.pages_with_a_pass(cells, past))
                .max()
                .unwrap_or(0);
            // The text comes in for the first step that has it, and goes where the pool has too few
            // pages for a step beside it, which then goes as without one.
            let has_it = |o: &steps::Step| o.requests.iter().filter(|r| r.1 > of_the_text).count();
            let has_it = s.reuses() && !uses && of_the_text >= 4 * largest && has_it(&step) == 1;
            let whole = s.first_whole_store();
            let more = if has_it { 1 } else { s.text_in(whole).1 };
            let near = |o: &steps::Step| {
                let rows: Vec<usize> = o.requests.iter().map(|r| r.0).collect();
                s.has_pages_beside(of_the_text, &rows, f.cells)
            };
            let fits = need.max(with_pass) + aside + more <= count
                && near(&step)
                && others.iter().flatten().all(near);
            if !fits {
                s.drop_text()?;
            } else if has_it && s.text_in(whole).0 == 0 {
                Engine::new(s, f, d.clone(), first_row)?.keep_text(of_the_text)?;
                let (rows, pages) = s.text_in(whole);
                tell(format!(
                    "THE LONGEST TEXT: its first {rows} rows are in, once for all steps that have it, on {pages} pages"
                ))?;
            }
            begins_with_the_text.set(has_it && fits);
            // Without the pages that the text holds, and of this step without those that it reads
            // of it.
            let read = if begins_with_the_text.get() {
                of_the_text / cells
            } else {
                0
            };
            let (need, with_pass, count) =
                (need - read, with_pass - read, count - s.text_in(whole).1);
            // While the others run this step's pages are kept aside, and after them they are the
            // next ones, the last page of the pool as the last ([`last_page`] looks).
            let kept = if need + aside <= count {
                Some(s.two(1, need - 1, f.cells)?)
            } else {
                None
            };
            let others = match others {
                None if lengths => {
                    Err("a step with texts of many lengths has no other beside it".to_string())
                }
                None => Err("the plan takes one length alone".to_string()),
                Some(all) => {
                    let mut e = Engine::new(s, f, d.clone(), first_row)?;
                    let mut ended = vec![];
                    for o in &all {
                        let mut there = e.step_by(&requests(o, OTHER_TOKENS)?, plan)?;
                        // Of the passes another block: the drafter writes it behind the other step,
                        // which hands on what is its own.
                        if let Some(wants) = asks_passes {
                            there = e.pass_behind(there, wants)?;
                        }
                        e.end(&mut there)?;
                        ended.push(there);
                    }
                    Ok(ended)
                }
            };
            let kept = match kept {
                Some(kept) => kept,
                None => s.two(1, need - 1, f.cells)?,
            };
            change_places(s, kept)?;
            let mut requests = requests(&step, 1)?;
            // The longest of them, by its rows, and how long its prompt is: longer than that where
            // its rows end with a value.
            let rows = step.requests.iter().map(|r| r.0).max().unwrap_or(0);
            let long = step
                .requests
                .iter()
                .position(|r| r.0 == rows)
                .map_or(rows, |r| requests[r].prompt().len());
            for store in s.near() {
                s.last_page_last(
                    store,
                    f.plans.stores[store].units - 1,
                    (long, rows),
                    f.cells,
                )?;
            }
            let mut e = Engine::new(s, f, d.clone(), first_row)?;
            // The other steps have no such words, so each of these is another one there. A request
            // with an auxiliary input keeps its own: some of them stand for the value's rows.
            for (at, word) in steps::ends_at(&step)
                .into_iter()
                .zip([Some(0), last_token_id])
            {
                if let (Some((r, place)), Some(word)) = (at, word) {
                    if requests[r].beside.is_empty() {
                        requests[r].tokens[place] = word;
                    }
                }
            }
            if !on_units.is_empty() && !e.next_units(&on_units)? {
                tell(format!(
                    "NO UNITS {on_units:?} of the store of states: they did not come, and the step goes on without"
                ))?;
            }
            // The values that the step reads end on their store's last place: another request's go
            // before them.
            let aux_inputs: usize = requests.iter().map(|r| r.beside.len()).sum();
            if let Some(k) = kind.as_ref().filter(|_| uses) {
                e.last_place_next(k, u32::try_from(aux_inputs).map_err(|e| e.to_string())?)?;
            }
            let at = e.step_by(&requests, plan)?;
            if !on_units.is_empty() {
                let on = e.units_left(&at)?;
                let came = if on == on_units {
                    "UNITS"
                } else {
                    "NOT THE WANTED UNITS"
                };
                tell(format!("{came} of the store of states: wanted {on_units:?}, the step's requests are on {on:?}"))?;
            }
            if e.kept_back() > 0 {
                return Err(format!(
                    "the last page of {} stores went to no request of the step",
                    e.kept_back()
                ));
            }
            // The pool had more, so nothing else would show a page too many.
            if e.spare() != count - with_pass {
                return Err(format!(
                    "a step that needs {with_pass} pages of {count} left {}",
                    e.spare()
                ));
            }
            let at = match asks_passes {
                None => at,
                Some(wants) => {
                    let at = e.pass_behind(at, wants)?;
                    tell(format!(
                        "BEHIND the step of plan {plan}: the drafter's passes, plan {}, draft tokens wanted {wants}",
                        at.plan
                    ))?;
                    at
                }
            };
            (e, at, others, step, places, need)
        };
        // Where the buffers of the asked plan lie: of the passes it is another plan than the
        // step's.
        let on_each = if asks_passes.is_some() {
            placed_at(f, "the asked passes", at.plan)?.1
        } else {
            on_each
        };
        let live = (step.requests.len(), step.rows());
        tell(format!(
            "STEP of {live:?} for {:?}: plan {}, parameters {:?}",
            step.size, at.plan, at.ints
        ))?;
        let longest = step.requests.iter().map(|r| r.0 as u64).max().unwrap_or(0);
        tell(format!(
            "the longest request has {longest} rows, a step of this plan can have {places}"
        ))?;
        let storage: Vec<_> = e
            .held(&at)
            .into_iter()
            .filter(|h| h.0 == Held::Storage)
            .map(|h| h.2)
            .collect();
        // Of each asked contract its first unit is asked. The others are only run, for the units
        // after them. What an asked one reads is worked out in its turn: words that a kernel makes
        // may say it.
        let numbers = e.units(&at);
        let contract = |n: &usize| {
            usize::try_from(d.plans[at.plan].units[*n].contract.0).map_err(|e| e.to_string())
        };
        let contracts = numbers.iter().map(contract).collect::<R<Vec<usize>>>()?;
        let asked = decide::asked_units(&contracts, |k| {
            of.get(&(at.plan, k))
                .copied()
                .filter(|i| wanted.contains(i))
        });
        let units = numbers
            .into_iter()
            .map(|n| e.unit_to_pass(&at, n))
            .collect::<R<Vec<Unit>>>()?;
        // Of each pass one word for each request that gives a token, in the plan's one buffer of
        // draft tokens.
        let drafts: Vec<Span> = match (&f.plans.plans[at.plan].role, asks_passes) {
            (PlanRole::Proposes { passes, .. }, Some(_)) => {
                let gives = at
                    .ints
                    .get(3)
                    .and_then(|n| u64::try_from(*n).ok())
                    .ok_or("no count of the tokens")?;
                let of = |b: &(String, Span)| (b.0 == "DraftTokens").then_some(b.1);
                let whole: Vec<Span> = e.buffers(&at).iter().filter_map(of).collect();
                let each = |x: &Span| {
                    let first: Vec<u64> = passes.iter().filter_map(|p| p.proposed_tokens).collect();
                    first
                        .into_iter()
                        .map(|a| Span {
                            at: x.at + a,
                            bytes: 8 * gives,
                            ..*x
                        })
                        .collect::<Vec<_>>()
                };
                whole.iter().flat_map(each).collect()
            }
            _ => vec![],
        };
        let mut made = MadeAgain::before(&mut e, &at, &units, joined(drafts))?;
        let mut around = Around::before(&mut e, &at, &units, others, &mut weights)?;
        around.calls.clone_from(&calls);
        // `before`: how many runs each of them had before this step.
        let (mut here, mut before) = (vec![], BTreeMap::new());
        for (place, u) in units.iter().enumerate() {
            let n = u.unit;
            // Before anything runs it: facts over words that earlier units made hold only now, and
            // where one does not a launch may form a wild address.
            let late = u.late.len()
                - e.ask(&at, u)
                    .map_err(|why| format!("unit {n} is not run: {why}"))?;
            let k =
                usize::try_from(d.plans[at.plan].units[n].contract.0).map_err(|e| e.to_string())?;
            let i = *of
                .get(&(at.plan, k))
                .ok_or_else(|| format!("unit {n} runs a contract that no GPU launches"))?;
            let is_asked = asked.contains_key(&place);
            // Where no kernel runs nobody makes the words that such a unit goes by.
            let asks = is_asked && (gpu::KERNELS_RUN || !u.views_go_by_made_words());
            if is_asked && !asks {
                tell(format!(
                    "NOT ASKED {} plan {} unit {n}: what it reads goes by words that a kernel makes, and none runs on this GPU",
                    all[i].name(),
                    at.plan
                ))?;
            }
            let in_turn;
            let u = if asks {
                in_turn = around.in_its_turn(&mut e, &mut at, u)?;
                &in_turn
            } else {
                u
            };
            if asks {
                let c = &all[i];
                tell(format!("BEGIN {} plan {} unit {n}", c.name(), at.plan))?;
                let sizes = sizes(&d.plans[at.plan], &at.ints);
                let kept_rows = last_page(&e, &at, u);
                let text = if made_small {
                    places.max(of_the_table)
                } else {
                    places
                };
                let window = kept_rows.is_some().then_some((longest, text));
                let longest_text = windows::is_the_longest(longest, text, cells as u64);
                let (mut gaps, mut reached) = kept_rows.unwrap_or_default();
                let (lacks, has) = last_place(&e, &at, u)?;
                gaps.extend(lacks);
                if asks_passes.is_some() && made.drafts.is_empty() {
                    gaps.push("nothing that these units leave was held against the server's own pass: it has no draft token, and its contracts name no result".into());
                }
                reached.extend(has);
                gaps.extend(parted.map(str::to_string));
                // The other steps of the plan are asked for these.
                if lengths {
                    gaps.clear();
                }
                // Those over words that a launch of the unit makes for a later one: asked between
                // the two, here and in every run of a check, and again after each graph.
                let late = late
                    - e.ask_on_its_way(&at, u)
                        .map_err(|why| format!("unit {n} is not run: {why}"))?;
                if late > 0 {
                    gaps.push(format!(
                        "{late} entry facts speak of words that the unit makes itself, and nobody asked them"
                    ));
                }
                here.push(i);
                before.insert(i, tries[i].len());
                // A schedule that another unit made is one of many that the contract allows: the
                // checks are made once more at the ends of what it allows.
                let found = if lengths {
                    laid_on::Found::default()
                } else {
                    laid_on::found(&mut e, &at, u)?
                };
                gaps.extend(found.gaps.iter().cloned());
                let schedule = e.get(&u.for_launches)?;
                for way in [None]
                    .into_iter()
                    .chain(laid::WAYS.map(Some))
                    .filter(|w| w.is_none() || !found.free.is_empty())
                {
                    let mut reached = reached.clone();
                    reached.extend(found.said.clone());
                    if let Some(way) = way {
                        if let Some(why) = laid_on::lay(&mut e, &at, u, &found.free, way)? {
                            tell(format!("NOT LAID by hand, {way:?}: {why}"))?;
                            decide::not_laid(&mut gaps, &mut tries[i], &format!("{way:?}: {why}"));
                            continue;
                        }
                        tell(format!("LAID by hand, {way:?}: {:?}", found.free))?;
                        reached.push(format!("{LAID}{way:?}"));
                    }
                    // Other words may give the unit other rows to read.
                    let as_laid;
                    let u = if way.is_some() && u.views_go_by_made_words() {
                        as_laid = around.in_its_turn(&mut e, &mut at, u)?;
                        &as_laid
                    } else {
                        u
                    };
                    let kept: Vec<Bytes> = e.get(&storage)?;
                    let (mut answers, mut took) = (vec![], vec![]);
                    around
                        .calls
                        .iter()
                        .for_each(|calls| calls.of(i, tries[i].len(), &c.digest, at.plan));
                    for check in CHECKS
                        .into_iter()
                        .filter(|c| !lengths || every || decide::OF_LENGTHS.contains(c))
                    {
                        if !words.checks.contains(&check) {
                            answers.push((check, Answer::NotAsked(decide::LEFT_OUT.into())));
                            continue;
                        }
                        // Named before it begins: a run that ends in it says where it stood.
                        tell(format!("{check:?} begins, unit {n}"))?;
                        let start = std::time::Instant::now();
                        let mut said = answered(check, &mut e, &at, u, &around)?;
                        took.push(format!("{check:?} {:.1} s", start.elapsed().as_secs_f64()));
                        // Whether a row goes by another one's words shows where every two have
                        // other ones somewhere. A step of one row has no other.
                        if let (Check::Values, None) = (check, way) {
                            if u.items > 1 && !(found.free.is_empty() && found.fixed.is_empty()) {
                                let start = std::time::Instant::now();
                                e.put(&kept)?;
                                let laid = by_each(&mut e, &at, u, &around, (&found.free, &kept))?;
                                e.put(&schedule)?;
                                let why = match laid {
                                    Err(why) => Some(why),
                                    Ok(all) => {
                                        let n =
                                            u32::try_from(all.len()).map_err(|e| e.to_string())?;
                                        let fixed = laid::fixed_alike(&found.free, n)
                                            + laid::fixed_alike(&found.fixed, 0);
                                        let later = std::iter::once(&said)
                                            .chain(&all)
                                            .any(two_steps::for_later);
                                        match (&around.calls, &mut said) {
                                            // The judge puts them together. What was judged beside
                                            // the card stands in its answer already.
                                            (Some(calls), _) if later => {
                                                calls.by_each(all, fixed);
                                                None
                                            }
                                            (_, Answer::Asked(own)) => {
                                                decide::by_each(own, all, fixed);
                                                None
                                            }
                                            _ => None,
                                        }
                                    }
                                };
                                if let Some(why) = why {
                                    tell(format!("NOT LAID by hand, {why}"))?;
                                    decide::not_laid(&mut gaps, &mut [], &why);
                                }
                                took.push(format!(
                                    "Values by Each {:.1} s",
                                    start.elapsed().as_secs_f64()
                                ));
                            }
                        }
                        answers.push((check, decide::worth(said, gpu::KERNELS_RUN)));
                        e.put(&kept)?;
                    }
                    let ran = ran(&e, &at, u, first_row)?;
                    let part = lengths || (full.requests.len(), full.rows()) != full.size;
                    tries[i].push(Try {
                        plan: at.plan,
                        sizes: sizes.clone(),
                        items: u.items,
                        part,
                        ran,
                        gaps: gaps.clone(),
                        reached,
                        window,
                        longest_text,
                        lengths,
                        keeps_pages: keeps_pages(u.contract(), &on_each, f),
                        around: vec![],
                        answers,
                    });
                    if let Some(t) = tries[i].last() {
                        let answered = decide::run_lines(c, f.gpus.len(), t);
                        let wrote = writeln!(in_full, "{}", answered.join("\n"))
                            .and_then(|()| in_full.sync_data());
                        wrote.map_err(|e| format!("answers.txt: {e}"))?;
                        let worst =
                            |l: &&String| matches!(l.split(' ').nth(3), Some("FAULT" | "MISSED"));
                        answered
                            .iter()
                            .filter(worst)
                            .try_for_each(|l| tell(l.clone()))?;
                    }
                    tell(format!("END {}: {}", c.name(), took.join(", ")))?;
                }
                e.put(&schedule)?;
            }
            // As it is, so that the next unit finds its inputs.
            e.pass(&at, u)?;
            if asks_passes.is_some() {
                around.written.extend(u.classes.may_write.iter().copied());
            }
            made.ran(u, i);
        }
        let compared = made.compare_results(&mut e)?;
        if compared.is_none() && asks_passes.is_none() {
            return Err("no byte of a result was held against the server's step".into());
        }
        let (compared, unlike) = compared.unwrap_or_default();
        tell(format!("MADE AGAIN: of {compared} bytes of results that the server's step left, others: {unlike:?}"))?;
        if !gpu::KERNELS_RUN && unlike.is_empty() && compared > 0 {
            return Err("no kernel ran, and the units' results are told as the step's".into());
        }
        let odd = around.changed_places(&mut e, &at)?;
        tell(format!(
            "AROUND the step: {} pieces have changed {odd:?}",
            odd.len()
        ))?;
        // What a contract that was not asked here left wrong was the input of others: it counts for
        // all that were.
        let strange = |x: &&Unlike| gpu::KERNELS_RUN && !here.contains(&x.0);
        for &i in &here {
            let mine = unlike
                .iter()
                .filter(|x| gpu::KERNELS_RUN && x.0 == i || strange(x));
            let mine = mine.map(|(_, unit, n)| {
                format!("unit {unit} run alone left {n} bytes of its results other than the server's step")
            });
            let left: Vec<String> = odd.iter().cloned().chain(mine).collect();
            let of_the_step = before
                .get(&i)
                .and_then(|from| tries[i].get_mut(*from..))
                .unwrap_or_default();
            decide::left_around(of_the_step, &left);
        }
        if let Some(calls) = &calls {
            calls.save(
                so_far(&all, &named, &tries, &not_taken),
                beside.len(),
                false,
            )?;
        }
        if broken::asked() {
            let plan = at.plan;
            let right = |k: usize| {
                of.get(&(plan, k))
                    .and_then(|i| decide::by_the_steps_own_schedule(&tries[*i]))
            };
            let on = (d, f.gpus);
            let left = broken::ask(
                &mut e,
                on,
                &mut at,
                (&units, &asked),
                &mut around,
                &storage,
                &words.checks,
                &right,
                &mut tell,
            )?;
            left_broken.get_or_insert_default().extend(left);
            let odd = around.changed_places(&mut e, &at)?;
            tell(format!(
                "BROKEN: they left {} pieces changed around the step: {odd:?}",
                odd.len()
            ))?;
        }
        e.leave(at)?;
        drop(e);
        // The pool gives its last page first again.
        if s.reuses() {
            s.last_pages_next(&last_pages, f.cells)?;
        } else if makes.is_none() {
            let back = s.two(need - 1, 1, f.cells)?;
            change_places(s, back)?;
        }
        let of_the_text: Vec<usize> = (0..whole_stores.len())
            .map(|store| s.text_in(store).1)
            .collect();
        if !spare(s)
            .iter()
            .zip(&of_the_text)
            .map(|(free, held)| free + held)
            .eq(whole_stores.iter().copied())
        {
            return Err(format!(
                "{:?} of {whole_stores:?} pages are free behind a step, and the kept text has {of_the_text:?}",
                spare(s)
            ));
        }
    }
    s.drop_text()?;
    weights.told().into_iter().try_for_each(&mut tell)?;
    let odd = written(
        &weights,
        &mut Engine::new(s, f, d.clone(), first_row)?,
        &mut tell,
    )?;
    if broken::asked() && !odd.is_empty() {
        return Err(format!(
            "the weights are others behind the broken kernels, and nobody knows by which: {odd:?}"
        ));
    }
    for i in &wanted {
        if let Some(t) = tries[*i].last_mut() {
            decide::left_around(std::slice::from_mut(t), &odd);
        }
    }
    if let Some(calls) = &calls {
        // After the last thing that the run looks at: a judge goes by nothing that has not this
        // mark.
        calls.save(so_far(&all, &named, &tries, &not_taken), beside.len(), true)?;
        tell("the values are to be judged from this folder, by --judge".into())?;
    }
    let of = so_far(&all, &named, &tries, &not_taken).into_values();
    let said = of
        .map(|(c, tries, not)| conclude(&c, &tries, &not, &mut tell))
        .collect::<R<Vec<_>>>()?;
    // Broken kernels that no step came to are not refused either.
    let left = left_broken.unwrap_or_else(|| std::env::var("BROKEN").into_iter().collect());
    let end = decide::end(&said, std::env::var("PLANTED").ok().as_deref(), &left);
    let end = with_those_beside(end, beside.len());
    RAN.set(end).map_err(|_| "a second run".to_string())
}
