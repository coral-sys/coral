//! **Does a unit's captured graph do what its launches do?** The launches one at a time, and one
//! graph of them sent three times, from the same bytes: with the tables of the step, with those of
//! other steps of the same plan, and with the first ones again. Both ways have to leave the same
//! results each time. On two GPUs both have to hold the same result where the contract gives it to
//! both.
//!
//! - **The same bytes before each round**: what the unit reads is put back, and what it only writes
//!   holds junk, the same each time. So a result that was never written shows.
//! - **The launches first, three times, against themselves.** Where they do not agree, a graph
//!   cannot be held against them.
//! - **Every set of tables is the server's own.** The others have to pick other bytes, or a graph
//!   that keeps its first tables would pass. That is asked of the launches themselves, for all
//!   tables together, for each one, and for each two with which the unit reads and gives the bytes
//!   that it should: where a kept table changes no result under any of the other steps, the
//!   question stays open by its name ([`Found::open`]).
//! - **The tables' own bytes are left out of what is compared**: they differ without a kernel.
//!
//! The planted faults are such that a real kernel reads no wild address: nothing is run; the
//! launches read tables that a graph should have let go; the graph is sent twice where twice is not
//! once; one GPU's half of a collective goes after the call that reads its result; and what one GPU
//! gives to a collective is 0, which the other GPU's result has to show. Nothing here knows a
//! tolerance or a right value.
use super::decide::{Answer, Found};
use crate::engine::own::{replayed, Graphed, Ran};
use crate::engine::ranges::{both, bytes, joined, without, Span};
use std::collections::BTreeSet;

type R<T> = Result<T, String>;

/// Why a fault that stopped the unit is no caught one: what the launch after the word left is what
/// the check laid there.
const STOPPED: &str =
    "with it a word that the unit wrote for itself breaks an entry fact, and a launch was not made";

pub use crate::engine::own::Held;

/// What runs the unit: the engine on a GPU, or a stand-in on host memory.
pub trait Rig: Graphed {
    /// The unit's launches as a graph, which is not sent.
    fn capture(&mut self) -> R<Self::Graph>;
    /// The tables number `n` stand from now on ([`Tables::of`]), and the unit is as it is under
    /// them.
    fn under(&mut self, _n: usize) {}
    /// The graph is given back.
    fn gone(&mut self, g: Self::Graph) -> R<()>;
    /// The launches, with one GPU's half of a collective after the call that reads its result.
    /// `None`: no call of the unit reads one, so nothing in it can come too early.
    fn late(&mut self) -> R<Option<Ran>>;
}

/// The tables of one step, and the unit's bytes under them.
#[derive(Clone)]
pub struct Tables {
    /// Those that the unit reads.
    pub up: Held,
    /// The live bytes of the unit's outputs.
    pub results: Vec<Span>,
    /// All that its launches may write.
    pub writes: Vec<Span>,
    /// Their number, by which [`Rig::under`] knows whose they are and what the unit is under them:
    /// 0 are the unit's own.
    pub of: usize,
}

/// Another step of the plan, with other requests, as the unit has it.
#[derive(Clone)]
pub struct Other {
    pub tables: Tables,
    /// Its tables with the first step's words in all those that no launch is given and that differ
    /// between the two: the launches have to leave the same, or one goes by such a table under this
    /// step.
    pub not_given: Option<Tables>,
    /// Its tables with some of the first step's kept among them, each by the names of those kept:
    /// such as the entry facts allow.
    pub kept: Vec<(String, Tables)>,
    /// The unit's tables, by name, in which it reads other words than under the first step. A unit
    /// without one, such as a product, has nothing that a graph could keep.
    pub unlike: Vec<String>,
    /// The unit's tables, by name, in which it reads the same words under both steps, each with
    /// what is known of why: that a graph kept them is not asked.
    pub alike: Vec<(String, &'static str)>,
    /// The tables that a graph could keep and that were not asked, each by its name with why.
    pub open: Vec<(String, String)>,
}

/// One unit to ask.
pub struct Case {
    pub first: Tables,
    /// Other steps of the plan; or why there are none. What the first of them leaves open is asked
    /// of the next.
    pub others: R<Vec<Other>>,
    /// What the unit reads under any of the sets, but for weights and tables: its inputs, and the
    /// bytes that it reads and nobody claims.
    pub reads: Vec<Span>,
    /// The results that the contract gives to two GPUs, each pair in the order of its points.
    pub same: Vec<[Vec<Span>; 2]>,
    /// The list that a vendor's sort in the unit fills, where its order inside an owner may be
    /// another at each run. It is no result, and no result may follow that order.
    pub sorted: Vec<Span>,
    /// Whether the unit has a collective.
    pub ranks: bool,
    /// By GPU, the inputs there that are floating numbers and no weights: what it gives to a
    /// collective is made of them. `None`: the contract has no input there, so it gives nothing
    /// that the contract speaks of. Whether a kernel goes by such bytes all the same is the
    /// memory's question.
    pub parts: Vec<Option<Vec<Span>>>,
    /// The events, under any of the tables, whose facts over the unit's own words cannot be asked
    /// after a graph, since a later launch writes over them.
    pub written_over: BTreeSet<usize>,
}

/// The bytes of `x` that lie in `at`.
pub fn cut(x: &Held, at: &[Span]) -> Held {
    let mut out = vec![];
    for (whole, b) in x {
        for part in both(&[*whole], at) {
            let from = usize::try_from(part.at - whole.at).unwrap_or(usize::MAX);
            let to = from.saturating_add(usize::try_from(part.bytes).unwrap_or(usize::MAX));
            out.extend(b.get(from..to).map(|b| (part, b.to_vec())));
        }
    }
    out
}

/// **Which of the tables `named` the unit reads, and whether what it reads there differs between
/// two steps**, whose uploads are `first` and `other`. `read`: the bytes of tables that it reads
/// under either. A table that differs in other words alone is no other table for this unit: a graph
/// that kept it would do the same.
pub fn unlike(
    named: &[(String, Vec<Span>)],
    read: &[Span],
    first: &Held,
    other: &Held,
) -> Vec<(String, bool)> {
    let read = joined(read.to_vec());
    let of = named
        .iter()
        .map(|(name, at)| (name, both(&joined(at.clone()), &read)))
        .filter(|x| !x.1.is_empty());
    of.map(|(name, at)| (name.clone(), cut(first, &at) != cut(other, &at)))
        .collect()
}

/// **The bytes of tables that the unit reads and none of `named` holds**: its index words `index`,
/// and of its ports' bytes `ports` those that hold what the step uploaded there. `now`: how those
/// stand. A port that holds other bytes lies where a table was, and is none.
pub fn uncovered(
    named: &[(String, Vec<Span>)],
    index: &[Span],
    ports: &[Span],
    first: &Held,
    now: &Held,
) -> Vec<Span> {
    let held = joined(named.iter().flat_map(|n| n.1.clone()).collect());
    let sent = cut(first, &without(&joined(ports.to_vec()), &held));
    let same = sent
        .into_iter()
        .filter(|(at, b)| cut(now, &[*at]).iter().flat_map(|x| &x.1).eq(b))
        .map(|x| x.0);
    joined(
        without(&joined(index.to_vec()), &held)
            .into_iter()
            .chain(same)
            .collect(),
    )
}

/// **The words that the unit goes by when the uploads `up` of another step are laid at `laid`
/// alone**: at every other place of `read` those of the step `first` still stand. The entry facts
/// are asked of these, and not of `up` whole: a table that the check forgot to lay would stand in
/// no question, and the launches would run on two steps at once.
pub fn stands(up: &Held, first: &Held, read: &[Span], laid: &[Span]) -> Held {
    let left = without(&joined(read.to_vec()), &joined(laid.to_vec()));
    [up.clone(), cut(first, &left)].concat()
}

/// **What a step handed on to the drafter's passes behind it, as it goes with that step's tables**:
/// `mine` behind the first step and `theirs` behind the other one, whole. Laid under the tables of
/// one step and handed on by another it is no pass of either: the unit would read a request's row
/// where another one's lies. Gives of both what lies in `read`, which the unit reads under either,
/// but for `written`, what the passes' own units before it may have written: a result of theirs
/// stands there. `now` reads how the rest stands.
///
/// # Errors
/// Two steps that hand on at other places, and bytes that stand as nobody handed them on: then
/// nothing is laid, and the question is not asked.
pub fn handed_on(
    mine: &Held,
    theirs: &Held,
    [read, written]: [&[Span]; 2],
    now: impl FnOnce(&[Span]) -> R<Held>,
) -> R<[Held; 2]> {
    if spans_of(mine) != spans_of(theirs) {
        return Err("the two steps hand on at other places".into());
    }
    let left = without(&joined(read.to_vec()), &joined(written.to_vec()));
    let own = cut(mine, &left);
    if let Some(why) = apart(&own, &now(&spans_of(&own))?) {
        return Err(format!(
            "what the step handed on stands otherwise, and no unit of the passes wrote there: {why}"
        ));
    }
    Ok([own, cut(theirs, &left)])
}

/// Units by their numbers in the plan, each with what it writes.
pub type Makers = Vec<(usize, Vec<Span>)>;

/// **Of the words at `at` the last of the units `before` that writes each**, in the plan's order
/// with what it writes of them, and the words that none writes. `writes`: what a unit may write. A
/// plan uses its storage again, so an earlier unit may write at the same place for something else,
/// and what it leaves there is not what a later one reads.
///
/// # Errors
/// Those of `writes`.
pub fn last_writers(
    at: &[Span],
    before: &[usize],
    writes: &mut dyn FnMut(usize) -> R<Vec<Span>>,
) -> R<(Makers, Vec<Span>)> {
    let (mut left, mut out) = (joined(at.to_vec()), vec![]);
    for n in before.iter().rev() {
        if left.is_empty() {
            break;
        }
        let makes = both(&left, &writes(*n)?);
        if !makes.is_empty() {
            left = without(&left, &makes);
            out.push((*n, makes));
        }
    }
    out.reverse();
    Ok((out, left))
}

/// Junk for the byte at `at`: the same in every round.
fn junk(gpu: usize, at: u64) -> u8 {
    let z = (at ^ (gpu as u64 + 1).rotate_left(40)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((z ^ (z >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 56) as u8
}

fn spans_of(x: &Held) -> Vec<Span> {
    x.iter().map(|b| b.0).collect()
}

/// Where two readings of the same places differ: how many bytes, and the first.
fn apart(a: &Held, b: &Held) -> Option<String> {
    let mut found: Option<(u64, String)> = None;
    if spans_of(a) != spans_of(b) {
        return Some("other places were read".into());
    }
    for ((s, x), (_, y)) in a.iter().zip(b) {
        for (i, (x, y)) in x.iter().zip(y).enumerate().filter(|(_, (x, y))| x != y) {
            let first = || {
                (
                    0,
                    format!(
                        "GPU {}, byte {:#x}: {x:#04x} and {y:#04x}",
                        s.gpu,
                        s.at + i as u64
                    ),
                )
            };
            found.get_or_insert_with(first).0 += 1;
        }
    }
    found.map(|(n, first)| format!("{n} bytes differ, the first at {first}"))
}

/// The unit on `rig`, and the bytes that it starts from in every round.
struct Asked<'a, D: Rig> {
    rig: &'a mut D,
    /// What a round changes and reads, as it was: the tables, and what the unit changes in place.
    before: Held,
    /// Junk for its results, and for all else that it only writes.
    junk: [Held; 2],
    /// Where a round is looked at: the results under any of the sets of tables. What one set gives
    /// beyond another's results has to stay as it was under the other.
    places: Vec<Span>,
    /// The sorted list, how it stood after the first run with the first tables, and whether it ever
    /// stood otherwise with them.
    sorted: Vec<Span>,
    stood: Option<Held>,
    moved: bool,
    found: Found,
}

impl<D: Rig> Asked<'_, D> {
    /// All as it was, junk in what is only written, and the tables `t`.
    fn start(&mut self, t: &Tables) -> R<()> {
        self.rig.put(&self.junk[1])?;
        self.results_anew(t)
    }

    /// The same, but what lies between the launches stays as the last round left it. Enough for
    /// launches one at a time, whose every step runs: for a graph a step that never ran would find
    /// there what an earlier round made.
    fn results_anew(&mut self, t: &Tables) -> R<()> {
        self.rig.put(&self.before)?;
        self.rig.put(&self.junk[0])?;
        self.lay(t)
    }

    /// The tables of `t`, and whose they are.
    fn lay(&mut self, t: &Tables) -> R<()> {
        self.rig.under(t.of);
        self.rig.put(&t.up)
    }

    /// What the unit leaves under `t` when `run` runs it, which is to be right. The bytes of tables
    /// are left out.
    ///
    /// # Errors
    /// Those of the rig, and as [`Ran::whole`].
    fn left(&mut self, t: &Tables, run: impl FnOnce(&mut D) -> R<Ran>) -> R<Held> {
        self.start(t)?;
        run(self.rig)?.whole()?;
        self.results()
    }

    /// The run with the planted fault `name` came to `ran`: what it left, or where it stopped the
    /// question stays open.
    fn left_with(&mut self, name: &str, ran: &Ran) -> R<Option<Held>> {
        if let Ran::Stopped(why) = ran {
            self.found.open.push(format!("{name}: {STOPPED}: {why}"));
            return Ok(None);
        }
        self.results().map(Some)
    }

    fn results(&mut self) -> R<Held> {
        self.rig.get(&self.places)
    }

    /// Whether the sorted list stands as after the first run.
    fn order(&mut self) -> R<()> {
        let now = self.rig.get(&self.sorted)?;
        match &self.stood {
            Some(first) => self.moved |= apart(first, &now).is_some(),
            None => self.stood = Some(now),
        }
        Ok(())
    }

    /// The planted fault `name` left `got` where `right` belongs. One that changes nothing here has
    /// to be caught at another size.
    fn planted(&mut self, name: &str, right: &Held, got: &Held) {
        let to = if apart(right, got).is_some() {
            &mut self.found.caught
        } else {
            &mut self.found.idle
        };
        to.push(name.to_string());
    }

    /// `got` has to be `right`.
    fn check_equal(&mut self, what: &str, right: &Held, got: &Held) {
        self.found.compared += right.iter().map(|x| x.1.len() as u64).sum::<u64>();
        self.found
            .faults
            .extend(apart(right, got).map(|why| format!("{what}: {why}")));
    }
}

/// **Asks the unit of `c`.** Every byte that this changes is put back, whatever comes of it.
///
/// # Errors
/// A call of the GPU that failed: the run is broken.
pub fn ask<D: Rig>(rig: &mut D, c: &Case) -> R<Answer> {
    let not = |why: &str| Ok(Answer::NotAsked(why.to_string()));
    let others = match &c.others {
        Ok(all) if !all.is_empty() => all,
        Ok(_) => return not("no second set of tables"),
        Err(why) => return not(&format!("no second set of tables: {why}")),
    };
    let live = |t: &Tables| {
        bytes(&without(
            &joined(t.results.clone()),
            &joined(spans_of(&t.up)),
        ))
    };
    if [&c.first]
        .into_iter()
        .chain(others.iter().map(|o| &o.tables))
        .any(|t| live(t) == 0)
    {
        return not("the unit has no output that is compared");
    }
    let of_step = others
        .iter()
        .flat_map(|o| [&o.tables].into_iter().chain(o.kept.iter().map(|k| &k.1)));
    let sets = || [&c.first].into_iter().chain(of_step.clone());
    let up = joined(sets().flat_map(|t| spans_of(&t.up)).collect());
    let writes = joined(
        sets()
            .flat_map(|t| [t.writes.clone(), t.results.clone()].concat())
            .collect(),
    );
    let only_written = without(&writes, &joined([c.reads.clone(), up.clone()].concat()));
    let results = joined(sets().flat_map(|t| t.results.clone()).collect());
    let junk = [
        both(&only_written, &results),
        without(&only_written, &results),
    ]
    .map(|x| {
        x.iter()
            .map(|s| (*s, (s.at..s.end()).map(|x| junk(s.gpu, x)).collect()))
            .collect()
    });
    let stood = rig.get(&only_written)?;
    let before = rig.get(&without(
        &joined([writes, up.clone()].concat()),
        &only_written,
    ))?;
    let places = without(&results, &up);
    let mut a = Asked {
        rig,
        before,
        junk,
        places,
        sorted: c.sorted.clone(),
        stood: None,
        moved: false,
        found: Found::default(),
    };
    let answer = rounds(&mut a, c, others);
    let back = a.rig.put(&a.before).and_then(|()| a.rig.put(&stood));
    let answer = answer?;
    back.map(|()| answer)
}

fn rounds<D: Rig>(a: &mut Asked<'_, D>, c: &Case, others: &[Other]) -> R<Answer> {
    let right = a.left(&c.first, Graphed::launches)?;
    a.order()?;
    for _ in 0..2 {
        let again = a.left(&c.first, Graphed::launches)?;
        a.order()?;
        if let Some(why) = apart(&right, &again) {
            return Ok(Answer::NotAsked(format!(
                "its launches do not agree with themselves: {why}"
            )));
        }
    }
    let caught = |name: &str| format!("a graph that keeps {name}");
    let all = ("all of its first tables".to_string(), c.first.clone());
    // The other steps that the graph is sent under, each with what the launches leave there; and
    // the names of what stays open.
    let (mut under, mut open) = (vec![], Vec::<(String, String)>::new());
    // Told last: that two steps are alike in a table is why it stays open only where no other step
    // has another word in it.
    let mut alike = Vec::<(String, String)>::new();
    // The tables that no step could keep old alone, and in which one that the graph is sent under
    // has other words.
    let mut went = BTreeSet::<String>::new();
    for (n, o) in others.iter().enumerate() {
        let kept: Vec<_> = [&all]
            .into_iter()
            .filter(|_| !o.unlike.is_empty())
            .chain(&o.kept)
            .collect();
        let kept: Vec<_> = kept
            .into_iter()
            .filter(|k| !a.found.caught.contains(&caught(&k.0)))
            .collect();
        let not_asked = o.open.iter().cloned();
        alike.extend(
            o.alike
                .iter()
                .map(|(name, why)| (name.clone(), (*why).to_string())),
        );
        // A further step is there for what is not caught yet, and for a table in which it is the
        // first with other words: a kept one that no launch may be given beside the others cannot
        // be planted, and the graph still has to go by the new one.
        let news = |t: &&String| {
            let asked = a.found.caught.contains(&caught(t)) || went.contains(*t);
            !asked && o.kept.iter().all(|k| k.0 != **t)
        };
        let news: Vec<_> = o.unlike.iter().filter(news).cloned().collect();
        if n > 0 && kept.is_empty() && o.not_given.is_none() && news.is_empty() {
            open.extend(not_asked);
            continue;
        }
        went.extend(news);
        let elsewhere = a.left(&o.tables, Graphed::launches)?;
        let again = a.left(&o.tables, Graphed::launches)?;
        if let Some(why) = apart(&elsewhere, &again) {
            return Ok(Answer::NotAsked(format!(
                "its launches do not agree with themselves under the other tables: {why}"
            )));
        }
        if let Some(tables) = &o.not_given {
            a.results_anew(&o.tables)?;
            a.lay(tables)?;
            match a.rig.launches()? {
                Ran::Stopped(why) => open.push((NOT_GIVEN.into(), format!("{STOPPED}: {why}"))),
                Ran::Whole => {
                    let got = a.results()?;
                    let what = format!("the launches with another step's words in {NOT_GIVEN}");
                    a.check_equal(&what, &elsewhere, &got);
                }
            }
        }
        // A graph that kept a table does what the launches do with that one in the place of the
        // other's.
        for (names, tables) in kept {
            a.results_anew(&o.tables)?;
            a.lay(tables)?;
            if let Ran::Stopped(why) = a.rig.launches()? {
                open.push((names.clone(), format!("{STOPPED}: {why}")));
                continue;
            }
            let got = a.results()?;
            if apart(&elsewhere, &got).is_some() {
                a.found.caught.push(caught(names));
            } else {
                open.push((
                    names.clone(),
                    "other words are read there, and no result differs".into(),
                ));
            }
        }
        open.extend(not_asked);
        under.push((&o.tables, elsewhere));
    }
    // Open is what no step has caught, once, with what the first step said of it.
    let mut told = vec![];
    for (name, why) in open.into_iter().chain(alike) {
        if !a.found.caught.contains(&caught(&name)) && !told.contains(&name) {
            let sent = if went.contains(&name) {
                "; the graph itself was sent under other words there"
            } else {
                ""
            };
            a.found.open.push(format!("{}: {why}{sent}", caught(&name)));
            told.push(name);
        }
    }
    // The second time from what the first left. Where nothing tells it from one time, a graph sent
    // twice is no question.
    a.start(&c.first)?;
    a.rig.launches()?.whole()?;
    let twice = a.rig.launches()?;
    let twice = a.left_with(TWICE, &twice)?;
    let once = twice.is_none_or(|twice| apart(&right, &twice).is_none());
    // It is captured with the first tables in place: those are what it could keep.
    a.start(&c.first)?;
    let graph = a.rig.capture()?;
    let sent = sent(a, c, &under, &right, (&graph, once));
    let gone = a.rig.gone(graph);
    sent.and(gone)?;
    if c.ranks {
        a.start(&c.first)?;
        if let Some(ran) = a.rig.late()? {
            let name = "one GPU's half of the collective late";
            if let Some(got) = a.left_with(name, &ran)? {
                a.planted(name, &right, &got);
            }
        }
    }
    if c.ranks {
        left_out(a, c, &right)?;
    }
    both_gpus(a, c, &right)?;
    let of = c.written_over.iter();
    a.found.open.extend(of.map(|e| format!("the words that the graph writes for its event {e}: a later launch writes over them, or over a table beside them in a fact, so nobody asked them behind it")));
    Ok(Answer::Asked(std::mem::take(&mut a.found)))
}

/// What no graph is asked to have kept, since no launch goes by it: a run under each step says
/// that.
const NOT_GIVEN: &str = "the tables that no launch is given";

/// The planted fault of a graph that goes out twice.
const TWICE: &str = "the graph sent twice";

/// All that the unit may write under `t`.
fn all_written(t: &Tables) -> Vec<Span> {
    joined([&t.writes[..], &t.results].concat())
}

/// The graph's rounds and those faults that need it. `once`: the launches leave the same when they
/// run twice, so nothing tells one sending from two.
fn sent<D: Rig>(
    a: &mut Asked<'_, D>,
    c: &Case,
    under: &[(&Tables, Held)],
    right: &Held,
    (graph, once): (&D::Graph, bool),
) -> R<()> {
    let others = under
        .iter()
        .map(|(tables, left)| ("sent again with other tables", *tables, left));
    let first = [("the graph", &c.first, right)].into_iter();
    let last = [("sent again with the first tables", &c.first, right)];
    for (what, tables, want) in first.chain(others).chain(last) {
        let got = a.left(tables, |rig| replayed(rig, &all_written(tables), graph))?;
        a.check_equal(what, want, &got);
        // The rounds between have other tables, so other lists.
        if std::ptr::eq(tables, &c.first) {
            a.order()?;
        }
    }
    if !a.sorted.is_empty() {
        if a.moved {
            a.found
                .caught
                .push("a sorted list in another order".to_string());
        } else {
            a.found
                .open
                .push("a sorted list in another order: it stood the same in every run".to_string());
        }
    }
    a.start(&c.first)?;
    let nothing = a.results()?;
    // At no size may the launches leave what stood there: then they and the graph agree without a
    // kernel.
    let to = if apart(right, &nothing).is_some() {
        &mut a.found.caught
    } else {
        &mut a.found.missed
    };
    to.push("nothing ran".to_string());
    if !once {
        let writes = all_written(&c.first);
        a.start(&c.first)?;
        replayed(a.rig, &writes, graph)?.whole()?;
        let ran = replayed(a.rig, &writes, graph)?;
        if let Some(twice) = a.left_with(TWICE, &ran)? {
            a.planted(TWICE, right, &twice);
        }
    }
    Ok(())
}

/// One GPU's part is 0: each other GPU's result has to become another. Where it does not, a GPU
/// that takes its own part alone would pass.
fn left_out<D: Rig>(a: &mut Asked<'_, D>, c: &Case, right: &Held) -> R<()> {
    if c.parts.iter().all(Option::is_none) {
        a.found
            .open
            .push("a GPU's part left out: the contract has no input on any".to_string());
    }
    for (from, part) in c.parts.iter().enumerate() {
        let Some(part) = part else { continue };
        if part.is_empty() {
            a.found.open.push(format!(
                "GPU {from}'s part left out: it gives no floating numbers"
            ));
            continue;
        }
        a.start(&c.first)?;
        let held = a.rig.get(&joined(part.clone()))?;
        let zero: Held = held.iter().map(|(at, b)| (*at, vec![0; b.len()])).collect();
        a.rig.put(&zero)?;
        let ran = a.rig.launches();
        let got = a.results();
        a.rig.put(&held)?;
        if let Ran::Stopped(why) = ran? {
            a.found
                .open
                .push(format!("GPU {from}'s part left out: {STOPPED}: {why}"));
            continue;
        }
        let got = got?;
        for to in (0..c.parts.len()).filter(|to| *to != from) {
            let on = |x: &Held| {
                x.iter()
                    .filter(|x| x.0.gpu == to)
                    .cloned()
                    .collect::<Held>()
            };
            if !on(right).is_empty() {
                a.planted(
                    &format!("GPU {from}'s part left out of GPU {to}'s result"),
                    &on(right),
                    &on(&got),
                );
            }
        }
    }
    Ok(())
}

/// Where the contract gives one result to two GPUs, both hold it after the launches.
fn both_gpus<D: Rig>(a: &mut Asked<'_, D>, c: &Case, right: &Held) -> R<()> {
    if c.same.is_empty() {
        return Ok(());
    }
    let after = a.left(&c.first, Graphed::launches)?;
    a.check_equal("the launches once more", right, &after);
    for pair in &c.same {
        let [x, y] = [picked(a.rig, &pair[0])?, picked(a.rig, &pair[1])?];
        let places = |x: &[u8]| {
            vec![(
                Span {
                    gpu: 0,
                    at: 0,
                    bytes: x.len() as u64,
                },
                x.to_vec(),
            )]
        };
        a.check_equal("the two GPUs hold one result", &places(&x), &places(&y));
        a.found.both += x.len() as u64;
        let mut off = y.clone();
        if let Some(b) = off.last_mut() {
            *b ^= 1;
        }
        a.planted("one bit of one GPU's result", &places(&x), &places(&off));
    }
    Ok(())
}

/// The bytes of `spans` in their order, read in as few pieces as they lie in.
fn picked<D: Rig>(rig: &mut D, spans: &[Span]) -> R<Vec<u8>> {
    let held = rig.get(&joined(spans.to_vec()))?;
    let mut out = vec![];
    for s in spans {
        let piece = held
            .iter()
            .find(|x| x.0.gpu == s.gpu && x.0.at <= s.at && s.end() <= x.0.end());
        let (at, bytes) = piece.ok_or("a run that was not read")?;
        let from = usize::try_from(s.at - at.at).map_err(|e| e.to_string())?;
        out.extend_from_slice(
            &bytes[from..][..usize::try_from(s.bytes).map_err(|e| e.to_string())?],
        );
    }
    Ok(out)
}
