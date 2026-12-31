//! **The values judged without the card**: `--values later` makes every launch of the values' check
//! on the GPU and writes its calls down, a file for each unit ([`crate::engine::values::tape`]);
//! `--judge` runs that same check over the files, on any machine and as often as somebody wants to
//! look. So the exact values, which take a processor longer than the launches take a card, hold no
//! card, and a real call that was wrong is kept.
//!
//! Beside the files lies one list of them, [`LIST`], with what the other checks answered. It is
//! written anew after each step, so a run that is cut leaves what it had. The judge makes every
//! input anew, and each call of his check has to be the file's next one, by the digest of its
//! places and bytes: a judge who would make another input or launch is refused there, and so is a
//! changed byte.
use super::decide::{self, Answer, Check, Contract, End, Try};
use super::{by_its_own_words, conclude, teller, values_said, with_those_beside, SoFar, Words, R};
use crate::engine::own::OWN_WORDS;
use crate::engine::unit::Unit;
use crate::engine::values::tape::Player;
use crate::engine::values::{self, Said, Stop, Unit as _};
use crate::engine::{values_on, Engine, Setting};
use crate::say;
use coral_tcb::digest::Sha256;
use serde::{Deserialize, Serialize};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// The name of the list in its folder.
const LIST: &str = "calls.json";
/// Why the values have no answer yet beside a card whose calls are judged later.
pub const LATER: &str = "the values are to be judged by --judge, from the file of the calls";

/// **What a run ran on.**
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Place {
    /// The digest of the running program.
    pub program: String,
    pub target: String,
    /// How many GPUs; rank `r` is on GPU `r`.
    pub gpus: usize,
    /// The card's name and its driver's version, as the driver says them.
    pub card: String,
    pub driver: String,
}

/// The file of one unit's calls.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct UnitCalls {
    /// The contract's place in the list, and the run's among its runs.
    contract: usize,
    run: usize,
    unit: usize,
    /// Which laying by Each it is of; `None`: the schedule of the run.
    laying: Option<u32>,
    file: String,
    digest: [u8; 32],
}

/// What the values' check said by Each in a run: an answer for each laying, those left for later
/// among them, and how many words the facts fix alike for several rows ([`decide::by_each`]).
#[derive(Clone, Debug, Serialize, Deserialize)]
struct ByEach {
    contract: usize,
    run: usize,
    said: Vec<Answer>,
    fixed: usize,
}

/// The head of a unit's file. The judge makes it again from the list, so the two have to be of one
/// card, program and contract.
fn head(
    on: &Place,
    contract: &str,
    (plan, run, unit): (usize, usize, usize),
    laying: Option<u32>,
) -> String {
    let laying = laying.map_or(String::new(), |k| format!(", laid by Each({k})"));
    format!(
        "program {}, target {}, card {}, driver {}, contract {contract}, plan {plan}, run {run}, unit {unit}{laying}",
        on.program, on.target, on.card, on.driver
    )
}

/// What the card's step leaves: the contracts that the command names, each with its runs, and the
/// files.
#[derive(Serialize, Deserialize)]
struct Card {
    on: Place,
    contracts: SoFar,
    /// How many contracts the command left out with their plans.
    beside: usize,
    calls: Vec<UnitCalls>,
    by_each: Vec<ByEach>,
    /// Whether the run came to its end, the look at the weights with it.
    ended: bool,
}

/// The digest of the running program.
///
/// # Errors
/// Its file cannot be read.
pub fn program() -> R<String> {
    let at = std::env::current_exe().map_err(|e| e.to_string())?;
    let of = |e: std::io::Error| format!("{}: {e}", at.display());
    let mut file = std::fs::File::open(&at).map_err(of)?;
    let (mut hash, mut some) = (Sha256::start(), vec![0; 1 << 20]);
    loop {
        let n = file.read(&mut some).map_err(of)?;
        if n == 0 {
            return Ok(super::hex(&hash.finish()));
        }
        hash = hash.update(&some[..n]);
    }
}

/// **The files of the card's step**, one for each unit whose values are judged later.
pub struct Calls {
    out: PathBuf,
    on: Place,
    /// Which contract is asked now: its place, its run, its digest and the plan.
    now: RefCell<(usize, usize, String, usize)>,
    count: Cell<usize>,
    all: RefCell<Vec<UnitCalls>>,
    /// Which laying stands.
    laying: Cell<Option<u32>>,
    by_each: RefCell<Vec<ByEach>>,
}

impl Calls {
    /// For a run on `on` with the folder `out`.
    #[must_use]
    pub fn new(out: &Path, on: &Place) -> Calls {
        Calls {
            out: out.to_path_buf(),
            on: on.clone(),
            now: RefCell::default(),
            count: Cell::new(0),
            all: RefCell::default(),
            laying: Cell::new(None),
            by_each: RefCell::default(),
        }
    }

    /// The next units asked are of the contract at `contract`, in its run `run`.
    pub fn of(&self, contract: usize, run: usize, digest: &str, plan: usize) {
        *self.now.borrow_mut() = (contract, run, digest.into(), plan);
    }

    /// The next units asked are under the laying `k` by Each, or under the schedule of the run
    /// again.
    pub fn laid(&self, k: Option<u32>) {
        self.laying.set(k);
    }

    /// What the values' check said by Each in the run that is asked now.
    pub fn by_each(&self, said: Vec<Answer>, fixed: usize) {
        let (contract, run) = (self.now.borrow().0, self.now.borrow().1);
        self.by_each.borrow_mut().push(ByEach {
            contract,
            run,
            said,
            fixed,
        });
    }

    /// The values' check of `u`, its calls written down. One that was judged here all the same
    /// leaves no file.
    ///
    /// # Errors
    /// Outside: the disk's.
    pub fn write(&self, e: &mut Engine<'_, '_>, s: &Setting, u: &Unit) -> R<Result<Said, Stop>> {
        let (contract, run, digest, plan) = self.now.borrow().clone();
        self.count.set(self.count.get() + 1);
        let file = format!("values-{:05}.calls", self.count.get());
        let at = self.out.join(&file);
        let laying = self.laying.get();
        let head = head(&self.on, &digest, (plan, run, u.unit), laying);
        let start = Instant::now();
        let (said, written) = values_on::written((e, s, u), &at, &head)?;
        let Some(w) = written else { return Ok(said) };
        // A word of the unit's own that stopped it is an answer, and the judge may know a fault
        // before it.
        let later = match &said {
            Err(Stop::Later) => true,
            Err(Stop::Broken(why)) => why.contains(OWN_WORDS),
            _ => false,
        };
        if !later {
            std::fs::remove_file(&at).map_err(|e| format!("{}: {e}", at.display()))?;
            return Ok(said);
        }
        say(&format!(
            "QUALIFY: Values, {file}: {} bytes in {:.1} s, {:.1} s of them on the GPU",
            w.bytes,
            start.elapsed().as_secs_f64(),
            w.on_the_gpu
        ));
        self.all.borrow_mut().push(UnitCalls {
            contract,
            run,
            unit: u.unit,
            laying,
            file,
            digest: w.digest,
        });
        Ok(Err(Stop::Later))
    }

    /// Writes the list, with what `contracts` were answered so far: under another name first, so
    /// that whoever finds it finds all of it. `ended`: nothing of the run comes after it.
    ///
    /// # Errors
    /// The disk's.
    pub fn save(&self, contracts: SoFar, beside: usize, ended: bool) -> R<()> {
        let (calls, by_each) = (self.all.borrow().clone(), self.by_each.borrow().clone());
        let text = serde_json::to_string(&Card {
            on: self.on.clone(),
            contracts,
            beside,
            calls,
            by_each,
            ended,
        });
        let of = |e: std::io::Error| format!("{LIST}: {e}");
        let part = self.out.join(format!("{LIST}.part"));
        let mut file = std::fs::File::create(&part).map_err(of)?;
        file.write_all(text.map_err(|e| e.to_string())?.as_bytes())
            .and_then(|()| file.sync_all())
            .map_err(of)?;
        std::fs::rename(&part, self.out.join(LIST)).map_err(of)
    }
}

/// Whether an answer was left for the judge.
pub fn for_later(a: &Answer) -> bool {
    matches!(a, Answer::NotAsked(why) if why.contains(LATER))
}

/// What the judge has of one unit's file: his answer, how long it took, and the launches of the
/// card's step that he did not need, ahead of which place and how many.
struct Judged {
    answer: Answer,
    seconds: f64,
    passed_over: Vec<(String, u64)>,
}

/// The answer of one unit's values, from its file.
fn answer(folder: &Path, card: &Card, of: &UnitCalls) -> R<Judged> {
    let start = Instant::now();
    let (c, tries, _) = card
        .contracts
        .get(&of.contract)
        .ok_or("a file of no contract")?;
    let t = tries.get(of.run).ok_or("a file of no run")?;
    let head = head(&card.on, &c.digest, (t.plan, of.run, of.unit), of.laying);
    let mut unit = Player::open(&folder.join(&of.file), &of.digest, &head)?;
    let said = values::check(&mut unit);
    // Whether kernels ran beside the card, by its file: this program may be another one than the
    // card's.
    let (passed_over, runs) = (unit.passed_over.clone(), unit.kernels_run());
    unit.finish().map_err(|why| format!("{}: {why}", of.file))?;
    let answer = by_its_own_words(values_said(of.unit, said)).map(|a| decide::worth(a, runs))?;
    Ok(Judged {
        answer,
        seconds: start.elapsed().as_secs_f64(),
        passed_over,
    })
}

/// How the judge's words of a file begin that he could not judge.
const REFUSED: &str = "the judge of the values";

/// What came of the units of one contract is put into its runs, and what it says by Each.
fn put_in(tries: &mut [Try], mut by_each: Vec<ByEach>, found: Vec<(&UnitCalls, Answer)>) -> R<()> {
    for (of, said) in found {
        let t = tries.get_mut(of.run).ok_or("a file of no run")?;
        if let Some(k) = of.laying {
            let of_run = by_each.iter_mut().find(|x| x.run == of.run);
            let place = of_run.and_then(|x| x.said.get_mut(usize::try_from(k).ok()?));
            *place
                .filter(|a| for_later(a))
                .ok_or("a file of a laying that no run left for later")? = said;
            continue;
        }
        let later = |a: &&mut (Check, Answer)| a.0 == Check::Values && for_later(&a.1);
        t.answers
            .iter_mut()
            .find(later)
            .ok_or("a run whose values nobody left for later")?
            .1 = said;
    }
    let left = tries.iter().flat_map(|t| &t.answers).map(|a| &a.1);
    if left
        .chain(by_each.iter().flat_map(|x| &x.said))
        .any(for_later)
    {
        return Err("the values of a run have no file".into());
    }
    for x in by_each {
        let t = tries.get_mut(x.run).ok_or("a laying of no run")?;
        let own = t
            .answers
            .iter_mut()
            .find(|a| a.0 == Check::Values)
            .map(|a| &mut a.1);
        let Some(Answer::Asked(own)) = own else {
            continue;
        };
        decide::by_each(own, x.said, x.fixed);
    }
    Ok(())
}

/// **Judges the values of the card's step in `folder`**, of the contracts that the command names or
/// of all that the step was asked, those with the smallest files first. A file that is refused
/// leaves its own contract without an answer, and the run ends as broken off, as it does for a
/// card's step that did not come to its end; what the others came to is told all the same.
///
/// # Errors
/// A folder without its list, and a contract that it does not have.
pub(super) fn judge(words: &Words, folder: &Path) -> R<(End, String)> {
    let mut tell = teller(&words.out)?;
    let text = std::fs::read_to_string(folder.join(LIST))
        .map_err(|e| format!("{}: {e}", folder.join(LIST).display()))?;
    let card: Card = serde_json::from_str(&text).map_err(|e| format!("{LIST}: {e}"))?;
    let named = |x: &String| card.contracts.values().any(|(c, ..)| c.is_named(x));
    if let Some(none) = words.only.iter().find(|x| !named(x)) {
        return Err(format!(
            "--only {none}: the card's step asked no such contract"
        ));
    }
    let chosen = |c: &Contract| words.only.is_empty() || words.only.iter().any(|x| c.is_named(x));
    let wanted: Vec<usize> = card
        .contracts
        .iter()
        .filter(|(_, (c, ..))| chosen(c))
        .map(|x| *x.0)
        .collect();
    let Place {
        target,
        card: name,
        driver,
        ..
    } = &card.on;
    tell(format!(
        "the values of {} contracts, whose launches ran for {target} on {name}, driver {driver}",
        wanted.len()
    ))?;
    let mut units: BTreeMap<usize, Vec<&UnitCalls>> = wanted.iter().map(|i| (*i, vec![])).collect();
    for of in &card.calls {
        units.entry(of.contract).and_modify(|all| all.push(of));
    }
    let bytes = |of: &&UnitCalls| std::fs::metadata(folder.join(&of.file)).map_or(0, |m| m.len());
    let mut order = wanted;
    order.sort_by_key(|i| units[i].iter().map(bytes).sum::<u64>());
    let queue: Vec<(usize, &UnitCalls)> = order
        .iter()
        .flat_map(|i| units[i].iter().map(|of| (*i, *of)))
        .collect();
    let (next, mut said, mut odd) = (AtomicUsize::new(0), vec![], vec![]);
    let mut found: BTreeMap<usize, Vec<(&UnitCalls, Answer)>> = BTreeMap::new();
    let mut whole = |i: usize,
                     found: Vec<(&UnitCalls, Answer)>,
                     tell: &mut dyn FnMut(String) -> R<()>|
     -> R<()> {
        let (c, tries, not) = &card.contracts[&i];
        let by_each = card
            .by_each
            .iter()
            .filter(|x| x.contract == i)
            .cloned()
            .collect();
        let mut tries = tries.clone();
        if let Err(why) = put_in(&mut tries, by_each, found) {
            let values = tries
                .iter_mut()
                .flat_map(|t| &mut t.answers)
                .filter(|a| a.0 == Check::Values);
            values.for_each(|a| a.1 = Answer::NotAsked(format!("{REFUSED}: {why}")));
            odd.push(format!("{}: {why}", c.name()));
        }
        tries
            .iter()
            .flat_map(|t| decide::run_lines(c, card.on.gpus, t))
            .try_for_each(&mut *tell)?;
        said.push(conclude(c, &tries, not, tell)?);
        Ok(())
    };
    for i in order.iter().filter(|i| units[i].is_empty()) {
        whole(*i, vec![], &mut tell)?;
    }
    let mut refused_files = vec![];
    std::thread::scope(|s| {
        let (send, came) = std::sync::mpsc::channel();
        for _ in 0..words.at_once.max(1) {
            let (send, card, queue, next) = (send.clone(), &card, &queue, &next);
            s.spawn(move || {
                while let Some((i, of)) = queue.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let one = || answer(folder, card, of);
                    let said = std::panic::catch_unwind(std::panic::AssertUnwindSafe(one));
                    let said = said.unwrap_or_else(|_| {
                        Err(format!("{}: the check ended in a panic", of.file))
                    });
                    // Where nobody listens any more the reason was told.
                    if send.send((*i, *of, said)).is_err() {
                        return;
                    }
                }
            });
        }
        drop(send);
        for (i, of, said) in came {
            let refused = |why: String| {
                refused_files.push(format!("{}: {why}", of.file));
                let answer = Answer::NotAsked(format!("{REFUSED}: {why}"));
                Judged {
                    answer,
                    seconds: 0.0,
                    passed_over: vec![],
                }
            };
            let said = said.unwrap_or_else(refused);
            tell(format!(
                "Values, {}: judged in {:.1} s",
                of.file, said.seconds
            ))?;
            for (place, n) in &said.passed_over {
                let over = format!(
                    "the judge did not need {n} launches of the card's step, ahead of {place:?}"
                );
                tell(format!("Values, {}: {over}", of.file))?;
            }
            let all = found.entry(i).or_default();
            all.push((of, said.answer));
            if all.len() == units[&i].len() {
                let all = std::mem::take(all);
                whole(i, all, &mut tell)?;
            }
        }
        Ok::<(), String>(())
    })?;
    refused_files.extend(odd);
    Ok(decide::judged(
        with_those_beside(decide::end(&said, None, &[]), card.beside),
        card.ended,
        &refused_files,
    ))
}
