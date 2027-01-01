//! **The judge of a kernel contract in two trees**: every answer that a contract gives in one tree,
//! held against the answers that it gave in another ([`judge`]). So the contracts of a branch can
//! be asked whether they still say what the contracts of `main` say. In the tree the list has a
//! digest of each contract's answers ([`digest_of`]), so a contract that says something else is
//! seen without another tree. See `README.md`.
//!
//! An answer is all that a declaration has ([`DeclaredWire`]): the contract, and beside it the
//! names that its numbers stand for. A contract alone names an operation, a build and a buffer by a
//! number, so two contracts can be equal while one of them computes another operation.
//!
//! Three questions are counted apart. **The whole declaration**, in the order that a start gives
//! its facts (`coral_plan_schema::normal`; an event's reads, writes and facts are sets). **The
//! `ContractData`** that a start makes of it. **As written**: the order of the facts is the same
//! too.
#![forbid(unsafe_code)]

mod beside;
pub mod file;
mod held;
mod numbers;
pub mod offers;
mod places;

pub mod contracts;
pub mod firsts;
pub mod hold;
pub mod offered;
mod sizes;
mod wire;

pub use held::parted;
pub use numbers::{change, numbers};
pub use places::{places, PrintedPlace};

use ContractText as Text;
use coral_plan_kernel_declarations::kernel_of;
use coral_plan_schema::binary::ContractBuilds;
use coral_plan_schema::declared::{CardKernel, DeclaredFn, DeclaredWire};
use coral_plan_schema::normal::normal;
use offers::Offers;
use sizes::AskedAt;
pub use sizes::SearchStart;
use std::collections::{BTreeMap, BTreeSet};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

/// A contract: its card, its name, the function that its attribute writes beside it, how many rows
/// its text has, and the digest of all that it says ([`digest_of`]).
pub type ContractText = (&'static str, &'static str, DeclaredFn, u64, &'static str);

/// Where the search for a contract's sizes begins ([`SearchStart`]): its name with its card, the
/// first size that each of its rows takes, and the builds that it never launches.
pub type StartLine = (
    &'static str,
    &'static [&'static [i64]],
    &'static [&'static str],
);

/// What a card has beside the texts.
struct Card {
    /// Its own table of kernels, each with the most of its sizes.
    kernels: Vec<(&'static str, &'static [i64])>,
    /// The launch digest of a build.
    digest_of: fn(&str) -> Option<[u8; 32]>,
    /// Every contract with its builds, as the kernel crate lists them.
    all: &'static [&'static [ContractBuilds]],
}

fn card(name: &str) -> Card {
    let listed = |all: &[CardKernel]| all.iter().map(|k| (k.text.name, k.most)).collect();
    match name {
        "H100" => Card {
            kernels: listed(coral_kernel_h100::declared::KERNELS),
            digest_of: coral_kernel_h100::declared::table_digest_of,
            all: coral_kernel_h100::contracts::ALL,
        },
        "MI210" => Card {
            kernels: listed(coral_kernel_mi210::declared::KERNELS),
            digest_of: coral_kernel_mi210::declared::table_digest_of,
            all: coral_kernel_mi210::contracts::ALL,
        },
        "TPU" => Card {
            kernels: listed(coral_kernel_tpu::declared::KERNELS),
            digest_of: coral_kernel_tpu::declared::table_digest_of,
            all: coral_kernel_tpu::contracts::ALL,
        },
        _ => Card {
            kernels: vec![],
            digest_of: |_| None,
            all: &[],
        },
    }
}

/// The SHA-256 of `text`, as a start's own.
fn digest(text: &str) -> String {
    let all = coral_tcb::digest::sha256(text.as_bytes());
    all.iter().map(|b| format!("{b:02x}")).collect()
}

/// What a contract says of a row at sizes, in a form that can be written into a file and held
/// against another.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ContractAnswer {
    /// The whole declaration, its facts in the order of a start. The compiler prints it from all of
    /// its fields.
    pub whole: String,
    /// The SHA-256 of the declaration as the contract gives it.
    pub written: String,
    /// The SHA-256 of the `ContractData` that a start makes of it, each launch with the digest that
    /// the card's table has for its build, and how many bytes that is. None: a start makes none.
    pub data: Option<(String, usize)>,
    /// What it says beside its declaration (`beside.rs`).
    pub beside: String,
}

impl ContractAnswer {
    /// The answer `x` of a contract of the card `on`, which says `beside` too.
    pub fn of(on: &str, x: DeclaredWire, beside: String) -> ContractAnswer {
        let (written, digest_of) = (digest(&format!("{x:?}")), card(on).digest_of);
        let mut x = x;
        // A contract whose facts have no order is one that no start takes. It stands as it was
        // written.
        let sorted = normal(x.contract.clone()).ok();
        let taken = sorted.is_some();
        x.contract = sorted.unwrap_or(x.contract);
        let whole = format!("{x:?}");
        let launches = x.contract.events.iter_mut().flat_map(|e| &mut e.launches);
        for (l, build) in launches.zip(&x.builds) {
            l.digest = digest_of(build).map_or(vec![], |d| d.to_vec());
        }
        let data = kernel_of(x).filter(|_| taken).map(|k| {
            let data = format!("{:?}", wire::wire_of(&k.contract));
            (digest(&data), data.len())
        });
        ContractAnswer {
            whole,
            written,
            data,
            beside,
        }
    }
}

/// A row and its sizes, and what was said there. None: they were refused.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct AskedRow {
    /// The row.
    pub row: u64,
    /// The sizes, in the order of the contract's header.
    pub args: Vec<i64>,
    /// What it said.
    pub answer: Option<ContractAnswer>,
}

/// A contract and all that it said.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SaidContract {
    /// Its card and its name, as `H100/kv_write`.
    pub name: String,
    /// How many rows its text has.
    pub rows: u64,
    /// What its text says for all rows: its name and the builds that they name and launch.
    pub text: String,
    /// The most of each size that a plan may ask, by the card's own table: a start refuses what is
    /// over it. None: no table has the contract.
    pub most: Option<Vec<i64>>,
    /// Each question with its answer.
    pub asked: Vec<AskedRow>,
    /// The sizes that it offers to a catalog. Empty where nobody asked: they are held against
    /// another tree and are in no digest.
    pub offers: Offers,
}

impl SaidContract {
    /// Whether one of the sizes `args` is over the most that a plan may ask.
    fn is_past_most(&self, args: &[i64]) -> bool {
        let most = self.most.iter().flatten();
        self.most.as_ref().is_some_and(|m| m.len() == args.len())
            && args.iter().zip(most).any(|(n, most)| n > most)
    }
}

/// The name of `text` with its card.
pub fn name_of(text: &ContractText) -> String {
    format!("{}/{}", text.0, text.1)
}

/// What the text of the contract `name` says for all of its rows.
pub fn text_of(name: &str) -> String {
    beside::text(name).unwrap_or("no text".into())
}

/// The contract panics.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Panicked;

/// What `text` says now at `row` and `args`; an error where it panics.
pub fn ask(
    text: &ContractText,
    row: u64,
    args: &[i64],
) -> Result<Option<ContractAnswer>, Panicked> {
    let asked = || {
        let x = (text.2)(row, args)?;
        let beside = beside::said(&name_of(text), row, args);
        let beside = beside.map(|b| b.unwrap_or("nothing: `variant` refuses".into()));
        Some(ContractAnswer::of(
            text.0,
            x,
            beside.unwrap_or_else(|why| why),
        ))
    };
    catch_unwind(AssertUnwindSafe(asked)).map_err(|_| Panicked)
}

/// **The digest of all that a contract says**, which the list has beside it: of its text, and of
/// each question with its answer. Two things are left out, for they are no word of the contract:
/// the order in which its facts were written, and the digests of its launches, which the card's own
/// table holds. A contract that says something else at any size has another digest; that it is
/// right no digest says.
pub fn digest_of(said: &SaidContract) -> String {
    let SaidContract {
        name,
        rows,
        text,
        most: _,
        offers: _,
        asked,
    } = said;
    let mut all = format!("{name}\t{rows}\t{text}\n");
    for AskedRow { row, args, answer } in asked {
        all += &match answer {
            None => format!("{row}\t{args:?}\trefused\n"),
            Some(ContractAnswer {
                whole,
                written: _,
                data,
                beside,
            }) => {
                format!("{row}\t{args:?}\t{}\t{beside}\t{whole}\n", data.is_some())
            }
        };
    }
    digest(&all)
}

/// The builds that the list of its card has for `text`.
pub fn named_by(text: &ContractText) -> BTreeSet<&'static str> {
    let named = sizes::builds_of(card(text.0).all, text.1);
    named.map(|b| b.entry).collect()
}

/// The names of the contracts that the crate of `card_name` lists.
pub fn listed(card_name: &str) -> Vec<String> {
    let all = card(card_name).all.iter().flat_map(|of| of.iter());
    all.map(|c| format!("{card_name}/{}", c.0)).collect()
}

/// All that a contract said, and what was learned on the way.
#[derive(Clone, Debug)]
pub struct SearchedContract {
    /// What it said.
    pub said: SaidContract,
    /// The builds that its answers launch.
    pub launched: BTreeSet<&'static str>,
    /// The builds that its card's list has for it.
    pub named: BTreeSet<&'static str>,
    /// The first size that each row takes, by the row.
    pub firsts: BTreeMap<u64, Vec<i64>>,
    /// The builds of `named` that no answer launches.
    pub never: BTreeSet<&'static str>,
    /// Where each row can be built and where not, of the sizes that were tried.
    pub known: Offers,
}

/// Where the search for the sizes of the contract `name` begins by this tree's list
/// ([`firsts::ALL`]). Empty: it has no line.
pub fn start_of(name: &str) -> SearchStart<'static> {
    let line = firsts::ALL.iter().find(|l| l.0 == name);
    line.map_or(SearchStart::default(), |l| SearchStart {
        firsts: l.1,
        never: l.2,
    })
}

/// What `text` says ([`asked`]), from the first sizes of this tree's list on.
///
/// # Errors
/// As [`asked`].
pub fn said(text: &ContractText) -> Result<SaidContract, String> {
    asked(text, start_of(&name_of(text))).map(|a| a.said)
}

/// Asks `text` at every row, on both sides of each end of what the row and its builds take
/// (`sizes.rs`), and at sizes that no step has: a size below 1, one past 32 bits, one too few and
/// one too many. The search for them begins at `start`.
///
/// # Errors
/// A row that takes no size that was tried, or a size at which the contract panics.
pub fn asked(text: &ContractText, start: SearchStart<'_>) -> Result<SearchedContract, String> {
    let (own, name) = (card(text.0), name_of(text));
    let sizes = AskedAt::of(text, &own.kernels, own.all, start);
    if !sizes.without.is_empty() || text.3 == 0 {
        return Err(format!(
            "{name}: rows {:?} of {} take no size that was tried",
            sizes.without, text.3
        ));
    }
    let mut asked = sizes.asked;
    asked.extend(odd(&asked, &sizes.most, text));
    let answers = asked.into_iter().map(|(row, args)| {
        let answer = ask(text, row, &args)
            .map_err(|Panicked| format!("{name}: panics at row {row}, {args:?}"))?;
        Ok(AskedRow { row, args, answer })
    });
    let said = SaidContract {
        rows: text.3,
        text: text_of(&name),
        most: own
            .kernels
            .iter()
            .find(|k| k.0 == text.1)
            .map(|k| k.1.to_vec()),
        asked: answers.collect::<Result<_, String>>()?,
        offers: Offers::new(),
        name,
    };
    Ok(SearchedContract {
        said,
        launched: sizes.builds,
        named: named_by(text),
        firsts: sizes.firsts,
        never: sizes.never,
        known: sizes.known,
    })
}

/// Sizes that no step has, near the first of `asked` that each row takes, and rows that are not
/// there.
fn odd(
    asked: &BTreeSet<(u64, Vec<i64>)>,
    most: &[i64],
    text: &ContractText,
) -> BTreeSet<(u64, Vec<i64>)> {
    let (mut out, rows) = (BTreeSet::new(), text.3);
    for row in 0..rows {
        let taken = |(r, args): &&(u64, Vec<i64>)| *r == row && (text.2)(row, args).is_some();
        let Some((_, args)) = asked.iter().find(taken) else {
            continue;
        };
        out.extend([(rows, args.clone()), (u64::MAX, args.clone())]);
        out.insert((row, [&args[..], &[1]].concat()));
        out.extend(args.split_last().map(|(_, fewer)| (row, fewer.to_vec())));
        for at in 0..args.len() {
            // One over the most that any plan may ask is where a bound of the text shows that no
            // size below it reaches.
            let over = most.get(at).map_or(1, |m| m.saturating_add(1));
            for n in [0, -1, over, 1 << 31, i64::MAX] {
                let mut args = args.clone();
                args[at] = n;
                out.insert((row, args));
            }
        }
    }
    out
}

/// A question at which the two sides part.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RedAnswer {
    /// The row.
    pub row: u64,
    /// The sizes.
    pub args: Vec<i64>,
    /// Each place where they part, or what one side does alone.
    pub parted: Vec<String>,
}

impl RedAnswer {
    /// The one thing `why` about `row`, at no sizes.
    fn of(row: u64, why: &str) -> RedAnswer {
        RedAnswer {
            row,
            args: vec![],
            parted: vec![why.into()],
        }
    }
}

/// What the judge found of one contract.
#[derive(Debug, Default)]
pub struct ContractVerdict {
    /// The contract.
    pub name: String,
    /// How many rows of how many are the same at every size.
    pub rows: (usize, usize),
    /// How many answers there were before.
    pub answers: usize,
    /// Of these, how many are the same, the order of the facts too.
    pub as_written: usize,
    /// How many are the same whole declaration.
    pub whole: usize,
    /// How many are the same `ContractData`, of how many of which a start makes one.
    pub data: (usize, usize),
    /// The bytes of the `ContractData` that are the same.
    pub bytes: usize,
    /// How many sizes both sides refuse.
    pub both_refuse: usize,
    /// How many sizes over the most that a plan may ask the new side alone refuses. They are no
    /// fault: nobody can ask them. An answer where there was a refusal is one at any size.
    pub past_most: usize,
    /// Each fault.
    pub faults: Vec<RedAnswer>,
}

/// What a contract is told by that panics.
pub const PANICS: &str = "the new form panics";
/// What an answer is told by that was a refusal before.
pub const TAKES: &str = "the new form answers what today's refuses";
/// What a refusal is told by that was an answer before.
pub const REFUSES: &str = "the new form refuses what today's takes";
/// What a row is told by that had no answer at any size.
pub const NO_ANSWER: &str =
    "today's gives no answer for this row at any size: nothing was compared";
/// What is told of a contract without rows.
pub const NO_ROWS: &str = "no row was asked: nothing was compared";

impl ContractVerdict {
    /// Every answer is the same, and there is at least one for each row.
    pub fn green(&self) -> bool {
        self.faults.is_empty()
            && self.answers > 0
            && self.rows.0 == self.rows.1
            && self.whole == self.answers
            && self.data.0 == self.data.1
    }

    /// One line, and the first `most` faults below it.
    pub fn told(&self, most: usize) -> String {
        let mut out = format!(
            "{} {}: rows {} of {}, whole declaration {} of {} answers, ContractData {} of {} ({} bytes), as written {} of {}, refused by both {}, past the most by the new form alone {}\n",
            if self.green() { "EQUAL" } else { "RED" },
            self.name,
            self.rows.0,
            self.rows.1,
            self.whole,
            self.answers,
            self.data.0,
            self.data.1,
            self.bytes,
            self.as_written,
            self.answers,
            self.both_refuse,
            self.past_most
        );
        // An answer or a refusal of one side alone says more than where two answers part, so it
        // stands first.
        let alone = |parted: &[String]| {
            [TAKES, REFUSES, PANICS]
                .iter()
                .any(|w| parted[0].starts_with(w))
        };
        let (first, rest): (Vec<_>, Vec<_>) = self.faults.iter().partition(|f| alone(&f.parted));
        for RedAnswer { row, args, parted } in first.into_iter().take(1).chain(rest).take(most) {
            out += &format!("  row {row} at {args:?}, {} places:\n", parted.len());
            for p in parted.iter().take(40) {
                out += &format!("    {p}\n");
            }
        }
        out
    }

    /// Whether a place where the two part begins with `path`, or a fault says so in words.
    pub fn parts_at(&self, path: &str) -> bool {
        let mut places = self.faults.iter().flat_map(|f| &f.parted);
        places.any(|p| p.starts_with(path))
    }
}

/// Whether both say the same, whole and beside it.
fn same(old: &ContractAnswer, new: &ContractAnswer) -> bool {
    old.whole == new.whole && old.beside == new.beside
}

/// How the answer `new` stands to `old`: each place where they part.
fn hold(old: &ContractAnswer, new: &ContractAnswer) -> Vec<String> {
    let mut out = if old.whole == new.whole {
        vec![]
    } else {
        parted(&old.whole, &new.whole)
    };
    if old.beside != new.beside {
        let beside = parted(&old.beside, &new.beside);
        out.extend(beside.into_iter().map(|p| format!("beside.{p}")));
    }
    if out.is_empty() && !same(old, new) {
        out.push("the declarations are not the same, and no place says where".into());
    }
    if out.is_empty() && old.data != new.data {
        out.push("ContractData: a start makes another of the same declaration".into());
    }
    out
}

/// Holds the text `text` and what `new` says against `old`, at each of its questions.
pub fn judge(
    old: &SaidContract,
    text: &str,
    new: impl Fn(u64, &[i64]) -> Result<Option<ContractAnswer>, Panicked>,
) -> ContractVerdict {
    let mut out = ContractVerdict {
        name: old.name.clone(),
        ..ContractVerdict::default()
    };
    if old.rows == 0 {
        out.faults.push(RedAnswer::of(0, NO_ROWS));
    }
    if old.text != text {
        let parted = parted(&old.text, text);
        let parted = parted.into_iter().map(|p| format!("text.{p}"));
        out.faults.push(RedAnswer {
            row: 0,
            args: vec![],
            parted: parted.collect(),
        });
    }
    let rows = usize::try_from(old.rows).unwrap_or(usize::MAX);
    let (mut answered, mut faulty) = (vec![false; rows], vec![false; rows]);
    for AskedRow { row, args, answer } in &old.asked {
        let at = usize::try_from(*row).unwrap_or(usize::MAX);
        let said = new(*row, args);
        if answer.is_some() && matches!(said, Ok(None)) && old.is_past_most(args) {
            out.past_most += 1;
            continue;
        }
        if let Some(today) = answer {
            out.answers += 1;
            out.data.1 += usize::from(today.data.is_some());
            answered.iter_mut().skip(at).take(1).for_each(|a| *a = true);
        }
        let parted = match (answer, said) {
            (None, Ok(None)) => {
                out.both_refuse += 1;
                continue;
            }
            (Some(old), Ok(Some(new))) => {
                out.as_written += usize::from(old.written == new.written);
                out.whole += usize::from(same(old, &new));
                if let Some((_, bytes)) = old.data.as_ref().filter(|_| old.data == new.data) {
                    out.data.0 += 1;
                    out.bytes += bytes;
                }
                hold(old, &new)
            }
            (Some(_), Ok(None)) => {
                let why = beside::why(&old.name, *row, args);
                vec![format!("{REFUSES}: {}", why.unwrap_or("no reason".into()))]
            }
            (None, Ok(Some(_))) => vec![TAKES.into()],
            (_, Err(Panicked)) => vec![PANICS.into()],
        };
        if !parted.is_empty() {
            faulty.iter_mut().skip(at).take(1).for_each(|f| *f = true);
            out.faults.push(RedAnswer {
                row: *row,
                args: args.clone(),
                parted,
            });
        }
    }
    for (row, _) in (0u64..).zip(&answered).filter(|(_, a)| !**a) {
        out.faults.push(RedAnswer::of(row, NO_ANSWER));
    }
    let equal = answered.iter().zip(&faulty).filter(|(a, f)| **a && !**f);
    out.rows = (equal.count(), rows);
    out
}

/// The first of the numbers by which a contract is asked for its counts as a plan's proposal asks
/// it: such a one counts from `1 << 40` on (`coral_plan_schema::plan_numbers::own_param`), a
/// declaration from 0. It lies a little behind that and is odd, for a buffer of 2^31 rows can have
/// `1 << 40` bytes, and no size of a contract is this number.
pub const OWN: u64 = (1 << 40) + 1_000_003;

/// The most counts that a contract has, eight over the need.
const COUNTS: u64 = 16;

/// What the contract `name` says by numbers for its counts from `from` on, turned back to those of
/// a declaration, which count from 0. [`OWN`] is where a plan's proposal begins here.
pub fn said_from(from: u64, name: &str, row: u64, args: &[i64]) -> Option<Result<String, String>> {
    let said = beside::proposed(name, from, row, args)?;
    if from == 0 {
        return Some(said);
    }
    // Each of these numbers stands for a count alone.
    Some(said.map(|text| {
        (0..COUNTS).fold(text, |text, n| {
            text.replace(&(from + n).to_string(), &n.to_string())
        })
    }))
}

/// What a contract says to a plan's proposal, beside what it declares.
#[derive(Default, PartialEq, Eq, Debug)]
pub struct ToAPlan {
    /// How many sizes were asked, those of `past_most` apart.
    pub asked: usize,
    /// How many sizes over the most that a plan may ask are refused by the numbers of a declaration
    /// and by a plan's. They are no fault: nobody can ask them.
    pub past_most: usize,
    /// Each size where a plan is told another thing or is refused.
    pub wrong: Vec<String>,
}

/// **Whether a contract says to a plan what it declares**: of each row, at the first and the last
/// size that it answered in `said` and at the last one that a plan may ask, `says` gives from
/// [`OWN`] on what it gives from 0 on. A contract that knows its counts by 0, 1, 2 alone is green
/// in every other question, and no server with it starts.
pub fn held_to_a_plan(
    said: &SaidContract,
    says: impl Fn(u64, &str, u64, &[i64]) -> Option<Result<String, String>>,
) -> ToAPlan {
    let mut out = ToAPlan::default();
    for row in 0..said.rows {
        let mut answered = said
            .asked
            .iter()
            .filter(|a| a.row == row && a.answer.is_some())
            .map(|a| &a.args);
        let mut within = answered.clone().filter(|args| !said.is_past_most(args));
        let ends = [
            answered.clone().next(),
            within.next_back(),
            answered.next_back(),
        ];
        for args in ends.into_iter().flatten().collect::<BTreeSet<_>>() {
            let own = says(0, &said.name, row, args);
            let plans = says(OWN, &said.name, row, args);
            let why = match (&own, &plans) {
                (Some(Err(_)), Some(Err(_))) if said.is_past_most(args) => {
                    out.past_most += 1;
                    continue;
                }
                (Some(Ok(own)), Some(Ok(plans))) if own == plans => None,
                (_, Some(Err(why))) => Some(format!("refuses it: {why}")),
                (Some(Ok(_)), Some(Ok(_))) => Some("says something else to it".into()),
                _ => Some("says nothing to it".into()),
            };
            out.asked += 1;
            out.wrong.extend(why.map(|why| {
                format!(
                    "{} row {row} at {args:?}: a plan asks it, and it {why}",
                    said.name
                )
            }));
        }
    }
    out
}

/// `f` of each item, in their order, over the processors of this machine.
pub fn each<T: Sync, U: Send>(all: &[T], f: impl Fn(&T) -> U + Sync) -> Vec<U> {
    let (next, out) = (AtomicUsize::new(0), Mutex::new(vec![]));
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    std::thread::scope(|s| {
        for _ in 0..threads.min(all.len()) {
            s.spawn(|| {
                while let Some((n, x)) = {
                    let n = next.fetch_add(1, Ordering::Relaxed);
                    all.get(n).map(|x| (n, x))
                } {
                    let made = f(x);
                    let mut out = out.lock().unwrap_or_else(PoisonError::into_inner);
                    out.push((n, made));
                }
            });
        }
    });
    let mut out = out.into_inner().unwrap_or_else(PoisonError::into_inner);
    out.sort_by_key(|(n, _)| *n);
    out.into_iter().map(|(_, made)| made).collect()
}
