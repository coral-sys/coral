//! **Faults and inputs by an operator's formula.** An operator here has its formula, written once
//! over [`formula_context::FormulaContext`], and a line for what each of its ports holds. Nobody
//! lists what a wrong kernel does, and nobody has to write rows of numbers for it:
//! - **the faults** are the general ones ([`formula_context::Change`]) at each place of the
//!   formula: a neighbour's input, an index one further on, a term or a factor left out;
//! - **the rows** are found among drawn ones ([`search`]), by the judge and the table of tolerances
//!   that a kernel is held to.
//!
//! What no row can show is said by name with its reason ([`Formula::unseen`]), and a test holds
//! each of these names to it: every other fault is seen, and none of these is.
//!
//! **The formula is the only text of an operator here**: its exact value ([`evaluate_formula`]) and
//! how far a result moves ([`moved`]) come from it too. So a slip in it would be wrong everywhere
//! at once. An operator has one only if a case worked out by hand, in numbers, holds it (a test of
//! its family), and a walk of the model's graph against the authors' own numbers goes through it.
pub(crate) mod formula_context;
pub(crate) mod hyper;
pub(crate) mod number;
pub(crate) mod search;

use crate::inputs::{InputCase, PortNumbers, Set};
use crate::judge::ops::relation;
use crate::judge::relation::Relation;
use crate::judge::stored::Elem;
use crate::mistakes::{tensor, Items, Mistake};
use crate::oracle::family::{self, tensor_of};
use crate::oracle::{judge_node_by, node, one_tensor, Members, Op, Term, Value};
use formula_context::{Change, FormulaContext, Fault, Numbers};
use number::{Held, Moved};
use search::{Judged, Port, PortValues};
use coral_tcb::digest::sha256;
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock, PoisonError};

/// **An operator by its formula.**
#[derive(Clone, Copy, Debug)]
pub(crate) struct Formula {
    /// Its id.
    pub(crate) id: &'static str,
    /// The result of one item, from the words as sizes.
    pub(crate) value: fn(&FormulaContext<'_>, &[usize]) -> Vec<f64>,
    /// The same text over [`Held`]: the exact result, how far it may be off, and the sizes of its
    /// terms. A test holds the two to each other.
    pub(crate) exact: fn(&FormulaContext<'_, Held>, &[usize]) -> Vec<Held>,
    /// The same text over [`Moved`]: how far the result moves where the operands do.
    pub(crate) moves: fn(&FormulaContext<'_, Moved>, &[usize]) -> Vec<Moved>,
    /// What each port holds, from the words as sizes.
    pub(crate) ports: fn(&[usize]) -> Vec<Port>,
    /// Why the operator's line of tolerance does not hold for these sizes, if it does not.
    pub(crate) not_for: fn(&[usize]) -> Option<&'static str>,
    /// The faults that no input shows, each by its name, and why.
    pub(crate) unseen: &'static [(&'static str, &'static str)],
}

/// The formula of operator `id`, if it has one: it stands in the row of its family.
#[must_use]
pub(crate) fn of(id: &str) -> Option<&'static Formula> {
    family::operator(id).and_then(|row| row.formula)
}

/// The words as sizes; `None` for one that this host cannot count.
fn sizes(words: &[u64]) -> Option<Vec<usize>> {
    words.iter().map(|w| usize::try_from(*w).ok()).collect()
}

/// The most numbers that the operands of one item may have here.
const MOST: usize = 1 << 28;

/// A fault under its name, with the formula that it stands in.
type Named = BTreeMap<&'static str, (&'static Formula, Fault)>;

/// Every fault that somebody asked for so far. A [`Mistake`] is a name and a plain function, so
/// what a named fault does is looked up here.
static NAMED: OnceLock<Mutex<Named>> = OnceLock::new();
/// The mistakes of an operator with its words.
type Made = BTreeMap<(&'static str, Vec<u64>), &'static [Mistake]>;
/// Those that somebody asked for, made once.
static MADE: OnceLock<Mutex<Made>> = OnceLock::new();
/// The digests by operator and words ([`Formula::given`]), made once.
type Given = BTreeMap<(&'static str, Vec<u64>), &'static str>;
/// Those that somebody asked for.
static GIVEN: OnceLock<Mutex<Given>> = OnceLock::new();

/// The operands `args` as the ports of `formula` take them.
///
/// # Errors
/// Another number of operands, or another length of one, than the words give; a size of 0.
fn operands<'a>(
    formula: &Formula,
    w: &[usize],
    args: &[Members<'a>],
) -> Result<Vec<Term<'a>>, String> {
    let ports = (formula.ports)(w);
    if ports.len() != args.len() {
        return Err(format!(
            "{}: {} operands, the op reads {}",
            formula.id,
            args.len(),
            ports.len()
        ));
    }
    if ports.iter().any(|p| p.len == 0) {
        return Err(format!("{} {w:?}: a size of 0", formula.id));
    }
    ports
        .iter()
        .enumerate()
        .map(|(i, p)| tensor_of(args, i, p.len))
        .collect()
}

/// **The exact value of `formula`** at the operands `args`, each number of which may be off by its
/// bound: how far each result may be from the real one, and as [`Value::also`] the sizes of its
/// terms.
///
/// # Errors
/// Operands that do not fit.
pub(crate) fn evaluate_formula(
    formula: &Formula,
    w: &[usize],
    args: &[Members<'_>],
) -> Result<Value, String> {
    let terms = operands(formula, w, args)?;
    let numbers = Numbers {
        own: terms.iter().map(|t| t.values).collect(),
        next: vec![],
    };
    let bounds: Vec<&[f64]> = terms.iter().map(|t| t.bounds).collect();
    let all = (formula.exact)(&FormulaContext::within(&numbers, &bounds), w);
    let (values, bounds) = all.iter().map(|x| (x.value, x.bound())).unzip();
    Ok(Value {
        also: all.iter().map(|x| x.size).collect(),
        ..Value::of(values, bounds)
    })
}

/// **How far each result of `formula` moves** where the numbers of the operands `args` move by
/// `moved`, a list an operand and none for one that stays. The bounds of the operands themselves
/// are not asked.
///
/// # Errors
/// Operands that do not fit, or a list of moves that is not as long as its operand.
pub(crate) fn moved(
    formula: &Formula,
    w: &[usize],
    args: &[Members<'_>],
    moved: &[Option<&[f64]>],
) -> Result<Vec<f64>, String> {
    let terms = operands(formula, w, args)?;
    let fits = |(t, m): (&Term<'_>, &Option<&[f64]>)| m.is_none_or(|m| m.len() == t.values.len());
    if moved.len() != terms.len() || !terms.iter().zip(moved).all(fits) {
        return Err(format!(
            "{}: moves that are not those of its {} operands",
            formula.id,
            terms.len()
        ));
    }
    let numbers = Numbers {
        own: terms.iter().map(|t| t.values).collect(),
        next: vec![],
    };
    let by: Vec<&[f64]> = moved.iter().map(|m| m.unwrap_or_default()).collect();
    Ok((formula.moves)(&FormulaContext::within(&numbers, &by), w)
        .iter()
        .map(|x| x.by)
        .collect())
}

impl Formula {
    /// The words as sizes.
    ///
    /// # Errors
    /// Words that are not the operator's, or that ask for more numbers than a host holds.
    fn sized(&self, words: &[u64]) -> Result<Vec<usize>, String> {
        Op::from_attributes(self.id, words)?;
        let w = sizes(words).ok_or_else(|| format!("{}: words {words:?}", self.id))?;
        let all = (self.ports)(&w)
            .iter()
            .try_fold(0usize, |sum, p| sum.checked_add(p.len));
        match all.filter(|all| *all <= MOST) {
            Some(_) => Ok(w),
            None => Err(format!(
                "{} {words:?}: more than {MOST} numbers an item",
                self.id
            )),
        }
    }

    /// The faults of the formula at `words`, each with its name: the operator, the place and the
    /// change, in words with hyphens as a record holds them. `None` for words that are not the
    /// operator's.
    fn faults(&self, words: &[u64]) -> Option<Vec<(String, Fault)>> {
        let w = self.sized(words).ok()?;
        let short = self.id.rsplit('/').next().unwrap_or(self.id);
        let name = |f: &Fault| format!("{short}-{}-{}", f.what, f.change.name_suffix());
        Some(
            faults_of(&(self.ports)(&w), &|cx| (self.value)(cx, &w))
                .iter()
                .map(|f| (name(f), *f))
                .collect(),
        )
    }

    /// Whether `name` is one of [`Formula::unseen`].
    fn is_unseen(&self, name: &str) -> bool {
        self.unseen.iter().any(|(of, _)| *of == name)
    }

    /// **Every fault but the unseen**, at the words `words`, those behind the others that no
    /// contract is asked ([`Change::is_asked`]).
    #[must_use]
    pub(crate) fn mistakes(&'static self, words: &[u64]) -> &'static [Mistake] {
        let mut made = MADE
            .get_or_init(Mutex::default)
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(all) = made.get(&(self.id, words.to_vec())).copied() {
            return all;
        }
        let mut named = NAMED
            .get_or_init(Mutex::default)
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut faults = self.faults(words).unwrap_or_default();
        faults.sort_by_key(|(_, fault)| !fault.change.is_asked());
        let mut all = vec![];
        for (name, fault) in faults.into_iter().filter(|(name, _)| !self.is_unseen(name)) {
            let known = named.get_key_value(name.as_str()).map(|(known, _)| *known);
            let name: &'static str = known.unwrap_or_else(|| String::leak(name));
            named.insert(name, (self, fault));
            all.push(Mistake {
                name,
                wrong: by_its_name,
            });
        }
        let all: &'static [Mistake] = Vec::leak(all);
        made.insert((self.id, words.to_vec()), all);
        all
    }

    /// The names of those that a kernel has to refuse in a contract of at most `items` items: one
    /// that reads another item's numbers is none where there is no other.
    #[must_use]
    pub(crate) fn required(&'static self, words: &[u64], items: u64) -> Vec<&'static str> {
        let of = |name: &str| named(name).map(|(_, fault)| fault.change);
        let asked =
            |change: Change| change.is_asked() && (items > 1 || change != Change::Neighbour);
        self.mistakes(words)
            .iter()
            .map(|m| m.name)
            .filter(|name| of(name).is_some_and(asked))
            .collect()
    }

    /// **The operator's line in the text of a contract's rules**: each fault that is asked, at the
    /// small words `words`, those that are said to be unseen, and a digest of what the faults give
    /// on the rows found there ([`Formula::given`]). So another formula, another general fault,
    /// another meaning of one under the same name and other rows are another text, and a comment is
    /// not.
    #[must_use]
    pub(crate) fn line(&'static self, words: &[u64]) -> String {
        let asked: String = self
            .required(words, 2)
            .iter()
            .map(|name| format!(" {name}"))
            .collect();
        let unseen: String = self
            .unseen
            .iter()
            .map(|(name, why)| format!("; not seen: {name} ({why})"))
            .collect();
        format!("{}:{asked}{unseen}; by {}\n", self.id, self.given(words))
    }

    /// The first 16 digits of the SHA-256 of the rows found at `words`, and of what each fault
    /// gives there, all rounded to 32 bits.
    fn given(&'static self, words: &[u64]) -> &'static str {
        let key = (self.id, words.to_vec());
        let mut given = GIVEN
            .get_or_init(Mutex::default)
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(known) = given.get(&key).copied() {
            return known;
        }
        let mut bytes = vec![];
        let mut put = |x: &[f64]| bytes.extend(x.iter().flat_map(|x| (*x as f32).to_le_bytes()));
        if let (Ok(found), Some(w), Ok((op, _))) = (
            self.found(words),
            sizes(words),
            Op::from_attributes(self.id, words),
        ) {
            for row in &found.rows {
                row.own
                    .iter()
                    .chain(row.next.iter().flatten())
                    .for_each(|x| put(x));
                let numbers = row.numbers();
                let of_row =
                    |fault: &Fault| row.next.is_some() || fault.change != Change::Neighbour;
                for (_, fault) in found
                    .names
                    .iter()
                    .filter_map(|name| named(name))
                    .filter(|(_, f)| of_row(f))
                {
                    put(&FormulaContext::wrong(
                        &numbers,
                        fault,
                        row_of(&op),
                        &|cx| (self.value)(cx, &w),
                    ));
                }
            }
        }
        let hex: String = sha256(&bytes)
            .iter()
            .take(8)
            .map(|b| format!("{b:02x}"))
            .collect();
        let hex: &'static str = String::leak(hex);
        given.insert(key, hex);
        hex
    }

    /// **Rows in which each of the mistakes shows**, found by [`search::search`].
    ///
    /// # Errors
    /// Words that are not the operator's or that its line is not for, or a mistake that no row
    /// shows at these words.
    pub(crate) fn sets(&'static self, words: &[u64]) -> Result<Vec<Set>, String> {
        Op::from_attributes(self.id, words)?;
        if let Some(why) = sizes(words).and_then(|w| (self.not_for)(&w)) {
            return Err(format!("{} {words:?}: {why}", self.id));
        }
        let found = self.found(words)?;
        if !found.unseen.is_empty() {
            return Err(format!(
                "{} {words:?}: no row was found for {}",
                self.id,
                found.unseen.join(", ")
            ));
        }
        if !found.missing.is_empty() {
            return Err(format!(
                "{} {words:?}: no row was found that is {}",
                self.id,
                found.missing.join(", ")
            ));
        }
        let of = |x: Vec<PortValues>| x.into_iter().map(|x| PortNumbers::Of(x.0)).collect();
        let rows = |row: search::Row| {
            let shows: Vec<&'static str> = row.shows.iter().map(|i| found.names[*i]).collect();
            let beside = row
                .next
                .map(|next| InputCase::one(format!("{}-beside", row.name), &[], of(next)));
            std::iter::once(InputCase::one(row.name, Vec::leak(shows), of(row.own))).chain(beside)
        };
        Ok(vec![Set::of(
            found.rows.into_iter().flat_map(rows).collect(),
        )])
    }

    /// What the search finds for the mistakes at `words`.
    fn found(&'static self, words: &[u64]) -> Result<Found, String> {
        let w = self.sized(words)?;
        let (op, format) = Op::from_attributes(self.id, words)?;
        let out = format.ok_or_else(|| format!("{}: a result without a format", self.id))?;
        let judge = OfOperator {
            rel: relation(&op, out)?,
            op,
            out,
        };
        let names: Vec<&'static str> = self.mistakes(words).iter().map(|m| m.name).collect();
        let faults: Vec<Fault> = names
            .iter()
            .filter_map(|name| named(name))
            .map(|(_, fault)| fault)
            .collect();
        let (rows, unseen, missing) = search::search(
            &(self.ports)(&w),
            &faults,
            &|cx| (self.value)(cx, &w),
            &judge,
        );
        Ok(Found {
            rows,
            unseen: unseen.into_iter().map(|i| names[i]).collect(),
            names,
            missing,
        })
    }
}

/// The faults of the formula `value` over `ports`. A port of 16 bits is right as it is read in 16.
fn faults_of(ports: &[Port], value: &dyn Fn(&FormulaContext<'_>) -> Vec<f64>) -> Vec<Fault> {
    let zeros: Vec<PortValues> = ports.iter().map(|p| PortValues(vec![0.0; p.len])).collect();
    let all = FormulaContext::faults(
        &Numbers {
            own: zeros.iter().map(|x| &x[..]).collect(),
            next: vec![],
        },
        value,
    );
    let is_one = |f: &Fault| {
        f.change != Change::In16Bits || f.port.is_none_or(|p| ports[p].elem == Elem::F32)
    };
    all.into_iter().filter(is_one).collect()
}

/// The judge that a kernel of one operator is held to.
struct OfOperator {
    op: Op,
    out: Elem,
    rel: Relation,
}

impl Judged for OfOperator {
    fn value(&self, own: &[PortValues]) -> Option<Value> {
        node(
            &self.op,
            &own.iter()
                .map(|x| one_tensor(x))
                .collect::<Vec<Members<'_>>>(),
        )
        .ok()
    }

    fn row(&self) -> usize {
        row_of(&self.op)
    }

    fn refuses(&self, own: &[PortValues], value: &Value, got: &[f64]) -> bool {
        let bytes: Vec<u8> = got.iter().flat_map(|x| self.out.encode(*x)).collect();
        let inputs: Vec<[&[f64]; 1]> = own.iter().map(|x| [&x[..]]).collect();
        let inputs: Vec<&[&[f64]]> = inputs.iter().map(|x| &x[..]).collect();
        judge_node_by(self.rel, &self.op, self.out, &bytes, value, &inputs, None)
            .refusal
            .is_some()
    }
}

/// What a search gave: the rows, and the names of all mistakes and of those that no row shows.
struct Found {
    rows: Vec<search::Row>,
    names: Vec<&'static str>,
    unseen: Vec<&'static str>,
    /// The kinds of rows that were not found.
    missing: Vec<String>,
}

/// The numbers of a row of the operator's result.
fn row_of(op: &Op) -> usize {
    usize::try_from(op.row_len()).unwrap_or(usize::MAX)
}

/// The formula and the fault called `name`.
fn named(name: &str) -> Option<(&'static Formula, Fault)> {
    NAMED
        .get()?
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(name)
        .copied()
}

/// What stands in a [`Mistake`] whose fault is known by its name: called by itself it shows
/// nothing, so whoever forgets [`Mistake::gives`] gets no refusal.
fn by_its_name(_: &[u64], _: &Items<'_>) -> Result<Vec<f64>, String> {
    Err("a fault of a formula: ask `Mistake::gives`".into())
}

/// The one tensor of each operand.
fn tensors<'a>(of: &[Members<'a>]) -> Result<Vec<&'a [f64]>, String> {
    (0..of.len()).map(|i| tensor(of, i)).collect()
}

/// The wrong result of the fault called `name` at one item; `None` where no formula has it.
pub(crate) fn wrong(
    name: &str,
    words: &[u64],
    items: &Items<'_>,
) -> Option<Result<Vec<f64>, String>> {
    let (formula, fault) = named(name)?;
    let gives = || {
        let next = if fault.change == Change::Neighbour {
            tensors(items.next()?)?
        } else {
            vec![]
        };
        let w = sizes(words).ok_or("a word that is no size")?;
        if !formula.mistakes(words).iter().any(|m| m.name == name) {
            return Err(format!("{name} is no fault of {} {words:?}", formula.id));
        }
        let own = tensors(items.own())?;
        let fit = |of: &[&[f64]]| {
            (formula.ports)(&w)
                .iter()
                .map(|p| p.len)
                .eq(of.iter().map(|x| x.len()))
        };
        if !fit(&own) || (fault.change == Change::Neighbour && !fit(&next)) {
            return Err(format!(
                "{name}: operands that are not those of {} {words:?}",
                formula.id
            ));
        }
        let row = row_of(&Op::from_attributes(formula.id, words)?.0);
        Ok(FormulaContext::wrong(
            &Numbers { own, next },
            fault,
            row,
            &|cx| (formula.value)(cx, &w),
        ))
    };
    Some(gives())
}

/// A port of the model's own numbers, whose size the result goes with.
const fn number(elem: Elem, len: usize, run: usize) -> Port {
    Port {
        elem,
        len,
        run,
        sized: true,
    }
}

/// A port of numbers that those are multiplied by.
const fn weight(elem: Elem, len: usize, run: usize) -> Port {
    Port {
        elem,
        len,
        run,
        sized: false,
    }
}

#[cfg(test)]
mod hyper_tests;
#[cfg(test)]
mod tests;
