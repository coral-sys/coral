//! **Does one row's data reach another row's result?** A unit of a real step is run alone. Some
//! items are watched, and every live byte that no watched item reads by the contract is changed;
//! then each output of the watched items has to keep its bits. No right answer is worked out and no
//! tolerance is given.
//!
//! What a watched item reads is never changed: a page that two requests share, the rows before it
//! in its own request, a weight. An item that goes on from the one before it reads what that one
//! read, back to the first of its run. Another item's word, whatever it goes by it for, becomes one
//! that some item of the step has in the same place. An index word whose place no other item has,
//! as a page of the longest request after the last one of all others, becomes another word of the
//! same table. Where a fact at the entry refuses that, as one by which no two rows go by one word,
//! a word that no item has there is tried once ([`Check::words_of_nobody`]). Whether that may be is
//! asked and not guessed ([`Unit::takes`], [`Unit::keeps`]): each fact at the entry has to hold,
//! since a launch may form an address from the words, but for one that ties them to a table which
//! no launch went by, as another request's rows to its length; each item has to give what it gave,
//! or a launch would write where nobody puts it back; and each watched one has to go by the bytes
//! that it went by. Tables are added one after the other, each asked together with those before it,
//! so no mix runs that nobody asked about.
//!
//! **Nothing is passed over in silence** ([`Check::asked`]). Of each run it is written down which
//! bytes were changed, and the verdict comes from that record alone ([`Items::account`]). A word is
//! asked when beside every item that does not go by it some run changed it; a place is told as
//! asked, with its entries, when each word there is. Every other place is told as not asked, with
//! the reason: one value in the whole step, a fact, a byte that would move, or items that share a
//! word, of which each run watches one. What several rows of one request go by is held against
//! other requests alone: that a row takes nothing of a later one of its own request is the values
//! check's to see. What the unit reads and no item was found to go by has lines of its own.
//!
//! Numbers, whole numbers of a cell, words that place bytes, and words that say whether a point is
//! there, such as another request's length, are changed in runs of their own. After a changed page
//! word nobody looks at the numbers or the picks of the old page, and a request that is shorter in
//! a run does not read its last pages there: what was changed in the same run would be told as
//! asked while no launch looked at it.
//!
//! **The entries of a table that no item goes by** ([`Check::idle`]), such as those after a
//! request's last page, are changed in a run of their own: each becomes a word of an item that is
//! not watched, and what that one reads is no number in the same run. A kernel that follows such an
//! entry finds another request's rows, and no small weight hides them; one that drops what is no
//! number, as a maximum may, is not seen by it. Where a table leads to whole numbers these stay as
//! they are, and such a kernel shows only if the two places differ. **Rows that go on from one
//! another**, as those of a request in a layer that keeps a state, are watched a whole chain at a
//! time too: what a chain starts from is read by each of its rows, so it becomes another's only in
//! a run that watches none of them.
//!
//! **A gated delta rule multiplies the rows of a block at once, zeros included**: 0 times a number
//! that is not finite is not finite, and no kernel is wrong for it. A block has rows of one request
//! alone. So where a later row of its own block holds such numbers, an item's result is the same or
//! not finite ([`Items::until`]). Beside finite numbers it keeps its bits, and beside another
//! request's numbers too, whatever they are: whole requests are watched for that. An item that
//! stores a state is held to its bits beside all: no number after a kept state may have reached it.
//!
//! What the launches may read and no port names, as the rows after the step's own, and what lies
//! beside the tables in one upload becomes junk while every item is watched: other requests'
//! numbers may stand there from an earlier step.
//!
//! **An attention may read the rows after its own, of the same request, and multiply them by 0**: a
//! kernel computes the rows of a block at once. A number there that is not finite makes the result
//! not finite, and no kernel is wrong for it. So the rows of an attention are watched a whole
//! request at a time, with the rule above. Then they are watched by themselves: beside other finite
//! numbers a row keeps its bits, and beside numbers that are not finite each number of its result
//! is the same or not finite.
//!
//! Each run starts with junk in every byte that the unit may write and that is no input, and with
//! other junk where bytes were changed: after the step the right results stand there, and one that
//! a launch leaves out would look right.
//!
//! The control moves a pointer to the rows by one row, on the real kernel, so that each row reads
//! the next one: with it the check has to see a difference. Where no pointer can be moved, each row
//! gets the next one's whole numbers, tokens and index words, which is what a kernel finds that
//! reads them a row too far. Where every row keeps its right result with them, as rows do that all
//! take their likeliest word, the fault is told as idle, and another run of the contract has to
//! catch it. Where it has no such words either, as a sum over two GPUs, the fault is laid into the
//! result by hand: after a right run beside changed bytes one watched row gets the result of a row
//! that is not watched, and the comparison has to name it. That shows that the check sees, and not
//! that a launch of this unit can do such a thing; it is told by a name of its own.
//!
//! It does not show a fault that no byte written here wakes, nor a kernel that reads the wrong
//! bytes of its own item.
//!
//! The deciding part is here, over any [`Unit`]: `neighbours.rs` gives it one of a real step,
//! tests/engine_neighbours.rs one on host memory.
use super::engine::own::Ran;
use super::engine::ranges::{
    both, bytes, cut_alike, joined, joined_strips, lies, without, Lies, Span, Strip,
};
use super::fills::{filled, same_or_not_finite, watches, what_became, Fill, Stored};
use super::qualify::decide::{Answer, Found};
use coral_oracle::questions::{
    idle_entries, index_word_questions, IndexWordUse, IndexWords, LAID_RESULT, NAMELESS, NOBODYS,
    OTHERS_SCHEDULE,
};
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::time::Instant;

type R<T> = Result<T, String>;

/// Whether the second words may stand where they say beside the first, which may stand there by
/// themselves, or why not, as [`Unit::takes`] says it.
type Takes<'a> = &'a dyn Fn(&[Piece], &[Piece]) -> R<Result<(), &'static str>>;

/// Bytes with their place.
pub type Piece = (Span, Vec<u8>);

/// **One unit at one setting, as the check needs it.**
pub trait Unit {
    fn put(&mut self, x: &[Piece]) -> R<()>;
    /// The bytes of `x`, a piece for each in its order.
    fn get(&mut self, x: &[Span]) -> R<Vec<Piece>>;
    /// Every byte of `x` becomes `byte`. One that has a GPU does it without a copy of its own for
    /// each.
    ///
    /// # Errors
    /// As [`Unit::put`].
    fn fill(&mut self, x: &[Span], byte: u8) -> R<()> {
        let of = |x: &Span| (*x, vec![byte; to_usize(x.bytes)]);
        self.put(&x.iter().map(of).collect::<Vec<_>>())
    }
    /// All that a run of it may write, joined: what else stands there a run leaves as it is. `None`
    /// where nobody says.
    fn writes(&self) -> Option<Vec<Span>> {
        None
    }
    /// Runs it from the bytes that stand there; with `moved` a pointer to its rows is moved by one
    /// of them, that of the launch which [`Unit::plant_in`] named last.
    fn run(&mut self, moved: bool) -> R<Ran>;
    /// Whether it has such a pointer.
    fn moves(&self) -> bool;
    /// How many rows on the pointer goes that is moved now: 1, or -1 where there is no room behind
    /// the rows. A row that then reads out of the step is no witness of the fault; with 0 each row
    /// is one.
    fn moved_by(&self) -> isize {
        1
    }
    /// Its launches that have one. The check moves that of each by itself: the rows of a step may
    /// go to several of them.
    fn launches(&self) -> Vec<usize> {
        if self.moves() {
            vec![0]
        } else {
            vec![]
        }
    }
    /// From here on it is the pointer of launch `launch`, one of [`Unit::launches`], that is moved.
    fn plant_in(&mut self, _launch: usize) {}
    /// Whether it may run with these words where they say; with `moved` through the moved pointer,
    /// which finds other ones of them if it is a table's. Else why not: [`FACT`] where an entry
    /// fact does not hold, and in words of its own what is no fact, so that nobody reads it as one.
    fn takes(&self, words: &[Piece], moved: bool) -> R<Result<(), &'static str>>;
    /// Something that the log has to say of the way that the check takes.
    fn note(&self, _text: &str) {}
    /// That the check worked since `start` on what a run may change, or on the account of what was:
    /// for the times of a log.
    fn worked_since(&self, _start: Instant) {}
    /// Whether every fact at the entry holds with these words where they say, as [`Unit::takes`]
    /// asks first, before it works out what the unit reads then. A no is one of [`FACT`]; a yes
    /// says nothing of the rest.
    fn facts(&self, words: &[Piece]) -> R<bool> {
        Ok(self.takes(words, false)? != Err(FACT))
    }
    /// [`Unit::facts`] of `taken` with `more` behind it, where they hold with `taken`. A table that
    /// the facts refuse in part is halved tens of thousands of times, and one that keeps what it
    /// knows of `taken` has `more` alone to ask.
    ///
    /// # Errors
    /// As [`Unit::facts`].
    fn facts_with(&self, taken: &[Piece], more: &[Piece]) -> R<bool> {
        self.facts(&[taken, more].concat())
    }
    /// Whether with these words every item gives what it gave, and those of `reading` go by the
    /// bytes that they went by. Else why not: [`MOVES`] or [`NO_ITEMS`].
    ///
    /// # Errors
    /// The reason why the words stay as they are.
    fn keeps(&self, words: &[Piece], reading: &[bool]) -> Result<(), &'static str>;
}

fn to_usize(x: u64) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

/// The bytes at `at`, which were `was`, once `pieces` are written: what a pointer that is moved
/// there reads.
pub fn laid(at: &Span, was: &[u8], pieces: &[Piece]) -> Vec<u8> {
    let mut out = was.to_vec();
    for (x, b) in pieces.iter().filter(|p| p.0.gpu == at.gpu) {
        let (from, to) = (x.at.max(at.at), x.end().min(at.end()));
        if from < to {
            out[to_usize(from - at.at)..to_usize(to - at.at)]
                .copy_from_slice(&b[to_usize(from - x.at)..to_usize(to - x.at)]);
        }
    }
    out
}

const FILLS: [Fill; 3] = [Fill::Nan, Fill::Infinite, Fill::Other];

/// Where in its contract a word stands: what an item goes by it for, and which one of the item's
/// there. So a setting of a row becomes the same setting of another, and no other one.
pub type Place = (IndexWords, usize);

/// What the items of a unit read and give.
#[derive(Clone, Debug, Default)]
pub struct Items {
    /// By item: the bytes of its inputs that not every item reads.
    pub reads: Vec<Vec<Strip>>,
    /// By item: the bytes of its outputs, and how their numbers are stored.
    pub gives: Vec<Vec<(Span, Option<Stored>)>>,
    /// By item its request, where the rows of one are computed together.
    pub request: Option<Vec<usize>>,
    /// Whether an item goes on from the one before it.
    pub on: Vec<bool>,
    /// By item the first one after it that can no more spoil its result by a number that is not
    /// finite: where a block of a chain is multiplied at once, the end of its block. None of them
    /// can where the list is empty, or has the item after it.
    pub until: Vec<usize>,
    /// The bytes that may be changed, by how their numbers are stored.
    pub numbers: BTreeMap<Stored, Vec<Span>>,
    /// By item: its whole numbers and the index words that it goes by, each with its place; one
    /// that serves two inputs has two.
    pub words: Vec<Vec<(Span, Place)>>,
    /// Of these the ones in buffers that say whether or where an item has something: none of them
    /// is given to the next row as a fault.
    pub placing: Vec<Span>,
    /// What every item reads, and the weights.
    pub of_all: Vec<Span>,
    /// The bytes that are left alone though not every item reads them, by codec: whole numbers that
    /// an earlier unit made, of which the facts cannot be asked here.
    pub left: BTreeMap<String, Vec<Span>>,
    /// The entries that no item goes by, of each table that some item goes by.
    pub idle: Vec<Idle>,
    /// What the launches may read and no port names, and what the step uploaded beside the unit's
    /// tables, each with a byte that may stand there in the first run of its own and one for the
    /// second.
    pub nameless: Vec<(Span, [u8; 2])>,
    /// The words that an earlier unit made for the launches and that no item goes by, as far as
    /// anybody can say. Whether a row follows another one's is asked by the values, under schedules
    /// laid by hand.
    pub schedule: Vec<Span>,
    /// Of each table that the step uploads, what is left: no item goes by it, and it is no entry.
    pub beside: Vec<Beside>,
}

/// Bytes of one uploaded table that no item goes by and that are no entry of a known form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Beside {
    /// The bytes, joined, each piece a multiple of 4.
    pub entries: Vec<Span>,
    /// The items' words in that table, joined.
    pub live: Vec<Span>,
}

/// An entry that stays, and why.
type Left = (Span, &'static str);
/// A reason, and all the entries of a table that stay for it.
type ByReason = (&'static str, Vec<Span>);

/// Of one run the items that it watches, and which of them may have a result that is not finite
/// where the others' numbers are not.
struct Watch {
    items: Vec<bool>,
    /// All of them: rows of an attention, which multiply other rows of their request by 0.
    zeroed: bool,
    /// Those with an item up to their [`Items::until`] that the run changes.
    spoiled: Vec<bool>,
}

impl Watch {
    /// The items whose result may be not finite in a run that fills the others' numbers with
    /// `fill`.
    fn or_not_finite(&self, fill: Fill) -> Vec<bool> {
        self.spoiled
            .iter()
            .map(|s| fill != Fill::Other && (self.zeroed || *s))
            .collect()
    }
}

/// Of one table the entries that no item goes by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Idle {
    /// What the first item that goes by the table goes by it for.
    pub name: IndexWords,
    /// The bytes of an entry.
    pub width: u64,
    /// The entries, joined.
    pub entries: Vec<Span>,
    /// By item: the entries that it goes by.
    pub of: Vec<Vec<Span>>,
}

impl Items {
    /// **The runs**, each by the items that it watches. Where items go on from one another a whole
    /// chain of them is watched as one item is, ahead of the items by themselves: by their numbers
    /// alone each run watches some item of a long chain, and what the chain starts from would never
    /// be another's.
    fn watched(&self) -> Vec<Watch> {
        let n = self.gives.len();
        let of = |(items, zeroed): (Vec<bool>, bool)| Watch {
            spoiled: self.spoiled(&items),
            items,
            zeroed,
        };
        let Some(request) = &self.request else {
            let chains = watches(self.chains().last().map_or(0, |c| c + 1));
            let whole = chains
                .into_iter()
                .map(|w| self.chains().iter().map(|c| w[*c]).collect());
            let whole = whole.filter(|_| self.on.contains(&true));
            return whole.chain(watches(n)).map(|w| of((w, false))).collect();
        };
        let requests = request.iter().max().map_or(0, |r| r + 1);
        let whole = watches(requests)
            .into_iter()
            .map(|w| (request.iter().map(|r| w[*r]).collect(), false));
        let single = if self.several() { watches(n) } else { vec![] };
        whole
            .chain(single.into_iter().map(|w| (w, true)))
            .map(of)
            .collect()
    }

    /// The items of `watched` that have one after them, up to their [`Items::until`], which a run
    /// beside them changes.
    fn spoiled(&self, watched: &[bool]) -> Vec<bool> {
        let reading = self.reading(watched);
        let until = |i: usize| self.until.get(i).copied().unwrap_or(0);
        (0..watched.len())
            .map(|i| watched[i] && (i + 1..until(i)).any(|j| !reading[j]))
            .collect()
    }

    /// By item the number of its chain: an item that does not go on from the one before it begins
    /// the next.
    fn chains(&self) -> Vec<usize> {
        let mut chain = 0;
        let of = |(i, on): (usize, &bool)| {
            chain += usize::from(i > 0 && !on);
            chain
        };
        self.on.iter().enumerate().map(of).collect()
    }

    /// Whether some request has more than one row in the step.
    fn several(&self) -> bool {
        self.request
            .as_ref()
            .is_some_and(|r| r.iter().collect::<BTreeSet<_>>().len() < r.len())
    }

    /// The items whose bytes stay as they are while those of `watched` are watched: these, and what
    /// each goes on from.
    fn reading(&self, watched: &[bool]) -> Vec<bool> {
        let mut reading = watched.to_vec();
        for i in (1..reading.len()).rev() {
            reading[i - 1] |= reading[i] && self.on[i];
        }
        reading
    }

    /// **What the runs `runs` changed beside every item that does not read it**, by the record
    /// alone: of each run the watched items, and the bytes that were others, joined.
    ///
    /// # Errors
    /// As [`joined_strips`].
    fn account(&self, runs: &[(Vec<bool>, Vec<Span>)]) -> R<Account> {
        let whose = |i: usize| self.request.as_ref().map_or(i, |r| r[i]);
        // An item reads what each one from here on to itself does.
        let mut from: Vec<usize> = (0..self.gives.len()).collect();
        for i in (1..from.len()).filter(|i| self.on[*i]) {
            from[i] = from[i - 1];
        }
        let chains = self.chains();
        let mut known = BTreeMap::<(Vec<usize>, Vec<usize>), Verdict>::new();
        let mut verdict = |x: &Span, by: &Vec<usize>| {
            let changed: Vec<usize> = (0..runs.len()).filter(|r| within(x, &runs[*r].1)).collect();
            *known
                .entry((by.clone(), changed))
                .or_insert_with_key(|(by, changed)| {
                    // What one row alone goes by is no other row's, of its own request either.
                    let theirs: BTreeSet<usize> = by
                        .iter()
                        .filter(|_| by.len() > 1)
                        .map(|i| whose(*i))
                        .collect();
                    let reads = |j: &usize| {
                        // The first of them that is not before the item's own first.
                        let next = by.partition_point(|i| *i < from[*j]);
                        theirs.contains(&whose(*j)) || by.get(next).is_some_and(|i| i <= j)
                    };
                    let others: Vec<usize> = (0..from.len()).filter(|j| !reads(j)).collect();
                    // Those beside which no run changed it.
                    let beside: Vec<&usize> = others
                        .iter()
                        .filter(|j| !changed.iter().any(|r| runs[*r].0[**j]))
                        .collect();
                    match beside.first() {
                        _ if others.is_empty() => Verdict::Everyones,
                        None => Verdict::Asked,
                        Some(_)
                            if beside
                                .iter()
                                .all(|j| by.iter().any(|i| chains[*i] == chains[**j])) =>
                        {
                            Verdict::NotInItsChain
                        }
                        Some(_) => Verdict::Not,
                    }
                })
        };
        let of_all = joined(self.of_all.clone());
        let numbers = joined(self.numbers.values().flatten().copied().collect());
        let mut words = BTreeMap::<Span, (BTreeSet<Place>, Vec<usize>)>::new();
        for (i, (x, place)) in self
            .words
            .iter()
            .enumerate()
            .flat_map(|(i, w)| w.iter().map(move |x| (i, x)))
        {
            let of = words.entry(*x).or_default();
            of.0.insert(*place);
            of.1.push(i);
        }
        let mut reads = BTreeMap::<Strip, Vec<usize>>::new();
        let all: Vec<(usize, Strip)> = self
            .reads
            .iter()
            .enumerate()
            .flat_map(|(i, r)| r.iter().map(move |x| (i, *x)))
            .collect();
        for (i, x) in cut_alike(&all) {
            reads.entry(x).or_default().push(i);
        }
        // What is said of a strip is said of each of its pieces, but for one that some set cuts:
        // its pieces are told apart.
        let sets: Vec<&[Span]> = runs
            .iter()
            .map(|r| &r.1[..])
            .chain([&numbers[..], &of_all])
            .collect();
        let alike = |s: &Strip| {
            let one = |x: &Span, set: &[Span]| lies(x, set) == Lies::Inside;
            let cut = |set: &&[Span]| s.each().any(|x| one(&x, set) != one(&s.first, set));
            !sets
                .iter()
                .any(|set| lies(&s.whole(), set) == Lies::Across && cut(set))
        };
        let (kept, cut): (Vec<_>, Vec<_>) =
            reads.into_iter().partition(|x| x.0.n < 2 || alike(&x.0));
        let mut reads: BTreeMap<Strip, Vec<usize>> = kept.into_iter().collect();
        for (s, by) in cut {
            s.each()
                .for_each(|x| reads.entry(x.into()).or_default().extend(&by));
        }
        reads.retain(|x, _| within(&x.first, &numbers));
        reads.values_mut().for_each(|x| x.sort_unstable());
        words
            .values_mut()
            .map(|w| &mut w.1)
            .chain(reads.values_mut())
            .for_each(Vec::dedup);
        let mut out = Account {
            seen: words.keys().copied().collect(),
            ..Account::default()
        };
        out.seen.extend(joined_strips(reads.keys().copied())?);
        for (x, (places, by)) in words.into_iter().filter(|w| !within(&w.0, &of_all)) {
            match verdict(&x, &by) {
                Verdict::Everyones => {}
                Verdict::Asked => out.asked.extend(places),
                Verdict::Not | Verdict::NotInItsChain => _ = out.not.insert(x, places),
            }
        }
        let (mut not, mut later) = (vec![], vec![]);
        for (x, by) in reads.into_iter().filter(|x| !within(&x.0.first, &of_all)) {
            match verdict(&x.first, &by) {
                Verdict::Not => not.push(x),
                Verdict::NotInItsChain => later.push(x),
                Verdict::Everyones | Verdict::Asked => {}
            }
        }
        (out.numbers, out.later) = (joined_strips(not)?, joined_strips(later)?);
        Ok(out)
    }

    /// The numbers that may be changed while the items of `watched` are, and the words, table by
    /// table. Each word becomes the next larger one that an item has in its place, and the largest
    /// the next smaller; `before` holds them. Where its place has a single value in the whole step,
    /// an index word becomes the next one of its table in the same way: all of a table's are read
    /// by one rule, while the numbers of a cell may be settings that differ in kind. A word that is
    /// the only one of these too has no other to become.
    fn others(&self, watched: &[bool], before: &[Piece]) -> R<Offered> {
        let reading = self.reading(watched);
        let of = |mine: bool| {
            self.words
                .iter()
                .zip(&reading)
                .filter(move |x| *x.1 == mine)
                .flat_map(|x| x.0)
        };
        let theirs = self
            .reads
            .iter()
            .zip(&reading)
            .filter(|x| *x.1)
            .flat_map(|x| x.0)
            .copied();
        let kept = of(true).map(|x| x.0).chain(self.of_all.iter().copied());
        let kept = joined(joined_strips(theirs)?.into_iter().chain(kept).collect());
        // Bytes that are a word's too change as a word alone, when the facts were asked. Of a
        // number that such a byte or a kept one cuts nothing is changed, and the account tells it.
        let words = self.words.iter().flatten().map(|x| x.0);
        let not = joined(kept.iter().copied().chain(words).collect());
        let whole = |x: &Span, all: &[Span], width: u64| {
            let from = all[..all.partition_point(|y| (y.gpu, y.at) <= (x.gpu, x.at))].last();
            from.is_some_and(|y| (x.at - y.at).is_multiple_of(width))
                && x.bytes.is_multiple_of(width)
        };
        let numbers = self.numbers.iter().flat_map(|(stored, all)| {
            let width = stored.width() as u64;
            without(all, &not)
                .into_iter()
                .filter(move |x| whole(x, all, width))
                .map(|x| (*stored, x))
        });
        let mut words = BTreeMap::<Span, BTreeSet<Place>>::new();
        for (x, place) in of(false).filter(|x| without(&[x.0], &kept) == [x.0]) {
            words.entry(*x).or_default().insert(*place);
        }
        let mut all = BTreeMap::<Place, BTreeSet<&[u8]>>::new();
        let mut tables = BTreeMap::<IndexWords, BTreeSet<&[u8]>>::new();
        for (x, place) in self.words.iter().flatten() {
            all.entry(*place).or_default().insert(part(before, x)?);
            if place.0.kind == IndexWordUse::Index {
                tables.entry(place.0).or_default().insert(part(before, x)?);
            }
        }
        let beside = |all: Option<&BTreeSet<&[u8]>>, old: &[u8]| Some(next_of(all?, old)?.to_vec());
        let mut out = Offered {
            numbers: numbers.collect(),
            ..Offered::default()
        };
        for (x, places) in words {
            let old = part(before, &x)?;
            let own = places.iter().find_map(|p| beside(all.get(p), old));
            let lent = own.is_none();
            let new = own.or_else(|| places.iter().find_map(|p| beside(tables.get(&p.0), old)));
            let Some(first) = places.first().map(|p| p.0) else {
                continue;
            };
            let last = places.iter().map(|p| p.0.kind).max().unwrap_or(first.kind);
            let to = if new.is_some() {
                out.tables.entry((last, lent, first)).or_default()
            } else {
                &mut out.alike
            };
            to.push((x, new.unwrap_or_default()));
        }
        Ok(out)
    }
}

/// **The word that `old` becomes**: of `all` the next larger number, and where it is the largest
/// the next smaller one. A card has a number with its lowest byte first, so by the bytes as they
/// stand a request of 131,072 rows would be the shortest of a step, and one of 131,064 the longest.
#[must_use]
pub fn next_of<'a>(all: &BTreeSet<&'a [u8]>, old: &[u8]) -> Option<&'a [u8]> {
    let by = |a: &[u8], b: &[u8]| a.iter().rev().cmp(b.iter().rev());
    let larger = all
        .iter()
        .filter(|x| by(x, old).is_gt())
        .min_by(|a, b| by(a, b));
    larger
        .or_else(|| {
            all.iter()
                .filter(|x| by(x, old).is_lt())
                .max_by(|a, b| by(a, b))
        })
        .copied()
}

/// What the record says of a word or a number.
#[derive(Clone, Copy)]
enum Verdict {
    /// There is no item that does not read it.
    Everyones,
    /// Beside each such item it was changed in some run.
    Asked,
    /// Only beside earlier items of a chain that goes on to one that reads it no run changed it.
    NotInItsChain,
    Not,
}

/// See [`Items::account`].
#[derive(Default)]
struct Account {
    /// The places of the words that were asked.
    asked: BTreeSet<Place>,
    /// The words that were not, with their places.
    not: BTreeMap<Span, BTreeSet<Place>>,
    /// The numbers that were not.
    numbers: Vec<Span>,
    /// Those that were beside every other chain's items, and not beside each earlier one of their
    /// own.
    later: Vec<Span>,
    /// Every word and number that some item goes by.
    seen: Vec<Span>,
}

/// What a run could change, before anybody asked whether it may: words with what each becomes.
#[derive(Default)]
struct Offered {
    numbers: Vec<(Stored, Span)>,
    /// By the last of what items go by them for, and whether they become another word of their
    /// table, since no item has another in the same place; then by their table.
    tables: BTreeMap<(IndexWordUse, bool, IndexWords), Vec<Piece>>,
    /// The words that nothing can become.
    alike: Vec<Piece>,
}

/// The question that this check leaves to the one of the values.
const LATER_IN_A_CHAIN: &str =
    "numbers of a row that others go on from, and beside an earlier row of the same chain no run changed these";
const OWN_ROWS: &str = "whether a row of a request takes what only others of it do";

/// Why words stay as they are.
const ALIKE: &str =
    "some have one value in the whole step, so none of another item could stand there";
pub const FACT: &str = "a changed one breaks a fact at the entry";
/// What is said of a word that was asked by the second try.
const FREE: &str = "a fact refuses another item's word, so one that no item has stood there";
/// Not that a fact breaks: the bytes that the unit goes by are not known then, as where a walk
/// through a view is too long.
pub const NOT_KNOWN: &str =
    "with a changed one it cannot be worked out which bytes the unit goes by";
/// Nor this.
pub const OTHER_TABLE: &str =
    "with a changed one a launch is given a table that it is not given by the step's own words";
/// Why an entry that no item goes by stays: beside some watched item no one had another word than
/// what stands there, or there was no other item at all.
const NO_OTHER: &str = "no item beside the watched ones had another word for it";
const NOBODY_ELSE: &str = "the step has one request alone";
/// One that may be another by itself, and not beside the others that a run changes.
const FACT_BESIDE: &str =
    "a changed one breaks a fact at the entry beside the others that were changed";
pub const MOVES: &str = "a changed one moves what an item gives or a watched one reads";
/// See [`MOVES`].
pub const NO_ITEMS: &str = "with a changed one the contract does not say what the items read";
const SHARED: &str =
    "items share some, and beside one that goes by none of them no run changed these";

/// After the reason, in an attention's step.
const ONE_ROW_EACH: &str = ", and each request of the step has one row";

/// The whole number `word` of 4 or 8 bytes becomes the next one, or the last one before 0 comes
/// again.
fn step_on(word: &mut [u8]) {
    let last = word.iter().all(|b| *b == 0xff);
    for b in word.iter_mut() {
        *b = if last {
            b.wrapping_sub(1)
        } else {
            b.wrapping_add(1)
        };
        if last || *b != 0 {
            break;
        }
    }
}

/// What a run changes: numbers, and words with what each becomes.
#[derive(Default)]
struct Others {
    numbers: Vec<(Stored, Span)>,
    words: Vec<Piece>,
    /// Index words that become another one of their table, and words that become one that no item
    /// has.
    borrowed: Vec<Piece>,
}

impl Others {
    fn is_empty(&self) -> bool {
        self.numbers.is_empty() && self.words.is_empty() && self.borrowed.is_empty()
    }

    /// The bytes that it changes, joined.
    fn changed(&self) -> Vec<Span> {
        joined(
            self.numbers
                .iter()
                .map(|x| x.1)
                .chain(self.words.iter().chain(&self.borrowed).map(|x| x.0))
                .collect(),
        )
    }
}

/// Of the words that are other items', over all runs.
#[derive(Default)]
struct Tried {
    /// The reason of each that stayed as it is in some run.
    why: BTreeMap<Span, &'static str>,
    /// Those that became one that no item has, since a fact refuses each that an item has.
    free: BTreeSet<Span>,
}

/// Whether `x` lies in one of `all`, which are joined.
fn within(x: &Span, all: &[Span]) -> bool {
    let of = &all[..all.partition_point(|y| (y.gpu, y.at) <= (x.gpu, x.at))];
    of.last()
        .is_some_and(|y| y.gpu == x.gpu && x.end() <= y.end())
}

/// The bytes `x`, which lie in one piece of `all`.
fn part<'b>(all: &'b [Piece], x: &Span) -> R<&'b [u8]> {
    let of = &all[..all.partition_point(|b| (b.0.gpu, b.0.at) <= (x.gpu, x.at))];
    let piece = of
        .last()
        .filter(|b| b.0.gpu == x.gpu && x.end() <= b.0.end());
    piece
        .map(|b| &b.1[to_usize(x.at - b.0.at)..to_usize(x.end() - b.0.at)])
        .ok_or_else(|| format!("{x:?} was not read"))
}

/// What the bytes hold that a run has to write, in a run with the step's own bytes and in one with
/// others: small finite numbers in each form.
const JUNK: [u8; 2] = [0x2a, 0x25];

/// The fault that the check plants in each launch of a unit that has such a pointer.
const ONE_ROW_ON: &str = "a pointer to the rows moved by one row";
/// Its name in launch `launch`: each has to be caught, whatever the check saw in another one.
pub fn one_row_on_in(launch: usize) -> String {
    format!("{ONE_ROW_ON}, in launch {launch}")
}
/// The same where no pointer can be moved.
const NEXT_WORDS: &str = "each row with the next one's whole numbers";

/// What a run with a fault planted in it came to.
enum Planted {
    Caught,
    Missed,
    /// With the fault every watched row has its right result, as three rows that all take their
    /// likeliest word whatever they draw by, or a pointer moved in a launch that has no row in this
    /// step, where a contract gives the rows of a step to two kernels. So nothing could be seen,
    /// and another run of the contract has to show it.
    Idle,
    /// The fault broke a fact over words that the unit writes for itself, so a launch was not made:
    /// what stands in its place is junk, another in each run, and says nothing of the comparison.
    Stopped(String),
    /// No byte of another item may be changed beside it.
    Alone,
}

/// One unit under the check: its items, and what each run starts from: its inputs as the step left
/// them, and junk where it may write and reads nothing.
struct Check<'u, U> {
    u: &'u mut U,
    items: &'u Items,
    before: Vec<Piece>,
    /// Where the unit may write and reads nothing.
    free: &'u [Span],
    /// What may be other than `before` since the last run: what that run changed, and what the unit
    /// may write. `None`: all.
    since: Option<Vec<Span>>,
    /// Whether a run puts back `since` alone. An attention over a request of 262,144 rows reads 570
    /// MB, and most runs change a few words.
    sparing: bool,
    /// How many runs it has made, for the log.
    made: usize,
    /// Whether the unit wrote where neither it nor the check was to.
    astray: bool,
    /// What a run may change beside the items of a set ([`Items::others`]), by the set. The strips
    /// of 384 rows' texts are joined for it, and each table's entries ask for the same few sets
    /// again.
    offered: BTreeMap<Vec<bool>, Rc<Offered>>,
}

impl<U: Unit> Check<'_, U> {
    /// Runs the unit from the step's bytes with `fill` in the bytes `others`, and reads the outputs
    /// of the items of `watched`.
    ///
    /// # Errors
    /// Those of the unit, and as [`Ran::whole`].
    fn ran(&mut self, others: &Others, fill: Option<Fill>, watched: &[bool]) -> R<Vec<Piece>> {
        self.run(others, fill, false)?.whole()?;
        self.gave(watched)
    }

    /// The outputs of the items of `watched` as they stand.
    fn gave(&mut self, watched: &[bool]) -> R<Vec<Piece>> {
        let theirs = self
            .items
            .gives
            .iter()
            .zip(watched)
            .filter(|x| *x.1)
            .flat_map(|x| x.0)
            .map(|x| x.0);
        self.u.get(&joined(theirs.collect()))
    }

    /// Puts back what may be other than `before`. Where the unit reads nothing each run lays its
    /// junk anew.
    fn back(&mut self) -> R<()> {
        let Some(since) = self.since.as_ref().filter(|_| self.sparing) else {
            return self.u.put(&self.before);
        };
        let all: Vec<Span> = self.before.iter().map(|x| x.0).collect();
        let parts = both(&all, since)
            .into_iter()
            .map(|x| Ok((x, part(&self.before, &x)?.to_vec())));
        self.u.put(&parts.collect::<R<Vec<_>>>()?)
    }

    /// Looks whether the bytes `of` are what they were, but for those that the last run may have
    /// changed: a unit that wrote elsewhere left it there for the runs after.
    fn look(&mut self, of: &[Span]) -> R<()> {
        let Some(since) = self.since.as_ref().filter(|_| self.sparing) else {
            return Ok(());
        };
        let all: Vec<Span> = self.before.iter().map(|x| x.0).collect();
        for (x, now) in self.u.get(&both(&all, &without(of, since)))? {
            let was = part(&self.before, &x)?;
            if was != &now[..] {
                self.astray = true;
                let first = was.iter().zip(&now).position(|(a, b)| a != b).unwrap_or(0);
                let odd = was.iter().zip(&now).filter(|(a, b)| a != b).count();
                let some = first..now.len().min(first + 48);
                self.u.note(&format!(
                    "ASTRAY: {odd} bytes of {x:x?} are others, the first at {:x}: {:02x?} was {:02x?}",
                    x.at + first as u64,
                    &now[some.clone()],
                    &was[some]
                ));
            }
        }
        Ok(())
    }

    /// The same run, and with `moved` its fault; what it came to.
    fn run(&mut self, others: &Others, fill: Option<Fill>, moved: bool) -> R<Ran> {
        let turned = if moved && !self.u.moves() {
            self.turned(if fill.is_some() { &others.words } else { &[] })?
        } else {
            vec![]
        };
        let mut changed = if fill.is_some() {
            others.changed()
        } else {
            vec![]
        };
        changed = joined(
            changed
                .into_iter()
                .chain(turned.iter().map(|x| x.0))
                .collect(),
        );
        // Before they are written over, and put back after it.
        self.look(&changed)?;
        self.back()?;
        self.u.fill(self.free, JUNK[usize::from(fill.is_some())])?;
        if let Some(fill) = fill {
            let new = others.numbers.iter().map(|(stored, x)| {
                let bytes = filled(part(&self.before, x)?, *stored, fill);
                Ok((
                    *x,
                    bytes.ok_or_else(|| format!("{x:?} is no whole count of {stored:?}"))?,
                ))
            });
            self.u.put(&new.collect::<R<Vec<_>>>()?)?;
            self.u.put(&others.words)?;
            self.u.put(&others.borrowed)?;
        }
        self.u.put(&turned)?;
        self.made += 1;
        let words = |of: &[Piece]| -> String {
            let new = of.iter().map(|(x, b)| {
                let was = part(&self.before, x).unwrap_or_default();
                format!(
                    "{:x}+{} {:02x?} was {:02x?}",
                    x.at,
                    x.bytes,
                    &b[..b.len().min(24)],
                    &was[..was.len().min(24)]
                )
            });
            new.take(40).collect::<Vec<_>>().join("; ")
        };
        self.u.note(&format!(
            "RUN {}: fill {fill:?}, {} numbers, {} words [{}], {} borrowed, {} turned",
            self.made,
            others.numbers.len(),
            others.words.len(),
            words(&others.words),
            others.borrowed.len(),
            turned.len()
        ));
        self.since = self
            .u
            .writes()
            .map(|w| joined([changed, w, self.free.to_vec()].concat()));
        self.u.run(moved && self.u.moves())
    }

    /// The words of item `i` that may be given to another row as a fault.
    fn plain(&self, i: usize) -> impl Iterator<Item = &(Span, Place)> {
        self.items.words[i]
            .iter()
            .filter(|x| !within(&x.0, &self.items.placing))
    }

    /// Every item's whole numbers and index words with those of the item after it in their places,
    /// the last with the first one's, where they differ; `changed` are words that a run has
    /// changed.
    fn turned(&self, changed: &[Piece]) -> R<Vec<Piece>> {
        let changed: BTreeMap<Span, &Vec<u8>> = changed.iter().map(|x| (x.0, &x.1)).collect();
        let n = self.items.words.len();
        let mut out = BTreeMap::new();
        for i in 0..n {
            let next: BTreeMap<Place, Span> = self
                .plain((i + 1) % n)
                .map(|(x, place)| (*place, *x))
                .collect();
            for (x, place) in self.plain(i) {
                let Some(from) = next.get(place) else {
                    continue;
                };
                let now = |x| {
                    changed
                        .get(x)
                        .map_or_else(|| part(&self.before, x), |b| Ok(b.as_slice()))
                };
                if now(x)? != now(from)? {
                    out.entry(*x).or_insert(now(from)?.to_vec());
                }
            }
        }
        Ok(out.into_iter().collect())
    }

    /// The first output of an item of `watched` that is another in `now` than in `clean`; of the
    /// items `or_not_finite`, one that is not finite is let through.
    fn first(
        &self,
        watched: &[bool],
        clean: &[Piece],
        now: &[Piece],
        or_not_finite: &[bool],
    ) -> R<Option<(usize, Span)>> {
        for (i, gives) in self.items.gives.iter().enumerate().filter(|x| watched[x.0]) {
            for (x, stored) in gives {
                let (was, is) = (part(clean, x)?, part(now, x)?);
                if was != is
                    && !(or_not_finite[i] && stored.is_some_and(|s| same_or_not_finite(was, is, s)))
                {
                    return Ok(Some((i, *x)));
                }
            }
        }
        Ok(None)
    }

    /// [`what_became`] of the output `x` of item `i`.
    fn became(&self, i: usize, x: &Span, clean: &[Piece], now: &[Piece]) -> R<String> {
        let gives = self.items.gives.get(i).into_iter().flatten();
        let stored = gives.clone().find(|g| g.0 == *x).and_then(|g| g.1);
        Ok(what_became(part(clean, x)?, part(now, x)?, stored))
    }

    /// [`Items::others`] beside the items of `watched`, worked out once.
    fn offered(&mut self, watched: &[bool]) -> R<Rc<Offered>> {
        if let Some(known) = self.offered.get(watched) {
            return Ok(known.clone());
        }
        let start = Instant::now();
        let new = Rc::new(self.items.others(watched, &self.before)?);
        self.u.worked_since(start);
        self.offered.insert(watched.to_vec(), new.clone());
        Ok(new)
    }

    /// What the runs beside the items of `watched` may change: the numbers; each table of cells'
    /// words that the unit takes together with those before it; and the same of the index words,
    /// and of the guards'. `tried` gets the reason of each word that stays as it is, and the words
    /// for which one that no item has was tried.
    fn others(&mut self, watched: &[bool], tried: &mut Tried) -> R<[Others; 4]> {
        let offered = self.offered(watched)?;
        let reading = self.items.reading(watched);
        tried.why.extend(offered.alike.iter().map(|x| (x.0, ALIKE)));
        let mut out = [const {
            Others {
                numbers: vec![],
                words: vec![],
                borrowed: vec![],
            }
        }; 4];
        out[0].numbers.clone_from(&offered.numbers);
        for ((last, lent, of), words) in offered.tables.clone() {
            let to = &mut out[match last {
                IndexWordUse::Cell => 1,
                IndexWordUse::Index => 2,
                IndexWordUse::Guard => 3,
            }];
            let refused = |words: &[Piece]| -> R<Option<&'static str>> {
                let all = [&to.words[..], &to.borrowed, words].concat();
                Ok(match self.u.takes(&all, false)? {
                    Err(why) => Some(why),
                    Ok(()) => self.u.keeps(&all, &reading).err(),
                })
            };
            let Some(no) = refused(&words)? else {
                let taken = if lent {
                    &mut to.borrowed
                } else {
                    &mut to.words
                };
                taken.extend(words);
                continue;
            };
            let free = if no == FACT {
                self.words_of_nobody(of, &words)?
            } else {
                None
            };
            if let Some(free) = free {
                if refused(&free)?.is_none() {
                    tried.free.extend(free.iter().map(|x| x.0));
                    to.borrowed.extend(free);
                    continue;
                }
            }
            tried.why.extend(words.iter().map(|x| (x.0, no)));
        }
        Ok(out)
    }

    /// **For each of `words` a word that no item has in the table `of`**, each another one: first
    /// those between the least and the largest that an item has there, from below, then the next
    /// ones under the least, then those over the largest. The facts say whether they may stand
    /// there, all at once: they are tried once and no lot of them is halved, so a table that the
    /// facts fix costs one question more. `None` where the words are of several lengths or longer
    /// than a number, or where there are not so many.
    fn words_of_nobody(&self, of: IndexWords, words: &[Piece]) -> R<Option<Vec<Piece>>> {
        let bytes = words.first().map_or(0, |x| x.0.bytes);
        if !matches!(bytes, 1..=8) || words.iter().any(|x| x.0.bytes != bytes) {
            return Ok(None);
        }
        let number = |b: &[u8]| b.iter().rev().fold(0, |n, b| n << 8 | u64::from(*b));
        let there = self
            .items
            .words
            .iter()
            .flatten()
            .filter(|x| x.1 .0 == of && x.0.bytes == bytes);
        let had = there
            .map(|x| Ok(number(part(&self.before, &x.0)?)))
            .collect::<R<BTreeSet<u64>>>()?;
        let (Some(&least), Some(&largest)) = (had.first(), had.last()) else {
            return Ok(None);
        };
        let over = largest.saturating_add(1)..=u64::MAX >> (64 - 8 * bytes);
        let mut free = (least..largest)
            .chain((0..least).rev())
            .chain(over)
            .filter(|n| !had.contains(n));
        let new = words
            .iter()
            .map(|x| Some((x.0, free.next()?.to_le_bytes()[..to_usize(bytes)].to_vec())));
        Ok(new.collect())
    }

    /// **The two runs with junk in all of [`Items::nameless`]**, every item watched: what they
    /// changed, which is each byte, as the junk of the two differs.
    fn nameless(&mut self, clean: &[Piece], found: &mut Found) -> R<Vec<Span>> {
        let all = vec![true; self.items.gives.len()];
        for k in 0..if self.items.nameless.is_empty() { 0 } else { 2 } {
            let words = self
                .items
                .nameless
                .iter()
                .map(|(x, junk)| (*x, vec![junk[k]; to_usize(x.bytes)]))
                .collect();
            let now = self.ran(
                &Others {
                    words,
                    ..Others::default()
                },
                Some(Fill::Other),
                &all,
            )?;
            found.compared += now.iter().map(|x| x.0.bytes).sum::<u64>();
            if let Some((i, x)) = self.first(&all, clean, &now, &vec![false; all.len()])? {
                found
                    .faults
                    .push(format!("item {i} at {x:?} follows what no port names"));
            }
        }
        Ok(joined(self.items.nameless.iter().map(|x| x.0).collect()))
    }

    /// **The run with other words in all of [`Items::beside`]**, every item watched: those that
    /// were others, and the rest by reasons. Every 4 bytes become ones that an item goes by in the
    /// same table, so that a kernel that goes by them there finds a legal word and shows it by its
    /// result; where there is no such one, the number beside their own.
    fn beside(&mut self, clean: &[Piece], found: &mut Found) -> R<(Vec<Span>, Vec<ByReason>)> {
        let all = vec![true; self.items.gives.len()];
        let mut words = vec![];
        for of in &self.items.beside {
            let live = of
                .live
                .iter()
                .map(|x| part(&self.before, x))
                .collect::<R<Vec<_>>>()?;
            let live: BTreeSet<&[u8]> = live.into_iter().flat_map(|x| x.chunks_exact(4)).collect();
            for x in &of.entries {
                let mut new = part(&self.before, x)?.to_vec();
                for old in new.chunks_exact_mut(4) {
                    match live.iter().find(|o| ***o != *old) {
                        Some(o) => old.copy_from_slice(o),
                        None => step_on(old),
                    }
                }
                words.push((*x, new));
            }
        }
        if words.is_empty() {
            return Ok((vec![], vec![]));
        }
        let mut kept = vec![];
        if self.u.takes(&words, false)?.is_err() {
            (words, kept) = self.admitted(words, &[], 4)?;
        }
        if let Err(why) = self.u.keeps(&words, &all) {
            kept.extend(words.drain(..).map(|x| (x.0, why)));
        }
        let asked = joined(words.iter().map(|x| x.0).collect());
        if !words.is_empty() {
            let now = self.ran(
                &Others {
                    words,
                    ..Others::default()
                },
                Some(Fill::Other),
                &all,
            )?;
            found.compared += now.iter().map(|x| x.0.bytes).sum::<u64>();
            if let Some((i, x)) = self.first(&all, clean, &now, &vec![false; all.len()])? {
                found.faults.push(format!(
                    "item {i} at {x:?} follows bytes of a table that no item goes by"
                ));
            }
        }
        let mut why = BTreeMap::<&'static str, Vec<Span>>::new();
        kept.into_iter()
            .for_each(|(x, reason)| why.entry(reason).or_default().push(x));
        Ok((
            asked,
            why.into_iter()
                .map(|(reason, x)| (reason, joined(x)))
                .collect(),
        ))
    }

    /// Of the entries `words` a mix that the facts admit all together, and those that are not in
    /// it, each with the reason. A refused lot is halved until it is one entry, each half beside
    /// all that are in: two that a fact ties may each go alone and not both. One entry gets a
    /// second value of `values`, where there is one, before it is left out.
    ///
    /// A table of 260,000 entries of which the facts refuse some is halved thousands of times. So
    /// the halves are asked of the facts alone, and the mix that comes out is asked whole, once.
    /// Only where that one is refused for another reason is each half asked whole.
    fn admitted(
        &self,
        words: Vec<Piece>,
        values: &[Vec<u8>],
        width: u64,
    ) -> R<(Vec<Piece>, Vec<Left>)> {
        let by_facts = |taken: &[Piece], more: &[Piece]| {
            Ok(self.u.facts_with(taken, more)?.then_some(()).ok_or(FACT))
        };
        let (taken, left_out) = self.admitted_by(words.clone(), values, width, &by_facts)?;
        if taken.is_empty() {
            return Ok((taken, left_out));
        }
        let Err(why) = self.u.takes(&taken, false)? else {
            return Ok((taken, left_out));
        };
        self.u.note(&format!(
            "the facts let {} pieces in, and all together they are refused: {why}. So each half is asked whole",
            taken.len()
        ));
        self.admitted_by(words, values, width, &|taken, more| {
            self.u.takes(&[taken, more].concat(), false)
        })
    }

    /// [`Check::admitted`], where `takes` says whether a mix may stand there.
    fn admitted_by(
        &self,
        words: Vec<Piece>,
        values: &[Vec<u8>],
        width: u64,
        takes: Takes<'_>,
    ) -> R<(Vec<Piece>, Vec<Left>)> {
        let (mut taken, mut left_out) = (Vec::<Piece>::new(), vec![]);
        let mut lots = vec![words];
        while let Some(mut lot) = lots.pop() {
            let Err(mut why) = takes(&taken, &lot)? else {
                taken.extend(lot);
                continue;
            };
            if let [(x, new)] = &mut lot[..] {
                if x.bytes == width {
                    let was = part(&self.before, x)?;
                    let tried = (*x, new.clone());
                    let second = values
                        .iter()
                        .find(|v| v[..] != *was && **v != tried.1)
                        .map(|v| (*x, v.clone()));
                    let mut both = second.into_iter().collect::<Vec<Piece>>();
                    if !both.is_empty() && takes(&taken, &both)?.is_ok() {
                        taken.append(&mut both);
                        continue;
                    }
                    both.push(tried);
                    let mut alone = false;
                    for one in both.iter().filter(|_| !taken.is_empty()) {
                        alone |= takes(&[], std::slice::from_ref(one))?.is_ok();
                    }
                    if alone && why == FACT {
                        why = FACT_BESIDE;
                    }
                    left_out.push((*x, why));
                    continue;
                }
            }
            let entries = lot.iter().map(|x| x.0.bytes / width).sum::<u64>();
            let (mut left, mut first, mut second) = (entries / 2, vec![], vec![]);
            for (x, new) in lot {
                let here = left.min(x.bytes / width) * width;
                left -= here / width;
                let (a, b) = new.split_at(to_usize(here));
                for (to, at, bytes) in [(&mut first, x.at, a), (&mut second, x.at + here, b)] {
                    if !bytes.is_empty() {
                        to.push((
                            Span {
                                at,
                                bytes: bytes.len() as u64,
                                ..x
                            },
                            bytes.to_vec(),
                        ));
                    }
                }
            }
            lots.extend([second, first]);
        }
        Ok((taken, left_out))
    }

    /// The words of `idle`'s table that an item goes by that is not watched, and no watched one.
    /// Where there is none, as where all requests of a step list as many rows, those that any item
    /// goes by: a live word is a legal one, and laid where another stood it is another word to
    /// whatever goes by the entry.
    fn values(&self, idle: &Idle, reading: &[bool]) -> R<Vec<Vec<u8>>> {
        let of = |mine: bool| {
            let of = idle
                .of
                .iter()
                .zip(reading)
                .filter(move |x| *x.1 == mine)
                .flat_map(|x| x.0);
            of.map(|x| part(&self.before, x))
                .collect::<R<BTreeSet<&[u8]>>>()
        };
        let theirs = of(true)?;
        let others: BTreeSet<&[u8]> = of(false)?
            .into_iter()
            .filter(|x| !theirs.contains(x))
            .collect();
        Ok(if others.is_empty() { theirs } else { others }
            .into_iter()
            .map(<[u8]>::to_vec)
            .collect())
    }

    /// `entries`, each with one of `values` that is another than its own. Where the only one stands
    /// there already it is the number beside it, which the facts take or not.
    fn dealt(&self, entries: &[Span], values: &[Vec<u8>], width: u64) -> R<Vec<Piece>> {
        let mut next = 0;
        let new = entries.iter().map(|x| {
            let mut new = part(&self.before, x)?.to_vec();
            for old in new.chunks_exact_mut(to_usize(width)) {
                let other = (0..values.len().min(2))
                    .map(|k| &values[(next + k) % values.len()])
                    .find(|o| o[..] != *old);
                match other {
                    Some(o) => old.copy_from_slice(o),
                    None if values.len() == 1 => step_on(old),
                    None => {}
                }
                next += 1;
            }
            Ok((*x, new))
        });
        new.collect()
    }

    /// **The runs of the entries of `idle` that no item goes by**: those of them that were others
    /// beside every item, and the rest, each with its own reason. Each becomes an entry of an item
    /// that is not watched and that no watched one has, while the numbers that only those read are
    /// none. One that the facts refuse, with the values that were tried, stays, and the others are
    /// asked without it.
    fn idle(
        &mut self,
        idle: &Idle,
        clean: &[Piece],
        found: &mut Found,
    ) -> R<(Vec<Span>, Vec<ByReason>)> {
        let mut asked = idle.entries.clone();
        let mut free = idle.entries.clone();
        let mut kept = BTreeMap::<&'static str, Vec<Span>>::new();
        let mut beside = BTreeMap::<Vec<bool>, Vec<Span>>::new();
        let runs: Vec<Watch> = self
            .items
            .watched()
            .into_iter()
            .filter(|w| !w.zeroed)
            .collect();
        for run in &runs {
            let watched = &run.items;
            let reading = self.items.reading(watched);
            let values = self.values(idle, &reading)?;
            let mut words = self.dealt(&free, &values, idle.width)?;
            if !words.is_empty() && self.u.takes(&words, false)?.is_err() {
                let (taken, left_out) = self.admitted(words, &values, idle.width)?;
                left_out
                    .into_iter()
                    .for_each(|(x, why)| kept.entry(why).or_default().push(x));
                free = joined(taken.iter().map(|x| x.0).collect());
                words = taken;
            }
            if words.is_empty() {
                break;
            }
            if let Err(why) = self.u.keeps(&words, &reading) {
                kept.entry(why).or_default().extend(&free);
                continue;
            }
            let changed = Others {
                words,
                numbers: self.offered(watched)?.numbers.clone(),
                borrowed: vec![],
            };
            let now = self.ran(&changed, Some(Fill::Nan), watched)?;
            found.compared += now.iter().map(|x| x.0.bytes).sum::<u64>();
            if let Some((i, x)) = self.first(watched, clean, &now, &run.or_not_finite(Fill::Nan))? {
                let what = self.became(i, &x, clean, &now)?;
                found.faults.push(format!(
                    "item {i} at {x:?}, {what} follows an entry of a table that no item goes by"
                ));
            }
            for (x, new) in &changed.words {
                let was = part(&self.before, x)?;
                let entries = was
                    .chunks_exact(to_usize(idle.width))
                    .zip(new.chunks_exact(to_usize(idle.width)));
                let is = entries
                    .enumerate()
                    .filter(|(_, (a, b))| a != b)
                    .map(|(k, _)| {
                        let at = x.at + k as u64 * idle.width;
                        Span {
                            at,
                            bytes: idle.width,
                            ..*x
                        }
                    });
                beside.entry(watched.clone()).or_default().extend(is);
            }
        }
        // By item, or by those that the same runs watch. A run where an item's result may be not
        // finite says nothing of an entry beside it.
        let beside: BTreeMap<Vec<bool>, Vec<Span>> =
            beside.into_iter().map(|(w, x)| (w, joined(x))).collect();
        // Thousands of rows are watched by the runs in as many ways, and nearly all runs changed
        // the same entries: so the lists of entries are told apart, and what a row's runs changed
        // is worked out once for each choice of lists.
        let lists: Vec<&Vec<Span>> = beside
            .values()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let of_run: Vec<Option<usize>> = runs
            .iter()
            .map(|w| {
                let list = beside.get(&w.items)?;
                lists.iter().position(|l| *l == list)
            })
            .collect();
        let by: BTreeSet<BTreeSet<usize>> = (0..self.items.gives.len())
            .map(|i| {
                let its = runs.iter().zip(&of_run);
                let its = its.filter(|(w, _)| w.items[i] && !w.spoiled[i]);
                its.filter_map(|(_, list)| *list).collect()
            })
            .collect();
        for of in by {
            let all = of.into_iter().flat_map(|k| lists[k]).copied();
            asked = both(&asked, &joined(all.collect()));
        }
        // An entry with two reasons is told by the first of these: that a fact fixes it is said of
        // one alone that nothing else kept.
        let mut open = without(&idle.entries, &asked);
        let mut why = vec![];
        for reason in [NOT_KNOWN, OTHER_TABLE, FACT_BESIDE, MOVES, NO_ITEMS, FACT] {
            let of = both(&open, &joined(kept.remove(reason).unwrap_or_default()));
            open = without(&open, &of);
            why.push((reason, of));
        }
        why.push((
            if runs.is_empty() {
                NOBODY_ELSE
            } else {
                NO_OTHER
            },
            open,
        ));
        Ok((asked, why.into_iter().filter(|x| !x.1.is_empty()).collect()))
    }

    /// The numbers, and the words that become another item's of the same place, for one run: a
    /// fault that is planted is shown beside these.
    fn plain_others(&mut self, watched: &[bool]) -> R<Others> {
        let [numbers, cells, index, _] = self.others(watched, &mut Tried::default())?;
        let words = [cells.words, index.words].concat();
        // The two were asked in runs of their own; together they are asked here.
        let both = words.is_empty()
            || self.u.takes(&words, false)?.is_ok()
                && self.u.keeps(&words, &self.items.reading(watched)).is_ok();
        Ok(Others {
            numbers: numbers.numbers,
            words: if both { words } else { vec![] },
            borrowed: vec![],
        })
    }

    /// **The check, and the account of it.** `nobodys` are bytes that the launches may read and no
    /// item goes by.
    fn asked(&mut self, nobodys: &[Span]) -> R<Answer> {
        let n = self.items.gives.len();
        let clean = self.ran(&Others::default(), None, &vec![true; n])?;
        let mut found = Found::default();
        // Of each run the items that it watched and the bytes that it changed; and of words that
        // stayed as they are, why.
        let (mut runs, mut tried) = (Vec::<(Vec<bool>, Vec<Span>)>::new(), Tried::default());
        for run in self.items.watched() {
            let watched = &run.items;
            for others in self.others(watched, &mut tried)? {
                if others.is_empty() {
                    continue;
                }
                // Words alone are changed in one way.
                let alone = others.numbers.is_empty();
                for fill in &FILLS[if alone { 2 } else { 0 }..] {
                    let now = self.ran(&others, Some(*fill), watched)?;
                    found.compared += now.iter().map(|x| x.0.bytes).sum::<u64>();
                    if let Some((i, x)) =
                        self.first(watched, &clean, &now, &run.or_not_finite(*fill))?
                    {
                        let what = self.became(i, &x, &clean, &now)?;
                        found.faults.push(format!(
                            "item {i} at {x:?}, {what} follows what other items read, there {fill:?}, or is not written"
                        ));
                    }
                }
                runs.push((watched.clone(), others.changed()));
            }
        }
        if found.compared == 0 {
            return Ok(Answer::NotAsked(format!(
                "no item reads a byte of its own to change; {:?}",
                self.items.left
            )));
        }
        let start = Instant::now();
        let account = self.items.account(&runs)?;
        self.u.worked_since(start);
        let mut not = BTreeMap::<&str, BTreeSet<Place>>::new();
        for (x, places) in &account.not {
            not.entry(tried.why.get(x).copied().unwrap_or(SHARED))
                .or_default()
                .extend(places);
        }
        // Where each request has one row, the words that say which rows are whose are the same
        // whoever the requests are. The digest of a contract does not say so, and a step may have
        // more.
        let rows = if self.items.request.is_some() && !self.items.several() {
            ONE_ROW_EACH
        } else {
            ""
        };
        for (why, places) in &not {
            found.open.extend(
                index_word_questions(places)
                    .into_iter()
                    .map(|q| format!("{q}: {why}{rows}")),
            );
        }
        // A place is asked when each word there is. Those where some word became one that no item
        // has say so.
        let free = self
            .items
            .words
            .iter()
            .flatten()
            .filter(|x| tried.free.contains(&x.0));
        let free: BTreeSet<Place> = free.map(|x| x.1).collect();
        let asked = account
            .asked
            .iter()
            .filter(|x| not.values().all(|p| !p.contains(x)))
            .copied();
        let (of_nobody, of_others) = asked.partition(|x| free.contains(x));
        found.asked = index_word_questions(&of_others);
        found.asked.extend(
            index_word_questions(&of_nobody)
                .into_iter()
                .map(|q| format!("{q}: {FREE}")),
        );
        found.open.extend(self.items.left.iter().map(|(codec, all)| {
            let bytes = bytes(&joined(all.clone()));
            format!("whole numbers of other items: {bytes} bytes of {codec} that an earlier unit made, and nobody can ask their facts here")
        }));
        let named = joined(
            [&account.seen[..], &self.items.of_all]
                .concat()
                .into_iter()
                .chain(self.items.left.values().flatten().copied())
                .collect(),
        );
        let nobodys = without(&joined(nobodys.to_vec()), &named);
        let mut tables = vec![];
        for table in &self.items.idle {
            let (asked, open) = self.idle(table, &clean, &mut found)?;
            let name = idle_entries(&table.name);
            found.open.extend(
                open.iter()
                    .map(|(why, of)| format!("{name}: {why}{rows}, {} bytes", bytes(of))),
            );
            if open.is_empty() {
                found.asked.push(format!("{name}: {} bytes", bytes(&asked)));
            }
            tables.extend(table.entries.iter().copied());
        }
        let nameless = self.nameless(&clean, &mut found)?;
        found.asked.extend(
            (!nameless.is_empty()).then(|| format!("{NAMELESS}: {} bytes", bytes(&nameless))),
        );
        let (beside, left) = self.beside(&clean, &mut found)?;
        let mut taken = [&tables[..], &nameless, &beside, &self.items.schedule].concat();
        for (why, of) in left {
            found
                .open
                .push(format!("{NOBODYS}: {why}, {} bytes", bytes(&of)));
            taken.extend(of);
        }
        let open = without(&nobodys, &joined(taken));
        found
            .asked
            .extend((!beside.is_empty()).then(|| format!("{NOBODYS}: {} bytes", bytes(&beside))));
        // In an attention several rows of one request count as one item in the account.
        found.open.extend(
            self.items.several().then(|| {
                format!("{OWN_ROWS}: this check asks of other requests, the values check of a later row's key")
            }),
        );
        // What has no name at all: the check would be silent about it.
        let read = joined(self.before.iter().map(|x| x.0).collect());
        let rest = without(&read, &joined([&named[..], &nobodys].concat()));
        for (what, all) in [
            ("numbers that items share, and beside one that reads none of them no run changed these", &account.numbers),
            (LATER_IN_A_CHAIN, &account.later),
            (NOBODYS, &open),
            (OTHERS_SCHEDULE, &self.items.schedule),
            ("what the unit reads, and this check has no name for", &rest),
        ] {
            let bytes = bytes(&joined(all.clone()));
            found.open.extend((bytes > 0).then(|| format!("{what}: {bytes} bytes")));
        }
        let words = self.turned(&[])?;
        let planted: Vec<(Option<usize>, String)> = if self.u.moves() {
            self.u
                .launches()
                .into_iter()
                .map(|l| (Some(l), one_row_on_in(l)))
                .collect()
        } else {
            let turns = !words.is_empty() && self.u.takes(&words, false)?.is_ok();
            turns
                .then(|| (None, NEXT_WORDS.to_string()))
                .into_iter()
                .collect()
        };
        if planted.is_empty() {
            let why = if (0..n).all(|i| self.plain(i).next().is_none()) {
                "has no words"
            } else if words.is_empty() {
                "has no other words than the next one"
            } else {
                "may not take the next one's words"
            };
            found.open.push(format!(
                "{ONE_ROW_ON}: no launch has one that can be moved safely, and a row {why}"
            ));
            self.lay_a_result(&clean, &mut found)?;
            return Ok(Answer::Asked(found));
        }
        for (launch, planted) in planted {
            if let Some(launch) = launch {
                self.u.plant_in(launch);
            }
            match self.seen(&clean)? {
                Planted::Caught => found.caught.push(planted),
                Planted::Missed => found.missed.push(planted),
                // Whether it is the fault that does nothing or the comparison that sees nothing
                // says a result that is laid by hand.
                Planted::Idle => {
                    self.lay_a_result(&clean, &mut found)?;
                    let sees = found.caught.iter().any(|x| x == LAID_RESULT);
                    let told = if sees {
                        &mut found.idle
                    } else {
                        &mut found.missed
                    };
                    told.push(planted);
                }
                Planted::Alone => {
                    found.open.push(format!(
                        "{planted}: beside it no byte of another item may be changed"
                    ));
                }
                Planted::Stopped(why) => {
                    found
                        .open
                        .push(format!("{planted}: a launch was not made with it: {why}"));
                    self.lay_a_result(&clean, &mut found)?;
                }
            }
        }
        Ok(Answer::Asked(found))
    }

    /// What is asked, once a unit, where no fault of the launches can be planted, or one that
    /// changes nothing: [`Check::sees_a_laid_result`].
    fn lay_a_result(&mut self, clean: &[Piece], found: &mut Found) -> R<()> {
        if found.caught.iter().any(|x| x == LAID_RESULT) {
            return Ok(());
        }
        match self.sees_a_laid_result(clean)? {
            Some((_, true)) => found.caught.push(LAID_RESULT.into()),
            Some((i, false)) => found.missed.push(format!("{LAID_RESULT}: item {i}")),
            None => found.open.push(format!(
                "{LAID_RESULT}: of {} rows, one watched and the next one not, {} have results of one form, and those had one result",
                self.items.gives.len(),
                self.of_one_form()
            )),
        }
        Ok(())
    }

    /// Of what form the result of item `i` is.
    fn form(&self, i: usize) -> Vec<(usize, u64, Option<Stored>)> {
        let of = self.items.gives[i].iter();
        of.map(|(x, stored)| (x.gpu, x.bytes, *stored)).collect()
    }

    /// The pairs of items beside each other, one of them watched in some run and the other not,
    /// whose results are of one form.
    fn of_one_form(&self) -> usize {
        let watched = self.items.watched();
        let apart = |i: &usize| watched.iter().any(|w| w.items[*i] != w.items[i + 1]);
        let same = |i: &usize| !self.form(*i).is_empty() && self.form(*i) == self.form(i + 1);
        (0..self.items.gives.len().saturating_sub(1))
            .filter(|i| apart(i) && same(i))
            .count()
    }

    /// Whether the comparison names a watched item, which one, whose result is that of an item
    /// beside it that is not watched, from a run in which that one's inputs were changed. The
    /// launch is the right one, and the result is laid after it. None where no two items have
    /// results of one form, one watched and the other changed.
    fn sees_a_laid_result(&mut self, clean: &[Piece]) -> R<Option<(usize, bool)>> {
        let n = self.items.gives.len();
        let forms: Vec<_> = (0..n).map(|i| self.form(i)).collect();
        let form = |i: usize| &forms[i];
        for Watch { items: watched, .. } in self.items.watched() {
            let others = self.plain_others(&watched)?;
            if others.numbers.is_empty() && others.words.is_empty() {
                continue;
            }
            let all = self.ran(&others, Some(Fill::Other), &vec![true; n])?;
            for (i, j) in (0..n).flat_map(|i| [i + 1, i.wrapping_sub(1)].map(|j| (i, j))) {
                if j >= n || !watched[i] || watched[j] || form(i) != form(j) || form(i).is_empty() {
                    continue;
                }
                let laid = self.items.gives[i].iter().zip(&self.items.gives[j]);
                let laid: Vec<Piece> = laid
                    .map(|((x, _), (from, _))| Ok((*x, part(&all, from)?.to_vec())))
                    .collect::<R<_>>()?;
                // Two rows with one result, as of two requests that say the same: another pair has
                // to show it.
                if laid
                    .iter()
                    .map(|(x, b)| Ok(part(clean, x)? == &b[..]))
                    .collect::<R<Vec<_>>>()?
                    .into_iter()
                    .all(|x| x)
                {
                    continue;
                }
                self.u.put(&laid)?;
                let now = self.gave(&watched)?;
                let named = self
                    .first(&watched, clean, &now, &vec![false; n])?
                    .map(|x| x.0);
                return Ok(Some((i, named == Some(i))));
            }
        }
        Ok(None)
    }

    /// Whether the check sees the planted fault: by the lowest bit of their numbers, two items or
    /// requests side by side are never watched together.
    fn seen(&mut self, clean: &[Piece]) -> R<Planted> {
        let mut said = Planted::Alone;
        for run in self.items.watched().into_iter().take(2) {
            let (watched, strict) = (&run.items, vec![false; run.items.len()]);
            let mut others = self.plain_others(watched)?;
            // What the launches find with the fault in place: a moved table's pointer finds the
            // changed words at other rows, and a launch may form an address from them.
            let (moved, turned) = (self.u.moves(), self.turned(&others.words)?);
            let found = if moved {
                others.words.clone()
            } else {
                [&others.words[..], &turned].concat()
            };
            if !found.is_empty() && self.u.takes(&found, moved)?.is_err() {
                others.words.clear();
            }
            if others.numbers.is_empty() && others.words.is_empty() {
                continue;
            }
            // A right kernel keeps its bits beside this fill, so a difference is the pointer's.
            let fill = if run.or_not_finite(Fill::Nan) == strict {
                Fill::Nan
            } else {
                Fill::Other
            };
            let mut gave = vec![];
            for fill in [None, Some(fill)] {
                match self.run(&others, fill, true)? {
                    Ran::Whole => gave.push(self.gave(watched)?),
                    Ran::Stopped(why) if matches!(said, Planted::Alone) => {
                        said = Planted::Stopped(why)
                    }
                    Ran::Stopped(_) => {}
                }
            }
            let [was, now] = &gave[..] else { continue };
            if self.first(watched, was, now, &strict)?.is_some() {
                return Ok(Planted::Caught);
            }
            // The step's last row reads behind it with the fault, where no run changes a byte:
            // wrong or right, it tells nothing. So it is where one request has two rows and its
            // text two tokens: the first row looks at one key, and that has all the weight whatever
            // the query is.
            let by = if moved { self.u.moved_by() } else { 0 };
            let rows = 0..watched.len();
            let in_the_step =
                |i: usize| i.checked_add_signed(by).is_some_and(|k| rows.contains(&k));
            let telling: Vec<bool> = (0..watched.len())
                .map(|i| watched[i] && in_the_step(i))
                .collect();
            if !telling.contains(&true) {
                if matches!(said, Planted::Alone) {
                    said = Planted::Idle;
                }
                continue;
            }
            // Two runs that agree on a wrong result of any other row are no idle ones.
            let mut right = !matches!(said, Planted::Missed);
            for x in [was, now] {
                right = right && self.first(&telling, clean, x, &strict)?.is_none();
            }
            said = if right {
                Planted::Idle
            } else {
                Planted::Missed
            };
        }
        Ok(said)
    }
}

/// **The check on unit `u` with the items `items`**, whose inputs lie in `read` as they stand
/// there; `nobodys` are those of them that no item goes by, and `free` the bytes that it may write
/// and does not read. Every byte that it changed is put back.
///
/// # Errors
/// The run is broken: the unit's own errors, or an item whose bytes lie outside `read` and `free`.
pub fn ask<U: Unit>(
    u: &mut U,
    items: &Items,
    read: &[Span],
    nobodys: &[Span],
    free: &[Span],
) -> R<Answer> {
    if items.gives.iter().all(Vec::is_empty) {
        return Ok(Answer::NotAsked("the unit has no output".into()));
    }
    let kept = u.get(&joined(read.iter().chain(free).copied().collect()))?;
    let mut before = u.get(read)?;
    before.sort_unstable_by_key(|b| b.0);
    let mut check = Check {
        u: &mut *u,
        items,
        before,
        free,
        since: None,
        sparing: true,
        astray: false,
        offered: BTreeMap::new(),
        made: 0,
    };
    let mut answer = check.asked(nobodys);
    if answer.is_ok() {
        check.look(&joined(read.to_vec()))?;
        if check.astray {
            // The answer is worth nothing: it is asked again, and each run begins from all of the
            // step's bytes. That a unit writes where it may not is the memory check's to say.
            (check.since, check.sparing) = (None, false);
            answer = check.asked(nobodys);
        }
    }
    // On a GPU that has died the bytes cannot be put back either: what is told is the error that
    // came first.
    let back = u.put(&kept);
    let answer = answer?;
    back?;
    Ok(answer)
}
