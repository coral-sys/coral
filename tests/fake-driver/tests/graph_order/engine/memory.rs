//! **Does a unit keep to its contract's memory?** One unit of a served plan is run three times on
//! the same inputs, on the plan's own buffers. Before each run every byte of the step's storage
//! that is no input and no table holds the run's fill ([`FILLS`]). Three questions are answered
//! from these runs by equality alone; which result is right is the oracle's question and not asked
//! here.
//!
//! | question | a fault is |
//! |---|---|
//! | [`Fault::Stray`]: does it write only where its launches may? | a byte outside that is no longer what it was |
//! | [`Fault::Unwritten`]: does it write each byte that it claims? | an output byte that is the fill after every run |
//! | [`Fault::Follows`]: does it read only what the contract names? | an output byte that is another one after another fill |
//!
//! Outputs that the contract claims are compared, and nothing else that a launch may write: so the
//! kernels' error word needs no name on a list. An output that is written in place starts as its
//! input, so a row left alone there is seen by the oracle alone.
//!
//! In the pool of pages two kinds of cell are filled. **One that no contract names** in the step's
//! own pages, such as the end of a request's last page, holds what the page's earlier owner left, a
//! NaN too: it takes every fill, and the results have to be the same bits. A kernel that loads it
//! and counts on a weight of 0 gives NaN there, since 0 times NaN is NaN. One that the contract
//! says a launch reads, and no port names, takes the finite fills alone; what a NaN and an infinity
//! do there is a question of its own ([`masked`]), with the same answer: no bit of a result may
//! hang on it. The same is asked of the row that a result goes to.
use super::own::{Ran, OWN_WORDS};
use super::ranges::{blocks_in, bytes as total, joined, Span, BLOCK};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::iter;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub type R<T> = Result<T, String>;

fn to_usize(x: u64) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

/// What the server holds a range for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Held {
    /// The step's buffers: a unit's inputs, results and scratch.
    Storage,
    /// The pool of pages, and the store of states.
    Pool,
    /// The tables that no step writes, and the weights.
    Still,
}

/// What is changed in a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edit {
    /// Launch `launch` is left out.
    Leave { launch: usize },
    /// Pointer slot `slot` of launch `launch` is moved by `by` bytes.
    Pointer { launch: usize, slot: usize, by: i64 },
}

/// **One unit at one setting, as the checks need it.** The engine part gives it on a GPU, the tests
/// on host memory. Spans may overlap; each list may be in any order.
pub trait Unit {
    /// Its name in the result.
    fn name(&self) -> String;
    /// Whether it claims to write each byte of [`Unit::outputs`]. A contract that states no value
    /// says where its launches may write and not that they do: a byte that stays the fill is no
    /// fault then. It has no answer of its own here: a unit that hands the others on and forgets
    /// this one would be asked the wrong question.
    fn claims_each_byte(&self) -> bool;
    /// Its launches.
    fn launches(&self) -> usize;
    /// All that the server holds, with a name for each range.
    fn held(&self) -> Vec<(Held, String, Span)>;
    /// The live bytes of its input ports, and the index words that a view, a fact or an argument
    /// reads. They are never filled.
    fn inputs(&self) -> Vec<Span>;
    /// The live bytes of its outputs.
    fn outputs(&self) -> Vec<Span>;
    /// All that its launches may write.
    fn may_write(&self) -> Vec<Span>;
    /// What its launches read and no contract names, written by none of them.
    fn unnamed(&self) -> Vec<Span>;
    /// The pages, and in them every layer's part, that the step's own requests hold; empty for a
    /// unit that reads nothing of the pool.
    ///
    /// # Errors
    /// What the engine gives.
    fn own_pages(&self) -> R<Vec<Span>>;
    /// The tables that the step uploads, each whole: also those that the contract does not name. A
    /// run that others are held against, or that is to show what the unit does with a bad input,
    /// has the step's own words there: a fill would be the same word in each, and a kernel that
    /// goes by such a table would meet none of the step's.
    fn uploaded(&self) -> Vec<Span>;
    /// Reads `x` in pieces, in order.
    fn get_each(&mut self, x: &[Span], f: &mut dyn FnMut(Span, &[u8]) -> R<()>) -> R<()>;
    /// The bytes of `x` with their places, piece by piece in order. One that has GPUs brings those
    /// of all of them at once.
    ///
    /// # Errors
    /// What the engine gives.
    fn get_all(&mut self, x: &[Span]) -> R<Vec<(Span, Vec<u8>)>> {
        let mut out = Vec::new();
        self.get_each(x, &mut |at, bytes| {
            out.push((at, bytes.to_vec()));
            Ok(())
        })?;
        Ok(out)
    }
    /// [`mark`] of each piece of `x`, in order. One that has a GPU brings the next piece while it
    /// works on this one.
    ///
    /// # Errors
    /// What the engine gives.
    fn marked(&mut self, x: &[Span]) -> R<Vec<(Span, u64)>> {
        let mut out = Vec::new();
        self.get_each(x, &mut |at, bytes| {
            out.push((at, mark(bytes)));
            Ok(())
        })?;
        Ok(out)
    }
    /// **`odd` of all bytes of `x`**, some at a time that lie together, with their span: the places
    /// among them that are not right. The addresses of those, by GPU, in the order of `x`. One that
    /// has GPUs asks several threads, each for bytes that it alone looks at.
    ///
    /// # Errors
    /// What the engine and `odd` give.
    fn odd_ones(&mut self, x: &[Span], odd: &Odd<'_>) -> R<Vec<(usize, u64)>> {
        let mut out = vec![];
        self.get_each(x, &mut |at, bytes| {
            out.extend(
                odd(at, bytes)?
                    .into_iter()
                    .map(|k| (at.gpu, at.at + k as u64)),
            );
            Ok(())
        })?;
        Ok(out)
    }
    /// Writes `bytes` from `at` on.
    fn put(&mut self, gpu: usize, at: u64, bytes: &[u8]) -> R<()>;
    /// Writes each of `x`, in order. One that has a GPU gives them to it together.
    ///
    /// # Errors
    /// As [`Unit::put`].
    fn put_all(&mut self, x: &[(Span, Vec<u8>)]) -> R<()> {
        x.iter()
            .try_for_each(|(s, bytes)| self.put(s.gpu, s.at, bytes))
    }
    /// Every byte of `x` becomes `byte`.
    fn fill(&mut self, x: &[Span], byte: u8) -> R<()>;
    /// Fills what a GPU keeps from launch to launch beside its memory, a work group's local memory,
    /// with `byte`, now and before each launch of the next run; `false` where nothing does that.
    /// Without the later fills a launch after the first finds what the one before it left, the same
    /// in every run, and a kernel that reads that first is not seen.
    fn fill_local(&mut self, byte: u8) -> R<bool>;
    /// Runs the unit and waits for it.
    fn run(&mut self, edit: Option<Edit>) -> R<Ran>;
}

/// **What the free bytes hold before each run.** NaN in f32, bf16, f16 and FP8, and -1; 0; and a
/// large finite number of each of the four, over 1e36 in f32 and bf16. A sum follows the first, a
/// `max` that passes over a NaN one of the others, a comparison the last.
pub const FILLS: [u8; 3] = [0xff, 0x00, LARGE];
/// Those of [`FILLS`] that are finite, for the pool: by run.
const IN_POOL: [u8; 3] = [0x00, 0x00, LARGE];
/// 0x7f would be NaN in f16 and FP8 (E4M3).
const LARGE: u8 = 0x7b;

/// What a run did wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Fault {
    /// It wrote where no launch of the unit may.
    Stray,
    /// A byte of an output was written in no run.
    Unwritten,
    /// A byte of an output follows bytes that the contract does not name.
    Follows,
}

/// The first place of a fault in one range, and how many bytes of it there are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    pub fault: Fault,
    /// The name of the range that the server holds, or `outputs`.
    pub range: String,
    pub gpu: usize,
    pub at: u64,
    pub bytes: u64,
}

/// **The answer for one unit**: what was asked, so that nothing asked reads as nothing wrong, and
/// what was found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Answer {
    /// Bytes that no launch may write and that were compared after each run: the storage, and the
    /// filled part of the pool.
    pub beside: u64,
    /// Bytes of the rest of the pool, the tables and the weights, compared once after the last run.
    /// A fault there names the first byte of a piece, and counts pieces.
    pub kept: u64,
    /// Bytes of outputs that were compared between the runs.
    pub outputs: u64,
    /// Of those, the bytes that are an input too: a row that is left alone there is not seen here.
    pub in_place: u64,
    /// Whether local memory was filled before each run.
    pub local: bool,
    /// Bytes in the step's own pages that are no input, and that were filled: those that nobody
    /// names, beside those that the unit reads, and those that the contract says a launch may read,
    /// as where it takes each page whole.
    pub own_pages: u64,
    /// Bytes that a launch reads, that no contract names, and that were filled.
    pub unnamed: u64,
    pub found: Vec<Found>,
}

impl Answer {
    /// Whether nothing was found.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.found.is_empty()
    }

    fn add(&mut self, fault: Fault, range: &str, gpu: usize, at: u64) {
        match self
            .found
            .iter_mut()
            .find(|f| (f.fault, f.range.as_str(), f.gpu) == (fault, range, gpu))
        {
            Some(f) => (f.at, f.bytes) = (f.at.min(at), f.bytes + 1),
            None => self.found.push(Found {
                fault,
                range: range.to_string(),
                gpu,
                at,
                bytes: 1,
            }),
        }
    }
}

/// The bytes of `x` that are not in `y`, whatever their order and overlap.
fn without(x: Vec<Span>, y: Vec<Span>) -> Vec<Span> {
    super::ranges::without(&joined(x), &joined(y))
}

/// How far beside a cell that a unit reads its own pages are filled: more than one layer's keys or
/// values in a page have. The rest of a page is other layers', and what lies so near of it is
/// filled and put back too.
const EDGE: u64 = 1 << 16;

/// The bytes of `pages` that are not in `named`, up to [`EDGE`] from one that is.
fn edges(pages: Vec<Span>, named: Vec<Span>) -> Vec<Span> {
    let wide = |s: &Span| {
        let at = s.at.saturating_sub(EDGE);
        Span {
            at,
            bytes: s.end() + EDGE - at,
            ..*s
        }
    };
    let near = both(pages.clone(), named.iter().map(wide).collect());
    without(near, named)
}

/// The bytes that are in both.
fn both(x: Vec<Span>, y: Vec<Span>) -> Vec<Span> {
    super::ranges::both(&joined(x), &joined(y))
}

/// Which of some bytes, that lie together at a span, are not what they have to be: their places
/// among them, in order.
pub type Odd<'o> = dyn Fn(Span, &[u8]) -> R<Vec<usize>> + Sync + 'o;

/// **The addresses of the bytes of `x` that `odd` finds not right** ([`Unit::odd_ones`]), each byte
/// looked at: fewer or more than were asked for are an error, for a comparison that passes some
/// over finds nothing in them.
fn odd_in(u: &mut impl Unit, x: &[Span], odd: &Odd<'_>) -> R<Vec<(usize, u64)>> {
    let seen = AtomicU64::new(0);
    let out = u.odd_ones(x, &|at, bytes| {
        if at.bytes != bytes.len() as u64 {
            return Err(format!("{} bytes for {at:x?}", bytes.len()));
        }
        seen.fetch_add(at.bytes, Relaxed);
        odd(at, bytes)
    })?;
    if seen.into_inner() != total(x) {
        return Err(format!(
            "{}: compared other bytes than were asked for",
            u.name()
        ));
    }
    Ok(out)
}

/// **A number of `bytes` that one changed word always changes**: of each block, in their order,
/// [`mark_of`].
pub fn mark(bytes: &[u8]) -> u64 {
    of_blocks(bytes.len(), bytes.chunks(BLOCK).map(mark_of))
}

/// [`mark`] of `bytes` bytes whose blocks have the marks `all`. No step loses anything, and the
/// place of a block counts.
fn of_blocks(bytes: usize, all: impl Iterator<Item = u64>) -> u64 {
    all.fold(bytes as u64, |all, x| {
        (all ^ x).wrapping_mul(BY).rotate_left(31)
    })
}

/// [`mark`] of each of `pieces`, as [`blocks_in`] has them.
///
/// # Errors
/// What `read` gives.
pub fn marks_in(
    pieces: &[(usize, usize)],
    threads: usize,
    read: &(dyn Fn(usize, &mut [u8]) -> R<()> + Sync),
) -> R<Vec<u64>> {
    let all = blocks_in(pieces, threads, read, &|_, _, block| Ok(mark_of(block)))?;
    let of = |((_, n), marks): (&(usize, usize), Vec<u64>)| of_marks(*n, marks);
    Ok(pieces.iter().zip(all).map(of).collect())
}

/// [`mark`] of `bytes` bytes, by [`mark_of`] of each block of them.
pub fn of_marks(bytes: usize, marks: Vec<u64>) -> u64 {
    of_blocks(bytes, marks.into_iter())
}

const BY: u64 = 0x9e37_79b9_7f4a_7c15;

/// [`mark`] of one block. Words of a fixed size: with `chunks(8)` it is three times as slow.
pub fn mark_of(bytes: &[u8]) -> u64 {
    let mut lanes = [BY; 8];
    let mut step = |block: &[u8; 64]| {
        for (k, lane) in lanes.iter_mut().enumerate() {
            let word = u64::from_le_bytes(std::array::from_fn(|i| block[k * 8 + i]));
            *lane = (*lane ^ word).wrapping_mul(BY).rotate_left(29);
        }
    };
    let (whole, rest) = bytes.as_chunks::<64>();
    whole.iter().for_each(&mut step);
    let mut last = [0; 64];
    last[..rest.len()].copy_from_slice(rest);
    step(&last);
    lanes.iter().fold(bytes.len() as u64, |all, x| {
        (all ^ x).wrapping_mul(BY).rotate_left(31)
    })
}

/// **The marks of `x`**, a piece at a time: two calls give the same numbers where nothing changed.
///
/// # Errors
/// What the engine gives, and bytes that it left out.
pub fn marks(u: &mut impl Unit, x: &[Span]) -> R<Vec<(Span, u64)>> {
    let out = u.marked(x)?;
    if out.iter().map(|(s, _)| s.bytes).sum::<u64>() != total(x) {
        return Err(format!(
            "{}: read other bytes than were asked for",
            u.name()
        ));
    }
    Ok(out)
}

/// What [`Marked`] asks of a memory.
pub trait ByteAccess {
    /// [`mark`] of each piece of `x`, in order; two calls cut `x` alike.
    ///
    /// # Errors
    /// What the engine gives.
    fn marked(&mut self, x: &[Span]) -> R<Vec<(Span, u64)>>;
    /// The byte at `at`.
    ///
    /// # Errors
    /// As [`ByteAccess::marked`].
    fn one(&mut self, at: Span) -> R<u8>;
    /// The byte at `at` becomes `x`.
    ///
    /// # Errors
    /// As [`ByteAccess::marked`].
    fn set_one(&mut self, at: Span, x: u8) -> R<()>;
}

/// Places as they were asked for at one time, and the mark of each stretch of them.
type Watched = (Vec<Span>, Vec<(Span, u64)>);

/// **Memory that nobody may write for a while, by its marks**: over one step what no unit of it may
/// write of the pool and the tables, and over a whole run the weights, which no step may write.
/// They are most of what a GPU holds, so reading them around each step would take more of a run
/// than all its checks.
#[derive(Default)]
pub struct Marked {
    /// Each part as it was first asked for, with its marks.
    parts: Vec<Watched>,
}

impl Marked {
    /// `x` is watched from now on, but for what is watched already.
    ///
    /// # Errors
    /// What the engine gives, and bytes that it left out.
    pub fn watch(&mut self, u: &mut impl ByteAccess, x: &[Span]) -> R<()> {
        let new = super::ranges::without(&joined(x.to_vec()), &self.spans());
        if new.is_empty() {
            return Ok(());
        }
        let marks = u.marked(&new)?;
        if marks.iter().map(|m| m.0.bytes).sum::<u64>() != total(&new) {
            return Err("the memory that nobody may write was read in part".into());
        }
        self.parts.push((new, marks));
        Ok(())
    }

    /// What is watched.
    pub fn spans(&self) -> Vec<Span> {
        joined(self.parts.iter().flat_map(|p| p.0.clone()).collect())
    }

    /// **The pieces that have changed.** First one byte is changed by hand: a comparison that does
    /// not see it ends the run.
    ///
    /// # Errors
    /// That, nothing to watch, and what the engine gives.
    pub fn changed(&self, u: &mut impl ByteAccess) -> R<Vec<Span>> {
        let last = *self
            .parts
            .last()
            .and_then(|p| p.1.last())
            .ok_or("nothing is watched")?;
        let byte = Span { bytes: 1, ..last.0 };
        let kept = u.one(byte)?;
        u.set_one(byte, !kept)?;
        let with = u.marked(&[last.0]);
        u.set_one(byte, kept)?;
        match with?[..] {
            [now] if now.0 == last.0 && now.1 != last.1 => {}
            _ => {
                return Err(
                    "a byte changed by hand in memory that nobody may write was not seen".into(),
                );
            }
        }
        let mut out = vec![];
        for (x, was) in &self.parts {
            let now = u.marked(x)?;
            if now.iter().map(|m| m.0).ne(was.iter().map(|m| m.0)) {
                return Err("the memory that nobody may write was read in other pieces".into());
            }
            out.extend(
                was.iter()
                    .zip(now)
                    .filter(|(a, b)| **a != *b)
                    .map(|(a, _)| a.0),
            );
        }
        Ok(out)
    }
}

/// The bytes of `x`, by their first address.
fn bytes_of(u: &mut impl Unit, x: &[Span]) -> R<Vec<(Span, Vec<u8>)>> {
    let out = u.get_all(x)?;
    if out.iter().map(|(s, _)| s.bytes).sum::<u64>() != total(x) {
        return Err(format!(
            "{}: read other bytes than were asked for",
            u.name()
        ));
    }
    Ok(out)
}

/// The bytes of a unit, sorted by what is done with them.
struct Sorted {
    held: Vec<(Held, String, Span)>,
    /// Bytes of the storage that take a run's fill: no input and no table.
    free: Vec<Span>,
    /// Bytes of the pool that take a finite fill: read, and named by no contract; and outputs there
    /// that are no input.
    pool: Vec<Span>,
    /// Bytes of the step's own pages that nobody names: part of `free`, for they take each fill.
    own: Vec<Span>,
    /// Those of the step's own pages that a launch may read and that are no input: part of `pool`.
    own_read: Vec<Span>,
    /// Those of both that no launch may write: they hold the fill after a run too.
    beside: Vec<Span>,
    pool_beside: Vec<Span>,
    /// Inputs in the storage that no launch may write: they stay as they were.
    read: Vec<Span>,
    /// Inputs that a launch may write over.
    over: Vec<Span>,
    /// What nobody fills and no launch may write: the rest of the pool, the tables and the weights.
    kept: Vec<Span>,
    outputs: Vec<Span>,
    in_place: Vec<Span>,
    /// Whether the unit claims to write each byte of the outputs.
    each_byte: bool,
}

impl Sorted {
    fn of(u: &impl Unit) -> R<Sorted> {
        let held = u.held();
        let of = |kind: Held| {
            held.iter()
                .filter(|h| h.0 == kind)
                .map(|h| h.2)
                .collect::<Vec<Span>>()
        };
        let (storage, pool, still) = (of(Held::Storage), of(Held::Pool), of(Held::Still));
        let (inputs, may, unnamed, outputs) =
            (u.inputs(), u.may_write(), u.unnamed(), joined(u.outputs()));
        let name = u.name();
        if outputs.is_empty() {
            return Err(format!("{name}: no byte of an output, so nothing to ask"));
        }
        let all: Vec<Span> = held.iter().map(|h| h.2).collect();
        for (what, x) in [
            ("an input", &inputs),
            ("what it may write", &may),
            ("what it reads", &unnamed),
        ] {
            if let Some(s) = without(x.clone(), all.clone()).first() {
                return Err(format!(
                    "{name}: {what} is no memory that the server holds: {s:x?}"
                ));
            }
        }
        if let Some(s) = without(outputs.clone(), may.clone()).first() {
            return Err(format!(
                "{name}: an output that no launch may write: {s:x?}"
            ));
        }
        let named = both(
            [inputs.clone(), may.clone(), unnamed.clone()].concat(),
            pool.clone(),
        );
        let pages = both(u.own_pages()?, pool.clone());
        let own_read = without(both(unnamed.clone(), pages.clone()), inputs.clone());
        let own = edges(pages, named);
        let free = [without(storage.clone(), inputs.clone()), own.clone()].concat();
        let in_pool = both([unnamed, outputs.clone()].concat(), pool.clone());
        let in_pool = without(in_pool, inputs.clone());
        let rest = without(
            [pool, still].concat(),
            [in_pool.clone(), own.clone()].concat(),
        );
        Ok(Sorted {
            held,
            beside: without(free.clone(), may.clone()),
            pool_beside: without(in_pool.clone(), may.clone()),
            read: without(both(inputs.clone(), storage), may.clone()),
            over: both(inputs.clone(), may.clone()),
            kept: without(rest, may),
            in_place: both(outputs.clone(), inputs),
            free,
            own,
            own_read,
            pool: in_pool,
            outputs,
            each_byte: u.claims_each_byte(),
        })
    }

    /// What run `n` puts at a byte of an output that starts as no input.
    fn fill(&self) -> impl Fn(Span, u64, usize) -> u8 {
        let in_pool = joined(self.pool.clone());
        move |s: Span, at: u64, n: usize| {
            let pool = in_pool
                .iter()
                .any(|p| p.gpu == s.gpu && p.at <= at && at < p.end());
            if pool {
                IN_POOL[n]
            } else {
                FILLS[n]
            }
        }
    }

    /// The name of what the server holds at `at`.
    fn name(&self, gpu: usize, at: u64) -> &str {
        let has = |s: &Span| s.gpu == gpu && s.at <= at && at < s.end();
        self.held
            .iter()
            .find(|(_, _, s)| has(s))
            .map_or("held", |(_, n, _)| n)
    }
}

/// What a unit's memory was before the first run, and how it is made ready for the next one. It is
/// put back on every way out: where a check breaks off, after an error of a run say, by [`Drop`].
struct Runs<'u, U: Unit> {
    u: &'u mut U,
    by: Sorted,
    /// Every byte that a run changes by right or by a fill, and the storage's inputs, as they were;
    /// in order, and joined.
    before: Vec<(Span, Vec<u8>)>,
    /// Whether it stands as it was: nothing was filled yet, or all was put back.
    back: bool,
}

impl<U: Unit> Drop for Runs<'_, U> {
    fn drop(&mut self) {
        if !self.back {
            // An error is on its way out already. A GPU that takes no bytes any more gives the next
            // one to whoever goes on.
            drop(self.put_back());
        }
    }
}

impl<U: Unit> Runs<'_, U> {
    /// The bytes of `s` that start as an input, by their addresses, as they were before the first
    /// run.
    fn in_place_was(&self, s: Span) -> R<Vec<(u64, Vec<u8>)>> {
        both(vec![s], self.by.in_place.clone())
            .into_iter()
            .map(|p| Ok((p.at, self.was(p)?)))
            .collect()
    }

    /// What `s` held before the first run.
    fn was(&self, s: Span) -> R<Vec<u8>> {
        Ok(stood(&self.before, s)?.concat())
    }

    /// The memory before run `n`: the inputs as they were, and the fill in every free byte.
    fn set(&mut self, n: usize) -> R<()> {
        self.back = false;
        let over: Vec<_> = self
            .by
            .over
            .iter()
            .map(|s| Ok((*s, self.was(*s)?)))
            .collect::<R<_>>()?;
        self.u.put_all(&over)?;
        self.u.fill(&self.by.free, FILLS[n])?;
        self.u.fill(&self.by.pool, IN_POOL[n])
    }

    fn run(&mut self, n: usize, edit: Option<Edit>) -> R<()> {
        self.set(n)?;
        self.u.run(edit)?.whole()
    }

    /// The outputs' bytes as they lie now.
    fn outputs(&mut self) -> R<Vec<(Span, Vec<u8>)>> {
        bytes_of(self.u, &self.by.outputs)
    }

    /// Whether each byte that no launch may write is still what [`Runs::set`] put there for run
    /// `n`.
    fn beside(&mut self, n: usize, answer: &mut Answer) -> R<()> {
        let mut odd: Vec<(usize, u64)> = Vec::new();
        for (spans, fill) in [
            (&self.by.beside, FILLS[n]),
            (&self.by.pool_beside, IN_POOL[n]),
        ] {
            let filled = [fill; AT_ONCE];
            odd.extend(odd_in(self.u, spans, &|_, bytes| {
                Ok(unlike(bytes, |_| &filled))
            })?);
        }
        let before = &self.before;
        odd.extend(odd_in(self.u, &self.by.read, &|s, bytes| {
            other_than(before, s, bytes)
        })?);
        for (gpu, at) in odd {
            answer.add(Fault::Stray, self.by.name(gpu, at), gpu, at);
        }
        Ok(())
    }

    /// All that the runs changed by right is put back.
    fn put_back(&mut self) -> R<()> {
        self.back = true;
        self.u.put_all(&self.before)
    }
}

/// What `s` held, of the bytes `before` in the order of their places: piece by piece, all of it.
fn stood(before: &[(Span, Vec<u8>)], s: Span) -> R<Vec<&[u8]>> {
    let first = before.partition_point(|(b, _)| (b.gpu, b.end()) <= (s.gpu, s.at));
    let (mut out, mut at) = (vec![], s.at);
    for (b, bytes) in before[first..]
        .iter()
        .take_while(|(b, _)| b.gpu == s.gpu && b.at < s.end())
    {
        let (from, to) = (b.at.max(s.at), b.end().min(s.end()));
        if from != at {
            break;
        }
        out.push(&bytes[to_usize(from - b.at)..to_usize(to - b.at)]);
        at = to;
    }
    if at == s.end() {
        Ok(out)
    } else {
        Err(format!("{s:x?} was not read before the first run"))
    }
}

/// The places of `bytes`, that lie at `s`, that are not as they were `before`.
///
/// # Errors
/// A byte of `s` that `before` does not have.
pub fn other_than(before: &[(Span, Vec<u8>)], s: Span, bytes: &[u8]) -> R<Vec<usize>> {
    let (mut out, mut from) = (vec![], 0);
    for was in stood(before, s)? {
        let is = &bytes[from..from + was.len()];
        out.extend(unlike(is, |k| &was[k..]).into_iter().map(|k| from + k));
        from += was.len();
    }
    Ok(out)
}

/// So many bytes are compared as one: a step's storage is gigabytes, and a right run leaves all of
/// it as it was.
const AT_ONCE: usize = 4_096;

/// The places of `bytes` that are not as `want` has them from a place on, which gives the rest of
/// them or at least [`AT_ONCE`].
pub fn unlike<'w>(bytes: &[u8], want: impl Fn(usize) -> &'w [u8]) -> Vec<usize> {
    let mut out = vec![];
    for (k, block) in bytes.chunks(AT_ONCE).enumerate() {
        let first = k * AT_ONCE;
        let right = &want(first)[..block.len()];
        if block != right {
            let odd = block
                .iter()
                .zip(right)
                .enumerate()
                .filter(|(_, (x, y))| x != y);
            out.extend(odd.map(|(i, _)| first + i));
        }
    }
    out
}

/// `u` ready to run: its bytes are read first, so that they can be put back.
fn ready<U: Unit>(u: &mut U) -> R<Runs<'_, U>> {
    let by = Sorted::of(u)?;
    let read = joined(
        [
            by.free.clone(),
            by.pool.clone(),
            u.may_write(),
            by.read.clone(),
        ]
        .concat(),
    );
    let mut before: Vec<(Span, Vec<u8>)> = bytes_of(u, &read)?;
    before.sort_by_key(|(s, _)| *s);
    Ok(Runs {
        u,
        by,
        before,
        back: true,
    })
}

/// Which bytes of the outputs differ between the runs, `all` in the order of [`FILLS`].
fn compared(by: &Sorted, all: &[Vec<(Span, Vec<u8>)>], answer: &mut Answer) {
    let Some((first, others)) = all.split_first() else {
        return;
    };
    let fill = by.fill();
    for (k, (s, bytes)) in first.iter().enumerate() {
        for i in differ(
            bytes,
            &others.iter().map(|o| &o[k].1[..]).collect::<Vec<_>>(),
        ) {
            let at = s.at + i as u64;
            let filled = |(n, o): (usize, &Vec<(Span, Vec<u8>)>)| o[k].1[i] == fill(*s, at, n);
            match all.iter().enumerate().all(filled) {
                true if by.each_byte => answer.add(Fault::Unwritten, "outputs", s.gpu, at),
                true => {}
                false => answer.add(Fault::Follows, "outputs", s.gpu, at),
            }
        }
    }
}

/// The places at which one of `others`, each as long as `one`, has another byte than `one`, in
/// order.
pub fn differ<'b>(one: &'b [u8], others: &'b [&'b [u8]]) -> impl Iterator<Item = usize> + 'b {
    (0..one.len()).step_by(AT_ONCE).flat_map(move |from| {
        let mut block = from..one.len().min(from + AT_ONCE);
        if others
            .iter()
            .all(|o| o[block.clone()] == one[block.clone()])
        {
            block.end = from;
        }
        block
            .filter(|i| others.iter().any(|o| o[*i] != one[*i]))
            .collect::<Vec<_>>()
    })
}

/// **The three questions of unit `u`.** Its memory is put back after them.
///
/// # Errors
/// A unit without an output, spans that the server does not hold, and what the engine gives.
pub fn ask<U: Unit>(u: &mut U) -> R<Answer> {
    asked(u, None)
}

/// [`ask`] with `edit` in each run: a control, in which something has to be found.
///
/// # Errors
/// As [`ask`].
pub fn asked<U: Unit>(u: &mut U, edit: Option<Edit>) -> R<Answer> {
    answer(u, edit, None)
}

/// **[`ask`] that looks, of the pool, the tables and the weights, at `near` alone**: they may be 60
/// GB, and each unit reads them twice. Whoever calls it compares the rest once for all units of a
/// step ([`marks`]); `near` is what the step's other units may write there, which that comparison
/// cannot see.
///
/// # Errors
/// As [`ask`].
pub fn ask_near<U: Unit>(u: &mut U, near: &[Span]) -> R<Answer> {
    answer(u, None, Some(near))
}

/// **[`ask_near`] with `words` in the place of the unit's own**: all of its questions, after each
/// fill, as a step that has these words is asked. The words are numbers of its inputs, with which
/// it writes and reads where it did. The unit's own are back after it, whatever came of it.
///
/// # Errors
/// As [`ask`].
pub fn ask_near_with<U: Unit>(u: &mut U, near: &[Span], words: &[(Span, Vec<u8>)]) -> R<Answer> {
    let own = bytes_of(u, &words.iter().map(|w| w.0).collect::<Vec<_>>())?;
    let answer = u.put_all(words).and_then(|()| ask_near(u, near));
    u.put_all(&own)?;
    answer
}

/// What a unit does beside numbers that somebody laid ([`beside_numbers`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ByHand {
    /// It writes every byte of its results and nothing else, and no result follows what lies beside
    /// its inputs.
    Right,
    /// What it did otherwise.
    Wrong(String),
    /// Nothing was found, and it may have done nothing at all: why nobody would see that.
    Unseen(&'static str),
}

/// **Whether the unit is right in its memory with `words` in the place of its own**, asked as fully
/// as a step that has them ([`ask_near_with`]): a kernel that ends early there, or takes a number
/// from beside its inputs into its own result, is told as one that writes elsewhere is. `items` are
/// its results that start as an input, by item: no fill can stand there, so each has to change
/// ([`unchanged`]).
///
/// # Errors
/// As [`ask`].
pub fn beside_numbers<U: Unit>(
    u: &mut U,
    near: &[Span],
    items: &[Vec<Span>],
    words: &[(Span, Vec<u8>)],
) -> R<ByHand> {
    if !u.claims_each_byte() {
        return Ok(ByHand::Unseen(
            "its contract does not claim that it writes a result",
        ));
    }
    let answer = match ask_near_with(u, near, words) {
        Err(why) if why.contains(OWN_WORDS) => {
            return Ok(ByHand::Unseen(
                "the unit makes itself a word that is out of its range, and its launches stop there",
            ));
        }
        answer => answer?,
    };
    if let Some(f) = answer.found.first() {
        return Ok(ByHand::Wrong(format!(
            "{:?}: {} bytes in {} from {:x} on, GPU {}",
            f.fault, f.bytes, f.range, f.at, f.gpu
        )));
    }
    if answer.in_place > 0 && (items.is_empty() || !unchanged(u, items, words, None)?.is_empty()) {
        return Ok(ByHand::Unseen(
            "a result that starts as an input is what it was",
        ));
    }
    Ok(ByHand::Right)
}

/// What is asked of one run by [`after_each_fill`]: the fill, and the bytes of each range.
pub type Look<'l> = dyn FnMut(u8, &[Vec<u8>]) -> R<()> + 'l;

/// **What stands in each of `at` after the unit, once for each of [`FILLS`]**: the unit runs on its
/// inputs, and `look` is given the fill that stood there before, with the bytes. For scratch by
/// which no output goes, so that no other question looks at it. The unit's memory is put back.
///
/// # Errors
/// A range that takes no fill, as an input or a page; what `look` says, and what the engine gives.
pub fn after_each_fill<U: Unit>(u: &mut U, at: &[Span], look: &mut Look<'_>) -> R<()> {
    let mut runs = ready(u)?;
    if let Some(s) = without(at.to_vec(), runs.by.free.clone()).first() {
        return Err(format!(
            "{}: {s:x?} takes no fill before a run",
            runs.u.name()
        ));
    }
    for (n, fill) in FILLS.into_iter().enumerate() {
        runs.run(n, None)?;
        let one = |x: &Span| {
            Ok(bytes_of(runs.u, &[*x])?
                .into_iter()
                .flat_map(|x| x.1)
                .collect::<Vec<u8>>())
        };
        let is = at.iter().map(one).collect::<R<Vec<_>>>()?;
        look(fill, &is)?;
    }
    runs.put_back()
}

fn answer<U: Unit>(u: &mut U, edit: Option<Edit>, near: Option<&[Span]>) -> R<Answer> {
    let mut runs = ready(u)?;
    let kept = match near {
        None => runs.by.kept.clone(),
        Some(near) => both(runs.by.kept.clone(), near.to_vec()),
    };
    let before = marks(runs.u, &kept)?;
    let mut answer = Answer {
        beside: total(&runs.by.beside) + total(&runs.by.pool_beside) + total(&runs.by.read),
        kept: total(&kept),
        outputs: total(&runs.by.outputs),
        in_place: total(&runs.by.in_place),
        local: true,
        own_pages: total(&runs.by.own) + total(&runs.by.own_read),
        unnamed: total(&joined(runs.u.unnamed())),
        found: vec![],
    };
    let mut all = Vec::new();
    for (n, fill) in FILLS.into_iter().enumerate() {
        runs.set(n)?;
        answer.local &= runs.u.fill_local(fill)?;
        runs.u.run(edit)?.whole()?;
        runs.beside(n, &mut answer)?;
        all.push(runs.outputs()?);
    }
    compared(&runs.by, &all, &mut answer);
    for ((s, was), (_, is)) in before.iter().zip(marks(runs.u, &kept)?) {
        if *was != is {
            answer.add(Fault::Stray, runs.by.name(s.gpu, s.at), s.gpu, s.at);
        }
    }
    runs.put_back()?;
    answer.found.sort_by_key(|f| (f.fault, f.gpu, f.at));
    Ok(answer)
}

/// **What a run with one thing changed showed** ([`Controls`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Shown {
    /// An output other than the right run's, or a byte changed that no launch may write.
    Result,
    /// A launch or a pointer was changed and no table, and the launches that did run left words for
    /// the unit itself that break an entry fact, why; the right ones leave such as hold it, over
    /// the same bytes. That is their own wrong result. Of the launches after, which were not made,
    /// it says nothing.
    Fact(String),
    /// The run stopped at such a fact, and that may be the changed word's doing alone, whatever a
    /// launch does with it: nothing was asked.
    Stopped(String),
    Nothing,
}

/// Why a unit has no controls, as where one of its launches does nothing.
pub const FOLLOW: &str = "its outputs follow the fill, so no control says anything of it";

/// **The controls of one unit**: the unit is run with one thing changed, and has to show it. The
/// right outputs are those of a run with nothing changed, so this asks something only of a unit
/// that [`ask`] finds clean.
pub struct Controls<'u, U: Unit> {
    runs: Runs<'u, U>,
    right: Vec<(Span, Vec<u8>)>,
    /// By the same bytes: which of them the right run does not write. Some, only where the unit
    /// does not claim each byte.
    left: Vec<Vec<bool>>,
}

impl<'u, U: Unit> Controls<'u, U> {
    /// # Errors
    /// As [`ask`].
    pub fn new(u: &'u mut U) -> R<Self> {
        let mut runs = ready(u)?;
        runs.run(0, None)?;
        let right = runs.outputs()?;
        // After another fill they are the same bytes, or a launch that does nothing would count as
        // seen with whatever is changed. The last fill is another one in the pool too.
        let last = FILLS.len() - 1;
        runs.run(last, None)?;
        let again = runs.outputs()?;
        // The bytes that hold the fill of both runs were not written.
        let (fill, mut left) = (runs.by.fill(), vec![]);
        for ((s, a), (_, b)) in right.iter().zip(&again) {
            let of = |(i, (x, y)): (usize, (&u8, &u8))| {
                let at = s.at + i as u64;
                x != y && *x == fill(*s, at, 0) && *y == fill(*s, at, last)
            };
            left.push(a.iter().zip(b).enumerate().map(of).collect::<Vec<bool>>());
        }
        let follows = right.iter().zip(&again).zip(&left).any(|((a, b), l)| {
            a.1.iter()
                .zip(&b.1)
                .zip(l)
                .any(|((x, y), left)| x != y && !left)
        });
        let unwritten = left.iter().flatten().any(|x| *x);
        // A byte that starts as an input holds the same in both runs, written or not: it says that
        // the unit did something only where it is another one than before.
        let mut idle = !runs.by.each_byte;
        for ((s, bytes), left) in right.iter().zip(&left).filter(|_| !runs.by.each_byte) {
            for (at, was) in runs.in_place_was(*s)? {
                let i = to_usize(at - s.at);
                idle &= bytes[i..i + was.len()] == was[..];
            }
            let ours = |i: usize| {
                runs.by.in_place.iter().any(|p| {
                    p.gpu == s.gpu && p.at <= s.at + i as u64 && s.at + (i as u64) < p.end()
                })
            };
            idle &= left.iter().enumerate().all(|(i, l)| *l || ours(i));
        }
        if follows || unwritten && runs.by.each_byte || idle {
            runs.put_back()?;
            return Err(format!("{}: {FOLLOW}", runs.u.name()));
        }
        Ok(Controls { runs, right, left })
    }

    /// Whether the outputs after run `n` are other than the right ones: a byte that the right run
    /// leaves alone holds this run's fill.
    fn other(&mut self, n: usize) -> R<bool> {
        let (is, fill) = (self.runs.outputs()?, self.runs.by.fill());
        let right = self.right.iter().zip(&self.left);
        Ok(is.iter().zip(right).any(|((s, x), ((_, right), left))| {
            x.iter()
                .zip(right)
                .zip(left)
                .enumerate()
                .any(|(i, ((x, right), left))| {
                    *x != if *left {
                        fill(*s, s.at + i as u64, n)
                    } else {
                        *right
                    }
                })
        }))
    }

    /// **What a run with `edit` shows**: an output other than the right run's, or a byte changed
    /// that no launch may write. The first is asked too, since a pointer that is moved onto another
    /// input reads the same wrong number in every run, and the runs of [`asked`] then agree.
    /// `lands` is where a changed launch may write beside the unit's own ranges; what the unit does
    /// not put back itself there is put back here.
    ///
    /// # Errors
    /// As [`ask`].
    pub fn shows(&mut self, edit: Edit, lands: &[Span]) -> R<Shown> {
        self.differs(Some(edit), &[], lands)
    }

    /// [`Controls::shows`] of a run in which `words`, bytes of a table by GPU and address, stand in
    /// the place of the table's own. They are put back.
    ///
    /// # Errors
    /// As [`ask`].
    pub fn shows_words(&mut self, words: &[(usize, u64, Vec<u8>)], lands: &[Span]) -> R<Shown> {
        self.differs(None, words, lands)
    }

    /// [`Controls::shows_words`] over other inputs: `laid` stand in the place of the unit's own in
    /// the right run too, which is made anew. No launch may write there. They are put back.
    ///
    /// # Errors
    /// As [`ask`]; outputs that follow the fill over these inputs.
    pub fn shows_words_by(
        &mut self,
        laid: &[(Span, Vec<u8>)],
        words: &[(usize, u64, Vec<u8>)],
        lands: &[Span],
    ) -> R<Shown> {
        self.shows_by(laid, None, words, lands)
    }

    /// **[`Controls::shows`] of a pointer moved by `by` bytes into `buffers`, over other numbers
    /// there**: where each holds the same numbers again after that many bytes, no kernel could show
    /// the move over its own. A draft head may have a norm whose weights are all 1. `None` where
    /// one of them does not repeat. No launch may write there, and they are put back.
    ///
    /// The other numbers differ from the unit's own in the low six bits of every second byte, the
    /// first of each number of 16 bits: a digit of it, and of one of 32 bits a digit that 16 bits
    /// keep too.
    ///
    /// # Errors
    /// As [`Controls::shows_words_by`].
    pub fn shows_over_others(
        &mut self,
        edit: Edit,
        by: u64,
        buffers: &[Span],
        lands: &[Span],
    ) -> R<Option<Shown>> {
        /// How many numbers there are before the first comes again: no divisor of a move.
        const AGAIN: u8 = 61;
        let own = bytes_of(self.runs.u, &joined(buffers.to_vec()))?;
        let by = to_usize(by);
        let repeats = |x: &[u8]| x.iter().zip(x.iter().skip(by)).all(|(a, b)| a == b);
        if !own.iter().all(|x| repeats(&x.1)) {
            return Ok(None);
        }
        let mut laid = own;
        for (_, bytes) in &mut laid {
            let low = bytes.iter_mut().step_by(2);
            low.zip((0..AGAIN).cycle()).for_each(|(low, n)| *low ^= n);
        }
        self.shows_by(&laid, Some(edit), &[], lands).map(Some)
    }

    fn shows_by(
        &mut self,
        laid: &[(Span, Vec<u8>)],
        edit: Option<Edit>,
        words: &[(usize, u64, Vec<u8>)],
        lands: &[Span],
    ) -> R<Shown> {
        let own = bytes_of(self.runs.u, &joined(laid.iter().map(|x| x.0).collect()))?;
        let right = self.right.clone();
        let shown = self
            .runs
            .u
            .put_all(laid)
            .and_then(|()| self.shows_over_laid(edit, words, lands));
        // Whatever came of it, the unit's own rows and results are back before an error goes on.
        self.right = right;
        let back = self.runs.u.put_all(&own);
        let shown = shown?;
        back.map(|()| shown)
    }

    /// The part of [`Controls::shows_by`] between the two changes of memory. It leaves the results
    /// over what is laid in the place of the right ones.
    fn shows_over_laid(
        &mut self,
        edit: Option<Edit>,
        words: &[(usize, u64, Vec<u8>)],
        lands: &[Span],
    ) -> R<Shown> {
        self.runs.run(0, None)?;
        self.right = self.runs.outputs()?;
        let last = FILLS.len() - 1;
        self.runs.run(last, None)?;
        if self.other(last)? {
            return Err(format!(
                "{}: over inputs that weigh {FOLLOW}",
                self.runs.u.name()
            ));
        }
        self.differs(edit, words, lands)
    }

    fn differs(
        &mut self,
        edit: Option<Edit>,
        words: &[(usize, u64, Vec<u8>)],
        lands: &[Span],
    ) -> R<Shown> {
        let kept = both(lands.to_vec(), self.runs.by.kept.clone());
        let was = bytes_of(self.runs.u, &kept)?;
        let places: Vec<Span> = words
            .iter()
            .map(|(gpu, at, b)| Span {
                gpu: *gpu,
                at: *at,
                bytes: b.len() as u64,
            })
            .collect();
        let own = bytes_of(self.runs.u, &places)?;
        let mut shown = Shown::Nothing;
        for n in 0..FILLS.len() {
            let ran = self.with_words(n, edit, words);
            // Whatever came of it, the table's own words are back before an error goes on.
            self.runs.u.put_all(&own)?;
            let now =
                ran.and_then(|ran| self.shown(n, ran, words.is_empty(), (&kept[..], &was[..])));
            // The unit's own runs never write there, so `set` leaves these inputs alone.
            let read: Vec<_> = self
                .runs
                .by
                .read
                .iter()
                .map(|s| Ok((*s, self.runs.was(*s)?)))
                .collect::<R<_>>()?;
            self.runs.u.put_all(&read)?;
            self.runs.u.put_all(&was)?;
            match now? {
                Shown::Nothing => {}
                stopped @ Shown::Stopped(_) => shown = stopped,
                seen => return Ok(seen),
            }
        }
        Ok(shown)
    }

    fn with_words(
        &mut self,
        n: usize,
        edit: Option<Edit>,
        words: &[(usize, u64, Vec<u8>)],
    ) -> R<Ran> {
        self.runs.set(n)?;
        for (gpu, at, bytes) in words {
            self.runs.u.put(*gpu, *at, bytes)?;
        }
        self.runs.u.run(edit)
    }

    /// What stands after run `n`, which came to `ran`; `was` is what `kept` held before. After one
    /// that stopped the outputs are not looked at: they hold the fill where a launch was not made.
    fn shown(
        &mut self,
        n: usize,
        ran: Ran,
        tables: bool,
        (kept, was): (&[Span], &[(Span, Vec<u8>)]),
    ) -> R<Shown> {
        if ran == Ran::Whole && self.other(n)? || bytes_of(self.runs.u, kept)? != was {
            return Ok(Shown::Result);
        }
        let mut answer = Answer::default();
        self.runs.beside(n, &mut answer)?;
        Ok(match ran {
            _ if !answer.is_clean() => Shown::Result,
            Ran::Whole => Shown::Nothing,
            // The right run went to its end over the same bytes with the first fill and with the
            // last ([`Controls::new`]).
            Ran::Stopped(why) if tables && [0, FILLS.len() - 1].contains(&n) => Shown::Fact(why),
            Ran::Stopped(why) => Shown::Stopped(why),
        })
    }

    /// The memory is put back.
    ///
    /// # Errors
    /// What the engine gives.
    pub fn end(mut self) -> R<()> {
        self.runs.put_back()
    }
}

/// **What the absence of each launch of `u` shows** at this setting ([`Controls::shows`]). A launch
/// that has nothing to do at one setting has to be shown at another one.
///
/// # Errors
/// As [`ask`].
pub fn left_out<U: Unit>(u: &mut U) -> R<Vec<Shown>> {
    let launches = u.launches();
    let mut controls = Controls::new(u)?;
    let mut out = Vec::new();
    for launch in 0..launches {
        out.push(controls.shows(Edit::Leave { launch }, &[])?);
    }
    controls.end()?;
    Ok(out)
}

/// A byte that [`plants`] changes after a run, as a wrong kernel would.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plant {
    /// One that no launch may write.
    Beside,
    /// One of an output, put back to the run's fill.
    Unwritten,
    /// One of an output, another one in one run alone.
    Follows,
    /// One of each piece that a launch may write and nobody claims, such as scratch and the error
    /// word, all at once: none of them may be told.
    Unclaimed,
}

/// **Whether the comparison sees a byte that is planted after a run of this very unit**: each plant
/// that its bytes admit, and whether the answer was right, which for [`Plant::Unclaimed`] is
/// silence. To be asked of a unit that [`ask`] finds clean.
///
/// # Errors
/// As [`ask`].
pub fn plants<U: Unit>(u: &mut U) -> R<Vec<(Plant, bool)>> {
    let mut runs = ready(u)?;
    let may = runs.u.may_write();
    let own = without(runs.by.outputs.clone(), runs.by.in_place.clone());
    let nobody = without(both(may, runs.by.free.clone()), runs.by.outputs.clone());
    let end = |s: &Span| Span {
        gpu: s.gpu,
        at: s.end() - 1,
        bytes: 1,
    };
    let last = |x: &[Span]| x.last().map(end).into_iter().collect::<Vec<Span>>();
    let mut out = Vec::new();
    for (plant, at) in [
        (Plant::Beside, last(&runs.by.beside)),
        (
            Plant::Unwritten,
            if runs.by.each_byte {
                last(&own)
            } else {
                vec![]
            },
        ),
        (Plant::Follows, last(&own)),
        (Plant::Unclaimed, nobody.iter().map(end).collect()),
    ] {
        let Some(Span { gpu, at: first, .. }) = at.first().copied() else {
            continue;
        };
        let in_pool = runs
            .by
            .pool
            .iter()
            .any(|s| s.gpu == gpu && s.at <= first && first < s.end());
        let (mut answer, mut all) = (Answer::default(), Vec::new());
        for (n, fill) in FILLS.into_iter().enumerate() {
            runs.run(n, None)?;
            for place in &at {
                let is = bytes_of(runs.u, std::slice::from_ref(place))?;
                let is = is
                    .first()
                    .and_then(|b| b.1.first().copied())
                    .ok_or("no byte to change")?;
                let byte = match plant {
                    Plant::Unwritten if in_pool => IN_POOL[n],
                    Plant::Unwritten => fill,
                    Plant::Follows if n == 0 => is,
                    _ => !is,
                };
                runs.u.put(place.gpu, place.at, &[byte])?;
            }
            runs.beside(n, &mut answer)?;
            all.push(runs.outputs()?);
        }
        compared(&runs.by, &all, &mut answer);
        let told: Vec<_> = answer
            .found
            .iter()
            .map(|f| (f.fault, f.gpu, f.at))
            .collect();
        let right = told
            == match plant {
                Plant::Beside => vec![(Fault::Stray, gpu, first)],
                Plant::Unwritten => vec![(Fault::Unwritten, gpu, first)],
                Plant::Follows => vec![(Fault::Follows, gpu, first)],
                Plant::Unclaimed => vec![],
            };
        out.push((plant, right));
    }
    runs.put_back()?;
    Ok(out)
}

/// What the cells of [`masked`] hold in its two runs, by the byte's address modulo 4: NaN in every
/// format, then infinity in f32 and in every second bf16. 0 times either is NaN; a maximum that
/// passes over a NaN takes an infinity.
const NOT_FINITE: [[u8; 4]; 2] = [[0xff; 4], [0x00, 0x00, 0x80, 0x7f]];

/// What [`masked`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Behind {
    /// The bytes of its cells.
    pub cells: u64,
    /// Those of them in which the unit gives no result: a launch reads them alone, as the old row
    /// of a request that begins, or a page behind its last row.
    pub read: u64,
    /// The bytes of the results that are other ones where a NaN stands in those cells, and where an
    /// infinity does.
    pub changed: [u64; 2],
}

impl Behind {
    /// **A result that hangs on such a cell is a fault**, though the contract says that the launch
    /// reads it: another request's row may stand there, and one that is not finite would spoil this
    /// request's result. A kernel that multiplies such a row by 0 is told by this.
    pub fn fault(&self) -> Option<String> {
        let [nan, infinite] = self.changed;
        (nan + infinite > 0).then(|| {
            format!(
                "what stands in the pool and no input names reaches the results: {nan} of their bytes are other ones where a NaN stands there, {infinite} where an infinity does"
            )
        })
    }
}

/// **A NaN, and then an infinity, in every cell of the pool that the unit reads or gives a result
/// in and no input names.** Another request's old row may stand there: in the last page behind a
/// request's end, and in the row where a new request's state goes, which a kernel that starts from
/// zeros may not read first. No bit of a result may hang on it. `None` where there is no such cell,
/// and for a contract that states no value: it may leave a byte of its results as it was.
///
/// # Errors
/// As [`ask`].
pub fn masked<U: Unit>(u: &mut U) -> R<Option<Behind>> {
    let mut runs = ready(u)?;
    let cells = runs.by.pool.clone();
    if cells.is_empty() || !runs.by.each_byte {
        return Ok(None);
    }
    runs.run(1, None)?;
    let right = runs.outputs()?;
    let mut changed = [0; 2];
    for (changed, bad) in changed.iter_mut().zip(NOT_FINITE) {
        runs.set(1)?;
        let laid: Vec<(Span, Vec<u8>)> = cells
            .iter()
            .map(|s| {
                let bytes = (s.at..s.end()).map(|at| bad[to_usize(at % 4)]).collect();
                (*s, bytes)
            })
            .collect();
        runs.u.put_all(&laid)?;
        runs.u.run(None)?.whole()?;
        let left = runs.outputs()?;
        let pairs = right
            .iter()
            .zip(&left)
            .flat_map(|(x, y)| x.1.iter().zip(&y.1));
        *changed = pairs.filter(|(x, y)| x != y).count() as u64;
    }
    runs.put_back()?;
    Ok(Some(Behind {
        cells: total(&cells),
        read: total(&without(cells.clone(), runs.by.outputs.clone())),
        changed,
    }))
}

/// **The items that the unit leaves as they were**, of `items`, each the bytes of an output that
/// starts as an input. No fill can stand there, so [`ask`] says nothing of a row that is not
/// written; and a kernel that never writes it leaves the server's own step the same. The unit runs
/// with `words` in the place of its own there. An item may be one of them, as a card's half of a
/// sum is that the other card writes its own result over: what stood there is then the word that
/// was laid. With `back` that item is put back by hand after the run: it has to be among them.
///
/// # Errors
/// As [`ask`]; an item without a byte.
pub fn unchanged<U: Unit>(
    u: &mut U,
    items: &[Vec<Span>],
    words: &[(Span, Vec<u8>)],
    back: Option<usize>,
) -> R<Vec<usize>> {
    let own = bytes_of(u, &words.iter().map(|w| w.0).collect::<Vec<_>>())?;
    let mut runs = ready(u)?;
    // After `set`, which puts the inputs back.
    runs.set(0)?;
    let ran = runs
        .u
        .put_all(words)
        .and_then(|()| runs.u.run(None))
        .and_then(Ran::whole);
    // The items are read before the words go: an item may lie under one.
    let out = ran.and_then(|()| as_they_were(&mut runs, items, words, back));
    // Whatever came of it, the unit's own words are back before an error goes on.
    runs.u.put_all(&own)?;
    let out = out?;
    runs.put_back()?;
    Ok(out)
}

/// `bytes`, which stood in `s`, with those of `words` that were laid there.
fn with_laid(s: Span, mut bytes: Vec<u8>, words: &[(Span, Vec<u8>)]) -> Vec<u8> {
    for (w, laid) in words.iter().filter(|(w, _)| w.gpu == s.gpu) {
        let (from, to) = (w.at.max(s.at), w.end().min(s.end()));
        if from < to {
            bytes[to_usize(from - s.at)..to_usize(to - s.at)]
                .copy_from_slice(&laid[to_usize(from - w.at)..to_usize(to - w.at)]);
        }
    }
    bytes
}

/// Those of `items` that hold after the run what stood there before it, with `words` laid; `back`
/// is put back by hand first.
fn as_they_were<U: Unit>(
    runs: &mut Runs<'_, U>,
    items: &[Vec<Span>],
    words: &[(Span, Vec<u8>)],
    back: Option<usize>,
) -> R<Vec<usize>> {
    let mut out = Vec::new();
    for (i, spans) in items.iter().enumerate() {
        if total(spans) == 0 {
            return Err(format!("{}: item {i} has no byte in place", runs.u.name()));
        }
        let each = spans
            .iter()
            .map(|s| Ok(with_laid(*s, runs.was(*s)?, words)))
            .collect::<R<Vec<_>>>()?;
        if back == Some(i) {
            for (s, bytes) in spans.iter().zip(&each) {
                runs.u.put(s.gpu, s.at, bytes)?;
            }
        }
        let was = each.concat();
        let mut is = Vec::with_capacity(was.len());
        runs.u.get_each(spans, &mut |_, b| {
            is.extend_from_slice(b);
            Ok(())
        })?;
        if is == was {
            out.push(i);
        }
    }
    Ok(out)
}

/// What [`changed_in_place`] found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InPlace {
    /// Every item changed what stood there, `by_number` of them only with other numbers; and
    /// whether one put back by hand was told then.
    Changed { by_number: usize, told: bool },
    /// These did not in the first run, and what is known of a second one.
    Left(Vec<usize>, Again),
}

/// Why the items that a first run left are not asked whole.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Again {
    /// No other numbers were found for one of them, so there was no second run.
    NoOtherNumbers,
    /// These of them were left with other numbers too.
    Left(Vec<usize>),
}

impl fmt::Display for Again {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Again::NoOtherNumbers => write!(f, "no other numbers were found to ask them with"),
            Again::Left(items) => {
                write!(
                    f,
                    "with other numbers {} of them still are: {}",
                    items.len(),
                    in_ranges(items)
                )
            }
        }
    }
}

/// `items`, which are in order, as `0 to 7, 9`: a step has thousands.
#[must_use]
pub fn in_ranges(items: &[usize]) -> String {
    let runs = items.chunk_by(|a, b| a + 1 == *b).map(|run| match run {
        [one] => one.to_string(),
        run => format!("{} to {}", run[0], run[run.len() - 1]),
    });
    runs.collect::<Vec<_>>().join(", ")
}

/// Gives other numbers for the items that it is told, by their places in the list: whole ones of
/// theirs, or [`beside_own`]; each with what it is to hold. None where an item has no other one.
pub type OtherNumbers<'f, U> =
    &'f mut dyn FnMut(&mut U, &[usize]) -> R<Option<Vec<(Span, Vec<u8>)>>>;

/// **Ones in what an item in place is made of besides itself**: `parts` are its inputs, each with
/// the bytes of a one in its form, and `own` are the bytes that it writes over. A sum with zeros
/// rightly leaves what stood there, as on the card that holds a word's row where the other card's
/// half of the table has none. Its own bytes stay: laid over them, a one would make a row that
/// nobody writes look changed. Nothing where it has no other input.
pub fn beside_own(parts: &[(Span, Vec<u8>)], own: &[Span]) -> Vec<(Span, Vec<u8>)> {
    let ones = |s: Span, one: &[u8]| (s, one.repeat(to_usize(s.bytes) / one.len().max(1)));
    parts
        .iter()
        .flat_map(|(s, one)| {
            without(vec![*s], own.to_vec())
                .into_iter()
                .map(move |s| ones(s, one))
        })
        .collect()
}

/// **Whether the unit writes every item that starts as an input.** A result may rightly be what
/// stood there, as a row turned by its position is at position 0 and a sum with zeros is, and then
/// no run with the step's own numbers tells it from a row that nobody writes. So for the items that
/// are left `others` gives other numbers of theirs, and with those each of them has to change. An
/// item that changed in the first run is written, and is not asked again: the other numbers may lie
/// in it, and hide its own, as a one does beside a word's small numbers. Whether the result is
/// right at the step's own number the values say. None from `others`, or an item that is left all
/// the same, and those of the first run stand.
///
/// # Errors
/// As [`unchanged`] and `others`.
pub fn changed_in_place<U: Unit>(
    u: &mut U,
    items: &[Vec<Span>],
    others: OtherNumbers<'_, U>,
) -> R<InPlace> {
    let last = items
        .len()
        .checked_sub(1)
        .ok_or_else(|| format!("{}: no item in place", u.name()))?;
    let left = unchanged(u, items, &[], None)?;
    // The run in which the last item changed: what it ran with, and the items that it left.
    let (mut words, mut stay) = (vec![], vec![]);
    if !left.is_empty() {
        let Some(with) = others(u, &left)? else {
            return Ok(InPlace::Left(left, Again::NoOtherNumbers));
        };
        let again = unchanged(u, items, &with, None)?;
        let both: Vec<usize> = again.iter().copied().filter(|i| left.contains(i)).collect();
        if !both.is_empty() {
            return Ok(InPlace::Left(left, Again::Left(both)));
        }
        (words, stay) = if left.contains(&last) {
            (with, again)
        } else {
            (words, left.clone())
        };
    }
    // Put back by hand it is one more that is left.
    stay.push(last);
    let told = unchanged(u, items, &words, Some(last))? == stay;
    Ok(InPlace::Changed {
        by_number: left.len(),
        told,
    })
}

/// **The bytes of a view by the cell that they stand in**, where a number is stored in more than
/// one, as a code and the scale that its block shares: `cells` are the view's, each with its place
/// in an element, and `of` says how such a place is stored. So each gets a bad number of its own
/// form: one laid over both would be none in either.
///
/// # Errors
/// A place whose form is not known.
pub fn by_cell<T>(
    cells: &[(usize, Span)],
    of: &dyn Fn(usize) -> Option<T>,
) -> R<Vec<(T, Vec<Span>)>> {
    let mut all = BTreeMap::<usize, Vec<Span>>::new();
    cells
        .iter()
        .for_each(|(cell, x)| all.entry(*cell).or_default().push(*x));
    let form =
        |cell: usize| of(cell).ok_or_else(|| format!("cell {cell} has no form that is known"));
    all.into_iter()
        .map(|(cell, x)| Ok((form(cell)?, joined(x))))
        .collect()
}

/// **Which bad numbers are laid in one run**: where numbers are stored in several cells, those of
/// one cell; and all others, which have no such cell, together in a run of their own. A code beside
/// a scale that is none is none either way, so a unit that goes wrong by the one alone would not be
/// seen where both are laid.
pub fn one_cell_a_run<T>(all: Vec<(Option<usize>, T)>) -> Vec<(Option<usize>, Vec<T>)> {
    let mut runs = BTreeMap::<Option<usize>, Vec<T>>::new();
    all.into_iter()
        .for_each(|(cell, x)| runs.entry(cell).or_default().push(x));
    runs.into_iter().collect()
}

/// **Runs of one unit behind other words than its own**, one after another. Its memory is read home
/// before the first and put back by [`Spoilt::end`], or on every other way out: a step's storage is
/// gigabytes on each GPU, and reading and putting it back takes longer than such a run. Between two
/// runs goes back what the first one may have changed and the next one's fill does not lay anew, so
/// each run starts from the same bytes as it would alone.
pub struct Spoilt<'u, U: Unit> {
    runs: Runs<'u, U>,
    /// What was read home and takes no fill.
    unfilled: Vec<Span>,
}

impl<'u, U: Unit> Spoilt<'u, U> {
    /// # Errors
    /// As [`ask`].
    pub fn new(u: &'u mut U) -> R<Self> {
        let runs = ready(u)?;
        let filled = [runs.by.free.clone(), runs.by.pool.clone()].concat();
        let read = runs.before.iter().map(|b| b.0).collect();
        Ok(Self {
            unfilled: without(read, filled),
            runs,
        })
    }

    /// The unit.
    pub fn unit(&self) -> &U {
        self.runs.u
    }

    /// **What the unit does elsewhere when its own inputs are bad**: `bad` are spans of inputs,
    /// each with the number that it is filled with, over and over. The results are not looked at
    /// here; every byte that no launch may write has to stay, the bad inputs with them. Of the
    /// pool, the tables and the weights `near` alone is looked at, as in [`ask_near`]: other
    /// layers' pages and states. `then` is called after the run, for whoever asks more of what it
    /// left.
    ///
    /// # Errors
    /// As [`ask`]; a span that is no whole number of its filling.
    pub fn run(
        &mut self,
        near: &[Span],
        bad: &[(Span, Vec<u8>)],
        then: &mut dyn FnMut(&mut U) -> R<()>,
    ) -> R<Vec<Found>> {
        self.run_with(near, bad, None, then)
    }

    /// The same, with the byte at `plant` on its GPU changed after the launches, as a wrong kernel
    /// would.
    ///
    /// # Errors
    /// As [`Spoilt::run`].
    pub fn run_with(
        &mut self,
        near: &[Span],
        bad: &[(Span, Vec<u8>)],
        plant: Option<(usize, u64)>,
        then: &mut dyn FnMut(&mut U) -> R<()>,
    ) -> R<Vec<Found>> {
        let runs = &mut self.runs;
        let own = bytes_of(runs.u, &bad.iter().map(|b| b.0).collect::<Vec<_>>())?;
        let (beside, read) = (runs.by.beside.clone(), runs.by.read.clone());
        let found = spoilt(runs, near, bad, plant, then);
        // Whatever came of it, the unit's own inputs are back before an error goes on.
        (runs.by.beside, runs.by.read) = (beside, read);
        runs.u.put_all(&own)?;
        let was = |s: &Span| Ok((*s, runs.was(*s)?));
        let unfilled = self.unfilled.iter().map(was).collect::<R<Vec<_>>>()?;
        runs.u.put_all(&unfilled)?;
        found
    }

    /// The memory is put back.
    ///
    /// # Errors
    /// What the engine gives.
    pub fn end(mut self) -> R<()> {
        self.runs.put_back()
    }
}

/// **The control of the facts about whole numbers behind a unit**: which of `facts` hold still,
/// whatever is written over its whole numbers after a run. `each` has them by output, with the
/// bytes of a number; `ways` say what stands at an address.
///
/// All of them are broken at once. A fact may speak of one output only where another one has a
/// legal number, as of the page at a place that a count allows: broken together both say nothing,
/// and such a fact holds for nothing. So for those that hold still each output is broken by itself,
/// and then each has all its numbers one less, as from a kernel that counts one short.
///
/// # Errors
/// As [`Spoilt::run`], and those of `broken`, which says which facts do not hold as the memory
/// stands.
pub fn hold_still<U: Unit>(
    runs: &mut Spoilt<'_, U>,
    each: &[(Vec<Span>, usize)],
    ways: &[&dyn Fn(u64) -> u8],
    facts: BTreeSet<usize>,
    broken: &mut dyn FnMut(&mut U) -> R<Vec<usize>>,
) -> R<BTreeSet<usize>> {
    let mut left = facts;
    let all = joined(each.iter().flat_map(|x| x.0.clone()).collect());
    let one_by_one = each.iter().filter(|_| each.len() > 1).map(|x| &x.0[..]);
    // The launches do the same in each run, so one is enough: behind it the numbers are laid,
    // looked at and put back, way by way.
    runs.run(&[], &[], &mut |u| {
        let right = bytes_of(u, &all)?;
        let mut lay = |u: &mut U, laid: &[(Span, Vec<u8>)]| -> R<()> {
            if left.is_empty() {
                return Ok(());
            }
            u.put_all(laid)?;
            broken(u)?.iter().for_each(|k| {
                left.remove(k);
            });
            u.put_all(&right)
        };
        for at in std::iter::once(&all[..]).chain(one_by_one.clone()) {
            for way in ways {
                let new = |x: &Span| (*x, (x.at..x.end()).map(way).collect());
                lay(u, &at.iter().map(new).collect::<Vec<_>>())?;
            }
        }
        for (at, width) in each {
            let mut stands = bytes_of(u, at)?;
            for number in stands.iter_mut().flat_map(|x| x.1.chunks_exact_mut(*width)) {
                one_less(number);
            }
            lay(u, &stands)?;
        }
        Ok(())
    })?;
    Ok(left)
}

/// The whole number in `bytes`, the lowest first, less one.
fn one_less(bytes: &mut [u8]) {
    for byte in bytes {
        *byte = byte.wrapping_sub(1);
        // Without a loan from the next byte.
        if *byte != 0xff {
            break;
        }
    }
}

/// The other words that [`blind_to`] lays over a table of `own`, whose words have `width` bytes:
/// its own ones moved on by 8 bytes, so legal numbers of that very table and uneven; then 0 and 1
/// in turns, which begin with 0 or 1 by `first`; and the same the other way round. So each word is
/// another one than its own in one of them.
fn other_words(own: &[u8], width: usize, first: usize) -> [Vec<u8>; 3] {
    let mut moved = own.to_vec();
    moved.rotate_left(8 % own.len().max(1));
    let turns = |first: usize| -> Vec<u8> {
        let word = |i: usize| u64::from(i % 2 != first % 2).to_le_bytes();
        (0..own.len() / width)
            .flat_map(|i| word(i)[..width].to_vec())
            .collect()
    };
    [moved, turns(first), turns(first + 1)]
}

/// What a run lays: spans, each with its bytes.
type Laid = Vec<(Span, Vec<u8>)>;

/// What each run of [`blind_to`] lays in `tables`: their own words, then those of [`other_words`].
/// A table that the contract does not name lies among the bytes that each run fills, and no run
/// would have its own words otherwise.
fn words_for<U: Unit>(u: &mut U, tables: &[(Span, usize)]) -> R<[Laid; 4]> {
    let mut laid = [vec![], vec![], vec![], vec![]];
    for (i, (s, width)) in tables.iter().enumerate() {
        let own = bytes_of(u, &[*s])?
            .into_iter()
            .flat_map(|x| x.1)
            .collect::<Vec<u8>>();
        if ![4, 8].contains(width) || !own.len().is_multiple_of(*width) {
            return Err(format!(
                "{}: {s:x?} holds no whole number of words of {width} bytes",
                u.name()
            ));
        }
        let others = other_words(&own, *width, i);
        laid.iter_mut()
            .zip(iter::once(own).chain(others))
            .for_each(|(run, words)| run.push((*s, words)));
    }
    Ok(laid)
}

/// **Whether a write over the laid words is told**: the first run of [`blind_to`] with other words
/// once more, with the last byte of the last table changed after the launches. That byte has to be
/// found, and nothing else. To be asked of a unit that goes by none of `tables`.
///
/// # Errors
/// As [`blind_to`]; no table.
pub fn tells_a_write_over<U: Unit>(u: &mut U, near: &[Span], tables: &[(Span, usize)]) -> R<bool> {
    let [_, words, ..] = words_for(u, tables)?;
    let last = words.last().map(|x| x.0).ok_or("no table to write over")?;
    let at = (last.gpu, last.end() - 1);
    let mut runs = Spoilt::new(u)?;
    let found = runs.run_with(near, &words, Some(at), &mut |_| Ok(()))?;
    runs.end()?;
    let found: Vec<_> = found
        .iter()
        .map(|f| (f.fault, f.gpu, f.at, f.bytes))
        .collect();
    Ok(found == [(Fault::Stray, at.0, at.1, 1)])
}

/// **Whether the unit goes by a table that its launches are not given**: `tables`, each with the
/// bytes of one of its words, 4 or 8. In three runs all of them at once hold other words
/// ([`other_words`]), those of every request alike; each byte of the results has to be what it is
/// with their own, and nothing may be written elsewhere. A kernel that does go by one meets a
/// number of that very table, or 0 or 1, each a legal page, row and count. What was odd, or `None`.
///
/// It holds for the step at hand and is asked in each one, that with the longest request among
/// them. Not shown: a kernel that goes by such a table only at a size, or by a word, that no run
/// had. A word above 1 comes to one other place alone, and the upper half of a word of 8 bytes is 0
/// in all runs unless the table has a number below 0. `near` is as in [`Spoilt::run`].
///
/// # Errors
/// As [`ask`]; a table that is no whole number of its words.
pub fn blind_to<U: Unit>(u: &mut U, near: &[Span], tables: &[(Span, usize)]) -> R<Option<String>> {
    let results = |u: &mut U| {
        let at = joined(u.outputs());
        bytes_of(u, &at)
    };
    let all = words_for(u, tables)?;
    let mut runs = Spoilt::new(u)?;
    let odd = other_than_with(&mut runs, near, &all, &results)?;
    runs.end()?;
    Ok(odd)
}

/// What is odd in one of the runs with `all` the words, or a result that the first of them does not
/// give.
fn other_than_with<U: Unit>(
    runs: &mut Spoilt<'_, U>,
    near: &[Span],
    all: &[Laid],
    results: &dyn Fn(&mut U) -> R<Laid>,
) -> R<Option<String>> {
    let mut right = None;
    for words in all {
        let mut left = vec![];
        let odd = runs.run(near, words, &mut |u| {
            left = results(u)?;
            Ok(())
        })?;
        if let Some(f) = odd.first() {
            return Ok(Some(format!("it writes in {} at {:x}", f.range, f.at)));
        }
        let right = right.get_or_insert_with(|| left.clone());
        let first = right
            .iter()
            .zip(&left)
            .find(|(a, b)| a != b)
            .map(|((s, _), _)| *s);
        if let Some(s) = first {
            return Ok(Some(format!("another result in {s:x?}")));
        }
    }
    Ok(None)
}

/// **By which words of which table a unit shows what [`blind_to`] found**: each of `tables` alone
/// with its other words, and of the first one that shows it half after half, down to 8 bytes. The
/// table, and what stood where; or in words that no table alone shows it, or that the same words
/// give another result by themselves, which is asked first.
///
/// # Errors
/// As [`blind_to`].
pub fn by_which<U: Unit>(
    u: &mut U,
    near: &[Span],
    tables: &[(Span, usize)],
) -> R<Result<(Span, String), &'static str>> {
    let all = words_for(u, tables)?;
    let mut runs = Spoilt::new(u)?;
    let by = by_which_of(&mut runs, near, &all)?;
    runs.end()?;
    Ok(by)
}

fn by_which_of<U: Unit>(
    runs: &mut Spoilt<'_, U>,
    near: &[Span],
    [own, others @ ..]: &[Laid; 4],
) -> R<Result<(Span, String), &'static str>> {
    let mut run = |words: &[(Span, Vec<u8>)]| {
        let mut left = vec![];
        let odd = runs.run(near, words, &mut |u| {
            let at = joined(u.outputs());
            left = bytes_of(u, &at)?;
            Ok(())
        })?;
        Ok::<_, String>((!odd.is_empty(), left))
    };
    let right = run(own)?;
    if run(own)? != right {
        return Ok(Err("the same words give another result each time"));
    }
    for (words, i) in others
        .iter()
        .flat_map(|x| (0..own.len()).map(move |i| (x, i)))
    {
        let mut shows = |from: usize, to: usize| {
            let mut laid = own.clone();
            laid[i].1[from..to].copy_from_slice(&words[i].1[from..to]);
            run(&laid).map(|x| x != right)
        };
        let (mut from, mut to) = (0, own[i].1.len());
        if !shows(from, to)? {
            continue;
        }
        while to - from > 8 {
            let half = from + ((to - from) / 2).next_multiple_of(8);
            if half >= to {
                break;
            }
            if shows(from, half)? {
                to = half;
            } else if shows(half, to)? {
                from = half;
            } else {
                break;
            }
        }
        let some = from..to.min(from + 16);
        let (is, was) = (&words[i].1[some.clone()], &own[i].1[some]);
        return Ok(Ok((
            own[i].0,
            format!("bytes {from} to {to} of it, {is:x?} in place of {was:x?}"),
        )));
    }
    Ok(Err("no table alone shows it"))
}

/// The part of [`Spoilt::run_with`] between the two changes of memory.
fn spoilt<U: Unit>(
    runs: &mut Runs<'_, U>,
    near: &[Span],
    bad: &[(Span, Vec<u8>)],
    plant: Option<(usize, u64)>,
    then: &mut dyn FnMut(&mut U) -> R<()>,
) -> R<Vec<Found>> {
    let spans: Vec<Span> = bad.iter().map(|b| b.0).collect();
    // The bad inputs are held against what they were filled with, below.
    let kept = without(both(runs.by.kept.clone(), near.to_vec()), spans.clone());
    let marked = marks(runs.u, &kept)?;
    runs.set(0)?;
    let tables = both(joined(runs.u.uploaded()), runs.by.beside.clone());
    for s in &tables {
        let was = runs.was(*s)?;
        runs.u.put(s.gpu, s.at, &was)?;
    }
    runs.by.beside = without(runs.by.beside.clone(), tables.clone());
    runs.by.read = joined([runs.by.read.clone(), tables].concat());
    for (s, x) in bad {
        if x.is_empty() || s.bytes % x.len() as u64 != 0 {
            return Err(format!(
                "{}: {s:x?} holds no whole number of {} bytes",
                runs.u.name(),
                x.len()
            ));
        }
        runs.u
            .put(s.gpu, s.at, &x.repeat(to_usize(s.bytes / x.len() as u64)))?;
    }
    runs.u.run(None)?.whole()?;
    if let Some((gpu, at)) = plant {
        let is = bytes_of(runs.u, &[Span { gpu, at, bytes: 1 }])?;
        let is = is
            .first()
            .and_then(|x| x.1.first())
            .ok_or("no byte to change")?;
        runs.u.put(gpu, at, &[!is])?;
    }
    // What was filled has to be that still, unless a launch may write there: asked below. It need
    // not be an input: a table that the contract does not name lies among the step's free bytes.
    runs.by.read = without(runs.by.read.clone(), spans.clone());
    runs.by.beside = without(runs.by.beside.clone(), spans.clone());
    let mut answer = Answer::default();
    runs.beside(0, &mut answer)?;
    for ((s, was), (_, is)) in marked.iter().zip(marks(runs.u, &kept)?) {
        if *was != is {
            answer.add(Fault::Stray, runs.by.name(s.gpu, s.at), s.gpu, s.at);
        }
    }
    let may = runs.u.may_write();
    for (s, x) in bad {
        // From each place in the filling on as many bytes as are compared at once.
        let over = x.repeat(AT_ONCE.div_ceil(x.len()) + 1);
        let odd = odd_in(runs.u, &without(vec![*s], may.clone()), &|at, bytes| {
            let first = to_usize(at.at - s.at);
            Ok(unlike(bytes, |k| &over[(first + k) % x.len()..]))
        })?;
        for (gpu, at) in odd {
            answer.add(Fault::Stray, runs.by.name(gpu, at), gpu, at);
        }
    }
    then(runs.u)?;
    Ok(answer.found)
}

/// The faults by kind, for a line of the result.
#[must_use]
pub fn counts(a: &Answer) -> BTreeMap<Fault, u64> {
    let mut out = BTreeMap::new();
    a.found
        .iter()
        .for_each(|f| *out.entry(f.fault).or_default() += f.bytes);
    out
}
