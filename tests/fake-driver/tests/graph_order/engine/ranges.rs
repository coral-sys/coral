//! **Sets of bytes by address**, on one GPU or on several: what a unit reads, may write and leaves
//! alone. Buffers of a plan share storage, so two sets are held against each other by address and
//! never by a buffer's number.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

type R<T> = Result<T, String>;

/// Bytes on one GPU.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Span {
    /// The GPU's rank.
    pub gpu: usize,
    /// The first byte.
    pub at: u64,
    pub bytes: u64,
}

impl Span {
    pub fn end(&self) -> u64 {
        self.at + self.bytes
    }
}

/// Joins each of `xs` with the one before it, where it begins in that one or at its end.
fn join_beside(xs: &mut Vec<Span>) {
    xs.dedup_by(|x, l| {
        let on = l.gpu == x.gpu && l.at <= x.at && x.at <= l.end();
        if on {
            l.bytes = l.end().max(x.end()) - l.at;
        }
        on
    });
}

/// `xs` in order, none empty, those that touch or overlap joined. The runs of a weight come one
/// after the other, millions of them: they are joined before the sort too, so few are left for it.
pub fn joined(mut xs: Vec<Span>) -> Vec<Span> {
    xs.retain(|x| x.bytes > 0);
    join_beside(&mut xs);
    xs.sort_unstable();
    join_beside(&mut xs);
    xs
}

/// **Pieces of one length at even steps**: `n` of them, each `by` bytes after the one before. The
/// keys of a request on one page are few strips, and thousands of pieces.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Strip {
    pub first: Span,
    pub by: u64,
    pub n: u64,
}

impl From<Span> for Strip {
    fn from(first: Span) -> Strip {
        Strip { first, by: 0, n: 1 }
    }
}

impl Strip {
    /// `n` pieces as long as `first`, from it on, each `by` bytes further, or before where `by` is
    /// below 0.
    pub fn of(first: Span, by: i64, n: u64) -> Strip {
        let far = by.unsigned_abs() * n.saturating_sub(1);
        let first = Span {
            at: if by < 0 { first.at - far } else { first.at },
            ..first
        };
        // Pieces in one place are one.
        Strip {
            first,
            by: by.unsigned_abs(),
            n: if by == 0 { n.min(1) } else { n },
        }
    }

    /// From its first byte to its last one.
    pub fn whole(&self) -> Span {
        Span {
            bytes: self.by * self.n.saturating_sub(1) + self.first.bytes,
            ..self.first
        }
    }

    /// Whether it has the pieces of `other`.
    pub fn same(&self, other: &Strip) -> bool {
        (self.first, self.n) == (other.first, other.n) && (self.n < 2 || self.by == other.by)
    }

    /// Its pieces, in order.
    pub fn each(&self) -> impl Iterator<Item = Span> {
        let Strip { first, by, n } = *self;
        (0..n).map(move |k| Span {
            at: first.at + k * by,
            ..first
        })
    }
}

/// The most pieces that [`joined_strips`] takes one by one: as many as a walk of a view may take
/// steps.
const MOST: u64 = 1 << 26;

/// The bytes of `all`, joined. Rows of one request have the same strips: each is taken once, and of
/// those that begin together the longest.
///
/// # Errors
/// More than [`MOST`] pieces that do not lie side by side.
pub fn joined_strips(all: impl IntoIterator<Item = Strip>) -> Result<Vec<Span>, String> {
    let mut all: Vec<Strip> = all.into_iter().collect();
    all.sort_unstable();
    let last = |k: usize| {
        all.get(k + 1)
            .is_none_or(|x| (x.first, x.by) != (all[k].first, all[k].by))
    };
    let (mut out, mut taken) = (vec![], 0u64);
    for s in (0..all.len()).filter(|k| last(*k)).map(|k| all[k]) {
        if s.by == s.first.bytes && s.n > 0 {
            out.push(Span {
                bytes: s.by * s.n,
                ..s.first
            });
            continue;
        }
        taken = taken.saturating_add(s.n);
        if taken > MOST {
            return Err(format!(
                "strips of more than {MOST} pieces that do not lie side by side"
            ));
        }
        out.extend(s.each());
    }
    Ok(joined(out))
}

/// **Cuts strips so that two of them have the same pieces or none**: a row reads one key more of
/// its request's last page than the row before it, and the keys that both read are the same bytes.
/// So what is said of a strip is said of each of its pieces. Each strip stands beside its item.
pub fn cut_alike(all: &[(usize, Strip)]) -> Vec<(usize, Strip)> {
    // The strips of one length on a GPU, by their step: where they lie.
    let mut steps = BTreeMap::<(usize, u64), BTreeMap<u64, Vec<Span>>>::new();
    for s in all.iter().map(|x| &x.1).filter(|s| s.n > 1) {
        steps
            .entry((s.first.gpu, s.first.bytes))
            .or_default()
            .entry(s.by)
            .or_default()
            .push(s.whole());
    }
    steps
        .values_mut()
        .flat_map(BTreeMap::values_mut)
        .for_each(|x| *x = joined(std::mem::take(x)));
    // Where strips of two steps lie over each other some of their pieces may be the same and others
    // not: there each piece stands alone.
    let over = |by: &BTreeMap<u64, Vec<Span>>| {
        let hulls: Vec<&Vec<Span>> = by.values().collect();
        (0..hulls.len()).any(|i| (0..i).any(|j| !both(hulls[i], hulls[j]).is_empty()))
    };
    let apart: BTreeSet<(usize, u64)> = steps.iter().filter(|x| over(x.1)).map(|x| *x.0).collect();
    let mut asked = Vec::with_capacity(all.len());
    for &(item, s) in all {
        let of = (s.first.gpu, s.first.bytes);
        if apart.contains(&of) {
            asked.extend(s.each().map(|x| (item, Strip::from(x))));
        } else if s.n == 1 {
            // One piece alone has no step of its own: it may be one of those among which it lies.
            let among = steps
                .get(&of)
                .into_iter()
                .flatten()
                .find(|x| lies(&s.first, x.1) != Lies::Outside);
            asked.push((
                item,
                Strip {
                    by: among.map_or(0, |x| *x.0),
                    ..s
                },
            ));
        } else {
            asked.push((item, s));
        }
    }
    // Strips whose pieces could be the same: by GPU, length, step and where in a step they begin;
    // there the places where one begins or ends.
    let of = |s: &Strip| (s.first.gpu, s.first.bytes, s.by, s.first.at % s.by);
    let mut ends = BTreeMap::<_, Vec<u64>>::new();
    for s in asked.iter().map(|x| &x.1).filter(|s| s.by > 0) {
        ends.entry(of(s))
            .or_default()
            .extend([s.first.at, s.first.at + s.n * s.by]);
    }
    ends.values_mut().for_each(|x| {
        x.sort_unstable();
        x.dedup();
    });
    let mut out = Vec::with_capacity(asked.len());
    for (item, s) in asked {
        if s.by == 0 {
            out.push((item, s));
            continue;
        }
        let (ends, end, mut at) = (&ends[&of(&s)], s.first.at + s.n * s.by, s.first.at);
        for &to in ends[ends.partition_point(|x| *x <= at)..]
            .iter()
            .take_while(|x| **x <= end)
        {
            let n = (to - at) / s.by;
            out.push((
                item,
                Strip {
                    first: Span { at, ..s.first },
                    by: if n > 1 { s.by } else { 0 },
                    n,
                },
            ));
            at = to;
        }
    }
    out
}

/// How bytes lie to a set of them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lies {
    Inside,
    Outside,
    /// Some of them in it, or in several pieces of it.
    Across,
}

/// How `x` lies to `all`, which are [`joined`]'s.
pub fn lies(x: &Span, all: &[Span]) -> Lies {
    match all[..all.partition_point(|y| (y.gpu, y.at) < (x.gpu, x.end()))].last() {
        Some(y) if y.gpu == x.gpu && y.at <= x.at && x.end() <= y.end() => Lies::Inside,
        Some(y) if y.gpu == x.gpu && x.at < y.end() => Lies::Across,
        _ => Lies::Outside,
    }
}

/// The bytes of `a` that are not in `b`. Both are [`joined`]'s.
pub fn without(a: &[Span], b: &[Span]) -> Vec<Span> {
    // Each list is gone through once: a span after a later one would be passed over in silence.
    let in_order = |x: &[Span]| {
        x.windows(2)
            .all(|w| (w[0].gpu, w[0].end()) <= (w[1].gpu, w[1].at))
    };
    assert!(
        in_order(a) && in_order(b),
        "spans out of order, or over each other: {a:x?} without {b:x?}"
    );
    let mut out = vec![];
    let mut first = 0;
    for x in a {
        while b
            .get(first)
            .is_some_and(|y| (y.gpu, y.end()) <= (x.gpu, x.at))
        {
            first += 1;
        }
        let mut at = x.at;
        for y in b[first..]
            .iter()
            .take_while(|y| y.gpu == x.gpu && y.at < x.end())
        {
            if at < y.at {
                out.push(Span {
                    gpu: x.gpu,
                    at,
                    bytes: y.at - at,
                });
            }
            at = at.max(y.end());
        }
        if at < x.end() {
            out.push(Span {
                gpu: x.gpu,
                at,
                bytes: x.end() - at,
            });
        }
    }
    out
}

/// **`x` in pieces of at most `most` bytes, each inside one of `allocs`**, the GPU's allocations by
/// their first bytes and lengths, in order. Two allocations may lie side by side, so a set of bytes
/// joins over their border; a driver refuses one copy across it.
///
/// # Errors
/// The first byte of `x` that lies in none.
pub fn cut(x: &Span, allocs: &[(u64, u64)], most: u64) -> Result<Vec<Span>, String> {
    let (mut out, mut at) = (vec![], x.at);
    while at < x.end() {
        let of = allocs[..allocs.partition_point(|a| a.0 <= at)]
            .last()
            .filter(|a| at < a.0 + a.1);
        let (first, bytes) = of.ok_or_else(|| {
            format!(
                "byte {at:#x} of {:#x} to {:#x} on GPU {} lies in no allocation",
                x.at,
                x.end(),
                x.gpu
            )
        })?;
        let end = x.end().min(first + bytes).min(at + most);
        out.push(Span {
            gpu: x.gpu,
            at,
            bytes: end - at,
        });
        at = end;
    }
    Ok(out)
}

/// What one filling of a staging buffer takes: on `gpu` the runs of bytes that are copied, and the
/// pieces that were asked for, each with its place in the buffer.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Round {
    pub gpu: usize,
    pub copies: Vec<(Span, u64)>,
    pub pieces: Vec<(Span, u64)>,
}

/// **`pieces` in their order, as few copies as they need**: a buffer of `most` bytes takes all that
/// fit, and a piece at most `near` bytes after the one before it goes with it in one copy, the
/// bytes between them too, where both lie in one of its GPU's `allocs`. A kernel that writes one
/// row in four gives thousands of pieces, and a wait for each would take most of a run. Each piece
/// is one of [`cut`]'s, of at most `most` bytes.
pub fn rounds(pieces: &[Span], allocs: &[Vec<(u64, u64)>], most: u64, near: u64) -> Vec<Round> {
    let whole = |gpu: usize, at: u64, end: u64| {
        let of = allocs.get(gpu).map_or(&[][..], |a| a.as_slice());
        of[..of.partition_point(|a| a.0 <= at)]
            .last()
            .is_some_and(|a| end <= a.0 + a.1)
    };
    let mut out: Vec<Round> = vec![];
    for p in pieces {
        if let Some(r) = out.last_mut().filter(|r| r.gpu == p.gpu) {
            if let Some((c, off)) = r.copies.last_mut() {
                let after = p.at.checked_sub(c.end()).is_some_and(|gap| gap <= near);
                if after && *off + (p.end() - c.at) <= most && whole(p.gpu, c.at, p.end()) {
                    r.pieces.push((*p, *off + (p.at - c.at)));
                    c.bytes = p.end() - c.at;
                    continue;
                }
                let end = *off + c.bytes;
                if end + p.bytes <= most {
                    r.pieces.push((*p, end));
                    r.copies.push((*p, end));
                    continue;
                }
            }
        }
        out.push(Round {
            gpu: p.gpu,
            copies: vec![(*p, 0)],
            pieces: vec![(*p, 0)],
        });
    }
    out
}

/// **`all` with each piece that lies whole in one before it written there**, a later one over an
/// earlier one: the same bytes, in as few pieces as the tables are. Whoever looks a word up goes
/// through the pieces one by one, and a run changes thousands of words.
pub fn laid_in(all: impl IntoIterator<Item = (Span, Vec<u8>)>) -> Vec<(Span, Vec<u8>)> {
    let mut out: Vec<(Span, Vec<u8>)> = vec![];
    for (x, bytes) in all {
        // The last one that shares a byte with it: a word laid into one before that would be under
        // it.
        let under = out
            .iter_mut()
            .rfind(|(y, _)| y.gpu == x.gpu && y.at < x.end() && x.at < y.end());
        match under.filter(|(y, _)| y.at <= x.at && x.end() <= y.end()) {
            Some((y, there)) => {
                let from = usize::try_from(x.at - y.at).unwrap_or(usize::MAX);
                there[from..from + bytes.len()].copy_from_slice(&bytes);
            }
            None => out.push((x, bytes)),
        }
    }
    out
}

/// The bytes that are in both. Both are [`joined`]'s.
pub fn both(a: &[Span], b: &[Span]) -> Vec<Span> {
    without(a, &without(a, b))
}

/// The bytes from `at` on that are others in `is` than in `was`, joined. Both begin there.
pub fn changed(at: &Span, was: &[u8], is: &[u8]) -> Vec<Span> {
    let one = |(x, _): (u64, _)| Span {
        gpu: at.gpu,
        at: x,
        bytes: 1,
    };
    let mut out: Vec<Span> = vec![];
    for x in (at.at..)
        .zip(was.iter().zip(is))
        .filter(|(_, (a, b))| a != b)
        .map(one)
    {
        match out.last_mut() {
            Some(l) if l.end() == x.at => l.bytes += 1,
            _ => out.push(x),
        }
    }
    out
}

/// Who can ask a fact about index words that is to hold before a launch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Asked {
    /// We, before the unit runs: every word is there.
    Before,
    /// We, but not before the unit: a launch of the unit makes some of its words first, so it is
    /// asked between two launches.
    OnItsWay,
    /// Nobody at all: some word is in no table, made by no earlier unit that the contract tells of,
    /// and by no earlier launch of the unit.
    Nobody,
}

/// **Who asks a fact whose words lie in the buffers `words`**, `None` for one that lies on no GPU:
/// `there` is what stands before the unit runs, by the buffer's first byte, since a table is
/// uploaded whole; `own` what its launches before the fact write, by any byte ([`written_first`]),
/// so that each fact told as [`Asked::OnItsWay`] is one that is asked there.
pub fn asked(words: &[Option<Span>], there: &[Span], own: &[Span]) -> Asked {
    let lies = |x: &Span| {
        there
            .iter()
            .any(|y| y.gpu == x.gpu && y.at <= x.at && x.at < y.end())
    };
    let mut out = Asked::Before;
    for x in words {
        match x {
            Some(x) if lies(x) => {}
            Some(_) if written_first(std::slice::from_ref(x), own) => out = Asked::OnItsWay,
            _ => return Asked::Nobody,
        }
    }
    out
}

/// Whether the unit's launches before a fact, which write `own`, write any byte of one of its
/// buffers `words`: then it is asked after them, whether or not it could be asked before. A buffer
/// without a byte has none that is written.
pub fn written_first(words: &[Option<Span>], own: &[Span]) -> bool {
    let shares = |x: &Span, y: &Span| y.gpu == x.gpu && x.at.max(y.at) < x.end().min(y.end());
    words
        .iter()
        .flatten()
        .any(|x| own.iter().any(|y| shares(x, y)))
}

/// **Whether a unit reads a buffer for more than to write it again**: it is in what the contract
/// names, `named`, or an event reads it and does not write it. `events`: which numbers of the
/// buffer each reads, and which it writes.
pub fn read_for_more(events: &[(Vec<u64>, Vec<u64>)], named: &[u64]) -> bool {
    !named.is_empty()
        || events
            .iter()
            .any(|(reads, writes)| reads.iter().any(|b| !writes.contains(b)))
}

/// How many bytes.
pub fn bytes(xs: &[Span]) -> u64 {
    xs.iter().map(|x| x.bytes).sum()
}

/// What a unit does to the bytes that no port of it names, worked out event by event.
#[derive(Default, PartialEq, Eq, Debug)]
pub struct Classes {
    /// Written by a launch, in no output.
    pub scratch: Vec<Span>,
    /// Read before any launch wrote it, in no input and no table, and written by some launch: an
    /// error word.
    pub kept: Vec<Span>,
    /// The same, but written by none.
    pub unnamed: Vec<Span>,
    /// All that the launches may write.
    pub may_write: Vec<Span>,
}

/// [`Classes`] of a unit whose events read and write `events`, in order.
pub fn classes(
    events: &[(Vec<Span>, Vec<Span>)],
    inputs: &[Span],
    tables: &[Span],
    outputs: &[Span],
) -> Classes {
    let named = joined([inputs, tables].concat());
    let (mut written, mut early) = (vec![], vec![]);
    for (reads, writes) in events {
        early.extend(without(&without(&joined(reads.clone()), &named), &written));
        written = joined([written, writes.clone()].concat());
    }
    let early = joined(early);
    Classes {
        kept: both(&early, &written),
        unnamed: without(&early, &written),
        scratch: without(&without(&written, &joined(outputs.to_vec())), &early),
        may_write: written,
    }
}

/// How many bytes one thread takes at a time ([`blocks_in`]): so many stay in a processor's own
/// cache between their copy and their mark.
pub const BLOCK: usize = 1 << 18;

/// Copies the bytes from a place on; several threads may ask it.
pub type Reader<'r> = dyn Fn(usize, &mut [u8]) -> R<()> + Sync + 'r;

/// What somebody says of a block: it is given the piece's number, the block's place in the piece,
/// and the bytes.
pub type OfBlock<'l, T> = dyn Fn(usize, usize, &[u8]) -> R<T> + Sync + 'l;

/// **`look` at each block of each of `pieces`**, a piece by its first byte and its length, of a
/// memory that `read` copies from a byte on, by up to `threads` threads: what it says of each
/// piece's blocks, in their order. A GPU brings them faster than one thread copies: so each thread
/// copies a block and looks at it before it takes the next one, and nobody holds a piece.
///
/// # Errors
/// What `read` and `look` give.
pub fn blocks_in<T: Send>(
    pieces: &[(usize, usize)],
    threads: usize,
    read: &Reader<'_>,
    look: &OfBlock<'_, T>,
) -> R<Vec<Vec<T>>> {
    let of = |(k, (_, bytes)): (usize, &(usize, usize))| {
        let bytes = *bytes;
        (0..bytes)
            .step_by(BLOCK)
            .map(move |from| (k, from, BLOCK.min(bytes - from)))
    };
    let blocks: Vec<(usize, usize, usize)> = pieces.iter().enumerate().flat_map(of).collect();
    let next = AtomicUsize::new(0);
    let some = || -> R<Vec<(usize, T)>> {
        let (mut held, mut out) = (vec![0; BLOCK], vec![]);
        loop {
            let k = next.fetch_add(1, Relaxed);
            let Some((piece, from, bytes)) = blocks.get(k) else {
                return Ok(out);
            };
            read(pieces[*piece].0 + from, &mut held[..*bytes])?;
            out.push((k, look(*piece, *from, &held[..*bytes])?));
        }
    };
    let mut said: Vec<(usize, T)> = std::thread::scope(|scope| {
        let all: Vec<_> = (0..threads.min(blocks.len()))
            .map(|_| scope.spawn(some))
            .collect();
        let done = all
            .into_iter()
            .map(|x| x.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
        Ok::<_, String>(done.collect::<R<Vec<_>>>()?.into_iter().flatten().collect())
    })?;
    said.sort_unstable_by_key(|x| x.0);
    let mut out: Vec<Vec<T>> = pieces.iter().map(|_| vec![]).collect();
    said.into_iter().for_each(|(k, x)| out[blocks[k].0].push(x));
    Ok(out)
}
