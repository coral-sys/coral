//! **What a round left, compared as it comes home.** A round's snapshot lies in pinned memory, up
//! to some gigabytes of it, and one thread copies 5 GB/s out of it. So each of several threads
//! copies small pieces, which stay in its core's cache, and compares them with the bytes that the
//! round has to have. A round that is equal costs this alone; the names of what differs are told
//! from the whole round, by the caller.
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};

type R<T> = Result<T, String>;

/// The bytes that a thread copies at once: small enough for a core's own cache.
pub const PIECE: usize = 1 << 20;
/// The bytes that a planted fault changes.
pub const PLANTED: usize = 8;

/// A run of a snapshot, by its place there. What lies between two runs is padding, and never looked
/// at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Run {
    pub at: usize,
    pub bytes: usize,
    /// Not so for a scratch buffer: a difference there is told, and is none of the round.
    pub counts: bool,
}

impl Run {
    fn end(&self) -> usize {
        self.at + self.bytes
    }
}

/// Where a round is not what it has to be.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Unlike {
    /// The first byte of those that count.
    pub first: Option<usize>,
    /// Some byte of a scratch buffer.
    pub scratch: bool,
}

impl Unlike {
    /// Both of them.
    pub fn and(self, other: Self) -> Self {
        let first = [self.first, other.first].into_iter().flatten().min();
        Self {
            first,
            scratch: self.scratch || other.scratch,
        }
    }
}

/// Whether a line of `done` rounds, `odd` of them unlike the launches, is as it has to be, with at
/// least `least` rounds. A planted fault (`control`) that can show here (`shown`) has to be unlike
/// in every round, and a graph that is to be right in none.
pub fn is_as_due(
    (control, shown): (bool, bool),
    (odd, done): (usize, usize),
    least: usize,
) -> bool {
    done >= least
        && if control {
            !shown || odd == done
        } else {
            odd == 0
        }
}

/// **A planted write is blind where it brings the bytes that stand there already**: nothing
/// changes, whatever looks. `before` and `after` are what a step leaves of a piece that it may
/// write, and `there` is the piece that the planted write goes to instead: of the bytes that the
/// step writes some have to be others there.
///
/// # Errors
/// The step writes nothing in that piece, or all that it writes stands there.
pub fn write_is_seen(before: &[u8], after: &[u8], there: &[u8]) -> R<()> {
    let written = || {
        before
            .iter()
            .zip(after)
            .zip(there)
            .filter(|((was, is), _)| was != is)
    };
    if before.len() != after.len() || after.len() != there.len() || written().next().is_none() {
        return Err("a planted write with nothing to write".into());
    }
    if written().all(|((_, is), there)| is == there) {
        return Err("a blind planted write: the bytes that it brings stand there already".into());
    }
    Ok(())
}

/// The sizes, of those that are `asked` for, that `said` names: `all`, or names with commas
/// between. `OTHERS` says so after whose graphs the pages of other requests are looked at, and
/// `ON_ONE_GPU` in which a table is kept on one GPU alone.
///
/// # Errors
/// A name that is none of them: what it asks for would be left out without a word.
pub fn others_named(said: &str, asked: &[String]) -> R<Vec<String>> {
    if said == "all" {
        return Ok(asked.to_vec());
    }
    let named: Vec<String> = said
        .split(',')
        .filter(|x| !x.is_empty())
        .map(str::to_string)
        .collect();
    match named.iter().find(|x| !asked.contains(x)) {
        Some(no) => Err(format!("OTHERS or ON_ONE_GPU: {no} is none of {asked:?}")),
        None => Ok(named),
    }
}

/// Whether the words that a step left on the `host` are those that its clients `heard`, each at its
/// place. With none there it is not, but for a drafter's first pass alone (`of_passes`): that one
/// gives nobody a word.
pub fn words_are(host: Option<&[i64]>, heard: &[(usize, i64)], of_passes: bool) -> bool {
    match host {
        Some(host) => heard
            .iter()
            .all(|(place, word)| host.get(*place) == Some(word)),
        None => of_passes && heard.is_empty(),
    }
}

/// The table by which the control `name` changes how many rows of each request a kernel lists, if
/// it does: `listed` of some store, alone or in the pair with that store's starts.
pub fn listed_in(name: &str) -> Option<String> {
    let alone = name
        .strip_prefix("Shared(\"")
        .and_then(|n| n.strip_suffix("\")"));
    let role = alone.or(name.split_once('+').map(|n| n.1))?;
    (role == "listed" || role.starts_with("listed.")).then(|| format!("Shared({role:?})"))
}

/// **The set in which such a table of the other set is seen**, by the rows that the two sets list.
/// A request's number there is its length less what it gave back (`slid_rows`), and a kernel leaves
/// out what lies behind it: a longer one of the other set changes nothing, a shorter one takes rows
/// away. So it shows for the table alone, and in a step of one request for the pair too, whose
/// starts are the same in both sets.
pub fn seen_in([zero, one]: [&[u32]; 2]) -> usize {
    let shorter = |a: &[u32], b: &[u32]| a.iter().zip(b).any(|(a, b)| a < b);
    usize::from(shorter(zero, one) || !shorter(one, zero))
}

/// The least that a pointer is moved by: every kernel here takes an address of so many bytes'
/// steps.
const LEAST_MOVE: u64 = 256;

/// **How far a pointer is moved that has `room` bytes from it to the end of its storage**: a `row`,
/// or the largest half of a half of one that fits twice, for the kernel reads on behind the moved
/// pointer. `None`: there is room for none.
pub fn moved_by(room: u64, row: u64) -> Option<u64> {
    let mut by = row;
    while 2 * by >= room {
        by /= 2;
        if by < LEAST_MOVE {
            return None;
        }
    }
    Some(by)
}

/// Whether the GPUs recorded equally many collectives for the program's own graphs, `each` one's
/// number.
///
/// # Errors
/// The numbers: a GPU that recorded more than another waits for sums that the other never makes.
pub fn recorded_alike(each: &[usize]) -> R<()> {
    match each.iter().all(|n| Some(n) == each.first()) {
        true => Ok(()),
        false => {
            Err(format!("the GPUs recorded {each:?} collectives for the controls, and each sum waits for all of them"))
        }
    }
}

/// The threads of the comparison.
#[derive(Clone, Copy, Debug)]
pub struct Home {
    threads: usize,
    piece: usize,
}

impl Home {
    /// Up to `threads` threads, one at the least, each with `piece` bytes at once.
    pub fn new(threads: usize, piece: usize) -> Self {
        Self {
            threads: threads.max(1),
            piece: piece.max(1),
        }
    }

    /// **`work` on each `each` neighbours of `out`**, with the number of the first of them and a
    /// buffer that the thread keeps, by up to as many threads as there are.
    ///
    /// # Errors
    /// What a `work` gave, and then not every other one ran; a thread that ended.
    fn on_all<T: Send>(
        self,
        out: &mut [T],
        each: usize,
        work: impl Fn(usize, &mut [T], &mut Vec<u8>) -> R<()> + Sync,
    ) -> R<()> {
        let each = each.max(1);
        let threads = self.threads.min(out.len().div_ceil(each));
        let next = Mutex::new(out.chunks_mut(each).enumerate());
        let failed = AtomicBool::new(false);
        let run = || -> R<()> {
            let mut buffer = vec![];
            while !failed.load(Relaxed) {
                let taken = next.lock().unwrap_or_else(PoisonError::into_inner).next();
                let Some((i, part)) = taken else { break };
                work(i * each, part, &mut buffer).inspect_err(|_| failed.store(true, Relaxed))?;
            }
            Ok(())
        };
        if threads <= 1 {
            return run();
        }
        std::thread::scope(|on| {
            let all: Vec<_> = (0..threads).map(|_| on.spawn(run)).collect();
            all.into_iter()
                .map(|t| {
                    t.join()
                        .unwrap_or_else(|_| Err("a thread that compares ended".into()))
                })
                .fold(Ok(()), R::and)
        })
    }

    /// **Where the snapshot that `read` gives is not `want`**, on `runs`, which are in order and
    /// apart. `read` fills a buffer from a place of the snapshot.
    ///
    /// # Errors
    /// Runs that are not in order, or not inside `want`; and what `read` gives.
    pub fn unlike(
        self,
        want: &[u8],
        runs: &[Run],
        read: impl Fn(usize, &mut [u8]) -> R<()> + Sync,
    ) -> R<Unlike> {
        let ordered = runs.windows(2).all(|w| w[0].end() <= w[1].at);
        let end = runs.last().map_or(0, Run::end);
        if !ordered || end > want.len() {
            return Err(format!(
                "runs out of order, or behind the {} bytes of a round",
                want.len()
            ));
        }
        let mut found = vec![None; end.div_ceil(self.piece)];
        self.on_all(&mut found, 1, |i, found, buffer| {
            let at = i * self.piece;
            buffer.resize(self.piece.min(end - at), 0);
            read(at, buffer)?;
            found.fill(Some(one(want, runs, at, buffer)));
            Ok(())
        })?;
        found.into_iter().try_fold(Unlike::default(), |all, x| {
            Ok(all.and(x.ok_or("a piece that no thread compared")?))
        })
    }

    /// The `n` bytes that `read` gives from the snapshot's first on.
    ///
    /// # Errors
    /// What `read` gives.
    pub fn whole(self, n: usize, read: impl Fn(usize, &mut [u8]) -> R<()> + Sync) -> R<Vec<u8>> {
        let mut out = vec![0; n];
        self.on_all(&mut out, self.piece, |at, part, _| read(at, part))?;
        Ok(out)
    }

    /// **In how many bytes `want` and `got` differ on each of `runs`, and at which place of the run
    /// first.**
    ///
    /// # Errors
    /// A run that is not inside both.
    pub fn told(
        self,
        [want, got]: [&[u8]; 2],
        runs: &[(usize, usize)],
    ) -> R<Vec<(usize, Option<usize>)>> {
        let least = want.len().min(got.len());
        if runs.iter().any(|(at, n)| at + n > least) {
            return Err(format!("a run behind the {least} bytes of a round"));
        }
        // A run in pieces, for one of them may be most of the round.
        let mut pieces: Vec<(usize, usize, usize, Option<usize>)> = runs
            .iter()
            .enumerate()
            .flat_map(|(r, (_, n))| {
                (0..*n)
                    .step_by(self.piece)
                    .map(move |from| (r, from, 0, None))
            })
            .collect();
        self.on_all(&mut pieces, 1, |_, pieces, _| {
            for (r, from, unlike, first) in pieces {
                let (at, n) = runs[*r];
                let to = n.min(*from + self.piece);
                let (w, g) = (&want[at + *from..at + to], &got[at + *from..at + to]);
                if w != g {
                    let differ = || w.iter().zip(g).map(|(w, g)| w != g);
                    *unlike = differ().filter(|x| *x).count();
                    *first = differ().position(|x| x).map(|i| *from + i);
                }
            }
            Ok(())
        })?;
        let mut out = vec![(0, None); runs.len()];
        for (r, _, unlike, first) in pieces {
            out[r] = (out[r].0 + unlike, out[r].1.or(first));
        }
        Ok(out)
    }

    /// **The number of each piece of `one` bytes in the first `n` bytes that `read` gives**, in
    /// order ([`sum`]).
    ///
    /// # Errors
    /// No whole number of pieces, and what `read` gives.
    pub fn sums(
        self,
        n: usize,
        one: usize,
        read: impl Fn(usize, &mut [u8]) -> R<()> + Sync,
    ) -> R<Vec<u64>> {
        if one == 0 || !n.is_multiple_of(one) {
            return Err(format!("no whole number of pieces of {one} bytes in {n}"));
        }
        let mut out = vec![0; n / one];
        self.on_all(&mut out, self.piece / one, |first, sums, buffer| {
            buffer.resize(sums.len() * one, 0);
            read(first * one, buffer)?;
            for (s, piece) in sums.iter_mut().zip(buffer.chunks_exact(one)) {
                *s = sum(piece);
            }
            Ok(())
        })?;
        Ok(out)
    }
}

/// A number made of all of `b`: another one where one byte is another.
fn sum(b: &[u8]) -> u64 {
    // Each step can be undone, so two runs of words that differ in one place differ to the end: in
    // their lane, and so in the lanes together.
    let step = |n: u64, w: u64| (n ^ w).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29);
    let word = |w: &[u8]| w.iter().rev().fold(0, |n, b| n << 8 | u64::from(*b));
    let mut lanes = [1u64, 2, 3, 4];
    let blocks = b.chunks_exact(32);
    let rest = blocks.remainder();
    for block in blocks {
        for (n, w) in lanes.iter_mut().zip(block.chunks_exact(8)) {
            *n = step(*n, <[u8; 8]>::try_from(w).map_or(0, u64::from_le_bytes));
        }
    }
    rest.chunks(8)
        .map(word)
        .chain(lanes)
        .fold(0xcbf2_9ce4_8422_2325, step)
}

/// [`Unlike`] of the piece `got`, which starts at `at`.
fn one(want: &[u8], runs: &[Run], at: usize, got: &[u8]) -> Unlike {
    let end = at + got.len();
    let mut out = Unlike::default();
    let from = runs.partition_point(|r| r.end() <= at);
    for r in runs[from..].iter().take_while(|r| r.at < end) {
        let (lo, hi) = (r.at.max(at), r.end().min(end));
        let (w, g) = (&want[lo..hi], &got[lo - at..hi - at]);
        if w == g {
            continue;
        }
        if r.counts {
            let first = w.iter().zip(g).position(|(w, g)| w != g).map(|i| lo + i);
            out = out.and(Unlike {
                first,
                scratch: false,
            });
        } else {
            out.scratch = true;
        }
    }
    out
}

/// The words of `bytes`, 4 bytes each.
fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect()
}

/// A list that a kernel sorted by owner, as a round left it.
#[derive(Clone, Copy)]
pub struct Sorted<'m> {
    /// Its places, in blocks of one length.
    pub list: &'m [u8],
    /// The owner of each block. The blocks of one owner are neighbours.
    pub owners: &'m [u8],
    /// How many places have an owner: one word.
    pub padded: &'m [u8],
}

impl Sorted<'_> {
    /// The places, the length of a block, the blocks' owners, and how many places have one.
    fn read(&self) -> R<(Vec<u32>, usize, Vec<u32>, usize)> {
        let (all, of, padded) = (words(self.list), words(self.owners), words(self.padded));
        let block = all.len().checked_div(of.len()).unwrap_or(0);
        let whole = (self.list.len(), self.owners.len(), self.padded.len())
            == (4 * block * of.len(), 4 * of.len(), 4);
        match padded[..] {
            [p] if whole && block > 0 => {
                let owned = usize::try_from(p).unwrap_or(usize::MAX).min(all.len());
                Ok((all, block, of, owned))
            }
            _ => Err(format!(
                "a list of {} bytes for the owners in {} bytes",
                self.list.len(),
                self.owners.len()
            )),
        }
    }

    /// **The list as its reader takes it.** The sort gives an entry the next free place of its
    /// owner by an atomic add: which one comes first is another at each run, and nothing asks for
    /// it. Here the entries of each owner stand in order, the places without an entry with them. So
    /// two lists come out alike exactly when each owner has the same entries, each as often, and as
    /// many places without one. What has no owner stays as it is.
    ///
    /// # Errors
    /// The list is not made of as many blocks as there are owners.
    pub fn by_owner(&self) -> R<Vec<u32>> {
        let (mut all, block, of, owned) = self.read()?;
        let mut from = 0;
        for one in of.chunk_by(|a, b| a == b) {
            let end = from + one.len() * block;
            all[from.min(owned)..end.min(owned)].sort_unstable();
            from = end;
        }
        Ok(all)
    }

    /// Where `got` is not alike for the reader of the list ([`Sorted::by_owner`]): the first such
    /// place, and how many.
    ///
    /// # Errors
    /// As [`Sorted::by_owner`].
    pub fn unlike(&self, got: &Sorted<'_>) -> R<Option<(usize, usize)>> {
        let (w, g) = (self.by_owner()?, got.by_owner()?);
        if w.len() != g.len() {
            return Err(format!("lists of {} and {} places", w.len(), g.len()));
        }
        let unlike = || {
            w.iter()
                .zip(&g)
                .enumerate()
                .filter(|(_, (w, g))| w != g)
                .map(|(i, _)| i)
        };
        Ok(unlike().next().map(|first| (first, unlike().count())))
    }

    /// **The places for two planted faults**: two places of other owners, and two neighbours of one
    /// owner that both hold an entry. A place without one holds the largest number of the list. By
    /// the counts alone, so it is right for every order inside an owner. `None` where the list has
    /// none: on a GPU to which one owner's entries went, or in a step of so few rows that no owner
    /// has two.
    ///
    /// # Errors
    /// As [`Sorted::by_owner`].
    pub fn to_plant(self) -> R<[Option<(usize, usize)>; 2]> {
        let (all, block, of, owned) = self.read()?;
        let none = all.iter().max().copied();
        let other = of
            .windows(2)
            .position(|w| w[0] != w[1])
            .map(|i| (i + 1) * block)
            .filter(|i| *i < owned);
        let entry = |i: usize| i < owned && Some(all[i]) != none;
        let pair = (0..owned).find(|i| (i + 1) % block != 0 && entry(*i) && entry(i + 1));
        Ok([other.map(|o| (0, o)), pair.map(|p| (p, p + 1))])
    }
}

/// **The lists that a unit's own launches sort**, each with the buffers of its owners and of its
/// length. `role` says whether a name is that of a list (0), of its owners (1) or of its length
/// (2), `named` whether a launch of the unit is given the buffer's first byte. A plan lays buffers
/// of other times on one storage, and all are among `buffers`: what a unit writes there may be the
/// result of another kernel. So a list counts only where the unit is given all three.
pub fn own_lists<S: Copy>(
    buffers: &[(String, S)],
    role: impl Fn(&str, usize) -> bool,
    named: impl Fn(S) -> bool,
) -> Vec<[S; 3]> {
    let of = |k: usize| {
        buffers
            .iter()
            .filter(|b| role(&b.0, k) && named(b.1))
            .map(|b| b.1)
            .collect::<Vec<_>>()
    };
    let (lists, owners, padded) = (of(0), of(1), of(2));
    lists
        .into_iter()
        .filter_map(|l| Some([l, *owners.first()?, *padded.first()?]))
        .collect()
}

/// The bytes of a tensor map.
pub const MAP: usize = 128;
/// The rows of a block of the rule for prompts.
const BLOCK: u32 = 64;
// The first bytes of a map, which a kernel stores; its address and its length are among them.
const STORED: usize = 64;
const ADDRESS: std::ops::Range<usize> = 0..8;
const LENGTH: std::ops::Range<usize> = 36..40;

/// **The tensor maps that the blocks of a launch note, one or more kinds for each processor**, as a
/// step may leave them. Each block writes the maps of the processor that it runs on and is their
/// only reader, so which processor holds which is another in each run; and the launches of a step's
/// layers share the buffer, so a processor that had no block in the last layer keeps an earlier
/// one's, or none.
#[derive(Clone, Copy)]
pub struct Maps<'m> {
    /// What lay there before the step's first such launch.
    pub start: &'m [u8],
    /// The row at which the first of the step's runs begins: 0, but where requests that the rule
    /// leaves out stand before them.
    pub from: u32,
    /// The ends of the step's runs, one of which less 1 is the length of a stored map. Each run
    /// begins where the one before it ends.
    pub ends: &'m [u32],
    /// For each kind, the addresses that the step's launches are given.
    pub own: &'m [Vec<u64>],
    /// Of each map, whether it is still there after the step ([`staying`]). Of the others nothing
    /// is asked: a later launch wrote its results over them.
    pub stays: &'m [bool],
}

/// What the program writes over the maps after the last launch that notes any, in one round and in
/// another.
pub const MARKS: [u8; 2] = [0x5a, 0xa5];

/// **Which maps are still there after a step**: `ends` is what two rounds leave where [`MARKS`] was
/// written after the last launch that notes, each round with its own. A byte that holds both marks
/// was written by no later launch, one that is the same in both rounds by one.
///
/// # Errors
/// A byte that is neither: a later launch gave another result over another mark, so it reads what
/// the notes left. A map of which a later launch wrote a part.
pub fn staying([one, two]: [&[u8]; 2]) -> R<Vec<bool>> {
    if one.len() != two.len() || !one.len().is_multiple_of(MAP) {
        return Err(format!("maps of {} and {} bytes", one.len(), two.len()));
    }
    let of_map = |(i, (one, two)): (usize, (&[u8], &[u8]))| {
        let stays = |b: usize| {
            match [one[b], two[b]] {
            both if both == MARKS => Ok(true),
            [a, b] if a == b => Ok(false),
            [x, y] => Err(format!("map {i}, byte {b}: a later launch left {x} over one mark and {y} over another, so it reads what the notes left")),
        }
        };
        let first = stays(0)?;
        for b in 1..MAP {
            if stays(b)? != first {
                return Err(format!(
                    "map {i}, byte {b}: a later launch wrote a part of the map alone"
                ));
            }
        }
        Ok(first)
    };
    one.chunks(MAP)
        .zip(two.chunks(MAP))
        .enumerate()
        .map(of_map)
        .collect()
}

/// The number that the bytes `b` spell, the lowest first.
fn little(b: &[u8]) -> u64 {
    b.iter().rev().fold(0, |x, b| x << 8 | u64::from(*b))
}

impl Maps<'_> {
    /// **The first byte at which two rounds' maps are not those of the step's launches.** Each map
    /// is as it started; or it is stored: its address is one of its kind's, its length a run's end
    /// less 1, the other bytes that a kernel stores are the same in all stored maps of the kind in
    /// both rounds, and those after are as they started.
    pub fn unlike(&self, rounds: [&[u8]; 2]) -> Option<usize> {
        let kinds = self.own.len();
        let whole = kinds > 0 && self.start.len().is_multiple_of(MAP * kinds);
        let told = self.stays.len() * MAP == self.start.len();
        if !whole || !told || rounds.iter().any(|r| r.len() != self.start.len()) {
            return Some(0);
        }
        let mut one: Vec<Option<&[u8]>> = vec![None; kinds];
        for round in rounds {
            for (i, (was, is)) in self.start.chunks(MAP).zip(round.chunks(MAP)).enumerate() {
                if was == is || !self.stays[i] {
                    continue;
                }
                let of = *one[i % kinds].get_or_insert(is);
                let address = self.own[i % kinds].contains(&little(&is[ADDRESS]));
                let length = self
                    .ends
                    .iter()
                    .any(|e| u64::from(*e) == little(&is[LENGTH]) + 1);
                let wrong = |b: &usize| {
                    if ADDRESS.contains(b) {
                        !address
                    } else if LENGTH.contains(b) {
                        !length
                    } else {
                        is[*b] != if *b < STORED { of[*b] } else { was[*b] }
                    }
                };
                if let Some(b) = (0..MAP).find(wrong) {
                    return Some(i * MAP + b);
                }
            }
        }
        None
    }

    /// How many maps of `round` are stored.
    pub fn stored(&self, round: &[u8]) -> usize {
        let all = self
            .start
            .chunks(MAP)
            .zip(round.chunks(MAP))
            .zip(self.stays);
        all.filter(|((was, is), stays)| **stays && was != is)
            .count()
    }

    /// **What `round` stored of each kind**: of the first stored map the bytes that a kernel
    /// stores, without the address and the length, for which [`Maps::unlike`] has the launch's and
    /// the runs'. The launches of a step store the same there. `None`: no map of the kind is
    /// stored.
    pub fn of_kinds(&self, round: &[u8]) -> Vec<Option<Vec<u8>>> {
        let kinds = self.own.len();
        let mut out = vec![None; kinds];
        for (i, (was, is)) in self.start.chunks(MAP).zip(round.chunks(MAP)).enumerate() {
            if was != is && self.stays.get(i) == Some(&true) && out[i % kinds].is_none() {
                out[i % kinds] = is
                    .get(..STORED)
                    .map(|x| [&x[ADDRESS.end..LENGTH.start], &x[LENGTH.end..]].concat());
            }
        }
        out
    }

    /// Whether some run ends inside a block of [`BLOCK`] rows: only for such a last block does a
    /// processor store its maps. So too for the step's last run, since our build of the rule is
    /// told one run more than there are; a build told the true number would leave that run's maps
    /// to its launch, and none here.
    pub fn is_due(&self) -> bool {
        std::iter::once(&self.from)
            .chain(self.ends)
            .zip(self.ends)
            .any(|(from, end)| !(end - from).is_multiple_of(BLOCK))
    }

    /// **An end after the last run's**: that of its last block, or of one block more where the run
    /// fills its own. With the length to there a launch writes rows that no request has.
    pub fn too_far(&self) -> Option<u32> {
        let (from, end) = match self.ends {
            [] => return None,
            [end] => (self.from, *end),
            [.., from, end] => (*from, *end),
        };
        let rows = end.checked_sub(from)?;
        from.checked_add(if rows.is_multiple_of(BLOCK) {
            rows + BLOCK
        } else {
            rows.next_multiple_of(BLOCK)
        })
    }

    /// `start` with maps stored for the processors `on`, each with the address `address` picks of
    /// its kind's and the length `length`.
    fn made(
        &self,
        on: &[usize],
        address: impl Fn(&[u64]) -> Option<u64>,
        length: u32,
    ) -> Option<Vec<u8>> {
        let (mut out, kinds) = (self.start.to_vec(), self.own.len());
        for (p, (k, own)) in on
            .iter()
            .flat_map(|p| self.own.iter().enumerate().map(move |k| (p, k)))
        {
            let map = out.chunks_mut(MAP).nth(p * kinds + k)?;
            map[..STORED].fill(0xA0 + u8::try_from(k).ok()?);
            map[ADDRESS].copy_from_slice(&address(own)?.to_le_bytes());
            map[LENGTH].copy_from_slice(&length.to_le_bytes());
        }
        Some(out)
    }

    /// **The rule on made-up rounds**: other processors, other layers' addresses and other runs'
    /// lengths are alike; an address that no launch is given, or of the other kind, a length that
    /// is no run's, `not_an_end` among them, and one other byte anywhere else are found where they
    /// are.
    ///
    /// # Errors
    /// One of them was not.
    pub fn planted(&self, not_an_end: &[u32]) -> R<()> {
        let (Some(first), Some(last)) = (self.ends.first(), self.ends.last()) else {
            return Err("no run".into());
        };
        let kinds = self.own.len();
        let a = self.made(&[0, 1], |own| own.first().copied(), first.wrapping_sub(1));
        let b = self.made(&[1, 2], |own| own.last().copied(), last.wrapping_sub(1));
        let (Some(a), Some(b)) = (a, b) else {
            return Err("no three processors, or a kind without an address".into());
        };
        let alike = [[&a, &b], [&b, &a], [&a, &a]]
            .iter()
            .all(|[x, y]| self.unlike([x, y]).is_none());
        let nothing = self.unlike([self.start, self.start]).is_none()
            && self.unlike([self.start, &b]).is_none();
        if !alike || !nothing {
            return Err("tensor maps: right rounds are told apart".into());
        }
        // In the last map that round `b` stores: the last kind's, on processor 2.
        let at = (2 * kinds + kinds - 1) * MAP;
        let seen = |from: usize, bytes: &[u8]| {
            let mut wrong = b.clone();
            wrong[at + from..at + from + bytes.len()].copy_from_slice(bytes);
            wrong == b
                || self
                    .unlike([&a, &wrong])
                    .is_some_and(|x| (at..at + MAP).contains(&x))
        };
        let other = |i: usize| [b[at + i] ^ 1];
        let bytes = [8, 35, 40, 63, 64, 127]
            .iter()
            .all(|i| seen(*i, &other(*i)));
        let of_no_kind = self
            .own
            .iter()
            .flatten()
            .filter(|x| !self.own[kinds - 1].contains(x));
        let addresses =
            seen(0, &1u64.to_le_bytes()) && of_no_kind.clone().all(|x| seen(0, &x.to_le_bytes()));
        let no_run = |l: &&u32| !self.ends.contains(l);
        let mut lengths = not_an_end.iter().chain(&[0, u32::MAX]).filter(no_run);
        if bytes && addresses && lengths.all(|l| seen(36, &l.wrapping_sub(1).to_le_bytes())) {
            Ok(())
        } else {
            Err("tensor maps: a planted fault was not seen".into())
        }
    }
}

/// A place for a planted fault: [`PLANTED`] bytes at `at`, inside the run `run`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Plant {
    pub what: String,
    pub at: usize,
    pub run: usize,
}

/// **Where to change bytes, so that a comparison that is blind somewhere is told**: the last bytes
/// of one run of each kind that `kind` names, the first of the last run that counts, and one place
/// on the edge of two pieces of `piece` bytes, where a comparison in parts goes wrong first. Of a
/// kind the run in the middle of the list is taken.
pub fn plants(runs: &[Run], piece: usize, kind: impl Fn(usize) -> Option<String>) -> Vec<Plant> {
    let mut kinds: Vec<(String, Vec<usize>)> = vec![];
    let wide = |r: &Run| r.counts && r.bytes >= PLANTED;
    for (i, _) in runs.iter().enumerate().filter(|(_, r)| wide(r)) {
        let Some(k) = kind(i) else { continue };
        match kinds.iter_mut().find(|x| x.0 == k) {
            Some(x) => x.1.push(i),
            None => kinds.push((k, vec![i])),
        }
    }
    let mut out: Vec<Plant> = vec![];
    for (what, of) in kinds {
        let run = of[of.len() / 2];
        out.push(Plant {
            what: format!("the end of {what}"),
            at: runs[run].end() - PLANTED,
            run,
        });
    }
    if let Some((run, r)) = runs.iter().enumerate().rev().find(|(_, r)| wide(r)) {
        out.push(Plant {
            what: "the first bytes of the last run".into(),
            at: r.at,
            run,
        });
    }
    let half = PLANTED / 2;
    let edge = |r: &Run| {
        let e = (r.at + half).next_multiple_of(piece);
        (r.counts && e >= half && e + half <= r.end()).then_some(e - half)
    };
    if let Some((run, at)) = runs
        .iter()
        .enumerate()
        .find_map(|(i, r)| edge(r).map(|at| (i, at)))
    {
        out.push(Plant {
            what: "the edge of two pieces".into(),
            at,
            run,
        });
    }
    out
}

/// **The pieces `at` of a GPU's memory for copies to or from the host**, neighbours joined: the
/// first byte, where it lies on the host, and how many. There each piece starts at a multiple
/// of 256. A copy has to lie inside one allocation, and on a card two of them may lie side by side:
/// a piece where one begins (`begins`) is joined to none before it.
pub fn joined(at: &[(u64, usize)], begins: &HashSet<u64>) -> Vec<(u64, u64, usize)> {
    let (mut out, mut off): (Vec<(u64, u64, usize)>, u64) = (vec![], 0);
    for (gpu, n) in at {
        let next = |r: &&mut (u64, u64, usize)| r.0 + r.2 as u64 == *gpu && r.1 + r.2 as u64 == off;
        match out
            .last_mut()
            .filter(next)
            .filter(|_| !begins.contains(gpu))
        {
            Some(r) => r.2 += n,
            None => out.push((*gpu, off, *n)),
        }
        off += (*n as u64).next_multiple_of(256);
    }
    out
}
