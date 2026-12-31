//! **What a whole load left of each weight**, as lines that two programs write and one of them
//! compares: each part of a weight that a plan reads, by the names of its tensors in the checkpoint
//! and the operator that cuts it, with the SHA-256 of its bytes in the order of its numbers. So the
//! lines do not say where a part lies, on which GPU, or beside what: a quarter that one program
//! uploads by itself, and that another cuts out of a whole matrix on the GPU, has one line in both.
//!
//! The part on the GPUs is `loaded_on.rs`; tests/engine_loaded.rs asks this one on host memory.
use super::ranges::Span;
use coral_tcb::digest::sha256;
use std::collections::{BTreeMap, BTreeSet};

type R<T> = Result<T, String>;

/// So many bytes have one digest of their own: a part that is another one is told by the first such
/// piece of it.
pub const PIECE_OF_PART: usize = 1 << 24;

/// One part of a weight on one GPU. Of codes with scales the codes are one, `cell` 0, and the
/// scales another, `cell` 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Told {
    pub name: String,
    pub cell: usize,
    pub gpu: usize,
    pub bytes: u64,
    /// The digest of each [`PIECE_OF_PART`] bytes of it, in order.
    pub pieces: Vec<[u8; 32]>,
}

fn hex(x: &[u8]) -> String {
    x.iter().map(|b| format!("{b:02x}")).collect()
}

impl Told {
    /// `<GPU> <cell> <bytes> <digests, by commas> <name>`.
    #[must_use]
    pub fn line(&self) -> String {
        let pieces: Vec<String> = self.pieces.iter().map(|p| hex(p)).collect();
        let (gpu, cell, bytes) = (self.gpu, self.cell, self.bytes);
        format!("{gpu} {cell} {bytes} {} {}", pieces.join(","), self.name)
    }

    /// The part that [`Told::line`] wrote.
    ///
    /// # Errors
    /// A line of another form.
    pub fn of(line: &str) -> R<Told> {
        let wrong = || format!("no line of a loaded weight: {line}");
        let mut words = line.splitn(5, ' ');
        let mut next = || words.next().ok_or_else(wrong);
        let number = |x: &str| x.parse::<u64>().map_err(|_| wrong());
        let (gpu, cell, bytes) = (number(next()?)?, number(next()?)?, number(next()?)?);
        let digest = |x: &str| -> R<[u8; 32]> {
            let byte = |i: usize| {
                x.get(2 * i..2 * i + 2)
                    .and_then(|b| u8::from_str_radix(b, 16).ok())
            };
            let all: Vec<u8> = (0..32).filter_map(byte).collect();
            all.try_into().map_err(|_| wrong())
        };
        let pieces = next()?.split(',').map(digest).collect::<R<Vec<_>>>()?;
        let name = next()?.to_string();
        let small = |n: u64| usize::try_from(n).map_err(|_| wrong());
        Ok(Told {
            name,
            cell: small(cell)?,
            gpu: small(gpu)?,
            bytes,
            pieces,
        })
    }

    fn what(&self) -> String {
        let of = if self.cell == 0 { "" } else { ", its scales" };
        format!("{}{of}, GPU {}", self.name, self.gpu)
    }
}

/// **What of `here` is not as `there` has it**, a line for each part: another byte in it, by its
/// first piece that differs; another length; or no such part there. A part of `there` that is
/// nowhere in `here` is told too, with the same words as one that is not there. A whole weight of
/// which `there` has parts alone is as good as those: each of them has to be in `here` too, on the
/// same GPU, and together they are all of it. Empty: each part is there with the same bytes.
///
/// # Errors
/// Two GPUs of `there` that hold the same part with other bytes: it is no measure for anything.
pub fn unlike(here: &[Told], there: &[Told]) -> R<Vec<String>> {
    let mut of: BTreeMap<(&str, usize), &Told> = BTreeMap::new();
    for t in there {
        let had = of.insert((&t.name, t.cell), t);
        if had.is_some_and(|x| (x.bytes, &x.pieces) != (t.bytes, &t.pieces)) {
            return Err(format!(
                "the other program's own GPUs hold {} with other bytes",
                t.what()
            ));
        }
    }
    let on: BTreeSet<(usize, &str, usize)> = here
        .iter()
        .map(|x| (x.gpu, x.name.as_str(), x.cell))
        .collect();
    let has = |gpu: usize, name: &str, cell: usize| on.contains(&(gpu, name, cell));
    let mut out = vec![];
    for x in here {
        let Some(y) = of.get(&(x.name.as_str(), x.cell)) else {
            // Its parts were cut out of it here and have lines of their own, which are held against
            // the other program's.
            let parts: BTreeSet<Slice> = of
                .keys()
                .filter(|k| k.1 == x.cell && has(x.gpu, k.0, k.1))
                .filter_map(|k| slice_of(k.0).filter(|s| s.0 == x.name))
                .map(|s| s.1)
                .collect();
            if are_whole(&parts) {
                continue;
            }
            out.push(format!("{}: the other program has no such part", x.what()));
            continue;
        };
        if x.bytes != y.bytes || x.pieces.len() != y.pieces.len() {
            out.push(format!(
                "{}: {} bytes, and {} in the other program",
                x.what(),
                x.bytes,
                y.bytes
            ));
            continue;
        }
        let odd = x.pieces.iter().zip(&y.pieces).filter(|(a, b)| a != b);
        let n = odd.count();
        if let Some(first) = x.pieces.iter().zip(&y.pieces).position(|(a, b)| a != b) {
            out.push(format!(
                "{}: other bytes in {n} of its {} pieces of {PIECE_OF_PART}, the first is piece {first}",
                x.what(),
                x.pieces.len()
            ));
        }
    }
    let had: BTreeSet<(&str, usize)> = here.iter().map(|x| (x.name.as_str(), x.cell)).collect();
    let lacks = of.iter().filter(|(k, _)| !had.contains(*k));
    out.extend(lacks.map(|(_, t)| format!("{}: only the other program has this part", t.what())));
    Ok(out)
}

/// What stands between a weight and the operator that cuts a part of it, in a part's name.
pub const CUT: &str = " | ";

/// The rows, the numbers of a row, the first of them and how many: a part of a weight, as
/// `coral/slice` cuts it.
pub type Slice = [u64; 4];

/// The weight and the cut of a part named `name`; `None` for a whole weight, and for a part of
/// another operator.
#[must_use]
pub fn slice_of(name: &str) -> Option<(&str, Slice)> {
    let (weight, op) = name.split_once(CUT)?;
    let numbers = op.strip_prefix("coral/slice [")?.strip_suffix(']')?;
    let all: Option<Vec<u64>> = numbers.split(", ").map(|x| x.parse().ok()).collect();
    Some((weight, all?.try_into().ok()?))
}

/// **The runs of the part `of` a whole weight that lies in `whole`**, in the order of its numbers.
/// For a weight that one program has whole and another one in parts.
///
/// # Errors
/// A cut that is no cut of so many bytes.
pub fn part_of(whole: &[Span], of: Slice) -> R<Vec<Span>> {
    let [rows, line, first, count] = of;
    let bytes: u64 = whole.iter().map(|x| x.bytes).sum();
    let numbers = rows.checked_mul(line).filter(|n| *n > 0);
    let width = numbers
        .filter(|n| bytes.is_multiple_of(*n))
        .map(|n| bytes / n);
    let inside = first.checked_add(count).is_some_and(|end| end <= line);
    let (Some(width), true) = (width.filter(|w| *w > 0), inside && count > 0) else {
        return Err(format!("{of:?} is no part of a weight of {bytes} bytes"));
    };
    let mut out = Vec::<Span>::new();
    // The run that has the next byte, and how many bytes stand in those before it.
    let (mut k, mut before) = (0, 0);
    for row in 0..rows {
        let (mut from, end) = (
            (row * line + first) * width,
            (row * line + first + count) * width,
        );
        while from < end {
            while before + whole[k].bytes <= from {
                before += whole[k].bytes;
                k += 1;
            }
            let n = (end - from).min(before + whole[k].bytes - from);
            let at = whole[k].at + (from - before);
            match out.last_mut() {
                Some(last) if last.gpu == whole[k].gpu && last.end() == at => last.bytes += n,
                _ => out.push(Span {
                    gpu: whole[k].gpu,
                    at,
                    bytes: n,
                }),
            }
            from += n;
        }
    }
    Ok(out)
}

/// Whether the parts `all` are together the whole weight, each number in one of them.
#[must_use]
pub fn are_whole(all: &BTreeSet<Slice>) -> bool {
    let mut next = 0;
    let Some([rows, line, ..]) = all.first().copied() else {
        return false;
    };
    for [r, l, first, count] in all {
        if [*r, *l, *first] != [rows, line, next] {
            return false;
        }
        next += count;
    }
    next == line
}

/// `runs` without the bytes that stand in an earlier one: numbers of one block share a scale, and
/// each names it.
#[must_use]
pub fn first_seen(runs: Vec<Span>) -> Vec<Span> {
    // By its first byte, where each run ends that was seen. Runs that lie over each other are few,
    // and a table has 100,000 rows.
    let mut seen = BTreeMap::<(usize, u64), u64>::new();
    let mut out = Vec::<Span>::new();
    for x in runs {
        let mut at = x.at;
        while at < x.end() {
            let before = seen.range(..=(x.gpu, at)).next_back();
            if let Some((_, end)) = before.filter(|(k, end)| k.0 == x.gpu && **end > at) {
                at = *end;
                continue;
            }
            let next = seen.range((x.gpu, at)..(x.gpu, x.end())).next();
            let end = next.map_or(x.end(), |(k, _)| k.1);
            seen.insert((x.gpu, at), end);
            match out.last_mut() {
                Some(last) if last.gpu == x.gpu && last.end() == at => last.bytes += end - at,
                _ => out.push(Span {
                    gpu: x.gpu,
                    at,
                    bytes: end - at,
                }),
            }
            at = end;
        }
    }
    out
}

/// The bytes of parts on their way to their digests, some at a time: a GPU gives them in order, and
/// threads take the pieces of several parts side by side.
pub struct Digests {
    done: Vec<Vec<[u8; 32]>>,
    waiting: Vec<(usize, Vec<u8>)>,
    held: usize,
    most: usize,
    threads: usize,
}

impl Digests {
    /// For `parts` parts, with at most about `most` bytes held at once.
    #[must_use]
    pub fn new(parts: usize, most: usize, threads: usize) -> Digests {
        Digests {
            done: vec![vec![]; parts],
            waiting: vec![],
            held: 0,
            most,
            threads: threads.max(1),
        }
    }

    /// The next bytes of part `part`. All of one part come before those of the next.
    pub fn more(&mut self, part: usize, mut bytes: &[u8]) {
        while !bytes.is_empty() {
            let new = self
                .waiting
                .last()
                .is_none_or(|(p, x)| *p != part || x.len() == PIECE_OF_PART);
            if new {
                if self.held >= self.most {
                    self.sum();
                }
                self.waiting.push((part, vec![]));
            }
            let Some((_, last)) = self.waiting.last_mut() else {
                return;
            };
            let (now, rest) = bytes.split_at(bytes.len().min(PIECE_OF_PART - last.len()));
            last.extend_from_slice(now);
            self.held += now.len();
            bytes = rest;
        }
    }

    /// Whole pieces alone wait here, but at the end.
    fn sum(&mut self) {
        let waiting = std::mem::take(&mut self.waiting);
        self.held = 0;
        let next = std::sync::atomic::AtomicUsize::new(0);
        let some = || {
            let mut out = vec![];
            while let Some((_, x)) =
                waiting.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
            {
                out.push((x.as_ptr() as usize, sha256(x)));
            }
            out
        };
        let mut found: BTreeMap<usize, [u8; 32]> = BTreeMap::new();
        std::thread::scope(|scope| {
            let all: Vec<_> = (0..self.threads.min(waiting.len()))
                .map(|_| scope.spawn(some))
                .collect();
            for x in all {
                found.extend(x.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
            }
        });
        for (part, x) in &waiting {
            self.done[*part].extend(found.get(&(x.as_ptr() as usize)));
        }
    }

    /// The digests of each part's pieces.
    #[must_use]
    pub fn end(mut self) -> Vec<Vec<[u8; 32]>> {
        self.sum();
        self.done
    }
}

/// The bytes of `bytes`, which stand at `at`, that are not `pattern`: each run of them.
#[must_use]
pub fn not_as_laid(at: Span, bytes: &[u8], pattern: u8) -> Vec<Span> {
    if bytes.iter().all(|b| *b == pattern) {
        return vec![];
    }
    let mut out: Vec<Span> = vec![];
    for (i, _) in bytes.iter().enumerate().filter(|(_, b)| **b != pattern) {
        let one = at.at + i as u64;
        match out.last_mut() {
            Some(last) if last.end() == one => last.bytes += 1,
            _ => out.push(Span {
                gpu: at.gpu,
                at: one,
                bytes: 1,
            }),
        }
    }
    out
}
