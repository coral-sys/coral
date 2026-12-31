//! **A port that every GPU has a copy of.** A kernel that runs once on each GPU reads the port's
//! numbers from its own GPU. The contract names them once, as the port of GPU 0, and says of the
//! others that they hold the same (`mirror` in `kernel_contract.rs`). So whoever makes other
//! numbers for the port has to write them on every GPU: with GPU 0's alone the kernels of the
//! others would be asked about numbers that they do not have. Here is which byte of a GPU goes with
//! which of GPU 0's.
use super::super::ranges::{both, joined, Span};
use super::places::Place;
use super::{Said, R};
use coral_oracle::judge::stored::Elem;
use std::collections::{BTreeMap, BTreeSet};

/// Which bytes go together: the port's GPU, the copy's, and how much higher the copy lies.
type Way = (usize, usize, i128);

/// **The bytes of the ports that have copies**, each with where the copy of it lies.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Copies(BTreeMap<Way, Vec<Span>>);

/// `at`, bytes of the port, on the way to their copy.
fn there((_, gpu, by): Way, at: Span) -> R<Span> {
    let to =
        u64::try_from(i128::from(at.at) + by).map_err(|_| format!("{at:x?} has a copy nowhere"))?;
    Ok(Span {
        gpu,
        at: to,
        bytes: at.bytes,
    })
}

impl Copies {
    /// `own` has the places of a port by item, and `copy` those of its copy on another GPU: item
    /// for item the same numbers in the same order.
    ///
    /// # Errors
    /// An item that reads another number of bytes there.
    pub fn add(&mut self, own: &[Place], copy: &[Place]) -> R<()> {
        if own.len() != copy.len() {
            return Err(format!("{} items and a copy for {}", own.len(), copy.len()));
        }
        if let Some(item) = (0..own.len()).find(|i| own[*i].bytes() != copy[*i].bytes()) {
            return Err(format!(
                "item {item} reads {} bytes, and {} of the copy",
                own[item].bytes(),
                copy[item].bytes()
            ));
        }
        // Of the items that read one list the one that reads the most of it has all the others'
        // bytes, on both GPUs.
        let mut longest: Vec<usize> = (0..own.len()).collect();
        longest.sort_by_key(|i| std::cmp::Reverse(own[*i].len()));
        let mut had = BTreeSet::new();
        longest.retain(|i| had.insert((own[*i].as_ptr(), copy[*i].as_ptr())));
        for item in longest {
            let (mut a, mut b) = (own[item].iter().copied(), copy[item].iter().copied());
            let (mut x, mut y) = (a.next(), b.next());
            while let (Some(one), Some(other)) = (x, y) {
                let bytes = one.bytes.min(other.bytes);
                if bytes > 0 {
                    let by = i128::from(other.at) - i128::from(one.at);
                    let way = (one.gpu, other.gpu, by);
                    self.0.entry(way).or_default().push(Span { bytes, ..one });
                }
                let rest = |s: Span| Span {
                    at: s.at + bytes,
                    bytes: s.bytes - bytes,
                    ..s
                };
                x = Some(rest(one)).filter(|s| s.bytes > 0).or_else(|| a.next());
                y = Some(rest(other))
                    .filter(|s| s.bytes > 0)
                    .or_else(|| b.next());
            }
        }
        for of in self.0.values_mut() {
            *of = joined(std::mem::take(of));
        }
        Ok(())
    }

    /// Every piece of a port with its copy.
    ///
    /// # Errors
    /// A copy that lies nowhere.
    pub fn pairs(&self) -> R<Vec<(Span, Span)>> {
        let all = self
            .0
            .iter()
            .flat_map(|(way, of)| of.iter().map(|s| (*way, *s)));
        all.map(|(way, s)| Ok((s, there(way, s)?))).collect()
    }

    /// **Refuses copies that cannot all be written**: one byte that is the copy of two, for what is
    /// laid for one of them would stand in the other's place; and a byte of a port that is the copy
    /// of another.
    ///
    /// # Errors
    /// The first of them.
    pub fn check(&self) -> R<()> {
        let pairs = self.pairs()?;
        let own = joined(pairs.iter().map(|x| x.0).collect());
        let mut copies: Vec<Span> = pairs.iter().map(|x| x.1).collect();
        copies.sort_unstable();
        if let Some(w) = copies
            .windows(2)
            .find(|w| w[0].gpu == w[1].gpu && w[0].end() > w[1].at)
        {
            return Err(format!("{:x?} is a copy of two places of a port", w[1]));
        }
        let over = both(&joined(copies), &own);
        over.first().map_or(Ok(()), |s| {
            Err(format!("{s:x?} is a port's and the copy of another"))
        })
    }

    /// **Where else the bytes at `at` stand**: which of them, counted from `at`'s first, and the
    /// copy's place.
    ///
    /// # Errors
    /// A copy that lies nowhere.
    pub fn of(&self, at: Span) -> R<Vec<(std::ops::Range<usize>, Span)>> {
        let mut out = vec![];
        for (way, of) in self.0.iter().filter(|x| x.0 .0 == at.gpu) {
            // They lie in order, none over another.
            let first = of.partition_point(|s| s.end() <= at.at);
            for s in of[first..].iter().take_while(|s| s.at < at.end()) {
                let (from, end) = (s.at.max(at.at), s.end().min(at.end()));
                let of_at = |x: u64| usize::try_from(x - at.at).map_err(|e| e.to_string());
                let one = Span {
                    at: from,
                    bytes: end - from,
                    ..at
                };
                out.push((of_at(from)?..of_at(end)?, there(*way, one)?));
            }
        }
        Ok(out)
    }

    /// `all` as they are to be written: each piece, and behind it its copies.
    ///
    /// # Errors
    /// A copy that lies nowhere.
    pub fn with<'b>(&self, all: &[(Span, &'b [u8])]) -> R<Vec<(Span, &'b [u8])>> {
        let mut out = vec![];
        for (at, bytes) in all {
            out.push((*at, *bytes));
            for (part, to) in self.of(*at)? {
                let part = bytes.get(part).ok_or("fewer bytes than their place has")?;
                out.push((to, part));
            }
        }
        Ok(out)
    }
}

/// **The memory and the launches of a unit, each GPU for itself**: what is written goes to its
/// place alone, and to no copy.
pub trait EachGpu {
    /// The bytes of each span.
    ///
    /// # Errors
    /// The GPU's.
    fn read(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>>;
    /// # Errors
    /// As [`EachGpu::read`].
    fn write(&mut self, all: &[(Span, &[u8])]) -> R<()>;
    /// All launches of the unit, waited for.
    ///
    /// # Errors
    /// A launch that failed.
    fn launch(&mut self) -> R<()>;
}

/// The most bytes of a port that are held against its copy at once.
const AT_ONCE: usize = 1 << 26;

/// What stood in memory.
pub type Stood = Vec<(Span, Vec<u8>)>;

/// Asked of a part of a port with the same part of its copy, and the bytes of both: whether that is
/// enough.
type Look<'l> = dyn FnMut(&mut dyn EachGpu, (Span, Span), [&[u8]; 2]) -> R<bool> + 'l;

impl Copies {
    /// Asks `look` of every part of every port with its copy, some at a time, until it has enough.
    fn each_part(&self, on: &mut dyn EachGpu, look: &mut Look<'_>) -> R<()> {
        let part = |s: Span, from: u64| Span {
            at: s.at + from,
            bytes: (s.bytes - from).min(AT_ONCE as u64),
            ..s
        };
        let parts = self.pairs()?.into_iter().flat_map(|(own, copy)| {
            (0..own.bytes)
                .step_by(AT_ONCE)
                .map(move |from| (part(own, from), part(copy, from)))
        });
        let parts: Vec<(Span, Span)> = parts.collect();
        let mut left = &parts[..];
        while !left.is_empty() {
            let mut held = 0;
            let n = left
                .iter()
                .take_while(|x| {
                    let more = held == 0 || held + x.0.bytes <= AT_ONCE as u64;
                    held += x.0.bytes;
                    more
                })
                .count();
            let (some, rest) = left.split_at(n);
            left = rest;
            let all: Vec<Span> = some.iter().flat_map(|x| [x.0, x.1]).collect();
            let got = on.read(&all)?;
            if got.len() != all.len()
                || all.iter().zip(&got).any(|(s, b)| s.bytes != b.len() as u64)
            {
                return Err("the copies of a port were not read whole".into());
            }
            for (both, bytes) in some.iter().zip(got.chunks_exact(2)) {
                if look(on, *both, [&bytes[0], &bytes[1]])? {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// **The first byte of a port that is another one in its copy**, in words. The contract says
    /// nothing of a unit whose copies differ, so a step that brings it there is wrong itself.
    ///
    /// # Errors
    /// The GPU's.
    pub fn unlike(&self, on: &mut dyn EachGpu) -> R<Option<String>> {
        let mut out = None;
        self.each_part(on, &mut |_, (own, copy), [was, is]| {
            out = was.iter().zip(is).position(|(a, b)| a != b).map(|k| {
                format!(
                    "the step's own numbers: GPU {}'s copy has {:02x} at {:x}, and GPU {} has {:02x} at {:x}",
                    copy.gpu,
                    is[k],
                    copy.at + k as u64,
                    own.gpu,
                    was[k],
                    own.at + k as u64
                )
            });
            Ok(out.is_some())
        })?;
        Ok(out)
    }

    /// **Writes the port's bytes over each copy that differs**, and gives what stood there. For a
    /// pretend card alone, on which no kernel made the copies: elsewhere [`Copies::unlike`] is a
    /// fault of the step.
    ///
    /// # Errors
    /// The GPU's: then the memory may not be as it was.
    pub fn lay_alike(&self, on: &mut dyn EachGpu) -> R<Stood> {
        let mut stood = vec![];
        self.each_part(on, &mut |on, (_, copy), [was, is]| {
            if was != is {
                stood.push((copy, is.to_vec()));
                on.write(&[(copy, was)])?;
            }
            Ok(false)
        })?;
        Ok(stood)
    }
}

/// How many numbers are made for [`one_copy_alone`], over and over: a prime, so that no two rows of
/// a page have the same.
pub const MADE: usize = 65_521;

/// **The control of the copies**: other numbers, `made`, in one GPU's copies alone, whose places
/// are `copies`. The results of that GPU, among `results`, have to be others then, and those of the
/// rest have to stay, unless the unit hands numbers from GPU to GPU itself (`together`). Else
/// nobody would see a kernel that reads its copy wrongly, or one that is given another GPU's. All
/// that was there goes back.
///
/// # Errors
/// The GPU's: then the memory may not be as it was.
pub fn one_copy_alone(
    on: &mut dyn EachGpu,
    copies: &BTreeMap<usize, Vec<(Elem, Span)>>,
    results: &[Span],
    (made, together): (&dyn Fn(Elem) -> Vec<u8>, bool),
    said: &mut Said,
) -> R<()> {
    if copies.is_empty() || results.is_empty() {
        return Ok(());
    }
    let stood = on.read(results)?;
    let put_back = |on: &mut dyn EachGpu| {
        let all: Vec<(Span, &[u8])> = results
            .iter()
            .copied()
            .zip(stood.iter().map(|b| &b[..]))
            .collect();
        on.write(&all)
    };
    on.launch()?;
    let right = on.read(results)?;
    for (gpu, all) in copies {
        // A unit may write over what it read.
        put_back(on)?;
        let places: Vec<Span> = all.iter().map(|x| x.1).collect();
        let was = on.read(&places)?;
        for (elem, s) in all {
            let made = made(*elem);
            let whole = usize::try_from(s.bytes).map_err(|e| e.to_string())?;
            let cut = (0..whole).step_by(made.len().max(1)).map(|from| {
                let n = (whole - from).min(made.len());
                let at = Span {
                    at: s.at + from as u64,
                    bytes: n as u64,
                    ..*s
                };
                (at, &made[..n])
            });
            on.write(&cut.collect::<Vec<_>>())?;
        }
        let ran = on.launch();
        let now = on.read(results);
        // Before anything else, so that a launch that failed leaves the copies as they were.
        let back: Vec<(Span, &[u8])> = places
            .iter()
            .copied()
            .zip(was.iter().map(|b| &b[..]))
            .collect();
        on.write(&back)?;
        ran?;
        let now = now?;
        let others = |here: bool| {
            let mine = results.iter().map(|s| (s.gpu == *gpu) == here);
            now.iter()
                .zip(&right)
                .zip(mine)
                .any(|((a, b), mine)| mine && a != b)
        };
        let line = format!("other numbers in GPU {gpu}'s copy alone");
        if !others(true) {
            said.missed
                .push(format!("{line}: its results stay the same"));
        } else if !together && others(false) {
            said.faults
                .push(format!("{line}: another GPU's results are others too"));
        } else {
            said.caught.push(format!("{line}: its results are others"));
        }
    }
    put_back(on)
}
