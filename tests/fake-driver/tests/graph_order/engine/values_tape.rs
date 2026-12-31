//! **The values' check in two steps**: beside a GPU every launch is made and each call is written
//! into a file with what the GPU answered ([`Recorder`]); the same check judges later, on any
//! machine, over a unit that answers from that file ([`Player`]). Both are a [`Unit`] in the GPU's
//! place, so there is no second list of rows and no second judge.
//!
//! **The file.** Its head: the run, the contract and the unit's shape. Then each call: a digest of
//! its places, and of the bytes that were written; the bytes that were read, but where they are
//! those that the same address had when it was last read or written, which both sides follow
//! ([`Known`]). So a unit's inputs stand in it about once, however often a launch reads them back.
//! Its last 32 bytes are the SHA-256 of all before them.
//!
//! **What refuses.** [`Player::open`]: a changed byte, a file cut off, another head. A call that is
//! not the file's next one, and calls that nobody asked for, but where the check says that its
//! judge needed fewer ([`Unit::place`]): [`Player::finish`] tells the first of them, and has the
//! last word.
use super::places::{self, each_list, Place};
use super::runs::{Carried, State};
use super::{joined, to_usize, Out, Port, Shape, Span, Tie, Tied, Unit, R};
use coral_oracle::fused::UnitStep;
use coral_oracle::judge::stored::ALL;
use coral_oracle::oracle::OpArg;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

#[path = "values_sha.rs"]
pub mod sha;
use sha::Sha256;

/// The first bytes: the form's name.
const FORM: &[u8; 16] = b"qualify values 3";
const DIGEST: usize = 32;
/// How the refusal of a file begins that is not as it was written.
pub const CHANGED: &str = "the file was changed or cut off";
/// How the refusal of a call begins that is not the file's next one.
pub const ANOTHER_RUN: &str = "the file is not of this program's run";

const GET: u8 = b'g';
const PUT: u8 = b'p';
const RUN: u8 = b'r';
const PLACE: u8 = b'm';
const HOLDS: u8 = b'h';
const END: u8 = b'e';

type Digest = [u8; DIGEST];

/// The bytes of a block of [`Known`], and how many of them one word of its bits is for: equal bytes
/// are left out by as many.
const BLOCK: usize = 4096;
const GRAIN: usize = 64;

/// The bytes from a multiple of [`BLOCK`] on, and a bit for each that is known.
struct Block {
    bytes: [u8; BLOCK],
    known: [u64; BLOCK / GRAIN],
}

/// **What each address held when it was last read or written**, for both sides alike. It decides
/// only whether equal bytes are written down twice. At each [`Unit::place`], ahead of which a judge
/// may pass over calls, both forget what was touched since the one before: the file says which
/// addresses.
#[derive(Default)]
pub struct Known(BTreeMap<(usize, u64), Box<Block>>);

/// Bytes `from..from + n` of a piece of memory, that both sides know or that stand in the file.
#[derive(Debug, PartialEq)]
struct Part {
    n: usize,
    new: Option<Vec<u8>>,
}

/// The blocks of `of`: each block's number, where `of` begins in it, how many bytes, and where
/// these are in `of`.
fn blocks(of: Span) -> impl Iterator<Item = (u64, usize, usize, usize)> {
    let (mut at, mut done) = (of.at, 0);
    std::iter::from_fn(move || {
        let left = of.end() - at;
        let from = to_usize(at % BLOCK as u64);
        let n = to_usize(left.min((BLOCK - from) as u64));
        let out = (n > 0).then_some((at / BLOCK as u64, from, n, done));
        (at, done) = (at + n as u64, done + n);
        out
    })
}

/// The words of bits for `n` bytes of a block from `from` on: each word's number, its bits, and
/// which bytes of the block they are for.
fn grains(from: usize, n: usize) -> impl Iterator<Item = (usize, u64, std::ops::Range<usize>)> {
    let (first, end) = (from / GRAIN, from + n);
    (first..end.div_ceil(GRAIN)).map(move |w| {
        let bytes = from.max(w * GRAIN)..end.min((w + 1) * GRAIN);
        let bits = (u64::MAX >> (GRAIN - bytes.len())) << (bytes.start % GRAIN);
        (w, bits, bytes)
    })
}

impl Known {
    /// `x` stands at `at` now.
    pub fn set(&mut self, at: Span, x: &[u8]) {
        for (block, from, n, done) in blocks(at) {
            let empty = || {
                Box::new(Block {
                    bytes: [0; BLOCK],
                    known: [0; BLOCK / GRAIN],
                })
            };
            let b = self.0.entry((at.gpu, block)).or_insert_with(empty);
            b.bytes[from..from + n].copy_from_slice(&x[done..done + n]);
            grains(from, n).for_each(|(w, bits, _)| b.known[w] |= bits);
        }
    }

    /// Nobody knows what stands at `at`.
    pub fn forget(&mut self, at: Span) {
        for (block, from, n, _) in blocks(at) {
            if let Some(b) = self.0.get_mut(&(at.gpu, block)) {
                grains(from, n).for_each(|(w, bits, _)| b.known[w] &= !bits);
            }
        }
    }

    /// The bytes at `at`, where each is known.
    pub fn get(&self, at: Span) -> Option<Vec<u8>> {
        let mut out = vec![];
        for (block, from, n, _) in blocks(at) {
            let b = self.0.get(&(at.gpu, block))?;
            if !grains(from, n).all(|(w, bits, _)| b.known[w] & bits == bits) {
                return None;
            }
            out.extend_from_slice(&b.bytes[from..from + n]);
        }
        Some(out)
    }

    /// `x`, which was read at `at`, in stretches: how many bytes, and whether they are the known
    /// ones.
    pub fn alike(&self, at: Span, x: &[u8]) -> Vec<(usize, bool)> {
        let mut out: Vec<(usize, bool)> = vec![];
        let mut add = |n, is| match out.last_mut() {
            Some(last) if last.1 == is => last.0 += n,
            _ => out.push((n, is)),
        };
        for (block, from, n, done) in blocks(at) {
            let Some(b) = self.0.get(&(at.gpu, block)) else {
                add(n, false);
                continue;
            };
            for (w, bits, of) in grains(from, n) {
                let own = &x[done + of.start - from..done + of.end - from];
                add(of.len(), b.known[w] & bits == bits && b.bytes[of] == *own);
            }
        }
        out
    }
}

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// The digest of a call: its kind, its places, and the bytes that it writes.
fn call(kind: u8, all: &mut dyn Iterator<Item = (Span, &[u8])>) -> Digest {
    let (mut places, mut hash) = (vec![kind], Sha256::start());
    for (at, x) in all {
        places.extend(
            [at.gpu as u64, at.at, at.bytes]
                .iter()
                .flat_map(|n| n.to_le_bytes()),
        );
        hash = hash.update(x);
    }
    hash.update(&places).finish()
}

/// A shape as plain numbers, for the head.
type PortText = (usize, (bool, bool), PlacesText, Option<u64>);
type OutText = ((bool, usize), usize, PlacesText);
/// The lists of a port, and by item which one it reads and how many of its first pieces; the number
/// of all lists where it reads none.
type PlacesText = (Vec<ListText>, Vec<(usize, usize)>);
/// A list's pieces: so many of the list's before it, from which one on, and then its own. The rows
/// of one request see the same keys but for the last ones.
type ListText = (usize, usize, Vec<(usize, u64, u64)>);
type ShapeText = (
    Vec<(String, Vec<u64>, Vec<(bool, usize)>)>,
    Vec<PortText>,
    Vec<OutText>,
    (usize, Vec<usize>, String, Vec<bool>),
    Option<(Vec<(usize, usize)>, Vec<bool>)>,
);
/// The ports whose words go with others: each by its number, and by item where the other word lies,
/// its format, how much larger it is, and what the facts allow in the port.
type TiedText = Vec<(usize, Vec<((usize, u64, u64), usize, i64, (i64, i64))>)>;

fn arg_text(a: &OpArg) -> (bool, usize) {
    match a {
        OpArg::Input(n) => (true, *n),
        OpArg::Body(n) => (false, *n),
    }
}

fn arg_of(a: (bool, usize)) -> OpArg {
    if a.0 {
        OpArg::Input(a.1)
    } else {
        OpArg::Body(a.1)
    }
}

fn places_text(all: &[Place]) -> PlacesText {
    let lists = each_list(all);
    let list = |k: usize| {
        let before = k.checked_sub(1).map_or(&[][..], |k| &lists[k][..]);
        let own = lists[k];
        let from = own
            .first()
            .and_then(|x| before.iter().position(|y| y == x))
            .unwrap_or(before.len());
        let same = own
            .iter()
            .zip(&before[from..])
            .take_while(|(x, y)| x == y)
            .count();
        (
            from,
            same,
            own[same..].iter().map(|x| (x.gpu, x.at, x.bytes)).collect(),
        )
    };
    let item = |of: &Place| {
        let list = lists.iter().position(|x| x.shares(of));
        (list.unwrap_or(lists.len()), of.len())
    };
    (
        (0..lists.len()).map(list).collect(),
        all.iter().map(item).collect(),
    )
}

fn places_of((lists, items): PlacesText) -> R<Vec<Place>> {
    let mut all: Vec<Place> = vec![];
    for (from, same, own) in lists {
        let before = all.last().map_or(&[][..], |x| &x[..]);
        let mut now = before
            .get(from..)
            .and_then(|x| x.get(..same))
            .ok_or("pieces of no list")?
            .to_vec();
        now.extend(
            own.into_iter()
                .map(|(gpu, at, bytes)| Span { gpu, at, bytes }),
        );
        all.push(now.into());
    }
    let item = |(list, n): (usize, usize)| match all.get(list) {
        Some(of) => of.first_pieces(n).ok_or("more pieces than a list has"),
        None if (list, n) == (all.len(), 0) => Ok(Place::default()),
        None => Err("a list that is not there"),
    };
    Ok(items.into_iter().map(item).collect::<Result<_, _>>()?)
}

fn shape_text(s: &Shape) -> R<ShapeText> {
    let elem = |e| {
        ALL.iter()
            .position(|x| *x == e)
            .ok_or("a format without a number")
    };
    let step = |x: &UnitStep| {
        (
            x.id.clone(),
            x.words.clone(),
            x.args.iter().map(arg_text).collect(),
        )
    };
    let port = |p: &Port| -> R<PortText> {
        Ok((
            elem(p.elem)?,
            (p.shared, p.still),
            places_text(&p.places),
            p.largest,
        ))
    };
    let out = |o: &Out| -> R<OutText> {
        Ok((
            arg_text(&o.of),
            elem(o.elem)?,
            places_text(&places::own(o.places.clone())),
        ))
    };
    Ok((
        s.steps.iter().map(step).collect(),
        s.ports.iter().map(port).collect::<R<_>>()?,
        s.outputs.iter().map(out).collect::<R<_>>()?,
        (
            s.items,
            s.requests.clone(),
            s.target.clone(),
            s.absent.clone(),
        ),
        s.carried.as_ref().map(|c| {
            let states = c.states.iter().map(|s| (s.init, s.step)).collect();
            (states, c.on.clone())
        }),
    ))
}

fn shape_of(
    (steps, ports, outputs, (items, requests, target, absent), carried): ShapeText,
) -> R<Shape> {
    let elem = |n: usize| ALL.get(n).copied().ok_or("a format that nobody knows");
    let step = |(id, words, args): (_, _, Vec<_>)| UnitStep {
        id,
        words,
        args: args.into_iter().map(arg_of).collect(),
    };
    let port = |(e, (shared, still), at, largest): PortText| -> R<Port> {
        Ok(Port {
            elem: elem(e)?,
            shared,
            still,
            places: places_of(at)?,
            largest,
        })
    };
    let out = |(of, e, at): OutText| -> R<Out> {
        Ok(Out {
            of: arg_of(of),
            elem: elem(e)?,
            places: places_of(at)?.iter().map(|x| x.to_vec()).collect(),
        })
    };
    Ok(Shape {
        steps: steps.into_iter().map(step).collect(),
        ports: ports.into_iter().map(port).collect::<R<_>>()?,
        outputs: outputs.into_iter().map(out).collect::<R<_>>()?,
        items,
        requests,
        carried: carried.map(|(states, on)| Carried {
            states: (states.into_iter())
                .map(|(init, step)| State { init, step })
                .collect(),
            on,
        }),
        absent,
        target,
    })
}

fn tied_text(all: &[Tied]) -> R<TiedText> {
    let elem = |e| {
        ALL.iter()
            .position(|x| *x == e)
            .ok_or("a format without a number")
    };
    let tie = |t: &Tie| {
        Ok((
            (t.other.gpu, t.other.at, t.other.bytes),
            elem(t.elem)?,
            t.above,
            t.range,
        ))
    };
    all.iter()
        .map(|t| Ok((t.port, t.items.iter().map(tie).collect::<R<_>>()?)))
        .collect()
}

fn tied_of(all: TiedText) -> R<Vec<Tied>> {
    let tie = |((gpu, at, bytes), e, above, range): ((usize, u64, u64), usize, i64, (i64, i64))| -> R<Tie> {
        let elem = ALL.get(e).copied().ok_or("a format that nobody knows")?;
        Ok(Tie { other: Span { gpu, at, bytes }, elem, above, range })
    };
    let one = |(port, items): (usize, Vec<_>)| {
        Ok(Tied {
            port,
            items: items.into_iter().map(tie).collect::<R<_>>()?,
        })
    };
    all.into_iter().map(one).collect()
}

/// What a finished file is.
#[derive(Clone, Debug, PartialEq)]
pub struct Written {
    /// Its last 32 bytes.
    pub digest: Digest,
    pub bytes: u64,
    /// The seconds in which the GPU was asked something, of all.
    pub on_the_gpu: f64,
}

/// So many bytes are copied and not yet hashed or written, at the most, unless one call has more.
const ON_THEIR_WAY: usize = 4 << 30;
/// A call that writes less is hashed at once.
const SMALL: usize = 1 << 20;

/// How many bytes are on their way, and how many threads hash some.
#[derive(Default)]
struct Room(Mutex<(usize, usize)>, Condvar);

impl Room {
    /// Waits until `bytes` more may be on their way and `threads` more may hash, and takes both
    /// until what it gives is dropped.
    fn take(room: &Arc<Room>, bytes: usize, threads: usize) -> Taken {
        let most = std::thread::available_parallelism().map_or(1, |t| t.get());
        let full = |x: &mut (usize, usize)| {
            (x.0 > 0 && x.0 + bytes > ON_THEIR_WAY) || x.1 + threads > most
        };
        let on = room.0.lock().unwrap_or_else(PoisonError::into_inner);
        let mut on = room
            .1
            .wait_while(on, full)
            .unwrap_or_else(PoisonError::into_inner);
        *on = (on.0 + bytes, on.1 + threads);
        drop(on);
        Taken {
            room: Arc::clone(room),
            bytes,
            threads,
        }
    }
}

/// A part of a [`Room`], given back when it is dropped, also by a thread that ends in a panic.
struct Taken {
    room: Arc<Room>,
    bytes: usize,
    threads: usize,
}

impl Drop for Taken {
    fn drop(&mut self) {
        let mut on = self.room.0.lock().unwrap_or_else(PoisonError::into_inner);
        *on = (on.0 - self.bytes, on.1 - self.threads);
        self.room.1.notify_all();
    }
}

/// What comes next in the file: bytes, or the digest that a thread makes.
enum Piece {
    Bytes(Vec<u8>, Taken),
    Digest(JoinHandle<Digest>),
}

/// **Writes the pieces into `file` in the order in which they come**, and after them their digest:
/// that, and how many bytes the file has. After an error it goes on taking pieces, since whoever
/// sends them waits for room.
fn write_down(file: File, pieces: &Receiver<Piece>) -> R<(Digest, u64)> {
    let mut file = BufWriter::with_capacity(1 << 20, file);
    let (mut hash, mut bytes, mut failed) = (Sha256::start(), 0, None);
    for piece in pieces {
        // What it took stands until it is written.
        let (x, _taken) = match piece {
            Piece::Bytes(x, taken) => (x, Some(taken)),
            Piece::Digest(of) => match of.join() {
                Ok(x) => (x.to_vec(), None),
                Err(_) => {
                    failed.get_or_insert("a digest ended in a panic".to_string());
                    continue;
                }
            },
        };
        if failed.is_none() {
            hash = hash.update(&x);
            bytes += x.len() as u64;
            failed = file.write_all(&x).err().map(text);
        }
    }
    if let Some(why) = failed {
        return Err(format!("the file of the calls: {why}"));
    }
    let digest = hash.finish();
    file.write_all(&digest)
        .and_then(|()| file.flush())
        .map_err(text)?;
    file.get_ref().sync_all().map_err(text)?;
    Ok((digest, bytes + DIGEST as u64))
}

/// **Places, joined now and then so that they stay few.** Between two joins they have to double: a
/// unit can have more than a million places that do not lie side by side, and joining them at each
/// further one would never end.
#[derive(Default)]
pub struct Touched {
    spans: Vec<Span>,
    /// How many were left by the last join.
    joined: usize,
    /// How often they were joined.
    pub joins: usize,
}

impl Touched {
    /// `at` too.
    pub fn add(&mut self, at: Span) {
        self.spans.push(at);
        if self.spans.len() > (1 << 20).max(2 * self.joined) {
            self.spans = joined(std::mem::take(&mut self.spans));
            self.joined = self.spans.len();
            self.joins += 1;
        }
    }

    /// All of them, joined and in order.
    pub fn all(self) -> Vec<Span> {
        joined(self.spans)
    }
}

/// **The unit `on`, whose calls are written down.** Nothing is judged. A GPU stands idle while the
/// host handles a call, so what a call wrote is only copied there, and other threads hash it and
/// write the file: an attention's keys and values are half a gigabyte, written several times.
pub struct Recorder<'x> {
    on: &'x mut dyn Unit,
    pieces: Sender<Piece>,
    writer: JoinHandle<R<(Digest, u64)>>,
    room: Arc<Room>,
    /// Small pieces, not sent yet.
    small: Vec<u8>,
    known: Known,
    /// Where bytes were written, or read as others than the known ones, since the last place.
    touched: Touched,
    calls: u64,
    on_the_gpu: f64,
    /// Why the file is worth nothing.
    failed: Option<String>,
}

impl<'x> Recorder<'x> {
    /// Begins the file `at`, which must not be there, for a unit of the shape `shape`. `head`: what
    /// the run says of itself and of the contract.
    ///
    /// # Errors
    /// The disk's.
    pub fn new(on: &'x mut dyn Unit, shape: &Shape, at: &Path, head: &str) -> R<Recorder<'x>> {
        let shape = serde_json::to_vec(&shape_text(shape)?).map_err(text)?;
        let tied = serde_json::to_vec(&tied_text(&on.tied()?)?).map_err(text)?;
        let runs = on.kernels_run();
        let file = File::create_new(at).map_err(|e| format!("{}: {e}", at.display()))?;
        let (room, (pieces, taken)) = (Arc::new(Room::default()), channel());
        let writer = std::thread::spawn(move || write_down(file, &taken));
        let (known, small, touched) = (Known::default(), vec![], Touched::default());
        let mut r = Recorder {
            on,
            pieces,
            writer,
            room,
            small,
            known,
            touched,
            calls: 0,
            on_the_gpu: 0.0,
            failed: None,
        };
        r.write(FORM)?;
        r.long(head.as_bytes())?;
        r.write(&[u8::from(runs)])?;
        r.long(&shape)?;
        r.long(&tied)?;
        Ok(r)
    }

    fn write(&mut self, x: &[u8]) -> R<()> {
        self.small.extend_from_slice(x);
        if self.small.len() > SMALL {
            return self.send_small();
        }
        Ok(())
    }

    fn send_small(&mut self) -> R<()> {
        let x = std::mem::take(&mut self.small);
        let taken = Room::take(&self.room, x.len(), 0);
        self.pieces
            .send(Piece::Bytes(x, taken))
            .map_err(|_| "the writer of the calls has ended".to_string())
    }

    /// The digest of a call that writes `all`, in its place in the file.
    fn digest(&mut self, kind: u8, all: &[(Span, &[u8])]) -> R<()> {
        let bytes: usize = all.iter().map(|x| x.1.len()).sum();
        if bytes < SMALL {
            return self.write(&call(kind, &mut all.iter().copied()));
        }
        self.send_small()?;
        let taken = Room::take(&self.room, bytes, 1);
        let mut copy = Vec::with_capacity(bytes);
        all.iter().for_each(|x| copy.extend_from_slice(x.1));
        let places: Vec<(Span, usize)> = all.iter().map(|x| (x.0, x.1.len())).collect();
        let hashed = std::thread::spawn(move || {
            let (_taken, mut left) = (taken, copy.as_slice());
            let mut each = places.iter().map(|(at, n)| {
                let (own, rest) = left.split_at(*n);
                left = rest;
                (*at, own)
            });
            call(kind, &mut each)
        });
        self.pieces
            .send(Piece::Digest(hashed))
            .map_err(|_| "the writer of the calls has ended".to_string())
    }

    fn long(&mut self, x: &[u8]) -> R<()> {
        self.write(&(x.len() as u64).to_le_bytes())?;
        self.write(x)
    }

    /// A call that writes `all` and whether it went well; what it answered comes after.
    fn call<T>(&mut self, kind: u8, all: &[(Span, &[u8])], said: &R<T>) -> R<()> {
        self.calls += 1;
        self.write(&[kind])?;
        self.digest(kind, all)?;
        match said {
            Ok(_) => self.write(&[0]),
            Err(why) => {
                self.write(&[1])?;
                self.long(why.as_bytes())
            }
        }
    }

    fn timed<T>(&mut self, f: impl FnOnce(&mut dyn Unit) -> T) -> T {
        let from = Instant::now();
        let said = f(self.on);
        self.on_the_gpu += from.elapsed().as_secs_f64();
        said
    }

    /// Ends the file.
    ///
    /// # Errors
    /// The disk's, also of an earlier call.
    pub fn finish(mut self) -> R<Written> {
        let calls = self.calls;
        self.write(&[END])?;
        self.write(&calls.to_le_bytes())?;
        self.send_small()?;
        // The writer ends with the last piece.
        drop(self.pieces);
        let written = self
            .writer
            .join()
            .map_err(|_| "the writer of the calls ended in a panic".to_string())?;
        if let Some(why) = self.failed {
            return Err(why);
        }
        let (digest, bytes) = written?;
        Ok(Written {
            digest,
            bytes,
            on_the_gpu: self.on_the_gpu,
        })
    }
}

impl Unit for Recorder<'_> {
    fn shape(&self) -> R<Shape> {
        self.on.shape()
    }

    fn tied(&self) -> R<Vec<Tied>> {
        self.on.tied()
    }

    fn check_facts(&mut self) -> R<()> {
        let said = self.timed(|on| on.check_facts());
        self.call(HOLDS, &[], &said)?;
        said
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        let said = self.timed(|on| on.get(of));
        self.call(
            GET,
            &of.iter().map(|s| (*s, &[][..])).collect::<Vec<_>>(),
            &said,
        )?;
        let all = said?;
        self.write(&(all.len() as u64).to_le_bytes())?;
        if all.len() != of.len() {
            self.failed
                .get_or_insert("the memory was read in other pieces than asked".into());
        }
        for (at, x) in of.iter().zip(&all) {
            let parts = self.known.alike(*at, x);
            self.write(&(parts.len() as u64).to_le_bytes())?;
            let mut from = 0;
            for (n, same) in parts {
                self.write(&[u8::from(!same)])?;
                self.write(&(n as u64).to_le_bytes())?;
                if !same {
                    let own = &x[from..from + n];
                    self.write(own)?;
                    let at = Span {
                        at: at.at + from as u64,
                        bytes: n as u64,
                        ..*at
                    };
                    self.known.set(at, own);
                    self.touched.add(at);
                }
                from += n;
            }
        }
        Ok(all)
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.put_each(&[(at, bytes)])
    }

    fn put_each(&mut self, all: &[(Span, &[u8])]) -> R<()> {
        let said = self.timed(|on| on.put_each(all));
        self.call(PUT, all, &said)?;
        for (at, x) in all {
            self.known.set(*at, x);
            self.touched.add(*at);
        }
        said
    }

    fn run(&mut self) -> R<()> {
        let said = self.timed(|on| on.run());
        self.call(RUN, &[], &said)?;
        said
    }

    fn kernels_run(&self) -> bool {
        self.on.kernels_run()
    }

    fn judged_now(&self) -> bool {
        false
    }

    fn place(&mut self, name: &str, _: bool) -> R<()> {
        self.write(&[PLACE])?;
        self.long(name.as_bytes())?;
        let touched = std::mem::take(&mut self.touched).all();
        self.write(&(touched.len() as u64).to_le_bytes())?;
        for at in touched {
            for n in [at.gpu as u64, at.at, at.bytes] {
                self.write(&n.to_le_bytes())?;
            }
            self.known.forget(at);
        }
        Ok(())
    }
}

/// One entry of the file.
#[derive(Debug, PartialEq)]
enum Entry {
    /// A call: its kind and digest, whether it went well, and what a reading gave, piece by piece.
    Call(u8, Digest, R<()>, Vec<Vec<Part>>),
    /// A place, and where bytes were touched since the one before.
    Place(String, Vec<Span>),
    End(u64),
}

impl Entry {
    /// What it is, in words: what a reading gave may be long.
    fn what(&self) -> String {
        match self {
            Entry::Call(k, ..) => format!("a call {:?}", char::from(*k)),
            Entry::Place(name, _) => format!("the place {name:?}"),
            Entry::End(n) => format!("the end behind {n} calls"),
        }
    }
}

/// **A unit that answers from a [`Recorder`]'s file.**
pub struct Player {
    file: BufReader<File>,
    /// How many bytes stand before the file's digest, after what was read.
    left: u64,
    shape: Shape,
    tied: Vec<Tied>,
    runs: bool,
    known: Known,
    calls: u64,
    /// The first refusal.
    failed: Option<String>,
    /// The launches of the card's step that the judge did not need: ahead of which place, and how
    /// many.
    pub passed_over: Vec<(String, u64)>,
}

fn number(x: &[u8]) -> R<u64> {
    Ok(u64::from_le_bytes(
        x.try_into().map_err(|_| "a number of other than 8 bytes")?,
    ))
}

impl Player {
    /// The unit of the file `at`, whose digest is `digest` and whose head is `head`.
    ///
    /// # Errors
    /// [`CHANGED`]; another form or head.
    pub fn open(at: &Path, digest: &Digest, head: &str) -> R<Player> {
        let of = |e: std::io::Error| format!("{}: {e}", at.display());
        let size = std::fs::metadata(at).map_err(of)?.len();
        let left = size.checked_sub(DIGEST as u64).ok_or(CHANGED)?;
        let mut file = File::open(at).map_err(of)?;
        let (mut hash, mut some, mut rest) = (Sha256::start(), vec![0; 1 << 20], left);
        while rest > 0 {
            let now = some.len().min(usize::try_from(rest).unwrap_or(usize::MAX));
            file.read_exact(&mut some[..now]).map_err(of)?;
            hash = hash.update(&some[..now]);
            rest -= now as u64;
        }
        let mut last = [0; DIGEST];
        file.read_exact(&mut last).map_err(of)?;
        if hash.finish() != last || last != *digest {
            return Err(format!("{}: {CHANGED}", at.display()));
        }
        let file = BufReader::with_capacity(1 << 20, File::open(at).map_err(of)?);
        let shape = Shape {
            steps: vec![],
            ports: vec![],
            outputs: vec![],
            items: 0,
            requests: vec![],
            carried: None,
            absent: vec![],
            target: String::new(),
        };
        let mut p = Player {
            file,
            left,
            shape,
            tied: vec![],
            runs: false,
            known: Known::default(),
            calls: 0,
            failed: None,
            passed_over: vec![],
        };
        if p.read(FORM.len() as u64)? != FORM {
            return Err(format!("{}: a file of another form", at.display()));
        }
        let had = p.long()?;
        if had != head.as_bytes() {
            return Err(format!(
                "{}: the file is of {}, and not of {head}",
                at.display(),
                String::from_utf8_lossy(&had)
            ));
        }
        p.runs = p.read(1)? == [1];
        p.shape = shape_of(serde_json::from_slice(&p.long()?).map_err(text)?)?;
        p.tied = tied_of(serde_json::from_slice(&p.long()?).map_err(text)?)?;
        Ok(p)
    }

    fn read(&mut self, n: u64) -> R<Vec<u8>> {
        self.left = self
            .left
            .checked_sub(n)
            .ok_or("the file ends within an entry")?;
        let mut out = vec![0; usize::try_from(n).map_err(text)?];
        self.file.read_exact(&mut out).map_err(text)?;
        Ok(out)
    }

    fn long(&mut self) -> R<Vec<u8>> {
        let n = number(&self.read(8)?)?;
        self.read(n)
    }

    /// The next entry.
    fn next(&mut self) -> R<Entry> {
        let kind = self.read(1)?[0];
        match kind {
            PLACE => {
                let name = String::from_utf8(self.long()?).map_err(text)?;
                let mut touched = vec![];
                for _ in 0..number(&self.read(8)?)? {
                    let [gpu, at, bytes] =
                        [self.read(8)?, self.read(8)?, self.read(8)?].map(|x| number(&x));
                    touched.push(Span {
                        gpu: usize::try_from(gpu?).map_err(text)?,
                        at: at?,
                        bytes: bytes?,
                    });
                }
                Ok(Entry::Place(name, touched))
            }
            END => Ok(Entry::End(number(&self.read(8)?)?)),
            GET | PUT | RUN | HOLDS => {
                let digest = self
                    .read(DIGEST as u64)?
                    .try_into()
                    .map_err(|_| "a digest of another size")?;
                self.calls += 1;
                if self.read(1)? != [0] {
                    let why = String::from_utf8(self.long()?).map_err(text)?;
                    return Ok(Entry::Call(kind, digest, Err(why), vec![]));
                }
                let mut all = vec![];
                if kind == GET {
                    for _ in 0..number(&self.read(8)?)? {
                        let mut parts = vec![];
                        for _ in 0..number(&self.read(8)?)? {
                            let new = self.read(1)? != [0];
                            let n = number(&self.read(8)?)?;
                            let new = if new { Some(self.read(n)?) } else { None };
                            parts.push(Part {
                                n: usize::try_from(n).map_err(text)?,
                                new,
                            });
                        }
                        all.push(parts);
                    }
                }
                Ok(Entry::Call(kind, digest, Ok(()), all))
            }
            other => Err(format!("an entry of kind {other}")),
        }
    }

    fn refuse<T>(&mut self, why: String) -> R<T> {
        Err(self.failed.get_or_insert(why).clone())
    }

    /// The file's next call, which has to be this one, and what it answered.
    fn asked(&mut self, kind: u8, digest: &Digest) -> R<Vec<Vec<Part>>> {
        if let Some(why) = &self.failed {
            return Err(why.clone());
        }
        match self.next() {
            Ok(Entry::Call(k, d, said, all)) if k == kind && d == *digest => said.map(|()| all),
            Ok(other) => {
                let more = if matches!(other, Entry::Call(..)) {
                    " over other bytes or places"
                } else {
                    ""
                };
                let what = other.what() + more;
                let why = format!(
                    "{ANOTHER_RUN}: call {}, {:?}: the file has {what}",
                    self.calls,
                    char::from(kind)
                );
                self.refuse(why)
            }
            Err(why) => self.refuse(why),
        }
    }

    /// Whether the file was that of the check, whole: an answer counts only on this word.
    ///
    /// # Errors
    /// The first call that was refused, or calls that nobody asked for.
    pub fn finish(mut self) -> R<()> {
        if let Some(why) = self.failed {
            return Err(why);
        }
        let calls = self.calls;
        match self.next()? {
            Entry::End(n) if n == calls && self.left == 0 => Ok(()),
            other => Err(format!(
                "{ANOTHER_RUN}: behind the last of {calls} calls it has {}",
                other.what()
            )),
        }
    }
}

impl Unit for Player {
    fn shape(&self) -> R<Shape> {
        Ok(self.shape.clone())
    }

    fn tied(&self) -> R<Vec<Tied>> {
        Ok(self.tied.clone())
    }

    fn check_facts(&mut self) -> R<()> {
        self.asked(HOLDS, &call(HOLDS, &mut std::iter::empty()))
            .map(|_| ())
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        let all = self.asked(GET, &call(GET, &mut of.iter().map(|s| (*s, &[][..]))))?;
        if all.len() != of.len() {
            return self.refuse(format!(
                "{ANOTHER_RUN}: {} pieces were read of {}",
                all.len(),
                of.len()
            ));
        }
        let mut out = vec![];
        for (at, parts) in of.iter().zip(all) {
            if parts.iter().map(|p| p.n as u64).sum::<u64>() != at.bytes {
                return self.refuse(format!("{ANOTHER_RUN}: {at:?} was read in another length"));
            }
            let mut own = Vec::with_capacity(usize::try_from(at.bytes).map_err(text)?);
            for part in parts {
                let at = Span {
                    at: at.at + own.len() as u64,
                    bytes: part.n as u64,
                    ..*at
                };
                let Some(x) = part.new.or_else(|| self.known.get(at)) else {
                    return self.refuse(format!("{ANOTHER_RUN}: {at:?} was never read before"));
                };
                self.known.set(at, &x);
                own.extend(x);
            }
            out.push(own);
        }
        Ok(out)
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.put_each(&[(at, bytes)])
    }

    fn put_each(&mut self, all: &[(Span, &[u8])]) -> R<()> {
        let said = self.asked(PUT, &call(PUT, &mut all.iter().copied()));
        all.iter().for_each(|(at, x)| self.known.set(*at, x));
        said.map(|_| ())
    }

    fn run(&mut self) -> R<()> {
        self.asked(RUN, &call(RUN, &mut std::iter::empty()))
            .map(|_| ())
    }

    fn kernels_run(&self) -> bool {
        self.runs
    }

    fn place(&mut self, name: &str, fewer: bool) -> R<()> {
        if let Some(why) = &self.failed {
            return Err(why.clone());
        }
        let mut over = 0;
        loop {
            match self.next() {
                Ok(Entry::Place(had, touched)) if had == name => {
                    touched.into_iter().for_each(|at| self.known.forget(at));
                    if over > 0 {
                        self.passed_over.push((name.into(), over));
                    }
                    return Ok(());
                }
                // A run in one step does not come to it, and what stands after it in the file is
                // another way than the judge's.
                Ok(Entry::Call(_, _, Err(why), _)) if fewer => {
                    return self.refuse(format!(
                        "before {name:?} a call failed beside the card that the judge did not need: {why}"
                    ))
                }
                Ok(Entry::Call(kind, ..)) if fewer => over += u64::from(kind == RUN),
                Ok(Entry::Place(_, touched)) if fewer => touched.into_iter().for_each(|at| self.known.forget(at)),
                Ok(other) => {
                    let what = other.what();
                    return self.refuse(format!("{ANOTHER_RUN}: before {name:?} it has {what} that nobody asked for"));
                }
                Err(why) => return self.refuse(why),
            }
        }
    }
}
