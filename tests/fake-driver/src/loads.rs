//! **What a start puts on each fake GPU**: every copy from the host is noted with its GPU, its
//! address there, its length and the SHA-256 of its bytes ([`NOTES`]), and a test holds that list
//! against what each GPU should have by a reading of the checkpoint of its own
//! ([`LoadNotes::held_against`]): each once, and nothing else but zeros. A weight comes by one
//! copy, or by pieces of 16 MiB, which then have to lie one behind the other, in their order. **Not
//! seen here**: two weights of one GPU in each other's place, and what a later copy, of zeros or
//! from another GPU, does to a weight that is there. Which bytes stand where is the plan's proof.
//!
//! The server and its test are two processes, so the server prints its notes ([`told`]) and the
//! test reads them ([`LoadNotes::read`]).
pub mod v4;

use crate::ckpt::tensors;
use coral_driver_ffi::{CoreSyms, Handle};
use coral_ffi_fakes::recorder::{gpu_of, pieces_go_by};
use coral_plan_schema::model::WeightSourceWire;
use coral_tcb::digest::sha256;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

/// What begins the line of a copy, and that of a table that the target makes itself.
const HEAD: &str = "LOADED ";
const TABLE: &str = "TABLE ";

/// The bytes of a piece of the ring that a load's bytes go through (`Gpu::copy_once`); a weight's
/// last piece may be shorter.
const PIECE: usize = 16 << 20;

type CopyFn = unsafe extern "C" fn(Handle, *const c_void, usize, c_int, Handle) -> c_int;
static REAL: OnceLock<CopyFn> = OnceLock::new();
/// What the copies of the same bytes to one GPU were.
#[derive(Clone, Copy)]
struct Note {
    len: usize,
    /// The bytes are all 0.
    zeros: bool,
    /// How many copies had them.
    times: usize,
    /// Where the first of them went.
    at: u64,
}
/// By GPU and digest.
type Seen = BTreeMap<(c_int, String), Note>;
static SEEN: Mutex<Seen> = Mutex::new(BTreeMap::new());
/// A table that the target made: the tensor's name, the digest of its bytes, and those of its
/// pieces ([`CardShare`]).
type Table = (String, String, Vec<String>);
/// Those of this start.
static TABLES: Mutex<Vec<Table>> = Mutex::new(vec![]);

/// Every NVIDIA card that is opened from now on notes its copies.
pub static NOTES: AtomicBool = AtomicBool::new(false);

/// Puts the notes in front of the driver's copies, if [`NOTES`] are asked for.
pub(crate) fn noted(s: &mut CoreSyms) {
    let real = s.memcpy;
    if !NOTES.load(Ordering::Relaxed) {
        return;
    }
    let _before = REAL.set(real);
    s.memcpy = copy;
    pieces_go_by(copy);
}

unsafe extern "C" fn copy(
    dst: Handle,
    src: *const c_void,
    len: usize,
    kind: c_int,
    stream: Handle,
) -> c_int {
    // What a call gives that comes before `noted`.
    let Some(real) = REAL.get() else { return 1 };
    // SAFETY: the caller's contract, handed on.
    let status = unsafe { real(dst, src, len, kind, stream) };
    let (Some(gpu), None) = (gpu_of(dst as u64), gpu_of(src as u64)) else {
        return status;
    };
    if status == 0 && len > 0 {
        // SAFETY: the driver took the copy, so `src` is `len` bytes of the host, which nobody writes before the copy is done.
        let bytes = unsafe { std::slice::from_raw_parts(src.cast::<u8>(), len) };
        let mut seen = SEEN.lock().unwrap_or_else(PoisonError::into_inner);
        let zeros = bytes.iter().all(|b| *b == 0);
        let first = Note {
            len,
            zeros,
            times: 0,
            at: dst as u64,
        };
        seen.entry((gpu, hex(&sha256(bytes))))
            .or_insert(first)
            .times += 1;
    }
    status
}

fn hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// Notes that the target made the tensor `name` with these bytes.
pub(crate) fn table(name: &str, bytes: &[u8]) {
    let CardShare {
        what,
        digest,
        pieces,
        ..
    } = CardShare::new(0, name.to_string(), bytes);
    TABLES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push((what, digest, pieces));
}

/// The notes so far, a line each.
pub fn told() -> String {
    let (seen, tables) = (
        SEEN.lock().unwrap_or_else(PoisonError::into_inner),
        TABLES.lock().unwrap_or_else(PoisonError::into_inner),
    );
    let copy = |(
        (gpu, digest),
        Note {
            len,
            zeros,
            times,
            at,
        },
    ): (&(c_int, String), &Note)| {
        format!(
            "{HEAD}{gpu} {len} {digest} {} {times} {at}\n",
            if *zeros { "zeros" } else { "numbers" }
        )
    };
    let tables = tables
        .iter()
        .map(|(name, digest, pieces)| format!("{TABLE}{name} {digest} {}\n", pieces.join(" ")));
    seen.iter().map(copy).chain(tables).collect()
}

/// What each GPU should have: its number, what it is for a reader, and the bytes' digest.
#[derive(Clone)]
pub struct CardShare {
    gpu: c_int,
    what: String,
    digest: String,
    /// The digest of each [`PIECE`], in order. None: it fits in one, or only the digest of all is
    /// known.
    pieces: Vec<String>,
}

impl CardShare {
    /// GPU `gpu` has `bytes`, which are `what`.
    pub fn new(gpu: c_int, what: String, bytes: &[u8]) -> Self {
        CardShare::in_pieces(gpu, what, bytes, PIECE)
    }

    /// The same with pieces of `size` bytes.
    fn in_pieces(gpu: c_int, what: String, bytes: &[u8], size: usize) -> Self {
        let digest = |part: &[u8]| hex(&sha256(part));
        let pieces = if bytes.len() > size {
            bytes.chunks(size).map(digest).collect()
        } else {
            vec![]
        };
        CardShare {
            gpu,
            what,
            digest: digest(bytes),
            pieces,
        }
    }
}

/// **What a GPU has of a weight that it reads whole**: its tensors one after another, and after
/// codes their scales, with the numbers of a checkpoint that has its own.
///
/// # Errors
/// As [`crate::ckpt::MadeTensor::numbers`].
pub fn whole(source: &WeightSourceWire) -> Result<Vec<u8>, String> {
    tensors(std::slice::from_ref(source))
        .iter()
        .map(|t| t.numbers())
        .collect::<Result<Vec<_>, _>>()
        .map(|all| all.concat())
}

/// The notes of a start.
pub struct LoadNotes {
    copies: Seen,
    /// The tables that the target made.
    tables: Vec<Table>,
}

impl LoadNotes {
    /// Those in `log`, what a server printed.
    ///
    /// # Errors
    /// A line that [`told`] does not write, or no copy.
    pub fn read(log: &str) -> Result<Self, String> {
        let one = |line: &str| {
            let [gpu, len, digest, what, times, at] = line.split(' ').collect::<Vec<_>>()[..]
            else {
                return None;
            };
            let (len, times, at) = (len.parse().ok()?, times.parse().ok()?, at.parse().ok()?);
            Some((
                (gpu.parse().ok()?, digest.to_string()),
                Note {
                    len,
                    zeros: what == "zeros",
                    times,
                    at,
                },
            ))
        };
        let lines = log.lines().filter_map(|l| l.strip_prefix(HEAD));
        let copies = lines
            .map(|l| one(l).ok_or(format!("no note: {l}")))
            .collect::<Result<Seen, _>>()?;
        if copies.is_empty() {
            return Err("the start noted no copy".into());
        }
        let table = |line: &str| {
            let mut words = line.split_whitespace().map(str::to_string);
            Some((words.next()?, words.next()?, words.collect()))
        };
        let tables = log
            .lines()
            .filter_map(|l| table(l.strip_prefix(TABLE)?))
            .collect();
        Ok(LoadNotes { copies, tables })
    }

    /// The tables that the target made, as what GPU `gpu` should have.
    pub fn tables(&self, gpu: c_int) -> impl Iterator<Item = CardShare> + '_ {
        let of = move |(what, digest, pieces): &Table| CardShare {
            gpu,
            what: what.clone(),
            digest: digest.clone(),
            pieces: pieces.clone(),
        };
        self.tables.iter().map(of)
    }

    /// **Each GPU got what it should, once, and nothing else but zeros.** Gives how many copies
    /// were held.
    ///
    /// # Errors
    /// Every weight that is missing on its GPU, with the GPUs that have it, or that came there more
    /// than once, and every copy that is none of `wanted`.
    pub fn held_against(&self, wanted: &[CardShare]) -> Result<usize, String> {
        let mut wrong = vec![];
        let mut by_pieces = BTreeSet::new();
        for w in wanted {
            match self.copies.get(&(w.gpu, w.digest.clone())) {
                Some(Note { times: 1, .. }) => {}
                Some(Note { times, .. }) => {
                    wrong.push(format!("{} came to GPU {} {times} times", w.what, w.gpu))
                }
                None if w
                    .pieces
                    .iter()
                    .any(|d| self.copies.contains_key(&(w.gpu, d.clone()))) =>
                {
                    by_pieces.extend(w.pieces.iter().map(|d| (w.gpu, d.as_str())));
                    wrong.extend(
                        self.pieces_wrong(w)
                            .map(|why| format!("{} is not on GPU {} whole: {why}", w.what, w.gpu)),
                    );
                }
                None => {
                    let on: Vec<_> = self
                        .copies
                        .keys()
                        .filter(|(_, d)| *d == w.digest)
                        .map(|(gpu, _)| gpu)
                        .collect();
                    wrong.push(format!("{} is not on GPU {}, but on {on:?}", w.what, w.gpu));
                }
            }
        }
        let known: BTreeSet<_> = wanted.iter().map(|w| (w.gpu, w.digest.as_str())).collect();
        if known.len() != wanted.len() {
            wrong.push(format!(
                "{} weights have only {} contents",
                wanted.len(),
                known.len()
            ));
        }
        for ((gpu, digest), Note { len, zeros, .. }) in &self.copies {
            let of = (*gpu, digest.as_str());
            if !zeros && !known.contains(&of) && !by_pieces.contains(&of) {
                wrong.push(format!("{len} bytes on GPU {gpu} that no weight has"));
            }
        }
        if wrong.is_empty() {
            return Ok(wanted.len());
        }
        Err(wrong.join("\n"))
    }

    /// What is wrong with the pieces of `w`, of which some came: each has to come once, right
    /// behind the one before it.
    fn pieces_wrong(&self, w: &CardShare) -> Option<String> {
        let mut next = None;
        for (i, digest) in w.pieces.iter().enumerate() {
            let which = format!("piece {i} of {}", w.pieces.len());
            match self.copies.get(&(w.gpu, digest.clone())) {
                None => return Some(format!("{which} did not come")),
                Some(Note { times, .. }) if *times != 1 => {
                    return Some(format!("{which} came {times} times"))
                }
                Some(Note { at, .. }) if next.is_some_and(|n| n != *at) => {
                    return Some(format!("{which} is not behind the one before it"))
                }
                Some(Note { at, len, .. }) => next = Some(at + *len as u64),
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::{hex, CardShare, LoadNotes, HEAD, TABLE};
    use coral_tcb::digest::sha256;

    /// Two GPUs with a weight each and a table on both, and zeros: `(gpu, what, times)`.
    const RIGHT: [(i32, &str, usize); 5] = [
        (0, "q", 1),
        (0, "angles", 1),
        (0, "", 7),
        (1, "o", 1),
        (1, "angles", 1),
    ];

    /// What the check says of these copies.
    fn held(copies: &[(i32, &str, usize)]) -> Result<usize, String> {
        let line = |(gpu, what, times): &(i32, &str, usize)| {
            let kind = if what.is_empty() { "zeros" } else { "numbers" };
            format!(
                "{HEAD}{gpu} 32 {} {kind} {times} 4096\n",
                hex(&sha256(what.as_bytes()))
            )
        };
        let table = format!(
            "{TABLE}angles {}\nsome other line\n",
            hex(&sha256(b"angles"))
        );
        let notes = LoadNotes::read(&(copies.iter().map(line).collect::<String>() + &table))
            .expect("notes");
        let weights = [(0, "q"), (1, "o")]
            .map(|(gpu, what)| CardShare::new(gpu, what.into(), what.as_bytes()));
        notes.held_against(
            &weights
                .into_iter()
                .chain(notes.tables(0))
                .chain(notes.tables(1))
                .collect::<Vec<_>>(),
        )
    }

    /// Planted: a weight that comes twice, one on the other GPU, one that never comes, one whose
    /// length alone is that of a table, and a table that is not there.
    #[test]
    fn each_wrong_load_is_named() {
        assert_eq!(held(&RIGHT), Ok(4));
        let with = |at: usize, copy| {
            let mut copies = RIGHT;
            copies[at] = copy;
            held(&copies).expect_err("a wrong load")
        };
        assert_eq!(with(0, (0, "q", 2)), "q came to GPU 0 2 times");
        assert_eq!(
            with(0, (1, "q", 1)),
            "q is not on GPU 0, but on [1]\n32 bytes on GPU 1 that no weight has"
        );
        assert_eq!(with(3, (1, "", 1)), "o is not on GPU 1, but on []");
        assert_eq!(
            with(3, (1, "other", 1)),
            "o is not on GPU 1, but on []\n32 bytes on GPU 1 that no weight has"
        );
        assert_eq!(with(1, (0, "", 1)), "angles is not on GPU 0, but on [1]");
        assert!(
            LoadNotes::read("nothing of a load").is_err()
                && LoadNotes::read(&format!("{HEAD}0 32")).is_err()
        );
    }

    /// What the check says of a weight `aabbc`, by pieces of two bytes, after copies of
    /// `(bytes, address, times)`.
    fn held_by_pieces(copies: &[(&str, u64, usize)]) -> Result<usize, String> {
        let line = |(what, at, times): &(&str, u64, usize)| {
            format!(
                "{HEAD}0 {} {} numbers {times} {at}\n",
                what.len(),
                hex(&sha256(what.as_bytes()))
            )
        };
        let notes = LoadNotes::read(&copies.iter().map(line).collect::<String>()).expect("notes");
        notes.held_against(&[CardShare::in_pieces(0, "w".into(), b"aabbc", 2)])
    }

    /// Planted: a piece that is lost, one that comes twice, one with other bytes, two in each
    /// other's place, and a gap between two.
    #[test]
    fn a_weight_may_come_by_pieces_one_behind_the_other() {
        assert_eq!(held_by_pieces(&[("aabbc", 64, 1)]), Ok(1), "whole");
        assert_eq!(
            held_by_pieces(&[("aa", 64, 1), ("bb", 66, 1), ("c", 68, 1)]),
            Ok(1),
            "by pieces"
        );
        let wrong = |copies: &[_]| held_by_pieces(copies).expect_err("a wrong load");
        assert_eq!(
            wrong(&[("aa", 64, 1), ("c", 68, 1)]),
            "w is not on GPU 0 whole: piece 1 of 3 did not come"
        );
        assert_eq!(
            wrong(&[("aa", 64, 1), ("bb", 66, 2), ("c", 68, 1)]),
            "w is not on GPU 0 whole: piece 1 of 3 came 2 times"
        );
        let other = "w is not on GPU 0 whole: piece 1 of 3 did not come\n2 bytes on GPU 0 that no weight has";
        assert_eq!(wrong(&[("aa", 64, 1), ("bx", 66, 1), ("c", 68, 1)]), other);
        let place = "w is not on GPU 0 whole: piece 1 of 3 is not behind the one before it";
        assert_eq!(
            wrong(&[("aa", 66, 1), ("bb", 64, 1), ("c", 68, 1)]),
            place,
            "in each other's place"
        );
        assert_eq!(
            wrong(&[("aa", 64, 1), ("bb", 80, 1), ("c", 82, 1)]),
            place,
            "a gap"
        );
    }
}
