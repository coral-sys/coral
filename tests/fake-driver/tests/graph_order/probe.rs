//! **The comparison**: what the session asked the GPU for in one step, asked for again round by
//! round, each round from the same memory. Once as the session does it, with its own captured graph
//! on each GPU, and once with the graphs' launches made one at a time, each waited for. Of a
//! collective "one" is the pair: both GPUs' halves are queued, then both are waited for.
//!
//! **The rule, fixed before a round was looked at.** Before each round all that the step may write
//! is filled with random bytes: the storage of its record, and its requests' pages but for the rows
//! of K and V that earlier steps left there. After it, each byte that by the plan has a value then
//! must be the same: the record's storage, the tokens as the host reads them, and K and V of the
//! step's pages in every layer, on every GPU. A byte of the storage belongs to the buffer that lies
//! there and is first used last. If that is one of [`SCRATCH`] the byte does not count, and a
//! difference in it is told apart. One other byte in one round is an odd round. Of the list
//! [`SORTED`] the order inside an owner is another at each run: there the same entries have to
//! stand under each owner.
use crate::card::{Backend, Gpu, KV_WRITE, SCRATCH, SORTED};
use crate::gpu::{KERNELS_RUN, ROW};
use crate::home::{
    is_as_due, joined, listed_in, moved_by, others_named, plants, recorded_alike, seen_in, staying,
    words_are, write_is_seen, Home, Maps, Run, Sorted, Unlike, MAP, MARKS, PIECE, PLANTED,
};
use crate::run::quietly;
use crate::{model, say};
use crate::shared::Handle;
use crate::units::{changed, changed_graph, on_the_way, touched, written, Moves};
use coral_backend_gpu::device::probe::{ProbeCall, ProbeOp};
use coral_backend_gpu::device::{HostSlot, Ticket};
use coral_backend_gpu::pack::Slot;
use coral_driver_ffi::{GraphHandle, RawAddr};
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::time::{Duration, Instant};

#[path = "pages.rs"]
mod pages;
pub use pages::{agree, all_written, held_on, own_regions, Model, Pages, Pools, States};

type R<T> = Result<T, String>;

/// The tables that say where each request's rows start in a record, and how long each request is.
/// The two sets have others.
const KEPT: [&str; 2] = ["Shared(\"starts\")", "Shared(\"lens\")"];
/// The same two of a second store of pages, one with a sliding window, whose tables stand elsewhere
/// in the upload: its kernels read how many rows the pages hold that a request still has, and not
/// its length. Where a plan has no table of starts for that store, the first store's is the one of
/// both.
const KEPT_1: [&str; 2] = ["Shared(\"starts.1\")", "Shared(\"listed.1\")"];
/// The tables that say which unit each request has in a store of states, in one table or in
/// [`READ`] and one for what it writes, and whether it has a state before. After the point stands
/// the store's number.
const STATE: [&str; 4] = ["Shared(\"unit.", READ, "Shared(\"to.", "Shared(\"has."];
/// The table of the units that are read, where another says which are written.
const READ: &str = "Shared(\"from.";
/// Both of [`KEPT`] together: where a request's length is as far from the end of its rows in both
/// sets, one old table makes up for the other.
const BOTH: &str = "starts+lens";
/// Both of [`KEPT_1`] together.
const BOTH_1: &str = "starts.1+listed.1";

/// The tables that a step may upload and give to no launch: a step in place, and one over draft
/// tokens, tells its kernels neither which units are read nor whether there is a state before. Any
/// other one that no launch is given is an error: a launch has lost an argument.
const MAY_STAY_UNREAD: [&str; 2] = [READ, STATE[3]];

/// The same as [`KEPT`] and [`BOTH`] for a step in which some row reads an auxiliary input of its
/// request: there the kernels of the first store too count from the first page that a request still
/// has.
const KEPT_BROUGHT: [&str; 2] = [KEPT[0], "Shared(\"listed\")"];
const BOTH_BROUGHT: &str = "starts+listed";
/// The other tables of such a step: which row of the words' table or of the store of values each
/// row takes, and where in each request the rows of a value stand, for each store of pages.
const BROUGHT: [&str; 3] = ["Shared(\"at\")", "Shared(\"runs\")", "Shared(\"runs.1\")"];

/// The most places that are tried for the control of a moved pointer.
const PLACES: usize = 16;
/// The random bytes that the probe keeps on a GPU, used again from the first on where more are
/// asked for.
const ROLL: usize = 1 << 26;
/// The most threads that read and compare what a round left, for one GPU.
const THREADS: usize = 12;
/// The most bytes of what a GPU keeps that go home at once.
const AT_ONCE: u64 = 1 << 29;
/// Rounds that are queued together with no wait.
const DEEP: usize = 4;
/// The snapshots that a round with [`Mode::marks`] uses beside its own, the first: for the maps
/// before the first launch that notes and after the last, and for the mark.
const BEFORE: usize = 1;
const AFTER: usize = 2;
const MARK: usize = 3;
/// The code that NCCL and RCCL have for 16-bit brain floats (`ncclBfloat16`, `rcclBfloat16`).
const BF16_OF_THE_LIBRARY: i32 = 9;
/// What is changed in a list sorted by its owners.
const MOVED: [&str; 2] = [
    "an entry of the sorted list under another owner, and one of that owner's in its place",
    "an entry of the sorted list twice, in the place of another of its owner",
];
/// The rounds of a planted fault. It has to be seen in each, whatever the plan: more of them would
/// say of the comparison what these say.
const FAULTS: usize = DEEP;
/// Fewer rounds of the graph than this are no result.
const LEAST: usize = 300;
/// The most bytes of a step's readback.
const DOWN: usize = 1 << 16;

fn said<E: std::fmt::Debug>(what: &'static str) -> impl Fn(E) -> String {
    move |e| format!("{what}: {e:?}")
}

/// Whether the table `name` is the one that `key` means.
fn is_table(name: &str, key: &str) -> bool {
    name == key || (key.ends_with('.') && name.starts_with(key))
}

fn to_usize(x: u64) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

/// One thing that a step asked the GPU for.
enum Op {
    /// An upload: where to, and the bytes.
    Up(u64, Vec<u8>),
    /// A readback: where from, and how much.
    Down(u64, usize),
    /// A copy on the GPU.
    Copy(u64, u64, usize),
    Replay(GraphHandle),
    /// Launches outside a graph.
    Calls(Vec<ProbeCall>),
}

/// What one step asked for, in order.
pub struct Made {
    ops: Vec<Op>,
    /// The block table of each store of pages on this GPU as the step found it: its first byte, and
    /// all its bytes.
    table: Vec<(u64, Vec<u8>)>,
}

impl Made {
    /// A step that asked for nothing: only the other set went on.
    pub fn nothing() -> Self {
        Self {
            ops: vec![],
            table: vec![],
        }
    }

    /// `ops`, with the bytes of each upload and the launches outside a graph, `loose`, of which
    /// `ops` has the numbers. The session's slots still hold them: call it before the next step
    /// goes out.
    ///
    /// # Errors
    /// A copy failed.
    pub fn keep(dev: &mut Gpu, ops: Vec<ProbeOp>, loose: Vec<ProbeCall>) -> R<Self> {
        let (mut out, mut loose) = (vec![], loose.into_iter());
        for op in ops {
            match op {
                ProbeOp::Replay(g) => out.push(Op::Replay(g)),
                ProbeOp::Calls(n) => out.push(Op::Calls(loose.by_ref().take(n).collect())),
                ProbeOp::Copy(_, pairs) => {
                    for (dst, src, n) in pairs {
                        out.push(match (dst, src) {
                            (RawAddr::Device(d), RawAddr::MappedHost(_)) => {
                                let slot = dev.alloc_host(n).map_err(said("a slot"))?;
                                dev.copy(0, &[(RawAddr::MappedHost(slot.addr()), src, n)], false)
                                    .map_err(said("keep"))?;
                                dev.drain().map_err(said("drain"))?;
                                Op::Up(d, dev.probe_bytes(&slot).map_err(said("read a slot"))?)
                            }
                            (RawAddr::MappedHost(_), RawAddr::Device(s)) => Op::Down(s, n),
                            (RawAddr::Device(d), RawAddr::Device(s)) => Op::Copy(d, s, n),
                            _ => return Err("a copy from host to host".into()),
                        });
                    }
                }
            }
        }
        // The tokens of a step come in one readback, which the probe's slot takes.
        let downs: Vec<usize> = out
            .iter()
            .filter_map(|o| {
                if let Op::Down(_, n) = o {
                    Some(*n)
                } else {
                    None
                }
            })
            .collect();
        if downs.len() > 1 || downs.iter().any(|n| *n > DOWN) {
            return Err(format!(
                "readbacks of {downs:?} bytes, not one of at most {DOWN}"
            ));
        }
        Ok(Self {
            ops: out,
            table: vec![],
        })
    }

    /// The step with the whole block table of a store at `at`, as the session had it for this step,
    /// `bytes`, uploaded first, in the place of what the session sent of it. The session sends only
    /// the rows that changed since its step before; here the steps are asked for in another order,
    /// and a row that was not sent would be the other set's.
    pub fn with_table(mut self, at: u64, bytes: Vec<u8>) -> Self {
        let end = at + bytes.len() as u64;
        if !table_left() {
            self.ops
                .retain(|o| !matches!(o, Op::Up(d, _) if *d >= at && *d < end));
            self.ops.insert(0, Op::Up(at, bytes.clone()));
        }
        self.table.push((at, bytes));
        self
    }

    /// The bytes that the step uploads to `lo` and up to `hi`.
    pub fn uploaded(&self, lo: u64, hi: u64) -> Option<&[u8]> {
        self.ops.iter().find_map(|o| match o {
            Op::Up(d, b) if *d <= lo && hi <= d + b.len() as u64 => {
                Some(&b[to_usize(lo - d)..to_usize(hi - d)])
            }
            _ => None,
        })
    }

    /// The uploads: where to, and the bytes.
    pub fn ups(&self) -> impl Iterator<Item = (u64, &[u8])> {
        self.ops.iter().filter_map(|o| {
            if let Op::Up(at, b) = o {
                Some((*at, b.as_slice()))
            } else {
                None
            }
        })
    }

    /// **The launches `from..to` of the step, counted in the order in which they were made**: those
    /// of a graph as they stand in it, and those outside one. A step of tokens is one graph, or two
    /// where its words go home before its last launches; a record that makes a value of the
    /// auxiliary inputs of a request may be a graph and a launch behind it, which a number of the
    /// record tells where to store the value.
    ///
    /// # Errors
    /// A graph that this GPU has no calls of, or fewer launches.
    pub fn launches(&self, dev: &mut Gpu, from: usize, to: usize) -> R<Vec<ProbeCall>> {
        let (mut out, mut at) = (vec![], 0);
        for op in &self.ops {
            let all = match op {
                Op::Replay(g) => dev.probe().graphs.get(g).ok_or("a graph without calls")?,
                Op::Calls(c) => c,
                Op::Up(..) | Op::Down(..) | Op::Copy(..) => continue,
            };
            let (lo, hi) = (from.max(at), to.min(at + all.len()));
            if lo < hi {
                out.extend_from_slice(&all[lo - at..hi - at]);
            }
            at += all.len();
        }
        if from <= to && out.len() == to - from {
            Ok(out)
        } else {
            Err("a unit whose calls the step did not make".into())
        }
    }

    fn describe(&self, dev: &mut Gpu) -> String {
        let one = |op: &Op| match op {
            Op::Up(d, b) => format!("up {} to {d:#x}", b.len()),
            Op::Down(s, n) => format!("down {n} from {s:#x}"),
            Op::Copy(_, _, n) => format!("copy {n}"),
            Op::Replay(g) => format!(
                "graph of {} calls",
                dev.probe().graphs.get(g).map_or(0, Vec::len)
            ),
            Op::Calls(c) => format!("{} launches", c.len()),
        };
        self.ops.iter().map(one).collect::<Vec<_>>().join("; ")
    }
}

/// By set the words that its clients heard, each with its place among those that the step gives the
/// host.
pub type Heard = [Vec<(usize, i64)>; 2];

/// One step of a served plan, taken by the session for two sets of requests. A list has an entry
/// for each GPU, in rank order.
pub struct Case {
    /// Its name in the result.
    pub name: String,
    /// Its requests.
    pub rows: usize,
    /// Its plan's number.
    pub plan: usize,
    /// What it asked each GPU for, for each set.
    pub sets: [Vec<Made>; 2],
    /// The pages that each set's requests have, the same on every GPU, by their numbers in
    /// [`Pools`].
    pub pages: [Vec<u64>; 2],
    /// The plan's buffers on each GPU, in the order in which its units first use them: what each is
    /// for, its first byte, its end.
    pub buffers: Vec<Vec<(String, u64, u64)>>,
    /// The storage of this record alone on each GPU, address and bytes.
    pub own: Vec<Vec<(u64, usize)>>,
    /// For each call of the graph on each GPU, the storage of the buffers that no call before it
    /// names: first byte and end.
    pub taken: Vec<Vec<Vec<(u64, u64)>>>,
    /// For each call of the graph on each GPU, the layers of the stores of pages that it writes by
    /// the plan's contract.
    pub writes: Vec<Vec<BTreeSet<usize>>>,
    /// For each call of the graph on each GPU, whether it writes 16-bit floats alone.
    pub floats: Vec<Vec<bool>>,
    /// The tokens that the clients of each set heard, each with its place among those that the step
    /// gives the host.
    pub words: Heard,
    /// More than one request of set 0 gives a word.
    pub several: bool,
    /// The earlier cases whose steps wrote rows on these pages, in order.
    pub after: Vec<usize>,
    /// Only there for a later case, whose rows come after this one's: it is not compared, and gives
    /// no token.
    pub head: bool,
    /// For each set, where the rows lie that the step writes: page and place there.
    pub written: [Vec<(u64, u32)>; 2],
    /// What each set's requests do with the store of states. Empty for a model without.
    pub units: [Vec<Moves>; 2],
    /// Whether a request of each set had a step before this one.
    pub goes_on: bool,
    /// Whether some request's length is not as far from the end of its rows in the one set as in
    /// the other.
    pub moves: bool,
    /// Some row of the step reads an auxiliary input of its request.
    pub brings: bool,
    /// For a drafter's passes, on each GPU the storage in which the step before them, the last of
    /// `after`, left what they read. Empty for a step.
    pub handed: Vec<Vec<(u64, usize)>>,
    /// For those, on each GPU the regions of pages that they write: the drafter's own. Empty for a
    /// step, which writes the others.
    pub passes: Vec<BTreeSet<usize>>,
    /// The tables that a record uploads in one block, on each GPU: what each is, as `buffers` names
    /// it, its first byte, its end.
    pub tables: Vec<Vec<(String, u64, u64)>>,
}

/// What a GPU keeps from step to step.
pub struct Kept {
    /// The stores of pages.
    pub pages: Pools,
    /// The regions of the store of states. None for a model without.
    pub recurrent_states: Vec<States>,
}

impl Kept {
    /// Of the region that begins at `at`: where its last page, or its last state, begins, its bytes
    /// there, and how far one is from the next. `None` for no region.
    pub fn last(&self, at: u64) -> Option<(u64, u64, u64)> {
        let here = |p: &Pages| {
            let l = p.at.iter().position(|a| *a == at)?;
            Some((at + (p.count - 1) * p.stride(l), p.part[l], p.stride(l)))
        };
        let page = self.pages.0.iter().find_map(here);
        let state = || {
            self.recurrent_states
                .iter()
                .find(|s| s.at == at)
                .map(|s| (at + (s.units - 1) * s.bytes, s.bytes, s.bytes))
        };
        page.or_else(state)
    }

    /// The bytes of `pages`, then those of the states of `units`, each state by itself.
    fn pieces(&self, pages: &[u64], units: &[u64]) -> Vec<(u64, usize)> {
        let mut out = self.pages.pieces(pages);
        let mut units = units.to_vec();
        units.sort_unstable();
        units.dedup();
        out.extend(self.recurrent_states.iter().flat_map(|s| {
            units
                .iter()
                .map(|u| (s.at + u * s.bytes, to_usize(s.bytes)))
        }));
        out
    }

    /// The region and the unit of the state at `x`, if one starts there.
    fn state_at(&self, x: u64) -> Option<(usize, u64)> {
        let here = |s: &States| x >= s.at && x < s.at + s.units * s.bytes;
        self.recurrent_states
            .iter()
            .enumerate()
            .find(|(_, s)| here(s))
            .map(|(r, s)| (r, (x - s.at) / s.bytes))
    }
}

/// A run of the record's storage: its bytes, whose they are, and whether they count.
struct Part {
    lo: u64,
    hi: u64,
    name: String,
    counts: bool,
    /// It is the whole buffer.
    whole: bool,
}

/// The list of [`SORTED`] in what a round leaves, whole, and the owners of its blocks.
#[derive(Clone, Copy)]
struct List {
    gpu: u64,
    at: usize,
    bytes: usize,
    /// Where the owners lie, and in how many bytes.
    owners: (usize, usize),
    /// Where the number of places with an owner lies.
    padded: usize,
}

/// The buffers in which each processor notes the tensor maps of the block that it runs, and how
/// many kinds of them, one after the other: FlashInfer's rule for a prompt has one of its outputs,
/// and one of the keys beside one of the values. Not the bytes are compared, but what [`Maps`]
/// says.
pub const NOTED: [(&str, usize); 2] = [("maps", 1), ("load_maps", 2)];

/// What the name of the kernel holds that writes them: a graph that launches it has to have those
/// buffers, or nothing would be asked of them. After the last such launch the plan may give their
/// storage to another buffer: which maps stay is measured ([`staying`]).
const NOTES: &str = "delta_rule_dsl";

/// Whether `call` launches that kernel.
pub fn is_note(dev: &Gpu, call: &ProbeCall) -> bool {
    matches!(call, ProbeCall::Kernel(id, ..) if dev.probe_name(*id).contains(NOTES))
}

/// What a launch that notes tensor maps is given: the addresses that its maps may have, and the
/// table of its runs' ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mapped {
    pub keys: u64,
    pub values: u64,
    pub outputs: u64,
    pub starts: Option<u64>,
}

/// **The pointers of `call` if it notes in the buffers `maps` and `load_maps`**, which begin there;
/// `None` for any other call. The launch takes, in this order, the pointers of q, k, v, the output,
/// the state twice, the request slots, `maps`, `load_maps`, and the runs' starts. One that leaves
/// states on the way has the state once more after the request slots, and where each request begins
/// in its list; the list itself comes last of all.
///
/// # Errors
/// A launch with the first buffer whose other pointers are not these.
pub fn mapped(call: &ProbeCall, [maps, loads]: [u64; 2]) -> R<Option<Mapped>> {
    let ProbeCall::Kernel(_, slots, ..) = call else {
        return Ok(None);
    };
    let all: Vec<u64> = slots
        .iter()
        .filter_map(|s| if let Slot::Ptr(p) = s { Some(*p) } else { None })
        .collect();
    let Some(j) = all.iter().position(|p| *p == maps) else {
        return Ok(None);
    };
    let known = |back: usize| j.checked_sub(back).and_then(|i| all.get(i..=j + 1));
    let plain = match known(6) {
        Some([k, v, o, state, again, _, _, l]) if state == again && *l == loads => Some([k, v, o]),
        _ => None,
    };
    let keeps = match known(8) {
        Some([k, v, o, state, again, _, third, _, _, l])
            if [again, third] == [state; 2] && *l == loads =>
        {
            Some([k, v, o])
        }
        _ => None,
    };
    let starts = all.get(j + 2).copied();
    let of = |[keys, values, outputs]: [&u64; 3]| Mapped {
        keys: *keys,
        values: *values,
        outputs: *outputs,
        starts,
    };
    let told =
        || format!("a launch that notes tensor maps has other pointers than are known: {all:x?}");
    plain.or(keeps).map(of).map(Some).ok_or_else(told)
}

/// One buffer of [`NOTED`] in a step of the case that is running. What differs by set stands twice.
struct Noted {
    name: &'static str,
    gpu: u64,
    /// Where it lies in what a round leaves.
    at: usize,
    /// What lay there before the first launch that notes, and after the last one.
    start: [Vec<u8>; 2],
    then: [Vec<u8>; 2],
    /// Of each map, whether it is still there after the step.
    stays: [Vec<bool>; 2],
    ends: [Vec<u32>; 2],
    own: Vec<Vec<u64>>,
}

/// A round with [`Mode::marks`]: what it left, and what lay in the buffers of [`NOTED`] before the
/// first launch that notes and after the last one, one buffer after the other.
struct Marked {
    left: Left,
    start: Vec<u8>,
    then: Vec<u8>,
}

impl Noted {
    /// The rule for set `x`, of the maps `stays`.
    fn maps<'m>(&'m self, x: usize, stays: &'m [bool]) -> Maps<'m> {
        Maps {
            start: &self.start[x],
            from: 0,
            ends: &self.ends[x],
            own: &self.own,
            stays,
        }
    }

    /// Where the rounds `want` and `got` of set `x` are not the maps of one step, among what a
    /// round leaves, and the byte in each.
    fn unlike(&self, x: usize, [want, got]: [&[u8]; 2]) -> Option<usize> {
        self.maps(x, &self.stays[x])
            .unlike([want, got])
            .map(|b| self.at + b)
    }

    /// Its bytes in what a round left.
    fn of<'m>(&self, memory: &'m [u8]) -> &'m [u8] {
        &memory[self.at..self.at + self.start[0].len()]
    }
}

impl List {
    /// The list and its owners in a round's memory.
    fn of<'m>(&self, memory: &'m [u8]) -> Sorted<'m> {
        let (o, n) = self.owners;
        let of = |at: usize, n: usize| &memory[at..at + n];
        Sorted {
            list: of(self.at, self.bytes),
            owners: of(o, n),
            padded: of(self.padded, 4),
        }
    }
}

/// Whether the buffer `name` has the role `role` in a plan: in a drafter's plan each pass behind
/// the first has some of its own, told by the pass.
pub fn has_role(name: &str, role: &str) -> bool {
    name == shared(role) || name.starts_with(&format!("Shared(\"{role}, pass "))
}

/// The name of the shared buffer `name`, as a plan's homes are told.
pub fn shared(name: &str) -> String {
    format!("Shared({name:?})")
}

/// `own` cut at the edges of `buffers`, each piece with the last buffer of the list that covers it.
fn parts(own: &[(u64, usize)], buffers: &[(String, u64, u64)]) -> Vec<Part> {
    let mut out: Vec<Part> = vec![];
    for (at, n) in own {
        let end = at + *n as u64;
        let here: Vec<&(String, u64, u64)> = buffers
            .iter()
            .filter(|b| b.1 < end && b.2 > *at && b.1 < b.2)
            .collect();
        let mut cuts: Vec<u64> = here
            .iter()
            .flat_map(|b| [b.1, b.2])
            .filter(|c| c > at && *c < end)
            .collect();
        cuts.extend([*at, end]);
        cuts.sort_unstable();
        cuts.dedup();
        for w in cuts.windows(2) {
            let owner = here.iter().rev().find(|b| b.1 <= w[0] && b.2 >= w[1]);
            let name = owner.map_or("no buffer", |b| b.0.as_str());
            let whole = owner.is_some_and(|b| (b.1, b.2) == (w[0], w[1]));
            let counts = !SCRATCH
                .iter()
                .chain(SORTED.iter().map(|s| &s[0]))
                .any(|s| has_role(name, s))
                && !NOTED.iter().any(|n| name == shared(n.0));
            out.push(Part {
                lo: w[0],
                hi: w[1],
                name: name.to_string(),
                counts,
                whole,
            });
        }
    }
    out
}

/// Which of a step's graphs on a GPU, in their order, and the one with a fault that is to go out in
/// its place.
type Changed = (usize, GraphHandle);

/// A fault as a round has it: the GPU of the changed graph, by its rank, which of the step's graphs
/// it is, and its place in [`Side::recorded`]. **Every GPU launches the graph that it recorded at
/// that place**, the others an unchanged one: a sum of four GPUs may count the recordings of each
/// and wait for the others' of the same number (`sum_four.c`), so one that recorded alone waits for
/// ever and the round does not end.
#[derive(Clone, Copy, Debug)]
struct Fault {
    gpu: usize,
    nth: usize,
    at: usize,
}

/// How a round is made.
#[derive(Clone, Copy, Debug)]
struct Mode {
    /// The graph's launches one by one, not the graph.
    single: bool,
    /// Wait for the GPU after each thing asked for.
    waits: bool,
    /// One of the step's graphs is another one instead, on every GPU, with a fault on one.
    other: Option<Fault>,
    /// The memory as before the step, and no step: what a round leaves that did nothing.
    nothing: bool,
    /// Every graph is launched twice in a row.
    twice: bool,
    /// This one of [`KEPT`] or [`STATE`] is the other set's, on all GPUs or on the one of this
    /// rank: what a replay reads that keeps the table of the replay before.
    stale: Option<(&'static str, Option<usize>)>,
    /// The block table of this store is the other set's, on every GPU.
    others_pages: Option<usize>,
    /// Every round is this set's, not the sets by turns.
    only: Option<usize>,
    /// This one of [`MARKS`] is written over the tensor maps after the last launch that notes any,
    /// for [`Rig::notes`]. For launches one at a time.
    marks: Option<usize>,
    /// With [`Mode::marks`]: after the step bytes of the mark go into a result, as if a later
    /// launch had made it of what the notes left.
    reads_notes: bool,
    /// Bytes changed after the step, at this one of [`Side::plants`]: what a comparison must see
    /// that is not blind there.
    plant: Option<usize>,
    /// Rounds by pairs, what the first left not taken home before the second's start lies over it:
    /// what a GPU would do that broke the order of a stream.
    over: bool,
}

const GRAPH: Mode = Mode {
    single: false,
    waits: false,
    other: None,
    nothing: false,
    twice: false,
    stale: None,
    others_pages: None,
    only: None,
    marks: None,
    reads_notes: false,
    plant: None,
    over: false,
};
const ALONE: Mode = Mode {
    single: true,
    waits: true,
    ..GRAPH
};

/// The memory after a round: the record's storage, then the pages, and the tokens as the host has
/// them.
#[derive(Clone, PartialEq, Eq)]
struct Left {
    memory: Vec<u8>,
    host: Vec<u8>,
}

/// Whether a kernel of this name writes K and V.
fn writes_kv(name: &str) -> bool {
    KV_WRITE.iter().any(|k| name.contains(k))
}

/// A piece of a page in one layer: layer, page, piece ([`Pools::changed_by`]).
type PagePiece = (usize, u64, usize);

/// How many pieces of `due` are not in `got`, and how many of `got` are not due.
fn unlike_pieces(due: &BTreeSet<PagePiece>, got: &BTreeSet<PagePiece>) -> (usize, usize) {
    (due.difference(got).count(), got.difference(due).count())
}

/// Whether a step whose launches write K and V as `told`, the layers and whether a page lies row
/// after row, is held to the right places: those of all `layers` that the stores of pages have, by
/// their numbers in the model, by the layout that the model's file says. `None`: the stores' pages
/// have parts of other sizes, and no half is asked for.
fn layout(told: &(BTreeSet<usize>, Option<bool>), layers: &BTreeSet<usize>) -> R<()> {
    if told.0 == *layers && told.1.is_none_or(|by_rows| by_rows == model::PAGE_BY_ROWS) {
        return Ok(());
    }
    Err(format!(
        "the launches write what is kept of layers {told:?}, the comparison asks for {layers:?}, by rows: {}",
        model::PAGE_BY_ROWS
    ))
}

/// **The check of the pieces on made-up changes**: those that are due and no other pass; one less,
/// one more, and one in the place of another, which a count would not see, do not.
fn planted_pieces(due: &BTreeSet<PagePiece>) -> R<()> {
    // A piece that is not due: the other one of a page that has one, or one past every page.
    let other = due
        .iter()
        .map(|(l, p, h)| (*l, *p, 1 - *h))
        .find(|x| !due.contains(x))
        .unwrap_or((0, u64::MAX, 0));
    let (mut less, mut more) = (due.clone(), due.clone());
    let had = less.pop_last().is_some();
    more.insert(other);
    let mut moved = less.clone();
    moved.insert(other);
    let seen = [
        unlike_pieces(due, due),
        unlike_pieces(due, &less),
        unlike_pieces(due, &more),
        unlike_pieces(due, &moved),
    ];
    let want = [(0, 0), (usize::from(had), 0), (0, 1), (usize::from(had), 1)];
    if seen == want {
        Ok(())
    } else {
        Err(format!("planted pieces of pages: {seen:?}, not {want:?}"))
    }
}

/// What differs between two rounds.
#[derive(Default)]
struct Odd {
    /// Runs of the storage and of the pages that count: a name, the first unlike byte, how many are
    /// unlike, the first pair.
    counts: Vec<(String, u64, usize, (u8, u8))>,
    /// Unlike bytes in scratch buffers.
    scratch: usize,
    /// The tokens on the host differ.
    host: bool,
}

impl Odd {
    fn is_odd(&self) -> bool {
        self.host || !self.counts.is_empty()
    }
}

/// A piece of what a round left, as it lies on the host, and on the GPU.
struct Laid {
    run: Run,
    gpu: u64,
    /// What it is one of.
    kind: String,
}

/// Bytes that a control changes after a step.
struct Planted {
    what: String,
    /// Its first byte on the GPU, and among what the round left. None for the tokens that the host
    /// has.
    at: Option<(u64, usize)>,
    /// In how many bytes from there on the change has to be told.
    bytes: usize,
    /// Not random bytes, but entries of the list there: from which place to which.
    moves: Vec<(usize, usize)>,
}

/// A case as one GPU has it.
struct Here {
    name: String,
    sets: [Made; 2],
    pages: [Vec<u64>; 2],
    units: [Vec<Moves>; 2],
    goes_on: bool,
    brings: bool,
    handed: Vec<(u64, usize)>,
    /// None for a step.
    passes: Option<BTreeSet<usize>>,
    own: Vec<(u64, usize)>,
    taken: Vec<Vec<(u64, u64)>>,
    after: Vec<usize>,
    written: [Vec<(u64, u32)>; 2],
    writes: Vec<BTreeSet<usize>>,
    floats: Vec<bool>,
    parts: Vec<Part>,
    tables: Vec<(String, u64, u64)>,
    /// The buffers of [`NOTED`] that the plan has, in that order: first byte and end.
    maps: Vec<(u64, u64)>,
}

/// One GPU, with what the probe keeps there.
struct Side<'d> {
    /// Its rank.
    gpu: usize,
    b: &'d mut Backend,
    cases: Vec<Here>,
    kept: Kept,
    /// [`ROLL`] random bytes on the GPU: all that the probe keeps there. The server has filled the
    /// card, and a step of a wide class leaves over a gigabyte.
    random: u64,
    /// On the host, the pages and the states of each set of the case that is running, as they are
    /// before its step.
    images: Vec<HostSlot>,
    /// By place in a queue: the upload slots of each case, the readback slot, and what the step
    /// left.
    ups: Vec<Vec<Vec<HostSlot>>>,
    downs: Vec<HostSlot>,
    snaps: Vec<HostSlot>,
    home: Home,
    /// The graphs that the program recorded here for its faults, in their order: on each GPU as
    /// many ([`Rig::plant`]).
    recorded: Vec<GraphHandle>,
    /// The names of what is planted in the case that is running, the same on every GPU: one may
    /// lack what another has, as only one of two reads tokens back.
    plants: Vec<String>,
    /// Where entries move in the list of [`SORTED`] that set 1 of that case leaves
    /// ([`Sorted::to_plant`]).
    moves: Option<[Option<(usize, usize)>; 2]>,
    /// The buffers of [`NOTED`] that the case that is running has.
    noted: Vec<Noted>,
    /// How many of its launches note tensor maps.
    note_launches: usize,
    /// In how many rounds of a line that list stood in another order than in the plain round, byte
    /// for byte.
    reordered: usize,
    /// The events of the uploads that may still be on their way, the oldest first.
    uploads: VecDeque<Ticket>,
}

/// **A GPU of which several threads read pinned memory at once**, and nothing else.
struct Reader<'g>(&'g Gpu);

// SAFETY: a thread that has it can call [`Reader::read`] alone. That asks whether the slot is the device's own, by two numbers that nobody changes while the device is lent out here,
// and copies bytes out of its pinned memory. No GPU is called, and no reader writes there. This rests on `Gpu::read_host` taking `&self` and changing nothing behind it: a counter or a
// cell in there would need a lock first.
unsafe impl Sync for Reader<'_> {}

impl Reader<'_> {
    /// Fills `to` from byte `at` of `slot` on. No copy into the slot may be running: its round has
    /// finished.
    fn read(&self, slot: &HostSlot, at: usize, to: &mut [u8]) -> R<()> {
        self.0.read_host(slot, at, to).map_err(said("read"))
    }
}

impl Side<'_> {
    fn dev(&mut self) -> &mut Gpu {
        self.b.probe_dev()
    }

    fn drain(&mut self) -> R<()> {
        self.dev().drain().map(|_| ()).map_err(said("drain"))
    }

    /// An upload has its event, as the backend asks. The events that have completed are given back
    /// on the way.
    fn copy(&mut self, dst: RawAddr, src: RawAddr, n: usize) -> R<()> {
        let upload = matches!((dst, src), (RawAddr::Device(_), RawAddr::MappedHost(_)));
        let event = self
            .dev()
            .copy(0, &[(dst, src, n)], upload)
            .map_err(said("copy"))?;
        self.uploads.extend(event);
        while let Some(t) = self.uploads.pop_front() {
            if !self.dev().query(&t).map_err(said("query"))? {
                self.uploads.push_front(t);
                break;
            }
            self.dev().recycle(t).map_err(|_| "recycle")?;
        }
        Ok(())
    }

    fn finish(&mut self, t: Ticket) -> R<()> {
        let from = Instant::now();
        while !self.dev().query(&t).map_err(said("query"))? {
            if from.elapsed() > Duration::from_secs(60) {
                return Err("a round did not end in 60 s".into());
            }
            std::hint::spin_loop();
        }
        self.dev().recycle(t).map_err(|_| "recycle".into())
    }

    /// The pages of set `x` of case `c`, and its states after unit 0's, in pieces.
    fn mine(&self, c: usize, x: usize) -> Vec<(u64, usize)> {
        let case = &self.cases[c];
        self.kept.pieces(
            &case.pages[x],
            &[&[0], &touched(&case.units[x])[..]].concat(),
        )
    }

    /// What a round of case `c` and set `x` starts from: those, and what the step before a
    /// drafter's passes left for them.
    fn starts(&self, c: usize, x: usize) -> Vec<(u64, usize)> {
        [&self.mine(c, x)[..], &self.cases[c].handed].concat()
    }

    /// What a round of case `c` and set `x` leaves, in order: the storage, the set's pages, and its
    /// states after unit 0's.
    fn regions(&self, c: usize, x: usize) -> Vec<(u64, usize)> {
        self.cases[c]
            .own
            .iter()
            .copied()
            .chain(self.mine(c, x))
            .collect()
    }

    /// The pieces of [`Side::regions`] by what they are, in order. With `stale` the uploaded tables
    /// do not count: one of them is planted, and what must be seen is what the kernels made of it.
    fn laid(&self, c: usize, x: usize, stale: bool) -> Vec<Laid> {
        let case = &self.cases[c];
        let (mut out, mut off) = (vec![], 0);
        for (i, (at, n)) in self.regions(c, x).into_iter().enumerate() {
            let end = at + n as u64;
            let mut one = |lo: u64, hi: u64, counts: bool, kind: String| {
                out.push(Laid {
                    run: Run {
                        at: off + to_usize(lo - at),
                        bytes: to_usize(hi - lo),
                        counts,
                    },
                    gpu: lo,
                    kind,
                });
            };
            if i < case.own.len() {
                let of = case.parts.iter().filter(|p| p.lo >= at && p.hi <= end);
                for (p, (lo, hi, counts)) in
                    of.flat_map(|p| self.cut(x, p).into_iter().map(move |c| (p, c)))
                {
                    let mut cuts: Vec<u64> = case.tables.iter().flat_map(|t| [t.1, t.2]).collect();
                    cuts.retain(|c| *c > lo && *c < hi);
                    cuts.extend([lo, hi]);
                    cuts.sort_unstable();
                    cuts.dedup();
                    for w in cuts.windows(2) {
                        let table = case.tables.iter().any(|t| w[0] >= t.1 && w[0] < t.2);
                        let kind = p.name.split('(').next().unwrap_or("");
                        one(
                            w[0],
                            w[1],
                            counts && !(stale && table),
                            format!("the storage of a {kind}"),
                        );
                    }
                }
            } else if let Some((_, unit)) = self.kept.state_at(at) {
                let writes = |u: u64| {
                    case.units[x]
                        .iter()
                        .any(|m| m.leaves == u || m.tried.contains(&u))
                };
                let what = match unit {
                    0 => "unit 0".into(),
                    u if writes(u) => format!("a state of {n} bytes"),
                    u if case.units[x].iter().any(|m| m.keeps == Some(u)) => {
                        format!("a state of {n} bytes left on the way")
                    }
                    _ => format!("an old state of {n} bytes that stays"),
                };
                one(at, end, true, what);
            } else {
                let mut lo = at;
                while lo < end {
                    let n = self.kept.pages.piece_at(lo).1;
                    one(lo, lo + n, true, self.kept.pages.kind_at(lo));
                    lo += n;
                }
            }
            off += n.next_multiple_of(256);
        }
        out
    }

    /// The part `p` of what set `x`'s step leaves, cut where tensor maps lie: first byte, end, and
    /// whether its bytes count one for one. Those of a map that stays do not, whoever has the
    /// storage now: the maps' own rule speaks of them. Those that a later launch wrote over a map
    /// do.
    fn cut(&self, x: usize, p: &Part) -> Vec<(u64, u64, bool)> {
        let is_noted = NOTED.iter().any(|n| p.name == shared(n.0));
        let one = |n: &Noted| {
            let from = n.gpu;
            let of = |(i, stays): (u64, &bool)| {
                (from + i * MAP as u64, from + (i + 1) * MAP as u64, *stays)
            };
            (0..)
                .zip(&n.stays[x])
                .map(of)
                .filter(|m| m.0 < p.hi && p.lo < m.1)
                .collect::<Vec<_>>()
        };
        let mut maps: Vec<(u64, u64, bool)> = self.noted.iter().flat_map(one).collect();
        maps.sort_unstable();
        let (mut out, mut lo) = (Vec::<(u64, u64, bool)>::new(), p.lo);
        let mut put = |from: u64, to: u64, counts: bool| match out.last_mut() {
            _ if from >= to => {}
            Some(last) if last.1 == from && last.2 == counts => last.1 = to,
            _ => out.push((from, to, counts)),
        };
        for (from, to, stays) in maps {
            let (from, to) = (from.max(p.lo), to.min(p.hi));
            put(lo, from, p.counts);
            put(from, to, !stays && (p.counts || is_noted));
            lo = to;
        }
        put(lo, p.hi, p.counts);
        out
    }

    /// Where the byte at `gpu` of the storage of case `c` lies in what a round leaves.
    fn spot(&self, c: usize, gpu: u64) -> Option<usize> {
        let mut off = 0;
        for (at, n) in &self.cases[c].own {
            if (*at..at + *n as u64).contains(&gpu) {
                return Some(off + to_usize(gpu - at));
            }
            off += n.next_multiple_of(256);
        }
        None
    }

    /// Where the controls of the comparison itself change bytes after set `x`'s step.
    fn planted(&self, c: usize, x: usize) -> Vec<Planted> {
        let laid = self.laid(c, x, false);
        let runs: Vec<Run> = laid.iter().map(|l| l.run).collect();
        let of = plants(&runs, PIECE, |i| Some(laid[i].kind.clone()));
        let mut out: Vec<Planted> = of
            .into_iter()
            .map(|p| Planted {
                what: p.what,
                at: Some((laid[p.run].gpu + (p.at - laid[p.run].run.at) as u64, p.at)),
                bytes: PLANTED,
                moves: vec![],
            })
            .collect();
        if self.cases[c].sets[x]
            .ops
            .iter()
            .any(|o| matches!(o, Op::Down(..)))
        {
            out.push(Planted {
                what: "the words on the host".into(),
                at: None,
                bytes: PLANTED,
                moves: vec![],
            });
        }
        if let (Ok(Some(l)), Some([other, pair])) = (self.list(c), self.moves) {
            let mut one = |what: &str, moves| {
                out.push(Planted {
                    what: what.into(),
                    at: Some((l.gpu, l.at)),
                    bytes: l.bytes,
                    moves,
                });
            };
            if let Some((a, b)) = other {
                one(MOVED[0], vec![(a, b), (b, a)]);
            }
            if let Some((p, q)) = pair {
                one(MOVED[1], vec![(p, q)]);
            }
        }
        // Of the maps that stay the first.
        let first = |n: &Noted| n.stays[x].iter().position(|stays| *stays).map(|i| i * MAP);
        out.extend(
            self.noted
                .iter()
                .filter_map(|n| Some((n, first(n)?)))
                .map(|(n, map)| Planted {
                    what: format!("the address of a tensor map in {}", n.name),
                    at: Some((n.gpu + map as u64, n.at + map)),
                    bytes: PLANTED,
                    moves: vec![],
                }),
        );
        out
    }

    /// The list of [`SORTED`] in what case `c` leaves, if one lies there.
    fn list(&self, c: usize) -> R<Option<List>> {
        let Some([list, owners, padded]) = SORTED else {
            return Ok(None);
        };
        let case = &self.cases[c];
        if case.passes.is_some() {
            // One list for all the passes, each with fewer rows than the first: behind the last
            // one's entries lie those of the passes before, in the order of that run. What the
            // experts make of it is compared.
            return Ok(None);
        }
        let place = |name: &str| self.place(c, name);
        match (&place(list)[..], &place(owners)[..], &place(padded)[..]) {
            ([], _, _) => Ok(None),
            ([(gpu, at, bytes, true)], [(_, from, n, true)], [(_, padded, 4, true)]) => {
                Ok(Some(List {
                    gpu: *gpu,
                    at: *at,
                    bytes: *bytes,
                    owners: (*from, *n),
                    padded: *padded,
                }))
            }
            all => Err(format!(
                "{}: {list}, {owners} and {padded} do not lie whole behind the step: {all:?}",
                case.name
            )),
        }
    }

    /// The pieces of the buffer `name` in what case `c` leaves: on the GPU, in a round's memory,
    /// their bytes, and whether each is all of it.
    fn place(&self, c: usize, name: &str) -> Vec<(u64, usize, usize, bool)> {
        let case = &self.cases[c];
        let (mut out, mut off) = (vec![], 0);
        for (at, n) in &case.own {
            let here = case
                .parts
                .iter()
                .filter(|p| p.lo >= *at && p.hi <= at + *n as u64 && p.name == shared(name));
            out.extend(here.map(|p| {
                (
                    p.lo,
                    off + to_usize(p.lo - at),
                    to_usize(p.hi - p.lo),
                    p.whole,
                )
            }));
            off += n.next_multiple_of(256);
        }
        out
    }

    /// The words that set `x`'s step of case `c` uploads in its table `name`, one of [`KEPT`].
    fn numbers(&self, c: usize, x: usize, name: &str) -> Option<Vec<u32>> {
        let table = self.cases[c].tables.iter().find(|t| is_table(&t.0, name))?;
        let held = self.uploaded(c, x, table.1, table.2)?;
        Some(
            held.chunks_exact(4)
                .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                .collect(),
        )
    }

    /// **The buffers of [`NOTED`] of case `c`**, by two rounds of each set with a mark over the
    /// maps ([`Mode::marks`]): what lay there before the first launch that notes and after the last
    /// one, which maps stay after the step, the ends of its runs by the uploaded starts, and the
    /// addresses that its launches are given for each kind. After the last such launch the whole
    /// rule is asked of all maps.
    fn notes(&mut self, c: usize, rounds: &[[&Marked; 2]; 2]) -> R<Vec<Noted>> {
        let of = self.cases[c].name.clone();
        let fail = |what: &str| format!("{of}: the tensor maps by processor: {what}");
        let [(maps, maps_end), (loads, loads_end)] = self.cases[c].maps[..] else {
            return Err(fail("one of their buffers alone"));
        };
        let bytes = [to_usize(maps_end - maps), to_usize(loads_end - loads)];
        let ends = [0, 1].map(|x| {
            self.numbers(c, x, KEPT[0])?
                .get(1..=self.cases[c].units[x].len())
                .map(<[u32]>::to_vec)
        });
        let [Some(zero), Some(one)] = ends else {
            return Err(fail("no table of starts, or it ends too early"));
        };
        let (mut keys, mut values, mut outputs) =
            (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        let mut launches = 0;
        for call in self.calls(c)? {
            if let Some(x) = mapped(&call, [maps, loads])? {
                keys.insert(x.keys);
                values.insert(x.values);
                outputs.insert(x.outputs);
                launches += 1;
            }
        }
        let own = [vec![outputs], vec![keys, values]]
            .map(|o| o.into_iter().map(|a| a.into_iter().collect()).collect());
        let mut out = vec![];
        let mut from = 0;
        for ((((name, _), gpu), n), own) in NOTED.into_iter().zip([maps, loads]).zip(bytes).zip(own)
        {
            let here = from..from + n;
            from += n.next_multiple_of(256);
            let at = self
                .spot(c, gpu)
                .ok_or_else(|| fail("no storage of the record has them"))?;
            let (mut start, mut then, mut stays) =
                ([vec![], vec![]], [vec![], vec![]], [vec![], vec![]]);
            for (x, [one, two]) in rounds.iter().enumerate() {
                if one.start[here.clone()] != two.start[here.clone()] {
                    return Err(fail(&format!(
                        "{name}, set {x}: other bytes lie there before the first note in two rounds"
                    )));
                }
                start[x] = one.start[here.clone()].to_vec();
                then[x] = one.then[here.clone()].to_vec();
                let ends = [one, two].map(|r| &r.left.memory[at..at + n]);
                stays[x] = staying(ends).map_err(|why| fail(&format!("{name}, set {x}: {why}")))?;
            }
            out.push(Noted {
                name,
                gpu,
                at,
                start,
                then,
                stays,
                ends: [zero.clone(), one.clone()],
                own,
            });
        }
        for n in &out {
            let all = vec![true; n.start[0].len() / MAP];
            for (x, [_, two]) in rounds.iter().enumerate() {
                // The end of a run is not the length of its request, which has the rows of earlier
                // steps too.
                let lengths = self
                    .numbers(c, x, KEPT[1])
                    .ok_or("tensor maps: no table of lengths")?;
                n.maps(x, &all).planted(&lengths)?;
                let from = if n.name == NOTED[0].0 {
                    0
                } else {
                    bytes[0].next_multiple_of(256)
                };
                let then = [&n.then[x][..], &two.then[from..from + n.then[x].len()]];
                if let Some(b) = n.maps(x, &all).unlike(then) {
                    return Err(fail(&format!(
                        "{}, set {x}: behind the last launch that notes, map {}, byte {} is none of the launches'",
                        n.name,
                        b / MAP,
                        b % MAP
                    )));
                }
            }
            let of: Vec<usize> = n.own.iter().map(Vec::len).collect();
            let stay = [0, 1].map(|x| n.stays[x].iter().filter(|s| **s).count());
            say(&format!(
                "NOTED {} GPU {}: {} has maps for {} processors; {launches} launches give {of:?} addresses of each kind; runs' ends {:?} and {:?}; of {} maps {stay:?} are still there behind the step of each set, a later launch wrote over the others",
                self.cases[c].name,
                self.gpu,
                n.name,
                all.len() / n.own.len(),
                n.ends[0],
                n.ends[1],
                all.len()
            ));
        }
        Ok(out)
    }

    /// Where number `i` of [`Side::plants`] is here. None where this GPU has no such place.
    fn plant(&self, c: usize, x: usize, i: usize) -> Option<Planted> {
        self.planted(c, x)
            .into_iter()
            .find(|p| self.plants.get(i) == Some(&p.what))
    }

    /// Where what the round at place `k` left is not `want`, on `runs` and in the list `list`, and
    /// whether its words are other ones. The round has finished.
    fn unlike(
        &mut self,
        (x, k): (usize, usize),
        want: &Left,
        runs: &[Run],
        list: Option<List>,
    ) -> R<(Unlike, bool)> {
        let Self {
            b,
            snaps,
            downs,
            home,
            reordered,
            noted,
            ..
        } = self;
        let dev = b.probe_dev();
        let mut words = vec![0; want.host.len()];
        dev.read_host(&downs[k], 0, &mut words)
            .map_err(said("read"))?;
        let (reader, snap) = (Reader(dev), &snaps[k]);
        let mut found = home.unlike(&want.memory, runs, |at, to| reader.read(snap, at, to))?;
        if let Some(l) = list {
            let home = |at: usize, n: usize| -> R<Vec<u8>> {
                let mut b = vec![0; n];
                dev.read_host(&snaps[k], at, &mut b).map_err(said("read"))?;
                Ok(b)
            };
            let (list, owners, padded) = (
                home(l.at, l.bytes)?,
                home(l.owners.0, l.owners.1)?,
                home(l.padded, 4)?,
            );
            let got = Sorted {
                list: &list,
                owners: &owners,
                padded: &padded,
            };
            let plain = l.of(&want.memory);
            *reordered += usize::from(plain.list != got.list);
            let first = plain.unlike(&got)?.map(|(i, _)| l.at + 4 * i);
            found = found.and(Unlike {
                first,
                scratch: false,
            });
        }
        for n in noted.iter() {
            let mut got = vec![0; n.start[x].len()];
            dev.read_host(&snaps[k], n.at, &mut got)
                .map_err(said("read"))?;
            found = found.and(Unlike {
                first: n.unlike(x, [n.of(&want.memory), &got]),
                scratch: false,
            });
        }
        Ok((found, words != want.host))
    }

    /// Queues the copies between `at` on the GPU and the host's memory from `host` on, where each
    /// piece starts at the next multiple of 256. Neighbours go in one.
    fn carry(&mut self, at: &[(u64, usize)], host: u64, home: bool) -> R<()> {
        let begins: HashSet<u64> = self.dev().probe().allocs.iter().map(|a| a.0).collect();
        for (gpu, off, n) in joined(at, &begins) {
            let (gpu, host) = (RawAddr::Device(gpu), RawAddr::MappedHost(host + off));
            let (to, from) = if home { (host, gpu) } else { (gpu, host) };
            self.copy(to, from, n)?;
        }
        Ok(())
    }

    /// Random bytes in `at`.
    fn random(&mut self, at: &[(u64, usize)]) -> R<()> {
        let mut from = 0;
        for (to, n) in at {
            let mut done = 0;
            while done < *n {
                let one = (n - done).min(ROLL - from);
                self.copy(
                    RawAddr::Device(to + done as u64),
                    RawAddr::Device(self.random + from as u64),
                    one,
                )?;
                done += one;
                // The next piece gets other bytes.
                from = (from + one).next_multiple_of(256) % ROLL;
            }
        }
        Ok(())
    }

    /// What [`Side::random`] lays from here on: zeros, or the random bytes that it begins with.
    fn fill(&mut self, zeros: bool) -> R<()> {
        let mut bytes = vec![0u8; ROLL];
        if !zeros {
            noise(self.gpu, &mut bytes);
        }
        self.b
            .probe_dev()
            .write_host(&self.snaps[0], 0, &bytes)
            .map_err(said("write"))?;
        self.copy(
            RawAddr::Device(self.random),
            RawAddr::MappedHost(self.snaps[0].addr()),
            ROLL,
        )?;
        self.drain()
    }

    /// The tokens that the step of case `c` just brought home to place 0 of the queue, if this GPU
    /// brings them.
    fn brought(&mut self, c: usize, x: usize) -> R<Vec<u8>> {
        let n = self.cases[c].sets[x]
            .ops
            .iter()
            .map(|o| if let Op::Down(_, n) = o { *n } else { 0 })
            .sum();
        let mut host = vec![0; n];
        self.b
            .probe_dev()
            .read_host(&self.downs[0], 0, &mut host)
            .map_err(said("read"))?;
        Ok(host)
    }

    /// Where a round that did nothing and one that made the step of case `c` are alike in a piece
    /// that the step writes: the pages, with the step's rows there and the layers. `LOOK` alone
    /// asks.
    fn tell_unwritten(&self, c: usize, x: usize, odd: &Odd, how: &str) {
        let case = &self.cases[c];
        let kept = odd.counts.iter().filter(|r| {
            ["K", "V", "part"]
                .iter()
                .any(|k| r.0.starts_with(&format!("{k} of page")))
        });
        let got: BTreeSet<PagePiece> = kept.map(|r| self.kept.pages.piece_of(r.1)).collect();
        let of = |row: &(u64, u32)| {
            self.kept
                .pages
                .changed_by(*row, model::PAGE_BY_ROWS, case.passes.as_ref())
        };
        let pieces: BTreeSet<PagePiece> = case.written[x].iter().flat_map(of).collect();
        let (lacks, more) = unlike_pieces(&pieces, &got);
        let mut by_page: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        pieces
            .difference(&got)
            .for_each(|p| by_page.entry(p.1).or_default().push(p.0));
        say(&format!(
            "LOOK {} set {x} GPU {}: {how}: {lacks} of {} places stay as they were, {more} others change; in {} pages of {}",
            case.name, self.gpu, pieces.len(), by_page.len(), case.pages[x].len()
        ));
        for (page, layers) in by_page {
            let rows: Vec<u32> = case.written[x]
                .iter()
                .filter(|r| r.0 == page)
                .map(|r| r.1)
                .collect();
            let place = case.pages[x].iter().position(|p| *p == page);
            let (first, last) = (rows.iter().min(), rows.iter().max());
            say(&format!("  UNWRITTEN page {page}, place {place:?} of the set's pages: rows {first:?} to {last:?} there, layers {layers:?}"));
        }
    }

    /// One thing that the step asks for, asked for again.
    fn ask(&mut self, op: &Op, slot: Option<&HostSlot>, k: usize, m: &Mode) -> R<()> {
        match op {
            Op::Up(d, b) => {
                let from = slot.ok_or("no upload slot")?.addr();
                self.copy(RawAddr::Device(*d), RawAddr::MappedHost(from), b.len())?;
            }
            Op::Down(s, n) => {
                let to = self.downs[k].addr();
                self.copy(RawAddr::MappedHost(to), RawAddr::Device(*s), *n)?;
            }
            Op::Copy(d, s, n) => self.copy(RawAddr::Device(*d), RawAddr::Device(*s), *n)?,
            Op::Calls(c) => {
                return Err(format!(
                    "{} launches outside a graph: no round has them",
                    c.len()
                ))
            }
            Op::Replay(g) => {
                for _ in 0..1 + usize::from(m.twice) {
                    self.dev().replay(*g, false).map_err(said("replay"))?;
                }
            }
        }
        if m.waits {
            self.drain()?;
        }
        Ok(())
    }

    /// The bytes that set `x`'s step of case `c` uploads at `lo`, up to `hi`.
    fn uploaded(&self, c: usize, x: usize, lo: u64, hi: u64) -> Option<&[u8]> {
        self.cases[c].sets[x].uploaded(lo, hi)
    }

    /// Whether the two sets of case `c` upload another table `name`.
    fn apart(&self, c: usize, name: &str) -> bool {
        let mut of = self.cases[c].tables.iter().filter(|t| is_table(&t.0, name));
        of.any(|t| self.uploaded(c, 0, t.1, t.2) != self.uploaded(c, 1, t.1, t.2))
    }

    /// Whether set 0's words in the table `name` of [`crate::units::ON_THE_WAY`] would send a state
    /// of set 1's step elsewhere or make it another one: a word by which a request that leaves a
    /// state on its way is asked for is another. What the table says of the others no kernel goes
    /// by. The list has a unit of set 0 where set 1 has its own, so there each such request shows
    /// it.
    fn way_apart(&self, c: usize, name: &str) -> bool {
        let words = |x: usize| self.numbers(c, x, name).unwrap_or_default();
        let ([zero, one], keeps) = ([0, 1].map(words), &self.cases[c].units[1]);
        let of = |what: &str| {
            name.strip_prefix("Shared(\"")
                .is_some_and(|n| n.starts_with(what))
        };
        let by = |r: usize| if of("cut.") { r + 1 } else { r };
        (0..keeps.len())
            .filter(|r| keeps[*r].keeps.is_some())
            .any(|r| of("entry.") || zero.get(by(r)) != one.get(by(r)))
    }

    /// Whether a launch of case `c`'s graph is given an address in the table `name`. A product of a
    /// library is given none: it reads rows and weights.
    fn is_given(&mut self, c: usize, name: &str) -> R<bool> {
        let of = self.cases[c].tables.iter().filter(|t| is_table(&t.0, name));
        let at: Vec<(u64, u64)> = of.map(|t| (t.1, t.2)).collect();
        let reads =
            |s: &Slot| matches!(s, Slot::Ptr(p) if at.iter().any(|(lo, hi)| lo <= p && p < hi));
        Ok(self
            .calls(c)?
            .iter()
            .any(|x| matches!(x, ProbeCall::Kernel(_, slots, _) if slots.iter().any(reads))))
    }

    /// The host writes the upload slots of case `c`'s step for set `x`, at place `k` of the queue,
    /// before anything is asked, as the server does.
    fn staged(&mut self, c: usize, x: usize, k: usize, m: &Mode) -> R<()> {
        let mut all = vec![];
        for o in &self.cases[c].sets[x].ops {
            let Op::Up(d, b) = o else { continue };
            let mut b = b.clone();
            let rank = self.gpu;
            let one_start = !self.cases[c]
                .tables
                .iter()
                .any(|t| is_table(&t.0, KEPT_1[0]));
            let kept = |name: &str| {
                let of_1 = KEPT_1.contains(&name) || (one_start && name == KEPT[0]);
                let pairs = [(BOTH, KEPT), (BOTH_BROUGHT, KEPT_BROUGHT)];
                let first = |n: &str| {
                    pairs
                        .iter()
                        .any(|(both, kept)| n == *both && kept.contains(&name))
                };
                let both = |n: &str| first(n) || (n == BOTH_1 && of_1);
                let is = |n: &str| is_table(name, n) || both(n);
                m.stale
                    .is_some_and(|(n, on)| is(n) && on.is_none_or(|g| g == rank))
            };
            for (_, lo, hi) in self.cases[c].tables.iter().filter(|t| kept(&t.0)) {
                if *d <= *lo && *hi <= d + b.len() as u64 {
                    let other = self
                        .uploaded(c, 1 - x, *lo, *hi)
                        .ok_or("the other set uploads no such table")?;
                    b[to_usize(lo - d)..to_usize(hi - d)].copy_from_slice(other);
                }
            }
            let tables = &self.cases[c].sets;
            if let Some(other) = m
                .others_pages
                .filter(|s| tables[x].table.get(*s).is_some_and(|t| t.0 == *d))
            {
                b.clone_from(
                    &tables[1 - x]
                        .table
                        .get(other)
                        .ok_or("the other set has no such block table")?
                        .1,
                );
            }
            all.push(b);
        }
        let dev = self.b.probe_dev();
        for (slot, b) in self.ups[k][c].iter().zip(&all) {
            dev.write_host(slot, 0, b).map_err(said("write a slot"))?;
        }
        Ok(())
    }

    /// The bytes of case `c`'s buffers of [`NOTED`] as they are now, into the snapshot `k`.
    fn maps_home(&mut self, c: usize, k: usize) -> R<()> {
        let at: Vec<(u64, usize)> = self.cases[c]
            .maps
            .iter()
            .map(|m| (m.0, to_usize(m.1 - m.0)))
            .collect();
        self.drain()?;
        self.carry(&at, self.snaps[k].addr(), true)?;
        self.drain()
    }

    /// `mark` in each of their bytes.
    fn marked(&mut self, c: usize, mark: u8) -> R<()> {
        for (lo, hi) in self.cases[c].maps.clone() {
            let bytes = vec![mark; to_usize(hi - lo)];
            self.b
                .probe_dev()
                .write_host(&self.snaps[MARK], 0, &bytes)
                .map_err(said("write"))?;
            self.copy(
                RawAddr::Device(lo),
                RawAddr::MappedHost(self.snaps[MARK].addr()),
                bytes.len(),
            )?;
            self.drain()?;
        }
        Ok(())
    }

    /// Goes on with the step from its `i`-th thing, `calls` still to be made first, the next one
    /// last. Stops before its half of a collective, and says whether it stands there.
    fn go_on(
        &mut self,
        c: usize,
        x: usize,
        k: usize,
        i: &mut usize,
        calls: &mut Vec<ProbeCall>,
        m: &Mode,
    ) -> R<bool> {
        loop {
            while let Some(call) = calls.pop_if(|c| !matches!(c, ProbeCall::Coll(_))) {
                let dev = self.b.probe_dev();
                let note = m.marks.filter(|_| is_note(dev, &call));
                let left = if note.is_some() {
                    calls.iter().filter(|c| is_note(dev, c)).count()
                } else {
                    0
                };
                if note.is_some() && left + 1 == self.note_launches {
                    self.maps_home(c, BEFORE)?;
                }
                self.b.probe_call(&call)?;
                if m.waits {
                    self.drain()?;
                }
                if let Some(n) = note.filter(|_| left == 0) {
                    self.maps_home(c, AFTER)?;
                    self.marked(c, MARKS[n])?;
                }
            }
            if !calls.is_empty() {
                return Ok(true);
            }
            if *i == self.cases[c].sets[x].ops.len() {
                return Ok(false);
            }
            *calls = self.nth(c, x, k, *i, m)?;
            calls.reverse();
            *i += 1;
        }
    }

    /// Asks for the step's `i`-th thing. Gives the calls of a graph that is to go out launch by
    /// launch, for the caller to make.
    fn nth(&mut self, c: usize, x: usize, k: usize, i: usize, m: &Mode) -> R<Vec<ProbeCall>> {
        let ops = std::mem::take(&mut self.cases[c].sets[x].ops);
        let slots = std::mem::take(&mut self.ups[k][c]);
        let done = self.nth_of(&ops, &slots, k, i, m);
        self.cases[c].sets[x].ops = ops;
        self.ups[k][c] = slots;
        done
    }

    fn nth_of(
        &mut self,
        ops: &[Op],
        slots: &[HostSlot],
        k: usize,
        i: usize,
        m: &Mode,
    ) -> R<Vec<ProbeCall>> {
        let Some(op) = ops.get(i) else {
            return Ok(vec![]);
        };
        if let Op::Replay(g) = op {
            if m.single {
                return self
                    .dev()
                    .probe()
                    .graphs
                    .get(g)
                    .cloned()
                    .ok_or("a graph without calls".into());
            }
            let nth = ops[..i]
                .iter()
                .filter(|o| matches!(o, Op::Replay(_)))
                .count();
            if let Some(at) = m.other.filter(|o| o.nth == nth).map(|o| o.at) {
                let g = *self
                    .recorded
                    .get(at)
                    .ok_or("no graph was recorded for that fault")?;
                return self.ask(&Op::Replay(g), None, k, m).map(|()| vec![]);
            }
        }
        let n = ops[..i].iter().filter(|o| matches!(o, Op::Up(..))).count();
        self.ask(op, slots.get(n), k, m).map(|()| vec![])
    }

    /// Queues the memory as before set `x`'s step.
    fn filled(&mut self, c: usize, x: usize, m: &Mode) -> R<()> {
        let own = self.cases[c].own.clone();
        self.random(&own)?;
        let (mine, host) = (self.starts(c, x), self.images[x].addr());
        self.carry(&mine, host, false)?;
        if m.waits {
            self.drain()?;
        }
        Ok(())
    }

    /// Queues the way home of what the step left, to place `k`, and its event.
    fn copied(&mut self, c: usize, x: usize, k: usize, m: &Mode) -> R<Ticket> {
        let planted = m.plant.and_then(|i| Some((i, self.plant(c, x, i)?)));
        if let Some((i, p)) = planted.as_ref().filter(|(_, p)| p.moves.is_empty()) {
            // The source is no multiple of 8, so no place was filled from it.
            let to =
                p.at.map_or(RawAddr::MappedHost(self.downs[k].addr()), |at| {
                    RawAddr::Device(at.0)
                });
            self.copy(
                to,
                RawAddr::Device(self.random + 4100 + 8 * *i as u64),
                PLANTED,
            )?;
        }
        if m.reads_notes {
            // The last piece is of a page or a state: no map lies there.
            let to = self
                .laid(c, x, false)
                .last()
                .ok_or("a step that leaves nothing")?
                .gpu;
            self.copy(
                RawAddr::Device(to),
                RawAddr::MappedHost(self.snaps[MARK].addr()),
                PLANTED,
            )?;
        }
        if m.over && k.is_multiple_of(2) {
            // The next round's start lies there before it goes.
            self.filled(c, 1 - x, m)?;
        }
        let (left, host) = (self.regions(c, x), self.snaps[k].addr());
        self.carry(&left, host, true)?;
        // An entry moves on its way home: the list on the GPU stays as the kernels left it.
        for (p, (from, to)) in planted
            .iter()
            .flat_map(|(_, p)| p.moves.iter().map(move |m| (p, m)))
        {
            let Some((gpu, at)) = p.at else { continue };
            let to = RawAddr::MappedHost(host + (at + 4 * to) as u64);
            self.copy(to, RawAddr::Device(gpu + 4 * *from as u64), 4)?;
        }
        self.dev().probe_event(0).map_err(said("event"))
    }

    /// **Whether the block table of every store is as the session had it when it took set `x`'s
    /// step of case `c`**: the kernels read the requests' pages by it. The step brings it whole, as
    /// its first thing ([`BlockOrigin::with_table`]).
    fn table_held(&mut self, c: usize, x: usize) -> R<bool> {
        let tables = self.cases[c].sets[x].table.clone();
        if tables.len() != self.kept.pages.0.len() {
            return Err(format!(
                "a step with {} block tables, and {} stores",
                tables.len(),
                self.kept.pages.0.len()
            ));
        }
        let mut held = true;
        for (at, want) in tables {
            let mut got = vec![0; want.len()];
            let slot = self.snaps[0].addr();
            self.copy(RawAddr::MappedHost(slot), RawAddr::Device(at), got.len())?;
            self.drain()?;
            self.b
                .probe_dev()
                .read_host(&self.snaps[0], 0, &mut got)
                .map_err(said("read"))?;
            held &= got == want;
        }
        Ok(held)
    }

    /// What the round at place `k` left. It has finished.
    fn left(&mut self, c: usize, x: usize, k: usize) -> R<Left> {
        let n = self
            .regions(c, x)
            .iter()
            .map(|r| r.1.next_multiple_of(256))
            .sum();
        let words = self.cases[c].sets[x]
            .ops
            .iter()
            .map(|o| if let Op::Down(_, n) = o { *n } else { 0 })
            .sum();
        let mut host = vec![0; words];
        let (reader, snap) = (Reader(self.b.probe_dev()), &self.snaps[k]);
        let memory = self.home.whole(n, |at, to| reader.read(snap, at, to))?;
        reader.read(&self.downs[k], 0, &mut host)?;
        Ok(Left { memory, host })
    }

    /// Where round `got` of case `c` and set `x` is not `want`.
    fn differ(&self, c: usize, x: usize, want: &Left, got: &Left) -> R<Odd> {
        let mut out = Odd {
            host: want.host != got.host,
            ..Odd::default()
        };
        // What lies there, its first byte on the GPU, whether it counts, and where it lies in what
        // a round left.
        let (mut named, mut runs, mut from) = (vec![], vec![], 0);
        for (at, n) in self.regions(c, x) {
            let end = at + n as u64;
            let mut lies = |name: String, lo: u64, hi: u64, counts: bool| {
                named.push((name, lo, counts));
                runs.push((from + to_usize(lo - at), to_usize(hi - lo)));
            };
            if self.cases[c].own.contains(&(at, n)) {
                for p in self.cases[c]
                    .parts
                    .iter()
                    .filter(|p| p.lo >= at && p.hi <= end)
                {
                    self.cut(x, p)
                        .into_iter()
                        .for_each(|(lo, hi, counts)| lies(p.name.clone(), lo, hi, counts));
                }
            } else if let Some((region, unit)) = self.kept.state_at(at) {
                lies(
                    format!("state of unit {unit}, region {region}"),
                    at,
                    end,
                    true,
                );
            } else {
                // A piece at a time: K, then V, or a layer's whole part.
                let mut lo = at;
                while lo < end {
                    let ((layer, page, ..), (kind, n)) =
                        (self.kept.pages.of(lo), self.kept.pages.piece_at(lo));
                    let hi = lo + n;
                    lies(
                        format!("{kind} of page {page}, layer {layer}"),
                        lo,
                        hi,
                        true,
                    );
                    lo = hi;
                }
            }
            from += n.next_multiple_of(256);
        }
        let told = self.home.told([&want.memory, &got.memory], &runs)?;
        if told.iter().all(|(unlike, _)| *unlike == 0) {
            return Ok(out);
        }
        for (((name, lo, counts), (at, _)), (unlike, first)) in
            named.into_iter().zip(&runs).zip(told)
        {
            if let (true, Some(i)) = (counts, first) {
                let bytes = (want.memory[at + i], got.memory[at + i]);
                out.counts.push((name, lo + i as u64, unlike, bytes));
            } else {
                out.scratch += unlike;
            }
        }
        // A case whose list does not lie whole was refused before its first round.
        if let Ok(Some(l)) = self.list(c) {
            let (want_list, got_list) = (l.of(&want.memory), l.of(&got.memory));
            match want_list.unlike(&got_list) {
                Ok(None) => {}
                Ok(Some((i, n))) => {
                    // The entries at that place once each owner's stand in order, whole: their
                    // first bytes alone may be the same.
                    let entry =
                        |s: &Sorted<'_>| s.by_owner().ok().and_then(|all| all.get(i).copied());
                    let (w, g) = (entry(&want_list), entry(&got_list));
                    let name = format!(
                        "the sorted list by owner, place {i}: entry {w:?} alone, {g:?} here"
                    );
                    let at = l.at + 4 * i;
                    out.counts.push((
                        name,
                        l.gpu + 4 * i as u64,
                        4 * n,
                        (want.memory[at], got.memory[at]),
                    ));
                }
                Err(e) => out.counts.push((e, l.gpu, 0, (0, 0))),
            }
        }
        for n in &self.noted {
            if let Some(i) = n.unlike(x, [n.of(&want.memory), n.of(&got.memory)]) {
                let (map, byte) = ((i - n.at) / 128, (i - n.at) % 128);
                let name = format!("the tensor maps in {}, map {map}, byte {byte}", n.name);
                out.counts.push((
                    name,
                    n.gpu + (i - n.at) as u64,
                    1,
                    (want.memory[i], got.memory[i]),
                ));
            }
        }
        Ok(out)
    }

    /// Where two rounds of set `x` with another mark over the tensor maps are unlike, but for the
    /// maps that stay: those hold the marks.
    fn over_marks(&self, c: usize, x: usize, rounds: [&Left; 2]) -> R<Odd> {
        let [one, two] = rounds.map(|r| {
            let mut left = r.clone();
            for n in &self.noted {
                for (i, was) in n.start[x]
                    .chunks(MAP)
                    .enumerate()
                    .filter(|(i, _)| n.stays[x][*i])
                {
                    left.memory[n.at + i * MAP..][..MAP].copy_from_slice(was);
                }
            }
            left
        });
        self.differ(c, x, &one, &two)
    }

    /// What unit 0 of the store of states held in the round that left `left`: its first region's
    /// first 8 bytes, and how many bytes of all regions are not 0.
    fn nobody(&self, c: usize, x: usize, left: &Left) -> String {
        let (mut from, mut first, mut some) = (0, None, 0);
        for (at, n) in self.regions(c, x) {
            if matches!(self.kept.state_at(at), Some((_, 0))) {
                let b = &left.memory[from..from + n];
                first.get_or_insert_with(|| {
                    b.iter()
                        .take(8)
                        .map(|b| format!("{b:02x}"))
                        .collect::<String>()
                });
                some += b.iter().filter(|b| **b != 0).count();
            }
            from += n.next_multiple_of(256);
        }
        format!(
            "{} .. ({some} bytes that are not 0)",
            first.unwrap_or_default()
        )
    }

    fn tell(&self, c: usize, x: usize, odd: &Odd, what: &str) {
        let name = &self.cases[c].name;
        let (runs, gpu) = (odd.counts.len(), self.gpu);
        say(&format!(
            "ODD {name} set {x} GPU {gpu}: {what}: {runs} runs differ; words on the host {}",
            !odd.host
        ));
        for (name, at, n, (want, got)) in odd.counts.iter().take(8) {
            say(&format!(
                "  {name}: {n} bytes, the first at {at:#x}: {want:#04x} alone, {got:#04x} here"
            ));
        }
    }

    /// The calls of each of case `c`'s graphs, in their order. Most plans have one graph on a GPU.
    /// A plan that reads its words home before its last launches has one before that and one behind
    /// it.
    fn pieces(&mut self, c: usize) -> R<Vec<Vec<ProbeCall>>> {
        let [zero, one] = [0, 1].map(|x: usize| {
            let of = self.cases[c].sets[x].ops.iter();
            of.filter_map(|o| {
                if let Op::Replay(g) = o {
                    Some(*g)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
        });
        if zero.is_empty() || zero != one {
            return Err(format!(
                "the two sets' steps launch {} and {} graphs, not the same ones",
                zero.len(),
                one.len()
            ));
        }
        let graphs = &self.dev().probe().graphs;
        zero.iter()
            .map(|g| graphs.get(g).cloned().ok_or("a graph without calls".into()))
            .collect()
    }

    /// The calls of all of case `c`'s graphs, one graph behind the other.
    fn calls(&mut self, c: usize) -> R<Vec<ProbeCall>> {
        Ok(self.pieces(c)?.concat())
    }

    /// The graph that has call `i`, captured as the plan's was, from `calls`: [`Side::calls`] with
    /// a fault inside that graph, which may have made it a call longer or shorter.
    fn capture_changed(&mut self, c: usize, i: usize, calls: &[ProbeCall]) -> R<Changed> {
        let each: Vec<usize> = self.pieces(c)?.iter().map(Vec::len).collect();
        let (nth, of) = changed_graph(&each, i, calls.len()).ok_or("a graph of no calls")?;
        Ok((nth, self.b.probe_capture(&calls[of])?))
    }

    /// Case `c`'s graph with one pointer of one kernel moved by a row, captured as the plan's was:
    /// the `nth` that can be moved, from the graph's middle on and then from its start. `None`:
    /// there are not so many.
    fn moved(&mut self, c: usize, nth: usize) -> R<Option<Changed>> {
        let mut calls = self.calls(c)?;
        let counts: Vec<(u64, u64)> = self.cases[c]
            .parts
            .iter()
            .filter(|p| p.counts)
            .map(|p| (p.lo, p.hi))
            .collect();
        let (own, tables) = (self.cases[c].own.clone(), self.cases[c].tables.clone());
        // The first byte of a buffer that counts, with room for the move in the storage around it.
        // Not a table that the step uploads: a kernel would take other words of it for the numbers
        // of its rows, and might reach outside of all its buffers.
        let is_table = |p: u64| tables.iter().any(|(_, lo, hi)| p >= *lo && p < *hi);
        let counted = |p: u64| counts.iter().any(|(lo, hi)| p >= *lo && p < *hi);
        let by = |p: u64| {
            let room = own
                .iter()
                .filter(|(at, n)| p >= *at && p < at + *n as u64)
                .map(|(at, n)| at + *n as u64 - p);
            moved_by(room.max().unwrap_or(0), ROW)
        };
        // Of a kernel that leaves 16-bit floats alone, and what it reads: storage that a call
        // before it named. A result that is moved lands its last row behind its own storage, where
        // a kernel's list of work may stand, and with a list of nonsense a kernel may never end, as
        // a rounding to 8 bits of DeepSeek-V4 can on four H100s. First those of a buffer that
        // counts and with room for a whole row; then with room for less of one; then of a buffer
        // that another such kernel made, which holds floats and no list.
        let makers = self.makes_floats(c, &calls);
        let taken = &self.cases[c].taken;
        let made = |p: u64| {
            makers
                .iter()
                .any(|j| taken[*j].iter().any(|t| t.0 <= p && p < t.1))
        };
        let mut places = vec![];
        let (mut read, mut roomy) = (0, 0);
        for i in &makers {
            let ProbeCall::Kernel(_, slots, ..) = &calls[*i] else {
                continue;
            };
            for (k, slot) in slots.iter().enumerate() {
                let Slot::Ptr(p) = slot else { continue };
                if is_table(*p) || taken[*i].iter().any(|t| t.0 <= *p && *p < t.1) {
                    continue;
                }
                read += 1;
                let Some(by) = by(*p) else { continue };
                roomy += 1;
                match (counted(*p), made(*p)) {
                    (true, _) => places.push((by != ROW, *i, k, by)),
                    (false, true) => places.push((true, *i, k, by)),
                    (false, false) => {}
                }
            }
        }
        // `false` first; the order of the launches stays.
        places.sort_by_key(|p| p.0);
        let Some((_, i, k, by)) = places.get(nth).copied() else {
            say(&format!(
                "NO PLACE {nth} on GPU {}: {} launches make floats, they read {read} pointers that are no table's, {roomy} with room, {} of floats that count or that such a launch made",
                self.gpu,
                makers.len(),
                places.len()
            ));
            return Ok(None);
        };
        let ProbeCall::Kernel(id, slots, ..) = &mut calls[i] else {
            return Err("no kernel to move a pointer of".into());
        };
        let Slot::Ptr(p) = &mut slots[k] else {
            return Err("no pointer to move".into());
        };
        let was = *p;
        *p = was + by;
        let (name, gpu) = (self.b.probe_dev().probe_name(*id), self.gpu);
        say(&format!(
            "moved: GPU {gpu}, launch {i} ({name}), the pointer {was:#x}, by {by} bytes"
        ));
        self.capture_changed(c, i, &calls).map(Some)
    }

    /// The kernels of case `c`'s graph that write 16-bit floats alone into storage that nobody
    /// named before, from the middle on and then from the start: such a place can be left as it
    /// was, and whoever reads it takes other numbers and no other places.
    fn makes_floats(&self, c: usize, calls: &[ProbeCall]) -> Vec<usize> {
        let case = &self.cases[c];
        let half = calls.len() / 2;
        let is = |i: &usize| {
            matches!(calls[*i], ProbeCall::Kernel(..))
                && case.floats.get(*i) == Some(&true)
                && case.taken.get(*i).is_some_and(|t| !t.is_empty())
        };
        (half..calls.len()).chain(0..half).filter(is).collect()
    }

    /// Case `c`'s graph without one launch: the `nth` of [`Side::makes_floats`]. `None`: there are
    /// not so many.
    fn without(&mut self, c: usize, nth: usize) -> R<Option<Changed>> {
        let mut calls = self.calls(c)?;
        let Some(i) = self.makes_floats(c, &calls).get(nth).copied() else {
            return Ok(None);
        };
        let left = calls.remove(i);
        let gpu = self.gpu;
        let name = self.name_of(&left);
        say(&format!("left out: GPU {gpu}, launch {i} ({name})"));
        self.capture_changed(c, i, &calls).map(Some)
    }

    /// Case `c`'s graph with two launches changed for one another: the `nth` of
    /// [`Side::makes_floats`] that the next launch, a kernel, is given the result of. `None`: there
    /// are not so many.
    fn swapped(&mut self, c: usize, nth: usize) -> R<Option<Changed>> {
        let mut calls = self.calls(c)?;
        // Two launches of one graph: a fault stays inside the graph that it is made in.
        let mut ends = vec![];
        for piece in self.pieces(c)? {
            ends.push(ends.last().unwrap_or(&0) + piece.len());
        }
        let reads = |i: &usize| {
            let Some(ProbeCall::Kernel(_, slots, ..)) =
                calls.get(i + 1).filter(|_| !ends.contains(&(i + 1)))
            else {
                return false;
            };
            let made = &self.cases[c].taken[*i];
            slots
                .iter()
                .any(|s| matches!(s, Slot::Ptr(p) if made.iter().any(|t| t.0 <= *p && *p < t.1)))
        };
        let Some(i) = self
            .makes_floats(c, &calls)
            .into_iter()
            .filter(reads)
            .nth(nth)
        else {
            return Ok(None);
        };
        calls.swap(i, i + 1);
        let (gpu, names) = (self.gpu, [i + 1, i].map(|k| self.name_of(&calls[k])));
        say(&format!(
            "changed for one another: GPU {gpu}, launches {i} ({}) and {} ({})",
            names[0],
            i + 1,
            names[1]
        ));
        self.capture_changed(c, i, &calls).map(Some)
    }

    /// The name of the kernel that `call` launches.
    fn name_of(&mut self, call: &ProbeCall) -> String {
        match call {
            ProbeCall::Kernel(id, ..) => self.b.probe_dev().probe_name(*id),
            _ => "no kernel".into(),
        }
    }

    /// Case `c`'s graph with the write of K and V of its middle layer made once more after the
    /// first call that writes over the rows that the write reads: what an overlap of the two would
    /// leave in the pool. That call is the first to name a buffer in whose storage such a row
    /// starts. A plan gives storage to another buffer only once nobody reads the old one any more,
    /// so the first call to name the new one fills it.
    fn again(&mut self, c: usize) -> R<Changed> {
        let mut calls = self.calls(c)?;
        // By the kernel's name; where a store has other kinds of rows too, those launches that
        // write a row of each token by the plan: another writes nothing in most steps.
        let (alike, each_word) = (self.kept.pages.alike(), self.each_word());
        let dev = self.b.probe_dev();
        let stores = |x: &ProbeCall| matches!(x, ProbeCall::Kernel(id, ..) if writes_kv(&dev.probe_name(*id)));
        let is_write = |i: &usize| match alike {
            true => stores(&calls[*i]),
            false => {
                matches!(calls[*i], ProbeCall::Kernel(..))
                    && self.cases[c]
                        .writes
                        .get(*i)
                        .is_some_and(|w| w.iter().any(|l| each_word.contains(l)))
            }
        };
        let writes: Vec<usize> = (0..calls.len()).filter(is_write).collect();
        let behind = |w: usize| {
            let ProbeCall::Kernel(_, slots, _) = &calls[w] else {
                return None;
            };
            let reads: Vec<u64> = slots
                .iter()
                .filter_map(|s| if let Slot::Ptr(p) = s { Some(*p) } else { None })
                .collect();
            let over = |t: &(u64, u64)| reads.iter().any(|p| t.0 <= *p && *p < t.1);
            let at = (w + 1..calls.len()).find(|i| {
                self.cases[c]
                    .taken
                    .get(*i)
                    .is_some_and(|t| t.iter().any(over))
            });
            at.map(|at| (w, at))
        };
        // The one in the middle, or the next one whose rows somebody writes over.
        let (before, from) = writes.split_at(writes.len() / 2);
        let found = from.iter().chain(before).find_map(|w| behind(*w));
        let (w, behind) =
            found.ok_or("no call writes over the rows that a write of K and V reads")?;
        calls.insert(behind + 1, calls[w].clone());
        say(&format!(
            "again: GPU {}, launch {w} once more behind launch {behind}",
            self.gpu
        ));
        self.capture_changed(c, behind, &calls)
    }

    /// The layers that keep a row of each token.
    fn each_word(&self) -> BTreeSet<usize> {
        let of = self
            .kept
            .pages
            .0
            .iter()
            .flat_map(|p| p.layers.iter().zip(&p.blocks));
        of.filter(|(_, block)| **block == 1)
            .map(|(l, _)| *l)
            .collect()
    }

    /// In which layers set 1's step of case `c` changes a page of store `p`, and in which of them
    /// the page `page`, by its number there.
    fn changes(&self, c: usize, p: &Pages, page: Option<u64>) -> BTreeSet<usize> {
        let rows = self.cases[c].written[1]
            .iter()
            .filter(|r| (p.first..p.first + p.count).contains(&r.0));
        let rows = rows.filter(|r| page.is_none_or(|page| r.0 == p.first + page));
        let of = self.cases[c].passes.as_ref();
        rows.flat_map(|r| self.kept.pages.changed_by(*r, model::PAGE_BY_ROWS, of))
            .map(|x| x.0)
            .collect()
    }

    /// How far a pointer has to move, in units, so that it leads each of `used` to one of `count`
    /// that none of them is: up, or else down.
    fn apart_by(used: &[u64], count: u64) -> R<i64> {
        let free = |k: &i64| {
            used.iter().all(|u| {
                u.checked_add_signed(*k)
                    .is_some_and(|to| to < count && !used.contains(&to))
            })
        };
        let most = i64::try_from(count).map_err(said("a store"))?;
        (1..most)
            .flat_map(|k| [k, -k])
            .find(free)
            .ok_or("no place that no request of the step has".into())
    }

    /// Whether [`Side::astray`] has pages and states that no request of case `c` has.
    fn others(&self, c: usize) -> bool {
        let (case, recurrent_states) = (&self.cases[c], self.kept.recurrent_states.first());
        // In each store the step changes a page of some layer, or a write of it that is led away
        // writes nothing.
        let led = |p: &Pages| {
            let holds = !p.written().is_empty();
            !holds
                || Self::apart_by(&p.own(&case.pages[1]), p.count).is_ok()
                    && !self.changes(c, p, None).is_empty()
        };
        self.kept.pages.0.iter().all(led)
            && recurrent_states
                .is_none_or(|s| Self::apart_by(&touched(&case.units[1]), s.units).is_ok())
    }

    /// Random bytes in the pages and the states that a wrong write of case `c`'s step for set 1 may
    /// reach: those of set 0's requests, and with `led` those that [`Side::astray`] leads to. All
    /// prompts begin with the same token, so set 0's rounds may have left there what the wrong
    /// write brings, and it would change nothing. No later round needs what lay there:
    /// [`Rig::before`] makes the pages and the states of each case anew.
    fn unlike_any(&mut self, c: usize, led: bool) -> R<()> {
        let case = &self.cases[c];
        let (mut pages, mut units) = (case.pages[0].clone(), touched(&case.units[0]));
        if led {
            let to = |used: &[u64], count| Self::apart_by(used, count).map(|k| led_to(used, k));
            for p in &self.kept.pages.0 {
                pages.extend(
                    to(&p.own(&case.pages[1]), p.count)?
                        .into_iter()
                        .map(|page| p.first + page),
                );
            }
            if let Some(s) = self.kept.recurrent_states.first() {
                units.extend(to(&touched(&case.units[1]), s.units)?);
            }
        }
        pages.retain(|p| !case.pages[1].contains(p));
        let own = touched(&case.units[1]);
        units.retain(|u| !own.contains(u));
        let all = self.kept.pieces(&pages, &units);
        self.random(&all)
    }

    /// The bytes on the GPU from `at` on.
    fn peek(&mut self, at: u64, bytes: u64) -> R<Vec<u8>> {
        let mut out = vec![0; to_usize(bytes)];
        let slot = self.snaps[0].addr();
        self.copy(RawAddr::MappedHost(slot), RawAddr::Device(at), out.len())?;
        self.drain()?;
        self.b
            .probe_dev()
            .read_host(&self.snaps[0], 0, &mut out)
            .map_err(said("read"))?;
        Ok(out)
    }

    /// For each layer of each store of pages, where the last page of set 1's last request lies, if
    /// the step changes it there, and where [`Side::astray`] leads that write, with their bytes in
    /// number.
    fn led(&self, c: usize) -> R<Vec<(u64, u64, u64)>> {
        let mut out = vec![];
        for p in &self.kept.pages.0 {
            let own = p.own(&self.cases[c].pages[1]);
            let k = Self::apart_by(&own, p.count)?;
            let last = *own.last().ok_or("a step without pages")?;
            let to = last
                .checked_add_signed(k)
                .ok_or("a page before the first")?;
            let changes = self.changes(c, p, Some(last));
            let of = |(l, at): (usize, &u64)| {
                (at + last * p.stride(l), at + to * p.stride(l), p.part[l])
            };
            out.extend(
                p.at.iter()
                    .enumerate()
                    .filter(|(l, _)| changes.contains(&p.layers[*l]))
                    .map(of),
            );
        }
        Ok(out)
    }

    /// The pointers that the launches of case `c` are given.
    fn pointers(&mut self, c: usize) -> R<BTreeSet<u64>> {
        let calls = self.calls(c)?;
        let slots = calls.iter().filter_map(|x| {
            if let ProbeCall::Kernel(_, slots, ..) = x {
                Some(slots)
            } else {
                None
            }
        });
        Ok(slots
            .flatten()
            .filter_map(|s| if let Slot::Ptr(p) = s { Some(*p) } else { None })
            .collect())
    }

    /// **Each region of the store of states is given to a launch of case `c`**, or the step could
    /// not change a state there: asked with no kernel run, and once more without the pointers into
    /// the first region, where that one has to be missed. For steps of the model that keeps the
    /// states: the passes of a drafter have none of their own, so there no launch is given one, and
    /// a pointer into the first region has to be seen.
    fn regions_given(&mut self, c: usize) -> R<()> {
        let all = self.pointers(c)?;
        let ends = |r: &States| r.at..r.at + r.units * r.bytes;
        let lacks = |all: &BTreeSet<u64>| {
            self.kept
                .recurrent_states
                .iter()
                .position(|r| all.range(ends(r)).next().is_none())
        };
        if self.cases[c].passes.is_some() {
            let states = &self.kept.recurrent_states;
            let given = |all: &BTreeSet<u64>| {
                states
                    .iter()
                    .position(|r| all.range(ends(r)).next().is_some())
            };
            if let Some(i) = given(&all) {
                let name = &self.cases[c].name;
                return Err(format!(
                    "{name} GPU {}: a launch of a drafter's passes is given region {i} of the states",
                    self.gpu
                ));
            }
            let planted = states
                .first()
                .map(|r| all.iter().copied().chain([r.at + r.bytes]).collect());
            if planted.is_some_and(|all| given(&all) != Some(0)) {
                return Err(
                    "planted: a region of the states that a drafter's pass is given was not seen"
                        .into(),
                );
            }
            return Ok(());
        }
        if let Some(i) = lacks(&all) {
            let name = &self.cases[c].name;
            return Err(format!(
                "{name} GPU {}: no launch is given region {i} of the states",
                self.gpu
            ));
        }
        if let Some(first) = self.kept.recurrent_states.first() {
            let without = all
                .iter()
                .filter(|p| !ends(first).contains(p))
                .copied()
                .collect();
            if lacks(&without) != Some(0) {
                return Err(
                    "planted: a region of the states that no launch is given was not missed".into(),
                );
            }
        }
        Ok(())
    }

    /// By the launches of case `c` that write K and V: the layers whose pages they are given, and
    /// whether each is given places in the first half of a page alone, as where a page holds one
    /// row after the other. A launch that writes K, then V has a pointer into either half. Where
    /// the pages have parts of other sizes: the layers that the launches write by the plan's
    /// contracts and are given a pointer into the first page of, and `None`.
    fn kv_writes(&mut self, c: usize) -> R<(BTreeSet<usize>, Option<bool>)> {
        let calls = self.calls(c)?;
        if !self.kept.pages.alike() {
            let writes = &self.cases[c].writes;
            if writes.len() != calls.len() {
                return Err(format!(
                    "the plan has {} launches, the graph {}",
                    writes.len(),
                    calls.len()
                ));
            }
            let given = calls.iter().map(|call| -> Vec<u64> {
                match call {
                    ProbeCall::Kernel(_, slots, ..) => slots
                        .iter()
                        .filter_map(|s| if let Slot::Ptr(p) = s { Some(*p) } else { None })
                        .collect(),
                    ProbeCall::Pick(run) => run.addrs.to_vec(),
                    ProbeCall::Coll(x) => vec![x.recv],
                }
            });
            return Ok((
                self.kept.pages.seen(given.zip(writes.iter().cloned())),
                None,
            ));
        }
        let (stores, dev) = (&self.kept.pages.0, self.b.probe_dev());
        let (mut layers, mut halves) = (BTreeSet::new(), BTreeSet::new());
        for call in &calls {
            let ProbeCall::Kernel(id, slots, ..) = call else {
                continue;
            };
            if !writes_kv(&dev.probe_name(*id)) {
                continue;
            }
            for slot in slots {
                let Slot::Ptr(p) = slot else { continue };
                for pool in stores {
                    if let Some(l) = pool.in_page_0(*p) {
                        layers.insert(pool.layers[l]);
                        halves.insert((p - pool.at[l]) / (pool.part[l] / 2));
                    }
                }
            }
        }
        Ok((layers, Some(halves.iter().eq(&[0]))))
    }

    /// Why no launch of case `c` was seen to write region `l`: where its page 0 lies here, each
    /// launch whose event writes it by the plan's contract, and the region that each of its
    /// pointers was taken for.
    fn unseen(&mut self, c: usize, l: usize) -> R<()> {
        let calls = self.calls(c)?;
        let place = self.kept.pages.0.iter().enumerate().find_map(|(s, p)| {
            let k = p.layers.iter().position(|x| *x == l)?;
            Some((s, p.at[k], p.part[k], p.count))
        });
        let by: Vec<usize> = (0..calls.len())
            .filter(|i| self.cases[c].writes[*i].contains(&l))
            .collect();
        say(&format!(
            "UNSEEN {} GPU {}: region {l}, its store, first byte, bytes a page and pages {place:x?}, by the contract written by the launches {by:?}",
            self.cases[c].name, self.gpu
        ));
        for i in by {
            let name = self.name_of(&calls[i]);
            let ProbeCall::Kernel(_, slots, _) = &calls[i] else {
                say(&format!("UNSEEN   launch {i} is no kernel: {:?}", calls[i]));
                continue;
            };
            let of = |p: u64| -> Vec<usize> {
                let pools = self.kept.pages.0.iter();
                pools
                    .filter_map(|pool| Some(pool.layers[pool.in_page_0(p)?]))
                    .collect()
            };
            let told: Vec<String> = slots
                .iter()
                .enumerate()
                .map(|(k, s)| match s {
                    Slot::Ptr(p) => format!("{k}: {p:#x} in page 0 of {:?}", of(*p)),
                    other => format!("{k}: {other:?}"),
                })
                .collect();
            say(&format!(
                "UNSEEN   launch {i} ({name}), it writes {:?}: {told:?}",
                self.cases[c].writes[i]
            ));
        }
        Ok(())
    }

    /// Case `c`'s graph with one of its launches led into the memory of others: with
    /// `recurrent_states` a step of a recurrent layer in the middle, whose store starts some units
    /// later; else the write of K and V of the middle layer of store `store` of pages, which starts
    /// some pages later. No request of the step has what it then writes.
    fn with_astray_launch(&mut self, c: usize, recurrent_states: bool, store: usize) -> R<Changed> {
        let mut calls = self.calls(c)?;
        let (case, pool) = (&self.cases[c], &self.kept.pages.0[store]);
        let (used, count) = if recurrent_states {
            (
                touched(&case.units[1]),
                self.kept.recurrent_states.first().map_or(0, |s| s.units),
            )
        } else {
            (pool.own(&case.pages[1]), pool.count)
        };
        let k = Self::apart_by(&used, count)?;
        // How far a pointer into what is kept has to go, in bytes: that of a store of states, or
        // those of K and of V in page 0 of a layer.
        let by = |p: u64| {
            if recurrent_states {
                self.kept
                    .recurrent_states
                    .iter()
                    .find(|s| s.at == p)
                    .map(|s| k * s.bytes.cast_signed())
            } else {
                pool.in_page_0(p).map(|l| k * pool.stride(l).cast_signed())
            }
        };
        // Where the pages have parts of other sizes, the launches that write by the plan a layer in
        // which the step changes a page: the others write nothing in it.
        let (alike, changes) = (self.kept.pages.alike(), self.changes(c, pool, None));
        let dev = self.b.probe_dev();
        let into = |i: usize| match &calls[i] {
            ProbeCall::Kernel(id, slots, ..) => {
                let writes = || match alike {
                    true => writes_kv(&dev.probe_name(*id)),
                    false => case
                        .writes
                        .get(i)
                        .is_some_and(|w| w.iter().any(|l| changes.contains(l))),
                };
                (recurrent_states || writes())
                    && slots
                        .iter()
                        .any(|s| matches!(s, Slot::Ptr(p) if by(*p).is_some()))
            }
            _ => false,
        };
        let those: Vec<usize> = (0..calls.len()).filter(|i| into(*i)).collect();
        let mut i = *those
            .get(those.len() / 2)
            .ok_or("no launch writes what is kept")?;
        if recurrent_states {
            // The last launch that names the middle region. One before it may only clear the state
            // of a request that begins, and write nothing for another.
            let region = self.kept.recurrent_states[self.kept.recurrent_states.len() / 2].at;
            let names = |x: &ProbeCall| matches!(x, ProbeCall::Kernel(_, slots, ..) if slots.iter().any(|s| matches!(s, Slot::Ptr(p) if *p == region)));
            i = (0..calls.len())
                .rev()
                .find(|i| names(&calls[*i]))
                .ok_or("no launch writes the states of the middle region")?;
        }
        if let ProbeCall::Kernel(id, slots, ..) = &mut calls[i] {
            for slot in slots {
                if let Slot::Ptr(p) = slot {
                    *p = p.wrapping_add_signed(by(*p).unwrap_or(0));
                }
            }
            let (name, what) = (
                dev.probe_name(*id),
                if recurrent_states { "units" } else { "pages" },
            );
            say(&format!(
                "astray: GPU {}, launch {i} ({name}), what it keeps {k} {what} away",
                self.gpu
            ));
        }
        self.capture_changed(c, i, &calls)
    }

    /// Whether the GPU holds something of that store that a plan writes: of the store of states, or
    /// of that one of pages.
    fn holds(&self, (states, store): (bool, usize)) -> bool {
        if states {
            !self.kept.recurrent_states.is_empty()
        } else {
            self.kept
                .pages
                .0
                .get(store)
                .is_some_and(|p| !p.written().is_empty())
        }
    }

    /// Eight bytes copied into the last page, or the last unit of a store of states, that no
    /// request of set `x` of case `c` has. It shows on a fake GPU, too, that [`Side::all_kept`]
    /// sees what lands there. Other bytes for each case and set: the place may be the same.
    fn copied_astray(
        &mut self,
        c: usize,
        x: usize,
        (recurrent_states, store): (bool, usize),
    ) -> R<()> {
        let (case, pool) = (&self.cases[c], &self.kept.pages.0[store]);
        let to = if recurrent_states {
            let s = self
                .kept
                .recurrent_states
                .last()
                .ok_or("no store of states")?;
            let own = touched(&case.units[x]);
            (0..s.units)
                .rev()
                .find(|u| !own.contains(u))
                .map(|u| s.at + u * s.bytes)
        } else {
            let l = pool.at.len().checked_sub(1).ok_or("no pages")?;
            let (last, stride) = (pool.at[l], pool.stride(l));
            let mine = pool.own(&case.pages[x]);
            (0..pool.count)
                .rev()
                .find(|p| !mine.contains(p))
                .map(|p| last + p * stride)
        };
        let (to, from) = (
            to.ok_or("no place that no request of the step has")?,
            self.random + 128 + 8 * (2 * c + x) as u64,
        );
        self.copy(RawAddr::Device(to + 64), RawAddr::Device(from), 8)
    }

    /// **All that the GPU keeps from step to step**, in parts that go home one at a time, in one
    /// order.
    fn all_parts(&self) -> R<Vec<KeptPart>> {
        // Runs of equal pieces: the first byte, the bytes of a piece, how many there are, what they
        // are, and the number of the first one.
        type Run = (u64, u64, u64, fn(usize, u64) -> Piece, usize, u64);
        let mut runs: Vec<Run> = vec![];
        for pool in &self.kept.pages.0 {
            let layer = |l: usize| {
                if pool.whole.is_some() {
                    0
                } else {
                    pool.layers[l]
                }
            };
            let of = pool.runs().into_iter();
            runs.extend(of.map(|(l, at, bytes)| {
                (
                    at,
                    bytes,
                    pool.count,
                    Piece::Page as _,
                    layer(l),
                    pool.first,
                )
            }));
        }
        let recurrent_states = self.kept.recurrent_states.iter().enumerate();
        runs.extend(
            recurrent_states.map(|(r, s)| (s.at, s.bytes, s.units, Piece::State as _, r, 0)),
        );
        let room = self.snaps[0].len().min(self.snaps[1].len()) as u64;
        let mut out = vec![];
        for (at, one, count, what, l, first) in runs {
            if one > room {
                return Err(format!("a piece of {one} bytes, and room for {room}"));
            }
            let many = (room.min(AT_ONCE) / one).max(1);
            for from in (0..count).step_by(to_usize(many)) {
                out.push(KeptPart {
                    at: at + from * one,
                    one: to_usize(one),
                    pieces: to_usize(many.min(count - from)),
                    first: what(l, first + from),
                });
            }
        }
        Ok(out)
    }

    /// Whether `p` is a page or a unit of set `x` of case `c`. Unit 0 is nobody's.
    fn is_of(&self, c: usize, x: usize, p: Piece) -> bool {
        let case = &self.cases[c];
        match p {
            Piece::Page(_, u) => case.pages[x].contains(&u),
            Piece::State(_, u) => touched(&case.units[x]).contains(&u),
        }
    }

    /// Case `c`'s graph with this GPU's half of its middle collective after the call that follows
    /// it, which reads what the collective gives. `None`: no collective has a kernel behind it in
    /// its graph.
    fn late(&mut self, c: usize) -> R<Option<Changed>> {
        let mut calls = vec![];
        let mut all = vec![];
        for piece in self.pieces(c)? {
            // One of 16-bit floats whose result the very next kernel is given: behind another one
            // nothing changes, and numbers of rows or experts read too early may keep a kernel busy
            // for ever.
            let reads = |two: &[ProbeCall]| {
                let [ProbeCall::Coll(c), ProbeCall::Kernel(_, slots, ..)] = two else {
                    return false;
                };
                let got = c.recv..c.recv + 2 * c.count as u64;
                c.dtype == BF16_OF_THE_LIBRARY
                    && slots
                        .iter()
                        .any(|s| matches!(s, Slot::Ptr(p) if got.contains(p)))
            };
            all.extend(
                piece
                    .windows(2)
                    .enumerate()
                    .filter(|x| reads(x.1))
                    .map(|(i, _)| calls.len() + i),
            );
            calls.extend(piece);
        }
        let Some(h) = all.get(all.len() / 2).copied() else {
            return Ok(None);
        };
        calls.swap(h, h + 1);
        say(&format!(
            "late: GPU {}, the half of the collective at call {h} behind the next call",
            self.gpu
        ));
        self.capture_changed(c, h, &calls).map(Some)
    }

    /// The readback slot of place `k` with bytes that no word has.
    fn dev_write(&mut self, k: usize) -> R<()> {
        let bytes = vec![0xa5; self.downs[k].len()];
        self.b
            .probe_dev()
            .write_host(&self.downs[k], 0, &bytes)
            .map_err(said("write"))
    }

    /// What a round left, into the directory `COPIES` if it is given:
    /// `<case>.<set>.g<GPU>.<what>.bin`, and beside it `.idx` with a line for each run of bytes:
    /// `R <address> <bytes> <offset in the file> <scratch|words|own|K|V|part|S> <layer or
    /// region> <page or unit> <name>`. So a judge that is not this program can compare the copies.
    fn save(&self, c: usize, x: usize, what: &str, left: &Left) -> R<()> {
        let Some(dir) = std::env::var_os("COPIES").map(std::path::PathBuf::from) else {
            return Ok(());
        };
        let down = self.cases[c].sets[x].ops.iter().find_map(|o| {
            if let Op::Down(s, _) = o {
                Some(*s)
            } else {
                None
            }
        });
        let (mut list, mut from) = (String::new(), 0);
        for (at, n) in self.regions(c, x) {
            let end = at + n as u64;
            let mut lo = at;
            if self.cases[c].own.contains(&(at, n)) {
                let of = self.cases[c]
                    .parts
                    .iter()
                    .filter(|p| p.lo >= at && p.hi <= end);
                for (p, (lo, hi, counts)) in
                    of.flat_map(|p| self.cut(x, p).into_iter().map(move |c| (p, c)))
                {
                    let words = down.is_some_and(|d| lo <= d && d < hi);
                    let kind = if !counts {
                        "scratch"
                    } else if words {
                        "words"
                    } else {
                        "own"
                    };
                    let name = p.name.replace(' ', "");
                    list += &format!(
                        "R {} {} {} {kind} - - {name}\n",
                        lo,
                        hi - lo,
                        from + to_usize(lo - at)
                    );
                }
                lo = end;
            }
            if let Some((region, unit)) = self.kept.state_at(at).filter(|_| lo < end) {
                list += &format!("R {at} {n} {from} S {region} {unit} states\n");
                lo = end;
            }
            while lo < end {
                let ((layer, page, ..), (kind, n)) =
                    (self.kept.pages.of(lo), self.kept.pages.piece_at(lo));
                list += &format!(
                    "R {lo} {n} {} {kind} {layer} {page} pages\n",
                    from + to_usize(lo - at)
                );
                lo += n;
            }
            from += n.next_multiple_of(256);
        }
        let name = format!("{}.{x}.g{}", self.cases[c].name, self.gpu);
        let file = |what: String, bytes: &[u8]| {
            std::fs::write(dir.join(&what), bytes).map_err(|e| format!("{what}: {e}"))
        };
        file(format!("{name}.{what}.bin"), &left.memory)?;
        file(format!("{name}.{what}.words"), &left.host)?;
        file(format!("{name}.idx"), list.as_bytes())
    }
}

/// All GPUs of the deployment.
struct Rig<'d> {
    sides: Vec<Side<'d>>,
    /// Over more than two GPUs, the collectives that a round makes one at a time: every GPU's half,
    /// and the graph of that half alone ([`Rig::halves`]).
    alone: Vec<(Vec<ProbeCall>, Vec<GraphHandle>)>,
    /// The graphs that each GPU had before the comparison: the plans'.
    planned: Vec<HashSet<GraphHandle>>,
}

impl Rig<'_> {
    /// Queues the step of case `c` for set `x`, at place `k` of the queue, on every GPU.
    fn step(&mut self, c: usize, x: usize, k: usize, m: &Mode) -> R<()> {
        for s in &mut self.sides {
            s.staged(c, x, k, m)?;
        }
        // Where each GPU is in its own list, and what it still has to make of its graph, the next
        // call last.
        let mut at: Vec<(usize, Vec<ProbeCall>)> = vec![(0, vec![]); self.sides.len()];
        loop {
            let mut waiting = 0;
            for (s, (i, calls)) in self.sides.iter_mut().zip(&mut at) {
                waiting += usize::from(s.go_on(c, x, k, i, calls, m)?);
            }
            if waiting == 0 {
                return Ok(());
            }
            if waiting != self.sides.len() {
                return Err("a collective without its other half".into());
            }
            let halves = at
                .iter_mut()
                .map(|(_, calls)| calls.pop().ok_or("no half of a collective".into()));
            self.halves(halves.collect::<R<_>>()?)?;
            if m.waits {
                self.sides.iter_mut().try_for_each(Side::drain)?;
            }
        }
    }

    /// Makes one collective, every GPU its half. Over more than two GPUs each half is a graph of
    /// its own, recorded the first time: a sum of four takes a place at each call, recorded or not,
    /// and behind the last place it is another library's, which may add in another order. So a
    /// round of single launches takes none, and its sums are the plan's own kernels.
    fn halves(&mut self, halves: Vec<ProbeCall>) -> R<()> {
        if self.sides.len() <= 2 {
            return self
                .sides
                .iter_mut()
                .zip(&halves)
                .try_for_each(|(s, half)| s.b.probe_call(half));
        }
        // By what all GPUs ask together, so that all record the same sums.
        let at = match self.alone.iter().position(|a| a.0 == halves) {
            Some(at) => at,
            None => {
                self.sides.iter_mut().try_for_each(Side::drain)?;
                let own = self.sides.iter_mut().zip(&halves);
                let own = own
                    .map(|(s, half)| s.b.probe_capture(std::slice::from_ref(half)))
                    .collect::<R<_>>()?;
                self.alone.push((halves, own));
                self.alone.len() - 1
            }
        };
        let (_, own) = &self.alone[at];
        self.sides.iter_mut().zip(own).try_for_each(|(s, g)| {
            s.dev()
                .replay(*g, false)
                .map(|_| ())
                .map_err(said("replay"))
        })
    }

    /// Queues one whole round: the memory as before the step, the step, and what it left into the
    /// snapshots `k`.
    fn round(&mut self, c: usize, x: usize, k: usize, m: &Mode) -> R<Vec<Ticket>> {
        for s in &mut self.sides {
            s.dev_write(k)?;
            s.filled(c, x, m)?;
        }
        if !m.nothing {
            self.step(c, x, k, m)?;
        }
        self.sides
            .iter_mut()
            .map(|s| s.copied(c, x, k, m))
            .collect()
    }

    /// Waits for a round and gives what it left on each GPU.
    fn left(&mut self, c: usize, x: usize, k: usize, t: Vec<Ticket>) -> R<Vec<Left>> {
        for (s, t) in self.sides.iter_mut().zip(t) {
            s.finish(t)?;
        }
        side_by_side(self.sides.iter_mut(), |s| s.left(c, x, k))
    }

    /// Where round `got` is not `want`, on each GPU.
    fn differ(&mut self, c: usize, x: usize, want: &[Left], got: &[Left]) -> R<Vec<Odd>> {
        side_by_side(self.sides.iter_mut().zip(want).zip(got), |((s, w), g)| {
            s.differ(c, x, w, g)
        })
    }

    fn tell(&self, c: usize, x: usize, odd: &[Odd], what: &str) {
        self.sides
            .iter()
            .zip(odd)
            .filter(|(_, o)| o.is_odd())
            .for_each(|(s, o)| s.tell(c, x, o, what));
    }

    /// **All that each GPU keeps from step to step**: a number for each page's part of a layer and
    /// for each state, unit 0's among them, made of all its bytes, in one order. It goes through
    /// the host, so it is one read of the whole pool and store: `bytes` counts what it took.
    fn all_kept(&mut self, bytes: &mut u64) -> R<Vec<Vec<(Piece, u64)>>> {
        let out = self.kept_by_parts(bytes);
        // Also behind an error, for a part may still be on its way into memory that the close gives
        // back.
        let drained = self.sides.iter_mut().try_for_each(Side::drain);
        out.and_then(|out| drained.map(|()| out))
    }

    /// [`Rig::all_kept`]: the next part comes home while the threads work on this one.
    fn kept_by_parts(&mut self, bytes: &mut u64) -> R<Vec<Vec<(Piece, u64)>>> {
        let parts: Vec<Vec<KeptPart>> = self.sides.iter().map(Side::all_parts).collect::<R<_>>()?;
        let most = parts.iter().map(Vec::len).max().unwrap_or(0);
        let mut out = vec![vec![]; self.sides.len()];
        let mut ahead = self.parts_home(&parts, 0)?;
        for i in 0..most {
            // Of two places the one that part `i` does not have: the part before it was there, and
            // its readers are done.
            let next = self.parts_home(&parts, i + 1)?;
            for (s, t) in self
                .sides
                .iter_mut()
                .zip(std::mem::replace(&mut ahead, next))
            {
                t.into_iter().try_for_each(|t| s.finish(t))?;
            }
            let sums = side_by_side(self.sides.iter_mut().zip(&parts), |(s, parts)| {
                let Some(p) = parts.get(i) else {
                    return Ok(vec![]);
                };
                let (reader, slot) = (Reader(s.b.probe_dev()), &s.snaps[i % 2]);
                s.home
                    .sums(p.pieces * p.one, p.one, |at, to| reader.read(slot, at, to))
            })?;
            for ((out, sums), parts) in out.iter_mut().zip(sums).zip(&parts) {
                if let Some(p) = parts.get(i) {
                    *bytes += (p.pieces * p.one) as u64;
                    out.extend((0..).map(|k| p.first.behind(k)).zip(sums));
                }
            }
        }
        Ok(out)
    }

    /// Queues the way home of part `i` of each GPU that has one, to the place of its turn: the
    /// first two snapshots. The second is [`BEFORE`] too, but no round with [`Mode::marks`] is on
    /// its way here: nothing is, behind the drain that this is asked after.
    fn parts_home(&mut self, parts: &[Vec<KeptPart>], i: usize) -> R<Vec<Option<Ticket>>> {
        let each = self.sides.iter_mut().zip(parts);
        each.map(|(s, parts)| {
            let Some(p) = parts.get(i) else {
                return Ok(None);
            };
            let to = RawAddr::MappedHost(s.snaps[i % 2].addr());
            s.copy(to, RawAddr::Device(p.at), p.pieces * p.one)?;
            s.dev().probe_event(0).map(Some).map_err(said("event"))
        })
        .collect()
    }

    /// Whether each GPU's round at place `k` is unlike `want` where the bytes of plant `i` lie,
    /// first; in a `whole` look also nowhere else, by name. A GPU without such a place has to be as
    /// it was, and one of them has it.
    fn seen(
        &mut self,
        c: usize,
        (x, k): (usize, usize),
        i: usize,
        want: &[Left],
        quick: &[(Unlike, bool)],
        whole: bool,
    ) -> R<bool> {
        let mut all = self.sides.iter().any(|s| s.plant(c, x, i).is_some());
        let looked = match whole {
            true => {
                let got = side_by_side(self.sides.iter_mut(), |s| s.left(c, x, k))?;
                self.differ(c, x, want, &got)?
                    .into_iter()
                    .map(Some)
                    .collect()
            }
            false => self.sides.iter().map(|_| None).collect::<Vec<_>>(),
        };
        for ((s, o), (u, words)) in self.sides.iter_mut().zip(looked).zip(quick) {
            let Some(Planted { at, bytes, .. }) = s.plant(c, x, i) else {
                all &= u.first.is_none() && !words;
                continue;
            };
            let there = |first: usize, from: usize| (from..from + bytes).contains(&first);
            all &= match at {
                Some((_, from)) => !words && u.first.is_some_and(|f| there(f, from)),
                None => *words && u.first.is_none(),
            };
            if let Some(o) = o {
                s.tell(c, x, &o, "a planted change");
                all &= match (at, &o.counts[..]) {
                    (Some((gpu, _)), [one]) => {
                        !o.host && (gpu..gpu + bytes as u64).contains(&one.1)
                    }
                    (None, []) => o.host,
                    _ => false,
                };
            }
        }
        Ok(all)
    }

    fn save(&self, c: usize, x: usize, what: &str, left: &[Left]) -> R<()> {
        self.sides
            .iter()
            .zip(left)
            .try_for_each(|(s, l)| s.save(c, x, what, l))
    }

    /// The pages and the states before the step of case `c`, for one set and then for the other:
    /// random bytes, then the steps that the session took on them before, each launch waited for.
    /// The two may have the same units, so each has an image of its own.
    fn before(&mut self, c: usize) -> R<()> {
        self.before_and(c, |_, _, _| Ok(()))
    }

    /// [`Rig::before`], and `told` behind each of those steps, with its case and set.
    fn before_and(
        &mut self,
        c: usize,
        mut told: impl FnMut(&mut Self, usize, usize) -> R<()>,
    ) -> R<()> {
        let after = self.sides[0].cases[c].after.clone();
        for x in 0..2 {
            for s in &mut self.sides {
                let of = |f: &dyn Fn(&Here) -> Vec<u64>| -> Vec<u64> {
                    after
                        .iter()
                        .chain([&c])
                        .flat_map(|i| f(&s.cases[*i]))
                        .collect()
                };
                let units = [vec![0], of(&|c| touched(&c.units[x]))].concat();
                let all = s.kept.pieces(&of(&|c| c.pages[x].clone()), &units);
                s.random(&all)?;
            }
            for i in &after {
                for s in &mut self.sides {
                    // What a step left for its passes stays: they are the next of the list.
                    let case = &s.cases[*i];
                    let own: Vec<_> = case
                        .own
                        .iter()
                        .filter(|o| !case.handed.contains(o))
                        .copied()
                        .collect();
                    s.random(&own)?;
                    s.drain()?;
                }
                self.step(*i, x, 0, &ALONE)?;
                told(self, *i, x)?;
            }
            for s in &mut self.sides {
                let (mine, host) = (s.starts(c, x), s.images[x].addr());
                s.carry(&mine, host, true)?;
                s.drain()?;
            }
        }
        Ok(())
    }

    /// How fast bytes go home from each GPU and there, and what the rounds of the cases `asked`
    /// take on that way: told before the first of them, so that whoever has a card for an hour
    /// knows it in the first seconds. Two gigabytes of the pool go home and come back as they were.
    fn link(&mut self, asked: &[String], rounds: usize) -> R<()> {
        // The three lines, the controls, and the rounds before them.
        let controls = 18 + 2 * self.sides.len();
        for s in &mut self.sides {
            let each = rounds + 2 * (rounds / 3) + controls * FAULTS;
            let Some(pool) = s.kept.pages.0.iter().find(|p| !p.layers.is_empty()) else {
                say(&format!(
                    "LINK GPU {}: it holds no pages, so its way home is not timed",
                    s.gpu
                ));
                continue;
            };
            let one = pool.stride(0);
            let n = to_usize(one * pool.count)
                .min(s.snaps[0].len())
                .min(2 << 30);
            let (gpu, host) = (
                RawAddr::Device(pool.at[0]),
                RawAddr::MappedHost(s.snaps[0].addr()),
            );
            let mut rate = [0.0; 2];
            for (rate, (to, from)) in rate.iter_mut().zip([(host, gpu), (gpu, host)]) {
                let start = Instant::now();
                s.copy(to, from, n)?;
                s.drain()?;
                *rate = n as f64 / 1e9 / start.elapsed().as_secs_f64();
            }
            let sum = |v: Vec<(u64, usize)>| v.iter().map(|r| r.1 as f64).sum::<f64>() / 1e9;
            let (mut home, mut there) = (0.0, 0.0);
            for c in (0..s.cases.len()).filter(|c| asked.contains(&s.cases[*c].name)) {
                for x in 0..2 {
                    home += sum(s.regions(c, x)) * each as f64 / 2.0;
                    there += sum(s.mine(c, x)) * each as f64 / 2.0;
                }
            }
            say(&format!(
                "LINK GPU {}: {n} bytes at {:.2} GB/s home and {:.2} GB/s there; {} sizes of about {each} rounds take {home:.0} GB home and {there:.0} GB there: {:.1} minutes on the link",
                s.gpu,
                rate[0],
                rate[1],
                asked.len(),
                (home / rate[0] + there / rate[1]) / 60.0
            ));
        }
        Ok(())
    }

    /// The graphs that each GPU has now.
    fn graphs(&mut self) -> Vec<HashSet<GraphHandle>> {
        self.sides
            .iter_mut()
            .map(|s| s.dev().probe().graphs.keys().copied().collect())
            .collect()
    }

    /// **The fault `made` on GPU `gpu` as a round of case `c` has it**: every other GPU records its
    /// own graph of that number anew, unchanged ([`Fault`]).
    fn plant(&mut self, c: usize, gpu: usize, (nth, made): Changed) -> R<Fault> {
        let at = self.sides.first().map_or(0, |s| s.recorded.len());
        for s in &mut self.sides {
            let own = if s.gpu == gpu {
                made
            } else {
                let piece = s
                    .pieces(c)?
                    .into_iter()
                    .nth(nth)
                    .ok_or("a GPU has fewer graphs in this step")?;
                s.b.probe_capture(&piece)?
            };
            s.recorded.push(own);
            if s.recorded.len() != at + 1 {
                return Err(format!(
                    "GPU {} recorded {} graphs, not {}",
                    s.gpu,
                    s.recorded.len(),
                    at + 1
                ));
            }
        }
        // Asked at each fault: over all of them the numbers are the same again when every GPU left
        // out its part once.
        recorded_alike(&self.collectives())?;
        Ok(Fault { gpu, nth, at })
    }

    /// The collectives that each GPU recorded since the comparison began.
    fn collectives(&mut self) -> Vec<usize> {
        let of = |(s, planned): (&mut Side<'_>, &HashSet<GraphHandle>)| {
            let graphs = &s.dev().probe().graphs;
            let own = graphs.iter().filter(|(g, _)| !planned.contains(*g));
            own.flat_map(|(_, calls)| calls)
                .filter(|c| matches!(c, ProbeCall::Coll(_)))
                .count()
        };
        self.sides.iter_mut().zip(&self.planned).map(of).collect()
    }

    /// Destroys on each GPU every graph but the plans': the controls' own and those of
    /// [`Rig::halves`], which the session does not know.
    fn freed(&mut self) -> R<()> {
        let now = self.graphs();
        let collectives = self.collectives();
        for ((s, now), planned) in self.sides.iter_mut().zip(now).zip(&self.planned) {
            let own: Vec<GraphHandle> = now.difference(planned).copied().collect();
            for g in &own {
                s.dev()
                    .destroy_graph(*g)
                    .map_err(said("a control's graph"))?;
                s.dev().probe().graphs.remove(g);
            }
            say(&format!(
                "freed: GPU {}, the controls' {} graphs; the plans' {} stay",
                s.gpu,
                own.len(),
                planned.len()
            ));
        }
        let alone = self.alone.len();
        say(&format!(
            "RECORDED: collectives in this program's own graphs, one GPU after the other: {collectives:?}; {alone} on each for the launches one at a time"
        ));
        recorded_alike(&collectives)
    }

    /// Whether a launch of case `c`'s graph is given the table `name` on some GPU, or one of the
    /// two of [`BOTH`], [`BOTH_1`] or [`BOTH_BROUGHT`].
    fn is_given(&mut self, c: usize, name: &str) -> R<bool> {
        let of = match name {
            BOTH => KEPT.to_vec(),
            BOTH_1 => KEPT_1.to_vec(),
            BOTH_BROUGHT => KEPT_BROUGHT.to_vec(),
            _ => vec![name],
        };
        for s in &mut self.sides {
            for name in &of {
                if s.is_given(c, name)? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Whether set 1 of case `c` reads store `store`, one of [`model::STORES_OF_BLOCKS`]. The rows
    /// that wait to become an entry are read where such a block ends. The entries themselves are
    /// read by every token that has one before it, so by all but a first step that ends none.
    fn reads_blocks(&self, c: usize, store: usize) -> bool {
        let ended = |s: &Side<'_>| {
            let stores = s.kept.pages.0.iter();
            stores
                .flat_map(|p| p.ends(&s.cases[c].written[1]))
                .any(|(_, block, n)| block > 1 && n > 0)
        };
        let keeps_entries = |s: &Side<'_>| s.kept.pages.0[store].written().iter().any(|x| x.1 > 1);
        self.sides.iter().any(ended)
            || (!self.sides[0].cases[c].after.is_empty() && self.sides.iter().any(keeps_entries))
    }

    /// Whether a launch of case `c` is given the block table of store `store` on some GPU.
    fn is_given_pages(&mut self, c: usize, store: usize) -> R<bool> {
        for s in &mut self.sides {
            let table = s.cases[c].sets[1]
                .table
                .get(store)
                .ok_or("no block table of that store")?;
            let there = table.0..table.0 + table.1.len() as u64;
            let reads = |s: &Slot| matches!(s, Slot::Ptr(p) if there.contains(p));
            if s.calls(c)?
                .iter()
                .any(|x| matches!(x, ProbeCall::Kernel(_, slots, _) if slots.iter().any(reads)))
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Looks up the buffers of [`NOTED`] of case `c` on each GPU, before its first round is
    /// compared.
    fn notes(&mut self, c: usize) -> R<()> {
        self.sides.iter_mut().for_each(|s| s.noted.clear());
        // A plan that notes maps has their buffers, or nothing would be asked of them; and where
        // the buffers are, a launch is known that notes them.
        let mut any = false;
        for s in &mut self.sides {
            let calls = s.calls(c)?;
            let dev = s.b.probe_dev();
            s.note_launches = calls.iter().filter(|x| is_note(dev, x)).count();
            let (notes, has) = (s.note_launches > 0, !s.cases[c].maps.is_empty());
            if notes != has {
                return Err(format!(
                    "{} GPU {}: a launch notes tensor maps by processor: {notes}, the plan has their buffers: {has}. Nothing would be asked of them",
                    s.cases[c].name, s.gpu
                ));
            }
            any |= has;
        }
        if !any {
            return Ok(());
        }
        let rounds = [self.with_marks(c, 0, false)?, self.with_marks(c, 1, false)?];
        for (g, s) in self
            .sides
            .iter_mut()
            .enumerate()
            .filter(|(_, s)| s.note_launches > 0)
        {
            let of = rounds
                .each_ref()
                .map(|of_set| of_set.each_ref().map(|by_mark| &by_mark[g]));
            s.noted = s.notes(c, &of)?;
        }
        // What the notes left was other in the two rounds: nothing else may be, or a later launch
        // reads it. Planted: a result made of the mark, on every GPU.
        let planted = self.with_marks(c, 1, true)?;
        for (g, s) in self
            .sides
            .iter()
            .enumerate()
            .filter(|(_, s)| s.note_launches > 0)
        {
            for (x, of) in rounds.iter().enumerate() {
                let odd = s.over_marks(c, x, [&of[0][g].left, &of[1][g].left])?;
                if odd.is_odd() {
                    s.tell(c, x, &odd, "with another mark over the tensor maps");
                    return Err(format!(
                        "{} set {x} GPU {}: a launch behind the last one that notes tensor maps gives another result over other notes: it reads them",
                        s.cases[c].name, s.gpu
                    ));
                }
            }
            let odd = s.over_marks(c, 1, [&planted[0][g].left, &planted[1][g].left])?;
            if odd.counts.len() != 1 {
                return Err(format!(
                    "{} GPU {}: planted: a result made of what the notes left was seen in {} places, not in one",
                    s.cases[c].name,
                    s.gpu,
                    odd.counts.len()
                ));
            }
            let (name, at, n, _) = &odd.counts[0];
            say(&format!(
                "NOTED {} GPU {}: planted: a result made of the notes is seen: {name}, {n} bytes at {at:#x}",
                s.cases[c].name, s.gpu
            ));
        }
        Ok(())
    }

    /// Two rounds of set `x`, each with its own of [`MARKS`] over the tensor maps, by mark and GPU.
    /// `reads_notes`: as in [`Mode`].
    fn with_marks(&mut self, c: usize, x: usize, reads_notes: bool) -> R<[Vec<Marked>; 2]> {
        let mut one = |mark: usize| -> R<Vec<Marked>> {
            let t = self.round(
                c,
                x,
                0,
                &Mode {
                    marks: Some(mark),
                    reads_notes,
                    ..ALONE
                },
            )?;
            let left = self.left(c, x, 0, t)?;
            let with = |(s, left): (&mut Side<'_>, Left)| {
                let n = s.cases[c]
                    .maps
                    .iter()
                    .map(|m| to_usize(m.1 - m.0).next_multiple_of(256))
                    .sum();
                let (mut start, mut then) = (vec![0; n], vec![0; n]);
                let dev = s.b.probe_dev();
                dev.read_host(&s.snaps[BEFORE], 0, &mut start)
                    .map_err(said("read"))?;
                dev.read_host(&s.snaps[AFTER], 0, &mut then)
                    .map_err(said("read"))?;
                Ok::<_, String>(Marked { left, start, then })
            };
            self.sides.iter_mut().zip(left).map(with).collect()
        };
        Ok([one(0)?, one(1)?])
    }

    /// What the step of case `c` leaves for each set when its launches are made one at a time, and
    /// whether three such rounds were equal.
    fn alone(&mut self, c: usize) -> R<([Vec<Left>; 2], bool)> {
        let mut first: Vec<Vec<Left>> = vec![];
        let mut same = true;
        for turn in 0..3 {
            for x in 0..2 {
                let t = self.round(c, x, 0, &ALONE)?;
                let got = self.left(c, x, 0, t)?;
                for s in &mut self.sides {
                    let held = s.table_held(c, x)?;
                    say(&format!(
                        "TABLE {} set {x} GPU {}, round {turn}: the session's block table: {held}",
                        s.cases[c].name, s.gpu
                    ));
                    if !held && !table_left() {
                        return Err(format!(
                            "{} set {x} GPU {}, round {turn}: the block table is not the one that the session had for this step",
                            s.cases[c].name, s.gpu
                        ));
                    }
                }
                if turn == 0 {
                    self.save(c, x, "one", &got)?;
                    first.push(got);
                    continue;
                }
                let odd = self.differ(c, x, &first[x], &got)?;
                if odd.iter().any(Odd::is_odd) {
                    same = false;
                    self.tell(c, x, &odd, "two rounds of single launches differ");
                }
            }
        }
        let two = <[Vec<Left>; 2]>::try_from(first).map_err(|_| "two sets")?;
        Ok((two, same))
    }

    /// **What the step of case `c` writes**, by the bytes that its single launches change in a
    /// round's memory: told by name, and refused when K or V of some layer and page of the step
    /// stays as it was on a GPU. So two rounds that both did nothing are never "equal".
    fn written(&mut self, c: usize, want: &[Vec<Left>; 2]) -> R<bool> {
        let mut whole = true;
        // What the step is held to stands in its launches: asked on a fake GPU too, where nothing
        // is written.
        for s in &mut self.sides {
            // A model with states has their regions between those of its pages, so the numbers have
            // gaps.
            let (told, layers) = (
                s.kv_writes(c)?,
                s.cases[c]
                    .passes
                    .clone()
                    .unwrap_or_else(|| s.kept.pages.due()),
            );
            say(&format!(
                "{} GPU {}: its launches write what is kept of {} of {} layers, a page {}",
                s.cases[c].name,
                s.gpu,
                told.0.len(),
                layers.len(),
                match told.1 {
                    Some(true) => "row behind row",
                    Some(false) => "K, then V",
                    None => "of parts of other sizes, each compared whole",
                }
            ));
            if told.1.is_none() {
                for l in layers.difference(&told.0) {
                    s.unseen(c, *l)?;
                }
                Pools::all_seen(s.gpu, &layers, &told.0)?;
            }
            layout(&told, &layers)?;
            s.regions_given(c)?;
            let next = layers.last().map_or(0, |l| l + 1);
            let more: BTreeSet<usize> = layers.iter().copied().chain([next]).collect();
            let other: BTreeSet<usize> = layers.iter().skip(1).copied().chain([next]).collect();
            let otherwise = told
                .1
                .is_some_and(|by_rows| layout(&(told.0.clone(), Some(!by_rows)), &layers).is_ok());
            if [&more, &other].iter().any(|l| layout(&told, l).is_ok()) || otherwise {
                return Err(
                    "planted: a layer more, one in the place of another, or a page that lies otherwise, was not seen"
                        .into(),
                );
            }
        }
        for (x, want) in want.iter().enumerate() {
            let t = self.round(
                c,
                x,
                0,
                &Mode {
                    nothing: true,
                    ..ALONE
                },
            )?;
            let idle = self.left(c, x, 0, t)?;
            let odds = self.differ(c, x, &idle, want)?;
            for (s, odd) in self.sides.iter().zip(odds) {
                let pool = |name: &str| {
                    ["K", "V", "part"]
                        .iter()
                        .any(|k| name.starts_with(&format!("{k} of page")))
                };
                let kept: Vec<_> = odd.counts.iter().filter(|r| pool(&r.0)).collect();
                let least = kept.iter().map(|r| r.2).min().unwrap_or(0);
                let case = &s.cases[c];
                let state = |r: &&(String, u64, usize, (u8, u8))| {
                    s.kept.state_at(r.1).filter(|_| r.0.starts_with("state of"))
                };
                let recurrent_states: BTreeSet<(usize, u64)> =
                    odd.counts.iter().filter_map(|r| state(&r)).collect();
                let regions = s.kept.recurrent_states.len();
                let as_expected = changed(&case.units[x], regions, &recurrent_states);
                let due = regions * written(&case.units[x]).len();
                let got: BTreeSet<_> = kept.iter().map(|r| s.kept.pages.piece_of(r.1)).collect();
                // Each in the layers of its page's store.
                let of = |row: &(u64, u32)| {
                    s.kept
                        .pages
                        .changed_by(*row, model::PAGE_BY_ROWS, case.passes.as_ref())
                };
                let pieces: BTreeSet<_> = case.written[x].iter().flat_map(of).collect();
                planted_pieces(&pieces)?;
                let (lacks, more) = unlike_pieces(&pieces, &got);
                let mut own: BTreeMap<&str, usize> = BTreeMap::new();
                for r in odd
                    .counts
                    .iter()
                    .filter(|r| !pool(&r.0) && state(r).is_none())
                {
                    *own.entry(r.0.split('(').next().unwrap_or("")).or_default() += r.2;
                }
                // Where a layer keeps one entry for a block of tokens, a step that ends no block
                // says nothing of it.
                for (store, p) in s
                    .kept
                    .pages
                    .0
                    .iter()
                    .enumerate()
                    .filter(|x| !s.kept.pages.alike() && !x.1.written().is_empty())
                {
                    let of = p.ends(&case.written[x]).into_iter();
                    let of: Vec<String> = of
                        .map(|(l, block, n)| format!("layer {l}, blocks of {block}: {n}"))
                        .collect();
                    say(&format!(
                        "ENDED {} set {x} GPU {} store {store}: {}",
                        case.name,
                        s.gpu,
                        of.join("; ")
                    ));
                }
                let reads = case.sets[x].ops.iter().any(|o| matches!(o, Op::Down(..)));
                say(&format!(
                    "{} set {x} GPU {}: the step changes what is kept in {} of {} places (layers x pieces of a page with a row of the step; {lacks} of them not, {more} others), {least} bytes or more in each; in its storage {own:?}, and {} bytes of scratch; the words on the host: {}",
                    case.name,
                    s.gpu,
                    got.len(),
                    pieces.len(),
                    odd.scratch,
                    if reads { odd.host.to_string() } else { "none are read here".into() }
                ));
                if due > 0 {
                    let nobody = s.nobody(c, x, &idle[s.gpu]);
                    say(&format!(
                        "{} set {x} GPU {}: the step changes {} states, due are {due} (regions x units that it writes); {} of unit 0, which is nobody's and held {nobody} before; {}",
                        case.name,
                        s.gpu,
                        recurrent_states.len(),
                        recurrent_states.iter().filter(|(_, u)| *u == 0).count(),
                        as_expected.as_ref().map_or_else(Clone::clone, |()| "those that are due and no other".into())
                    ));
                }
                whole &= as_expected.is_ok();
                whole &= (lacks, more) == (0, 0) && odd.host == reads;
            }
        }
        Ok(whole)
    }

    /// **One round of case `c`, for set 1, and all that the GPUs keep for others before and after
    /// it**: the graph has to leave it. With `controls` also what has to be seen there: bytes that
    /// the program copies into another's page and state, and a graph of which one launch is led
    /// into them. These test this round, not the plan. Told in lines like the others'. Gives what
    /// was not as it must be.
    ///
    /// The whole pool is read once before the first line and once after each: what a line left
    /// stands before the next, but for the pages and the states of set 1 and for unit 0, which
    /// every round puts back. What belongs to set 0 is another's here.
    fn strangers(&mut self, c: usize, controls: bool) -> R<Vec<String>> {
        const SET_ONE: usize = 1;
        let name = self.sides[0].cases[c].name.clone();
        let mut lines = vec![(
            "others' pages and states behind the graph".to_string(),
            GRAPH,
            None,
            None,
        )];
        let recurrent_states = self
            .sides
            .iter()
            .any(|s| !s.kept.recurrent_states.is_empty());
        // With one store of pages its lines name none.
        let stores = self.sides[0].kept.pages.0.len();
        let named = |s: usize| {
            if stores > 1 {
                format!(" of store {s}")
            } else {
                String::new()
            }
        };
        let pages = (0..stores).filter(|_| controls).map(|s| (false, s));
        for of in pages.chain((controls && recurrent_states).then_some((true, 0))) {
            let what = if of.0 {
                "state".into()
            } else {
                format!("page{}", named(of.1))
            };
            let what =
                format!("copied: 8 bytes into another's {what} behind the graph, on every GPU");
            lines.push((what, GRAPH, None, Some(of)));
        }
        for g in 0..if controls { self.sides.len() } else { 0 } {
            let of = if self.sides.len() > 1 {
                format!(" on GPU {g}")
            } else {
                String::new()
            };
            // A drafter's passes are given no state, and write in the store of their own region
            // alone.
            let of_passes = self.sides[g].cases[c].passes.is_some();
            if !of_passes && !self.sides[g].kept.recurrent_states.is_empty() {
                let made = self.sides[g].with_astray_launch(c, true, 0)?;
                let m = Mode {
                    other: Some(self.plant(c, g, made)?),
                    ..GRAPH
                };
                lines.push((
                    format!("control: a state written into another request's unit{of}"),
                    m,
                    Some(g),
                    None,
                ));
            }
            let side = &self.sides[g];
            let writes =
                |s: &usize| !of_passes || !side.changes(c, &side.kept.pages.0[*s], None).is_empty();
            for s in (0..stores)
                .filter(|s| side.holds((false, *s)) && writes(s))
                .collect::<Vec<_>>()
            {
                let made = self.sides[g].with_astray_launch(c, false, s)?;
                let m = Mode {
                    other: Some(self.plant(c, g, made)?),
                    ..GRAPH
                };
                let what = format!(
                    "control: K and V written into a page{} of nobody in the step{of}",
                    named(s)
                );
                lines.push((what, m, Some(g), None));
            }
        }
        let (whole, mut bytes, mut reads) = (Instant::now(), 0, 0);
        let mut first: Vec<Vec<(Piece, u64)>> = vec![];
        // What the step will write, and the place where it is led to: before its first round.
        let mut unwritten: Vec<Vec<Vec<u8>>> = vec![];
        for s in &mut self.sides {
            s.unlike_any(c, controls)?;
            s.filled(c, SET_ONE, &GRAPH)?;
            s.drain()?;
        }
        first.extend(self.all_kept(&mut bytes)?);
        reads += self.sides.len();
        for s in &mut self.sides {
            let led = if controls { s.led(c)? } else { vec![] };
            unwritten.push(
                led.iter()
                    .map(|(own, _, n)| s.peek(*own, *n))
                    .collect::<R<_>>()?,
            );
        }
        let (mut was, mut bad) = (first.clone(), vec![]);
        for (what, m, control, copied) in lines {
            let from = Instant::now();
            for s in &mut self.sides {
                s.dev_write(0)?;
                s.filled(c, SET_ONE, &m)?;
            }
            self.step(c, SET_ONE, 0, &m)?;
            if let Some(recurrent_states) = copied {
                self.sides
                    .iter_mut()
                    .filter(|s| s.holds(recurrent_states))
                    .try_for_each(|s| s.copied_astray(c, SET_ONE, recurrent_states))?;
            }
            self.sides.iter_mut().try_for_each(Side::drain)?;
            // After the plain graph: a planted write is held to bring what does not stand there. No
            // kernel writes on a fake GPU.
            if KERNELS_RUN && controls && control.is_none() && copied.is_none() {
                for (s, unwritten) in self.sides.iter_mut().zip(&unwritten) {
                    for ((own, to, n), before) in s.led(c)?.into_iter().zip(unwritten) {
                        let (after, there) = (s.peek(own, n)?, s.peek(to, n)?);
                        write_is_seen(before, &after, &there)
                            .map_err(|why| format!("{name} GPU {}: {why}", s.gpu))?;
                    }
                }
            }
            let (mut hit, mut pieces) = (vec![], 0);
            let all = self.all_kept(&mut bytes)?;
            reads += all.len();
            for (g, (s, now)) in self.sides.iter().zip(all).enumerate() {
                let mut other: Vec<Piece> = vec![];
                for (k, (p, n)) in now
                    .iter()
                    .enumerate()
                    .filter(|(_, x)| !s.is_of(c, SET_ONE, x.0))
                {
                    let back = matches!(p, Piece::State(_, 0));
                    let before = if back { first[g][k].1 } else { was[g][k].1 };
                    pieces += 1;
                    if before != *n {
                        other.push(*p);
                    }
                }
                if !other.is_empty() {
                    let few: Vec<&Piece> = other.iter().take(4).collect();
                    say(&format!(
                        "OTHERS {name} set {SET_ONE} GPU {g}: {what}: {} changed: {few:?}",
                        other.len()
                    ));
                }
                hit.push(!other.is_empty());
                was[g] = now;
            }
            let found = match (control, copied) {
                (Some(g), _) => hit[g],
                // On each GPU that holds something of that store, and on no other.
                (None, Some(of)) => self.sides.iter().zip(&hit).all(|(s, h)| s.holds(of) == *h),
                (None, None) => hit.contains(&true),
            };
            let planted = control.is_some() || copied.is_some();
            let end = if planted { "SEEN" } else { "ODD" };
            let ms = from.elapsed().as_secs_f64() * 1e3;
            say(&format!(
                "LINE {name} | {what} | {end} {} of 1 | {pieces} pieces | {ms:.2} ms a round",
                usize::from(found)
            ));
            // No kernel runs on a fake GPU, so there only what the program copies itself has to be
            // seen.
            let due = if planted {
                found || (control.is_some() && !KERNELS_RUN)
            } else {
                !found
            };
            if !due {
                bad.push(format!("{name}: {what}"));
            }
        }
        let (s, gb) = (whole.elapsed().as_secs_f64(), bytes as f64 / 1e9);
        say(&format!(
            "OTHERS {name}: {reads} reads of all that is kept, {gb:.2} GB in {s:.2} s, {:.2} GB/s",
            gb / s
        ));
        Ok(bad)
    }

    /// `rounds` rounds of case `c`, sets by turns, or as many as `limit` allows, `deep` queued with
    /// no wait between. Told: how many there were, how many were odd, in how many a scratch byte
    /// differed.
    fn rounds(
        &mut self,
        c: usize,
        m: &Mode,
        want: &[Vec<Left>; 2],
        (rounds, limit): (usize, Duration),
        deep: usize,
    ) -> R<(usize, usize, usize)> {
        let from = Instant::now();
        let (mut done, mut odd, mut scratch) = (0, 0, 0);
        let runs = |x: usize| -> Vec<Vec<Run>> {
            let of = |s: &Side<'_>| {
                s.laid(c, x, m.stale.is_some())
                    .iter()
                    .map(|l| l.run)
                    .collect()
            };
            self.sides.iter().map(of).collect()
        };
        let runs = [runs(0), runs(1)];
        let lists: Vec<Option<List>> = self.sides.iter().map(|s| s.list(c)).collect::<R<_>>()?;
        let copies = std::env::var_os("COPIES").is_some();
        while done < rounds && from.elapsed() < limit {
            let mut out = vec![];
            for k in 0..deep {
                let x = m.only.unwrap_or((done + k) % 2);
                out.push((x, self.round(c, x, k, m)?));
            }
            let copy = if m.other.is_some() { "moved" } else { "graph" };
            let control = m.other.is_some()
                || m.stale.is_some()
                || m.others_pages.is_some()
                || m.twice
                || m.over
                || m.plant.is_some();
            for (k, (x, t)) in out.into_iter().enumerate() {
                self.sides
                    .iter_mut()
                    .zip(t)
                    .try_for_each(|(s, t)| s.finish(t))?;
                let with = self
                    .sides
                    .iter_mut()
                    .zip(&want[x])
                    .zip(&runs[x])
                    .zip(&lists);
                let quick = side_by_side(with, |(((s, want), runs), list)| {
                    s.unlike((x, k), want, runs, *list)
                })?;
                if let Some(i) = m.plant {
                    odd += usize::from(self.seen(c, (x, k), i, &want[x], &quick, done + k == 0)?);
                    continue;
                }
                // The second judge reads the graph's copy and that of a graph with another launch.
                // No other control leaves one, or all sizes in one start would fill the disk.
                let other_table = m.stale.is_some() || m.others_pages.is_some();
                let copied =
                    copies && done + k < 2 && !m.single && !m.over && !m.twice && !other_table;
                // An equal round is told apart here. Of the others the first of a line is looked at
                // whole, and each that must be equal.
                let equal = quick.iter().all(|(u, words)| u.first.is_none() && !words);
                if !copied && (equal || (control && !m.over && odd > 0)) {
                    scratch += usize::from(quick.iter().any(|(u, _)| u.scratch));
                    let on = m.other.map(|x| x.gpu).or(m.stale.and_then(|x| x.1));
                    let is_odd = |g: usize| quick[g].0.first.is_some() || quick[g].1;
                    let any = on.map_or_else(|| (0..quick.len()).any(is_odd), is_odd);
                    odd += usize::from(if m.over { !k.is_multiple_of(2) } else { any });
                    continue;
                }
                let got: Vec<Left> = side_by_side(self.sides.iter_mut(), |s| s.left(c, x, k))?;
                if copied {
                    self.save(c, x, copy, &got)?;
                }
                let mut o = self.differ(c, x, &want[x], &got)?;
                if m.stale.is_some() {
                    // The planted table lies in the storage that is compared. What must be seen is
                    // what the kernels made of it.
                    for (s, o) in self.sides.iter().zip(&mut o) {
                        let tables = &s.cases[c].tables;
                        o.counts
                            .retain(|r| !tables.iter().any(|t| r.1 >= t.1 && r.1 < t.2));
                    }
                }
                // Both looked at the same bytes: if they do not agree, one of them is blind.
                for (g, ((u, words), o)) in quick.iter().zip(&o).enumerate() {
                    if (u.first.is_some() || *words) != o.is_odd() {
                        return Err(format!(
                            "the two comparisons of a round of {} set {x} on GPU {g} disagree: the quick one says {:?} and other words {words}, the whole one {:?}",
                            self.sides[g].cases[c].name, u.first, o.counts.first()
                        ));
                    }
                }
                scratch += usize::from(o.iter().any(|o| o.scratch > 0));
                // A fault on one GPU counts as seen by what that GPU shows, whatever the other one
                // has.
                let on = m.other.map(|x| x.gpu).or(m.stale.and_then(|x| x.1));
                if m.over {
                    // Of a pair the first has to be odd on every GPU, and the second as it must be.
                    odd += usize::from(if k.is_multiple_of(2) {
                        o.iter().all(Odd::is_odd)
                    } else {
                        !o.iter().any(Odd::is_odd)
                    });
                } else if on.map_or_else(|| o.iter().any(Odd::is_odd), |g| o[g].is_odd()) {
                    odd += 1;
                    if odd <= 3 {
                        self.tell(
                            c,
                            x,
                            &o,
                            &format!("round {} ({m:?}, {deep} queued)", done + k),
                        );
                    }
                    // A round that must be equal is not: stop, so that both copies are looked at
                    // before anything runs again.
                    if !control {
                        self.save(c, x, "odd", &got)?;
                        return Ok((done + k + 1, odd, scratch));
                    }
                }
            }
            done += deep;
        }
        self.sides.iter_mut().try_for_each(Side::drain)?;
        Ok((done, odd, scratch))
    }
}

/// A piece of what a GPU keeps.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Piece {
    /// Of the pool: the layer, or 0 where a page holds every layer, and the page.
    Page(usize, u64),
    /// Of the store of states: the region and the unit.
    State(usize, u64),
}

impl Piece {
    /// The piece `k` places behind this one.
    fn behind(self, k: u64) -> Self {
        match self {
            Self::Page(l, u) => Self::Page(l, u + k),
            Self::State(r, u) => Self::State(r, u + k),
        }
    }
}

/// Neighbours of what a GPU keeps, which go home together.
struct KeptPart {
    /// Its first byte on the GPU.
    at: u64,
    /// The bytes of a piece.
    one: usize,
    pieces: usize,
    /// The first of them.
    first: Piece,
}

/// **What `one` gives for each GPU of `all`, in their order, each GPU in a thread of its own.** A
/// step of 4,096 rows leaves some 2.6 GB on each of four H100s, and the cards stand idle while the
/// host compares, so it compares them side by side. No GPU is called in these threads: they read
/// its host memory.
///
/// # Errors
/// The first GPU's that gave one, by their order.
fn side_by_side<S: Send, T: Send>(
    all: impl Iterator<Item = S>,
    one: impl Fn(S) -> R<T> + Sync,
) -> R<Vec<T>> {
    std::thread::scope(|on| {
        let one = &one;
        let each: Vec<_> = all.map(|s| on.spawn(move || one(s))).collect();
        each.into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| "a thread that compares a GPU ended".to_string())?
            })
            .collect()
    })
}

/// Where a pointer moved by `k` units leads each of `used`.
fn led_to(used: &[u64], k: i64) -> Vec<u64> {
    used.iter()
        .filter_map(|u| u.checked_add_signed(k))
        .collect()
}

/// `TABLE=left` in the environment: a control by hand, in which each step brings of the block table
/// only what the session sent, in this program's order.
fn table_left() -> bool {
    std::env::var("TABLE").is_ok_and(|x| x == "left")
}

/// `NAME=number` of the environment.
fn number(name: &str, or: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|x| x.parse().ok())
        .unwrap_or(or)
}

/// The tokens in `bytes`, 8 bytes each.
fn words(bytes: &[u8]) -> Vec<i64> {
    bytes
        .chunks_exact(8)
        .map(|w| w.iter().rev().fold(0, |n, b| n << 8 | i64::from(*b)))
        .collect()
}

/// The free bytes of the `gpu`-th card of `ROCR_VISIBLE_DEVICES`, as the driver of Linux tells
/// them; none where it tells nothing, as beside the fake.
fn room(gpu: usize) -> Option<u64> {
    let ids = std::env::var("ROCR_VISIBLE_DEVICES").ok()?;
    let id = ids
        .split(',')
        .nth(gpu)?
        .trim_start_matches("GPU-")
        .to_string();
    let cards = std::fs::read_dir("/sys/class/drm")
        .ok()?
        .flatten()
        .map(|c| c.path().join("device"));
    let said = |d: &std::path::Path, f: &str| {
        std::fs::read_to_string(d.join(f))
            .ok()
            .map(|s| s.trim().to_string())
    };
    let card = cards
        .into_iter()
        .find(|d| said(d, "unique_id").is_some_and(|u| u == id))?;
    let bytes = |f: &str| said(&card, f)?.parse::<u64>().ok();
    bytes("mem_info_vram_total")?.checked_sub(bytes("mem_info_vram_used")?)
}

/// The random bytes of GPU `gpu`, the same at each call.
fn noise(gpu: usize, bytes: &mut [u8]) {
    let mut word = 0x9e37_79b9_7f4a_7c15u64 ^ gpu as u64;
    for b in bytes.chunks_mut(8) {
        word ^= word << 13;
        word ^= word >> 7;
        word ^= word << 17;
        b.copy_from_slice(&word.to_le_bytes()[..b.len()]);
    }
}

/// The probe's memory on GPU `gpu`, for `cases`.
fn side<'d>(
    gpu: usize,
    b: &'d mut Backend,
    cases: Vec<Here>,
    kept: Kept,
    home: Home,
) -> R<Side<'d>> {
    let bytes = |v: &[(u64, usize)]| v.iter().map(|o| o.1.next_multiple_of(256)).sum::<usize>();
    let mine = |c: &Here, x: usize| {
        bytes(&kept.pieces(&c.pages[x], &[&[0], &touched(&c.units[x])[..]].concat()))
    };
    let on = |c: &Here| mine(c, 0).max(mine(c, 1));
    let image = cases
        .iter()
        .map(|c| on(c) + bytes(&c.handed))
        .max()
        .unwrap_or(0);
    let left = cases
        .iter()
        .map(|c| bytes(&c.own) + on(c))
        .max()
        .unwrap_or(0)
        + (1 << 20);
    say(&format!("GPU {gpu}: a round starts with at most {image} bytes from the host and leaves at most {left}"));
    // Asked before it is taken: the server has filled the card.
    let (need, free) = (ROLL as u64, room(gpu));
    say(&format!(
        "ROOM GPU {gpu}: the probe takes {need} bytes, free are {}",
        free.map_or("not told".into(), |f| f.to_string())
    ));
    if free.is_some_and(|f| f < need) {
        return Err(format!(
            "no room on GPU {gpu}: the probe takes {need} bytes and {} are free; no round ran",
            free.unwrap_or(0)
        ));
    }
    let dev = b.probe_dev();
    dev.probe().on = false;
    let on_gpu = |dev: &mut Gpu, n: usize| {
        dev.alloc(n.next_multiple_of(256))
            .map_err(said("GPU memory"))
    };
    let host = |dev: &mut Gpu, n: usize| dev.alloc_host(n.max(256)).map_err(said("host memory"));
    let random = on_gpu(dev, ROLL)?;
    let slot = host(dev, ROLL)?;
    let mut bytes = vec![0u8; ROLL];
    noise(gpu, &mut bytes);
    dev.write_host(&slot, 0, &bytes).map_err(said("write"))?;
    let pair = (
        RawAddr::Device(random),
        RawAddr::MappedHost(slot.addr()),
        ROLL,
    );
    let event = dev.copy(0, &[pair], true).map_err(said("fill"))?;
    dev.drain().map_err(said("drain"))?;
    event
        .map_or(Ok(()), |t| dev.recycle(t))
        .map_err(|_| "recycle")?;
    let lens = |m: &Made| -> Vec<usize> {
        m.ops
            .iter()
            .filter_map(|op| {
                if let Op::Up(_, b) = op {
                    Some(b.len())
                } else {
                    None
                }
            })
            .collect()
    };
    let mut ups = vec![];
    for _ in 0..DEEP {
        let mut of = vec![];
        for c in &cases {
            let (a, b) = (lens(&c.sets[0]), lens(&c.sets[1]));
            let len = |i: usize| {
                a.get(i)
                    .copied()
                    .unwrap_or(0)
                    .max(b.get(i).copied().unwrap_or(0))
            };
            of.push(
                (0..a.len().max(b.len()))
                    .map(|i| host(dev, len(i)))
                    .collect::<R<Vec<_>>>()?,
            );
        }
        ups.push(of);
    }
    let downs = (0..DEEP).map(|_| host(dev, DOWN)).collect::<R<Vec<_>>>()?;
    let snaps = (0..DEEP).map(|_| host(dev, left)).collect::<R<Vec<_>>>()?;
    let images = (0..2).map(|_| host(dev, image)).collect::<R<Vec<_>>>()?;
    for case in &cases {
        let of = |counts: bool| {
            case.parts
                .iter()
                .filter(|p| p.counts == counts)
                .map(|p| p.hi - p.lo)
                .sum::<u64>()
        };
        let mut left: BTreeMap<&str, u64> = BTreeMap::new();
        for p in case.parts.iter().filter(|p| !p.counts) {
            *left.entry(p.name.as_str()).or_default() += p.hi - p.lo;
        }
        say(&format!(
            "case {} GPU {gpu}: storage {} bytes that count and {} left out {left:?}, pages {} and {}",
            case.name,
            of(true),
            of(false),
            case.pages[0].len(),
            case.pages[1].len()
        ));
        case.sets
            .iter()
            .for_each(|m| say(&format!("  {}", m.describe(dev))));
    }
    Ok(Side {
        gpu,
        b,
        cases,
        kept,
        random,
        images,
        ups,
        downs,
        snaps,
        home,
        plants: vec![],
        recorded: vec![],
        moves: None,
        noted: vec![],
        note_launches: 0,
        reordered: 0,
        uploads: VecDeque::new(),
    })
}

/// `cases` as each of `n` GPUs has them.
fn split(cases: Vec<Case>, n: usize) -> R<Vec<Vec<Here>>> {
    let mut out: Vec<Vec<Here>> = (0..n).map(|_| vec![]).collect();
    for (i, case) in cases.into_iter().enumerate() {
        let Case {
            name,
            sets: [zero, one],
            pages,
            buffers,
            own,
            taken,
            writes,
            floats,
            after,
            tables,
            head,
            written,
            units,
            goes_on,
            brings,
            handed,
            passes,
            ..
        } = case;
        if [
            zero.len(),
            one.len(),
            buffers.len(),
            own.len(),
            taken.len(),
            writes.len(),
            floats.len(),
            tables.len(),
        ] != [n; 8]
            || after.iter().any(|a| *a >= i)
        {
            return Err(format!(
                "{name}: not a list for each of {n} GPUs, or after a later case"
            ));
        }
        let reads = [&zero, &one].map(|s| {
            s.iter()
                .flat_map(|m| &m.ops)
                .filter(|o| matches!(o, Op::Down(..)))
                .count()
        });
        // A step reads its tokens back also when no request has one.
        let first_pass_alone = reads == [0, 0] && !passes.is_empty();
        if reads != [1, 1] && !head && !first_pass_alone {
            return Err(format!("{name}: {reads:?} readbacks on all GPUs, not one"));
        }
        let each = zero
            .into_iter()
            .zip(one)
            .zip(buffers)
            .zip(own)
            .zip(taken)
            .zip(writes)
            .zip(floats)
            .zip(tables);
        for (g, (((((((zero, one), buffers), own), taken), writes), floats), tables)) in
            each.enumerate()
        {
            let parts = parts(&own, &buffers);
            let of = |n: &(&str, usize)| {
                buffers
                    .iter()
                    .find(|b| b.0 == shared(n.0))
                    .map(|b| (b.1, b.2))
            };
            let maps = NOTED.iter().filter_map(of).collect();
            out[g].push(Here {
                name: name.clone(),
                sets: [zero, one],
                pages: pages.clone(),
                units: units.clone(),
                goes_on,
                brings,
                handed: handed.get(g).cloned().unwrap_or_default(),
                passes: passes.get(g).cloned(),
                own,
                taken,
                after: after.clone(),
                written: written.clone(),
                writes,
                floats,
                parts,
                tables,
                maps,
            });
        }
    }
    Ok(out)
}

/// **Compares each of `cases`**, which the session took in this order on the GPUs `handles`, in
/// rank order, and prints a line for each way that a round is made.
///
/// # Errors
/// A call failed, a round that must be equal was not, a control was not seen, or a size has no
/// result.
pub fn run(handles: &[Handle], cases: Vec<Case>, pages: Vec<Kept>) -> R<()> {
    let limit = Duration::from_secs(number("LIMIT", 60) as u64);
    let rounds = number("ROUNDS", 300);
    let every: Vec<String> = cases.iter().map(|c| c.name.clone()).collect();
    let asked = std::env::var("CASES").ok().filter(|c| !c.is_empty());
    let compared: Vec<String> = cases
        .iter()
        .filter(|c| !c.head)
        .map(|c| c.name.clone())
        .collect();
    let asked: Vec<String> = asked.map_or(compared.clone(), |c| {
        c.split(',').map(str::to_string).collect()
    });
    if let Some(no) = asked.iter().find(|a| !compared.contains(a)) {
        return Err(format!("no case {no}: {compared:?}"));
    }
    let moves: Vec<bool> = cases.iter().map(|c| c.moves).collect();
    let several: Vec<bool> = cases.iter().map(|c| c.several).collect();
    let said: Vec<Heard> = cases.iter().map(|c| c.words.clone()).collect();
    for c in &cases {
        say(&format!(
            "case {}: {} requests, plan {}, after {:?}",
            c.name, c.rows, c.plan, c.after
        ));
    }
    let here = split(cases, handles.len())?;
    if pages.len() != handles.len() {
        return Err("not a pool for each GPU".into());
    }
    let mut held: Vec<_> = handles.iter().map(|h| crate::shared::locked(h)).collect();
    // The GPUs' rounds are compared side by side, so each has its share of the host's threads.
    let threads =
        std::thread::available_parallelism().map_or(1, usize::from) / handles.len().max(1);
    let threads = threads.clamp(1, THREADS);
    say(&format!(
        "READERS: {threads} threads for each of {} GPUs read and compare what a round left",
        handles.len()
    ));
    let home = Home::new(threads, PIECE);
    let mut sides = vec![];
    for (g, ((h, cases), pages)) in held.iter_mut().zip(here).zip(pages).enumerate() {
        sides.push(side(
            g,
            h.as_mut().ok_or("the session gave the GPU up")?,
            cases,
            pages,
            home,
        )?);
    }
    let mut rig = Rig {
        sides,
        alone: vec![],
        planned: vec![],
    };
    rig.planned = rig.graphs();
    let clocked = number("TIMES", 0);
    if clocked > 0 {
        let timed = times(&mut rig, &every, &asked, &said, clocked);
        rig.freed()?;
        timed?;
        return Err("TIMED ALONE: nothing was compared".into());
    }
    let found = rig.link(&asked, rounds);
    let found = found
        .and_then(|()| {
            compare(
                &mut rig,
                &every,
                &asked,
                (&said, &moves, &several),
                (rounds, limit),
            )
        })
        .and_then(|()| {
            if asked.len() < compared.len() {
                return Err(format!(
                    "PARTIAL: only {asked:?} of {compared:?} were asked for"
                ));
            }
            Ok(())
        });
    // Whatever was found: a communicator does not end while a graph that captured a collective on
    // it lives, and the session knows its own alone.
    let freed = rig.freed();
    match freed {
        Ok(()) => found,
        Err(why) => Err(format!("{why}; before it: {found:?}")),
    }
}

/// The middle, the least and the most of `all`, in microseconds, as a line of [`times`] says them.
fn spread(mut all: Vec<f64>) -> R<String> {
    all.sort_by(f64::total_cmp);
    let (Some(middle), Some(least), Some(most)) = (all.get(all.len() / 2), all.first(), all.last())
    else {
        return Err("TIMES: none".into());
    };
    Ok(format!(
        "{} launches: middle {middle:.1} us, least {least:.1}, most {most:.1}",
        all.len()
    ))
}

/// How long the `steps` of set `x` take, each a case with how it is made, asked for in a row and
/// waited for once, in microseconds by the host's clock.
fn took(rig: &mut Rig<'_>, x: usize, steps: &[(usize, Mode)]) -> R<f64> {
    rig.sides.iter_mut().try_for_each(Side::drain)?;
    let start = Instant::now();
    for (k, (c, m)) in steps.iter().enumerate() {
        rig.step(*c, x, k, m)?;
    }
    for s in &mut rig.sides {
        let t = s
            .dev()
            .probe_event(0)
            .map_err(crate::probe::said("event"))?;
        s.finish(t)?;
    }
    Ok(start.elapsed().as_secs_f64() * 1e6)
}

/// **`TIMES=<n>`: how long the step of each case `asked` takes as the session's own graph**, the
/// middle, the least and the most of `n` launches a set, each waited for alone. **Nothing is
/// written into the GPU's memory for it**: no random bytes, no page brought back. Each launch is
/// what the session itself asked for in that step, its uploads with the whole block table first, on
/// the memory that the session's own steps left. So each list, place and count that a kernel reads
/// is one that this very step uploads or makes, or that a step of the session made. In the time are
/// the host's copy into the upload slots, the uploads, the graph, the way home of the words and one
/// wait: the same in two programs of one step size, so what one is quicker is the kernels'. No
/// fault is planted and nothing is compared. The words that are printed are those of the session's
/// own step, not of these launches: two programs with the same weights whose sessions agree print
/// the same.
///
/// **A drafter's passes** are timed behind their step too, a line `BEHIND`: the step with the
/// passes asked for behind it less the step alone, by turns. That is what they cost a server, whose
/// host writes their uploads while the step still runs; the passes alone hold the host's part too.
///
/// `PARTS=<case>,..`: where in a case's graph the time goes, by the graph cut behind each of its
/// launches, from the first alone to all. What a line `TO` is longer than the one before it, its
/// last launch takes in its place. A cut graph has no launch that the whole one lacks, each behind
/// the same ones as there.
fn times(rig: &mut Rig<'_>, every: &[String], asked: &[String], said: &[Heard], n: usize) -> R<()> {
    if table_left() {
        return Err("TIMES with TABLE=left: a step would read the other set's pages".into());
    }
    let parts = std::env::var("PARTS").unwrap_or_default();
    let parts: Vec<&str> = parts.split(',').filter(|c| !c.is_empty()).collect();
    if let Some(c) = parts.iter().find(|c| !asked.iter().any(|a| a == *c)) {
        return Err(format!("PARTS: {c} is no case that is asked"));
    }
    // The first launches of a set load the kernels' code.
    let turns = |n: usize| (0..n + 3).flat_map(|k| [(k >= 3, 0), (k >= 3, 1)]);
    for (c, name) in every
        .iter()
        .enumerate()
        .filter(|(_, name)| asked.contains(name))
    {
        let mut all: [Vec<f64>; 2] = [vec![], vec![]];
        for (counts, x) in turns(n) {
            let t = took(rig, x, &[(c, GRAPH)])?;
            all[x].extend(counts.then_some(t));
        }
        for (x, all) in all.into_iter().enumerate() {
            let words = &said[c][x];
            say(&format!(
                "TIME {name} set {x}, {}; words {words:?}",
                spread(all)?
            ));
        }
        let step = name
            .strip_suffix("-passes")
            .and_then(|step| every.iter().position(|e| e == step));
        if let Some(step) = step {
            let mut more: [Vec<f64>; 2] = [vec![], vec![]];
            for (counts, x) in turns(n) {
                let alone = took(rig, x, &[(step, GRAPH)])?;
                let both = took(rig, x, &[(step, GRAPH), (c, GRAPH)])?;
                more[x].extend(counts.then_some(both - alone));
            }
            for (x, more) in more.into_iter().enumerate() {
                say(&format!("BEHIND {name} set {x}, {}", spread(more)?));
            }
        }
        if parts.contains(&&name[..]) {
            times_of_parts(rig, c, name, n)?;
        }
    }
    say("TIMES END");
    Ok(())
}

/// The lines `TO` of case `c`, which is one graph on one GPU ([`times`]).
fn times_of_parts(rig: &mut Rig<'_>, c: usize, name: &str, n: usize) -> R<()> {
    let [side] = &mut rig.sides[..] else {
        return Err("PARTS: over several GPUs a cut graph may wait for another's sum".into());
    };
    let gpu = side.gpu;
    let mut pieces = side.pieces(c)?;
    let calls = pieces.pop().filter(|_| pieces.is_empty());
    let calls = calls.ok_or(format!("PARTS: {name} is more than one graph"))?;
    let mut cut = vec![];
    for (i, call) in calls.iter().enumerate() {
        let made = rig.sides[0].b.probe_capture(&calls[..=i])?;
        let fault = rig.plant(c, gpu, (0, made))?;
        cut.push((
            Mode {
                other: Some(fault),
                ..GRAPH
            },
            match call {
                ProbeCall::Pick(_) => "a product".into(),
                _ => rig.sides[0].name_of(call),
            },
            vec![],
        ));
    }
    // All cuts by turns, so that a clock that moves moves them alike.
    for k in 0..n + 3 {
        for (m, _, all) in &mut cut {
            let t = took(rig, 0, &[(c, *m)])?;
            all.extend((k >= 3).then_some(t));
        }
    }
    for (i, (_, kernel, all)) in cut.into_iter().enumerate() {
        say(&format!(
            "TO {name} launch {i} ({kernel}), {}",
            spread(all)?
        ));
    }
    Ok(())
}

/// A line of a size: what it says, how its rounds are made, how many and how deep, and whether it
/// is a control.
type Line = (String, Mode, usize, usize, bool);

/// What the single launches of a size leave for each set, and the bytes that a round compares.
type Alone = ([Vec<Left>; 2], u64);

/// **What the step of case `c` leaves, one launch at a time**, held against the session's own
/// tokens `said`, and where the list of [`SORTED`] may be planted. `None`: that is not as it must
/// be, and stands in `bad`.
fn ready(
    rig: &mut Rig<'_>,
    (c, name): (usize, &str),
    said: &Heard,
    bad: &mut Vec<String>,
) -> R<Option<Alone>> {
    rig.before(c)?;
    rig.notes(c)?;
    let (want, same) = rig.alone(c)?;
    for (g, s) in rig.sides.iter().enumerate() {
        for (n, x) in s.noted.iter().flat_map(|n| [(n, 0), (n, 1)]) {
            let all = vec![true; n.stays[x].len()];
            let maps = n.maps(x, &all);
            let stored = maps.stored(&n.then[x]);
            let left = n.maps(x, &n.stays[x]).stored(n.of(&want[x][g].memory));
            say(&format!("NOTED {name} set {x} GPU {g}: the single launches store {stored} maps in {}, and {left} of them are there behind the step", n.name));
            // With none stored two rounds that both noted nothing would be alike.
            if KERNELS_RUN && (stored > 0) != maps.is_due() {
                bad.push(format!(
                    "{name} set {x} GPU {g}: {stored} maps are stored in {}",
                    n.name
                ));
            }
        }
    }
    let host = |x: usize| {
        want[x]
            .iter()
            .map(|l| &l.host)
            .find(|h| !h.is_empty())
            .map(|h| words(h))
    };
    let of_passes = rig.sides[0].cases[c].passes.is_some();
    let are = |x: usize, heard: &[(usize, i64)]| words_are(host(x).as_deref(), heard, of_passes);
    let right = [0, 1].map(|x| are(x, &said[x]));
    // The last token another one: it has to be missed. Of a step over draft tokens the words behind
    // a rejected one are nobody's, and none is asked.
    for (x, words) in said.iter().enumerate() {
        let mut other = words.clone();
        if let Some((place, w)) = other.last_mut() {
            *w = host(x).and_then(|h| h.get(*place).copied()).unwrap_or(0) ^ 1;
            if are(x, &other) {
                return Err(format!(
                    "{name} set {x}: planted: another last token was taken for the session's"
                ));
            }
        }
    }
    let asked_at = |x: usize| said[x].iter().map(|w| w.0).collect::<Vec<_>>();
    say(&format!(
        "WORDS {name}: heard by the clients and asked, by their places on the host: {:?} and {:?}",
        asked_at(0),
        asked_at(1)
    ));
    // What the two sets upload differs, or their results never could. Asked with no kernel run.
    for s in &rig.sides {
        let ups = |x: usize| s.cases[c].sets[x].ups().collect::<Vec<_>>();
        if ups(0) == ups(1) {
            return Err(format!("{name} GPU {}: both sets upload the same", s.gpu));
        }
    }
    let apart = want[0] != want[1];
    say(&format!(
        "{name}: three rounds of single launches equal: {same}; their tokens are the session's: {right:?}; the sets differ: {apart}"
    ));
    let whole = rig.written(c, &want)?;
    if !same || (KERNELS_RUN && (right != [true; 2] || !apart || !whole)) {
        bad.push(format!("{name}: the single launches"));
        return Ok(None);
    }
    let compared: u64 = rig
        .sides
        .iter()
        .map(|s| {
            let left: u64 = s.cases[c]
                .parts
                .iter()
                .filter(|p| !p.counts)
                .map(|p| p.hi - p.lo)
                .sum();
            s.regions(c, 0).iter().map(|r| r.1 as u64).sum::<u64>() - left
        })
        .sum();
    for (s, want) in rig.sides.iter_mut().zip(&want[1]) {
        s.moves = None;
        if let Some([list, ..]) = SORTED.filter(|_| s.cases[c].passes.is_some()) {
            let left: u64 = s.cases[c]
                .parts
                .iter()
                .filter(|p| has_role(&p.name, list))
                .map(|p| p.hi - p.lo)
                .sum();
            say(&format!("LEFT OUT {name} GPU {}: the list {list} of a drafter's passes, {left} bytes: they share it, so behind the last one's entries lie older ones in the order of that run; what the experts make of each is compared", s.gpu));
        }
        if let Some(l) = s.list(c)? {
            let moves = l.of(&want.memory).to_plant()?;
            s.moves = Some(moves);
            let at = moves
                .map(|m| m.map_or("nowhere".into(), |m| format!("{m:?}")))
                .join(", ");
            say(&format!(
                "LIST {name} GPU {}: {} places in {} blocks, compared by the entries of each owner; planted at [{at}]",
                s.gpu,
                l.bytes / 4,
                l.owners.1 / 4
            ));
        }
    }
    Ok(Some((want, compared)))
}

/// How many of the tokens that clients `heard` stand at their places on the `host`, and the first
/// that do not: place, heard, found.
fn alike(host: &[u8], heard: &[(usize, i64)]) -> String {
    let host = words(host);
    let odd: Vec<_> = heard
        .iter()
        .map(|(at, w)| (*at, *w, host.get(*at).copied()))
        .filter(|x| x.2 != Some(x.1))
        .collect();
    format!(
        "{} of {} tokens are the session's; the others (place, heard, found): {:?}",
        heard.len() - odd.len(),
        heard.len(),
        &odd[..odd.len().min(12)]
    )
}

/// **`LOOK=1`: where a size whose single launches are not the session's step parts from it**, with
/// no round compared. For each set, once over random bytes and once over zeros in all that no step
/// wrote: the tokens of each step before it, launched one at a time; its own, by its launches and
/// by its graph; which of its rows stay unwritten; and where graph and launches differ. For whoever
/// has such a size on a card.
fn look(rig: &mut Rig<'_>, (c, name): (usize, &str), said: &[Heard]) -> R<()> {
    for (what, zeros) in [("random bytes", false), ("zeros", true)] {
        rig.sides.iter_mut().try_for_each(|s| s.fill(zeros))?;
        rig.before_and(c, |rig, i, x| {
            for s in &mut rig.sides {
                let host = s.brought(i, x)?;
                if !host.is_empty() && !said[i][x].is_empty() {
                    say(&format!(
                        "LOOK {name} set {x}, over {what}, before it {}: {}",
                        s.cases[i].name,
                        alike(&host, &said[i][x])
                    ));
                }
            }
            Ok(())
        })?;
        for (x, heard) in said[c].iter().enumerate() {
            let t = rig.round(
                c,
                x,
                0,
                &Mode {
                    nothing: true,
                    ..ALONE
                },
            )?;
            let idle = rig.left(c, x, 0, t)?;
            let mut both = vec![];
            for (how, m) in [("one at a time", &ALONE), ("by its graph", &GRAPH)] {
                let t = rig.round(c, x, 0, m)?;
                let got = rig.left(c, x, 0, t)?;
                if let Some(l) = got.iter().find(|l| !l.host.is_empty()) {
                    say(&format!(
                        "LOOK {name} set {x}, over {what}, {how}: {}",
                        alike(&l.host, heard)
                    ));
                }
                let odds = rig.differ(c, x, &idle, &got)?;
                rig.sides
                    .iter()
                    .zip(&odds)
                    .for_each(|(s, o)| s.tell_unwritten(c, x, o, &format!("over {what}, {how}")));
                both.push(got);
            }
            let odd = rig.differ(c, x, &both[0], &both[1])?;
            say(&format!(
                "LOOK {name} set {x}, over {what}: the graph leaves what its launches leave: {}",
                !odd.iter().any(Odd::is_odd)
            ));
            rig.tell(c, x, &odd, "the graph and its launches");
        }
    }
    rig.sides.iter_mut().try_for_each(|s| s.fill(false))
}

/// Runs the `lines` of the size `name`, and says each. What was not as it must be goes to `bad`.
fn run_lines(
    rig: &mut Rig<'_>,
    (c, name): (usize, &str),
    (want, compared): &Alone,
    lines: Vec<Line>,
    limit: Duration,
    bad: &mut Vec<String>,
) -> R<()> {
    for (what, m, n, deep, control) in lines {
        let from = Instant::now();
        rig.sides.iter_mut().for_each(|s| s.reordered = 0);
        let (done, odd, scratch) = rig.rounds(c, &m, want, (n, limit), deep)?;
        let ms = from.elapsed().as_secs_f64() * 1e3 / done.max(1) as f64;
        let end = if control {
            format!("SEEN {odd} of {done}")
        } else {
            format!("ODD {odd} of {done}")
        };
        say(&format!(
            "LINE {name} | {what} | {end} | {compared} bytes a round | scratch differs in {scratch} | {ms:.2} ms a round"
        ));
        for s in rig.sides.iter().filter(|s| !control && s.moves.is_some()) {
            // Without it a rule that leaves the order open was never asked.
            say(&format!(
                "REORDERED {name} | {what} | GPU {}: the sorted list in {} of {done} rounds",
                s.gpu, s.reordered
            ));
        }
        // The program makes this one's fault by a copy, so a fake GPU shows it, too.
        let shown = control && (KERNELS_RUN || what.starts_with("copied: "));
        let least = if KERNELS_RUN && what.starts_with("the graph, four") {
            n.max(LEAST)
        } else {
            n
        };
        if !is_as_due((control, shown), (odd, done), least) {
            bad.push(format!("{name}: {what}"));
        }
        if !control && odd > 0 {
            return Err(format!("STOPPED at an odd round: {bad:?}"));
        }
    }
    Ok(())
}

/// The sizes `asked` of `every`: **first each one's graph against its launches, then the controls
/// of each**, so that a planted fault after which a GPU waits for ever costs no comparison; `said`
/// are the session's tokens of each, `moves` as in [`Case`].
fn compare(
    rig: &mut Rig<'_>,
    every: &[String],
    asked: &[String],
    (said, moves, several): (&[Heard], &[bool], &[bool]),
    (rounds, limit): (usize, Duration),
) -> R<()> {
    let mut bad: Vec<String> = vec![];
    // The sizes whose graph is right, the last one's launches still at hand.
    let (mut right, mut last) = (vec![], None);
    let (mut first, mut unread) = (true, vec![]);
    let named = others_named(&std::env::var("OTHERS").unwrap_or_default(), asked)?;
    // The sizes in which a table is kept on one GPU alone: all, or those that are named.
    let on_one = others_named(&std::env::var("ON_ONE_GPU").unwrap_or("all".into()), asked)?;
    for (c, name) in every.iter().enumerate().filter(|(_, n)| asked.contains(n)) {
        let failed = bad.len();
        // The one before goes first: two sizes' together may have no room.
        drop(last.take());
        if std::env::var_os("LOOK").is_some() {
            look(rig, (c, name), said)?;
            bad.push(format!("{name}: looked at, not compared"));
            continue;
        }
        let Some(alone) = ready(rig, (c, name), &said[c], &mut bad)? else {
            continue;
        };
        let queued = Mode {
            waits: false,
            ..ALONE
        };
        let lines = vec![
            ("the graph, four queued".into(), GRAPH, rounds, DEEP, false),
            (
                "the graph, one round at a time".into(),
                GRAPH,
                rounds / 3,
                1,
                false,
            ),
            (
                "its launches with no wait, four queued".into(),
                queued,
                rounds / 3,
                DEEP,
                false,
            ),
        ];
        run_lines(rig, (c, name), &alone, lines, limit, &mut bad)?;
        if bad.len() == failed {
            right.push((c, name));
        }
        last = Some((c, alone));
    }
    say(&format!(
        "THE GRAPHS of {} of {} sizes are right: {:?}; their controls follow",
        right.len(),
        asked.len(),
        right.iter().map(|x| x.1).collect::<Vec<_>>()
    ));
    let mut good: Vec<String> = vec![];
    for (c, name) in right.into_iter().rev() {
        let alone = match last.take().filter(|l| l.0 == c) {
            Some((_, alone)) => alone,
            // Made once more, for all sizes' together have no room on the host. The lines were said
            // before, and a graph that is right against the first has to be so against these.
            None => {
                let mut why = vec![];
                let made = quietly(|| ready(rig, (c, name), &said[c], &mut why))?;
                let Some(alone) = made.filter(|_| why.is_empty()) else {
                    return Err(format!(
                        "{name}: its single launches, made once more, are not as before: {why:?}"
                    ));
                };
                let (_, odd, _) = rig.rounds(c, &GRAPH, &alone.0, (2, limit), 1)?;
                if odd > 0 {
                    return Err(format!(
                        "{name}: its graph is not right against the launches made once more"
                    ));
                }
                alone
            }
        };
        let want = &alone.0;
        let failed = bad.len();
        let mut lines: Vec<Line> = vec![];
        // A launch may read or write a place that nothing that counts depends on, and its fault
        // would show nothing: such a place is told and left.
        type Make = fn(&mut Side<'_>, usize, usize) -> R<Option<Changed>>;
        let faults: [(&str, Make); 3] = [
            ("one pointer moved by a row", |s, c, nth| s.moved(c, nth)),
            ("one launch left out", |s, c, nth| s.without(c, nth)),
            ("two launches changed for one another", |s, c, nth| {
                s.swapped(c, nth)
            }),
        ];
        // Over more than two GPUs the first kind alone is planted on each. A sum of four has a
        // fixed number of places for the recordings of a size (96 for 9 to 32 rows, a graph of four
        // layers takes 8), and behind them NCCL's own sum is recorded: with all three kinds on each
        // GPU the last faults would be in graphs of other sums than the server's.
        let few = rig.sides.len() > 2;
        if few {
            say(&format!(
                "PLANTED ON GPU 0 ALONE {name}: {} and {}",
                faults[1].0, faults[2].0
            ));
        }
        let each = (0..rig.sides.len()).flat_map(|g| {
            faults
                .into_iter()
                .take(if few && g > 0 { 1 } else { 3 })
                .map(move |f| (g, f))
        });
        for (g, (what, make)) in each {
            let of = if rig.sides.len() > 1 {
                format!(" on GPU {g}")
            } else {
                String::new()
            };
            let (mut seen, mut tried) = (None, 0);
            for nth in 0..PLACES {
                let Some(graph) = make(&mut rig.sides[g], c, nth)? else {
                    break;
                };
                tried += 1;
                let m = Mode {
                    other: Some(rig.plant(c, g, graph)?),
                    ..GRAPH
                };
                let (done, odd, _) = if KERNELS_RUN {
                    rig.rounds(c, &m, want, (2, limit), 1)?
                } else {
                    (0, 0, 0)
                };
                if odd == done {
                    seen = Some(m);
                    break;
                }
                say(&format!("BLIND {name}: {what} there on GPU {g} changes nothing that counts, seen {odd} of {done}; the next place"));
            }
            // With none the size has no result, and the sizes after it are still asked.
            match seen {
                Some(m) => lines.push((format!("control: {what}{of}"), m, FAULTS, 1, true)),
                None => bad.push(format!("{name}: {what} on GPU {g} is seen at none of the {tried} places that were tried, {PLACES} at the most")),
            }
        }
        if rig.sides.len() > 1 {
            let last = rig.sides.len() - 1;
            match rig.sides[last].late(c)? {
                Some(graph) => {
                    let what =
                        format!("control: a collective's half behind the next call on GPU {last}");
                    lines.push((
                        what,
                        Mode {
                            other: Some(rig.plant(c, last, graph)?),
                            ..GRAPH
                        },
                        FAULTS,
                        1,
                        true,
                    ));
                }
                // The first pass alone may send nothing between the GPUs. A step of the model
                // always does.
                None if rig.sides[last].cases[c].passes.is_some() => {
                    say(&format!(
                        "NO COLLECTIVE {name}: on GPU {last} none has a kernel behind it, so none is planted late"
                    ));
                }
                None => {
                    return Err(format!(
                        "{name}: no collective with a kernel behind it on GPU {last}"
                    ))
                }
            }
            // With one request the rows may stay as they are.
            if several[c] {
                // On the first GPU that keeps pages.
                let stores = rig.sides[0].kept.pages.0.len();
                let g = rig
                    .sides
                    .iter()
                    .position(|s| (0..stores).any(|p| s.holds((false, p))))
                    .ok_or("no pages")?;
                let made = rig.sides[g].again(c)?;
                let m = Mode {
                    other: Some(rig.plant(c, g, made)?),
                    ..GRAPH
                };
                lines.push((
                    format!("control: the KV write again behind a call that writes over its rows on GPU {g}"),
                    m,
                    FAULTS,
                    1,
                    true,
                ));
            }
        }
        if rig
            .sides
            .iter()
            .any(|s| !s.kept.recurrent_states.is_empty())
        {
            // A request that begins gets a state of zeros each time, and one whose state goes into
            // another unit finds the old one again, so a second launch leaves the same.
            let in_place = |x: &Vec<Moves>| x.iter().any(Moves::in_place);
            if rig.sides[0].cases[c].units.iter().all(in_place) {
                let m = Mode {
                    twice: true,
                    ..GRAPH
                };
                lines.push((
                    "control: the graph launched twice".into(),
                    m,
                    FAULTS,
                    1,
                    true,
                ));
            } else {
                say(&format!(
                    "SAME {}: in a set no state is changed in place, so the graph launched twice leaves the same states",
                    every[c]
                ));
            }
        }
        // Those that this plan has. A request that begins reads no unit, so where all begin,
        // another word in that table changes nothing.
        let case = &rig.sides[0].cases[c];
        // The tables that any GPU gets.
        let given: BTreeSet<&str> = rig
            .sides
            .iter()
            .flat_map(|s| s.cases[c].tables.iter().map(|t| t.0.as_str()))
            .collect();
        let has = |n: &&str| given.iter().any(|t| is_table(t, n)) && (*n != READ || case.goes_on);
        let tables: Vec<&str> = STATE.into_iter().filter(has).collect();
        let brought: &[&str] = if case.brings { &BROUGHT } else { &[] };
        let ways = on_the_way(given.iter().copied())?;
        let stores = rig.sides[0].kept.pages.0.len();
        let there = |n: &&str| *n != KEPT_1[0] || given.iter().any(|t| is_table(t, n));
        let second: Vec<&str> = [KEPT_1[0], KEPT_1[1], BOTH_1]
            .into_iter()
            .filter(|n| stores > 1 && there(n))
            .collect();
        let (kept, both) = if case.brings {
            (KEPT_BROUGHT, BOTH_BROUGHT)
        } else {
            (KEPT, BOTH)
        };
        let usual = [kept[0], kept[1], both]
            .into_iter()
            .chain(second)
            .chain(tables);
        let mut names: Vec<&'static str> = usual
            .chain(brought.iter().copied())
            .chain(ways.iter().copied())
            .collect();
        let of_passes = case.passes.is_some();
        if of_passes {
            // A drafter's passes have tables of their own, all in one block: each is kept from the
            // other set. The names live as long as the program.
            names = given
                .iter()
                .map(|t| &*Box::leak((*t).to_string().into_boxed_str()))
                .collect();
        }
        if case.brings {
            // What a control does not keep is told: such a step has tables that no other has.
            let all: Vec<String> = given.iter().map(|t| (*t).to_string()).collect();
            for name in all.iter().filter(|n| !names.iter().any(|k| is_table(n, k))) {
                let (given, apart) = (
                    rig.is_given(c, name)?,
                    rig.sides.iter().any(|s| s.apart(c, name)),
                );
                say(&format!(
                    "NOT KEPT {}: {name}, given to a launch: {given}, another one in the two sets: {apart}",
                    every[c]
                ));
            }
        }
        for name in names {
            // Nor does one that no launch is given: a step over draft tokens asks of each request
            // that it has a state, and tells its kernels nothing of it.
            if !rig.is_given(c, name)? {
                if !of_passes && !MAY_STAY_UNREAD.contains(&name) {
                    return Err(format!("{}: {name} is given to no launch", every[c]));
                }
                say(&format!(
                    "NOT READ {}: {name} is given to no launch, so a replay that kept it leaves the same",
                    every[c]
                ));
                continue;
            }
            // One request has its rows from the first on, in every set.
            let can = match name {
                BOTH | BOTH_1 | BOTH_BROUGHT => moves[c],
                name if ways.contains(&name) => rig.sides.iter().any(|s| s.way_apart(c, name)),
                name => rig.sides.iter().any(|s| s.apart(c, name)),
            };
            let x = match listed_in(name) {
                Some(table) => {
                    let [zero, one] =
                        [0, 1].map(|x| rig.sides[0].numbers(c, x, &table).unwrap_or_default());
                    let x = seen_in([&zero, &one]);
                    say(&format!(
                        "LISTED {}: {table} says {zero:?} in set 0 and {one:?} in set 1, so {name} is kept in set {x}",
                        every[c]
                    ));
                    x
                }
                None => 1,
            };
            if can {
                // Set 0 may have a request less: then a start of set 1's last one is that of a row
                // without a request there.
                let m = Mode {
                    stale: Some((name, None)),
                    only: Some(x),
                    ..GRAPH
                };
                lines.push((
                    format!("control: {name} kept from the other set, in set {x}"),
                    m,
                    FAULTS,
                    1,
                    true,
                ));
                // Each GPU reads its own copy of the table, so one that keeps it alone has to be
                // seen, too.
                for g in (0..rig.sides.len())
                    .filter(|_| rig.sides.len() > 1 && on_one.contains(&every[c]))
                {
                    let m = Mode {
                        stale: Some((name, Some(g))),
                        only: Some(x),
                        ..GRAPH
                    };
                    lines.push((
                        format!(
                            "control: {name} kept from the other set on GPU {g} alone, in set {x}"
                        ),
                        m,
                        FAULTS,
                        1,
                        true,
                    ));
                }
            } else if [BOTH, BOTH_1, BOTH_BROUGHT].contains(&name) {
                let both = name.replace('+', " and ");
                say(&format!("SAME {}: {both} put every row in the same place of its request in both sets, so the two together are not planted here", every[c]));
            } else {
                say(&format!(
                    "SAME {}: {name} in both sets: a replay that kept it would not be seen here",
                    every[c]
                ));
            }
        }
        if rig.sides.len() > 1 && !on_one.contains(&every[c]) {
            say(&format!(
                "NOT PLANTED ON ONE GPU {}: a table of the other set on one GPU alone (ON_ONE_GPU names the sizes)",
                every[c]
            ));
        }
        // Which pages a step reads and writes is said by a table a store, and the steps of a plan
        // with two have to follow both.
        for s in (0..stores).filter(|_| stores > 1) {
            // A drafter keeps its rows in one of them, and its launches are given no table of
            // another; its first pass alone none. Which launch has to have one, the plan was asked
            // before ([`crate::guard::without_places`]).
            if of_passes && !rig.is_given_pages(c, s)? {
                say(&format!("NOT READ {}: the block table of store {s} is given to no launch, so a replay by another one leaves the same", every[c]));
                continue;
            }
            if model::STORES_OF_BLOCKS.contains(&s) && !rig.reads_blocks(c, s) {
                say(&format!("NOT POSSIBLE HERE {name}: the block table of store {s}: set 1 ends no block of several tokens, so nobody reads it"));
                continue;
            }
            let m = Mode {
                others_pages: Some(s),
                only: Some(1),
                ..GRAPH
            };
            lines.push((
                format!("control: the block table of store {s} is the other set's, in set 1"),
                m,
                FAULTS,
                1,
                true,
            ));
        }
        let m = Mode {
            over: true,
            ..GRAPH
        };
        lines.push((
            "copied: a round's way home behind the next one's start: the first of a pair odd, the second not".into(),
            m,
            FAULTS,
            DEEP,
            true,
        ));
        let on: Vec<Vec<String>> = rig
            .sides
            .iter()
            .map(|s| s.planted(c, 1).into_iter().map(|p| p.what).collect())
            .collect();
        let mut plants: Vec<String> = vec![];
        for what in on.iter().flatten() {
            if !plants.contains(what) {
                plants.push(what.clone());
            }
        }
        if rig.sides.iter().any(|s| s.moves.is_some()) {
            for what in MOVED.iter().filter(|w| !plants.iter().any(|p| p == *w)) {
                say(&format!(
                    "NOT POSSIBLE HERE {name}: {what}: on no GPU has the list such places"
                ));
            }
        }
        rig.sides
            .iter_mut()
            .for_each(|s| s.plants.clone_from(&plants));
        for (i, what) in plants.iter().enumerate() {
            let m = Mode {
                plant: Some(i),
                only: Some(1),
                ..GRAPH
            };
            let has: Vec<usize> = (0..on.len()).filter(|g| on[*g].contains(what)).collect();
            let on = if has.len() == on.len() {
                "every GPU".into()
            } else {
                format!("GPU {has:?}, which has it")
            };
            let bytes = if what.starts_with("an entry") {
                String::new()
            } else {
                format!("{PLANTED} bytes at ")
            };
            lines.push((
                format!("copied: {bytes}{what} behind the graph, on {on}"),
                m,
                DEEP,
                DEEP,
                true,
            ));
        }
        run_lines(rig, (c, name), &alone, lines, limit, &mut bad)?;
        // Of its own accord for the first size that leaves room for its controls, of those that are
        // named if some are, and for each whose plan keeps a state of a request: a read of the
        // whole pool takes seconds.
        let keeps = rig
            .sides
            .iter()
            .any(|s| !s.kept.recurrent_states.is_empty());
        if first
            && (named.is_empty() || named.contains(name))
            && rig.sides.iter().all(|s| s.others(c))
        {
            first = false;
            bad.extend(rig.strangers(c, true)?);
        } else if keeps || named.contains(name) {
            bad.extend(rig.strangers(c, false)?);
        } else {
            unread.push(name.clone());
            say(&format!(
                "NOT LOOKED AT {name}: whether its graph leaves the pages of other requests (OTHERS asks for it)"
            ));
        }
        if bad.len() == failed {
            good.push(name.clone());
        }
    }
    if rig.sides.len() > 1 && on_one.is_empty() {
        bad.push(
            "a table of the other set on one GPU alone: ON_ONE_GPU names no size for it".into(),
        );
    }
    if first {
        let why = "the controls of the round over others' memory: no size leaves room for them";
        // Of a part of the sizes that may be so: a step with every request that the store has room
        // for leaves none.
        if std::env::var("STEPS").is_ok_and(|s| !s.is_empty()) {
            say(&format!("NOT TRIED: {why}"));
        } else {
            bad.push(why.into());
        }
    }
    let missing: Vec<&String> = asked.iter().filter(|a| !good.contains(a)).collect();
    if !unread.is_empty() {
        say(&format!(
            "NOT LOOKED AT: other requests' pages behind the graphs of {} sizes: {unread:?}",
            unread.len()
        ));
    }
    say(&format!(
        "COMPARED {} of {} sizes: {good:?}; without a result: {missing:?}; not as it must be: {bad:?}",
        good.len(),
        asked.len()
    ));
    if bad.is_empty() && missing.is_empty() && !good.is_empty() {
        Ok(())
    } else {
        Err(format!("not every size has a result: {missing:?}, {bad:?}"))
    }
}
