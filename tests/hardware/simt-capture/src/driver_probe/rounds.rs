//! **Rounds of copies against a model in the host's memory.** A round draws a list of copies,
//! applies it to two plain vectors (what the host's pinned memory and the GPU's memory have to
//! hold) and hands the same list to the driver. Then **every byte of both memories** is held
//! against the vectors, so a lost piece, a piece of another place and a write into the room beside
//! a piece all show, each by its name.
//!
//! The first half of the host's memory gets new random bytes before each round and no copy writes
//! it. Copies to the host go to the second half. So what is stale never equals what is right.
use std::time::{Duration, Instant};

/// Which memory a place is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Gpu,
    Host,
}

/// One copy of `n` bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Move {
    pub to: (Side, usize),
    pub from: (Side, usize),
    pub n: usize,
}

/// Copies that are handed over together on one stream: by one call for a list, or each by a call of
/// its own.
#[derive(Clone, Debug)]
pub struct Group {
    pub stream: u32,
    pub list: bool,
    pub moves: Vec<Move>,
}

/// **The two memories of a case and the driver's calls between them.** The probe's is the runtime
/// of `std/drivers`; the tests' is a pretend GPU that can be told to lie.
pub trait Memories {
    /// Frees the host's memory and allocates it again; its bytes are lost.
    fn renew(&mut self) -> Result<(), String>;
    /// The host writes `bytes` at the start of its memory. Nothing runs.
    fn write(&mut self, bytes: &[u8]) -> Result<(), String>;
    /// Queues one copy on `stream`.
    fn one(&mut self, stream: u32, m: &Move) -> Result<(), String>;
    /// Queues a list, as a server does with the pieces of its pages.
    fn list(&mut self, stream: u32, moves: &[Move]) -> Result<(), String>;
    /// What `stream` gets from here on waits on the GPU for all that the other stream has.
    fn behind(&mut self, stream: u32) -> Result<(), String>;
    /// The host waits for both streams.
    fn settle(&mut self) -> Result<(), String>;
    /// All bytes of one memory. Nothing runs.
    fn look(&mut self, side: Side, out: &mut [u8]) -> Result<(), String>;
}

/// A small seeded generator (SplitMix64).
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// A number below `n`, which is not 0.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut v = vec![0; n];
        for c in v.chunks_mut(8) {
            c.copy_from_slice(&self.next().to_le_bytes()[..c.len()]);
        }
        v
    }
    fn shuffled(&mut self, n: usize) -> Vec<usize> {
        let mut v: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            v.swap(i, self.below(i + 1));
        }
        v
    }
}

/// What a case's rounds are made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The pieces of pages from the host to the GPU.
    Up,
    /// New bytes to the GPU by one copy, then the pieces from there to the host.
    Down,
    /// New bytes to the GPU by one copy, then pieces from one place of the GPU to another.
    Within,
    /// 8 to 40 groups as a server's steps make them, on two streams that wait for one another:
    /// lists of pieces up and down, single states, a step's words, its tokens, copies on the GPU.
    Among,
    /// 64 copies of 1 byte to the mix's one length, in all three directions, each at any byte.
    Any,
    /// Whole pages of so many layers, up or down: a piece in the store of each layer, the stores at
    /// one distance, and side by side on the host. A list has its pages in an order by chance, from
    /// and to places by chance.
    Rows { layers: usize, up: bool },
}

/// One case.
#[derive(Clone, Copy, Debug)]
pub struct Case {
    pub name: &'static str,
    pub kind: Kind,
    /// The bytes of a page's pieces, one after the other and over again.
    pub mix: &'static [usize],
    /// Pieces a round, and the most that go in one list.
    pub pieces: usize,
    pub most: usize,
    /// The host's memory is freed and allocated again before each round.
    pub renew: bool,
}

/// The bytes that a server copies one by one: a state of a recurrent layer, a convolution's, a
/// step's words, its tokens.
const SINGLES: [usize; 6] = [2 << 20, 48 << 10, 32 << 10, 4 << 10, 1 << 10, 256];
/// The room that a piece may have behind it.
const ROOMS: [usize; 3] = [0, 256, 4096];

/// `n` on the next multiple of 256, on which every buffer begins.
fn up256(n: usize) -> usize {
    n.next_multiple_of(256)
}

impl Case {
    fn piece(&self, i: usize) -> usize {
        self.mix[i % self.mix.len()]
    }
    /// The bytes of the GPU's memory in this case. The host's has twice as many.
    pub fn half(&self) -> usize {
        let laid: usize = (0..self.pieces).map(|i| up256(self.piece(i))).sum();
        match self.kind {
            Kind::Up | Kind::Down => laid + self.pieces * 4096,
            Kind::Within => 2 * (laid + self.pieces * 4096),
            Kind::Among => (3 * laid + self.pieces * 4096).max(8 << 20),
            Kind::Any => 6 * self.piece(0),
            // One store more than the pages have layers, which no page names.
            Kind::Rows { layers, .. } => (layers + 1) * self.store(),
        }
    }

    /// The pages of a round's lists, for [`Kind::Rows`], and the bytes of a layer's store: half as
    /// many places again.
    fn pages(&self, layers: usize) -> usize {
        self.pieces / layers
    }
    /// The bytes from store to store in the GPU's memory, for [`Kind::Rows`]; all of the memory in
    /// every other case.
    pub fn store(&self) -> usize {
        match self.kind {
            Kind::Rows { layers, .. } => self.pages(layers) * 3 / 2 * self.piece(0),
            _ => self.half(),
        }
    }

    /// The pieces of whole pages, layer by layer: near places by chance in the stores, and far ones
    /// on the host.
    fn whole_pages(&self, rng: &mut Rng, layers: usize, up: bool) -> Vec<Move> {
        let (n, places) = (self.piece(0), self.pages(layers) * 3 / 2);
        let (near, far) = (rng.shuffled(places), rng.shuffled(places));
        let begin = if up { 0 } else { self.half() };
        (0..self.pages(layers) * layers)
            .map(|i| {
                let (page, layer) = (i / layers, i % layers);
                let gpu = (Side::Gpu, layer * self.store() + near[page] * n);
                let host = (Side::Host, begin + (far[page] * layers + layer) * n);
                let (to, from) = if up { (gpu, host) } else { (host, gpu) };
                Move { to, from, n }
            })
            .collect()
    }

    /// The faults that are planted in this case.
    pub fn plants(&self) -> &'static [Plant] {
        match self.kind {
            Kind::Rows { up: true, .. } => &ROW_PLANTS,
            _ => &PLANTS,
        }
    }

    /// `sizes` laid one behind the other from `at`, in an order by chance, with room between them
    /// if `apart`.
    fn laid(rng: &mut Rng, sizes: &[usize], mut at: usize, apart: bool) -> Vec<usize> {
        let mut places = vec![0; sizes.len()];
        for i in rng.shuffled(sizes.len()) {
            places[i] = at;
            at += up256(sizes[i]);
            if apart {
                at += ROOMS[rng.below(ROOMS.len())];
            }
        }
        places
    }

    /// The pieces of a list, near on the side they come from and apart on the other.
    fn pieces(rng: &mut Rng, sizes: &[usize], to: (Side, usize), from: (Side, usize)) -> Vec<Move> {
        let far = Case::laid(rng, sizes, to.1, true);
        let near = Case::laid(rng, sizes, from.1, false);
        (0..sizes.len())
            .map(|i| Move {
                to: (to.0, far[i]),
                from: (from.0, near[i]),
                n: sizes[i],
            })
            .collect()
    }

    /// The groups of one round.
    pub fn plan(&self, rng: &mut Rng) -> Vec<Group> {
        use Side::{Gpu, Host};
        let half = self.half();
        let sizes: Vec<usize> = (0..self.pieces).map(|i| self.piece(i)).collect();
        let fresh = Move {
            to: (Gpu, 0),
            from: (Host, 0),
            n: half,
        };
        let s = rng.below(2) as u32;
        let whole = |moves: Vec<Move>| {
            moves
                .chunks(self.most.max(1))
                .map(|c| Group {
                    stream: s,
                    list: self.most > 0,
                    moves: c.to_vec(),
                })
                .collect::<Vec<_>>()
        };
        let first = || Group {
            stream: s,
            list: false,
            moves: vec![fresh],
        };
        match self.kind {
            Kind::Up => whole(Case::pieces(rng, &sizes, (Gpu, 0), (Host, 0))),
            Kind::Down => {
                let down = Case::pieces(rng, &sizes, (Host, half), (Gpu, 0));
                std::iter::once(first()).chain(whole(down)).collect()
            }
            Kind::Within => {
                let within = Case::pieces(rng, &sizes, (Gpu, half / 2), (Gpu, 0));
                std::iter::once(first()).chain(whole(within)).collect()
            }
            Kind::Rows { layers, up: true } => whole(self.whole_pages(rng, layers, true)),
            Kind::Rows { layers, up: false } => {
                let down = self.whole_pages(rng, layers, false);
                std::iter::once(first()).chain(whole(down)).collect()
            }
            Kind::Among => self.among(rng, half),
            Kind::Any => (0..64)
                .map(|i| Group {
                    stream: s,
                    list: false,
                    moves: vec![any(rng, half, self.piece(0), if i == 63 { 32 } else { 1 })],
                })
                .collect(),
        }
    }

    fn among(&self, rng: &mut Rng, half: usize) -> Vec<Group> {
        use Side::{Gpu, Host};
        let mut stream = 0;
        (0..8 + rng.below(33))
            .map(|_| {
                stream ^= rng.below(2) as u32;
                let count = 1 + rng.below(self.pieces);
                let sizes: Vec<usize> = (0..count).map(|i| self.piece(i)).collect();
                let near: usize = sizes.iter().map(|&n| up256(n)).sum();
                let (a, b) = (
                    rng.below((half - near - count * 4096) / 256 + 1) * 256,
                    rng.below((half - near) / 256 + 1) * 256,
                );
                let one = SINGLES[rng.below(SINGLES.len())];
                let single = |to, from| (false, vec![Move { to, from, n: one }]);
                let mut at = |room: usize| rng.below((room - one) / 256 + 1) * 256;
                let (p, q, r, t) = (at(half), at(2 * half), at(half / 2), at(half / 2));
                let (list, moves) = match rng.below(6) {
                    // A list goes up from the half that the host wrote or from the one that the GPU
                    // did.
                    0 => (true, Case::pieces(rng, &sizes, (Gpu, a), (Host, b))),
                    1 => (true, Case::pieces(rng, &sizes, (Gpu, a), (Host, half + b))),
                    2 => (true, Case::pieces(rng, &sizes, (Host, half + a), (Gpu, b))),
                    3 => single((Gpu, p), (Host, q)),
                    4 => single((Host, half + p), (Gpu, r)),
                    // From a place of its own: at one distance for all, a copy inside an earlier
                    // one would bring what is there.
                    _ => single((Gpu, r), (Gpu, half / 2 + t)),
                };
                Group {
                    stream,
                    list,
                    moves,
                }
            })
            .collect()
    }
}

/// A copy of `least` to `most` bytes at any byte, any way but from the host to the host.
fn any(rng: &mut Rng, half: usize, most: usize, least: usize) -> Move {
    use Side::{Gpu, Host};
    let bits = rng.below(1 + most.ilog2() as usize);
    let n = (1 << bits) + rng.below(1 << bits);
    let n = n.clamp(least, most);
    let (a, b) = (rng.below(half - n + 1), rng.below(2 * half - n + 1));
    match rng.below(3) {
        0 => Move {
            to: (Gpu, a),
            from: (Host, b),
            n,
        },
        1 => Move {
            to: (Host, half + a),
            from: (Gpu, rng.below(half - n + 1)),
            n,
        },
        _ => {
            // The two ranges of a copy on the GPU have no byte in common: one lies in each half.
            let (low, high) = (rng.below(half / 2 - n), half / 2 + rng.below(half / 2 - n));
            let (to, from) = if a % 2 == 0 { (low, high) } else { (high, low) };
            Move {
                to: (Gpu, to),
                from: (Gpu, from),
                n,
            }
        }
    }
}

/// What both memories have to hold.
#[derive(Clone)]
struct Model {
    gpu: Vec<u8>,
    host: Vec<u8>,
}

impl Model {
    fn side(&self, s: Side) -> &[u8] {
        match s {
            Side::Gpu => &self.gpu,
            Side::Host => &self.host,
        }
    }
    fn apply(&mut self, m: &Move) {
        let (to, from) = (m.to.1, m.from.1..m.from.1 + m.n);
        match (m.to.0, m.from.0) {
            (Side::Gpu, Side::Host) => self.gpu[to..to + m.n].copy_from_slice(&self.host[from]),
            (Side::Host, Side::Gpu) => self.host[to..to + m.n].copy_from_slice(&self.gpu[from]),
            (Side::Gpu, Side::Gpu) => self.gpu.copy_within(from, to),
            (Side::Host, Side::Host) => self.host.copy_within(from, to),
        }
    }
}

/// What is wrong after a round.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Wrong {
    /// The copies of the round, by their number, whose bytes are not what they have to be.
    pub pieces: Vec<usize>,
    /// Stretches that no copy of the round wrote and that changed all the same.
    pub room: usize,
    /// The first wrong byte: its side, its place, what is there and what has to be.
    pub first: Option<(Side, usize, u8, u8)>,
}

/// The first place from `at` on where the two differ.
fn differs(a: &[u8], b: &[u8], at: usize) -> Option<usize> {
    const STEP: usize = 4096;
    let from = at / STEP * STEP;
    let (x, y) = (a[from..].chunks(STEP), b[from..].chunks(STEP));
    for (i, (x, y)) in x.zip(y).enumerate() {
        if x != y {
            let start = from + i * STEP;
            let here = (0..x.len()).find(|&k| start + k >= at && x[k] != y[k]);
            if let Some(k) = here {
                return Some(start + k);
            }
        }
    }
    None
}

/// **What the memories hold (`seen`) against what they have to (`want`)**, each wrong stretch by
/// the copy of `moves` that wrote there last.
fn judge(want: &Model, seen: &Model, moves: &[Move]) -> Wrong {
    let mut wrong = Wrong::default();
    for side in [Side::Gpu, Side::Host] {
        let (w, s) = (want.side(side), seen.side(side));
        let mut at = 0;
        while let Some(p) = differs(s, w, at) {
            wrong.first.get_or_insert((side, p, s[p], w[p]));
            let here = |m: &Move| m.to.0 == side && m.to.1 <= p && p < m.to.1 + m.n;
            let owner = moves.iter().rposition(here);
            // The stretch ends with its copy, or where a later copy begins.
            let later = &moves[owner.map_or(0, |i| i + 1)..];
            let next = later
                .iter()
                .filter(|m| m.to.0 == side && m.to.1 > p)
                .map(|m| m.to.1)
                .min();
            let own = owner.map_or(w.len(), |i| moves[i].to.1 + moves[i].n);
            at = own.min(next.unwrap_or(w.len()));
            match owner {
                Some(i) if !wrong.pieces.contains(&i) => wrong.pieces.push(i),
                Some(_) => {}
                None => wrong.room += 1,
            }
        }
    }
    wrong
}

/// A fault that is put on purpose into what the driver is asked for, and not into the model. Each
/// is a copy the driver may be asked for: inside the case's own memory, with no race.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plant {
    /// One piece is not asked for.
    Lost,
    /// One piece comes from another place.
    Elsewhere,
    /// One byte more is written, beside all pieces.
    Beside,
    /// Two copies to one place go in the other order.
    Order,
    /// The last page of the list has a slice more, into the store that no page names
    /// ([`Kind::Rows`]).
    SliceMore,
    /// The last page's slices go at another distance: one place further in each store than in the
    /// one before.
    Distance,
    /// Two stores of the last page are swapped.
    Swapped,
}
pub const PLANTS: [Plant; 4] = [Plant::Lost, Plant::Elsewhere, Plant::Beside, Plant::Order];
/// Those of [`Kind::Rows`] on the way to the GPU.
pub const ROW_PLANTS: [Plant; 7] = [
    Plant::Lost,
    Plant::Elsewhere,
    Plant::Beside,
    Plant::Order,
    Plant::SliceMore,
    Plant::Distance,
    Plant::Swapped,
];

/// **The faulty groups for `plan`**, and what the judge has to name: the copies, and the stretches
/// beside them. For [`Plant::Order`] the plan itself gets the two copies first.
fn planted(
    p: Plant,
    case: &Case,
    plan: &mut Vec<Group>,
    model: &Model,
    rng: &mut Rng,
) -> Result<(Vec<Group>, Wrong), String> {
    let half = model.gpu.len();
    let single = |m: Move| Group {
        stream: plan.last().map_or(0, |g| g.stream),
        list: false,
        moves: vec![m],
    };
    let named = |pieces: Vec<usize>, room| Wrong {
        pieces,
        room,
        first: None,
    };
    let last = plan.last().ok_or("an empty round")?;
    // A copy of the last group: nothing overwrites it, and nothing reads what it wrote.
    let k = rng.below(last.moves.len());
    let all: usize = plan.iter().map(|g| g.moves.len()).sum();
    let number = all - last.moves.len() + k;
    let m = last.moves[k];
    match p {
        Plant::SliceMore | Plant::Distance | Plant::Swapped => {
            planted_in_a_page(p, case, plan, model)
        }
        Plant::Lost => {
            let mut bad = plan.clone();
            if let Some(g) = bad.last_mut() {
                g.moves.remove(k);
            }
            Ok((bad, named(vec![number], 0)))
        }
        Plant::Elsewhere => {
            let mut bad = plan.clone();
            // Another place of the half that nothing in this group writes.
            let room = match (m.from.0, m.to.0) {
                (Side::Host, _) => (0, half),
                (Side::Gpu, Side::Host) => (0, half),
                (Side::Gpu, Side::Gpu) if m.from.1 < half / 2 => (0, half / 2),
                (Side::Gpu, Side::Gpu) => (half / 2, half),
            };
            let mut at = m.from.1;
            while at == m.from.1 {
                at = room.0 + rng.below(room.1 - room.0 - m.n + 1);
            }
            if let Some(g) = bad.last_mut() {
                g.moves[k].from.1 = at;
            }
            Ok((bad, named(vec![number], 0)))
        }
        Plant::Beside => {
            let moves: Vec<Move> = plan.iter().flat_map(|g| g.moves.iter().copied()).collect();
            let mut after = model.clone();
            moves.iter().for_each(|m| after.apply(m));
            // The byte before or behind a piece of the last group that this group does not write
            // itself.
            let owner = |to: (Side, usize)| {
                let on = |m: &Move| m.to.0 == to.0 && m.to.1 <= to.1 && to.1 < m.to.1 + m.n;
                moves.iter().rposition(on)
            };
            let free = |to: &(Side, usize)| {
                let ground = match to.0 {
                    Side::Gpu => 0..half,
                    Side::Host => half..2 * half,
                };
                ground.contains(&to.1) && owner(*to).is_none_or(|i| i < all - last.moves.len())
            };
            let ends = |m: &Move| [m.to.1 + m.n, m.to.1.wrapping_sub(1)].map(|at| (m.to.0, at));
            let to = last.moves.iter().flat_map(ends).find(free);
            let to = to.ok_or("no room beside the pieces")?;
            let now = after.side(to.0)[to.1];
            let (side, source) = match to.0 {
                Side::Gpu => (Side::Host, &after.host[..half]),
                Side::Host => (Side::Gpu, &after.gpu[..]),
            };
            let from = source.iter().position(|&b| b != now);
            let from = (side, from.ok_or("all bytes are alike")?);
            let mut bad = plan.clone();
            bad.push(single(Move { to, from, n: 1 }));
            let name = match owner(to) {
                Some(i) => named(vec![i], 0),
                None => named(vec![], 1),
            };
            Ok((bad, name))
        }
        Plant::Order => {
            let n = 4096;
            let to = (Side::Gpu, rng.below((half - n) / 256) * 256);
            let a = rng.below((half - 2 * n) / 256) * 256;
            let two = [a, a + n].map(|from| {
                single(Move {
                    to,
                    from: (Side::Host, from),
                    n,
                })
            });
            let mut bad = plan.clone();
            bad.extend(two.iter().rev().cloned());
            plan.extend(two);
            Ok((bad, named(vec![all + 1], 0)))
        }
    }
}

/// **The faulty groups for a plan of whole pages**, and what the judge has to name, worked out from
/// the bytes: each fault is in the last page.
fn planted_in_a_page(
    p: Plant,
    case: &Case,
    plan: &[Group],
    model: &Model,
) -> Result<(Vec<Group>, Wrong), String> {
    let Kind::Rows { layers, .. } = case.kind else {
        return Err("no pages in this case".into());
    };
    let mut bad = plan.to_vec();
    let list = &mut bad.last_mut().ok_or("an empty round")?.moves;
    let page = list.len() - layers;
    let n = case.piece(0);
    match p {
        Plant::SliceMore => {
            let mut more = list[list.len() - 1];
            more.to.1 += case.store();
            // From the piece before the page's first or behind its last, whichever the host has.
            let behind = more.from.1 + n;
            more.from.1 = if behind + n <= model.gpu.len() {
                behind
            } else {
                0
            };
            list.push(more);
        }
        Plant::Distance => {
            // Down in the store where the page's place is too near to its end.
            let (places, at) = (case.store() / n, list[page].to.1 / n);
            for (layer, m) in list[page..].iter_mut().enumerate() {
                let place = (at + layer) % places;
                m.to.1 = layer * case.store() + place * n;
            }
        }
        _ => {
            let (a, b) = (list[page + 1].to, list[page + layers - 1].to);
            (list[page + 1].to, list[page + layers - 1].to) = (b, a);
        }
    }
    let all = |of: &[Group]| -> Vec<Move> { of.iter().flat_map(|g| g.moves.clone()).collect() };
    let (mut want, mut seen) = (model.clone(), model.clone());
    all(plan).iter().for_each(|m| want.apply(m));
    all(&bad).iter().for_each(|m| seen.apply(m));
    let name = judge(&want, &seen, &all(plan));
    let hit = match p {
        Plant::SliceMore => name.pieces.is_empty() && name.room == 1,
        Plant::Distance => name.pieces.len() >= layers - 1,
        _ => name.pieces == [all(plan).len() - layers + 1, all(plan).len() - 1],
    };
    if hit {
        Ok((bad, name))
    } else {
        Err(format!("the planted {p:?} is none: {name:?}"))
    }
}

/// What a case's rounds gave.
#[derive(Clone, Debug, Default)]
pub struct Said {
    pub rounds: u64,
    pub copies: u64,
    pub bytes: u64,
    /// The rounds with a wrong byte, and the first of them in words.
    pub wrong: u64,
    pub first: Option<String>,
    /// Planted faults, and how many the judge named as what they are and nothing else.
    pub planted: u64,
    pub caught: u64,
}

impl Said {
    pub fn pass(&self) -> bool {
        self.rounds > 0 && self.wrong == 0 && self.planted > 0 && self.caught == self.planted
    }
}

/// How often each fault is planted.
pub const PLANTED: u64 = 5;
/// The bytes of the pool that new bytes are taken from, beyond a case's own.
const POOL: usize = 1 << 20;

/// One case's memories, model and generator.
struct Run<'a, M: Memories> {
    mem: &'a mut M,
    case: Case,
    rng: Rng,
    pool: Vec<u8>,
    want: Model,
    seen: Model,
}

impl<M: Memories> Run<'_, M> {
    /// New bytes in the host's first half, in all of it after it was allocated again.
    fn fresh(&mut self) -> Result<(), String> {
        let half = self.want.gpu.len();
        let at = self.rng.below(POOL);
        let new = if self.case.renew { 2 * half } else { half };
        if self.case.renew {
            self.mem.renew()?;
        }
        self.want.host[..half].copy_from_slice(&self.pool[at..at + half]);
        if new > half {
            let at = self.rng.below(POOL);
            self.want.host[half..].copy_from_slice(&self.pool[at..at + half]);
        }
        self.mem.write(&self.want.host[..new])
    }

    /// The groups `asked` to the driver, the groups `plan` to the model, and what is wrong then.
    fn play(&mut self, asked: &[Group], plan: &[Group]) -> Result<Wrong, String> {
        let mut on = 0;
        for g in asked {
            if g.stream != on {
                self.mem.behind(g.stream)?;
                on = g.stream;
            }
            if g.list {
                self.mem.list(g.stream, &g.moves)?;
            } else {
                g.moves.iter().try_for_each(|m| self.mem.one(g.stream, m))?;
            }
        }
        self.mem.settle()?;
        let moves: Vec<Move> = plan.iter().flat_map(|g| g.moves.iter().copied()).collect();
        moves.iter().for_each(|m| self.want.apply(m));
        self.mem.look(Side::Gpu, &mut self.seen.gpu)?;
        self.mem.look(Side::Host, &mut self.seen.host)?;
        let wrong = judge(&self.want, &self.seen, &moves);
        if wrong.first.is_some() {
            // The next round begins from what is really there.
            self.want.gpu.copy_from_slice(&self.seen.gpu);
            self.want.host.copy_from_slice(&self.seen.host);
        }
        Ok(wrong)
    }
}

/// **The rounds of `case` for `time`, or for `most` rounds if that is less, then each planted fault
/// [`PLANTED`] times.** An error of the driver ends the case, and its words name the round.
pub fn run<M: Memories>(
    mem: &mut M,
    case: Case,
    seed: u64,
    time: Duration,
    most: u64,
) -> Result<Said, String> {
    let mut rng = Rng(seed);
    let half = case.half();
    let pool = rng.bytes(half + POOL);
    let mut run = Run {
        mem,
        case,
        rng,
        want: Model {
            gpu: vec![0; half],
            host: [&pool[..half], &pool[POOL..]].concat(),
        },
        seen: Model {
            gpu: vec![0; half],
            host: vec![0; 2 * half],
        },
        pool,
    };
    // Both memories begin known: the GPU's holds the host's first half.
    run.mem.write(&run.want.host)?;
    let all = Group {
        stream: 0,
        list: false,
        moves: vec![Move {
            to: (Side::Gpu, 0),
            from: (Side::Host, 0),
            n: half,
        }],
    };
    let begin = run.play(std::slice::from_ref(&all), std::slice::from_ref(&all))?;
    let mut said = Said::default();
    if begin.first.is_some() {
        said.wrong += 1;
        said.first = Some(format!("the first copy of all {half} bytes: {begin:?}"));
    }
    let start = Instant::now();
    while start.elapsed() < time && said.rounds < most {
        said.rounds += 1;
        let died = |e| format!("round {}: {e}", said.rounds);
        run.fresh().map_err(died)?;
        let plan = run.case.plan(&mut run.rng);
        let wrong = run.play(&plan, &plan).map_err(died)?;
        let moves = || plan.iter().flat_map(|g| &g.moves);
        said.copies += moves().count() as u64;
        said.bytes += moves().map(|m| m.n as u64).sum::<u64>();
        if wrong.first.is_some() {
            said.wrong += 1;
            let words = || {
                let some: Vec<_> = wrong.pieces.iter().take(8).collect();
                let one = wrong.pieces.first().and_then(|&i| moves().nth(i));
                format!(
                    "round {}: {} of {} copies wrong (numbers {some:?}, the first is {one:?}), {} stretches beside them; first byte {:?} (side, place, there, right)",
                    said.rounds, wrong.pieces.len(), moves().count(), wrong.room, wrong.first
                )
            };
            said.first.get_or_insert_with(words);
        }
    }
    for &p in case.plants() {
        for _ in 0..PLANTED {
            run.fresh()?;
            let mut plan = run.case.plan(&mut run.rng);
            let (asked, name) = planted(p, &case, &mut plan, &run.want, &mut run.rng)?;
            let got = run.play(&asked, &plan)?;
            said.planted += 1;
            if (&got.pieces, got.room) == (&name.pieces, name.room) {
                said.caught += 1;
            } else {
                println!("  planted {p:?} was not named: {got:?} for {name:?}");
            }
        }
    }
    Ok(said)
}
