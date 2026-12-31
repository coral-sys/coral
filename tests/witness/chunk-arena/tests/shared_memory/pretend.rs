//! A pretend card with mapped memory and bytes in it, for the tests: it breaks loudly at every use
//! of memory that a card would punish or, worse, let pass.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "a test's card says at once what went wrong"
)]
use coral_memory_chunk_arena::backing::MemoryBacking;
use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;
use vstd::prelude::{nat, Ghost};

/// One piece of work in flight: it ends when the test says so, and only then its bytes move.
enum Work {
    /// Store `byte` in the addresses `from` to `to`; `fills`: whole places, for whoever has bytes
    /// there.
    Store {
        from: u64,
        to: u64,
        byte: u8,
        fills: bool,
    },
    /// Copy addresses to the host's place `slot`.
    ToHost { from: u64, to: u64, slot: usize },
    /// Copy the host's place `slot` to addresses.
    FromHost { from: u64, slot: usize },
}

/// The card itself.
pub struct Memory {
    chunk_bytes: u64,
    /// What each chunk holds.
    chunks: Vec<Vec<u8>>,
    /// Which chunk stands at an address.
    at: BTreeMap<u64, u32>,
    /// Ranges of addresses that were given.
    reserved: Vec<(u64, u64)>,
    next: u64,
    /// The chunks that the card has.
    room: usize,
    /// Work in flight on each of two queues, the oldest first, each with its launch.
    on_its_way: [VecDeque<(u64, Work)>; 2],
    /// Which queue runs first the next time.
    first: usize,
    /// The host's memory.
    pub host: Vec<Vec<u8>>,
    /// How often the driver was asked to map and to unmap.
    pub calls: (usize, usize),
}

impl Memory {
    /// A card with `room` chunks of `chunk_bytes` bytes.
    fn new(chunk_bytes: u64, room: usize) -> Self {
        Memory {
            chunk_bytes,
            chunks: Vec::new(),
            at: BTreeMap::new(),
            reserved: Vec::new(),
            next: 1 << 40,
            room,
            on_its_way: [VecDeque::new(), VecDeque::new()],
            first: 0,
            host: Vec::new(),
            calls: (0, 0),
        }
    }

    /// Where the addresses `from` to `to` lead to: a chunk and the bytes in it, piece by piece.
    fn pieces(&self, from: u64, to: u64) -> Vec<(usize, std::ops::Range<usize>)> {
        let mut v = Vec::new();
        let mut a = from;
        while a < to {
            let (at, chunk) = self
                .at
                .range(..=a)
                .next_back()
                .expect("a launch touched an address where no chunk is mapped");
            assert!(
                a < at + self.chunk_bytes,
                "a launch touched an address where no chunk is mapped"
            );
            let end = to.min(at + self.chunk_bytes);
            v.push((*chunk as usize, (a - at) as usize..(end - at) as usize));
            a = end;
        }
        v
    }

    /// Launch `launch_id` on queue `queue` will store `byte` in `from` to `to`.
    pub fn store(&mut self, launch_id: u64, queue: u32, from: u64, to: u64, byte: u8) {
        self.on_its_way[queue as usize].push_back((
            launch_id,
            Work::Store {
                from,
                to,
                byte,
                fills: false,
            },
        ));
    }

    /// Launch `launch_id` on queue `queue` will fill whole places.
    pub fn fill(&mut self, launch_id: u64, queue: u32, from: u64, to: u64) {
        self.on_its_way[queue as usize].push_back((
            launch_id,
            Work::Store {
                from,
                to,
                byte: 0,
                fills: true,
            },
        ));
    }

    /// Launch `launch_id` on queue `queue` will copy `from` to `to` to the host's place `slot`.
    pub fn copy_out(&mut self, launch_id: u64, queue: u32, from: u64, to: u64, slot: usize) {
        self.on_its_way[queue as usize].push_back((launch_id, Work::ToHost { from, to, slot }));
    }

    /// Launch `launch_id` on queue `queue` will copy the host's place `slot` to `from` and behind.
    pub fn copy_back(&mut self, launch_id: u64, queue: u32, from: u64, slot: usize) {
        self.on_its_way[queue as usize].push_back((launch_id, Work::FromHost { from, slot }));
    }

    /// Every launch up to `launch_id` runs now, as late as it can: one queue behind the other, and
    /// each time the other one first.
    pub fn run_to(&mut self, launch_id: u64) {
        self.first = 1 - self.first;
        for queue in [self.first, 1 - self.first] {
            while self.on_its_way[queue]
                .front()
                .is_some_and(|w| w.0 <= launch_id)
            {
                let (_, work) = self.on_its_way[queue].pop_front().unwrap();
                self.run(work);
            }
        }
    }

    fn run(&mut self, work: Work) {
        match work {
            Work::Store { from, to, byte, .. } => {
                for (chunk, bytes) in self.pieces(from, to) {
                    self.chunks[chunk][bytes].fill(byte);
                }
            }
            Work::ToHost { from, to, slot } => {
                self.host[slot] = self
                    .pieces(from, to)
                    .into_iter()
                    .flat_map(|(chunk, bytes)| self.chunks[chunk][bytes].to_vec())
                    .collect();
            }
            Work::FromHost { from, slot } => {
                let held = std::mem::take(&mut self.host[slot]);
                let mut rest = &held[..];
                for (chunk, bytes) in self.pieces(from, from + held.len() as u64) {
                    let (now, behind) = rest.split_at(bytes.len());
                    self.chunks[chunk][bytes].copy_from_slice(now);
                    rest = behind;
                }
                self.host[slot] = held;
            }
        }
    }

    /// Whether every byte at `from` to `to` is `byte` now.
    pub fn holds(&self, from: u64, to: u64, byte: u8) -> bool {
        self.pieces(from, to)
            .into_iter()
            .all(|(chunk, bytes)| self.chunks[chunk][bytes].iter().all(|b| *b == byte))
    }

    /// Whether work in flight touches an address from `at` to `end`. `fills`: also work that fills
    /// whole places.
    pub fn in_use(&self, at: u64, end: u64, fills: bool) -> bool {
        self.on_its_way.iter().flatten().any(|(_, w)| {
            let (from, to) = match w {
                Work::Store { fills: true, .. } if !fills => return false,
                Work::Store { from, to, .. } | Work::ToHost { from, to, .. } => (*from, *to),
                Work::FromHost { from, slot } => (*from, *from + self.host[*slot].len() as u64),
            };
            from < end && at < to
        })
    }
}

impl Memory {
    fn reserve(&mut self, places: u32) -> Result<u64, i32> {
        let base = self.next;
        let len = u64::from(places) * self.chunk_bytes;
        self.next += len + self.chunk_bytes;
        self.reserved.push((base, base + len));
        Ok(base)
    }

    fn create(&mut self) -> Result<(), i32> {
        if self.chunks.len() >= self.room {
            return Err(2);
        }
        // What another process left.
        self.chunks.push(vec![0xa5; self.chunk_bytes as usize]);
        Ok(())
    }

    fn map(&mut self, at: u64, chunk: u32) -> Result<(), i32> {
        assert!(
            self.reserved.iter().any(|r| r.0 <= at
                && at + self.chunk_bytes <= r.1
                && (at - r.0).is_multiple_of(self.chunk_bytes)),
            "a chunk was mapped at an address that was not reserved"
        );
        assert!(
            !self.in_use(at, at + self.chunk_bytes, true),
            "a chunk was mapped while a launch in flight touches the place"
        );
        assert!(
            !self.at.contains_key(&at),
            "a chunk was mapped where one stands"
        );
        assert!(
            !self.at.values().any(|c| *c == chunk),
            "a chunk was mapped twice"
        );
        assert!(
            (chunk as usize) < self.chunks.len(),
            "a chunk was mapped that was never made"
        );
        self.at.insert(at, chunk);
        self.calls.0 += 1;
        Ok(())
    }

    fn unmap(&mut self, at: u64) -> Result<(), i32> {
        assert!(
            !self.in_use(at, at + self.chunk_bytes, true),
            "a chunk was unmapped while a launch in flight touches it"
        );
        assert!(
            self.at.remove(&at).is_some(),
            "a chunk was unmapped where none stands"
        );
        self.calls.1 += 1;
        Ok(())
    }
}

/// A hand on the card: the arena has one, and the test another.
#[derive(Clone)]
pub struct PretendCard(Rc<RefCell<Memory>>);

impl PretendCard {
    /// A card with `room` chunks of `chunk_bytes` bytes.
    pub fn new(chunk_bytes: u64, room: usize) -> Self {
        PretendCard(Rc::new(RefCell::new(Memory::new(chunk_bytes, room))))
    }

    /// The card, to give it work or to look at its bytes.
    pub fn memory(&self) -> std::cell::RefMut<'_, Memory> {
        self.0.borrow_mut()
    }
}

impl MemoryBacking for PretendCard {
    fn chunk_bytes(&self) -> u64 {
        self.memory().chunk_bytes
    }

    fn reserve(&mut self, places: u32) -> Result<u64, i32> {
        self.memory().reserve(places)
    }

    fn create(&mut self) -> Result<(), i32> {
        self.memory().create()
    }

    fn map(
        &mut self,
        at: u64,
        chunk: u32,
        _last_use: Ghost<nat>,
        _over: Ghost<nat>,
    ) -> Result<(), i32> {
        self.memory().map(at, chunk)
    }

    fn unmap(&mut self, at: u64, _last_use: Ghost<nat>, _over: Ghost<nat>) -> Result<(), i32> {
        self.memory().unmap(at)
    }
}
