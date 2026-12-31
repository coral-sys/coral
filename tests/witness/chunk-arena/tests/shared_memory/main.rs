//! Four kinds of state in one arena on a pretend card, with bytes, late launches and sizes of
//! chunks that no driver of ours has.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "a test says at once what went wrong"
)]
mod pretend;

use coral_memory_chunk_arena::arena::{ChunkArena, LeaseRefused, RegionRefused};
use coral_memory_chunk_arena::backing::{chunk_size, ChunkSizeRefused};
use pretend::PretendCard;
use coral_memory_chunk_arena::store::{Arrays, HeldItem, NextUse, MemoryShare, ItemStore, StoreRefused};
use vstd::prelude::Ghost;

const KIB: u64 = 1 << 10;

/// One kind of state with its bytes: what each holder wrote.
struct Kind {
    store: ItemStore<Arrays>,
    held: Vec<(HeldItem, u64, u8)>,
}

impl Kind {
    fn open(arena: &mut ChunkArena<PretendCard>, layout: Option<Arrays>) -> Kind {
        Kind {
            store: ItemStore::open(arena, layout.unwrap(), MemoryShare::any()).unwrap(),
            held: Vec::new(),
        }
    }
}

/// The arena, its clock, and four kinds.
struct World {
    card: PretendCard,
    arena: ChunkArena<PretendCard>,
    kinds: Vec<Kind>,
    launch_id: u64,
}

impl World {
    fn new(bytes: u64, chunks: u32) -> World {
        let card = PretendCard::new(bytes, chunks as usize);
        let mut arena = ChunkArena::new(card.clone(), chunks).unwrap();
        let kinds = vec![
            Kind::open(&mut arena, Arrays::pages(3, 16 * KIB, 256)),
            Kind::open(&mut arena, Arrays::items(48 * KIB, 64)),
            Kind::open(&mut arena, Arrays::items(200 * KIB, 16)),
            Kind::open(&mut arena, Arrays::items(1500 * KIB, 16)),
        ];
        World {
            card,
            arena,
            kinds,
            launch_id: 0,
        }
    }

    /// The addresses of what `h` holds.
    fn spans(&self, _k: usize, h: &HeldItem) -> Vec<(u64, u64)> {
        h.addresses(&self.arena)
    }

    /// A holder of `size` bytes of kind `k`, which writes `byte` into all of them.
    fn take(&mut self, k: usize, size: u64, byte: u8) -> Result<(), StoreRefused> {
        let h = self.kinds[k].store.take(&mut self.arena, size)?;
        for (from, to) in self.spans(k, &h) {
            assert!(
                !self.card.memory().in_use(from, to, false),
                "kind {k}: an item was given while a launch of its last holder is in flight"
            );
        }
        self.write(k, &h, byte);
        self.kinds[k].held.push((h, size, byte));
        Ok(())
    }

    /// The holder of `h` writes `byte` into all of it, on one of two queues that run out of step.
    fn write(&mut self, k: usize, h: &HeldItem, byte: u8) {
        self.write_on(k, h, byte, u32::from(byte) % 2);
    }

    fn write_on(&mut self, k: usize, h: &HeldItem, byte: u8, queue: u32) {
        let mut next = h.next(&self.arena, queue);
        if let NextUse::Wait { launch_id } = next {
            self.over(launch_id);
            next = h.next(&self.arena, queue);
        }
        self.launch_id += 1;
        match next {
            NextUse::Go => {}
            NextUse::Fill { ranges } => {
                for (from, to) in ranges {
                    self.card.memory().fill(self.launch_id, queue, from, to);
                }
            }
            NextUse::Wait { launch_id } => {
                panic!("launch {launch_id} is over, and the item still waits for it")
            }
        }
        for (from, to) in self.spans(k, h) {
            self.card
                .memory()
                .store(self.launch_id, queue, from, to, byte);
        }
        h.launch(&mut self.arena, self.launch_id, queue, Ghost::assume_new());
    }

    fn release(&mut self, k: usize, i: usize) {
        let (h, _, _) = self.kinds[k].held.swap_remove(i);
        self.kinds[k].store.release(&mut self.arena, h);
    }

    /// Everything up to `launch_id` is over.
    fn over(&mut self, launch_id: u64) {
        self.card.memory().run_to(launch_id);
        self.arena.done_with(launch_id);
    }

    /// Each holder finds what it wrote.
    fn check(&mut self) {
        self.over(self.launch_id);
        for k in 0..self.kinds.len() {
            for i in 0..self.kinds[k].held.len() {
                let byte = self.kinds[k].held[i].2;
                for (from, to) in self.spans(k, &self.kinds[k].held[i].0) {
                    assert!(
                        self.card.memory().holds(from, to, byte),
                        "kind {k}, holder {i}: its bytes at {from:#x} are not what it wrote"
                    );
                }
            }
        }
    }
}

/// The next number of a row that is the same in each run.
fn next(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

/// Four kinds take, share, write and give back under want of memory; launches end late.
fn four_kinds(bytes: u64, chunks: u32, steps: usize) -> (usize, usize) {
    let mut w = World::new(bytes, chunks);
    let mut x = 0x9e37_79b9_7f4a_7c15 ^ bytes;
    let (mut refused, mut byte) = (0, 0u8);
    for step in 0..steps {
        let k = (next(&mut x) % 4) as usize;
        byte = byte.wrapping_add(1);
        let size = match k {
            3 => 1 + next(&mut x) % (1500 * KIB),
            _ => u64::MAX,
        };
        match next(&mut x) % 8 {
            0..=3 => {
                if let Err(StoreRefused::Memory(LeaseRefused::NoChunk)) = w.take(k, size, byte) {
                    refused += 1;
                    let from = (next(&mut x) % 4) as usize;
                    if !w.kinds[from].held.is_empty() {
                        w.release(from, 0);
                    }
                }
            }
            4 | 5 if !w.kinds[k].held.is_empty() => {
                let i = (next(&mut x) as usize) % w.kinds[k].held.len();
                w.release(k, i);
            }
            6 => {
                let to = w
                    .launch_id
                    .saturating_sub(next(&mut x) % 6)
                    .max(w.arena.last_done());
                w.over(to);
            }
            _ => {}
        }
        if step % 64 == 0 {
            w.check();
        }
    }
    w.check();
    let unmapped = w.card.memory().calls.1;
    (refused, unmapped)
}

fn four_kinds_move(bytes: u64, chunks: u32) {
    let (refused, unmapped) = four_kinds(bytes, chunks, 500);
    assert!(
        refused > 5 && unmapped > 5,
        "chunks of {bytes}: the run never lacked memory ({refused}) or never moved a chunk ({unmapped})"
    );
}

#[test]
fn four_kinds_share_one_arena_with_chunks_of_64_kib() {
    four_kinds_move(64 * KIB, 80);
}

#[test]
fn four_kinds_share_one_arena_with_chunks_of_three_units() {
    four_kinds_move(192 * KIB, 30);
}

#[test]
fn four_kinds_share_one_arena_with_chunks_of_1_mib() {
    four_kinds_move(1024 * KIB, 10);
}

#[test]
fn four_kinds_share_one_arena_with_chunks_of_no_power_of_two() {
    four_kinds_move(80 * KIB, 65);
}

#[test]
fn a_page_that_two_hold_stays_until_the_second_gives_it_back() {
    let mut w = World::new(64 * KIB, 4);
    w.take(0, u64::MAX, 7).unwrap();
    let (h, size, byte) = w.kinds[0].held.pop().unwrap();
    let second = w.kinds[0].store.share(&mut w.arena, &h).unwrap();
    assert_eq!(second.number(), h.number());
    w.kinds[0].store.release(&mut w.arena, h);
    w.over(w.launch_id);
    let free = w.arena.spare();
    w.kinds[0].held.push((second, size, byte));
    w.check();
    w.release(0, 0);
    assert!(w.arena.spare() > free);
}

#[test]
fn a_state_goes_to_the_host_and_comes_back_to_other_memory() {
    let mut w = World::new(64 * KIB, 4);
    // A's state fills the card.
    w.take(2, u64::MAX, 41).unwrap();
    let (h, ..) = w.kinds[2].held.pop().unwrap();
    let spans = w.spans(2, &h);
    w.over(w.launch_id);
    w.card.memory().host.push(Vec::new());
    w.launch_id += 1;
    let out = w.launch_id;
    w.card.memory().copy_out(out, 1, spans[0].0, spans[0].1, 0);
    w.arena
        .launch(out, 1, Ghost::assume_new(), Ghost::assume_new());
    w.kinds[2].store.release(&mut w.arena, h);
    // The copy is in flight: nobody gets the memory yet.
    assert_eq!(
        w.take(3, 150 * KIB, 99),
        Err(StoreRefused::Memory(LeaseRefused::NoChunk))
    );
    w.over(out);
    // B takes it, writes all of it and gives it back.
    w.take(3, 150 * KIB, 99).unwrap();
    w.check();
    w.release(3, 0);
    w.over(w.launch_id);
    // A comes back.
    let h = w.kinds[2].store.take(&mut w.arena, u64::MAX).unwrap();
    w.write(2, &h, 0);
    w.over(w.launch_id);
    let to = w.spans(2, &h)[0].0;
    w.launch_id += 1;
    w.card.memory().copy_back(w.launch_id, 1, to, 0);
    w.arena
        .launch(w.launch_id, 1, Ghost::assume_new(), Ghost::assume_new());
    w.kinds[2].held.push((h, u64::MAX, 41));
    w.check();
}

#[test]
fn whoever_gets_a_chunk_that_is_new_there_is_told_until_it_was_filled() {
    let mut w = World::new(64 * KIB, 4);
    let state = w.kinds[2].store.take(&mut w.arena, u64::MAX).unwrap();
    assert!(matches!(state.next(&w.arena, 1), NextUse::Fill { ranges } if !ranges.is_empty()));
    w.write(2, &state, 41);
    assert!(state.next(&w.arena, 1) == NextUse::Go);
    w.kinds[2].store.release(&mut w.arena, state);
    w.over(w.launch_id);
    // Its own chunks again: nothing came to these places.
    let state = w.kinds[2].store.take(&mut w.arena, u64::MAX).unwrap();
    assert!(state.next(&w.arena, 1) == NextUse::Go);
    w.kinds[2].store.release(&mut w.arena, state);
    w.over(w.launch_id);
    // The same chunks at another kind's places, with the bytes of the first one in them.
    let picture = w.kinds[3].store.take(&mut w.arena, 200 * KIB).unwrap();
    let (from, _) = w.spans(3, &picture)[0];
    assert!(
        w.card.memory().holds(from, from + 1, 41)
            && matches!(picture.next(&w.arena, 1), NextUse::Fill { .. })
    );
}

#[test]
fn a_neighbour_on_another_queue_waits_for_the_record_that_fills_their_chunk() {
    let mut w = World::new(64 * KIB, 4);
    let first = w.kinds[0].store.take(&mut w.arena, u64::MAX).unwrap();
    let second = w.kinds[0].store.take(&mut w.arena, u64::MAX).unwrap();
    w.write_on(0, &first, 7, 0);
    let fill = w.launch_id;
    assert_eq!(second.next(&w.arena, 0), NextUse::Go);
    assert_eq!(second.next(&w.arena, 1), NextUse::Wait { launch_id: fill });
    // It waits, and then nothing stores over it.
    w.write_on(0, &second, 9, 1);
    w.kinds[0].held.push((first, u64::MAX, 7));
    w.kinds[0].held.push((second, u64::MAX, 9));
    w.check();
}

#[test]
fn one_record_fills_all_that_a_move_brought() {
    let mut w = World::new(64 * KIB, 16);
    let items: Vec<HeldItem> = (0..3)
        .map(|_| w.kinds[2].store.take(&mut w.arena, u64::MAX).unwrap())
        .collect();
    w.launch_id += 1;
    for item in &items {
        let NextUse::Fill { ranges } = item.next(&w.arena, 0) else {
            panic!("its memory is new")
        };
        for (from, to) in ranges {
            w.card.memory().fill(w.launch_id, 0, from, to);
        }
    }
    w.arena
        .launch(w.launch_id, 0, Ghost::assume_new(), Ghost::assume_new());
    for item in &items {
        item.mark_filled(&mut w.arena, 0);
        assert_eq!(item.next(&w.arena, 0), NextUse::Go);
        assert_eq!(item.next(&w.arena, 1), NextUse::Wait { launch_id: 1 });
    }
    for (item, byte) in items.into_iter().zip([1, 2, 3]) {
        w.write_on(2, &item, byte, u32::from(byte) % 2);
        w.kinds[2].held.push((item, u64::MAX, byte));
    }
    w.check();
}

#[test]
fn memory_that_was_let_go_calls_the_driver_for_nothing_when_it_is_taken_again() {
    let mut w = World::new(64 * KIB, 16);
    for byte in 0..50 {
        w.take(2, u64::MAX, byte).unwrap();
        w.release(2, 0);
        w.over(w.launch_id);
    }
    assert_eq!(w.card.memory().calls, (4, 0));
}

#[test]
fn a_kind_finds_the_memory_that_it_was_promised() {
    let mut arena = ChunkArena::new(PretendCard::new(64 * KIB, 4), 4).unwrap();
    let mut greedy = ItemStore::open(
        &mut arena,
        Arrays::items(64 * KIB, 8).unwrap(),
        MemoryShare::any(),
    )
    .unwrap();
    let mut sure = ItemStore::open(
        &mut arena,
        Arrays::items(64 * KIB, 8).unwrap(),
        MemoryShare {
            most: None,
            sure: 100 * KIB,
        },
    )
    .unwrap();
    let too_high = MemoryShare {
        most: None,
        sure: 192 * KIB,
    };
    assert!(matches!(
        ItemStore::open(&mut arena, Arrays::items(64 * KIB, 8).unwrap(), too_high),
        Err(RegionRefused::FloorTooHigh)
    ));
    let held = [
        greedy.take(&mut arena, 1).unwrap(),
        greedy.take(&mut arena, 1).unwrap(),
    ];
    assert_eq!(
        greedy.take(&mut arena, 1).err(),
        Some(StoreRefused::Memory(LeaseRefused::Promised))
    );
    let promised = [
        sure.take(&mut arena, 1).unwrap(),
        sure.take(&mut arena, 1).unwrap(),
    ];
    // All of it is in use and nobody lacks what he was promised: there is none, and no promise
    // stands in the way.
    assert_eq!(
        sure.take(&mut arena, 1).err(),
        Some(StoreRefused::Memory(LeaseRefused::NoChunk))
    );
    // What it gives back stays promised.
    let [first, _second] = promised;
    sure.release(&mut arena, first);
    assert_eq!(
        greedy.take(&mut arena, 1).err(),
        Some(StoreRefused::Memory(LeaseRefused::Promised))
    );
    // What the other one gives back is anybody's.
    let [one, _two] = held;
    greedy.release(&mut arena, one);
    assert!(greedy.take(&mut arena, 1).is_ok());
}

#[test]
fn what_cannot_be_is_refused_by_name() {
    assert_eq!(chunk_size(4096, 2048 * KIB, None), Ok(2048 * KIB));
    assert_eq!(
        chunk_size(64 * KIB, 2048 * KIB, Some(192 * KIB)),
        Ok(192 * KIB)
    );
    assert_eq!(
        chunk_size(64 * KIB, 2048 * KIB, Some(0)),
        Err(ChunkSizeRefused::Zero)
    );
    assert_eq!(
        chunk_size(64 * KIB, 2048 * KIB, Some(100 * KIB)),
        Err(ChunkSizeRefused::NoMultiple { unit: 64 * KIB })
    );
    assert_eq!(chunk_size(0, 0, None), Err(ChunkSizeRefused::NoUnit));
    let mut arena = ChunkArena::new(PretendCard::new(64 * KIB, 2), 2).unwrap();
    assert_eq!(arena.add_region(0, 1, 0), Err(RegionRefused::Empty));
    let mut one = ItemStore::open(
        &mut arena,
        Arrays::items(64 * KIB, 8).unwrap(),
        MemoryShare {
            most: Some(64 * KIB),
            sure: 0,
        },
    )
    .unwrap();
    let first = one.take(&mut arena, 1).unwrap();
    assert!(matches!(
        one.take(&mut arena, 1),
        Err(StoreRefused::Memory(LeaseRefused::AtCap))
    ));
    one.release(&mut arena, first);
    assert!(ChunkArena::new(PretendCard::new(64 * KIB, 2), 3).is_err());
}
