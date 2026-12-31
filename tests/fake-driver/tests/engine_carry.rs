//! **How the bytes of several GPUs travel at once, tested by itself**
//! (tests/graph_order/engine/carry.rs), over GPUs of host memory whose copies end only when they
//! are waited for: a slot that is read or written too early shows.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]

#[path = "graph_order/engine/carry.rs"]
mod carry;
#[path = "graph_order/engine/ranges.rs"]
#[allow(dead_code, reason = "tested in engine_ranges.rs")]
mod ranges;

use carry::{all_said, blocks_home, home, out, Bus, InSlot, Reader, TURNS};
use ranges::{rounds, Round, Span, BLOCK};

type R<T> = Result<T, String>;

const SLOT: usize = 1 << 20;
/// Each GPU's memory begins here.
const FIRST: u64 = 1 << 32;

struct Dice(u64);

impl Dice {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % n
    }
}

/// Copies on their way, by one slot, and whether they go to the host.
type Sent = Option<(Vec<(Span, u64)>, bool)>;

/// GPUs whose copies take place when they are waited for.
struct Pretend {
    memory: Vec<Vec<u8>>,
    slots: Vec<[Vec<u8>; TURNS]>,
    sent: Vec<[Sent; TURNS]>,
    /// How many copies were on their way at once, at the most.
    most: usize,
    /// The number of the sending that fails.
    fails: Option<usize>,
    sendings: usize,
}

impl Pretend {
    fn of(memory: Vec<Vec<u8>>) -> Self {
        let slots = memory
            .iter()
            .map(|_| std::array::from_fn(|_| vec![0xEE; SLOT]))
            .collect();
        let sent = memory.iter().map(|_| Default::default()).collect();
        Pretend {
            memory,
            slots,
            sent,
            most: 0,
            fails: None,
            sendings: 0,
        }
    }
    fn on_the_way(&self) -> usize {
        self.sent.iter().flatten().flatten().count()
    }
}

fn at(x: u64) -> usize {
    usize::try_from(x).unwrap()
}

impl Bus for Pretend {
    fn send(&mut self, round: &Round, turn: usize, to_host: bool) -> R<()> {
        self.sendings += 1;
        if self.fails == Some(self.sendings) {
            return Err("the bus is gone".into());
        }
        let was = self.sent[round.gpu][turn].replace((round.copies.clone(), to_host));
        assert!(was.is_none(), "a slot is sent twice");
        self.most = self.most.max(self.on_the_way());
        Ok(())
    }
    fn ended(&mut self, gpu: usize, turn: usize) -> R<()> {
        let (copies, to_host) = self.sent[gpu][turn].take().expect("nothing was sent");
        for (x, off) in copies {
            let (there, here) = (
                at(x.at - FIRST)..at(x.end() - FIRST),
                at(off)..at(off + x.bytes),
            );
            if to_host {
                self.slots[gpu][turn][here].copy_from_slice(&self.memory[gpu][there]);
            } else {
                self.memory[gpu][there].copy_from_slice(&self.slots[gpu][turn][here]);
            }
        }
        Ok(())
    }
    fn landed(
        &mut self,
        gpu: usize,
        turn: usize,
        f: &mut dyn FnMut(&Reader<'_>) -> R<()>,
    ) -> R<()> {
        assert!(
            self.sent[gpu][turn].is_none(),
            "read while its copy is on the way"
        );
        let slot = &self.slots[gpu][turn];
        f(&|from, to| {
            to.copy_from_slice(&slot[from..from + to.len()]);
            Ok(())
        })
    }
    fn lay(&mut self, all: &[(usize, usize, Vec<InSlot<'_>>)]) -> R<()> {
        for (gpu, turn, bytes) in all {
            assert!(
                self.sent[*gpu][*turn].is_none(),
                "written while its copy is on the way"
            );
            for (off, b) in bytes {
                self.slots[*gpu][*turn][*off..off + b.len()].copy_from_slice(b);
            }
        }
        Ok(())
    }
}

/// `n` GPUs of `size` bytes with other numbers each, and pieces of them: GPU after GPU, as a step's
/// storage is asked, of a few bytes and of a whole slot.
fn four(dice: &mut Dice, n: usize, size: usize) -> (Vec<Vec<u8>>, Vec<Span>) {
    let memory: Vec<Vec<u8>> = (0..n)
        .map(|_| {
            (0..size)
                .map(|_| u8::try_from(dice.below(256)).unwrap())
                .collect()
        })
        .collect();
    let mut pieces = vec![];
    for gpu in 0..n {
        let mut from = dice.below(100);
        while at(from) < size {
            let most = [40, 5_000, SLOT as u64][at(dice.below(3))];
            let bytes = (1 + dice.below(most)).min(size as u64 - from);
            pieces.push(Span {
                gpu,
                at: FIRST + from,
                bytes,
            });
            from += bytes + [0, 7, 90_000][at(dice.below(3))];
        }
    }
    (memory, pieces)
}

fn the(pieces: &[Span], n: usize, size: usize, near: u64) -> Vec<Round> {
    rounds(
        pieces,
        &vec![vec![(FIRST, size as u64)]; n],
        SLOT as u64,
        near,
    )
}

fn brought(bus: &mut Pretend, rounds: &[Round], pieces: &[Span]) -> R<Vec<Vec<u8>>> {
    let mut got: Vec<Vec<u8>> = pieces.iter().map(|p| vec![0; at(p.bytes)]).collect();
    home(bus, rounds, got.iter_mut().map(|x| &mut x[..]).collect())?;
    Ok(got)
}

fn as_they_are(memory: &[Vec<u8>], pieces: &[Span]) -> Vec<Vec<u8>> {
    pieces
        .iter()
        .map(|p| memory[p.gpu][at(p.at - FIRST)..at(p.end() - FIRST)].to_vec())
        .collect()
}

#[test]
fn every_piece_comes_home_as_it_is_and_all_gpus_are_on_the_way_at_once() {
    for seed in 0..12 {
        let mut dice = Dice(seed);
        let (n, size) = (1 + at(dice.below(4)), 6 * SLOT);
        let (memory, pieces) = four(&mut dice, n, size);
        let mut bus = Pretend::of(memory.clone());
        let got = brought(&mut bus, &the(&pieces, n, size, 1 << 16), &pieces).unwrap();
        assert!(
            got == as_they_are(&memory, &pieces),
            "seed {seed}: other bytes came home"
        );
        assert_eq!((bus.on_the_way(), bus.memory == memory), (0, true));
        assert_eq!(bus.most, n * TURNS, "seed {seed}: {n} GPUs");
    }
}

#[test]
fn every_piece_goes_to_its_place_and_nothing_beside_it_changes() {
    for seed in 0..12 {
        let mut dice = Dice(100 + seed);
        let (n, size) = (1 + at(dice.below(4)), 6 * SLOT);
        let (memory, pieces) = four(&mut dice, n, size);
        let new: Vec<Vec<u8>> = pieces
            .iter()
            .map(|p| {
                (0..p.bytes)
                    .map(|_| u8::try_from(dice.below(256)).unwrap())
                    .collect()
            })
            .collect();
        let mut want = memory.clone();
        for (p, b) in pieces.iter().zip(&new) {
            want[p.gpu][at(p.at - FIRST)..at(p.end() - FIRST)].copy_from_slice(b);
        }
        let mut bus = Pretend::of(memory);
        out(
            &mut bus,
            &the(&pieces, n, size, 0),
            &new.iter().map(|x| &x[..]).collect::<Vec<_>>(),
        )
        .unwrap();
        assert!(bus.memory == want, "seed {seed}: other bytes stand there");
        assert_eq!((bus.on_the_way(), bus.most), (0, n * TURNS));
    }
}

#[test]
fn a_later_piece_goes_over_an_earlier_one_of_its_gpu() {
    let mut bus = Pretend::of(vec![vec![0; 4 * SLOT]; 2]);
    let piece = |gpu, from: usize, bytes: usize| Span {
        gpu,
        at: FIRST + from as u64,
        bytes: bytes as u64,
    };
    // Each fills a slot, so each goes alone.
    let pieces = [
        piece(0, 0, SLOT),
        piece(0, 10, SLOT),
        piece(0, 5, SLOT),
        piece(1, 0, SLOT),
    ];
    let bytes: Vec<Vec<u8>> = (1..=4).map(|k| vec![k; SLOT]).collect();
    out(
        &mut bus,
        &the(&pieces, 2, 4 * SLOT, 0),
        &bytes.iter().map(|x| &x[..]).collect::<Vec<_>>(),
    )
    .unwrap();
    assert_eq!(
        (
            bus.memory[0][4],
            bus.memory[0][5],
            bus.memory[0][SLOT + 4],
            bus.memory[0][SLOT + 5],
            bus.memory[0][SLOT + 10]
        ),
        (1, 3, 3, 2, 0)
    );
    assert_eq!(bus.memory[1][SLOT - 1], 4);
}

/// One byte changed: in each GPU's part, at the first and the last byte of a piece, on both sides
/// of the border of two pieces and of two slots.
#[test]
fn one_changed_byte_is_told_at_its_gpu_and_its_place() {
    let (n, size) = (4, 5 * SLOT);
    let (memory, _) = four(&mut Dice(7), n, size);
    let pieces: Vec<Span> = (0..n)
        .flat_map(|gpu| {
            (0..5)
                .flat_map(move |k| {
                    [
                        (k * SLOT, SLOT / 2 + 1),
                        (k * SLOT + SLOT / 2 + 1, SLOT / 2 - 1),
                    ]
                })
                .map(move |(from, bytes)| Span {
                    gpu,
                    at: FIRST + from as u64,
                    bytes: bytes as u64,
                })
        })
        .collect();
    let all = the(&pieces, n, size, 1 << 16);
    let right = as_they_are(&memory, &pieces);
    for gpu in 0..n {
        for place in [
            0,
            SLOT / 2,
            SLOT / 2 + 1,
            SLOT - 1,
            SLOT,
            3 * SLOT - 1,
            3 * SLOT,
            size - 1,
        ] {
            let mut other = memory.clone();
            other[gpu][place] ^= 1;
            let got = brought(&mut Pretend::of(other), &all, &pieces).unwrap();
            let odd: Vec<(usize, usize)> = pieces
                .iter()
                .zip(got.iter().zip(&right))
                .flat_map(|(p, (is, was))| {
                    is.iter()
                        .zip(was)
                        .enumerate()
                        .filter(|(_, (a, b))| a != b)
                        .map(|(i, _)| (p.gpu, at(p.at - FIRST) + i))
                        .collect::<Vec<_>>()
                })
                .collect();
            assert_eq!(odd, [(gpu, place)]);
        }
    }
}

/// **Compared where it lies, a changed byte is told at its GPU and its place**: at both ends of a
/// piece, of a thread's block and of a slot, and beside a gap that no piece has. Each byte of the
/// pieces is looked at once and no other one, and the pieces come in their order.
#[test]
fn bytes_looked_at_in_their_slot_are_all_of_them_at_their_places() {
    let (n, size) = (4, 4 * SLOT);
    let (memory, _) = four(&mut Dice(11), n, size);
    let lens = [
        (0, BLOCK - 1),
        (BLOCK + 8, 2 * BLOCK),
        (3 * BLOCK + 8, 5),
        (SLOT + 100, SLOT),
        (3 * SLOT, SLOT - 3),
    ];
    let pieces: Vec<Span> = (0..n)
        .flat_map(|gpu| {
            lens.map(|(from, bytes)| Span {
                gpu,
                at: FIRST + from as u64,
                bytes: bytes as u64,
            })
        })
        .collect();
    let all = the(&pieces, n, size, 1 << 16);
    for threads in [1, 3, 16] {
        let odd = |of: &Vec<Vec<u8>>| {
            let mut bus = Pretend::of(of.clone());
            let said = blocks_home(&mut bus, &all, threads, &|s, is| {
                assert_eq!(s.bytes, is.len() as u64);
                let was = &memory[s.gpu][at(s.at - FIRST)..at(s.end() - FIRST)];
                let odd = is.iter().zip(was).enumerate().filter(|(_, (a, b))| a != b);
                Ok((
                    s,
                    odd.map(|(i, _)| (s.gpu, at(s.at - FIRST) + i))
                        .collect::<Vec<_>>(),
                ))
            })
            .unwrap();
            assert_eq!((bus.on_the_way(), bus.most), (0, n * TURNS));
            assert!(said.iter().map(|x| x.0).eq(pieces.iter().copied()));
            for (piece, blocks) in &said {
                let mut from = piece.at;
                for (s, _) in blocks {
                    assert_eq!((s.gpu, s.at), (piece.gpu, from));
                    from = s.end();
                }
                assert_eq!(from, piece.end(), "each byte of the piece, once");
            }
            said.into_iter()
                .flat_map(|x| x.1)
                .flat_map(|x| x.1)
                .collect::<Vec<_>>()
        };
        assert_eq!(odd(&memory), []);
        for gpu in 0..n {
            for (from, bytes) in lens {
                for k in [0, BLOCK - 1, BLOCK, bytes - 1] {
                    if k < bytes {
                        let mut other = memory.clone();
                        other[gpu][from + k] ^= 1;
                        assert_eq!(odd(&other), [(gpu, from + k)]);
                    }
                }
            }
            let mut other = memory.clone();
            other[gpu][BLOCK] ^= 1;
            assert_eq!(odd(&other), [], "a byte beside the pieces");
        }
    }
}

/// An error of a comparison goes on once every copy has ended, and says no place.
#[test]
fn an_error_of_a_comparison_leaves_no_copy_on_its_way() {
    let (n, size) = (3, 5 * SLOT);
    let (memory, pieces) = four(&mut Dice(5), n, size);
    let all = the(&pieces, n, size, 1 << 16);
    let mut bus = Pretend::of(memory);
    let last = pieces[pieces.len() - 1];
    let why = blocks_home(&mut bus, &all, 3, &|s, _| match s.end() == last.end()
        && s.gpu == last.gpu
    {
        true => Err("it cannot be compared".to_string()),
        false => Ok(()),
    });
    assert_eq!(why, Err("it cannot be compared".into()));
    assert_eq!(bus.on_the_way(), 0);
}

#[test]
fn an_error_leaves_no_copy_on_its_way() {
    let (memory, pieces) = four(&mut Dice(3), 4, 6 * SLOT);
    let (home_ones, out_ones) = (
        the(&pieces, 4, 6 * SLOT, 1 << 16),
        the(&pieces, 4, 6 * SLOT, 0),
    );
    let same = as_they_are(&memory, &pieces);
    for k in [1, 2, 5, 8, 9, 17] {
        let mut bus = Pretend::of(memory.clone());
        bus.fails = Some(k);
        assert_eq!(
            brought(&mut bus, &home_ones, &pieces),
            Err("the bus is gone".into())
        );
        assert_eq!(bus.on_the_way(), 0, "home, sending {k}");
        (bus.sendings, bus.fails) = (0, Some(k));
        assert_eq!(
            out(
                &mut bus,
                &out_ones,
                &same.iter().map(|x| &x[..]).collect::<Vec<_>>()
            ),
            Err("the bus is gone".into())
        );
        assert_eq!(bus.on_the_way(), 0, "out, sending {k}");
        assert!(bus.memory == memory);
    }
}

#[test]
fn bytes_that_do_not_fit_their_pieces_are_refused() {
    let mut bus = Pretend::of(vec![vec![0; SLOT]]);
    let all = the(
        &[Span {
            gpu: 0,
            at: FIRST,
            bytes: 8,
        }],
        1,
        SLOT,
        0,
    );
    assert!(home(&mut bus, &all, vec![&mut [0; 7]]).is_err());
    assert!(home(&mut bus, &all, vec![]).is_err());
    assert!(out(&mut bus, &all, &[&[0; 9]]).is_err());
    assert!(out(&mut bus, &all, &[]).is_err());
    assert!(home(&mut bus, &[], vec![]).is_ok() && out(&mut bus, &[], &[]).is_ok());
    assert_eq!(bus.sendings, 0);
}

#[test]
fn every_thread_is_waited_for_and_the_first_error_is_told() {
    let ended = std::sync::atomic::AtomicUsize::new(0);
    let said = std::thread::scope(|s| {
        let ended = &ended;
        let all: Vec<_> = [Ok(()), Err("one"), Err("two"), Ok(())]
            .into_iter()
            .enumerate()
            .map(|(k, x)| {
                s.spawn(move || {
                    std::thread::sleep(std::time::Duration::from_millis(5 * k as u64));
                    ended.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    x.map_err(String::from)
                })
            })
            .collect();
        let said = all_said(all);
        assert_eq!(ended.load(std::sync::atomic::Ordering::SeqCst), 4);
        said
    });
    assert_eq!(said, Err("one".into()));
}
