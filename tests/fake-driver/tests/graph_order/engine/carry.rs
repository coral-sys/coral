//! **The bytes of several GPUs on their way at once.** A copy between a GPU and the host goes
//! through one of two pinned slots that each GPU has. While a slot is read or written by the host
//! the other slots, those of the other GPUs too, are on the bus. Every call to a GPU comes from the
//! calling thread; others only copy between a slot and the host's memory.
//!
//! The pieces come and go as one behind the other would have them: those of one GPU in their order,
//! and no piece of one GPU has a byte of another's.
pub use super::ranges::Reader;
use super::ranges::{blocks_in, Round, Span};
use std::collections::VecDeque;

type R<T> = Result<T, String>;

/// The slots of a GPU.
pub const TURNS: usize = 2;
/// What a thread copies at once.
const BLOCK: usize = 1 << 18;
/// The threads that empty one slot, at the most.
const THREADS: usize = 8;

/// Some bytes and their place in a slot.
pub type InSlot<'b> = (usize, &'b [u8]);

/// What somebody says of a block, given its span and its bytes.
pub type AtSpan<'l, T> = dyn Fn(Span, &[u8]) -> R<T> + Sync + 'l;

/// Each thread's word, also behind an error of one before it: the first error.
pub fn all_said<'s>(
    threads: impl IntoIterator<Item = std::thread::ScopedJoinHandle<'s, R<()>>>,
) -> R<()> {
    let mut done = Ok(());
    for t in threads {
        let its = t.join().unwrap_or_else(|_| {
            Err("a thread between a slot and the host's memory panicked".into())
        });
        done = done.and(its);
    }
    done
}

/// The GPUs, their slots and the bus between them.
pub trait Bus {
    /// Sends the copies of `round` on their way by slot `turn` of its GPU, to the host or from it.
    fn send(&mut self, round: &Round, turn: usize, home: bool) -> R<()>;
    /// Waits for what [`Bus::send`] sent last by this slot.
    fn ended(&mut self, gpu: usize, turn: usize) -> R<()>;
    /// `f`, with a reader of slot `turn` that several threads may use. Its copy has ended.
    fn landed(&mut self, gpu: usize, turn: usize, f: &mut dyn FnMut(&Reader<'_>) -> R<()>)
        -> R<()>;
    /// Writes into slots that no copy uses: by GPU and turn, each GPU once.
    fn lay(&mut self, all: &[(usize, usize, Vec<InSlot<'_>>)]) -> R<()>;
}

/// Slots that a copy uses, the oldest first: the round, and the slot of its GPU.
struct OnTheWay {
    all: VecDeque<(usize, usize, usize)>,
    free: Vec<Vec<usize>>,
}

impl OnTheWay {
    fn of(gpus: usize) -> Self {
        OnTheWay {
            all: VecDeque::new(),
            free: (0..gpus).map(|_| (0..TURNS).rev().collect()).collect(),
        }
    }

    /// Waits for the oldest one and gives it; its slot is still taken.
    fn first(&mut self, bus: &mut impl Bus) -> R<Option<(usize, usize, usize)>> {
        match self.all.pop_front() {
            None => Ok(None),
            Some((n, gpu, turn)) => bus.ended(gpu, turn).map(|()| Some((n, gpu, turn))),
        }
    }
}

/// `f`, and where it fails every copy that is still on its way is waited for before the error goes
/// on: whoever clears up writes into the same slots.
fn all_ended<B: Bus>(
    bus: &mut B,
    gpus: usize,
    f: impl FnOnce(&mut B, &mut OnTheWay) -> R<()>,
) -> R<()> {
    let mut way = OnTheWay::of(gpus);
    let done = f(bus, &mut way);
    let mut late = Ok(());
    for (_, gpu, turn) in way.all {
        late = late.and(bus.ended(gpu, turn));
    }
    done.and(late)
}

/// The rounds of each GPU, by their numbers, in their order.
fn by_gpu(rounds: &[Round]) -> Vec<VecDeque<usize>> {
    let gpus = rounds.iter().map(|r| r.gpu + 1).max().unwrap_or(0);
    let mut out = vec![VecDeque::new(); gpus];
    for (n, r) in rounds.iter().enumerate() {
        out[r.gpu].push_back(n);
    }
    out
}

/// **`to`, the bytes of the rounds' pieces, piece by piece in their order, come home.**
///
/// # Errors
/// A GPU's, and as many pieces in `to` as the rounds have, each as long as its own.
pub fn home(bus: &mut impl Bus, rounds: &[Round], to: Vec<&mut [u8]>) -> R<()> {
    let lens: Vec<u64> = rounds
        .iter()
        .flat_map(|r| r.pieces.iter().map(|p| p.0.bytes))
        .collect();
    if lens.len() != to.len() || lens.iter().zip(&to).any(|(n, t)| *n != t.len() as u64) {
        return Err("the pieces have other places than their bytes".into());
    }
    let mut to = to.into_iter();
    let mut places: Vec<Vec<(usize, &mut [u8])>> = rounds
        .iter()
        .map(|r| {
            r.pieces
                .iter()
                .map(|p| usize::try_from(p.1).unwrap_or(usize::MAX))
                .zip(to.by_ref())
                .collect()
        })
        .collect();
    each_home(bus, rounds, &mut |n, read| {
        emptied(std::mem::take(&mut places[n]), read)
    })
}

/// **`look` at each of the rounds where it lies**, with its number and a reader of its slot: the
/// rounds of one GPU come in their order, and while one is looked at the next ones are on the bus,
/// those of the other GPUs too.
///
/// # Errors
/// A GPU's, and what `look` says.
pub fn each_home(
    bus: &mut impl Bus,
    rounds: &[Round],
    look: &mut dyn FnMut(usize, &Reader<'_>) -> R<()>,
) -> R<()> {
    let mut queues = by_gpu(rounds);
    all_ended(bus, queues.len(), |bus, way| {
        loop {
            // One copy for each GPU first, then a second one for each.
            for _ in 0..TURNS {
                for (gpu, queue) in queues.iter_mut().enumerate() {
                    if let (Some(n), Some(turn)) = (queue.front(), way.free[gpu].last()) {
                        bus.send(&rounds[*n], *turn, true)?;
                        way.all.push_back((*n, gpu, *turn));
                        way.free[gpu].pop();
                        queue.pop_front();
                    }
                }
            }
            let Some((n, gpu, turn)) = way.first(bus)? else {
                return Ok(());
            };
            bus.landed(gpu, turn, &mut |read| look(n, read))?;
            way.free[gpu].push(turn);
        }
    })
}

/// **`look` at each block of the rounds' pieces where it lies** ([`blocks_in`]), by up to `threads`
/// threads, with the block's span: what it says of each piece, the pieces in their order.
///
/// # Errors
/// As [`each_home`]'s.
pub fn blocks_home<T: Send>(
    bus: &mut impl Bus,
    rounds: &[Round],
    threads: usize,
    look: &AtSpan<'_, T>,
) -> R<Vec<(Span, Vec<T>)>> {
    let to_usize = |x: u64| usize::try_from(x).unwrap_or(usize::MAX);
    let mut said: Vec<Vec<(Span, Vec<T>)>> = rounds.iter().map(|_| vec![]).collect();
    each_home(bus, rounds, &mut |n, read| {
        let pieces = &rounds[n].pieces;
        let places: Vec<(usize, usize)> = pieces
            .iter()
            .map(|(at, off)| (to_usize(*off), to_usize(at.bytes)))
            .collect();
        let each = blocks_in(&places, threads, read, &|piece, from, block| {
            let at = pieces[piece].0;
            let there = Span {
                at: at.at + from as u64,
                bytes: block.len() as u64,
                ..at
            };
            look(there, block)
        })?;
        said[n] = pieces.iter().map(|x| x.0).zip(each).collect();
        Ok(())
    })?;
    Ok(said.into_iter().flatten().collect())
}

/// Each of `pieces` out of a slot, by several threads where there is enough for them.
fn emptied(pieces: Vec<(usize, &mut [u8])>, read: &Reader<'_>) -> R<()> {
    let blocks = pieces.into_iter().flat_map(|(at, to)| {
        to.chunks_mut(BLOCK)
            .enumerate()
            .map(move |(k, x)| (at + k * BLOCK, x))
    });
    let blocks: Vec<(usize, &mut [u8])> = blocks.collect();
    let bytes: usize = blocks.iter().map(|b| b.1.len()).sum();
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get().min(THREADS))
        .min(bytes / (2 * BLOCK));
    if threads < 2 {
        return blocks.into_iter().try_for_each(|(at, to)| read(at, to));
    }
    let mut shares: Vec<Vec<(usize, &mut [u8])>> = (0..threads).map(|_| vec![]).collect();
    for (k, b) in blocks.into_iter().enumerate() {
        shares[k % threads].push(b);
    }
    std::thread::scope(|s| {
        let all: Vec<_> = shares
            .into_iter()
            .map(|share| s.spawn(move || share.into_iter().try_for_each(|(at, to)| read(at, to))))
            .collect();
        all_said(all)
    })
}

/// **`from`, the bytes of the rounds' pieces, piece by piece in their order, go to the GPUs.** When
/// this returns they are there.
///
/// # Errors
/// As [`home`]'s.
pub fn out(bus: &mut impl Bus, rounds: &[Round], from: &[&[u8]]) -> R<()> {
    let lens: Vec<u64> = rounds
        .iter()
        .flat_map(|r| r.pieces.iter().map(|p| p.0.bytes))
        .collect();
    if lens.len() != from.len() || lens.iter().zip(from).any(|(n, b)| *n != b.len() as u64) {
        return Err("a piece without its bytes".into());
    }
    let mut from = from.iter();
    let places: Vec<Vec<InSlot<'_>>> = rounds
        .iter()
        .map(|r| {
            r.pieces
                .iter()
                .map(|p| usize::try_from(p.1).unwrap_or(usize::MAX))
                .zip(from.by_ref().copied())
                .collect()
        })
        .collect();
    let mut queues = by_gpu(rounds);
    all_ended(bus, queues.len(), |bus, way| {
        loop {
            let mut now = vec![];
            for (gpu, queue) in queues.iter_mut().enumerate() {
                if let (Some(n), Some(turn)) = (queue.front(), way.free[gpu].last()) {
                    now.push((*n, gpu, *turn));
                }
            }
            if now.is_empty() {
                // Every GPU that has bytes left has both its slots on the way, or nobody has any
                // left.
                let Some((_, gpu, turn)) = way.first(bus)? else {
                    return Ok(());
                };
                way.free[gpu].push(turn);
                continue;
            }
            let laid: Vec<_> = now
                .iter()
                .map(|(n, gpu, turn)| (*gpu, *turn, places[*n].clone()))
                .collect();
            bus.lay(&laid)?;
            for (n, gpu, turn) in now {
                bus.send(&rounds[n], turn, false)?;
                way.all.push_back((n, gpu, turn));
                way.free[gpu].pop();
                queues[gpu].pop_front();
            }
        }
    })
}
