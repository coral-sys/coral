//! **A long list made on all threads, each number in its place** ([`fill_pieces`]): what a weight
//! of 100 million elements is decoded into and filled from. What a piece holds follows from its
//! place alone, so the list is the one that a single thread makes.

/// `fill(at, piece)` for the pieces of `out`, which holds things of `w` slots: the piece's first
/// thing is the `at`-th of the list. A thread gets one piece, of `least` things or more, and the
/// list is not cut within a thing.
pub fn fill_pieces<T: Send>(
    out: &mut [T],
    w: usize,
    least: usize,
    fill: &(dyn Fn(usize, &mut [T]) + Sync),
) {
    fill_by(out, w, least, fill, || {
        std::thread::available_parallelism().map_or(1, |t| t.get())
    });
}

/// [`fill_pieces`] on as many threads as `cores` says. **It is not asked for a list that one thread
/// makes**: the answer is read from the system's files each time, and an attention's case has very
/// many runs of a few numbers.
fn fill_by<T: Send>(
    out: &mut [T],
    w: usize,
    least: usize,
    fill: &(dyn Fn(usize, &mut [T]) + Sync),
    cores: impl FnOnce() -> usize,
) {
    let w = w.max(1);
    let n = out.len().div_ceil(w);
    let pieces = n / least.max(1);
    if pieces < 2 {
        if !out.is_empty() {
            fill(0, out);
        }
        return;
    }
    let threads = cores().min(pieces).max(1);
    fill_shared(out, w, n.div_ceil(threads).max(1), fill);
}

/// [`fill_pieces`] with `each` things a piece.
fn fill_shared<T: Send>(
    out: &mut [T],
    w: usize,
    each: usize,
    fill: &(dyn Fn(usize, &mut [T]) + Sync),
) {
    std::thread::scope(|scope| {
        let mut pieces = out.chunks_mut(each * w).enumerate();
        let first = pieces.next();
        for (i, piece) in pieces {
            scope.spawn(move || fill(i * each, piece));
        }
        if let Some((_, piece)) = first {
            fill(0, piece);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whatever the number of threads, each slot is written once and by its own place, and a thing
    /// is never cut.
    #[test]
    fn every_slot_holds_what_its_place_gives() {
        for (n, w) in [(0, 2), (1, 3), (7, 2), (100, 3)] {
            for each in [1, 2, 7, 99, 100, 1000] {
                let mut out = vec![0usize; n * w];
                fill_shared(&mut out, w, each, &|at, piece| {
                    assert_eq!(piece.len() % w, 0);
                    piece
                        .iter_mut()
                        .enumerate()
                        .for_each(|(i, x)| *x += at * w + i + 1);
                });
                assert!(
                    out.iter().enumerate().all(|(i, x)| *x == i + 1),
                    "{n} of {w}, {each} a piece: {out:?}"
                );
            }
        }
        let mut out = vec![0u8; 5];
        fill_pieces(&mut out, 1, 1, &|at, piece| {
            piece
                .iter_mut()
                .enumerate()
                .for_each(|(i, x)| *x = (at + i) as u8)
        });
        assert_eq!(out, [0, 1, 2, 3, 4]);
    }

    /// A list of fewer than two pieces is made without a look at the system; one of two is shared.
    #[test]
    fn a_short_list_asks_for_no_processors() {
        let fill = |at: usize, piece: &mut [usize]| {
            piece.iter_mut().enumerate().for_each(|(i, x)| *x = at + i)
        };
        for (n, asked) in [(0, false), (1, false), (7, false), (8, true), (100, true)] {
            let (mut out, mut asks) = (vec![usize::MAX; n], 0);
            fill_by(&mut out, 1, 4, &fill, || {
                asks += 1;
                3
            });
            assert_eq!(asks, usize::from(asked), "{n} numbers");
            assert!(out.iter().enumerate().all(|(i, x)| *x == i), "{n}: {out:?}");
        }
    }
}
