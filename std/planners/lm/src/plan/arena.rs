//! Places the buffers of one plan invocation in one shared storage, each at the lowest place where
//! no buffer in use at the same time lies. Untrusted: the plan verifier refuses a plan in which a
//! unit overwrites a value that a later unit reads.
use super::frame::TILE_ALIGN;

/// A buffer's size and its lifetime: the units that name it, from the first to the last.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Life {
    /// The buffer's number.
    pub(crate) buffer: u64,
    /// Its bytes.
    pub(crate) bytes: u64,
    /// The first unit that names it.
    pub(crate) first: usize,
    /// The last unit that names it.
    pub(crate) last: usize,
}

impl Life {
    /// The bytes that it takes in the storage: whole multiples of [`TILE_ALIGN`].
    fn room(&self) -> u64 {
        self.bytes.div_ceil(TILE_ALIGN) * TILE_ALIGN
    }
}

/// The first byte of each buffer of `lives`, in their order, each a multiple of [`TILE_ALIGN`]. The
/// largest buffer is placed first, then the one used first, then the one with the lowest number, so
/// equal lifetimes give equal places. The second result counts the places of other buffers that
/// were read, as a measure of the work done.
pub(crate) fn places(lives: &[Life]) -> (Vec<u64>, usize) {
    let mut order: Vec<usize> = (0..lives.len()).collect();
    order.sort_by_key(|i| {
        (
            std::cmp::Reverse(lives[*i].room()),
            lives[*i].first,
            lives[*i].buffer,
        )
    });
    let mut at = vec![0; lives.len()];
    // For each unit, the buffers placed so far that are in use while it runs. Two lifetimes overlap
    // where they have a unit in common.
    let mut in_use: Vec<Vec<usize>> =
        vec![vec![]; lives.iter().map(|l| l.last + 1).max().unwrap_or(0)];
    // The last buffer that each was compared with: one in use at many of its units is taken once.
    let mut met = vec![usize::MAX; lives.len()];
    let mut read = 0;
    for i in order {
        let units = lives[i].first..=lives[i].last;
        let mut taken: Vec<(u64, u64)> = vec![];
        for j in in_use[units.clone()].iter().flatten() {
            read += 1;
            if met[*j] != i {
                met[*j] = i;
                taken.push((at[*j], at[*j] + lives[*j].room()));
            }
        }
        taken.sort_unstable();
        for (lo, hi) in taken {
            if at[i] + lives[i].room() <= lo {
                break;
            }
            at[i] = at[i].max(hi);
        }
        in_use[units].iter_mut().for_each(|u| u.push(i));
    }
    (at, read)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn life(buffer: u64, bytes: u64, first: usize, last: usize) -> Life {
        Life {
            buffer,
            bytes,
            first,
            last,
        }
    }

    /// The two lifetimes have a unit in common.
    fn meets(a: &Life, b: &Life) -> bool {
        a.first <= b.last && b.first <= a.last
    }

    #[test]
    fn a_buffer_takes_the_place_of_one_whose_last_unit_is_over() {
        // 1 is written while 0 is read; 2 starts after 0's last unit, so it lies where 0 lay.
        assert_eq!(
            places(&[life(0, 512, 0, 1), life(1, 512, 1, 2), life(2, 512, 2, 3)]).0,
            [0, 512, 0]
        );
        // A unit that reads one and writes the other needs both.
        assert_eq!(
            places(&[life(0, 512, 0, 1), life(1, 512, 1, 1)]).0,
            [0, 512]
        );
        // A small buffer goes into the gap that a large one left, and it takes whole tiles.
        assert_eq!(
            places(&[life(0, 100, 2, 3), life(1, 1024, 0, 1), life(2, 300, 0, 3)]).0,
            [0, 0, 1024]
        );
    }

    #[test]
    fn no_two_buffers_in_use_at_once_share_a_byte() {
        // Lifetimes and sizes come from a fixed hash of the number: many lengths, some of them
        // equal.
        let lives: Vec<Life> = (0..200u64)
            .map(|b| {
                let x = b.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40;
                let first = (x % 97) as usize;
                life(b, 1 + x % 5000, first, first + (x / 97 % 7) as usize)
            })
            .collect();
        let (at, _) = places(&lives);
        for (i, a) in lives.iter().enumerate() {
            assert_eq!(at[i] % TILE_ALIGN, 0);
            for (j, b) in lives.iter().enumerate().take(i) {
                assert!(
                    !meets(a, b) || at[i] + a.bytes <= at[j] || at[j] + b.bytes <= at[i],
                    "{a:?} and {b:?}"
                );
            }
        }
    }
}
