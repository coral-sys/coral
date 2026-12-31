//! **Which items the neighbour check watches in each run, and what it writes into the bytes of the
//! others** (`neighbours.rs`): no GPU and no plan.

/// **The watched items of each run**, of `n` items: for each bit of an item's number those that
/// have it, then those that have it not. So of any two items each is watched in a run where the
/// other is not. None for a single item: it has no neighbour.
pub fn watches(n: usize) -> Vec<Vec<bool>> {
    let bits = usize::BITS - n.saturating_sub(1).leading_zeros();
    (0..bits)
        .flat_map(|b| [true, false].map(|has| (0..n).map(|i| (i >> b & 1 == 1) == has).collect()))
        .collect()
}

/// **Whether each number of `now` is the one of `was` or not finite.** Eight bits have no infinity:
/// there it has to be not a number.
pub fn same_or_not_finite(was: &[u8], now: &[u8], stored: Stored) -> bool {
    let width = stored.width();
    was.len() == now.len()
        && was
            .chunks(width)
            .zip(now.chunks(width))
            .all(|(w, n)| w == n || not_finite(n))
}

/// Whether the number with the bytes `x` is infinite or none.
fn not_finite(x: &[u8]) -> bool {
    match *x {
        [low, high] => u16::from_le_bytes([low, high]) & 0x7f80 == 0x7f80,
        [a, b, c, d] => !f32::from_le_bytes([a, b, c, d]).is_finite(),
        [x] => x & 0x7f == 0x7f,
        _ => false,
    }
}

/// **What became of a result**: of its numbers how many are others, how many of these are not
/// finite, and the first that is another finite one with its number before and now, or else the
/// first.
pub fn what_became(was: &[u8], now: &[u8], stored: Option<Stored>) -> String {
    let Some(stored) = stored else {
        return "whose bytes are others".into();
    };
    let width = stored.width();
    let numbers = was.chunks(width).zip(now.chunks(width)).enumerate();
    let others: Vec<_> = numbers.filter(|(_, (w, n))| w != n).collect();
    let bad = others.iter().filter(|x| not_finite(x.1 .1)).count();
    let one = others
        .iter()
        .find(|x| !not_finite(x.1 .1))
        .or(others.first());
    let value = |x: &[u8]| match *x {
        [low, high] => f32::from_bits(u32::from(u16::from_le_bytes([low, high])) << 16).to_string(),
        [a, b, c, d] => f32::from_le_bytes([a, b, c, d]).to_string(),
        _ => format!("{x:02x?}"),
    };
    let one = one.map_or(String::new(), |(k, (w, n))| {
        format!(", as number {k}: {}, now {}", value(w), value(n))
    });
    format!(
        "of whose {} numbers {} are others, {bad} of them not finite{one},",
        was.len() / width,
        others.len()
    )
}

/// How a number is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stored {
    /// 16 bits, eight of them the exponent.
    Bf16,
    /// 32 bits.
    F32,
    /// Eight bits, the E4M3 form without infinities.
    Fp8E4m3,
}

impl Stored {
    pub fn width(self) -> usize {
        match self {
            Stored::Bf16 => 2,
            Stored::F32 => 4,
            Stored::Fp8E4m3 => 1,
        }
    }

    /// How cell `cell` of an element of codec `id` is stored; `None` for a whole number and for a
    /// codec that is not known here.
    pub fn of(id: &str, cell: usize) -> Option<Stored> {
        match (id, cell) {
            ("coral/bf16", 0) => Some(Stored::Bf16),
            // A code, and the scale that its block shares.
            ("coral/f32", 0) | ("coral/fp8-e4m3-blk", 1) => Some(Stored::F32),
            ("coral/fp8-e4m3" | "coral/fp8-e4m3-blk", 0) => Some(Stored::Fp8E4m3),
            _ => None,
        }
    }
}

/// What the bytes become.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    /// Not a number: a mask that multiplies by 0 does not hide it.
    Nan,
    /// Infinity, or the largest number where the form has none: a comparison that drops what is not
    /// a number does not hide it.
    Infinite,
    /// Another finite number than the one that stood there, large and of both signs by turns:
    /// neither what leaves out numbers that are not finite nor what takes the largest or the
    /// smallest hides it.
    Other,
}

/// **`old` filled**: every number changed, and to what `fill` says. `None` where `old` is no whole
/// count of numbers.
pub fn filled(old: &[u8], stored: Stored, fill: Fill) -> Option<Vec<u8>> {
    let width = stored.width();
    if !old.len().is_multiple_of(width) {
        return None;
    }
    // Of each form: not a number, infinite, a large number (1,024, or 240 in eight bits) and its
    // negative.
    let [nan, infinite, high, low]: [&[u8]; 4] = match stored {
        Stored::Bf16 => [&[0xc0, 0x7f], &[0x80, 0x7f], &[0x80, 0x44], &[0x80, 0xc4]],
        Stored::F32 => [
            &[0, 0, 0xc0, 0x7f],
            &[0, 0, 0x80, 0x7f],
            &[0, 0, 0x80, 0x44],
            &[0, 0, 0x80, 0xc4],
        ],
        Stored::Fp8E4m3 => [&[0x7f], &[0x7e], &[0x77], &[0xf7]],
    };
    // Of a long request these are hundreds of megabytes, in each run anew.
    if let Fill::Nan | Fill::Infinite = fill {
        return Some(if fill == Fill::Nan { nan } else { infinite }.repeat(old.len() / width));
    }
    let mut out = vec![0; old.len()];
    for (i, (new, x)) in out
        .chunks_exact_mut(width)
        .zip(old.chunks_exact(width))
        .enumerate()
    {
        new.copy_from_slice(if (i % 2 == 0 || x == low) && x != high {
            high
        } else {
            low
        });
    }
    Some(out)
}
