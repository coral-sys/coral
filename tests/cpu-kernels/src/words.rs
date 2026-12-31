//! What every kernel here shares: its argument slots, and rows of numbers in device memory.
use crate::device::{ArgKind, KernelArg, DeviceMem, OutOfRange};

/// The argument slots of one launch, read by position. A slot of the other kind, or a missing one, is refused.
pub(super) struct Slots<'a>(pub(super) &'a [KernelArg]);

impl Slots<'_> {
    fn word(&self, i: usize, kind: ArgKind) -> Result<u64, OutOfRange> {
        self.0
            .get(i)
            .filter(|s| s.kind == kind)
            .map(|s| s.word)
            .ok_or(OutOfRange)
    }

    /// The device address in slot `i`.
    pub(super) fn ptr(&self, i: usize) -> Result<u64, OutOfRange> {
        self.word(i, ArgKind::Ptr)
    }

    /// The value in slot `i`.
    pub(super) fn scalar(&self, i: usize) -> Result<u64, OutOfRange> {
        self.word(i, ArgKind::Scalar)
    }

    /// The value in slot `i`, as a count.
    pub(super) fn count(&self, i: usize) -> Result<usize, OutOfRange> {
        usize::try_from(self.scalar(i)?).map_err(|_| OutOfRange)
    }
}

/// The address of number `index` of the 4-byte numbers at `at`.
pub(super) fn cell(at: u64, index: usize) -> Result<u64, OutOfRange> {
    (index as u64)
        .checked_mul(4)
        .and_then(|b| at.checked_add(b))
        .ok_or(OutOfRange)
}

fn words(mem: &DeviceMem, at: u64, n: usize) -> Result<Vec<[u8; 4]>, OutOfRange> {
    let bytes = mem.read(at, n.checked_mul(4).ok_or(OutOfRange)?)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect())
}

/// The `n` f32 numbers at `at`, widened. Every kernel computes in 64 bits and rounds once, when it stores.
pub(super) fn floats(mem: &DeviceMem, at: u64, n: usize) -> Result<Vec<f64>, OutOfRange> {
    Ok(words(mem, at, n)?
        .into_iter()
        .map(|w| f64::from(f32::from_le_bytes(w)))
        .collect())
}

/// Number `index` of the i64 numbers at `at`.
pub(super) fn int(mem: &DeviceMem, at: u64, index: usize) -> Result<i64, OutOfRange> {
    let bytes = mem.read(cell(at, index.checked_mul(2).ok_or(OutOfRange)?)?, 8)?;
    Ok(i64::from_le_bytes(
        bytes.try_into().map_err(|_| OutOfRange)?,
    ))
}

/// Number `i` of the signed integers of `bytes` bytes at `at`; only 4 and 8 are taken.
pub(super) fn number(mem: &DeviceMem, at: u64, i: usize, bytes: u64) -> Result<i64, OutOfRange> {
    match bytes {
        4 => words(mem, cell(at, i)?, 1)?
            .first()
            .map(|w| i64::from(i32::from_le_bytes(*w)))
            .ok_or(OutOfRange),
        8 => int(mem, at, i),
        _ => Err(OutOfRange),
    }
}

/// Number `i` of the i32 numbers at `at`, as an index. A negative one is refused.
pub(super) fn index(mem: &DeviceMem, at: u64, i: usize) -> Result<usize, OutOfRange> {
    let word = words(mem, cell(at, i)?, 1)?
        .first()
        .map(|w| i32::from_le_bytes(*w))
        .ok_or(OutOfRange)?;
    usize::try_from(word).map_err(|_| OutOfRange)
}

/// Stores `row` at `at`, each number rounded to f32.
pub(super) fn store(mem: &mut DeviceMem, at: u64, row: &[f64]) -> Result<(), OutOfRange> {
    let bytes: Vec<u8> = row.iter().flat_map(|x| (*x as f32).to_le_bytes()).collect();
    mem.write(at, &bytes)
}
