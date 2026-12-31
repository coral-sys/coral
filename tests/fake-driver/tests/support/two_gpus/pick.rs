//! **The fake GPUs' sampler** ([`install`]): a body for the MI210's sample kernel that writes a
//! token of its own for each rank, each step and each row ([`token`]), never 0. So a token that
//! reaches the host from the wrong GPU, step or row is another token than the one [`check_tokens`]
//! wants there. It is the launch's own `out` argument that says where the tokens go, called or
//! replayed.
//!
//! The kernel counts its launches on each GPU itself, and that count is the step: no test tells it.
//! It reads no logits, so nothing here speaks of a token's value.
use super::widths::VOCAB;
use coral_ffi_fakes::bodies::{give_body, write, Launched};
use std::collections::BTreeMap;
use std::sync::Mutex;

/// The sampler's symbol in the MI210's kernel table.
const SYMBOL: &str = "coral_sample_bf16";
/// The GPUs, and the most rows that one launch picks for.
const RANKS: u64 = 2;
const ROWS: u64 = 32;
/// **The steps of a run whose tokens are all different and in the vocabulary.** A launch past them
/// fails, by name.
pub const STEPS: u64 = (VOCAB - 1) / (RANKS * ROWS);

/// The token that the sampler of rank `rank` leaves for row `row` of step `step`.
pub fn token(rank: u64, step: u64, row: u64) -> i64 {
    i64::try_from(1 + rank + RANKS * (row + ROWS * step)).unwrap_or(i64::MAX)
}

/// Whose token `w` is: its rank, step and row. `None`: no sampler leaves it.
pub fn whose(w: i64) -> Option<(u64, u64, u64)> {
    let n = u64::try_from(w)
        .ok()?
        .checked_sub(1)
        .filter(|n| *n < RANKS * ROWS * STEPS)?;
    Some((n % RANKS, n / RANKS / ROWS, n / RANKS % ROWS))
}

/// The first `rows` tokens of `bytes`, which is what the host read of an outbox. `None`: it read
/// fewer, so no caller takes a short read for a good one.
pub fn tokens_of(bytes: &[u8], rows: usize) -> Option<Vec<i64>> {
    let token = |w: &[u8]| w.iter().rev().fold(0, |n, b| n << 8 | i64::from(*b));
    let tokens: Vec<i64> = bytes.chunks_exact(8).take(rows).map(token).collect();
    (tokens.len() == rows).then_some(tokens)
}

/// A row of the host that has not the token it should.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Misplaced {
    /// The row.
    pub row: usize,
    /// The token there.
    pub got: i64,
    /// Whose it is: rank, step and row ([`whose`]).
    pub whose: Option<(u64, u64, u64)>,
}

/// **The tokens the host got for step `step` are rank 0's, each in its row.** How many there have
/// to be says [`tokens_of`].
///
/// # Errors
/// The first row with another token.
pub fn check_tokens(step: u64, got: &[i64]) -> Result<(), Misplaced> {
    let wrong = (0..).zip(got).find(|(row, w)| **w != token(0, step, *row));
    match wrong {
        None => Ok(()),
        Some((row, w)) => Err(Misplaced {
            row: usize::try_from(row).unwrap_or(usize::MAX),
            got: *w,
            whose: whose(*w),
        }),
    }
}

/// A mistake of the sampler that a test plants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mistake {
    /// It writes nothing, so its buffer keeps the tokens of the step before.
    KeepsTheLast,
    /// The first two rows get each other's token.
    SwapsRows,
    /// This row gets no token: a word below 0, which the rule keeps for no request.
    NoToken(usize),
}

#[derive(Default)]
struct Gpu {
    /// The launches so far.
    step: u64,
    /// Where the last one wrote.
    out: Option<u64>,
    /// What it wrote.
    tokens: Vec<i64>,
    next: Option<Mistake>,
    /// What to do right after the launch of a step.
    after: Option<(u64, fn())>,
}

static GPUS: Mutex<BTreeMap<i32, Gpu>> = Mutex::new(BTreeMap::new());

/// **Gives the fake sampler its body, and starts its steps at 0 on every GPU.** A run calls it
/// before its first record.
pub fn install() {
    if let Ok(mut g) = GPUS.lock() {
        g.clear();
    }
    give_body(SYMBOL, sample);
}

/// The next launch on GPU `gpu` makes the mistake `m`.
pub fn plant(gpu: i32, m: Mistake) {
    if let Ok(mut g) = GPUS.lock() {
        g.entry(gpu).or_default().next = Some(m);
    }
}

/// Runs `then` right after the `more`th launch from now on GPU `gpu` (0: the next one), on the
/// thread that launches. Gives that launch's step.
pub fn after(gpu: i32, more: u64, then: fn()) -> Option<u64> {
    let mut g = GPUS.lock().ok()?;
    let gpu = g.entry(gpu).or_default();
    let step = gpu.step + more;
    gpu.after = Some((step, then));
    Some(step)
}

/// Where the last launch on GPU `gpu` wrote its tokens.
pub fn last_out(gpu: i32) -> Option<u64> {
    GPUS.lock().ok()?.get(&gpu)?.out
}

/// The tokens that the last launch on GPU `gpu` left, row by row. One below 0 is no token: a
/// planted fault.
pub fn last_tokens(gpu: i32) -> Vec<i64> {
    GPUS.lock()
        .ok()
        .and_then(|g| Some(g.get(&gpu)?.tokens.clone()))
        .unwrap_or_default()
}

/// A sampler left `tokens` on GPU `gpu` ([`last_tokens`]).
pub fn note(gpu: i32, tokens: Vec<i64>) {
    if let Ok(mut g) = GPUS.lock() {
        g.entry(gpu).or_default().tokens = tokens;
    }
}

/// The kernel: `logits, words, pos, out, rows, vocab`, each of 8 bytes. GPU `n` is rank `n`.
fn sample(l: &Launched<'_>) -> Result<(), String> {
    let arg = |i| l.word(i).ok_or(format!("argument {i} is not 8 bytes"));
    let (out, rows, vocab) = (arg(3)?, arg(4)?, arg(5)?);
    let mut gpus = GPUS.lock().map_err(|_| "a test panicked in the sampler")?;
    let gpu = gpus.entry(l.device).or_default();
    // The model for four GPUs has twice as many tokens.
    if ![VOCAB, 2 * VOCAB].contains(&vocab) || rows > ROWS || gpu.step >= STEPS {
        return Err(format!(
            "{rows} rows, {vocab} tokens, step {}: past {ROWS}, {VOCAB} or {STEPS}",
            gpu.step
        ));
    }
    let rank = u64::try_from(l.device).map_err(|e| e.to_string())?;
    let mut tokens: Vec<i64> = (0..rows).map(|row| token(rank, gpu.step, row)).collect();
    let mistake = gpu.next.take();
    if mistake == Some(Mistake::SwapsRows) && tokens.len() > 1 {
        tokens.swap(0, 1);
    }
    if let Some(Mistake::NoToken(row)) = mistake {
        if let Some(w) = tokens.get_mut(row) {
            *w = -1;
        }
    }
    if mistake != Some(Mistake::KeepsTheLast) {
        let bytes: Vec<u8> = tokens.iter().flat_map(|w| w.to_le_bytes()).collect();
        write(l.device, out, &bytes)?;
        gpu.tokens = tokens;
    }
    let then = gpu.after.take_if(|(step, _)| *step == gpu.step);
    gpu.step += 1;
    gpu.out = Some(out);
    drop(gpus);
    if let Some((_, then)) = then {
        then();
    }
    Ok(())
}
