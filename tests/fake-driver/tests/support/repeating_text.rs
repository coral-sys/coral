//! **A sampler for the fake MI210 whose texts repeat themselves**, for a server that looks for
//! draft tokens in each request's own text: the token after `w` at place `p` is [`next`] of the
//! two, whoever asks. So a client's tokens are known before it asks, and a row that took in a wrong
//! token gives another one.
//!
//! The tokens are cut in blocks of [`BLOCK`], and a text stays in the block of its prompt. So a
//! token of another request's text is known by its block. How a block's text repeats says [`Kind`].
//!
//! The rows' tokens are those that the embedding's gather reads in the GPU's memory, as in
//! `two_gpus/story.rs`. The seed in a row's settings says whose it is. Of each step the sampler
//! says on standard error, in a line that begins with [`STEP`], what each request took in
//! ([`Took`]). Nothing here is about the kernels whose names the bodies have.
use super::widths::VOCAB;
use coral_ffi_fakes::bodies::{give_body, read, write, Launched};
use std::collections::BTreeMap;
use std::sync::Mutex;

const GATHER: &str = "coral_embed_gather";
/// Gemma's, whose rows are taken times a number.
const GATHER_SCALED: &str = "coral_embed_gather_scaled";
/// Gemma's of a table that lies in halves: a GPU's part of the gather.
const GATHER_PART: &str = "coral_embed_rows";
/// Gemma's of a step in which tokens stand for the rows of a picture.
const GATHER_OR_PLACE: &str =
    "triton_poi_fused_bitwise_and_ge_index_lt_mul_scalar_tensor_sub_unsqueeze_where_0";
/// The rows of a picture, and the numbers of a row of the table.
const PLACES: u64 = 256;
const WIDTH: u64 = 5376;
const SAMPLE: &str = "coral_sample_bf16";
/// A row's settings, 4 bytes each, and which of them is the first half of its request's seed.
const SETTINGS: usize = 7;
const SEED: usize = 4;

/// The tokens of a block.
pub const BLOCK: u64 = 64;
/// The tokens of a circle.
const CIRCLE: u64 = 8;
/// The tokens of a text of [`Kind::NeverTheSame`]: a prime.
const PRIME: u64 = 31;

/// How the text of a block goes on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// In a circle of [`CIRCLE`] tokens: what followed a token follows it again.
    Circle,
    /// In a circle that leaves one token out behind every fourth place or so ([`leaves_one_out`]).
    Jumps,
    /// Each token comes back, and never with one behind it that stood there before: from place to
    /// place it goes on by a number of tokens that is another one in each round of [`PRIME`]
    /// places.
    NeverTheSame,
    /// No token comes twice, for as many as a block has.
    AllNew,
}

/// The kind of `block`: of eight blocks five are circles.
pub fn kind(block: u64) -> Kind {
    match block % 8 {
        5 => Kind::Jumps,
        6 => Kind::NeverTheSame,
        7 => Kind::AllNew,
        _ => Kind::Circle,
    }
}

/// The block of a token, and its place there.
fn placed(token: u64) -> (u64, u64) {
    (
        token.saturating_sub(1) / BLOCK,
        token.saturating_sub(1) % BLOCK,
    )
}

/// The token at place `at` of `block`.
fn token(block: u64, at: u64) -> u64 {
    1 + block * BLOCK + at
}

/// Behind which places a text of [`Kind::Jumps`] leaves a token out: one in four, in no order, or
/// the look-up would learn the order and be right each time.
fn leaves_one_out(pos: u64) -> bool {
    let x = (pos + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let x = (x ^ (x >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (x ^ (x >> 32)).is_multiple_of(4)
}

/// The token after `last` at place `pos`, in the same block. Two different tokens of a block's text
/// have different next tokens at the same place.
pub fn next(last: u64, pos: u64) -> u64 {
    let (block, at) = placed(last);
    let then = match kind(block) {
        Kind::Circle => (at + 1) % CIRCLE,
        Kind::Jumps => (at + 1 + u64::from(leaves_one_out(pos))) % CIRCLE,
        // By 1 to 29 tokens. A prompt goes by 30.
        Kind::NeverTheSame => (at + 1 + pos / PRIME % (PRIME - 2)) % PRIME,
        Kind::AllNew => (at + 1) % BLOCK,
    };
    token(block, then)
}

/// A prompt of `len` tokens in `block`.
pub fn prompt(block: u64, len: u64) -> Vec<u64> {
    let at = |i: u64| match kind(block) {
        Kind::Circle | Kind::Jumps => i % CIRCLE,
        Kind::NeverTheSame => i * (PRIME - 1) % PRIME,
        Kind::AllNew => i,
    };
    (0..len).map(|i| token(block, at(i))).collect()
}

/// The first `n` tokens behind `prompt`.
pub fn tokens_after(prompt: &[u64], n: u64) -> Vec<u64> {
    let (mut last, from) = (prompt.last().copied().unwrap_or(0), prompt.len() as u64);
    let one = |i| {
        last = next(last, from + i - 1);
        last
    };
    (0..n).map(one).collect()
}

/// What a line begins with that says what a step took in: a [`Took`] for each request, a space
/// between.
pub const STEP: &str = "STEP";

/// What one step took in of one request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Took {
    /// Its request, by the seed.
    pub seed: u64,
    /// The place of its last token.
    pub place: u64,
    /// The draft tokens behind that.
    pub submitted: u64,
    /// Those of them that are the token which the row before gives, up to the first that is not.
    pub accepted: u64,
    /// The draft tokens of another block than its last token's.
    pub of_another: u64,
}

impl std::fmt::Display for Took {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}:{}:{}:{}:{}",
            self.seed, self.place, self.submitted, self.accepted, self.of_another
        )
    }
}

impl Took {
    /// What [`Took`]'s `Display` wrote.
    pub fn read(part: &str) -> Option<Took> {
        let numbers: Vec<u64> = part
            .split(':')
            .map(|n| n.parse().ok())
            .collect::<Option<_>>()?;
        let [seed, place, submitted, accepted, of_another] = numbers[..] else {
            return None;
        };
        Some(Took {
            seed,
            place,
            submitted,
            accepted,
            of_another,
        })
    }
}

/// What the rows `(seed, token, place)` of a step are, request by request. A row without a seed is
/// of nobody: a launch has the size that was captured.
pub fn taken(rows: &[(u64, u64, u64)]) -> Vec<Took> {
    let mut all: Vec<Took> = vec![];
    // The row before, and the block of its request's last token.
    let (mut before, mut own) = (None, 0);
    for &(seed, input, place) in rows.iter().filter(|r| r.0 != 0) {
        match (all.last_mut(), before) {
            (Some(t), Some((last, at))) if t.seed == seed && place == at + 1 => {
                t.accepted += u64::from(t.accepted == t.submitted && next(last, at) == input);
                t.submitted += 1;
                t.of_another += u64::from(placed(input).0 != own);
            }
            _ => {
                own = placed(input).0;
                all.push(Took {
                    seed,
                    place,
                    ..Took::default()
                });
            }
        }
        before = Some((input, place));
    }
    all
}

/// The token of each row of a GPU's step, and the rows that it samples when these are not all.
type Rows = (Vec<u64>, Option<Vec<u64>>);

/// Those of each GPU: two of them take in the tokens of a step side by side.
static ROWS: Mutex<BTreeMap<i32, Rows>> = Mutex::new(BTreeMap::new());

/// A row that the last step sampled for a request: its place in the step, the token that it took
/// in, and that token's place in its text.
pub type Sampled = (u64, u64, u64);

/// Those of GPU 0's last step, until somebody asked for them.
static SAMPLED: Mutex<Option<Vec<Sampled>>> = Mutex::new(None);

/// The rows that the last step on GPU 0 sampled for somebody. `None`: nothing was sampled since
/// they were asked for.
#[allow(dead_code, reason = "for a server whose drafter goes on from them")]
pub fn sampled() -> Result<Option<Vec<Sampled>>, String> {
    Ok(SAMPLED.lock().map_err(|_| "a body panicked")?.take())
}

/// **Gives the gather and the sampler their bodies.**
pub fn install() {
    give_body(GATHER, gather);
    give_body(GATHER_SCALED, gather);
    give_body(GATHER_PART, gather_part);
    give_body(GATHER_OR_PLACE, gather_or_place);
    give_body(SAMPLE, sample);
}

fn arg(l: &Launched<'_>, i: usize) -> Result<u64, String> {
    l.word(i).ok_or(format!("argument {i} is not 8 bytes"))
}

/// The numbers of `each` bytes at `addr`, `n` of them.
fn numbers(l: &Launched<'_>, addr: u64, each: usize, n: u64) -> Result<Vec<u64>, String> {
    let len = usize::try_from(n).map_err(|e| e.to_string())? * each;
    let bytes = read(l.device, addr, len)?;
    Ok(bytes
        .chunks_exact(each)
        .map(|b| b.iter().rev().fold(0, |x, b| x << 8 | u64::from(*b)))
        .collect())
}

/// `ids, table, out, err, rows, n, table's rows`: a table of the vocabulary is the embedding, any
/// other one the rows of the step.
fn gather(l: &Launched<'_>) -> Result<(), String> {
    let ids = numbers(l, arg(l, 0)?, 4, arg(l, 4)?)?;
    let mut all = ROWS.lock().map_err(|_| "a body panicked")?;
    let rows = all.entry(l.device).or_default();
    if arg(l, 6)? == VOCAB {
        *rows = (ids, None);
    } else {
        rows.1 = Some(ids);
    }
    Ok(())
}

/// `ids, part, out, rows, n, the part's first row, the part's rows`: every GPU is given the tokens
/// of all rows. Refused: a part that is no equal run of the vocabulary.
fn gather_part(l: &Launched<'_>) -> Result<(), String> {
    let (first, held) = (arg(l, 5)?, arg(l, 6)?);
    if held == 0 || !VOCAB.is_multiple_of(held) || !first.is_multiple_of(held) || first >= VOCAB {
        return Err(format!(
            "the rows {first} to {} of a table of {VOCAB}",
            first + held
        ));
    }
    let ids = numbers(l, arg(l, 0)?, 4, arg(l, 3)?)?;
    ROWS.lock()
        .map_err(|_| "a body panicked")?
        .insert(l.device, (ids, None));
    Ok(())
}

/// `at, kept, table, out, vocab, places of all kept pictures, numbers`, the last of 4 bytes: `at`
/// is a row's token, or behind the vocabulary the place of a picture's row among those of all kept
/// ones. Such a row is no token of any text, and what it gives is none of the vocabulary.
fn gather_or_place(l: &Launched<'_>) -> Result<(), String> {
    let all: [u8; 4] = l
        .args
        .get(6)
        .and_then(|a| (&a[..]).try_into().ok())
        .ok_or("argument 6 is not 4 bytes")?;
    if arg(l, 4)? != VOCAB {
        return Err(format!("a vocabulary of {} tokens", arg(l, 4)?));
    }
    let at = numbers(l, arg(l, 0)?, 4, u64::from(u32::from_le_bytes(all)) / WIDTH)?;
    let word = |at: u64| {
        if at < VOCAB {
            at
        } else {
            VOCAB + (at - VOCAB) % PLACES
        }
    };
    ROWS.lock()
        .map_err(|_| "a body panicked")?
        .insert(l.device, (at.into_iter().map(word).collect(), None));
    Ok(())
}

/// `logits, settings, places, out, rows, vocab`.
fn sample(l: &Launched<'_>) -> Result<(), String> {
    let n = arg(l, 4)?;
    let settings = numbers(l, arg(l, 1)?, 4, n * SETTINGS as u64)?;
    let places = numbers(l, arg(l, 2)?, 8, n)?;
    let all = ROWS.lock().map_err(|_| "a body panicked")?;
    let rows = all.get(&l.device).ok_or("no step on this GPU")?;
    let row = |(j, place): (usize, &u64)| {
        let row = rows
            .1
            .as_ref()
            .map_or(Some(j), |s| usize::try_from(*s.get(j)?).ok())?;
        Some((
            *settings.get(j * SETTINGS + SEED)?,
            *rows.0.get(row)?,
            *place,
        ))
    };
    let sampled: Vec<_> = places
        .iter()
        .enumerate()
        .map(row)
        .collect::<Option<_>>()
        .ok_or("it samples a row that the step has not")?;
    // Every GPU of a model takes in the same rows.
    if l.device == 0 {
        let at = |j: usize| rows.1.as_ref().map_or(j as u64, |s| s[j]);
        let of_somebody = sampled.iter().enumerate().filter(|(_, row)| row.0 != 0);
        let of_somebody = of_somebody.map(|(j, row)| (at(j), row.1, row.2)).collect();
        *SAMPLED.lock().map_err(|_| "a body panicked")? = Some(of_somebody);
        let took: Vec<String> = taken(&sampled).iter().map(Took::to_string).collect();
        eprintln!("{STEP} {}", took.join(" "));
    }
    let out: Vec<u8> = sampled
        .iter()
        .flat_map(|(_, last, place)| next(*last, *place).to_le_bytes())
        .collect();
    write(l.device, arg(l, 3)?, &out)
}
