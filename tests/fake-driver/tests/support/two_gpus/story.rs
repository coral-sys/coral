//! **A second sampler for the fake GPUs, whose token follows from the token that its row computed
//! on** ([`install`]): the token after `w` at position `p` is [`next`] of the two, for every
//! request alike. So what a request hears is one [`story`], and a row that computed on a wrong
//! token is heard as another token. [`super::pick`]'s sampler is told no such thing: its tokens are
//! the same whatever a row reads.
//!
//! The tokens are those that the embedding's gather reads in its GPU's memory. A record that
//! samples only some of its rows gathers those before the head, by the same kernel. Nothing here is
//! about the kernels whose names the bodies have.
use super::pick::{note, tokens_of};
use super::widths::{AS_SERVED, HEAD_VOCAB, VOCAB};
use coral_ffi_fakes::bodies::{give_body, read, write, Launched};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::Mutex;

const GATHER: &str = "coral_embed_gather";
/// Gemma's, whose rows are taken times a number.
const GATHER_SCALED: &str = "coral_embed_gather_scaled";
/// Gemma's of a table that lies in halves: a GPU's part of the gather.
const GATHER_PART: &str = "coral_embed_rows";
/// Gemma's of a record in which tokens stand for the rows of a picture.
const GATHER_OR_PLACE: &str =
    "triton_poi_fused_bitwise_and_ge_index_lt_mul_scalar_tensor_sub_unsqueeze_where_0";
/// The rows of a picture, and the numbers of a row of the table.
const PLACES: i64 = 256;
const WIDTH: usize = 5376;
const SAMPLE: &str = "coral_sample_bf16";

/// Whether each story falls into a circle ([`fall_into_circles`]).
static CIRCLES: AtomicBool = AtomicBool::new(false);
/// The tokens of the circle, the first ones of the vocabulary, and one token in how many leads
/// there.
const CIRCLE: i64 = 24;
const LEADS: i64 = 29;

/// From now on each story goes round in one circle of tokens behind the first token that leads
/// there: so what followed a token has followed it before, and before that it has not. For servers
/// that look for draft tokens in a text. A program says it once, in its server's process and in its
/// own.
#[allow(dead_code, reason = "for the program whose server takes draft tokens")]
pub fn fall_into_circles() {
    CIRCLES.store(true, Ordering::SeqCst);
}

/// The token after `token` at position `pos`: in the vocabulary, and not 0.
pub fn next(token: i64, pos: i64) -> i64 {
    let circles = CIRCLES.load(Ordering::SeqCst);
    if circles && (1..=CIRCLE).contains(&token) {
        return 1 + token % CIRCLE;
    }
    let then =
        1 + (31 * token + 17 * pos + 5).rem_euclid(i64::try_from(VOCAB).unwrap_or(i64::MAX) - 1);
    if circles && then % LEADS == 0 {
        1 + then % CIRCLE
    } else {
        then
    }
}

/// Another token than `token`, in the vocabulary, and not 0.
fn other(token: i64) -> i64 {
    1 + token.rem_euclid(i64::try_from(VOCAB).unwrap_or(i64::MAX) - 1)
}

/// What a request for `prompt` hears: its first `n` tokens.
pub fn story(prompt: &[u32], n: usize) -> Vec<i64> {
    let mut last = prompt.last().map_or(0, |w| i64::from(*w));
    let tokens = (prompt.len()..).take(n).map(|place| {
        last = next(last, i64::try_from(place).unwrap_or(i64::MAX) - 1);
        last
    });
    tokens.collect()
}

/// A GPU's record: the token of each of its rows, and the rows that it samples when these are not
/// all.
type Record = (Vec<i64>, Option<Vec<i64>>);

static RECORDS: Mutex<BTreeMap<i32, Record>> = Mutex::new(BTreeMap::new());

/// The tokens, each with its position, that no token comes after ([`end_in_a_fault`]).
static LAST: Mutex<BTreeSet<(i64, i64)>> = Mutex::new(BTreeSet::new());

/// The token that it leaves there.
static NO_TOKEN: AtomicI64 = AtomicI64::new(-1);

/// The token of each row of the record that runs on GPU `device`.
#[allow(dead_code, reason = "for the programs whose attention has eyes")]
pub fn rows_of(device: i32) -> Vec<i64> {
    RECORDS
        .lock()
        .ok()
        .and_then(|r| r.get(&device).map(|r| r.0.clone()))
        .unwrap_or_default()
}

/// Which rows the sampler gives a wrong token: a control, which a test of the tokens has to hear.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spoil {
    /// Nothing.
    Nothing,
    /// A row that computed on this token at this position.
    On(i64, i64),
    /// Every row at position 0: of a record's rows, those that no request has, when each request's
    /// prompt has two tokens and more.
    Position0,
}

/// The [`Spoil`] that holds, and how many tokens it spoiled.
static SPOILED: Mutex<(Spoil, usize)> = Mutex::new((Spoil::Nothing, 0));

/// From now on the sampler gives `what` another token than the right one. Gives back how many
/// tokens were spoiled since it was called last.
pub fn spoil(what: Spoil) -> usize {
    SPOILED
        .lock()
        .map_or(0, |mut s| std::mem::replace(&mut *s, (what, 0)).1)
}

/// From now on the sampler has no token for a row that computed on one of `after`, a token and its
/// position: it leaves one below 0, which the rule keeps for no request, so the request ends in a
/// fault. [`no_token_is`] names another one.
pub fn end_in_a_fault(after: BTreeSet<(i64, i64)>) {
    if let Ok(mut l) = LAST.lock() {
        *l = after;
    }
}

/// From now on the sampler leaves `token` where it has none ([`end_in_a_fault`]): one that the
/// vocabulary has not.
pub fn no_token_is(token: i64) {
    NO_TOKEN.store(token, Ordering::SeqCst);
}

/// **Gives the gather and the sampler their bodies.** Startup of a session gives the sampler
/// another one, so a test calls this after it.
pub fn install() {
    if let Ok(mut r) = RECORDS.lock() {
        r.clear();
    }
    end_in_a_fault(BTreeSet::new());
    no_token_is(-1);
    give_body(GATHER, gather);
    give_body(GATHER_SCALED, gather);
    give_body(GATHER_PART, gather_part);
    give_body(GATHER_OR_PLACE, gather_or_place);
    give_body(SAMPLE, sample);
}

fn arg(l: &Launched<'_>, i: usize) -> Result<u64, String> {
    l.word(i).ok_or(format!("argument {i} is not 8 bytes"))
}

fn size(x: u64) -> Result<usize, String> {
    usize::try_from(x).map_err(|e| e.to_string())
}

/// `ids, table, out, err, rows, n, table's rows`: a table of the vocabulary is the embedding, any
/// other one the rows of the record.
fn gather(l: &Launched<'_>) -> Result<(), String> {
    let bytes = read(l.device, arg(l, 0)?, 4 * size(arg(l, 4)?)?)?;
    let ids = bytes
        .chunks_exact(4)
        .map(|b| i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])))
        .collect();
    let mut records = RECORDS.lock().map_err(|_| "a test panicked in a body")?;
    let record = records.entry(l.device).or_default();
    if [VOCAB, HEAD_VOCAB, AS_SERVED.tokens()].contains(&arg(l, 6)?) {
        *record = (ids, None);
    } else {
        record.1 = Some(ids);
    }
    Ok(())
}

/// `ids, part, out, rows, n, the part's first row, the part's rows`: every GPU is given the tokens
/// of all rows. Refused: a part that is no equal run of the vocabulary.
fn gather_part(l: &Launched<'_>) -> Result<(), String> {
    let (first, held) = (arg(l, 5)?, arg(l, 6)?);
    if held == 0 || VOCAB % held != 0 || first % held != 0 || first >= VOCAB {
        return Err(format!(
            "the rows {first} to {} of a table of {VOCAB}",
            first + held
        ));
    }
    let bytes = read(l.device, arg(l, 0)?, 4 * size(arg(l, 3)?)?)?;
    let ids = bytes
        .chunks_exact(4)
        .map(|b| i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])))
        .collect();
    RECORDS
        .lock()
        .map_err(|_| "a test panicked in a body")?
        .insert(l.device, (ids, None));
    Ok(())
}

/// `at, kept, table, out, vocab, places of all kept pictures, numbers`, the last of 4 bytes: `at`
/// is a row's token, or the place of a picture's row among those of all kept ones, after the
/// vocabulary.
fn gather_or_place(l: &Launched<'_>) -> Result<(), String> {
    let numbers: [u8; 4] = l
        .args
        .get(6)
        .and_then(|a| (&a[..]).try_into().ok())
        .ok_or("argument 6 is not 4 bytes")?;
    let (rows, vocab) = (
        size(u64::from(u32::from_le_bytes(numbers)))? / WIDTH,
        i64::try_from(VOCAB).map_err(|e| e.to_string())?,
    );
    if arg(l, 4)? != VOCAB {
        return Err(format!("a vocabulary of {} tokens", arg(l, 4)?));
    }
    let bytes = read(l.device, arg(l, 0)?, 4 * rows)?;
    let token = |b: &[u8]| {
        let at = i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        if at < vocab {
            at
        } else {
            vocab + (at - vocab) % PLACES
        }
    };
    let mut records = RECORDS.lock().map_err(|_| "a test panicked in a body")?;
    records.insert(l.device, (bytes.chunks_exact(4).map(token).collect(), None));
    Ok(())
}

/// `logits, words, pos, out, rows, vocab`.
fn sample(l: &Launched<'_>) -> Result<(), String> {
    let rows = size(arg(l, 4)?)?;
    let places = tokens_of(&read(l.device, arg(l, 2)?, 8 * rows)?, rows).ok_or("a short read")?;
    let records = RECORDS.lock().map_err(|_| "a test panicked in a body")?;
    let (tokens, sampled) = records.get(&l.device).ok_or("no record on this GPU")?;
    let last = LAST.lock().map_err(|_| "a test panicked")?;
    let mut spoiled = SPOILED.lock().map_err(|_| "a test panicked")?;
    let mut token = |j: usize| {
        let row = sampled
            .as_ref()
            .map_or(Some(j), |s| usize::try_from(*s.get(j)?).ok())?;
        let on = (*tokens.get(row)?, places[j]);
        if last.contains(&on) {
            return Some(NO_TOKEN.load(Ordering::SeqCst));
        }
        let wrong =
            spoiled.0 == Spoil::On(on.0, on.1) || (spoiled.0 == Spoil::Position0 && on.1 == 0);
        spoiled.1 += usize::from(wrong);
        let right = next(on.0, on.1);
        Some(if wrong { other(right) } else { right })
    };
    let out: Vec<i64> = (0..rows)
        .map(&mut token)
        .collect::<Option<_>>()
        .ok_or("it samples a row that the record has not")?;
    write(
        l.device,
        arg(l, 3)?,
        &out.iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<u8>>(),
    )?;
    note(l.device, out);
    Ok(())
}
