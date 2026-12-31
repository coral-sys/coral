//! **A trained draft head on the fake GPUs**, beside the model of `repeating_text.rs`: its kernels
//! read what the plan gives them. The token of a row and its place come from the fake GPU's memory
//! at the launches that read them there, a further pass's token through the kernel that feeds it
//! from the pass before, and the head proposes the token that follows the two. So a pass that is
//! given another row's token, or a place that is not its own, proposes a wrong token, and the model
//! takes it back.
//!
//! It says on standard error what it saw, a line each: [`PASS`] the size of a pass that proposed,
//! [`KEPT`] how many rows of the model's last step it was given right and how many rows it has, and
//! [`WRONG`] what was not as the model's step left it, or was another one on another GPU. No row of
//! numbers is looked at.
use crate::story::{kind, next, sampled, Kind, BLOCK};
use coral_ffi_fakes::bodies::{give_body, read, write, Launched};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, OnceLock};

/// The kernel that reads the table of angles, for the model and for the head, and the one that
/// feeds a pass its tokens.
const ANGLES: &str = "coral_rope_rows_gather";
const FEED: &str = "triton_poi_fused__to_copy_bitwise_and_eq_gather_ge_lt_scalar_tensor_where_0";

/// Where a launch says how many rows it has.
#[allow(dead_code, reason = "each program has the head of one card")]
pub enum Rows {
    /// A block for each.
    Blocks,
    /// This argument, of 4 bytes.
    Argument(usize),
}

/// **The two kernels of a card's head that have a body here**: the first of a pass, which reads the
/// token of each row at its first argument, and the pick.
pub struct Kernels {
    /// The names of the two.
    pub input: &'static str,
    pub pick: &'static str,
    /// Their rows.
    pub input_rows: Rows,
    pub pick_rows: Rows,
    /// The argument at which the pick writes the tokens.
    pub picked: usize,
    /// Whether the model reads its own table of angles by [`ANGLES`] too. It does so before the
    /// head does, so the first table that a GPU reads is the model's.
    pub model_reads_angles: bool,
}
#[allow(dead_code, reason = "each program has the head of one card")]
pub const H100: Kernels = Kernels {
    input: "coral_draft_head_input",
    pick: "coral_first_largest",
    input_rows: Rows::Blocks,
    pick_rows: Rows::Blocks,
    picked: 1,
    model_reads_angles: false,
};
/// PyTorch's compiler names its kernels by their operations: the word's row of the table with its
/// norm, and the largest of the logits with its name.
#[allow(dead_code, reason = "each program has the head of one card")]
pub const MI210: Kernels = Kernels {
    input: "triton_red_fused__to_copy_add_index_mean_mul_pow_rsqrt_0",
    pick: "triton_red_fused__to_copy_abs_argmax_eq_gather_index_mul_ne_scalar_tensor_select_unsqueeze_where_0",
    input_rows: Rows::Argument(4),
    pick_rows: Rows::Argument(3),
    picked: 0,
    model_reads_angles: true,
};

/// The places of a page, of either card's server.
const PAGE: u64 = 16;

pub const PASS: &str = "HEAD-PASS";
pub const KEPT: &str = "HEAD-KEPT";
pub const WRONG: &str = "HEAD-WRONG";

/// The option that says how the head is, and what it takes: right; wrong each time; or with a fault
/// planted, that each row takes the token of the row behind it, that a place is one too far, or
/// that a further pass is fed by the host and not by the pass before.
pub const HOW: &str = "--head";
pub const KINDS: [&str; 5] = [
    "right",
    "wrong",
    "neighbours-token",
    "a-place-too-far",
    "not-fed",
];
static HEAD: OnceLock<(String, &Kernels)> = OnceLock::new();

fn is(kind: &str) -> bool {
    HEAD.get().is_some_and(|k| k.0 == kind)
}

/// The rows of the pass that runs on a GPU: their tokens and places, whichever is read first, and
/// what the pass before proposed, with the places that the next one has to have.
#[derive(Default)]
struct Pass {
    /// How many passes ran on the GPU before it.
    before: u64,
    tokens: Option<Vec<u64>>,
    places: Option<Vec<u64>>,
    after: BTreeSet<(u64, u64)>,
}

/// What the fake GPUs' memory has of the head: the pass that each GPU runs, and the model's table
/// of angles there, which is the first that a GPU reads.
struct Heads {
    passes: BTreeMap<i32, Pass>,
    tables: BTreeMap<i32, u64>,
}
static NOW: Mutex<Heads> = Mutex::new(Heads {
    passes: BTreeMap::new(),
    tables: BTreeMap::new(),
});

impl Heads {
    /// The pass on GPU `device` that a launch gives its tokens or places to: the one that runs, or
    /// a new one where that one `has` them.
    fn pass(&mut self, device: i32, has: fn(&Pass) -> bool) -> &mut Pass {
        let pass = self.passes.entry(device).or_default();
        if has(pass) {
            *pass = Pass {
                before: pass.before + 1,
                after: std::mem::take(&mut pass.after),
                ..Pass::default()
            };
        }
        pass
    }

    /// GPU `device` has read something more of its pass. Where that was the last of it, the pass
    /// begins: every GPU has the same rows, and GPU 0, which samples for the model, tells what it
    /// was given.
    fn read(&mut self, device: i32) -> Result<(), String> {
        let whole = |p: &Pass| p.tokens.is_some() && p.places.is_some();
        let Some(pass) = self.passes.get(&device).filter(|p| whole(p)) else {
            return Ok(());
        };
        let other = self.passes.iter().find(|(at, p)| {
            **at != device
                && whole(p)
                && p.before == pass.before
                && (&p.tokens, &p.places) != (&pass.tokens, &pass.places)
        });
        if let Some((at, _)) = other {
            eprintln!(
                "{WRONG} pass {}: GPU {device} has other rows than GPU {at}",
                pass.before
            );
        }
        if device != 0 {
            return Ok(());
        }
        // The first pass behind a step keeps its rows. The next one stands one place behind the
        // last row of a request that was kept.
        if let (Some(rows), Some(pass)) = (sampled()?, self.passes.get_mut(&device)) {
            kept(pass, &rows);
            pass.after = rows
                .iter()
                .map(|(_, token, place)| (next(*token, *place), place + 1))
                .collect();
        }
        Ok(())
    }
}

/// The server with the head of `kernels` that the first two of `words` name, and the other words.
pub fn install<'a>(kernels: &'static Kernels, words: &'a [String]) -> Result<&'a [String], String> {
    let [name, how, rest @ ..] = words else {
        return Err(format!("{HOW} and one of {KINDS:?}"));
    };
    if name != HOW || !KINDS.contains(&how.as_str()) {
        return Err(format!("{name} {how}: {HOW} and one of {KINDS:?}"));
    }
    HEAD.set((how.clone(), kernels))
        .map_err(|_| "one head a start")?;
    give_body(kernels.input, input);
    give_body(ANGLES, angles);
    give_body(FEED, feed);
    give_body(kernels.pick, pick);
    Ok(rest)
}

fn arg(l: &Launched<'_>, i: usize) -> Result<u64, String> {
    l.word(i).ok_or(format!("argument {i} is not 8 bytes"))
}

/// The `n` numbers of `each` bytes at `addr`.
fn numbers(l: &Launched<'_>, addr: u64, each: usize, n: u64) -> Result<Vec<u64>, String> {
    let len = usize::try_from(n).map_err(|e| e.to_string())? * each;
    let bytes = read(l.device, addr, len)?;
    Ok(bytes
        .chunks_exact(each)
        .map(|b| b.iter().rev().fold(0, |x, b| x << 8 | u64::from(*b)))
        .collect())
}

/// The rows of a launch.
fn rows(l: &Launched<'_>, of: &Rows) -> Result<u64, String> {
    let Rows::Argument(i) = of else {
        return Ok(u64::from(l.grid[0]));
    };
    let four: Option<[u8; 4]> = l.args.get(*i).and_then(|a| (&a[..]).try_into().ok());
    let four = four.ok_or(format!("argument {i} is not 4 bytes"))?;
    Ok(u64::from(u32::from_le_bytes(four)))
}

fn kernels() -> Result<&'static Kernels, String> {
    HEAD.get().map(|h| h.1).ok_or("no head".into())
}

/// `has, src, kept picks, the host's tokens, out, kept, vocab`, and the rows, 4 bytes.
fn feed(l: &Launched<'_>) -> Result<(), String> {
    let rows = rows(l, &Rows::Argument(7))?;
    let (has, src) = (
        numbers(l, arg(l, 0)?, 4, rows)?,
        numbers(l, arg(l, 1)?, 4, rows)?,
    );
    let mut out = numbers(l, arg(l, 3)?, 4, rows)?;
    for (j, to) in out
        .iter_mut()
        .enumerate()
        .filter(|(j, _)| has[*j] == 1 && !is("not-fed"))
    {
        *to = numbers(l, arg(l, 2)? + 8 * src[j], 8, 1)?[0];
    }
    write(
        l.device,
        arg(l, 4)?,
        &out.iter()
            .flat_map(|t| u32::try_from(*t).unwrap_or(u32::MAX).to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

/// The token of each row: a pass's own first launch.
fn input(l: &Launched<'_>) -> Result<(), String> {
    let mut tokens = numbers(l, arg(l, 0)?, 4, rows(l, &kernels()?.input_rows)?)?;
    if is("neighbours-token") {
        tokens.rotate_left(1);
    }
    let mut now = NOW.lock().map_err(|_| "a body panicked")?;
    now.pass(l.device, |p| p.tokens.is_some()).tokens = Some(tokens);
    now.read(l.device)
}

/// `places, table, err, cos, sin, rows, ..`: of the model's table nothing is looked at.
fn angles(l: &Launched<'_>) -> Result<(), String> {
    let mut now = NOW.lock().map_err(|_| "a body panicked")?;
    let table = arg(l, 1)?;
    if kernels()?.model_reads_angles && *now.tables.entry(l.device).or_insert(table) == table {
        return Ok(());
    }
    let mut places = numbers(l, arg(l, 0)?, 8, arg(l, 5)?)?;
    if is("a-place-too-far") {
        places.iter_mut().for_each(|p| *p += 1);
    }
    now.pass(l.device, |p| p.places.is_some()).places = Some(places);
    now.read(l.device)
}

/// What the pass that keeps the rows of the last step was given for `rows`, those that the step
/// sampled: the token that follows each, and its place. At the last place of a page the token is 0,
/// whatever follows: it stands on the next page, and a kept page may go on in another chat with
/// another token. A row from the first wrong draft token of a request on is left out: it has no
/// token of the request, and the engine gives the head 0 for it.
fn kept(pass: &Pass, rows: &[(u64, u64, u64)]) {
    let none = vec![];
    let tokens = pass.tokens.as_ref().unwrap_or(&none);
    let places = pass.places.as_ref().unwrap_or(&none);
    let (mut right, mut asked) = (0, 0);
    let mut before: Option<(u64, u64, u64)> = None;
    let mut rejected = false;
    for &(row, token, place) in rows {
        // The row before it is of the same request where the places follow each other in one text.
        let same = |b: &(u64, u64, u64)| {
            (b.0 + 1, b.2 + 1) == (row, place)
                && b.1.saturating_sub(1) / BLOCK == token.saturating_sub(1) / BLOCK
        };
        rejected = before
            .filter(same)
            .is_some_and(|b| rejected || next(b.1, b.2) != token);
        before = Some((row, token, place));
        if rejected {
            continue;
        }
        asked += 1;
        let at = usize::try_from(row).unwrap_or(usize::MAX);
        let has = tokens.get(at).copied().zip(places.get(at).copied());
        let after = if (place + 1).is_multiple_of(PAGE) {
            0
        } else {
            next(token, place)
        };
        if has == Some((after, place)) {
            right += 1;
        } else {
            eprintln!("{WRONG} row {row} of a step had token {token} at place {place}; the head keeps {has:?} for it");
        }
    }
    eprintln!("{KEPT} {right} of {asked} in {}", tokens.len());
}

/// The token behind the two of its row, for each request. It ends a pass that proposes.
fn pick(l: &Launched<'_>) -> Result<(), String> {
    let of = kernels()?;
    let rows = usize::try_from(rows(l, &of.pick_rows)?).map_err(|e| e.to_string())?;
    let mut now = NOW.lock().map_err(|_| "a body panicked")?;
    let pass = now.passes.get_mut(&l.device);
    let pass = pass.ok_or("a draft token before any row")?;
    let (Some(tokens), Some(places)) = (&pass.tokens, &pass.places) else {
        return Err("a draft token of a pass that has not read its rows".into());
    };
    if tokens.len() < rows || places.len() < rows {
        return Err(format!(
            "{rows} requests, {} tokens and {} places",
            tokens.len(),
            places.len()
        ));
    }
    let pairs: Vec<(u64, u64)> = tokens
        .iter()
        .copied()
        .zip(places.iter().copied())
        .take(rows)
        .collect();
    // A row behind the live ones has what stood there. A text without a repeat has each of its
    // tokens at one place, so a row that has one of them is known by it.
    let once = |token: u64| kind(token.saturating_sub(1) / BLOCK) == Kind::AllNew;
    for (j, (token, place)) in pairs.iter().enumerate() {
        let of_token: Vec<_> = pass.after.iter().filter(|a| a.0 == *token).collect();
        if (j == 0 || (once(*token) && !of_token.is_empty()))
            && !pass.after.contains(&(*token, *place))
        {
            eprintln!("{WRONG} request {j} of a pass drafts from token {token} at place {place}, and before it stood {of_token:?}");
        }
    }
    let one = |(token, place): &(u64, u64)| {
        let right = next(*token, *place);
        if is("wrong") {
            next(right, place + 1)
        } else {
            right
        }
    };
    let proposed: Vec<u64> = pairs.iter().map(one).collect();
    pass.after = proposed
        .iter()
        .copied()
        .zip(pairs.iter().map(|p| p.1 + 1))
        .collect();
    eprintln!("{PASS} {rows}");
    write(
        l.device,
        arg(l, of.picked)?,
        &proposed
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}
