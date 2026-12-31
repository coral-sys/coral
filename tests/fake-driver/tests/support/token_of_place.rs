//! **The tokens that the fake GPU samples** in servers on the fake H100: the token behind a place
//! is [`token`] of that place, whoever asks, so each client's tokens are known before it asks. No
//! other kernel runs.
use coral_ffi_fakes::bodies::{give_body, read, write, Body, Launched};
use coral_ffi_fakes::host_time::{begin, on};
use coral_ffi_fakes::recorder::take_calls;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

/// The sampler's symbol in the H100's kernel table.
const SYMBOL: &str = "coral_sample_bf16";
/// A row's settings, 4 bytes each: how the token is picked, and at [`SEED`] the request's seed.
const SETTINGS: usize = 7;
const SEED: usize = 4;
/// vLLM's pick of a draft token, the second of its two launches, and the kernels that ran before it
/// in the same pass: the one that turns the queries by the places of the rows, and the one that
/// gathers the rows whose tokens are picked.
const PICK: &str = "_argmax_finish";
const TURN: &str = "_fused_qk_rmsnorm_rope_gate_kernel";
const GATHER: &str = "coral_embed_gather";
/// More rows than a step has, and fewer than a table of tokens: [`GATHER`] reads both.
const MOST_ROWS: u64 = 32_768;
/// The option of such a server that says how its draft tokens are, and what it takes: all right,
/// every fifth wrong, all wrong, the three of [`ZEROS_FROM`], and [`NONE_BEHIND_A_WRONG_DRAFT`]. A
/// server without speculative decoding is not given it.
pub const HOW: &str = "--drafts";
pub const KINDS: [&str; 7] = [
    "right",
    "fifth-wrong",
    "wrong",
    "first-then-zeros",
    "all-zeros",
    "zero-at-a-page-end",
    "none-behind-a-wrong-draft",
];
/// From this place of a request on, the three kinds before the last have draft tokens of ID 0:
/// `first-then-zeros` in every pass behind a step but the first, which gives the right one,
/// `all-zeros` in each, and `zero-at-a-page-end` behind the last row of a page alone, where a piece
/// in the middle of a prompt ends. vLLM's pick gives ID 0 for a row whose numbers are not finite,
/// and it is a token of the vocabulary too. Before it all draft tokens are right.
#[allow(dead_code, reason = "for the server with a drafter of several passes")]
pub const ZEROS_FROM: u64 = 600;
const FIRST_THEN_ZEROS: usize = 3;
const ALL_ZEROS: usize = 4;
const ZERO_AT_A_PAGE_END: usize = 5;
/// Every fifth draft token is wrong, and from [`ZEROS_FROM`] on the model's own sampler gives no
/// token for the row that such a one is fed to, as for scores that are not finite: `-2`. The row
/// before it is right, and so is the same place once its right token is fed.
const NONE_BEHIND_A_WRONG_DRAFT: usize = 6;
/// The rows of a page.
const PAGE: u64 = 64;
/// The passes that picked draft tokens since the model's own tokens were picked last.
static PASSES: AtomicUsize = AtomicUsize::new(0);

/// The seed of a request whose tokens the pretend GPU has not: below 0, which the rule keeps for no
/// request, so it ends in a fault at its first token.
pub const BREAKS: i32 = 666;

/// The kind of this server, by its place in [`KINDS`].
static KIND: AtomicUsize = AtomicUsize::new(0);
/// Where the places of the last pass's rows lie, and the table of the rows that it picks for, if it
/// does not pick for all.
static PASS: Mutex<(u64, Option<u64>)> = Mutex::new((0, None));
/// What a test does at each launch of [`GATHER`], and of [`TURN`], beside this file's own part.
static BESIDE_GATHER: OnceLock<Body> = OnceLock::new();
static BESIDE_TURN: OnceLock<Body> = OnceLock::new();

/// The model's token behind place `at` of a request, never 0, and one that the small Llama's
/// vocabulary has too.
pub fn token(at: u64) -> u64 {
    1 + at * 37 % 800
}

/// The first `n` tokens behind `prompt`: each goes by its place.
pub fn tokens(prompt: &[u64], n: u64) -> Vec<u64> {
    (0..n).map(|k| token(prompt.len() as u64 - 1 + k)).collect()
}

/// The answer of `n` tokens behind place `at`, as a text that says it before it is given: the text
/// goes on with it, but every eleventh word is another one, so that some of the draft tokens that a
/// request's own text gives go back.
#[allow(dead_code, reason = "for the servers whose texts give draft tokens")]
pub fn said_before(at: u64, n: u64) -> Vec<u64> {
    (0..n)
        .map(|k| token(at + k) + u64::from(k % 11 == 10))
        .collect()
}

/// The same with every word right: all draft tokens of such a text stay, so what goes back is the
/// drafter's alone.
#[allow(dead_code, reason = "for the servers whose texts give draft tokens")]
pub fn said_right(at: u64, n: u64) -> Vec<u64> {
    (0..n).map(|k| token(at + k)).collect()
}

/// Whether the draft token after place `at` is the token there, where the draft tokens are of kind
/// `kind`.
pub fn right(at: u64, kind: usize) -> bool {
    match kind {
        0 | FIRST_THEN_ZEROS | ALL_ZEROS | ZERO_AT_A_PAGE_END => true,
        1 | NONE_BEHIND_A_WRONG_DRAFT => at % 5 != 4,
        _ => false,
    }
}

/// What the first pass after a step read of each request, in the step's order: the places of its
/// rows, and whether all that the network keeps of the places before them is its own.
type Looked = Vec<(Range<u64>, bool)>;
/// The last look that no draft token was made behind, and of each row of the last draft tokens
/// whether it had its own.
static LOOKED: Mutex<(Option<Looked>, Vec<bool>)> = Mutex::new((None, vec![]));

/// The network's pages are looked at in this server: from then on a draft token of nobody's rows is
/// a fault of the look.
static LOOKS: AtomicBool = AtomicBool::new(false);
/// The line of a draft token that belongs to no request of the last look. It is made a wrong one.
pub const NOBODYS: &str = "NOBODYS";

/// The network read the pages of these requests, and its draft tokens come next.
#[allow(
    dead_code,
    reason = "a server without the bodies of the pages looks at nothing"
)]
pub fn looked(all: Looked) {
    LOOKS.store(true, Ordering::SeqCst);
    if let Ok(mut l) = LOOKED.lock() {
        l.0 = Some(all);
    }
}

/// Of each draft token of this pass, whose rows stand at `places`, whether the network read its
/// request's own rows. One whose place is in no request of the look says so ([`NOBODYS`]). The
/// passes behind one step propose tokens for the same requests in the same order.
fn own_rows(places: &[u64]) -> Result<Vec<bool>, String> {
    // A pass has one at least. A launch without any is the model's own, after a piece of a prompt
    // that gives no token.
    if places.is_empty() {
        return Ok(vec![]);
    }
    let mut l = LOOKED.lock().map_err(|_| "a body panicked")?;
    if let Some(all) = l.0.take() {
        // Not every request gets a draft token: the next one that has a row at that place is meant.
        let mut all = all.into_iter();
        let one = |at: &u64| match all.find(|(rows, _)| rows.contains(at)) {
            Some((_, own)) => own,
            None => {
                eprintln!("{NOBODYS} a draft token behind place {at}");
                false
            }
        };
        l.1 = places.iter().map(one).collect();
    }
    if !LOOKS.load(Ordering::SeqCst) {
        return Ok(vec![true; places.len()]);
    }
    if l.1.len() != places.len() {
        eprintln!(
            "{NOBODYS} {} draft tokens, and {} behind the pass before",
            places.len(),
            l.1.len()
        );
    }
    Ok((0..places.len())
        .map(|row| l.1.get(row).copied().unwrap_or(false))
        .collect())
}

/// How many requests the last look was at, if no draft token was made behind it yet.
fn rows_looked_at() -> Result<usize, String> {
    let l = LOOKED.lock().map_err(|_| "a body panicked")?;
    Ok(l.0.as_ref().map_or(0, Vec::len))
}

fn arg(l: &Launched<'_>, i: usize) -> Result<u64, String> {
    l.word(i).ok_or(format!("argument {i} is not 8 bytes"))
}

/// The number of `len` bytes at `addr`.
fn number(l: &Launched<'_>, addr: u64, len: usize) -> Result<u64, String> {
    Ok(read(l.device, addr, len)?
        .iter()
        .rev()
        .fold(0, |n, b| n << 8 | u64::from(*b)))
}

/// The small network of this server picks its draft tokens by the sampler, and asks for the token
/// at the place of a row itself: a drafter that makes a block at once does.
static BY_THE_SAMPLER: AtomicBool = AtomicBool::new(false);

#[allow(dead_code, reason = "for the drafter that makes a block at once")]
pub fn draft_tokens_by_the_sampler() {
    BY_THE_SAMPLER.store(true, Ordering::SeqCst);
}

/// The draft tokens of a pass that asks the sampler, `rows` of them at the places that lie at
/// `places`. A row of a draft token has settings, for its `top_p` is 1, and none behind the rows
/// that there are, where the captured launch has zeros.
fn draft_tokens_of(
    l: &Launched<'_>,
    settings: u64,
    places: u64,
    rows: u64,
) -> Result<Vec<[u8; 8]>, String> {
    let kind = KIND.load(Ordering::SeqCst);
    let each = 4 * SETTINGS;
    let len = usize::try_from(rows).map_err(|e| e.to_string())? * each;
    let there = read(l.device, settings, len)?
        .chunks_exact(each)
        .take_while(|row| row.iter().any(|b| *b != 0))
        .count();
    let places = (0..rows)
        .map(|row| number(l, places + 8 * row, 8))
        .collect::<Result<Vec<_>, String>>()?;
    let own = own_rows(&places[..there])?;
    let one = |(j, at): (usize, &u64)| {
        token(*at) + u64::from(!right(*at, kind) || !own.get(j).copied().unwrap_or(true))
    };
    Ok(places
        .iter()
        .enumerate()
        .map(|x| one(x).to_le_bytes())
        .collect())
}

/// The sampler: `logits, settings, places, out, rows, vocab`, each of 8 bytes. It picks the model's
/// own tokens, and the draft tokens where [`draft_tokens_by_the_sampler`] says so: a pass has no
/// seed, and every request of these tests has one.
fn sample(l: &Launched<'_>) -> Result<(), String> {
    let (settings, places, out, rows) = (arg(l, 1)?, arg(l, 2)?, arg(l, 3)?, arg(l, 4)?);
    if BY_THE_SAMPLER.load(Ordering::SeqCst)
        && read(l.device, settings + 4 * SEED as u64, 4 * (SETTINGS - SEED))?
            .iter()
            .all(|b| *b == 0)
    {
        drop(take_calls());
        return write(
            l.device,
            out,
            &draft_tokens_of(l, settings, places, rows)?.concat(),
        );
    }
    PASSES.store(0, Ordering::SeqCst);
    let kind = KIND.load(Ordering::SeqCst);
    let pick = |row: u64| {
        let seed = read(
            l.device,
            settings + 4 * (SETTINGS as u64 * row + SEED as u64),
            4,
        )?;
        let at = number(l, places + 8 * row, 8)?;
        if kind == NONE_BEHIND_A_WRONG_DRAFT && row > 0 && at > ZEROS_FROM {
            let before = number(l, places + 8 * (row - 1), 8)?;
            if before + 1 == at && !right(before, kind) {
                return Ok((-2i64).to_le_bytes());
            }
        }
        Ok(if seed == BREAKS.to_le_bytes() {
            (-1i64).to_le_bytes()
        } else {
            token(at).to_le_bytes()
        })
    };
    let tokens = (0..rows).map(pick).collect::<Result<Vec<_>, String>>()?;
    // The fake keeps each call of the driver for whoever asks. Nobody does here, and a server makes
    // them as long as it runs.
    drop(take_calls());
    write(l.device, out, &tokens.concat())
}

/// `q_gate, k, q_out, k_out, gate_out, q_weight, k_weight, cos_sin_cache, positions, ..`. A pass
/// picks for every row until it gathers some.
fn turn(l: &Launched<'_>) -> Result<(), String> {
    *PASS.lock().map_err(|_| "a body panicked")? = (arg(l, 8)?, None);
    BESIDE_TURN.get().map_or(Ok(()), |body| body(l))
}

/// `tok, table, out, err, rows, n, vocab`: which rows a pass picks for, where the table is the
/// step's rows.
fn gather(l: &Launched<'_>) -> Result<(), String> {
    if arg(l, 6)? < MOST_ROWS {
        PASS.lock().map_err(|_| "a body panicked")?.1 = Some(arg(l, 0)?);
    }
    BESIDE_GATHER.get().map_or(Ok(()), |body| body(l))
}

/// **Each launch of [`GATHER`] runs `body` too**: a kernel has one body, and [`give`] takes it.
#[allow(dead_code, reason = "for the servers whose tokens are followed")]
pub fn beside_gather(body: Body) {
    BESIDE_GATHER
        .set(body)
        .unwrap_or_else(|_| panic!("a second body beside the gather"));
}

/// The same of [`TURN`].
#[allow(dead_code, reason = "a server whose pages nobody looks at has none")]
pub fn beside_turn(body: Body) {
    BESIDE_TURN
        .set(body)
        .unwrap_or_else(|_| panic!("a second body beside the turn"));
}

/// `values, indices, out`, a block for each token. A pass's row stands at the place that its
/// request goes on from, and proposes the token behind the next one.
fn draft(l: &Launched<'_>) -> Result<(), String> {
    let (places, picks) = *PASS.lock().map_err(|_| "a body panicked")?;
    let kind = KIND.load(Ordering::SeqCst);
    let rows =
        (0..u64::from(l.grid[0])).map(|j| picks.map_or(Ok(j), |table| number(l, table + 4 * j, 4)));
    let rows = rows.collect::<Result<Vec<_>, String>>()?;
    let places = rows
        .iter()
        .map(|row| number(l, places + 8 * row, 8))
        .collect::<Result<Vec<_>, String>>()?;
    // The launch has the captured size, and behind the draft tokens that there are its tables have
    // zeros: a pick of row 0 again, or place 0.
    let after = if picks.is_some() { &rows } else { &places };
    let drafts = after.iter().rposition(|x| *x != 0).map_or(1, |j| j + 1);
    // Behind a prompt of one token the first pass with a row a request stands at place 0, which is
    // no end of the rows then: the look of that pass has as many.
    let drafts = match picks {
        Some(_) => drafts,
        None => drafts.max(rows_looked_at()?).min(places.len()),
    };
    let own = own_rows(&places[..drafts])?;
    let zeros_from = match (kind, PASSES.fetch_add(1, Ordering::SeqCst)) {
        (ALL_ZEROS | ZERO_AT_A_PAGE_END, _) | (FIRST_THEN_ZEROS, 1..) => ZEROS_FROM,
        _ => u64::MAX,
    };
    let tokens = places.iter().enumerate().map(|(j, at)| {
        if *at >= zeros_from && (kind != ZERO_AT_A_PAGE_END || (*at + 1).is_multiple_of(PAGE)) {
            return [0; 8];
        }
        (token(at + 1) + u64::from(!right(at + 1, kind) || !own.get(j).copied().unwrap_or(true)))
            .to_le_bytes()
    });
    write(l.device, arg(l, 2)?, &tokens.collect::<Vec<_>>().concat())
}

/// The server's process, as `h100_server::serve` with this sampler. [`HOW`] is the test program's
/// own option.
pub fn serve(words: &[String]) -> Result<i32, String> {
    let mut rest = words;
    if let [name, how, more @ ..] = words {
        if name == HOW {
            let kind = KINDS
                .iter()
                .position(|k| k == how)
                .ok_or(format!("{HOW} {how}: one of {KINDS:?}"))?;
            KIND.store(kind, Ordering::SeqCst);
            rest = more;
        }
    }
    give();
    // A start that is told how long a step takes has a GPU that takes it. Who counts the heap began
    // it already.
    if let (false, Some(us)) = (
        on(),
        std::env::var("CORAL_HOST_STEP_US")
            .ok()
            .and_then(|us| us.parse().ok()),
    ) {
        begin(Duration::from_micros(us), || 0);
    }
    crate::h100_server::serve(rest)
}

/// The fake GPU's sampler gives these tokens from now on, and vLLM's pick the draft tokens.
pub fn give() {
    give_body(SYMBOL, sample);
    give_body(TURN, turn);
    give_body(GATHER, gather);
    give_body(PICK, draft);
}
