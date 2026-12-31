//! **Whose tokens lie in the pages that Gemma's two layers read**, on two pretend MI210s: the
//! kernel that writes keys and values writes the token of each row there, and the attention reads
//! each row that its real kernel would read, through the block table that it is given: the layer
//! that sees all from the first row on, the one behind the window the last 1,024. So the tokens go
//! wherever a copy brings them. The layer behind the window is told no place of its request: its
//! table counts from the first page that the request still has. The other layer's length in the
//! same step says what that page's place is.
//!
//! Each request of each step is checked by the tokens of the chats, page by page and on each GPU by
//! itself, and each that is right is a line `JUDGED`, so that eyes that see nothing are found. A
//! line `FAULT` names what is wrong; `CAME` is a chat whose step read pages that a copy out of the
//! host's memory wrote, of either layer. `COPY` is a copy of one page: its way, its store, the page
//! and the place in the host's memory.
//!
//! The faults of the copies (`PLANTS`) are made here, in front of the pretend driver, so that no
//! code that serves has a switch for one.
//!
//! **A copy takes time**, and the host is told of its end no sooner: so a step that reads a page
//! before that is seen, and a page that is given on before it.
//!
//! What it does not show: a kernel's numbers; or that a copy waits for what stands in front of it,
//! since the pretend driver moves the bytes at the call. `kept_places.rs` asks that, of one GPU.
use crate::chats_again::{text, Begin};
use crate::story::rows_of;
use coral_driver_ffi::{CoreSyms, Handle};
use coral_ffi_fakes::bodies::{give_body, read, write, Launched};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_int, c_void};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

/// The rows of a page.
const ROWS: usize = 16;
/// The heads with keys and values of their own that each GPU has, if they are not Gemma's 8 of 16:
/// 4 of Llama's 8. Llama's layers have one store and all see all tokens, so each is judged by
/// itself, as the one of Gemma that does. Its kernel for a prompt alone in a step has no body here:
/// what that wrote and read is checked when a later step reads it.
static HEADS: OnceLock<u64> = OnceLock::new();
fn has_one_store() -> bool {
    HEADS.get().is_some()
}
/// The layers of a model with a draft head, whose own layer writes behind theirs, into the same
/// pages. Its kernels have no body here but the one that writes keys and values, so all that it
/// proposes is wrong. Of the rows that it keeps behind each step the token is known, that of the
/// step's row.
static LAYERS: OnceLock<usize> = OnceLock::new();
pub const OF_THE_HEAD: usize = 6;
/// The bytes of the keys of a row, which are those of its values.
fn row_bytes() -> u64 {
    HEADS.get().copied().unwrap_or(8) * 128 * 2
}
/// The bytes of a page: all keys, then all values.
fn page_bytes() -> u64 {
    2 * ROWS as u64 * row_bytes()
}
/// The entries of a request in the block table, and how many rows the layer behind the window
/// reads, its own among them.
const TABLE_ROW: u64 = 8_192;
const WINDOW: usize = 1_024;
/// Of a text up to so many tokens every row is read. Of a longer one a page's first row and its
/// last, and all near the text's end: a page comes and goes as a whole, and the eyes look at each
/// request of every step.
const ALL_ROWS: usize = 1_024;

/// The option of a server of these tests that names its fault, first on its line.
pub const OPTION: &str = "--pages-plant";
pub const NONE: &str = "none";
pub const SHORT_BEHIND: &str = "window-one-page-short";
pub const SHORT_WHOLE: &str = "whole-one-page-short";
/// The host is told at once of the end of a copy that brings a page back, and the copy is over only
/// behind the first step that reads the page: so by no clock. Of those that take one away it is
/// told rightly: else such a page may be given on first, which is another fault.
pub const TOLD_EARLY: &str = "end-told-early";
/// The same of the copies that take a page behind the window to the host's memory, and of no other:
/// the card reads such a page on until somebody writes it.
pub const WINDOW_OUT_EARLY: &str = "window-out-told-early";
/// A page comes back to a page of its own chat that has another place there: so its tokens are the
/// chat's, and stand where others belong.
pub const MOVED_BEHIND: &str = "window-page-elsewhere";
pub const MOVED_WHOLE: &str = "whole-page-elsewhere";
/// The draft head is told of no first position of its own: it reads the places of pages that came
/// back, where a copy brought nothing of its.
pub const FIRST_FORGOTTEN: &str = "heads-first-position-forgotten";
/// The option that says that of a request's single tokens one in so many is checked, a number that
/// divides a page; each part of a prompt is all the same. For loads of thousands of steps. Without
/// it each token is checked.
pub const JUDGES: &str = "--judges-one-in";
static ONE_IN: OnceLock<usize> = OnceLock::new();

/// Whether the step of a request behind `old` places with `rows` rows is checked. The layer behind
/// the window counts `old` from a page's first row, so both say the same.
fn is_judged(old: usize, rows: usize) -> bool {
    rows > 1 || old % ROWS % ONE_IN.get().copied().unwrap_or(1) == 0
}

/// In a step of so many rows, whose requests two launches of a layer divide, the layer that sees
/// all finds the first page of each request where its second one is.
pub const DIVIDED: [(&str, usize); 3] = [
    ("wrong-page-in-a-divided-step-of-1024", 1_024),
    ("wrong-page-in-a-divided-step-of-2048", 2_048),
    ("wrong-page-in-a-divided-step-of-2432", 2_432),
];

const PLANTS: [&str; 11] = [
    NONE,
    FIRST_FORGOTTEN,
    SHORT_BEHIND,
    SHORT_WHOLE,
    TOLD_EARLY,
    WINDOW_OUT_EARLY,
    MOVED_BEHIND,
    MOVED_WHOLE,
    DIVIDED[0].0,
    DIVIDED[1].0,
    DIVIDED[2].0,
];
static PLANT: OnceLock<String> = OnceLock::new();

/// The names of what can be wrong with a request's pages.
pub const HALF_BEHIND: &str = "half a restore: a page behind the window is missing";
pub const HALF_WHOLE: &str = "half a restore: a page of the layer that sees all is missing";
pub const ELSEWHERE_BEHIND: &str =
    "a page behind the window came back to another place of its chat";
pub const ELSEWHERE_WHOLE: &str =
    "a page of the layer that sees all came back to another place of its chat";
pub const ANOTHER: &str =
    "a page has not its chat's tokens, and no copy of the request's was there";
pub const NOBODY: &str = "the tokens of a step are no chat's";
pub const HEADS_ROWS: &str = "the draft head reads rows that are not its chat's";
pub const EARLY: &str = "a step read a page before the host heard of the end of its copy";
pub const GIVEN: &str = "a page was given on before the end of its copy";
/// Behind [`GIVEN`], and behind what a page that nobody read says: of which store it is.
pub const BEHIND: &str = "window";
pub const WHOLE: &str = "whole";
pub const NEVER: &str = "a copy took back what no copy had put there";

/// How a line says of which launch of a divided step it is.
pub fn in_divided(size: usize, launch: &str) -> String {
    format!("a divided step of {size} rows, the launch for the {launch}")
}

/// Who wrote a page last.
#[derive(Clone, Copy, Debug)]
enum Writer {
    Step,
    /// A copy back, by its number, and whether the page held a chat's tokens before.
    Copy(u64, bool),
}

/// What the layer behind the window read of one request: its length and the rows before this step,
/// both from the first page that it still has, and the tokens that it read.
#[derive(Clone)]
struct WindowRead {
    listed: usize,
    old: usize,
    /// The place, counted from the same page, the page and its token.
    read: Vec<(usize, u32, i64)>,
    base: u64,
}

/// The rows of a request in a divided step: the first of them, how many AMD's kernel takes, and how
/// many behind those the pair does.
#[derive(Clone, Copy)]
struct Parted {
    from: usize,
    head: usize,
    last: usize,
}

#[derive(Default)]
struct Card {
    texts: Vec<Vec<i64>>,
    /// Each device allocation, by its first byte.
    allocations: BTreeMap<u64, u64>,
    /// The layers' pages by their first byte: the GPU and the byte behind them.
    pools: BTreeMap<u64, (c_int, u64)>,
    /// By GPU, those of the layer behind the window: the model's first, so the ones that the first
    /// step writes first.
    window_stores: BTreeMap<c_int, u64>,
    writer: BTreeMap<(u64, u32), Writer>,
    /// By GPU, the rows of this step's size by the grid of the window's launch, and the same once
    /// [`part`] has divided its requests, with the launch that reads now.
    size: BTreeMap<c_int, usize>,
    divided: BTreeMap<c_int, (usize, &'static str)>,
    /// By GPU and request, how [`part`] parted its rows of this step.
    parted: BTreeMap<c_int, Vec<Parted>>,
    /// By GPU, the layers' pages in the order in which the layers first wrote.
    layers: BTreeMap<c_int, Vec<u64>>,
    /// By GPU, whether the head's rows of the newest step were looked at.
    looked: BTreeMap<c_int, bool>,
    /// By GPU, where [`part`] put the starts of the rows for each of its two launches, and the
    /// starts.
    parted_starts: BTreeMap<c_int, [(u64, Vec<i32>); 2]>,
    /// By GPU, what its layer behind the window read in this step.
    reads: BTreeMap<c_int, BTreeMap<usize, WindowRead>>,
    /// The tokens of each page that went out, by the first byte in the host's memory.
    away: BTreeMap<u64, Vec<i64>>,
    copies: u64,
    /// The copies of whose end the host was not told: their numbers, streams and pages.
    going: Vec<(u64, u64, (u64, u32))>,
    /// Those of the copies that bring a page back, by their number.
    back: BTreeSet<u64>,
    /// Under [`WINDOW_OUT_EARLY`]: the pages that the card still reads though the host was told of
    /// the end, each with its copy.
    read_on: Vec<(u64, (u64, u32))>,
    /// Under a plant that moves a page: by the first byte of a store on a GPU, the place in the
    /// host's memory of the last page that came back to it.
    before: BTreeMap<u64, u64>,
    /// Of each stream its last copy, and when all of its copies are over.
    streams: BTreeMap<u64, (u64, Instant)>,
    /// Of each event its stream, the last copy in front of it there, and when that one is over.
    events: BTreeMap<u64, (u64, u64, Instant)>,
    /// The pages that came back and that no step has read yet.
    unread: BTreeSet<(u64, u32)>,
    made: bool,
    /// The transfers told of already.
    came: BTreeSet<(c_int, usize, u64)>,
}

static CARD: Mutex<Option<Card>> = Mutex::new(None);

fn card() -> MutexGuard<'static, Option<Card>> {
    CARD.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The arguments of a server behind [`OPTION`], without [`JUDGES`] and its number: its fault is
/// made from now on, and so many tokens are checked.
pub fn asked(args: &[String]) -> Result<Vec<String>, String> {
    let [name, fault, rest @ ..] = args else {
        return Err(format!("{OPTION} and one of {PLANTS:?} come first"));
    };
    if name != OPTION || !PLANTS.contains(&fault.as_str()) {
        return Err(format!(
            "{name} {fault}: {OPTION} and one of {PLANTS:?} come first"
        ));
    }
    PLANT.set(fault.clone()).map_err(|_| "one fault a start")?;
    let mut rest = rest.to_vec();
    let model = |name: &str| rest.iter().any(|w| w == name);
    if model(crate::mi210_server::LLAMA) || model(crate::mi210_server::LLAMA_HEAD) {
        HEADS.set(4).map_err(|_| "one model a start")?;
    }
    if model(crate::mi210_server::LLAMA_HEAD) {
        LAYERS.set(OF_THE_HEAD).map_err(|_| "one model a start")?;
        // One GPU sends the draft tokens to the other as numbers of this type, and the next pass
        // reads them in the same step.
        coral_ffi_fakes::rccl::move_gathers(coral_backend_hip::rccl::RCCL_INT32);
        coral_ffi_fakes::rccl::behind::work_waits_for_gathers();
    }
    if let Some(at) = rest.iter().position(|w| w == JUDGES) {
        let said: Vec<String> = rest.drain(at..rest.len().min(at + 2)).collect();
        let each = said
            .get(1)
            .and_then(|n| n.parse().ok())
            .filter(|n| (1..=ROWS).contains(n) && ROWS % n == 0);
        ONE_IN
            .set(each.ok_or(format!("{said:?}: no number that divides {ROWS}"))?)
            .map_err(|_| "one number a start")?;
    }
    Ok(rest)
}

/// The most rows of a step in which a request has draft tokens, its last token's own row among
/// them.
const WITH_DRAFTS: usize = 1 + 5;

/// Whether the rows `new` of a request go on with `text` behind its first `old` places. **Of a step
/// with draft tokens the first rows have to**: from the first wrong draft on the rows say what no
/// text does, and the next step writes over them. A prompt's wrong word at such a place would be
/// read there, by the next step, as a word of the text.
fn goes_on(text: &[i64], old: usize, new: &[i64]) -> bool {
    if text.get(old) != new.first() {
        return new.is_empty();
    }
    let right = text
        .iter()
        .skip(old)
        .zip(new)
        .take_while(|(a, b)| a == b)
        .count();
    right == new.len() || (right > 0 && new.len() <= WITH_DRAFTS)
}

/// The symbol of AMD's attention (`ck_paged_bf16_h128_p16_m128.manifest`).
const CK_PAGED: &str = "_Z14coral_ck_pagedPK14__hip_bfloat16S1_S1_PS_PKiS4_S4_S4_iiiiiiif";

/// Gives the kernels of Gemma's attention their bodies, for `clients` chats that begin as one of
/// `begins` says, and for the texts `more`.
pub fn install(begins: &[Begin], clients: u64, more: Vec<Vec<u64>>) {
    let of = |i, begin| {
        text(i, begin)
            .into_iter()
            .filter_map(|w| i64::try_from(w).ok())
            .collect()
    };
    let chats = begins
        .iter()
        .flat_map(|begin| (0..clients).map(move |i| of(i, *begin)));
    let more = more.into_iter().map(|t| {
        t.into_iter()
            .filter_map(|w| i64::try_from(w).ok())
            .collect()
    });
    let all = chats.chain(more).collect();
    card().get_or_insert_with(Card::default).texts = all;
    // By the kernels' own symbols: a layer with a window and one without have the same ones.
    give_body("reshape_and_cache_kernel_flash", write_rows);
    give_body("kernel_unified_attention", attend);
    give_body("coral_prompts_parted", part);
    give_body(CK_PAGED, attend_prompts);
    if LAYERS.get().is_some() {
        give_body("coral_last_pages", heads_rows);
    }
}

/// `table, lens, first, starts, view, seen, out, requests, table's row, row, page, width`: what the
/// draft head's attention will read of each request, the pages that begin at its first position or
/// behind it, at the most so many. **In the first pass behind a step the head has the row of each
/// of those places, and all of one chat.** The last place is the pass's own, whose row is no row of
/// the step; a further pass goes on behind draft tokens. Neither says anything here.
fn heads_rows(l: &Launched<'_>) -> Result<(), String> {
    let number = |i: usize| {
        let four = l.args.get(i).and_then(|a| a.first_chunk::<4>());
        let four = four.ok_or(format!("argument {i} is not 4 bytes"))?;
        usize::try_from(i32::from_le_bytes(*four)).map_err(|e| e.to_string())
    };
    let (n, wide, most) = (number(7)?, number(8)?, number(9)?);
    let mut guard = card();
    let c = guard.get_or_insert_with(Card::default);
    if c.looked.insert(l.device, true) != Some(false) {
        return Ok(());
    }
    let head = LAYERS.get().zip(c.layers.get(&l.device));
    let Some(head) = head.and_then(|(at, of)| of.get(*at)).copied() else {
        return Err("the draft head looks back and has written nothing".into());
    };
    let of = |i: usize, n: usize| i32s(l, argument(l, i)?, n);
    let (lens, first, starts) = (of(1, n)?, of(2, n)?, of(3, n + 1)?);
    for r in (0..n).filter(|r| starts[*r] < starts[r + 1]) {
        let [len, mut first] = [lens[r], first[r]].map(|x| usize::try_from(x).unwrap_or(0));
        if first > 0 && PLANT.get().is_some_and(|p| p == FIRST_FORGOTTEN) {
            c.note_fault_made(r);
            first = 0;
        }
        let room = len.saturating_sub(most * ROWS).div_ceil(ROWS);
        let from = first.div_ceil(ROWS).max(room);
        if len <= from * ROWS + 1 {
            continue;
        }
        let pages = i32s(
            l,
            argument(l, 0)? + 4 * (wide * r) as u64,
            len.div_ceil(ROWS),
        )?;
        let (begins, ends) = (from * ROWS, len - 1);
        let page_at = |place: usize| u64::try_from(pages[place / ROWS]).map_err(|e| e.to_string());
        let mut had = Vec::with_capacity(ends - begins);
        for place in (begins..ends).step_by(ROWS) {
            let page = head + page_at(place)? * page_bytes();
            let rows: Vec<usize> = (0..ROWS.min(ends - place)).collect();
            had.extend(words_of(l.device, [page, page + page_bytes() / 2], &rows)?);
        }
        if c.texts
            .iter()
            .any(|text| text.get(begins..ends) == Some(&had[..]))
        {
            eprintln!("HEADS {} {first}", l.device);
            continue;
        }
        // Of no chat: how many places are wrong by the chat that most of them are of, and the first
        // of those. A chat with as many wrong ones as another before it is not looked at to its
        // end.
        let mut best = None;
        for text in &c.texts {
            let most = best.map_or(usize::MAX, |(n, _)| n);
            best = wrong_places(&had, text.get(begins..).unwrap_or_default(), most).or(best);
        }
        match best {
            Some((n, at)) => eprintln!(
                "FAULT {HEADS_ROWS}: request {r} on GPU {} reads {} places from {begins}: {n} wrong, the first, its page and token: {:?}",
                l.device,
                had.len(),
                (begins + at, pages[(begins + at) / ROWS], had[at])
            ),
            None => return Err("no chats".into()),
        }
    }
    Ok(())
}

fn argument(l: &Launched<'_>, i: usize) -> Result<u64, String> {
    l.word(i).ok_or(format!("argument {i} is not 8 bytes"))
}

fn i32s(l: &Launched<'_>, at: u64, n: usize) -> Result<Vec<i32>, String> {
    let bytes = read(l.device, at, 4 * n)?;
    Ok(bytes
        .chunks_exact(4)
        .filter_map(|b| b.first_chunk::<4>())
        .map(|b| i32::from_le_bytes(*b))
        .collect())
}

/// How many of the tokens `had` are not those of `text`, and the first one that is not; `None` if
/// they are `most` or more.
fn wrong_places(had: &[i64], text: &[i64], most: usize) -> Option<(usize, usize)> {
    let mut wrong = (0, had.len());
    for (n, page) in had.chunks(ROWS).enumerate() {
        let at = n * ROWS;
        if text.get(at..at + page.len()) == Some(page) {
            continue;
        }
        for (i, token) in page.iter().enumerate() {
            if text.get(at + i) != Some(token) {
                wrong = (wrong.0 + 1, wrong.1.min(at + i));
            }
        }
        if wrong.0 >= most {
            return None;
        }
    }
    Some(wrong)
}

/// The tokens of the rows `rows` of the page whose keys and whose values begin at `sides` on GPU
/// `device`. More than two are read as one piece a side: a look at each alone asks twice which
/// allocation it lies in.
fn words_of(device: c_int, sides: [u64; 2], rows: &[usize]) -> Result<Vec<i64>, String> {
    let row_bytes = row_bytes() as usize;
    let mut words = Vec::with_capacity(rows.len());
    if rows.len() <= 2 {
        for row in rows {
            let [key, value] = sides.map(|side| read(device, side + (row * row_bytes) as u64, 4));
            words.push(word_at(&key?, &value?));
        }
        return Ok(words);
    }
    let [keys, values] = sides.map(|side| read(device, side, (ROWS - 1) * row_bytes + 4));
    let (keys, values) = (keys?, values?);
    for row in rows {
        words.push(word_at(
            &keys[row * row_bytes..],
            &values[row * row_bytes..],
        ));
    }
    Ok(words)
}

/// The token of a row, by its keys and its values, which have to say one. -1: nobody wrote it.
fn word_at(key: &[u8], value: &[u8]) -> i64 {
    let number = |b: &[u8]| b.first_chunk::<4>().map_or(0, |b| i32::from_le_bytes(*b));
    if number(key) == number(value) {
        i64::from(number(key)) - 1
    } else {
        -1
    }
}

/// `.., key_cache, value_cache, slot_mapping, ..`, a block a row; one whose slot is below 0 writes
/// nothing.
fn write_rows(l: &Launched<'_>) -> Result<(), String> {
    let n = usize::try_from(l.grid[0]).map_err(|e| e.to_string())?;
    let (stores, tokens) = ([argument(l, 2)?, argument(l, 3)?], rows_of(l.device));
    let slots = read(l.device, argument(l, 4)?, 8 * n)?;
    let mut guard = card();
    let c = guard.get_or_insert_with(Card::default);
    let end = c
        .allocations
        .range(..=stores[0])
        .next_back()
        .map_or(stores[0], |(_, end)| *end);
    c.pools.insert(stores[0], (l.device, end));
    let layers = c.layers.entry(l.device).or_default();
    if !layers.contains(&stores[0]) {
        layers.push(stores[0]);
    }
    if layers.first() == Some(&stores[0]) {
        c.looked.insert(l.device, false);
    }
    if !has_one_store() {
        c.window_stores.entry(l.device).or_insert(stores[0]);
    }
    let mut newest = None;
    for (row, slot) in slots
        .chunks_exact(8)
        .filter_map(|b| b.first_chunk::<8>())
        .enumerate()
    {
        let Ok(slot) = u64::try_from(i64::from_le_bytes(*slot)) else {
            continue;
        };
        let token = tokens.get(row).ok_or(format!("row {row} has no token"))?;
        let said = i32::try_from(token + 1)
            .map_err(|e| e.to_string())?
            .to_le_bytes();
        let place = slot / ROWS as u64 * page_bytes() + slot % ROWS as u64 * row_bytes();
        for store in stores {
            write(l.device, store + place, &said)?;
        }
        let page = u32::try_from(slot / ROWS as u64).map_err(|e| e.to_string())?;
        // The next rows of a prompt lie in the same page.
        if newest.replace(page) != Some(page) {
            c.given((stores[0], page));
            c.writer.insert((stores[0], page), Writer::Step);
        }
    }
    Ok(())
}

fn i32s_of(of: &[usize]) -> Vec<i32> {
    of.iter().map(|x| *x as i32).collect()
}

/// `starts, lens, few, fast, full, places, requests, rows, most, page, room`: which of a layer's
/// two launches takes a row, as the card's own kernel divides them (`prompts_parted.hip`). The rows
/// of a request with `most` at the most, and those of any other behind its last full page, are in
/// `few`; the others are in `fast`, for a text of `full` places.
fn part(l: &Launched<'_>) -> Result<(), String> {
    let number = |i: usize| {
        let bytes = l
            .args
            .get(i)
            .and_then(|a| a.first_chunk::<4>())
            .ok_or(format!("argument {i} is not 4 bytes"))?;
        usize::try_from(i32::from_le_bytes(*bytes)).map_err(|e| e.to_string())
    };
    let (n, rows, most, page, room) = (number(6)?, number(7)?, number(8)?, number(9)?, number(10)?);
    let whole = |at, n| -> Result<Vec<usize>, String> {
        i32s(l, at, n)?
            .into_iter()
            .map(|x| usize::try_from(x).map_err(|e| e.to_string()))
            .collect()
    };
    let (starts, lens) = (whole(argument(l, 0)?, n + 1)?, whole(argument(l, 1)?, n)?);
    let (mut few, mut fast, mut full, mut places) = (vec![0], vec![0], vec![], vec![-1; rows]);
    let mut parted = Vec::with_capacity(n);
    for r in 0..n {
        let (from, of) = (starts[r], starts[r + 1] - starts[r]);
        let last = if of <= most {
            of
        } else {
            (lens[r] % page).min(of)
        };
        let head = of - last;
        for i in 0..of {
            let place = if i < head {
                room + fast[r] + i
            } else {
                few[r] + i - head
            };
            places[from + i] = i32::try_from(place).map_err(|e| e.to_string())?;
        }
        few.push(few[r] + last);
        fast.push(fast[r] + head);
        full.push(lens[r] - last);
        parted.push(Parted { from, head, last });
    }
    let bytes = |of: &[usize]| {
        of.iter()
            .flat_map(|x| (*x as i32).to_le_bytes())
            .collect::<Vec<u8>>()
    };
    write(l.device, argument(l, 2)?, &bytes(&few))?;
    write(l.device, argument(l, 3)?, &bytes(&fast))?;
    write(l.device, argument(l, 4)?, &bytes(&full))?;
    write(
        l.device,
        argument(l, 5)?,
        &places
            .iter()
            .flat_map(|p| p.to_le_bytes())
            .collect::<Vec<u8>>(),
    )?;
    let mut guard = card();
    let c = guard.get_or_insert_with(Card::default);
    let size = match c.size.get(&l.device) {
        Some(size) => *size,
        None if has_one_store() => rows,
        None => return Err("it divides a step whose window's layer was not seen".into()),
    };
    let starts = |at, of: &[usize]| Ok::<_, String>((argument(l, at)?, i32s_of(of)));
    c.parted_starts
        .insert(l.device, [starts(2, &few)?, starts(3, &fast)?]);
    c.divided.insert(l.device, (size, PAIR));
    c.parted.insert(l.device, parted);
    Ok(())
}

/// The two launches between which [`part`] divides a layer's rows: the answers' and those behind a
/// prompt's last full page, and all others.
pub const PAIR: &str = "few";
pub const UNIFIED: &str = "rest";
/// The rows of a block of the unified kernel in the steps that are divided.
const WIDE_BLOCK: usize = 64;

/// The attention: the unified kernel, and the one of a pair that reads the pages, which has five
/// arguments more and the same symbol.
fn attend(l: &Launched<'_>) -> Result<(), String> {
    // Where the arguments have the starts of the requests' rows, and the number of requests.
    let (begins, requests) = match l.args.len() {
        25 => (20, 21),
        30 => (22, 23),
        n => return Err(format!("an attention with {n} arguments")),
    };
    let n = l
        .args
        .get(requests)
        .and_then(|a| a.first_chunk::<4>())
        .ok_or("no number of requests")?;
    let n = usize::try_from(i32::from_le_bytes(*n)).map_err(|e| e.to_string())?;
    let (starts, lens) = (
        i32s(l, argument(l, begins)?, n + 1)?,
        i32s(l, argument(l, 5)?, n)?,
    );
    let launch = if l.args.len() == 30 { PAIR } else { UNIFIED };
    read_pages(
        l,
        [argument(l, 2)?, argument(l, 3)?, argument(l, 4)?],
        (argument(l, begins)?, &starts, &lens),
        launch,
    )
}

/// `q, keys, values, out, table, told, lens, starts, ..`, a grid of the heads, the requests and the
/// blocks of one: AMD's attention, for the prompts of a divided step.
fn attend_prompts(l: &Launched<'_>) -> Result<(), String> {
    let n = usize::try_from(l.grid[1]).map_err(|e| e.to_string())?;
    let (starts, told, lens) = (
        i32s(l, argument(l, 7)?, n + 1)?,
        i32s(l, argument(l, 5)?, n)?,
        i32s(l, argument(l, 6)?, n)?,
    );
    if let Some(r) =
        (0..n).find(|r| starts[*r] < starts[r + 1] && (told[*r] % 16 != 0 || told[*r] > lens[*r]))
    {
        return Err(format!(
            "request {r}: AMD's attention is told {} places of {}, no end of a full page",
            told[r], lens[r]
        ));
    }
    read_pages(
        l,
        [argument(l, 1)?, argument(l, 2)?, argument(l, 4)?],
        (argument(l, 7)?, &starts, &told),
        UNIFIED,
    )
}

/// What the launch `launch` of an attention reads of each request, of which it has the rows
/// `starts[r]` to `starts[r + 1]` and `lens[r]` places: the pages of its own chat. In a divided
/// step two launches may read one request: each is judged with the rows that it takes, against what
/// the window's layer read.
fn read_pages(
    l: &Launched<'_>,
    [keys, values, table]: [u64; 3],
    (starts_at, starts, lens): (u64, &[i32], &[i32]),
    launch: &'static str,
) -> Result<(), String> {
    let n = lens.len();
    let tokens = rows_of(l.device);
    let mut guard = card();
    let c = guard.get_or_insert_with(Card::default);
    if c.is_the_heads(keys) {
        return Ok(());
    }
    let near = c.window_stores.get(&l.device) == Some(&keys);
    // With no layer behind a window to begin a step, a launch is of a divided one if it has the
    // starts that [`part`] wrote, at their place.
    if has_one_store()
        && !c
            .parted_starts
            .get(&l.device)
            .is_some_and(|of| of.iter().any(|(at, s)| *at == starts_at && s == starts))
    {
        c.divided.remove(&l.device);
        c.parted.remove(&l.device);
    }
    if near {
        // What the layer behind the window read in the step before, and the one that sees all did
        // not: then its launch was not followed.
        let unseen = c
            .reads
            .insert(l.device, BTreeMap::new())
            .map_or(0, |of| of.len());
        if unseen > 0 {
            eprintln!("FAULT the layer that sees all read nothing of {unseen} requests of a step on GPU {}", l.device);
        }
        c.divided.remove(&l.device);
        c.parted.remove(&l.device);
        let blocks = usize::try_from(l.grid[0]).map_err(|e| e.to_string())?;
        c.size
            .insert(l.device, blocks.saturating_sub(n) * WIDE_BLOCK);
    } else if let Some((_, reads)) = c.divided.get_mut(&l.device) {
        *reads = launch;
    }
    let moves = |size: usize| {
        PLANT
            .get()
            .is_some_and(|p| DIVIDED.contains(&(p.as_str(), size)))
    };
    let wrong = !near
        && c.divided
            .get(&l.device)
            .is_some_and(|(size, _)| moves(*size));
    for r in 0..n {
        let [from, end, len] =
            [starts[r], starts[r + 1], lens[r]].map(|x| usize::try_from(x).unwrap_or(0));
        if from >= end {
            continue;
        }
        let rows = end - from;
        let old = len
            .checked_sub(rows)
            .ok_or(format!("request {r}: {len} places, {rows} rows"))?;
        // A launch of a divided step has its rows at places of their own: these are the step's.
        let parted = c.parted.get(&l.device).and_then(|all| all.get(r)).copied();
        let of = parted.unwrap_or(Parted {
            from,
            head: 0,
            last: rows,
        });
        let (before, behind) = match parted {
            Some(p) if launch == PAIR => (p.head, 0),
            Some(p) => (0, p.last),
            None => (0, 0),
        };
        if parted.is_some() && rows != of.head + of.last - before - behind {
            return Err(format!(
                "request {r}: the launch for the {launch} has {rows} rows of it"
            ));
        }
        if !is_judged(old - before.min(old), rows + before + behind) {
            continue;
        }
        let first = if near {
            (old + 1).saturating_sub(WINDOW)
        } else {
            0
        };
        let mut pages = i32s(l, table + 4 * TABLE_ROW * r as u64, len.div_ceil(ROWS))?;
        if wrong && old > ROWS {
            pages[0] = pages[1];
            eprintln!("MADE a wrong page of request {r}");
        }
        let mut had = Vec::with_capacity(old - first);
        for at in first / ROWS..old.div_ceil(ROWS) {
            let places = first.max(at * ROWS)..old.min((at + 1) * ROWS);
            let page = u32::try_from(pages[at])
                .map_err(|e| format!("request {r}, place {}: {e}", places.start))?;
            c.unread.remove(&(keys, page));
            if let Some((id, ..)) = c.going.iter().copied().find(|g| {
                g.2 == (keys, page)
                    && matches!(c.writer.get(&g.2), Some(Writer::Copy(id, _)) if *id == g.0)
            }) {
                eprintln!("FAULT {EARLY}: request {r}, page {page}, copy {id}");
                if c.is_held(id) {
                    c.going.retain(|g| g.0 != id);
                }
            }
            let page_at = u64::from(page) * page_bytes();
            // Of a long text the first row and the last one of each page, and every row near
            // its end: a step of many such texts would read a million rows else, and a page
            // comes and goes as a whole.
            let asked = |place: &usize| {
                old <= ALL_ROWS
                    || place + ROWS * 4 >= old
                    || *place == first
                    || matches!(place % ROWS, 0 | 15)
            };
            let rows: Vec<usize> = places.filter(asked).map(|place| place % ROWS).collect();
            let words = words_of(l.device, [keys + page_at, values + page_at], &rows)?;
            for (row, word) in rows.iter().zip(words) {
                had.push((at * ROWS + row, page, word));
            }
        }
        let here = WindowRead {
            listed: len,
            old,
            read: had,
            base: keys,
        };
        if near {
            c.reads.entry(l.device).or_default().insert(r, here);
        } else {
            let rows_here = of.from + before..of.from + before + rows;
            let new = tokens
                .get(rows_here.clone())
                .ok_or(format!("rows {rows_here:?} have no tokens"))?;
            if has_one_store() {
                let nothing = WindowRead {
                    read: vec![],
                    ..here.clone()
                };
                c.judge((l.device, r), &here, nothing, new);
                continue;
            }
            let mut reads = c.reads.remove(&l.device).unwrap_or_default();
            let mut near = reads
                .remove(&r)
                .ok_or(format!("request {r}: the window's layer read nothing"))?;
            if launch == UNIFIED && behind > 0 {
                // The pair reads the request too, behind this launch.
                reads.insert(r, near.clone());
            }
            c.reads.insert(l.device, reads);
            near.listed -= behind;
            near.old += before;
            c.judge((l.device, r), &here, near, new);
        }
    }
    Ok(())
}

/// One wrong page: whether it is the window's, its place in the chat, and its number.
type Wrong = (bool, usize, u32);

impl Card {
    /// The pages of `b` whose tokens are not those of `text`, where the first row that `b` counts
    /// is the text's row `begins`.
    fn wrong(near: bool, b: &WindowRead, begins: usize, text: &[i64]) -> Vec<Wrong> {
        let one = |(at, page, token): &(usize, u32, i64)| {
            let place = begins + at;
            (text.get(place) != Some(token)).then_some((near, place / ROWS, *page))
        };
        let mut all: Vec<Wrong> = b.read.iter().filter_map(one).collect();
        all.dedup();
        all
    }

    /// Whether the rows that `b` read of the wrong page `at` are those of another page of `text`.
    fn stands_elsewhere(b: &WindowRead, begins: usize, text: &[i64], at: &Wrong) -> bool {
        let here = |(place, page, token): &(usize, u32, i64)| {
            ((begins + place) / ROWS == at.1 && *page == at.2)
                .then_some(((begins + place) % ROWS, *token))
        };
        let read: Vec<(usize, i64)> = b.read.iter().filter_map(here).collect();
        let is_it = |c: &[i64]| read.iter().all(|(row, token)| c.get(*row) == Some(token));
        read.len() > 1
            && text
                .chunks_exact(ROWS)
                .enumerate()
                .any(|(n, c)| n != at.1 && is_it(c))
    }

    /// Whether every page that request `r` of this step read on GPU `gpu` has the tokens of its
    /// chat. `new`: the tokens of its rows.
    fn judge(
        &mut self,
        (gpu, r): (c_int, usize),
        whole: &WindowRead,
        behind: WindowRead,
        new: &[i64],
    ) {
        let (len, old) = (whole.listed, whole.old);
        let begins = len - behind.listed.min(len);
        if behind.listed - behind.old != len - old || !begins.is_multiple_of(ROWS) {
            eprintln!(
                "FAULT request {r} on GPU {gpu}: {len} places, and {} behind the window",
                behind.listed
            );
            return;
        }
        // Several chats begin alike: it is the one that most of its pages are of.
        let of = |(chat, text): (usize, &Vec<i64>)| {
            goes_on(text, old, new).then(|| {
                let wrong = [
                    Self::wrong(false, whole, 0, text),
                    Self::wrong(true, &behind, begins, text),
                ]
                .concat();
                (chat, wrong)
            })
        };
        let Some((chat, wrong)) = self
            .texts
            .iter()
            .enumerate()
            .filter_map(of)
            .min_by_key(|(_, w)| w.len())
        else {
            eprintln!("FAULT {NOBODY}: request {r} on GPU {gpu} behind {old} places");
            return;
        };
        // The copies that wrote what it read, the first one of each layer, and how many pages had
        // been written over.
        let copies = |b: &WindowRead| {
            let mut pages: Vec<u32> = b.read.iter().map(|(_, page, _)| *page).collect();
            pages.dedup();
            let pages = BTreeSet::from_iter(pages);
            let of = |page: &u32| match self.writer.get(&(b.base, *page)) {
                Some(Writer::Copy(id, over)) => Some((*id, *over)),
                _ => None,
            };
            pages.iter().filter_map(of).collect::<Vec<_>>()
        };
        let (all, near) = (copies(whole), copies(&behind));
        if !wrong.is_empty() {
            let text = &self.texts[chat];
            let moved = |b: &WindowRead, begins: usize, near: bool| {
                let mine = |w: &&Wrong| {
                    w.0 == near && matches!(self.writer.get(&(b.base, w.2)), Some(Writer::Copy(..)))
                };
                wrong
                    .iter()
                    .filter(mine)
                    .any(|w| Self::stands_elsewhere(b, begins, text, w))
            };
            let elsewhere = [
                (&behind, begins, true, ELSEWHERE_BEHIND),
                (whole, 0, false, ELSEWHERE_WHOLE),
            ]
            .into_iter()
            .find_map(|(b, begins, near, name)| moved(b, begins, near).then_some(name));
            let kinds = (
                all.is_empty() && near.is_empty(),
                wrong.iter().all(|w| w.0),
                wrong.iter().any(|w| w.0),
            );
            let half = match kinds {
                (false, true, _) => HALF_BEHIND,
                (false, _, false) => HALF_WHOLE,
                _ => ANOTHER,
            };
            let name = elsewhere.unwrap_or(half);
            let some = &wrong[..wrong.len().min(4)];
            let step = self
                .divided
                .get(&gpu)
                .map_or(String::new(), |(size, launch)| {
                    format!("; {}", in_divided(*size, launch))
                });
            eprintln!(
                "FAULT {name}: chat {chat} on GPU {gpu} behind {old} places, {} pages, {some:?}; copies wrote {} and {} of its pages{step}",
                wrong.len(),
                all.len(),
                near.len()
            );
            return;
        }
        eprintln!("JUDGED {gpu}");
        // One whose rows before this step were looked at, in both layers.
        if let Some((size, launch)) = self.divided.get(&gpu).filter(|_| old > 0) {
            eprintln!("DIVIDED {gpu} {}", in_divided(*size, launch));
        }
        // One of the two may be on the card still: then copies wrote pages of the other alone.
        if let Some(first) = all.iter().chain(&near).map(|c| c.0).min() {
            if self.came.insert((gpu, chat, first)) {
                let over = |of: &[(u64, bool)]| of.iter().filter(|c| c.1).count();
                eprintln!(
                    "CAME {gpu} {chat} {old} {begins} {} {} {} {}",
                    all.len(),
                    near.len(),
                    over(&all),
                    over(&near)
                );
            }
        }
    }

    /// Something writes page `page` anew: no copy may have it, and what came back there and was
    /// read by nobody is lost.
    fn given(&mut self, page: (u64, u32)) {
        let store = self.store_of(page.0);
        let mut going = self
            .going
            .iter()
            .map(|g| (g.0, g.2))
            .chain(self.read_on.iter().copied());
        if let Some((id, _)) = going.find(|g| g.1 == page) {
            eprintln!("FAULT {GIVEN}: {store}, page {}, copy {id}", page.1);
            self.read_on.retain(|r| r.0 != id);
        }
        if self.unread.remove(&page) {
            eprintln!("LEFT {store}");
        }
    }

    /// Whether the pages behind the byte `base` are a draft head's.
    fn is_the_heads(&self, base: u64) -> bool {
        let at = |of: &Vec<u64>| of.iter().position(|b| *b == base);
        LAYERS
            .get()
            .is_some_and(|n| self.layers.values().filter_map(at).any(|i| i >= *n))
    }

    /// Of which store the pages behind the byte `base` are.
    fn store_of(&self, base: u64) -> &'static str {
        if self.window_stores.values().any(|b| *b == base) {
            BEHIND
        } else {
            WHOLE
        }
    }

    /// The tokens `a` and `b` are pages of one chat, at two places of it.
    fn are_of_one_chat(&self, a: &[i64], b: &[i64]) -> bool {
        let place = |text: &[i64], page: &[i64]| text.chunks_exact(ROWS).position(|c| c == page);
        self.texts
            .iter()
            .any(|t| matches!((place(t, a), place(t, b)), (Some(x), Some(y)) if x != y))
    }

    /// Under [`TOLD_EARLY`]: copy `id` brings a page back, and is over only behind a step that
    /// reads it.
    fn is_held(&self, id: u64) -> bool {
        PLANT.get().is_some_and(|p| p == TOLD_EARLY) && self.back.contains(&id)
    }

    /// The host was told that event `e` is over, if it is.
    fn is_over(&mut self, e: u64) -> bool {
        let Some((stream, last, at)) = self.events.get(&e).copied() else {
            return true;
        };
        let (over, held) = (at <= Instant::now(), self.is_held(last));
        if over {
            let mut going = std::mem::take(&mut self.going);
            going.retain(|g| g.1 != stream || g.0 > last || self.is_held(g.0));
            self.going = going;
        }
        if held {
            self.note_fault_made(last);
        }
        over || held
    }

    /// The page that `at` lies in: its layer, its number, and the byte in it.
    fn page_of(&self, at: u64) -> Option<(u64, u32, u64)> {
        let (base, (_, end)) = self.pools.range(..=at).next_back()?;
        let number = u32::try_from((at - base) / page_bytes()).ok()?;
        (at < *end).then_some((*base, number, (at - base) % page_bytes()))
    }

    /// A copy of a page is made here: from where the card takes it, and none, it is left out.
    fn copied(&mut self, dst: u64, src: u64, len: usize, stream: u64) -> Option<u64> {
        let (page, back) = match (self.page_of(dst), self.page_of(src)) {
            (Some(p), None) => (p, true),
            (None, Some(p)) => (p, false),
            _ => return Some(src),
        };
        let (base, number, into) = page;
        if into != 0 || len as u64 != page_bytes() {
            eprintln!("FAULT a copy of {len} bytes at byte {into} of a page: not one whole page");
            return Some(src);
        }
        if back {
            self.given((base, number));
            self.unread.insert((base, number));
        }
        self.copies += 1;
        let now = Instant::now();
        let over = self.streams.get(&stream).map_or(now, |s| s.1.max(now)) + copy_takes();
        self.streams.insert(stream, (self.copies, over));
        self.going.push((self.copies, stream, (base, number)));
        if back {
            self.back.insert(self.copies);
        }
        let store = self.store_of(base);
        let near = store == BEHIND;
        let place = if back { src } else { dst };
        eprintln!(
            "COPY {} {store} {number} {place:x}",
            if back { "back" } else { "away" }
        );
        let plant = PLANT.get().map_or(NONE, String::as_str);
        if !back {
            self.away.insert(dst, words_in(src));
            if near && plant == WINDOW_OUT_EARLY {
                self.note_fault_made(number);
                self.read_on.push((self.copies, (base, number)));
            }
            return Some(src);
        }
        match self.away.get(&src) {
            Some(had) if *had == words_in(src) => {}
            _ => eprintln!("FAULT {NEVER}: page {number}"),
        }
        // These chats begin alike, so the page may have those words from another one still. Left
        // out there, a copy is missed by nobody, and the fault would be none.
        let alike = words_in(dst) == words_in(src);
        if alike {
            eprintln!("ALIKE {store} {number}");
        }
        if !self.made && !alike && plant == if near { SHORT_BEHIND } else { SHORT_WHOLE } {
            self.note_fault_made(number);
            return None;
        }
        let mut from = src;
        if !self.made && plant == if near { MOVED_BEHIND } else { MOVED_WHOLE } {
            // The page that the chat had back just before this one comes here once more.
            let one = self.before.insert(base, src).filter(|b| {
                let tokens = |at: &u64| self.away.get(at).map_or(&[][..], Vec::as_slice);
                self.are_of_one_chat(tokens(b), tokens(&src))
            });
            if let Some(other) = one {
                self.note_fault_made(number);
                from = other;
            }
        }
        let over = words_in(dst).iter().any(|w| *w >= 0);
        self.writer
            .insert((base, number), Writer::Copy(self.copies, over));
        Some(from)
    }

    /// Says once that the fault of this start was made, at page or copy `at`.
    fn note_fault_made(&mut self, at: impl std::fmt::Display) {
        if !std::mem::replace(&mut self.made, true) {
            eprintln!("MADE {at}");
        }
    }
}

/// The tokens of the page at `at`, on the card or in the host's memory.
fn words_in(at: u64) -> Vec<i64> {
    let row = |r: usize| {
        let mut b = [0u8; 8];
        for (side, half) in b.chunks_exact_mut(4).enumerate() {
            let from = at + side as u64 * ROWS as u64 * row_bytes() + r as u64 * row_bytes();
            // SAFETY: a side of a copy of a whole page, which the runtime checked as live; the pretend card's memory is the host's.
            unsafe { std::ptr::copy_nonoverlapping(from as *const u8, half.as_mut_ptr(), 4) };
        }
        word_at(&b[..4], &b[4..])
    };
    (0..ROWS).map(row).collect()
}

/// How long a copy of one page takes: long enough that the host asks for its end more than once.
const COPY: Duration = Duration::from_micros(200);
/// `CORAL_COPY_NS`: another time than [`COPY`], in billionths of a second.
fn copy_takes() -> Duration {
    static TAKES: OnceLock<Duration> = OnceLock::new();
    let said = || {
        std::env::var("CORAL_COPY_NS")
            .ok()
            .and_then(|n| n.parse().ok())
            .map(Duration::from_nanos)
    };
    *TAKES.get_or_init(|| said().unwrap_or(COPY))
}
const NOT_READY: c_int = 600;

/// The driver's own entry points, behind those of this file.
struct Real {
    copy: unsafe extern "C" fn(Handle, *const c_void, usize, c_int, Handle) -> c_int,
    malloc: unsafe extern "C" fn(*mut Handle, usize) -> c_int,
    record: unsafe extern "C" fn(Handle, Handle) -> c_int,
    query: unsafe extern "C" fn(Handle) -> c_int,
    sync: unsafe extern "C" fn(Handle) -> c_int,
    sync_stream: unsafe extern "C" fn(Handle) -> c_int,
}
static REAL: OnceLock<Real> = OnceLock::new();

/// **Puts this card's eyes in front of the driver**: its copies, its events and its allocations.
pub fn edit(s: &mut CoreSyms) {
    let real = s.memcpy;
    // Each GPU has the same ones.
    let _had = REAL.set(Real {
        copy: real,
        malloc: s.malloc,
        record: s.event_record,
        query: s.event_query,
        sync: s.event_synchronize,
        sync_stream: s.stream_synchronize,
    });
    (s.memcpy, s.malloc, s.event_record) = (copy, malloc, record);
    coral_ffi_fakes::recorder::pieces_go_by(copy);
    (s.event_query, s.event_synchronize, s.stream_synchronize) = (query, sync, sync_stream);
}

/// What a call gives that comes before [`edit`].
const NO_DRIVER: c_int = 1;

unsafe extern "C" fn malloc(p: *mut Handle, len: usize) -> c_int {
    let Some(real) = REAL.get() else {
        return NO_DRIVER;
    };
    // SAFETY: the caller's contract, handed on.
    let status = unsafe { (real.malloc)(p, len) };
    if status == 0 {
        // SAFETY: the driver wrote the pointer.
        let at = unsafe { *p } as u64;
        card()
            .get_or_insert_with(Card::default)
            .allocations
            .insert(at, at + len as u64);
    }
    status
}

unsafe extern "C" fn copy(
    dst: Handle,
    src: *const c_void,
    len: usize,
    kind: c_int,
    stream: Handle,
) -> c_int {
    let Some(real) = REAL.get() else {
        return NO_DRIVER;
    };
    let from =
        card()
            .get_or_insert_with(Card::default)
            .copied(dst as u64, src as u64, len, stream as u64);
    let Some(from) = from else { return 0 };
    let src = if from == src as u64 {
        src
    } else {
        from as *const c_void
    };
    // SAFETY: the caller's contract, handed on; another place is one that a whole page came from just before, of the same memory.
    unsafe { (real.copy)(dst, src, len, kind, stream) }
}

unsafe extern "C" fn record(e: Handle, s: Handle) -> c_int {
    let Some(real) = REAL.get() else {
        return NO_DRIVER;
    };
    {
        let mut guard = card();
        let c = guard.get_or_insert_with(Card::default);
        let (last, over) = c
            .streams
            .get(&(s as u64))
            .copied()
            .unwrap_or((0, Instant::now()));
        c.events.insert(e as u64, (s as u64, last, over));
    }
    // SAFETY: the caller's contract, handed on.
    unsafe { (real.record)(e, s) }
}

unsafe extern "C" fn query(e: Handle) -> c_int {
    let Some(real) = REAL.get() else {
        return NO_DRIVER;
    };
    // SAFETY: the caller's contract, handed on.
    let status = unsafe { (real.query)(e) };
    if status == 0 && !card().get_or_insert_with(Card::default).is_over(e as u64) {
        return NOT_READY;
    }
    status
}

unsafe extern "C" fn sync(e: Handle) -> c_int {
    let Some(real) = REAL.get() else {
        return NO_DRIVER;
    };
    // SAFETY: the caller's contract, handed on.
    let status = unsafe { (real.sync)(e) };
    while !card().get_or_insert_with(Card::default).is_over(e as u64) {
        std::hint::spin_loop();
    }
    status
}

unsafe extern "C" fn sync_stream(s: Handle) -> c_int {
    let Some(real) = REAL.get() else {
        return NO_DRIVER;
    };
    // SAFETY: the caller's contract, handed on.
    let status = unsafe { (real.sync_stream)(s) };
    let over = card()
        .get_or_insert_with(Card::default)
        .streams
        .get(&(s as u64))
        .map(|s| s.1);
    if let Some(at) = over {
        std::thread::sleep(at.saturating_duration_since(Instant::now()));
    }
    card()
        .get_or_insert_with(Card::default)
        .going
        .retain(|g| g.1 != s as u64);
    status
}
