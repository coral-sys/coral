//! **What the draft model's passes behind one step write and read**, on the pretend card. Behind a
//! step of more than [`FEW_ROWS`] rows the first pass only keeps: it writes the keys and values of
//! every row, and neither attends nor asks an expert. Then come passes of one row a request, and
//! the first of them stands at the very row that gives the first draft token, which the first pass
//! has kept already. A step after which nobody gets a draft token has the first pass alone.
//!
//! `states_followed.rs` says here each row that a pass writes ([`writes`]), who attends
//! ([`attends`]) and what a look at a chat's rows finds ([`Unfit`]). At the end of a step stands a
//! line [`PASSES`]: the step's rows, and of each pass the rows that it wrote, that attended and
//! that went to the experts, `-` for a launch that did not run.
//!
//! The faults ([`PLANTS`]) are made at the card, so no code that serves has a switch for one. Each
//! has a name of its own in what the judge says of it.
//!
//! What it does not show: that a kernel computes a key, or how good a draft token is.
use super::*;
use std::sync::OnceLock;

/// Up to so many rows, the 32 requests of a step with three draft tokens each, a step has the first
/// pass that attends.
pub const FEW_ROWS: usize = 128;
/// The most requests of a step.
const REQUESTS: usize = 32;
/// It begins the experts of a layer, and has a block a row: argument 7 says how many.
const EXPERTS: &str = "coral_moe_pick9_live";

/// What a line of a look begins with that finds a row which is not as it has to be, and what can be
/// wrong with it.
pub const UNFIT: &str = "UNFIT";
pub const A_ROW: &str = "one row of its text that no pass kept";
pub const A_PIECE: &str = "a piece of its text that no pass kept";
pub const NEXT_TOKEN: &str =
    "the row at a page's last place says the token behind it, which another chat may not have";
pub const ANOTHER: &str = "a row says another token than the one behind it";
pub const TOO_FAR: &str =
    "the first pass of one row stands a place behind the row that gives the first draft token";
pub const TOO_EARLY: &str =
    "the first pass of one row stands a place before the row that gives the first draft token";
pub const NOWHERE: &str = "the first pass of one row stands at none of the kept rows";
pub const NOT_ON: &str = "a pass does not stand a place on from the one before";
/// Such a pass has right rows and too few of them: the draft model works without the text before,
/// and nothing else shows it.
pub const FORGOTTEN: &str = "a pass leaves out rows of its own chat that passes kept";
/// A line of a look that found no row from before its step, though the chat had some. A server that
/// is right has no such look in these loads.
pub const NO_OLDER: &str = "NO_OLDER";
/// The line that says of a step's rows how many chats had rows before it and none of its passes
/// read any: they were only kept, for nobody drafts behind them.
pub const UNREAD: &str = "UNREAD";
/// The line of a step's passes.
pub const PASSES: &str = "PASSES";

/// The option of a server that names its fault here.
pub const OPTION: &str = "--keeps-plant";
/// The first pass leaves one row in the middle of a prompt's piece out.
pub const ROW_LEFT_OUT: &str = "a-prompt-row-left-out";
/// The first pass of one row stands a place too far, or too early.
pub const PLACE_TOO_FAR: &str = "a-place-too-far";
pub const PLACE_TOO_EARLY: &str = "a-place-too-early";
/// The kept row at a page's last place is made of the token that really comes next.
pub const REAL_NEXT_TOKEN: &str = "a-pages-last-row-of-the-next-token";
/// The plan of the first pass alone does not run.
pub const ALONE_LEFT_OUT: &str = "the-pass-alone-left-out";
/// A pass reads no row that stood before its step.
pub const OLDER_FORGOTTEN: &str = "the-older-rows-forgotten";
/// Each fault, and what has to be heard of it.
pub const PLANTS: [(&str, &str); 6] = [
    (ROW_LEFT_OUT, A_ROW),
    (PLACE_TOO_FAR, TOO_FAR),
    (PLACE_TOO_EARLY, TOO_EARLY),
    (REAL_NEXT_TOKEN, NEXT_TOKEN),
    (ALONE_LEFT_OUT, A_PIECE),
    (OLDER_FORGOTTEN, FORGOTTEN),
];
static PLANT: OnceLock<&str> = OnceLock::new();

fn planted(fault: &str) -> bool {
    PLANT.get().is_some_and(|f| *f == fault)
}

/// The words of a server after [`OPTION`] and its fault, if they stand in front.
pub fn asked(words: &[String]) -> Result<&[String], String> {
    match words {
        [name, fault, rest @ ..] if name == OPTION => {
            let known = PLANTS
                .iter()
                .find(|(f, _)| f == fault)
                .ok_or(format!("{OPTION} {fault}: one of {PLANTS:?}"))?;
            PLANT.set(known.0).map_err(|_| "one fault a start")?;
            Ok(rest)
        }
        _ => Ok(words),
    }
}

/// A row that a pass keeps: where, and the token behind it and the place that it says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub slot: u64,
    pub token: i32,
    pub place: i64,
}

#[derive(Default)]
struct Pass {
    /// Where its rows stand, and how many of them it wrote: a pass may read the row that the one
    /// before kept, and write none.
    rows: Vec<Row>,
    wrote: usize,
    attended: Option<usize>,
    experts: Option<u64>,
}
/// The passes behind the last step, the draft model's store of pages, and the rows that the chat of
/// each page which the step writes had before it.
struct Behind {
    passes: Vec<Pass>,
    stores: [u64; 2],
    /// By page. With them the first page that the step writes of that chat, which stands for it.
    began: BTreeMap<i32, (usize, i32)>,
    /// The chats of which a pass read rows.
    read: BTreeSet<i32>,
}
static BEHIND: Mutex<Behind> = Mutex::new(Behind {
    passes: vec![],
    stores: [0; 2],
    began: BTreeMap::new(),
    read: BTreeSet::new(),
});

fn behind() -> Result<std::sync::MutexGuard<'static, Behind>, String> {
    BEHIND.lock().map_err(|_| "a body panicked".to_string())
}

pub fn install() {
    give_body(EXPERTS, experts);
}

fn experts(l: &Launched<'_>) -> Result<(), String> {
    let rows = argument(l, 7)?;
    if let Some(pass) = behind()?.passes.last_mut() {
        pass.experts = Some(pass.experts.unwrap_or(0).max(rows));
    }
    Ok(())
}

pub fn begins() -> Result<(), String> {
    behind()?.passes.push(Pass::default());
    Ok(())
}

/// The first pass behind the last step that attends does so now, with so many rows. Whether it is
/// the first.
pub fn attends(rows: usize) -> Result<bool, String> {
    let mut b = behind()?;
    let first = b.passes.iter().all(|p| p.attended.is_none());
    let pass = b.passes.last_mut().ok_or("no pass attends")?;
    pass.attended = Some(rows);
    Ok(first)
}

/// **The rows that this pass keeps**, `all` of them by its tables: as they are written, for a fault
/// may change them.
pub fn writes(stores: [u64; 2], step: &[i32], mut all: Vec<Row>) -> Result<Vec<Row>, String> {
    let mut b = behind()?;
    b.stores = stores;
    if b.passes.len() == 1 && step.len() > FEW_ROWS && planted(ROW_LEFT_OUT) {
        leave_a_row_out(&mut all);
    }
    let wrote = all.len();
    let pass = stand_at(&mut b.passes, all)?;
    pass.wrote = wrote;
    Ok(pass.rows.clone())
}

/// Whether the last pass wrote no row. Then its rows are told by [`reads`].
pub fn wrote_none() -> Result<bool, String> {
    Ok(behind()?.passes.last().is_some_and(|p| p.wrote == 0))
}

/// The rows of a pass that writes none, by its tables.
pub fn reads(all: Vec<Row>) -> Result<(), String> {
    stand_at(&mut behind()?.passes, all).map(|_| ())
}

/// The rows of the last pass stand there, or by a fault beside. Asked of a pass of one row a
/// request: that it stands at a row that the pass before only kept, with its token, or a place on
/// from one that attended.
fn stand_at(passes: &mut [Pass], mut all: Vec<Row>) -> Result<&mut Pass, String> {
    let n = passes.len();
    let first_of_one = n == 2 && passes[0].attended.is_none();
    let by = i64::from(planted(PLACE_TOO_FAR)) - i64::from(planted(PLACE_TOO_EARLY));
    if first_of_one && by != 0 {
        for row in &mut all {
            let place = row.slot % PAGE as u64;
            if place != if by > 0 { PAGE as u64 - 1 } else { 0 } {
                (row.slot, row.place) = (row.slot.wrapping_add_signed(by), row.place + by);
                eprintln!("MADE 0");
            }
        }
    }
    if let Some(before) = n.checked_sub(2).and_then(|k| passes.get(k)) {
        for row in &all {
            if let Some(what) = stands(row, before) {
                eprintln!("{UNFIT} place {}: {what}", row.place);
            }
        }
    }
    let pass = passes.last_mut().ok_or("rows of no pass")?;
    pass.rows = all;
    Ok(pass)
}

/// What is wrong with where `row` stands behind the pass `before`.
fn stands(row: &Row, before: &Pass) -> Option<&'static str> {
    if before.attended.is_some() {
        let on = before.rows.iter().any(|b| b.place + 1 == row.place);
        return (!on).then_some(NOT_ON);
    }
    let kept = |by: i64| {
        let at = Row {
            slot: row.slot.wrapping_add_signed(by),
            place: row.place + by,
            ..*row
        };
        before.rows.contains(&at)
    };
    [(0, None), (-1, Some(TOO_FAR)), (1, Some(TOO_EARLY))]
        .into_iter()
        .find(|(by, _)| kept(*by))
        .map_or(Some(NOWHERE), |(_, what)| what)
}

/// The middle row of the longest run of places in `all`, for that is a prompt's.
fn leave_a_row_out(all: &mut Vec<Row>) {
    let (mut from, mut best) = (0, 0..0);
    for i in 1..=all.len() {
        let goes_on = i < all.len() && all[i].place == all[i - 1].place + 1;
        if !goes_on {
            if i - from > best.len() {
                best = from..i;
            }
            from = i;
        }
    }
    if best.len() > PAGE {
        all.remove(best.start + best.len() / 2);
        eprintln!("MADE 0");
    }
}

/// The first row that a pass reads for a request that had `began` rows before its step: `from`, as
/// it was told, or by a fault none of those.
pub fn first_read(from: usize, began: usize) -> usize {
    if from < began && planted(OLDER_FORGOTTEN) {
        eprintln!("MADE 0");
        return began;
    }
    from
}

/// **Whether a pass that reads from place `from` on leaves out rows that it could read**: no copy
/// brought a page of that chat back, so passes kept them all. One that reads none of the `began`
/// rows before its step is counted by itself ([`NO_OLDER`]).
pub fn reads_from(request: usize, from: usize, began: usize) {
    if from == 0 {
        return;
    }
    if from == began {
        eprintln!("{NO_OLDER} request {request}, {began} rows");
    } else {
        eprintln!("{UNFIT} request {request} reads from place {from} on, of {began}: {FORGOTTEN}");
    }
}

/// The model's step writes rows of a chat in these pages, which had `began` rows before it.
pub fn began(pages: &[i32], began: usize) -> Result<(), String> {
    if let Some(first) = pages.first() {
        let rows = pages.iter().map(|p| (*p, (began, *first)));
        behind()?.began.extend(rows);
    }
    Ok(())
}

/// A pass reads rows of the chat with that page. How many that one had before the last step.
pub fn rows_before(page: i32) -> Result<usize, String> {
    let mut b = behind()?;
    let known = b.began.get(&page).copied();
    let (began, chat) = known.ok_or(format!("the last step wrote no row in page {page}"))?;
    b.read.insert(chat);
    Ok(began)
}

/// The token that a pass with a row for each of the step's keeps at a page's last place: its
/// table's, or by a fault the one that comes next in the step.
pub fn at_a_page_end(row: usize, told: i32, step: &[i32], places: &[i64]) -> i32 {
    let next = step.get(row + 1).filter(|_| {
        places
            .get(row)
            .zip(places.get(row + 1))
            .is_some_and(|(a, b)| a + 1 == *b)
    });
    match next {
        Some(next) if step.len() > FEW_ROWS && planted(REAL_NEXT_TOKEN) => {
            eprintln!("MADE 0");
            *next
        }
        _ => told,
    }
}

/// A new step of the model begins behind one of `rows` rows: says what its passes did.
pub fn step(device: std::ffi::c_int, rows: usize) -> Result<(), String> {
    let mut b = behind()?;
    let (passes, stores) = (std::mem::take(&mut b.passes), b.stores);
    let (began, read) = (std::mem::take(&mut b.began), std::mem::take(&mut b.read));
    if passes.is_empty() {
        return Ok(());
    }
    let word = |n: Option<u64>| n.map_or("-".to_string(), |n| n.to_string());
    let of = |p: &Pass| {
        format!(
            " {}:{}:{}",
            p.wrote,
            word(p.attended.map(|n| n as u64)),
            word(p.experts)
        )
    };
    eprintln!(
        "{PASSES} {rows}{}",
        passes.iter().map(of).collect::<String>()
    );
    let unread: BTreeSet<i32> = began
        .into_values()
        .filter(|(rows, chat)| *rows > 0 && !read.contains(chat))
        .map(|(_, chat)| chat)
        .collect();
    if !unread.is_empty() {
        eprintln!("{UNREAD} {rows} {}", unread.len());
    }
    if let ([alone], true) = (&passes[..], planted(ALONE_LEFT_OUT)) {
        if alone.attended.is_none() && !alone.rows.is_empty() {
            eprintln!("MADE 0");
            for row in &alone.rows {
                nobodys(device, stores, row.slot)?;
            }
        }
    }
    Ok(())
}

/// That row is as no pass ever wrote it.
fn nobodys(device: std::ffi::c_int, stores: [u64; 2], slot: u64) -> Result<(), String> {
    write_row_of(Kind::Drafts, device, stores, slot, (-1, -1))
}

/// **What a look at the rows of one chat finds**, row by row in the order of the places.
#[derive(Default)]
pub struct Unfit(Vec<(usize, &'static str)>);

impl Unfit {
    /// The row at `place` says `token`, and has to say `behind`.
    pub fn row(&mut self, place: usize, token: i32, behind: i32) {
        let what = match token {
            t if t == behind && t >= 0 => return,
            // No token is below 0: nobody wrote that row, or it stands for another place.
            ..=-1 => A_ROW,
            _ if (place + 1) % PAGE == 0 => NEXT_TOKEN,
            _ => ANOTHER,
        };
        self.0.push((place, what));
    }

    /// Says each run of rows with one fault, and whether there was none.
    pub fn says(self, request: usize) -> bool {
        let (mut runs, rows): (Vec<(usize, usize, &str)>, _) = (vec![], self.0);
        for (place, what) in &rows {
            match runs.last_mut() {
                Some((from, n, of)) if of == what && *from + *n == *place => *n += 1,
                _ => runs.push((*place, 1, what)),
            }
        }
        for (from, n, what) in &runs {
            let what = if *what == A_ROW && *n > 1 {
                A_PIECE
            } else {
                *what
            };
            eprintln!("{UNFIT} request {request}, {n} rows from place {from} on: {what}");
        }
        rows.is_empty()
    }
}

/// What the passes behind the steps of a server did, from its lines.
#[derive(Debug, Default)]
pub struct Did {
    /// By the steps' rows: how many had a first pass that only keeps with others behind it, and how
    /// many had it alone.
    pub sizes: BTreeMap<usize, (u64, u64)>,
    /// The steps of few rows, whose first pass attends.
    pub few: u64,
    /// The rows that first passes only kept, and those that attended and went to the experts behind
    /// them.
    pub kept: u64,
    pub attended: u64,
    pub experts: u64,
}

/// **Behind each step of more than [`FEW_ROWS`] rows the attention and the experts of the draft
/// model run over one row for each request that gets a draft token, and over no row of a prompt**;
/// and no row was unfit. The error: all that is wrong.
pub fn judged(written: &str) -> Result<Did, String> {
    let (mut did, mut wrong) = (Did::default(), BTreeSet::new());
    let lines = |of: &str| written.lines().filter(|l| l.starts_with(of)).count();
    let (questions, none) = (lines("REQ "), lines(NO_OLDER));
    if none > 0 {
        wrong.insert(format!(
            "{FORGOTTEN}: {none} looks at none from before their step, {questions} questions"
        ));
    }
    for line in written.lines() {
        if line.starts_with(UNFIT) {
            // By its kind alone: a chat may have the same fault in each look.
            wrong.insert(
                line.split_once(": ")
                    .map_or(line, |(_, what)| what)
                    .to_string(),
            );
        }
        let Some(line) = line.strip_prefix(PASSES).and_then(|l| l.strip_prefix(' ')) else {
            continue;
        };
        let mut words = line.split(' ');
        let not = || format!("not a line of passes: {line}");
        let rows: usize = words.next().and_then(|n| n.parse().ok()).ok_or_else(not)?;
        let passes = words
            .map(|p| {
                let n: Vec<Option<u64>> = p.split(':').map(|n| n.parse().ok()).collect();
                <[Option<u64>; 3]>::try_from(n).map_err(|_| not())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let [first, ones @ ..] = &passes[..] else {
            return Err(not());
        };
        if rows <= FEW_ROWS {
            did.few += 1;
            if first[1].is_none() || first[2].is_none() {
                wrong.insert(format!(
                    "the first pass only keeps behind a step of {rows} rows"
                ));
            }
            continue;
        }
        if first[1].is_some() || first[2].is_some() {
            wrong.insert(format!(
                "behind {rows} rows the first pass attends or asks the experts: {first:?}"
            ));
        }
        let size = did.sizes.entry(rows).or_default();
        *(if ones.is_empty() {
            &mut size.1
        } else {
            &mut size.0
        }) += 1;
        did.kept += first[0].unwrap_or(0);
        for one in ones {
            let few = |n: Option<u64>| n.is_some_and(|n| n > 0 && n <= REQUESTS as u64);
            if !few(one[1]) || !few(one[2]) {
                wrong.insert(format!(
                    "behind {rows} rows a pass of one row a request has {one:?}"
                ));
            }
            did.attended += one[1].unwrap_or(0);
            did.experts += one[2].unwrap_or(0);
        }
    }
    if wrong.is_empty() {
        Ok(did)
    } else {
        Err(wrong.into_iter().collect::<Vec<_>>().join("; "))
    }
}
