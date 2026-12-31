//! **Whether each step went on from its own chat's bytes, and if not, what went wrong**
//! ([`judge`]): over the lines of `kept_places.rs`, with the tokens of each chat.
//!
//! Of each request in each step the card said what it goes on from, each by itself: every page of
//! its text, its state of the memory, its state of the convolution. Which chat it is goes by the
//! tokens that the step takes in, so a request whose bytes are all another's is known too. A wrong
//! one has the name of what was left out or mixed up.
//!
//! A chat that **came back** is one whose step reads places that a copy out of the host's memory
//! wrote last. It counts only if those places held other bytes before, so that a copy that never
//! ran would have been seen.
use crate::kept_places::{more, Kind, Said, ROWS};
use std::collections::{BTreeMap, BTreeSet};

/// The names of what can be wrong with a request's bytes; the card's own two are
/// `kept_places::{TWICE, GIVEN}`.
pub const SOURCE: &str = "a copy brought another text: its source was wrong";
pub const NOTHING: &str = "a restore that brought nothing";
pub const NO_STATE: &str = "half a restore: pages without their state";
pub const NO_LAST_PAGE: &str = "half a restore: a state without its last page";
pub const NO_PAGE: &str = "half a restore: a state without one of its pages";
pub const HALF: &str = "half a restore: a page and a state are missing";
pub const FAILED: &str = "a chat went on from a place whose copy failed";
pub const ANOTHER: &str = "a kept place has another chat's bytes, and no copy was there";

/// What a run showed.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Showed {
    /// Requests in steps, each with every place that it goes on from.
    pub rows: usize,
    /// Copies of a place, out and back.
    pub away: usize,
    pub back: usize,
    /// Chats that came back with pages and both states out of the host's memory, whose places held
    /// other bytes before, and whose next step read them: one for each transfer.
    pub came_back: usize,
    /// The tokens that those steps took in, at least one each.
    pub words: u64,
}

#[derive(Default)]
struct Row<'a> {
    takes: Option<(usize, Said)>,
    parts: Vec<Part<'a>>,
}

#[derive(Clone, Copy, Debug)]
struct Part<'a> {
    kind: Kind,
    part: usize,
    #[allow(
        dead_code,
        reason = "told in the words of a red run, by its Debug form"
    )]
    number: &'a str,
    writer: &'a str,
    said: Said,
}

fn number<T: std::str::FromStr>(x: &str, line: &str) -> Result<T, String> {
    x.parse()
        .map_err(|_| format!("not a line of the card: {line}"))
}

fn kind(x: &str, line: &str) -> Result<Kind, String> {
    Kind::ALL
        .into_iter()
        .find(|k| k.name() == x)
        .ok_or(format!("no kind of place: {line}"))
}

/// The sums of a text up to each of its tokens.
fn sums(text: &[i32]) -> Vec<Said> {
    let mut all = vec![(0, 0)];
    text.iter()
        .for_each(|w| all.push(more(*all.last().unwrap_or(&(0, 0)), *w)));
    all
}

fn sum_of(tokens: &[i32]) -> Said {
    tokens.iter().fold((0, 0), |s, w| more(s, *w))
}

/// Whether `p` is what a request behind `before` tokens of `text` has there.
fn is_own(p: &Part<'_>, before: usize, text: &[i32], sums: &[Said]) -> bool {
    match p.kind {
        Kind::Page => text
            .get(p.part * ROWS..before.min((p.part + 1) * ROWS))
            .is_some_and(|w| sum_of(w) == p.said),
        _ => sums[before] == p.said,
    }
}

/// The name of what is wrong with `wrong`, where `right` are the request's own.
fn name(wrong: &[Part<'_>], right: &[Part<'_>], before: usize, copies: bool) -> &'static str {
    let by_copy = |p: &Part<'_>| p.writer.starts_with('c');
    if wrong.iter().any(|p| p.writer.starts_with('f')) {
        return FAILED;
    }
    let page = |p: &&Part<'_>| p.kind == Kind::Page;
    if wrong.iter().any(by_copy) {
        return SOURCE;
    }
    if !copies {
        return ANOTHER;
    }
    let pages: Vec<usize> = wrong.iter().filter(page).map(|p| p.part).collect();
    let recurrent_states = wrong.len() - pages.len();
    match (pages.is_empty(), recurrent_states) {
        (true, _) => NO_STATE,
        (false, 0) if pages == [(before - 1) / ROWS] => NO_LAST_PAGE,
        (false, 0) => NO_PAGE,
        (false, _) if right.iter().any(by_copy) => HALF,
        _ => NOTHING,
    }
}

/// **Every request of every step in `lines` went on from its own bytes**, those of one of `texts`;
/// else the name of the first fault, and where.
pub fn judge(lines: &str, texts: &[Vec<i32>]) -> Result<Showed, String> {
    let mut rows: BTreeMap<(u64, usize), Row<'_>> = BTreeMap::new();
    let (mut showed, mut other) = (Showed::default(), BTreeMap::new());
    for line in lines.lines() {
        let x: Vec<&str> = line.split(' ').collect();
        match x[..] {
            ["FAULT", copy, ..] => return Err(format!("{} (copy {copy})", x[2..].join(" "))),
            ["TAKES", step, row, before, count, sum] => {
                let at = (number(step, line)?, number(row, line)?);
                let had = rows.entry(at).or_default().takes.replace((
                    number(before, line)?,
                    (number(count, line)?, number(sum, line)?),
                ));
                if had.is_some() {
                    return Err(format!("one row of a step twice: {line}"));
                }
            }
            ["FROM", step, row, of, part, place, writer, count, sum] => {
                rows.entry((number(step, line)?, number(row, line)?))
                    .or_default()
                    .parts
                    .push(Part {
                        kind: kind(of, line)?,
                        part: number(part, line)?,
                        number: place,
                        writer,
                        said: (number(count, line)?, number(sum, line)?),
                    });
            }
            ["COPY", id, transfer, way, _kind, _place, _far, _count, _sum, differed] => {
                *(if way == "back" {
                    &mut showed.back
                } else {
                    &mut showed.away
                }) += 1;
                other.insert(id, (transfer, differed == "1"));
            }
            _ => {}
        }
    }
    let of: Vec<Vec<Said>> = texts.iter().map(|t| sums(t)).collect();
    let mut transfers = BTreeSet::new();
    for ((step, row), r) in &rows {
        let at = format!("step {step}, row {row}");
        let (before, own) = r
            .takes
            .ok_or(format!("{at} has places and no tokens: {:?}", r.parts))?;
        if before == 0 {
            if !r.parts.is_empty() {
                return Err(format!("{at} begins anew and goes on from {:?}", r.parts));
            }
            continue;
        }
        let has = |k: Kind| r.parts.iter().filter(|p| p.kind == k).count();
        if has(Kind::Page) != before.div_ceil(ROWS)
            || has(Kind::Memory) == 0
            || has(Kind::Convolution) == 0
        {
            return Err(format!(
                "{at}, behind {before} tokens, does not say each place that it goes on from: {:?}",
                r.parts
            ));
        }
        showed.rows += 1;
        let tokens = |text: &[i32]| {
            text.get(before..before + own.0 as usize)
                .is_some_and(|w| sum_of(w) == own)
        };
        // Several chats may say the same tokens at the same place; it is the one that most of its
        // bytes are of.
        let split = |chat: usize| -> (Vec<Part<'_>>, Vec<Part<'_>>) {
            r.parts
                .iter()
                .partition(|p| is_own(p, before, &texts[chat], &of[chat]))
        };
        let best = (0..texts.len())
            .filter(|c| tokens(&texts[*c]))
            .map(|c| (c, split(c)))
            .max_by_key(|(_, s)| s.0.len());
        let (chat, (right, wrong)) = best.ok_or(format!(
            "{at}: the tokens behind its {before} are no chat's"
        ))?;
        if !wrong.is_empty() {
            let name = name(&wrong, &right, before, showed.back > 0);
            return Err(format!(
                "{name} ({at}, chat {chat} behind {before} tokens: wrong {wrong:?}, its own {right:?})"
            ));
        }
        let by = |k: Kind| {
            right
                .iter()
                .filter(move |p| p.kind == k)
                .filter_map(|p| p.writer.strip_prefix('c'))
        };
        let copies = || Kind::ALL.into_iter().flat_map(by);
        if Kind::ALL.into_iter().all(|k| by(k).next().is_some())
            && copies().all(|c| other.get(c).is_some_and(|o| o.1))
        {
            // The state's own copy is read by the first step alone, since that one writes its own.
            let transfer = by(Kind::Memory)
                .next()
                .and_then(|c| other.get(c))
                .map(|o| o.0);
            if transfers.insert((transfer, chat)) {
                showed.came_back += 1;
                showed.words += own.0;
            }
        }
    }
    Ok(showed)
}
