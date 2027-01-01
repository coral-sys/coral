//! **Reads from a record log whether a page behind a window was written for one request while a
//! record that reads it for another was under way.** It takes the lines of a
//! [`RecordLog`](crate::RecordLog) in their order, and no clock.
//!
//! Two requests may read one page: texts that begin alike share the whole pages of that beginning.
//! So only the pages that a record writes are asked: those that its request had not listed before,
//! and of a request that begins or comes back, those of the positions that the record runs.
//!
//! A record's list may still have pages that its window has passed. They count as read: a kernel
//! may load every listed place and give those the weight 0, so a session holds them until the
//! record is over. A fault says whether the record still sees the page or only lists it.
//!
//! How many pages a request has to list follows from its place in its text, and the log says that
//! only where a record begins with input. Behind a record with draft tokens nobody can reckon it,
//! since the log does not say how many were accepted. From there on the length of its lists is not
//! asked, and [`RecordTold::unplaced`] counts them.
//!
//! No server calls it: it is for tests, and for the program `read-record-pages` of `coral-tpu-sim`.
use std::collections::{BTreeMap, BTreeSet};

/// The sizes of a store with a sliding window.
#[derive(Clone, Copy, Debug)]
pub struct RecordSizes {
    /// The positions of a page.
    pub page: u32,
    /// How many positions back a step reads, itself included.
    pub window: u32,
}

/// What a log says.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RecordTold {
    /// The records with a part of a request, and those of them with a line of pages.
    pub records: [usize; 2],
    /// The most records that were under way at once.
    pub under_way: usize,
    /// How often a page was written for another request than the one that had it before.
    pub written_again: usize,
    /// Of these, how often the page had left the window of a request that went on.
    pub left_a_window: usize,
    /// Of `written_again`, how often another record was under way when the one that writes was
    /// sent.
    pub beside_another: usize,
    /// How many lists were not asked for their length, since nobody can tell where in its text the
    /// request was.
    pub unplaced: usize,
    /// What may not be: each in a sentence.
    pub faults: Vec<String>,
}

/// A page, by its store's name in the line (empty for the only one) and its number there.
type Page<'a> = (&'a str, u32);

/// A request's part of a record: its first position, if that is known, and how many it runs.
type Part = (Option<u32>, u32);

/// A record that is under way.
struct Runs<'a> {
    record: u64,
    parts: BTreeMap<u64, Part>,
    /// Who has each page that its lines list, and whether a step of theirs still sees it.
    lists: BTreeMap<Page<'a>, BTreeMap<u64, bool>>,
}

/// What is known of a request.
#[derive(Default)]
struct Known<'a> {
    /// The position behind the last that a record ran, if it is known.
    next: Option<u32>,
    /// Its list in each store in the last record that it had a part in.
    listed: BTreeMap<&'a str, BTreeSet<u32>>,
}

/// Who wrote a page last, and whether it left that request's list while the request went on.
struct Writer {
    request: u64,
    left: bool,
}

fn number<T: std::str::FromStr>(word: Option<&str>, line: &str) -> Result<T, String> {
    let n = word.and_then(|w| w.parse().ok());
    n.ok_or_else(|| format!("a line that is none of the record log: {line}"))
}

/// Reads the lines of a log. Lines of other kinds are passed over.
///
/// # Errors
/// A line that cannot be read, or lines that the log lost: then nothing is said.
pub fn read<'a>(
    lines: impl IntoIterator<Item = &'a str>,
    sizes: RecordSizes,
) -> Result<RecordTold, String> {
    let mut told = RecordTold::default();
    let mut under_way: Vec<Runs<'a>> = vec![];
    let mut known: BTreeMap<u64, Known<'a>> = BTreeMap::new();
    let mut writers: BTreeMap<Page<'a>, Writer> = BTreeMap::new();
    for line in lines {
        let mut words = line.split_ascii_whitespace();
        match words.next() {
            Some("LOST") => return Err(format!("the log lost lines: {line}")),
            Some("REC") => {
                let record = number(words.next(), line)?;
                let _plan: u32 = number(words.next(), line)?;
                let mut parts = BTreeMap::new();
                for word in words {
                    let mut of = word.split(':');
                    let request: u64 = number(of.next(), line)?;
                    let from = of.next();
                    let steps: u32 = number(of.next(), line)?;
                    let k = known.entry(request).or_default();
                    if from != Some("w") {
                        let first: u32 = number(from, line)?;
                        // It begins, or it comes back and takes pages anew.
                        if k.next != Some(first) {
                            k.listed.clear();
                        }
                        k.next = Some(first);
                    }
                    parts.insert(request, (k.next, steps));
                    // Of draft tokens some may be rejected, and the request goes on before them.
                    let sure = from != Some("w") || steps == 1;
                    k.next = k.next.filter(|_| sure).map(|n| n + steps);
                }
                told.records[0] += usize::from(!parts.is_empty());
                under_way.push(Runs {
                    record,
                    parts,
                    lists: BTreeMap::new(),
                });
                told.under_way = told.under_way.max(under_way.len());
            }
            Some("WIN") => {
                let record: u64 = number(words.next(), line)?;
                let Some((now, before)) = under_way.split_last_mut() else {
                    return Err(format!("pages of no record: {line}"));
                };
                if now.record != record {
                    let why = format!(
                        "pages behind record {}, and not behind their own",
                        now.record
                    );
                    return Err(format!("{why}: {line}"));
                }
                let mut words = words.peekable();
                let store = words.next_if(|w| w.starts_with("store")).unwrap_or("");
                told.records[1] += usize::from(now.lists.is_empty());
                let mut listed_for = BTreeSet::new();
                for word in words {
                    let (request, pages) = word
                        .split_once(':')
                        .ok_or_else(|| format!("no request and its pages: {line}"))?;
                    let request: u64 = number(Some(request), line)?;
                    let pages: Vec<u32> = pages
                        .split(',')
                        .filter(|p| !p.is_empty())
                        .map(|p| number(Some(p), line))
                        .collect::<Result<_, _>>()?;
                    listed_for.insert(request);
                    let Some((from, steps)) = now.parts.get(&request).copied() else {
                        let what = format!("record {record} has pages for request {request}");
                        told.faults.push(format!("{what}, which has no part in it"));
                        continue;
                    };
                    // The pages that its steps read and write, by their positions.
                    let last = |from: u32| (from + steps).saturating_sub(1) / sizes.page;
                    let needs = from.map(|from| {
                        let first = (from + 1).saturating_sub(sizes.window) / sizes.page;
                        (last(from) + 1 - first) as usize
                    });
                    told.unplaced += usize::from(needs.is_none());
                    if let Some(needs) = needs.filter(|n| pages.len() < *n) {
                        told.faults.push(format!(
                            "record {record} lists {} pages for request {request}, which reads and writes {needs}",
                            pages.len()
                        ));
                    }
                    let k = known.entry(request).or_default();
                    let writes: Vec<u32> = match k.listed.get(store) {
                        Some(had) => {
                            let new = pages.iter().filter(|p| !had.contains(p));
                            new.copied().collect()
                        }
                        // It has no list yet, so its record begins with input, whose place is
                        // known. Of a log that begins in the middle nothing is taken for written.
                        None => {
                            let own = from.map_or(0, |from| last(from) + 1 - from / sizes.page);
                            pages[pages.len().saturating_sub(own as usize)..].to_vec()
                        }
                    };
                    let has: BTreeSet<u32> = pages.iter().copied().collect();
                    for p in k.listed.get(store).into_iter().flatten() {
                        if let Some(w) = writers.get_mut(&(store, *p)) {
                            w.left |= w.request == request && !has.contains(p);
                        }
                    }
                    for p in writes {
                        let page = (store, p);
                        for r in &*before {
                            let others = r.lists.get(&page).into_iter().flatten();
                            for (other, sees) in others.filter(|(q, _)| **q != request) {
                                let does = if *sees { "sees" } else { "only lists" };
                                told.faults.push(format!(
                                    "record {record} writes page {p} for request {request} while record {} is under way, which {does} it for request {other}",
                                    r.record
                                ));
                            }
                        }
                        let now_of = Writer {
                            request,
                            left: false,
                        };
                        let was = writers.insert(page, now_of);
                        if let Some(was) = was.filter(|w| w.request != request) {
                            told.written_again += 1;
                            told.left_a_window += usize::from(was.left);
                            told.beside_another += usize::from(!before.is_empty());
                        }
                    }
                    // The list ends with the page of the last step.
                    let passed = needs.map_or(0, |needs| pages.len().saturating_sub(needs));
                    for (at, p) in pages.iter().enumerate() {
                        let who = now.lists.entry((store, *p)).or_default();
                        who.insert(request, at >= passed);
                    }
                    k.listed.insert(store, has);
                }
                for q in now.parts.keys().filter(|q| !listed_for.contains(*q)) {
                    told.faults.push(format!(
                        "record {record} does not say the pages of request {q}"
                    ));
                }
            }
            Some("BACK") => {
                let record: u64 = number(words.next(), line)?;
                if under_way.first().map(|r| r.record) != Some(record) {
                    told.faults.push(format!(
                        "record {record} is back, and it is not the oldest that is under way"
                    ));
                }
                under_way.retain(|r| r.record != record);
            }
            Some("ASIDE") => {
                let _last: u64 = number(words.next(), line)?;
                // It comes back with pages of its own.
                let _gone = known.remove(&number(words.next(), line)?);
            }
            _ => {}
        }
    }
    Ok(told)
}
