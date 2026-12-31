//! **Which words of its tables a unit goes by at a step**, and which of them its longest row does.
//! No GPU is named here, so tests/engine_items.rs asks it of contracts made up for it.
use super::ranges::Span;
use super::unit::At;
use super::words::{weighing, OnPoint};
use coral_oracle::views::{reads, view_bytes, view_stretches, Units};
use coral_plan_ir::data::{kind_width, AffineData, ContractData, ViewData};
use coral_plan_analysis::args::linear_at;
use std::collections::{BTreeMap, BTreeSet};

type R<T> = Result<T, String>;

fn to_usize(x: u64) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

/// What `v` reads as index words.
pub fn words_of(v: &ViewData) -> impl Iterator<Item = &AffineData> {
    v.guards
        .iter()
        .chain(v.cells.iter().chain(&v.write_units).map(|c| &c.offset))
}

/// The index words of one buffer.
#[derive(Default)]
pub struct Index {
    /// Whether the unit's live rows go by them ([`Table::live`]).
    pub live: bool,
    /// The place of each.
    pub words: BTreeSet<Span>,
    /// Those of the longest row ([`Table::longest`]).
    pub longest: BTreeSet<Span>,
}

/// **The index words that the launches of `c` read at `at`**, by their buffer. `windows` has the
/// input ports under a sliding window ([`windowed`]): there a row's words are those of the
/// positions in it alone.
///
/// # Errors
/// A view that has no value there.
pub fn index_words(
    at: &At<'_>,
    c: &ContractData,
    windows: &BTreeMap<usize, usize>,
) -> R<BTreeMap<u64, Index>> {
    let frame = &at.d.plans[at.plan].frame;
    let mut found: BTreeMap<u64, Index> = BTreeMap::new();
    let place = |b: u64, from: u64, bytes: u64| -> R<Span> {
        let base = at.args.base.get(to_usize(b)).ok_or("a word of no buffer")?;
        let gpu = base
            .device
            .checked_sub(at.first_row)
            .ok_or("an index word on no GPU")?;
        Ok(Span {
            gpu: to_usize(gpu),
            at: base.offset + from,
            bytes,
        })
    };
    // The ports' cells say which words the live rows go by: a page that no position of the request
    // lies on is no word of a row, though the view's box has it.
    let inputs = c
        .inputs
        .iter()
        .enumerate()
        .map(|(p, x)| (windows.get(&p).copied(), &x.view));
    for (window, v) in inputs.chain(c.outputs.iter().map(|o| (None, &o.view))) {
        let words: Vec<_> = words_of(v).flat_map(|a| &a.words).map(|(_, w)| w).collect();
        if words.is_empty() {
            continue;
        }
        // All of a run are of one item and go by the same words: the pages that a position lies on,
        // and not the position.
        let hold: Vec<usize> = (0..v.bounds.len())
            .filter(|d| *d == 0 || words.iter().any(|w| reads(&w.index, *d)))
            .collect();
        let runs = view_stretches(frame, v, at.args, at.mem, &hold)?;
        // The item is a view's first coordinate, and of the keys and values that an attention reads
        // the position is the second.
        let points = |f: OnPoint<'_, Vec<i64>>| {
            runs.iter()
                .flat_map(|(r, last)| [&r.at.x, &last.x])
                .try_for_each(|x| {
                    let of = |d: usize| x.get(d).copied().unwrap_or(0);
                    f(of(0), of(1), x)
                })
        };
        weighing(&points, window, &mut |longest, x| {
            for w in &words {
                let n = kind_width(&w.kind);
                let i = linear_at(at.args, x, &w.index).and_then(|i| u64::try_from(i).ok());
                let from = i
                    .and_then(|i| i.checked_mul(n))
                    .ok_or("an index word without a place")?;
                let (word, index) = (
                    place(w.buffer.0, from, n)?,
                    found.entry(w.buffer.0).or_default(),
                );
                index.live = true;
                index.words.insert(word);
                if longest {
                    index.longest.insert(word);
                }
            }
            Ok(())
        })?;
    }
    // The events name those of the whole class, so they speak only of a table that no live row goes
    // by.
    for v in c
        .events
        .iter()
        .flat_map(|e| e.reads.iter().chain(&e.writes))
    {
        let width: BTreeMap<u64, u64> = words_of(v)
            .flat_map(|a| &a.words)
            .map(|(_, w)| (w.buffer.0, kind_width(&w.kind)))
            .collect();
        if width.keys().all(|b| found.get(b).is_some_and(|x| x.live)) {
            continue;
        }
        for r in view_bytes(frame, v, at.args, at.mem, Units::Words)? {
            let n = *width.get(&r.buffer.0).ok_or("a word without a width")?;
            let index = found.entry(r.buffer.0).or_default();
            if !index.live {
                for from in (r.start..r.end).step_by(to_usize(n)) {
                    index.words.insert(place(r.buffer.0, from, n)?);
                }
            }
        }
    }
    Ok(found)
}
