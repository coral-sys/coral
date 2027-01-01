//! **A part of the rows that a request has kept, as a contract names it**: DeepSeek-V4's codes, the
//! scales that their groups share, and the numbers that are turned by the row's position. Each is a
//! run of numbers in every position of a pool; the pool, its tables and the positions that a row
//! reads through a window are those of [`super::pool`]. The entries of closed blocks lie in pools
//! of the same form that keep every page, and a row reads the first ones of its request.
//!
//! The mark behind a row's scales is no port: no value goes by it.
use super::pool::{counted_by_had, i32_word, own_rows, reads_run, split, wanted, Ends, Run, Tables};
use super::view::{linear, number, pin_form, seen, sum, sum_form, word, zeros, Not, Seen};
use crate::ir::Element;
use coral_plan_schema::data::{LinearWire, PinWire, PortWire, VarWire, WordKindWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::ProgramArrayWire;

/// The coordinates of a run's view: the item, the member, the number, the request, the page of its
/// list and the place on that page.
pub(super) const RANK: u64 = 6;

/// What the numbers of a run are.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Holds {
    /// FP8 codes without their scales, a byte each.
    Codes,
    /// Powers of two, a byte each.
    Scales,
    /// Numbers of bf16.
    Numbers,
    /// Numbers of f32, as such or as the bits that they are.
    Wide,
}

impl Holds {
    /// What a codec of this name is of.
    pub(super) fn of(codec: &str) -> Option<Self> {
        match codec {
            "coral/fp8-e4m3" => Some(Holds::Codes),
            "coral/ue8m0" => Some(Holds::Scales),
            "coral/bf16" => Some(Holds::Numbers),
            "coral/f32" => Some(Holds::Wide),
            _ => None,
        }
    }

    /// Whether an array of these elements has them.
    fn lie_in(self, array: Element) -> bool {
        match self {
            Holds::Codes | Holds::Scales => array == Element::U8,
            Holds::Numbers => array == Element::U16,
            Holds::Wide => matches!(array, Element::U32 | Element::F32),
        }
    }
}

/// A run of numbers of the positions that a row reads.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct KeptRun {
    /// The pool, `[pages, lines, wide]`.
    pub buffer: BufferIxWire,
    /// What they are.
    pub holds: Holds,
    /// Where they lie in a position.
    pub run: Run,
    /// Which positions a row reads.
    pub by: By,
}

/// Which positions of its request a row reads, and by which tables.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) enum By {
    /// The last ones, through a window.
    Window(Tables, Ends),
    /// The first ones: one for each block that is closed at the row.
    Closed(ClosedBlocks),
    /// The first ones that were there before the step: one for each block that was closed then.
    Before(BlocksBefore),
}

/// The tables by which a row reads the entries that its request had before the step.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct BlocksBefore {
    /// `[requests, M]`: the pages of each request's entries.
    pub pages: BufferIxWire,
    /// `[requests + 1]`: where its rows begin.
    pub starts: BufferIxWire,
    /// `[requests]`: how many positions it has behind the step.
    pub lens: BufferIxWire,
    /// `[requests]`: how many blocks were closed before the step.
    pub before: BufferIxWire,
    /// How many positions a block has.
    pub block: u64,
    /// How many requests are live.
    pub requests: LinearWire,
}

/// The tables by which a row reads the entries of its request's closed blocks.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct ClosedBlocks {
    /// `[requests, M]`: the pages of each request's entries.
    pub pages: BufferIxWire,
    /// `[requests + 1]`: where its rows begin.
    pub starts: BufferIxWire,
    /// `[rows]`: how many blocks are closed at each row.
    pub closed: BufferIxWire,
    /// How many requests are live.
    pub requests: LinearWire,
}

impl KeptRun {
    /// The arrays that a text needs for it, whichever it is. How many blocks are closed a text may
    /// need or not: one that reads what a row has taken does not, and is given no such array.
    pub(super) fn arrays(&self) -> Vec<BufferIxWire> {
        match &self.by {
            By::Window(t, _) => vec![self.buffer, t.pages, t.lens, t.starts],
            By::Closed(c) => vec![self.buffer, c.pages, c.starts],
            By::Before(b) => vec![self.buffer, b.pages, b.starts],
        }
    }

    /// The same, to be named otherwise.
    pub(super) fn arrays_mut(&mut self) -> Vec<&mut BufferIxWire> {
        match &mut self.by {
            By::Window(t, _) => vec![&mut self.buffer, &mut t.pages, &mut t.lens, &mut t.starts],
            By::Closed(c) => vec![&mut self.buffer, &mut c.pages, &mut c.starts],
            By::Before(b) => vec![&mut self.buffer, &mut b.pages, &mut b.starts],
        }
    }

    /// The tables of its members that a program may have or not.
    pub(super) fn words_mut(&mut self) -> Vec<&mut BufferIxWire> {
        match &mut self.by {
            By::Window(..) => vec![],
            By::Closed(c) => vec![&mut c.closed],
            By::Before(b) => vec![&mut b.lens, &mut b.before],
        }
    }
}

/// `port` as a run of the positions that a row reads of the pool `array`. `listed` gives the
/// numbers of a request's row in a table of pages.
pub(super) fn reads(
    port: &PortWire,
    items: &LinearWire,
    (buffer, array): (BufferIxWire, &ProgramArrayWire),
    holds: Holds,
    listed: impl FnOnce(BufferIxWire) -> Result<u64, Not>,
) -> Result<KeptRun, Not> {
    // A pool of one entry a page may have no dimension for them.
    let (wide, lines) = match &array.shape[..] {
        [_, wide] => (*wide, 1),
        [_, lines, wide] => (*wide, *lines),
        _ => return Err("the pool is not [pages, lines, numbers]"),
    };
    if !holds.lie_in(array.element) {
        return Err("the array's elements are of another format");
    }
    let other = "no run of numbers of a position";
    let bytes = array.element.bytes();
    let has = seen(&port.view)?;
    let bound = |d: usize| {
        let n = has.bounds.get(d).and_then(number);
        n.and_then(|n| u64::try_from(n).ok()).filter(|n| *n > 0)
    };
    let (count, positions) = (bound(2).ok_or(other)?, bound(5).ok_or(other)?);
    // The one word of the place is the page's number, and its factor the bytes of a page.
    let page = match &has.offset.words[..] {
        [(page, _)] => u64::try_from(*page).map_err(|_| other)?,
        _ => return Err(other),
    };
    let first = u64::try_from(has.offset.linear.constant).map_err(|_| other)?;
    let whole = wide
        .checked_mul(bytes)
        .and_then(|line| line.checked_mul(lines));
    let position = page / positions;
    // A page of the view is one of the array, and a line has whole positions.
    let fits = whole == Some(page)
        && page % positions == 0
        && position > 0
        && wide
            .checked_mul(bytes)
            .is_some_and(|line| line % position == 0);
    if !fits || has.width != bytes || first % bytes != 0 {
        return Err(other);
    }
    let run = Run {
        positions,
        position,
        first,
        count,
        number: bytes,
    };
    // The entries of closed blocks are counted by one word of the row, and so is what a window has
    // from before the step: there the condition on a member has other words.
    let by_had = counted_by_had(port, &has).is_some();
    let by = match (&port.members.linear.terms[..], &port.members.words[..]) {
        ([], [(1, _)]) if !by_had => first_ones(port, items, run, listed)?,
        _ => {
            let (tables, ends) = reads_run(port, items, run, listed)?;
            if tables.window.is_none() {
                return Err("kept rows that are read without a window");
            }
            By::Window(tables, ends)
        }
    };
    Ok(KeptRun {
        buffer,
        holds,
        run,
        by,
    })
}

const ITEM: VarWire = VarWire::Dim(0);
const MEMBER: VarWire = VarWire::Dim(1);
const ELEMENT: VarWire = VarWire::Dim(2);
const REQUEST: VarWire = VarWire::Dim(3);
const PAGE: VarWire = VarWire::Dim(4);
const PLACE: VarWire = VarWire::Dim(5);

/// The block of a port over the entries from before the step, and the length of a request: entry
/// `j` is there where `lens[r] - starts[r + 1] + starts[r] - block * j - block` is not below 0.
fn before(has: &Seen, starts: BufferIxWire) -> Option<(u64, BufferIxWire)> {
    has.guards.iter().find_map(|g| match &g.linear.terms[..] {
        [(k, MEMBER)] if *k < 0 && g.words.len() == 3 => {
            let mut lens = g.words.iter().filter(|w| w.0 == 1 && w.1.buffer != starts);
            Some((k.unsigned_abs(), lens.next()?.1.buffer))
        }
        _ => None,
    })
}

/// `port` as row `t`'s view of a run of the first `closed[t]` positions of its request in a pool
/// that keeps every page: entry `j` is place `i` of the request's page `p`. Or of the first
/// `before[r]` ones, which the request had before the step.
fn first_ones(
    port: &PortWire,
    items: &LinearWire,
    run: Run,
    listed: impl FnOnce(BufferIxWire) -> Result<u64, Not>,
) -> Result<By, Not> {
    let other = "no view of the entries of a request's closed blocks";
    let signed = |n: u64| i64::try_from(n).map_err(|_| other);
    let end = run.count.checked_mul(run.number);
    if end
        .and_then(|n| n.checked_add(run.first))
        .is_none_or(|end| end > run.position)
    {
        return Err("a run of numbers that is not inside a position");
    }
    let has = seen(&port.view)?;
    let pin = port.pin.as_ref().ok_or(other)?;
    let [(1, closed)] = &port.members.words[..] else {
        return Err(other);
    };
    let [(_, entry)] = &has.offset.words[..] else {
        return Err(other);
    };
    // Row `t` is not before the first row of its request.
    let starts = pin.guards.iter().find_map(|g| match &g.words[..] {
        [(-1, w)] => Some(w.buffer),
        _ => None,
    });
    let (pages, starts, requests) = (entry.buffer, starts.ok_or(other)?, pin.count.clone());
    let (by, there, count) = if closed.index.terms == [(1, REQUEST)] {
        let (block, lens) = before(&has, starts).ok_or(other)?;
        let own = [
            (1, i32_word(lens, 0, REQUEST)),
            (-1, i32_word(starts, 1, REQUEST)),
            (1, i32_word(starts, 0, REQUEST)),
        ];
        let less = -signed(block)?;
        let there = sum(less, &[(less, MEMBER)], &own);
        let blocks = BlocksBefore {
            pages,
            starts,
            lens,
            before: closed.buffer,
            block,
            requests,
        };
        let count = i32_word(blocks.before, 0, REQUEST);
        (By::Before(blocks), there, count)
    } else {
        let count = i32_word(closed.buffer, 0, ITEM);
        let there = sum(-1, &[(-1, MEMBER)], &[(1, count.clone())]);
        let blocks = ClosedBlocks {
            pages,
            starts,
            closed: closed.buffer,
            requests,
        };
        (By::Closed(blocks), there, count)
    };
    let long = signed(listed(pages)?)?;
    let (positions, position) = (signed(run.positions)?, signed(run.position)?);
    let all = positions.checked_mul(long).ok_or(other)?;
    let bounds = vec![
        items.clone(),
        linear(all, &[]),
        linear(signed(run.count)?, &[]),
        pin.count.clone(),
        linear(long, &[]),
        linear(positions, &[]),
    ];
    let own = own_rows(starts, &REQUEST);
    let mut guards = own.to_vec();
    guards.push(there);
    guards.extend(split(MEMBER, positions, PAGE, PLACE));
    let page = word(pages, WordKindWire::I32, 0, &[(long, REQUEST), (1, PAGE)]);
    let place = [(position, PLACE), (signed(run.number)?, ELEMENT)];
    let bytes = position.checked_mul(positions).ok_or(other)?;
    let offset = sum(signed(run.first)?, &place, &[(bytes, page)]);
    let zero = zeros(&port.view);
    let pinned = PinWire {
        guards: own.to_vec(),
        count: pin.count.clone(),
    };
    let same = has == wanted(&port.view, bounds, guards, offset, signed(run.number)?)?
        && pin_form(pin, &zero)? == pin_form(&pinned, &zero)?
        && sum_form(&port.members, &zero)? == sum_form(&sum(0, &[], &[(1, count)]), &zero)?;
    if same {
        Ok(by)
    } else {
        Err(other)
    }
}
