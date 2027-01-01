//! **One unit of a served plan at a real step's setting**: its contract, the calls of the plan's
//! captured graph that are its launches, and which bytes it reads and may write. All of it is
//! worked out from the contract's views, at the step's own numbers and tables; no buffer and no
//! kernel is named here.
use super::own::Ran;
use super::ranges::{asked, both, classes, joined, without, written_first, Asked, Classes, Span};
use super::reading::{from_part, part_reading, points_of, Part};
use super::seen::{self, Blind};
use coral_tester_facts::box_points::Coords;
use coral_oracle::views::{
    never_has_a_member, reads, same_for_every_item, view_bytes, view_runs, view_stretches,
    view_stretches_nested, BufRange, Nested, PointRun, Units,
};
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::data::{
    kind_width, AffineData, ArgData, AssertData, CellData, ContractData, DeploymentData, EventData,
    FrameData, LaunchData, LinearData, OperandData, PinData, PortData, VarData, ViewData, WordData,
};
use coral_plan_ir::ids::BufferIx;
use coral_plan_analysis::args::{affine_at, linear_at, DeviceAddr, RealArgs};
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_plan_analysis::frame_sizes::frame_sizes;
use coral_tester_facts::int_facts::ints_ok;
use coral_spec::model::value::WordKindData;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex, PoisonError};

type R<T> = Result<T, String>;

/// What a whole number is filled with to break the facts about it: -1, or the largest one where it
/// has no sign; a large one, since a fact that bounds it from above holds for -1; and one far below
/// 0, since a sampler's refusals are small numbers below 0 that its fact allows.
pub const BROKEN_BYTES: [u8; 3] = [0xff, 0x7f, 0x80];

/// The byte at address `at` of whole numbers that fall: each is one less than the one before it,
/// whether it has four bytes or eight. A fact that a table never falls holds where all its numbers
/// are alike, as behind each of [`BROKEN_BYTES`].
#[must_use]
pub fn falling(at: u64) -> u8 {
    let word = 0x4000_0000 - at / 4 % 0x10_0000;
    word.to_le_bytes()[(at % 4) as usize]
}

/// The buffers whose words fact `f` reads.
pub fn read_by(f: &AssertData) -> BTreeSet<u64> {
    let mut of = BTreeSet::new();
    words_in_fact(f, &mut of);
    of
}

/// The entry facts of `c` that speak of buffers which its launches are given, by event and place,
/// but for those that say what a buffer holds.
pub fn facts_given(c: &ContractData) -> impl Iterator<Item = ((usize, usize), &AssertData)> {
    let args = c
        .events
        .iter()
        .flat_map(|e| &e.launches)
        .flat_map(|l| &l.args);
    let given: BTreeSet<u64> = args
        .filter_map(|a| {
            if let ArgData::Ptr { buffer, .. } = a {
                Some(buffer.0)
            } else {
                None
            }
        })
        .collect();
    let events = c.events.iter().enumerate();
    let facts =
        events.flat_map(|(e, x)| x.int_pre.iter().enumerate().map(move |(k, f)| ((e, k), f)));
    let facts = facts.filter(|(_, f)| !matches!(f, AssertData::Stores { .. }));
    facts.filter(move |(_, f)| read_by(f).is_subset(&given))
}

/// What a fact over words that earlier units made is told with where it does not hold
/// ([`Unit::ask`]).
pub const BREAKS: &str = "over made words";

fn to_usize(x: u64) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

/// Numbers that say all of a linear form: each term's factor, what it multiplies, and that one's
/// number.
fn numbers(a: &LinearData) -> Vec<i128> {
    let term = |(by, var): &(i64, VarData)| {
        let (kind, n) = match var {
            VarData::Dim(n) => (0, *n),
            VarData::Param(p) => (1, p.0),
            VarData::ItemDiv(n) => (2, *n),
            VarData::ItemMod(n) => (3, *n),
        };
        [(*by).into(), kind, n.into()]
    };
    let strides = a
        .stride_terms
        .iter()
        .flat_map(|(d, n)| [(*d).into(), (*n).into()]);
    let head = [a.constant.into(), a.terms.len() as i128];
    head.into_iter()
        .chain(a.terms.iter().flat_map(term))
        .chain(strides)
        .collect()
}

/// All that the bytes of a view without an index word hang on, as lists of numbers.
type Hangs = Vec<Vec<i128>>;

/// The cells of the items that were walked, as [`At::cells`] has them, and the items that were not.
pub type SomeCells = (Vec<(i64, usize, Span)>, Vec<Nested>);

/// Bytes of a view: which of the view's buffers, in the order of its cells, and from where to where
/// in it.
type Piece = (usize, u64, u64);

/// The bytes that [`At::lying`] has worked out in this process, by all that they hang on.
static KNOWN: Mutex<BTreeMap<Hangs, Arc<Vec<Piece>>>> = Mutex::new(BTreeMap::new());

/// Bytes that a walk read: of which of the view's buffers, from where on, and what stood there.
type Read = Vec<(usize, u64, Vec<u8>)>;

/// Words that something was worked out from: the buffer, from where on, and what stood there.
pub type After = Vec<(u64, u64, Vec<u8>)>;

/// What a view with index words hangs on beside those, the words that its walk read, and the bytes
/// that it found.
type ByWords = Arc<(Hangs, Read, Arc<Vec<Piece>>)>;

/// The same of a view with index words: the last [`TABLES`] of them that were used, the newest at
/// the end. **One stands for every step in which each word that its walk read is what it was**: the
/// walk goes by those and by no other, so it would find the same. All layers go by the same tables,
/// and the neighbours' check asks of a table thousands of times with other words in it, nearly all
/// of which no row reads. How long each table is stands in the first part, so none of these answers
/// for a shorter one.
static BY_WORDS: Mutex<VecDeque<ByWords>> = Mutex::new(VecDeque::new());
const TABLES: usize = 32;
/// The points of a view that are gone through to say which words its cells go by.
const MANY: i128 = 1 << 22;
/// The most bytes of read words that are kept with one of them.
const KEPT: usize = 1 << 24;

std::thread_local! {
    /// How many views [`At::lying`] walked in this thread, and found nowhere.
    pub static WALKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Facts by event and place that hold over some words, and the bytes that are others now. `None`
/// where nothing is known of them.
pub type Held<'h> = Option<(&'h BTreeSet<(usize, usize)>, &'h [Span])>;

/// **Whether the fact `f`, which held, still holds where the uploads are others in `over` alone.**
/// One that reads none of those bytes does. A bound says something of the words at each point of a
/// box by itself, so it can only break at a point that reads one of them: it is asked over the
/// parts of its box that have these. `None` for another fact that reads one, and where the parts
/// have no fewer points than the box or cannot be said.
pub fn still_holds(at: &At<'_>, f: &AssertData, over: &[Span]) -> Option<bool> {
    let mut parts = BTreeSet::new();
    for (bounds, words) in seen::boxes(f) {
        parts.extend(at.parts_reading(bounds, words, over)?);
    }
    if parts.is_empty() {
        return (!matches!(f, AssertData::Stores { .. })).then_some(true);
    }
    let AssertData::AllHold {
        rank,
        bounds,
        guards,
        conclusion,
    } = f
    else {
        return None;
    };
    if parts.iter().map(|p| points_of(p)).sum::<i128>() >= at.points_in(bounds)? {
        return None;
    }
    let parts: BTreeSet<Part> = parts
        .into_iter()
        .flat_map(|part| ends(part, guards, conclusion))
        .collect();
    for part in parts {
        let moved = |a: &AffineData| from_part(at.args, a, &part);
        let f = AssertData::AllHold {
            rank: *rank,
            bounds: lengths(&part),
            guards: guards.iter().map(moved).collect::<Option<_>>()?,
            conclusion: moved(conclusion)?,
        };
        if ints_ok(std::slice::from_ref(&f), at.mem, at.args).is_err() {
            return Some(false);
        }
    }
    Some(true)
}

/// **`part` with the first and the last value alone of each coordinate that moves the number of
/// `conclusion` and nothing else**: neither a guard nor the place of a word reads it. Between the
/// two the number is between theirs, so a bound that holds at both holds at all. The rows of a page
/// are such: a page's number is read at each of them, 128 times.
fn ends(part: Part, guards: &[AffineData], conclusion: &AffineData) -> Vec<Part> {
    let on_a_line = |d: usize| {
        let places = |a: &AffineData| a.words.iter().any(|w| reads(&w.1.index, d));
        let other = |v: &VarData| !matches!(v, VarData::Dim(_) | VarData::Param(_));
        !guards.iter().any(|g| reads(&g.linear, d) || places(g))
            && !places(conclusion)
            && conclusion.linear.stride_terms.is_empty()
            && !conclusion.linear.terms.iter().any(|t| other(&t.1))
    };
    let lines: Vec<usize> = (0..part.len())
        .filter(|d| part[*d].1 - part[*d].0 > 2 && on_a_line(*d))
        .collect();
    lines.into_iter().fold(vec![part], |all, d| {
        let two = |x: Part| {
            let (from, to) = x[d];
            [(from, from + 1), (to - 1, to)].map(|one| {
                let mut x = x.clone();
                x[d] = one;
                x
            })
        };
        all.into_iter().flat_map(two).collect()
    })
}

/// The lengths of `part`, as the bounds of a box.
fn lengths(part: &[(i64, i64)]) -> Vec<LinearData> {
    let length = |(from, to): &(i64, i64)| LinearData {
        constant: to - from,
        terms: vec![],
        stride_terms: vec![],
    };
    part.iter().map(length).collect()
}

/// **Whether the view `v`, whose bytes lay in their buffers, still has them there where the uploads
/// are others in `over` alone**: a cell goes elsewhere only at a point that reads one of those
/// bytes, so the parts of its box that have these are walked. A view of a server's kept rows names
/// each position of each request slot, 17 million. `None` where the parts have no fewer points than
/// the box or cannot be said.
pub fn still_lies(at: &At<'_>, v: &ViewData, over: &[Span]) -> Option<bool> {
    let cells = || v.cells.iter().chain(&v.write_units);
    let forms = v.guards.iter().chain(cells().map(|c| &c.offset));
    let words = forms.flat_map(|a| &a.words).map(|w| &w.1);
    let parts = at.parts_reading(&v.bounds, words, over)?;
    if parts.iter().map(|p| points_of(p)).sum::<i128>() >= at.points_in(&v.bounds)?.max(1) {
        return None;
    }
    for part in parts {
        let moved = |a: &AffineData| from_part(at.args, a, &part);
        let cells = |of: &[CellData]| -> Option<Vec<CellData>> {
            let one = |c: &CellData| {
                Some(CellData {
                    offset: moved(&c.offset)?,
                    ..c.clone()
                })
            };
            of.iter().map(one).collect()
        };
        let lane = moved(&AffineData {
            linear: v.lane.clone(),
            words: vec![],
        })?;
        let v = ViewData {
            bounds: lengths(&part),
            guards: v.guards.iter().map(moved).collect::<Option<_>>()?,
            cells: cells(&v.cells)?,
            write_units: cells(&v.write_units)?,
            lane: lane.linear,
            ..v.clone()
        };
        if at.runs(&v, false).is_err() {
            return Some(false);
        }
    }
    Some(true)
}

/// The word `w` as a cell of its table. `None` where its place in bytes cannot be said.
fn cell_of(w: &WordData) -> Option<CellData> {
    let width = kind_width(&w.kind);
    let by = i64::try_from(width).ok()?;
    let terms = w
        .index
        .terms
        .iter()
        .map(|(k, v)| Some((k.checked_mul(by)?, v.clone())))
        .collect::<Option<_>>()?;
    let linear = LinearData {
        constant: w.index.constant.checked_mul(by)?,
        terms,
        stride_terms: vec![],
    };
    let offset = AffineData {
        linear,
        words: vec![],
    };
    w.index.stride_terms.is_empty().then_some(CellData {
        buffer: w.buffer,
        offset,
        width,
    })
}

fn bytes_in(read: &Read) -> usize {
    read.iter().map(|x| x.2.len()).sum()
}

/// The numbers and tables that a unit is evaluated at.
pub struct At<'a> {
    pub d: &'a Arc<DeploymentData>,
    pub plan: usize,
    /// The frame's parameters, and each buffer's first byte with its device's row.
    pub args: &'a RealArgs,
    /// The step's uploads.
    pub mem: &'a ByteMemory,
    /// Where each upload lies: a table is given whole.
    pub uploads: &'a [Span],
    /// Each table by itself: `uploads` joins those that lie side by side.
    pub members: &'a [Span],
    /// Each buffer of the step's storage, whole.
    pub storage: &'a [Span],
    /// The row of the first GPU in the device table.
    pub first_row: u64,
}

impl At<'_> {
    /// How many points the box with `bounds` has.
    fn points_in(&self, bounds: &[LinearData]) -> Option<i128> {
        let sizes = bounds.iter().map(|b| linear_at(self.args, &[], b));
        sizes.map(|n| n.map(i128::from)).product()
    }

    /// The parts of the box with `bounds` at which one of `words` reads a byte of `over`.
    fn parts_reading<'w>(
        &self,
        bounds: &[LinearData],
        words: impl IntoIterator<Item = &'w WordData>,
        over: &[Span],
    ) -> Option<BTreeSet<Part>> {
        let sizes = bounds.iter().map(|b| linear_at(self.args, &[], b));
        let sizes = sizes.collect::<Option<Vec<i64>>>()?;
        let mut parts = BTreeSet::new();
        for w in words {
            for x in over {
                let place = DeviceAddr {
                    device: self.first_row + x.gpu as u64,
                    offset: x.at,
                };
                parts.extend(part_reading(self.args, &sizes, w, (place, x.bytes))?);
            }
        }
        Some(parts)
    }

    fn frame(&self) -> &FrameData {
        &self.d.plans[self.plan].frame
    }

    /// `r` as an address on its GPU.
    fn span(&self, r: &BufRange) -> R<Span> {
        let base = self
            .args
            .base
            .get(to_usize(r.buffer.0))
            .ok_or_else(|| format!("no buffer {}", r.buffer.0))?;
        let gpu = base
            .device
            .checked_sub(self.first_row)
            .filter(|_| base.offset > 0);
        let gpu = gpu.ok_or_else(|| format!("buffer {} lies on no GPU", r.buffer.0))?;
        Ok(Span {
            gpu: to_usize(gpu),
            at: base.offset + r.start,
            bytes: r.end - r.start,
        })
    }

    /// The bytes of view `v`, each run by its buffer and by its address. With `shared` those of
    /// item 0, which are every item's.
    ///
    /// # Errors
    /// The view's.
    pub fn runs(&self, v: &ViewData, shared: bool) -> R<Vec<(BufRange, Span)>> {
        let found = if shared {
            let runs = view_runs(self.frame(), v, self.args, self.mem, true)?;
            runs.into_iter().flat_map(|r| r.cells).collect()
        } else {
            view_bytes(self.frame(), v, self.args, self.mem, Units::Cells)?
        };
        found.into_iter().map(|r| Ok((r, self.span(&r)?))).collect()
    }

    /// **The cells of view `v`, item by item**, a run of them at a time and in the order of its
    /// points: the item, the cell's place in its element (a code, or its scale), and the bytes. Two
    /// items may share bytes, as two requests share a page. A row that goes on from the one before
    /// has none in the view of a state.
    ///
    /// # Errors
    /// The view's.
    pub fn cells(&self, v: &ViewData) -> R<Vec<(i64, usize, Span)>> {
        self.each_cell(view_stretches(self.frame(), v, self.args, self.mem, &[0])?)
    }

    fn each_cell(&self, runs: Vec<(PointRun, Coords)>) -> R<Vec<(i64, usize, Span)>> {
        let mut out = vec![];
        for (r, _) in runs {
            let item = *r.at.x.first().ok_or("a view without an item")?;
            for (k, c) in r.cells.iter().enumerate() {
                out.push((item, k, self.span(c)?));
            }
        }
        Ok(out)
    }

    /// [`At::cells`], and the items that are not among them, since what they read is what another
    /// one reads first.
    ///
    /// # Errors
    /// The view's.
    pub fn cells_nested(&self, v: &ViewData) -> R<SomeCells> {
        let (found, nested) = view_stretches_nested(self.frame(), v, self.args, self.mem, &[0])?;
        Ok((self.each_cell(found)?, nested))
    }

    /// Buffer `b`'s first byte, if one of `xs` holds it.
    fn start(&self, b: u64, xs: &[Span]) -> Option<Span> {
        let base = self.args.base.get(to_usize(b))?;
        let gpu = to_usize(base.device.checked_sub(self.first_row)?);
        xs.iter()
            .any(|s| s.gpu == gpu && s.at <= base.offset && base.offset < s.end())
            .then_some(Span {
                gpu,
                at: base.offset,
                bytes: 1,
            })
    }

    /// **Buffer `b` by itself, whole**, at the size that the plan's frame gives it. Two that lie
    /// side by side are not joined: a check may have moved one of them. `None` for one on no GPU.
    pub fn whole(&self, b: u64) -> Option<Span> {
        let base = self.args.base.get(to_usize(b))?;
        let gpu = to_usize(base.device.checked_sub(self.first_row)?);
        let sizes = frame_sizes(self.frame(), &self.args.ints).ok()?;
        let (from, end) = *sizes.spans.get(to_usize(b))?;
        Some(Span {
            gpu,
            at: base.offset,
            bytes: u64::try_from(end - from).ok()?,
        })
    }

    /// Whether every word of `f` lies in a buffer that begins in one of `xs`.
    pub fn words_lie(&self, f: &AssertData, xs: &[Span]) -> bool {
        let mut words = BTreeSet::new();
        words_in_fact(f, &mut words);
        words.into_iter().all(|b| self.start(b, xs).is_some())
    }

    /// The index words of the guards of `v`, each by itself, for every point of its box: one that
    /// shuts a row out is read too.
    ///
    /// # Errors
    /// The view's.
    pub fn guard_words(&self, v: &ViewData) -> R<Vec<Span>> {
        let words = v
            .guards
            .iter()
            .flat_map(|a| &a.words)
            .map(|(_, w)| (w.buffer.0, kind_width(&w.kind)));
        let width: BTreeMap<u64, u64> = words.collect();
        let guards = ViewData {
            cells: vec![],
            write_units: vec![],
            ..v.clone()
        };
        let mut out = vec![];
        for r in view_bytes(self.frame(), &guards, self.args, self.mem, Units::Words)? {
            let (n, all) = (
                *width.get(&r.buffer.0).ok_or("a word without a width")?,
                self.span(&r)?,
            );
            out.extend((all.at..all.end()).step_by(to_usize(n)).map(|at| Span {
                gpu: all.gpu,
                at,
                bytes: n,
            }));
        }
        Ok(out)
    }

    /// **The bytes of view `v`, joined, worked out once in the process.** What is kept is found by
    /// the view's shape, not by where its buffers lie, and for a view with index words also by what
    /// stands in its tables. So a weight, which has one shape in every layer and lies in one place
    /// in every step of every plan, is walked once. A layer of experts in FP8 has a scale for each
    /// block of its numbers, so its view has millions of pieces, and a step of 40 layers took
    /// minutes before its first unit ran. With `item_0` only item 0's points, which are every
    /// item's where the view is the same for each.
    ///
    /// # Errors
    /// The view's.
    pub fn lying(&self, v: &ViewData, units: Units, item_0: bool) -> R<Vec<Span>> {
        // The walk refuses it too, but what stands in memory was found for a view whose rank is
        // right.
        if v.rank != v.bounds.len() as u64 {
            return Err(format!(
                "a view of rank {} has {} bounds",
                v.rank,
                v.bounds.len()
            ));
        }
        let mut one = v.clone();
        for (d, b) in one.bounds.iter_mut().enumerate() {
            let n = linear_at(self.args, &[], b).ok_or("a bound without a value")?;
            let n = if item_0 && d == 0 { n.min(1) } else { n };
            *b = LinearData {
                constant: n,
                terms: vec![],
                stride_terms: vec![],
            };
        }
        let found = || view_bytes(self.frame(), &one, self.args, self.mem, units);
        // The cells and the write units both: which way the walk goes, and so what it refuses,
        // hangs on those that are not asked too.
        let cells = || one.cells.iter().chain(&one.write_units);
        let mut buffers: Vec<u64> = vec![];
        // The index words' own too: they are bytes of the view where these are asked.
        let words = one
            .guards
            .iter()
            .chain(cells().map(|c| &c.offset))
            .flat_map(|a| &a.words)
            .map(|w| w.1.buffer.0);
        let named = cells().map(|c| c.buffer.0).chain(words);
        named.for_each(|b| buffers.extend((!buffers.contains(&b)).then_some(b)));
        let place = |b: u64| {
            buffers
                .iter()
                .position(|x| *x == b)
                .ok_or("bytes of a buffer that the view does not name")
        };
        // The key is all that the walk is given: how long each buffer is, which bytes are asked,
        // how many cells, write units and guards there are, of each cell its buffer and its width,
        // every form, and the step's numbers where a form reads one. A view's format says nothing
        // of its bytes.
        let sizes = frame_sizes(self.frame(), &self.args.ints)
            .map_err(|e| format!("the frame has no sizes: {e:?}"))?;
        let long = |b: &u64| {
            sizes
                .spans
                .get(to_usize(*b))
                .map(|(from, end)| (end - from).into())
        };
        let mut key: Hangs = vec![buffers
            .iter()
            .map(long)
            .collect::<Option<_>>()
            .ok_or("a buffer without a size")?];
        let asked = match units {
            Units::Cells => 0,
            Units::WriteUnits => 1,
            Units::Words => 2,
        };
        key.push(vec![
            asked,
            one.cells.len() as i128,
            one.write_units.len() as i128,
            one.guards.len() as i128,
        ]);
        for c in cells() {
            key.push(vec![place(c.buffer.0)? as i128, c.width.into()]);
        }
        let all = || one.guards.iter().chain(cells().map(|c| &c.offset));
        let words = || all().flat_map(|a| &a.words);
        let forms = || {
            all()
                .map(|a| &a.linear)
                .chain([&one.lane])
                .chain(words().map(|w| &w.1.index))
        };
        key.extend(one.bounds.iter().chain(forms()).map(numbers));
        let of_the_step = |a: &LinearData| {
            !a.stride_terms.is_empty() || a.terms.iter().any(|t| matches!(t.1, VarData::Param(_)))
        };
        if forms().any(of_the_step) {
            key.push(self.args.ints.iter().map(|n| (*n).into()).collect());
        }
        // Of each form how many words it has; of each word its factor, its buffer and its width,
        // with the sign.
        let mut tables: Vec<u64> = vec![];
        words()
            .map(|w| w.1.buffer.0)
            .for_each(|b| tables.extend((!tables.contains(&b)).then_some(b)));
        key.push(all().map(|a| a.words.len() as i128).collect());
        for (by, w) in words() {
            // By its place among all of the view's buffers: two tables may hold the same words, and
            // each is bytes of its own.
            let signed = matches!(w.kind, WordKindData::I32 | WordKindData::I64);
            key.push(vec![
                (*by).into(),
                place(w.buffer.0)? as i128,
                kind_width(&w.kind).into(),
                signed.into(),
            ]);
        }
        let walked = || -> R<Arc<Vec<Piece>>> {
            WALKED.set(WALKED.get() + 1);
            Ok(Arc::new(
                found()?
                    .iter()
                    .map(|r| Ok((place(r.buffer.0)?, r.start, r.end)))
                    .collect::<R<Vec<Piece>>>()?,
            ))
        };
        let pieces = if tables.is_empty() {
            let known = KNOWN
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(&key)
                .cloned();
            match known {
                Some(pieces) => pieces,
                None => {
                    let new = walked()?;
                    KNOWN
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .insert(key, Arc::clone(&new));
                    new
                }
            }
        } else {
            // The lock is given back before anything is compared or walked: the list is taken once
            // more for what the walk finds.
            let known: Vec<ByWords> = {
                let known = BY_WORDS.lock().unwrap_or_else(PoisonError::into_inner);
                known.iter().rev().filter(|x| x.0 == key).cloned().collect()
            };
            match known.iter().find(|x| {
                x.1.iter()
                    .all(|(b, from, bytes)| self.stands(buffers[*b], *from, bytes))
            }) {
                Some(found) => {
                    // The last one used is the last to go: tries that find nothing here do not push
                    // it out.
                    let mut known = BY_WORDS.lock().unwrap_or_else(PoisonError::into_inner);
                    if let Some(old) = known
                        .iter()
                        .position(|x| Arc::ptr_eq(x, found))
                        .and_then(|k| known.remove(k))
                    {
                        known.push_back(old);
                    }
                    Arc::clone(&found.2)
                }
                None => {
                    let new = walked()?;
                    // Where nobody can say what the walk read it is made again the next time.
                    let Some(read) = self
                        .read_by(&one, units, &place)
                        .filter(|r| bytes_in(r) <= KEPT)
                    else {
                        return self.placed(&new, &buffers);
                    };
                    let mut known = BY_WORDS.lock().unwrap_or_else(PoisonError::into_inner);
                    if known.len() >= TABLES {
                        known.pop_front();
                    }
                    known.push_back(Arc::new((key, read, Arc::clone(&new))));
                    new
                }
            }
        };
        self.placed(&pieces, &buffers)
    }

    /// `pieces` by their addresses, each of the buffer that stands at its number in `buffers`.
    fn placed(&self, pieces: &[Piece], buffers: &[u64]) -> R<Vec<Span>> {
        let there = |&(b, start, end): &Piece| {
            self.span(&BufRange {
                buffer: BufferIx(buffers[b]),
                start,
                end,
            })
        };
        Ok(joined(pieces.iter().map(there).collect::<R<_>>()?))
    }

    /// **The words that a walk of `v` reads, and what stands there**, or more of them: the guards'
    /// words of its whole box, for those say which points there are; and of the cells and the write
    /// units each word at the points where all guards hold, for it is read at no other. These are
    /// cells of a view of their own under the same guards. `None` where one has no known number, or
    /// cannot be said.
    fn read_by(
        &self,
        v: &ViewData,
        units: Units,
        place: &dyn Fn(u64) -> Result<usize, &'static str>,
    ) -> Option<Read> {
        let known = |r: &BufRange| {
            Some((
                place(r.buffer.0).ok()?,
                r.start,
                self.bytes_at(r.buffer.0, r.start, r.end)?,
            ))
        };
        self.words_walked(v, units)?.iter().map(known).collect()
    }

    /// How many points the box of `v` has over the coordinates that a guard or a cell's word reads.
    fn points_that_matter(&self, v: &ViewData) -> Option<i128> {
        let words = || {
            v.cells
                .iter()
                .chain(&v.write_units)
                .flat_map(|c| &c.offset.words)
        };
        let read = |d: usize| {
            v.guards.iter().any(|g| reads(&g.linear, d)) || words().any(|w| reads(&w.1.index, d))
        };
        let of = |(d, b): (usize, &LinearData)| {
            let n = linear_at(self.args, &[], b)?;
            Some(if read(d) { i128::from(n) } else { 1 })
        };
        let all: Vec<i128> = v.bounds.iter().enumerate().map(of).collect::<Option<_>>()?;
        Some(all.into_iter().fold(1, i128::saturating_mul))
    }

    /// Where those words stand.
    fn words_walked(&self, v: &ViewData, units: Units) -> Option<Vec<BufRange>> {
        // Which words a view has says nothing of what stands there.
        if units == Units::Words {
            return Some(vec![]);
        }
        let of = |v: &ViewData, units| view_bytes(self.frame(), v, self.args, self.mem, units).ok();
        let mut all = of(
            &ViewData {
                cells: vec![],
                write_units: vec![],
                ..v.clone()
            },
            Units::Words,
        )?;
        let words = || {
            v.cells
                .iter()
                .chain(&v.write_units)
                .flat_map(|c| &c.offset.words)
        };
        // Which points there are hangs on no word, and they are many: then the words of the cells
        // are told for the whole box, each over the coordinates that its place hangs on. That is
        // all that the points go by, or more. A view of DeepSeek-V4's kept rows names each position
        // of each request slot: 17 million points, that go by the 131,072 words of the page table.
        if v.guards.iter().all(|g| g.words.is_empty()) && self.points_that_matter(v)? > MANY {
            all.extend(of(v, Units::Words)?);
            return Some(all);
        }
        let cells: Option<Vec<CellData>> = words().map(|w| cell_of(&w.1)).collect();
        all.extend(match cells {
            Some(cells) if cells.is_empty() => vec![],
            Some(cells) => of(
                &ViewData {
                    cells,
                    write_units: vec![],
                    ..v.clone()
                },
                Units::Cells,
            )?,
            // A place that cannot be said in bytes: then all words of the box.
            None => of(v, Units::Words)?,
        });
        Some(all)
    }

    /// **Every word that the `items` items of `c` are worked out from** (`items_of` in `items.rs`),
    /// and what stands there, or more of them: those that a walk of each port and each output
    /// reads, and those of the pins, of what is live, of whether an item goes on from the one
    /// before it and of how many members an extended operand has, at each point that a pin is held
    /// against. So while these are what they are ([`At::stand`]) the items are what they are.
    /// `None` where one has no known number here, or cannot be said: then they are worked out each
    /// time.
    pub fn after_items(&self, c: &ContractData, items: i64) -> Option<After> {
        let mut all = BTreeSet::new();
        let mut take =
            |found: Vec<BufRange>| all.extend(found.iter().map(|r| (r.buffer.0, r.start, r.end)));
        let inputs = c
            .inputs
            .iter()
            .filter(|p| !never_has_a_member(p))
            .map(|p| &p.view);
        for v in inputs.chain(c.outputs.iter().map(|o| &o.view)) {
            take(self.words_walked(v, Units::Cells)?);
        }
        let live = c
            .outputs
            .iter()
            .map(|o| (o.pin.as_ref(), o.live.iter().collect::<Vec<_>>()));
        let goes_on = c.body.iter().flat_map(|n| &n.args).filter_map(|a| match a {
            OperandData::Carry { init, cont, .. } => Some((
                c.inputs.get(to_usize(*init)).and_then(|p| p.pin.as_ref()),
                vec![cont],
            )),
            OperandData::Extended {
                init, count, own, ..
            } => Some((
                c.inputs.get(to_usize(*init)).and_then(|p| p.pin.as_ref()),
                vec![count, &own.last],
            )),
            _ => None,
        });
        let number = |n| LinearData {
            constant: n,
            terms: vec![],
            stride_terms: vec![],
        };
        for (pin, forms) in live.chain(goes_on) {
            // The points of `point_of`: the item, and the pinned coordinate after two others.
            let bounds = match pin {
                Some(pin) => vec![number(items), number(1), number(1), pin.count.clone()],
                None => vec![number(items)],
            };
            let guards = pin
                .into_iter()
                .flat_map(|p| &p.guards)
                .chain(forms)
                .cloned()
                .collect();
            let rank = bounds.len() as u64;
            let v = ViewData {
                rank,
                bounds,
                guards,
                cells: vec![],
                write_units: vec![],
                codec: 0,
                lane: number(0),
            };
            take(view_bytes(self.frame(), &v, self.args, self.mem, Units::Words).ok()?);
        }
        all.into_iter()
            .map(|(b, from, end)| Some((b, from, self.bytes_at(b, from, end)?)))
            .collect()
    }

    /// Whether each of these words is here what it was there.
    pub fn stand(&self, after: &After) -> bool {
        after
            .iter()
            .all(|(b, from, bytes)| self.stands(*b, *from, bytes))
    }

    /// The address of buffer `b`'s byte `from`.
    fn address(&self, b: u64, from: u64) -> Option<DeviceAddr> {
        let base = self.args.base.get(to_usize(b))?;
        Some(DeviceAddr {
            device: base.device,
            offset: base.offset + from,
        })
    }

    /// Bytes `from` to `end` of buffer `b`, where all are known. Eight at a time: each look into
    /// the memory goes through all pieces of the step's uploads, and a text of 131,056 tokens has
    /// 32 KB of page numbers.
    fn bytes_at(&self, b: u64, from: u64, end: u64) -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity(to_usize(end.saturating_sub(from)));
        while from + (out.len() as u64) < end {
            let k = from + out.len() as u64;
            let at = self.address(b, k)?;
            let eight = (end - k >= 8).then(|| self.mem.word(at, WordKindData::I64));
            match eight.flatten() {
                Some(eight) => out.extend(eight.to_le_bytes()),
                None => out.push(self.mem.byte(at)?),
            }
        }
        Some(out)
    }

    /// Whether `bytes` stand in buffer `b` from `from` on.
    pub fn stands(&self, b: u64, from: u64, bytes: &[u8]) -> bool {
        (from..)
            .step_by(4)
            .zip(bytes.chunks(4))
            .all(|(at, was)| match <[u8; 4]>::try_from(was) {
                Ok(was) => {
                    let word = self
                        .address(b, at)
                        .and_then(|at| self.mem.word(at, WordKindData::U32));
                    word == Some(u32::from_le_bytes(was).into())
                }
                Err(_) => self.bytes_at(b, at, at + was.len() as u64).as_deref() == Some(was),
            })
    }

    /// The bytes of all of `views`, their cells or their write units, joined.
    ///
    /// # Errors
    /// A view's.
    pub fn views<'v>(
        &self,
        views: impl Iterator<Item = &'v ViewData>,
        units: Units,
    ) -> R<Vec<Span>> {
        let mut out = vec![];
        for v in views {
            out.extend(self.lying(v, units, false)?);
        }
        Ok(joined(out))
    }
}

/// **The launches of `c` that the plan's graph on the GPU of row `row` has as calls**, in their
/// order, each with its event. A copy to or from another device is none, nor is the host's own
/// read.
pub fn calls_on(c: &ContractData, row: u64) -> Vec<(usize, &LaunchData)> {
    let all = c
        .events
        .iter()
        .enumerate()
        .flat_map(|(e, x)| x.launches.iter().map(move |l| (e, l)));
    all.filter(|(_, l)| {
        l.device == row && l.peer.is_none() && !(l.grid.is_empty() && l.args.is_empty())
    })
    .collect()
}

/// **Whether launch `l` of `event` works in place**: it is given one pointer and no other, and
/// writes there. Wherever that points, it reads and writes the same rows, so with it moved no
/// result hangs on another row's numbers. Beside a second pointer that is not so: a sum along a
/// request, whose first rows a table tells, would run into the next request's rows.
pub fn works_in_place(event: &EventData, l: &LaunchData) -> bool {
    let mut to = l.args.iter().filter_map(|a| {
        if let ArgData::Ptr { buffer, .. } = a {
            Some(buffer)
        } else {
            None
        }
    });
    let (Some(first), None) = (to.next(), to.next()) else {
        return false;
    };
    event
        .writes
        .iter()
        .flat_map(|v| &v.cells)
        .any(|c| c.buffer == *first)
}

/// In what [`Unit::of`] says where an entry fact breaks under the words that stand there, and
/// nowhere else.
pub const DOES_NOT_HOLD: &str = "does not hold here";

/// Why a contract cannot be asked: no question here knows which other items an item of such an
/// operand takes values from.
pub const EXTENDED: &str =
    "an operand that takes a port's members and after them values of this launch's own items";

/// What [`in_turn`] has done: some launches, on each GPU with their numbers in the unit, or the
/// facts of an event asked.
#[derive(Debug, PartialEq, Eq)]
pub enum Turn<T> {
    Launch(Vec<Vec<(usize, T)>>),
    Ask(usize),
}

/// **Has the launches `left` made in their order, and before each event of `events` its facts
/// asked**, once all launches of the events before it are made: `turn` does either. The first that
/// stops ends it, and nothing after that is launched. `of`: by GPU, the event of each launch, by
/// its number in the unit.
///
/// # Errors
/// Those of `turn`.
pub fn in_turn<T>(
    events: &BTreeSet<usize>,
    mut left: Vec<Vec<(usize, T)>>,
    of: &[Vec<usize>],
    turn: &mut dyn FnMut(Turn<T>) -> R<Ran>,
) -> R<Ran> {
    for event in events {
        let before = |(calls, of): (&mut Vec<(usize, T)>, &Vec<usize>)| {
            let n = calls
                .iter()
                .take_while(|c| of.get(c.0).is_some_and(|e| e < event))
                .count();
            calls.drain(..n).collect()
        };
        let now = left.iter_mut().zip(of).map(before).collect();
        for one in [Turn::Launch(now), Turn::Ask(*event)] {
            let ran = turn(one)?;
            if ran != Ran::Whole {
                return Ok(ran);
            }
        }
    }
    turn(Turn::Launch(left))
}

/// The buffers whose words `a` reads.
fn words_of(a: &AffineData, out: &mut BTreeSet<u64>) {
    out.extend(a.words.iter().map(|w| w.1.buffer.0));
}

fn words_in_view(v: &ViewData, out: &mut BTreeSet<u64>) {
    v.guards
        .iter()
        .chain(v.cells.iter().chain(&v.write_units).map(|c| &c.offset))
        .for_each(|a| words_of(a, out));
}

/// The affine forms of a fact, but of one over a value of the graph.
fn fact_affines(f: &AssertData) -> Vec<&AffineData> {
    match f {
        AssertData::Stores { .. } => vec![],
        AssertData::AllHold {
            guards,
            conclusion: a,
            ..
        }
        | AssertData::Distinct {
            guards, value: a, ..
        } => guards.iter().chain([a]).collect(),
        AssertData::Apart { left, right } => left
            .guards
            .iter()
            .chain([&left.value])
            .chain(&right.guards)
            .chain([&right.value])
            .collect(),
    }
}

/// The buffers whose words the fact `f` is about.
pub fn words_in_fact(f: &AssertData, out: &mut BTreeSet<u64>) {
    match f {
        AssertData::Stores { view, .. } => words_in_view(view, out),
        AssertData::AllHold {
            guards, conclusion, ..
        } => {
            guards
                .iter()
                .chain([conclusion])
                .for_each(|a| words_of(a, out));
        }
        AssertData::Distinct { guards, value, .. } => {
            guards.iter().chain([value]).for_each(|a| words_of(a, out))
        }
        AssertData::Apart { left, right } => {
            let of = left
                .guards
                .iter()
                .chain([&left.value])
                .chain(&right.guards)
                .chain([&right.value]);
            of.for_each(|a| words_of(a, out));
        }
    }
}

/// **The buffers whose words are bound**: they stand in a guard, a pin, a count of items or
/// members, a grid, an argument or a place that is written, or say whether an item goes on. A word
/// of any other index buffer only says which bytes of an input are read. Another item's word can
/// stand there, whoever made it, where the entry facts hold with it: those are asked with the
/// changed word, not here.
pub fn bound_words(c: &ContractData) -> BTreeSet<u64> {
    let mut out = BTreeSet::new();
    let pin = |p: &Option<PinData>, out: &mut BTreeSet<u64>| {
        p.iter()
            .flat_map(|p| &p.guards)
            .for_each(|a| words_of(a, out));
    };
    for p in &c.inputs {
        p.view
            .guards
            .iter()
            .chain(&p.zero)
            .chain([&p.members])
            .for_each(|a| words_of(a, &mut out));
        pin(&p.pin, &mut out);
    }
    words_of(&c.items, &mut out);
    for n in &c.body {
        words_of(&n.len, &mut out);
        for a in &n.args {
            if let OperandData::Carry { cont: term, .. }
            | OperandData::Extended { count: term, .. } = a
            {
                words_of(term, &mut out);
            }
        }
    }
    for o in &c.outputs {
        words_in_view(&o.view, &mut out);
        o.live.iter().for_each(|a| words_of(a, &mut out));
        pin(&o.pin, &mut out);
    }
    for e in &c.events {
        e.reads
            .iter()
            .flat_map(|v| &v.guards)
            .for_each(|a| words_of(a, &mut out));
        e.writes.iter().for_each(|v| words_in_view(v, &mut out));
        for l in &e.launches {
            l.grid
                .iter()
                .chain(&l.block)
                .for_each(|a| words_of(a, &mut out));
            for a in &l.args {
                if let ArgData::Ptr { offset: a, .. } | ArgData::Scalar { value: a, .. } = a {
                    words_of(a, &mut out);
                }
            }
        }
    }
    out
}

/// Every buffer that holds an index word of `c`: of a view, a pin, a fact, a grid or an argument.
pub fn word_buffers(c: &ContractData) -> BTreeSet<u64> {
    let mut out = BTreeSet::new();
    let pin = |p: &Option<PinData>, out: &mut BTreeSet<u64>| {
        p.iter()
            .flat_map(|p| &p.guards)
            .for_each(|a| words_of(a, out));
    };
    for p in &c.inputs {
        words_in_view(&p.view, &mut out);
        p.zero.iter().for_each(|a| words_of(a, &mut out));
        pin(&p.pin, &mut out);
    }
    for o in &c.outputs {
        words_in_view(&o.view, &mut out);
        o.live.iter().for_each(|a| words_of(a, &mut out));
        pin(&o.pin, &mut out);
    }
    for e in &c.events {
        e.reads
            .iter()
            .chain(&e.writes)
            .for_each(|v| words_in_view(v, &mut out));
        e.int_pre.iter().for_each(|f| words_in_fact(f, &mut out));
        for l in &e.launches {
            l.grid
                .iter()
                .chain(&l.block)
                .for_each(|a| words_of(a, &mut out));
            for a in &l.args {
                match a {
                    ArgData::Ptr { offset: a, .. } | ArgData::Scalar { value: a, .. } => {
                        words_of(a, &mut out)
                    }
                    ArgData::Null => {}
                }
            }
        }
    }
    out
}

/// What the items of a unit are.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Items {
    /// The rows of the record.
    Rows,
    /// Its requests.
    Requests,
    /// The outputs that it gives to requests.
    Picks,
    /// Something else: nothing here says whose an item is.
    Other,
}

/// One unit of a served plan at a step's setting, with the bytes that it reads and may write.
pub struct Unit {
    d: Arc<DeploymentData>,
    /// The plan and the unit's number there.
    pub plan: usize,
    pub unit: usize,
    /// For each GPU its calls in the plan's graph: the first, and one past the last.
    pub calls: Vec<(usize, usize)>,
    /// How many items it has at this setting, and what they are.
    pub items: i64,
    pub items_are: Items,
    /// By port and by output: the bytes of every item.
    inputs: Vec<Vec<Span>>,
    outputs: Vec<Vec<Span>>,
    /// The index words' tables, but for what an input's live items hold: never fill them, a launch
    /// may form an address from any of them.
    pub tables: Vec<Span>,
    /// **The buffers of index words that an earlier unit of the step makes, whole**, such as the
    /// experts that each row takes. Their live items are an input's, or what the events of a
    /// contract without ports read: whoever fills an input leaves these out, or fills them with
    /// words that the entry facts allow. Their other items are in `tables`.
    pub made: Vec<Span>,
    /// **Those of `made` that no port of a contract with ports reads: an earlier unit makes them
    /// for the launches alone**, as one unit makes the schedule of an attention for all layers of a
    /// step. Each buffer by itself. A launch of the unit may write one too, after the first that
    /// reads it.
    pub for_launches: Vec<Span>,
    /// Whether each word of `for_launches` that an entry fact loads has 4 bytes.
    pub narrow: bool,
    /// The buffers of index words that no upload holds, whole: `made`, and those that a launch of
    /// the unit writes. Nobody puts junk there.
    pub made_or_own: Vec<Span>,
    /// The entry facts, by event and place, over words that no upload holds: [`Unit::ask`] asks
    /// them in the unit's turn.
    pub late: Vec<(usize, usize)>,
    /// How many of those are over words that a launch of the unit itself makes first:
    /// [`Unit::ask_own`] asks them between two launches.
    pub on_its_way: usize,
    /// The entry facts, by event and place, that speak of a word which an earlier launch of the
    /// unit writes. One of them may be askable before the unit too, of the word that stands there
    /// then.
    own_facts: Vec<(usize, usize)>,
    /// Of the events of `own_facts` those whose words, or a table beside them in the fact, a launch
    /// of the event or of a later one may write over: after the unit nobody can ask what the event
    /// went by.
    pub written_over: BTreeSet<usize>,
    /// The bytes that no port names.
    pub classes: Classes,
    /// The tables of the step that its launches are given ([`seen::seen`]); `None` where that is
    /// not known.
    seen: Option<Vec<Span>>,
    /// Whether it is asked for its memory alone: its contract states no value ([`states_value`]).
    /// What the events say is read is an input then, and all that may be written a result.
    pub alone: bool,
    /// Made by [`Unit::to_pass`], without what it reads: no check may ask it.
    pub to_pass: bool,
    /// The words that no upload holds and that say which bytes a view of its contract has, by a
    /// guard or in a cell.
    view_words: Vec<Span>,
}

/// **Whether a contract states a value**: it takes one, computes one or gives one. One that does
/// not, as a drafter's pass has, says which bytes its launches touch and what holds of whole
/// numbers (`bytes_only` of `coral-plan-dataflow`). The contract alone says it.
pub fn states_value(c: &ContractData) -> bool {
    !(c.inputs.is_empty() && c.body.is_empty() && c.outputs.is_empty())
}

impl Unit {
    /// Unit `unit` at `at`, whose calls are `calls`.
    ///
    /// # Errors
    /// An entry fact over the step's uploads that does not hold there, by its place; a view that
    /// leaves its buffer; a buffer on no GPU.
    pub fn of(at: &At<'_>, unit: usize, calls: Vec<(usize, usize)>) -> R<Unit> {
        Unit::but_for(at, unit, calls, &Blind::none(), &[], None)
    }

    /// **[`Unit::of`] of a unit that is run for those after it and not asked itself**: what it
    /// reads is not worked out, which for an attention over a long request is a walk of many
    /// millions of points. Its facts, what it may write and its results are the same. A contract
    /// without ports says by what it reads which words an earlier unit made, so of it all is worked
    /// out.
    ///
    /// # Errors
    /// As [`Unit::of`], but for the views that it reads by.
    pub fn to_pass(at: &At<'_>, unit: usize, calls: Vec<(usize, usize)>) -> R<Unit> {
        Unit::made_of(at, unit, calls, (&Blind::none(), &[], None), false)
    }

    /// [`Unit::of`], but for the entry facts that tie a word of `changed` to a table of `blind` and
    /// say nothing else ([`seen::hangs_on`]): they need not hold at `at`. For the words `changed`
    /// of a check; the step's own keep every fact. `over` as in [`Unit::facts_hold`].
    ///
    /// # Errors
    /// As [`Unit::of`].
    pub fn but_for(
        at: &At<'_>,
        unit: usize,
        calls: Vec<(usize, usize)>,
        blind: &Blind,
        changed: &[Span],
        over: Option<&[Span]>,
    ) -> R<Unit> {
        Unit::made_of(at, unit, calls, (blind, changed, over), true)
    }

    /// **Whether the entry facts of unit `unit` hold over the step's uploads as `at` has them**, as
    /// [`Unit::but_for`] asks them, and before it works out any byte that the unit reads: a chat of
    /// 131,072 rows has thousands of pages for each row of the step. Gives the facts over other
    /// words, which are asked in the unit's turn, by event and place.
    ///
    /// With `over` it is known that every fact holds over the step's own uploads, and that those of
    /// `at` are others there alone: then a bound is asked at the points that read one of those
    /// bytes, and at no other ([`still_holds`]). A bound over the pages of every request slot has
    /// tens of millions of points, and the neighbours' check asks it hundreds of times.
    ///
    /// # Errors
    /// One that does not hold, by its place.
    pub fn facts_hold(
        at: &At<'_>,
        unit: usize,
        blind: &Blind,
        changed: &[Span],
        over: Option<&[Span]>,
    ) -> R<Vec<(usize, usize)>> {
        let u = at.d.plans[at.plan]
            .units
            .get(unit)
            .ok_or_else(|| format!("no unit {unit}"))?;
        let c = &at.d.contracts[to_usize(u.contract.0)];
        let mut late = vec![];
        for (e, event) in c.events.iter().enumerate() {
            // A fact over the values of a graph's node is no fact of numbers. It is told by
            // `unasked`.
            for (k, f) in event
                .int_pre
                .iter()
                .enumerate()
                .filter(|x| !matches!(x.1, AssertData::Stores { .. }))
            {
                if !at.words_lie(f, at.uploads) {
                    late.push((e, k));
                    continue;
                }
                if seen::hangs_on(at, f, blind, changed) {
                    continue;
                }
                // One that breaks is asked whole, for its reason.
                if over.and_then(|over| still_holds(at, f, over)) == Some(true) {
                    continue;
                }
                ints_ok(std::slice::from_ref(f), at.mem, at.args).map_err(|why| {
                    format!("unit {unit}: entry fact {k} of event {e} {DOES_NOT_HOLD}: {why:?}")
                })?;
            }
        }
        Ok(late)
    }

    /// `reads`: whether what it reads is worked out.
    fn made_of(
        at: &At<'_>,
        unit: usize,
        calls: Vec<(usize, usize)>,
        (blind, changed, over): (&Blind, &[Span], Option<&[Span]>),
        reads: bool,
    ) -> R<Unit> {
        let u = at.d.plans[at.plan]
            .units
            .get(unit)
            .ok_or_else(|| format!("no unit {unit}"))?;
        let c = &at.d.contracts[to_usize(u.contract.0)];
        let reads = reads || c.inputs.is_empty();
        let late = Unit::facts_hold(at, unit, blind, changed, over)?;
        let items =
            affine_at(at.mem, at.args, &[], &c.items).ok_or("the item count has no value")?;
        let one = |v: &ViewData, shared: bool| at.lying(v, Units::Cells, shared);
        // A port that never has a member is no input: a kernel that reads one reads what nobody
        // said.
        let of_port = |p: &PortData| {
            if never_has_a_member(p) {
                Ok(vec![])
            } else {
                one(&p.view, same_for_every_item(p))
            }
        };
        let inputs = c
            .inputs
            .iter()
            .filter(|_| reads)
            .map(of_port)
            .collect::<R<Vec<_>>>()?;
        let outputs = c
            .outputs
            .iter()
            .map(|o| one(&o.view, false))
            .collect::<R<Vec<_>>>()?;
        let (all_in, all_out) = (joined(inputs.concat()), joined(outputs.concat()));
        // Of a buffer with index words every byte that the step uploaded there, but for what is an
        // input's.
        let mut tables = vec![];
        for b in word_buffers(c) {
            let base = at.args.base.get(to_usize(b)).ok_or("a word of no buffer")?;
            // A word on the host is in no table of a GPU.
            let Some(gpu) = base.device.checked_sub(at.first_row).map(to_usize) else {
                continue;
            };
            let here = at
                .uploads
                .iter()
                .filter(|s| s.gpu == gpu && s.at <= base.offset && base.offset < s.end());
            tables.extend(here.copied());
        }
        let events = c.events.iter().map(|e| {
            let writes = [
                at.views(e.writes.iter(), Units::Cells)?,
                at.views(e.writes.iter(), Units::WriteUnits)?,
            ];
            let read = if reads {
                at.views(e.reads.iter(), Units::Cells)?
            } else {
                vec![]
            };
            Ok::<_, String>((read, joined(writes.concat())))
        });
        let events = events.collect::<R<Vec<_>>>()?;
        let words = word_buffers(c);
        let of_inputs = c
            .inputs
            .iter()
            .flat_map(|p| &p.view.cells)
            .map(|x| x.buffer.0)
            .collect::<BTreeSet<u64>>();
        let whole = |b: &u64| {
            let first = at.start(*b, at.storage)?;
            let of = at
                .storage
                .iter()
                .filter(|x| x.gpu == first.gpu && x.at == first.at);
            of.max_by_key(|x| x.bytes).copied()
        };
        // What the launches before event `e` write.
        let before = |e: usize| joined(events[..e].iter().flat_map(|x| x.1.clone()).collect());
        // An event has a fact about the buffer's words, and no launch of the unit wrote one of them
        // before it: so the fact speaks of what stood there before the unit.
        let stood = |b: &u64| {
            c.events.iter().enumerate().any(|(e, x)| {
                let mut of = BTreeSet::new();
                x.int_pre.iter().for_each(|f| words_in_fact(f, &mut of));
                of.contains(b) && !written_first(&[at.whole(*b)], &before(e))
            })
        };
        // A contract without ports, as one that states no value, says in its events alone that it
        // reads such words. A buffer that a launch of the unit may write is not here: what stands
        // there before is no earlier unit's, and a fact about it holds after that launch. But one
        // with a fact that holds before the unit wrote there is (`stood`): such is the counter of a
        // drafter's attention, which its first launch finds at 0 and its last sets back.
        let by = classes(&events, &all_in, &tables, &all_out);
        let by_events = |b: &u64| {
            let of = whole(b).filter(|_| c.inputs.is_empty())?;
            let read_alone =
                !both(&[of], &by.unnamed).is_empty() && both(&[of], &by.may_write).is_empty();
            (read_alone || stood(b)).then_some(of)
        };
        let (mut made, mut for_launches) = (vec![], vec![]);
        for b in words.iter().filter(|b| at.start(**b, at.uploads).is_none()) {
            if of_inputs.contains(b) {
                made.push(whole(b).ok_or("made words outside the storage")?);
            } else if !c.inputs.is_empty() && whole(b).is_some() && stood(b) {
                for_launches.extend(at.whole(*b));
            } else {
                made.extend(by_events(b));
            }
        }
        let made = joined([made, for_launches.clone()].concat());
        let narrow = c
            .events
            .iter()
            .flat_map(|x| &x.int_pre)
            .flat_map(fact_affines)
            .flat_map(|a| &a.words)
            .all(|(_, w)| {
                let of = at.whole(w.buffer.0).filter(|x| for_launches.contains(x));
                of.is_none() || kind_width(&w.kind) == 4
            });
        // Each fact that no table answers has to be asked in the unit's turn, or be about words
        // that the unit made: one that nobody asks would let the unit run with words that no one
        // looked at.
        let there = [at.uploads, &made].concat();
        let (mut on_its_way, mut own_facts) = (0, vec![]);
        // The buffers of a fact's words. Of all facts: a launch may write into a table that the
        // step uploaded, too.
        let buffers = |f: &AssertData| {
            let mut of = BTreeSet::new();
            words_in_fact(f, &mut of);
            of.iter().map(|b| at.whole(*b)).collect::<Vec<_>>()
        };
        let mut written_over = BTreeSet::new();
        for (e, event) in c.events.iter().enumerate() {
            let (own, after) = (
                before(e),
                joined(events[e..].iter().flat_map(|x| x.1.clone()).collect()),
            );
            let facts = event
                .int_pre
                .iter()
                .enumerate()
                .filter(|x| !matches!(x.1, AssertData::Stores { .. }));
            for (k, f) in facts.filter(|(_, f)| written_first(&buffers(f), &own)) {
                own_facts.push((e, k));
                if written_first(&buffers(f), &after) {
                    written_over.insert(e);
                }
            }
        }
        for (e, k) in &late {
            match asked(&buffers(&c.events[*e].int_pre[*k]), &there, &before(*e)) {
                Asked::Before => {}
                Asked::OnItsWay => on_its_way += 1,
                Asked::Nobody => {
                    let f = &c.events[*e].int_pre[*k];
                    let mut of = BTreeSet::new();
                    words_in_fact(f, &mut of);
                    let lacks = |b: &u64| {
                        let x = at.whole(*b);
                        (asked(&[x], &there, &before(*e)) == Asked::Nobody).then(|| {
                            let made = (of_inputs.contains(b), stood(b), whole(b).is_some());
                            format!("buffer {b} at {x:x?}, (an input's, asked before it is written, in the storage) {made:?}")
                        })
                    };
                    let lacks: Vec<String> = of.iter().filter_map(lacks).collect();
                    return Err(format!(
                        "unit {unit}: entry fact {k} of event {e} is over words that no table has, that the contract does not say an earlier unit made, and that no earlier launch of the unit writes: nobody would ask it; {lacks:?}"
                    ));
                }
            }
        }
        let made_or_own = words
            .iter()
            .filter(|b| at.start(**b, at.uploads).is_none())
            .filter_map(whole)
            .collect();
        let made_or_own = joined(made_or_own);
        let tables = without(&joined([tables, made.clone()].concat()), &all_in);
        let classes = classes(&events, &all_in, &tables, &all_out);
        let touched = joined(
            events
                .iter()
                .flat_map(|(reads, writes)| [&reads[..], writes].concat())
                .collect(),
        );
        let mut of_views = BTreeSet::new();
        let views = c.inputs.iter().map(|p| &p.view);
        let views = views.chain(c.outputs.iter().map(|o| &o.view));
        let by_events = c
            .events
            .iter()
            .flat_map(|e| e.reads.iter().chain(&e.writes));
        views
            .chain(by_events)
            .for_each(|v| words_in_view(v, &mut of_views));
        let of_views: Vec<Span> = of_views.iter().filter_map(|b| at.whole(*b)).collect();
        let view_words = both(&joined(of_views), &made_or_own);
        let items_are = match c.items.linear.terms.as_slice() {
            [(1, VarData::Param(p))]
                if c.items.words.is_empty() && c.items.linear.constant == 0 =>
            {
                match p.0 {
                    1 => Items::Rows,
                    2 => Items::Requests,
                    3 => Items::Picks,
                    _ => Items::Other,
                }
            }
            _ => Items::Other,
        };
        Ok(Unit {
            d: Arc::clone(at.d),
            plan: at.plan,
            unit,
            calls,
            items,
            items_are,
            inputs,
            outputs,
            tables,
            made,
            for_launches,
            narrow,
            made_or_own,
            late,
            on_its_way,
            own_facts,
            written_over,
            classes,
            seen: if reads {
                seen::seen(at, c, &touched)
            } else {
                None
            },
            alone: !states_value(c),
            to_pass: !reads,
            view_words,
        })
    }

    /// **Whether words that the GPU makes say what it reads or writes**, those of an earlier unit
    /// or of a launch of its own: as the lists of the rows that DeepSeek-V4's attention takes. All
    /// that it reads is then known in its turn alone.
    pub fn views_go_by_made_words(&self) -> bool {
        !self.view_words.is_empty()
    }

    /// Whether some of those are words that a launch of the unit itself writes.
    pub fn views_go_by_own_words(&self) -> bool {
        !without(&self.view_words, &self.made).is_empty()
    }

    /// **Asks the entry facts over words that earlier units made**, `at` having them in its memory
    /// now, and gives how many it asked. One over words that the unit itself makes on its way is
    /// left out: [`Unit::ask_own`] has those.
    ///
    /// # Errors
    /// One that does not hold, by its place.
    pub fn ask(&self, at: &At<'_>) -> R<usize> {
        let known = [at.uploads, &self.made].concat();
        let facts = self
            .late
            .iter()
            .map(|(e, k)| ((e, k), &self.contract().events[*e].int_pre[*k]));
        let mut asked = 0;
        for ((e, k), f) in facts.filter(|x| at.words_lie(x.1, &known)) {
            ints_ok(std::slice::from_ref(f), at.mem, at.args).map_err(|why| {
                format!(
                    "unit {}: entry fact {k} of event {e}, {BREAKS}: {why:?}",
                    self.unit
                )
            })?;
            asked += 1;
        }
        Ok(asked)
    }

    /// **The events that go by words of the unit's own**: each has an entry fact over a word that
    /// an earlier launch of the unit writes.
    pub fn own_events(&self) -> BTreeSet<usize> {
        self.own_facts.iter().map(|x| x.0).collect()
    }

    /// **Whether the entry fact `f`, at `place` by event and place, can be asked between the
    /// launches alone**: it speaks of a word that a launch of the unit writes first and that the
    /// step does not have before the unit. Before the unit it holds nowhere, whatever the step's
    /// own words are, so there it may refuse none of them.
    pub fn asked_on_its_way(&self, at: &At<'_>, place: (usize, usize), f: &AssertData) -> bool {
        self.own_facts.contains(&place) && !at.words_lie(f, &[at.uploads, &self.made].concat())
    }

    /// Whether the entry fact `f` at `place` holds at `at`. Those of `held` held where the words
    /// are what they are at `at` but for these bytes, so such a one is asked where a launch or a
    /// point can read them ([`still_holds`]).
    fn holds_at(at: &At<'_>, (place, f): ((usize, usize), &AssertData), held: Held<'_>) -> bool {
        let held = held.filter(|h| h.0.contains(&place));
        held.and_then(|h| still_holds(at, f, h.1))
            .unwrap_or_else(|| ints_ok(std::slice::from_ref(f), at.mem, at.args).is_ok())
    }

    /// The entry facts that [`Unit::lands`] asks, by event and place: which of them hold at `at`.
    /// `held` as there.
    pub fn holding(&self, at: &At<'_>, held: Held<'_>) -> BTreeSet<(usize, usize)> {
        let asked =
            facts_given(self.contract()).filter(|(place, f)| !self.asked_on_its_way(at, *place, f));
        asked
            .filter(|x| Unit::holds_at(at, *x, held))
            .map(|x| x.0)
            .collect()
    }

    /// **What the launches may write at `at`**, if every entry fact of buffers that they are given
    /// holds there, but for those that are [asked between them](Unit::asked_on_its_way), and each
    /// view of one stays in its buffers. With `held` the words are those over which these facts
    /// hold ([`Unit::holding`]) and each view does, but for these bytes.
    pub fn lands(&self, at: &At<'_>, held: Held<'_>) -> Option<Vec<Span>> {
        let c = self.contract();
        let mut before = facts_given(c).filter(|(place, f)| !self.asked_on_its_way(at, *place, f));
        if !before.all(|x| Unit::holds_at(at, x, held)) {
            return None;
        }
        let views = c
            .inputs
            .iter()
            .map(|p| &p.view)
            .chain(c.outputs.iter().map(|o| &o.view));
        for v in views.chain(c.events.iter().flat_map(|e| &e.reads)) {
            match held.and_then(|h| still_lies(at, v, h.1)) {
                Some(true) => {}
                Some(false) => return None,
                None => drop(at.lying(v, Units::Cells, false).ok()?),
            }
        }
        // Whole units of a write too: a launch may write a cell's neighbours with it, and what it
        // writes there has to be put back.
        let writes = |units| {
            at.views(c.events.iter().flat_map(|e| &e.writes), units)
                .ok()
        };
        Some(joined(
            [writes(Units::Cells)?, writes(Units::WriteUnits)?].concat(),
        ))
    }

    /// The buffers whose words stand in a fact over the unit's own words, of the event `event` or
    /// with `None` of any: a table beside such a word is one of them.
    pub fn beside_own(&self, event: Option<usize>) -> BTreeSet<u64> {
        let mut of = BTreeSet::new();
        for (e, k) in self
            .own_facts
            .iter()
            .filter(|x| event.is_none_or(|e| x.0 == e))
        {
            words_in_fact(&self.contract().events[*e].int_pre[*k], &mut of);
        }
        of
    }

    /// The buffers, whole, whose words stand in the facts of event `event` over the unit's own
    /// words.
    pub fn own_words(&self, at: &At<'_>, event: usize) -> Vec<Span> {
        let of = self.beside_own(Some(event));
        of.iter()
            .filter_map(|b| at.whole(*b))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    /// **Asks the entry facts of event `event` over the unit's own words**, `at` having in its
    /// memory what stands there before that event, and gives how many it asked.
    ///
    /// # Errors
    /// One that does not hold, or whose words `at` does not have, by its place.
    pub fn ask_own(&self, at: &At<'_>, event: usize) -> R<usize> {
        let of = self.own_facts.iter().filter(|x| x.0 == event);
        for (e, k) in of.clone() {
            ints_ok(
                std::slice::from_ref(&self.contract().events[*e].int_pre[*k]),
                at.mem,
                at.args,
            )
            .map_err(|why| {
                format!(
                    "unit {}: entry fact {k} of event {e}, over its own words: {why:?}",
                    self.unit
                )
            })?;
        }
        Ok(of.count())
    }

    /// **Why the words at `table`, one of [`Unit::for_launches`], cannot be laid one by one**, by
    /// what the entry facts say of them; `None` where each fact bounds one of them alone. Words
    /// that a fact ties to each other may be others together though none may move by itself, and
    /// what a guard or a fact about differences allows can have holes: then nobody knows the ends.
    pub fn tied(&self, at: &At<'_>, table: Span) -> Option<&'static str> {
        let of = |a: &AffineData, x: &dyn Fn(&Span) -> bool| {
            a.words
                .iter()
                .filter(|(_, w)| at.whole(w.buffer.0).is_some_and(|b| x(&b)))
                .count()
        };
        let there = |a: &AffineData| of(a, &|b| *b == table) > 0;
        let made = |a: &AffineData| of(a, &|b| self.for_launches.contains(b));
        self.contract()
            .events
            .iter()
            .flat_map(|e| &e.int_pre)
            .find_map(|f| match f {
                AssertData::AllHold { guards, .. } if guards.iter().any(there) => {
                    Some("a fact holds by them only where a guard over them does")
                }
                AssertData::AllHold { conclusion, .. }
                    if there(conclusion) && made(conclusion) > 1 =>
                {
                    Some("a fact ties two of them")
                }
                AssertData::AllHold { .. } => None,
                AssertData::Distinct { guards, value, .. } => guards
                    .iter()
                    .chain([value])
                    .any(there)
                    .then_some("a fact says that they differ from each other"),
                AssertData::Apart { left, right } => {
                    let all = left
                        .guards
                        .iter()
                        .chain([&left.value])
                        .chain(&right.guards)
                        .chain([&right.value]);
                    all.into_iter()
                        .any(there)
                        .then_some("a fact says that places by them lie apart")
                }
                AssertData::Stores { view, .. } => {
                    let mut of = BTreeSet::new();
                    words_in_view(view, &mut of);
                    of.iter()
                        .any(|b| at.whole(*b) == Some(table))
                        .then_some("a fact says what stands at places by them")
                }
            })
    }

    /// The buffers whose words stand in a fact that [`Unit::ask`] leaves out, beside one that the
    /// unit makes on its way: it cannot be asked before the unit runs whether another word may
    /// stand there.
    pub fn left_out(&self, at: &At<'_>) -> BTreeSet<u64> {
        let known = [at.uploads, &self.made].concat();
        let mut out = BTreeSet::new();
        let facts = self
            .late
            .iter()
            .map(|(e, k)| &self.contract().events[*e].int_pre[*k]);
        facts
            .filter(|f| !at.words_lie(f, &known))
            .for_each(|f| words_in_fact(f, &mut out));
        out
    }

    /// **Each entry fact that bounds a number, by its name, and whether some point of the step has
    /// it at its edge**, where one less would break it. A kernel that is wrong at the edge alone is
    /// not seen in a step that has none there. A fact over a word of the unit's own is left out:
    /// [`Unit::own_edges`] has it, with the word that its launches go by. So is one that speaks of
    /// no word: it bounds the sizes of the step, such as that the rows are not less than 0, and the
    /// largest sizes of each plan are asked by themselves. Nor is one named that no launch can be
    /// wrong at: `blind` has each word of it ([`seen::nobody_sees`]), or no step of the plan has a
    /// point of it ([`seen::never_has_a_point`]).
    pub fn edges(&self, at: &At<'_>, blind: &Blind) -> Vec<(String, bool)> {
        let events = self.contract().events.iter().enumerate();
        let facts = events.flat_map(|(e, x)| (0..x.int_pre.len()).map(move |k| (e, k)));
        facts
            .filter(|x| !self.own_facts.contains(x))
            .filter_map(|(e, k)| self.edge(at, blind, e, k))
            .collect()
    }

    /// Of [`Unit::edges`] those that no point of the step has at its edge, with the fact.
    pub fn off_edge(&self, at: &At<'_>, blind: &Blind) -> Vec<(String, &AssertData)> {
        let events = self.contract().events.iter().enumerate();
        let facts =
            events.flat_map(|(e, x)| x.int_pre.iter().enumerate().map(move |(k, f)| (e, k, f)));
        let facts = facts.filter(|x| !self.own_facts.contains(&(x.0, x.1)));
        facts
            .filter_map(|(e, k, f)| Some((self.edge(at, blind, e, k).filter(|x| !x.1)?.0, f)))
            .collect()
    }

    /// **Whether the unit is asked the same with other numbers**: `with` has them in its memory and
    /// `own` the step's. The unit is made anew from them as each step's is, so every entry fact
    /// holds, whatever way its buffers come to a launch. Its launches write where they did, its
    /// results lie where they did, and outside of `still`, memory that no check fills, it reads
    /// what it did, no more and no less: a check fills what is read no more by the step's own
    /// words, and would miss a kernel that goes on reading it. And each number that a launch is
    /// given by value, in its grid, its block, an argument or a pointer's place, is what it was:
    /// the calls are the step's own, so a kernel would see the other number nowhere, or beside the
    /// old one. That a buffer holds the result of a step of the model says no more of a number than
    /// those facts do; where such a buffer is has to be as it was.
    pub fn is_asked_with(&self, with: &At<'_>, own: &At<'_>, still: &[Span]) -> bool {
        let Ok(new) = Unit::of(with, self.unit, self.calls.clone()) else {
            return false;
        };
        let stores = self.contract().events.iter().flat_map(|e| &e.int_pre);
        let stores = stores.filter_map(|f| {
            if let AssertData::Stores { view, .. } = f {
                Some(view)
            } else {
                None
            }
        });
        let places = |at: &At<'_>, v: &ViewData| {
            at.runs(v, false)
                .ok()
                .map(|x| x.into_iter().map(|r| r.1).collect())
        };
        let moved = |v: &ViewData| {
            let (was, is): (Option<Vec<Span>>, _) = (places(own, v), places(with, v));
            was.is_none() || was != is
        };
        let filled = |u: &Unit| without(&u.read(), still);
        let given = |at: &At<'_>| by_value(self.contract(), at);
        let own_given = given(own);
        new.ask(with).is_ok()
            && own_given.is_some()
            && own_given == given(with)
            && new.items == self.items
            && new.outputs == self.outputs
            && new.tables == self.tables
            && new.classes.may_write == self.classes.may_write
            && new.classes.unnamed == self.classes.unnamed
            && filled(&new) == filled(self)
            && !stores.into_iter().any(moved)
    }

    /// **[`Unit::edges`] of the facts of event `event` over the unit's own words**, `at` having in
    /// its memory what stands there before that event.
    pub fn own_edges(&self, at: &At<'_>, blind: &Blind, event: usize) -> Vec<(String, bool)> {
        self.own_facts
            .iter()
            .filter(|x| x.0 == event)
            .filter_map(|(e, k)| self.edge(at, blind, *e, *k))
            .collect()
    }

    /// **The tables of the step that its launches are not given**, each whole: what stands there is
    /// for the facts of its contract alone. None where that is not known.
    pub fn not_given(&self, at: &At<'_>) -> Vec<Span> {
        let of = |s: &Vec<Span>| {
            at.members
                .iter()
                .filter(|m| both(&[**m], s).is_empty())
                .copied()
                .collect()
        };
        self.seen.as_ref().map(of).unwrap_or_default()
    }

    /// **The tables of the step that its launches are given**; none where that is not known. A
    /// launch may go by one that no view of the contract does, as the list by which a request's
    /// state is laid.
    #[must_use]
    pub fn given(&self) -> &[Span] {
        self.seen.as_deref().unwrap_or_default()
    }

    /// **The facts that [`Unit::edges`] leaves out since no launch goes by a word of them**
    /// ([`seen::nobody_sees`]), by event and place: the same in each step of the plan.
    pub fn unseen(&self, at: &At<'_>, blind: &Blind) -> Vec<String> {
        let events = self.contract().events.iter().enumerate();
        let facts =
            events.flat_map(|(e, x)| x.int_pre.iter().enumerate().map(move |(k, f)| (e, k, f)));
        facts
            .filter(|x| seen::nobody_sees(at, x.2, blind))
            .map(|(e, k, _)| format!("fact {k} of event {e}"))
            .collect()
    }

    /// Fact `k` of event `e` by its name, and whether the step has it at its edge. `None` where it
    /// bounds no number or speaks of no word.
    fn edge(&self, at: &At<'_>, blind: &Blind, e: usize, k: usize) -> Option<(String, bool)> {
        let f = &self.contract().events[e].int_pre[k];
        if seen::nobody_sees(at, f, blind) || seen::never_has_a_point(at.frame(), f) {
            return None;
        }
        let edge = at_its_edge(f, at.mem, at.args).filter(|_| reads_a_word(f))?;
        Some((
            format!("entry fact {k} of event {e} at its edge: {}", fact_text(f)),
            edge,
        ))
    }

    pub fn contract(&self) -> &ContractData {
        &self.d.contracts[to_usize(self.d.plans[self.plan].units[self.unit].contract.0)]
    }

    /// What it reads: the bytes of its ports, and with [`Unit::alone`] all that its events read
    /// before a launch of it wrote there. Index words are in [`Unit::tables`].
    pub fn read(&self) -> Vec<Span> {
        let events = if self.alone {
            [self.classes.kept.clone(), self.classes.unnamed.clone()].concat()
        } else {
            vec![]
        };
        joined([self.inputs.concat(), events].concat())
    }

    /// What is compared of it: the bytes of its outputs, or with [`Unit::alone`] all that its
    /// launches may write.
    pub fn results(&self) -> Vec<Span> {
        if self.alone {
            self.classes.may_write.clone()
        } else {
            joined(self.outputs.concat())
        }
    }

    /// Its operators in the order of its body, each with its words.
    pub fn operators(&self) -> Vec<&RegisteredSpec> {
        self.contract()
            .body
            .iter()
            .filter_map(|n| self.d.policy.ops.get(to_usize(n.op)))
            .collect()
    }

    /// How the numbers of a view are stored.
    pub fn format(&self, v: &ViewData) -> Option<&RegisteredSpec> {
        self.d.policy.codecs.get(to_usize(v.codec))
    }

    /// The live bytes of a port, of every item.
    pub fn input(&self, port: usize) -> &[Span] {
        self.inputs.get(port).map_or(&[], Vec::as_slice)
    }

    /// The live bytes of an output, of every item. A unit without outputs is nothing that a judge
    /// may call clean.
    pub fn output(&self, output: usize) -> &[Span] {
        self.outputs.get(output).map_or(&[], Vec::as_slice)
    }

    /// How many facts of its events speak of stored values, which nobody asked here.
    pub fn unasked(&self) -> usize {
        self.contract()
            .events
            .iter()
            .flat_map(|e| &e.int_pre)
            .filter(|f| matches!(f, AssertData::Stores { .. }))
            .count()
    }
}

/// The numbers that the launches of `c` are given by value at `at`, in order. `None` where one
/// cannot be worked out, as from a word that an earlier launch of the unit makes.
fn by_value(c: &ContractData, at: &At<'_>) -> Option<Vec<i64>> {
    let launches = c.events.iter().flat_map(|e| &e.launches);
    let numbers = launches.flat_map(|l| {
        let args = l.args.iter().filter_map(|a| match a {
            ArgData::Ptr { offset: x, .. } | ArgData::Scalar { value: x, .. } => Some(x),
            ArgData::Null => None,
        });
        l.grid.iter().chain(&l.block).chain(args)
    });
    numbers
        .map(|x| affine_at(at.mem, at.args, &[], x))
        .collect()
}

/// Whether the fact `f` speaks of a word: of a table, or of any other buffer. One that does not
/// bounds the caller's numbers alone, and the plan check proves it.
pub fn reads_a_word(f: &AssertData) -> bool {
    let mut words = BTreeSet::new();
    words_in_fact(f, &mut words);
    !words.is_empty()
}

/// What a fact keeps from falling below 0, for whoever reads the log: a number, sizes of the plan
/// by their numbers, coordinates, and the words of buffers by theirs.
pub fn fact_text(f: &AssertData) -> String {
    let AssertData::AllHold {
        conclusion: AffineData { linear, words },
        guards,
        ..
    } = f
    else {
        return "it bounds no number".into();
    };
    let var = |v: &VarData| match v {
        VarData::Dim(d) => format!("d{d}"),
        VarData::Param(p) => format!("size {}", p.0),
        VarData::ItemDiv(m) => format!("d0 / {m}"),
        VarData::ItemMod(m) => format!("d0 mod {m}"),
    };
    let mut all = vec![linear.constant.to_string()];
    all.extend(
        linear
            .terms
            .iter()
            .map(|(n, v)| format!("{n} * {}", var(v))),
    );
    all.extend(
        linear
            .stride_terms
            .iter()
            .map(|(d, p)| format!("d{d} * size {p}")),
    );
    all.extend(
        words
            .iter()
            .map(|(n, w)| format!("{n} * a word of buffer {}", w.buffer.0)),
    );
    format!("0 <= {} under {} guards", all.join(" + "), guards.len())
}

/// Whether `f` holds and would break somewhere if the number that it keeps from falling below 0
/// were one less: then a point has it at 0. `None` for a fact that bounds no number.
pub fn at_its_edge(f: &AssertData, mem: &ByteMemory, args: &RealArgs) -> Option<bool> {
    let mut less = f.clone();
    let AssertData::AllHold { conclusion, .. } = &mut less else {
        return None;
    };
    conclusion.linear.constant = conclusion.linear.constant.checked_sub(1)?;
    let holds = |f: &AssertData| ints_ok(std::slice::from_ref(f), mem, args).is_ok();
    Some(holds(f) && !holds(&less))
}

/// The place of the pinned coordinate among a point's.
const PINNED: usize = 3;

/// **The point of item `item` where a term beside the pin `pin` is worked out**: the item, and the
/// one value of the pinned coordinate at which all its guards hold. With the item alone a term of a
/// row's request has no value.
///
/// # Errors
/// No such value, or several.
pub fn point_of(at: &At<'_>, pin: Option<&PinData>, item: usize) -> R<Vec<i64>> {
    let item = i64::try_from(item).map_err(|e| e.to_string())?;
    let Some(pin) = pin else {
        return Ok(vec![item]);
    };
    let count = linear_at(at.args, &[], &pin.count).ok_or("a pin without a count")?;
    let value = |g: &AffineData, q: i64| affine_at(at.mem, at.args, &[item, 0, 0, q], g);
    let holds = |q: &i64| {
        pin.guards
            .iter()
            .all(|g| value(g, *q).is_some_and(|x| x >= 0))
    };
    // A guard that finds no word by the coordinate is a line along it, so it says at once from
    // where on it holds, or up to where. An entry of a pool of pages has one number of some hundred
    // thousand, and each row of a step looks for its own.
    let (mut from, mut end) = (0i128, i128::from(count));
    let line = |g: &&AffineData| !g.words.iter().any(|w| reads(&w.1.index, PINNED));
    for g in pin.guards.iter().filter(line) {
        let Some((own, next)) = value(g, 0).zip(value(g, 1)) else {
            continue;
        };
        let (own, by) = (i128::from(own), i128::from(next) - i128::from(own));
        match by.signum() {
            1 => from = from.max(-own.div_euclid(by)),
            -1 => end = end.min(own.div_euclid(-by) + 1),
            _ => {}
        }
    }
    let within = |x: i128| i64::try_from(x.clamp(0, count.max(0).into())).unwrap_or(count);
    let mut all = (within(from)..within(end)).filter(holds);
    match (all.next(), all.next()) {
        (Some(q), None) => Ok(vec![item, 0, 0, q]),
        _ => Err(format!(
            "item {item}: no single value of a pinned coordinate"
        )),
    }
}
