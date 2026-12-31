//! **Which bytes a contract's view names, at real arguments**: the cells, the write units and the
//! index words of a view, as bytes of the frame's buffers. A view's box can be far larger than the
//! points that its guards keep ([`walk`]), and its points lie in whole blocks at times
//! (`blocks.rs`). Who tests a kernel reads and puts numbers by it.
use crate::oracle::par_map;
use blocks::UnsplitView;
use coral_plan_ir::data::{
    kind_width, AffineData, CellData, FrameData, LinearData, PortData, VarData, ViewData, WordData,
};
use coral_plan_ir::ids::BufferIx;
use coral_plan_analysis::args::{affine_at, linear_at, RealArgs};
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_plan_analysis::frame_sizes::{frame_sizes, FrameSizes};
use coral_tester_facts::box_points::Coords;
use coral_tester_facts::int_facts::guards_at;
use covered::{By, Reached};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use walk::{guarded_points, guarded_points_but, guarded_stretches, PointStretch};

mod blocks;
mod covered;
pub mod walk;

/// **Bytes `start .. end` of buffer `buffer`**, from the buffer's first byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufRange {
    /// The frame buffer.
    pub buffer: BufferIx,
    /// The first byte.
    pub start: u64,
    /// One past the last byte.
    pub end: u64,
}

/// The most steps one guarded walk of a view may take ([`walk`]); a view past it is refused, not
/// walked. A weight that is stored a row for each input takes two steps a number, and the largest
/// that is served has 57.8 million numbers.
pub const WALK_CAP: u64 = 1 << 28;

/// No item left out of a walk.
pub static NO_ITEM: BTreeSet<i64> = BTreeSet::new();

/// Whether a term reads coordinate `d` of a point (the item is coordinate 0). A term times 0 reads
/// nothing: a matmul's contract writes its weight's row stride as 0.
pub fn reads(l: &LinearData, d: usize) -> bool {
    l.stride_terms.iter().any(|(x, _)| *x == d as u64)
        || l.terms
            .iter()
            .filter(|(coef, _)| *coef != 0)
            .any(|(_, v)| match v {
                VarData::Dim(x) => *x == d as u64,
                VarData::ItemDiv(_) | VarData::ItemMod(_) => d == 0,
                VarData::Param(_) => false,
            })
}

/// Whether an index word reads coordinate `d`.
pub fn index_word_reads(a: &AffineData, d: usize) -> bool {
    a.words.iter().any(|(_, w)| reads(&w.index, d))
}

/// Whether `a` goes up by the same number for each step of coordinate `d`: it reads it as a plain
/// term, or not at all.
fn even(a: &AffineData, d: usize) -> bool {
    let of_item =
        |(c, v): &(i64, VarData)| *c != 0 && matches!(v, VarData::ItemDiv(_) | VarData::ItemMod(_));
    let strides = a.linear.stride_terms.iter().any(|(x, _)| *x == d as u64);
    let splits = d == 0 && a.linear.terms.iter().any(of_item);
    !(index_word_reads(a, d) || strides || splits)
}

/// The coordinate a run of a view may move along: the last one that no guard, no index word and no
/// lane reads, that the first cell's offset reads only as a plain term (its bytes then lie side by
/// side when its width matches) and that no other cell reads. `None` for the item coordinate or
/// when there is none.
pub fn run_coordinate(v: &ViewData) -> Option<usize> {
    let cell = v.cells.first()?;
    (1..v.bounds.len()).rev().find(|&d| {
        !reads(&v.lane, d)
            && !v
                .guards
                .iter()
                .any(|g| reads(&g.linear, d) || index_word_reads(g, d))
            && !index_word_reads(&cell.offset, d)
            && !cell
                .offset
                .linear
                .stride_terms
                .iter()
                .any(|(x, _)| *x == d as u64)
            && !v.cells[1..]
                .iter()
                .any(|c| reads(&c.offset.linear, d) || index_word_reads(&c.offset, d))
    })
}

/// **Whether every item reads the same elements of a port**, as every row of a matmul reads the
/// whole weight: the item coordinate is in no cell, guard or lane, so what holds for item 0 holds
/// for all.
pub fn same_for_every_item(p: &PortData) -> bool {
    let v = &p.view;
    let affine = v
        .cells
        .iter()
        .map(|c| &c.offset)
        .chain(&v.guards)
        .chain(&p.zero);
    v.bounds.len() > 1
        && !reads(&v.lane, 0)
        && !affine
            .into_iter()
            .any(|a| reads(&a.linear, 0) || index_word_reads(a, 0))
}

/// **Whether port `p` never has a member, by the contract itself**: its member count is the number
/// 0, with no word, parameter or coordinate in it. A port that this step alone leaves empty is
/// none.
pub fn never_has_a_member(p: &PortData) -> bool {
    let AffineData { linear, words } = &p.members;
    linear.constant == 0
        && linear.terms.is_empty()
        && linear.stride_terms.is_empty()
        && words.is_empty()
}

/// **Whether two rows of port `p` may end at one member, by the contract itself**: its member count
/// is one word of the row less another and nothing of the row's own place, as for the places of a
/// picture that are computed together. Elsewhere each row of a request reads one more than the row
/// before it, so its count grows with the row.
pub fn ends_by_a_table(p: &PortData) -> bool {
    let AffineData { linear, words } = &p.members;
    let of_the_row = |w: &WordData| reads(&w.index, 0);
    linear.constant == 0
        && linear.terms.is_empty()
        && linear.stride_terms.is_empty()
        && matches!(&words[..], [(1, last), (-1, first)] if of_the_row(last) && of_the_row(first))
}

/// **Whether each row of port `p` reads more than the row before it, by the contract itself**: its
/// member count has the row's own place in it, as where a row of a text reads the places up to its
/// own. Two such rows of one request never end at one member.
pub fn grows_with_its_row(p: &PortData) -> bool {
    p.members
        .linear
        .terms
        .iter()
        .any(|(by, x)| *by > 0 && matches!(x, VarData::Dim(0)))
}

/// Point `pt` of a walk, as the view was written.
fn as_written<'p>(whole: Option<&UnsplitView>, pt: &'p [i64]) -> Cow<'p, [i64]> {
    whole.map_or(Cow::Borrowed(pt), |w| Cow::Owned(w.point(pt)))
}

/// Bytes `start .. end` of a buffer.
pub type Range = (BufferIx, u64, u64);

/// The first points of a view's runs, the coordinate a run moves along (`None`: every run is one
/// point) and its length.
type Firsts = (Vec<Coords>, Option<usize>, i64);

/// Takes a run of a view: its first point, its length, and its cells' bytes.
pub type OnRun<'a> = &'a mut dyn FnMut(&[i64], usize, &[Range]) -> Result<(), String>;

/// Which bytes of a view: see [`view_bytes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Units {
    /// The cells of the points where the guards hold: what a read loads.
    Cells,
    /// The write units of those points: what a write stores.
    WriteUnits,
    /// The index words of every point of the box, whether or not the guards hold: what evaluating
    /// the view loads.
    Words,
}

/// The view evaluator: sizes, arguments and the memory index words are read from.
pub struct Eval<'a> {
    /// The frame's sizes.
    pub sizes: &'a FrameSizes,
    /// The arguments.
    pub args: &'a RealArgs,
    /// Where the index words are read.
    pub mem: &'a ByteMemory,
}

impl Eval<'_> {
    /// The buffer's size in bytes.
    pub fn size(&self, b: BufferIx) -> Result<u64, String> {
        let i = usize::try_from(b.0).map_err(|_| "buffer index")?;
        let (lo, hi) = self
            .sizes
            .spans
            .get(i)
            .ok_or_else(|| format!("no buffer {}", b.0))?;
        u64::try_from(hi - lo).map_err(|_| format!("buffer {} has a negative size", b.0))
    }

    /// `width` bytes at offset `o` of a buffer, inside it.
    fn range(&self, pt: &[i64], b: BufferIx, o: Option<i64>, width: u64) -> Result<Range, String> {
        let o = o.ok_or_else(|| format!("an offset has no value at {pt:?}"))?;
        let size = self.size(b)?;
        match u64::try_from(o) {
            Ok(at) if at <= size && width <= size - at => Ok((b, at, at + width)),
            _ => Err(format!(
                "{width} bytes at {pt:?} leaves buffer {}: offset {o}, size {size}",
                b.0
            )),
        }
    }

    /// Where a cell lies in its buffer at a point.
    pub fn cell(&self, pt: &[i64], c: &CellData) -> Result<Range, String> {
        self.range(
            pt,
            c.buffer,
            affine_at(self.mem, self.args, pt, &c.offset),
            c.width,
        )
    }

    /// Whether every guard holds at a point.
    pub fn holds(&self, pt: &[i64], gs: &[AffineData]) -> Result<bool, String> {
        guards_at(self.mem, self.args, pt, gs)
            .ok_or_else(|| format!("a guard has no value at {pt:?}: an index word is not filled"))
    }

    /// The exclusive upper bound of each coordinate.
    pub fn bounds(&self, v: &ViewData) -> Result<Vec<i64>, String> {
        if v.rank != v.bounds.len() as u64 {
            return Err(format!(
                "a view of rank {} has {} bounds",
                v.rank,
                v.bounds.len()
            ));
        }
        v.bounds
            .iter()
            .map(|b| {
                linear_at(self.args, &[], b).ok_or_else(|| "a bound reads a coordinate".into())
            })
            .collect()
    }

    /// Calls `f` at every point below `bounds` where `guards` hold, in lexicographic order, without
    /// walking the points the guards rule out ([`guarded_points`]).
    pub fn guarded(
        &self,
        bounds: &[i64],
        guards: &[AffineData],
        f: &mut dyn FnMut(&[i64]) -> Result<(), String>,
    ) -> Result<(), String> {
        guarded_points(bounds, guards, self.args, self.mem, WALK_CAP)?
            .iter()
            .try_for_each(|pt| f(&pt.x))
    }

    /// **The bytes of cell `c` along a stretch**: those of its first point, and how far they are
    /// from each point to the next. With `run`, a coordinate that no guard reads and how many
    /// values it has, the cell's bytes at a point are those of all of them; `None` where these are
    /// no one range. The cell goes evenly along both, so its two ends say whether it stays in its
    /// buffer.
    fn strip(
        &self,
        c: &CellData,
        s: &PointStretch,
        run: Option<(usize, i64)>,
    ) -> Result<Option<(Range, i64)>, String> {
        let run = run.filter(|(d, _)| reads(&c.offset.linear, *d));
        let at = |pt: &[i64]| -> Result<Option<Range>, String> {
            let first = self.cell(pt, c)?;
            let Some((d, n)) = run else {
                return Ok(Some(first));
            };
            let mut end = pt.to_vec();
            end[d] = n - 1;
            let last = self.cell(&end, c)?;
            let side_by_side = last.1.checked_sub(first.1)
                == u64::try_from(n - 1)
                    .ok()
                    .and_then(|k| k.checked_mul(c.width));
            Ok(side_by_side.then_some((c.buffer, first.1, last.2)))
        };
        let (Some(a), Some(z)) = (at(&s.at)?, at(&s.point(s.n - 1))?) else {
            return Ok(None);
        };
        let far =
            i64::try_from(i128::from(z.1) - i128::from(a.1)).map_err(|_| "a buffer past i64")?;
        Ok(Some((a, if s.n > 1 { far / (s.n - 1) } else { 0 })))
    }

    /// Calls `f` with the bytes of cell `c` along a stretch ([`Eval::strip`]): a range where they
    /// lie side by side, else one for each point.
    fn along(
        &self,
        c: &CellData,
        s: &PointStretch,
        run: Option<(usize, i64)>,
        f: &mut dyn FnMut(Range),
    ) -> Result<(), String> {
        if let Some((a, by)) = self.strip(c, s, run)? {
            return each_range(a, by, s.n, f);
        }
        let (d, n) = run.ok_or("a cell of one range")?;
        apart(s.n.unsigned_abs().saturating_mul(n.unsigned_abs()))?;
        for k in 0..s.n {
            let mut pt = s.point(k);
            for x in 0..n {
                pt[d] = x;
                f(self.cell(&pt, c)?);
            }
        }
        Ok(())
    }

    /// Calls `f` at the first point of every run of a view, with the run's length and its cells'
    /// bytes. A run is points that differ only in the last coordinate and whose one cell each lie
    /// side by side; with `split`, or where they do not, a run is one point. With `first_item` only
    /// item 0's points are visited, else no point of an item in `but`.
    pub fn runs(
        &self,
        v: &ViewData,
        how: (bool, bool),
        but: &BTreeSet<i64>,
        f: OnRun<'_>,
    ) -> Result<(), String> {
        let whole = self.find_unsplit_view(v)?;
        let v = whole.as_ref().map_or(v, |w| &w.view);
        let (pts, along, n) = self.firsts(v, how, but)?;
        let mut f =
            |pt: &[i64], n: usize, cells: &[Range]| f(&as_written(whole.as_ref(), pt), n, cells);
        pts.iter()
            .try_for_each(|pt| self.run(v, &pt.x, along, n, &mut f))
    }

    /// `v` walked by its blocks, when it lies in whole ones.
    fn find_unsplit_view(&self, v: &ViewData) -> Result<Option<UnsplitView>, String> {
        Ok(UnsplitView::of(v, &self.bounds(v)?))
    }

    /// The first points of the runs of [`Eval::runs`], in order.
    fn firsts(
        &self,
        v: &ViewData,
        (first_item, split): (bool, bool),
        but: &BTreeSet<i64>,
    ) -> Result<Firsts, String> {
        let but = if first_item { &NO_ITEM } else { but };
        let mut bounds = self.bounds(v)?;
        if let (true, Some(items)) = (first_item, bounds.first_mut()) {
            *items = (*items).min(1);
        }
        // The run's coordinate: the last one only the cell's linear offset reads, if any.
        let along = if split { None } else { run_coordinate(v) };
        let (mut pts, mut along, mut n) = (Vec::new(), along, 1);
        if let Some(c) = along {
            n = std::mem::replace(&mut bounds[c], 1);
            if n <= 0 {
                return Ok((pts, None, 1));
            }
            pts = guarded_points_but(&bounds, &v.guards, self.args, self.mem, WALK_CAP, but)?;
            // A run along a coordinate before the last keeps the points in order only when the
            // coordinates after it take one value for each value of the ones before it (a paged
            // view's page and row follow its position).
            if pts.windows(2).any(|w| w[0].x[..c] == w[1].x[..c]) {
                bounds[c] = n;
                (along, n) = (None, 1);
            }
        }
        if along.is_none() {
            pts = guarded_points_but(&bounds, &v.guards, self.args, self.mem, WALK_CAP, but)?;
        }
        Ok((pts, along.filter(|_| n > 1), n))
    }

    /// Calls `f` at the run, or the points where their cells do not lie side by side, that starts
    /// at `pt` ([`Eval::firsts`]).
    fn run(
        &self,
        v: &ViewData,
        pt: &[i64],
        along: Option<usize>,
        n: i64,
        f: OnRun<'_>,
    ) -> Result<(), String> {
        let first = v
            .cells
            .iter()
            .map(|c| self.cell(pt, c))
            .collect::<Result<Vec<Range>, _>>()?;
        let Some(c) = along else {
            return f(pt, 1, &first);
        };
        let mut at = pt.to_vec();
        at[c] = n - 1;
        let (cell, start, end) = (&v.cells[0], first[0].1, self.cell(&at, &v.cells[0])?);
        if end.1.checked_sub(start) == ((n - 1) as u64).checked_mul(cell.width) {
            let mut cells = first.clone();
            cells[0] = (cell.buffer, start, end.2);
            return f(pt, n as usize, &cells);
        }
        for k in 0..n {
            at[c] = k;
            let mut cells = first.clone();
            cells[0] = self.cell(&at, cell)?;
            f(&at, 1, &cells)?;
        }
        Ok(())
    }

    /// The bytes of a view (see [`Units`]), sorted and merged. When only the cells' linear offsets
    /// read the last coordinate, the points along it are one step: two ends of a run are checked,
    /// not every element.
    pub fn bytes(&self, v: &ViewData, units: Units) -> Result<Vec<Range>, String> {
        let whole = UnsplitView::for_bytes(v, &self.bounds(v)?);
        let v = whole.as_ref().map_or(v, |w| &w.view);
        let mut out = Merged::default();
        if units == Units::Words {
            let affine = v
                .guards
                .iter()
                .chain(v.cells.iter().chain(&v.write_units).map(|c| &c.offset));
            let words: Vec<_> = affine.flat_map(|a| &a.words).map(|(_, w)| w).collect();
            // Where a word lies depends on the coordinates that its own index reads: each word is
            // visited once for each of their values, and every other coordinate stays at its first.
            // So a fact that compares two rows is two walks of the rows, not one of their pairs.
            let all = self.bounds(v)?;
            for w in words {
                let bounds: Vec<i64> = all
                    .iter()
                    .enumerate()
                    .map(|(d, &b)| if reads(&w.index, d) { b } else { b.min(1) })
                    .collect();
                each_point(&bounds, &mut |pt| {
                    let i = linear_at(self.args, pt, &w.index)
                        .and_then(|i| i.checked_mul(kind_width(&w.kind) as i64));
                    out.add(self.range(pt, w.buffer, i, kind_width(&w.kind))?);
                    Ok(())
                })?;
            }
            return Ok(out.finish());
        }
        let cells = if units == Units::Cells {
            &v.cells
        } else {
            &v.write_units
        };
        let mut bounds = self.bounds(v)?;
        let rank = bounds.len();
        // A coordinate no guard and no cell reads changes no byte: its first value stands for all
        // (a paged read names every row of the step, and every row reads the same pool cells).
        for (d, b) in bounds.iter_mut().enumerate() {
            let read = |a: &AffineData| reads(&a.linear, d) || index_word_reads(a, d);
            if !v.guards.iter().any(read) && !cells.iter().any(|c| read(&c.offset)) {
                *b = (*b).min(1);
            }
        }
        // A run moves along the last coordinate (not the item) that no guard and no index word
        // reads and that every cell reads only as a plain term: the guards then hold at every value
        // of it, and each cell's bytes along it are one range when its step is the cell's width. A
        // KV write's pool view runs along the element, not along its last coordinate (the row in
        // the page, which a guard ties to the slot), so a row is one range, not 1,024.
        let free = |d: usize| {
            !v.guards
                .iter()
                .any(|g| reads(&g.linear, d) || index_word_reads(g, d))
                && cells.iter().all(|c| {
                    !index_word_reads(&c.offset, d)
                        && !c
                            .offset
                            .linear
                            .stride_terms
                            .iter()
                            .any(|(x, _)| *x == d as u64)
                })
        };
        let run = (1..rank).rev().find(|&d| bounds[d] > 1 && free(d));
        let n = run.map_or(1, |d| std::mem::replace(&mut bounds[d], 1));
        if n <= 0 {
            return Ok(Vec::new());
        }
        let hold: Vec<usize> = (0..rank)
            .filter(|&d| !cells.iter().all(|c| even(&c.offset, d)))
            .collect();
        let run = run.filter(|_| n > 1).map(|d| (d, n));
        // The rows of a request read the same keys: each strip of them is told once, and of those
        // that begin together the longest.
        let mut strips: Vec<([u64; 3], i64, i64)> = vec![];
        // Nor is a row walked that another one of its request reaches past.
        let covered = covered::covered(self, &bounds, &v.guards, cells);
        for s in guarded_stretches(
            &bounds, &v.guards, self.args, self.mem, WALK_CAP, &covered, &hold,
        )? {
            for c in cells {
                match self.strip(c, &s, run)? {
                    Some((a, by)) => strips.push(([a.0 .0, a.1, a.2], by, s.n)),
                    None => self.along(c, &s, run, &mut |r| out.add(r))?,
                }
            }
        }
        strips.sort_unstable();
        let mut taken = 0u64;
        for (k, &([b, start, end], by, n)) in strips.iter().enumerate() {
            if strips
                .get(k + 1)
                .is_none_or(|next| (next.0, next.1) != ([b, start, end], by))
            {
                each_range((BufferIx(b), start, end), by, n, &mut |r| {
                    taken += 1;
                    out.add(r);
                })?;
                apart(taken)?;
            }
        }
        Ok(out.finish())
    }
}

/// Where a walk of a view looks for its points: a box of one value of the coordinate `run`, with
/// that one's number of values, and the coordinates that a stretch has one value of.
struct Boxed {
    bounds: Vec<i64>,
    run: Option<(usize, i64)>,
    hold: Vec<usize>,
}

/// Whether `n` ranges or points of a view may be told one by one: a stretch is one step of the
/// walk, however many it has, and what is made of it has the walk's own limit.
///
/// # Errors
/// More than [`WALK_CAP`].
pub fn apart(n: u64) -> Result<(), String> {
    (n <= WALK_CAP).then_some(()).ok_or_else(|| {
        format!("a view in {n} pieces, one by one, is past the {WALK_CAP} that a walk may take")
    })
}

/// Calls `f` with `n` ranges as long as `a`, from it on, each `by` bytes behind the one before:
/// with one range where they lie side by side.
///
/// # Errors
/// As [`apart`].
fn each_range(a: Range, by: i64, n: i64, f: &mut dyn FnMut(Range)) -> Result<(), String> {
    let (long, far) = (
        a.2 - a.1,
        by.unsigned_abs() * n.saturating_sub(1).unsigned_abs(),
    );
    // The ends of the strip lie in the buffer.
    let first = if by < 0 { a.1 - far } else { a.1 };
    if by == 0 || by.unsigned_abs() == long {
        f((a.0, first, first + far + long));
        return Ok(());
    }
    apart(n.unsigned_abs())?;
    for k in 0..n.unsigned_abs() {
        let start = first + k * by.unsigned_abs();
        f((a.0, start, start + long));
    }
    Ok(())
}

/// Byte ranges, merged as they come and sorted at the end.
#[derive(Default)]
struct Merged(Vec<Range>);

impl Merged {
    fn add(&mut self, r: Range) {
        match self.0.last_mut() {
            Some(l) if l.0 == r.0 && l.1 <= r.1 && r.1 <= l.2 => l.2 = l.2.max(r.2),
            _ => self.0.push(r),
        }
    }

    fn finish(mut self) -> Vec<Range> {
        self.0.sort_unstable_by_key(|r| (r.0 .0, r.1, r.2));
        let mut out = Merged::default();
        self.0.into_iter().for_each(|r| out.add(r));
        out.0
    }
}

/// Calls `f` at every point below `bounds`, in lexicographic order.
fn each_point(
    bounds: &[i64],
    f: &mut dyn FnMut(&[i64]) -> Result<(), String>,
) -> Result<(), String> {
    if bounds.iter().any(|b| *b <= 0) {
        return Ok(());
    }
    let mut pt = vec![0; bounds.len()];
    loop {
        f(&pt)?;
        let Some(k) = (0..pt.len()).rev().find(|&k| pt[k] + 1 < bounds[k]) else {
            return Ok(());
        };
        pt[k] += 1;
        pt[k + 1..].fill(0);
    }
}

/// The bytes of a view at real arguments, sorted and merged; index words are read from `mem`, the
/// memory the event starts from. An error when an access leaves its buffer or an index word is not
/// known.
pub fn view_bytes(
    f: &FrameData,
    v: &ViewData,
    args: &RealArgs,
    mem: &ByteMemory,
    units: Units,
) -> Result<Vec<BufRange>, String> {
    let sizes = frame_sizes(f, &args.ints)
        .map_err(|e| format!("the frame has no sizes at these parameters: {e:?}"))?;
    let found = Eval {
        sizes: &sizes,
        args,
        mem,
    }
    .bytes(v, units)?;
    Ok(found
        .into_iter()
        .map(|(buffer, start, end)| BufRange { buffer, start, end })
        .collect())
}

/// **A run of a view's points**: `n` points from `at` on, the last coordinate moving, whose first
/// cells lie side by side and whose other cells are the same at every one of them; or one point.
#[derive(Debug, PartialEq, Eq)]
pub struct PointRun {
    /// The first point.
    pub at: Coords,
    /// The points.
    pub n: usize,
    /// The bytes of all `n` points' first cells as one range, then each other cell.
    pub cells: Vec<BufRange>,
}

/// The cells of every point of a view where its guards hold, in lexicographic order (the last
/// coordinate moves fastest), as [`PointRun`]s. With `first_item` only item 0's points: all there
/// is to read of a port every item shares.
pub fn view_runs(
    f: &FrameData,
    v: &ViewData,
    args: &RealArgs,
    mem: &ByteMemory,
    first_item: bool,
) -> Result<Vec<PointRun>, String> {
    view_runs_but(f, v, args, mem, first_item, &NO_ITEM)
}

/// [`view_runs`] without the points of the items in `but`, none of which is visited: the input a
/// case's judged items read, where the others' windows are more points than a walk may visit. A
/// port every item shares has item 0's points all the same.
pub fn view_runs_but(
    f: &FrameData,
    v: &ViewData,
    args: &RealArgs,
    mem: &ByteMemory,
    first_item: bool,
    but: &BTreeSet<i64>,
) -> Result<Vec<PointRun>, String> {
    let sizes = frame_sizes(f, &args.ints)
        .map_err(|e| format!("the frame has no sizes at these parameters: {e:?}"))?;
    let eval = Eval {
        sizes: &sizes,
        args,
        mem,
    };
    eval.point_runs(v, first_item, but)
}

/// Whether the points of `found`, one stretch behind the other and each with all values of the
/// coordinate `run`, come in lexicographic order.
fn in_order(found: &[PointStretch], run: Option<(usize, i64)>) -> bool {
    let run = run.filter(|(_, n)| *n > 1).map(|(d, _)| d);
    // Within a stretch the first coordinate that moves has to stand before that one.
    let within = |s: &PointStretch| {
        let first = s.step.iter().position(|x| *x != 0).filter(|_| s.n > 1);
        run.is_none_or(|d| first.is_none_or(|u| u < d))
    };
    let behind = |w: &[PointStretch]| {
        let (last, next) = (w[0].point(w[0].n - 1), &w[1].at);
        last < *next && run.is_none_or(|d| last[..d] != next[..d])
    };
    found.iter().all(within) && found.windows(2).all(behind)
}

/// **[`view_runs`] along stretches too** ([`guarded_stretches`]): `n` points whose first cells lie
/// side by side, though a guard ties the coordinates that move, as the keys of a row do that lie on
/// one page. The points are the same ones, and in the same order. Beside a run stands its last
/// point, but for the coordinate that no guard reads. Along a run each coordinate of `hold` has one
/// value; the coordinate that no guard reads is no such one, as in [`view_runs`].
///
/// # Errors
/// As [`view_runs`].
pub fn view_stretches(
    f: &FrameData,
    v: &ViewData,
    args: &RealArgs,
    mem: &ByteMemory,
    hold: &[usize],
) -> Result<Vec<(PointRun, Coords)>, String> {
    let sizes = frame_sizes(f, &args.ints)
        .map_err(|e| format!("the frame has no sizes at these parameters: {e:?}"))?;
    let eval = Eval {
        sizes: &sizes,
        args,
        mem,
    };
    // One that lies in whole blocks is walked by them.
    if eval.find_unsplit_view(v)?.is_none() && !v.cells.is_empty() {
        let boxed = eval.box_of_stretches(v, hold)?;
        if let Some(found) = eval.stretches(v, &boxed, &NO_ITEM)? {
            return Ok(found);
        }
    }
    let last = |r: PointRun| (Coords { x: r.at.x.clone() }, r);
    Ok(view_runs(f, v, args, mem, false)?
        .into_iter()
        .map(last)
        .map(|(z, r)| (r, z))
        .collect())
}

/// **An item whose points are the first ones of another item's**, in their order: as a row of a
/// request reads the keys that a later row of it reads, up to its own position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nested {
    /// The item.
    pub item: i64,
    /// The one that was walked.
    pub of: i64,
    /// How many of its points.
    pub points: u64,
}

/// The runs of the items that were walked, each with its last point, and the items that were not.
pub type SomeWalked = (Vec<(PointRun, Coords)>, Vec<Nested>);

/// **[`view_stretches`], with each item that is [`Nested`] in another told by that and not
/// walked**: 2,048 rows of one text of 131,072 tokens read the same keys, and where a page has its
/// heads apart those lie in a million pieces. An item that is in neither list has no point.
///
/// # Errors
/// As [`view_stretches`].
pub fn view_stretches_nested(
    f: &FrameData,
    v: &ViewData,
    args: &RealArgs,
    mem: &ByteMemory,
    hold: &[usize],
) -> Result<SomeWalked, String> {
    let sizes = frame_sizes(f, &args.ints)
        .map_err(|e| format!("the frame has no sizes at these parameters: {e:?}"))?;
    let eval = Eval {
        sizes: &sizes,
        args,
        mem,
    };
    if let Some(found) = eval.nested(v, hold)? {
        return Ok(found);
    }
    Ok((view_stretches(f, v, args, mem, hold)?, vec![]))
}

/// **Runs of a view's points, one behind the other at even steps**: `times` of them, each of `n`
/// points as a [`PointRun`]'s, from the point `at` on.
#[derive(Debug, PartialEq, Eq)]
pub struct Strip {
    /// The first point.
    pub at: Coords,
    /// The points of each run.
    pub n: usize,
    /// The runs.
    pub times: usize,
    /// Of the first run the first cells' bytes as one range, then each other cell; each with how
    /// far it is from a run to the next.
    pub cells: Vec<(BufRange, i64)>,
}

/// **[`view_stretches`] without taking a stretch apart, and in no order**: the keys of a row that
/// lie on one page are one strip, though the numbers of a key lie in several places and no key's
/// lie beside the next one's. Strips that lie side by side and go by one value of each coordinate
/// of `hold` are one too, as the heads of a page that have it apart: so a row has a strip for each
/// page there.
///
/// # Errors
/// As [`view_runs`].
pub fn view_strips(
    f: &FrameData,
    v: &ViewData,
    args: &RealArgs,
    mem: &ByteMemory,
    hold: &[usize],
) -> Result<Vec<Strip>, String> {
    let sizes = frame_sizes(f, &args.ints)
        .map_err(|e| format!("the frame has no sizes at these parameters: {e:?}"))?;
    let eval = Eval {
        sizes: &sizes,
        args,
        mem,
    };
    let one = |r: PointRun| Strip {
        at: r.at,
        n: r.n,
        times: 1,
        cells: r.cells.into_iter().map(|c| (c, 0)).collect(),
    };
    let by_points = || {
        Ok(view_runs(f, v, args, mem, false)?
            .into_iter()
            .map(one)
            .collect())
    };
    if eval.find_unsplit_view(v)?.is_some() || v.cells.is_empty() {
        return by_points();
    }
    let Boxed { bounds, run, hold } = eval.box_of_stretches(v, hold)?;
    let found = guarded_stretches(&bounds, &v.guards, args, mem, WALK_CAP, &NO_ITEM, &hold)?;
    // Points that differ in the coordinate `run` alone have the same first cell where it does not
    // read that one: they are no run then, and each is told by itself.
    let runs = run.is_none_or(|(d, n)| n == 1 || reads(&v.cells[0].offset.linear, d));
    let blocks: Vec<&[PointStretch]> = found.chunks(256).collect();
    let taken = AtomicU64::new(0);
    let found = par_map(blocks.len(), 1 << 14, &|b: usize| {
        let mut out = vec![];
        for s in blocks[b] {
            let first = if runs {
                eval.strip(&v.cells[0], s, run)?
            } else {
                None
            };
            let others = v.cells[1..]
                .iter()
                .map(|c| eval.strip(c, s, None))
                .collect::<Result<Option<Vec<_>>, _>>()?;
            let (Some(first), Some(others)) = (first, others) else {
                let mut runs = vec![];
                eval.pieces(v, s, run, &taken, &mut runs)?;
                out.extend(runs.into_iter().map(|r| one(r.0)));
                continue;
            };
            let n = usize::try_from(run.map_or(1, |r| r.1)).map_err(|_| "too many points")?;
            let times = usize::try_from(s.n).map_err(|_| "too many points")?;
            let cells = std::iter::once(first).chain(others);
            let cells = cells
                .map(|((buffer, start, end), by)| (BufRange { buffer, start, end }, by))
                .collect();
            let next = Strip {
                at: Coords { x: s.at.clone() },
                n,
                times,
                cells,
            };
            let beside = |last: &&mut Strip| hold.iter().all(|&d| last.at.x[d] == next.at.x[d]);
            if !out
                .last_mut()
                .filter(beside)
                .is_some_and(|last| last.takes(&next))
            {
                out.push(next);
            }
        }
        Ok::<Vec<Strip>, String>(out)
    });
    let mut out = vec![];
    for strips in found {
        out.extend(strips?);
    }
    Ok(out)
}

impl Strip {
    /// Whether its bytes have no gap: then they are one range.
    fn range(&self) -> Option<BufRange> {
        let [(cell, by)] = &self.cells[..] else {
            return None;
        };
        let (long, more) = (cell.end - cell.start, self.times as u64 - 1);
        (more == 0 || u64::try_from(*by) == Ok(long)).then_some(BufRange {
            end: cell.end + more * long,
            ..*cell
        })
    }

    /// Becomes one strip with `next`, if both are one range and that one begins where this one
    /// ends.
    fn takes(&mut self, next: &Strip) -> bool {
        let (Some(own), Some(new)) = (self.range(), next.range()) else {
            return false;
        };
        if own.buffer != new.buffer || own.end != new.start {
            return false;
        }
        self.n = self.n * self.times + next.n * next.times;
        self.times = 1;
        self.cells = vec![(
            BufRange {
                end: new.end,
                ..own
            },
            0,
        )];
        true
    }
}

impl Eval<'_> {
    /// The box in which [`view_stretches`] looks for the points of `v`.
    fn box_of_stretches(&self, v: &ViewData, hold: &[usize]) -> Result<Boxed, String> {
        let mut bounds = self.bounds(v)?;
        let run = run_coordinate(v).map(|d| (d, std::mem::replace(&mut bounds[d], 1)));
        let uneven = |d: &usize| {
            hold.contains(d) || reads(&v.lane, *d) || !v.cells.iter().all(|c| even(&c.offset, *d))
        };
        let hold: Vec<usize> = (0..bounds.len()).filter(uneven).collect();
        if run.is_some_and(|(_, n)| n <= 0) {
            bounds[0] = 0;
        }
        Ok(Boxed { bounds, run, hold })
    }

    /// See [`view_runs_but`].
    fn point_runs(
        &self,
        v: &ViewData,
        first_item: bool,
        but: &BTreeSet<i64>,
    ) -> Result<Vec<PointRun>, String> {
        let whole = self.find_unsplit_view(v)?;
        let v = whole.as_ref().map_or(v, |w| &w.view);
        let (pts, along, n) = self.firsts(v, (first_item, false), but)?;
        // The threads take the first points a block at a time; the blocks' runs follow each other
        // in the points' order.
        let blocks: Vec<&[Coords]> = pts.chunks(256).collect();
        let found = par_map(blocks.len(), 1 << 14, &|b: usize| {
            let mut out = Vec::with_capacity(blocks[b].len());
            for pt in blocks[b] {
                self.run(v, &pt.x, along, n, &mut |pt, n, cells| {
                    let cells = cells
                        .iter()
                        .map(|&(buffer, start, end)| BufRange { buffer, start, end })
                        .collect();
                    out.push(PointRun {
                        at: Coords {
                            x: as_written(whole.as_ref(), pt).into_owned(),
                        },
                        n,
                        cells,
                    });
                    Ok(())
                })?;
            }
            Ok::<Vec<PointRun>, String>(out)
        });
        let mut out = Vec::new();
        for runs in found {
            out.extend(runs?);
        }
        Ok(out)
    }

    /// The runs of `v` along the stretches of its box, but for the items `but`; `None` where they
    /// do not come in order.
    fn stretches(
        &self,
        v: &ViewData,
        Boxed { bounds, run, hold }: &Boxed,
        but: &BTreeSet<i64>,
    ) -> Result<Option<Vec<(PointRun, Coords)>>, String> {
        let found = guarded_stretches(bounds, &v.guards, self.args, self.mem, WALK_CAP, but, hold)?;
        if !in_order(&found, *run) {
            return Ok(None);
        }
        let blocks: Vec<&[PointStretch]> = found.chunks(256).collect();
        let taken = AtomicU64::new(0);
        let found = par_map(blocks.len(), 1 << 14, &|b: usize| {
            let mut out = vec![];
            for s in blocks[b] {
                self.pieces(v, s, *run, &taken, &mut out)?;
            }
            Ok::<Vec<(PointRun, Coords)>, String>(out)
        });
        let mut out = vec![];
        for runs in found {
            out.extend(runs?);
        }
        Ok(Some(out))
    }

    /// See [`view_stretches_nested`]; `None` where each item has to be walked.
    fn nested(&self, v: &ViewData, hold: &[usize]) -> Result<Option<SomeWalked>, String> {
        if self.find_unsplit_view(v)?.is_some() || v.cells.is_empty() {
            return Ok(None);
        }
        let boxed = self.box_of_stretches(v, hold)?;
        // A run over several items is no item's.
        if !boxed.hold.contains(&0) {
            return Ok(None);
        }
        let mut by = covered::stand_for(self, &boxed.bounds, &v.guards, &v.cells);
        by.retain(|_, by| *by != By::Several);
        if by.is_empty() {
            return Ok(None);
        }
        let but = by.keys().copied().collect();
        // Where the heads of a page lie apart its positions are no stretches in order, and the
        // numbers of each head at each position are a run.
        let found = match self.stretches(v, &boxed, &but)? {
            Some(found) => found,
            None => {
                let last = |r: PointRun| (Coords { x: r.at.x.clone() }, r);
                let runs = self.point_runs(v, false, &but)?.into_iter().map(last);
                runs.map(|(z, r)| (r, z)).collect()
            }
        };
        let unit = boxed.run.map_or(1, |(_, n)| n.unsigned_abs());
        let mut inside: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
        for (item, by) in by {
            if let By::One(of) = by {
                inside.entry(of).or_default().push(item);
            }
        }
        let mut out = vec![];
        for runs in found.chunk_by(|a, b| a.0.at.x[0] == b.0.at.x[0]) {
            let of = runs[0].0.at.x[0];
            let Some(items) = inside.remove(&of) else {
                continue;
            };
            let reached = Reached::of(self, &v.guards, runs, unit)?;
            for item in items {
                let Some(points) = reached.first_ones(self, item)? else {
                    return Ok(None);
                };
                out.push(Nested { item, of, points });
            }
        }
        Ok(Some((found, out)))
    }

    /// The points of `s`, with each value of the coordinate `run`, as few runs as they are.
    fn pieces(
        &self,
        v: &ViewData,
        s: &PointStretch,
        run: Option<(usize, i64)>,
        taken: &AtomicU64,
        out: &mut Vec<(PointRun, Coords)>,
    ) -> Result<(), String> {
        let cells = |pt: &[i64]| {
            v.cells
                .iter()
                .map(|c| self.cell(pt, c))
                .collect::<Result<Vec<Range>, _>>()
        };
        let last = s.point(s.n - 1);
        let same = cells(&s.at)?[1..] == cells(&last)?[1..];
        let mut whole = vec![];
        self.along(&v.cells[0], s, run, &mut |r| whole.push(r))?;
        let n = run
            .map_or(1, |r| r.1)
            .checked_mul(s.n)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or("too many points")?;
        let mut add = |at: Vec<i64>, end: Vec<i64>, n: usize, first: Range, others: &[Range]| {
            let cells = std::iter::once(&first)
                .chain(others)
                .map(|&(buffer, start, end)| BufRange { buffer, start, end });
            out.push((
                PointRun {
                    at: Coords { x: at },
                    n,
                    cells: cells.collect(),
                },
                Coords { x: end },
            ));
        };
        // Side by side and going up: one range as long as all of them.
        let up = self.cell(&s.at, &v.cells[0])?.1;
        if let ([one], true) = (&whole[..], same) {
            if one.1 == up && v.cells[0].width.checked_mul(n as u64) == Some(one.2 - one.1) {
                add(s.at.clone(), last.clone(), n, *one, &cells(&s.at)?[1..]);
                return Ok(());
            }
        }
        // `taken`: the pieces of the view's stretches that were told one by one so far. The numbers
        // of one point along `run` are one piece where they lie side by side, as those of a key;
        // where the first cell does not read that coordinate they are one number many times, and
        // each is told.
        let runs = run.is_none_or(|(d, r)| r == 1 || reads(&v.cells[0].offset.linear, d));
        let told = if runs {
            (whole.len() as u64).max(s.n.unsigned_abs())
        } else {
            n as u64
        };
        apart(
            taken
                .fetch_add(told, Ordering::Relaxed)
                .saturating_add(told),
        )?;
        for k in 0..s.n {
            let pt = s.point(k);
            self.run(
                v,
                &pt,
                run.map(|r| r.0).filter(|_| run.is_some_and(|r| r.1 > 1)),
                run.map_or(1, |r| r.1),
                &mut |pt, n, c| {
                    add(pt.to_vec(), pt.to_vec(), n, c[0], &c[1..]);
                    Ok(())
                },
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;
