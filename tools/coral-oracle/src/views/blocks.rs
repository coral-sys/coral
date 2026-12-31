//! **Views in blocks, walked by the block.** An element whose cells lie in blocks (a code, and the
//! scale that 128 codes share) has a pair of coordinates more, its block and its place in it, and
//! two guards that say `element == size * block + place` (`coral_plan_analysis::blocks`). Walked as
//! it stands, such a view gives one point an element: a layer's experts have 537 million.
//!
//! [`Whole::of`] takes the split coordinates out: each is `size * block + place` wherever it
//! stands, its guards hold by that, and the blocks and places are free. The points are the same and
//! come in the same order; a run then goes along the places of a block, whose codes lie side by
//! side and whose other cells do not move. A view that is not split so to the last pair is left as
//! it is.
use super::reads;
use coral_plan_ir::data::{AffineData, LinearData, VarData, ViewData};

/// `of == size * block + place`, and the place is the coordinate after the block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Split {
    of: usize,
    block: usize,
    size: i64,
}

/// A view without its split coordinates, which stay in their places with the one value 0.
pub(super) struct UnsplitView {
    /// The view, whose split coordinates have the one value 0.
    pub(super) view: ViewData,
    splits: Vec<Split>,
}

/// Coordinate `d`'s factor in `l`, when it stands there as plain terms alone.
fn factor(l: &LinearData, d: usize) -> i64 {
    l.terms
        .iter()
        .filter(|(_, v)| matches!(v, VarData::Dim(x) if *x == d as u64))
        .map(|(c, _)| c)
        .sum()
}

/// Whether guard `g` says `sign * (of - size * block - place) >= 0` and nothing else.
fn says(g: &AffineData, s: Split, sign: i64) -> bool {
    let want = [
        (s.of, sign),
        (s.block, -sign * s.size),
        (s.block + 1, -sign),
    ];
    let l = &g.linear;
    let plain = l.terms.iter().all(|(c, v)| {
        *c == 0 || matches!(v, VarData::Dim(x) if want.iter().any(|w| w.0 as u64 == *x))
    });
    l.constant == 0
        && g.words.is_empty()
        && l.stride_terms.is_empty()
        && plain
        && want.iter().all(|&(d, c)| factor(l, d) == c)
}

/// `l` with the split coordinate written out.
fn written_out(l: &mut LinearData, s: Split) -> Option<()> {
    if l.stride_terms.iter().any(|(d, _)| *d == s.of as u64) {
        return None;
    }
    let c = factor(l, s.of);
    l.terms
        .retain(|(_, v)| !matches!(v, VarData::Dim(x) if *x == s.of as u64));
    if c != 0 {
        l.terms
            .push((c.checked_mul(s.size)?, VarData::Dim(s.block as u64)));
        l.terms.push((c, VarData::Dim(s.block as u64 + 1)));
    }
    Some(())
}

impl UnsplitView {
    /// View `v`, whose bounds are `bounds` at the case, without its split coordinates; `None` when
    /// it is not one in whole blocks.
    pub(super) fn of(v: &ViewData, bounds: &[i64]) -> Option<UnsplitView> {
        // (item, member, element), then pairs: the item says whose the points are, so it is not
        // taken apart.
        let (whole, element) = UnsplitView::taken_apart(v, bounds, 2)?;
        let mut step = 1;
        for d in (2..bounds.len())
            .rev()
            .filter(|d| !whole.splits.iter().any(|s| s.of == *d))
        {
            if !reads(&element, d) || factor(&element, d) != step {
                return None;
            }
            step *= bounds[d];
        }
        (step == bounds[2]).then_some(whole)
    }

    /// **[`Whole::of`] for the bytes of a view alone**, where nobody asks for the item or the order
    /// of a point: the first coordinate may be split too. A launch reads a matrix by its rows, and
    /// those of all experts are 539 million codes in blocks of 128 by 128.
    pub(super) fn for_bytes(v: &ViewData, bounds: &[i64]) -> Option<UnsplitView> {
        UnsplitView::taken_apart(v, bounds, 0).map(|(whole, _)| whole)
    }

    /// `v` without the coordinates that its pairs split, each `from` or a later one, and what the
    /// element is of the free coordinates.
    fn taken_apart(v: &ViewData, bounds: &[i64], from: usize) -> Option<(UnsplitView, LinearData)> {
        if v.cells.len() < 2
            || bounds.len() < 5
            || bounds.len().is_multiple_of(2)
            || bounds.iter().any(|b| *b <= 0)
        {
            return None;
        }
        let (mut view, mut splits) = (v.clone(), Vec::new());
        for block in (3..bounds.len()).step_by(2) {
            let size = bounds[block + 1];
            let split = |of: usize| Split { of, block, size };
            let of = (from..block).find(|&of| {
                [1, -1]
                    .iter()
                    .all(|sign| view.guards.iter().any(|g| says(g, split(of), *sign)))
            })?;
            // Whole blocks alone: past the end of the coordinate the guards would leave places out.
            if size.checked_mul(bounds[block]) != Some(bounds[of])
                || splits.iter().any(|s: &Split| s.of == of)
            {
                return None;
            }
            splits.push(split(of));
        }
        view.guards
            .retain(|g| !splits.iter().any(|s| says(g, *s, 1) || says(g, *s, -1)));
        // What the element is of the free coordinates: it must count them as an odometer does, or
        // the order would be another.
        let mut element = LinearData {
            constant: 0,
            terms: vec![(1, VarData::Dim(2))],
            stride_terms: vec![],
        };
        for s in &splits {
            let guards = view.guards.iter_mut();
            let cells = view
                .cells
                .iter_mut()
                .chain(&mut view.write_units)
                .map(|c| &mut c.offset);
            for a in guards.chain(cells) {
                written_out(&mut a.linear, *s)?;
                a.words
                    .iter_mut()
                    .try_for_each(|(_, w)| written_out(&mut w.index, *s))?;
            }
            written_out(&mut view.lane, *s)?;
            written_out(&mut element, *s)?;
            view.bounds[s.of] = LinearData {
                constant: 1,
                terms: vec![],
                stride_terms: vec![],
            };
        }
        Some((UnsplitView { view, splits }, element))
    }

    /// The point of the view as it was written that `at`, a point of this one, stands for.
    pub(super) fn point(&self, at: &[i64]) -> Vec<i64> {
        let mut x = at.to_vec();
        for s in self.splits.iter().rev() {
            x[s.of] = s.size * x[s.block] + x[s.block + 1];
        }
        x
    }
}

#[cfg(test)]
#[path = "blocks_tests.rs"]
mod tests;
