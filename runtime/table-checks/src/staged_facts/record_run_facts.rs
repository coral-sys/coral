//! **What a plan's facts say of a list of blocks**, read off their form ([`run_fact`]). A kernel
//! that takes each run of rows in blocks of `B` rows is given a list, one place a block: the run,
//! and which block of the run. The blocks stand run by run, those of run `r` from place `begins[r]`
//! on. Five facts say it all, an equality in two halves, since the plan has no `==`:
//! - [`RunFact::First`]: `begins[0]` is 0;
//! - [`RunFact::Size`]: run `r` has `starts[r + 1] - starts[r]` rows and
//!   `begins[r + 1] - begins[r]` blocks, which is that many rows over `B`, rounded up;
//! - [`RunFact::Place`]: place `b`, from `begins[r]` on and before `begins[r + 1]`, holds `r`, or
//!   it holds `b - begins[r]`;
//! - [`RunFact::Past`]: what a place holds after the last block, at the most;
//! - [`RunFact::Last`]: the last block has a place, said of the last begin, or of each run by its
//!   first block and its rows.
//!
//! **Nothing rests on this file being right.** A fact in another form is not recognized, and then
//! no writer fills its words, so verified startup refuses the plan. What is read here wrongly gives
//! a list that the facts themselves refuse when a record's block is judged.
use coral_plan_ir::data::{AffineData, AssertData, LinearData, VarData, WordData};
use coral_plan_ir::terms::kind_eq;
use vstd::prelude::*;

/// The kinds of facts, in a module of its own: Verus generates undocumented accessors for variants
/// that carry data.
mod kinds {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use coral_plan_ir::data::WordData;
    use vstd::prelude::*;

    verus! {

/// One half of what a plan says of a list of blocks. A word stands for the table that begins at it.
/// `is_upper_half`: of the two halves of an equality, the one that bounds a place's word from
/// above, or that says that a run has blocks enough for its rows.
pub enum RunFact<'a> {
    /// `runs` runs, whose rows start as `starts` says, are cut into blocks of `block` rows, and
    /// those of a run begin at its word of `begins`.
    Size { begins: &'a WordData, starts: &'a WordData, runs: u64, block: u64, is_upper_half: bool },
    /// Every `step`-th word from `column` on, `places` of them, holds the number of the block in
    /// its run (`counts`), or the run, for `runs` runs.
    Place {
        column: &'a WordData,
        step: u64,
        places: u64,
        runs: u64,
        begins: &'a WordData,
        counts: bool,
        is_upper_half: bool,
    },
    /// From the place on that `end` holds, those words hold `past` at the most, or `past` more than
    /// the word `plus`.
    Past {
        column: &'a WordData,
        step: u64,
        places: u64,
        end: &'a WordData,
        past: i64,
        plus: Option<&'a WordData>,
    },
    /// The word is 0: at the most (`is_upper_half`), or at the least.
    First { begins: &'a WordData, is_upper_half: bool },
    /// No block stands after place `most`: said of the last begin, the word `end`, or `by_run`,
    /// whose begins start at `end`.
    Last { end: &'a WordData, by_run: Option<ByRun<'a>>, most: u64 },
    /// A number below 0 is said to be 0 or more: no record meets this.
    Never,
}

/// Of which runs a fact is said by their rows: `runs` of them, whose rows start as `starts` says,
/// in blocks of `block` rows.
pub struct ByRun<'a> {
    /// The rows of a block.
    pub block: u64,
    /// How many runs.
    pub runs: u64,
    /// The first start.
    pub starts: &'a WordData,
}

} // verus!
}
pub(super) use kinds::{ByRun, RunFact};

verus! {

/// `l`, if it is a number.
fn plain(l: &LinearData) -> (r: Option<i64>) {
    if l.terms.is_empty() && l.stride_terms.is_empty() {
        Some(l.constant)
    } else {
        None
    }
}

/// `l`, if it is a number of 1 or more.
fn count(l: &LinearData) -> (r: Option<u64>) {
    match plain(l) {
        Some(n) if n > 0 => Some(n as u64),
        _ => None,
    }
}

/// `(c, d)` if `l` is a number and `c` times coordinate `d`.
fn along(l: &LinearData) -> (r: Option<(i64, u64)>) {
    if l.terms.len() != 1 || !l.stride_terms.is_empty() {
        return None;
    }
    match &l.terms[0].1 {
        VarData::Dim(d) => Some((l.terms[0].0, *d)),
        _ => None,
    }
}

/// `x` is the word after `y` in one table, at the same value of coordinate `d`.
fn follows(x: &WordData, y: &WordData, d: u64) -> (r: bool) {
    let (Some((1, i)), Some((1, j)), Some(next)) = (
        along(&x.index),
        along(&y.index),
        y.index.constant.checked_add(1),
    ) else {
        return false;
    };
    i == d && j == d && x.buffer.0 == y.buffer.0 && kind_eq(&x.kind, &y.kind) && x.index.constant
        == next
}

/// Where `ws` has `c` times a word less the word before it: the place of the earlier one, and `c`.
/// From place `from` on.
fn difference(ws: &[(i64, WordData)], from: usize) -> (r: Option<(usize, i64)>)
    ensures
        r matches Some(x) ==> x.0 < ws@.len(),
{
    let mut k: usize = from;
    while k < ws.len()
        decreases ws@.len() - k,
    {
        let mut i: usize = 0;
        while i < ws.len()
            invariant
                k < ws@.len(),
            decreases ws@.len() - i,
        {
            if follows(&ws[i].1, &ws[k].1, 0) && 0i64.checked_sub(ws[k].0) == Some(ws[i].0) {
                return Some((k, ws[i].0));
            }
            i += 1;
        }
        k += 1;
    }
    None
}

/// `B * (begins[r + 1] - begins[r]) - (starts[r + 1] - starts[r])` is 0 or more, or it is less than
/// `B`, for each of a number of runs.
fn size_fact<'a>(bounds: &'a [LinearData], a: &'a AffineData) -> (r: Option<RunFact<'a>>) {
    let ws = a.words.as_slice();
    if bounds.len() != 1 || ws.len() != 4 {
        return None;
    }
    let (runs, said) = (count(&bounds[0])?, plain(&a.linear)?);
    let one = difference(ws, 0)?;
    let two = difference(ws, one.0 + 1)?;
    let (begins, starts) = if one.1 == 1 || one.1 == -1 {
        (two, one)
    } else {
        (one, two)
    };
    let (is_upper_half, block) = if begins.1 > 1 && starts.1 == -1 && said == 0 {
        (true, begins.1)
    } else if begins.1 < -1 && begins.1 > i64::MIN && starts.1 == 1 && said == -begins.1 - 1 {
        (false, -begins.1)
    } else {
        return None;
    };
    Some(
        RunFact::Size {
            begins: &ws[begins.0].1,
            starts: &ws[starts.0].1,
            runs,
            block: block as u64,
            is_upper_half,
        },
    )
}

/// The last block has a place: `n - w` is 0 or more, or
/// `n * B - B * begins[r] - (starts[r + 1] - starts[r])` is, for each of a number of runs.
fn last_fact<'a>(bounds: &'a [LinearData], a: &'a AffineData) -> (r: Option<RunFact<'a>>) {
    let (ws, said) = (a.words.as_slice(), count(&a.linear)?);
    if bounds.is_empty() {
        return if ws.len() == 1 && ws[0].0 == -1 && plain(&ws[0].1.index).is_some() {
            Some(RunFact::Last { end: &ws[0].1, by_run: None, most: said })
        } else {
            None
        };
    }
    if bounds.len() != 1 || ws.len() != 3 {
        return None;
    }
    let (runs, (at, less)) = (count(&bounds[0])?, difference(ws, 0)?);
    if less != -1 {
        return None;
    }
    let mut i: usize = 0;
    while i < ws.len()
        invariant
            at < ws@.len(),
        decreases ws@.len() - i,
    {
        let (c, w) = (ws[i].0, &ws[i].1);
        if c < -1 && c > i64::MIN && along(&w.index) == Some((1, 0)) {
            let block = (0 - c) as u64;
            return if said % block == 0 {
                Some(
                    RunFact::Last {
                        end: w,
                        by_run: Some(ByRun { block, runs, starts: &ws[at].1 }),
                        most: said / block,
                    },
                )
            } else {
                None
            };
        }
        i += 1;
    }
    None
}

/// Whether two words are one, at the same coordinates.
fn same_word(x: &WordData, y: &WordData) -> (r: bool) {
    let one = match (along(&x.index), along(&y.index)) {
        (Some((c, d)), Some((e, f))) => c == e && d == f,
        _ => false,
    };
    one && x.buffer.0 == y.buffer.0 && kind_eq(&x.kind, &y.kind) && x.index.constant
        == y.index.constant
}

/// The word `w` if `a` is `s * b + n + c * w`, with `b` a coordinate.
fn against(a: &AffineData, b: u64, s: i64, n: i64, c: i64) -> (r: Option<&WordData>) {
    match along(&a.linear) {
        Some((t, d)) if t == s && d == b && a.linear.constant == n && a.words.len() == 1
            && a.words[0].0 == c => Some(&a.words[0].1),
        _ => None,
    }
}

/// Place `b` of the list, from `begins[r]` on and before `begins[r + 1]`, holds `r`, or it holds
/// `b - begins[r]`: at the most, or at the least.
fn place_fact<'a>(bounds: &'a [LinearData], guards: &'a [AffineData], a: &'a AffineData) -> (r:
    Option<RunFact<'a>>) {
    if bounds.len() != 2 || guards.len() != 2 || a.words.is_empty() || a.words.len() > 2
        || a.linear.constant != 0 {
        return None;
    }
    // The first guard says `begins[r] <= b`, the second `b < begins[r + 1]`. That names both
    // coordinates.

    let b = along(&guards[0].linear)?.1;
    let (begins, next) = (against(&guards[0], b, 1, 0, -1)?, against(&guards[1], b, -1, -1, 1)?);
    let run = along(&begins.index)?.1;
    if b > 1 || run > 1 || b == run || !follows(next, begins, run) {
        return None;
    }
    let (places, runs) = (count(&bounds[b as usize])?, count(&bounds[run as usize])?);
    let (sign, held) = along(&a.linear)?;
    if sign != 1 && sign != -1 {
        return None;
    }
    // The run is held alone, the block with the word of the begins beside it. Each word stands
    // against the coordinate.

    let (column, counts) = if a.words.len() == 1 {
        (&a.words[0], false)
    } else if same_word(&a.words[1].1, begins) {
        (&a.words[0], true)
    } else if same_word(&a.words[0].1, begins) {
        (&a.words[1], true)
    } else {
        return None;
    };
    let (minus, own) = (
        0 - sign,
        if counts {
            b
        } else {
            run
        },
    );
    let whole = held == own && a.words[0].0 == minus && a.words[a.words.len() - 1].0 == minus;
    match along(&column.1.index) {
        Some((step, d)) if whole && step > 0 && d == b => Some(
            RunFact::Place {
                column: &column.1,
                step: step as u64,
                places,
                runs,
                begins,
                counts,
                is_upper_half: sign == 1,
            },
        ),
        _ => None,
    }
}

/// A place of the list from the one on that a word holds has a number at the most, or as much more
/// than another word.
fn past_fact<'a>(bounds: &'a [LinearData], guards: &'a [AffineData], a: &'a AffineData) -> (r:
    Option<RunFact<'a>>) {
    if bounds.len() != 1 || guards.len() != 1 || a.words.is_empty() || a.words.len() > 2 {
        return None;
    }
    let g = &guards[0];
    if g.words.len() != 1 || g.words[0].0 != -1 || plain(&g.words[0].1.index).is_none()
        || g.linear.constant != 0 {
        return None;
    }
    let (places, past) = (count(&bounds[0])?, plain(&a.linear)?);
    let first = along(&a.words[0].1.index).is_some();
    let (column, plus) = if a.words.len() == 1 {
        (&a.words[0], None)
    } else if first {
        (&a.words[0], Some(&a.words[1]))
    } else {
        (&a.words[1], Some(&a.words[0]))
    };
    match (along(&g.linear), along(&column.1.index)) {
        (Some((1, 0)), Some((step, 0))) if step > 0 && column.0 == -1 => {
            let plus = match plus {
                Some(w) => if w.0 == 1 && plain(&w.1.index).is_some() {
                    Some(&w.1)
                } else {
                    return None;
                },
                None => None,
            };
            Some(
                RunFact::Past {
                    column: &column.1,
                    step: step as u64,
                    places,
                    end: &g.words[0].1,
                    past,
                    plus,
                },
            )
        },
        _ => None,
    }
}

/// What fact `a` says of a list of blocks, if it is in one of these forms; or that no record meets
/// it.
pub(super) fn run_fact(a: &AssertData) -> (r: Option<RunFact<'_>>) {
    let (rank, bounds, guards, conclusion) = match a {
        AssertData::AllHold { rank, bounds, guards, conclusion } => (
            rank,
            bounds,
            guards,
            conclusion,
        ),
        _ => return None,
    };
    let (bounds, guards) = (bounds.as_slice(), guards.as_slice());
    if *rank != bounds.len() as u64 {
        return None;
    }
    if bounds.is_empty() && guards.is_empty() && conclusion.words.is_empty() {
        return match plain(&conclusion.linear) {
            Some(n) if n < 0 => Some(RunFact::Never),
            _ => None,
        };
    }
    if bounds.is_empty() && guards.is_empty() {
        let (sign, w) = (conclusion.words[0].0, &conclusion.words[0].1);
        let first = conclusion.words.len() == 1 && plain(&conclusion.linear) == Some(0) && plain(
            &w.index,
        ).is_some();
        return if first && (sign == 1 || sign == -1) {
            Some(RunFact::First { begins: w, is_upper_half: sign == -1 })
        } else {
            last_fact(bounds, conclusion)
        };
    }
    if !guards.is_empty() {
        match place_fact(bounds, guards, conclusion) {
            None => past_fact(bounds, guards, conclusion),
            found => found,
        }
    } else {
        match size_fact(bounds, conclusion) {
            None => last_fact(bounds, conclusion),
            found => found,
        }
    }
}

} // verus!
