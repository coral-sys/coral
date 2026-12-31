//! **Results that rest on one number each**, for a unit that rounds its rows to codes with a scale
//! for each group ([`Unit::group`]).
//!
//! The plain mistakes of such a rounding move each number by a part of a code: another form of the
//! scale, codes toward zero, one scale for a whole row where a group is many thousand times smaller
//! than another. In a sum of hundreds such moves cancel, and the judge adds up what each term may
//! be off by, so over a model's own weights nobody sees them.
//!
//! So one expert's matrices are written anew for one launch: **the model's own numbers, one in each
//! row of a matrix and 0 beside it, whole blocks of them times a power of two**. Their codes stay
//! what they were. It is the first routed expert or the shared one, 3 million numbers of a port
//! that holds 800.
use super::*;
use crate::oracle::quant::{quantized, reach, Quant};
use crate::oracle::Term;

/// How much smaller the small groups are than the first one: by the scale of that one their numbers
/// get the code of 0. That is so from 448 * 2^10, about 2^19, on, where they are under half the
/// smallest code; the rest, about nine times, is for a first group that is smaller than the others
/// over a model's weights.
const FAR: f64 = (1u64 << 22) as f64;

/// By what share of itself one rounding to 16 bits may move a number, twice over.
const ROUNDED: f64 = 1.0 / 128.0;

/// The largest number of a code: a group's scale is its largest number over this one.
const TOP: f64 = 448.0;

/// **A group's largest number and all its others**, times a power of two. By the scale 240 / 448
/// the others are 140, so the code of 144; toward zero they get that of 128, and by the least power
/// of two above that scale they are 75 and get 72: a ninth and a fifteenth less. No middle of two
/// codes is within a fortieth of 140.
const LARGEST: f64 = 240.0;
const OTHERS: f64 = 75.0;

/// One set: the row, the routed experts and their weights, and what is written to ports for it.
pub(super) struct Small {
    pub x: Vec<f64>,
    pub ids: Vec<usize>,
    pub weights: Vec<f64>,
    pub put: Vec<(usize, PortNumbers)>,
}

/// A set's name, and the set or why these weights give none.
pub(super) type Named = (&'static str, Result<Small, String>);

/// How the unit rounds its inner numbers: how many share a scale, and the operator's word for how
/// that is made.
#[derive(Clone, Copy)]
struct Groups {
    size: usize,
    form: u64,
}

/// What makes a set: the groups, and whether it is the shared expert's.
type Make = fn(&Ports, &dyn Unit, Groups, bool) -> Result<Small, String>;

const SETS: [(&str, Make, bool); 6] = [
    ("one-number-of-the-row", row, false),
    ("one-number-inside", inside, false),
    ("one-number-off-its-code", unrounded, false),
    ("shared-one-number-of-the-row", row, true),
    ("shared-one-number-inside", inside, true),
    ("shared-one-number-off-its-code", unrounded, true),
];

/// The set of a unit whose inner numbers have a larger least magnitude than its row, for a routed
/// expert and for the shared one.
const UNDER: [(&str, Make, bool); 2] = [
    ("one-number-under-the-least", under_the_least, false),
    ("shared-one-number-under-the-least", under_the_least, true),
];

/// **Three sets for a routed expert and three for the shared one**: the result rests on the row's
/// rounding, on that of the inner numbers, or on an inner number that shows whether it is rounded
/// at all. Where the inner numbers have a least magnitude of their own (form 2), one more each: a
/// number that small. `codes`: the word for how the inner numbers' scales are made; none for a unit
/// that rounds to no codes. One that does and whose rows are one group, or that does not say how
/// large a group is, has each set by its name and why there is none.
pub(super) fn sets(of: &Ports, unit: &dyn Unit, codes: Option<u64>) -> Vec<Named> {
    let s = of.sizes;
    let Some(form) = codes else { return vec![] };
    let group = match unit.group(of.routed[0].0) {
        None => Err("the unit does not say how many numbers share a scale".to_string()),
        Some(size) if size > 0 && size < s.hidden.min(s.inner) => Ok(Groups { size, form }),
        Some(group) => Err(format!(
            "{group} numbers share a scale, and a row has {} and {} inside: no second group is in it",
            s.hidden, s.inner
        )),
    };
    let under: &[_] = if form == 2 { &UNDER } else { &[] };
    let all = SETS.iter().chain(under);
    let asked = all.filter(|(_, _, shared)| s.shared || !shared);
    asked
        .map(|(name, make, shared)| {
            (
                *name,
                group
                    .clone()
                    .and_then(|group| make(of, unit, group, *shared)),
            )
        })
        .collect()
}

/// `matrix`, whose rows have `width` numbers, with one number left in each row: the largest of a
/// few, which move on evenly from column `from` in the first row to the last column in the last.
fn one_each(matrix: &mut [f32], width: usize, from: usize) {
    let (rows, few) = (matrix.len() / width, 8.min(width - from));
    for (r, row) in matrix.chunks_exact_mut(width).enumerate() {
        let first = from + r * (width - from - few) / (rows - 1).max(1);
        let size = |c: &usize| row[*c].abs();
        let kept = (first..first + few)
            .max_by(|a, b| size(a).total_cmp(&size(b)))
            .unwrap_or(first);
        row.iter_mut()
            .enumerate()
            .filter(|(c, _)| *c != kept)
            .for_each(|(_, w)| *w = 0.0);
    }
}

/// The row in which every number but the first of its group is [`OTHERS`], those from column
/// `small` on `1 / FAR` as large, by the power of two that gives `gate` its size.
fn even_row(gate: &[f32], width: usize, group: usize, small: usize) -> Vec<f64> {
    let sign = |c: usize| if c.is_multiple_of(3) { 1.0 } else { -1.0 };
    let one = |c: usize| {
        let size = if c.is_multiple_of(group) {
            LARGEST
        } else {
            OTHERS
        };
        sign(c) * size * if c < small { 1.0 } else { 1.0 / FAR }
    };
    let x: Vec<f64> = (0..width).map(one).collect();
    let gates = times(gate, &x);
    let size = (gates.iter().map(|g| g * g).sum::<f64>() / gates.len() as f64).sqrt();
    let by = if size > 0.0 {
        (GATES / size).log2().round().exp2()
    } else {
        1.0
    };
    x.into_iter().map(|x| x * by).collect()
}

/// **A result that rests on the row's rounding**: the first group of the row is large and neither
/// first product reads it; the others give gates of the usual size.
fn row(of: &Ports, unit: &dyn Unit, groups: Groups, shared: bool) -> Result<Small, String> {
    let group = groups.size;
    let s = of.sizes;
    let mut own = of.expert(unit, if shared { s.experts } else { 0 })?;
    for matrix in [&mut own.gate, &mut own.up] {
        one_each(matrix, s.hidden, group);
        matrix.iter_mut().for_each(|w| *w *= FAR as f32);
    }
    one_each(&mut own.down, s.inner, 0);
    let x = even_row(&own.gate, s.hidden, group, group);
    // The last of the row's experts counts alone here, the first in the other set.
    written(of, shared, x, s.chosen - 1, own)
}

/// **A result that rests on one inner number**: the first group of inner numbers is large, by the
/// matrix of up. The last product reads one number of another group alone, that which the three
/// mistakes of its code all move farthest out of what a right kernel may give. The scale is one as
/// computed: no served unit has a power of two here.
fn inside(of: &Ports, unit: &dyn Unit, groups: Groups, shared: bool) -> Result<Small, String> {
    let group = groups.size;
    let s = of.sizes;
    let mut own = of.expert(unit, if shared { s.experts } else { 0 })?;
    one_each(&mut own.gate, s.hidden, 0);
    one_each(&mut own.up, s.hidden, 0);
    own.up[..group * s.hidden]
        .iter_mut()
        .for_each(|w| *w *= FAR as f32);
    let x = even_row(&own.gate, s.hidden, group, s.hidden);
    // What the last product reads, by the unit's own steps up to it.
    let codes = rounded(&x, group, 0)?;
    let (mut numbers, mut moved) = (vec![], vec![]);
    for (g, u) in times(&own.gate, &codes)
        .into_iter()
        .zip(times(&own.up, &codes))
    {
        let open = 1.0 / (1.0 + (-g).exp());
        numbers.push(g * open * u);
        // Three roundings, and that of the gate's number, which the function behind it makes larger
        // or smaller.
        moved.push((g * open * u).abs() * ROUNDED * (3.0 + (1.0 + g * (1.0 - open)).abs()));
    }
    let read = |c: usize| own.down.iter().skip(c).step_by(s.inner).any(|w| *w != 0.0);
    let at = farthest(&numbers, &moved, groups, &read)?;
    own.down
        .iter_mut()
        .enumerate()
        .filter(|(i, _)| i % s.inner != at)
        .for_each(|(_, w)| *w = 0.0);
    written(of, shared, x, 0, own)
}

/// `x` as codes times scales, a scale for each `group`.
fn rounded(x: &[f64], group: usize, scale_form: u64) -> Result<Vec<f64>, String> {
    let q = Quant {
        places: 1,
        width: x.len(),
        group,
        scale_form,
        least: crate::oracle::quant::LEAST_POWER,
    };
    Ok(quantized(
        q,
        Term {
            values: x,
            bounds: &[],
        },
    )?
    .values)
}

/// **The one of the inner `numbers` behind the first group that shows three mistakes of its code
/// best**: the other form of the scale, codes toward zero, and one scale for the whole row. `moved`
/// says what a right kernel may have each number off by, and `read` whether the last product reads
/// it at all.
///
/// What `moved` says is wide, so the best number may stay within it by the first two mistakes:
/// whether a row shows them is the judge's to say. By the third it is far outside.
///
/// # Errors
/// The last product reads no number behind the first group.
fn farthest(
    numbers: &[f64],
    moved: &[f64],
    Groups { size: group, form }: Groups,
    read: &dyn Fn(usize) -> bool,
) -> Result<usize, String> {
    let width = numbers.len();
    let [right, other] = [rounded(numbers, group, form)?, rounded(numbers, group, 1)?];
    let of_row = rounded(numbers, width, form)?;
    // A number beside the middle of two codes may get either from a right kernel: there the
    // mistakes hide.
    let may = reach(
        Quant {
            places: 1,
            width,
            group,
            scale_form: form,
            least: crate::oracle::quant::LEAST_POWER,
        },
        numbers,
        moved,
    )?;
    let scales = numbers
        .chunks_exact(group)
        .map(|g| g.iter().fold(0.0f64, |m, v| m.max(v.abs())) / TOP);
    let of_group: Vec<f64> = scales.flat_map(|s| std::iter::repeat_n(s, group)).collect();
    let how_far = |c: usize| {
        let (v, right) = (numbers[c], right[c]);
        // Toward zero a number moves where its own code lies above it, to the code below: a code
        // has four digits.
        let one = ((right.abs() / of_group[c] * 0.999).log2().floor() - 3.0).exp2() * of_group[c];
        let toward_zero = if right.abs() > v.abs() {
            (right.abs() - one).copysign(right)
        } else {
            right
        };
        let room = may.within[c] + v.abs() * ROUNDED;
        let wrong =
            [other[c], toward_zero, of_row[c]].map(|wrong| (wrong - may.middle[c]).abs() / room);
        wrong.into_iter().fold(f64::INFINITY, f64::min)
    };
    let far = (group..width)
        .filter(|c| read(*c))
        .map(|c| (how_far(c), c))
        .filter(|(far, _)| far.is_finite());
    let best = far.max_by(|a, b| a.0.total_cmp(&b.0));
    best.map(|(_, at)| at)
        .ok_or_else(|| "the last product reads no inner number behind the first group".into())
}

/// The number of a gate at which its function is least: there the gate's own rounding moves the
/// result by next to nothing.
const LEAST: f64 = -1.278_464_5;

/// Of two inner numbers of a group, how large the smaller one is as a share of the larger, 448 by
/// the group's scale: 1.4 times the smallest code, 2^-9. The next code is twice that one, so the
/// middle is at 1.5; what a right kernel may have the two off by brings it to 1.44 at the most.
const OFF: f64 = 1.4 / 512.0 / TOP;

/// **A result that rests on one inner number far from its code, and not at a middle**: a kernel
/// that leaves the rounding out is off by 40 per cent, a right one by a few. A model's weights give
/// no such number but by chance, so two inner numbers are made, all others being 0: the larger
/// gives the group its scale. The row has four numbers, one for each gate and one for each number
/// that a gate serves. That of the larger one stands alone in its group, so it is any number that
/// is asked for, and sets the two apart.
///
/// # Errors
/// Matrices without two rows for it.
fn unrounded(of: &Ports, unit: &dyn Unit, groups: Groups, shared: bool) -> Result<Small, String> {
    let group = groups.size;
    let s = of.sizes;
    let mut own = of.expert(unit, if shared { s.experts } else { 0 })?;
    let at = |matrix: &[f32], row: usize, column: usize| f64::from(matrix[row * s.hidden + column]);
    // The column of a row's largest number in one group of the row, but for the columns that are
    // taken.
    let largest = |matrix: &[f32], row: usize, of: usize, taken: &[usize]| {
        let free = (of * group..(of + 1) * group)
            .filter(|c| !taken.contains(c) && at(matrix, row, *c) != 0.0);
        free.max_by(|a, b| {
            at(matrix, row, *a)
                .abs()
                .total_cmp(&at(matrix, row, *b).abs())
        })
    };
    let four = |large: usize, small: usize| {
        let gate = largest(&own.gate, large, 0, &[])?;
        let its = largest(&own.gate, small, 0, &[gate])?;
        let served = largest(&own.up, small, 0, &[gate, its])?;
        Some([
            (large, gate),
            (small, its),
            (small, served),
            (large, largest(&own.up, large, 1, &[])?),
        ])
    };
    let read = |c: &usize| own.down.iter().skip(*c).step_by(s.inner).any(|w| *w != 0.0);
    let found = (0..group).filter(read).find_map(|small| {
        (0..group)
            .filter(|r| *r != small)
            .find_map(|r| four(r, small))
    });
    let [gate, its, served, far] =
        found.ok_or("no two rows of its matrices have the numbers for it")?;
    let mut x = vec![0.0; s.hidden];
    x[gate.1] = LEAST / at(&own.gate, gate.0, gate.1);
    x[its.1] = LEAST / at(&own.gate, its.0, its.1);
    x[served.1] = x[gate.1].abs().max(x[its.1].abs()) / 2.0;
    x.iter_mut().for_each(|x| *x = stored(*x));
    // What the first products read of these three: their codes.
    let codes = rounded(&x, group, 0)?;
    let of_gate = |(row, column): (usize, usize)| {
        let g = at(&own.gate, row, column) * codes[column];
        g / (1.0 + (-g).exp())
    };
    let small = (of_gate(its) * at(&own.up, served.0, served.1) * codes[served.1]).abs();
    x[far.1] = stored(small / OFF / (of_gate(gate) * at(&own.up, far.0, far.1)).abs());
    if !x[far.1].is_normal() {
        return Err("the numbers of two of its rows lie too far apart for it".into());
    }
    for (matrix, kept) in [(&mut own.gate, [gate, its]), (&mut own.up, [served, far])] {
        let kept = kept.map(|(row, column)| row * s.hidden + column);
        matrix
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| !kept.contains(i))
            .for_each(|(_, w)| *w = 0.0);
    }
    own.down
        .iter_mut()
        .enumerate()
        .filter(|(i, _)| i % s.inner != its.0)
        .for_each(|(_, w)| *w = 0.0);
    written(of, shared, x, 0, own)
}

/// The least scale of form 2: `1 / (448 * 512)`.
const LEAST_SCALE: f64 = 1.0 / (512.0 * TOP);

/// **A result that rests on one inner number under the least magnitude of form 2**: all others are
/// 0, so it is the largest of its group, and by the least scale it is 1.4 times the smallest code.
/// It becomes that code, 29 per cent less; by a scale made from itself, as a smaller least
/// magnitude would have it, it stays what it is. The row has two numbers: one opens the gate, and
/// the other, in the next group, is what the gate lets through. So each is the largest of its own
/// group, and its code is itself.
///
/// # Errors
/// Matrices without a row for it.
fn under_the_least(
    of: &Ports,
    unit: &dyn Unit,
    groups: Groups,
    shared: bool,
) -> Result<Small, String> {
    let (s, group) = (of.sizes, groups.size);
    let mut own = of.expert(unit, if shared { s.experts } else { 0 })?;
    // The column of the largest number of row `r` in group `g` of the row, and that number.
    let largest = |matrix: &[f32], r: usize, g: usize| {
        (g * group..(g + 1) * group)
            .map(|c| (c, f64::from(matrix[r * s.hidden + c])))
            .filter(|(_, w)| *w != 0.0)
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
    };
    let read = |c: &usize| own.down.iter().skip(*c).step_by(s.inner).any(|w| *w != 0.0);
    let (at, gate, up) = (0..s.inner)
        .filter(read)
        .find_map(|r| Some((r, largest(&own.gate, r, 0)?, largest(&own.up, r, 1)?)))
        .ok_or("no row of its matrices has the numbers for it")?;
    let mut x = vec![0.0; s.hidden];
    x[gate.0] = stored(LEAST / gate.1);
    let g = gate.1 * x[gate.0];
    let opened = (g / (1.0 + (-g).exp())).abs();
    x[up.0] = stored(1.4 / 512.0 * LEAST_SCALE / (opened * up.1.abs()));
    if !x[up.0].is_normal() {
        return Err("the numbers of its rows are too large for it".into());
    }
    for (matrix, column) in [(&mut own.gate, gate.0), (&mut own.up, up.0)] {
        matrix
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| *i != at * s.hidden + column)
            .for_each(|(_, w)| *w = 0.0);
    }
    own.down
        .iter_mut()
        .enumerate()
        .filter(|(i, _)| i % s.inner != at)
        .for_each(|(_, w)| *w = 0.0);
    written(of, shared, x, 0, own)
}

/// The set of the row `x` over the matrices of `own`; the routed expert that has them stands at
/// place `at` of the row's experts.
fn written(
    of: &Ports,
    shared: bool,
    x: Vec<f64>,
    at: usize,
    own: OneExpert,
) -> Result<Small, String> {
    let s = of.sizes;
    let mut put = vec![];
    if let Some(port) = of.shared_gate {
        let mut gate = vec![0.0; s.hidden];
        let first = x.iter().position(|x| *x != 0.0).ok_or("a row of zeros")?;
        gate[first] = stored(if shared { OPENED } else { SHUT } / x[first]);
        put.push((port, PortNumbers::Of(gate)));
    }
    // The shared expert's matrices stand where its slice begins, the first routed expert's at the
    // first ones.
    let ports = if shared {
        of.shared.ok_or("no shared expert")?
    } else {
        of.routed
    };
    for ((port, _, first), matrix) in ports.into_iter().zip([own.gate, own.up, own.down]) {
        put.push((
            port,
            PortNumbers::From(first, matrix.into_iter().map(f64::from).collect()),
        ));
    }
    let mut ids: Vec<usize> = (0..s.chosen).collect();
    ids.swap(0, at);
    let mut weights = vec![0.0; s.chosen];
    if !shared {
        weights[at] = 1.0;
    }
    Ok(Small {
        x,
        ids,
        weights,
        put,
    })
}

#[cfg(test)]
#[path = "small_group_tests.rs"]
mod tests;
