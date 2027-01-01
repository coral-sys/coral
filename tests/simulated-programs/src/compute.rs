//! The operations that compute. A floating-point result is computed in `f64` and rounded once to
//! its type; a sum is rounded at its end alone.
use coral_backend_compiled_driver::arrays::{ArrayType, Element};

use crate::calls::NanOrder;
use crate::numbers::{bits, real, round, truncate, wrap, ChipNumbers};
use crate::places::{in_order, offsets, reordered};
use crate::program::{PairOp, Dot, Splat, CompareWay, SingleOp};
use crate::value::ChipValue;
use std::cmp::Ordering;

/// One element with its mark.
#[derive(Clone, Copy)]
struct Real(f64, bool);

/// The same of an integer.
#[derive(Clone, Copy)]
struct Whole(i64, bool);

/// `number` at every place.
pub fn constant(number: Splat, to: &ArrayType, n: usize) -> ChipValue {
    let numbers = match number {
        Splat::Real(x) => ChipNumbers::Real(vec![x; n]),
        Splat::Whole(x) => ChipNumbers::Whole(vec![x; n]),
    };
    ChipValue::new(to.clone(), numbers)
}

/// The integers `x` as numbers of type `to`.
fn from_whole(x: impl Iterator<Item = i64>, to: Element) -> ChipNumbers {
    if crate::numbers::is_real(to) {
        ChipNumbers::Real(x.map(|i| round(i as f64, to)).collect())
    } else {
        ChipNumbers::Whole(x.map(|i| wrap(i, to)).collect())
    }
}

/// Each element's index along `dim`.
pub fn iota(to: &ArrayType, dim: usize) -> ChipValue {
    let mut steps = vec![0; to.dims.len()];
    steps[dim] = 1;
    let at = offsets(&to.dims, &steps);
    let numbers = from_whole(at.iter().map(|i| *i as i64), to.element);
    ChipValue::new(to.clone(), numbers)
}

/// The same numbers in another type. An integer that the type cannot hold is open, so it is marked.
pub fn convert(x: &ChipValue, to: &ArrayType) -> ChipValue {
    let e = to.element;
    let mut marks = x.marks.clone();
    let numbers = match &x.numbers {
        ChipNumbers::Whole(n) => from_whole(n.iter().copied(), e),
        ChipNumbers::Real(n) if crate::numbers::is_real(e) => {
            ChipNumbers::Real(n.iter().map(|x| round(f64::from(*x), e)).collect())
        }
        ChipNumbers::Real(n) => {
            let whole: Vec<i64> = n.iter().map(|x| truncate(f64::from(*x), e)).collect();
            if e != Element::Bool {
                let open = |(x, i): (&f32, &i64)| f64::from(*x).trunc() != *i as f64;
                let open: Vec<bool> = n.iter().zip(&whole).map(open).collect();
                let old = |i: usize| marks.as_ref().is_some_and(|m| m[i]);
                marks = Some((0..n.len()).map(|i| open[i] || old(i)).collect());
            }
            ChipNumbers::Whole(whole)
        }
    };
    let out = ChipValue::new(to.clone(), numbers).marked(marks);
    out.nobodys(x.nobodys)
}

/// The same bits in another type of the same size.
pub fn bitcast(x: &ChipValue, to: &ArrayType) -> ChipValue {
    let (from, e) = (x.of.element, to.element);
    let numbers = match &x.numbers {
        ChipNumbers::Real(n) if crate::numbers::is_real(e) => {
            ChipNumbers::Real(n.iter().map(|x| real(bits(*x, from), e)).collect())
        }
        ChipNumbers::Real(n) => ChipNumbers::Whole(
            n.iter()
                .map(|x| wrap(i64::from(bits(*x, from)), e))
                .collect(),
        ),
        ChipNumbers::Whole(n) if crate::numbers::is_real(e) => {
            ChipNumbers::Real(n.iter().map(|x| real(*x as u32 & mask(e), e)).collect())
        }
        ChipNumbers::Whole(n) => ChipNumbers::Whole(n.iter().map(|x| wrap(*x, e)).collect()),
    };
    let out = ChipValue::new(to.clone(), numbers).marked(x.marks.clone());
    out.nobodys(x.nobodys)
}

/// The bits that an element of at most 32 bits has.
fn mask(e: Element) -> u32 {
    match e.bytes() {
        1 => 0xFF,
        2 => 0xFFFF,
        _ => u32::MAX,
    }
}

/// `op` of each element.
pub fn unary(op: SingleOp, x: &ChipValue) -> ChipValue {
    let e = x.of.element;
    let numbers = match &x.numbers {
        ChipNumbers::Real(n) => {
            let f = |x: f64| match op {
                SingleOp::Negate => -x,
                SingleOp::Exponential => x.exp(),
                SingleOp::Log => x.ln(),
                SingleOp::LogPlusOne => x.ln_1p(),
                SingleOp::Sqrt => x.sqrt(),
                SingleOp::Rsqrt => 1.0 / x.sqrt(),
                SingleOp::Tanh => x.tanh(),
                SingleOp::Cosine => x.cos(),
                SingleOp::Sine => x.sin(),
                SingleOp::Not => x,
            };
            ChipNumbers::Real(n.iter().map(|x| round(f(f64::from(*x)), e)).collect())
        }
        ChipNumbers::Whole(n) => {
            let f = |x: i64| match op {
                SingleOp::Not if e == Element::Bool => 1 - x,
                SingleOp::Not => !x,
                _ => x.wrapping_neg(),
            };
            ChipNumbers::Whole(n.iter().map(|x| wrap(f(*x), e)).collect())
        }
    };
    ChipValue::new(x.of.clone(), numbers).marked(x.marks.clone())
}

/// `op` of two real numbers. The mark stays away where the marked one cannot change the result
/// ([`crate::value`]).
fn real_pair(op: PairOp, a: Real, b: Real) -> Real {
    let nan = a.0.is_nan() || b.0.is_nan();
    let of = match op {
        PairOp::Subtract => a.0 - b.0,
        PairOp::Multiply => a.0 * b.0,
        PairOp::Divide => a.0 / b.0,
        PairOp::Remainder => a.0 % b.0,
        PairOp::Maximum | PairOp::Minimum if nan => f64::NAN,
        PairOp::Maximum => a.0.max(b.0),
        PairOp::Minimum => a.0.min(b.0),
        _ => a.0 + b.0,
    };
    let settles = |x: Real| match op {
        PairOp::Multiply => x.0 == 0.0,
        PairOp::Add | PairOp::Subtract => x.0.is_infinite(),
        _ => false,
    };
    // What is made from a number that is none is none, whatever the other is.
    let gives = |x: Real, other: Real| x.0.is_nan() || settles(x) && other.0.is_finite();
    Real(of, marked(a.1, b.1, gives(a, b), gives(b, a)))
}

/// The mark of a pair: `by_a` says that the first number alone gives the result whatever the second
/// is, `by_b` the reverse.
fn marked(a: bool, b: bool, by_a: bool, by_b: bool) -> bool {
    match (a, b) {
        (false, true) => !by_a,
        (true, false) => !by_b,
        (both, _) => both,
    }
}

/// `op` of two integers of type `e`. A quotient by 0 is open, so it is marked.
fn whole_pair(op: PairOp, e: Element, a: Whole, b: Whole) -> Whole {
    let width = if e == Element::Bool { 1 } else { 8 * e.bytes() };
    let shift = u32::try_from(b.0).ok().filter(|s| u64::from(*s) < width);
    // The bits without the sign's copies in front of them.
    let plain = a.0 as u64 & (u64::MAX >> (64 - width));
    let of = match op {
        PairOp::Add => a.0.wrapping_add(b.0),
        PairOp::Subtract => a.0.wrapping_sub(b.0),
        PairOp::Multiply => a.0.wrapping_mul(b.0),
        PairOp::Divide | PairOp::Remainder if b.0 == 0 => return Whole(wrap(-1, e), true),
        PairOp::Divide => a.0.wrapping_div(b.0),
        PairOp::Remainder => a.0.wrapping_rem(b.0),
        PairOp::Maximum => a.0.max(b.0),
        PairOp::Minimum => a.0.min(b.0),
        PairOp::And => a.0 & b.0,
        PairOp::Or => a.0 | b.0,
        PairOp::Xor => a.0 ^ b.0,
        PairOp::ShiftLeft => shift.map_or(0, |s| (plain as i64) << s),
        PairOp::ShiftRightLogical => shift.map_or(0, |s| (plain >> s) as i64),
    };
    let settles = |x: Whole| match op {
        PairOp::Multiply | PairOp::And => x.0 == 0,
        PairOp::Or => x.0 == wrap(-1, e),
        _ => false,
    };
    Whole(wrap(of, e), marked(a.1, b.1, settles(a), settles(b)))
}

/// `op` at each place.
pub fn binary(op: PairOp, a: &ChipValue, b: &ChipValue) -> ChipValue {
    let e = a.of.element;
    let n = a.numbers.len();
    // No mark comes of real numbers that have none.
    if let (ChipNumbers::Real(x), ChipNumbers::Real(y), None, None) =
        (&a.numbers, &b.numbers, &a.marks, &b.marks)
    {
        let of = |x: &f32| Real(f64::from(*x), false);
        let made = x.iter().zip(y);
        let made = made.map(|(x, y)| round(real_pair(op, of(x), of(y)).0, e));
        return ChipValue::new(a.of.clone(), ChipNumbers::Real(made.collect()));
    }
    let mut marks = vec![false; n];
    let numbers = match (&a.numbers, &b.numbers) {
        (ChipNumbers::Real(x), ChipNumbers::Real(y)) => ChipNumbers::Real(
            (0..n)
                .map(|i| {
                    let left = Real(f64::from(x[i]), a.is_marked(i));
                    let out = real_pair(op, left, Real(f64::from(y[i]), b.is_marked(i)));
                    marks[i] = out.1;
                    round(out.0, e)
                })
                .collect(),
        ),
        _ => ChipNumbers::Whole(
            (0..n)
                .map(|i| {
                    let left = Whole(a.whole(i), a.is_marked(i));
                    let out = whole_pair(op, e, left, Whole(b.whole(i), b.is_marked(i)));
                    marks[i] = out.1;
                    out.0
                })
                .collect(),
        ),
    };
    ChipValue::new(a.of.clone(), numbers).marked(Some(marks))
}

/// Whether the elements stand so to each other. Nothing but `Ne` holds of what is not a number.
pub fn compare(order: CompareWay, a: &ChipValue, b: &ChipValue, to: &ArrayType) -> ChipValue {
    fn holds<T: PartialOrd>(order: CompareWay, a: &T, b: &T) -> i64 {
        i64::from(match order {
            CompareWay::Eq => a == b,
            CompareWay::Ne => a != b,
            CompareWay::Lt => a < b,
            CompareWay::Le => a <= b,
            CompareWay::Gt => a > b,
            CompareWay::Ge => a >= b,
        })
    }
    let n = a.numbers.len();
    let out = match (&a.numbers, &b.numbers) {
        (ChipNumbers::Real(x), ChipNumbers::Real(y)) => {
            x.iter().zip(y).map(|(a, b)| holds(order, a, b)).collect()
        }
        _ => (0..n)
            .map(|i| holds(order, &a.whole(i), &b.whole(i)))
            .collect(),
    };
    let marks = (a.marks.is_some() || b.marks.is_some())
        .then(|| (0..n).map(|i| a.is_marked(i) || b.is_marked(i)).collect());
    ChipValue::new(to.clone(), ChipNumbers::Whole(out)).marked(marks)
}

/// `yes` where `on` holds, else `no`.
pub fn select(on: &ChipValue, yes: &ChipValue, no: &ChipValue) -> ChipValue {
    fn choose<T: Copy>(on: &ChipValue, yes: &[T], no: &[T]) -> Vec<T> {
        let ChipNumbers::Whole(on) = &on.numbers else {
            return no.to_vec();
        };
        let each = on.iter().zip(yes.iter().zip(no));
        each.map(|(on, (y, n))| if *on != 0 { *y } else { *n })
            .collect()
    }
    let numbers = match (&yes.numbers, &no.numbers) {
        (ChipNumbers::Real(y), ChipNumbers::Real(n)) => ChipNumbers::Real(choose(on, y, n)),
        (ChipNumbers::Whole(y), ChipNumbers::Whole(n)) => ChipNumbers::Whole(choose(on, y, n)),
        _ => yes.numbers.clone(),
    };
    let taken = |i| if on.whole(i) != 0 { yes } else { no };
    let some = [on, yes, no].iter().any(|x| x.marks.is_some());
    let marks = some.then(|| {
        (0..numbers.len())
            .map(|i| on.is_marked(i) || taken(i).is_marked(i))
            .collect()
    });
    let out = ChipValue::new(yes.of.clone(), numbers).marked(marks);
    out.nobodys(yes.nobodys.max(no.nobodys))
}

/// Folds the numbers `x` one after the other, and rounds at the end.
fn fold(op: PairOp, e: Element, x: impl Iterator<Item = Real>, start: Real) -> (f32, bool) {
    let all = x.fold(start, |a, b| real_pair(op, a, b));
    (round(all.0, e), all.1)
}

/// `x` folded over `dims`, beginning with `start`.
pub fn reduce(
    op: PairOp,
    x: &ChipValue,
    start: &ChipValue,
    dims: &[usize],
    to: &ArrayType,
) -> ChipValue {
    let e = to.element;
    let rank = x.of.dims.len();
    let left: Vec<usize> = (0..rank).filter(|d| !dims.contains(d)).collect();
    let order = reordered(&x.of.dims, [&left, dims, &[]]);
    let results: usize = to.dims.iter().product::<u64>() as usize;
    let each = order.len().checked_div(results).unwrap_or(0);
    let mut marks = vec![false; results];
    let lanes = (0..results).map(|r| &order[r * each..(r + 1) * each]);
    let numbers = match (&x.numbers, &start.numbers) {
        (ChipNumbers::Real(n), ChipNumbers::Real(s)) => ChipNumbers::Real(
            lanes
                .zip(&mut marks)
                .map(|(lane, mark)| {
                    let lane = lane.iter().map(|i| Real(f64::from(n[*i]), x.is_marked(*i)));
                    let out = fold(op, e, lane, Real(f64::from(s[0]), start.is_marked(0)));
                    *mark = out.1;
                    out.0
                })
                .collect(),
        ),
        _ => ChipNumbers::Whole(
            lanes
                .zip(&mut marks)
                .map(|(lane, mark)| {
                    let first = Whole(start.whole(0), start.is_marked(0));
                    let lane = lane.iter().map(|i| Whole(x.whole(*i), x.is_marked(*i)));
                    let out = lane.fold(first, |a, b| whole_pair(op, e, a, b));
                    *mark = out.1;
                    out.0
                })
                .collect(),
        ),
    };
    ChipValue::new(to.clone(), numbers).marked(Some(marks))
}

/// The fold of one value from each chip, at each place.
pub fn fold_chips(op: PairOp, parts: &[&ChipValue]) -> ChipValue {
    let e = parts[0].of.element;
    let n = parts[0].numbers.len();
    let mut marks = vec![false; n];
    let real = matches!(parts[0].numbers, ChipNumbers::Real(_));
    let numbers = if real {
        let at = |p: &ChipValue, i: usize| match &p.numbers {
            ChipNumbers::Real(x) => Real(f64::from(x[i]), p.is_marked(i)),
            ChipNumbers::Whole(_) => Real(0.0, false),
        };
        ChipNumbers::Real(
            (0..n)
                .map(|i| {
                    let rest = parts[1..].iter().map(|p| at(p, i));
                    let out = fold(op, e, rest, at(parts[0], i));
                    marks[i] = out.1;
                    out.0
                })
                .collect(),
        )
    } else {
        let at = |p: &ChipValue, i: usize| Whole(p.whole(i), p.is_marked(i));
        ChipNumbers::Whole(
            (0..n)
                .map(|i| {
                    let rest = parts[1..].iter().map(|p| at(p, i));
                    let out = rest.fold(at(parts[0], i), |a, b| whole_pair(op, e, a, b));
                    marks[i] = out.1;
                    out.0
                })
                .collect(),
        )
    };
    ChipValue::new(parts[0].of.clone(), numbers).marked(Some(marks))
}

/// The numbers and the marks of `x` in the order of these dimensions.
fn in_groups(x: &ChipValue, groups: [&[usize]; 3]) -> (Vec<f32>, Vec<bool>) {
    let numbers = match &x.numbers {
        ChipNumbers::Real(n) => in_order(n, &x.of.dims, groups),
        ChipNumbers::Whole(_) => vec![],
    };
    let marks = x.marks.as_ref();
    let marks = marks.map_or(vec![], |m| in_order(m, &x.of.dims, groups));
    (numbers, marks)
}

/// Sums of products over the contracted dimensions, for each batch index, free index of `a` and
/// free index of `b`.
pub fn dot(a: &ChipValue, b: &ChipValue, dot: &Dot, to: &ArrayType) -> ChipValue {
    let e = to.element;
    let free_a = Dot::rest(&a.of.dims, &dot.batch.0, &dot.contract.0);
    let free_b = Dot::rest(&b.of.dims, &dot.batch.1, &dot.contract.1);
    let size = |dims: &[usize], of: &ArrayType| -> usize {
        dims.iter().map(|d| of.dims[*d] as usize).product()
    };
    let (batches, terms) = (size(&dot.batch.0, &a.of), size(&dot.contract.0, &a.of));
    let (rows, columns) = (size(&free_a, &a.of), size(&free_b, &b.of));
    let of_a: [&[usize]; 3] = [&dot.batch.0, &free_a, &dot.contract.0];
    if let ChipNumbers::Whole(_) = a.numbers {
        let at_a = reordered(&a.of.dims, of_a);
        let at_b = reordered(&b.of.dims, [&dot.batch.1, &free_b, &dot.contract.1]);
        let places = (0..batches).flat_map(|t| {
            (0..rows).flat_map(move |i| {
                (0..columns).map(move |j| ((t * rows + i) * terms, (t * columns + j) * terms))
            })
        });
        let mut marks = vec![];
        let numbers = places
            .map(|(p, q)| {
                let terms = (0..terms).map(|k| {
                    let (i, j) = (at_a[p + k], at_b[q + k]);
                    let left = Whole(a.whole(i), a.is_marked(i));
                    whole_pair(
                        PairOp::Multiply,
                        Element::I64,
                        left,
                        Whole(b.whole(j), b.is_marked(j)),
                    )
                });
                let sum = terms.fold(Whole(0, false), |x, y| {
                    whole_pair(PairOp::Add, Element::I64, x, y)
                });
                marks.push(sum.1);
                wrap(sum.0, e)
            })
            .collect();
        return ChipValue::new(to.clone(), ChipNumbers::Whole(numbers)).marked(Some(marks));
    }
    let x = in_groups(a, of_a);
    let y = in_groups(b, [&dot.batch.1, &dot.contract.1, &free_b]);
    sums(&x, &y, [batches, rows, terms, columns], to)
}

/// The sums of [`dot`] for real numbers: `x` is `[batches, rows, terms]`, `y` is
/// `[batches, terms, columns]`, and each has its marks, or none.
///
/// Each sum takes its terms in their order. A term of a 0 without a mark and a finite number adds 0
/// and no mark to its sum, so it is left out where a left number is that 0, and where the right
/// ones are, at both ends of a line: a system that couples the rows of one request alone is nearly
/// all zeros.
fn sums(
    x: &(Vec<f32>, Vec<bool>),
    y: &(Vec<f32>, Vec<bool>),
    [batches, rows, terms, columns]: [usize; 4],
    to: &ArrayType,
) -> ChipValue {
    let is = |m: &[bool], i: usize| m.get(i) == Some(&true);
    let line = |q: usize| q * columns..(q + 1) * columns;
    let lines = 0..batches * terms;
    let finite: Vec<bool> = lines
        .clone()
        .map(|q| y.0[line(q)].iter().all(|n| n.is_finite()))
        .collect();
    let plain: Vec<bool> = lines
        .clone()
        .map(|q| y.1.is_empty() || !y.1[line(q)].contains(&true))
        .collect();
    // The part of each line that is not such zeros.
    let is_some = |at: usize| y.0[at] != 0.0 || is(&y.1, at);
    let part = |q: usize| {
        let own = line(q);
        let from = own.clone().find(|at| is_some(*at)).unwrap_or(own.end);
        let end = own.rev().find(|at| is_some(*at)).map_or(from, |at| at + 1);
        from..end
    };
    let part: Vec<_> = lines.map(part).collect();
    let any = !(x.1.is_empty() && y.1.is_empty());
    let mut numbers = Vec::with_capacity(batches * rows * columns);
    let mut marks = Vec::with_capacity(if any { numbers.capacity() } else { 0 });
    let mut sum = vec![0.0; columns];
    let mut marked = vec![false; columns];
    for t in 0..batches {
        for i in 0..rows {
            sum.fill(0.0);
            marked.fill(false);
            // Whether some sum of this row has a mark by now.
            let mut open = false;
            for k in 0..terms {
                let (p, q) = ((t * rows + i) * terms + k, t * terms + k);
                let left = Real(f64::from(x.0[p]), is(&x.1, p));
                if left.0 == 0.0 && !left.1 && finite[q] {
                    continue;
                }
                let own = if left.0.is_finite() {
                    part[q].clone()
                } else {
                    line(q)
                };
                let first = own.start - q * columns;
                if !open && !left.1 && plain[q] {
                    for (sum, right) in sum[first..].iter_mut().zip(&y.0[own]) {
                        *sum += left.0 * f64::from(*right);
                    }
                    continue;
                }
                for (j, at) in (first..).zip(own) {
                    let right = Real(f64::from(y.0[at]), is(&y.1, at));
                    let term = real_pair(PairOp::Multiply, left, right);
                    let now = real_pair(PairOp::Add, Real(sum[j], marked[j]), term);
                    (sum[j], marked[j]) = (now.0, now.1);
                    open |= now.1;
                }
            }
            numbers.extend(sum.iter().map(|n| round(*n, to.element)));
            if any {
                marks.extend(&marked);
            }
        }
    }
    ChipValue::new(to.clone(), ChipNumbers::Real(numbers)).marked(any.then_some(marks))
}

/// A number for place `i`, another for each `seed`, by which an order is as good as any other.
fn mixed(seed: u64, i: usize) -> u64 {
    let mut x = (seed << 32 ^ i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x = (x ^ x >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ x >> 27
}

/// The operands in the descending order of the first along the last dimension; equal ones keep
/// their order. A marked key marks its whole row. So does a key that is not a number: no comparison
/// holds of it, so a chip may give the row in any order, and here such keys come first. Where no
/// key of a row is a number, the keys come out as they were in any order, so they have no mark, and
/// what is sorted with them has one. With another order than [`NanOrder::Open`] the chip has said
/// which it gives, and a key that is not a number marks nothing.
pub fn sort_descending(operands: &[&ChipValue], nans: NanOrder) -> Vec<ChipValue> {
    let keys = operands[0];
    let n = keys.of.dims.last().copied().unwrap_or(1) as usize;
    let len = keys.numbers.len();
    let no_number = |i: usize| matches!(&keys.numbers, ChipNumbers::Real(k) if k[i].is_nan());
    let mut order: Vec<usize> = (0..len).collect();
    let (mut open, mut open_keys) = (vec![false; len], vec![false; len]);
    for lane in 0..len.checked_div(n).unwrap_or(0) {
        let own = lane * n..(lane + 1) * n;
        let none = own.clone().filter(|i| no_number(*i)).count();
        order[own.clone()].sort_by(|i, j| match (&keys.numbers, nans) {
            (ChipNumbers::Real(_), NanOrder::Any(seed)) if none > 0 => {
                mixed(seed, *i).cmp(&mixed(seed, *j))
            }
            (ChipNumbers::Real(k), _) => {
                let first = no_number(*j).cmp(&no_number(*i));
                let first = if nans == NanOrder::Last {
                    first.reverse()
                } else {
                    first
                };
                first.then(k[*j].partial_cmp(&k[*i]).unwrap_or(Ordering::Equal))
            }
            (ChipNumbers::Whole(k), _) => k[*j].cmp(&k[*i]),
        });
        let marked = own.clone().any(|i| keys.is_marked(i));
        let sick = if nans == NanOrder::Open { none } else { 0 };
        open[own.clone()].fill(marked || sick > 0);
        open_keys[own].fill(marked || sick > 0 && sick < n);
    }
    let sorted = operands.iter().enumerate().map(|(at, x)| {
        let open = if at == 0 { &open_keys } else { &open };
        let numbers = match &x.numbers {
            ChipNumbers::Real(v) => ChipNumbers::Real(order.iter().map(|i| v[*i]).collect()),
            ChipNumbers::Whole(v) => ChipNumbers::Whole(order.iter().map(|i| v[*i]).collect()),
        };
        let marks = order.iter().zip(open).map(|(i, o)| *o || x.is_marked(*i));
        ChipValue::new(x.of.clone(), numbers).marked(Some(marks.collect()))
    });
    sorted.collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Each sum is that of all its terms, one after the other, with its mark**, whatever terms
    /// are left out: with zeros of both signs, infinities, what is no number, and marks on any of
    /// them.
    #[test]
    fn a_product_has_the_sums_and_the_marks_of_all_its_terms() {
        const OF: [usize; 4] = [2, 5, 7, 6];
        let kinds = [0.0, -0.0, 0.0, 1.5, -2.25, 0.0, f32::INFINITY, f32::NAN];
        let to = ArrayType {
            element: Element::F32,
            dims: vec![2, 5, 6],
        };
        let (mut zeros, mut open, mut broken) = (0, 0, 0);
        for seed in 0..400u64 {
            // Few of the first draws have a number that is not finite, and few have marks.
            let (kinds, one_in) = (&kinds[..6 + seed as usize % 3], 2 + seed % 40);
            let some = |n: usize, seed: u64| -> (Vec<f32>, Vec<bool>) {
                let kind = |i| kinds[mixed(seed, i) as usize % kinds.len()];
                let mark = |i| mixed(seed ^ 0xFF, i).is_multiple_of(one_in);
                let marks = (0..n).map(mark).collect();
                let marks = if seed.is_multiple_of(5) {
                    vec![]
                } else {
                    marks
                };
                ((0..n).map(kind).collect(), marks)
            };
            let [batches, rows, terms, columns] = OF;
            let x = some(batches * rows * terms, 2 * seed);
            let y = some(batches * terms * columns, 1_000 + 3 * seed);
            let made = sums(&x, &y, OF, &to);
            let ChipNumbers::Real(got) = &made.numbers else {
                panic!("real numbers")
            };
            let is = |m: &[bool], i: usize| m.get(i) == Some(&true);
            for (at, got) in got.iter().enumerate() {
                let (t, i, j) = (at / columns / rows, at / columns % rows, at % columns);
                let mut sum = Real(0.0, false);
                for k in 0..terms {
                    let (p, q) = ((t * rows + i) * terms + k, (t * terms + k) * columns + j);
                    let of = |x: &(Vec<f32>, Vec<bool>), p| Real(f64::from(x.0[p]), is(&x.1, p));
                    let (a, b) = (of(&x, p), of(&y, q));
                    zeros += usize::from(a.0 == 0.0 && !a.1);
                    sum = real_pair(PairOp::Add, sum, real_pair(PairOp::Multiply, a, b));
                }
                let bits = |x: f32| if x.is_nan() { 1 } else { x.to_bits() };
                assert_eq!(bits(*got), bits(round(sum.0, Element::F32)), "{seed} {at}");
                assert_eq!(made.is_marked(at), sum.1, "{seed} {at}: the mark");
                open += usize::from(sum.1);
                broken += usize::from(sum.0.is_nan());
            }
        }
        println!("{zeros} terms of zeros, {open} marked sums, {broken} that are no number");
        assert!(zeros > 1_000 && open > 1_000 && broken > 100);
    }

    /// **A row with a key that is not a number comes out in some order, each number once, and open;
    /// the row beside it as ever.** So padding may have such a key, and a row that somebody reads
    /// may not.
    #[test]
    fn a_key_that_is_no_number_leaves_its_row_open() {
        let of = |element| ArrayType {
            element,
            dims: vec![2, 3],
        };
        let keys = ChipNumbers::Real(vec![1.0, f32::NAN, 2.0, 1.0, 3.0, 2.0]);
        let keys = ChipValue::new(of(Element::F32), keys);
        let places = ChipNumbers::Whole(vec![0, 1, 2, 0, 1, 2]);
        let places = ChipValue::new(of(Element::I32), places);
        let sorted = sort_descending(&[&keys, &places], NanOrder::Open);
        let ChipNumbers::Whole(at) = &sorted[1].numbers else {
            panic!("places are whole")
        };
        assert_eq!(at[3..], [1, 2, 0]);
        let mut open = at[..3].to_vec();
        open.sort_unstable();
        assert_eq!(open, [0, 1, 2]);
        for x in &sorted {
            assert_eq!(
                x.marks.as_deref(),
                Some(&[true, true, true, false, false, false][..])
            );
        }
    }

    /// **Of a row of which no key is a number the keys are sure and their places open.** So whoever
    /// weighs by those keys has no number for sure, and whoever takes the first places does not
    /// know which.
    #[test]
    fn a_row_without_any_number_leaves_its_places_open_alone() {
        let of = |element| ArrayType {
            element,
            dims: vec![1, 3],
        };
        let keys = ChipValue::new(of(Element::F32), ChipNumbers::Real(vec![f32::NAN; 3]));
        let places = ChipValue::new(of(Element::I32), ChipNumbers::Whole(vec![0, 1, 2]));
        let sorted = sort_descending(&[&keys, &places], NanOrder::Open);
        assert_eq!(sorted[0].marks, None);
        assert_eq!(sorted[1].marks, Some(vec![true; 3]));
    }

    /// **Each order that a chip may say it gives has every place once and no mark**, and a row of
    /// numbers alone is sorted as ever.
    #[test]
    fn an_order_that_is_said_has_each_place_once() {
        let of = |element| ArrayType {
            element,
            dims: vec![2, 4],
        };
        let nan = f32::NAN;
        let keys = ChipNumbers::Real(vec![1.0, nan, 2.0, nan, 1.0, 3.0, 2.0, 0.0]);
        let keys = ChipValue::new(of(Element::F32), keys);
        let places = ChipNumbers::Whole((0..8).map(|i| i % 4).collect());
        let places = ChipValue::new(of(Element::I32), places);
        let mut seen = std::collections::BTreeSet::new();
        for nans in [NanOrder::First, NanOrder::Last]
            .into_iter()
            .chain((0..400).map(NanOrder::Any))
        {
            let sorted = sort_descending(&[&keys, &places], nans);
            assert!(sorted.iter().all(|x| x.marks.is_none()));
            let ChipNumbers::Whole(at) = &sorted[1].numbers else {
                panic!("places are whole")
            };
            assert_eq!(at[4..], [1, 2, 0, 3]);
            match nans {
                NanOrder::First => assert_eq!(at[..4], [1, 3, 2, 0]),
                NanOrder::Last => assert_eq!(at[..4], [2, 0, 1, 3]),
                _ => {}
            }
            let mut each = at[..4].to_vec();
            seen.insert(each.clone());
            each.sort_unstable();
            assert_eq!(each, [0, 1, 2, 3]);
        }
        // All that there are.
        assert_eq!(seen.len(), 24);
    }

    /// **A number that is none gives none, so an open one beside it leaves no mark**, and a number
    /// leaves the mark there.
    #[test]
    fn what_is_no_number_settles_a_result() {
        let ops = [
            PairOp::Add,
            PairOp::Subtract,
            PairOp::Multiply,
            PairOp::Divide,
            PairOp::Maximum,
        ];
        for op in ops {
            let (sure, open) = (Real(f64::NAN, false), Real(2.0, true));
            for made in [real_pair(op, sure, open), real_pair(op, open, sure)] {
                assert!(made.0.is_nan() && !made.1);
            }
            assert!(real_pair(op, Real(3.0, false), open).1);
            assert!(real_pair(op, Real(f64::NAN, true), open).1);
        }
    }
}
