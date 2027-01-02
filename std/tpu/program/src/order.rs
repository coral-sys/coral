//! **Whether a program is in order**: every line reads earlier values alone ([`is_ordered`]). A
//! walk over the program asks it once, and then each step back goes to an earlier value.
use crate::lines::{Line, ProgramText};
#[cfg(verus_keep_ghost)]
use crate::steps::ordered;
#[cfg(verus_keep_ghost)]
use crate::value::{line_of, operands, reads_back};
use vstd::prelude::*;

verus! {

/// Each of these values stands before value `v`.
fn all_before(xs: &[usize], v: usize) -> (r: bool)
    ensures
        r ==> forall|k: int| 0 <= k < xs.len() ==> #[trigger] xs@[k] < v,
{
    let mut k = 0;
    while k < xs.len()
        invariant
            k <= xs.len(),
            forall|j: int| 0 <= j < k ==> #[trigger] xs@[j] < v,
        decreases xs.len() - k,
    {
        if xs[k] >= v {
            return false;
        }
        k += 1;
    }
    true
}

/// Whether the line reads values before `v` alone.
fn reads_before(line: &Line, v: usize) -> (r: bool)
    ensures
        r ==> forall|k: int| 0 <= k < operands(*line).len() ==> #[trigger] operands(*line)[k] < v,
{
    reveal(operands);
    match line {
        Line::Argument(_)
        | Line::Part { .. }
        | Line::Constant(_)
        | Line::Iota { .. }
        | Line::ChipIndex => true,
        Line::Convert(x)
        | Line::BitcastConvert(x)
        | Line::IsFinite(x)
        | Line::Unary(_, x)
        | Line::Reshape(x)
        | Line::Barrier(x)
        | Line::AllReduce(x) => *x < v,
        Line::Transpose { x, .. }
        | Line::Broadcast { x, .. }
        | Line::Slice { x, .. }
        | Line::Reduce { x, .. }
        | Line::AllGather { x, .. }
        | Line::AllToAll { x, .. } => *x < v,
        Line::Binary(_, x, y) | Line::Compare(_, x, y) => *x < v && *y < v,
        Line::Dot { x, y, .. } => *x < v && *y < v,
        Line::TakeRows { x, at } | Line::TakeAlong { x, at } => *x < v && *at < v,
        Line::Select(x, y, z) => *x < v && *y < v && *z < v,
        Line::PutRows { x, at, new, .. } => *x < v && *at < v && *new < v,
        Line::Concatenate { xs, .. } => all_before(xs, v),
        Line::Sort { xs } => all_before(xs, v),
        Line::Call { xs, .. } => all_before(xs, v),
    }
}

/// Whether value `v` is made of earlier ones. A part is made by the line of its group, which is no
/// part itself.
fn is_back_of(t: &ProgramText, v: usize) -> (r: bool)
    requires
        v < t.values@.len(),
    ensures
        r ==> reads_back(t.values@, v as int),
{
    reveal(reads_back);
    reveal(line_of);
    match &t.values[v].line {
        Line::Part { of, .. } => *of <= v && !matches!(t.values[*of].line, Line::Part { .. })
            && reads_before(&t.values[*of].line, v),
        line => reads_before(line, v),
    }
}

/// **Whether the program is in order.**
pub fn is_ordered(t: &ProgramText) -> (r: bool)
    ensures
        r ==> ordered(*t),
{
    reveal(ordered);
    let mut v = 0;
    while v < t.values.len()
        invariant
            v <= t.values.len(),
            forall|u: int| 0 <= u < v ==> #[trigger] reads_back(t.values@, u),
        decreases t.values.len() - v,
    {
        if !is_back_of(t, v) {
            return false;
        }
        v += 1;
    }
    true
}

} // verus!
