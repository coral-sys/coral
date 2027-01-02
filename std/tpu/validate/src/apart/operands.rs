//! **What a line reads**, as running code.
use coral_tpu_program::lines::Line;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::value::operands;
use vstd::prelude::*;

verus! {

/// What a line reads, in order.
pub(crate) fn read_by(line: &Line) -> (r: Vec<usize>)
    ensures
        r@ == operands(*line),
{
    proof {
        reveal(operands);
    }
    let mut all: Vec<usize> = Vec::new();
    match line {
        Line::Argument(_)
        | Line::Part { .. }
        | Line::Constant(_)
        | Line::Iota { .. }
        | Line::ChipIndex => {},
        Line::Convert(x)
        | Line::BitcastConvert(x)
        | Line::IsFinite(x)
        | Line::Unary(_, x)
        | Line::Reshape(x)
        | Line::Barrier(x)
        | Line::AllReduce(x) => all.push(*x),
        Line::Transpose { x, .. }
        | Line::Broadcast { x, .. }
        | Line::Slice { x, .. }
        | Line::Reduce { x, .. }
        | Line::AllGather { x, .. }
        | Line::AllToAll { x, .. } => all.push(*x),
        Line::Binary(_, x, y) | Line::Compare(_, x, y) => {
            all.push(*x);
            all.push(*y);
        },
        Line::Dot { x, y, .. } => {
            all.push(*x);
            all.push(*y);
        },
        Line::TakeRows { x, at } | Line::TakeAlong { x, at } => {
            all.push(*x);
            all.push(*at);
        },
        Line::Select(x, y, z) => {
            all.push(*x);
            all.push(*y);
            all.push(*z);
        },
        Line::PutRows { x, at, new, .. } => {
            all.push(*x);
            all.push(*at);
            all.push(*new);
        },
        Line::Concatenate { xs, .. } | Line::Sort { xs } | Line::Call { xs, .. } => {
            while all.len() < xs.len()
                invariant
                    all@.len() <= xs@.len() && all@ =~= xs@.take(all@.len() as int),
                decreases xs@.len() - all@.len(),
            {
                all.push(xs[all.len()]);
            }
        },
    }
    assert(all@ =~= operands(*line));
    all
}

} // verus!
