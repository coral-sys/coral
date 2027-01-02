//! **The lines that only move elements**, each as one linear map from a point of its value to a
//! point of its operand.
#[cfg(verus_keep_ghost)]
use crate::linear::*;
#[cfg(verus_keep_ghost)]
use crate::points::*;
#[cfg(verus_keep_ghost)]
use crate::tags::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::lines::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::value::*;
use vstd::prelude::*;

verus! {

/// The kinds of line that only move elements.
pub(crate) open(crate) spec fn only_moves(line: Line) -> bool {
    match line {
        Line::Barrier(_)
        | Line::Transpose { .. }
        | Line::Broadcast { .. }
        | Line::Slice { .. } => true,
        _ => false,
    }
}

/// The map of a line that moves: value `v` at `p` is value `r.0` at `place(r.1, p)`.
pub(crate) open(crate) spec fn moves_by(t: ProgramText, v: int, x: int, m: Seq<PointMap>) -> bool {
    &&& 0 <= x < v && m.len() == width_of(t, x) && wide(m, width_of(t, v))
    &&& forall|s: RunInputs, p: Seq<int>|
        p.len() == width_of(t, v) ==> #[trigger] val(t, s, v, p) == val(t, s, x, place(m, p))
}

} // verus!
