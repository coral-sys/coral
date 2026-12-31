//! **A unit stores its outputs where their values lie** (`owns_its_cells`): each write unit of an
//! output is one of the output's cells.
//!
//! The cells say where a reader finds the value, and the write units which bytes the unit owns
//! there: two outputs are compared by their write units. A contract whose write unit lies beside
//! the cells promises a value at bytes that its unit does not store. Whoever reads it reads what
//! lay there before, and another output may store there unseen.
//!
//! What it does not say: that every cell is a write unit. A scale that a block of codes shares is
//! no element's own, and a copy's output may name none (`copies_ok`, `coral-plan-devices`).
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the lifetime written out"
)]
use coral_plan_ir::data::*;
use coral_plan_ir::terms::*;
use vstd::prelude::*;

verus! {

/// `u` is one of the cells `cs`.
#[verifier::opaque]
pub open spec fn cell_listed(cs: Seq<CellData>, u: CellData) -> bool {
    exists|c: int| 0 <= c < cs.len() && (#[trigger] cs[c]).den() == u.den()
}

/// Each write unit of view `v` is one of its cells.
#[verifier::opaque]
pub open spec fn owns_its_cells(v: ViewData) -> bool {
    forall|w: int|
        0 <= w < v.write_units@.len() ==> cell_listed(v.cells@, #[trigger] v.write_units@[w])
}

/// A write unit is no cell of its output.
pub const STORED_ELSEWHERE: &'static str =
    "an output says that it stores where its value does not lie: a write unit is none of its cells";

/// `owns_its_cells`, soundly.
pub fn check_owns_its_cells(v: &ViewData, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> owns_its_cells(*v),
{
    let mut w: usize = 0;
    while w < v.write_units.len()
        invariant
            w <= v.write_units@.len(),
            forall|x: int| 0 <= x < w ==> cell_listed(v.cells@, #[trigger] v.write_units@[x]),
        decreases v.write_units@.len() - w,
    {
        let mut c: usize = 0;
        while c < v.cells.len() && !cell_eq(&v.cells[c], &v.write_units[w])
            invariant
                c <= v.cells@.len() && w < v.write_units@.len(),
            decreases v.cells@.len() - c,
        {
            *steps = steps.saturating_add(1);
            c += 1;
        }
        if c >= v.cells.len() {
            return false;
        }
        assert(cell_listed(v.cells@, v.write_units@[w as int])) by {
            reveal(cell_listed);
            assert(v.cells@[c as int].den() == v.write_units@[w as int].den());
        }
        w += 1;
    }
    proof {
        reveal(owns_its_cells);
    }
    true
}

} // verus!
