//! **Each coordinate of a view after the element serves a cell**, where some cell is not the
//! element's own.
//!
//! A view in blocks has two coordinates more, the block and the place in it, so that a scale can be
//! found by the block. A view whose scale does not read the block passes every other question: the
//! element is at one point, no two write units meet, and a cell that reads no coordinate is shared
//! by all blocks with nothing to disagree about. So each coordinate from the fourth on has to be
//! read by some cell, or stand in a guard with one that is: the place in a block, which only splits
//! the element, stands beside the block that the scale reads.
//!
//! The other half: the coordinate comes of the element (or the member), by a chain of guards. A
//! block that is found from the token's number, or from itself, is read by the scale's cell and is
//! one for all elements all the same. The pinned coordinate is the request, and comes of the item.
//! A guard counts when it names both coordinates; whether it fixes the one by the other is not
//! asked.
//!
//! What it does not say: that the scale found is the one that was stored with the codes (the
//! values' check), nor how many cells an element has (`check_formats`, by the codec).
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the lifetime written out"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_plan_ir::data::*;
use coral_plan_ir::terms::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// Term `l` reads coordinate `d`.
#[verifier::opaque]
pub open spec fn linear_reads(l: Linear, d: int) -> bool {
    ||| exists|t: int|
        0 <= t < l.terms.len() && match (#[trigger] l.terms[t]).1 {
            Var::Dim(x) => x.0 == d,
            Var::Param(_) => false,
            Var::ItemDiv(_) | Var::ItemMod(_) => d == 0,
        }
    ||| exists|t: int| 0 <= t < l.stride_terms.len() && (#[trigger] l.stride_terms[t]).0.0 == d
}

/// `linear_reads`, of the linear part or of the index of a word.
#[verifier::opaque]
pub open spec fn affine_reads_dim(a: Affine, d: int) -> bool {
    linear_reads(a.linear, d) || exists|t: int|
        0 <= t < a.words.len() && linear_reads((#[trigger] a.words[t]).1.index, d)
}

/// Some cell's offset reads coordinate `d`.
#[verifier::opaque]
pub open spec fn cell_reads(v: View, d: int) -> bool {
    exists|c: int| 0 <= c < v.cells.len() && affine_reads_dim((#[trigger] v.cells[c]).offset, d)
}

/// Some guard reads both coordinates.
#[verifier::opaque]
pub open spec fn guard_ties(v: View, d: int, e: int) -> bool {
    exists|g: int|
        0 <= g < v.guards.len() && affine_reads_dim(#[trigger] v.guards[g], d) && affine_reads_dim(
            v.guards[g],
            e,
        )
}

/// Coordinate `d` comes of the member or the element: a guard ties it to one of them, or to a
/// coordinate before it that is not the pinned one.
#[verifier::opaque]
pub open spec fn comes_of_element(v: View, pinned: bool, d: int) -> bool {
    exists|e: int| 1 <= e < d && !(pinned && e == 3) && #[trigger] guard_ties(v, d, e)
}

/// Coordinate `d` is read by a cell, or tied by a guard to one that is; and it comes of the member
/// or the element, but for the pinned one.
#[verifier::opaque]
pub open spec fn coordinate_serves(v: View, pinned: bool, d: int) -> bool {
    &&& cell_reads(v, d) || exists|e: int|
        3 <= e < v.rank && cell_reads(v, e) && #[trigger] guard_ties(v, d, e)
    &&& pinned && d == 3 || comes_of_element(v, pinned, d)
}

/// Every cell is a write unit; or each coordinate after the element serves a cell. `pinned`:
/// coordinate 3 is the one that memory fixes from the item.
#[verifier::opaque]
pub open spec fn coordinates_serve(v: View, pinned: bool) -> bool {
    ||| forall|c: int| 0 <= c < v.cells.len() ==> v.write_units.contains(#[trigger] v.cells[c])
    ||| forall|d: int| 3 <= d < v.rank ==> #[trigger] coordinate_serves(v, pinned, d)
}

// ---------------------------------------------------------------- Executable
/// A cell is one for all blocks.
pub const ONE_FOR_ALL: &'static str =
    "all elements have one cell, such as a scale: no cell reads a block's number, nor a coordinate that a guard ties to it, or the number does not come of the element";

/// `linear_reads`, decided.
fn check_linear_reads(l: &LinearData, d: u64) -> (r: bool)
    ensures
        r == linear_reads(l.den(), d as int),
{
    let ghost e = l.den();
    proof {
        reveal(linear_reads);
    }
    let mut t: usize = 0;
    while t < l.terms.len()
        invariant
            t <= l.terms@.len() == e.terms.len(),
            e == l.den(),
            forall|x: int|
                0 <= x < t ==> match (#[trigger] e.terms[x]).1 {
                    Var::Dim(y) => y.0 != d,
                    Var::Param(_) => true,
                    Var::ItemDiv(_) | Var::ItemMod(_) => d != 0,
                },
        decreases l.terms@.len() - t,
    {
        proof {
            reveal(linear_reads);
        }
        assert(e.terms[t as int].1 == l.terms@[t as int].1.den());
        let read = match &l.terms[t].1 {
            VarData::Dim(y) => *y == d,
            VarData::Param(_) => false,
            VarData::ItemDiv(_) | VarData::ItemMod(_) => d == 0,
        };
        if read {
            return true;
        }
        t += 1;
    }
    let mut t: usize = 0;
    while t < l.stride_terms.len()
        invariant
            t <= l.stride_terms@.len() == e.stride_terms.len(),
            e == l.den(),
            forall|x: int| 0 <= x < t ==> (#[trigger] e.stride_terms[x]).0.0 != d,
        decreases l.stride_terms@.len() - t,
    {
        proof {
            reveal(linear_reads);
        }
        assert(e.stride_terms[t as int].0.0 == l.stride_terms@[t as int].0 as nat);
        if l.stride_terms[t].0 == d {
            return true;
        }
        t += 1;
    }
    false
}

/// `affine_reads_dim`, decided.
pub fn check_affine_reads_dim(a: &AffineData, d: u64) -> (r: bool)
    ensures
        r == affine_reads_dim(a.den(), d as int),
{
    let ghost e = a.den();
    proof {
        reveal(affine_reads_dim);
    }
    if check_linear_reads(&a.linear, d) {
        return true;
    }
    let mut t: usize = 0;
    while t < a.words.len()
        invariant
            t <= a.words@.len() == e.words.len(),
            e == a.den(),
            forall|x: int| 0 <= x < t ==> !linear_reads((#[trigger] e.words[x]).1.index, d as int),
        decreases a.words@.len() - t,
    {
        proof {
            reveal(affine_reads_dim);
        }
        assert(e.words[t as int].1.index == a.words@[t as int].1.index.den());
        if check_linear_reads(&a.words[t].1.index, d) {
            return true;
        }
        t += 1;
    }
    false
}

/// `c` is one of the cells.
pub fn check_listed_cell(cs: &Vec<CellData>, c: &CellData) -> (ok: bool)
    ensures
        ok ==> cells_den(cs@).contains(c.den()),
{
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            k <= cs@.len(),
        decreases cs@.len() - k,
    {
        if cell_eq(&cs[k], c) {
            assert(cells_den(cs@)[k as int] == c.den());
            return true;
        }
        k += 1;
    }
    false
}

/// `cell_reads`, soundly.
fn check_cell_reads(v: &ViewData, d: u64) -> (ok: bool)
    ensures
        ok ==> cell_reads(v.den(), d as int),
{
    let mut c: usize = 0;
    while c < v.cells.len()
        invariant
            c <= v.cells@.len(),
        decreases v.cells@.len() - c,
    {
        if check_affine_reads_dim(&v.cells[c].offset, d) {
            proof {
                reveal(ViewData::den);
                reveal(cell_reads);
                assert(v.den().cells[c as int] == v.cells@[c as int].den());
            }
            return true;
        }
        c += 1;
    }
    false
}

/// `guard_ties`, soundly.
fn check_guard_ties(v: &ViewData, d: u64, e: u64) -> (ok: bool)
    ensures
        ok ==> guard_ties(v.den(), d as int, e as int),
{
    let mut g: usize = 0;
    while g < v.guards.len()
        invariant
            g <= v.guards@.len(),
        decreases v.guards@.len() - g,
    {
        if check_affine_reads_dim(&v.guards[g], d) && check_affine_reads_dim(&v.guards[g], e) {
            proof {
                reveal(ViewData::den);
                reveal(guard_ties);
                assert(v.den().guards[g as int] == v.guards@[g as int].den());
            }
            return true;
        }
        g += 1;
    }
    false
}

/// `comes_of_element`, soundly.
fn check_comes_of_element(v: &ViewData, pinned: bool, d: u64) -> (ok: bool)
    ensures
        ok ==> comes_of_element(v.den(), pinned, d as int),
{
    let mut e: u64 = 1;
    while e < d
        invariant
            1 <= e,
        decreases d - e,
    {
        if !(pinned && e == 3) && check_guard_ties(v, d, e) {
            proof {
                reveal(comes_of_element);
            }
            return true;
        }
        e += 1;
    }
    false
}

/// `coordinate_serves`, soundly.
fn check_coordinate_serves(v: &ViewData, pinned: bool, d: u64) -> (ok: bool)
    ensures
        ok ==> coordinate_serves(v.den(), pinned, d as int),
{
    if !(pinned && d == 3) && !check_comes_of_element(v, pinned, d) {
        return false;
    }
    proof {
        reveal(coordinate_serves);
    }
    if check_cell_reads(v, d) {
        return true;
    }
    let mut e: u64 = 3;
    while e < v.rank
        invariant
            3 <= e,
            pinned && d == 3 || comes_of_element(v.den(), pinned, d as int),
        decreases v.rank - e,
    {
        if check_cell_reads(v, e) && check_guard_ties(v, d, e) {
            proof {
                reveal(coordinate_serves);
                assert(v.den().rank == v.rank) by {
                    reveal(ViewData::den);
                }
            }
            return true;
        }
        e += 1;
    }
    false
}

/// `coordinates_serve`, soundly.
pub fn check_coordinates_serve(v: &ViewData, pinned: bool) -> (ok: bool)
    ensures
        ok ==> coordinates_serve(v.den(), pinned),
{
    let ghost d = v.den();
    assert(d.cells == cells_den(v.cells@) && d.write_units == cells_den(v.write_units@) && d.rank
        == v.rank) by {
        reveal(ViewData::den);
    }
    let mut c: usize = 0;
    let mut own = true;
    while c < v.cells.len() && own
        invariant
            c <= v.cells@.len(),
            d.cells == cells_den(v.cells@) && d.write_units == cells_den(v.write_units@),
            own ==> forall|x: int| 0 <= x < c ==> d.write_units.contains(#[trigger] d.cells[x]),
        decreases v.cells@.len() - c,
    {
        assert(d.cells[c as int] == v.cells@[c as int].den());
        own = check_listed_cell(&v.write_units, &v.cells[c]);
        c += 1;
    }
    if own {
        proof {
            reveal(coordinates_serve);
        }
        return true;
    }
    let mut x: u64 = 3;
    while x < v.rank
        invariant
            3 <= x,
            d == v.den() && d.rank == v.rank,
            forall|y: int| 3 <= y < x ==> #[trigger] coordinate_serves(d, pinned, y),
        decreases v.rank - x,
    {
        if !check_coordinate_serves(v, pinned, x) {
            return false;
        }
        x += 1;
    }
    proof {
        reveal(coordinates_serve);
    }
    true
}

} // verus!
