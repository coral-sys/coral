//! **The cells of a value lie apart.** A value whose elements have two cells, as codes and a scale
//! for each block, has them on different bytes: no byte is of a code and of a scale. A contract
//! that said the opposite could be met by no kernel, and what is proved of a run that keeps to its
//! contracts would then say nothing.
//!
//! The rule goes by the place of a cell in its element: whatever two elements are taken, the first
//! cell of one and the second of the other share no byte (`boxed_cells::cells_miss`). The same cell
//! of two elements may be the same bytes; that is what a scale is for. The same holds of the cells
//! of two outputs that one kernel writes (`views_apart`): the core compares their write units, and
//! a scale is no write unit, since no element owns it.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::boxed_cells::*;
use crate::overlap::answered::Answers;
use coral_plan_ir::data::*;
use coral_graph_ir::steps::count;
#[cfg(verus_keep_ghost)]
use {
    crate::inside::{buf_ready, cell_in, cells_in, lemma_frame_params, view_in},
    coral_spec::execution::plan_verifier::{args_ok, Deployment},
};
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// **No byte is of two cells of view `v`** (`lemma_cells_apart` says it of the bytes).
#[verifier::opaque]
pub open spec fn cells_apart(f: FrameData, v: ViewData) -> bool {
    forall|i: int, j: int|
        0 <= i < j < v.cells@.len() ==> cells_miss(
            f,
            boxed(v, #[trigger] v.cells@[i]),
            boxed(v, #[trigger] v.cells@[j]),
        )
}

/// **No byte is of a cell of view `u` and of one of view `v`.**
#[verifier::opaque]
pub open spec fn views_apart(f: FrameData, u: ViewData, v: ViewData) -> bool {
    forall|i: int, j: int|
        0 <= i < u.cells@.len() && 0 <= j < v.cells@.len() ==> cells_miss(
            f,
            boxed(u, #[trigger] u.cells@[i]),
            boxed(v, #[trigger] v.cells@[j]),
        )
}

// ---------------------------------------------------------------- What it says of the bytes
/// A view and a point of its box, for one plan's arguments: the view stays in its buffers.
// verus-lint: allow(no-new-open-spec): what a lemma on two views asks of each
pub open spec fn view_at(m: Mem, args: Args, f: FrameData, v: ViewData, pt: Point) -> bool {
    view_in(m, args, f.den(), v.den()) && in_box(args, pt, v.den().rank, v.den().bounds)
}

/// Two cells that are apart, at any two points of their boxes, share no byte.
proof fn lemma_pair_apart(
    q: (Deployment, nat),
    args: Args,
    m: Mem,
    f: FrameData,
    x: (ViewData, int, Point),
    y: (ViewData, int, Point),
)
    requires
        args_ok(q.0, q.1, args) && q.0.plans[q.1 as int].frame == f.den(),
        view_at(m, args, f, x.0, x.2) && view_at(m, args, f, y.0, y.2),
        0 <= x.1 < x.0.cells@.len() && 0 <= y.1 < y.0.cells@.len(),
        cells_miss(f, boxed(x.0, x.0.cells@[x.1]), boxed(y.0, y.0.cells@[y.1])),
    ensures
        cell_bytes(m, args, x.2, x.0.den().cells[x.1]).disjoint(
            cell_bytes(m, args, y.2, y.0.den().cells[y.1]),
        ),
{
    lemma_frame_params(q.0, q.1, args, f);
    lemma_cell_of(m, args, f, x);
    lemma_cell_of(m, args, f, y);
    lemma_boxed_bytes(m, args, x.2);
    lemma_boxed_bytes(m, args, y.2);
    lemma_boxed_miss(
        q.0,
        q.1,
        f,
        m,
        args,
        (boxed(x.0, x.0.cells@[x.1]), x.2),
        (boxed(y.0, y.0.cells@[y.1]), y.2),
    );
}

/// Cell `x.1` of view `x.0` lies in its buffer at the point.
proof fn lemma_cell_of(m: Mem, args: Args, f: FrameData, x: (ViewData, int, Point))
    requires
        view_at(m, args, f, x.0, x.2) && 0 <= x.1 < x.0.cells@.len(),
    ensures
        x.0.den().cells[x.1] == x.0.cells@[x.1].den(),
        in_box(args, x.2, x.0.bounds@.len(), linears_den(x.0.bounds@)),
        cell_in(m, args, f.den(), x.2, x.0.cells@[x.1].den()),
{
    let v = x.0.den();
    assert(v.bounds == linears_den(x.0.bounds@) && v.cells[x.1] == x.0.cells@[x.1].den()
        && v.cells.len() == x.0.cells@.len()) by {
        reveal(ViewData::den);
    }
    reveal(view_in);
    assert(cells_in(m, args, f.den(), x.2, v.cells));
    reveal(cells_in);
}

/// **No byte is of two cells**: cell `c.0` of the element at one point of the box and cell `c.1` of
/// the element at another share none, for every argument that the frame admits. The two points may
/// be one.
pub proof fn lemma_cells_apart(
    q: (Deployment, nat),
    args: Args,
    m: Mem,
    f: FrameData,
    v: ViewData,
    pts: (Point, Point),
    c: (int, int),
)
    requires
        args_ok(q.0, q.1, args) && q.0.plans[q.1 as int].frame == f.den(),
        cells_apart(f, v) && view_at(m, args, f, v, pts.0) && view_at(m, args, f, v, pts.1),
        0 <= c.0 < c.1 < v.cells@.len(),
    ensures
        cell_bytes(m, args, pts.0, v.den().cells[c.0]).disjoint(
            cell_bytes(m, args, pts.1, v.den().cells[c.1]),
        ),
{
    reveal(cells_apart);
    lemma_pair_apart(q, args, m, f, (v, c.0, pts.0), (v, c.1, pts.1));
}

/// **Nor of a cell of each of two views** that are apart.
pub proof fn lemma_views_apart(
    q: (Deployment, nat),
    args: Args,
    m: Mem,
    f: FrameData,
    x: (ViewData, int, Point),
    y: (ViewData, int, Point),
)
    requires
        args_ok(q.0, q.1, args) && q.0.plans[q.1 as int].frame == f.den(),
        views_apart(f, x.0, y.0) && view_at(m, args, f, x.0, x.2) && view_at(m, args, f, y.0, y.2),
        0 <= x.1 < x.0.cells@.len() && 0 <= y.1 < y.0.cells@.len(),
    ensures
        cell_bytes(m, args, x.2, x.0.den().cells[x.1]).disjoint(
            cell_bytes(m, args, y.2, y.0.den().cells[y.1]),
        ),
{
    reveal(views_apart);
    lemma_pair_apart(q, args, m, f, x, y);
}

// ---------------------------------------------------------------- Executable
/// **`cells_apart`, or the first two cells that may share a byte.** A view of one cell costs one
/// comparison.
pub fn check_cells_apart(f: &FrameData, v: &ViewData, asked: &mut Answers, steps: &mut u64) -> (r:
    Result<(), (usize, usize)>)
    ensures
        r is Ok ==> cells_apart(*f, *v),
{
    count(steps, 1);
    let n = v.cells.len();
    if n < 2 {
        proof {
            reveal(cells_apart);
        }
        return Ok(());
    }
    let mut j: usize = 1;
    while j < n
        invariant
            1 <= j <= n && n == v.cells@.len(),
            forall|a: int, b: int|
                0 <= a < b < j ==> cells_miss(
                    *f,
                    boxed(*v, #[trigger] v.cells@[a]),
                    boxed(*v, #[trigger] v.cells@[b]),
                ),
        decreases n - j,
    {
        let mut i: usize = 0;
        while i < j
            invariant
                i <= j < n && n == v.cells@.len(),
                forall|a: int|
                    0 <= a < i ==> cells_miss(
                        *f,
                        boxed(*v, #[trigger] v.cells@[a]),
                        boxed(*v, v.cells@[j as int]),
                    ),
            decreases j - i,
        {
            count(steps, 1);
            if !check_cells_miss(
                f,
                boxed_ref(v, &v.cells[i], 0),
                boxed_ref(v, &v.cells[j], 0),
                asked,
                steps,
            ) {
                return Err((i, j));
            }
            i += 1;
        }
        j += 1;
    }
    proof {
        reveal(cells_apart);
    }
    Ok(())
}

/// **`views_apart`, or the first cell of each that may share a byte.**
pub fn check_views_apart(
    f: &FrameData,
    u: &ViewData,
    v: &ViewData,
    asked: &mut Answers,
    steps: &mut u64,
) -> (r: Result<(), (usize, usize)>)
    ensures
        r is Ok ==> views_apart(*f, *u, *v),
{
    let mut i: usize = 0;
    while i < u.cells.len()
        invariant
            i <= u.cells@.len(),
            forall|a: int, b: int|
                0 <= a < i && 0 <= b < v.cells@.len() ==> cells_miss(
                    *f,
                    boxed(*u, #[trigger] u.cells@[a]),
                    boxed(*v, #[trigger] v.cells@[b]),
                ),
        decreases u.cells@.len() - i,
    {
        let mut j: usize = 0;
        while j < v.cells.len()
            invariant
                j <= v.cells@.len() && i < u.cells@.len(),
                forall|b: int|
                    0 <= b < j ==> cells_miss(
                        *f,
                        boxed(*u, u.cells@[i as int]),
                        boxed(*v, #[trigger] v.cells@[b]),
                    ),
            decreases v.cells@.len() - j,
        {
            count(steps, 1);
            if !check_cells_miss(
                f,
                boxed_ref(u, &u.cells[i], 0),
                boxed_ref(v, &v.cells[j], 0),
                asked,
                steps,
            ) {
                return Err((i, j));
            }
            j += 1;
        }
        i += 1;
    }
    proof {
        reveal(views_apart);
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests;
