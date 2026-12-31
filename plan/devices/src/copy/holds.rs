//! **A block holds a view** (`block_holds`): the block is the flat block a copy reads or writes
//! (`block_read`), of constant length, and every cell of the view lies in its bytes over the view's
//! box, at every argument in the plan's parameter ranges. So the bytes the view reads are bytes the
//! block reads (`lemma_block_holds`). The host's read is judged by it: the host reads the whole
//! block that the read-back wrote, of which a plan's exit fact may name a part, the rows that are
//! live.
use coral_plan_analysis::span::*;
use super::*;
#[cfg(verus_keep_ghost)]
use super::meets::inside::{lemma_cell_in_block, lemma_footprint_cells};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::lemma_frame_params;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::params_in;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{args_ok, Deployment};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Cell `c` of a view over the box `bs` lies in block `b`'s buffer and in its bytes, and loads no
/// index word.
pub closed spec fn cell_held(f: FrameData, b: ViewData, bs: Seq<LinearData>, c: CellData) -> bool {
    &&& c.buffer == b.cells@[0].buffer && c.offset.words@.len() == 0
    &&& within(
        f.params@,
        block_first(b),
        b.bounds@[0].den(),
        b.cells@[0].width as int,
        c.offset.linear.den(),
        linears_den(bs),
        c.width as int,
    )
}

/// Every cell of view `v` lies in the bytes of block `b`, in frame `f`, whether the block is read
/// or written.
pub closed spec fn block_has(f: FrameData, b: ViewData, v: ViewData) -> bool {
    &&& block_read(b) && b.bounds@[0].terms@.len() == 0
    &&& v.rank == v.bounds@.len()
    &&& forall|c: int|
        0 <= c < v.cells@.len() ==> cell_held(f, b, v.bounds@, #[trigger] v.cells@[c])
}

/// **Block `b` holds view `v`**, in frame `f` (module doc). `b` names nothing it writes.
#[verifier::opaque]
pub closed spec fn block_holds(f: FrameData, b: ViewData, v: ViewData) -> bool {
    b.write_units@.len() == 0 && block_has(f, b, v)
}

/// `block_holds`, soundly.
pub fn check_block_holds(f: &FrameData, b: &ViewData, v: &ViewData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> block_holds(*f, *b, *v),
{
    proof {
        reveal(block_holds);
    }
    b.write_units.is_empty() && check_block_has(f, b, v, steps)
}

/// `block_has`, soundly.
pub fn check_block_has(f: &FrameData, b: &ViewData, v: &ViewData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> block_has(*f, *b, *v),
{
    if !check_block_read(b) || !b.bounds[0].terms.is_empty() || v.rank != v.bounds.len() as u64 {
        return false;
    }
    let first = first_block_byte(b);
    let mut c: usize = 0;
    while c < v.cells.len()
        invariant
            c <= v.cells@.len(),
            block_read(*b),
            first.den() == block_first(*b),
            forall|i: int| 0 <= i < c ==> cell_held(*f, *b, v.bounds@, #[trigger] v.cells@[i]),
        decreases v.cells@.len() - c,
    {
        *steps = steps.saturating_add(1);
        let x = &v.cells[c];
        if x.buffer.0 != b.cells[0].buffer.0 || !x.offset.words.is_empty() {
            return false;
        }
        if !check_cell_within_span(
            &f.params,
            &first,
            &b.bounds[0],
            b.cells[0].width as i64,
            &x.offset.linear,
            &v.bounds,
            x.width,
        ) {
            return false;
        }
        c += 1;
    }
    true
}

/// What the form of a block that holds a view says of the two, in the core's terms.
pub proof fn lemma_block_form(f: FrameData, b: ViewData, v: ViewData)
    requires
        block_holds(f, b, v),
    ensures
        b.den().rank == 1 && b.den().bounds.len() == 1 && b.den().bounds[0] == lin_c(
            b.den().bounds[0].constant,
        ),
        b.den().guards.len() == 0 && b.den().write_units.len() == 0,
        b.den().cells.len() == 1 && b.den().cells[0].offset.words.len() == 0,
        b.cells@.len() == 1,
        forall|c: int|
            0 <= c < v.den().cells.len() ==> (#[trigger] v.den().cells[c]).buffer
                == b.den().cells[0].buffer,
{
    reveal(block_holds);
    reveal(ViewData::den);
    let l = b.bounds@[0].den();
    assert(b.den().bounds[0] == l);
    assert(l.terms =~= Seq::empty() && l.stride_terms =~= Seq::empty());
    assert(b.den().cells[0] == b.cells@[0].den());
    assert(b.den().cells[0].offset.words.len() == 0);
    assert forall|c: int| 0 <= c < v.den().cells.len() implies (#[trigger] v.den().cells[c]).buffer
        == b.den().cells[0].buffer by {
        assert(cell_held(f, b, v.bounds@, v.cells@[c]));
    }
}

/// A held view with no guard, whose write units load no index word, loads none.
proof fn lemma_held_free(f: FrameData, b: ViewData, v: ViewData)
    requires
        block_holds(f, b, v),
        v.guards@.len() == 0,
        forall|k: int|
            0 <= k < v.write_units@.len() ==> (#[trigger] v.write_units@[k]).offset.words@.len()
                == 0,
    ensures
        view_word_free(v.den()),
{
    reveal(block_holds);
    reveal(ViewData::den);
    let vd = v.den();
    assert forall|c: int| 0 <= c < vd.cells.len() implies (
    #[trigger] vd.cells[c]).offset.words.len() == 0 by {
        assert(cell_held(f, b, v.bounds@, v.cells@[c]));
    }
    assert forall|c: int| 0 <= c < vd.write_units.len() implies (
    #[trigger] vd.write_units[c]).offset.words.len() == 0 by {
        assert(v.write_units@[c].offset.words@.len() == 0);
    }
}

/// A block of the form lies in its one cell's buffer.
proof fn lemma_block_in(b: ViewData)
    requires
        b.cells@.len() == 1,
        b.write_units@.len() == 0,
    ensures
        view_in(b.den(), BufferId(b.cells@[0].buffer.0 as nat)),
{
    reveal(ViewData::den);
    assert(b.den().cells[0] == b.cells@[0].den());
}

/// One byte of a held view is a byte of the block.
proof fn lemma_held_byte(f: FrameData, b: ViewData, v: ViewData, args: Args, m: Mem, y: Addr)
    requires
        block_holds(f, b, v),
        params_in(args, f.params@),
        view_word_free(v.den()),
        view_footprint(m, args, v.den()).contains(y),
    ensures
        view_footprint(m, args, b.den()).contains(y),
{
    let pt = lemma_footprint_cells(m, args, v.den(), y);
    let c = choose|c: int|
        0 <= c < v.den().cells.len() && #[trigger] cell_bytes(
            m,
            args,
            pt,
            v.den().cells[c],
        ).contains(y);
    assert(v.den().cells.len() == v.cells@.len() && v.den().cells[c] == v.cells@[c].den()
        && v.den().bounds == linears_den(v.bounds@) && v.den().rank == v.rank) by {
        reveal(ViewData::den);
    }
    reveal(block_holds);
    assert(cell_held(f, b, v.bounds@, v.cells@[c]));
    lemma_block_in(b);
    lemma_cell_in_block(m, args, f.params@, b, (v.cells@[c], linears_den(v.bounds@)), (pt, y));
}

/// **The bytes a held view reads are bytes the block reads**, at every argument that plan `q`
/// admits and every memory. The view has no guard, and its write units load no index word.
pub proof fn lemma_block_holds(
    d: Deployment,
    q: nat,
    f: FrameData,
    b: ViewData,
    v: ViewData,
    args: Args,
    m: Mem,
)
    requires
        block_holds(f, b, v),
        d.plans[q as int].frame == f.den(),
        args_ok(d, q, args),
        v.guards@.len() == 0,
        forall|k: int|
            0 <= k < v.write_units@.len() ==> (#[trigger] v.write_units@[k]).offset.words@.len()
                == 0,
    ensures
        view_footprint(m, args, v.den()).subset_of(view_footprint(m, args, b.den())),
{
    lemma_frame_params(d, q, args, f);
    lemma_held_free(f, b, v);
    assert forall|y: Addr| #[trigger]
        view_footprint(m, args, v.den()).contains(y) implies view_footprint(
        m,
        args,
        b.den(),
    ).contains(y) by {
        lemma_held_byte(f, b, v, args, m, y);
    }
}

} // verus!
