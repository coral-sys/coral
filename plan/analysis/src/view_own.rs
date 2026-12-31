//! What the in-bounds check of a view gives (`inside::view_fits_pre`), when its event's integer
//! facts hold: every access stays in the buffer it names. The index words of guards and offsets are
//! loaded at every point of the box, also where the guards fail; cells and write units are touched
//! only where the guards hold. `inside::lemma_view_in` is the stronger statement for views that
//! load no page number (cells at every point, no fact needed).
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use crate::inside::*;
use crate::paged::*;
use coral_plan_ir::place::*;
use crate::ranges::*;
use crate::room::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// Every word `a` loads at `pt` is inside its table, a buffer of the frame.
#[verifier::opaque]
pub open spec fn words_own(args: Args, f: ArgFrame, pt: Point, a: Affine) -> bool {
    forall|t: int|
        0 <= t < a.words.len() ==> f.buffers.contains_key((#[trigger] a.words[t]).1.buffer)
            && word_in(args, f, pt, a.words[t].1)
}

/// Cell `c` at `pt` is inside its buffer, a buffer of the frame.
// verus-lint: allow(no-new-open-spec): a buffer of the frame and one subset over byte sets; callers read both parts
pub open spec fn cell_own(m: Mem, args: Args, f: ArgFrame, pt: Point, c: Cell) -> bool {
    f.buffers.contains_key(c.buffer) && cell_in(m, args, f, pt, c)
}

/// Every access of a view stays in the buffer it names: the words of its guards and offsets at
/// every point of the box, and its cells and write units at the points where its guards hold.
#[verifier::opaque]
pub open spec fn view_own(m: Mem, args: Args, f: ArgFrame, v: View) -> bool {
    forall|pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) ==> {
            &&& forall|k: int|
                0 <= k < v.guards.len() ==> words_own(args, f, pt, #[trigger] v.guards[k])
            &&& forall|k: int|
                0 <= k < v.cells.len() ==> words_own(args, f, pt, (#[trigger] v.cells[k]).offset)
            &&& forall|k: int|
                0 <= k < v.write_units.len() ==> words_own(
                    args,
                    f,
                    pt,
                    (#[trigger] v.write_units[k]).offset,
                )
            &&& guards_hold(m, args, pt, v.guards) ==> {
                &&& forall|k: int|
                    0 <= k < v.cells.len() ==> cell_own(m, args, f, pt, #[trigger] v.cells[k])
                &&& forall|k: int|
                    0 <= k < v.write_units.len() ==> cell_own(
                        m,
                        args,
                        f,
                        pt,
                        #[trigger] v.write_units[k],
                    )
            }
        }
}

// ---------------------------------------------------------------- Proofs
/// A buffer the check found is one of the core's frame.
proof fn lemma_buffer_known(f: FrameData, b: BufferIx)
    requires
        buffer_wf(f, b.0 as int),
    ensures
        f.den().buffers.contains_key(BufferId(b.0 as nat)),
{
    reveal(FrameData::den);
}

/// Words that fit are inside their tables.
proof fn lemma_words_own(args: Args, f: FrameData, pt: Point, a: AffineData, bs: Seq<Linear>)
    requires
        params_in(args, f.params@),
        at_box(args, pt, bs),
        forall|b: int| 0 <= b < f.buffers@.len() ==> #[trigger] buf_ready(args, f, b),
        words_fit(f, a, bs),
    ensures
        words_own(args, f.den(), pt, a.den()),
{
    reveal(params_in);
    reveal(words_fit);
    reveal(words_own);
    assert forall|t: int| 0 <= t < a.den().words.len() implies f.den().buffers.contains_key(
        (#[trigger] a.den().words[t]).1.buffer,
    ) && word_in(args, f.den(), pt, a.den().words[t].1) by {
        let w = a.words@[t].1;
        assert(a.den().words[t].1 == w.den());
        assert(buf_ready(args, f, w.buffer.0 as int));
        lemma_buffer_known(f, w.buffer);
        lemma_word_in(args, f, pt, w, bs);
    }
}

/// A cell that fits: its offset's word is inside its table at every point of the box.
proof fn lemma_offset_own(
    args: Args,
    f: FrameData,
    pt: Point,
    c: CellData,
    v: ViewData,
    pre: Seq<AssertData>,
)
    requires
        params_in(args, f.params@),
        at_box(args, pt, linears_den(v.bounds@)),
        forall|b: int| 0 <= b < f.buffers@.len() ==> #[trigger] buf_ready(args, f, b),
        cell_fits(f, c, linears_den(v.bounds@), v, pre),
    ensures
        words_own(args, f.den(), pt, c.offset.den()),
{
    reveal(paged_fits);
    reveal(params_in);
    reveal(words_fit);
    reveal(words_own);
    let bs = linears_den(v.bounds@);
    if c.offset.words@.len() != 0 {
        assert(paged_fits(f, c, bs, v, pre));
        assert(words_fit(f, c.offset, bs));
        lemma_words_own(args, f, pt, c.offset, bs);
    }
}

/// A cell that fits is inside its buffer at a point where the view's guards hold.
proof fn lemma_cell_own(
    m: Mem,
    args: Args,
    f: FrameData,
    pt: Point,
    c: CellData,
    v: ViewData,
    pre: Seq<AssertData>,
)
    requires
        params_in(args, f.params@),
        ints_hold(asserts_den(pre), m, args),
        point_ok(m, args, v.den(), pt),
        at_box(args, pt, linears_den(v.bounds@)),
        forall|b: int| 0 <= b < f.buffers@.len() ==> #[trigger] buf_ready(args, f, b),
        cell_fits(f, c, linears_den(v.bounds@), v, pre),
    ensures
        cell_own(m, args, f.den(), pt, c.den()),
{
    reveal(fits);
    reveal(paged_fits);
    reveal(params_in);
    let bs = linears_den(v.bounds@);
    assert(buf_ready(args, f, c.buffer.0 as int));
    lemma_buffer_known(f, c.buffer);
    if c.offset.words@.len() == 0 {
        lemma_cell_in(m, args, f, pt, c, bs);
    } else {
        lemma_paged_cell_in(m, args, f, pt, c, v, pre);
    }
}

/// **What `view_fits_pre` means**: for every argument the frame admits and every memory where the
/// facts `pre` hold, the view stays in the buffers it names.
pub proof fn lemma_view_own(
    d: Deployment,
    q: nat,
    args: Args,
    m: Mem,
    f: FrameData,
    v: ViewData,
    pre: Seq<AssertData>,
)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == f.den(),
        ints_hold(asserts_den(pre), m, args),
        view_fits_pre(f, v, pre),
    ensures
        view_own(m, args, f.den(), v.den()),
{
    reveal(cells_fit_pre);
    reveal(fits);
    reveal(paged_fits);
    reveal(params_in);
    reveal(view_fits_pre);
    reveal(view_own);
    reveal(words_fit);
    reveal(words_own);
    let (g, w, bs) = (f.den(), v.den(), linears_den(v.bounds@));
    lemma_frame_params(d, q, args, f);
    assert(w.rank == v.rank as nat && w.bounds == bs && w.guards == affines_den(v.guards@)
        && w.cells == cells_den(v.cells@) && w.write_units == cells_den(v.write_units@)) by {
        reveal(ViewData::den);
    }
    assert forall|pt: Point| #[trigger] in_box(args, pt, w.rank, w.bounds) implies {
        &&& forall|k: int|
            0 <= k < w.guards.len() ==> words_own(args, g, pt, #[trigger] w.guards[k])
        &&& forall|k: int|
            0 <= k < w.cells.len() ==> words_own(args, g, pt, (#[trigger] w.cells[k]).offset)
        &&& forall|k: int|
            0 <= k < w.write_units.len() ==> words_own(
                args,
                g,
                pt,
                (#[trigger] w.write_units[k]).offset,
            )
        &&& guards_hold(m, args, pt, w.guards) ==> {
            &&& forall|k: int|
                0 <= k < w.cells.len() ==> cell_own(m, args, g, pt, #[trigger] w.cells[k])
            &&& forall|k: int|
                0 <= k < w.write_units.len() ==> cell_own(
                    m,
                    args,
                    g,
                    pt,
                    #[trigger] w.write_units[k],
                )
        }
    } by {
        assert(at_box(args, pt, bs));
        assert forall|k: int| 0 <= k < w.guards.len() implies words_own(
            args,
            g,
            pt,
            #[trigger] w.guards[k],
        ) by {
            assert(words_fit(f, v.guards@[k], bs));
            lemma_words_own(args, f, pt, v.guards@[k], bs);
        }
        assert forall|k: int| 0 <= k < w.cells.len() implies words_own(
            args,
            g,
            pt,
            (#[trigger] w.cells[k]).offset,
        ) by {
            assert(cell_fits(f, v.cells@[k], bs, v, pre));
            lemma_offset_own(args, f, pt, v.cells@[k], v, pre);
        }
        assert forall|k: int| 0 <= k < w.write_units.len() implies words_own(
            args,
            g,
            pt,
            (#[trigger] w.write_units[k]).offset,
        ) by {
            assert(cell_fits(f, v.write_units@[k], bs, v, pre));
            lemma_offset_own(args, f, pt, v.write_units@[k], v, pre);
        }
        if guards_hold(m, args, pt, w.guards) {
            assert(point_ok(m, args, w, pt));
            assert forall|k: int| 0 <= k < w.cells.len() implies cell_own(
                m,
                args,
                g,
                pt,
                #[trigger] w.cells[k],
            ) by {
                assert(cell_fits(f, v.cells@[k], bs, v, pre));
                lemma_cell_own(m, args, f, pt, v.cells@[k], v, pre);
            }
            assert forall|k: int| 0 <= k < w.write_units.len() implies cell_own(
                m,
                args,
                g,
                pt,
                #[trigger] w.write_units[k],
            ) by {
                assert(cell_fits(f, v.write_units@[k], bs, v, pre));
                lemma_cell_own(m, args, f, pt, v.write_units@[k], v, pre);
            }
        }
    }
}

} // verus!
