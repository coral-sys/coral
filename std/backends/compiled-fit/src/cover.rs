//! **Whether the write views of an event name every byte of a buffer** (`check_all_written`). A new
//! array has nothing of what lay there before, so a byte that the contract does not name would be
//! lost without a word.
//!
//! It is right and not complete: views that fill one another's holes are refused.
use crate::sides::*;
use crate::steps::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// Bytes `from` to `to`, not including it, of buffer `b` are named by the views `ws`, whatever is
/// in memory.
#[verifier::opaque]
pub open spec fn bytes_named(
    f: FrameData,
    ws: Seq<ViewData>,
    b: BufferIx,
    from: int,
    to: int,
) -> bool {
    forall|args: Args, m: Mem, y: int|
        #![trigger params_in(args, f.params@), views_write_bytes(m, args, views_den(ws)), addr_plus(args.base[BufferId(b.0 as nat)], y)]
        params_in(args, f.params@) && args.base.contains_key(BufferId(b.0 as nat)) && from <= y < to
            ==> views_write_bytes(m, args, views_den(ws)).contains(
            addr_plus(args.base[BufferId(b.0 as nat)], y),
        )
}

/// A run of bytes of a buffer, the last not included.
struct Run {
    from: i64,
    to: i64,
}

/// The number of points of each side.
fn sides_of(f: &FrameData, bounds: &Vec<LinearData>) -> (r: Option<Vec<i64>>)
    ensures
        r matches Some(many) ==> many@.len() == bounds@.len() && forall|args: Args, pt: Point|
            #![trigger params_in(args, f.params@), on_sides(many@, pt)]
            params_in(args, f.params@) && on_sides(many@, pt) ==> in_box(
                args,
                pt,
                bounds@.len(),
                linears_den(bounds@),
            ),
{
    let mut many: Vec<i64> = Vec::new();
    while many.len() < bounds.len()
        invariant
            many@.len() <= bounds@.len(),
            forall|k: int, args: Args, pt: Point|
                #![trigger params_in(args, f.params@), eval_linear(args, pt, bounds@[k].den())]
                0 <= k < many@.len() && params_in(args, f.params@) && pt.len() == bounds@.len()
                    ==> eval_linear(args, pt, bounds@[k].den()) == Some(many@[k] as int),
        decreases bounds@.len() - many@.len(),
    {
        let n = fixed(f, &bounds[many.len()], bounds.len())?;
        many.push(n);
    }
    proof {
        reveal(on_sides);
        let bs = linears_den(bounds@);
        assert forall|args: Args, pt: Point|
            #![trigger params_in(args, f.params@), on_sides(many@, pt)]
            params_in(args, f.params@) && on_sides(many@, pt) implies in_box(
            args,
            pt,
            bounds@.len(),
            bs,
        ) by {
            assert forall|k: int|
                #![trigger eval_linear(args, pt, bs[k])]
                0 <= k < bounds@.len() implies (match eval_linear(args, pt, bs[k]) {
                Some(n) => 0 <= pt[k] < n,
                None => false,
            }) by {
                assert(bs[k] == bounds@[k].den());
                assert(eval_linear(args, pt, bounds@[k].den()) == Some(many@[k] as int));
                assert(0 <= pt[k] < many@[k]);
            }
        }
    }
    Some(many)
}

/// The cell of write unit `at.1` of view `at.0` makes one run of `long` bytes: it goes by `goes_by`
/// over the points of `many`.
proof fn lemma_run(
    f: FrameData,
    ws: Seq<ViewData>,
    at: (int, int),
    many: Seq<i64>,
    goes_by: (int, Seq<i64>),
    long: int,
)
    requires
        0 <= at.0 < ws.len() && 0 <= at.1 < ws[at.0].write_units@.len(),
        ws[at.0].guards@.len() == 0 && ws[at.0].rank == ws[at.0].bounds@.len(),
        ws[at.0].write_units@[at.1].offset.words@.len() == 0,
        many.len() == ws[at.0].bounds@.len() && goes_by.1.len() == many.len(),
        forall|args: Args, pt: Point|
            #![trigger params_in(args, f.params@), on_sides(many, pt)]
            params_in(args, f.params@) && on_sides(many, pt) ==> in_box(
                args,
                pt,
                many.len(),
                linears_den(ws[at.0].bounds@),
            ),
        goes(f, ws[at.0].write_units@[at.1].offset.linear.den(), goes_by.0, goes_by.1),
        forall|y: int|
            0 <= y < long ==> #[trigger] reached(
                goes_by.1,
                many,
                ws[at.0].write_units@[at.1].width as int,
                y,
            ),
    ensures
        bytes_named(f, ws, ws[at.0].write_units@[at.1].buffer, goes_by.0, goes_by.0 + long),
{
    reveal(reached);
    reveal(bytes_named);
    let (view, cell, from, steps) = (ws[at.0], ws[at.0].write_units@[at.1], goes_by.0, goes_by.1);
    let (b, width) = (BufferId(cell.buffer.0 as nat), cell.width as int);
    assert forall|args: Args, m: Mem, y: int|
        #![trigger params_in(args, f.params@), views_write_bytes(m, args, views_den(ws)), addr_plus(args.base[b], y)]
        params_in(args, f.params@) && args.base.contains_key(b) && from <= y < from
            + long implies views_write_bytes(m, args, views_den(ws)).contains(
        addr_plus(args.base[b], y),
    ) by {
        assert(reached(steps, many, width, y - from));
        let pt = choose|pt: Point|
            on_sides(many, pt) && #[trigger] has_byte(steps, width, pt, y - from);
        let (x, v, c) = (addr_plus(args.base[b], y), view.den(), cell.den());
        reveal(ViewData::den);
        assert(in_box(args, pt, v.rank, v.bounds));
        assert(guards_hold(m, args, pt, v.guards)) by {
            reveal(guards_hold);
        }
        assert(point_ok(m, args, v, pt));
        assert(eval_linear(args, pt, c.offset.linear) == Some(from + along(steps, pt, steps.len())))
            by {
            reveal(goes);
            reveal(on_sides);
        }
        reveal(sum_words);
        assert(cell_bytes(m, args, pt, c).contains(x));
        assert(v.write_units[at.1] == c);
        assert(cells_bytes(m, args, pt, v.write_units).contains(x)) by {
            reveal(cells_bytes);
        }
        assert(view_write_bytes(m, args, v).contains(x)) by {
            reveal(view_write_bytes);
        }
        assert(views_den(ws)[at.0] == v);
        reveal(views_write_bytes);
    }
}

/// The run of bytes that write unit `u` of view `w` makes.
fn run_of(f: &FrameData, ws: &Vec<ViewData>, w: usize, u: usize) -> (r: Option<Run>)
    requires
        w < ws@.len() && u < ws@[w as int].write_units@.len(),
    ensures
        r matches Some(x) ==> bytes_named(
            *f,
            ws@,
            ws@[w as int].write_units@[u as int].buffer,
            x.from as int,
            x.to as int,
        ),
{
    let view = &ws[w];
    let cell = &view.write_units[u];
    if !view.guards.is_empty() || view.rank != view.bounds.len() as u64
        || !cell.offset.words.is_empty() || cell.width > 0x7fff_ffff {
        return None;
    }
    let many = sides_of(f, &view.bounds)?;
    let (from, steps) = stepped(f, &cell.offset.linear, view.bounds.len())?;
    let long = run_of_sides(&steps, &many, cell.width as i64)?;
    let to = from.checked_add(long)?;
    proof {
        lemma_run(*f, ws@, (w as int, u as int), many@, (from as int, steps@), long as int);
    }
    Some(Run { from, to })
}

/// Two runs that meet are one.
proof fn lemma_joined(f: FrameData, ws: Seq<ViewData>, b: BufferIx, end: int, from: int, to: int)
    requires
        bytes_named(f, ws, b, 0, end),
        bytes_named(f, ws, b, from, to),
        from <= end,
    ensures
        bytes_named(f, ws, b, 0, to),
{
    reveal(bytes_named);
}

/// Every run of the views `ws` in buffer `b`. One that cannot be reckoned is left out.
fn runs_of(f: &FrameData, ws: &Vec<ViewData>, b: BufferIx) -> (r: Vec<Run>)
    ensures
        forall|k: int|
            0 <= k < r@.len() ==> bytes_named(
                *f,
                ws@,
                b,
                (#[trigger] r@[k]).from as int,
                r@[k].to as int,
            ),
{
    let mut runs: Vec<Run> = Vec::new();
    let mut w: usize = 0;
    while w < ws.len()
        invariant
            w <= ws@.len(),
            forall|k: int|
                0 <= k < runs@.len() ==> bytes_named(
                    *f,
                    ws@,
                    b,
                    (#[trigger] runs@[k]).from as int,
                    runs@[k].to as int,
                ),
        decreases ws@.len() - w,
    {
        let mut u: usize = 0;
        while u < ws[w].write_units.len()
            invariant
                w < ws@.len(),
                u <= ws@[w as int].write_units@.len(),
                forall|k: int|
                    0 <= k < runs@.len() ==> bytes_named(
                        *f,
                        ws@,
                        b,
                        (#[trigger] runs@[k]).from as int,
                        runs@[k].to as int,
                    ),
            decreases ws@[w as int].write_units@.len() - u,
        {
            if ws[w].write_units[u].buffer.0 == b.0 {
                if let Some(run) = run_of(f, ws, w, u) {
                    runs.push(run);
                }
            }
            u += 1;
        }
        w += 1;
    }
    runs
}

/// Whether the views `ws` name each of the first `long` bytes of buffer `b`, at every step of the
/// server and whatever is in memory.
pub fn check_all_written(f: &FrameData, ws: &Vec<ViewData>, b: BufferIx, long: i64) -> (ok: bool)
    ensures
        ok ==> bytes_named(*f, ws@, b, 0, long as int),
{
    let runs = runs_of(f, ws, b);
    let mut end: i64 = 0;
    assert(bytes_named(*f, ws@, b, 0, 0)) by {
        reveal(bytes_named);
    }
    let mut round: usize = 0;
    // Each round goes on by a run at least, or none is left that joins.
    while round < runs.len() && end < long
        invariant
            bytes_named(*f, ws@, b, 0, end as int),
            forall|k: int|
                0 <= k < runs@.len() ==> bytes_named(
                    *f,
                    ws@,
                    b,
                    (#[trigger] runs@[k]).from as int,
                    runs@[k].to as int,
                ),
        decreases runs@.len() - round,
    {
        let mut k: usize = 0;
        while k < runs.len()
            invariant
                k <= runs@.len(),
                bytes_named(*f, ws@, b, 0, end as int),
                forall|k: int|
                    0 <= k < runs@.len() ==> bytes_named(
                        *f,
                        ws@,
                        b,
                        (#[trigger] runs@[k]).from as int,
                        runs@[k].to as int,
                    ),
            decreases runs@.len() - k,
        {
            if runs[k].from <= end && end < runs[k].to {
                proof {
                    lemma_joined(
                        *f,
                        ws@,
                        b,
                        end as int,
                        runs@[k as int].from as int,
                        runs@[k as int].to as int,
                    );
                }
                end = runs[k].to;
            }
            k += 1;
        }
        round += 1;
    }
    proof {
        reveal(bytes_named);
    }
    end >= long
}

} // verus!
