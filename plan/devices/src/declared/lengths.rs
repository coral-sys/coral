//! **A declared kernel keeps to the lengths that it states** ([`keeps_lengths`]): each launch reads
//! and writes, by its own views, nothing past the bytes that the declaration states of a buffer
//! (`RoleData::bytes`).
//!
//! Two buffers of a kernel are told apart by those lengths (`roles_apart`), and the plan may put
//! both into one of its own. So a length that is shorter than what the views reach would let one
//! buffer be written where the other is read, and the plan's own bounds would not see it: they hold
//! a view inside the plan's buffer, which has both.
//!
//! It is asked at every count that the plan serves, and no further, under the facts that each
//! launch asks for, but for those that it asks for the value alone (`DeclaredKernel::for_value`):
//! so a kernel whose length rests on one of these is refused. A declaration may allow a count at
//! which nothing is read and which no plan serves, such as a record of no rows; the bounds check,
//! which is sound and not exact, would refuse it for the row before the first. A field of a struct
//! that is passed by value is an argument like any other: what it points to is told by the same
//! views.
//!
//! **Not asked**: how far a launch reaches in a buffer whose length is not told, such as the pages
//! of a pool, for that hangs on the plan. No other buffer of the kernel may lie in the plan's
//! buffer of such a one (`roles_apart`), and the plan's own bounds hold what is touched there. The
//! tables that say where in it a launch goes have lengths of their own, and are asked.
use super::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::kernels::RoleData;
use crate::contract_bytes::for_value::copy_unmarked;
#[cfg(verus_keep_ghost)]
use crate::contract_bytes::for_value::{asked_unmarked, lemma_all_unmarked};
use coral_plan_analysis::inside::check_range_in_buffer;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::{cell_fits, fits};
use coral_plan_analysis::paged::check_paged_cell_fits;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{word_width, Linear};

verus! {

/// The bytes of buffer `r`: those that are stated. One whose length is not told has as many as a
/// number can count, so that the place of a word in it can be told; nothing is asked of its end.
spec fn room_of(r: RoleData) -> int {
    match r.bytes {
        Some(n) => n as int,
        None => i64::MAX as int,
    }
}

/// Range `i` of `ps` is the one in which the plan with frame `g` serves the parameter that `o`
/// names there.
spec fn is_served(g: FrameData, o: OriginData, ps: Seq<(i64, i64)>, i: int) -> bool {
    o.params@[i].0 < g.params@.len() && ps[i] == g.params@[o.params@[i].0 as int]
}

/// `ps` are the ranges in which the plan with frame `g` serves the kernel's parameters, as `o`
/// names them.
spec fn ranges_served(g: FrameData, o: OriginData, ps: Seq<(i64, i64)>) -> bool {
    ps.len() == o.params@.len() && forall|i: int|
        0 <= i < ps.len() ==> #[trigger] is_served(g, o, ps, i)
}

/// `f` has the buffers of kernel `x` side by side, each as long as it is stated, and the ranges in
/// which the plan with frame `g` serves its parameters.
spec fn own_frame(x: DeclaredKernel, g: FrameData, o: OriginData, f: FrameData) -> bool {
    &&& ranges_served(g, o, f.params@)
    &&& f.allocs@.len() == 1 && f.allocs@[0].tiles@.len() == x.roles@.len() && f.buffers@.len()
        == x.roles@.len()
    &&& forall|i: int|
        0 <= i < x.roles@.len() ==> #[trigger] f.buffers@[i] == (BufferData {
            alloc: 0,
            first: i as u64,
            count: 1,
        })
    &&& forall|i: int|
        0 <= i < x.roles@.len() ==> (#[trigger] f.allocs@[0].tiles@[i]).den() == (Linear {
            constant: room_of(x.roles@[i]),
            terms: Seq::empty(),
            stride_terms: Seq::empty(),
        })
}

/// The kernel has buffer `b`, and its length is told.
spec fn told(x: DeclaredKernel, b: u64) -> bool {
    b < x.roles@.len() && x.roles@[b as int].bytes is Some
}

/// Each index word of `a` is one of a buffer of the kernel, and inside it over the box `bs` if its
/// length is told.
spec fn words_kept(x: DeclaredKernel, f: FrameData, a: AffineData, bs: Seq<Linear>) -> bool {
    forall|k: int|
        0 <= k < a.words@.len() ==> {
            let w = (#[trigger] a.words@[k]).1;
            let n = word_width(w.kind.den()) as int;
            w.buffer.0 < x.roles@.len() && (told(x, w.buffer.0) ==> fits(
                f,
                w.buffer.0 as int,
                w.index.den(),
                bs,
                n,
                n,
            ))
        }
}

/// Cell `c` of view `v` is one of a buffer of the kernel, and inside it under the facts `pre` if
/// its length is told; so is each word that says where it lies.
spec fn cell_kept(
    x: DeclaredKernel,
    f: FrameData,
    c: CellData,
    v: ViewData,
    pre: Seq<AssertData>,
) -> bool {
    &&& c.buffer.0 < x.roles@.len() && words_kept(x, f, c.offset, linears_den(v.bounds@))
    &&& told(x, c.buffer.0) ==> cell_fits(f, c, linears_den(v.bounds@), v, pre)
}

spec fn cells_kept(
    x: DeclaredKernel,
    f: FrameData,
    cs: Seq<CellData>,
    v: ViewData,
    pre: Seq<AssertData>,
) -> bool {
    forall|i: int| 0 <= i < cs.len() ==> cell_kept(x, f, #[trigger] cs[i], v, pre)
}

/// Everything that view `v` touches, its cells, what a write through it stores and each index word,
/// is inside the kernel's buffers of told length.
spec fn view_kept(x: DeclaredKernel, f: FrameData, v: ViewData, pre: Seq<AssertData>) -> bool {
    &&& v.rank == v.bounds@.len()
    &&& cells_kept(x, f, v.cells@, v, pre) && cells_kept(x, f, v.write_units@, v, pre)
    &&& forall|g: int|
        0 <= g < v.guards@.len() ==> words_kept(
            x,
            f,
            #[trigger] v.guards@[g],
            linears_den(v.bounds@),
        )
}

spec fn views_kept(
    x: DeclaredKernel,
    f: FrameData,
    vs: Seq<ViewData>,
    pre: Seq<AssertData>,
) -> bool {
    forall|i: int| 0 <= i < vs.len() ==> view_kept(x, f, #[trigger] vs[i], pre)
}

/// Event `e` reads and writes inside the kernel's buffers of told length, by what it asks and does
/// not ask for the value alone.
spec fn event_kept(x: DeclaredKernel, f: FrameData, e: EventData) -> bool {
    exists|pre: Seq<AssertData>| #[trigger]
        asked_unmarked(pre, e.int_pre@, x.for_value@) && views_kept(x, f, e.reads@, pre)
            && views_kept(x, f, e.writes@, pre)
}

/// **Every launch of kernel `x` reads and writes inside its buffers, each as long as the
/// declaration states** if it states a length, at every value of the parameters that the plan with
/// frame `g` serves, where the launch's own facts hold. **What it asks for the value alone is not
/// counted among them**: a plan that states no value does not ask it.
pub closed spec fn keeps_lengths(x: DeclaredKernel, g: FrameData, o: OriginData) -> bool {
    exists|f: FrameData| #[trigger]
        own_frame(x, g, o, f) && forall|e: int|
            0 <= e < x.contract.events@.len() ==> event_kept(x, f, #[trigger] x.contract.events@[e])
}

/// With the next range behind them all are still served.
proof fn lemma_one_more_served(
    g: FrameData,
    o: OriginData,
    before: Seq<(i64, i64)>,
    ps: Seq<(i64, i64)>,
)
    requires
        before.len() < o.params@.len(),
        o.params@[before.len() as int].0 < g.params@.len(),
        ps == before.push(g.params@[o.params@[before.len() as int].0 as int]),
        forall|j: int| 0 <= j < before.len() ==> #[trigger] is_served(g, o, before, j),
    ensures
        forall|j: int| 0 <= j < ps.len() ==> #[trigger] is_served(g, o, ps, j),
{
    assert forall|j: int| 0 <= j < ps.len() implies #[trigger] is_served(g, o, ps, j) by {
        if j < before.len() {
            assert(is_served(g, o, before, j));
            assert(ps[j] == before[j]);
        }
    }
}

/// The frame of the kernel's own buffers; `None` where a length is no 64-bit number with a sign, or
/// the plan has no such parameter.
fn make_own_frame(x: &DeclaredKernel, g: &FrameData, o: &OriginData) -> (r: Option<FrameData>)
    ensures
        r matches Some(f) ==> own_frame(*x, *g, *o, f),
{
    let mut params: Vec<(i64, i64)> = Vec::new();
    let mut i: usize = 0;
    while i < o.params.len()
        invariant
            i <= o.params@.len(),
            params@.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] is_served(*g, *o, params@, j),
        decreases o.params@.len() - i,
    {
        let p = o.params[i].0;
        if p >= g.params.len() as u64 {
            return None;
        }
        let ghost before = params@;
        params.push(g.params[p as usize]);
        proof {
            lemma_one_more_served(*g, *o, before, params@);
        }
        i += 1;
    }
    assert(ranges_served(*g, *o, params@));
    let mut tiles: Vec<LinearData> = Vec::new();
    let mut buffers: Vec<BufferData> = Vec::new();
    let mut i: usize = 0;
    while i < x.roles.len()
        invariant
            i <= x.roles@.len(),
            tiles@.len() == i && buffers@.len() == i,
            forall|j: int|
                0 <= j < i ==> #[trigger] buffers@[j] == (BufferData {
                    alloc: 0,
                    first: j as u64,
                    count: 1,
                }),
            forall|j: int|
                0 <= j < i ==> (#[trigger] tiles@[j]).den() == (Linear {
                    constant: room_of(x.roles@[j]),
                    terms: Seq::empty(),
                    stride_terms: Seq::empty(),
                }),
        decreases x.roles@.len() - i,
    {
        let constant = match x.roles[i].bytes {
            Some(n) if n > i64::MAX as u64 => {
                return None;
            },
            Some(n) => n as i64,
            None => i64::MAX,
        };
        let tile = LinearData { constant, terms: Vec::new(), stride_terms: Vec::new() };
        assert(tile.den().terms =~= Seq::empty());
        assert(tile.den().stride_terms =~= Seq::empty());
        tiles.push(tile);
        buffers.push(BufferData { alloc: 0, first: i as u64, count: 1 });
        i += 1;
    }
    let allocs: Vec<AllocData> = vec![AllocData { device: 0, tiles }];
    Some(FrameData { params, allocs, buffers })
}

fn check_words_kept(x: &DeclaredKernel, f: &FrameData, a: &AffineData, bs: &Vec<LinearData>) -> (r:
    bool)
    ensures
        r ==> words_kept(*x, *f, *a, linears_den(bs@)),
{
    let mut steps: u64 = 0;
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            k <= a.words@.len(),
            forall|j: int|
                0 <= j < k ==> {
                    let w = (#[trigger] a.words@[j]).1;
                    let n = word_width(w.kind.den()) as int;
                    w.buffer.0 < x.roles@.len() && (told(*x, w.buffer.0) ==> fits(
                        *f,
                        w.buffer.0 as int,
                        w.index.den(),
                        linears_den(bs@),
                        n,
                        n,
                    ))
                },
        decreases a.words@.len() - k,
    {
        let w = &a.words[k].1;
        let n = kind_width(&w.kind);
        if w.buffer.0 >= x.roles.len() as u64 {
            return false;
        }
        if x.roles[w.buffer.0 as usize].bytes.is_some() && !check_range_in_buffer(
            f,
            w.buffer.0,
            &w.index,
            bs,
            n as i64,
            n,
            &mut steps,
        ) {
            return false;
        }
        k += 1;
    }
    true
}

fn check_cells_kept(
    x: &DeclaredKernel,
    f: &FrameData,
    cs: &[CellData],
    v: &ViewData,
    pre: &Vec<AssertData>,
) -> (r: bool)
    ensures
        r ==> cells_kept(*x, *f, cs@, *v, pre@),
{
    let mut steps: u64 = 0;
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
            forall|j: int| 0 <= j < i ==> cell_kept(*x, *f, #[trigger] cs@[j], *v, pre@),
        decreases cs@.len() - i,
    {
        let c = &cs[i];
        if c.buffer.0 >= x.roles.len() as u64 || !check_words_kept(x, f, &c.offset, &v.bounds) {
            return false;
        }
        if x.roles[c.buffer.0 as usize].bytes.is_some() {
            let inside = if c.offset.words.is_empty() {
                check_range_in_buffer(
                    f,
                    c.buffer.0,
                    &c.offset.linear,
                    &v.bounds,
                    1,
                    c.width,
                    &mut steps,
                )
            } else {
                check_paged_cell_fits(f, c, &v.bounds, v, pre, &mut steps)
            };
            if !inside {
                return false;
            }
        }
        i += 1;
    }
    true
}

fn check_view_kept(x: &DeclaredKernel, f: &FrameData, v: &ViewData, pre: &Vec<AssertData>) -> (r:
    bool)
    ensures
        r ==> view_kept(*x, *f, *v, pre@),
{
    if v.rank != v.bounds.len() as u64 || !check_cells_kept(x, f, v.cells.as_slice(), v, pre)
        || !check_cells_kept(x, f, v.write_units.as_slice(), v, pre) {
        return false;
    }
    let mut g: usize = 0;
    while g < v.guards.len()
        invariant
            g <= v.guards@.len(),
            forall|j: int|
                0 <= j < g ==> words_kept(*x, *f, #[trigger] v.guards@[j], linears_den(v.bounds@)),
        decreases v.guards@.len() - g,
    {
        if !check_words_kept(x, f, &v.guards[g], &v.bounds) {
            return false;
        }
        g += 1;
    }
    true
}

fn check_views_kept(
    x: &DeclaredKernel,
    f: &FrameData,
    vs: &[ViewData],
    pre: &Vec<AssertData>,
) -> (r: bool)
    ensures
        r ==> views_kept(*x, *f, vs@, pre@),
{
    let mut i: usize = 0;
    while i < vs.len()
        invariant
            i <= vs@.len(),
            forall|j: int| 0 <= j < i ==> view_kept(*x, *f, #[trigger] vs@[j], pre@),
        decreases vs@.len() - i,
    {
        if !check_view_kept(x, f, &vs[i], pre) {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether `event_kept` holds of `e`.
fn check_event_kept(x: &DeclaredKernel, f: &FrameData, e: &EventData) -> (r: bool)
    ensures
        r ==> event_kept(*x, *f, *e),
{
    let some = if x.for_value.is_empty() {
        None
    } else {
        Some(copy_unmarked(e.int_pre.as_slice(), &x.for_value))
    };
    let pre = match &some {
        None => &e.int_pre,
        Some(own) => own,
    };
    proof {
        lemma_all_unmarked(e.int_pre@, x.for_value@);
    }
    check_views_kept(x, f, e.reads.as_slice(), pre) && check_views_kept(
        x,
        f,
        e.writes.as_slice(),
        pre,
    )
}

/// Whether `keeps_lengths` holds.
pub fn check_lengths_kept(x: &DeclaredKernel, g: &FrameData, o: &OriginData) -> (r: bool)
    ensures
        r ==> keeps_lengths(*x, *g, *o),
{
    let f = match make_own_frame(x, g, o) {
        Some(f) => f,
        None => return false,
    };
    let events = &x.contract.events;
    let mut e: usize = 0;
    while e < events.len()
        invariant
            *events == x.contract.events,
            e <= events@.len(),
            forall|j: int| 0 <= j < e ==> event_kept(*x, f, #[trigger] x.contract.events@[j]),
        decreases events@.len() - e,
    {
        if !check_event_kept(x, &f, &events[e]) {
            return false;
        }
        e += 1;
    }
    assert(own_frame(*x, *g, *o, f));
    true
}

} // verus!
