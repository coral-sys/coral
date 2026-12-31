//! A unit never changes an index word that one of its ports reads (`words_stable`, for ports with
//! page numbers).
//!
//! The rule is per tile: a buffer that holds a port's index words shares no tile with a buffer the
//! unit writes, in any of its events. Words and writes both stay in their buffers (`inside`,
//! `paged`), and buffers on different tiles are different bytes (`place`), so no write reaches a
//! word. A unit that writes elsewhere in the same tile as its words is refused, although it is
//! sound.
//!
//! No check between units covers this: a unit that writes the table it reads through passes every
//! pair check.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::ids::*;
use coral_plan_analysis::inside::*;
use coral_plan_analysis::paged::*;
use coral_plan_ir::place::*;
use coral_plan_ir::refusal::*;
use coral_plan_analysis::room::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// The view's write units share no tile with buffer `b`.
spec fn write_apart(f: FrameData, v: ViewData, b: u64) -> bool {
    forall|c: int|
        0 <= c < v.write_units@.len() ==> (#[trigger] v.write_units@[c]).buffer.0 < f.buffers@.len()
            && tiles_apart(f.den(), BufferId(v.write_units@[c].buffer.0 as nat), BufferId(b as nat))
}

/// Every write of the unit stays in its buffer where its own event's start facts hold. It has
/// nothing to do with a word that is read.
spec fn writes_fit(f: FrameData, es: Seq<EventData>) -> bool {
    forall|j: int, i: int|
        0 <= j < es.len() && 0 <= i < es[j].writes@.len() ==> view_fits_pre(
            f,
            #[trigger] es[j].writes@[i],
            es[j].int_pre@,
        )
}

/// Event `e` never writes in buffer `b`.
spec fn event_apart(f: FrameData, e: EventData, b: u64) -> bool {
    forall|i: int|
        0 <= i < e.writes@.len() ==> view_fits_pre(f, #[trigger] e.writes@[i], e.int_pre@)
            && write_apart(f, e.writes@[i], b)
}

/// No event of the unit writes in buffer `b`.
pub closed spec fn unwritten(f: FrameData, es: Seq<EventData>, b: u64) -> bool {
    b < f.buffers@.len() && forall|j: int| 0 <= j < es.len() ==> event_apart(f, #[trigger] es[j], b)
}

/// The words of one offset lie in buffers the unit never writes, over the whole box.
pub closed spec fn offset_kept(
    f: FrameData,
    es: Seq<EventData>,
    a: AffineData,
    bs: Seq<Linear>,
) -> bool {
    words_fit(f, a, bs) && forall|x: int|
        0 <= x < a.words@.len() ==> unwritten(f, es, (#[trigger] a.words@[x]).1.buffer.0)
}

/// The offsets of cells `cs` are kept.
spec fn cells_kept(f: FrameData, es: Seq<EventData>, cs: Seq<CellData>, bs: Seq<Linear>) -> bool {
    forall|c: int| 0 <= c < cs.len() ==> offset_kept(f, es, (#[trigger] cs[c]).offset, bs)
}

/// The guards `gs` are kept.
spec fn guards_kept(
    f: FrameData,
    es: Seq<EventData>,
    gs: Seq<AffineData>,
    bs: Seq<Linear>,
) -> bool {
    forall|g: int| 0 <= g < gs.len() ==> offset_kept(f, es, #[trigger] gs[g], bs)
}

/// The view loads words only from buffers the unit never writes.
pub closed spec fn view_kept(f: FrameData, es: Seq<EventData>, v: ViewData) -> bool {
    &&& v.rank == v.bounds@.len()
    &&& guards_kept(f, es, v.guards@, linears_den(v.bounds@))
    &&& cells_kept(f, es, v.cells@, linears_den(v.bounds@))
    &&& cells_kept(f, es, v.write_units@, linears_den(v.bounds@))
}

/// The arguments a plan's launches run with, and the frame that admits them.
pub ghost struct FrameArgs {
    /// The deployment.
    pub d: Deployment,
    /// The plan.
    pub q: nat,
    /// The arguments.
    pub args: Args,
    /// The plan's frame.
    pub f: FrameData,
}

impl FrameArgs {
    /// The frame is the plan's, and it admits the arguments.
    // verus-lint: allow(no-new-open-spec): the statement callers match on
    pub open spec fn ok(self) -> bool {
        args_ok(self.d, self.q, self.args) && self.d.plans[self.q as int].frame == self.f.den()
    }

    /// The bytes of buffer `b`.
    // verus-lint: allow(no-new-open-spec): an alias
    pub open spec fn bytes(self, b: u64) -> ISet<Addr> {
        buffer_bytes(self.args, self.f.den(), BufferId(b as nat))
    }
}

// ---------------------------------------------------------------- Writes
/// A stored byte belongs to a write unit at a point of the view.
proof fn lemma_stored_by(m: Mem, args: Args, v: View, x: Addr) -> (r: (Point, int))
    requires
        view_write_bytes(m, args, v).contains(x),
    ensures
        point_ok(m, args, v, r.0),
        0 <= r.1 < v.write_units.len(),
        cell_bytes(m, args, r.0, v.write_units[r.1]).contains(x),
{
    reveal(view_write_bytes);
    reveal(cells_bytes);
    let pt = choose|pt: Point| #[trigger]
        point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(x);
    let c = choose|c: int|
        0 <= c < v.write_units.len() && #[trigger] cell_bytes(
            m,
            args,
            pt,
            v.write_units[c],
        ).contains(x);
    (pt, c)
}

/// A cell that fits is inside its buffer, whether or not it loads a page number.
pub(crate) proof fn lemma_fitting_cell_in(
    a: FrameArgs,
    m: Mem,
    v: ViewData,
    pre: Seq<AssertData>,
    pt: Point,
    c: CellData,
)
    requires
        a.ok(),
        cell_fits(a.f, c, linears_den(v.bounds@), v, pre),
        point_ok(m, a.args, v.den(), pt),
        ints_hold(asserts_den(pre), m, a.args),
        c.buffer.0 < a.f.buffers@.len(),
        v.rank == v.bounds@.len(),
    ensures
        cell_in(m, a.args, a.f.den(), pt, c.den()),
{
    lemma_frame_params(a.d, a.q, a.args, a.f);
    assert(buf_ready(a.args, a.f, c.buffer.0 as int));
    assert(at_box(a.args, pt, linears_den(v.bounds@))) by {
        reveal(ViewData::den);
    }
    if paged_fits(a.f, c, linears_den(v.bounds@), v, pre) {
        lemma_paged_cell_in(m, a.args, a.f, pt, c, v, pre);
    } else {
        lemma_cell_in(m, a.args, a.f, pt, c, linears_den(v.bounds@));
    }
}

/// The bytes a write view stores, from its write units' buffers.
proof fn lemma_write_misses(
    a: FrameArgs,
    m: Mem,
    v: ViewData,
    pre: Seq<AssertData>,
    b: u64,
    x: Addr,
)
    requires
        a.ok(),
        view_fits_pre(a.f, v, pre),
        write_apart(a.f, v, b),
        b < a.f.buffers@.len(),
        ints_hold(asserts_den(pre), m, a.args),
        view_write_bytes(m, a.args, v.den()).contains(x),
    ensures
        !a.bytes(b).contains(x),
{
    let (pt, c) = lemma_stored_by(m, a.args, v.den(), x);
    let bs = linears_den(v.bounds@);
    assert(v.den().rank == v.rank && v.den().bounds == bs && v.den().write_units == cells_den(
        v.write_units@,
    )) by {
        reveal(ViewData::den);
    }
    let w = v.write_units@[c];
    assert(v.rank == bs.len() && cell_fits(a.f, w, bs, v, pre)) by {
        reveal(view_fits_pre);
        reveal(cells_fit_pre);
    }
    lemma_fitting_cell_in(a, m, v, pre, pt, w);
    lemma_buffers_miss(a, w.buffer.0, b, x);
}

/// Two buffers that share no tile share no byte.
proof fn lemma_buffers_miss(a: FrameArgs, u: u64, b: u64, x: Addr)
    requires
        a.ok(),
        u < a.f.buffers@.len() && b < a.f.buffers@.len(),
        tiles_apart(a.f.den(), BufferId(u as nat), BufferId(b as nat)),
        a.bytes(u).contains(x),
    ensures
        !a.bytes(b).contains(x),
{
    assert(a.f.den().buffers.contains_key(BufferId(u as nat)) && a.f.den().buffers.contains_key(
        BufferId(b as nat),
    )) by {
        reveal(FrameData::den);
    }
    lemma_tiles_disjoint(a.d, a.q, a.args, BufferId(u as nat), BufferId(b as nat));
}

/// An event with its integer facts never stores in an unwritten buffer.
proof fn lemma_event_misses(a: FrameArgs, m: Mem, e: EventData, b: u64)
    requires
        a.ok(),
        event_apart(a.f, e, b),
        b < a.f.buffers@.len(),
        ints_hold(e.den().int_pre, m, a.args),
    ensures
        views_write_bytes(m, a.args, e.den().writes).disjoint(a.bytes(b)),
{
    reveal(views_write_bytes);
    reveal(EventData::den);
    let (d, q, args, f) = (a.d, a.q, a.args, a.f);
    let vs = e.den().writes;
    assert forall|x: Addr| views_write_bytes(m, args, vs).contains(x) implies !a.bytes(b).contains(
        x,
    ) by {
        let i = choose|i: int|
            0 <= i < vs.len() && #[trigger] view_write_bytes(m, args, vs[i]).contains(x);
        assert(vs[i] == e.writes@[i].den());
        lemma_write_misses(a, m, e.writes@[i], e.int_pre@, b, x);
    }
}

/// Event `j` of the unit stores nothing in an unwritten buffer.
pub proof fn lemma_unwritten_missed(
    a: FrameArgs,
    m: Mem,
    es: Seq<EventData>,
    j: int,
    b: u64,
    x: Addr,
)
    requires
        a.ok(),
        unwritten(a.f, es, b),
        0 <= j < es.len(),
        ints_hold(es[j].den().int_pre, m, a.args),
        a.bytes(b).contains(x),
    ensures
        !views_write_bytes(m, a.args, es[j].den().writes).contains(x),
{
    lemma_event_misses(a, m, es[j], b);
}

// ---------------------------------------------------------------- Words
/// A word of an offset lies in a buffer the unit never writes.
pub proof fn lemma_offset_words(
    a: FrameArgs,
    es: Seq<EventData>,
    o: AffineData,
    bs: Seq<Linear>,
    pt: Point,
    x: Addr,
)
    requires
        a.ok(),
        offset_kept(a.f, es, o, bs),
        at_box(a.args, pt, bs),
        affine_reads(a.args, pt, o.den()).contains(x),
    ensures
        exists|b: u64| #[trigger] unwritten(a.f, es, b) && a.bytes(b).contains(x),
{
    reveal(affine_reads);
    let (d, q, args, f) = (a.d, a.q, a.args, a.f);
    lemma_frame_params(d, q, args, f);
    let k = choose|k: int|
        0 <= k < o.den().words.len() && #[trigger] word_bytes(
            args,
            pt,
            o.den().words[k].1,
        ).contains(x);
    let w = o.words@[k].1;
    assert(o.den().words[k].1 == w.den());
    assert(unwritten(f, es, w.buffer.0));
    assert(buf_ready(args, f, w.buffer.0 as int));
    let n = word_width(w.kind.den()) as int;
    assert(fits(f, w.buffer.0 as int, w.index.den(), bs, n, n)) by {
        reveal(words_fit);
    }
    lemma_word_in(args, f, pt, w, bs);
}

proof fn lemma_cells_words(
    a: FrameArgs,
    es: Seq<EventData>,
    cs: Seq<CellData>,
    bs: Seq<Linear>,
    pt: Point,
    x: Addr,
)
    requires
        a.ok(),
        cells_kept(a.f, es, cs, bs),
        at_box(a.args, pt, bs),
        cells_reads(a.args, pt, cells_den(cs)).contains(x),
    ensures
        exists|b: u64| #[trigger] unwritten(a.f, es, b) && a.bytes(b).contains(x),
{
    reveal(cells_reads);
    let (d, q, args, f) = (a.d, a.q, a.args, a.f);
    let c = choose|c: int|
        0 <= c < cells_den(cs).len() && #[trigger] affine_reads(
            args,
            pt,
            cells_den(cs)[c].offset,
        ).contains(x);
    assert(cells_den(cs)[c].offset == cs[c].offset.den());
    lemma_offset_words(a, es, cs[c].offset, bs, pt, x);
}

/// ... and a word of a guard.
proof fn lemma_guard_words(
    a: FrameArgs,
    es: Seq<EventData>,
    gs: Seq<AffineData>,
    bs: Seq<Linear>,
    pt: Point,
    x: Addr,
)
    requires
        a.ok(),
        guards_kept(a.f, es, gs, bs),
        at_box(a.args, pt, bs),
        guards_reads(a.args, pt, affines_den(gs)).contains(x),
    ensures
        exists|b: u64| #[trigger] unwritten(a.f, es, b) && a.bytes(b).contains(x),
{
    reveal(guards_reads);
    let (d, q, args, f) = (a.d, a.q, a.args, a.f);
    let g = choose|g: int|
        0 <= g < affines_den(gs).len() && #[trigger] affine_reads(
            args,
            pt,
            affines_den(gs)[g],
        ).contains(x);
    assert(affines_den(gs)[g] == gs[g].den());
    lemma_offset_words(a, es, gs[g], bs, pt, x);
}

/// Every word of a kept view, and of a name with none, lies in a buffer the unit never writes.
proof fn lemma_view_words(a: FrameArgs, es: Seq<EventData>, v: ViewData, t: TargetName, x: Addr)
    requires
        a.ok(),
        view_kept(a.f, es, v),
        target_free(t),
        view_words(a.args, v.den(), t).contains(x),
    ensures
        exists|b: u64| #[trigger] unwritten(a.f, es, b) && a.bytes(b).contains(x),
{
    reveal(view_words);
    reveal(view_index_words);
    reveal(affine_reads);
    reveal(in_box);
    reveal(ViewData::den);
    let (d, q, args, f) = (a.d, a.q, a.args, a.f);
    let w = v.den();
    assert forall|pt: Point| !(#[trigger] target_reads(args, pt, t).contains(x)) by {}
    assert(view_index_words(args, w).contains(x));
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, w.rank, w.bounds) && (guards_reads(args, pt, w.guards).contains(x)
            || cells_reads(args, pt, w.cells).contains(x) || cells_reads(
            args,
            pt,
            w.write_units,
        ).contains(x));
    assert(at_box(args, pt, linears_den(v.bounds@)));
    if guards_reads(args, pt, w.guards).contains(x) {
        lemma_guard_words(a, es, v.guards@, linears_den(v.bounds@), pt, x);
    } else if cells_reads(args, pt, w.cells).contains(x) {
        lemma_cells_words(a, es, v.cells@, linears_den(v.bounds@), pt, x);
    } else {
        lemma_cells_words(a, es, v.write_units@, linears_den(v.bounds@), pt, x);
    }
}

/// **No event of the unit writes a word the port's view loads.**
pub proof fn lemma_view_kept(
    a: FrameArgs,
    m: Mem,
    es: Seq<EventData>,
    j: int,
    v: ViewData,
    t: TargetName,
)
    requires
        a.ok(),
        view_kept(a.f, es, v),
        target_free(t),
        0 <= j < es.len(),
        ints_hold(es[j].den().int_pre, m, a.args),
    ensures
        view_words(a.args, v.den(), t).disjoint(views_write_bytes(m, a.args, es[j].den().writes)),
{
    reveal(EventData::den);
    let (d, q, args, f) = (a.d, a.q, a.args, a.f);
    let ws = views_write_bytes(m, args, es[j].den().writes);
    assert forall|x: Addr| view_words(args, v.den(), t).contains(x) implies !ws.contains(x) by {
        lemma_view_words(a, es, v, t, x);
        let b = choose|b: u64| #[trigger] unwritten(f, es, b) && a.bytes(b).contains(x);
        lemma_event_misses(a, m, es[j], b);
    }
}

// ---------------------------------------------------------------- Executable
fn check_write_apart(f: &FrameData, v: &ViewData, b: u64, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> write_apart(*f, *v, b),
{
    let mut c: usize = 0;
    while c < v.write_units.len()
        invariant
            c <= v.write_units@.len(),
            forall|x: int|
                0 <= x < c ==> (#[trigger] v.write_units@[x]).buffer.0 < f.buffers@.len()
                    && tiles_apart(
                    f.den(),
                    BufferId(v.write_units@[x].buffer.0 as nat),
                    BufferId(b as nat),
                ),
        decreases v.write_units@.len() - c,
    {
        *steps = steps.saturating_add(1);
        let u = v.write_units[c].buffer.0;
        if u >= f.buffers.len() as u64 {
            return false;
        }
        if !check_tiles_apart(f, u, b) {
            return false;
        }
        c += 1;
    }
    true
}

/// `writes_fit`, soundly.
fn check_writes_fit(f: &FrameData, es: &Vec<EventData>, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> writes_fit(*f, es@),
{
    let mut j: usize = 0;
    while j < es.len()
        invariant
            j <= es@.len(),
            forall|x: int, i: int|
                0 <= x < j && 0 <= i < es@[x].writes@.len() ==> view_fits_pre(
                    *f,
                    #[trigger] es@[x].writes@[i],
                    es@[x].int_pre@,
                ),
        decreases es@.len() - j,
    {
        let e = &es[j];
        let mut i: usize = 0;
        while i < e.writes.len()
            invariant
                j < es@.len(),
                *e == es@[j as int],
                i <= e.writes@.len(),
                forall|x: int|
                    0 <= x < i ==> view_fits_pre(*f, #[trigger] e.writes@[x], e.int_pre@),
            decreases e.writes@.len() - i,
        {
            if !check_view_fits_given_facts(f, &e.writes[i], &e.int_pre, steps) {
                return false;
            }
            i += 1;
        }
        j += 1;
    }
    true
}

/// `event_apart` of event `j`, of a unit whose writes fit.
fn check_event_apart(f: &FrameData, es: &Vec<EventData>, j: usize, b: u64, steps: &mut u64) -> (ok:
    bool)
    requires
        j < es@.len(),
        writes_fit(*f, es@),
    ensures
        ok ==> event_apart(*f, es@[j as int], b),
{
    let e = &es[j];
    let mut i: usize = 0;
    while i < e.writes.len()
        invariant
            j < es@.len(),
            *e == es@[j as int],
            writes_fit(*f, es@),
            i <= e.writes@.len(),
            forall|x: int|
                0 <= x < i ==> view_fits_pre(*f, #[trigger] e.writes@[x], e.int_pre@)
                    && write_apart(*f, e.writes@[x], b),
        decreases e.writes@.len() - i,
    {
        assert(view_fits_pre(*f, es@[j as int].writes@[i as int], es@[j as int].int_pre@));
        if !check_write_apart(f, &e.writes[i], b, steps) {
            return false;
        }
        i += 1;
    }
    true
}

/// What was found of the writes of one unit, for all the terms of its key, its ports, its names and
/// its outputs: that they fit, and buffers that none of them touches.
pub struct WritesSeen {
    fit: bool,
    quiet: Vec<u64>,
}

impl WritesSeen {
    /// All that is found holds of the unit with the events `es`.
    pub closed spec fn right(self, f: FrameData, es: Seq<EventData>) -> bool {
        &&& self.fit ==> writes_fit(f, es)
        &&& forall|i: int|
            0 <= i < self.quiet@.len() ==> unwritten(f, es, #[trigger] self.quiet@[i])
    }

    /// Nothing yet.
    #[allow(clippy::new_without_default, reason = "the check of a unit makes one, by name")]
    pub fn new() -> (r: WritesSeen)
        ensures
            forall|f: FrameData, es: Seq<EventData>| #[trigger] r.right(f, es),
    {
        WritesSeen { fit: false, quiet: Vec::new() }
    }

    /// Buffer `b` is among the quiet ones.
    fn is_quiet(&self, b: u64) -> (ok: bool)
        ensures
            ok ==> exists|i: int| 0 <= i < self.quiet@.len() && #[trigger] self.quiet@[i] == b,
    {
        let mut i: usize = 0;
        while i < self.quiet.len()
            invariant
                i <= self.quiet@.len(),
            decreases self.quiet@.len() - i,
        {
            if self.quiet[i] == b {
                return true;
            }
            i += 1;
        }
        false
    }
}

/// `unwritten`, soundly. `seen`: what was found of the unit's writes before; an answer goes by it,
/// and stays in it.
fn check_unwritten(
    f: &FrameData,
    es: &Vec<EventData>,
    b: u64,
    seen: &mut WritesSeen,
    steps: &mut u64,
) -> (ok: bool)
    requires
        old(seen).right(*f, es@),
    ensures
        final(seen).right(*f, es@),
        ok ==> unwritten(*f, es@, b),
{
    if seen.is_quiet(b) {
        return true;
    }
    if b >= f.buffers.len() as u64 {
        return false;
    }
    if !seen.fit {
        if !check_writes_fit(f, es, steps) {
            return false;
        }
        seen.fit = true;
    }
    let mut j: usize = 0;
    while j < es.len()
        invariant
            writes_fit(*f, es@) && seen.right(*f, es@),
            j <= es@.len(),
            forall|x: int| 0 <= x < j ==> event_apart(*f, #[trigger] es@[x], b),
        decreases es@.len() - j,
    {
        if !check_event_apart(f, es, j, b, steps) {
            return false;
        }
        j += 1;
    }
    seen.quiet.push(b);
    true
}

/// `offset_kept`, soundly (`seen`, as `check_unwritten` has it).
pub fn check_offset_kept(
    f: &FrameData,
    es: &Vec<EventData>,
    a: &AffineData,
    bs: &Vec<LinearData>,
    seen: &mut WritesSeen,
    steps: &mut u64,
) -> (ok: bool)
    requires
        old(seen).right(*f, es@),
    ensures
        final(seen).right(*f, es@),
        ok ==> offset_kept(*f, es@, *a, linears_den(bs@)),
{
    if !check_words_fit(f, a, bs, steps) {
        return false;
    }
    let mut x: usize = 0;
    while x < a.words.len()
        invariant
            x <= a.words@.len(),
            seen.right(*f, es@),
            forall|y: int| 0 <= y < x ==> unwritten(*f, es@, (#[trigger] a.words@[y]).1.buffer.0),
        decreases a.words@.len() - x,
    {
        if !check_unwritten(f, es, a.words[x].1.buffer.0, seen, steps) {
            return false;
        }
        x += 1;
    }
    true
}

fn check_cells_kept(
    f: &FrameData,
    es: &Vec<EventData>,
    cs: &Vec<CellData>,
    bs: &Vec<LinearData>,
    seen: &mut WritesSeen,
    steps: &mut u64,
) -> (ok: bool)
    requires
        old(seen).right(*f, es@),
    ensures
        final(seen).right(*f, es@),
        ok ==> cells_kept(*f, es@, cs@, linears_den(bs@)),
{
    let mut c: usize = 0;
    while c < cs.len()
        invariant
            c <= cs@.len(),
            seen.right(*f, es@),
            forall|x: int|
                0 <= x < c ==> offset_kept(*f, es@, (#[trigger] cs@[x]).offset, linears_den(bs@)),
        decreases cs@.len() - c,
    {
        if !check_offset_kept(f, es, &cs[c].offset, bs, seen, steps) {
            return false;
        }
        c += 1;
    }
    true
}

fn check_guards_kept(
    f: &FrameData,
    es: &Vec<EventData>,
    gs: &Vec<AffineData>,
    bs: &Vec<LinearData>,
    seen: &mut WritesSeen,
    steps: &mut u64,
) -> (ok: bool)
    requires
        old(seen).right(*f, es@),
    ensures
        final(seen).right(*f, es@),
        ok ==> guards_kept(*f, es@, gs@, linears_den(bs@)),
{
    let mut g: usize = 0;
    while g < gs.len()
        invariant
            g <= gs@.len(),
            seen.right(*f, es@),
            forall|x: int| 0 <= x < g ==> offset_kept(*f, es@, #[trigger] gs@[x], linears_den(bs@)),
        decreases gs@.len() - g,
    {
        if !check_offset_kept(f, es, &gs[g], bs, seen, steps) {
            return false;
        }
        g += 1;
    }
    true
}

/// `view_kept`, soundly (`seen`, as `check_unwritten` has it).
pub fn check_view_kept(
    f: &FrameData,
    es: &Vec<EventData>,
    v: &ViewData,
    seen: &mut WritesSeen,
    steps: &mut u64,
) -> (ok: bool)
    requires
        old(seen).right(*f, es@),
    ensures
        final(seen).right(*f, es@),
        ok ==> view_kept(*f, es@, *v),
{
    v.rank == v.bounds.len() as u64 && check_guards_kept(f, es, &v.guards, &v.bounds, seen, steps)
        && check_cells_kept(f, es, &v.cells, &v.bounds, seen, steps) && check_cells_kept(
        f,
        es,
        &v.write_units,
        &v.bounds,
        seen,
        steps,
    )
}

} // verus!
