//! What an event touches lies in the tiles its list names (the bridge from byte sets to the
//! ordering check).
//!
//! An event's list ([`Access`]) names, as read: every buffer its views' cells, guards and offsets
//! load from, and every buffer its integer facts (`int_pre`, `int_post`) load from; as written:
//! every buffer its write units store to (`event_listed`). With the in-bounds checks
//! (`event_fits`), every byte set the core speaks of (footprints, index words, write extents) is
//! inside the listed buffers (`lemma_tables_run`, `lemma_reads_run`, `lemma_writes_run`). Index
//! words are in them at any memory; the cells too, except a paged cell (`paged`), whose bytes are
//! in them at a memory where the event's `int_pre` holds.
use crate::tiles::*;
use crate::inside::*;
use crate::paged::*;
use crate::order::*;
use coral_plan_ir::place::*;
use crate::ranges::*;
use crate::room::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Lists
/// Byte `x` is in a buffer all of whose tiles `ts` lists.
#[verifier::opaque]
pub open spec fn in_run(args: Args, f: FrameData, ts: Seq<usize>, x: Addr) -> bool {
    exists|b: int|
        0 <= b < f.buffers@.len() && #[trigger] run_listed(f, ts, b) && buffer_bytes(
            args,
            f.den(),
            BufferId(b as nat),
        ).contains(x)
}

/// Every buffer the term loads a word from is listed.
#[verifier::opaque]
pub open spec fn words_listed(f: FrameData, ts: Seq<usize>, a: AffineData) -> bool {
    forall|k: int|
        0 <= k < a.words@.len() ==> run_listed(f, ts, (#[trigger] a.words@[k]).1.buffer.0 as int)
}

#[verifier::opaque]
pub open spec fn affines_listed(f: FrameData, ts: Seq<usize>, s: Seq<AffineData>) -> bool {
    forall|k: int| 0 <= k < s.len() ==> words_listed(f, ts, #[trigger] s[k])
}

/// Every cell's buffer is listed.
#[verifier::opaque]
pub open spec fn cells_listed(f: FrameData, ts: Seq<usize>, cs: Seq<CellData>) -> bool {
    forall|k: int| 0 <= k < cs.len() ==> run_listed(f, ts, (#[trigger] cs[k]).buffer.0 as int)
}

/// One family of an `Apart` fact: its guards' and value's index words are listed.
// verus-lint: allow(no-new-open-spec): the AllHold clause for one family, unfolded with assert_listed
pub open spec fn family_listed(f: FrameData, ts: Seq<usize>, fam: FamilyData) -> bool {
    affines_listed(f, ts, fam.guards@) && words_listed(f, ts, fam.value)
}

// verus-lint: allow(no-new-open-spec): one match over the fact forms, unfolded with the listing lemmas
pub open spec fn assert_listed(f: FrameData, ts: Seq<usize>, a: AssertData) -> bool {
    match a {
        AssertData::Stores { view: _, target: _ } => false,
        AssertData::AllHold { rank: _, bounds: _, guards, conclusion } => affines_listed(
            f,
            ts,
            guards@,
        ) && words_listed(f, ts, conclusion),
        AssertData::Distinct { rank: _, bounds: _, guards, value } => affines_listed(f, ts, guards@)
            && words_listed(f, ts, value),
        AssertData::Apart { left, right } => family_listed(f, ts, left) && family_listed(
            f,
            ts,
            right,
        ),
    }
}

#[verifier::opaque]
pub open spec fn asserts_listed(f: FrameData, ts: Seq<usize>, s: Seq<AssertData>) -> bool {
    forall|k: int| 0 <= k < s.len() ==> assert_listed(f, ts, #[trigger] s[k])
}

/// Every buffer a cell's offset loads a word from (a paged cell's page word) is listed.
#[verifier::opaque]
pub open spec fn offsets_listed(f: FrameData, ts: Seq<usize>, cs: Seq<CellData>) -> bool {
    forall|k: int| 0 <= k < cs.len() ==> words_listed(f, ts, (#[trigger] cs[k]).offset)
}

/// The index words of a view: its guards' and its offsets'.
// verus-lint: allow(no-new-open-spec): the three index-word lists of a view, unfolded with the listing lemmas
pub open spec fn index_listed(f: FrameData, ts: Seq<usize>, v: ViewData) -> bool {
    affines_listed(f, ts, v.guards@) && offsets_listed(f, ts, v.cells@) && offsets_listed(
        f,
        ts,
        v.write_units@,
    )
}

// verus-lint: allow(no-new-open-spec): a read view's words and cells listed, unfolded with the listing lemmas
pub open spec fn read_listed(f: FrameData, ts: Seq<usize>, v: ViewData) -> bool {
    index_listed(f, ts, v) && cells_listed(f, ts, v.cells@)
}

// verus-lint: allow(no-new-open-spec): a write view's words read and cells written, unfolded with the listing lemmas
pub open spec fn write_listed(f: FrameData, rs: Seq<usize>, ws: Seq<usize>, v: ViewData) -> bool {
    index_listed(f, rs, v) && cells_listed(f, ws, v.write_units@)
}

/// **The lists `rs` (read) and `ws` (written) name everything event `e` touches.**
#[verifier::opaque]
pub open spec fn names_all(f: FrameData, rs: Seq<usize>, ws: Seq<usize>, e: EventData) -> bool {
    &&& forall|k: int| 0 <= k < e.reads@.len() ==> read_listed(f, rs, #[trigger] e.reads@[k])
    &&& forall|k: int| 0 <= k < e.writes@.len() ==> write_listed(f, rs, ws, #[trigger] e.writes@[k])
    &&& asserts_listed(f, rs, e.int_pre@)
    &&& asserts_listed(f, rs, e.int_post@)
}

/// The access list `a` names everything event `e` touches.
// verus-lint: allow(no-new-open-spec): names_all of the two halves of an access list
pub open spec fn event_listed(f: FrameData, a: Access, e: EventData) -> bool {
    names_all(f, a.reads@, a.writes@, e)
}

// ---------------------------------------------------------------- In bounds
/// One family of an `Apart` fact: its rank is its bound count, and its guards' and value's index
/// words stay in their buffers over its box.
// verus-lint: allow(no-new-open-spec): the AllHold clause for one family, unfolded with assert_fits
pub open spec fn family_fits(f: FrameData, fam: FamilyData) -> bool {
    fam.rank == fam.bounds@.len() && guards_fit(f, fam.guards@, linears_den(fam.bounds@))
        && words_fit(f, fam.value, linears_den(fam.bounds@))
}

/// Every index word a fact loads is inside its buffer, over the fact's box.
#[verifier::opaque]
pub open spec fn assert_fits(f: FrameData, a: AssertData) -> bool {
    match a {
        AssertData::Stores { view: _, target: _ } => false,
        AssertData::AllHold { rank, bounds, guards, conclusion } => rank == bounds@.len()
            && guards_fit(f, guards@, linears_den(bounds@)) && words_fit(
            f,
            conclusion,
            linears_den(bounds@),
        ),
        AssertData::Distinct { rank, bounds, guards, value } => rank == bounds@.len() && guards_fit(
            f,
            guards@,
            linears_den(bounds@),
        ) && words_fit(f, value, linears_den(bounds@)),
        AssertData::Apart { left, right } => family_fits(f, left) && family_fits(f, right),
    }
}

#[verifier::opaque]
pub open spec fn guards_fit(f: FrameData, gs: Seq<AffineData>, bs: Seq<Linear>) -> bool {
    forall|k: int| 0 <= k < gs.len() ==> words_fit(f, #[trigger] gs[k], bs)
}

#[verifier::opaque]
pub open spec fn event_fits(f: FrameData, e: EventData) -> bool {
    &&& forall|k: int|
        0 <= k < e.reads@.len() ==> view_fits_pre(f, #[trigger] e.reads@[k], e.int_pre@)
    &&& forall|k: int|
        0 <= k < e.writes@.len() ==> view_fits_pre(f, #[trigger] e.writes@[k], e.int_pre@)
    &&& forall|k: int| 0 <= k < e.int_pre@.len() ==> assert_fits(f, #[trigger] e.int_pre@[k])
    &&& forall|k: int| 0 <= k < e.int_post@.len() ==> assert_fits(f, #[trigger] e.int_post@[k])
}

// ---------------------------------------------------------------- Bytes
/// The arguments the byte lemmas need, from the frame (`inside::lemma_frame_params`).
#[verifier::opaque]
pub open spec fn ready(args: Args, f: FrameData) -> bool {
    params_in(args, f.params@) && forall|b: int|
        0 <= b < f.buffers@.len() ==> #[trigger] buf_ready(args, f, b)
}

proof fn lemma_words_run(
    args: Args,
    f: FrameData,
    ts: Seq<usize>,
    a: AffineData,
    bs: Seq<Linear>,
    pt: Point,
    x: Addr,
)
    requires
        ready(args, f),
        at_box(args, pt, bs),
        words_fit(f, a, bs),
        words_listed(f, ts, a),
        affine_reads(args, pt, a.den()).contains(x),
    ensures
        in_run(args, f, ts, x),
{
    reveal(words_fit);
    reveal(in_run);
    reveal(ready);
    reveal(run_listed);
    reveal(words_listed);
    reveal(affine_reads);
    let k = choose|k: int|
        0 <= k < a.den().words.len() && #[trigger] word_bytes(
            args,
            pt,
            a.den().words[k].1,
        ).contains(x);
    let w = a.words@[k].1;
    let b = w.buffer.0 as int;
    assert(a.den().words[k].1 == w.den());
    assert(buffer_wf(f, b));
    assert(buf_ready(args, f, b));
    lemma_word_in(args, f, pt, w, bs);
    assert(run_listed(f, ts, b));
}

proof fn lemma_guards_run(
    args: Args,
    f: FrameData,
    ts: Seq<usize>,
    gs: Seq<AffineData>,
    bs: Seq<Linear>,
    pt: Point,
    x: Addr,
)
    requires
        ready(args, f),
        at_box(args, pt, bs),
        guards_fit(f, gs, bs),
        affines_listed(f, ts, gs),
        guards_reads(args, pt, affines_den(gs)).contains(x),
    ensures
        in_run(args, f, ts, x),
{
    reveal(affines_listed);
    reveal(guards_fit);
    reveal(in_run);
    reveal(ready);
    reveal(words_listed);
    reveal(affine_reads);
    reveal(guards_reads);
    let k = choose|k: int|
        0 <= k < gs.len() && #[trigger] affine_reads(args, pt, affines_den(gs)[k]).contains(x);
    assert(affines_den(gs)[k] == gs[k].den());
    assert(words_fit(f, gs[k], bs) && words_listed(f, ts, gs[k]));
    lemma_words_run(args, f, ts, gs[k], bs, pt, x);
}

/// A point `pt` of view `v`, read under its event's integer facts `pre`.
pub ghost struct ViewAt {
    /// The view.
    pub v: ViewData,
    /// The event's integer preconditions.
    pub pre: Seq<AssertData>,
    /// The point.
    pub pt: Point,
}

/// **No word of memory is in the indices of the views `vs`**, at the arguments `args`: so none
/// decides where they lie.
#[verifier::opaque]
pub open spec fn no_index_words(args: Args, vs: Seq<View>) -> bool {
    forall|y: Addr| !#[trigger] views_index_words(args, vs).contains(y)
}

/// **Where event `e` loads and stores at `m` is settled**: its entry facts hold there, or no index
/// of it reads memory.
// verus-lint: allow(no-new-open-spec): the two cases in which the byte lemmas place a cell, read as is by the conflict check
pub open spec fn settled(m: Mem, args: Args, e: AtomicEvent) -> bool {
    ints_hold(e.int_pre, m, args) || (no_index_words(args, e.reads) && no_index_words(
        args,
        e.writes,
    ))
}

/// A cell that has bytes and whose offset reads a word reads a byte of an index word.
proof fn lemma_cell_reads_word(m: Mem, args: Args, pt: Point, c: Cell, x: Addr) -> (y: Addr)
    requires
        c.offset.words.len() > 0,
        cell_bytes(m, args, pt, c).contains(x),
    ensures
        affine_reads(args, pt, c.offset).contains(y),
{
    let ws = c.offset.words;
    let n = (ws.len() - 1) as int;
    assert(sum_words(m, args, pt, ws, ws.len()) is Some);
    assert(word_value(m, args, pt, ws[n].1) is Some);
    let y = word_addr(args, pt, ws[n].1)->Some_0;
    assert(word_bytes(args, pt, ws[n].1).contains(y));
    y
}

/// A point of view `v` (in its box, its guards holding), at a memory where the event's facts hold,
/// or where no offset of the cells reads a word: each cell's bytes are in a listed buffer.
proof fn lemma_cells_run(
    m: Mem,
    args: Args,
    f: FrameData,
    ts: Seq<usize>,
    cs: Seq<CellData>,
    at: ViewAt,
    x: Addr,
)
    requires
        ready(args, f),
        at_box(args, at.pt, linears_den(at.v.bounds@)),
        cells_fit_pre(f, cs, linears_den(at.v.bounds@), at.v, at.pre),
        cells_listed(f, ts, cs),
        ints_hold(asserts_den(at.pre), m, args) || forall|y: Addr|
            !#[trigger] cells_reads(args, at.pt, cells_den(cs)).contains(y),
        in_box(args, at.pt, at.v.den().rank, at.v.den().bounds),
        guards_hold(m, args, at.pt, at.v.den().guards),
        cells_bytes(m, args, at.pt, cells_den(cs)).contains(x),
    ensures
        in_run(args, f, ts, x),
{
    reveal(cells_fit_pre);
    reveal(fits);
    reveal(cells_listed);
    reveal(in_run);
    reveal(ready);
    reveal(run_listed);
    reveal(cells_bytes);
    reveal(guards_hold);
    reveal(in_box);
    reveal(ints_hold);
    let (v, pre, pt) = (at.v, at.pre, at.pt);
    let bs = linears_den(v.bounds@);
    let k = choose|k: int|
        0 <= k < cs.len() && #[trigger] cell_bytes(m, args, pt, cells_den(cs)[k]).contains(x);
    let b = cs[k].buffer.0 as int;
    assert(cells_den(cs)[k] == cs[k].den());
    assert(cell_fits(f, cs[k], bs, v, pre));
    assert(buf_ready(args, f, b));
    if cs[k].offset.words@.len() == 0 && fits(
        f,
        b,
        cs[k].offset.linear.den(),
        bs,
        1,
        cs[k].width as int,
    ) {
        lemma_cell_in(m, args, f, pt, cs[k], bs);
    } else {
        if !ints_hold(asserts_den(pre), m, args) {
            assert(cells_den(cs)[k].offset.words.len() > 0) by {
                reveal(paged_fits);
                assert(cs[k].den().offset.words.len() == cs[k].offset.words@.len());
            }
            let y = lemma_cell_reads_word(m, args, pt, cells_den(cs)[k], x);
            assert(cells_reads(args, pt, cells_den(cs)).contains(y)) by {
                reveal(cells_reads);
            }
        }
        lemma_paged_cell_in(m, args, f, pt, cs[k], v, pre);
    }
    assert(run_listed(f, ts, b));
}

/// The index words a cell's offset loads (a paged cell's page word) are in a listed buffer, at any
/// memory.
proof fn lemma_offsets_run(
    args: Args,
    f: FrameData,
    ts: Seq<usize>,
    cs: Seq<CellData>,
    at: ViewAt,
    x: Addr,
)
    requires
        ready(args, f),
        at_box(args, at.pt, linears_den(at.v.bounds@)),
        cells_fit_pre(f, cs, linears_den(at.v.bounds@), at.v, at.pre),
        offsets_listed(f, ts, cs),
        cells_reads(args, at.pt, cells_den(cs)).contains(x),
    ensures
        in_run(args, f, ts, x),
{
    reveal(cells_fit_pre);
    reveal(fits);
    reveal(paged_fits);
    reveal(words_fit);
    reveal(in_run);
    reveal(offsets_listed);
    reveal(ready);
    reveal(words_listed);
    reveal(affine_reads);
    reveal(cells_reads);
    let (v, pre, pt) = (at.v, at.pre, at.pt);
    let bs = linears_den(v.bounds@);
    let k = choose|k: int|
        0 <= k < cs.len() && #[trigger] affine_reads(args, pt, cells_den(cs)[k].offset).contains(x);
    let c = cs[k];
    assert(cells_den(cs)[k] == c.den());
    assert(cell_fits(f, c, bs, v, pre));
    assert(c.den().offset.words.len() == c.offset.words@.len());
    assert(paged_fits(f, c, bs, v, pre));
    assert(words_fit(f, c.offset, bs)) by {
        assert forall|j: int| 0 <= j < c.offset.words@.len() implies {
            let w = (#[trigger] c.offset.words@[j]).1;
            buffer_wf(f, w.buffer.0 as int) && fits(
                f,
                w.buffer.0 as int,
                w.index.den(),
                bs,
                word_width(w.kind.den()) as int,
                word_width(w.kind.den()) as int,
            )
        } by {
            assert(j == 0);
        }
    }
    assert(words_listed(f, ts, c.offset));
    lemma_words_run(args, f, ts, c.offset, bs, pt, x);
}

/// What a read view loads, index words included, at a memory where the event's facts hold, or where
/// no index of the view reads a word.
pub proof fn lemma_read_view_pre(
    m: Mem,
    args: Args,
    f: FrameData,
    ts: Seq<usize>,
    v: ViewData,
    pre: Seq<AssertData>,
    x: Addr,
)
    requires
        ready(args, f),
        view_fits_pre(f, v, pre),
        read_listed(f, ts, v),
        ints_hold(asserts_den(pre), m, args) || forall|y: Addr|
            !#[trigger] view_index_words(args, v.den()).contains(y),
        view_footprint(m, args, v.den()).contains(x),
    ensures
        in_run(args, f, ts, x),
{
    reveal(view_fits_pre);
    reveal(guards_fit);
    reveal(affine_reads);
    reveal(cells_listed);
    reveal(holds);
    reveal(run_listed);
    reveal(in_run);
    reveal(ready);
    reveal(cells_bytes);
    reveal(cells_reads);
    reveal(guards_hold);
    reveal(guards_reads);
    reveal(in_box);
    reveal(ints_hold);
    reveal(view_footprint);
    reveal(ViewData::den);
    let (w, bs) = (v.den(), linears_den(v.bounds@));
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, w.rank, w.bounds) && (guards_reads(args, pt, w.guards).contains(x)
            || cells_reads(args, pt, w.cells).contains(x) || cells_reads(
            args,
            pt,
            w.write_units,
        ).contains(x) || (guards_hold(m, args, pt, w.guards) && cells_bytes(
            m,
            args,
            pt,
            w.cells,
        ).contains(x)));
    assert(at_box(args, pt, bs));
    if guards_reads(args, pt, w.guards).contains(x) {
        lemma_guards_run(args, f, ts, v.guards@, bs, pt, x);
    } else if cells_reads(args, pt, w.cells).contains(x) {
        lemma_offsets_run(args, f, ts, v.cells@, ViewAt { v, pre, pt }, x);
    } else if cells_reads(args, pt, w.write_units).contains(x) {
        lemma_offsets_run(args, f, ts, v.write_units@, ViewAt { v, pre, pt }, x);
    } else {
        assert forall|y: Addr| #[trigger]
            cells_reads(args, pt, w.cells).contains(y) implies view_index_words(args, w).contains(
            y,
        ) by {
            reveal(view_index_words);
        }
        lemma_cells_run(m, args, f, ts, v.cells@, ViewAt { v, pre, pt }, x);
    }
}

/// The index words of a view, read or written, at any memory.
pub proof fn lemma_view_words_pre(
    args: Args,
    f: FrameData,
    ts: Seq<usize>,
    v: ViewData,
    pre: Seq<AssertData>,
    x: Addr,
)
    requires
        ready(args, f),
        view_fits_pre(f, v, pre),
        index_listed(f, ts, v),
        view_index_words(args, v.den()).contains(x),
    ensures
        in_run(args, f, ts, x),
{
    reveal(view_fits_pre);
    reveal(guards_fit);
    reveal(affine_reads);
    reveal(affines_listed);
    reveal(offsets_listed);
    reveal(run_listed);
    reveal(in_run);
    reveal(ready);
    reveal(cells_reads);
    reveal(guards_reads);
    reveal(in_box);
    reveal(view_index_words);
    reveal(ViewData::den);
    let (w, bs) = (v.den(), linears_den(v.bounds@));
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, w.rank, w.bounds) && (guards_reads(args, pt, w.guards).contains(x)
            || cells_reads(args, pt, w.cells).contains(x) || cells_reads(
            args,
            pt,
            w.write_units,
        ).contains(x));
    assert(at_box(args, pt, bs));
    if guards_reads(args, pt, w.guards).contains(x) {
        lemma_guards_run(args, f, ts, v.guards@, bs, pt, x);
    } else if cells_reads(args, pt, w.cells).contains(x) {
        lemma_offsets_run(args, f, ts, v.cells@, ViewAt { v, pre, pt }, x);
    } else {
        lemma_offsets_run(args, f, ts, v.write_units@, ViewAt { v, pre, pt }, x);
    }
}

/// What a write view stores, at a memory where the event's facts hold, or where no index of the
/// view reads a word.
pub proof fn lemma_write_view_pre(
    m: Mem,
    args: Args,
    f: FrameData,
    ts: Seq<usize>,
    v: ViewData,
    pre: Seq<AssertData>,
    x: Addr,
)
    requires
        ready(args, f),
        view_fits_pre(f, v, pre),
        cells_listed(f, ts, v.write_units@),
        ints_hold(asserts_den(pre), m, args) || forall|y: Addr|
            !#[trigger] view_index_words(args, v.den()).contains(y),
        view_write_bytes(m, args, v.den()).contains(x),
    ensures
        in_run(args, f, ts, x),
{
    reveal(cells_listed);
    reveal(in_run);
    reveal(ready);
    reveal(view_fits_pre);
    reveal(cells_bytes);
    reveal(ints_hold);
    reveal(view_write_bytes);
    reveal(ViewData::den);
    let (w, bs) = (v.den(), linears_den(v.bounds@));
    let pt = choose|pt: Point| #[trigger]
        point_ok(m, args, w, pt) && cells_bytes(m, args, pt, w.write_units).contains(x);
    assert(at_box(args, pt, bs));
    assert forall|y: Addr| #[trigger]
        cells_reads(args, pt, w.write_units).contains(y) implies view_index_words(args, w).contains(
        y,
    ) by {
        reveal(view_index_words);
        reveal(in_box);
    }
    lemma_cells_run(m, args, f, ts, v.write_units@, ViewAt { v, pre, pt }, x);
}

/// A view that loads no page number: what it loads is listed, at any memory.
pub proof fn lemma_read_view(m: Mem, args: Args, f: FrameData, ts: Seq<usize>, v: ViewData, x: Addr)
    requires
        ready(args, f),
        view_fits(f, v),
        read_listed(f, ts, v),
        view_footprint(m, args, v.den()).contains(x),
    ensures
        in_run(args, f, ts, x),
{
    reveal(cells_bytes);
    reveal(cells_reads);
    reveal(guards_hold);
    reveal(guards_reads);
    reveal(in_box);
    reveal(view_footprint);
    let none = Seq::<AssertData>::empty();
    reveal(ints_hold);
    assert(asserts_den(none) =~= Seq::<MemAssert>::empty());
    lemma_view_fits_pre(f, v, none);
    lemma_read_view_pre(m, args, f, ts, v, none, x);
}

/// What such a view stores is listed, at any memory.
pub proof fn lemma_write_view(
    m: Mem,
    args: Args,
    f: FrameData,
    ts: Seq<usize>,
    v: ViewData,
    x: Addr,
)
    requires
        ready(args, f),
        view_fits(f, v),
        cells_listed(f, ts, v.write_units@),
        view_write_bytes(m, args, v.den()).contains(x),
    ensures
        in_run(args, f, ts, x),
{
    reveal(cells_bytes);
    reveal(view_write_bytes);
    let none = Seq::<AssertData>::empty();
    reveal(ints_hold);
    assert(asserts_den(none) =~= Seq::<MemAssert>::empty());
    lemma_view_fits_pre(f, v, none);
    lemma_write_view_pre(m, args, f, ts, v, none, x);
}

/// The offsets of cells that fit without a word are listed by any list.
pub proof fn lemma_no_offsets(f: FrameData, ts: Seq<usize>, cs: Seq<CellData>, bs: Seq<Linear>)
    requires
        cells_fit(f, cs, bs),
    ensures
        offsets_listed(f, ts, cs),
{
    reveal(cells_fit);
    reveal(offsets_listed);
    reveal(words_listed);
    assert forall|k: int| 0 <= k < cs.len() implies words_listed(
        f,
        ts,
        (#[trigger] cs[k]).offset,
    ) by {}
}

/// What an integer fact reads.
pub proof fn lemma_assert_bytes(
    m: Mem,
    args: Args,
    f: FrameData,
    ts: Seq<usize>,
    a: AssertData,
    x: Addr,
)
    requires
        ready(args, f),
        assert_fits(f, a),
        assert_listed(f, ts, a),
        footprint(m, args, a.den()).contains(x),
    ensures
        in_run(args, f, ts, x),
{
    reveal(assert_fits);
    reveal(in_run);
    reveal(ready);
    reveal(affine_reads);
    reveal(footprint);
    reveal(guards_hold);
    reveal(guards_reads);
    reveal(in_box);
    reveal(AssertData::den);
    reveal(ViewData::den);
    match a {
        AssertData::Stores { view: _, target: _ } => {},
        AssertData::AllHold { rank, bounds, guards, conclusion } => {
            let (gs, bs, r) = (affines_den(guards@), linears_den(bounds@), rank as nat);
            let pt = choose|pt: Point| #[trigger]
                in_box(args, pt, r, bs) && (guards_reads(args, pt, gs).contains(x) || (guards_hold(
                    m,
                    args,
                    pt,
                    gs,
                ) && affine_reads(args, pt, conclusion.den()).contains(x)));
            assert(at_box(args, pt, bs));
            if guards_reads(args, pt, gs).contains(x) {
                lemma_guards_run(args, f, ts, guards@, bs, pt, x);
            } else {
                lemma_words_run(args, f, ts, conclusion, bs, pt, x);
            }
        },
        AssertData::Distinct { rank, bounds, guards, value } => {
            let (gs, bs, r) = (affines_den(guards@), linears_den(bounds@), rank as nat);
            let pt = choose|pt: Point| #[trigger]
                in_box(args, pt, r, bs) && (guards_reads(args, pt, gs).contains(x) || (guards_hold(
                    m,
                    args,
                    pt,
                    gs,
                ) && affine_reads(args, pt, value.den()).contains(x)));
            assert(at_box(args, pt, bs));
            if guards_reads(args, pt, gs).contains(x) {
                lemma_guards_run(args, f, ts, guards@, bs, pt, x);
            } else {
                lemma_words_run(args, f, ts, value, bs, pt, x);
            }
        },
        AssertData::Apart { left, right } => {
            let (lg, lb, lr) = (
                affines_den(left.guards@),
                linears_den(left.bounds@),
                left.rank as nat,
            );
            if exists|pt: Point| #[trigger]
                in_box(args, pt, lr, lb) && (guards_reads(args, pt, lg).contains(x) || (guards_hold(
                    m,
                    args,
                    pt,
                    lg,
                ) && affine_reads(args, pt, left.value.den()).contains(x))) {
                let (gs, bs, r) = (
                    affines_den(left.guards@),
                    linears_den(left.bounds@),
                    left.rank as nat,
                );
                let pt = choose|pt: Point| #[trigger]
                    in_box(args, pt, r, bs) && (guards_reads(args, pt, gs).contains(x) || (
                    guards_hold(m, args, pt, gs) && affine_reads(
                        args,
                        pt,
                        left.value.den(),
                    ).contains(x)));
                assert(at_box(args, pt, bs));
                if guards_reads(args, pt, gs).contains(x) {
                    lemma_guards_run(args, f, ts, left.guards@, bs, pt, x);
                } else {
                    lemma_words_run(args, f, ts, left.value, bs, pt, x);
                }
            } else {
                let (gs, bs, r) = (
                    affines_den(right.guards@),
                    linears_den(right.bounds@),
                    right.rank as nat,
                );
                let pt = choose|pt: Point| #[trigger]
                    in_box(args, pt, r, bs) && (guards_reads(args, pt, gs).contains(x) || (
                    guards_hold(m, args, pt, gs) && affine_reads(
                        args,
                        pt,
                        right.value.den(),
                    ).contains(x)));
                assert(at_box(args, pt, bs));
                if guards_reads(args, pt, gs).contains(x) {
                    lemma_guards_run(args, f, ts, right.guards@, bs, pt, x);
                } else {
                    lemma_words_run(args, f, ts, right.value, bs, pt, x);
                }
            }
        },
    }
}

/// The event's tables at any memory: the footprints of its integer facts and the index words of its
/// views.
// verus-lint: allow(no-new-open-spec): the union of an event's fact footprints and index words, which the byte lemmas unfold
pub open spec fn event_tables(m: Mem, args: Args, e: AtomicEvent) -> ISet<Addr> {
    asserts_footprint(m, args, e.int_pre).union(asserts_footprint(m, args, e.int_post)).union(
        views_index_words(args, e.reads),
    ).union(views_index_words(args, e.writes))
}

proof fn lemma_asserts_bytes(
    m: Mem,
    args: Args,
    f: FrameData,
    ts: Seq<usize>,
    s: Seq<AssertData>,
    x: Addr,
)
    requires
        ready(args, f),
        forall|k: int| 0 <= k < s.len() ==> assert_fits(f, #[trigger] s[k]),
        asserts_listed(f, ts, s),
        asserts_footprint(m, args, asserts_den(s)).contains(x),
    ensures
        in_run(args, f, ts, x),
{
    reveal(assert_fits);
    reveal(asserts_listed);
    reveal(in_run);
    reveal(ready);
    reveal(asserts_footprint);
    reveal(footprint);
    reveal(AssertData::den);
    reveal(ViewData::den);
    let k = choose|k: int|
        0 <= k < s.len() && #[trigger] footprint(m, args, asserts_den(s)[k]).contains(x);
    assert(asserts_den(s)[k] == s[k].den());
    assert(assert_fits(f, s[k]) && assert_listed(f, ts, s[k]));
    lemma_assert_bytes(m, args, f, ts, s[k], x);
}

/// **An event's tables are in the tiles it lists as read**, at any memory.
pub proof fn lemma_tables_run(
    m: Mem,
    args: Args,
    f: FrameData,
    l: (Seq<usize>, Seq<usize>),
    e: EventData,
    x: Addr,
)
    requires
        ready(args, f),
        event_fits(f, e),
        names_all(f, l.0, l.1, e),
        event_tables(m, args, e.den()).contains(x),
    ensures
        in_run(args, f, l.0, x),
{
    reveal(event_fits);
    reveal(names_all);
    reveal(in_run);
    reveal(ready);
    reveal(asserts_footprint);
    reveal(view_index_words);
    reveal(views_index_words);
    reveal(EventData::den);
    let c = e.den();
    if asserts_footprint(m, args, c.int_pre).contains(x) {
        lemma_asserts_bytes(m, args, f, l.0, e.int_pre@, x);
    } else if asserts_footprint(m, args, c.int_post).contains(x) {
        lemma_asserts_bytes(m, args, f, l.0, e.int_post@, x);
    } else if views_index_words(args, c.reads).contains(x) {
        let k = choose|k: int|
            0 <= k < c.reads.len() && #[trigger] view_index_words(args, c.reads[k]).contains(x);
        assert(c.reads[k] == e.reads@[k].den());
        assert(view_fits_pre(f, e.reads@[k], e.int_pre@) && read_listed(f, l.0, e.reads@[k]));
        lemma_view_words_pre(args, f, l.0, e.reads@[k], e.int_pre@, x);
    } else {
        let k = choose|k: int|
            0 <= k < c.writes.len() && #[trigger] view_index_words(args, c.writes[k]).contains(x);
        assert(c.writes[k] == e.writes@[k].den());
        assert(view_fits_pre(f, e.writes@[k], e.int_pre@) && write_listed(
            f,
            l.0,
            l.1,
            e.writes@[k],
        ));
        lemma_view_words_pre(args, f, l.0, e.writes@[k], e.int_pre@, x);
    }
}

/// **An event's reads are in the tiles it lists as read**, at a memory where its `int_pre` holds,
/// or if no index of them reads a word.
pub proof fn lemma_reads_run(
    m: Mem,
    args: Args,
    f: FrameData,
    l: (Seq<usize>, Seq<usize>),
    e: EventData,
    x: Addr,
)
    requires
        ready(args, f),
        event_fits(f, e),
        names_all(f, l.0, l.1, e),
        ints_hold(e.den().int_pre, m, args) || no_index_words(args, e.den().reads),
        views_footprint(m, args, e.den().reads).contains(x),
    ensures
        in_run(args, f, l.0, x),
{
    reveal(event_fits);
    reveal(names_all);
    reveal(in_run);
    reveal(ready);
    reveal(ints_hold);
    reveal(view_footprint);
    reveal(views_footprint);
    reveal(EventData::den);
    let c = e.den();
    let k = choose|k: int|
        0 <= k < c.reads.len() && #[trigger] view_footprint(m, args, c.reads[k]).contains(x);
    assert(c.reads[k] == e.reads@[k].den());
    assert(view_fits_pre(f, e.reads@[k], e.int_pre@) && read_listed(f, l.0, e.reads@[k]));
    lemma_no_words_at(args, c.reads, k);
    lemma_read_view_pre(m, args, f, l.0, e.reads@[k], e.int_pre@, x);
}

/// Of one view of the list.
proof fn lemma_no_words_at(args: Args, vs: Seq<View>, k: int)
    requires
        0 <= k < vs.len(),
    ensures
        no_index_words(args, vs) ==> forall|y: Addr|
            !#[trigger] view_index_words(args, vs[k]).contains(y),
{
    reveal(no_index_words);
    if no_index_words(args, vs) {
        assert forall|y: Addr| !#[trigger] view_index_words(args, vs[k]).contains(y) by {
            if view_index_words(args, vs[k]).contains(y) {
                assert(views_index_words(args, vs).contains(y));
            }
        }
    }
}

/// **An event's stores are in the tiles it lists as written**, at a memory where its `int_pre`
/// holds, or if no index of them reads a word.
pub proof fn lemma_writes_run(
    m: Mem,
    args: Args,
    f: FrameData,
    l: (Seq<usize>, Seq<usize>),
    e: EventData,
    x: Addr,
)
    requires
        ready(args, f),
        event_fits(f, e),
        names_all(f, l.0, l.1, e),
        ints_hold(e.den().int_pre, m, args) || no_index_words(args, e.den().writes),
        views_write_bytes(m, args, e.den().writes).contains(x),
    ensures
        in_run(args, f, l.1, x),
{
    reveal(event_fits);
    reveal(names_all);
    reveal(in_run);
    reveal(ready);
    reveal(ints_hold);
    reveal(view_write_bytes);
    reveal(views_write_bytes);
    reveal(EventData::den);
    let c = e.den();
    let k = choose|k: int|
        0 <= k < c.writes.len() && #[trigger] view_write_bytes(m, args, c.writes[k]).contains(x);
    assert(c.writes[k] == e.writes@[k].den());
    assert(view_fits_pre(f, e.writes@[k], e.int_pre@) && write_listed(f, l.0, l.1, e.writes@[k]));
    lemma_no_words_at(args, c.writes, k);
    lemma_write_view_pre(m, args, f, l.1, e.writes@[k], e.int_pre@, x);
}

} // verus!
