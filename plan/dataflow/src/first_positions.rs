//! **From which row on, and up to which, a plan that only proposes reads what earlier records
//! left** (`names_first_position`): each of its reads of such a row is bounded from below by a
//! table of first rows, one number a request, and from above by the lengths of a pass that stored
//! its rows before, or, for a pass that stores none itself, by lengths of its own, which each
//! record holds against those (`FirstTable::stored`). The record's own upload fills them all.
//! Verified startup refuses a plan without them, for every target.
//!
//! **Why.** The small network that proposes tokens keeps rows of its own in the pages of a request,
//! and nobody states a value of them. A page that comes to a request from the free list, or back
//! from the host, holds what its last user left there, and so do the places of a request's last
//! page behind its length. The session knows from which row on a request's pages hold rows that
//! were made for this very text. The table carries that number to the kernels, and this check sees
//! that they go by it. Whether the number is right is the session's to prove, and whether the block
//! has the session's number is asked of each record (coral-runtime-table-checks,
//! `plain_pages/first_rows.rs`).
//!
//! **Which rows are meant.** No fact speaks of the network's rows, so they are on no list of
//! caches. They are found by who stores there: a plan that proposes finds what an earlier record
//! left (`outlives`) in an allocation that some proposing plan writes into, if
//! - a write there says by words where it goes, such as a slot table, so the other bytes stay as
//!   they were; or
//! - the plan reads there before any unit of its own wrote there.
//!
//! What a unit leaves for a later one of the same record is neither, and needs no such table.
//!
//! **A row in several pieces.** A kernel may write a row by more than one view, such as codes,
//! floats behind them, and scales at the end of the page. The pieces that lie as far apart from row
//! to row and fit into one row are of one shape, so a read of the whole row is a read of rows that
//! were stored. That the first pass writes every piece is asked by the write, not by the shape
//! (`first_fills.rs`).
//!
//! **What arrives in host memory** with a record, the words of its block, is read before any unit
//! wrote there too. It is no such read as long as no proposing plan writes into host memory of that
//! number (`arrives_on_host`). That such a buffer is one that the record's block fills, and no
//! other host memory, is asked where the block is known, by the list of them (`host_reads`;
//! coral-runtime-table-checks, `record_writer/plain.rs`). By the number, for plans number the
//! allocations that they do not share each in its own way, so one number may be host memory in one
//! plan and a scratch of the GPU in another.
//!
//! **A page that is nobody's.** Some kernels load one fixed place for each entry of their list that
//! names no row, such as the last row of page 0. No word of memory says that place, so no first row
//! bounds it. It passes if it lies, at every point, in the first pages of the buffer that the store
//! sets aside (`in_set_aside`): no list of a request has such a page, and the proposing plans store
//! by those lists alone. How many pages that are the plan says here, and the start holds the number
//! against the store's (`path/each_table.rs`).
//!
//! **What is not said.**
//! - *Of the network's working memory inside one record nothing is asked.* A unit may read more
//!   rows there than an earlier one wrote. Such rows lie behind the live ones, and no result of a
//!   live row depends on them (what is trusted of a kernel).
//! - *What the model left for the network*, its last rows: no proposing plan writes there, so it is
//!   not such a read. The sender of a record answers for them (`ExecutionState::propose`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(clippy::question_mark, reason = "Verus reads the explicit match")]
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
#[cfg(verus_keep_ghost)]
use crate::kept_stated::{is_write, on_host, writes_in, written_buffer};
use crate::kept_stated::check_on_host;
use crate::pool_reads::check_index_is;
#[cfg(verus_keep_ghost)]
use crate::pool_reads::{index_is, lemma_one_word, view_by, word_at};
#[cfg(verus_keep_ghost)]
use crate::proposals::proposes;
use crate::proposals::proposes_x;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
use coral_plan_ir::ids::BufferIx;
use coral_graph_ir::steps::count;
use coral_plan_ir::terms::kind_eq;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::box_ranges::{box_in, lies_in};
use coral_plan_analysis::box_ranges::{find_box_ranges, check_cell_in_prefix};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::{in_ranges, params_in, within};
use coral_plan_analysis::ranges::Ivl;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::room::at_box;
use coral_plan_units::paged_read::TableAt;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_unary_negation;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

/// What proposing plans store, found write by write.
mod bound;
mod copies;
mod lists;
mod stored;
pub(crate) use stored::{Written, piece_of, buffers_equal, written_by_proposals};
#[cfg(verus_keep_ghost)]
pub(crate) use stored::{all_agree, all_noted, has_write, lemma_in_the_box, list_right, noted};

use bound::{find_bound, split_range};
#[cfg(verus_keep_ghost)]
use bound::lemma_read_form;

use copies::{filled_by_copy_x, launches_take_x, stored_in_front, written_before_x, written_there};
pub(crate) use copies::{copies_alone_x, ends_older_positions_x};

use lists::list_plan;

verus! {

// ---------------------------------------------------------------- The statement
/// A table of first rows that some read of a plan goes by, and the page table by which the same
/// read finds its pages.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FirstTable {
    /// Where it lies: i32 words, one for each row of the page table.
    pub at: TableAt,
    /// How many words it has.
    pub rows: i64,
    /// The page table's buffer; its first word is entry 0 of row 0, and its words are i32.
    pub pages: BufferIx,
    /// Entries of a row of the page table.
    pub width: i64,
    /// The lengths by which the same read ends, as many: i32 words too.
    pub ends: TableAt,
    /// The lengths of a pass that stored its rows in front of the read, in the same buffer. They
    /// are `ends` itself, or the read is of a pass that stores nothing, and each number of `ends`
    /// may be as large as the one here at most: the check of each record's block asks that.
    pub stored: TableAt,
}

/// How rows lie in the pages of a buffer: row `i` of page `u` has the `row` bytes from
/// `page * u + lo + row * i` on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CachedPositionShape {
    /// Bytes from one page to the next.
    pub page: i64,
    /// Rows of a page.
    pub places: i64,
    /// Where in a page row 0 starts.
    pub lo: i64,
    /// Bytes of a row.
    pub row: i64,
}

/// The bytes of row `i` of page `u` in buffer `b`.
// verus-lint: allow(no-new-open-spec): two comparisons, which name a row's bytes for the session too
pub open spec fn place_bytes(
    args: Args,
    b: BufferIx,
    w: CachedPositionShape,
    u: int,
    i: int,
) -> ISet<Addr> {
    let base = args.base[BufferId(b.0 as nat)];
    ISet::new(
        |x: Addr|
            x.device == base.device && base.offset + w.page * u + w.lo + w.row * i <= x.offset
                < base.offset + w.page * u + w.lo + w.row * i + w.row,
    )
}

/// Point `pt` of a write stores bytes of row `i` of page `u`, and a word that a guard loads names
/// that row: `places * u + i`.
#[verifier::opaque]
pub open spec fn point_stores(
    mem: (Mem, Args),
    v: View,
    pt: Point,
    b: BufferIx,
    w: CachedPositionShape,
    u: int,
    i: int,
) -> bool {
    let (m, args) = mem;
    &&& 0 <= u && 0 <= i < w.places
    &&& exists|g: int|
        0 <= g < v.guards.len() && (#[trigger] v.guards[g]).words.len() == 1 && word_value(
            m,
            args,
            pt,
            v.guards[g].words[0].1,
        ) == Some(w.places * u + i)
    &&& forall|x: Addr| #[trigger]
        cells_bytes(m, args, pt, v.cells).contains(x) ==> place_bytes(args, b, w, u, i).contains(x)
}

/// **Each point of the write `v` stores one row of the shape `w`, which a word names**, in every
/// memory and for all arguments that the frame admits.
#[verifier::opaque]
pub open spec fn stores_named_positions(
    f: FrameData,
    v: View,
    b: BufferIx,
    w: CachedPositionShape,
) -> bool {
    forall|m: Mem, args: Args, pt: Point|
        params_in(args, f.params@) && #[trigger] point_ok(m, args, v, pt) ==> exists|u: int, i: int|
         #[trigger]
            point_stores((m, args), v, pt, b, w, u, i)
}

/// Point `pt` of a read loads bytes of row `i` of the page that entry `q` of table row `s` names,
/// `at` = `(s, q, i)`, and that is row `places * q + i` of the request: no row in front of the
/// first one that the table `t` has for `s`, and none behind the length.
#[verifier::opaque]
pub open spec fn point_from(
    mem: (Mem, Args),
    v: View,
    pt: Point,
    b: BufferIx,
    of: (CachedPositionShape, FirstTable),
    at: (int, int, int),
) -> bool {
    let ((m, args), (w, t), (s, q, i)) = (mem, of, at);
    &&& 0 <= s < t.rows && 0 <= q && 0 <= i < w.places
    &&& word_at(m, args, t.at.buf, WordKindData::I32, t.at.at + s) matches Some(n) && n <= w.places
        * q + i
    &&& word_at(m, args, t.ends.buf, WordKindData::I32, t.ends.at + s) matches Some(n) && w.places
        * q + i < n
    &&& forall|x: Addr| #[trigger]
        cells_bytes(m, args, pt, v.cells).contains(x) ==> (word_at(
            m,
            args,
            t.pages.0,
            WordKindData::I32,
            t.width * s + q,
        ) matches Some(u) && place_bytes(args, b, w, u, i).contains(x))
}

/// **Each point of the read `v` is of a row of its request, from the first one on that the table
/// `t` has for it and in front of its length**, in every memory and for all arguments that the
/// frame admits.
#[verifier::opaque]
pub open spec fn reads_from(
    f: FrameData,
    v: View,
    b: BufferIx,
    w: CachedPositionShape,
    t: FirstTable,
) -> bool {
    forall|m: Mem, args: Args, pt: Point|
        params_in(args, f.params@) && #[trigger] point_ok(m, args, v, pt) ==> exists|
            at: (int, int, int),
        | #[trigger]
            point_from((m, args), v, pt, b, (w, t), at)
}

/// The view says by words where it goes: a guard loads one, or a cell's place does.
#[verifier::opaque]
pub open spec fn by_words(v: ViewData) -> bool {
    ||| exists|g: int| 0 <= g < v.guards@.len() && (#[trigger] v.guards@[g]).words@.len() > 0
    ||| exists|c: int|
        0 <= c < v.write_units@.len() && (#[trigger] v.write_units@[c]).offset.words@.len() > 0
}

/// Event `at.1` of unit `at.0` of plan `q`.
// verus-lint: allow(no-new-open-spec): names one event for the statement
pub open spec fn event_at(d: DeploymentData, q: int, at: (int, int)) -> EventData {
    d.contracts@[d.plans@[q].units@[at.0].contract.0 as int].events@[at.1]
}

/// `w` names a written cell of the proposing plan `q`, and the cell lies in the allocation `al`.
// verus-lint: allow(no-new-open-spec): three facts of one written cell
pub open spec fn proposal_writes(
    d: DeploymentData,
    q: int,
    w: (int, int, int, int),
    al: u64,
) -> bool {
    &&& 0 <= q < d.plans@.len() && proposes(d, q) && is_write(d, q, w)
    &&& written_buffer(d, q, w) < d.plans@[q].frame.buffers@.len()
        && d.plans@[q].frame.buffers@[written_buffer(d, q, w) as int].alloc == al
}

/// An event of plan `q` in front of event `at` writes into the allocation `al`.
#[verifier::opaque]
pub open spec fn written_before(d: DeploymentData, q: int, at: (int, int), al: u64) -> bool {
    exists|w: (int, int, int, int)| #[trigger]
        proposal_writes(d, q, w, al) && (w.0 < at.0 || (w.0 == at.0 && w.1 < at.1))
}

/// **What plan `q` reads of the allocation `al` at event `at` may be of an earlier record**: a
/// proposing plan writes there, and either some such write says by words where it goes, or nothing
/// in front of the event wrote there.
#[verifier::opaque]
pub open spec fn outlives(d: DeploymentData, q: int, at: (int, int), al: u64) -> bool {
    &&& exists|p: int, w: (int, int, int, int)| #[trigger] proposal_writes(d, p, w, al)
    &&& (exists|p: int, w: (int, int, int, int)| #[trigger]
        proposal_writes(d, p, w, al) && by_words(event_at(d, p, (w.0, w.1)).writes@[w.2]))
        || !written_before(d, q, at, al)
}

/// **Every write of a proposing plan into the allocation `al` stores whole rows of one of the
/// shapes `ws`**, all through the one place `home` in it. The shapes have pages of one size with as
/// many rows, and no byte is of two of them.
#[verifier::opaque]
pub open spec fn writes_keep_shapes(
    d: DeploymentData,
    home: BufferData,
    ws: Seq<CachedPositionShape>,
) -> bool {
    &&& forall|p: int, w: (int, int, int, int)| #[trigger]
        proposal_writes(d, p, w, home.alloc) ==> {
            let (f, v) = (d.plans@[p].frame, event_at(d, p, (w.0, w.1)).writes@[w.2]);
            let b = written_buffer(d, p, w);
            &&& f.buffers@[b as int] == home && v.write_units@.len() == 1
            &&& exists|x: int|
                0 <= x < ws.len() && stores_named_positions(
                    f,
                    view_by(v, v.write_units@),
                    BufferIx(b),
                    #[trigger] ws[x],
                )
        }
    &&& forall|x: int, y: int|
        0 <= x < ws.len() && 0 <= y < ws.len() ==> shapes_agree(#[trigger] ws[x], #[trigger] ws[y])
}

/// The two shapes are one, or of the same pages and side by side in each.
// verus-lint: allow(no-new-open-spec): five comparisons
pub open spec fn shapes_agree(a: CachedPositionShape, b: CachedPositionShape) -> bool {
    &&& a.page == b.page && a.places == b.places && 0 < a.places && 0 <= a.lo && 0 < a.row && a.lo
        + a.row * a.places <= a.page
    &&& a == b || a.lo + a.row * a.places <= b.lo || b.lo + b.row * b.places <= a.lo
}

/// The launch is given the byte that word 0 of the i32 table `t` starts at.
#[verifier::opaque]
pub open spec fn takes_table(l: LaunchData, t: TableAt) -> bool {
    exists|x: int| 0 <= x < l.args@.len() && points_at(#[trigger] l.args@[x], t)
}

/// The fact says of a cache write where the older rows of each request end, by the lengths `t`: a
/// guard of its second family has a word of that table.
#[verifier::opaque]
pub open spec fn ends_older_positions(a: AssertData, t: TableAt) -> bool {
    a matches AssertData::Apart { right, .. } && exists|g: int, x: int|
        0 <= g < right.guards@.len() && 0 <= x < right.guards@[g].words@.len() && is_word_of_table(
            #[trigger] right.guards@[g].words@[x],
            t,
        )
}

/// The word is one of the i32 table `t`, with the sign +.
// verus-lint: allow(no-new-open-spec): four comparisons
pub open spec fn is_word_of_table(w: (i64, WordData), t: TableAt) -> bool {
    w.0 == 1 && w.1.buffer.0 == t.buf && w.1.kind is I32 && w.1.index.constant == t.at
}

/// **A pass whose lengths are the table `t` stored its rows in front of the event `at`, or does so
/// in it**: so what lies below these lengths is there. Its write into the allocation `al` states by
/// them where the older rows end.
#[verifier::opaque]
pub open spec fn stored_by(d: DeploymentData, q: int, at: (int, int), al: u64, t: TableAt) -> bool {
    exists|w: (int, int, int, int), i: int| #[trigger]
        stores_with(d, q, w, i, al, t) && (w.0 < at.0 || (w.0 == at.0 && w.1 <= at.1))
}

/// The written cell `w` of plan `q` lies in `al`, and fact `i` that its event asks says by the
/// lengths `t` where the older rows end.
// verus-lint: allow(no-new-open-spec): two facts of one event
pub open spec fn stores_with(
    d: DeploymentData,
    q: int,
    w: (int, int, int, int),
    i: int,
    al: u64,
    t: TableAt,
) -> bool {
    &&& proposal_writes(d, q, w, al)
    &&& 0 <= i < event_at(d, q, (w.0, w.1)).int_pre@.len() && ends_older_positions(
        event_at(d, q, (w.0, w.1)).int_pre@[i],
        t,
    )
}

/// Each launch of the event that is given the page table of `t` is given the table of first rows
/// too.
#[verifier::opaque]
pub open spec fn launches_take(e: EventData, t: FirstTable) -> bool {
    forall|l: int|
        0 <= l < e.launches@.len() && takes_table(
            #[trigger] e.launches@[l],
            TableAt { buf: t.pages.0, at: 0 },
        ) ==> takes_table(e.launches@[l], t.at)
}

/// **One unit in front of unit `u` fills the table's buffer, a copy, and nothing else of the plan
/// writes into its allocation**: no kernel does.
#[verifier::opaque]
pub open spec fn filled_by_copy(d: DeploymentData, q: int, t: TableAt, u: int) -> bool {
    let f = d.plans@[q].frame;
    &&& t.buf < f.buffers@.len()
    &&& exists|x: int|
        0 <= x < u && #[trigger] copies_alone(d, q, x) && writes_in(
            d,
            q,
            f.buffers@[t.buf as int].alloc,
        ) && forall|w: (int, int, int, int)| #[trigger]
            is_write(d, q, w) && written_buffer(d, q, w) < f.buffers@.len()
                && f.buffers@[written_buffer(d, q, w) as int].alloc
                == f.buffers@[t.buf as int].alloc ==> w.0 == x
}

/// Every launch of unit `x` of plan `q` is a copy between two devices.
#[verifier::opaque]
pub open spec fn copies_alone(d: DeploymentData, q: int, x: int) -> bool {
    &&& 0 <= x < d.plans@[q].units@.len() && d.plans@[q].units@[x].contract.0 < d.contracts@.len()
    &&& forall|j: int, l: int|
        0 <= j < d.contracts@[d.plans@[q].units@[x].contract.0 as int].events@.len() && 0 <= l
            < event_at(d, q, (x, j)).launches@.len() ==> (#[trigger] event_at(
            d,
            q,
            (x, j),
        ).launches@[l]).peer is Some
}

/// **The cell lies in the first `aside` pages of its buffer, of the shape `w`, at every point of
/// the view's box**, and no word of memory says where.
#[verifier::opaque]
pub open spec fn in_set_aside(
    f: FrameData,
    v: ViewData,
    c: CellData,
    w: CachedPositionShape,
    aside: int,
) -> bool {
    c.offset.words@.len() == 0 && lies_in(f, linears_den(v.bounds@), c, aside * w.page)
}

/// Cell `at.3` of the read is of rows of the shapes `ws`, which are all that proposing plans store
/// there, and lies in pages that the store sets aside.
#[verifier::opaque]
pub open spec fn read_set_aside(
    d: DeploymentData,
    q: int,
    at: (int, int, int, int),
    ws: Seq<CachedPositionShape>,
    aside: int,
) -> bool {
    let (f, v) = (d.plans@[q].frame, event_at(d, q, (at.0, at.1)).reads@[at.2]);
    let c = v.cells@[at.3];
    ws.len() > 0 && writes_keep_shapes(d, f.buffers@[c.buffer.0 as int], ws) && in_set_aside(
        f,
        v,
        c,
        ws[0],
        aside,
    )
}

/// Buffer `b` of plan `q` is host memory, and no proposing plan writes into host memory of the same
/// number. Who does is `host_reads`' to say.
#[verifier::opaque]
pub open spec fn arrives_on_host(d: DeploymentData, q: int, b: u64) -> bool {
    &&& on_host(d, q, b)
    &&& forall|p: int, w: (int, int, int, int)|
        !(#[trigger] proposal_writes(d, p, w, d.plans@[q].frame.buffers@[b as int].alloc)
            && on_host(d, p, written_buffer(d, p, w)))
}

/// **Whatever plan `q` reads of host memory that no unit of its own wrote in front of the read lies
/// in a buffer of the list `hs`.**
#[verifier::opaque]
pub open spec fn host_reads(d: DeploymentData, q: int, hs: Seq<u64>) -> bool {
    forall|at: (int, int, int, int)| #[trigger] is_read(d, q, at) ==> host_read_listed(d, q, at, hs)
}

/// The same of one cell.
#[verifier::opaque]
pub open spec fn host_read_listed(
    d: DeploymentData,
    q: int,
    at: (int, int, int, int),
    hs: Seq<u64>,
) -> bool {
    let (f, b) = (
        d.plans@[q].frame,
        event_at(d, q, (at.0, at.1)).reads@[at.2].cells@[at.3].buffer.0,
    );
    on_host(d, q, b) && !written_before(d, q, (at.0, at.1), f.buffers@[b as int].alloc)
        ==> hs.contains(b)
}

/// **What is asked of cell `at.3` of read `at.2` of event `at.1` of unit `at.0` of plan `q`**: it
/// finds nothing of an earlier record, or it is of rows that proposing plans keep, from the first
/// row on that a table of the list has, or of the first `aside` pages, which are nobody's.
#[verifier::opaque]
pub open spec fn read_cell_ok(
    d: DeploymentData,
    q: int,
    at: (int, int, int, int),
    fs: Seq<FirstTable>,
    aside: int,
) -> bool {
    let (f, e) = (d.plans@[q].frame, event_at(d, q, (at.0, at.1)));
    let v = e.reads@[at.2];
    let b = v.cells@[at.3].buffer;
    &&& b.0 < f.buffers@.len()
    &&& outlives(d, q, (at.0, at.1), f.buffers@[b.0 as int].alloc) && !arrives_on_host(d, q, b.0)
        ==> {
        ||| v.cells@.len() == 1 && exists|n: int, ws: Seq<CachedPositionShape>, x: int| #[trigger]
            read_by_first(d, q, at, (fs, ws), n, x)
        ||| exists|ws: Seq<CachedPositionShape>| #[trigger] read_set_aside(d, q, at, ws, aside)
    }
}

/// The read goes by table `n` of the list, over rows of the shape `x` of `ws`, which are all that
/// proposing plans store there.
#[verifier::opaque]
pub open spec fn read_by_first(
    d: DeploymentData,
    q: int,
    at: (int, int, int, int),
    of: (Seq<FirstTable>, Seq<CachedPositionShape>),
    n: int,
    x: int,
) -> bool {
    let (f, e, (fs, ws)) = (d.plans@[q].frame, event_at(d, q, (at.0, at.1)), of);
    let v = e.reads@[at.2];
    let b = v.cells@[at.3].buffer;
    &&& 0 <= n < fs.len() && 0 <= x < ws.len() && writes_keep_shapes(d, f.buffers@[b.0 as int], ws)
    &&& reads_from(f, v.den(), b, ws[x], fs[n]) && launches_take(e, fs[n]) && filled_by_copy(
        d,
        q,
        fs[n].at,
        at.0,
    ) && filled_by_copy(d, q, fs[n].ends, at.0)
    &&& fs[n].at != fs[n].ends && fs[n].stored.buf == fs[n].ends.buf && stored_by(
        d,
        q,
        (at.0, at.1),
        f.buffers@[b.0 as int].alloc,
        fs[n].stored,
    )
}

/// `at` names a cell of a read of plan `q`.
// verus-lint: allow(no-new-open-spec): the range of `read_first`'s argument
pub open spec fn is_read(d: DeploymentData, q: int, at: (int, int, int, int)) -> bool {
    &&& 0 <= at.0 < d.plans@[q].units@.len() && d.plans@[q].units@[at.0].contract.0
        < d.contracts@.len()
    &&& 0 <= at.1 < d.contracts@[d.plans@[q].units@[at.0].contract.0 as int].events@.len() && 0
        <= at.2 < event_at(d, q, (at.0, at.1)).reads@.len()
    &&& 0 <= at.3 < event_at(d, q, (at.0, at.1)).reads@[at.2].cells@.len()
}

/// **Plan `q`, which only proposes, reads what an earlier record left from the first row on that a
/// table of the list `fs` has for the request, and by no other way.** The one thing beside is a
/// load of the first `aside` pages, at a place that no word says. A plan that keeps no rows has no
/// such read.
#[verifier::opaque]
pub open spec fn names_first_position(
    d: DeploymentData,
    q: int,
    fs: Seq<FirstTable>,
    aside: int,
) -> bool {
    forall|at: (int, int, int, int)| #[trigger]
        is_read(d, q, at) ==> read_cell_ok(d, q, at, fs, aside)
}

// ---------------------------------------------------------------- Deciding it
/// The read of plan data that is refused: it finds rows of an earlier record, and no table bounds
/// it from below.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NoFirstPosition {
    /// The unit.
    pub unit: usize,
    /// The event in the unit.
    pub event: usize,
    /// The read in the event.
    pub read: usize,
}

/// The place `w`, as the statement counts.
pub(crate) open spec fn at_den(w: (usize, usize, usize, usize)) -> (int, int, int, int) {
    (w.0 as int, w.1 as int, w.2 as int, w.3 as int)
}

/// The list has every written cell of plan `q`, and each is one, in a buffer that there is.
#[verifier::opaque]
pub(crate) open spec fn all_writes(
    d: DeploymentData,
    q: int,
    l: Seq<(usize, usize, usize, usize)>,
) -> bool {
    &&& forall|w: (int, int, int, int)| #[trigger]
        is_write(d, q, w) ==> exists|n: int| 0 <= n < l.len() && at_den(#[trigger] l[n]) == w
    &&& forall|n: int|
        0 <= n < l.len() ==> is_write(d, q, at_den(#[trigger] l[n])) && written_buffer(
            d,
            q,
            at_den(l[n]),
        ) < d.plans@[q].frame.buffers@.len()
}

/// The cells of the views `vs`, those that they write (`of_writes`) or those that they read: `l`
/// has them behind what `l0` had, each with the numbers `at` of its unit and event, up to cell `c`
/// of view `v`.
#[verifier::opaque]
spec fn cells_listed(
    vs: Seq<ViewData>,
    of_writes: bool,
    at: (usize, usize),
    l0: Seq<(usize, usize, usize, usize)>,
    l: Seq<(usize, usize, usize, usize)>,
    v: int,
    c: int,
) -> bool {
    &&& l0.len() <= l.len() && forall|n: int| 0 <= n < l0.len() ==> #[trigger] l[n] == l0[n]
    &&& forall|x: int, y: int|
        0 <= x < vs.len() && 0 <= y < cells_of(vs[x], of_writes).len() && (x < v || (x == v && y
            < c)) ==> #[trigger] on_list(l, at, x, y)
    &&& forall|n: int| l0.len() <= n < l.len() ==> cell_valid(vs, of_writes, at, #[trigger] l[n])
}

/// Cell `y` of view `x` is on the list.
spec fn on_list(l: Seq<(usize, usize, usize, usize)>, at: (usize, usize), x: int, y: int) -> bool {
    exists|n: int| 0 <= n < l.len() && at_den(#[trigger] l[n]) == (at.0 as int, at.1 as int, x, y)
}

/// `w` is a cell of one of the views, with the numbers `at` of their event.
spec fn cell_valid(
    vs: Seq<ViewData>,
    of_writes: bool,
    at: (usize, usize),
    w: (usize, usize, usize, usize),
) -> bool {
    w.0 == at.0 && w.1 == at.1 && w.2 < vs.len() && w.3 < cells_of(vs[w.2 as int], of_writes).len()
}

/// The cells that the view writes, or those that it reads.
// verus-lint: allow(no-new-open-spec): one of two fields
spec fn cells_of(v: ViewData, of_writes: bool) -> Seq<CellData> {
    if of_writes {
        v.write_units@
    } else {
        v.cells@
    }
}

/// The list has all cells of the plan's units in front of `u`, and those of unit `u` in front of
/// its event `j`; and each on it is one.
#[verifier::opaque]
spec fn units_listed(
    d: DeploymentData,
    q: int,
    of_writes: bool,
    l: Seq<(usize, usize, usize, usize)>,
    u: int,
    j: int,
) -> bool {
    &&& forall|w: (int, int, int, int)| #[trigger]
        cell_there(d, q, of_writes, w) && (w.0 < u || (w.0 == u && w.1 < j)) ==> exists|n: int|
            0 <= n < l.len() && at_den(#[trigger] l[n]) == w
    &&& forall|n: int| 0 <= n < l.len() ==> cell_there(d, q, of_writes, at_den(#[trigger] l[n]))
}

/// `is_write`, or `is_read`.
spec fn cell_there(d: DeploymentData, q: int, of_writes: bool, w: (int, int, int, int)) -> bool {
    if of_writes {
        is_write(d, q, w)
    } else {
        is_read(d, q, w)
    }
}

/// A list has no more entries than there are numbers.
proof fn lemma_lens(vs: &Vec<ViewData>, of_writes: bool)
    ensures
        vs@.len() <= usize::MAX && forall|x: int|
            0 <= x < vs@.len() ==> cells_of(#[trigger] vs@[x], of_writes).len() <= usize::MAX,
{
    broadcast use vstd::std_specs::vec::axiom_spec_len;

    assert(vs.len() <= usize::MAX);
    assert forall|x: int| 0 <= x < vs@.len() implies cells_of(#[trigger] vs@[x], of_writes).len()
        <= usize::MAX by {
        assert(vs@[x].write_units.len() <= usize::MAX && vs@[x].cells.len() <= usize::MAX);
    }
}

/// Event `at.1` of unit `at.0` of plan `q`, read.
pub(crate) fn event_x(d: &DeploymentData, q: usize, at: (usize, usize)) -> (r: &EventData)
    requires
        q < d.plans@.len() && at.0 < d.plans@[q as int].units@.len()
            && d.plans@[q as int].units@[at.0 as int].contract.0 < d.contracts@.len(),
        at.1 < d.contracts@[d.plans@[q as int].units@[at.0 as int].contract.0 as int].events@.len(),
    ensures
        *r == event_at(*d, q as int, (at.0 as int, at.1 as int)),
{
    // The length, a machine word, bounds the contract's number, so the cast keeps it.
    let n = d.contracts.len();
    let k = d.plans[q].units[at.0].contract.0;
    assert(k < n);
    &d.contracts[k as usize].events[at.1]
}

/// The buffer of a written cell.
pub(crate) fn buffer_of(d: &DeploymentData, q: usize, w: (usize, usize, usize, usize)) -> (r: u64)
    requires
        q < d.plans@.len() && is_write(*d, q as int, at_den(w)),
    ensures
        r == written_buffer(*d, q as int, at_den(w)),
{
    event_x(d, q, (w.0, w.1)).writes[w.2].write_units[w.3].buffer.0
}

/// The allocation of buffer `b`, which the plan's frame has.
pub(crate) fn alloc_of(f: &FrameData, b: u64) -> (r: u64)
    requires
        b < f.buffers@.len(),
    ensures
        r == f.buffers@[b as int].alloc,
{
    let n = f.buffers.len();
    assert(b < n);
    f.buffers[b as usize].alloc
}

/// `all_writes`, listed.
pub(crate) fn writes_of(d: &DeploymentData, q: usize, steps: &mut u64) -> (r: Option<
    Vec<(usize, usize, usize, usize)>,
>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Some(l) ==> all_writes(*d, q as int, l@),
{
    let l = list_plan(d, q, true, steps)?;
    let p = &d.plans[q];
    let mut n: usize = 0;
    proof {
        reveal(units_listed);
    }
    while n < l.len()
        invariant
            q < d.plans@.len() && *p == d.plans@[q as int] && n <= l@.len(),
            forall|x: int|
                0 <= x < l@.len() ==> cell_there(*d, q as int, true, at_den(#[trigger] l@[x])),
            forall|x: int|
                0 <= x < n ==> written_buffer(*d, q as int, at_den(#[trigger] l@[x]))
                    < p.frame.buffers@.len(),
        decreases l@.len() - n,
    {
        let w = l[n];
        assert(cell_there(*d, q as int, true, at_den(l@[n as int])));
        if buffer_of(d, q, w) >= p.frame.buffers.len() as u64 {
            return None;
        }
        n += 1;
    }
    proof {
        assert(all_writes(*d, q as int, l@)) by {
            reveal(all_writes);
            assert forall|w: (int, int, int, int)| #[trigger]
                is_write(*d, q as int, w) implies exists|n: int|
                0 <= n < l@.len() && at_den(#[trigger] l@[n]) == w by {
                assert(cell_there(*d, q as int, true, w));
            }
            assert forall|n: int| 0 <= n < l@.len() implies is_write(
                *d,
                q as int,
                at_den(#[trigger] l@[n]),
            ) by {
                assert(cell_there(*d, q as int, true, at_den(l@[n])));
            }
        }
    }
    Some(l)
}

/// Where on the whole list of its writes a write of the plan stands.
pub(crate) proof fn lemma_write_on_list(
    d: DeploymentData,
    q: int,
    l: Seq<(usize, usize, usize, usize)>,
    w: (int, int, int, int),
) -> (i: int)
    requires
        all_writes(d, q, l) && is_write(d, q, w),
    ensures
        0 <= i < l.len() && at_den(l[i]) == w,
{
    reveal(all_writes);
    choose|i: int| 0 <= i < l.len() && at_den(#[trigger] l[i]) == w
}

/// Where on the whole list of its reads a read of the plan stands.
proof fn lemma_read_on_list(
    d: DeploymentData,
    q: int,
    l: Seq<(usize, usize, usize, usize)>,
    at: (int, int, int, int),
) -> (i: int)
    requires
        units_listed(d, q, false, l, d.plans@[q].units@.len() as int, 0) && is_read(d, q, at),
    ensures
        0 <= i < l.len() && at_den(l[i]) == at,
{
    reveal(units_listed);
    assert(cell_there(d, q, false, at));
    choose|i: int| 0 <= i < l.len() && at_den(#[trigger] l[i]) == at
}

// ---------------------------------------------------------------- Terms
/// The two coordinates of a sum of two, the greater coefficient first: a guess, which the terms are
/// then held against.
fn two_dims(l: &LinearData) -> (r: Option<((i64, u64), (i64, u64))>) {
    if l.terms.len() != 2 {
        return None;
    }
    let (a, b) = match (&l.terms[0].1, &l.terms[1].1) {
        (VarData::Dim(a), VarData::Dim(b)) => ((l.terms[0].0, *a), (l.terms[1].0, *b)),
        _ => return None,
    };
    if a.0 >= b.0 {
        Some((a, b))
    } else {
        Some((b, a))
    }
}

/// The coefficient of coordinate `k` in the first term that has it: a guess, as above.
fn coef_of(l: &LinearData, k: usize) -> (r: Option<i64>) {
    let mut i: usize = 0;
    while i < l.terms.len()
        decreases l.terms@.len() - i,
    {
        if let VarData::Dim(x) = &l.terms[i].1 {
            if *x == k as u64 {
                return Some(l.terms[i].0);
            }
        }
        i += 1;
    }
    None
}

/// Where the term has a value, that value without `a.1 * coordinate a.0` and `b.1 * coordinate b.0`
/// lies in `s`, at every point in range.
#[verifier::opaque]
spec fn splits(
    f: FrameData,
    ds: Seq<Ivl>,
    l: Linear,
    a: (int, int),
    b: (int, int),
    s: Ivl,
) -> bool {
    forall|args: Args, pt: Point| #[trigger]
        in_ranges(args, pt, f.params@, ds) && 0 <= a.0 < pt.len() && 0 <= b.0 < pt.len() ==> (
        eval_linear(args, pt, l) matches Some(v) ==> s.0 <= v - a.1 * pt[a.0] - b.1 * pt[b.0]
            <= s.1)
}

/// `g + h` is no more than `k.0 * coordinate p + k.1 * coordinate i + c`, wherever no coordinate is
/// negative.
#[verifier::opaque]
spec fn sum_under(g: Linear, h: Linear, k: (int, int), p: int, i: int, c: int) -> bool {
    forall|args: Args, pt: Point|
        #![trigger eval_linear(args, pt, g), eval_linear(args, pt, h)]
        0 <= p < pt.len() && 0 <= i < pt.len() && (forall|k: int|
            0 <= k < pt.len() ==> 0 <= #[trigger] pt[k]) ==> (eval_linear(args, pt, g) matches Some(
            a,
        ) ==> (eval_linear(args, pt, h) matches Some(b) ==> a + b <= k.0 * pt[p] + k.1 * pt[i] + c))
}

// ---------------------------------------------------------------- What a read goes by
/// A guard that holds a table's word beside a request's place, alone or together with a guard
/// without a word that splits the place into page and row.
ghost struct Bound {
    g: int,
    h: Option<int>,
}

/// The guards `o` of the view hold the word of the table `t` for the table row `d.0` against the
/// place, `places * coordinate d.1 + coordinate d.2`: with the sign -1 the word is no more than the
/// place, with 1 it is more.
#[verifier::opaque]
spec fn bound_form(
    v: View,
    t: TableAt,
    sign: int,
    places: int,
    d: (int, int, int),
    o: Bound,
) -> bool {
    let g = v.guards[o.g];
    let h = match o.h {
        Some(h) => v.guards[h].linear,
        None => lin_c(0),
    };
    &&& 0 <= o.g < v.guards.len() && g.words.len() == 1 && g.words[0].0 == sign
        && g.words[0].1.buffer == BufferId(t.buf as nat) && g.words[0].1.kind
        == WordKindData::I32.den()
    &&& index_is(g.words[0].1.index, t.at as int, (d.0, 1), (d.1, 0))
    &&& o.h matches Some(h) ==> 0 <= h < v.guards.len() && v.guards[h].words.len() == 0
    &&& sum_under(
        g.linear,
        h,
        (-sign * places, -sign),
        d.1,
        d.2,
        if sign == 1 {
            -1
        } else {
            0
        },
    )
}

/// What the check found of a read: the coordinates of the table row, of the entry in it and of the
/// row in the page, the guards that bound it, and the ranges.
ghost struct ReadFound {
    d: (int, int, int),
    first: Bound,
    end: Bound,
    ds: Seq<Ivl>,
    s: Ivl,
}

/// The parts of a read that say `reads_from`, each by itself.
#[verifier::opaque]
spec fn read_form(
    f: FrameData,
    v: View,
    w: CachedPositionShape,
    t: FirstTable,
    o: ReadFound,
) -> bool {
    let (c, d) = (v.cells[0], o.d);
    let y = c.offset.words[0].1;
    &&& v.bounds.len() == v.rank == o.ds.len() && box_in(f, v.bounds, o.ds) && 0 <= d.0 < v.rank
        && 0 <= d.1 < v.rank && 0 <= d.2 < v.rank && o.ds[d.0].1 < t.rows && o.ds[d.2].1 < w.places
    &&& v.cells.len() == 1 && c.offset.words.len() == 1 && c.offset.words[0].0 == w.page && y.buffer
        == BufferId(t.pages.0 as nat) && y.kind == WordKindData::I32.den()
    &&& index_is(y.index, 0, (d.0, t.width as int), (d.1, 1))
    &&& splits(f, o.ds, c.offset.linear, (d.2, w.row as int), (d.2, 0), o.s) && w.lo <= o.s.0
        && o.s.1 + c.dtype.width <= w.lo + w.row
    &&& bound_form(v, t.at, -1, w.places as int, d, o.first) && bound_form(
        v,
        t.ends,
        1,
        w.places as int,
        d,
        o.end,
    )
}

/// The tables by which the read `v` of rows of the shape `w` goes, where `d` are the coordinates of
/// the table row, of the entry and of the row in the page.
fn first_at(
    f: &FrameData,
    v: &ViewData,
    w: &CachedPositionShape,
    ds: &Vec<Ivl>,
    width: i64,
    d: (usize, usize, usize),
) -> (x: Option<FirstTable>)
    requires
        v.cells@.len() == 1 && v.bounds@.len() == v.rank == ds@.len() && box_in(
            *f,
            linears_den(v.bounds@),
            ds@,
        ),
        d.0 < ds@.len() && d.1 < ds@.len() && d.2 < ds@.len() && ds@[d.0 as int].1 < i64::MAX
            && ds@[d.2 as int].1 < w.places && v.cells@[0].offset.words@.len() == 1
            && v.cells@[0].offset.words@[0].0 == w.page,
        v.cells@[0].offset.words@[0].1.den().kind == WordKindData::I32.den() && index_is(
            v.cells@[0].offset.words@[0].1.index.den(),
            0,
            (d.0 as int, width as int),
            (d.1 as int, 1),
        ),
    ensures
        x matches Some(t) ==> reads_from(*f, v.den(), v.cells@[0].buffer, *w, t),
{
    let c = &v.cells[0];
    let y = &c.offset.words[0].1;
    let s = split_range(f, ds, &c.offset.linear, (d.2, w.row), (d.2, 0))?;
    if w.places <= 0 || w.lo > s.0 || s.1 as i128 + c.width as i128 > w.lo as i128 + w.row as i128 {
        return None;
    }
    let (at, first) = find_bound(v, -1, w.places, d)?;
    let (ends, end) = find_bound(v, 1, w.places, d)?;
    let t = FirstTable {
        at,
        rows: ds[d.0].1 + 1,
        pages: BufferIx(y.buffer.0),
        width,
        ends,
        stored: ends,
    };
    proof {
        let u = v.den();
        let o = ReadFound {
            d: (d.0 as int, d.1 as int, d.2 as int),
            first: first@,
            end: end@,
            ds: ds@,
            s,
        };
        assert(u.cells.len() == 1 && u.cells[0] == c.den() && u.bounds == linears_den(v.bounds@)
            && u.rank == v.rank && u.bounds.len() == u.rank) by {
            reveal(ViewData::den);
        }
        assert(c.den().offset.words[0] == (
            c.offset.words@[0].0 as int,
            c.offset.words@[0].1.den(),
        ));
        assert(read_form(*f, u, *w, t, o)) by {
            reveal(read_form);
        }
        lemma_read_form(*f, u, *w, t, o, c.buffer);
    }
    Some(t)
}

/// The tables by which the read `v` of rows of the shape `w` goes, where `r` and `q` are the
/// coordinates of the table row and the entry, `width` the page table's and `ds` the ranges of the
/// coordinates.
fn first_by_shape(
    f: &FrameData,
    v: &ViewData,
    w: &CachedPositionShape,
    ds: &Vec<Ivl>,
    width: i64,
    r: usize,
    q: usize,
) -> (x: Option<FirstTable>)
    requires
        v.cells@.len() == 1 && v.bounds@.len() == v.rank == ds@.len() && r < ds@.len() && q
            < ds@.len() && box_in(*f, linears_den(v.bounds@), ds@),
        v.cells@[0].offset.words@.len() == 1 && v.cells@[0].offset.words@[0].1.den().kind
            == WordKindData::I32.den() && index_is(
            v.cells@[0].offset.words@[0].1.index.den(),
            0,
            (r as int, width as int),
            (q as int, 1),
        ),
    ensures
        x matches Some(t) ==> reads_from(*f, v.den(), v.cells@[0].buffer, *w, t),
{
    let c = &v.cells[0];
    if c.offset.words[0].0 != w.page || ds[r].1 == i64::MAX {
        return None;
    }
    let mut i: usize = 0;
    while i < ds.len()
        invariant
            v.cells@.len() == 1 && *c == v.cells@[0] && v.bounds@.len() == v.rank == ds@.len() && r
                < ds@.len() && ds@[r as int].1 < i64::MAX && q < ds@.len() && box_in(
                *f,
                linears_den(v.bounds@),
                ds@,
            ),
            c.offset.words@.len() == 1 && c.offset.words@[0].0 == w.page
                && c.offset.words@[0].1.den().kind == WordKindData::I32.den() && index_is(
                c.offset.words@[0].1.index.den(),
                0,
                (r as int, width as int),
                (q as int, 1),
            ),
        decreases ds@.len() - i,
    {
        if i != r && i != q && ds[i].1 < w.places && coef_of(&c.offset.linear, i) == Some(w.row) {
            if let Some(t) = first_at(f, v, w, ds, width, (r, q, i)) {
                return Some(t);
            }
        }
        i += 1;
    }
    None
}

/// The table of first rows by which the read `v` of rows of one of the shapes `ws` goes, with the
/// shape's place on the list; or none. The rows are found by a page table, and a guard's word, the
/// first row of the same table row, is no more than the place.
fn first_of_read(f: &FrameData, v: &ViewData, ws: &Vec<CachedPositionShape>) -> (r: Option<
    (FirstTable, usize),
>)
    requires
        v.cells@.len() == 1,
    ensures
        r matches Some((t, x)) ==> x < ws@.len() && reads_from(
            *f,
            v.den(),
            v.cells@[0].buffer,
            ws@[x as int],
            t,
        ),
{
    if v.bounds.len() as u64 != v.rank || v.bounds.len() > 64 {
        return None;
    }
    let c = &v.cells[0];
    if c.offset.words.len() != 1 || !kind_eq(&c.offset.words[0].1.kind, &WordKindData::I32) {
        return None;
    }
    let y = &c.offset.words[0].1;
    let ds = find_box_ranges(f, &v.bounds)?;
    // The page table's width is the greater coefficient of its index.
    let ((width, s), (_, q)) = two_dims(&y.index)?;
    if ds.len() != v.bounds.len() || s >= ds.len() as u64 || q >= ds.len() as u64 {
        return None;
    }
    let (s, q) = (s as usize, q as usize);
    if !check_index_is(&y.index, 0, (s, width), (q, 1)) {
        return None;
    }
    let mut x: usize = 0;
    while x < ws.len()
        invariant
            v.cells@.len() == 1 && *c == v.cells@[0] && v.bounds@.len() == v.rank == ds@.len() && s
                < ds@.len() && q < ds@.len() && box_in(*f, linears_den(v.bounds@), ds@),
            c.offset.words@.len() == 1 && c.offset.words@[0].1.den().kind == WordKindData::I32.den()
                && index_is(
                c.offset.words@[0].1.index.den(),
                0,
                (s as int, width as int),
                (q as int, 1),
            ),
        decreases ws@.len() - x,
    {
        if let Some(t) = first_by_shape(f, v, &ws[x], &ds, width, s, q) {
            return Some((t, x));
        }
        x += 1;
    }
    None
}

// ---------------------------------------------------------------- Its launches, and who fills the
// table
/// The argument is a pointer to the byte that word 0 of the i32 table `t` starts at.
// verus-lint: allow(no-new-open-spec): one argument of a launch
pub open spec fn points_at(a: ArgData, t: TableAt) -> bool {
    a matches ArgData::Ptr { buffer, offset } && buffer.0 == t.buf && offset.words@.len() == 0
        && offset.linear.terms@.len() == 0 && offset.linear.stride_terms@.len() == 0
        && offset.linear.constant == 4 * t.at
}

/// `takes_table`, decided.
fn takes_table_x(l: &LaunchData, t: &TableAt) -> (r: bool)
    ensures
        r == takes_table(*l, *t),
{
    proof {
        reveal(takes_table);
    }
    let mut x: usize = 0;
    let want = t.at as i128 * 4;
    while x < l.args.len()
        invariant
            x <= l.args@.len() && want == 4 * t.at && forall|i: int|
                0 <= i < x ==> !points_at(#[trigger] l.args@[i], *t),
        decreases l.args@.len() - x,
    {
        if let ArgData::Ptr { buffer, offset } = &l.args[x] {
            if buffer.0 == t.buf && offset.words.len() == 0 && offset.linear.terms.len() == 0
                && offset.linear.stride_terms.len() == 0 && offset.linear.constant as i128 == want {
                assert(points_at(l.args@[x as int], *t));
                proof {
                    reveal(takes_table);
                }
                return true;
            }
        }
        x += 1;
    }
    false
}

/// The list's entry of an allocation speaks for each write there.
pub(crate) proof fn lemma_entry(
    d: DeploymentData,
    ws: Seq<Written>,
    k: int,
    p: int,
    w: (int, int, int, int),
)
    requires
        all_noted(d, ws) && list_right(ws) && 0 <= k < ws.len() && proposal_writes(
            d,
            p,
            w,
            ws[k].home.alloc,
        ),
    ensures
        has_write(
            ws[k],
            d.plans@[p].frame,
            event_at(d, p, (w.0, w.1)).writes@[w.2],
            written_buffer(d, p, w),
        ),
{
    assert(noted(d, ws, p, w)) by {
        reveal(all_noted);
    }
    reveal(noted);
    reveal(list_right);
}

/// What the list says of an allocation: without a word, and with a write of the plan's own in
/// front, nothing there outlives a record; and shapes that it has are all that proposing plans
/// store there.
proof fn lemma_list_says(d: DeploymentData, ws: Seq<Written>, k: int, q: int, at: (int, int))
    requires
        all_noted(d, ws) && list_right(ws) && 0 <= k < ws.len(),
    ensures
        !ws[k].words && written_before(d, q, at, ws[k].home.alloc) ==> !outlives(
            d,
            q,
            at,
            ws[k].home.alloc,
        ),
        ws[k].shapes matches Some(xs) ==> writes_keep_shapes(d, ws[k].home, xs@),
{
    let al = ws[k].home.alloc;
    if !ws[k].words && written_before(d, q, at, al) {
        reveal(outlives);
        assert forall|p: int, w: (int, int, int, int)| #[trigger]
            proposal_writes(d, p, w, al) implies !by_words(
            event_at(d, p, (w.0, w.1)).writes@[w.2],
        ) by {
            lemma_entry(d, ws, k, p, w);
            reveal(has_write);
        }
    }
    if let Some(xs) = ws[k].shapes {
        reveal(writes_keep_shapes);
        assert forall|p: int, w: (int, int, int, int)| #[trigger]
            proposal_writes(d, p, w, al) implies {
            let (f, v) = (d.plans@[p].frame, event_at(d, p, (w.0, w.1)).writes@[w.2]);
            let b = written_buffer(d, p, w);
            &&& f.buffers@[b as int] == ws[k].home && v.write_units@.len() == 1
            &&& exists|x: int|
                0 <= x < xs@.len() && stores_named_positions(
                    f,
                    view_by(v, v.write_units@),
                    BufferIx(b),
                    #[trigger] xs@[x],
                )
        } by {
            lemma_entry(d, ws, k, p, w);
            reveal(has_write);
        }
        assert forall|x: int, y: int| 0 <= x < xs@.len() && 0 <= y < xs@.len() implies shapes_agree(
            #[trigger] xs@[x],
            #[trigger] xs@[y],
        ) by {
            reveal(list_right);
            reveal(all_agree);
        }
    }
}

/// Where no entry is of an allocation, no proposing plan writes there.
proof fn lemma_no_entry(d: DeploymentData, ws: Seq<Written>, q: int, at: (int, int), al: u64)
    requires
        all_noted(d, ws) && forall|k: int|
            0 <= k < ws.len() ==> (#[trigger] ws[k]).home.alloc != al,
    ensures
        !outlives(d, q, at, al),
{
    reveal(outlives);
    assert forall|p: int, w: (int, int, int, int)| !#[trigger] proposal_writes(d, p, w, al) by {
        if proposal_writes(d, p, w, al) {
            assert(noted(d, ws, p, w)) by {
                reveal(all_noted);
            }
            reveal(noted);
        }
    }
}

/// What is asked of a read goes on to hold when the list of tables grows, and when a page is set
/// aside.
proof fn lemma_more_tables(
    d: DeploymentData,
    q: int,
    at: (int, int, int, int),
    a: (Seq<FirstTable>, int),
    b: (Seq<FirstTable>, int),
)
    requires
        read_cell_ok(d, q, at, a.0, a.1) && a.0.is_prefix_of(b.0) && (a.1 == b.1 || a.1 == 0) && b.1
            >= 0,
    ensures
        read_cell_ok(d, q, at, b.0, b.1),
{
    reveal(read_cell_ok);
    let (f, e) = (d.plans@[q].frame, event_at(d, q, (at.0, at.1)));
    let c = e.reads@[at.2].cells@[at.3].buffer.0;
    if outlives(d, q, (at.0, at.1), f.buffers@[c as int].alloc) && !arrives_on_host(d, q, c) {
        let v = e.reads@[at.2];
        if v.cells@.len() == 1 && exists|n: int, ws: Seq<CachedPositionShape>, x: int| #[trigger]
            read_by_first(d, q, at, (a.0, ws), n, x) {
            let (n, ws, x) = choose|n: int, ws: Seq<CachedPositionShape>, x: int| #[trigger]
                read_by_first(d, q, at, (a.0, ws), n, x);
            assert(read_by_first(d, q, at, (b.0, ws), n, x)) by {
                reveal(read_by_first);
                assert(b.0[n] == a.0[n]);
            }
        } else {
            let ws = choose|ws: Seq<CachedPositionShape>| #[trigger]
                read_set_aside(d, q, at, ws, a.1);
            if a.1 == 0 {
                lemma_none_aside(d, q, at, ws, b.1);
            }
            assert(read_set_aside(d, q, at, ws, b.1));
        }
    }
}

/// Whether no proposing plan writes into host memory of the number `al`.
fn no_host_write(d: &DeploymentData, al: u64) -> (r: bool)
    ensures
        r ==> forall|p: int, w: (int, int, int, int)|
            !(#[trigger] proposal_writes(*d, p, w, al) && on_host(*d, p, written_buffer(*d, p, w))),
{
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            p <= d.plans@.len(),
            forall|q: int, w: (int, int, int, int)|
                q < p ==> !(#[trigger] proposal_writes(*d, q, w, al) && on_host(
                    *d,
                    q,
                    written_buffer(*d, q, w),
                )),
        decreases d.plans@.len() - p,
    {
        if proposes_x(d, p, &mut 0) {
            let Some(l) = writes_of(d, p, &mut 0) else { return false };
            let mut n: usize = 0;
            while n < l.len()
                invariant
                    p < d.plans@.len() && n <= l@.len() && all_writes(*d, p as int, l@),
                    forall|i: int|
                        0 <= i < n && d.plans@[p as int].frame.buffers@[written_buffer(
                            *d,
                            p as int,
                            at_den(#[trigger] l@[i]),
                        ) as int].alloc == al ==> !on_host(
                            *d,
                            p as int,
                            written_buffer(*d, p as int, at_den(l@[i])),
                        ),
                decreases l@.len() - n,
            {
                assert(is_write(*d, p as int, at_den(l@[n as int])) && written_buffer(
                    *d,
                    p as int,
                    at_den(l@[n as int]),
                ) < d.plans@[p as int].frame.buffers@.len()) by {
                    reveal(all_writes);
                }
                let b = buffer_of(d, p, l[n]);
                if alloc_of(&d.plans[p].frame, b) == al && check_on_host(d, p, b) {
                    return false;
                }
                n += 1;
            }
            proof {
                assert forall|w: (int, int, int, int)|
                    !(#[trigger] proposal_writes(*d, p as int, w, al) && on_host(
                        *d,
                        p as int,
                        written_buffer(*d, p as int, w),
                    )) by {
                    if proposal_writes(*d, p as int, w, al) {
                        reveal(all_writes);
                        let i = lemma_write_on_list(*d, p as int, l@, w);
                        assert(!on_host(*d, p as int, written_buffer(*d, p as int, at_den(l@[i]))));
                    }
                }
            }
        }
        p += 1;
    }
    true
}

/// A cell in no page at all lies in as many as one likes: a pass that loads nothing.
proof fn lemma_none_aside(
    d: DeploymentData,
    q: int,
    at: (int, int, int, int),
    ws: Seq<CachedPositionShape>,
    aside: int,
)
    requires
        read_set_aside(d, q, at, ws, 0) && aside >= 0,
    ensures
        read_set_aside(d, q, at, ws, aside),
{
    reveal(read_set_aside);
    reveal(in_set_aside);
    reveal(lies_in);
    reveal(writes_keep_shapes);
    assert(shapes_agree(ws[0], ws[0]));
    vstd::arithmetic::mul::lemma_mul_nonnegative(aside, ws[0].page as int);
    assert(0 * ws[0].page == 0);
}

/// Whether the cell `c` of the view, whose buffer holds rows of the shapes `ws`, lies in the first
/// page at a place that no word says.
fn in_first_page(f: &FrameData, v: &ViewData, c: &CellData, ws: &Vec<CachedPositionShape>) -> (r:
    bool)
    ensures
        r ==> ws@.len() > 0 && in_set_aside(*f, *v, *c, ws@[0], 1),
{
    if ws.is_empty() || c.offset.words.len() != 0 || !check_cell_in_prefix(
        f,
        &v.bounds,
        c,
        ws[0].page as i128,
    ) {
        return false;
    }
    proof {
        reveal(in_set_aside);
        assert(1 * ws@[0].page == ws@[0].page);
    }
    true
}

/// `read_cell_ok`, decided for one cell of a read of plan `q`: it finds nothing of an earlier
/// record, or goes by a table of first rows, which is on the list then, or lies in the first page,
/// which has to be set aside then (`aside`). `l`: the plan's writes.
fn check_read(
    d: &DeploymentData,
    q: usize,
    at: (usize, usize, usize, usize),
    ws: &Vec<Written>,
    l: &Vec<(usize, usize, usize, usize)>,
    fs: &mut Vec<FirstTable>,
    aside: &mut u32,
) -> (ok: bool)
    requires
        *old(aside) <= 1 && q < d.plans@.len() && proposes(*d, q as int) && is_read(
            *d,
            q as int,
            at_den(at),
        ) && all_noted(*d, ws@) && list_right(ws@) && all_writes(*d, q as int, l@),
    ensures
        old(fs)@.is_prefix_of(final(fs)@) && (*final(aside) == *old(aside) || (*old(aside) == 0
            && *final(aside) == 1)),
        ok ==> read_cell_ok(*d, q as int, at_den(at), final(fs)@, *final(aside) as int),
{
    let f = &d.plans[q].frame;
    let e = event_x(d, q, (at.0, at.1));
    let v = &e.reads[at.2];
    let b = v.cells[at.3].buffer.0;
    let ghost (ev, qi) = ((at.0 as int, at.1 as int), q as int);
    assert(*e == event_at(*d, qi, ev) && v.cells@[at.3 as int].buffer == BufferIx(b));
    if b >= f.buffers.len() as u64 {
        return false;
    }
    let home = &f.buffers[b as usize];
    let Some(k) = written_there(ws, home.alloc) else {
        proof {
            lemma_no_entry(*d, ws@, qi, ev, home.alloc);
            reveal(read_cell_ok);
        }
        return true;
    };
    proof {
        lemma_list_says(*d, ws@, k as int, qi, ev);
    }
    if !ws[k].words && written_before_x(d, q, (at.0, at.1), home.alloc, l) {
        proof {
            reveal(read_cell_ok);
        }
        return true;
    }
    if check_on_host(d, q, b) && no_host_write(d, home.alloc) {
        proof {
            assert(arrives_on_host(*d, qi, b)) by {
                reveal(arrives_on_host);
            }
            reveal(read_cell_ok);
        }
        return true;
    }
    let Some(shapes) = &ws[k].shapes else { return false };
    if !buffers_equal(&ws[k].home, home) {
        return false;
    }
    if in_first_page(f, v, &v.cells[at.3], shapes) {
        *aside = 1;
        proof {
            assert(read_set_aside(*d, qi, at_den(at), shapes@, 1)) by {
                reveal(read_set_aside);
            }
            reveal(read_cell_ok);
        }
        return true;
    }
    if v.cells.len() != 1 {
        return false;
    }
    let Some((t, x)) = first_of_read(f, v, shapes) else { return false };
    let same = t.at.buf == t.ends.buf && t.at.at == t.ends.at;
    if same || !launches_take_x(e, &t) || !filled_by_copy_x(d, q, &t.at, at.0, l)
        || !filled_by_copy_x(d, q, &t.ends, at.0, l) {
        return false;
    }
    let Some(stored) = stored_in_front(d, q, (at.0, at.1), home.alloc, &t.ends, l) else {
        return false
    };
    let ghost t0 = t;
    let t = FirstTable { stored, ..t };
    proof {
        lemma_reads_from_same(*f, v.den(), v.cells@[at.3 as int].buffer, shapes@[x as int], t0, t);
        lemma_takes_same(*e, t0, t);
    }
    let n = place_on(fs, t);
    proof {
        assert(read_by_first(*d, qi, at_den(at), (fs@, shapes@), n as int, x as int)) by {
            reveal(read_by_first);
        }
        reveal(read_cell_ok);
    }
    true
}

/// `host_reads`, listed. `None`: a unit names a contract, or a cell a buffer, that there is not.
pub fn host_reads_of(d: &DeploymentData, q: usize, steps: &mut u64) -> (r: Option<Vec<u64>>)
    requires
        q < d.plans@.len() && proposes(*d, q as int),
    ensures
        r matches Some(hs) ==> host_reads(*d, q as int, hs@),
{
    let l = writes_of(d, q, steps)?;
    let rs = list_plan(d, q, false, steps)?;
    let mut hs: Vec<u64> = Vec::new();
    let mut n: usize = 0;
    proof {
        reveal(units_listed);
    }
    while n < rs.len()
        invariant
            q < d.plans@.len() && proposes(*d, q as int) && all_writes(*d, q as int, l@) && n
                <= rs@.len(),
            forall|x: int|
                0 <= x < rs@.len() ==> cell_there(*d, q as int, false, at_den(#[trigger] rs@[x])),
            forall|x: int|
                0 <= x < n ==> host_read_listed(*d, q as int, at_den(#[trigger] rs@[x]), hs@),
        decreases rs@.len() - n,
    {
        let at = rs[n];
        assert(cell_there(*d, q as int, false, at_den(rs@[n as int])));
        let b = event_x(d, q, (at.0, at.1)).reads[at.2].cells[at.3].buffer.0;
        let ghost had = hs@;
        if b >= d.plans[q].frame.buffers.len() as u64 {
            return None;
        }
        if check_on_host(d, q, b) && !written_before_x(
            d,
            q,
            (at.0, at.1),
            alloc_of(&d.plans[q].frame, b),
            &l,
        ) {
            hs.push(b);
        }
        proof {
            assert forall|x: int| 0 <= x < n + 1 implies host_read_listed(
                *d,
                q as int,
                at_den(#[trigger] rs@[x]),
                hs@,
            ) by {
                reveal(host_read_listed);
                if x < n {
                    assert(host_read_listed(*d, q as int, at_den(rs@[x]), had));
                    let c = event_at(
                        *d,
                        q as int,
                        (rs@[x].0 as int, rs@[x].1 as int),
                    ).reads@[rs@[x].2 as int].cells@[rs@[x].3 as int].buffer.0;
                    if had.contains(c) {
                        let k = had.index_of(c);
                        assert(hs@[k] == c);
                    }
                } else if hs@.len() > had.len() {
                    assert(hs@[had.len() as int] == b);
                }
            }
        }
        n += 1;
    }
    proof {
        reveal(host_reads);
        assert forall|at: (int, int, int, int)| #[trigger]
            is_read(*d, q as int, at) implies host_read_listed(*d, q as int, at, hs@) by {
            assert(cell_there(*d, q as int, false, at));
            let x = lemma_read_on_list(*d, q as int, rs@, at);
            assert(host_read_listed(*d, q as int, at_den(rs@[x]), hs@));
        }
    }
    Some(hs)
}

/// Where a read begins and ends does not hang on whose lengths `stored` names.
proof fn lemma_reads_from_same(
    f: FrameData,
    v: View,
    b: BufferIx,
    w: CachedPositionShape,
    a: FirstTable,
    t: FirstTable,
)
    requires
        reads_from(f, v, b, w, a) && t == (FirstTable { stored: t.stored, ..a }),
    ensures
        reads_from(f, v, b, w, t),
{
    reveal(reads_from);
    assert forall|m: Mem, args: Args, pt: Point|
        params_in(args, f.params@) && #[trigger] point_ok(m, args, v, pt) implies exists|
        at: (int, int, int),
    | #[trigger]
        point_from((m, args), v, pt, b, (w, t), at) by {
        let at = choose|at: (int, int, int)| #[trigger] point_from((m, args), v, pt, b, (w, a), at);
        assert(point_from((m, args), v, pt, b, (w, t), at)) by {
            reveal(point_from);
        }
    }
}

/// Nor do the tables that a launch is given.
proof fn lemma_takes_same(e: EventData, a: FirstTable, t: FirstTable)
    requires
        launches_take(e, a) && t == (FirstTable { stored: t.stored, ..a }),
    ensures
        launches_take(e, t),
{
    reveal(launches_take);
}

/// The place of the table on the list, where it is put if it was not there yet.
fn place_on(fs: &mut Vec<FirstTable>, t: FirstTable) -> (n: usize)
    ensures
        old(fs)@.is_prefix_of(final(fs)@) && n < final(fs)@.len() && final(fs)@[n as int] == t,
{
    let mut i: usize = 0;
    while i < fs.len()
        invariant
            i <= fs@.len() && *fs == *old(fs),
        decreases fs@.len() - i,
    {
        let x = &fs[i];
        if x.at.buf == t.at.buf && x.at.at == t.at.at && x.rows == t.rows && x.pages.0 == t.pages.0
            && x.width == t.width && x.ends.buf == t.ends.buf && x.ends.at == t.ends.at
            && x.stored.buf == t.stored.buf && x.stored.at == t.stored.at {
            assert(fs@[i as int] == t);
            return i;
        }
        i += 1;
    }
    fs.push(t);
    fs.len() - 1
}

/// What bounds the reads by which a proposing plan takes rows that earlier records left.
pub struct KeptReads {
    /// The tables of first rows, in the order in which the plan's reads go by them.
    pub first: Vec<FirstTable>,
    /// The pages at the front of the rows' buffer that a kernel loads by a place that no word says:
    /// 0 or 1. The store has to set as many aside.
    pub aside: u32,
}

/// **`names_first_position`, decided**: the tables of first rows of plan `q`, which only proposes,
/// or its first read of an earlier record's rows without one. Where the data names a contract or a
/// buffer that there is not, the refusal may name unit 0, event 0 and read 0, whatever stands
/// there.
pub fn first_positions_of(d: &DeploymentData, q: usize, steps: &mut u64) -> (r: Result<
    KeptReads,
    NoFirstPosition,
>)
    requires
        q < d.plans@.len() && proposes(*d, q as int),
    ensures
        r matches Ok(k) ==> names_first_position(*d, q as int, k.first@, k.aside as int),
{
    let none = NoFirstPosition { unit: 0, event: 0, read: 0 };
    let Some(ws) = written_by_proposals(d, steps) else { return Err(none) };
    let Some(l) = writes_of(d, q, steps) else { return Err(none) };
    let Some(rs) = list_plan(d, q, false, steps) else { return Err(none) };
    let mut fs: Vec<FirstTable> = Vec::new();
    let mut aside: u32 = 0;
    let mut n: usize = 0;
    proof {
        reveal(units_listed);
    }
    while n < rs.len()
        invariant
            q < d.plans@.len() && proposes(*d, q as int) && all_noted(*d, ws@) && list_right(ws@)
                && all_writes(*d, q as int, l@) && n <= rs@.len(),
            forall|x: int|
                0 <= x < rs@.len() ==> cell_there(*d, q as int, false, at_den(#[trigger] rs@[x])),
            aside <= 1 && forall|x: int|
                0 <= x < n ==> read_cell_ok(
                    *d,
                    q as int,
                    at_den(#[trigger] rs@[x]),
                    fs@,
                    aside as int,
                ),
        decreases rs@.len() - n,
    {
        let at = rs[n];
        assert(cell_there(*d, q as int, false, at_den(rs@[n as int])));
        let ghost had = (fs@, aside as int);
        if !check_read(d, q, at, &ws, &l, &mut fs, &mut aside) {
            return Err(NoFirstPosition { unit: at.0, event: at.1, read: at.2 });
        }
        proof {
            assert forall|x: int| 0 <= x < n + 1 implies read_cell_ok(
                *d,
                q as int,
                at_den(#[trigger] rs@[x]),
                fs@,
                aside as int,
            ) by {
                if x < n {
                    lemma_more_tables(*d, q as int, at_den(rs@[x]), had, (fs@, aside as int));
                }
            }
        }
        n += 1;
    }
    proof {
        reveal(names_first_position);
        assert forall|at: (int, int, int, int)| #[trigger]
            is_read(*d, q as int, at) implies read_cell_ok(*d, q as int, at, fs@, aside as int) by {
            assert(cell_there(*d, q as int, false, at));
            let x = lemma_read_on_list(*d, q as int, rs@, at);
            assert(read_cell_ok(*d, q as int, at_den(rs@[x]), fs@, aside as int));
        }
    }
    Ok(KeptReads { first: fs, aside })
}

} // verus!
