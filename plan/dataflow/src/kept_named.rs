//! Stored values in a page pool, across plans: **the name and the page of a point.**
//!
//! `kept_covers` and `kept_reads` say which rows two facts about a paged value speak of. This check
//! says how such a fact names a row's step and where it finds the row. Both the entry fact that
//! reads the value and each exit fact in the same cells name element `pt[1]`'s step by the key
//! (batched request `pt[2]`, position `pt[0]`) (`named_by_cached_position`). The entry fact's cells
//! load one word, entry `width * pt[2] + pt[3]` of a page table, and two guards put the position at
//! row `pt[4]` of page `pt[3]` of the request: `pt[0] == rows * pt[3] + pt[4]` (`found_by_page`).
//! The coordinates are those of `kept_cache_writes`. Where old pages have left, both guards load
//! one word, how many: `pt[0] == rows * (pt[3] + first[pt[2]]) + pt[4]` (`found_at`, by
//! `entry_page`).
//!
//! A value may be kept once in `n` positions. `pt[0]` then counts the cached positions, `rows`
//! those of a page, and the key is the last position that the row stands for, `n * pt[0] + n - 1`
//! (`cached_position_key`). All facts in the same cells have one `n` (`one_key`); with `n = 1` the
//! row is the position.
//!
//! Every plan that reads paged values has such an exit fact (`states`): which steps a record
//! computed, the engine reads off its batch, not off its plan.
//!
//! So the engine, which knows a request's steps by position and its pages by the table it staged,
//! reads off a point both the step and the page that the fact speaks of (`cached_position_key`,
//! `lemma_point_lies`). `kept_stated` does not compare how two facts name their steps, because a
//! block-diffusion round reads as the row before what the last one left as its own; that never
//! happens to a paged value, whose key is a position.
//!
//! It is a limit of the proof, not of plans: a refused form is a reason to widen the check.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
#![allow(
    clippy::vec_init_then_push,
    reason = "Verus reads a push, not the vec macro"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use crate::entry_page::{find_released_page_counts, place_guard_data, ReleasedPageCounts};
#[cfg(verus_keep_ghost)]
use crate::entry_page::{
    first_page, released_count_word, lemma_guards_say, lemma_place_guard, lies_at, place_guard,
    PlaceDims,
};
use crate::kept_covers::*;
use crate::kept_reads::check_reads_box;
#[cfg(verus_keep_ghost)]
use crate::kept_reads::{lemma_reads_box, old_guard, reads_box, reads_from, ReadGuard};
use crate::kept_stated::same_cells_x;
#[cfg(verus_keep_ghost)]
use crate::kept_stated::{same_cells, states};
#[cfg(verus_keep_ghost)]
use crate::kv_terms::*;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::closing_place;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::each_part::all_answered;
use coral_plan_ir::each_part::{CheckExecutor, PerPartCheck};
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
use coral_plan_ir::terms::{affine_eq, kind_eq};
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;
use coral_spec::model::value::WordKindData;

verus! {

/// Refused: an entry fact of a paged value does not find its rows by batched request and page
/// (`values` = the entry fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_PAGE_FORM: &'static str =
    "an entry fact of a paged value does not find a row by its request's table row and its page";

/// Refused: a fact of a paged value names the step by another key than batched request and
/// position, or an exit fact by the positions of other rows than the entry fact (`values` = the
/// entry fact's index, and for an exit fact its plan and index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_POSITION_KEY: &'static str =
    "a fact about a paged value does not name its step by the batched request and the position";

/// Refused: a plan that reads paged values has no exit fact in the cells of a paged value that an
/// entry fact reads (`values` = the entry fact's index, the plan).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_PAGED_LEFT: &'static str =
    "a plan that reads paged values does not state at its exit one that an entry fact reads";

// ---------------------------------------------------------------- The statement
/// The page table that a fact's cells load their page from.
#[derive(Clone, Copy)]
pub struct PageKey {
    /// The table's buffer.
    pub table: u64,
    /// The entries of one of its rows.
    pub width: i64,
    /// The kind of its words.
    pub kind: WordKindData,
    /// The rows of a page.
    pub rows: i64,
}

/// Coordinate `x`.
pub closed spec fn coordinate(x: nat) -> Affine {
    Affine {
        linear: Linear {
            constant: 0,
            terms: seq![(1int, Var::Dim(DimId(x)))],
            stride_terms: seq![],
        },
        words: seq![],
    }
}

/// **The position that names cached position `pt[0]`**, where one row stands for `n` positions:
/// `n * pt[0] + n - 1`.
pub closed spec fn cached_position_key(n: int) -> Affine {
    Affine {
        linear: Linear {
            constant: n - 1,
            terms: seq![(n, Var::Dim(DimId(0)))],
            stride_terms: seq![],
        },
        words: seq![],
    }
}

/// The word that is the page: entry `width * pt[2] + pt[3]` of the table.
// verus-lint: allow(no-new-open-spec): one word, which the engine compares with its own table's
pub open spec fn page_word(k: PageKey) -> Word {
    Word {
        buffer: BufferId(k.table as nat),
        index: Linear {
            constant: 0,
            terms: seq![(k.width as int, Var::Dim(DimId(2))), (1int, Var::Dim(DimId(3)))],
            stride_terms: seq![],
        },
        kind: k.kind.den(),
    }
}

/// The coordinates of a fact about a paged value.
// verus-lint: allow(no-new-open-spec): four numbers
pub open spec fn page_dims() -> PlaceDims {
    PlaceDims { pos: 0, row: 2, entry: 3, cell: 4 }
}

/// `sign * (pt[0] - rows * (pt[3] + first[pt[2]]) - pt[4])`.
pub closed spec fn page_guard_at(k: PageKey, f: Option<ReleasedPageCounts>, sign: int) -> Affine {
    place_guard(f, k.rows as int, page_dims(), sign)
}

/// Every cell loads one word, the page.
#[verifier::opaque]
pub open spec fn cells_load(cs: Seq<Cell>, k: PageKey) -> bool {
    forall|c: int|
        0 <= c < cs.len() ==> (#[trigger] cs[c]).offset.words.len() == 1 && cs[c].offset.words[0].1
            == page_word(k)
}

/// Each guard that loads a word is a page guard or counts down from its words by the cached
/// position.
#[verifier::opaque]
pub open spec fn counts_position(
    gs: Seq<Affine>,
    k: PageKey,
    f: Option<ReleasedPageCounts>,
) -> bool {
    forall|i: int|
        0 <= i < gs.len() && (#[trigger] gs[i]).words.len() > 0 ==> gs[i] == page_guard_at(k, f, 1)
            || gs[i] == page_guard_at(k, f, -1) || counts_down(gs[i])
}

/// Its one term is coordinate 0, less the positions of a row.
// verus-lint: allow(no-new-open-spec): one term
pub open spec fn counts_down(a: Affine) -> bool {
    a.linear.terms.len() == 1 && a.linear.terms[0].0 < 0 && a.linear.terms[0].1 == Var::Dim(
        DimId(0),
    )
}

/// **Fact `a` finds cached position `pt[0]` of batched request `pt[2]` at row `pt[4]` of the page
/// that entry `pt[3]` of the row's table names**, which is the request's page
/// `pt[3] + first[pt[2]]`, and its element by the point's coordinates.
// verus-lint: allow(no-new-open-spec): the engine unfolds it through found_by_page
pub open spec fn found_at(a: MemAssert, k: PageKey, f: Option<ReleasedPageCounts>) -> bool {
    a matches MemAssert::Stores { view, target } && {
        &&& view.rank == 5 && view.bounds.len() == 5 && k.rows > 0
        &&& view.bounds[4] == Linear {
            constant: k.rows as int,
            terms: seq![],
            stride_terms: seq![],
        }
        &&& view.guards.contains(page_guard_at(k, f, 1)) && view.guards.contains(
            page_guard_at(k, f, -1),
        )
        &&& cells_load(view.cells, k) && target.element.words.len() == 0 && reads_box(
            target.element.linear,
            2,
            view.bounds,
        )
        &&& view.bounds[2].terms.len() > 0 && counts_position(view.guards, k, f)
    }
}

/// Fact `a` finds its rows by the page table that `k` names, wherever its requests' lists of pages
/// begin.
#[verifier::opaque]
pub open spec fn found_by_page(a: MemAssert, k: PageKey) -> bool {
    exists|f: Option<ReleasedPageCounts>| #[trigger] found_at(a, k, f)
}

/// Fact `a` names the step of its point by the key (batched request `pt[2]`, the last of the `n`
/// positions that cached position `pt[0]` stands for).
#[verifier::opaque]
pub open spec fn named_by_cached_position(a: MemAssert, n: int) -> bool {
    0 < n && (a matches MemAssert::Stores { target, .. } && target.group == coordinate(2)
        && target.index == cached_position_key(n))
}

/// **`a` and every exit fact in the same cells name a row by the last of its `n` positions.** So no
/// plan leaves a row under the positions of another cadence than the one that reads it.
#[verifier::opaque]
pub open spec fn one_key(d: DeploymentData, a: AssertData, n: int) -> bool {
    &&& named_by_cached_position(a.den(), n)
    &&& forall|p: int, y: int|
        #![trigger d.plans@[p].exit@[y]]
        0 <= p < d.plans@.len() && 0 <= y < d.plans@[p].exit@.len() && same_cells(
            a.den(),
            d.plans@[p].exit@[y].den(),
        ) ==> named_by_cached_position(d.plans@[p].exit@[y].den(), n)
}

/// Some entry fact of plan `p` is about a paged value. (A plan that loads the weights has none.)
#[verifier::opaque]
pub open spec fn reads_pages(d: DeploymentData, p: int) -> bool {
    exists|x: int| 0 <= x < d.plans@[p].entry@.len() && paged(#[trigger] d.plans@[p].entry@[x])
}

/// Entry fact `x` of plan `q`, if it is about a paged value, finds its rows by page and names each
/// by the last position that it stands for, wherever the request's list of pages begins. Every plan
/// that reads paged values states that one at its exit, and every exit fact in the same cells names
/// the rows by the same positions.
#[verifier::opaque]
pub open spec fn entry_placed(d: DeploymentData, q: int, x: int) -> bool {
    let a = d.plans@[q].entry@[x];
    paged(a) ==> {
        &&& exists|k: PageKey, f: Option<ReleasedPageCounts>| #[trigger] found_at(a.den(), k, f)
        &&& exists|n: int| #[trigger] one_key(d, a, n)
        &&& forall|p: int|
            0 <= p < d.plans@.len() && reads_pages(d, p) ==> #[trigger] states(d, p, a)
    }
}

/// **Every entry fact about a paged value names a row by its batched request and its position, and
/// finds it by an entry of its table; every exit fact in the same cells names it alike**
/// (`entry_placed`).
#[verifier::opaque]
pub open spec fn kept_placed(d: DeploymentData) -> bool {
    forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() ==> #[trigger] entry_placed(
            d,
            q,
            x,
        )
}

// ---------------------------------------------------------------- What it gives
/// Coordinate `x` of a point.
pub(crate) proof fn lemma_coordinate(m: Mem, args: Args, pt: Point, x: nat)
    requires
        x < pt.len(),
    ensures
        eval_affine(m, args, pt, coordinate(x)) == Some(pt[x as int]),
{
    lemma_lin1(args, pt, 0, (1, x));
    lemma_aff_w0(m, args, pt, coordinate(x).linear);
}

/// The key's value: the last position that cached position `pt[0]` stands for.
pub(crate) proof fn lemma_cached_position_key(m: Mem, args: Args, pt: Point, n: int)
    requires
        0 < pt.len(),
    ensures
        eval_affine(m, args, pt, cached_position_key(n)) == Some(closing_place(n, pt[0])),
{
    lemma_lin1(args, pt, n - 1, (n, 0));
    lemma_aff_w0(m, args, pt, cached_position_key(n).linear);
}

/// The key's number is one less than the positions of a row.
pub(crate) proof fn lemma_cached_position_key_constant(n: int)
    ensures
        cached_position_key(n).linear.constant == n - 1,
{
}

/// A fact names its rows by one number of positions.
pub proof fn lemma_one_places(a: MemAssert, n: int, k: int)
    requires
        named_by_cached_position(a, n) && named_by_cached_position(a, k),
    ensures
        n == k,
{
    reveal(named_by_cached_position);
    lemma_cached_position_key_constant(n);
    lemma_cached_position_key_constant(k);
}

/// A page guard has three terms, and one word where a table of `first` is named, none otherwise.
pub proof fn lemma_page_guard_words(k: PageKey, f: Option<ReleasedPageCounts>, sign: int)
    ensures
        page_guard_at(k, f, sign).words.len() == (if f is Some {
            1nat
        } else {
            0nat
        }),
        page_guard_at(k, f, sign).linear.terms.len() == 3,
{
}

/// The one word of a page guard that counts from a table of first pages.
pub proof fn lemma_page_guard_first(k: PageKey, f: ReleasedPageCounts, sign: int)
    ensures
        page_guard_at(k, Some(f), sign).words.len() == 1 && page_guard_at(
            k,
            Some(f),
            sign,
        ).words[0].1 == released_count_word(f, 2),
{
}

/// The value of a page guard.
pub(crate) proof fn lemma_page_guard_at(
    m: Mem,
    args: Args,
    pt: Point,
    k: PageKey,
    f: Option<ReleasedPageCounts>,
    sign: int,
)
    requires
        pt.len() == 5,
    ensures
        eval_affine(m, args, pt, page_guard_at(k, f, sign)) == match first_page(m, args, f, pt[2]) {
            Some(y) => Some(sign * pt[0] - (sign * k.rows) * (pt[3] + y) - sign * pt[4]),
            None => None::<int>,
        },
{
    lemma_place_guard(m, args, pt, f, k.rows as int, page_dims(), sign);
}

/// **Where a point's row lies**: at the entry of its position's page less the pages that have left,
/// in the position's place there.
pub proof fn lemma_point_lies(
    a: MemAssert,
    k: PageKey,
    f: Option<ReleasedPageCounts>,
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        found_at(a, k, f),
        a matches MemAssert::Stores { view, .. } && point_ok(m, args, view, pt),
    ensures
        pt.len() == 5 && k.rows > 0,
        0 <= pt[0] && 0 <= pt[2] && 0 <= pt[3] && 0 <= pt[4] < k.rows,
        first_page(m, args, f, pt[2]) matches Some(y) && lies_at(
            k.rows as int,
            y,
            pt[0],
            pt[3],
            pt[4],
        ) && pt[3] == pt[0] / (k.rows as int) - y && pt[4] == pt[0] % (k.rows as int),
        a matches MemAssert::Stores { target, .. } && eval_affine(
            m,
            args,
            pt,
            target.element,
        ) is Some,
{
    if let MemAssert::Stores { view, target } = a {
        lemma_reads_box(
            target.element.linear,
            2,
            view.bounds,
            args,
            pt,
            target.element.linear.terms.len(),
        );
        assert(target.element.words =~= seq![]);
        lemma_aff_w0(m, args, pt, target.element.linear);
        lemma_lin0(args, pt, k.rows as int);
        assert(eval_linear(args, pt, view.bounds[4]) == Some(k.rows as int));
        assert(eval_linear(args, pt, view.bounds[0]) is Some && eval_linear(
            args,
            pt,
            view.bounds[2],
        ) is Some && eval_linear(args, pt, view.bounds[3]) is Some);
        let (up, down) = (page_guard_at(k, f, 1), page_guard_at(k, f, -1));
        let i = choose|i: int| 0 <= i < view.guards.len() && view.guards[i] == up;
        let j = choose|j: int| 0 <= j < view.guards.len() && view.guards[j] == down;
        assert(eval_affine(m, args, pt, view.guards[i]) matches Some(v) && v >= 0);
        assert(eval_affine(m, args, pt, view.guards[j]) matches Some(v) && v >= 0);
        lemma_guards_say(m, args, pt, f, k.rows as int, page_dims());
        let y = first_page(m, args, f, pt[2])->Some_0;
        coral_math::index::lemma_page_entry(k.rows as int, y, pt[0], pt[3], pt[4]);
    }
}

/// The index of the page word at a point.
pub proof fn lemma_page_index(k: PageKey, args: Args, pt: Point)
    requires
        pt.len() == 5,
    ensures
        eval_linear(args, pt, page_word(k).index) == Some(k.width * pt[2] + pt[3]),
{
    lemma_lin2(args, pt, 0, (k.width as int, 2), (1, 3));
    vstd::arithmetic::mul::lemma_mul_basics(pt[3]);
}

/// Each cell of the fact loads the page word alone.
pub proof fn lemma_cells_load(a: MemAssert, k: PageKey, c: int, w: int)
    requires
        found_by_page(a, k),
        a matches MemAssert::Stores { view, .. } && 0 <= c < view.cells.len() && 0 <= w
            < view.cells[c].offset.words.len(),
    ensures
        a matches MemAssert::Stores { view, .. } && view.cells[c].offset.words[w].1 == page_word(k),
{
    reveal(found_by_page);
    reveal(cells_load);
}

/// The coordinates by which the rows are counted (`kept_reads`) are the ones by which they are
/// named and found: the batched request is coordinate 2 and the position coordinate 0.
pub proof fn lemma_count_dims(a: MemAssert, k: PageKey, f: Option<ReleasedPageCounts>, g: ReadGuard)
    requires
        found_at(a, k, f),
        reads_from(a, g, f),
    ensures
        g.len.row == 2 && g.len.pos == 0,
{
    reveal(reads_from);
    reveal(crate::kept_reads::guards_from);
    reveal(bounds_plain);
    reveal(counts_position);
    if let MemAssert::Stores { view, .. } = a {
        let i = choose|i: int| 0 <= i < view.guards.len() && view.guards[i] == old_guard(g);
        crate::kept_reads::lemma_old_guard_counts(g);
        lemma_page_guard_words(k, f, 1);
        lemma_page_guard_words(k, f, -1);
        assert(view.guards[i].words.len() == 3);
        assert(view.guards[i].linear.terms[0].1 == Var::Dim(DimId(0)));
        if g.len.row != 2 {
            assert(view.bounds[2].terms.len() == 0);
        }
    }
}

// ---------------------------------------------------------------- The check
/// `l` is coordinate `x`, times `k`, as one term.
fn term_is(t: &(i64, VarData), k: i64, x: u64) -> (r: bool)
    ensures
        r ==> t.0 == k && t.1.den() == Var::Dim(DimId(x as nat)),
{
    match t.1 {
        VarData::Dim(d) => d == x && t.0 == k,
        _ => false,
    }
}

fn is_coordinate(a: &AffineData, x: u64) -> (r: bool)
    ensures
        r ==> a.den() == coordinate(x as nat),
{
    let l = &a.linear;
    if l.constant != 0 || l.terms.len() != 1 || !l.stride_terms.is_empty() || !a.words.is_empty()
        || !term_is(&l.terms[0], 1, x) {
        return false;
    }
    proof {
        let (d, e) = (a.den(), coordinate(x as nat));
        assert(d.linear.terms =~= e.linear.terms);
        assert(d.linear.stride_terms =~= e.linear.stride_terms);
        assert(d.words =~= e.words);
    }
    true
}

/// `page_guard_at` as plan data; `down`: with the sign -1.
pub(crate) fn page_guard_data(k: PageKey, f: &Option<ReleasedPageCounts>, down: bool) -> (r:
    AffineData)
    requires
        k.rows > 0,
    ensures
        r.den() == page_guard_at(
            k,
            *f,
            if down {
                -1
            } else {
                1
            },
        ),
{
    place_guard_data(f, k.rows, (0, 2, 3, 4), down)
}

fn check_counts_position(
    gs: &Vec<AffineData>,
    up: &AffineData,
    down: &AffineData,
    k: Ghost<PageKey>,
    f: Ghost<Option<ReleasedPageCounts>>,
) -> (r: bool)
    requires
        up.den() == page_guard_at(k@, f@, 1) && down.den() == page_guard_at(k@, f@, -1),
    ensures
        r ==> counts_position(affines_den(gs@), k@, f@),
{
    let mut i: usize = 0;
    while i < gs.len()
        invariant
            i <= gs@.len(),
            up.den() == page_guard_at(k@, f@, 1) && down.den() == page_guard_at(k@, f@, -1),
            forall|j: int|
                0 <= j < i && (#[trigger] affines_den(gs@)[j]).words.len() > 0 ==> affines_den(
                    gs@,
                )[j] == page_guard_at(k@, f@, 1) || affines_den(gs@)[j] == page_guard_at(k@, f@, -1)
                    || counts_down(affines_den(gs@)[j]),
        decreases gs@.len() - i,
    {
        let a = &gs[i];
        assert(affines_den(gs@)[i as int] == a.den());
        if !a.words.is_empty() && !affine_eq(a, up) && !affine_eq(a, down) {
            if a.linear.terms.len() != 1 || a.linear.terms[0].0 >= 0 || !term_is(
                &a.linear.terms[0],
                a.linear.terms[0].0,
                0,
            ) {
                return false;
            }
            assert(a.den().linear.terms[0] == (
                a.linear.terms@[0].0 as int,
                a.linear.terms@[0].1.den(),
            ));
        }
        i += 1;
    }
    proof {
        reveal(counts_position);
    }
    true
}

/// `w` is the page word of `k`.
fn is_page_word(w: &WordData, k: PageKey) -> (r: bool)
    ensures
        r ==> w.den() == page_word(k),
{
    let l = &w.index;
    if w.buffer.0 != k.table || !kind_eq(&w.kind, &k.kind) || l.constant != 0 || l.terms.len() != 2
        || !l.stride_terms.is_empty() || !term_is(&l.terms[0], k.width, 2) || !term_is(
        &l.terms[1],
        1,
        3,
    ) {
        return false;
    }
    proof {
        let (d, e) = (w.den(), page_word(k));
        assert(d.index.terms =~= e.index.terms);
        assert(d.index.stride_terms =~= e.index.stride_terms);
    }
    true
}

fn check_cells_load(cs: &Vec<CellData>, k: PageKey) -> (r: bool)
    ensures
        r ==> cells_load(cells_den(cs@), k),
{
    let mut c: usize = 0;
    while c < cs.len()
        invariant
            c <= cs@.len(),
            forall|i: int|
                0 <= i < c ==> (#[trigger] cells_den(cs@)[i]).offset.words.len() == 1 && cells_den(
                    cs@,
                )[i].offset.words[0].1 == page_word(k),
        decreases cs@.len() - c,
    {
        let ws = &cs[c].offset.words;
        if ws.len() != 1 || !is_page_word(&ws[0].1, k) {
            return false;
        }
        assert(cells_den(cs@)[c as int] == cs@[c as int].den());
        assert(cs@[c as int].den().offset.words[0] == (ws@[0].0 as int, ws@[0].1.den()));
        c += 1;
    }
    proof {
        reveal(cells_load);
    }
    true
}

/// The page table by which entry fact `a` finds its rows, and the table of the pages that have
/// left, if it names one; `None`: it is not known to find them so.
pub fn page_place_x(a: &AssertData) -> (r: Option<(PageKey, Option<ReleasedPageCounts>)>)
    ensures
        r matches Some(kf) ==> found_at(a.den(), kf.0, kf.1),
{
    let (v, e) = match a {
        AssertData::Stores { view, target } => (view, &target.element),
        _ => return None,
    };
    if !e.words.is_empty() || !check_reads_box(&e.linear, 2, &v.bounds) {
        return None;
    }
    if v.rank != 5 || v.bounds.len() != 5 || v.bounds[2].terms.is_empty() || v.cells.is_empty()
        || v.cells[0].offset.words.is_empty() {
        return None;
    }
    let (b, w) = (&v.bounds[4], &v.cells[0].offset.words[0].1);
    if b.constant <= 0 || !b.terms.is_empty() || !b.stride_terms.is_empty()
        || w.index.terms.is_empty() {
        return None;
    }
    let k = PageKey {
        table: w.buffer.0,
        width: w.index.terms[0].0,
        kind: w.kind,
        rows: b.constant,
    };
    let f = find_released_page_counts(&v.guards);
    let (up, down) = (page_guard_data(k, &f, false), page_guard_data(k, &f, true));
    let placed = among(&up, &v.guards) && among(&down, &v.guards);
    if !placed || !check_counts_position(&v.guards, &up, &down, Ghost(k), Ghost(f))
        || !check_cells_load(&v.cells, k) {
        return None;
    }
    proof {
        reveal(AssertData::den);
        reveal(ViewData::den);
        let d = a.den()->Stores_view;
        assert(d.bounds[4] == b.den() && d.bounds[2] == v.bounds@[2].den());
        assert(d.bounds[4].terms =~= seq![] && d.bounds[4].stride_terms =~= seq![]);
        assert(found_at(a.den(), k, f));
    }
    Some((k, f))
}

/// The page table by which entry fact `a` finds its rows.
pub fn page_key_x(a: &AssertData) -> (r: Option<PageKey>)
    ensures
        r matches Some(k) ==> found_by_page(a.den(), k),
{
    match page_place_x(a) {
        Some((k, _)) => {
            proof {
                reveal(found_by_page);
            }
            Some(k)
        },
        None => None,
    }
}

/// The positions that a cached position stands for, if `a` is `cached_position_key` of them.
fn cached_position_key_x(a: &AffineData) -> (r: Option<u32>)
    ensures
        r matches Some(n) ==> 0 < n && a.den() == cached_position_key(n as int),
{
    let l = &a.linear;
    if l.terms.len() != 1 || !l.stride_terms.is_empty() || !a.words.is_empty() {
        return None;
    }
    let n = l.terms[0].0;
    if n <= 0 || n > 0xffff_ffff || l.constant != n - 1 || !term_is(&l.terms[0], n, 0) {
        return None;
    }
    proof {
        let (d, e) = (a.den(), cached_position_key(n as int));
        assert(d.linear.terms =~= e.linear.terms);
        assert(d.linear.stride_terms =~= e.linear.stride_terms);
        assert(d.words =~= e.words);
    }
    Some(n as u32)
}

/// The positions that a cached position of `a` stands for, if it names its rows by the last of
/// them.
pub fn named_x(a: &AssertData) -> (r: Option<u32>)
    ensures
        r matches Some(n) ==> 0 < n && named_by_cached_position(a.den(), n as int),
{
    let t = match a {
        AssertData::Stores { target, .. } => target,
        _ => return None,
    };
    if !is_coordinate(&t.group, 2) {
        return None;
    }
    let n = cached_position_key_x(&t.index)?;
    proof {
        reveal(AssertData::den);
        reveal(named_by_cached_position);
    }
    Some(n)
}

fn refuse(cause: &'static str, q: usize, values: Vec<i64>) -> (r: Refusal) {
    let site = Site {
        plan: Some(q as u64),
        unit: None,
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    Refusal::Failed { rule: Rule::ReachingDefs, cause, site, values }
}

fn check_reads_pages(d: &DeploymentData, p: usize) -> (r: bool)
    requires
        p < d.plans@.len(),
    ensures
        r == reads_pages(*d, p as int),
{
    proof {
        reveal(reads_pages);
    }
    let es = &d.plans[p].entry;
    let mut x: usize = 0;
    while x < es.len()
        invariant
            p < d.plans@.len(),
            *es == d.plans@[p as int].entry,
            x <= es@.len(),
            forall|i: int| 0 <= i < x ==> !paged(#[trigger] es@[i]),
        decreases es@.len() - x,
    {
        if paged_x(&es[x]) {
            proof {
                reveal(reads_pages);
            }
            return true;
        }
        x += 1;
    }
    false
}

/// What the values are held against, of one plan: looked up once, for all values.
struct PagedFacts {
    /// Some entry fact is about a paged value.
    reads: bool,
    /// The exit facts about paged values, in order.
    left: Vec<usize>,
}

/// `f` is that of plan `p`.
#[verifier::opaque]
spec fn paged_facts_of(d: DeploymentData, p: int, f: PagedFacts) -> bool {
    let xs = d.plans@[p].exit@;
    &&& f.reads == reads_pages(d, p)
    &&& forall|k: int| 0 <= k < f.left@.len() ==> #[trigger] f.left@[k] < xs.len()
    &&& forall|y: int| 0 <= y < xs.len() && paged(#[trigger] xs[y]) ==> f.left@.contains(y as usize)
}

/// Those of every plan.
#[verifier::opaque]
spec fn all_paged_facts(d: DeploymentData, fs: Seq<PagedFacts>) -> bool {
    fs.len() == d.plans@.len() && forall|p: int|
        0 <= p < fs.len() ==> paged_facts_of(d, p, #[trigger] fs[p])
}

/// A list with one fact more has those it had.
proof fn lemma_one_more_paged(xs: Seq<AssertData>, left: Seq<usize>)
    requires
        left.len() > 0,
    ensures
        left.contains(left.last()),
        forall|i: int|
            #![trigger xs[i]]
            left.drop_last().contains(i as usize) ==> left.contains(i as usize),
{
    assert(left[left.len() - 1] == left.last());
    assert forall|i: int|
        #![trigger xs[i]]
        left.drop_last().contains(i as usize) implies left.contains(i as usize) by {
        let k = choose|k: int| 0 <= k < left.drop_last().len() && left.drop_last()[k] == i as usize;
        assert(left[k] == i as usize);
    }
}

/// Where plan `p`'s paged exit facts in the cells of `a` name their rows by `n` positions, each of
/// its exit facts in those cells does.
proof fn lemma_paged_exits_named(d: DeploymentData, p: int, f: PagedFacts, a: AssertData, n: int)
    requires
        paged(a) && paged_facts_of(d, p, f),
        forall|j: int|
            0 <= j < f.left@.len() && same_cells(
                a.den(),
                d.plans@[p].exit@[(#[trigger] f.left@[j]) as int].den(),
            ) ==> named_by_cached_position(d.plans@[p].exit@[f.left@[j] as int].den(), n),
        d.plans@[p].exit@.len() <= usize::MAX,
    ensures
        forall|y: int|
            #![trigger d.plans@[p].exit@[y]]
            0 <= y < d.plans@[p].exit@.len() && same_cells(a.den(), d.plans@[p].exit@[y].den())
                ==> named_by_cached_position(d.plans@[p].exit@[y].den(), n),
{
    reveal(paged_facts_of);
    let xs = d.plans@[p].exit@;
    assert forall|y: int|
        #![trigger d.plans@[p].exit@[y]]
        0 <= y < xs.len() && same_cells(
            a.den(),
            d.plans@[p].exit@[y].den(),
        ) implies named_by_cached_position(d.plans@[p].exit@[y].den(), n) by {
        lemma_paged_alike(a, xs[y]);
        let j = choose|j: int| 0 <= j < f.left@.len() && f.left@[j] == y as usize;
        assert(f.left@[j] as int == y);
    }
}

/// The paged facts of plan `p`.
fn paged_facts(d: &DeploymentData, p: usize, steps: &mut u64) -> (r: PagedFacts)
    requires
        p < d.plans@.len(),
    ensures
        paged_facts_of(*d, p as int, r),
{
    let xs = &d.plans[p].exit;
    count(steps, xs.len() as u64);
    let mut left: Vec<usize> = Vec::new();
    let mut y: usize = 0;
    while y < xs.len()
        invariant
            *xs == d.plans@[p as int].exit && y <= xs@.len(),
            forall|k: int| 0 <= k < left@.len() ==> #[trigger] left@[k] < xs@.len(),
            forall|i: int| 0 <= i < y && paged(#[trigger] xs@[i]) ==> left@.contains(i as usize),
        decreases xs@.len() - y,
    {
        if paged_x(&xs[y]) {
            let ghost before = left@;
            left.push(y);
            proof {
                assert(left@.last() == y && left@.drop_last() =~= before);
                lemma_one_more_paged(xs@, left@);
            }
        }
        y += 1;
    }
    let f = PagedFacts { reads: check_reads_pages(d, p), left };
    proof {
        reveal(paged_facts_of);
    }
    f
}

/// The paged facts of every plan.
fn list_paged_facts(d: &DeploymentData, steps: &mut u64) -> (r: Vec<PagedFacts>)
    ensures
        all_paged_facts(*d, r@),
{
    let mut fs: Vec<PagedFacts> = Vec::new();
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            p <= d.plans@.len() && fs@.len() == p,
            forall|i: int| 0 <= i < p ==> paged_facts_of(*d, i, #[trigger] fs@[i]),
        decreases d.plans@.len() - p,
    {
        fs.push(paged_facts(d, p, steps));
        p += 1;
    }
    proof {
        reveal(all_paged_facts);
    }
    fs
}

/// A fact in the cells of a paged value is about a paged value.
proof fn lemma_paged_alike(a: AssertData, e: AssertData)
    requires
        paged(a) && same_cells(a.den(), e.den()),
    ensures
        paged(e),
{
    reveal(AssertData::den);
    reveal(ViewData::den);
}

/// The exit facts of plan `p` in the cells of entry fact `x` of plan `q` name a row by the last of
/// its `n` positions.
fn check_exits(
    d: &DeploymentData,
    (q, x, n): KeptValue,
    p: usize,
    f: &PagedFacts,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        x < d.plans@[q as int].entry@.len(),
        paged(d.plans@[q as int].entry@[x as int]),
        p < d.plans@.len(),
        paged_facts_of(*d, p as int, *f),
    ensures
        r is Ok && reads_pages(*d, p as int) ==> states(
            *d,
            p as int,
            d.plans@[q as int].entry@[x as int],
        ),
        r is Ok ==> forall|y: int|
            #![trigger d.plans@[p as int].exit@[y]]
            0 <= y < d.plans@[p as int].exit@.len() && same_cells(
                d.plans@[q as int].entry@[x as int].den(),
                d.plans@[p as int].exit@[y].den(),
            ) ==> named_by_cached_position(d.plans@[p as int].exit@[y].den(), n as int),
{
    let a = &d.plans[q].entry[x];
    let xs = &d.plans[p].exit;
    let left = &f.left;
    count(steps, left.len() as u64);
    proof {
        reveal(paged_facts_of);
    }
    let mut stated = false;
    let mut k: usize = 0;
    while k < left.len()
        invariant
            p < d.plans@.len(),
            *xs == d.plans@[p as int].exit,
            *a == d.plans@[q as int].entry@[x as int],
            stated ==> states(*d, p as int, *a),
            k <= left@.len(),
            forall|j: int| 0 <= j < left@.len() ==> #[trigger] left@[j] < xs@.len(),
            forall|j: int|
                0 <= j < k && same_cells(a.den(), xs@[(#[trigger] left@[j]) as int].den())
                    ==> named_by_cached_position(xs@[left@[j] as int].den(), n as int),
        decreases left@.len() - k,
    {
        let y = left[k];
        if same_cells_x(a, &xs[y]) {
            match named_x(&xs[y]) {
                Some(k) if k == n => {},
                _ => return Err(refuse(CAUSE_POSITION_KEY, q, vec![x as i64, p as i64, y as i64])),
            }
            proof {
                reveal(states);
                assert(same_cells(a.den(), d.plans@[p as int].exit@[y as int].den()));
            }
            stated = true;
        }
        k += 1;
    }
    proof {
        assert(xs@.len() == xs.len());
        lemma_paged_exits_named(*d, p as int, *f, *a, n as int);
    }
    if !stated && f.reads {
        return Err(refuse(CAUSE_PAGED_LEFT, q, vec![x as i64, p as i64]));
    }
    Ok(())
}

/// What the exits of all plans say of the cells of `a`: each fact in them names its rows by `n`
/// positions, and each plan that reads pages has one.
#[verifier::opaque]
spec fn left_alike(d: DeploymentData, a: AssertData, n: int) -> bool {
    one_key(d, a, n) && forall|p: int|
        0 <= p < d.plans@.len() && reads_pages(d, p) ==> #[trigger] states(d, p, a)
}

/// It is said of the cells: another fact about them that names its rows by the same positions has
/// it too.
proof fn lemma_left_alike(d: DeploymentData, a: AssertData, b: AssertData, n: int)
    requires
        left_alike(d, a, n),
        same_cells(b.den(), a.den()),
        named_by_cached_position(b.den(), n),
    ensures
        left_alike(d, b, n),
{
    reveal(left_alike);
    reveal(one_key);
    assert forall|p: int| 0 <= p < d.plans@.len() && reads_pages(d, p) implies #[trigger] states(
        d,
        p,
        b,
    ) by {
        assert(states(d, p, a));
        reveal(states);
        let y = choose|y: int|
            0 <= y < d.plans@[p].exit@.len() && same_cells(
                a.den(),
                #[trigger] d.plans@[p].exit@[y].den(),
            );
        assert(same_cells(b.den(), d.plans@[p].exit@[y].den()));
    }
}

/// An entry fact whose cells every plan's exits are held against: its plan, its place in the entry,
/// and the positions of a row.
type KeptValue = (usize, usize, u32);

/// The entry fact of `v`.
spec fn fact_of(d: DeploymentData, v: KeptValue) -> AssertData {
    d.plans@[v.0 as int].entry@[v.1 as int]
}

/// The facts of `l` exist, are about paged values and name their rows by their positions.
#[verifier::opaque]
spec fn values_named(d: DeploymentData, l: Seq<KeptValue>) -> bool {
    forall|i: int|
        0 <= i < l.len() ==> {
            let (q, x, n) = #[trigger] l[i];
            q < d.plans@.len() && x < d.plans@[q as int].entry@.len() && paged(fact_of(d, l[i]))
                && named_by_cached_position(fact_of(d, l[i]).den(), n as int)
        }
}

/// `a` is about the cells of `v`, by the same positions of a row.
spec fn is_value(d: DeploymentData, a: AssertData, v: KeptValue) -> bool {
    named_by_cached_position(a.den(), v.2 as int) && same_cells(a.den(), fact_of(d, v).den())
}

/// Entry fact `x` of plan `q`, if it is about a paged value, finds its rows by page and is about a
/// value of `l`.
#[verifier::opaque]
spec fn on_values(d: DeploymentData, l: Seq<KeptValue>, q: int, x: int) -> bool {
    let a = d.plans@[q].entry@[x];
    paged(a) ==> {
        &&& exists|k: PageKey, f: Option<ReleasedPageCounts>| #[trigger] found_at(a.den(), k, f)
        &&& exists|i: int| 0 <= i < l.len() && is_value(d, a, #[trigger] l[i])
    }
}

/// Whether `a`, which names its rows by `n` positions, is about value `i` of `l`.
fn has_value(d: &DeploymentData, l: &Vec<KeptValue>, i: usize, a: &AssertData, n: u32) -> (r: bool)
    requires
        values_named(*d, l@),
        i < l@.len(),
        named_by_cached_position(a.den(), n as int),
    ensures
        r ==> is_value(*d, *a, l@[i as int]),
{
    proof {
        reveal(values_named);
    }
    let (q, x, m) = l[i];
    m == n && same_cells_x(a, &d.plans[q].entry[x])
}

/// Whether `a` is about a value of `l`. The one at `hint` is tried first: the plans mostly keep the
/// same values in the same order.
fn on_value_list(
    d: &DeploymentData,
    l: &Vec<KeptValue>,
    hint: usize,
    a: &AssertData,
    n: u32,
    steps: &mut u64,
) -> (r: bool)
    requires
        values_named(*d, l@),
        named_by_cached_position(a.den(), n as int),
    ensures
        r ==> exists|i: int| 0 <= i < l@.len() && is_value(*d, *a, #[trigger] l@[i]),
{
    count(steps, 1);
    if hint < l.len() && has_value(d, l, hint, a, n) {
        return true;
    }
    count(steps, l.len() as u64);
    let mut i: usize = 0;
    while i < l.len()
        invariant
            values_named(*d, l@),
            named_by_cached_position(a.den(), n as int),
        decreases l@.len() - i,
    {
        if has_value(d, l, i, a, n) {
            return true;
        }
        i += 1;
    }
    false
}

/// The cells of entry fact `x` of plan `q` against every plan's exits.
fn check_left(
    d: &DeploymentData,
    (q, x, n): KeptValue,
    fs: &Vec<PagedFacts>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        x < d.plans@[q as int].entry@.len(),
        paged(d.plans@[q as int].entry@[x as int]),
        all_paged_facts(*d, fs@),
        named_by_cached_position(d.plans@[q as int].entry@[x as int].den(), n as int),
    ensures
        r is Ok ==> left_alike(*d, d.plans@[q as int].entry@[x as int], n as int),
{
    let ghost a = d.plans@[q as int].entry@[x as int];
    proof {
        reveal(all_paged_facts);
    }
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            q < d.plans@.len(),
            x < d.plans@[q as int].entry@.len(),
            paged(a) && fs@.len() == d.plans@.len(),
            forall|i: int| 0 <= i < fs@.len() ==> paged_facts_of(*d, i, #[trigger] fs@[i]),
            a == d.plans@[q as int].entry@[x as int],
            p <= d.plans@.len(),
            forall|i: int| 0 <= i < p && reads_pages(*d, i) ==> #[trigger] states(*d, i, a),
            forall|i: int, y: int|
                #![trigger d.plans@[i].exit@[y]]
                0 <= i < p && 0 <= y < d.plans@[i].exit@.len() && same_cells(
                    a.den(),
                    d.plans@[i].exit@[y].den(),
                ) ==> named_by_cached_position(d.plans@[i].exit@[y].den(), n as int),
        decreases d.plans@.len() - p,
    {
        check_exits(d, (q, x, n), p, &fs[p], steps)?;
        p += 1;
    }
    proof {
        reveal(one_key);
        reveal(left_alike);
    }
    Ok(())
}

/// Entry fact `x` of plan `q`: a paged value that no fact before it is about comes on the list.
/// `at` counts the facts of this plan about such values.
fn list_fact(
    d: &DeploymentData,
    q: usize,
    x: usize,
    l: &mut Vec<KeptValue>,
    at: &mut usize,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        x < d.plans@[q as int].entry@.len(),
        values_named(*d, old(l)@),
        *old(at) <= x < usize::MAX,
    ensures
        r is Ok ==> on_values(*d, final(l)@, q as int, x as int),
        values_named(*d, final(l)@),
        old(l)@.is_prefix_of(final(l)@),
        *final(at) <= x + 1,
{
    let a = &d.plans[q].entry[x];
    let ghost before = l@;
    count(steps, 1);
    if !paged_x(a) {
        proof {
            reveal(on_values);
        }
        return Ok(());
    }
    if page_place_x(a).is_none() {
        return Err(refuse(CAUSE_PAGE_FORM, q, vec![x as i64]));
    }
    let Some(n) = named_x(a) else {
        return Err(refuse(CAUSE_POSITION_KEY, q, vec![x as i64]));
    };
    let hint = *at;
    *at = hint + 1;
    if !on_value_list(d, l, hint, a, n, steps) {
        l.push((q, x, n));
        proof {
            lemma_value_pushed(*d, before, (q, x, n));
        }
    }
    proof {
        reveal(on_values);
    }
    Ok(())
}

/// The list with one named fact more, which is about its own value.
proof fn lemma_value_pushed(d: DeploymentData, l: Seq<KeptValue>, v: KeptValue)
    requires
        values_named(d, l),
        v.0 < d.plans@.len(),
        v.1 < d.plans@[v.0 as int].entry@.len(),
        named_by_cached_position(fact_of(d, v).den(), v.2 as int),
        paged(fact_of(d, v)),
    ensures
        values_named(d, l.push(v)),
        l.push(v)[l.len() as int] == v,
        is_value(d, fact_of(d, v), v),
{
    reveal(values_named);
    lemma_same_cells_self(fact_of(d, v));
}

/// A fact is about its own cells.
proof fn lemma_same_cells_self(a: AssertData)
    requires
        paged(a),
    ensures
        same_cells(a.den(), a.den()),
{
    reveal(AssertData::den);
}

/// A list that grew has what it had.
proof fn lemma_values_grow(d: DeploymentData, l: Seq<KeptValue>, m: Seq<KeptValue>, q: int, x: int)
    requires
        on_values(d, l, q, x),
        l.is_prefix_of(m),
    ensures
        on_values(d, m, q, x),
{
    reveal(on_values);
    let a = d.plans@[q].entry@[x];
    if paged(a) {
        let i = choose|i: int| 0 <= i < l.len() && is_value(d, a, #[trigger] l[i]);
        assert(m[i] == l[i]);
    }
}

/// The entry facts of plan `q`, on the list.
fn list_plan(d: &DeploymentData, q: usize, l: &mut Vec<KeptValue>, steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    requires
        q < d.plans@.len(),
        values_named(*d, old(l)@),
    ensures
        r is Ok ==> forall|x: int|
            0 <= x < d.plans@[q as int].entry@.len() ==> #[trigger] on_values(
                *d,
                final(l)@,
                q as int,
                x,
            ),
        values_named(*d, final(l)@),
        old(l)@.is_prefix_of(final(l)@),
{
    let ghost start = l@;
    let mut at: usize = 0;
    let mut x: usize = 0;
    while x < d.plans[q].entry.len()
        invariant
            q < d.plans@.len(),
            x <= d.plans@[q as int].entry@.len(),
            at <= x,
            values_named(*d, l@),
            start == old(l)@ && start.is_prefix_of(l@),
            forall|x2: int| 0 <= x2 < x ==> #[trigger] on_values(*d, l@, q as int, x2),
        decreases d.plans@[q as int].entry@.len() - x,
    {
        let ghost before = l@;
        list_fact(d, q, x, l, &mut at, steps)?;
        proof {
            assert forall|x2: int| 0 <= x2 < x + 1 implies #[trigger] on_values(
                *d,
                l@,
                q as int,
                x2,
            ) by {
                if x2 < x {
                    lemma_values_grow(*d, before, l@, q as int, x2);
                }
            }
        }
        x += 1;
    }
    Ok(())
}

/// Every paged value that some entry fact is about, once, in the order in which the plans' facts
/// name them. A fact whose form is wrong ends the list: the refusal, with the values that were
/// named before it.
fn kept_values(d: &DeploymentData, steps: &mut u64) -> (r: (Vec<KeptValue>, Result<(), Refusal>))
    ensures
        values_named(*d, r.0@),
        r.1 is Ok ==> forall|q: int, x: int|
            0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() ==> #[trigger] on_values(
                *d,
                r.0@,
                q,
                x,
            ),
{
    let mut l: Vec<KeptValue> = Vec::new();
    proof {
        reveal(values_named);
    }
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            values_named(*d, l@),
            forall|i: int, x: int|
                0 <= i < q && 0 <= x < d.plans@[i].entry@.len() ==> #[trigger] on_values(
                    *d,
                    l@,
                    i,
                    x,
                ),
        decreases d.plans@.len() - q,
    {
        let ghost before = l@;
        let listed = list_plan(d, q, &mut l, steps);
        if listed.is_err() {
            return (l, listed);
        }
        proof {
            assert forall|i: int, x: int|
                0 <= i < q + 1 && 0 <= x < d.plans@[i].entry@.len() implies #[trigger] on_values(
                *d,
                l@,
                i,
                x,
            ) by {
                if i < q {
                    lemma_values_grow(*d, before, l@, i, x);
                }
            }
        }
        q += 1;
    }
    (l, Ok(()))
}

/// `check_left`, asked of each value of the list.
struct ValueLeft<'a> {
    d: &'a DeploymentData,
    l: Vec<KeptValue>,
    /// What each plan has about paged values.
    facts: Vec<PagedFacts>,
}

impl PerPartCheck for ValueLeft<'_> {
    type Output = ();

    type Error = Refusal;

    closed spec fn askable(&self) -> bool {
        values_named(*self.d, self.l@) && all_paged_facts(*self.d, self.facts@)
    }

    closed spec fn parts(&self) -> int {
        self.l@.len() as int
    }

    closed spec fn answered(&self, p: int, yes: ()) -> bool {
        left_alike(*self.d, fact_of(*self.d, self.l@[p]), self.l@[p].2 as int)
    }

    fn ask(&self, p: usize, steps: &mut u64) -> (r: Result<(), Refusal>) {
        proof {
            reveal(values_named);
        }
        check_left(self.d, self.l[p], &self.facts, steps)
    }
}

/// Every value's yes, with every fact on the list, is `kept_placed`.
proof fn lemma_all_placed_by(all: ValueLeft<'_>, yeses: Seq<()>)
    requires
        all_answered(all, yeses),
        forall|q: int, x: int|
            0 <= q < all.d.plans@.len() && 0 <= x < all.d.plans@[q].entry@.len()
                ==> #[trigger] on_values(*all.d, all.l@, q, x),
    ensures
        kept_placed(*all.d),
{
    reveal(kept_placed);
    let (d, l) = (*all.d, all.l@);
    assert forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x
            < d.plans@[q].entry@.len() implies #[trigger] entry_placed(d, q, x) by {
        reveal(entry_placed);
        reveal(on_values);
        assert(on_values(d, l, q, x));
        let a = d.plans@[q].entry@[x];
        if paged(a) {
            let i = choose|i: int| 0 <= i < l.len() && is_value(d, a, #[trigger] l[i]);
            reveal(all_answered);
            assert(all.answered(i, yeses[i]));
            lemma_left_alike(d, fact_of(d, l[i]), a, l[i].2 as int);
            reveal(left_alike);
        }
    }
}

/// **Every entry fact about a paged value names and finds a row by its request and position, and
/// exit facts name it alike** (`kept_placed`), or the refusal naming the plan and the fact. A value
/// that several plans keep is held against the exits once, for the first fact about it. `hands` ask
/// it of the values.
pub fn check_kept_named<'a, H: CheckExecutor<'a>>(
    d: &'a DeploymentData,
    hands: &H,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> kept_placed(*d),
{
    let (l, listed) = kept_values(d, steps);
    let n = l.len();
    let question = ValueLeft { d, l, facts: list_paged_facts(d, steps) };
    let ghost asked = question;
    // A value that was named before the wrong fact is refused before it.
    let _yeses = hands.every(question, n, steps)?;
    listed?;
    proof {
        lemma_all_placed_by(asked, _yeses@);
    }
    Ok(())
}

} // verus!
