//! **A paged exit fact reads its lengths where the record check's do** (`exits_read_cache_lengths`,
//! at open): the length guard of each exit fact about a paged value (`kept_covers::paged`) reads
//! the lengths table of a cache fact of the plan, with that fact's kind, on the device that holds
//! the exit fact's cells, and the exit fact bounds its batched request by the parameter that counts
//! the batched requests. The plan verifier's `kept_cells` says that the exit fact lists the cached
//! positions up to that guard. This ties the guard's table to the one that the cache fact
//! names, which the record check compares with the batch (`cells_opened`). A plan that only reads
//! the pages (`only_reads_pages`) leaves no row, so nobody asks what its exit fact counts by: it
//! may count by any table, as by the length that each request had before the record. Its pages and
//! its device are asked all the same.
//!
//! **A paged entry fact reads its lengths and starts where the record check's cells are**
//! (`paged_entries_read_stores`): its guard for the older cached positions
//! (`kept_reads::reads_from`) is over the staged cells' lengths table, with their kind
//! (`record_cells::lens_judged`), and over their starts table. So the guard reads the tables that
//! this record's check compared with the batch.
//!
//! **Where old pages leave**, both facts count a request's pages with a table of how many have left
//! (`first_page_table_matches`): the entry fact's is the staged cells' own, the exit fact's that of
//! the cache fact.
#[cfg(verus_keep_ghost)]
use super::record_open::apart_in;
#[cfg(verus_keep_ghost)]
use super::apart_kv::kv_fact;
use super::apart_kv::{read_kv_ids, KvIds};
#[cfg(verus_keep_ghost)]
use super::record_cells::CellTables;
use super::record_check::StoreCells;
use super::record_open::{has_block, PlanPlacesFault};
use coral_plan_ir::data::{AssertData, DeploymentData, FrameData, LinearData, VarData, ViewData};
use coral_plan_dataflow::kept_covers::{length_data, paged_x, row_guard, RowGuard};
use coral_plan_dataflow::entry_page::ReleasedPageCounts;
use coral_plan_dataflow::only_reads_pages::decide_only_reads_pages;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::only_reads_pages::only_reads_pages;
use coral_plan_dataflow::kept_named::page_place_x;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_named::{found_at, PageKey};
use coral_plan_ir::ids::BufferIx;
use coral_plan_dataflow::kept_reads::reads_from_x;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_reads::ReadGuard;
use coral_plan_ir::terms::{affine_eq, kind_eq};
use coral_plan_units::paged_read::TableAt;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_plan_ir::bounds::input_bounds_ok,
    coral_plan_ir::data::affines_den,
    coral_plan_dataflow::kept_covers::{length_guard, paged},
    coral_plan_dataflow::kept_reads::reads_from,
    crate::staged_facts::record_cells::lens_judged,
    coral_spec::execution::memory::{Linear, ParamId, Var},
};

verus! {

// ---------------------------------------------------------------- The table of the pages that have
// left
/// The table `f` by which a fact counts the pages of a request that have left is the table `t`,
/// with words of `kind`. If there is no table `t`, the fact names none.
// verus-lint: allow(no-new-open-spec): the equations between a plan's fact and an opened table, read as stated
pub open spec fn first_page_table_matches(
    f: Option<ReleasedPageCounts>,
    t: Option<TableAt>,
    kind: WordKindData,
) -> bool {
    match (f, t) {
        (None, None) => true,
        (Some(w), Some(t)) => t == (TableAt { buf: w.buffer, at: w.at }) && w.kind.den()
            == kind.den(),
        _ => false,
    }
}

/// `first_page_table_matches`, decided.
fn check_first_page_table(
    f: &Option<ReleasedPageCounts>,
    t: &Option<TableAt>,
    kind: WordKindData,
) -> (r: bool)
    ensures
        r ==> first_page_table_matches(*f, *t, kind),
{
    match (f, t) {
        (None, None) => true,
        (Some(w), Some(t)) => t.buf == w.buffer && t.at == w.at && kind_eq(&w.kind, &kind),
        _ => false,
    }
}

/// The table of first pages that the cells `t` have.
// verus-lint: allow(no-new-open-spec): one field, or nothing
pub open spec fn first_of_cells(t: CellTables) -> Option<TableAt> {
    match t.window {
        Some(x) => Some(x.first),
        None => None,
    }
}

// ---------------------------------------------------------------- The statement
/// Buffer `b` of frame `f` names a listed allocation.
// verus-lint: allow(no-new-open-spec): two bounds, read as stated
pub open spec fn buffer_is_allocated(f: FrameData, b: u64) -> bool {
    b < f.buffers@.len() && f.buffers@[b as int].alloc < f.allocs@.len()
}

/// The device that has buffer `b` of frame `f`.
// verus-lint: allow(no-new-open-spec): one lookup, read as stated
pub open spec fn device_of(f: FrameData, b: u64) -> u64 {
    f.allocs@[f.buffers@[b as int].alloc as int].device
}

/// The bound on the batched request: the parameter `p`.
// verus-lint: allow(no-new-open-spec): one linear term, compared whole
pub open spec fn batched_request_bound(p: u64) -> Linear {
    Linear { constant: 0, terms: seq![(1int, Var::Param(ParamId(p as nat)))], stride_terms: seq![] }
}

/// **Exit fact `a` of plan `q` reads its lengths where cache fact `ids` does.** Its length guard
/// `g` is over `ids`' lengths table, with the same kind of words, if the plan writes into the pages
/// at all. It finds its pages in `ids`'
/// block table and counts them with `ids`' table of the pages that have left, if there is one. Its
/// batched request is bounded by the parameter `rows`, and its cells lie on the device of that
/// lengths table.
// verus-lint: allow(no-new-open-spec): opaque; the session reads its clauses through lemma_lens_named
#[verifier::opaque]
pub open spec fn lens_named(
    d: DeploymentData,
    q: int,
    a: AssertData,
    g: RowGuard,
    ids: KvIds,
    requests_param: Option<u64>,
) -> bool {
    let f = d.plans@[q].frame;
    a matches AssertData::Stores { view, .. } && {
        &&& apart_in(d, q, ids)
        &&& affines_den(view.guards@).contains(length_guard(g))
        &&& only_reads_pages(d, q) || g.buffer == ids.lens.buf && g.at == ids.lens.at
            && g.kind.den() == ids.kind.den()
        &&& exists|k: PageKey, f: Option<ReleasedPageCounts>| #[trigger]
            found_at(a.den(), k, f) && first_page_table_matches(f, ids.first, ids.kind) && k.table
                == ids.block.0
        &&& requests_param == Some(g.reqs) && g.row < view.bounds@.len()
            && view.bounds@[g.row as int].den() == batched_request_bound(g.reqs)
        &&& buffer_is_allocated(f, ids.lens.buf)
        &&& forall|c: int|
            0 <= c < view.cells@.len() ==> buffer_is_allocated(
                f,
                (#[trigger] view.cells@[c]).buffer.0,
            ) && device_of(f, view.cells@[c].buffer.0) == device_of(f, ids.lens.buf)
    }
}

/// **Every paged exit fact of plan `q` reads its lengths where a cache fact of the plan on its
/// device does**, with its batched request bounded by `rows`.
// verus-lint: allow(no-new-open-spec): opaque; read through lemma_exits_read_cache_lengths
#[verifier::opaque]
pub open spec fn exits_read_cache_lengths(
    d: DeploymentData,
    q: int,
    requests_param: Option<u64>,
) -> bool {
    forall|y: int|
        0 <= y < d.plans@[q].exit@.len() && paged(d.plans@[q].exit@[y]) ==> exists|
            g: RowGuard,
            ids: KvIds,
        | #[trigger]
            lens_named(d, q, d.plans@[q].exit@[y], g, ids, requests_param)
}

/// The clauses of `lens_named`.
pub proof fn lemma_lens_named(
    d: DeploymentData,
    q: int,
    a: AssertData,
    g: RowGuard,
    ids: KvIds,
    requests_param: Option<u64>,
)
    requires
        lens_named(d, q, a, g, ids, requests_param),
    ensures
        a is Stores,
        apart_in(d, q, ids),
        affines_den(a->Stores_view.guards@).contains(length_guard(g)),
        only_reads_pages(d, q) || g.buffer == ids.lens.buf && g.at == ids.lens.at && g.kind.den()
            == ids.kind.den(),
        exists|k: PageKey, f: Option<ReleasedPageCounts>| #[trigger]
            found_at(a.den(), k, f) && first_page_table_matches(f, ids.first, ids.kind) && k.table
                == ids.block.0,
        requests_param == Some(g.reqs) && g.row < a->Stores_view.bounds@.len()
            && a->Stores_view.bounds@[g.row as int].den() == batched_request_bound(g.reqs),
        buffer_is_allocated(d.plans@[q].frame, ids.lens.buf),
        forall|c: int|
            0 <= c < a->Stores_view.cells@.len() ==> buffer_is_allocated(
                d.plans@[q].frame,
                (#[trigger] a->Stores_view.cells@[c]).buffer.0,
            ) && device_of(d.plans@[q].frame, a->Stores_view.cells@[c].buffer.0) == device_of(
                d.plans@[q].frame,
                ids.lens.buf,
            ),
{
    reveal(lens_named);
}

/// For a paged exit fact of a plan that passed: its length guard and its cache fact.
pub proof fn lemma_exits_read_cache_lengths(
    d: DeploymentData,
    q: int,
    requests_param: Option<u64>,
    y: int,
) -> (gi: (RowGuard, KvIds))
    requires
        exits_read_cache_lengths(d, q, requests_param),
        0 <= y < d.plans@[q].exit@.len(),
        paged(d.plans@[q].exit@[y]),
    ensures
        lens_named(d, q, d.plans@[q].exit@[y], gi.0, gi.1, requests_param),
{
    reveal(exits_read_cache_lengths);
    choose|g: RowGuard, ids: KvIds| lens_named(d, q, d.plans@[q].exit@[y], g, ids, requests_param)
}

// ---------------------------------------------------------------- The check
/// The cache facts of plan `q`, each one `apart_in`.
fn cache_ids(d: &DeploymentData, q: usize) -> (r: Vec<KvIds>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        forall|k: int| 0 <= k < r@.len() ==> #[trigger] apart_in(*d, q as int, r@[k]),
{
    let p = &d.plans[q];
    let mut r: Vec<KvIds> = Vec::new();
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            u <= p.units@.len(),
            forall|k: int| 0 <= k < r@.len() ==> #[trigger] apart_in(*d, q as int, r@[k]),
        decreases p.units@.len() - u,
    {
        proof {
            coral_plan_ir::bounds::lemma_bounds_unit(*d, q as int, u as int);
        }
        let ci = p.units[u].contract.0;
        let nk = d.contracts.len();
        assert(ci < nk as u64);
        let k = &d.contracts[ci as usize];
        let mut j: usize = 0;
        while j < k.events.len()
            invariant
                q < d.plans@.len(),
                *p == d.plans@[q as int],
                u < p.units@.len(),
                ci == p.units@[u as int].contract.0,
                *k == d.contracts@[ci as int],
                j <= k.events@.len(),
                forall|k2: int| 0 <= k2 < r@.len() ==> #[trigger] apart_in(*d, q as int, r@[k2]),
            decreases k.events@.len() - j,
        {
            let pre = &k.events[j].int_pre;
            let mut i: usize = 0;
            while i < pre.len()
                invariant
                    q < d.plans@.len(),
                    *p == d.plans@[q as int],
                    u < p.units@.len(),
                    ci == p.units@[u as int].contract.0,
                    *k == d.contracts@[ci as int],
                    j < k.events@.len(),
                    *pre == k.events@[j as int].int_pre,
                    i <= pre@.len(),
                    forall|k2: int|
                        0 <= k2 < r@.len() ==> #[trigger] apart_in(*d, q as int, r@[k2]),
                decreases pre@.len() - i,
            {
                if let Some(ids) = read_kv_ids(&pre[i]) {
                    proof {
                        reveal(apart_in);
                        assert(d.contracts@[p.units@[u as int].contract.0 as int].events@[j as int].int_pre@[i as int].den()
                            == kv_fact(ids));
                    }
                    r.push(ids);
                }
                i += 1;
            }
            j += 1;
        }
        u += 1;
    }
    r
}

/// The device of buffer `b`, if it names a listed allocation.
pub(super) fn find_device_of(f: &FrameData, b: u64) -> (r: Option<u64>)
    ensures
        r matches Some(x) ==> buffer_is_allocated(*f, b) && device_of(*f, b) == x,
{
    if b >= f.buffers.len() as u64 {
        return None;
    }
    let a = f.buffers[b as usize].alloc;
    if a >= f.allocs.len() as u64 {
        return None;
    }
    Some(f.allocs[a as usize].device)
}

/// `l` is `batched_request_bound(p)`.
fn batched_request_bound_x(l: &LinearData, p: u64) -> (r: bool)
    ensures
        r ==> l.den() == batched_request_bound(p),
{
    if l.constant != 0 || l.terms.len() != 1 || !l.stride_terms.is_empty() || l.terms[0].0 != 1 {
        return false;
    }
    match l.terms[0].1 {
        VarData::Param(x) if x.0 == p => {},
        _ => return false,
    }
    assert(l.den().terms =~= batched_request_bound(p).terms && l.den().stride_terms
        =~= batched_request_bound(p).stride_terms);
    true
}

/// Every cell of `v` lies on device `dev`.
fn check_cells_on_device(f: &FrameData, v: &ViewData, dev: u64) -> (r: bool)
    ensures
        r ==> forall|c: int|
            0 <= c < v.cells@.len() ==> buffer_is_allocated(*f, (#[trigger] v.cells@[c]).buffer.0)
                && device_of(*f, v.cells@[c].buffer.0) == dev,
{
    let mut c: usize = 0;
    while c < v.cells.len()
        invariant
            c <= v.cells@.len(),
            forall|i: int|
                0 <= i < c ==> buffer_is_allocated(*f, (#[trigger] v.cells@[i]).buffer.0)
                    && device_of(*f, v.cells@[i].buffer.0) == dev,
        decreases v.cells@.len() - c,
    {
        match find_device_of(f, v.cells[c].buffer.0) {
            Some(x) if x == dev => {},
            _ => return false,
        }
        c += 1;
    }
    true
}

/// Whether `g` is one of `v`'s guards.
fn has_guard(v: &ViewData, g: RowGuard) -> (r: bool)
    ensures
        r ==> affines_den(v.guards@).contains(length_guard(g)),
{
    let want = length_data(g);
    let mut k: usize = 0;
    while k < v.guards.len()
        invariant
            k <= v.guards@.len(),
            want.den() == length_guard(g),
        decreases v.guards@.len() - k,
    {
        if affine_eq(&v.guards[k], &want) {
            assert(affines_den(v.guards@)[k as int] == length_guard(g));
            return true;
        }
        k += 1;
    }
    false
}

/// Finds a cache fact of `ids` whose lengths table is `g`'s, with the same kind of words, or with
/// `any` one of any lengths, whose
/// block table is `first.0` and whose table of the pages that have left is `first.1`, on the device
/// of every cell of `v`.
fn find_cache(
    f: &FrameData,
    v: &ViewData,
    ids: &[KvIds],
    g: RowGuard,
    first: (u64, &Option<ReleasedPageCounts>),
    any: bool,
) -> (r: Option<usize>)
    ensures
        r matches Some(k) ==> k < ids@.len() && (any || ids@[k as int].lens.buf == g.buffer
            && ids@[k as int].lens.at == g.at && ids@[k as int].kind.den() == g.kind.den())
            && first_page_table_matches(*first.1, ids@[k as int].first, ids@[k as int].kind)
            && ids@[k as int].block.0 == first.0 && buffer_is_allocated(*f, ids@[k as int].lens.buf)
            && forall|c: int|
            0 <= c < v.cells@.len() ==> buffer_is_allocated(*f, (#[trigger] v.cells@[c]).buffer.0)
                && device_of(*f, v.cells@[c].buffer.0) == device_of(*f, ids@[k as int].lens.buf),
{
    let mut k: usize = 0;
    while k < ids.len()
        invariant
            k <= ids@.len(),
        decreases ids@.len() - k,
    {
        let x = ids[k];
        let same = any || x.lens.buf == g.buffer && x.lens.at == g.at && kind_eq(&x.kind, &g.kind);
        if same && x.block.0 == first.0 && check_first_page_table(first.1, &x.first, x.kind) {
            if let Some(dev) = find_device_of(f, x.lens.buf) {
                if check_cells_on_device(f, v, dev) {
                    return Some(k);
                }
            }
        }
        k += 1;
    }
    None
}

/// Checks exit fact `a`, if it is paged, against the cache facts `ids`. `any`: the plan only reads
/// the pages.
fn check_exit_lengths(
    d: &DeploymentData,
    q: usize,
    a: &AssertData,
    ids: &[KvIds],
    requests_param: Option<u64>,
    any: bool,
) -> (r: bool)
    requires
        q < d.plans@.len() && (any ==> only_reads_pages(*d, q as int)),
        forall|k: int| 0 <= k < ids@.len() ==> #[trigger] apart_in(*d, q as int, ids@[k]),
    ensures
        r ==> (paged(*a) ==> exists|g: RowGuard, x: KvIds| #[trigger]
            lens_named(*d, q as int, *a, g, x, requests_param)),
{
    if !paged_x(a) {
        return true;
    }
    let view = match a {
        AssertData::Stores { view, .. } => view,
        _ => return false,
    };
    let g = match row_guard(view) {
        Some(g) => g,
        None => return false,
    };
    let p = match requests_param {
        Some(p) => p,
        None => return false,
    };
    if g.reqs != p || g.row >= view.bounds.len() as u64 || !batched_request_bound_x(
        &view.bounds[g.row as usize],
        p,
    ) || !has_guard(view, g) {
        return false;
    }
    let (key, first) = match page_place_x(a) {
        Some(kf) => kf,
        None => return false,
    };
    let f = &d.plans[q].frame;
    match find_cache(f, view, ids, g, (key.table, &first), any) {
        Some(k) => {
            proof {
                let x = ids@[k as int];
                assert(apart_in(*d, q as int, x));
                reveal(lens_named);
                assert(lens_named(*d, q as int, *a, g, x, requests_param));
            }
            true
        },
        None => false,
    }
}

/// **The check at open**: every paged exit fact of plan `q` reads its lengths where a cache fact on
/// its device does, with its batched request bounded by `rows` (`exits_read_cache_lengths`). It
/// refuses with `ExitLens` a paged exit fact that has no length guard of that form, or one over
/// another table, kind or device, or with another bound on the batched request.
pub fn open_exit_lens(d: &DeploymentData, q: usize, requests_param: Option<u64>) -> (r: Result<
    (),
    PlanPlacesFault,
>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        r is Ok ==> exits_read_cache_lengths(*d, q as int, requests_param),
{
    let ids = cache_ids(d, q);
    let ex = &d.plans[q].exit;
    let mut y: usize = 0;
    while y < ex.len()
        invariant
            q < d.plans@.len(),
            *ex == d.plans@[q as int].exit,
            y <= ex@.len(),
            forall|k: int| 0 <= k < ids@.len() ==> #[trigger] apart_in(*d, q as int, ids@[k]),
            forall|y2: int|
                0 <= y2 < y && paged(ex@[y2]) ==> exists|g: RowGuard, x: KvIds| #[trigger]
                    lens_named(*d, q as int, ex@[y2], g, x, requests_param),
        decreases ex@.len() - y,
    {
        // What the plan writes is asked only where its exit counts by another table.
        let counts = check_exit_lengths(d, q, &ex[y], ids.as_slice(), requests_param, false)
            || matches!(decide_only_reads_pages(d, q), Some(true)) && check_exit_lengths(
            d,
            q,
            &ex[y],
            ids.as_slice(),
            requests_param,
            true,
        );
        if !counts {
            return Err(PlanPlacesFault::ExitLens);
        }
        y += 1;
    }
    proof {
        reveal(exits_read_cache_lengths);
    }
    Ok(())
}

// ---------------------------------------------------------------- The entry facts
/// **Entry fact `a` reads its batched requests' lengths and starts in the cells `t`**: its old-rows
/// guard `h` is over `t`'s lengths table, with `t`'s kind, and over `t`'s starts table. It counts
/// its pages with `f`, which is `t`'s table of the pages that have left, if there is one.
// verus-lint: allow(no-new-open-spec): four equations between a plan's fact and the opened cells, read as stated
pub open spec fn entry_reads_cell_tables(
    a: AssertData,
    h: ReadGuard,
    f: Option<ReleasedPageCounts>,
    t: CellTables,
) -> bool {
    &&& reads_from(a.den(), h, f) && first_page_table_matches(f, first_of_cells(t), t.kind)
    &&& lens_judged(h.len, t)
    &&& t.starts == TableAt { buf: h.starts, at: h.starts_at }
}

/// Entry fact `a` finds its pages by one of the block tables `blocks`, counted from the table `f`.
pub closed spec fn finds_by(
    a: AssertData,
    f: Option<ReleasedPageCounts>,
    blocks: Seq<BufferIx>,
) -> bool {
    exists|k: PageKey| #[trigger] found_at(a.den(), k, f) && blocks.contains(BufferIx(k.table))
}

/// Entry fact `a` finds its pages by a block table, counted from the table `f`.
pub closed spec fn finds_from(a: AssertData, f: Option<ReleasedPageCounts>) -> bool {
    exists|k: PageKey| #[trigger] found_at(a.den(), k, f)
}

/// The page key by which the fact finds its pages.
pub proof fn lemma_finds_by(
    a: AssertData,
    f: Option<ReleasedPageCounts>,
    blocks: Seq<BufferIx>,
) -> (k: PageKey)
    requires
        finds_by(a, f, blocks),
    ensures
        found_at(a.den(), k, f) && blocks.contains(BufferIx(k.table)),
{
    choose|k: PageKey| #[trigger] found_at(a.den(), k, f) && blocks.contains(BufferIx(k.table))
}

/// The page key by which the fact finds its pages, for whichever block table.
pub proof fn lemma_finds_from(a: AssertData, f: Option<ReleasedPageCounts>) -> (k: PageKey)
    requires
        finds_from(a, f),
    ensures
        found_at(a.den(), k, f),
{
    choose|k: PageKey| #[trigger] found_at(a.den(), k, f)
}

/// Entry fact `a` reads its lengths and starts in the cells of one of the stores `cells`. If there
/// are several, it is the store by whose block table the fact finds its pages. A single store is
/// not compared with a block table here: a plan with one store has one table, and `check_stores_on`
/// (`table_of`) compares the two for every plan when the session opens. The fact's batched requests
/// are bounded by the parameter `rows`.
// verus-lint: allow(no-new-open-spec): opaque; read through lemma_entries_judged
#[verifier::opaque]
pub open spec fn entry_reads_some_store(
    a: AssertData,
    cells: Seq<StoreCells>,
    requests_param: Option<u64>,
) -> bool {
    exists|e: int, h: ReadGuard, f: Option<ReleasedPageCounts>|
        0 <= e < cells.len() && #[trigger] entry_reads_cell_tables(a, h, f, cells[e].at)
            && requests_param == Some(h.len.reqs) && finds_from(a, f) && (cells.len() == 1
            || finds_by(a, f, cells[e].blocks@))
}

/// **Every paged entry fact of plan `q` reads its lengths and starts in the cells `cells`**, which
/// the plan then has.
// verus-lint: allow(no-new-open-spec): opaque; read through lemma_entries_judged
#[verifier::opaque]
pub open spec fn paged_entries_read_stores(
    d: DeploymentData,
    q: int,
    cells: Seq<StoreCells>,
    requests_param: Option<u64>,
) -> bool {
    forall|x: int|
        0 <= x < d.plans@[q].entry@.len() && paged(d.plans@[q].entry@[x])
            ==> #[trigger] entry_reads_some_store(d.plans@[q].entry@[x], cells, requests_param)
}

/// A paged entry fact of a plan that passed: the store whose cells it reads by, its guard over
/// them, and its table of the pages that have left.
pub proof fn lemma_entries_judged(
    d: DeploymentData,
    q: int,
    cells: Seq<StoreCells>,
    requests_param: Option<u64>,
    x: int,
) -> (r: (int, ReadGuard, Option<ReleasedPageCounts>))
    requires
        paged_entries_read_stores(d, q, cells, requests_param),
        0 <= x < d.plans@[q].entry@.len(),
        paged(d.plans@[q].entry@[x]),
    ensures
        0 <= r.0 < cells.len() && entry_reads_cell_tables(
            d.plans@[q].entry@[x],
            r.1,
            r.2,
            cells[r.0].at,
        ) && finds_from(d.plans@[q].entry@[x], r.2) && requests_param == Some(r.1.len.reqs),
        cells.len() == 1 || finds_by(d.plans@[q].entry@[x], r.2, cells[r.0].blocks@),
{
    reveal(paged_entries_read_stores);
    let a = d.plans@[q].entry@[x];
    assert(entry_reads_some_store(a, cells, requests_param));
    reveal(entry_reads_some_store);
    choose|e: int, h: ReadGuard, f: Option<ReleasedPageCounts>|
        0 <= e < cells.len() && #[trigger] entry_reads_cell_tables(a, h, f, cells[e].at)
            && requests_param == Some(h.len.reqs) && finds_from(a, f) && (cells.len() == 1
            || finds_by(a, f, cells[e].blocks@))
}

/// Checks entry fact `a`, if it is paged, against the cells.
fn check_entry_lengths(a: &AssertData, cells: &[StoreCells], requests_param: Option<u64>) -> (r:
    bool)
    ensures
        r ==> (paged(*a) ==> entry_reads_some_store(*a, cells@, requests_param)),
{
    if !paged_x(a) {
        return true;
    }
    let (key, first) = match page_place_x(a) {
        Some(kf) => kf,
        None => return false,
    };
    let h = match reads_from_x(a, &first) {
        Some(h) => h,
        None => return false,
    };
    match requests_param {
        Some(p) if p == h.len.reqs => {},
        _ => return false,
    }
    let mut e: usize = 0;
    while e < cells.len()
        invariant
            requests_param == Some(h.len.reqs),
            reads_from(a.den(), h, first) && found_at(a.den(), key, first),
        decreases cells@.len() - e,
    {
        let t = &cells[e].at;
        let on = cells.len() == 1 || has_block(cells[e].blocks.as_slice(), BufferIx(key.table));
        #[allow(clippy::manual_map, reason = "Verus reads a plain match")]
        let left = match &t.window {
            Some(x) => Some(x.first),
            None => None,
        };
        if on && check_first_page_table(&first, &left, t.kind) && t.lens.buf == h.len.buffer
            && t.lens.at == h.len.at && kind_eq(&t.kind, &h.len.kind) && t.starts.buf == h.starts
            && t.starts.at == h.starts_at {
            proof {
                assert(t.starts == TableAt { buf: h.starts, at: h.starts_at });
                assert(t.lens == TableAt { buf: h.len.buffer, at: h.len.at });
                assert(entry_reads_cell_tables(*a, h, first, cells@[e as int].at));
                assert(finds_from(*a, first));
                reveal(entry_reads_some_store);
            }
            return true;
        }
        e += 1;
    }
    false
}

/// **The check at open, for entry facts**: every paged entry fact of plan `q` reads its lengths and
/// starts in the cells `cells` (`paged_entries_read_stores`), with its batched requests bounded by
/// `rows`. It refuses with `EntryLens` a paged entry fact that has no old-rows guard, or one over
/// other tables or another kind, or that counts the pages that have left with another table than
/// the cells', and also a plan with paged entry facts and no cells.
pub fn open_entry_lens(
    d: &DeploymentData,
    q: usize,
    cells: &[StoreCells],
    requests_param: Option<u64>,
) -> (r: Result<(), PlanPlacesFault>)
    requires
        q < d.plans@.len(),
    ensures
        r is Ok ==> paged_entries_read_stores(*d, q as int, cells@, requests_param),
{
    let en = &d.plans[q].entry;
    let mut x: usize = 0;
    while x < en.len()
        invariant
            q < d.plans@.len(),
            *en == d.plans@[q as int].entry,
            x <= en@.len(),
            forall|x2: int|
                0 <= x2 < x && paged(en@[x2]) ==> #[trigger] entry_reads_some_store(
                    en@[x2],
                    cells@,
                    requests_param,
                ),
        decreases en@.len() - x,
    {
        if !check_entry_lengths(&en[x], cells, requests_param) {
            return Err(PlanPlacesFault::EntryLens);
        }
        x += 1;
    }
    proof {
        reveal(paged_entries_read_stores);
    }
    Ok(())
}

} // verus!
