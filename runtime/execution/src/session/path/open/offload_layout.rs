//! **Finds the plans of the host offload** (`find_offload_plans`), once when the session opens:
//! which plans offload pages and states, which restore them, whether they fit one another
//! (`offload_plans_right`), and which slot of a place in the host cache each of their buffers
//! takes.
//!
//! A deployment that lacks one of these plans, or whose plans do not fit, has none. Then no request
//! is offloaded to the host's memory, and nothing else is lost.
#[cfg(verus_keep_ghost)]
use super::copies::cells_are;
use super::copies::{rest_of, CopyPlanContext, CopyOpened};
use super::host_cache::HostCacheKind;
use super::refusal::NoOffloadPlans;
use super::offload_plans::{
    RestorePlan, HostCacheRead, HostCacheUse, OffloadedPage, OffloadPlan, PagePlans, OffloadPlans,
};
#[cfg(verus_keep_ghost)]
use super::offload_plans::{
    restores_one, has_slot, left_by, pages_right, pairs_right, reads_all, states_right,
    offload_plans_right,
};
use crate::session::path::place::AllocationRangeRequest;
use crate::session::path::take::{PlanTakes, SlotTake};
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::staged_facts::record_states::CellBuffers;
use coral_plan_ir::data::{AssertData, DeploymentData};
use coral_graph_ir::steps::count;
use coral_plan_dataflow::restore_params::restore_params;
use coral_plan_dataflow::host_copies::{
    copies_meet_x, host_cache_fact_x, position_params_x, names_page_x, page_pairs,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::host_copies::{host_cache_fact, names_page};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::restored_unit::by_number;
use coral_plan_dataflow::restored_unit_check::device_unit_param_x;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::page_copies::position_by_param_only;
use coral_plan_dataflow::page_copies::{position_by_param_only_x, CopyAt};
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayoutData;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`

verus! {

/// What the search reads besides the facts of the plans: the caches with the store of each, the
/// block table of each store, the buffers of each of the library's own stores, and the parameters
/// that count rows and picks.
#[derive(Clone, Copy)]
pub(super) struct CopyPlanLookup<'a> {
    pub pools: &'a [(PagedCacheLayoutData, u32)],
    pub cache_stores: &'a [usize],
    pub tables: &'a [usize],
    pub cells: &'a CellBuffers,
    pub counts: (u64, u64),
}

/// `o` holds the same caches, stores, tables, buffers and counts as `x`.
pub(super) open spec fn lookup_matches_context(o: CopyPlanLookup, x: CopyPlanContext) -> bool {
    &&& x.caches.len() == o.pools@.len() && forall|i: int|
        0 <= i < o.pools@.len() ==> #[trigger] x.caches[i] == o.pools@[i].0.den()
    &&& cells_are(x, *o.cells) && x.counts == o.counts
    &&& x.page_stores.len() == o.cache_stores@.len() == o.pools@.len() && forall|i: int|
        0 <= i < o.cache_stores@.len() ==> #[trigger] x.page_stores[i] == o.cache_stores@[i]
    &&& x.tables.len() == o.tables@.len() && forall|k: int|
        0 <= k < o.tables@.len() ==> #[trigger] x.tables[k] == Some(o.tables@[k] as int)
}

/// What determines where the host cache slots are: the slots that each plan's records take, the
/// pieces of each kind of place in the host cache, and the homes that they lie in.
#[derive(Clone, Copy)]
pub struct HostCacheLayout<'a> {
    /// The slots that each plan's records take, by plan.
    pub takes: &'a [PlanTakes],
    /// The kinds of places in the host cache: one for each store of pages, in the order of the
    /// stores, then one for the states if the model keeps any.
    pub kinds: &'a [HostCacheKind],
    /// The homes on the GPUs that the pieces lie in.
    pub homes: &'a [AllocationRangeRequest],
    /// Which stores of pages are read through a window, as verified startup states it.
    pub windows: &'a [bool],
}

/// What a restore plan restores: a page of this store, or a state of this store of the library's
/// own.
#[derive(Clone, Copy)]
enum RestoreContents {
    Pages(usize),
    States(usize),
}

impl RestoreContents {
    /// The store of the pages.
    spec fn store(self) -> Option<int> {
        match self {
            RestoreContents::Pages(k) => Some(k as int),
            RestoreContents::States(_) => None,
        }
    }

    /// The library's own store.
    spec fn own(self) -> Option<usize> {
        match self {
            RestoreContents::Pages(_) => None,
            RestoreContents::States(g) => Some(g),
        }
    }
}

// ---------------------------------------------------------------- One plan out
/// Whether offload plan `o` leaves what restore plan `b` restores, whichever page it is.
fn check_left_by(
    d: &DeploymentData,
    p: &[Option<CopyOpened>],
    o: usize,
    b: usize,
    x: Ghost<CopyPlanContext>,
    steps: &mut u64,
) -> (r: bool)
    requires
        x@.raw == *d && p@.len() == d.plans@.len() && o < p@.len() && b < p@.len(),
    ensures
        r ==> left_by(x@, p@, o as int, b as int),
{
    let n = match &p[o] {
        Some(c) => &c.numbers,
        None => return false,
    };
    if !copies_meet_x(d, b, o, steps) {
        return false;
    }
    let mut i: usize = 0;
    while i < n.pages.len()
        invariant
            p@.len() == d.plans@.len() && o < p@.len() && p@[o as int] is Some && *n
                == p@[o as int]->0.numbers && i <= n.pages@.len(),
            forall|j: int|
                0 <= j < i ==> names_page(
                    *d,
                    o as int,
                    ((#[trigger] n.pages@[j]).row, n.pages@[j].first),
                ),
        decreases n.pages@.len() - i,
    {
        if !names_page_x(d, o, (n.pages[i].row, n.pages[i].first), steps) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(left_by);
    }
    true
}

// ---------------------------------------------------------------- One plan back
/// Whether each value that plan `q` finds by its record's numbers alone is in the host cache and
/// has `positions` positions.
fn check_found_page_size(d: &DeploymentData, q: usize, positions: i64, steps: &mut u64) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> forall|y: int|
            0 <= y < d.plans@[q as int].entry@.len() && position_by_param_only(
                #[trigger] d.plans@[q as int].entry@[y],
            ) ==> host_cache_fact(*d, q as int, d.plans@[q as int].entry@[y])
                && d.plans@[q as int].entry@[y].den()->Stores_view.bounds[0].constant == positions,
{
    let es = &d.plans[q].entry;
    count(steps, es.len() as u64);
    let mut y: usize = 0;
    while y < es.len()
        invariant
            q < d.plans@.len() && *es == d.plans@[q as int].entry && y <= es@.len(),
            forall|i: int|
                0 <= i < y && position_by_param_only(#[trigger] es@[i]) ==> host_cache_fact(
                    *d,
                    q as int,
                    es@[i],
                ) && es@[i].den()->Stores_view.bounds[0].constant == positions,
        decreases es@.len() - y,
    {
        let e = &es[y];
        if position_by_param_only_x(e) {
            let so = match e {
                AssertData::Stores { view, .. } => !view.bounds.is_empty()
                    && view.bounds[0].constant == positions,
                _ => false,
            };
            if !so || !host_cache_fact_x(d, q, e) {
                return false;
            }
            proof {
                reveal(AssertData::den);
                reveal(coral_plan_ir::data::ViewData::den);
                assert(e.den()->Stores_view.bounds[0] == e->Stores_view.bounds@[0].den());
            }
        }
        y += 1;
    }
    true
}

/// Cache `i` belongs to store `of`.
spec fn is_of(x: CopyPlanContext, i: int, of: Option<usize>) -> bool {
    of matches Some(k) && x.page_stores[i] == k
}

/// Whether plan `q` states by its record's numbers what it leaves in each buffer of the caches of
/// store `of`, and in no buffer of another cache, and each page of these caches has `positions`
/// positions. With `None` it does so for no cache.
fn check_caches_left(
    d: &DeploymentData,
    q: usize,
    o: CopyPlanLookup,
    of: Option<usize>,
    positions: i64,
    x: Ghost<CopyPlanContext>,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len() && lookup_matches_context(o, x@),
    ensures
        r ==> forall|i: int|
            0 <= i < x@.caches.len() ==> by_number(
                *d,
                q as int,
                (#[trigger] x@.caches[i]).layout.pool.0,
            ) == is_of(x@, i, of) && (is_of(x@, i, of) ==> x@.caches[i].rows_per_page == positions),
{
    let mut i: usize = 0;
    while i < o.pools.len()
        invariant
            q < d.plans@.len() && lookup_matches_context(o, x@) && i <= o.pools@.len(),
            forall|j: int|
                0 <= j < i ==> by_number(*d, q as int, (#[trigger] x@.caches[j]).layout.pool.0)
                    == is_of(x@, j, of) && (is_of(x@, j, of) ==> x@.caches[j].rows_per_page
                    == positions),
        decreases o.pools@.len() - i,
    {
        let c = &o.pools[i].0;
        assert(x@.caches[i as int] == c.den() && x@.page_stores[i as int]
            == o.cache_stores@[i as int]);
        let its = match of {
            Some(k) => o.cache_stores[i] == k,
            None => false,
        };
        let so = match device_unit_param_x(d, q, c.layout.pool.0, steps) {
            Some(None) => !its,
            Some(Some(_)) => its && c.rows_per_page == positions,
            None => false,
        };
        if !so {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether plan `q` states by its record's numbers what it leaves in each buffer of the library's
/// own store `one`, and in no buffer of another. With `None` it does so for no store.
fn check_state_buffers_left(
    d: &DeploymentData,
    q: usize,
    o: CopyPlanLookup,
    one: Option<usize>,
    x: Ghost<CopyPlanContext>,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len() && lookup_matches_context(o, x@),
    ensures
        r ==> forall|g: int, i: int|
            0 <= g < x@.state_store_count && 0 <= i < (x@.state_store_buffers)(g).len()
                ==> by_number(*d, q as int, #[trigger] (x@.state_store_buffers)(g)[i] as nat) == (
            one == Some(g as usize)),
{
    let cells = o.cells;
    let mut g: usize = 0;
    while g < cells.rows()
        invariant
            q < d.plans@.len() && g <= cells@.len(),
            forall|h: int, i: int|
                0 <= h < g && 0 <= i < cells@[h].len() ==> by_number(
                    *d,
                    q as int,
                    #[trigger] cells@[h][i] as nat,
                ) == (one == Some(h as usize)),
        decreases cells@.len() - g,
    {
        let row = cells.row(g);
        let own = match one {
            Some(s) => s == g,
            None => false,
        };
        let mut j: usize = 0;
        while j < row.len()
            invariant
                q < d.plans@.len() && g < cells@.len() && j <= row@.len() && row@
                    == cells@[g as int] && own == (one == Some(g)),
                forall|i: int|
                    0 <= i < j ==> by_number(*d, q as int, #[trigger] cells@[g as int][i] as nat)
                        == own,
            decreases row@.len() - j,
        {
            let so = match device_unit_param_x(d, q, row[j], steps) {
                Some(None) => !own,
                Some(Some(_)) => own,
                None => false,
            };
            if !so {
                return false;
            }
            j += 1;
        }
        g += 1;
    }
    true
}

/// Whether the three parameters are distinct and among the plan's `n`, and none of them counts rows
/// or picks.
fn check_params_distinct(k: CopyAt, n: usize, counts: (u64, u64)) -> (r: bool)
    ensures
        r ==> k.device_unit < n && k.row < n && k.first < n && k.device_unit != k.row
            && k.device_unit != k.first && k.row != k.first && super::copies::counts_apart(
            k,
            counts,
        ) && k.row != counts.0 && k.row != counts.1,
{
    let n = n as u64;
    let inside = k.device_unit < n && k.row < n && k.first < n;
    let three = k.device_unit != k.row && k.device_unit != k.first && k.row != k.first;
    inside && three && k.first != counts.0 && k.device_unit != counts.0 && k.row != counts.0
        && k.first != counts.1 && k.device_unit != counts.1 && k.row != counts.1
}

// ---------------------------------------------------------------- Which slot
/// The page that plan `o` leaves in each of its buffers, according to its exit facts about
/// offloaded values. `None`: the facts state two pages of one buffer.
fn pages_of(d: &DeploymentData, o: usize, pages: &[CopyAt], steps: &mut u64) -> (r: Option<
    Vec<Option<u32>>,
>)
    requires
        o < d.plans@.len(),
{
    let mut r: Vec<Option<u32>> = vec![None; d.plans[o].frame.buffers.len()];
    let xs = &d.plans[o].exit;
    count(steps, xs.len() as u64);
    let mut last: usize = 0;
    let mut y: usize = 0;
    while y < xs.len()
        invariant
            o < d.plans@.len() && *xs == d.plans@[o as int].exit && y <= xs@.len(),
        decreases xs@.len() - y,
    {
        let e = &xs[y];
        if host_cache_fact_x(d, o, e) {
            if let (AssertData::Stores { view, .. }, Some(n)) = (e, position_params_x(e)) {
                // The facts of a page are next to each other, so the page of the last fact is tried
                // first.
                if !(last < pages.len() && pages[last].row == n.0 && pages[last].first == n.1) {
                    last = 0;
                    while last < pages.len() && !(pages[last].row == n.0 && pages[last].first
                        == n.1)
                        invariant
                            last <= pages@.len(),
                        decreases pages@.len() - last,
                    {
                        last += 1;
                    }
                }
                if last < pages.len() && last <= u32::MAX as usize && !view.cells.is_empty()
                    && view.cells[0].buffer.0 < r.len() as u64 {
                    let b = view.cells[0].buffer.0 as usize;
                    if let Some(other) = r[b] {
                        if other != last as u32 {
                            return None;
                        }
                    }
                    r[b] = Some(last as u32);
                }
            }
        }
        y += 1;
    }
    Some(r)
}

/// The next piece on GPU `t.gpu` that has the length of `t` and that this page has not used, as the
/// number of that GPU's pieces before it.
fn piece_for(
    t: &SlotTake,
    pieces: &[(usize, u64)],
    homes: &[AllocationRangeRequest],
    used: Vec<bool>,
) -> (r: (Option<usize>, Vec<bool>))
    requires
        used@.len() == pieces@.len(),
    ensures
        r.1@.len() == pieces@.len(),
{
    let mut used = used;
    let (mut j, mut n): (usize, usize) = (0, 0);
    while j < pieces.len()
        invariant
            n <= j <= pieces@.len() && used@.len() == pieces@.len(),
        decreases pieces@.len() - j,
    {
        let (home, bytes) = pieces[j];
        if home < homes.len() && homes[home].device == t.gpu {
            if bytes == t.len && !used[j] {
                used[j] = true;
                return (Some(n), used);
            }
            n += 1;
        }
        j += 1;
    }
    (None, used)
}

/// `named`, with the buffers marked too that the facts `xs` are about.
fn with_named(xs: &[AssertData], named: Vec<bool>, steps: &mut u64) -> (r: Vec<bool>)
    ensures
        r@.len() == named@.len(),
{
    let ghost n = named@.len();
    let mut r = named;
    count(steps, xs.len() as u64);
    let mut y: usize = 0;
    while y < xs.len()
        invariant
            r@.len() == n,
        decreases xs@.len() - y,
    {
        if let AssertData::Stores { view, .. } = &xs[y] {
            if !view.cells.is_empty() && view.cells[0].buffer.0 < r.len() as u64 {
                r[view.cells[0].buffer.0 as usize] = true;
            }
        }
        y += 1;
    }
    r
}

/// The first copy of plan `q` for which no fact of the plan states what it moves, as its buffer in
/// the host's memory.
fn find_undescribed_copy(d: &DeploymentData, q: usize, takes: &[SlotTake], steps: &mut u64) -> (r:
    Option<u64>)
    requires
        q < d.plans@.len(),
{
    let none: Vec<bool> = vec![false; d.plans[q].frame.buffers.len()];
    let named = with_named(d.plans[q].entry.as_slice(), none, steps);
    let named = with_named(d.plans[q].exit.as_slice(), named, steps);
    let mut i: usize = 0;
    while i < takes.len()
        decreases takes@.len() - i,
    {
        let b = takes[i].buffer;
        if !(b < named.len() as u64 && named[b as usize]) {
            return Some(b);
        }
        i += 1;
    }
    None
}

/// **Checks that a fact states what each copy of the offload and restore plans moves.** `copies`:
/// which plans those are.
///
/// # Errors
///
/// The first copy for which none does.
pub(super) fn all_said(
    d: &DeploymentData,
    copies: &[bool],
    f: HostCacheLayout,
    steps: &mut u64,
) -> (r: Result<(), NoOffloadPlans>)
    requires
        copies@.len() == d.plans@.len(),
{
    let mut q: usize = 0;
    while q < copies.len() && q < f.takes.len()
        invariant
            copies@.len() == d.plans@.len(),
        decreases copies@.len() - q,
    {
        if copies[q] {
            if let Some(buffer) = find_undescribed_copy(d, q, f.takes[q].takes.as_slice(), steps) {
                return Err(NoOffloadPlans::UndescribedCopy { plan: q as u64, buffer });
            }
        }
        q += 1;
    }
    Ok(())
}

/// **Which piece of which page each copy of plan `o` takes**, in the order of the plan's copies.
/// `None`: some copy belongs to no page, or its GPU has no piece of its length left.
fn uses_of(
    d: &DeploymentData,
    o: usize,
    pages: &[CopyAt],
    by: (&[SlotTake], &HostCacheKind, &[AllocationRangeRequest]),
    steps: &mut u64,
) -> (r: Option<Vec<HostCacheUse>>)
    requires
        o < d.plans@.len(),
{
    let (takes, kind, homes) = by;
    let pieces = kind.pieces();
    let of = pages_of(d, o, pages, steps)?;
    let mut used: Vec<Vec<bool>> = Vec::with_capacity(pages.len());
    while used.len() < pages.len()
        invariant
            used@.len() <= pages@.len() && forall|i: int|
                0 <= i < used@.len() ==> (#[trigger] used@[i])@.len() == pieces@.len(),
        decreases pages@.len() - used@.len(),
    {
        used.push(vec![false; pieces.len()]);
    }
    let mut r: Vec<HostCacheUse> = Vec::with_capacity(takes.len());
    let mut i: usize = 0;
    while i < takes.len()
        invariant
            i <= takes@.len() && forall|i: int|
                0 <= i < used@.len() ==> (#[trigger] used@[i])@.len() == pieces@.len(),
        decreases takes@.len() - i,
    {
        let t = &takes[i];
        if !t.is_outbox || t.buffer >= of.len() as u64 {
            return None;
        }
        let page = of[t.buffer as usize]?;
        if page as usize >= used.len() {
            return None;
        }
        count(steps, pieces.len() as u64);
        let row = used.remove(page as usize);
        let (piece, row) = piece_for(t, pieces, homes, row);
        used.insert(page as usize, row);
        r.push(HostCacheUse { buffer: t.buffer, gpu: t.gpu, page, piece: piece? });
        i += 1;
    }
    Some(r)
}

/// The partner of `x` in the pairs `m`.
fn find_pair(m: &[(u64, u64)], x: u64) -> (r: Option<u64>) {
    let mut i: usize = 0;
    while i < m.len()
        invariant
            i <= m@.len(),
        decreases m@.len() - i,
    {
        if m[i].0 == x {
            return Some(m[i].1);
        }
        i += 1;
    }
    None
}

/// Decides `reads_all`.
fn check_reads_all(pairs: &[(u64, u64)], l: &[HostCacheRead]) -> (r: bool)
    ensures
        r ==> reads_all(pairs@, l@),
{
    let mut j: usize = 0;
    while j < pairs.len()
        invariant
            j <= pairs@.len(),
            forall|i: int| 0 <= i < j ==> has_slot(l@, #[trigger] pairs@[i]),
        decreases pairs@.len() - j,
    {
        let mut n: usize = 0;
        while n < l.len() && !(l[n].buffer == pairs[j].0 && l[n].offload_buffer == pairs[j].1)
            invariant
                n <= l@.len() && j < pairs@.len(),
            decreases l@.len() - n,
        {
            n += 1;
        }
        if n == l.len() {
            return false;
        }
        assert(has_slot(l@, pairs@[j as int])) by {
            reveal(has_slot);
            assert(l@[n as int].buffer == pairs@[j as int].0 && l@[n as int].offload_buffer
                == pairs@[j as int].1);
        }
        j += 1;
    }
    proof {
        reveal(reads_all);
    }
    true
}

/// **The slots that a record of a restore plan reads** in a place that page `at` of an offload plan
/// filled: for each of its copies `takes`, in their order, the piece of the buffer that is paired
/// with the copy's own. `None`: the plans' facts give no pair for a copy.
fn reads_of(
    pairs: &[(u64, u64)],
    at: u32,
    uses: &[HostCacheUse],
    takes: &[SlotTake],
    steps: &mut u64,
) -> (r: Option<Vec<HostCacheRead>>)
    ensures
        r matches Some(l) ==> reads_all(pairs@, l@),
{
    let mut l: Vec<HostCacheRead> = Vec::with_capacity(takes.len());
    let mut i: usize = 0;
    while i < takes.len()
        invariant
            i <= takes@.len(),
        decreases takes@.len() - i,
    {
        let t = &takes[i];
        let from = find_pair(pairs, t.buffer)?;
        let mut u: usize = 0;
        while u < uses.len() && !(uses[u].buffer == from && uses[u].page == at)
            invariant
                u <= uses@.len(),
            decreases uses@.len() - u,
        {
            u += 1;
        }
        count(steps, u as u64);
        // The value is restored to the GPU that it was offloaded from, so its slot is among the
        // slots of that GPU.
        if t.is_outbox || u == uses.len() || uses[u].gpu != t.gpu {
            return None;
        }
        l.push(
            HostCacheRead {
                buffer: t.buffer,
                gpu: t.gpu,
                piece: uses[u].piece,
                offload_buffer: from,
            },
        );
        i += 1;
    }
    if check_reads_all(pairs, l.as_slice()) {
        Some(l)
    } else {
        None
    }
}

// ---------------------------------------------------------------- The plan back with those out
/// Plan `q` is one of `outs`.
spec fn among(outs: Seq<OffloadPlan>, q: usize) -> bool {
    exists|n: int| 0 <= n < outs.len() && (#[trigger] outs[n]).plan == q
}

/// For each page of the plans `outs`, which of its buffers hold what the buffers of plan `q` find.
/// `by`: the plan `q`, the rows of a page, and `outs`.
fn lefts(
    d: &DeploymentData,
    p: &[Option<CopyOpened>],
    by: (usize, i64, &[OffloadPlan]),
    f: SlotsBy,
    takes: &[SlotTake],
    x: Ghost<CopyPlanContext>,
    steps: &mut u64,
) -> (r: Option<Vec<OffloadedPage>>)
    requires
        x@.raw == *d && p@.len() == d.plans@.len() && by.0 < d.plans@.len(),
    ensures
        r matches Some(l) ==> forall|b: RestorePlan, i: int|
            b.plan == by.0 && b.positions == by.1 && 0 <= i < l@.len() ==> #[trigger] pairs_right(
                x@,
                p@,
                b,
                l@[i],
            ),
        r matches Some(l) ==> forall|i: int|
            0 <= i < l@.len() ==> among(by.2@, (#[trigger] l@[i]).plan),
{
    let (q, positions, outs) = by;
    let mut l: Vec<OffloadedPage> = Vec::new();
    let mut n: usize = 0;
    while n < outs.len()
        invariant
            x@.raw == *d && p@.len() == d.plans@.len() && q < d.plans@.len() && n <= outs@.len(),
            forall|b: RestorePlan, i: int|
                b.plan == q && b.positions == positions && 0 <= i < l@.len()
                    ==> #[trigger] pairs_right(x@, p@, b, l@[i]),
            forall|i: int| 0 <= i < l@.len() ==> among(outs@, (#[trigger] l@[i]).plan),
        decreases outs@.len() - n,
    {
        let o = outs[n].plan;
        if o >= p.len() || o >= f.uses.rows() {
            return None;
        }
        let c = match &p[o] {
            Some(c) => &c.numbers,
            None => return None,
        };
        if c.rows != positions {
            return None;
        }
        if c.pages.len() > u32::MAX as usize {
            return None;
        }
        let mut at: usize = 0;
        while at < c.pages.len()
            invariant
                x@.raw == *d && p@.len() == d.plans@.len() && q < d.plans@.len() && o < p@.len()
                    && o < f.uses@.len() && at <= c.pages@.len() <= u32::MAX,
                p@[o as int] is Some && *c == p@[o as int]->0.numbers && c.rows == positions,
                forall|b: RestorePlan, i: int|
                    b.plan == q && b.positions == positions && 0 <= i < l@.len()
                        ==> #[trigger] pairs_right(x@, p@, b, l@[i]),
                n < outs@.len() && outs@[n as int].plan == o,
                forall|i: int| 0 <= i < l@.len() ==> among(outs@, (#[trigger] l@[i]).plan),
            decreases c.pages@.len() - at,
        {
            let k = c.pages[at];
            let pairs = page_pairs(d, q, o, (k.row, k.first), steps)?;
            let reads = reads_of(pairs.as_slice(), at as u32, f.uses.row(o), takes, steps)?;
            let one = OffloadedPage { plan: o, page: at as u32, pairs, reads };
            let ghost before = l@;
            l.push(one);
            proof {
                assert forall|b: RestorePlan, i: int|
                    b.plan == q && b.positions == positions && 0 <= i
                        < l@.len() implies #[trigger] pairs_right(x@, p@, b, l@[i]) by {
                    if i < before.len() {
                        assert(l@[i] == before[i]);
                    } else {
                        assert(l@[i] == one);
                        reveal(pairs_right);
                    }
                }
                assert(among(outs@, one.plan));
                assert forall|i: int| 0 <= i < l@.len() implies among(
                    outs@,
                    (#[trigger] l@[i]).plan,
                ) by {
                    if i < before.len() {
                        assert(l@[i] == before[i]);
                    }
                }
            }
            at += 1;
        }
        n += 1;
    }
    Some(l)
}

/// The slot of a place in the host cache that each buffer of the offload plans takes, by plan, and
/// the slots that each plan's records take.
#[derive(Clone, Copy)]
struct SlotsBy<'a> {
    uses: &'a Ragged<HostCacheUse>,
    takes: &'a [PlanTakes],
}

/// **What plan `q` restores**: one page or one state of what `by.3` names. `None`: it restores no
/// such thing, or not what the plans `outs` leave.
fn build_restore_plan(
    d: &DeploymentData,
    p: &[Option<CopyOpened>],
    o: CopyPlanLookup,
    by: (usize, i64, &[OffloadPlan], RestoreContents),
    f: SlotsBy,
    x: Ghost<CopyPlanContext>,
    steps: &mut u64,
) -> (r: Option<RestorePlan>)
    requires
        x@.raw == *d && p@.len() == d.plans@.len() && by.0 < d.plans@.len()
            && lookup_matches_context(o, x@) && 0 < by.1 && (by.3 is States ==> by.1 == 1),
    ensures
        r matches Some(b) ==> b.plan == by.0 && b.positions == by.1 && restores_one(
            x@,
            p@,
            b,
            by.3.store(),
        ) && forall|i: int|
            0 <= i < b.offloaded_pages@.len() ==> among(
                by.2@,
                (#[trigger] b.offloaded_pages@[i]).plan,
            ),
        r is Some && by.3 is States ==> forall|g: int, i: int|
            0 <= g < x@.state_store_count && 0 <= i < (x@.state_store_buffers)(g).len()
                ==> by_number(*d, by.0 as int, #[trigger] (x@.state_store_buffers)(g)[i] as nat)
                == (by.3.own() == Some(g as usize)),
{
    let (q, positions, outs, kept) = by;
    let (of, one) = match kept {
        RestoreContents::Pages(k) => (Some(k), None),
        RestoreContents::States(g) => (None, Some(g)),
    };
    let at = restore_params(d, q, steps)?;
    let rest = rest_of(d, q, o.counts);
    let fits = check_params_distinct(at, rest.len(), o.counts) && rest[at.row as usize] == 0
        && check_found_page_size(d, q, positions, steps) && check_caches_left(
        d,
        q,
        o,
        of,
        positions,
        x,
        steps,
    ) && check_state_buffers_left(d, q, o, one, x, steps);
    if !fits {
        return None;
    }
    if q >= f.takes.len() {
        return None;
    }
    let left = lefts(d, p, (q, positions, outs), f, f.takes[q].takes.as_slice(), x, steps)?;
    let b = RestorePlan { plan: q, position_params: at, rest, positions, offloaded_pages: left };
    proof {
        reveal(restores_one);
        assert forall|i: int| 0 <= i < b.offloaded_pages@.len() implies pairs_right(
            x@,
            p@,
            b,
            #[trigger] b.offloaded_pages@[i],
        ) by {
            assert(b.offloaded_pages@[i] == left@[i]);
        }
    }
    Some(b)
}

// ---------------------------------------------------------------- All of them
/// The list is in increasing order of the number of pages.
#[verifier::opaque]
spec fn rising(l: Seq<OffloadPlan>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < l.len() ==> (#[trigger] l[i]).pages < (#[trigger] l[j]).pages
}

/// The list stays in order if a plan is inserted at its place.
proof fn lemma_rising_with(l: Seq<OffloadPlan>, i: int, o: OffloadPlan)
    requires
        rising(l) && 0 <= i <= l.len(),
        0 < i ==> l[i - 1].pages < o.pages,
        i < l.len() ==> o.pages < l[i].pages,
    ensures
        rising(l.insert(i, o)),
{
    reveal(rising);
    let m = l.insert(i, o);
    assert forall|a: int, b: int| 0 <= a < b < m.len() implies (#[trigger] m[a]).pages < (
    #[trigger] m[b]).pages by {
        if b < i {
            assert(m[a] == l[a] && m[b] == l[b]);
        } else if b == i {
            assert(m[a] == l[a]);
            assert(a == i - 1 || l[a].pages < l[i - 1].pages);
        } else if a < i {
            assert(m[a] == l[a] && m[b] == l[b - 1]);
        } else if a == i {
            assert(m[b] == l[b - 1]);
            assert(b - 1 == i || l[i].pages < l[b - 1].pages);
        } else {
            assert(m[a] == l[a - 1] && m[b] == l[b - 1]);
        }
    }
}

/// The list with one plan inserted holds that plan and otherwise only what it held.
proof fn lemma_one_more(l: Seq<OffloadPlan>, i: int, o: OffloadPlan)
    requires
        0 <= i <= l.len(),
    ensures
        forall|x: OffloadPlan| #[trigger] l.insert(i, o).contains(x) ==> x == o || l.contains(x),
{
    let m = l.insert(i, o);
    assert forall|x: OffloadPlan| #[trigger] m.contains(x) implies x == o || l.contains(x) by {
        let a = choose|a: int| 0 <= a < m.len() && m[a] == x;
        if a < i {
            assert(l[a] == x);
        } else if a > i {
            assert(l[a - 1] == x);
        }
    }
}

/// Inserts plan `o` into the list, unless a plan there takes as many pages.
fn insert_offload_plan(l: &mut Vec<OffloadPlan>, o: OffloadPlan)
    requires
        rising(old(l)@),
    ensures
        rising(final(l)@) && forall|x: OffloadPlan| #[trigger]
            final(l)@.contains(x) ==> x == o || old(l)@.contains(x),
{
    let ghost was = l@;
    let mut i: usize = 0;
    while i < l.len() && l[i].pages < o.pages
        invariant
            l@ == was && i <= l@.len() && (0 < i ==> l@[i - 1].pages < o.pages),
        decreases l@.len() - i,
    {
        i += 1;
    }
    if i == l.len() || l[i].pages != o.pages {
        l.insert(i, o);
        proof {
            lemma_rising_with(was, i as int, o);
            lemma_one_more(was, i as int, o);
        }
    }
}

/// The offload plans for pages of the store with block table `of`, ordered by the number of pages,
/// one for each number; with `None`, those for a state.
fn outs_of(p: &[Option<CopyOpened>], of: Option<usize>) -> (r: Vec<OffloadPlan>)
    ensures
        outs_right(p@, r@, of),
{
    let mut r: Vec<OffloadPlan> = Vec::new();
    proof {
        reveal(rising);
    }
    let mut o: usize = 0;
    while o < p.len()
        invariant
            o <= p@.len() && rising(r@) && forall|x: OffloadPlan| #[trigger]
                r@.contains(x) ==> out_right(p@, x, of),
        decreases p@.len() - o,
    {
        if let Some(c) = &p[o] {
            let n = c.numbers.pages.len();
            let its = match of {
                Some(t) => !c.numbers.caches.is_empty() && c.store_or_table == t,
                None => c.numbers.caches.is_empty() && n == 1,
            };
            if n > 0 && its {
                insert_offload_plan(&mut r, OffloadPlan { plan: o, pages: n });
            }
        }
        o += 1;
    }
    proof {
        assert forall|i: int| 0 <= i < r@.len() implies out_right(p@, #[trigger] r@[i], of) by {
            assert(r@.contains(r@[i]));
        }
    }
    r
}

/// The plans of the list offload only pages of this store, or only a state, in increasing order of
/// the number of pages.
spec fn outs_right(p: Seq<Option<CopyOpened>>, l: Seq<OffloadPlan>, of: Option<usize>) -> bool {
    rising(l) && forall|i: int| 0 <= i < l.len() ==> out_right(p, #[trigger] l[i], of)
}

/// Plan `o.plan` offloads `o.pages` pages of the store with block table `of`, or with `None` one
/// state.
spec fn out_right(p: Seq<Option<CopyOpened>>, o: OffloadPlan, of: Option<usize>) -> bool {
    &&& o.plan < p.len() && p[o.plan as int] is Some && 0 < o.pages
        == p[o.plan as int]->0.numbers.pages@.len()
    &&& (p[o.plan as int]->0.numbers.caches@.len() == 0) == (of is None) && (of matches Some(t)
        ==> p[o.plan as int]->0.store_or_table == t) && (of is None ==> o.pages == 1)
}

/// Whether each of `outs` leaves what plan `by.0` restores, in pages of `by.1` rows.
fn check_all_left_by(
    d: &DeploymentData,
    p: &[Option<CopyOpened>],
    outs: &[OffloadPlan],
    by: (usize, i64),
    x: Ghost<CopyPlanContext>,
    steps: &mut u64,
) -> (r: bool)
    requires
        x@.raw == *d && p@.len() == d.plans@.len() && by.0 < p@.len() && forall|i: int|
            0 <= i < outs@.len() ==> (#[trigger] outs@[i]).plan < p@.len()
                && p@[outs@[i].plan as int] is Some,
    ensures
        r ==> forall|i: int|
            0 <= i < outs@.len() ==> left_by(x@, p@, (#[trigger] outs@[i]).plan as int, by.0 as int)
                && p@[outs@[i].plan as int]->0.numbers.rows == by.1,
{
    let mut i: usize = 0;
    while i < outs.len()
        invariant
            x@.raw == *d && p@.len() == d.plans@.len() && by.0 < p@.len() && i <= outs@.len(),
            forall|i: int|
                0 <= i < outs@.len() ==> (#[trigger] outs@[i]).plan < p@.len()
                    && p@[outs@[i].plan as int] is Some,
            forall|j: int|
                0 <= j < i ==> left_by(x@, p@, (#[trigger] outs@[j]).plan as int, by.0 as int)
                    && p@[outs@[j].plan as int]->0.numbers.rows == by.1,
        decreases outs@.len() - i,
    {
        let o = outs[i].plan;
        let positions = match &p[o] {
            Some(c) => c.numbers.rows,
            None => return false,
        };
        if positions != by.1 || !check_left_by(d, p, o, by.0, x, steps) {
            return false;
        }
        i += 1;
    }
    true
}

/// The kind of places in the host cache that plan `q` fills: the index of the list of `outs` that
/// contains it. `None`: no list does.
fn kind_of(outs: &Ragged<OffloadPlan>, q: usize) -> (k: Option<usize>) {
    let mut k: usize = 0;
    while k < outs.rows()
        decreases outs@.len() - k,
    {
        let l = outs.row(k);
        let mut i: usize = 0;
        while i < l.len()
            decreases l@.len() - i,
        {
            if l[i].plan == q {
                return Some(k);
            }
            i += 1;
        }
        k += 1;
    }
    None
}

/// The slots of the offload plans, each at the index of its plan. `Err`: the plan that has a copy
/// without a slot. `outs`: by kind of places in the host cache, the plans that fill them.
fn uses_by(
    d: &DeploymentData,
    p: &[Option<CopyOpened>],
    outs: &Ragged<OffloadPlan>,
    f: HostCacheLayout,
    steps: &mut u64,
) -> (r: Result<Ragged<HostCacheUse>, NoOffloadPlans>)
    requires
        p@.len() == d.plans@.len(),
    ensures
        r matches Ok(u) ==> u@.len() == d.plans@.len(),
{
    let mut uses: Ragged<HostCacheUse> = Ragged::with_capacity(p.len(), 0);
    while uses.rows() < p.len()
        invariant
            p@.len() == d.plans@.len() && uses@.len() <= p@.len(),
        decreases p@.len() - uses@.len(),
    {
        let q = uses.rows();
        if let Some(kind) = kind_of(outs, q) {
            if kind >= f.kinds.len() {
                return Err(NoOffloadPlans::Kinds { kinds: f.kinds.len() });
            }
            if q >= f.takes.len() {
                return Err(NoOffloadPlans::Piece { plan: q });
            }
            let of = match &p[q] {
                Some(c) => uses_of(
                    d,
                    q,
                    c.numbers.pages.as_slice(),
                    (f.takes[q].takes.as_slice(), &f.kinds[kind], f.homes),
                    steps,
                ),
                None => None,
            };
            match of {
                Some(u) => uses.append_row(u),
                None => return Err(NoOffloadPlans::Piece { plan: q }),
            }
        } else {
            uses.open_row();
        }
    }
    Ok(uses)
}

/// The first plan that restores what `by.1` leaves, in pages of `by.0` rows.
fn first_back(
    d: &DeploymentData,
    p: &[Option<CopyOpened>],
    o: CopyPlanLookup,
    by: (i64, &[OffloadPlan], RestoreContents),
    f: SlotsBy,
    x: Ghost<CopyPlanContext>,
    steps: &mut u64,
) -> (r: Option<RestorePlan>)
    requires
        x@.raw == *d && p@.len() == d.plans@.len() && lookup_matches_context(o, x@) && 0 < by.0 && (
        by.2 is States ==> by.0 == 1),
        forall|i: int|
            0 <= i < by.1@.len() ==> (#[trigger] by.1@[i]).plan < p@.len()
                && p@[by.1@[i].plan as int] is Some,
    ensures
        r matches Some(b) ==> {
            &&& b.positions == by.0 && b.plan < p@.len() && restores_one(x@, p@, b, by.2.store())
            &&& forall|i: int|
                0 <= i < b.offloaded_pages@.len() ==> among(
                    by.1@,
                    (#[trigger] b.offloaded_pages@[i]).plan,
                )
            &&& forall|i: int|
                0 <= i < by.1@.len() ==> left_by(
                    x@,
                    p@,
                    (#[trigger] by.1@[i]).plan as int,
                    b.plan as int,
                ) && p@[by.1@[i].plan as int]->0.numbers.rows == by.0
            &&& by.2 is States ==> forall|g: int, i: int|
                0 <= g < x@.state_store_count && 0 <= i < (x@.state_store_buffers)(g).len()
                    ==> by_number(
                    *d,
                    b.plan as int,
                    #[trigger] (x@.state_store_buffers)(g)[i] as nat,
                ) == (by.2.own() == Some(g as usize))
        },
{
    let mut q: usize = 0;
    while q < p.len()
        invariant
            x@.raw == *d && p@.len() == d.plans@.len() && lookup_matches_context(o, x@) && 0 < by.0
                && (by.2 is States ==> by.0 == 1) && q <= p@.len(),
            forall|i: int|
                0 <= i < by.1@.len() ==> (#[trigger] by.1@[i]).plan < p@.len()
                    && p@[by.1@[i].plan as int] is Some,
        decreases p@.len() - q,
    {
        // An offload plan restores nothing, and a plan that shares no value with the first of these
        // offload plans does not restore for any of them.
        if p[q].is_none() && !by.1.is_empty() && copies_meet_x(d, q, by.1[0].plan, steps) {
            if let Some(b) = build_restore_plan(d, p, o, (q, by.0, by.1, by.2), f, x, steps) {
                if check_all_left_by(d, p, by.1, (q, by.0), x, steps) {
                    return Some(b);
                }
            }
        }
        q += 1;
    }
    None
}

/// The number of the library's own stores that have a buffer on the GPUs. A store of the library
/// that no plan keeps has none.
fn count_state_stores(cells: &CellBuffers) -> (n: usize) {
    let (mut n, mut g): (usize, usize) = (0, 0);
    while g < cells.rows()
        invariant
            n <= g <= cells@.len(),
        decreases cells@.len() - g,
    {
        if !cells.row(g).is_empty() {
            n += 1;
        }
        g += 1;
    }
    n
}

/// What a plan for kind `k` of places in the host cache offloads: pages of the store with that
/// block table, or, for a `k` past all of `tables`, a state.
spec fn block_table_of_kind(tables: Seq<usize>, k: int) -> Option<usize> {
    if k < tables.len() {
        Some(tables[k])
    } else {
        None
    }
}

/// By kind of places in the host cache, the plans that fill them: one list for each store of pages,
/// whose block tables are `tables`, and a last one for the states if `recurrent_states`. No list is
/// empty.
fn outs_by(p: &[Option<CopyOpened>], tables: &[usize], recurrent_states: bool) -> (r: Result<
    Ragged<OffloadPlan>,
    NoOffloadPlans,
>)
    requires
        tables@.len() < usize::MAX,
    ensures
        r matches Ok(l) ==> l@.len() == tables@.len() + (if recurrent_states {
            1int
        } else {
            0
        }) && forall|k: int|
            0 <= k < l@.len() ==> (#[trigger] l@[k]).len() > 0 && outs_right(
                p@,
                l@[k],
                block_table_of_kind(tables@, k),
            ),
{
    // If the model keeps no states, no slot is needed for a plan that offloads one.
    let n = if recurrent_states {
        tables.len() + 1
    } else {
        tables.len()
    };
    let mut l: Ragged<OffloadPlan> = Ragged::with_capacity(n, 0);
    while l.rows() < n
        invariant
            l@.len() <= n && n == tables@.len() + (if recurrent_states {
                1int
            } else {
                0
            }),
            forall|k: int|
                0 <= k < l@.len() ==> (#[trigger] l@[k]).len() > 0 && outs_right(
                    p@,
                    l@[k],
                    block_table_of_kind(tables@, k),
                ),
        decreases n - l@.len(),
    {
        let k = l.rows();
        let (of, store) = if k < tables.len() {
            (Some(tables[k]), Some(k))
        } else {
            (None, None)
        };
        let one = outs_of(p, of);
        if one.is_empty() {
            return Err(NoOffloadPlans::Out { store });
        }
        l.append_row(one);
    }
    Ok(l)
}

/// A plan of the list offloads pages of the list's store.
proof fn lemma_among_right(p: Seq<Option<CopyOpened>>, l: Seq<OffloadPlan>, table: usize, q: usize)
    requires
        outs_right(p, l, Some(table)) && among(l, q),
    ensures
        p[q as int]->0.store_or_table == table,
{
    let n = choose|n: int| 0 <= n < l.len() && (#[trigger] l[n]).plan == q;
    assert(out_right(p, l[n], Some(table)));
}

/// **The plans for the pages of store `of.0`**, whose block table is `of.1`: the plans `of.2`
/// offload them, and the first plan that restores what they leave is the restore plan.
fn page_plans(
    d: &DeploymentData,
    p: &[Option<CopyOpened>],
    o: CopyPlanLookup,
    of: (usize, usize, Vec<OffloadPlan>),
    f: SlotsBy,
    x: Ghost<CopyPlanContext>,
    steps: &mut u64,
) -> (t: Result<PagePlans, NoOffloadPlans>)
    requires
        x@.raw == *d && p@.len() == d.plans@.len() && lookup_matches_context(o, x@)
            && x@.tables[of.0 as int] == Some(of.1 as int) && of.2@.len() > 0 && outs_right(
            p@,
            of.2@,
            Some(of.1),
        ),
    ensures
        t matches Ok(t) ==> pages_right(x@, p@, of.0 as int, t),
{
    let (k, table, out) = of;
    let positions = match &p[out[0].plan] {
        Some(c) => c.numbers.rows,
        None => return Err(NoOffloadPlans::Out { store: Some(k) }),
    };
    if positions <= 0 {
        return Err(NoOffloadPlans::Out { store: Some(k) });
    }
    let Some(back) = first_back(
        d,
        p,
        o,
        (positions, out.as_slice(), RestoreContents::Pages(k)),
        f,
        x,
        steps,
    ) else {
        return Err(NoOffloadPlans::Back { store: Some(k) });
    };
    let t = PagePlans { table, offload: out, restore: back };
    proof {
        reveal(pages_right);
        reveal(rising);
        assert forall|i: int| 0 <= i < t.offload@.len() implies {
            let o = #[trigger] t.offload@[i];
            &&& left_by(x@, p@, o.plan as int, t.restore.plan as int) && 0 < o.pages
                == p@[o.plan as int]->0.numbers.pages@.len()
            &&& p@[o.plan as int]->0.numbers.caches@.len() > 0
                && p@[o.plan as int]->0.store_or_table == t.table
                && p@[o.plan as int]->0.numbers.rows == t.restore.positions
        } by {
            assert(out_right(p@, out@[i], Some(table)));
        }
        assert forall|i: int| 0 <= i < t.restore.offloaded_pages@.len() implies p@[(
        #[trigger] t.restore.offloaded_pages@[i]).plan as int]->0.store_or_table == t.table by {
            lemma_among_right(p@, out@, table, back.offloaded_pages@[i].plan);
        }
    }
    Ok(t)
}

/// **The two plans of the states**: the first of `gone`, which offload a state, and the first plan
/// that restores one.
fn state_plans(
    d: &DeploymentData,
    p: &[Option<CopyOpened>],
    o: CopyPlanLookup,
    gone: &[OffloadPlan],
    f: SlotsBy,
    x: Ghost<CopyPlanContext>,
    steps: &mut u64,
) -> (t: Result<(usize, RestorePlan), NoOffloadPlans>)
    requires
        x@.raw == *d && p@.len() == d.plans@.len() && lookup_matches_context(o, x@) && gone@.len()
            > 0 && outs_right(p@, gone@, None),
    ensures
        t matches Ok(t) ==> states_right(x@, p@, t),
{
    let s = gone[0].plan;
    let store = match &p[s] {
        Some(c) => c.store_or_table,
        None => return Err(NoOffloadPlans::Out { store: None }),
    };
    if store >= o.cells.rows() {
        return Err(NoOffloadPlans::Out { store: None });
    }
    let Some(b) = first_back(d, p, o, (1, gone, RestoreContents::States(store)), f, x, steps) else {
        return Err(NoOffloadPlans::Back { store: None });
    };
    proof {
        assert(left_by(x@, p@, gone@[0].plan as int, b.plan as int));
        reveal(states_right);
    }
    Ok((s, b))
}

/// Whether store `k` is read through a window.
fn is_window(windows: &[bool], k: usize) -> (b: bool)
    ensures
        b == (k < windows@.len() && windows@[k as int]),
{
    k < windows.len() && windows[k]
}

/// Whether all that a request of a model with `pages` stores of pages and `recurrent_states` stores
/// of states keeps can be offloaded to the host's memory. The session's prefix cache offloads the
/// pages of the whole token sequence and either those of one store that is read through a window,
/// or one state (`prefix_cache::windowed`, `EngineHandle::open_host_cache`). Nothing would offload
/// a third store, or a second one that keeps every page, so such a model is refused instead of
/// being offloaded in part. `windows`: which stores of pages are read through a window.
fn check_store_layout(pages: usize, recurrent_states: usize, windows: &[bool]) -> (r: Result<
    (),
    NoOffloadPlans,
>)
    ensures
        r is Ok ==> recurrent_states <= 1 && (pages == 1 || pages == 2 && recurrent_states == 0
            && windows@.len() > 1 && !windows@[0] && windows@[1]),
{
    if recurrent_states > 1 {
        return Err(NoOffloadPlans::States { stores: recurrent_states });
    }
    if !is_window(windows, 0) && (pages == 1 || pages == 2 && recurrent_states == 0 && is_window(
        windows,
        1,
    )) {
        Ok(())
    } else {
        Err(NoOffloadPlans::Stores { stores: pages })
    }
}

/// **Finds the offload and restore plans of the deployment `d`**, for each store of pages and for
/// the states.
///
/// # Errors
///
/// The deployment lacks one of them, or two of them do not fit one another or the places in the
/// host cache.
pub(super) fn find_offload_plans(
    d: &DeploymentData,
    p: &[Option<CopyOpened>],
    o: CopyPlanLookup,
    f: HostCacheLayout,
    x: Ghost<CopyPlanContext>,
    steps: &mut u64,
) -> (t: Result<OffloadPlans, NoOffloadPlans>)
    requires
        x@.raw == *d && p@.len() == d.plans@.len() && lookup_matches_context(o, x@),
        forall|a: int, b: int|
            0 <= a < b < o.tables@.len() ==> #[trigger] o.tables@[a] != #[trigger] o.tables@[b],
    ensures
        t matches Ok(t) ==> offload_plans_right(x@, p@, t),
{
    let (n, stores) = (o.tables.len(), count_state_stores(o.cells));
    check_store_layout(n, stores, f.windows)?;
    // One kind for each store of pages, then one for the states if the model keeps any.
    let recurrent_states = stores == 1;
    if f.kinds.len() != (if recurrent_states {
        n + 1
    } else {
        n
    }) {
        return Err(NoOffloadPlans::Kinds { kinds: f.kinds.len() });
    }
    let outs = outs_by(p, o.tables, recurrent_states)?;
    let uses = uses_by(d, p, &outs, f, steps)?;
    let by = SlotsBy { uses: &uses, takes: f.takes };
    let of_states = if recurrent_states {
        Some(state_plans(d, p, o, outs.row(n), by, x, steps)?)
    } else {
        None
    };
    let mut pages: Vec<PagePlans> = Vec::with_capacity(n);
    while pages.len() < n
        invariant
            x@.raw == *d && p@.len() == d.plans@.len() && lookup_matches_context(o, x@)
                && pages@.len() <= n == o.tables@.len() <= outs@.len(),
            forall|k: int|
                0 <= k < outs@.len() ==> (#[trigger] outs@[k]).len() > 0 && outs_right(
                    p@,
                    outs@[k],
                    block_table_of_kind(o.tables@, k),
                ),
            forall|k: int| 0 <= k < pages@.len() ==> pages_right(x@, p@, k, #[trigger] pages@[k]),
        decreases n - pages@.len(),
    {
        let k = pages.len();
        let out = slice_to_vec(outs.row(k));
        assert(out@ == outs@[k as int] && x@.tables[k as int] == Some(o.tables@[k as int] as int));
        pages.push(page_plans(d, p, o, (k, o.tables[k], out), by, x, steps)?);
    }
    let t = OffloadPlans { pages, recurrent_states: of_states, uses };
    proof {
        reveal(offload_plans_right);
    }
    Ok(t)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{
        find_pair, piece_for, check_reads_all, check_store_layout, HostCacheRead,
        AllocationRangeRequest, NoOffloadPlans, SlotTake,
    };
    use crate::session::path::open::copies::tables_of;
    use coral_runtime_session_tables::ids::StoreShape;

    fn required_slot(gpu: u64, len: u64) -> SlotTake {
        SlotTake {
            gpu,
            host: 9,
            buffer: 0,
            len,
            is_outbox: true,
        }
    }

    /// A copy takes the first piece of its GPU that has its length and that the page has not used,
    /// whatever the order. If the place has no such piece, there is none, and verified startup
    /// refuses the plan by name.
    #[test]
    fn a_copy_takes_a_piece_of_its_own_length_or_none() {
        let homes = [
            AllocationRangeRequest {
                device: 0,
                size: 64,
                copied: true,
            },
            AllocationRangeRequest {
                device: 1,
                size: 64,
                copied: true,
            },
        ];
        // Two GPUs, each with a state in two pieces of different lengths, in opposite order.
        let pieces = [(0, 48), (0, 16), (1, 16), (1, 48)];
        let one = |t: SlotTake, used: Vec<bool>| piece_for(&t, &pieces, &homes, used);
        let all = |ts: &[SlotTake]| {
            let mut used = vec![false; 4];
            let mut got = vec![];
            for t in ts {
                let (n, now) = one(*t, used);
                got.push(n);
                used = now;
            }
            (got, used)
        };
        let ts = [
            required_slot(0, 16),
            required_slot(0, 48),
            required_slot(1, 48),
            required_slot(1, 16),
        ];
        assert_eq!(
            all(&ts),
            (vec![Some(1), Some(0), Some(1), Some(0)], vec![true; 4])
        );
        assert_eq!(all(&[ts[0], ts[0]]).0, [Some(1), None], "the page used it");
        assert_eq!(
            all(&[required_slot(0, 32), required_slot(2, 16)]),
            (vec![None, None], vec![false; 4])
        );
    }

    /// **A model whose requests could not be offloaded completely is refused, with the number of
    /// its stores**: a third store of pages, a second one that keeps every page or that stands
    /// beside states, a first one that is read through a window, a second store of states, or no
    /// store of pages at all.
    #[test]
    fn a_model_with_a_store_that_nobody_takes_along_is_refused() {
        let fits = |(recurrent_states, windows): (usize, &[bool])| {
            check_store_layout(windows.len(), recurrent_states, windows)
        };
        let ours: [(usize, &[bool]); 3] = [(0, &[false]), (0, &[false, true]), (1, &[false])];
        assert_eq!(ours.map(fits), [Ok(()); 3]);
        let no: [(usize, &[bool]); 7] = [
            (0, &[]),
            (0, &[true]),
            (0, &[false, false]),
            (0, &[true, false]),
            (0, &[true, true]),
            (1, &[false, true]),
            (0, &[false, true, true]),
        ];
        assert_eq!(
            no.map(fits),
            no.map(|(_, windows)| Err(NoOffloadPlans::Stores {
                stores: windows.len()
            }))
        );
        assert_eq!(
            fits((2, &[false])),
            Err(NoOffloadPlans::States { stores: 2 })
        );
    }

    /// **Two stores with one block table are refused by the second of them**, and so is a store
    /// without a table: the plans of one store would also be those of the other.
    #[test]
    fn two_stores_with_one_block_table_are_refused() {
        let of = |tables: &[Option<usize>]| {
            let shape = |t: &Option<usize>| StoreShape {
                units: 1,
                reserved_pages: 0,
                parts: 1,
                rows: 1,
                width: 1,
                cells: 1,
                table: *t,
                pass_rows: false,
            };
            tables_of(&tables.iter().map(shape).collect::<Vec<_>>())
                .map_err(|why| format!("{why:?}"))
        };
        assert_eq!(of(&[Some(1), Some(0)]), Ok(vec![1, 0]));
        assert_eq!(
            of(&[Some(0), Some(0)]),
            Err("Offload(SharedTable { store: 1 })".to_owned())
        );
        assert_eq!(of(&[Some(1), None]), Err("Stores".to_owned()));
    }

    /// Each pair of the two plans has its slot on the list, with both of its buffers.
    #[test]
    fn a_list_without_a_pairs_slot_is_refused() {
        let pairs = [(4, 14), (5, 15)];
        assert_eq!(
            [find_pair(&pairs, 5), find_pair(&pairs, 15)],
            [Some(15), None]
        );
        let slot = |buffer, from| HostCacheRead {
            buffer,
            gpu: 0,
            piece: 0,
            offload_buffer: from,
        };
        assert!(check_reads_all(&pairs, &[slot(5, 15), slot(4, 14)]));
        assert!(!check_reads_all(&pairs, &[slot(5, 14), slot(4, 14)]));
        assert!(!check_reads_all(&pairs, &[slot(4, 14)]));
    }
}
