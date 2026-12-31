//! **What the session reads of the plans that copy**: the facts that startup found about them
//! ([`super::copies`], [`super::offload_plans`]), one lemma for each. For proofs outside the path,
//! only this module reveals them.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs alone read them")
)]
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::copies::{
        cache_of_store, copy_opened, counts_apart, leaves_no_store_by_param,
        leaves_only_state_store, rest_right, request_index_zero, CopyPlanContext, CopyOpened,
    },
    super::offload_plans::{
        restores_one, has_slot, pages_right, pairs_right, reads_all, states_right,
        offload_plans_right, RestorePlan, HostCacheRead, OffloadedPage, PagePlans, OffloadPlans,
    },
    coral_plan_dataflow::{
        restore_params::restore_params_are,
        copy_numbers::numbers_of,
        host_copies::{host_cache_fact, one_for_one, page_by},
        restored_unit::by_number,
        page_copies::{position_by_param_only, CopyAt},
        recurrent_state_copies::state_by_params,
    },
};

verus! {

// ---------------------------------------------------------------- A plan that copies out
/// The parameters that `c` has are those of plan `q`, no place or position is a count of rows or
/// picks, and the integer for the batched request is 0.
pub proof fn lemma_copy_numbers(x: CopyPlanContext, q: int, c: CopyOpened)
    requires
        copy_opened(x, q, c),
    ensures
        numbers_of(x.raw, q, c.numbers) && rest_right(
            c.rest@,
            x.raw.plans@[q].frame.params@.len(),
            x.counts,
        ) && request_index_zero(c.numbers.pages@, c.rest@),
        forall|i: int|
            0 <= i < c.numbers.pages@.len() ==> counts_apart(
                #[trigger] c.numbers.pages@[i],
                x.counts,
            ),
{
    reveal(copy_opened);
}

/// The parameter for the batched request of each page has an entry in `rest`, and it is 0.
pub proof fn lemma_rows_none(pages: Seq<CopyAt>, rest: Seq<i64>)
    requires
        request_index_zero(pages, rest),
    ensures
        forall|i: int|
            0 <= i < pages.len() ==> (#[trigger] pages[i]).row < rest.len()
                && rest[pages[i].row as int] == 0,
{
    reveal(request_index_zero);
}

/// The plan reads nothing from the host's memory.
pub proof fn lemma_copy_finds_none(x: CopyPlanContext, q: int, c: CopyOpened)
    requires
        copy_opened(x, q, c),
    ensures
        forall|y: int|
            0 <= y < x.raw.plans@[q].entry@.len() ==> !position_by_param_only(
                #[trigger] x.raw.plans@[q].entry@[y],
            ),
{
    reveal(copy_opened);
}

/// The plan writes no cache and no store of states at a place given by its record's integers.
pub proof fn lemma_copy_leaves_none(x: CopyPlanContext, q: int, c: CopyOpened)
    requires
        copy_opened(x, q, c),
    ensures
        forall|i: int|
            0 <= i < x.caches.len() ==> !by_number(
                x.raw,
                q,
                (#[trigger] x.caches[i]).layout.pool.0,
            ),
        forall|g: int, i: int|
            0 <= g < x.state_store_count && 0 <= i < (x.state_store_buffers)(g).len()
                ==> !by_number(x.raw, q, #[trigger] (x.state_store_buffers)(g)[i] as nat),
{
    reveal(copy_opened);
    reveal(leaves_no_store_by_param);
}

/// Cache `j` of the plan is cache `i` of the session, and its store is the plan's one store.
pub proof fn lemma_copy_cache(x: CopyPlanContext, q: int, c: CopyOpened, j: int) -> (i: int)
    requires
        copy_opened(x, q, c) && 0 <= j < c.numbers.caches@.len(),
    ensures
        0 <= i < x.caches.len() && i < x.cache_tables.len() && x.caches[i]
            == c.numbers.caches@[j].den() && x.cache_tables[i] == c.store_or_table,
{
    assert(cache_of_store(x, c.numbers.caches@[j].den(), c.store_or_table as int)) by {
        reveal(copy_opened);
    }
    reveal(cache_of_store);
    choose|i: int|
        0 <= i < x.caches.len() && i < x.cache_tables.len() && #[trigger] x.caches[i]
            == c.numbers.caches@[j].den() && x.cache_tables[i] == c.store_or_table as int
}

/// A plan that reads a state reads no page, and the state belongs to the plan's one store.
pub proof fn lemma_copy_state(x: CopyPlanContext, q: int, c: CopyOpened, y: int)
    requires
        copy_opened(x, q, c) && 0 <= y < x.raw.plans@[q].entry@.len() && state_by_params(
            x.raw.plans@[q].entry@[y],
        ),
    ensures
        c.numbers.caches@.len() == 0 && (x.store_about)(x.raw.plans@[q].entry@[y])
            == c.store_or_table,
{
    reveal(copy_opened);
}

// ---------------------------------------------------------------- The plans of a transfer
/// **The plans of store `k`**: they fit one another, and they are for the block table that the
/// session's store `k` names. Each plan that offloads takes at least one page, from the store with
/// that table.
pub proof fn lemma_offload_plan_takes_pages(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    t: OffloadPlans,
    k: int,
)
    requires
        offload_plans_right(x, p, t) && 0 <= k < t.pages@.len(),
    ensures
        t.pages@.len() == x.tables.len() && pages_right(x, p, k, t.pages@[k]) && x.tables[k]
            == Some(t.pages@[k].table as int),
        forall|i: int|
            0 <= i < t.pages@[k].restore.offloaded_pages@.len() ==> p[(
            #[trigger] t.pages@[k].restore.offloaded_pages@[i]).plan as int]->0.store_or_table
                == t.pages@[k].table,
        forall|i: int|
            0 <= i < t.pages@[k].offload@.len() ==> 0 < (#[trigger] t.pages@[k].offload@[i]).pages
                && p[t.pages@[k].offload@[i].plan as int]->0.store_or_table == t.pages@[k].table,
{
    reveal(offload_plans_right);
    assert(pages_right(x, p, k, t.pages@[k]));
    reveal(pages_right);
}

/// For each store of pages, the plans for offload and restore name its block table.
pub proof fn lemma_offload_plan_tables(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    t: OffloadPlans,
)
    requires
        offload_plans_right(x, p, t),
    ensures
        x.tables.len() == t.pages@.len() && forall|k: int|
            0 <= k < t.pages@.len() ==> x.tables[k] == Some((#[trigger] t.pages@[k]).table as int),
{
    reveal(offload_plans_right);
    assert forall|k: int| 0 <= k < t.pages@.len() implies x.tables[k] == Some(
        (#[trigger] t.pages@[k]).table as int,
    ) by {
        assert(pages_right(x, p, k, t.pages@[k]));
        reveal(pages_right);
    }
}

/// The plan that restores a page of store `of`, or a state if `of` is `None`.
// verus-lint: allow(no-new-open-spec): a choice between two plans of a transfer, which the session's proofs read
pub open spec fn restore_plan_for(t: OffloadPlans, of: Option<int>) -> Option<RestorePlan> {
    match of {
        Some(k) => if 0 <= k < t.pages@.len() {
            Some(t.pages@[k].restore)
        } else {
            None
        },
        None => if t.recurrent_states is Some {
            Some((t.recurrent_states->0).1)
        } else {
            None
        },
    }
}

/// **What startup checked about the plan that restores one page of store `of`, or one state if `of`
/// is `None`**: it restores exactly one, and each pair of its buffers has its slot. Among the
/// library's own stores, it writes only the buffers of the one from which the state was offloaded,
/// and none if it restores a page.
pub proof fn lemma_restore_plan(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    t: OffloadPlans,
    b: RestorePlan,
    of: Option<int>,
)
    requires
        offload_plans_right(x, p, t) && restore_plan_for(t, of) == Some(b),
    ensures
        restores_one(x, p, b, of) && 0 <= b.plan < x.raw.plans@.len(),
        leaves_only_state_store(
            x,
            b.plan as int,
            if of is None {
                Some(p[(t.recurrent_states->0).0 as int]->0.store_or_table as int)
            } else {
                None
            },
        ),
        forall|i: int|
            0 <= i < b.offloaded_pages@.len() ==> reads_all(
                (#[trigger] b.offloaded_pages@[i]).pairs@,
                b.offloaded_pages@[i].reads@,
            ),
{
    reveal(offload_plans_right);
    if let Some(k) = of {
        assert(pages_right(x, p, k, t.pages@[k]));
    }
    reveal(pages_right);
    reveal(states_right);
    reveal(leaves_only_state_store);
    assert(restores_one(x, p, b, of));
    reveal(restores_one);
    assert forall|i: int| 0 <= i < b.offloaded_pages@.len() implies reads_all(
        (#[trigger] b.offloaded_pages@[i]).pairs@,
        b.offloaded_pages@[i].reads@,
    ) by {
        assert(pairs_right(x, p, b, b.offloaded_pages@[i]));
        reveal(pairs_right);
    }
}

/// The three parameters of a plan that restores: each is one of the plan's, they are different,
/// none counts rows or picks, and the integer for the batched request is 0.
pub proof fn lemma_back_numbers(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    b: RestorePlan,
    of: Option<int>,
)
    requires
        restores_one(x, p, b, of),
    ensures
        0 < b.positions && (of is None ==> b.positions == 1) && rest_right(
            b.rest@,
            x.raw.plans@[b.plan as int].frame.params@.len(),
            x.counts,
        ),
        b.position_params.device_unit < b.rest@.len() && b.position_params.row < b.rest@.len()
            && b.position_params.first < b.rest@.len() && b.rest@[b.position_params.row as int]
            == 0,
        b.position_params.device_unit != b.position_params.row && b.position_params.device_unit
            != b.position_params.first && b.position_params.row != b.position_params.first,
        counts_apart(b.position_params, x.counts) && b.position_params.row != x.counts.0
            && b.position_params.row != x.counts.1,
{
    reveal(restores_one);
}

/// What a plan that restores writes on the GPU, at places given by its record's integers: a page in
/// all caches of its store and in no cache of another, or a state and no cache.
pub proof fn lemma_back_leaves_at(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    b: RestorePlan,
    of: Option<int>,
)
    requires
        restores_one(x, p, b, of),
    ensures
        0 <= b.plan < x.raw.plans@.len() && restore_params_are(
            x.raw,
            b.plan as int,
            b.position_params,
        ),
        forall|i: int|
            0 <= i < x.caches.len() ==> by_number(
                x.raw,
                b.plan as int,
                (#[trigger] x.caches[i]).layout.pool.0,
            ) == (of == Some(x.page_stores[i])) && (of == Some(x.page_stores[i])
                ==> x.caches[i].rows_per_page == b.positions),
{
    reveal(restores_one);
}

/// Entry fact `y` of the plan, which reads the host's memory, speaks only of what lies there, for
/// as many rows as the plan restores.
pub proof fn lemma_back_finds(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    b: RestorePlan,
    of: Option<int>,
    y: int,
)
    requires
        restores_one(x, p, b, of) && 0 <= y < x.raw.plans@[b.plan as int].entry@.len()
            && position_by_param_only(x.raw.plans@[b.plan as int].entry@[y]),
    ensures
        ({
            let (q, d) = (b.plan as int, x.raw);
            host_cache_fact(d, q, d.plans@[q].entry@[y])
                && d.plans@[q].entry@[y].den()->Stores_view.bounds[0].constant == b.positions
        }),
{
    reveal(restores_one);
}

/// The pairs of buffers with one plan that offloaded what this plan restores: they are right for
/// the two plans, and a page has as many rows in both.
pub proof fn lemma_back_pairs(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    b: RestorePlan,
    of: Option<int>,
    i: int,
)
    requires
        restores_one(x, p, b, of) && 0 <= i < b.offloaded_pages@.len(),
    ensures
        ({
            let l = b.offloaded_pages@[i];
            &&& pairs_right(x, p, b, l) && 0 <= l.plan < p.len() && p[l.plan as int] is Some
                && p[l.plan as int]->0.numbers.rows == b.positions
        }),
{
    reveal(restores_one);
    let l = b.offloaded_pages@[i];
    assert(pairs_right(x, p, b, l));
    reveal(pairs_right);
}

/// What `pairs_right` says of such pairs, for a proof that has only the pairs.
pub proof fn lemma_pairs_by(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    b: RestorePlan,
    l: OffloadedPage,
)
    requires
        pairs_right(x, p, b, l),
    ensures
        ({
            let n = p[l.plan as int]->0.numbers.pages@[l.page as int];
            &&& l.page < p[l.plan as int]->0.numbers.pages@.len() && one_for_one(l.pairs@)
                && page_by(x.raw, b.plan as int, l.plan as int, (n.row, n.first), l.pairs@)
        }),
{
    reveal(pairs_right);
}

/// Pair `j` has its slot on the list. Returns the slot's index.
pub proof fn lemma_pair_slot(pairs: Seq<(u64, u64)>, r: Seq<HostCacheRead>, j: int) -> (n: int)
    requires
        reads_all(pairs, r) && 0 <= j < pairs.len(),
    ensures
        0 <= n < r.len() && r[n].buffer == pairs[j].0 && r[n].offload_buffer == pairs[j].1,
{
    reveal(reads_all);
    assert(has_slot(r, pairs[j]));
    reveal(has_slot);
    choose|n: int|
        0 <= n < r.len() && (#[trigger] r[n]).buffer == pairs[j].0 && r[n].offload_buffer
            == pairs[j].1
}

// ---------------------------------------------------------------- Planted
/// Control: **a plan that is to restore store `k` and writes a page of another store** is refused.
/// Cache `i` belongs to another store, and the plan writes it at a place given by its record's
/// integers.
proof fn lemma_back_into_another_store_refused(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    k: int,
    t: PagePlans,
    i: int,
)
    requires
        0 <= i < x.caches.len() && x.page_stores[i] != k && by_number(
            x.raw,
            t.restore.plan as int,
            x.caches[i].layout.pool.0,
        ),
    ensures
        !pages_right(x, p, k, t),
{
    reveal(pages_right);
    reveal(restores_one);
}

/// Control: **a plan that offloads from store `j`, listed for another store `k`**, is refused.
proof fn lemma_out_of_another_store_refused(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    t: OffloadPlans,
    k: int,
    j: int,
    i: int,
)
    requires
        0 <= k < t.pages@.len() && 0 <= j < x.tables.len() && j != k && 0 <= i
            < t.pages@[k].offload@.len(),
        x.tables[j] == Some(p[t.pages@[k].offload@[i].plan as int]->0.store_or_table as int),
    ensures
        !offload_plans_right(x, p, t),
{
    if offload_plans_right(x, p, t) {
        lemma_offload_plan_takes_pages(x, p, t, k);
        reveal(offload_plans_right);
        assert(p[t.pages@[k].offload@[i].plan as int]->0.store_or_table == t.pages@[k].table);
        assert(x.tables[k] != x.tables[j]);
    }
}

/// Control: **a plan that restores store `k` from what a plan offloaded from store `j`** is
/// refused.
proof fn lemma_back_from_another_store_refused(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    t: OffloadPlans,
    k: int,
    j: int,
    i: int,
)
    requires
        0 <= k < t.pages@.len() && 0 <= j < x.tables.len() && j != k && 0 <= i
            < t.pages@[k].restore.offloaded_pages@.len(),
        x.tables[j] == Some(
            p[t.pages@[k].restore.offloaded_pages@[i].plan as int]->0.store_or_table as int,
        ),
    ensures
        !offload_plans_right(x, p, t),
{
    if offload_plans_right(x, p, t) {
        lemma_offload_plan_takes_pages(x, p, t, k);
        reveal(offload_plans_right);
        assert(p[t.pages@[k].restore.offloaded_pages@[i].plan as int]->0.store_or_table
            == t.pages@[k].table);
        assert(x.tables[k] != x.tables[j]);
    }
}

/// Control: **two stores with one block table** are refused: each would have the other's plans.
proof fn lemma_one_table_for_two_refused(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    t: OffloadPlans,
    a: int,
    b: int,
)
    requires
        0 <= a < b < x.tables.len() && x.tables[a] == x.tables[b],
    ensures
        !offload_plans_right(x, p, t),
{
    reveal(offload_plans_right);
}

/// Control: **a store without plans** is refused: what was offloaded from it could not be restored.
proof fn lemma_store_left_out_refused(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    t: OffloadPlans,
)
    requires
        t.pages@.len() != x.tables.len(),
    ensures
        !offload_plans_right(x, p, t),
{
    reveal(offload_plans_right);
}

// ---------------------------------------------------------------- The library's own stores
/// The plan writes, at a place given by its record's integers, either every buffer of store `g` or
/// none.
pub proof fn lemma_names_store_at(x: CopyPlanContext, q: int, own: Option<int>, g: int)
    requires
        leaves_only_state_store(x, q, own) && 0 <= g < x.state_store_count,
    ensures
        forall|i: int|
            0 <= i < (x.state_store_buffers)(g).len() ==> by_number(
                x.raw,
                q,
                #[trigger] (x.state_store_buffers)(g)[i] as nat,
            ) == (own == Some(g)),
{
    reveal(leaves_only_state_store);
}

/// Control: **a plan for a page that writes a buffer of the states at a place given by its record's
/// integers** is refused.
proof fn lemma_page_names_state_refused(x: CopyPlanContext, q: int, g: int, i: int)
    requires
        0 <= g < x.state_store_count && 0 <= i < (x.state_store_buffers)(g).len() && by_number(
            x.raw,
            q,
            (x.state_store_buffers)(g)[i] as nat,
        ),
    ensures
        !leaves_only_state_store(x, q, None),
{
    reveal(leaves_only_state_store);
}

/// Control: **a plan for a state that leaves out one of the store's buffers** is refused: a request
/// continues from all of them.
proof fn lemma_state_left_out_refused(x: CopyPlanContext, q: int, g: int, i: int)
    requires
        0 <= g < x.state_store_count && 0 <= i < (x.state_store_buffers)(g).len() && !by_number(
            x.raw,
            q,
            (x.state_store_buffers)(g)[i] as nat,
        ),
    ensures
        !leaves_only_state_store(x, q, Some(g)),
{
    reveal(leaves_only_state_store);
}

} // verus!
