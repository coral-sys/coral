//! **What a copy names on a GPU, for the session itself** (`lemma_ground_ready`): the session gives
//! the plain data that `copy_ground` asks for, at a read, when its copies go to the copy stream.
//!
//! Verified startup gives what is said of the plans, the block tables and the library's own list
//! what is said of the stores, and the path what is said of the records. Nothing here uses a
//! trust assumption about what ran, or that no two calls race.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::super::{
    clauses::*,
    restored_by_record::left_there,
    copies_written::copies_right,
    pages_named::is_copying,
    states_above::lemma_left_above,
    steps::lines::{startup_facts, read_at},
};
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::{copies_read::lemma_stores_len, copy_bytes::lemma_noted_kind, copy_ground::CopyGround};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    control::units_fit,
    opened_ok::{lemma_opened_copies, lemma_opened_keys, lemma_opened_plan, plan_ok},
    opened_plans::{
        copy_stream_eligible::{copy_stream_eligible, plan_keeps},
        kept_apart::{alike, buffer_in, by_word, one_place_each, table_in},
        blocks::blocks_said,
        kinds_opened, says_no_word,
    },
    names::concurrent_page_copies::{
        allows_concurrent_page_copies_by, allows_concurrent_page_copies,
    },
    path::{
        calls::given::{lemma_args_fit, lemma_pool_listed, lemma_pool_units, lemma_pools_listed},
        each_table::{lemma_caches_tabled, lemma_plans_tabled, rows_list},
        groups::{lemma_path, lemma_state, lemma_state_pages, path_holds, path_state},
    },
    pool_rows::{pool_pages, pools_held},
    producer::plans_accepted,
    session_run::lemma_records_are,
    weights_sourced::{record_ranges_from_open, RunAllocationRanges},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    served_list::{PlacedList, ServedList},
    staged_facts::{
        record_check::InvocationPlaces,
        table_of::{caches_on, fact_on, facts_paged_on, rows_apart},
        table_words::{cells_on_table, is_table, SpecTableShape},
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cells::CellStep;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{
    data::{AssertData, DeploymentData},
    ids::BufferIx,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    kept_cells_kind::kept_cells,
    kept_covers::paged,
    kept_stated::kept_stated,
    page_is_cached_positions::{
        caches_den, in_some_cached_position, page_is_cached_positions, cached_position_holds,
    },
    kept_cache_writes::{
        caches_listed, lemma_cache_stored, lemma_lists_alike, lemma_paged_unit,
        stores_cached_positions, PagedCacheLayout, PagedCacheLayoutData,
    },
    stores::StoreList,
};
use coral_runtime_execution::session::path::view::PathView;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::args_ok;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::BufferId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::plans_run;
use vstd::prelude::*;

verus! {

/// The session's data in the form that `CopyGround` takes.
pub(super) open spec fn ground_of<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served) -> CopyGround {
    let p = s.path.view();
    CopyGround {
        z: s.copied(),
        r: w.r,
        h: RunAllocationRanges {
            session_places: p.placed,
            allocation_homes: p.homes.allocation_ranges_of_plans(),
            made: p.homes.at_open(),
        },
        n: p.opened.1.keys.parts,
    }
}

// ---------------------------------------------------------------- The plans
/// If a page is cached positions of the caches `cs`, it is also cached positions of any list `ds`
/// that has all of them.
proof fn lemma_rows_by(b: BufferIx, size: int, cs: Seq<PagedCacheLayout>, ds: Seq<PagedCacheLayout>)
    requires
        page_is_cached_positions(b, size, cs),
        forall|i: int| 0 <= i < cs.len() ==> ds.contains(#[trigger] cs[i]),
    ensures
        page_is_cached_positions(b, size, ds),
{
    reveal(page_is_cached_positions);
    reveal(in_some_cached_position);
    assert forall|o: int| 0 <= o < size implies #[trigger] in_some_cached_position(
        b,
        size,
        ds,
        o,
    ) by {
        assert(in_some_cached_position(b, size, cs, o));
        let (i, r) = choose|i: int, r: int|
            0 <= i < cs.len() && #[trigger] cached_position_holds(b, size, cs[i], r, o);
        assert(ds.contains(cs[i]));
        let j = choose|j: int| 0 <= j < ds.len() && #[trigger] ds[j] == cs[i];
        assert(cached_position_holds(b, size, ds[j], r, o));
    }
}

/// **A unit of each pool is cached positions of the listed caches and nothing else**, from what
/// verified startup asked of a plan `q` that does not copy. `cs`: any list of the caches.
proof fn lemma_pools_rows(
    raw: DeploymentData,
    q: int,
    po: InvocationPlaces,
    cs: Seq<PagedCacheLayoutData>,
    i: int,
    b: BufferIx,
)
    requires
        allows_concurrent_page_copies(raw, q, po) && caches_listed(raw, cs) && 0 <= i < cs.len(),
        cs[i].den().layout.pool == BufferId(b.0 as nat),
    ensures
        page_is_cached_positions(b, cs[i].den().layout.page_bytes, caches_den(cs)),
{
    reveal(allows_concurrent_page_copies);
    reveal(allows_concurrent_page_copies_by);
    let ds = choose|ds: Seq<PagedCacheLayoutData>| #[trigger]
        allows_concurrent_page_copies_by(raw, q, po, ds);
    let j = lemma_lists_alike(raw, cs, ds, i);
    assert(page_is_cached_positions(
        ds[j].layout.pool,
        ds[j].layout.page_bytes as int,
        caches_den(ds),
    ));
    assert(ds[j].den().layout.pool == BufferId(ds[j].layout.pool.0 as nat)
        && ds[j].den().layout.page_bytes == ds[j].layout.page_bytes as int);
    assert(ds[j].layout.pool == b);
    assert forall|x: int| 0 <= x < caches_den(ds).len() implies caches_den(cs).contains(
        #[trigger] caches_den(ds)[x],
    ) by {
        let y = lemma_lists_alike(raw, ds, cs, x);
        assert(caches_den(cs)[y] == cs[y].den() && caches_den(ds)[x] == ds[x].den());
    }
    lemma_rows_by(b, cs[i].den().layout.page_bytes, caches_den(ds), caches_den(cs));
}

/// **What the plan verifier and verified startup found of the plans** (`CopyGround::planned`).
proof fn lemma_ground_planned<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>)
    requires
        read_at(s, w, k) && startup_facts(s, ck) && s.path.view().sides.uses_copy_stream(),
    ensures
        ground_of(s, w).planned::<L::Kinds>(),
{
    let (p, o, v, g) = (
        s.path.view(),
        s.path.startup(),
        s.path.startup().served(),
        ground_of(s, w),
    );
    let (raw, z) = (p.opened.1.raw, s.copied());
    s.path.lemma_view_opened();
    assert(path_state(p, v.d())) by {
        s.lemma_path_state();
    }
    lemma_state(p, v.d());
    lemma_opened_copies::<B, K>(p.opened.0, p.opened.1, p.host.0);
    lemma_opened_keys::<B, K>(p.opened.0, p.opened.1, p.host.0);
    assert(raw == v.raw() && p.opened.0 == o.spec_opened_plans() && p.opened.1.keys == v.keys());
    assert(kept_stated(raw) && kept_cells(raw) && <L::Kinds as StoreList>::all_kept(raw, g.n)
        && one_place_each::<L::Kinds>(raw)) by {
        reveal(startup_facts);
        reveal(plans_accepted);
        L::lemma_kinds(raw, g.n, arbitrary());
    }
    let cs = lemma_pools_listed(p, v.d());
    assert(z.caches.len() == p.pools.len() && forall|i: int|
        0 <= i < p.pools.len() ==> #[trigger] z.caches[i] == p.pools[i].0);
    assert(z.caches =~= caches_den(cs));
    assert forall|q: int, x: int, c: PagedCacheLayout|
        0 <= q < raw.plans@.len() && 0 <= x < raw.plans@[q].entry@.len() && paged(
            raw.plans@[q].entry@[x],
        ) && #[trigger] stores_cached_positions(raw.plans@[q].entry@[x].den(), c) implies exists|
        i: int,
    |
        0 <= i < z.caches.len() && #[trigger] z.caches[i] == c by {
        let i = lemma_pool_listed(raw, p.pools, q, x, c);
        assert(z.caches[i] == c);
    }
    assert forall|i: int| 0 <= i < z.caches.len() implies #[trigger] g.cache_known(i) by {
        let x = lemma_cache_stored(raw, cs, i);
        assert(z.caches[i] == cs[i].den());
        assert(by_word(raw, x));
        assert(g.cache_read(i, x));
    }
    // The load plan neither copies nor proposes, so verified startup asked this of it for every
    // pool.
    let q = p.opened.1.load_plan;
    let po = p.opened.0.spec_plans()[q];
    assert(0 <= q < p.opened.0.spec_plans().len() && !(po.spec_plan_invocation_kind() is Copies)
        && !(po.spec_plan_invocation_kind() is Proposes)) by {
        lemma_load_plan(s, w, k);
        reveal(kinds_opened);
    }
    assert(allows_concurrent_page_copies(raw, q, po.spec_table_places())) by {
        reveal(copy_stream_eligible);
        assert(plan_keeps(raw, po, q));
    }
    assert forall|i: int, b: BufferIx|
        0 <= i < z.caches.len() && (#[trigger] z.caches[i]).layout.pool == BufferId(
            b.0 as nat,
        ) implies #[trigger] page_is_cached_positions(
        b,
        z.caches[i].layout.page_bytes,
        z.caches,
    ) by {
        assert(z.caches[i] == cs[i].den());
        lemma_pools_rows(raw, q, po.spec_table_places(), cs, i, b);
    }
    reveal(CopyGround::planned);
}

/// The load plan is one of the deployment's: record 0 runs it.
proof fn lemma_load_plan<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat)
    requires
        read_at(s, w, k),
    ensures
        0 <= s.path.view().opened.1.load_plan < s.path.view().opened.0.spec_plans().len(),
        0 < w.r.invocations.len() == s.path.view().lists.2.len() == s.copied().kinds.len(),
        path_holds(s.path.view(), w.d, w.r) && path_state(s.path.view(), w.d) && w.d
            == s.path.startup().served().d(),
{
    let p = s.path.view();
    assert(w.d == s.path.startup().served().d()) by {
        reveal(ExecutionState::is_run);
    }
    assert(s.run_holds(w));
    assert(path_holds(p, w.d, w.r)) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_path(p, w.d, w.r);
    lemma_state(p, w.d);
    lemma_records_are(p.lists.2, w.r);
    assert(s.reads.collected() <= p.next && s.kinds@.len() == p.lists.2.len() == p.lists.0.len())
        by {
        s.lemma_numbers_right();
        s.lemma_written_right();
        reveal(numbers_right);
        reveal(written_right);
    }
    assert(p.lists.2[0].plan < w.d.plans.len()) by {
        reveal(plans_run);
    }
    lemma_opened_copies_len::<B, K>(p);
}

/// There are as many opened plans as the deployment has plans.
proof fn lemma_opened_copies_len<B: Backend, K: HostKernel<B>>(p: PathView<B, K>)
    requires
        path_state(p, p.opened.1.deployment),
    ensures
        p.opened.0.spec_plans().len() == p.opened.1.raw.plans@.len()
            == p.opened.1.deployment.plans.len(),
{
    lemma_state(p, p.opened.1.deployment);
    lemma_opened_keys::<B, K>(p.opened.0, p.opened.1, p.host.0);
    reveal(coral_runtime_execution::session::opened_ok::opened_ok);
    reveal(DeploymentData::den);
}

// ---------------------------------------------------------------- The stores
/// **Two caches of one pool are of one store of pages**: a fact of each finds its pages in the
/// table of its own store, the two facts load one table, and no buffer is a copy of two tables.
proof fn lemma_one_store<S: PlacedList>(
    raw: DeploymentData,
    on: (Seq<PagedCacheLayoutData>, Seq<usize>, Seq<SpecTableShape>),
    i: int,
    j: int,
)
    requires
        one_place_each::<S>(raw) && caches_on(raw, on.0, on.1, on.2) && rows_apart(on.2)
            && caches_listed(raw, on.0),
        0 <= i < on.0.len() && 0 <= j < on.0.len() && on.0[i].den().layout.pool
            == on.0[j].den().layout.pool,
    ensures
        on.1[i] == on.1[j],
{
    let (x, y) = (lemma_cache_stored(raw, on.0, i), lemma_cache_stored(raw, on.0, j));
    let (a, e) = (raw.plans@[x.0].entry@[x.1], raw.plans@[y.0].entry@[y.1]);
    lemma_paged_unit(a, on.0[i].den());
    lemma_paged_unit(e, on.0[j].den());
    assert(by_word(raw, x) && by_word(raw, y));
    assert(alike::<S>(a, e)) by {
        reveal(one_place_each);
    }
    assert(table_in(a) == table_in(e));
    lemma_loads_own(raw, on, x, i);
    lemma_loads_own(raw, on, y, j);
    let b = a->Stores_view.cells@[0].offset.words@[0].1.buffer;
    assert(b == e->Stores_view.cells@[0].offset.words@[0].1.buffer);
    reveal(caches_on);
    reveal(rows_apart);
    assert(on.1[i] as int == on.1[j] as int);
}

/// A paged entry fact of cache `i` loads the table of the cache's store.
proof fn lemma_loads_own(
    raw: DeploymentData,
    on: (Seq<PagedCacheLayoutData>, Seq<usize>, Seq<SpecTableShape>),
    x: (int, int),
    i: int,
)
    requires
        caches_on(raw, on.0, on.1, on.2) && by_word(raw, x) && paged(raw.plans@[x.0].entry@[x.1]),
        0 <= i < on.0.len() && stores_cached_positions(
            raw.plans@[x.0].entry@[x.1].den(),
            on.0[i].den(),
        ),
    ensures
        i < on.1.len() && on.1[i] < on.2.len() && is_table(
            on.2[on.1[i] as int],
            raw.plans@[x.0].entry@[x.1]->Stores_view.cells@[0].offset.words@[0].1.buffer,
        ),
{
    let a = raw.plans@[x.0].entry@[x.1];
    lemma_paged_unit(a, on.0[i].den());
    reveal(caches_on);
    assert(facts_paged_on(raw.plans@[x.0].entry@, on.0, on.1, on.2));
    reveal(facts_paged_on);
    assert(fact_on(a, on.0, on.1, on.2));
    reveal(fact_on);
    assert(cells_on_table(a->Stores_view.cells@, on.2[on.1[i] as int]));
    reveal(cells_on_table);
    assert(is_table(on.2[on.1[i] as int], a->Stores_view.cells@[0].offset.words@[0].1.buffer));
}

/// **The stores of pages and the library's own** (`CopyGround::stores`).
proof fn lemma_ground_stores<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>)
    requires
        read_at(s, w, k) && startup_facts(s, ck) && s.path.view().sides.uses_copy_stream(),
    ensures
        ground_of(s, w).stores::<L::Kinds>(),
{
    let (p, v, g) = (s.path.view(), s.path.startup().served(), ground_of(s, w));
    let (raw, z, h) = (p.opened.1.raw, s.copied(), s.handle);
    lemma_load_plan(s, w, k);
    lemma_path(p, w.d, w.r);
    lemma_state(p, w.d);
    lemma_state_pages(p, w.d);
    lemma_pool_units(p, w.d);
    lemma_stores_len(s);
    s.path.lemma_view_opened();
    lemma_opened_copies::<B, K>(p.opened.0, p.opened.1, p.host.0);
    assert(<L::Kinds as PlacedList>::fits(raw, g.n, z.units)) by {
        s.lemma_own_opened();
        reveal(own_opened);
    }
    <L::Kinds as PlacedList>::lemma_lens(raw, g.n, 0, z.units);
    assert(one_place_each::<L::Kinds>(raw)) by {
        reveal(startup_facts);
    }
    let ts = rows_list(p.update, p.shapes());
    let (cs, of) = lemma_caches_tabled(
        raw,
        p.opened.0.spec_plans(),
        (p.pools, p.stores),
        p.update,
        p.shapes(),
    );
    lemma_plans_tabled(raw, p.opened.0.spec_plans(), (p.pools, p.stores), p.update, p.shapes());
    assert(rows_apart(ts));
    assert(stores_right(h, p.stores, p.opened.0.spec_plans())) by {
        s.lemma_stores_right();
    }
    reveal(stores_right);
    reveal(units_fit);
    // Each cache is of the store at the place of the table that its own store names.
    assert forall|i: int| 0 <= i < z.caches.len() implies z.caches[i] == cs[i].den() && 0
        <= #[trigger] z.of[i] < z.chain.len() && 0 <= z.chain[z.of[i]].0 && z.of[i] == of[i] as int
        && z.chain[z.of[i]].1 == p.pools[i].1 by {
        assert(p.pools[i].0 == cs[i].den() && p.stores.0[p.stores.1[i]].table == Some(of[i]));
        assert(chain_at(h.chain_stores(), table_of(p.stores, i), p.stores.1[i]));
        assert(h.chain_stores()[z.of[i]].store.0 == p.stores.1[i]);
    }
    assert forall|i: int, j: int|
        0 <= i < z.caches.len() && 0 <= j < z.caches.len() && (#[trigger] z.caches[i]).layout.pool
            == (#[trigger] z.caches[j]).layout.pool implies z.of[i] == z.of[j] by {
        lemma_one_store::<L::Kinds>(raw, (cs, of, ts), i, j);
        assert(z.of[i] == of[i] as int && z.of[j] == of[j] as int);
    }
    assert forall|n: int, i: int|
        0 <= n < w.r.invocations.len() && 0 <= i < z.caches.len() implies pool_pages(
        (#[trigger] w.r.invocations[n]).args,
        raw.den().plans[w.r.invocations[n].plan as int].frame,
        #[trigger] z.caches[i],
        z.chain[z.of[i]].1,
    ) by {
        reveal(pools_held);
        assert(pool_pages(
            w.r.invocations[n].args,
            w.d.plans[w.r.invocations[n].plan as int].frame,
            p.pools[i].0,
            p.pools[i].1,
        ));
        assert(z.of[i] == of[i] as int);
    }
    assert forall|n: int, x: int, c: CellStep|
        0 <= n < z.kinds.len() && 0 <= x < z.histories.len() && #[trigger] left_there(
            z,
            n,
            x,
        ).leaves(c) implies 0 < c.0.unit by {
        lemma_left_above(s, n, x, c);
    }
    // Each store has an entry for every listed record.
    assert(s.own.right() && own_stores_match_records(
        s.own,
        s.kinds@,
        p.lists.2,
        telling(s.handle.steps()),
    )) by {
        s.lemma_own_right();
        s.lemma_own_stores_match_records();
    }
    s.own.lemma_records_len();
    assert forall|x: int| 0 <= x < z.histories.len() implies z.kinds.len() <= (
    #[trigger] z.histories[x]).records.len() by {
        reveal(own_stores_match_records);
        assert(z.histories[x] == s.own.records()[x]);
    }
    reveal(CopyGround::stores);
}

// ---------------------------------------------------------------- The records
/// **What each record says of itself is what it ran with** (`CopyGround::records`), and each copy's
/// plan names units by its record's numbers alone.
proof fn lemma_ground_records<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat)
    requires
        read_at(s, w, k) && s.path.view().sides.uses_copy_stream(),
    ensures
        ground_of(s, w).records(),
{
    let (p, g) = (s.path.view(), ground_of(s, w));
    let (raw, z, r) = (p.opened.1.raw, s.copied(), w.r);
    lemma_load_plan(s, w, k);
    lemma_path(p, w.d, r);
    lemma_state(p, w.d);
    lemma_records_are(p.lists.2, r);
    lemma_opened_copies_len::<B, K>(p);
    lemma_opened_copies::<B, K>(p.opened.0, p.opened.1, p.host.0);
    p.homes.lemma_kept(raw);
    assert(copies_right(z)) by {
        reveal(ExecutionState::state_holds);
    }
    assert(record_ranges_from_open(raw, r, g.h)) by {
        reveal(record_ranges_from_open);
        p.homes.lemma_fits(raw, p.opened.1.load_plan);
    }
    assert forall|n: int| 0 <= n < r.invocations.len() implies ({
        let q = (#[trigger] r.invocations[n]).plan;
        &&& q == z.records[n].plan && r.invocations[n].args == z.records[n].args && q
            < raw.plans@.len() && args_ok(raw.den(), q, r.invocations[n].args)
        &&& z.kinds[n] is Copies ==> blocks_said(raw, q as int) && says_no_word(raw, q as int)
    }) by {
        let q = r.invocations[n].plan as int;
        assert(p.lists.2[n].plan == q);
        assert(q < w.d.plans.len()) by {
            reveal(plans_run);
        }
        lemma_args_fit(p, w.d, n);
        if z.kinds[n] is Copies {
            lemma_noted_kind(s, w, n);
            assert(is_copying(z, n));
            let po = p.opened.0.spec_plans()[q];
            reveal(copy_stream_eligible);
            assert(plan_keeps(raw, po, q));
            lemma_opened_plan::<B, K>(p.opened.0, p.opened.1, p.host.0, q);
            reveal(plan_ok);
        }
    }
    reveal(CopyGround::records);
}

// ---------------------------------------------------------------- All of it
/// **The session's data meets all that `CopyGround` asks**, when the copies go to the copy stream.
pub(super) proof fn lemma_ground_ready<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>)
    requires
        read_at(s, w, k) && startup_facts(s, ck) && s.path.view().sides.uses_copy_stream(),
    ensures
        ground_of(s, w).ready::<L::Kinds>() && ground_of(s, w).z.raw.den() == w.d,
{
    lemma_ground_planned(s, w, k, ck);
    lemma_ground_stores(s, w, k, ck);
    lemma_ground_records(s, w, k);
    lemma_load_plan(s, w, k);
    lemma_state(s.path.view(), w.d);
    lemma_opened_copies::<B, K>(
        s.path.view().opened.0,
        s.path.view().opened.1,
        s.path.view().host.0,
    );
}

} // verus!
