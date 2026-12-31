//! **A step that is not over names no page but those of its record's batched requests**
//! (`lemma_reads_own_pages`, `lemma_writes_own_pages`): stated of an op of a record that runs steps
//! of requests, read on the op's own past, for one cache of the pools.
//!
//! The proof has four parts, each shown elsewhere: verified startup's checks of the plan
//! (`names::reads_listed`, `table_of::caches_on`), the words of the record's tables on the op's
//! past (`past`, beside `records_upload`), what one event names by such words (`step_pages`), and
//! what the session noted of the record's batched requests (`step_pages::lemma_placed_lies`).
//!
//! **Nothing here uses that no two calls race**, so the proof that a copy and a step do not race
//! may use it.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::records_upload::{
    past::{
        Reader, chains_on, lemma_pages_on_past, lemma_read_tables, lemma_slots_on_past, reads_log,
        tables_logged, tables_of,
    },
    table_read,
};
use super::records_upload_staged::Checked;
#[cfg(verus_keep_ghost)]
use super::records_upload_staged::checked_for;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    names::concurrent_page_copies::{pool_alone, other_reads_apart},
    names::reads_listed::{
        event_reads_by_tables, in_copy, plan_reads_by_tables, read_by_tables, unit_reads_by_tables,
        PoolReadTables,
    },
    names::words::copied_before,
    pool_rows::pool_pages,
    step_pages::{
        lemma_consults_placed, placed, lemma_reads_none, lemma_reads_placed, lemma_writes_none,
        lemma_writes_placed, reads_placed, writes_placed,
    },
};
use coral_runtime_execution::session::path::view::PathView;
use coral_runtime_table_checks::staged_facts::record_open::UploadChain;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    table_of::{
        blocks_on, caches_on, event_on, lemma_cache_table, lemma_cache_written, rows_apart,
        stores_on, writers_on,
    },
    table_words::{is_table, lemma_page_reads, plan_reads},
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{views_den, DeploymentData, EventData, PlanData};
use coral_plan_ir::ids::BufferIx;
use coral_plan_dataflow::kept_named::PageKey;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    cache_writers::event_off_cache,
    kept_covers::paged,
    kept_named::found_by_page,
    kept_cache_writes::{event_writes_at_slots, cached_position_bytes},
};
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayoutData;
use coral_runtime_plugin::plugin::backend::Backend;
use coral_runtime_plugin::plugin::backend::HostKernel;
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{args_ok, contract_of};
use coral_spec::execution::kernel_contract::AtomicEvent;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{ints_hold, views_write_bytes};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::contract_reads;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::past_mem;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The caches of the pools, as verified startup listed them, and for each the number of its store's
/// block table.
pub(in crate::execution_state) ghost struct Pools {
    /// The caches.
    pub(in crate::execution_state) cs: Seq<PagedCacheLayoutData>,
    /// The store of each cache.
    pub(in crate::execution_state) of: Seq<usize>,
}

/// A page of `positions` cached positions has `cells` places, `n` for each cached position.
pub(in crate::execution_state) open spec fn row_stands_for(
    n: int,
    positions: int,
    cells: int,
) -> bool {
    n * positions == cells
}

/// **What verified startup says of the record's plan and the pools**: each cache is read and
/// written by the table of its own store, each event reads a pool by the record's own tables, and a
/// page of a store has as many places as the cached positions in any fact about it stand for.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn pools_read_by_tables(x: Checked, s: Pools) -> bool {
    &&& caches_on(x.raw, s.cs, s.of, x.tables) && rows_apart(x.tables) && plan_reads_by_tables(
        x.raw,
        x.plan,
        x.uploads_and_places.1,
        s.cs,
    )
    &&& x.uploads_and_places.1.cells@.len() == x.tables.len()
    &&& forall|e: int| 0 <= e < x.tables.len() ==> plan_reads(x.raw, x.plan, #[trigger] x.tables[e])
    &&& forall|f: int, key: PageKey, e: int|
        0 <= f < x.raw.plans@[x.plan].entry@.len() && paged(x.raw.plans@[x.plan].entry@[f])
            && #[trigger] found_by_page(x.raw.plans@[x.plan].entry@[f].den(), key) && 0 <= e
            < x.tables.len() && #[trigger] is_table(x.tables[e], BufferIx(key.table))
            ==> table_read(x.raw, BufferIx(key.table)) && exists|n: int| #[trigger]
            row_stands_for(n, key.rows as int, x.uploads_and_places.1.cells@[e].at.cells as int)
}

/// The event that op `u.i` runs, its arguments, and the memory that its own past left.
pub(in crate::execution_state) open spec fn event_run(d: Deployment, r: Run, u: Reader) -> (
    AtomicEvent,
    (Mem, Args),
) {
    let o = r.trace.ops[u.i];
    let st = r.invocations[o.step as int];
    (contract_of(d, st.plan, o.unit as int).events[o.local as int], (past_mem(d, r, u.i), st.args))
}

/// What is asked of the op and its record: the op reads the log, its record's tables are noted as
/// `x`, and each block table lies on the op's GPU.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn runs_by<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: Reader,
    x: Checked,
) -> bool {
    let (o, mem) = (r.trace.ops[u.i], event_run(d, r, u).1);
    let raw = p.opened.1.raw;
    &&& reads_log(p, d, r, u) && chains_on(p, r, u) && tables_logged(p, d, r, o.step as int, x) && d
        == raw.den() && x.raw == raw && x.plan == r.invocations[o.step as int].plan
    &&& 0 <= x.plan < raw.plans@.len() && o.unit < raw.plans@[x.plan].units@.len() && o.local
        < raw.contracts@[raw.plans@[x.plan].units@[o.unit as int].contract.0 as int].events@.len()
    &&& event_run(d, r, u).0
        == raw.contracts@[raw.plans@[x.plan].units@[o.unit as int].contract.0 as int].events@[o.local as int].den()
    &&& args_ok(d, x.plan as nat, mem.1) && ints_hold(event_run(d, r, u).0.int_pre, mem.0, mem.1)
    &&& forall|e: int, b: BufferIx|
        0 <= e < x.tables.len() && #[trigger] is_table(x.tables[e], b) && table_read(raw, b)
            ==> mem.1.base[BufferId(b.0 as nat)].device == u.g
}

/// The store whose block table a fact of cache `i` names is the cache's own.
proof fn lemma_read_table_of_own_store(
    x: Checked,
    s: Pools,
    at: (int, int),
    i: int,
    o: PoolReadTables,
)
    requires
        pools_read_by_tables(x, s) && 0 <= i < s.cs.len() && 0 <= x.plan < x.raw.plans@.len()
            && stores_on(x.uploads_and_places.1.cells@, x.tables),
        read_by_tables(x.raw, x.plan, x.uploads_and_places.1, at, s.cs[i], o),
    ensures
        0 <= o.store_index < x.tables.len() && o.store_index == s.of[i] && is_table(
            x.tables[o.store_index],
            BufferIx(o.key.table),
        ),
{
    reveal(pools_read_by_tables);
    reveal(read_by_tables);
    let a = x.raw.plans@[x.plan].entry@[o.entry_fact];
    assert(x.raw.plans@[x.plan].entry@.contains(a));
    lemma_cache_table(x.raw, x.plan, (s.cs, s.of, x.tables), a, o.key, i);
    lemma_cache_written(x.raw, s.cs, s.of, x.tables, i);
    assert(is_table(x.tables[o.store_index], BufferIx(o.key.table))) by {
        reveal(stores_on);
        assert(blocks_on(
            x.uploads_and_places.1.cells@[o.store_index].blocks@,
            x.tables[o.store_index],
        ));
        reveal(blocks_on);
        let y = choose|y: int|
            0 <= y < x.uploads_and_places.1.cells@[o.store_index].blocks@.len()
                && x.uploads_and_places.1.cells@[o.store_index].blocks@[y] == BufferIx(o.key.table);
        assert(is_table(
            x.tables[o.store_index],
            x.uploads_and_places.1.cells@[o.store_index].blocks@[y],
        ));
    }
    reveal(rows_apart);
}

/// **What the op loads of cache `i` lies in pages that hold a position of its record's batched
/// requests.**
pub(in crate::execution_state) proof fn lemma_reads_own_pages<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: Reader,
    x: Checked,
    s: Pools,
    on: (int, int),
)
    requires
        runs_by(p, d, r, u, x) && pools_read_by_tables(x, s) && 0 <= on.0 < s.cs.len(),
    ensures
        reads_placed(
            event_run(d, r, u).1,
            event_run(d, r, u).0,
            s.cs[on.0].layout.pool,
            s.cs[on.0].den(),
            on.1,
            tables_of(x, s.of[on.0] as int),
        ),
{
    let ((i, units), op) = (on, r.trace.ops[u.i]);
    let (at, c, (e, mem)) = ((op.unit as int, op.local as int), s.cs[i], event_run(d, r, u));
    let (raw, q) = (x.raw, x.plan);
    let ed = raw.contracts@[raw.plans@[q].units@[at.0].contract.0 as int].events@[at.1];
    reveal(runs_by);
    assert(checked_for(x, mem.1)) by {
        reveal(tables_logged);
    }
    assert(stores_on(x.uploads_and_places.1.cells@, x.tables) && x.block_and_made.1.cells
        == x.uploads_and_places.1.cells@) by {
        reveal(checked_for);
    }
    assert(e.reads == views_den(ed.reads@)) by {
        reveal(EventData::den);
    }
    assert(event_reads_by_tables(raw, q, x.uploads_and_places.1, at, c)) by {
        reveal(pools_read_by_tables);
        reveal(plan_reads_by_tables);
        assert(unit_reads_by_tables(raw, q, x.uploads_and_places.1, at.0, s.cs));
        reveal(unit_reads_by_tables);
    }
    reveal(event_reads_by_tables);
    if exists|o: PoolReadTables| #[trigger]
        read_by_tables(raw, q, x.uploads_and_places.1, at, c, o) {
        let o = choose|o: PoolReadTables| #[trigger]
            read_by_tables(raw, q, x.uploads_and_places.1, at, c, o);
        lemma_read_table_of_own_store(x, s, at, i, o);
        reveal(read_by_tables);
        reveal(in_copy);
        let chain = choose|z: UploadChain| #[trigger]
            copied_before(
                raw,
                q,
                x.uploads_and_places.1.cells@[o.store_index].at,
                o.row_tables,
                at.0,
                z,
            );
        lemma_read_tables(p, d, r, u, (x, o.store_index), (o.row_tables, chain));
        let a = raw.plans@[q].entry@[o.entry_fact];
        assert(raw.plans@[q].entry@.contains(a));
        reveal(pools_read_by_tables);
        assert(plan_reads(raw, q, x.tables[o.store_index]));
        lemma_page_reads(raw, q, x.tables[o.store_index], a, o.key);
        let n = choose|n: int| #[trigger]
            row_stands_for(
                n,
                o.key.rows as int,
                x.uploads_and_places.1.cells@[o.store_index].at.cells as int,
            );
        lemma_pages_on_past(p, d, r, u, (x, o.store_index), chain, (o.key, n));
        assert(d.plans[q].frame == raw.plans@[q].frame.den()) by {
            reveal(DeploymentData::den);
            reveal(PlanData::den);
        }
        coral_plan_analysis::inside::lemma_frame_params(d, q as nat, mem.1, raw.plans@[q].frame);
        assert(o.row_tables.cells == x.uploads_and_places.1.cells@[o.store_index].at.cells) by {
            reveal(copied_before);
            reveal(coral_runtime_table_checks::staged_facts::cell_facts::same_tables_at);
        }
        lemma_reads_placed(
            raw.plans@[q].frame,
            e,
            o.pool_read,
            (c.den(), units),
            mem,
            tables_of(x, o.store_index),
            (o.key, n, o.row_tables),
        );
        assert(o.pool_read.pool == c.layout.pool) by {
            reveal(coral_plan_dataflow::pool_reads::cached_positions_within);
        }
    } else {
        assert forall|k: int|
            0 <= k < e.reads.len() implies coral_plan_dataflow::pool_reads::cells_elsewhere(
            #[trigger] e.reads[k],
            c.layout.pool,
        ) by {
            assert(e.reads[k] == ed.reads@[k].den());
        }
        lemma_reads_none(e, c.layout.pool, (c.den(), units), mem, tables_of(x, s.of[i] as int));
    }
}

/// **What the op stores of cache `i` lies in pages that hold a new step of its record.**
pub(in crate::execution_state) proof fn lemma_writes_own_pages<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: Reader,
    x: Checked,
    s: Pools,
    on: (int, int),
)
    requires
        runs_by(p, d, r, u, x) && pools_read_by_tables(x, s) && 0 <= on.0 < s.cs.len(),
        ({
            let (c, (e, mem)) = (s.cs[on.0], event_run(d, r, u));
            &&& event_writes_at_slots(d, x.plan as nat, e, c.den()) && pool_pages(
                mem.1,
                d.plans[x.plan].frame,
                c.den(),
                on.1,
            ) && 0 < c.rows_per_page && 1 <= c.places
            &&& x.uploads_and_places.1.cells@[s.of[on.0] as int].at.cells == c.places
                * c.rows_per_page
        }),
    ensures
        writes_placed(
            event_run(d, r, u).1,
            event_run(d, r, u).0,
            s.cs[on.0].den(),
            on.1,
            tables_of(x, s.of[on.0] as int),
        ),
{
    let ((i, units), op) = (on, r.trace.ops[u.i]);
    let (at, c, (e, mem)) = ((op.unit as int, op.local as int), s.cs[i], event_run(d, r, u));
    reveal(runs_by);
    assert(checked_for(x, mem.1)) by {
        reveal(tables_logged);
    }
    assert(x.block_and_made.1.cells == x.uploads_and_places.1.cells@) by {
        reveal(checked_for);
    }
    reveal(pools_read_by_tables);
    lemma_cache_written(x.raw, s.cs, s.of, x.tables, i);
    let t = s.of[i] as int;
    assert(event_on(x.raw, (x.plan, at.0, at.1), c.den(), x.tables[t])) by {
        reveal(writers_on);
    }
    reveal(event_on);
    if event_off_cache(
        d,
        x.plan as nat,
        contract_of(d, x.plan as nat, at.0).events[at.1],
        c.den(),
    ) {
        lemma_writes_none((d, x.plan as nat), e, (c.den(), units), mem, tables_of(x, t));
    } else {
        lemma_slots_on_past(p, d, r, u, x, t);
        lemma_writes_placed((d, x.plan as nat), e, (c.den(), units), mem, tables_of(x, t));
    }
}

/// **What op `u.i` consults of cache `by.0` lies in its record's own pages, and what it may store
/// there in pages that hold a new step of it.** `by.0`: the cache. `by.1`: the pages of its store.
/// `by.2`: the memory where the op ends, on its own past; a cached position of the pool; and a byte
/// of it that the op consults.
pub(in crate::execution_state) proof fn lemma_consults_own_pages<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: Reader,
    x: Checked,
    s: Pools,
    by: (int, int, (Mem, int, Addr)),
)
    requires
        runs_by(p, d, r, u, x) && pools_read_by_tables(x, s) && 0 <= by.0 < s.cs.len()
            && pool_alone(x.raw, x.plan, s.cs[by.0].layout.pool),
        ({
            let (c, (e, mem)) = (s.cs[by.0], event_run(d, r, u));
            &&& event_writes_at_slots(d, x.plan as nat, e, c.den()) && pool_pages(
                mem.1,
                d.plans[x.plan].frame,
                c.den(),
                by.1,
            ) && 0 < c.rows_per_page && 1 <= c.places
            &&& x.uploads_and_places.1.cells@[s.of[by.0] as int].at.cells == c.places
                * c.rows_per_page
            &&& 0 <= by.2.1 < by.1 * c.rows_per_page && cached_position_bytes(
                mem.1,
                c.den(),
                by.2.1,
            ).contains(by.2.2) && contract_reads(e, mem.1, mem.0, by.2.0).contains(by.2.2)
        }),
    ensures
        ({
            let ((e, mem), j) = (event_run(d, r, u), tables_of(x, s.of[by.0] as int));
            let page = by.2.1 / s.cs[by.0].rows_per_page as int;
            &&& placed(j.pages, j.batch, j.cells.cells as int, false).contains(page)
            &&& views_write_bytes(mem.0, mem.1, e.writes).contains(by.2.2) ==> placed(
                j.pages,
                j.batch,
                j.cells.cells as int,
                true,
            ).contains(page)
        }),
{
    let ((i, units), op) = ((by.0, by.1), r.trace.ops[u.i]);
    let (c, (e, mem), raw) = (s.cs[i], event_run(d, r, u), x.raw);
    let (un, lo) = (op.unit as int, op.local as int);
    lemma_reads_own_pages(p, d, r, u, x, s, (i, units));
    lemma_writes_own_pages(p, d, r, u, x, s, (i, units));
    reveal(runs_by);
    let f = raw.plans@[x.plan].frame;
    let ed = raw.contracts@[raw.plans@[x.plan].units@[un].contract.0 as int].events@[lo];
    assert(d.plans[x.plan].frame == f.den()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    assert(other_reads_apart(raw, x.plan, (un, lo), c.layout.pool)) by {
        reveal(pool_alone);
    }
    reveal(other_reads_apart);
    lemma_consults_placed(
        (d, x.plan as nat),
        (f, ed, c.layout.pool),
        (c.den(), units),
        (mem.0, by.2.0, mem.1),
        tables_of(x, s.of[i] as int),
        by.2.1,
        by.2.2,
    );
}

} // verus!
