//! **Every block table of a path, each with its own notes.** `groups` states what holds for one
//! table (`table_matches_notes`). This module states it for each table (`tables_each`), with what a
//! later path keeps of them (`tables_later`) and what a submission adds (`noted_all`).
//!
//! A submission sends the runs of table 0, then those of table 1, and so on, then the token record.
//! So the first record of table `i` comes after the submission's first record by as many records as
//! the tables before it have runs (`ahead`).
#[cfg(verus_keep_ghost)]
use {
    crate::session::homes::AllocationRange,
    crate::session::opened_plans::PlanOpened,
    crate::session::path::groups::{runs_given, table_matches_notes, writers_right},
    crate::session::path::tables::noted,
    crate::session::path::view::TableNotes,
    coral_collections::ragged::Ragged,
    coral_runtime_table_checks::staged_facts::device_table::TableRun,
    coral_runtime_table_checks::staged_facts::record_group::{
        all_runs, runs_of_tables_below, StepTableUpdate,
    },
    coral_runtime_table_checks::frame_names::kind::InvocationKind,
    coral_runtime_table_checks::staged_facts::record_writer::plain::{
        facts_placed, first_tables_use_table,
    },
    coral_runtime_table_checks::staged_facts::record_writer::PlanBlockWriter,
    coral_runtime_table_checks::staged_facts::table_of::{
        blocks_on, caches_on, pass_table, passes_on, rows_apart, stores_on,
    },
    coral_runtime_table_checks::staged_facts::table_open::{rows_of, table_opened, UpdatePlan},
    coral_runtime_table_checks::staged_facts::table_words::{is_table, SpecTableShape},
    coral_runtime_runner::runner::record::kept::InvocationSubmission,
    coral_plan_ir::data::{DeploymentData, FrameData},
    coral_plan_ir::ids::BufferIx,
    coral_plan_dataflow::kept_cache_writes::{
        caches_listed, PagedCacheLayout, PagedCacheLayoutData,
    },
    coral_spec::execution::run::written::SubmittedInvocation,
};
use coral_runtime_session_tables::ids::StoreShape;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The tables of a path
/// The tables of a path that was just opened: nothing was noted about them. `shapes`: for each
/// table, its number of rows and the entries of a row. `pools`: for each, the number of pages of
/// its store.
#[verifier::opaque]
pub open spec fn initial_table_notes(shapes: Seq<(int, int)>, pools: Seq<int>) -> Seq<TableNotes> {
    Seq::new(
        shapes.len(),
        |i: int|
            TableNotes {
                shape: shapes[i],
                page_count: pools[i],
                notes: (Seq::empty(), Seq::empty(), Seq::empty()),
            },
    )
}

/// The entries of `initial_table_notes`, one by one.
pub proof fn lemma_tables_new(shapes: Seq<(int, int)>, pools: Seq<int>)
    ensures
        initial_table_notes(shapes, pools).len() == shapes.len(),
        forall|i: int|
            0 <= i < shapes.len() ==> (#[trigger] initial_table_notes(shapes, pools)[i]) == (
            TableNotes {
                shape: shapes[i],
                page_count: pools[i],
                notes: (Seq::empty(), Seq::empty(), Seq::empty()),
            }),
        initial_table_notes(shapes, pools).map_values(|t: TableNotes| t.shape) == shapes,
{
    reveal(initial_table_notes);
    assert(initial_table_notes(shapes, pools).map_values(|t: TableNotes| t.shape) =~= shapes);
}

/// **The pages of each cache are units of its store, and the table that the store names is the one
/// whose words name these pages.** `of`: for each table, how many pages its words may name. A store
/// may name no table only if the session has none. `pools` and `stores` are as in the view.
#[verifier::opaque]
pub open spec fn pools_on_tables(
    pools: Seq<(PagedCacheLayout, int)>,
    stores: (Seq<StoreShape>, Seq<int>),
    of: Seq<int>,
) -> bool {
    forall|c: int|
        #![trigger pools[c]]
        #![trigger stores.1[c]]
        0 <= c < pools.len() ==> match stores.0[stores.1[c]].table {
            Some(t) => t < of.len() && pools[c].1 == of[t as int],
            None => of.len() == 0,
        }
}

/// **Case: a store of 520 pages that is read through a window, beside a full store of 8192, is
/// refused if it names the full store's table.** A check that compared every cache with the first
/// table would accept the first cache and refuse a correct second one. With the numbers the other
/// way round, it would take a page of one store for a page of the other.
proof fn lemma_window_on_full_refused(
    pools: Seq<(PagedCacheLayout, int)>,
    stores: (Seq<StoreShape>, Seq<int>),
)
    requires
        pools.len() == 2 && pools[1].1 == 520 && stores.1 == seq![0int, 1int] && stores.0.len() == 2
            && stores.0[1].table == Some(0usize),
    ensures
        !pools_on_tables(pools, stores, seq![8192int, 520int]),
{
    reveal(pools_on_tables);
    let of = seq![8192int, 520int];
    assert(stores.1[1] == 1 && of[0] == 8192);
    if pools_on_tables(pools, stores, of) {
        assert(pools[1].1 == of[0]);
    }
}

/// The block tables, in order, in the form with which the plans are compared.
#[verifier::opaque]
pub open spec fn rows_list(update: Ragged<UpdatePlan>, shapes: Seq<(int, int)>) -> Seq<
    SpecTableShape,
> {
    Seq::new(shapes.len(), |t: int| rows_of(update@[t], Some(shapes[t])))
}

/// The entries of `rows_list`, one by one.
pub proof fn lemma_rows_list(update: Ragged<UpdatePlan>, shapes: Seq<(int, int)>)
    ensures
        rows_list(update, shapes).len() == shapes.len(),
        forall|t: int|
            0 <= t < shapes.len() ==> #[trigger] rows_list(update, shapes)[t] == rows_of(
                update@[t],
                Some(shapes[t]),
            ),
{
    reveal(rows_list);
}

/// **Each cache is read and written through the block table of its own store** (`caches_on`): the
/// caches are those of the plans' entry facts, in the order of `pools`, and the table that the
/// store of cache `i` names is the one that the cache's facts load.
#[verifier::opaque]
pub open spec fn caches_tabled(
    raw: DeploymentData,
    pools: Seq<(PagedCacheLayout, int)>,
    stores: (Seq<StoreShape>, Seq<int>),
    ts: Seq<SpecTableShape>,
) -> bool {
    exists|cs: Seq<PagedCacheLayoutData>, of: Seq<usize>| #[trigger]
        caches_on(raw, cs, of, ts) && caches_listed(raw, cs) && names_tables(cs, of, pools, stores)
}

/// `cs` are the caches of `pools`, and `of` the tables that their stores name.
#[verifier::opaque]
pub open spec fn names_tables(
    cs: Seq<PagedCacheLayoutData>,
    of: Seq<usize>,
    pools: Seq<(PagedCacheLayout, int)>,
    stores: (Seq<StoreShape>, Seq<int>),
) -> bool {
    &&& cs.len() == pools.len() && of.len() == pools.len()
    &&& forall|i: int|
        #![trigger pools[i]]
        #![trigger of[i]]
        0 <= i < pools.len() ==> cs[i].den() == pools[i].0 && stores.0[stores.1[i]].table == Some(
            of[i],
        )
}

/// **The records of every plan that runs steps find the pages of each store in that store's table**
/// (`stores_on`): no record that was checked with one store's pages looks them up in the table of
/// another. A plan that only proposes has cells for each of its passes instead, and all of them
/// find their pages in table `at` (`pass_tabled`), that of the store which has the passes'
/// positions (`pass_table_index`).
#[verifier::opaque]
pub open spec fn plans_tabled<U>(
    plans: Seq<PlanOpened<U>>,
    ts: Seq<SpecTableShape>,
    at: int,
) -> bool {
    forall|q: int|
        0 <= q < plans.len() ==> steps_tabled(#[trigger] plans[q], ts) && pass_tabled(
            plans[q],
            pass_table(ts, at),
        )
}

/// The first store from `t` on that has the passes' positions (`StoreShape::pass_rows`); 0 if none
/// has them.
// verus-lint: allow(no-new-open-spec): one lookup and one field a place
pub open spec fn pass_store_from(stores: Seq<StoreShape>, t: int) -> int
    decreases stores.len() - t,
{
    if t < 0 || t >= stores.len() {
        0
    } else if stores[t].pass_rows {
        t
    } else {
        pass_store_from(stores, t + 1)
    }
}

/// Computes `pass_store_from` from the first store on.
pub fn find_pass_store(stores: &[StoreShape]) -> (t: usize)
    ensures
        t == pass_store_from(stores@, 0) && (t < stores@.len() || t == 0),
{
    let mut t: usize = 0;
    while t < stores.len()
        invariant
            t <= stores@.len() && pass_store_from(stores@, 0) == pass_store_from(stores@, t as int),
        decreases stores@.len() - t,
    {
        if stores[t].pass_rows {
            return t;
        }
        t += 1;
    }
    0
}

/// **The index of the table for a plan that only proposes: that of the store which has the
/// positions of its passes**, wherever it stands among the tables. If no store has them, or it
/// names no table, it is that of store 0, or 0.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn pass_table_index(stores: Seq<StoreShape>) -> int {
    let t = pass_store_from(stores, 0);
    if t < stores.len() && stores[t].table is Some {
        stores[t].table->0 as int
    } else {
        0
    }
}

/// Computes `pass_table_index`.
pub fn find_pass_table(stores: &[StoreShape]) -> (at: usize)
    ensures
        at == pass_table_index(stores@),
{
    let t = find_pass_store(stores);
    if t >= stores.len() {
        return 0;
    }
    stores[t].table.unwrap_or(0)
}

/// What `plans_tabled` says of a plan that does not only propose.
// verus-lint: allow(no-new-open-spec): one implication over an opaque fact
pub open spec fn steps_tabled<U>(po: PlanOpened<U>, ts: Seq<SpecTableShape>) -> bool {
    !(po.spec_plan_invocation_kind() is Proposes) ==> stores_on(po.spec_table_places().cells@, ts)
}

/// What `plans_tabled` says of a plan that only proposes. Its passes find their pages in table `t`.
/// If its block does not decide a fact of its copies, that fact is about a cache write through `t`
/// (`facts_placed`). Its reads of rows that earlier records left go through `t` too
/// (`first_tables_use_table`).
// verus-lint: allow(no-new-open-spec): one implication over three opaque facts
pub open spec fn pass_tabled<U>(po: PlanOpened<U>, t: SpecTableShape) -> bool {
    po.spec_plan_invocation_kind() is Proposes ==> passes_on(po.spec_table_places().cells@, t)
        && facts_placed(po.spec_uploads(), t) && (po.spec_plain_writer() matches Some(w)
        ==> first_tables_use_table(w.first@, t))
}

/// Control: a plan that only proposes is refused if any of its passes has its cells on another
/// table than number `at`. That holds for the first table too, if the store that has the passes'
/// positions names the second.
proof fn lemma_pass_on_other_table_refused<U>(
    plans: Seq<PlanOpened<U>>,
    ts: Seq<SpecTableShape>,
    at: int,
    q: int,
    e: int,
    b: BufferIx,
)
    requires
        0 <= q < plans.len() && plans[q].spec_plan_invocation_kind() is Proposes && 0 <= e
            < plans[q].spec_table_places().cells@.len(),
        plans[q].spec_table_places().cells@[e].blocks@.contains(b) && !is_table(
            pass_table(ts, at),
            b,
        ),
    ensures
        !plans_tabled(plans, ts, at),
{
    reveal(plans_tabled);
    reveal(passes_on);
    reveal(blocks_on);
    if plans_tabled(plans, ts, at) {
        assert(pass_tabled(plans[q], pass_table(ts, at)));
        let bs = plans[q].spec_table_places().cells@[e].blocks@;
        assert(blocks_on(bs, pass_table(ts, at)));
        let i = choose|i: int| 0 <= i < bs.len() && bs[i] == b;
        assert(is_table(pass_table(ts, at), bs[i]));
    }
}

/// How many pages the plan's passes load at places that no word of its block gives.
// verus-lint: allow(no-new-open-spec): one field of the plan's writer, or nothing
pub open spec fn pages_aside<U>(po: PlanOpened<U>) -> u32 {
    match po.spec_plain_writer() {
        Some(w) => w.aside,
        None => 0,
    }
}

/// **The pages that a plan which only proposes loads at places that no word gives belong to no
/// request**: the store through whose table its passes find their pages sets aside at least as
/// many. Without a store, no such plan may load any.
#[verifier::opaque]
pub open spec fn passes_aside<U>(plans: Seq<PlanOpened<U>>, stores: Seq<StoreShape>) -> bool {
    forall|q: int|
        0 <= q < plans.len() && (#[trigger] plans[q]).spec_plan_invocation_kind() is Proposes
            ==> pages_aside(plans[q]) <= if stores.len() > 0 {
            stores[pass_store_from(stores, 0)].reserved_pages
        } else {
            0
        }
}

/// **A page number is looked up in the table of its own store, and in no other**: for each cache
/// and for each plan's records. No buffer is a copy of two tables. `pools` has the caches and their
/// stores.
#[verifier::opaque]
pub open spec fn pages_tabled<U>(
    raw: DeploymentData,
    plans: Seq<PlanOpened<U>>,
    pools: (Seq<(PagedCacheLayout, int)>, (Seq<StoreShape>, Seq<int>)),
    update: Ragged<UpdatePlan>,
    shapes: Seq<(int, int)>,
) -> bool {
    let ts = rows_list(update, shapes);
    caches_tabled(raw, pools.0, pools.1, ts) && plans_tabled(plans, ts, pass_table_index(pools.1.0))
        && rows_apart(ts) && passes_aside(plans, pools.1.0)
}

/// What `pages_tabled` says of each plan: its records find the pages of store `e` in table `e`, and
/// a plan that only proposes finds those of every pass through the table of the store that has the
/// passes' positions. No buffer is a copy of two tables.
pub proof fn lemma_plans_tabled<U>(
    raw: DeploymentData,
    plans: Seq<PlanOpened<U>>,
    pools: (Seq<(PagedCacheLayout, int)>, (Seq<StoreShape>, Seq<int>)),
    update: Ragged<UpdatePlan>,
    shapes: Seq<(int, int)>,
)
    requires
        pages_tabled(raw, plans, pools, update, shapes),
    ensures
        rows_apart(rows_list(update, shapes)),
        forall|q: int|
            0 <= q < plans.len() ==> steps_tabled(#[trigger] plans[q], rows_list(update, shapes))
                && pass_tabled(
                plans[q],
                pass_table(rows_list(update, shapes), pass_table_index(pools.1.0)),
            ),
{
    reveal(pages_tabled);
    reveal(plans_tabled);
}

/// What `pages_tabled` says of the caches: `x.0` is their list, and `x.1` has for each the table
/// that its store names.
pub proof fn lemma_caches_tabled<U>(
    raw: DeploymentData,
    plans: Seq<PlanOpened<U>>,
    pools: (Seq<(PagedCacheLayout, int)>, (Seq<StoreShape>, Seq<int>)),
    update: Ragged<UpdatePlan>,
    shapes: Seq<(int, int)>,
) -> (x: (Seq<PagedCacheLayoutData>, Seq<usize>))
    requires
        pages_tabled(raw, plans, pools, update, shapes),
    ensures
        caches_on(raw, x.0, x.1, rows_list(update, shapes)) && caches_listed(raw, x.0),
        x.0.len() == pools.0.len() && x.1.len() == pools.0.len(),
        forall|i: int|
            #![trigger pools.0[i]]
            #![trigger x.1[i]]
            0 <= i < pools.0.len() ==> x.0[i].den() == pools.0[i].0 && pools.1.0[pools.1.1[i]].table
                == Some(x.1[i]),
{
    reveal(pages_tabled);
    reveal(caches_tabled);
    let ts = rows_list(update, shapes);
    let (cs, of) = choose|cs: Seq<PagedCacheLayoutData>, of: Seq<usize>| #[trigger]
        caches_on(raw, cs, of, ts) && caches_listed(raw, cs) && names_tables(
            cs,
            of,
            pools.0,
            pools.1,
        );
    reveal(names_tables);
    (cs, of)
}

/// **No plan writes two tables**: no plan is in the lists of two tables. `table_opened` for one
/// table speaks only of that table's update plans, so it would not exclude a plan that is in two
/// lists and writes both tables.
#[verifier::opaque]
pub open spec fn plans_apart(update: Ragged<UpdatePlan>) -> bool {
    forall|i: int, j: int, x: int, y: int|
        #![trigger update@[i][x], update@[j][y]]
        0 <= i < update@.len() && 0 <= j < update@.len() && i != j && 0 <= x < update@[i].len() && 0
            <= y < update@[j].len() ==> update@[i][x].plan != update@[j][y].plan
}

/// Update plans of two tables are two different plans.
pub proof fn lemma_two_plans(update: Ragged<UpdatePlan>, a: (int, int), b: (int, int))
    requires
        plans_apart(update),
        0 <= a.0 < update@.len() && 0 <= b.0 < update@.len() && a.0 != b.0,
        0 <= a.1 < update@[a.0].len() && 0 <= b.1 < update@[b.0].len(),
    ensures
        update@[a.0][a.1].plan != update@[b.0][b.1].plan,
{
    reveal(plans_apart);
}

/// Buffers `a` and `b` of the frame are different, and in different allocations.
// verus-lint: allow(no-new-open-spec): two comparisons
pub open spec fn buffers_apart(f: FrameData, a: BufferIx, b: BufferIx) -> bool {
    a.0 != b.0 && (a.0 < f.buffers@.len() && b.0 < f.buffers@.len() ==> f.buffers@[a.0 as int].alloc
        != f.buffers@[b.0 as int].alloc)
}

/// **No two tables share a buffer or an allocation**, in any plan that writes one of them. So an
/// upload to one table, submitted and perhaps not finished, touches no byte of another. The buffers
/// of a table are those that its first update plan writes; its other plans write the same ones.
#[verifier::opaque]
pub open spec fn tables_apart(raw: DeploymentData, update: Ragged<UpdatePlan>) -> bool {
    forall|i: int, j: int|
        0 <= i < update@.len() && 0 <= j < update@.len() && i != j ==> copies_apart(
            raw,
            #[trigger] update@[i],
            #[trigger] update@[j],
        )
}

/// `tables_apart` for two tables: the copies that the first plan of `a` writes, and those that any
/// plan of `b` writes, in that plan's frame.
#[verifier::opaque]
pub open spec fn copies_apart(raw: DeploymentData, a: Seq<UpdatePlan>, b: Seq<UpdatePlan>) -> bool {
    forall|c: int, y: int, e: int|
        #![trigger a[0].copies@[c], b[y].copies@[e]]
        0 <= c < a[0].copies@.len() && 0 <= y < b.len() && 0 <= e < b[y].copies@.len()
            ==> buffers_apart(
            raw.plans@[b[y].plan as int].frame,
            a[0].copies@[c].table,
            b[y].copies@[e].table,
        )
}

/// `tables_apart` for copy `c` of table `ij.0`, and copy `at.1` that update plan `at.0` of table
/// `ij.1` writes, in that plan's frame.
pub proof fn lemma_two_copies(
    raw: DeploymentData,
    update: Ragged<UpdatePlan>,
    ij: (int, int),
    c: int,
    at: (int, int),
)
    requires
        tables_apart(raw, update),
        0 <= ij.0 < update@.len() && 0 <= ij.1 < update@.len() && ij.0 != ij.1,
        0 <= c < update@[ij.0][0].copies@.len(),
        0 <= at.0 < update@[ij.1].len() && 0 <= at.1 < update@[ij.1][at.0].copies@.len(),
    ensures
        buffers_apart(
            raw.plans@[update@[ij.1][at.0].plan as int].frame,
            update@[ij.0][0].copies@[c].table,
            update@[ij.1][at.0].copies@[at.1].table,
        ),
{
    reveal(tables_apart);
    let (a, b) = (update@[ij.0], update@[ij.1]);
    assert(copies_apart(raw, a, b));
    reveal(copies_apart);
    assert(a[0].copies@[c] == a[0].copies@[c] && b[at.0].copies@[at.1] == b[at.0].copies@[at.1]);
}

/// **Case: two tables in one allocation are refused**, even if they are two buffers of it.
proof fn lemma_one_allocation_refused(raw: DeploymentData, update: Ragged<UpdatePlan>)
    requires
        update@.len() == 2 && update@[1].len() > 0 && update@[0][0].copies@.len() > 0
            && update@[1][0].copies@.len() > 0,
        ({
            let (a, b) = (update@[0][0], update@[1][0]);
            let (f, x, y) = (
                raw.plans@[b.plan as int].frame,
                a.copies@[0].table,
                b.copies@[0].table,
            );
            x.0 < f.buffers@.len() && y.0 < f.buffers@.len() && f.buffers@[x.0 as int].alloc
                == f.buffers@[y.0 as int].alloc
        }),
    ensures
        !tables_apart(raw, update),
{
    reveal(tables_apart);
    reveal(copies_apart);
    let (a, b) = (update@[0], update@[1]);
    if tables_apart(raw, update) {
        assert(copies_apart(raw, a, b));
        assert(buffers_apart(
            raw.plans@[b[0].plan as int].frame,
            a[0].copies@[0].table,
            b[0].copies@[0].table,
        ));
    }
}

/// **Case: one update plan in the lists of two tables is refused.**
proof fn lemma_plan_of_two_refused(update: Ragged<UpdatePlan>)
    requires
        update@.len() == 2 && update@[0].len() > 0 && update@[1].len() > 0,
        update@[0][0].plan == update@[1][0].plan,
    ensures
        !plans_apart(update),
{
    if plans_apart(update) {
        assert(update@[0][0].plan != update@[1][0].plan) by {
            reveal(plans_apart);
        }
    }
}

/// `table_matches_notes` for table `at.1`. `of`: the plans and the load plan's number. `made`: the
/// update plans of each table, and every plan's writer. `at.0`: the next record's number.
// verus-lint: allow(no-new-open-spec): the opaque sentence at one entry of the lists
pub open(super) spec fn one_table<U>(
    of: (DeploymentData, int),
    plans: Seq<PlanOpened<U>>,
    made: (Ragged<UpdatePlan>, Seq<Option<PlanBlockWriter>>),
    homes: (Ragged<usize>, Seq<AllocationRange>),
    tables: Seq<TableNotes>,
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    at: (nat, int),
) -> bool {
    let t = tables[at.1];
    table_matches_notes(
        (of.0, of.1, Some(t.shape)),
        plans,
        (made.0@[at.1], made.1, t.page_count),
        homes,
        t.notes,
        records,
        at.0,
    )
}

/// **Each block table on every GPU is what its own notes say** (`table_matches_notes`), and each
/// writer belongs to its plan. For one table, the update plans of another count among the other
/// plans (`plans_apart`), so none of them writes on its home. If there is no table, no plan reads
/// one.
#[verifier::opaque]
pub open(super) spec fn tables_each<U>(
    of: (DeploymentData, int),
    plans: Seq<PlanOpened<U>>,
    made: (Ragged<UpdatePlan>, Seq<Option<PlanBlockWriter>>),
    homes: (Ragged<usize>, Seq<AllocationRange>),
    tables: Seq<TableNotes>,
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    next: nat,
) -> bool {
    &&& made.0@.len() == tables.len() && plans_apart(made.0) && tables_apart(of.0, made.0)
        && writers_right(of.0, plans, made.1)
    &&& tables.len() == 0 ==> table_opened(of.0, Seq::empty(), of.1 as usize, None)
    &&& forall|i: int|
        0 <= i < tables.len() ==> #[trigger] one_table(
            of,
            plans,
            made,
            homes,
            tables,
            records,
            (next, i),
        )
}

/// **What a later path keeps of its tables**: their number, and the shape and pool of each. The
/// notes of each only grow.
#[verifier::opaque]
pub open(super) spec fn tables_later(a: Seq<TableNotes>, b: Seq<TableNotes>) -> bool {
    &&& b.len() == a.len()
    &&& forall|i: int|
        #![trigger a[i]]
        #![trigger b[i]]
        0 <= i < a.len() ==> b[i].shape == a[i].shape && b[i].page_count == a[i].page_count
            && a[i].notes.0.is_prefix_of(b[i].notes.0) && a[i].notes.1.is_prefix_of(b[i].notes.1)
            && a[i].notes.2.is_prefix_of(b[i].notes.2)
}

/// `tables_later` is reflexive.
pub proof fn lemma_tables_same(a: Seq<TableNotes>)
    ensures
        tables_later(a, a),
{
    reveal(tables_later);
}

/// `tables_later` is transitive.
pub(super) proof fn lemma_tables_trans(a: Seq<TableNotes>, b: Seq<TableNotes>, c: Seq<TableNotes>)
    requires
        tables_later(a, b) && tables_later(b, c),
    ensures
        tables_later(a, c),
{
    reveal(tables_later);
    assert forall|i: int| #![trigger a[i]] #![trigger c[i]] 0 <= i < a.len() implies c[i].shape
        == a[i].shape && c[i].page_count == a[i].page_count && a[i].notes.0.is_prefix_of(
        c[i].notes.0,
    ) && a[i].notes.1.is_prefix_of(c[i].notes.1) && a[i].notes.2.is_prefix_of(c[i].notes.2) by {
        assert(b[i].shape == a[i].shape);
        assert(a[i].notes.0 =~= c[i].notes.0.subrange(0, a[i].notes.0.len() as int));
        assert(a[i].notes.1 =~= c[i].notes.1.subrange(0, a[i].notes.1.len() as int));
        assert(a[i].notes.2 =~= c[i].notes.2.subrange(0, a[i].notes.2.len() as int));
    }
}

/// A later path has as many tables.
pub proof fn lemma_tables_count(a: Seq<TableNotes>, b: Seq<TableNotes>)
    requires
        tables_later(a, b),
    ensures
        b.len() == a.len(),
{
    reveal(tables_later);
}

/// What a later path keeps of table `i`.
pub proof fn lemma_table_later(a: Seq<TableNotes>, b: Seq<TableNotes>, i: int)
    requires
        tables_later(a, b) && 0 <= i < a.len(),
    ensures
        b.len() == a.len() && b[i].shape == a[i].shape && b[i].page_count == a[i].page_count,
        a[i].notes.0.is_prefix_of(b[i].notes.0) && a[i].notes.1.is_prefix_of(b[i].notes.1)
            && a[i].notes.2.is_prefix_of(b[i].notes.2),
{
    reveal(tables_later);
}

// ---------------------------------------------------------------- The runs of a submission
/// How many runs the tables before table `i` have.
// verus-lint: allow(no-new-open-spec): one length
pub open spec fn ahead(lists: Ragged<TableRun>, i: int) -> nat {
    runs_of_tables_below(lists, i).len()
}

/// The runs of the first `i` tables are the first among those of the first `j`.
pub proof fn lemma_runs_below_prefix(lists: Ragged<TableRun>, i: int, j: int)
    requires
        i <= j,
    ensures
        ahead(lists, i) <= ahead(lists, j),
        forall|q: int|
            0 <= q < ahead(lists, i) ==> #[trigger] runs_of_tables_below(lists, j)[q]
                == runs_of_tables_below(lists, i)[q],
    decreases j - i,
{
    if i < j {
        lemma_runs_below_prefix(lists, i, j - 1);
        reveal(runs_of_tables_below);
        if j <= 0 {
            assert(runs_of_tables_below(lists, i) == runs_of_tables_below(lists, j));
        }
    }
}

/// Where table `i`'s runs end.
pub proof fn lemma_ahead_ends(lists: Ragged<TableRun>, i: int)
    requires
        0 <= i < lists@.len(),
    ensures
        ahead(lists, i + 1) == ahead(lists, i) + lists@[i].len(),
        ahead(lists, i) + lists@[i].len() <= all_runs(lists).len(),
{
    lemma_runs_below_prefix(lists, i + 1, lists@.len() as int);
    reveal(runs_of_tables_below);
}

/// **Run `j` of table `i` is run `ahead(i) + j` of the submission.**
pub proof fn lemma_run_placed(lists: Ragged<TableRun>, i: int, j: int)
    requires
        0 <= i < lists@.len() && 0 <= j < lists@[i].len(),
    ensures
        ahead(lists, i) + j < all_runs(lists).len(),
        all_runs(lists)[ahead(lists, i) + j] == lists@[i][j],
{
    lemma_ahead_ends(lists, i);
    lemma_runs_below_prefix(lists, i + 1, lists@.len() as int);
    let q = ahead(lists, i) + j;
    assert(runs_of_tables_below(lists, i + 1)[q] == lists@[i][j]) by {
        reveal(runs_of_tables_below);
    }
    assert(all_runs(lists)[q] == runs_of_tables_below(lists, i + 1)[q]);
}

/// **Each run of the first `m` tables is a run of one of them**: the converse of
/// `lemma_run_placed`.
pub proof fn lemma_run_from(lists: Ragged<TableRun>, m: int, q: int) -> (at: (int, int))
    requires
        m <= lists@.len() && 0 <= q < ahead(lists, m),
    ensures
        0 <= at.0 < m && 0 <= at.1 < lists@[at.0].len() && q == ahead(lists, at.0) + at.1,
        runs_of_tables_below(lists, m)[q] == lists@[at.0][at.1],
    decreases m,
{
    reveal(runs_of_tables_below);
    if q < ahead(lists, m - 1) {
        lemma_run_from(lists, m - 1, q)
    } else {
        (m - 1, q - ahead(lists, m - 1))
    }
}

/// **The runs of each table were sent right, as far as they are on the list** (`runs_given`): with
/// the table's own update plans, to the run's rows, from record `k` plus the runs of the tables
/// before it.
#[verifier::opaque]
pub open(super) spec fn updates_given(
    update: Ragged<UpdatePlan>,
    tables: Seq<TableNotes>,
    lists: Ragged<TableRun>,
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    k: int,
) -> bool {
    forall|i: int|
        0 <= i < lists@.len() ==> runs_given(
            update@[i],
            tables[i].shape.1,
            #[trigger] lists@[i],
            records,
            k + ahead(lists, i),
        )
}

/// `updates_given` for one table.
pub proof fn lemma_update_given(
    update: Ragged<UpdatePlan>,
    tables: Seq<TableNotes>,
    lists: Ragged<TableRun>,
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    k: int,
    i: int,
)
    requires
        updates_given(update, tables, lists, records, k) && 0 <= i < lists@.len(),
    ensures
        runs_given(update@[i], tables[i].shape.1, lists@[i], records, k + ahead(lists, i)),
{
    reveal(updates_given);
}

// ---------------------------------------------------------------- What a submission notes
/// The table's notes with the update `part` added, whose first record is `first` and whose token
/// record is `token`. Unchanged if there is no update.
// verus-lint: allow(no-new-open-spec): one choice
pub open(super) spec fn noted_one(
    t: TableNotes,
    part: Option<StepTableUpdate>,
    first: nat,
    token: nat,
) -> TableNotes {
    match part {
        Some(u) => TableNotes { notes: noted(t.notes, u, first, token), ..t },
        None => t,
    }
}

/// **The notes after a submission whose first record is `k`**: each table that it updates has one
/// more note, with the number of the table's own first record. All of these notes have the same
/// token record.
#[verifier::opaque]
pub open(super) spec fn noted_all(
    tables: Seq<TableNotes>,
    parts: Seq<Option<StepTableUpdate>>,
    lists: Ragged<TableRun>,
    k: int,
) -> Seq<TableNotes> {
    Seq::new(
        tables.len(),
        |i: int|
            noted_one(
                tables[i],
                parts[i],
                (k + ahead(lists, i)) as nat,
                (k + all_runs(lists).len()) as nat,
            ),
    )
}

/// `noted_all` for table `i`.
pub proof fn lemma_noted_at(
    tables: Seq<TableNotes>,
    parts: Seq<Option<StepTableUpdate>>,
    lists: Ragged<TableRun>,
    k: int,
    i: int,
)
    requires
        0 <= i < tables.len(),
    ensures
        noted_all(tables, parts, lists, k).len() == tables.len(),
        noted_all(tables, parts, lists, k)[i] == noted_one(
            tables[i],
            parts[i],
            (k + ahead(lists, i)) as nat,
            (k + all_runs(lists).len()) as nat,
        ),
        noted_all(tables, parts, lists, k)[i] == match parts[i] {
            Some(u) => TableNotes {
                notes: (
                    tables[i].notes.0.push(u),
                    tables[i].notes.1.push((k + all_runs(lists).len()) as nat),
                    tables[i].notes.2.push((k + ahead(lists, i)) as nat),
                ),
                ..tables[i]
            },
            None => tables[i],
        },
{
    reveal(noted_all);
}

/// `noted_all` gives later tables of the same shapes.
pub(super) proof fn lemma_noted_later(
    tables: Seq<TableNotes>,
    parts: Seq<Option<StepTableUpdate>>,
    lists: Ragged<TableRun>,
    k: int,
)
    ensures
        tables_later(tables, noted_all(tables, parts, lists, k)),
        noted_all(tables, parts, lists, k).map_values(|t: TableNotes| t.shape) == tables.map_values(
            |t: TableNotes| t.shape,
        ),
{
    let b = noted_all(tables, parts, lists, k);
    reveal(noted_all);
    reveal(tables_later);
    assert forall|i: int|
        #![trigger tables[i]]
        #![trigger b[i]]
        0 <= i < tables.len() implies b[i].shape == tables[i].shape && b[i].page_count
        == tables[i].page_count && tables[i].notes.0.is_prefix_of(b[i].notes.0)
        && tables[i].notes.1.is_prefix_of(b[i].notes.1) && tables[i].notes.2.is_prefix_of(
        b[i].notes.2,
    ) by {
        assert(tables[i].notes.0 =~= b[i].notes.0.subrange(0, tables[i].notes.0.len() as int));
        assert(tables[i].notes.1 =~= b[i].notes.1.subrange(0, tables[i].notes.1.len() as int));
        assert(tables[i].notes.2 =~= b[i].notes.2.subrange(0, tables[i].notes.2.len() as int));
    }
    assert(b.map_values(|t: TableNotes| t.shape) =~= tables.map_values(|t: TableNotes| t.shape));
}

/// **Case: a step that updates both of two tables**, with two runs of the first and one of the
/// second, from record 5 on. The first table's records are 5 and 6, the second's is 7, and the
/// token record is 8 for both. Counting back from the token record would give 7 as the first record
/// of the first table too.
proof fn lemma_two_tables_noted(
    tables: Seq<TableNotes>,
    u: StepTableUpdate,
    v: StepTableUpdate,
    lists: Ragged<TableRun>,
)
    requires
        tables.len() == 2 && lists@.len() == 2 && lists@[0].len() == 2 && lists@[1].len() == 1,
        tables[0].notes.2.len() == 0 && tables[1].notes.2.len() == 0 && tables[0].notes.1.len() == 0
            && tables[1].notes.1.len() == 0,
    ensures
        ({
            let n = noted_all(tables, seq![Some(u), Some(v)], lists, 5);
            n[0].notes.2 == seq![5nat] && n[1].notes.2 == seq![7nat] && n[0].notes.1 == seq![8nat]
                && n[1].notes.1 == seq![8nat]
        }),
{
    assert(ahead(lists, 0) == 0 && ahead(lists, 1) == 2 && ahead(lists, 2) == 3) by {
        reveal(runs_of_tables_below);
        assert(runs_of_tables_below(lists, 1) == runs_of_tables_below(lists, 0) + lists@[0]);
        assert(runs_of_tables_below(lists, 2) == runs_of_tables_below(lists, 1) + lists@[1]);
    }
    let n = noted_all(tables, seq![Some(u), Some(v)], lists, 5);
    lemma_noted_at(tables, seq![Some(u), Some(v)], lists, 5, 0);
    lemma_noted_at(tables, seq![Some(u), Some(v)], lists, 5, 1);
    assert(n[0].notes.2 =~= seq![5nat] && n[1].notes.2 =~= seq![7nat]);
    assert(n[0].notes.1 =~= seq![8nat] && n[1].notes.1 =~= seq![8nat]);
}

} // verus!
