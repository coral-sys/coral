//! **Every page and every state that a copy reads on the GPU has its source**
//! (`copied_values_sourced`). `lemma_others_sourced` requires this for the entry facts that name
//! their row by a parameter.
//!
//! What is said here of a page holds of a state too, which is a unit of one row
//! (`recurrent_state_copies::device_state_form`): the two differ only in their kind.
//!
//! A record that copies a page has no table of pages. Its own numbers say which page it is, whose,
//! and from which position on (`page_copies::device_page_form`). The page belongs to the pool, so
//! the history of the pool's cells before the record says who left each of its rows
//! (`CopiedValueRead::before`). The session has to give one fact about the record
//! (`page_rows_in_cells`): each cell of that page holds the step that the record names there. Then
//! an earlier record left the row, nobody stored into it since, and that record's exit fact states
//! it. This is the same proof as for every kept value (`cell_join`).
//!
//! The record itself leaves nothing in the pool: it runs no step, and keeps every value there as it
//! was.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use {
    super::paged_store::{earlier_parts, lemma_pages_before, only, page_history, page_store},
    super::buffer_part_sources::entry_data,
    super::sources::earlier_ready,
    coral_runtime_session_tables::cells::pages::contents_in_stores,
    coral_runtime_session_tables::origins::older_steps_held,
    coral_runtime_table_checks::{cell_join::*, state_records::state_store, store_driver::unit_of},
    coral_runtime_session_tables::cells::*,
    coral_runtime_session_tables::origins::StoreCell,
    coral_plan_ir::data::*,
    coral_plan_dataflow::kept_cells::*,
    coral_plan_dataflow::kept_cells_kind::*,
    coral_plan_dataflow::page_copies::*,
    coral_plan_dataflow::recurrent_state_copies::*,
    coral_plan_dataflow::kept_unit_kind::*,
    coral_plan_dataflow::kept_cache_writes::PagedCacheLayout,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::graph::StepId,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
};
use coral_runtime_session_tables::cells::CellHistory;
use super::sources::PagedRun;
use coral_runtime_session_tables::origins::{CellContents, InvocationCellUse};
use coral_plan_dataflow::kept_cells::KeptKind;
use coral_plan_dataflow::kept_cells_kind::PageFacts;
use coral_plan_dataflow::page_copies::CopyAt;
use coral_plan_dataflow::kept_unit_kind::UnitFacts;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// **Each entry fact of records 1 to `k` about a page or a state that a copy reads has its
/// source.**
#[verifier::opaque]
pub open spec fn copied_values_sourced(dx: DeploymentData, r: Run, k: nat) -> bool {
    forall|m: int, x: int|
        0 < m <= k && m < r.invocations.len() && 0 <= x
            < dx.plans@[r.invocations[m].plan as int].entry@.len() && by_param(
            #[trigger] entry_data(dx, r, m, x),
        ) ==> entry_sourced(dx.den(), r, m, x)
}

/// One page or state that a record copies: what the plans say of the value, and what the cells of
/// its store held before the record. A state is a page of one row.
pub ghost struct CopiedValueRead {
    /// What the plans that serve say of the value: its cells, and what each plan leaves and stores
    /// there.
    pub kind: KeptKind,
    /// The record's numbers.
    pub copy_params: CopyAt,
    /// The store of the pages, and its units.
    pub store: (int, int),
    /// The cells before the record.
    pub before: CellHistory,
    /// The step that each cell holds.
    pub held: CellContents,
}

impl CopiedValueRead {
    /// The cells of the value.
    // verus-lint: allow(no-new-open-spec): the page's own field
    pub open spec fn cells(self) -> PagedCacheLayout {
        self.kind.cells
    }

    /// The store as the plans that serve see it.
    // verus-lint: allow(no-new-open-spec): the fields put together
    pub open spec fn served(self) -> PlanStore {
        PlanStore { store: self.store.0, units: self.store.1, kind: self.kind }
    }

    /// The store as the record sees it: the record's own numbers find what it reads.
    // verus-lint: allow(no-new-open-spec): the fields put together, which each lemma about a read opens
    pub open spec fn device_view(self) -> PlanStore {
        PlanStore {
            store: self.store.0,
            units: self.store.1,
            kind: KeptKind {
                starts: device_unit_place(self.cells(), self.copy_params),
                reads: device_unit_list(self.cells(), self.copy_params),
                ..self.kind
            },
        }
    }
}

/// **Each row of the page that the record's numbers name is a cell of the store, and holds the step
/// that the record names there.**
#[verifier::opaque]
pub open spec fn page_rows_in_cells(st: PlanInvocation, z: CopiedValueRead) -> bool {
    &&& numbers_there(st.args, z.cells(), z.copy_params)
    &&& forall|i: int|
        0 <= i < z.cells().rows_per_page ==> {
            let p = #[trigger] device_unit_pair(st.args, z.cells(), z.copy_params, i);
            &&& is_number(z.device_view(), p.0) && st.names.contains_key(p.1)
            &&& (z.held)(cell_of(z.device_view(), p.0)) is Some && st.names[p.1] == StepId(
                (z.held)(cell_of(z.device_view(), p.0))->0 as nat,
            )
        }
}

/// **What the session says of one page that record `at.0` copies**, by its plan's entry fact
/// `at.1`.
#[verifier::opaque]
pub open spec fn page_copy_sourced(
    dx: DeploymentData,
    r: Run,
    at: (int, int),
    z: CopiedValueRead,
) -> bool {
    let st = r.invocations[at.0];
    &&& 0 <= at.0 < r.invocations.len() && (forall|m: int|
        0 <= m <= at.0 ==> (#[trigger] r.invocations[m]).plan < dx.plans@.len()) && 0 <= at.1
        < dx.plans@[st.plan as int].entry@.len()
    &&& kept_in_cells(
        dx,
        st.plan as int,
        dx.plans@[st.plan as int].entry@[at.1],
        z.device_view().kind,
    ) && 0 < z.cells().rows_per_page
    &&& earlier_left(r, z.before, z.served(), at.0) && held_ok(z.before, z.held)
    &&& page_rows_in_cells(st, z)
}

/// What the record reads: the pairs of its list.
spec fn page_rows_read(st: PlanInvocation, z: CopiedValueRead) -> InvocationCellAccess {
    let v = z.device_view();
    one_run(
        ISet::new(
            |p: CellStep| listed(v, st.names, (v.kind.reads)(invocation_entry(st), st.args), p),
        ),
        ISet::empty(),
    )
}

/// The record has these reads and no others.
proof fn lemma_device_read_record(st: PlanInvocation, z: CopiedValueRead)
    ensures
        forall|p: CellStep| #[trigger]
            page_rows_read(st, z).reads(p) == listed(
                z.device_view(),
                st.names,
                (z.device_view().kind.reads)(invocation_entry(st), st.args),
                p,
            ),
{
    let v = z.device_view();
    lemma_one_run(
        ISet::new(
            |p: CellStep| listed(v, st.names, (v.kind.reads)(invocation_entry(st), st.args), p),
        ),
        ISet::empty(),
    );
}

/// Each pair that the record reads has its last writer among the records before it.
proof fn lemma_device_read_found(dx: DeploymentData, r: Run, at: (int, int), z: CopiedValueRead)
    requires
        page_copy_sourced(dx, r, at, z),
    ensures
        reads_found(z.before.push(page_rows_read(r.invocations[at.0], z)), at.0),
{
    let (k, st, v) = (at.0, r.invocations[at.0], z.device_view());
    let rec = page_rows_read(st, z);
    let h = z.before.push(rec);
    lemma_device_read_record(st, z);
    assert(z.before.records.len() == k && held_ok(z.before, z.held) && page_rows_in_cells(st, z))
        by {
        reveal(page_copy_sourced);
        reveal(earlier_left);
    }
    assert forall|p: CellStep| #[trigger] h.records[k].reads(p) implies exists|j: int| #[trigger]
        wrote_last(h, k, p, j) by {
        assert(h.records[k] == rec);
        reveal(listed);
        let l = (v.kind.reads)(invocation_entry(st), st.args);
        let q = choose|q: (int, ItemKey)| #[trigger] l.contains(q) && stands_for(v, st.names, q, p);
        let i = choose|i: int|
            0 <= i < z.cells().rows_per_page && q == #[trigger] device_unit_pair(
                st.args,
                z.cells(),
                z.copy_params,
                i,
            );
        reveal(page_rows_in_cells);
        let c = cell_of(v, q.0);
        assert(p == (c, StepId((z.held)(c)->0 as nat)));
        reveal(held_ok);
        let j = choose|j: int| #[trigger] wrote_last(z.before, k, p, j);
        reveal(wrote_last);
        assert(forall|m: int| 0 <= m < k ==> h.records[m] == z.before.records[m]);
        assert(wrote_last(h, k, p, j));
    }
    reveal(reads_found);
}

/// The record reads what its plan's entry fact is about.
proof fn lemma_device_read_reads(dx: DeploymentData, r: Run, at: (int, int), z: CopiedValueRead)
    requires
        page_copy_sourced(dx, r, at, z),
    ensures
        reads_match_entry_fact(
            z.device_view(),
            r.invocations[at.0],
            page_rows_read(r.invocations[at.0], z),
        ),
{
    let (st, v) = (r.invocations[at.0], z.device_view());
    lemma_device_read_record(st, z);
    assert(page_rows_in_cells(st, z)) by {
        reveal(page_copy_sourced);
    }
    let l = (v.kind.reads)(invocation_entry(st), st.args);
    assert(in_store(v, st.names, l) && numbers_there(st.args, z.cells(), z.copy_params)) by {
        reveal(page_rows_in_cells);
        reveal(in_store);
        assert forall|q: (int, ItemKey)| #[trigger] l.contains(q) implies is_number(v, q.0)
            && st.names.contains_key(q.1) by {
            let i = choose|i: int|
                0 <= i < z.cells().rows_per_page && q == #[trigger] device_unit_pair(
                    st.args,
                    z.cells(),
                    z.copy_params,
                    i,
                );
        }
    }
    reveal(reads_match_entry_fact);
}

/// `earlier_left` holds in both views of the store, since they differ only in what a record of this
/// plan reads.
proof fn lemma_device_read_earlier(r: Run, h: CellHistory, z: CopiedValueRead, k: int)
    requires
        earlier_left(r, h, z.served(), k),
    ensures
        earlier_left(r, h, z.device_view(), k),
{
    let (v, w, args) = (z.served(), z.device_view(), r.invocations[k].args);
    reveal(earlier_left);
    assert forall|m: int| 0 <= m < k implies store_placed(w, #[trigger] r.invocations[m], args) by {
        assert(store_placed(v, r.invocations[m], args));
        reveal(store_placed);
    }
    assert forall|m: int| 0 <= m < k implies record_spares_other_cells(
        r,
        m,
        #[trigger] h.records[m],
        h.overwrite_rule,
        places_of(w, args),
    ) by {
        assert(record_spares_other_cells(r, m, h.records[m], h.overwrite_rule, places_of(v, args)));
        reveal(record_spares_other_cells);
        assert forall|c: StoreCell| #[trigger]
            (places_of(w, args).has)(c) && !cell_overwritten(
                h.records[m],
                h.overwrite_rule,
                c,
            ) implies protected(r, m - 1, m + 1, (places_of(w, args).bytes)(c)) by {
            assert((places_of(v, args).has)(c));
            assert((places_of(w, args).bytes)(c) == (places_of(v, args).bytes)(c));
        }
    }
    assert forall|m: int|
        0 <= m < k && !h.gone.contains(m) && leaves_some(w, h.records[m]) implies leaves_are(
        w,
        #[trigger] r.invocations[m],
        h.records[m],
        h.overwrite_rule,
    ) by {
        assert(leaves_some(v, h.records[m])) by {
            reveal(leaves_some);
        }
        assert(leaves_are(v, r.invocations[m], h.records[m], h.overwrite_rule));
        lemma_device_read_leaves(r.invocations[m], z, h.records[m], h.overwrite_rule);
    }
}

/// What a record left is the same in both views of the store.
proof fn lemma_device_read_leaves(
    st: PlanInvocation,
    z: CopiedValueRead,
    rec: InvocationCellAccess,
    spoils: OverwriteRule,
)
    requires
        leaves_are(z.served(), st, rec, spoils),
    ensures
        leaves_are(z.device_view(), st, rec, spoils),
{
    lemma_device_read_lists(st, z);
    reveal(leaves_are);
}

/// What an exit fact lists is the same in both views of the store.
proof fn lemma_device_read_lists(st: PlanInvocation, z: CopiedValueRead)
    ensures
        ({
            let (v, w) = (z.served(), z.device_view());
            let l = (v.kind.leaves)(st.plan as int)(invocation_exit(st), st.args);
            &&& (w.kind.leaves)(st.plan as int)(invocation_exit(st), st.args) == l
            &&& in_store(v, st.names, l) == in_store(w, st.names, l)
            &&& forall|p: CellStep|
                #![trigger listed(v, st.names, l, p)]
                #![trigger listed(w, st.names, l, p)]
                listed(v, st.names, l, p) == listed(w, st.names, l, p)
        }),
{
    let (v, w) = (z.served(), z.device_view());
    let l = (v.kind.leaves)(st.plan as int)(invocation_exit(st), st.args);
    reveal(in_store);
    reveal(listed);
    assert(forall|n: int| #[trigger] is_number(v, n) == is_number(w, n));
    assert(forall|q: (int, ItemKey), p: CellStep| #[trigger]
        stands_for(v, st.names, q, p) == stands_for(w, st.names, q, p));
    assert forall|p: CellStep| #[trigger]
        listed(v, st.names, l, p) == listed(w, st.names, l, p) by {
        if listed(v, st.names, l, p) {
            let q = choose|q: (int, ItemKey)| #[trigger]
                l.contains(q) && stands_for(v, st.names, q, p);
            assert(l.contains(q) && stands_for(w, st.names, q, p));
        }
        if listed(w, st.names, l, p) {
            let q = choose|q: (int, ItemKey)| #[trigger]
                l.contains(q) && stands_for(w, st.names, q, p);
            assert(l.contains(q) && stands_for(v, st.names, q, p));
        }
    }
}

/// **A page that a record copies has its source.**
pub proof fn lemma_device_read_sourced(
    dx: DeploymentData,
    r: Run,
    at: (int, int),
    z: CopiedValueRead,
)
    requires
        page_copy_sourced(dx, r, at, z),
    ensures
        entry_sourced(dx.den(), r, at.0, at.1),
{
    let (k, st, v) = (at.0, r.invocations[at.0], z.device_view());
    let q = st.plan as int;
    let rec = page_rows_read(st, z);
    let h = z.before.push(rec);
    assert(0 <= k < r.invocations.len() && q < dx.plans@.len() && 0 <= at.1
        < dx.plans@[q].entry@.len() && page_rows_in_cells(st, z)) by {
        reveal(page_copy_sourced);
    }
    assert(kept_in_cells(dx, q, dx.plans@[q].entry@[at.1], v.kind) && 0 < z.cells().rows_per_page)
        by {
        reveal(page_copy_sourced);
    }
    lemma_device_read_found(dx, r, at, z);
    lemma_device_read_reads(dx, r, at, z);
    assert(earlier_left(r, z.before, v, k)) by {
        reveal(page_copy_sourced);
        lemma_device_read_earlier(r, z.before, z, k);
    }
    assert(store_given(r, h, v, k)) by {
        reveal(earlier_left);
        assert(h.records[k] == rec);
        assert(forall|m: int| 0 <= m < k ==> h.records[m] == z.before.records[m]);
        assert(store_placed(v, st, st.args)) by {
            reveal(store_placed);
            reveal(page_rows_in_cells);
            reveal(numbers_there);
        }
        reveal(store_given);
    }
    assert(forall|m: int| 0 <= m <= k ==> (#[trigger] r.invocations[m]).plan < dx.plans@.len()) by {
        reveal(page_copy_sourced);
    }
    lemma_kept_sourced(dx, r, h, v, at);
}

/// **For a page, the plans' own check gives the kind** (`copies_followed`): it is the kind of the
/// value that the plans that serve read.
pub proof fn lemma_page_kind(
    dx: DeploymentData,
    at: (int, int),
    of: (int, int),
    f: PageFacts,
    z: CopiedValueRead,
)
    requires
        kept_cells(dx) && copies_page_of(dx, at, of, f.entry.c, z.copy_params) && facts_are(
            dx,
            dx.plans@[of.0].entry@[of.1],
            f.entry.c,
            f,
        ),
        0 <= at.0 < dx.plans@.len() && z.kind == page_kind(dx, f),
    ensures
        kept_in_cells(dx, at.0, dx.plans@[at.0].entry@[at.1], z.device_view().kind) && 0
            < z.cells().rows_per_page,
{
    lemma_device_page_of_kept(dx, at, of, f, z.copy_params);
    assert(z.device_view().kind == device_page_kind(dx, f, z.copy_params));
    reveal(copies_page_of);
    reveal(device_page_form);
}

/// **The same for a state** (`state_copies_followed`): the kind is that of the state that the plans
/// that serve read.
pub proof fn lemma_state_kind(
    dx: DeploymentData,
    at: (int, int),
    of: (int, int),
    f: UnitFacts,
    z: CopiedValueRead,
)
    requires
        copies_state_of(dx, at, of, f, z.copy_params) && z.kind == unit_kind(f),
    ensures
        kept_in_cells(dx, at.0, dx.plans@[at.0].entry@[at.1], z.device_view().kind)
            && z.cells().rows_per_page == 1,
{
    lemma_device_state_of_kept(dx, at, of, f, z.copy_params);
    assert(z.device_view().kind == device_state_kind(f, z.copy_params));
    lemma_device_state_one_row(dx, at, of, f, z.copy_params);
}

// ---------------------------------------------------------------- From the session's pages
/// The page of the request that a record copies. `t` is what the record looks at: one row, the
/// request with its older steps, in the pages where the session has them. Entry `p` of that row is
/// the page that the record's numbers name.
#[verifier::opaque]
pub open spec fn page_named(
    ints: IMap<ParamId, int>,
    names: Names,
    c: PagedCacheLayout,
    k: CopyAt,
    store: (int, int),
    t: InvocationCellUse,
    p: int,
) -> bool {
    let int_of = |x: u64| ints[ParamId(x as nat)];
    &&& numbers_in(ints, k) && t.requests.len() == 1 && (t.cells)(store.0) == c.rows_per_page && 0
        < c.rows_per_page
    &&& int_of(k.row) == 0 && 0 <= p && int_of(k.first) == p * c.rows_per_page && (p + 1)
        * c.rows_per_page <= t.requests[0].old <= t.requests[0].chain.len()
    &&& int_of(k.device_unit) == (t.unit)(store.0, 0, p) && 0 <= int_of(k.device_unit) < store.1
    &&& forall|x: int|
        0 <= x < t.requests[0].old ==> #[trigger] names.contains_key(ItemKey { group: 0, index: x })
            && names[ItemKey { group: 0, index: x }] == t.requests[0].chain[x]
}

/// The record's three numbers are among its integers.
// verus-lint: allow(no-new-open-spec): three lookups
pub open spec fn numbers_in(ints: IMap<ParamId, int>, k: CopyAt) -> bool {
    ints.contains_key(ParamId(k.device_unit as nat)) && ints.contains_key(ParamId(k.row as nat))
        && ints.contains_key(ParamId(k.first as nat))
}

/// **If the request's pages hold its steps, the page that the record names holds the steps that the
/// record names there** (`page_rows_in_cells`).
proof fn lemma_named_words(
    st: PlanInvocation,
    z: CopiedValueRead,
    held: CellContents,
    t: InvocationCellUse,
    p: int,
)
    requires
        page_named(st.args.ints, st.names, z.cells(), z.copy_params, z.store, t, p)
            && st.args.base.contains_key(z.cells().layout.pool),
        older_steps_held(held, t, z.store.0) && z.held == contents_in_stores(
            held,
            |g: int| g == z.store.0,
        ),
    ensures
        page_rows_in_cells(st, z),
{
    reveal(page_named);
    let (c, k, v) = (z.cells(), z.copy_params, z.device_view());
    let device_view = st.args.ints[ParamId(k.device_unit as nat)];
    assert(numbers_there(st.args, c, k)) by {
        reveal(numbers_there);
    }
    assert forall|i: int| 0 <= i < c.rows_per_page implies {
        let q = #[trigger] device_unit_pair(st.args, c, k, i);
        &&& is_number(v, q.0) && st.names.contains_key(q.1)
        &&& (z.held)(cell_of(v, q.0)) is Some && st.names[q.1] == StepId(
            (z.held)(cell_of(v, q.0))->0 as nat,
        )
    } by {
        let (q, x) = (device_unit_pair(st.args, c, k, i), p * c.rows_per_page + i);
        let at = StoreCell { store: z.store.0, unit: device_view, cell: i };
        lemma_cell(v, at);
        assert(q.0 == number_of(v, at) && q.1 == ItemKey { group: 0, index: x });
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(x, c.rows_per_page, p, i);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(c.rows_per_page, p, 1);
        vstd::arithmetic::mul::lemma_mul_nonnegative(p, c.rows_per_page);
        assert(t.lies(0, x, at));
        reveal(older_steps_held);
        assert(st.names.contains_key(ItemKey { group: 0, index: x }));
    }
    reveal(page_rows_in_cells);
}

/// A page that a record reads: its fact, the page value, the numbers of both, and whose page it is.
pub ghost struct PageRead {
    /// The record, and the entry fact of its plan.
    pub entry_fact: (int, int),
    /// The page value: a plan that serves, and its entry fact.
    pub value_fact: (int, int),
    /// The numbers of the value's facts.
    pub page_facts: PageFacts,
    /// The numbers of the record.
    pub copy_params: CopyAt,
    /// What the cells held before the record.
    pub held: CellContents,
    /// The request: one row, with its steps in its pages.
    pub request_cells: InvocationCellUse,
    /// Which page of the request.
    pub page_index: int,
}

/// **What the session says of a page that a record copies, from its pages** (`page_copy_sourced`):
/// the records before it left them (`earlier_parts`), its request's steps are held there, and the
/// page is that request's.
pub proof fn lemma_device_read_from_pages(
    dx: DeploymentData,
    r: Run,
    w: PagedRun,
    x: PageRead,
) -> (z: CopiedValueRead)
    requires
        kept_cells(dx) && 0 < x.entry_fact.0 && 0 <= x.entry_fact.1
            < dx.plans@[r.invocations[x.entry_fact.0].plan as int].entry@.len(),
        earlier_parts(dx, r, w, x.entry_fact.0, x.value_fact, x.page_facts, x.held)
            && copies_page_of(
            dx,
            (r.invocations[x.entry_fact.0].plan as int, x.entry_fact.1),
            x.value_fact,
            x.page_facts.entry.c,
            x.copy_params,
        ),
        older_steps_held(x.held, x.request_cells, w.store)
            && r.invocations[x.entry_fact.0].args.base.contains_key(
            x.page_facts.entry.c.layout.pool,
        ),
        page_named(
            r.invocations[x.entry_fact.0].args.ints,
            r.invocations[x.entry_fact.0].names,
            x.page_facts.entry.c,
            x.copy_params,
            (w.store, w.units),
            x.request_cells,
            x.page_index,
        ),
    ensures
        page_copy_sourced(dx, r, x.entry_fact, z),
{
    let PageRead {
        entry_fact: at,
        value_fact: of,
        page_facts: f,
        copy_params: k,
        held,
        request_cells: t,
        page_index: p,
    } = x;
    let only_here = |g: int| g == w.store;
    let z = CopiedValueRead {
        kind: page_kind(dx, f),
        copy_params: k,
        store: (w.store, w.units),
        before: page_history(w, at.0 - 1, 1),
        held: contents_in_stores(held, only_here),
    };
    assert(f.entry.c.places == 1) by {
        reveal(copies_page_of);
        reveal(device_page_form);
    }
    lemma_pages_before(dx, r, w, at.0, of, f, held);
    assert(only(w.store) =~= only_here);
    assert(facts_are(dx, dx.plans@[of.0].entry@[of.1], f.entry.c, f) && at.0 < r.invocations.len()
        && (forall|n: int| 0 <= n <= at.0 ==> (#[trigger] r.invocations[n]).plan < dx.plans@.len()))
        by {
        reveal(earlier_parts);
        reveal(earlier_ready);
    }
    lemma_page_kind(dx, (r.invocations[at.0].plan as int, at.1), of, f, z);
    lemma_named_words(r.invocations[at.0], z, held, t, p);
    assert(z.served() == page_store(dx, w, f));
    reveal(page_copy_sourced);
    z
}

// ---------------------------------------------------------------- From a store of states
/// **The unit that the record's numbers name holds the state of the step that the record names.**
/// `units`: how many units the store has.
#[verifier::opaque]
pub open spec fn state_named(
    ints: IMap<ParamId, int>,
    names: Names,
    k: CopyAt,
    units: nat,
    held: CellContents,
) -> bool {
    let int_of = |p: u64| ints[ParamId(p as nat)];
    let key = ItemKey { group: int_of(k.row), index: int_of(k.first) };
    &&& numbers_in(ints, k) && 0 <= int_of(k.device_unit) < units && names.contains_key(key)
    &&& held(unit_of(int_of(k.device_unit))) matches Some(p) && names[key] == StepId(p as nat)
}

/// A state that a record reads: its fact, the state, and the numbers of both.
pub ghost struct RecurrentStateRead {
    /// The record, and the entry fact of its plan.
    pub entry_fact: (int, int),
    /// The state: a plan that serves, and its entry fact.
    pub value_fact: (int, int),
    /// The numbers of the state's facts.
    pub unit_facts: UnitFacts,
    /// The numbers of the record.
    pub copy_params: CopyAt,
    /// The units of the store.
    pub unit_count: nat,
}

/// **What the session says of a state that a record copies, from the store's own history**
/// (`page_copy_sourced`): `h` is that history up to the record.
pub proof fn lemma_device_read_from_state(
    dx: DeploymentData,
    r: Run,
    h: CellHistory,
    held: CellContents,
    x: RecurrentStateRead,
) -> (z: CopiedValueRead)
    requires
        0 <= x.entry_fact.0 < r.invocations.len() && (forall|m: int|
            0 <= m <= x.entry_fact.0 ==> (#[trigger] r.invocations[m]).plan < dx.plans@.len()) && 0
            <= x.entry_fact.1 < dx.plans@[r.invocations[x.entry_fact.0].plan as int].entry@.len(),
        copies_state_of(
            dx,
            (r.invocations[x.entry_fact.0].plan as int, x.entry_fact.1),
            x.value_fact,
            x.unit_facts,
            x.copy_params,
        ),
        earlier_left(r, h, state_store(x.unit_facts, x.unit_count), x.entry_fact.0) && held_ok(
            h,
            held,
        ),
        store_placed(
            state_store(x.unit_facts, x.unit_count),
            r.invocations[x.entry_fact.0],
            r.invocations[x.entry_fact.0].args,
        ),
        state_named(
            r.invocations[x.entry_fact.0].args.ints,
            r.invocations[x.entry_fact.0].names,
            x.copy_params,
            x.unit_count,
            held,
        ),
    ensures
        page_copy_sourced(dx, r, x.entry_fact, z),
{
    let st = r.invocations[x.entry_fact.0];
    let z = CopiedValueRead {
        kind: unit_kind(x.unit_facts),
        copy_params: x.copy_params,
        store: (0, x.unit_count as int),
        before: h,
        held,
    };
    lemma_state_kind(dx, (st.plan as int, x.entry_fact.1), x.value_fact, x.unit_facts, z);
    assert(z.served() == state_store(x.unit_facts, x.unit_count));
    let (c, k, v) = (z.cells(), z.copy_params, z.device_view());
    let device_view = st.args.ints[ParamId(k.device_unit as nat)];
    assert(page_rows_in_cells(st, z)) by {
        reveal(state_named);
        assert(numbers_there(st.args, c, k)) by {
            reveal(store_placed);
            reveal(numbers_there);
        }
        assert forall|i: int| 0 <= i < c.rows_per_page implies {
            let q = #[trigger] device_unit_pair(st.args, c, k, i);
            &&& is_number(v, q.0) && st.names.contains_key(q.1)
            &&& (z.held)(cell_of(v, q.0)) is Some && st.names[q.1] == StepId(
                (z.held)(cell_of(v, q.0))->0 as nat,
            )
        } by {
            assert(i == 0 && c.rows_per_page == 1);
            lemma_cell(v, unit_of(device_view));
            assert(device_unit_pair(st.args, c, k, i).0 == device_view && number_of(
                v,
                unit_of(device_view),
            ) == device_view && cell_of(v, device_view) == unit_of(device_view));
        }
        reveal(page_rows_in_cells);
    }
    reveal(page_copy_sourced);
    z
}

} // verus!
