//! **Every older row that a record reads in the pages was left there** (`older_are_left`), also
//! beside a plan that only reads the pages, as the rounds of a block do.
//!
//! Verified startup says it of the plans (`readers::readers_serve`): such a plan serves no batch
//! token of the input stage, so each step that its records run is an output step. A step that
//! stands before another in a request's chain is a step of the input. No step is both, so no row
//! that a record finds in its requests' older positions is one of these records'.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::lines::startup_facts;
#[cfg(verus_keep_ghost)]
use super::kind::lemma_schema_linked;
#[cfg(verus_keep_ghost)]
use super::serving_names::{block_known, block_stands, given_block, serving_at};
use super::serving_paged::Paging;
#[cfg(verus_keep_ghost)]
use super::serving_paged::{
    leaves_of, lemma_entry_off_host, lemma_pool_at, lemma_rows_named, lemma_token_record, log_of,
    no_cells, of_store, older_are_left, paged_at, paged_there, pages_checked, paging_base,
    paging_right,
};
#[cfg(verus_keep_ghost)]
use super::serving_pages::lemma_ground;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    leaves_given::leaf_ground,
    names::{
        batched_requests_in_step_graph,
        in_session::{
            batched_requests_all_give, batched_requests_end_right, kept_for, kinds_opened_to,
            lemma_all_give_lines, lemma_ends_lines, lemma_kinds_lines, lemma_recorded_lines,
            names_recorded,
        },
        items::record_kind,
        lemma_named_lines, named_as,
        readers::{
            graph_of_rule, lemma_graph_of_rule, lemma_named_stage, only_reads, readers_serve,
        },
        served::{rows_fit, stage_of},
        staged::ends_staged,
    },
    opened_ok::{lemma_opened_keys, opened_ok},
    opened_plans::pages::pool_read,
    path::groups::{lemma_path, lemma_state},
    pinned_ingress::lemma_starts_loaded,
    pool_rows::lemma_apart_no_row_stored,
    sources::{no_row_stored, record_batched_requests},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    batch::BatchEntry, frame_names::BatchedRequest, staged_facts::record_check::block_checked,
    store_served::names_no_number,
};
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{links_of, schema_links, step_graph_links};
use coral_runtime_session_tables::origins::InvocationCellUse;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins_left::older_rows_left;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    kept_named::reads_pages, kept_stated::leaves, only_reads_pages::only_reads_pages,
    restored_unit::by_number,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::stores_cached_positions;
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_stages::output_stage;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_spec::{execution::memory::ItemKey, model::graph::StepId};
use coral_spec::execution::run::Run;
use vstd::prelude::*;

verus! {

/// If no plan of the run's records only reads the pages, every record left its rows.
pub(super) proof fn lemma_none_only_reads<U>(g: Paging<U>)
    requires
        forall|n: int|
            0 <= n < g.lw.r.invocations.len() ==> !only_reads(
                g.x.raw,
                (#[trigger] g.lw.r.invocations[n]).plan as int,
            ),
    ensures
        older_are_left(g),
{
    reveal(older_are_left);
    reveal(older_rows_left);
}

/// **What the stages of the run's steps are read from**: the names of the records up to `k`, the
/// stages at their ends, the run's step graph, and what verified startup said of the plans.
#[verifier::opaque]
pub(super) open spec fn rows_ground<'a, B: Backend, K: HostKernel<B>>(
    o: SessionParts<'a, B, K>,
    r: Run,
    k: nat,
) -> bool {
    &&& names_recorded(o, r, k) && kinds_opened_to(o, k) && batched_requests_end_right(o, r, k)
        && batched_requests_all_give(o, k)
    &&& graph_of_rule(r.step_graph, o.steps.schema(), o.links)
    &&& readers_serve(o.opened.1.raw, o.opened.0.spec_plans(), o.opened.1.keys, o.links)
}

/// The session has it at a finished record.
pub(super) proof fn lemma_rows_ground<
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
        serving_at(s, w, k, ck),
    ensures
        rows_ground(s.session(), w.r, k),
{
    let (p, o, r) = (s.path.view(), s.session(), w.r);
    let d = s.path.startup().served().d();
    s.path.lemma_view_opened();
    lemma_ground(s, w, k, ck);
    assert(names_right(o, w, p.lists.2.len()) && k < p.lists.2.len()) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_names_right_at(o, w, p.lists.2.len(), k);
    lemma_opened_keys::<B, K>(p.opened.0, p.opened.1, p.host.0);
    let h = s.handle;
    assert(h.inv() && schema_links(h.steps().schema()) == step_graph_links(o.links) && leaf_ground(
        d,
        o.links,
    )) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    h.lemma_schema();
    h.lemma_steps();
    lemma_schema_linked(h.steps().schema(), d, o.links);
    assert(r.step_graph.steps.is_prefix_of(h.steps().step_graph().steps)) by {
        reveal(ExecutionState::is_run);
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
        assert(r.step_graph.steps =~= h.steps().step_graph().steps.subrange(
            0,
            r.step_graph.steps.len() as int,
        ));
    }
    assert(r.step_graph.steps.len() >= 1) by {
        reveal(ExecutionState::run_holds);
        reveal(sources_right);
        lemma_starts_loaded(r, o.links, p.load);
    }
    reveal(leaf_ground);
    lemma_graph_of_rule(&h.steps(), d.reference_graph, r.step_graph, o.links);
    reveal(rows_ground);
}

/// The batch of token record `n`, whose rows the log lists: row `s` has the same steps before the
/// record's own in both, and position `y` of it is named by the row's step there.
proof fn lemma_row_named<U>(g: Paging<U>, n: int, s: int, y: int) -> (bt: Batch)
    requires
        paging_base(g),
        0 <= n <= g.lw.last_record && pool_read(g.x.raw) && reads_pages(
            g.x.raw,
            g.lw.r.invocations[n].plan as int,
        ),
        0 <= s < log_of(g)[n].requests.len() && 0 <= y < log_of(g)[n].requests[s].chain.len(),
        g.x.kinds[n] matches SubmittedAs::Tokens(b) ==> b.wf(),
    ensures
        g.x.kinds[n] == SubmittedAs::Tokens(bt) && bt.wf(),
        0 <= s < bt.den().len() && y < bt.den()[s].chain.len(),
        bt.den()[s].chain.len() == log_of(g)[n].requests[s].chain.len(),
        bt.den()[s].chain.len() - bt.den()[s].count == log_of(g)[n].requests[s].old,
        g.x.lists.2[n].names.contains_key(ItemKey { group: s, index: y }),
        g.x.lists.2[n].names[(ItemKey { group: s, index: y })] == log_of(g)[n].requests[s].chain[y],
        g.x.lists.2[n].plan == g.lw.r.invocations[n].plan,
{
    let (x, r) = (g.x, g.lw.r);
    lemma_token_record(g, n);
    lemma_rows_named(g, n);
    let (m, block) = given_block(x, r, n);
    let bt = x.kinds[n]->Tokens_0;
    assert(m.batch == Some(bt)) by {
        reveal(block_stands);
        assert(block_known(x, n, m, block));
    }
    assert(x.lists.2[n].plan == r.invocations[n].plan && x.lists.2[n].names
        == r.invocations[n].names) by {
        reveal(paging_base);
    }
    assert(paged_at(g, n).taken.requests == log_of(g)[n].requests);
    reveal(record_batched_requests);
    bt.lemma_batch();
    reveal(Batch::wf);
    reveal(BatchEntry::wf);
    assert(bt.requests@[s].wf());
    bt
}

/// **An older row of record `k` is no step that a record of a plan which only reads the pages
/// ran.**
proof fn lemma_two_rows<'a, B: Backend, K: HostKernel<B>>(
    g: Paging<K::Unit>,
    o: SessionParts<'a, B, K>,
    n: int,
    a: (int, int),
    k: int,
    b: (int, int),
)
    requires
        paging_base(g) && rows_ground(o, g.lw.r, g.lw.last_record),
        g.x.raw == o.opened.1.raw && g.x.opened == o.opened.0.spec_plans() && g.x.kinds == o.kinds
            && g.x.lists.2 == o.lists.2 && o.opened.0.spec_plans().len() == g.x.raw.plans@.len(),
        0 <= n < k <= g.lw.last_record && !leaves_of(g)(n),
        log_of(g)[n].is_new_step(a.0, a.1),
        0 <= b.0 < log_of(g)[k].requests.len() && 0 <= b.1 < log_of(g)[k].requests[b.0].old,
    ensures
        log_of(g)[k].requests[b.0].chain[b.1] != log_of(g)[n].requests[a.0].chain[a.1],
{
    let (x, r, l, last) = (g.x, g.lw.r, o.links, g.lw.last_record);
    let (p, q) = (r.invocations[n].plan as int, r.invocations[k].plan as int);
    reveal(rows_ground);
    assert(p < x.raw.plans@.len() && q < x.raw.plans@.len() && written_right(x) && plans_right(
        x.raw,
        x.opened,
    ) && x.lists.2[k].plan == q && x.lists.2[n].plan == p && last < x.kinds.len() && x.kinds.len()
        == x.lists.2.len() && record_kind(x.kinds[k]) == x.opened[q].spec_plan_invocation_kind())
        by {
        reveal(paging_base);
    }
    assert(only_reads(x.raw, p));
    assert(pool_read(x.raw)) by {
        reveal(pool_read);
    }
    // Record `k` has a row, and it is no copy, so it is one of tokens.
    assert(x.kinds[k] is Tokens || x.kinds[k] is OneRequest) by {
        assert(!(x.opened[q].spec_plan_invocation_kind() is Copies)) by {
            reveal(readers_serve);
        }
        reveal(written_right);
        if k < x.taken.len() {
            assert(log_of(g)[k] == x.taken[k]);
        }
    }
    lemma_steps_read_pages(x, k);
    let keys = o.opened.1.keys;
    lemma_recorded_lines(o, r, last);
    assert(named_as(o.lists.2[n], n, o.kinds[n], kept_for(o, n)));
    assert(named_as(o.lists.2[k], k, o.kinds[k], kept_for(o, k)));
    lemma_named_lines(o.lists.2[n], n, o.kinds[n], kept_for(o, n));
    lemma_named_lines(o.lists.2[k], k, o.kinds[k], kept_for(o, k));
    let bn = lemma_row_named(g, n, a.0, a.1);
    lemma_older_inside(g, k, b.0);
    let bk = lemma_row_named(g, k, b.0, b.1);
    lemma_ends_lines(o, r, last);
    lemma_all_give_lines(o, last);
    assert(ends_staged(r.step_graph, l, o.kinds[n]) && ends_staged(r.step_graph, l, o.kinds[k]));
    assert(rows_fit(keys.plans@[p].stages@, l, o.kinds[n]) && rows_fit(
        keys.plans@[q].stages@,
        l,
        o.kinds[k],
    ));
    let on = (r.step_graph, o.steps.schema(), l);
    lemma_named_stage(on, o.lists.2[n], n, bn, kept_for(o, n), keys.plans@[p].stages@, a);
    lemma_named_stage(on, o.lists.2[k], k, bk, kept_for(o, k), keys.plans@[q].stages@, b);
    reveal(readers_serve);
}

/// The steps before a record's own are steps of the row's chain.
proof fn lemma_older_inside<U>(g: Paging<U>, n: int, s: int)
    requires
        paging_base(g),
        0 <= n <= g.lw.last_record && pool_read(g.x.raw) && reads_pages(
            g.x.raw,
            g.lw.r.invocations[n].plan as int,
        ),
        0 <= s < log_of(g)[n].requests.len(),
    ensures
        log_of(g)[n].requests[s].old <= log_of(g)[n].requests[s].chain.len(),
{
    lemma_rows_named(g, n);
    assert(paged_at(g, n).taken.requests == log_of(g)[n].requests);
    reveal(record_batched_requests);
}

/// **Every older row was left in the pages.**
pub(super) proof fn lemma_older_left<'a, B: Backend, K: HostKernel<B>>(
    g: Paging<K::Unit>,
    o: SessionParts<'a, B, K>,
)
    requires
        paging_base(g) && rows_ground(o, g.lw.r, g.lw.last_record),
        g.x.raw == o.opened.1.raw && g.x.opened == o.opened.0.spec_plans() && g.x.kinds == o.kinds
            && g.x.lists.2 == o.lists.2 && o.opened.0.spec_plans().len() == g.x.raw.plans@.len(),
    ensures
        older_are_left(g),
{
    let (l, v) = (log_of(g), leaves_of(g));
    reveal(older_are_left);
    assert forall|k: int| 0 <= k < l.len() implies #[trigger] older_rows_left(l, v, k) by {
        reveal(older_rows_left);
        assert forall|n: int, a: int, y: int, s: int, x: int|
            0 <= n < k && !v(n) && #[trigger] l[n].is_new_step(a, y) && 0 <= s < l[k].requests.len()
                && 0 <= x < l[k].requests[s].old implies #[trigger] l[k].requests[s].chain[x]
            != l[n].requests[a].chain[y] by {
            lemma_two_rows(g, o, n, (a, y), k, (s, x));
        }
    }
}

/// **Beside a record that copies, no plan only reads the pages.**
pub(super) proof fn lemma_copy_beside_none<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, m: int)
    requires
        serving_at(s, w, k, ck),
        0 <= m <= k && m < s.kinds@.len() && s.kinds@[m] is Copies,
    ensures
        forall|n: int|
            0 <= n < w.r.invocations.len() ==> !only_reads(
                s.path.view().opened.1.raw,
                (#[trigger] w.r.invocations[n]).plan as int,
            ),
{
    let (p, o) = (s.path.view(), s.session());
    lemma_ground(s, w, k, ck);
    lemma_rows_ground(s, w, k, ck);
    lemma_path(p, w.d, w.r);
    lemma_state(p, w.d);
    reveal(startup_facts);
    coral_runtime_execution::session::session_run::lemma_records_are(p.lists.2, w.r);
    lemma_opened_keys::<B, K>(p.opened.0, p.opened.1, p.host.0);
    super::serving_pages::lemma_plan_kind(o, w.r, k, m);
    assert forall|n: int| 0 <= n < w.r.invocations.len() implies !only_reads(
        p.opened.1.raw,
        (#[trigger] w.r.invocations[n]).plan as int,
    ) by {
        assert(w.r.invocations[n].plan < p.opened.1.raw.plans@.len()) by {
            assert(p.lists.2[n].plan == w.r.invocations[n].plan);
            reveal(coral_spec::execution::run::written::plans_run);
            reveal(DeploymentData::den);
        }
        reveal(rows_ground);
        reveal(readers_serve);
        assert(o.opened.0.spec_plans()[w.r.invocations[m].plan as int].spec_plan_invocation_kind() is Copies);
    }
}

/// A record that is not a token record ran a plan that reads no page.
pub(super) proof fn lemma_stepless_reads_none<U>(g: Paging<U>, m: int)
    requires
        paging_right(g),
        0 <= m <= g.lw.last_record && !(g.x.kinds[m] is Tokens || g.x.kinds[m] is OneRequest),
    ensures
        !reads_pages(g.x.raw, g.lw.r.invocations[m].plan as int),
{
    reveal(paging_base);
    let q = g.lw.r.invocations[m].plan as int;
    assert(pages_checked(g.x, q) && record_kind(g.x.kinds[m])
        == g.x.opened[q].spec_plan_invocation_kind());
    reveal(pages_checked);
}

/// **A record whose plan reads pages brings no page back.** Only a record that copies names a page
/// by a number of the record, and that is a record of its own, whose plan reads no page. So a page
/// comes back in another record than the one that reads it, and what a record leaves alone
/// (`lemma_own_left`) uses this fact by name.
pub(super) proof fn lemma_reader_restores_none<U>(g: Paging<U>, n: int, pool: nat)
    requires
        paging_right(g),
        0 <= n <= g.lw.last_record && (g.x.kinds[n] is Tokens || g.x.kinds[n] is OneRequest),
    ensures
        !by_number(g.x.raw, g.lw.r.invocations[n].plan as int, pool),
{
    let q = g.lw.r.invocations[n].plan as int;
    reveal(paging_base);
    assert(pages_checked(g.x, q) && record_kind(g.x.kinds[n])
        == g.x.opened[q].spec_plan_invocation_kind());
    reveal(pages_checked);
    reveal(names_no_number);
}

/// **A record of a plan that only reads the pages stores nothing into them**: the plan writes into
/// no allocation in which any plan finds a paged value. `of`: such a value of the cache.
pub(super) proof fn lemma_reader_stores_none<U>(g: Paging<U>, c: int, m: int, of: (int, int))
    requires
        paging_right(g),
        0 <= m <= g.lw.last_record && of_store(g, c),
        only_reads(g.x.raw, g.lw.r.invocations[m].plan as int),
        paged_there(g.x.raw, of) && stores_cached_positions(
            g.x.raw.plans@[of.0].entry@[of.1].den(),
            g.pools[c].0,
        ),
    ensures
        no_row_stored(g.lw.r, m, g.pools[c].0, g.x.chain[g.e].1),
{
    let (x, r, dx) = (g.x, g.lw.r, g.x.raw);
    let (p, a) = (r.invocations[m].plan as int, dx.plans@[of.0].entry@[of.1]);
    assert(0 <= c < g.pools.len() && g.pools[c].1 == x.chain[g.e].1) by {
        reveal(of_store);
    }
    lemma_pool_at(g, c, m);
    assert(leaves(dx, p, a)) by {
        reveal(only_reads_pages);
    }
    lemma_entry_off_host(g, of);
    lemma_apart_no_row_stored(dx, g.lw, m, of, g.pools[c].0, g.pools[c].1);
}

} // verus!
