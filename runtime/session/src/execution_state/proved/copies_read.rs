//! **What a record that copies reads has its source** (`copied_values_sourced`), from what the
//! session keeps of it (`copies_written::copies_right`): each page and each state that it reads on
//! the GPU is what an earlier record left there. The earlier records are found as for a record that
//! serves: by the block tables for a page, by the store's own history for a state.
use super::super::*;
use super::super::copies_written::*;
#[cfg(verus_keep_ghost)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::{
    copies_came::lemma_pages_came,
    own_shown::{lemma_rounds_by_rows, lemma_session_shown, own_run},
    told_names::lemma_shown_as_is,
    serving_names::{lemma_session_ground, serving_at},
    serving_left::lemma_copy_beside_none,
    serving_paged::{
        left_of, lemma_all_leave, lemma_earlier_ready, lemma_earlier_store, no_cells, paged_run,
        paged_there,
    },
    serving_pages::{lemma_cache_store, lemma_ground, lemma_paging, lemma_plan_kind, paging_of},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    restored_value_source::{lemma_restored_fact_sourced, names_row, slot_kept, RestoredValue},
    copied_values_sourced::{
        lemma_device_read_from_pages, lemma_device_read_from_state, lemma_device_read_sourced,
        copied_values_sourced, page_named, state_named, PageRead, RecurrentStateRead,
    },
    opened_ok::{keys_opened, opened_ok, plan_ok},
    opened_plans::kinds_opened,
    paged_store::{earlier_parts, earlier_store, lemma_entry_fact},
    path::restored_from_slot::{restored_from_slot, lemma_restored_from_slot_kept},
    path::groups::{lemma_path, lemma_state},
    buffer_part_sources::entry_data,
    session_run::lemma_records_are,
    sources::earlier_ready,
    weights_sourced::loads_first,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    cell_join::history_below,
    frame_names::kind::{by_request, names_batched_requests, of_batched_request},
    served_list::{PlacedList, ServedList},
    store_served::StateCopySource,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{
    cells::held_ok,
    origins::{lemma_origins_longer, origins_ok, padded, older_steps_held},
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{is_const, is_param};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    entry_kinds::{entry_kinds_known, kind_known, updates_only},
    host_copies::buffer_of,
    kept_cells_kind::{facts_are, kept_cells, lemma_facts_there, page_kept},
    page_copies::{by_param, position_by_param_only, page_by_params, copies_page_of},
    kept_covers::{lemma_paged_word, paged},
    kept_named::kept_placed,
    kept_picks::kept_pick,
    kept_buffer_parts::in_a_part,
    recurrent_state_copies::{device_state_form, state_by_params, copies_state_of},
    kept_whole::{constant_term, lasting},
    proposals::{proposes, states_no_value},
    kept_cache_writes::{all_plans_write_at_slots, lemma_one_cache, stores_cached_positions},
    kept_values::KeptValues,
    std_stores::StdStores,
    stores::{StoreList, StoreSpec},
};
use coral_plan_ir::data::{AssertData, DeploymentData, ViewData};
use coral_plan_units::key_forms::KeyParts;
use coral_plan_dataflow::{
    kept_cells_kind::PageFacts, page_copies::CopyAt, kept_cache_writes::PagedCacheLayout,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::plans_accepted;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use super::super::steps::lines::startup_facts;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_finished_invocations;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::BufferId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::entry_sourced;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::previous_steps::carries_chain;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::states_by_rows::{state_by_row, states_named_by_rows};
use vstd::prelude::*;

verus! {

/// Record `m` names its batched request by a parameter in entry fact `y` of its plan.
pub(super) open spec fn copied_at<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, at: (int, int)) -> bool {
    let dx = s.path.view().opened.1.raw;
    0 < at.0 <= k && at.0 < w.r.invocations.len() && 0 <= at.1
        < dx.plans@[w.r.invocations[at.0].plan as int].entry@.len() && by_param(
        entry_data(dx, w.r, at.0, at.1),
    )
}

/// **Such a record is one that copies**, and the session keeps which request each thing belongs to.
proof fn lemma_copy_kept<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, at: (int, int))
    requires
        serving_at(s, w, k, ck),
        copied_at(s, w, k, at),
    ensures
        ({
            let (z, dx) = (s.copied(), s.path.view().opened.1.raw);
            let q = w.r.invocations[at.0].plan as int;
            &&& at.0 < s.kinds@.len() && s.kinds@[at.0] is Copies
            &&& q < dx.plans@.len() && z.raw == dx && z.records == s.path.view().lists.2 && at.0
                < z.records.len()
            &&& copy_fits(z, at.0, said_of(z.records[at.0])) && restored_values_were_offloaded(
                z,
                at.0,
                said_of(z.records[at.0]),
            ) && said_of(z.records[at.0]).plan == q
            &&& said_of(z.records[at.0]).ints == w.r.invocations[at.0].args.ints && said_of(
                z.records[at.0],
            ).names == w.r.invocations[at.0].names
            &&& page_by_params(dx.plans@[q].entry@[at.1]) || state_by_params(
                dx.plans@[q].entry@[at.1],
            ) || position_by_param_only(dx.plans@[q].entry@[at.1])
            &&& position_by_param_only(dx.plans@[q].entry@[at.1])
                || <L::Stores as StoreList>::knows(dx.plans@[q].entry@[at.1])
        }),
{
    let (p, o, r, m) = (s.path.view(), s.session(), w.r, at.0);
    let (dx, z) = (p.opened.1.raw, s.copied());
    let q = r.invocations[m].plan as int;
    let a = dx.plans@[q].entry@[at.1];
    lemma_ground(s, w, k, ck);
    lemma_path(p, w.d, r);
    lemma_state(p, w.d);
    lemma_records_are(p.lists.2, r);
    lemma_plan_kind(o, r, k, m);
    assert(entry_data(dx, r, m, at.1) == a);
    assert(q < dx.plans@.len() && kind_known::<L::Stores>(dx, q, a)) by {
        reveal(startup_facts);
        reveal(entry_kinds_known);
    }
    lemma_by_param_known::<L::Stores>(dx, q, at.1);
    assert(q != p.opened.1.load_plan) by {
        reveal(loads_first);
        assert(r.invocations[m].plan != p.opened.1.load_plan);
    }
    lemma_kind_copies::<B, K>(p, q, at.1);
    assert(s.kinds@[m] is Copies);
    assert(copies_right(z)) by {
        s.lemma_copies_right();
    }
    reveal(copies_right);
    assert(z.kinds[m] is Copies && m < z.next);
}

/// A known fact that names its batched request by a parameter stands in a plan that runs no step,
/// and is about a page, a state or a value in the host's memory.
proof fn lemma_by_param_known<S: StoreList>(d: DeploymentData, q: int, x: int)
    requires
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len(),
        kind_known::<S>(d, q, d.plans@[q].entry@[x]) && by_param(d.plans@[q].entry@[x]),
    ensures
        updates_only(d.plans@[q]) && names_batched_requests(d.plans@[q]),
        page_by_params(d.plans@[q].entry@[x]) || state_by_params(d.plans@[q].entry@[x])
            || position_by_param_only(d.plans@[q].entry@[x]),
        position_by_param_only(d.plans@[q].entry@[x]) || S::knows(d.plans@[q].entry@[x]),
{
    let a = d.plans@[q].entry@[x];
    let g = a->Stores_target.group;
    assert(a is Stores && is_param(g.den()));
    reveal(is_param);
    assert(!is_const(g.den(), -2) && !is_const(g.den(), 0));
    assert(!lasting(d.den(), a.den())) by {
        reveal(lasting);
        reveal(AssertData::den);
        reveal(constant_term);
    }
    assert(names_batched_requests(d.plans@[q])) by {
        reveal(names_batched_requests);
        assert(g.den().linear.terms.len() == g.linear.terms@.len());
        assert(of_batched_request(d.plans@[q].entry@[x]));
    }
}

/// So the records of such a plan copy.
proof fn lemma_kind_copies<B: Backend, K: HostKernel<B>>(
    p: coral_runtime_execution::session::path::view::PathView<B, K>,
    q: int,
    x: int,
)
    requires
        opened_ok::<B, K>(p.opened.0, p.opened.1, p.host.0),
        0 <= q < p.opened.1.raw.plans@.len() && q != p.opened.1.load_plan && 0 <= x
            < p.opened.1.raw.plans@[q].entry@.len(),
        by_param(p.opened.1.raw.plans@[q].entry@[x]) && updates_only(p.opened.1.raw.plans@[q])
            && names_batched_requests(p.opened.1.raw.plans@[q]),
    ensures
        p.opened.0.spec_plans()[q].spec_plan_invocation_kind() is Copies,
{
    let (dx, o) = (p.opened.1.raw, p.opened.0);
    let a = dx.plans@[q].entry@[x];
    assert(a is Stores);
    assert(!proposes(dx, q)) by {
        reveal(states_no_value);
    }
    assert(o.spec_plans()[q].spec_one_request() == by_request(dx.plans@[q]) && kinds_opened(
        o.spec_plans(),
        dx,
        p.opened.1.load_plan,
    ) && q < o.spec_plans().len()) by {
        reveal(opened_ok);
        reveal(keys_opened);
        assert(plan_ok::<B, K>(o.spec_plans()[q], p.opened.1, p.host.0, o.spec_hosts(), q));
        reveal(plan_ok);
    }
    reveal(kinds_opened);
}

/// **A record that copies reads no output that the GPUs keep**: an entry fact about one does not
/// name its batched request by a parameter, and no other fact stands in such a plan.
pub(super) proof fn lemma_pick_no_copy<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, m: int, e: int)
    requires
        serving_at(s, w, k, ck),
        0 < m <= k,
        0 <= e < s.path.view().opened.1.raw.plans@[w.r.invocations[m].plan as int].entry@.len(),
        kept_pick(entry_data(s.path.view().opened.1.raw, w.r, m, e).den()),
    ensures
        !(s.kinds@[m] is Copies),
{
    let (p, o, r) = (s.path.view(), s.session(), w.r);
    let dx = p.opened.1.raw;
    let q = r.invocations[m].plan as int;
    let a = dx.plans@[q].entry@[e];
    lemma_plans_there(s, w, k, ck);
    lemma_ground(s, w, k, ck);
    lemma_path(p, w.d, r);
    lemma_state(p, w.d);
    lemma_records_are(p.lists.2, r);
    lemma_plan_kind(o, r, k, m);
    assert(entry_data(dx, r, m, e) == a);
    reveal(AssertData::den);
    assert(a is Stores && is_const(a->Stores_target.group.den(), -4));
    assert(kind_known::<L::Stores>(dx, q, a)) by {
        reveal(startup_facts);
        reveal(entry_kinds_known);
    }
    assert(!lasting(dx.den(), a.den())) by {
        reveal(lasting);
    }
    assert(!by_param(a)) by {
        reveal(is_param);
    }
    if s.kinds@[m] is Copies {
        assert(updates_only(dx.plans@[q])) by {
            let os = p.opened.0;
            assert(os.spec_plans()[q].spec_one_request() == by_request(dx.plans@[q])
                && kinds_opened(os.spec_plans(), dx, p.opened.1.load_plan) && q
                < os.spec_plans().len()) by {
                reveal(opened_ok);
                reveal(keys_opened);
                assert(plan_ok::<B, K>(
                    os.spec_plans()[q],
                    p.opened.1,
                    p.host.0,
                    os.spec_hosts(),
                    q,
                ));
                reveal(plan_ok);
            }
            reveal(kinds_opened);
        }
    }
}

/// **A page that a record copies has its source.** The cells as they were when the record was
/// submitted come from the records before it, whether or not some of these took pages.
proof fn lemma_page_read<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, at: (int, int))
    requires
        serving_at(s, w, k, ck),
        copied_at(s, w, k, at) && page_by_params(
            entry_data(s.path.view().opened.1.raw, w.r, at.0, at.1),
        ),
    ensures
        entry_sourced(s.path.view().opened.1.raw.den(), w.r, at.0, at.1),
{
    let (p, r, z, m) = (s.path.view(), w.r, s.copied(), at.0);
    let dx = p.opened.1.raw;
    let q = r.invocations[m].plan as int;
    lemma_ground(s, w, k, ck);
    lemma_copy_kept(s, w, k, ck, at);
    let said = said_of(z.records[m]);
    assert(page_by_params(dx.plans@[q].entry@[at.1]));
    let n = choose|n: PageCopyFact| #[trigger] page_copied(z, m, said, at.1, n);
    assert(page_copied(z, m, said, at.1, n)) by {
        reveal(copy_fits);
    }
    let i = n.cache;
    let c = p.pools[i].0;
    assert(0 <= i < p.pools.len() && z.caches[i] == c && z.of[i] == table_of(p.stores, i)
        && copies_page_of(dx, (q, at.1), n.serving_entry_fact, c, n.copy_params)) by {
        reveal(page_copied);
    }
    // The store, and the records before this one in it.
    let e = lemma_cache_store(s, w, k, ck, i);
    let g = paging_of(s, w, k, e);
    lemma_paging(s, w, k, ck, e);
    let run = paged_run(g);
    assert(z.chain[e] == (run.store, run.units) && 0 <= e < z.chain.len()) by {
        reveal(page_copied);
    }
    assert(z.taken == s.handle.taken() && origins_ok(
        taken_before(z.taken, m),
        taken_before(z.taken, m).len() as int,
        n.held,
    )) by {
        reveal(page_copied);
    }
    lemma_held_padded(s, w, k, ck, m, n);
    let (f, a) = lemma_value_kept(s, w, k, ck, ((q, at.1), n.serving_entry_fact, c, n.copy_params));
    assert(padded(g.x.taken, g.lw.last_record + 1 as int, no_cells()) == padded(
        s.handle.taken(),
        k + 1 as int,
        no_cells(),
    ));
    // Beside a plan that copies no plan only reads the pages, so every record left its rows.
    lemma_copy_beside_none(s, w, k, ck, m);
    lemma_all_leave(g);
    assert(left_of(g).take(m) =~= padded(s.handle.taken(), k + 1 as int, no_cells()).take(m));
    lemma_pages_came(s, w, k, ck, (e, i), m, n.serving_entry_fact);
    lemma_earlier_ready(g, m, n.serving_entry_fact, i, n.held);
    lemma_earlier_store(g, m, n.serving_entry_fact, i, f);
    assert(kept_placed(dx)) by {
        reveal(startup_facts);
        reveal(plans_accepted);
    }
    assert(earlier_parts(dx, r, run, m, n.serving_entry_fact, f, n.held)) by {
        reveal(earlier_parts);
    }
    assert(older_steps_held(n.held, n.request, run.store) && page_named(
        r.invocations[m].args.ints,
        r.invocations[m].names,
        c,
        n.copy_params,
        (run.store, run.units),
        n.request,
        n.page,
    )) by {
        reveal(page_copied);
    }
    assert(kept_cells(dx)) by {
        reveal(startup_facts);
    }
    // Every record places the cache's buffer, including this one.
    assert(r.invocations[m].args.base.contains_key(f.entry.c.layout.pool)) by {
        reveal(earlier_ready);
        reveal(earlier_store);
    }
    let near = lemma_device_read_from_pages(
        dx,
        r,
        run,
        PageRead {
            entry_fact: at,
            value_fact: n.serving_entry_fact,
            page_facts: f,
            copy_params: n.copy_params,
            held: n.held,
            request_cells: n.request,
            page_index: n.page,
        },
    );
    lemma_device_read_sourced(dx, r, at, near);
}

/// The paged value that a copied page belongs to is kept by every plan, with these numbers. `x`:
/// what `copies_page_of` says of the page: the copy's entry fact, the value's, the cache, and the
/// record's numbers.
proof fn lemma_value_kept<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    k: nat,
    ck: Checkpoint<F>,
    x: ((int, int), (int, int), PagedCacheLayout, CopyAt),
) -> (v: (PageFacts, AssertData))
    requires
        serving_at(s, w, k, ck),
        copies_page_of(s.path.view().opened.1.raw, x.0, x.1, x.2, x.3),
    ensures
        ({
            let (dx, (f, a), (_, of, c, _)) = (s.path.view().opened.1.raw, v, x);
            &&& paged_there(dx, of) && a == dx.plans@[of.0].entry@[of.1] && stores_cached_positions(
                a.den(),
                c,
            ) && all_plans_write_at_slots(dx, c)
            &&& f.entry.c == c && facts_are(dx, a, c, f) && page_kept(dx, of.0, a, c)
        }),
{
    let (dx, (_, of, c, _)) = (s.path.view().opened.1.raw, x);
    let a = dx.plans@[of.0].entry@[of.1];
    lemma_ground(s, w, k, ck);
    assert(paged_there(dx, of) && stores_cached_positions(a.den(), c)) by {
        reveal(copies_page_of);
    }
    assert(kept_cells(dx)) by {
        reveal(startup_facts);
    }
    reveal(kept_cells);
    let c2 = choose|c2: PagedCacheLayout| #[trigger] page_kept(dx, of.0, a, c2);
    let f = lemma_facts_there(dx, of.0, a, c2);
    assert(f.entry.c == c2) by {
        reveal(facts_are);
    }
    lemma_entry_fact(dx, a, f);
    lemma_one_cache(a.den(), c, c2);
    assert(all_plans_write_at_slots(dx, c2)) by {
        reveal(page_kept);
    }
    (f, a)
}

/// What the cells held when record `m` was submitted was written by records before it, by their
/// numbers.
proof fn lemma_held_padded<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    k: nat,
    ck: Checkpoint<F>,
    m: int,
    n: PageCopyFact,
)
    requires
        serving_at(s, w, k, ck),
        0 <= m <= k,
        ({
            let l = taken_before(s.handle.taken(), m);
            origins_ok(l, l.len() as int, n.held)
        }),
    ensures
        origins_ok(padded(s.handle.taken(), k + 1 as int, no_cells()).take(m), m, n.held),
{
    let t = s.handle.taken();
    let (l, all) = (taken_before(t, m), padded(t, k + 1 as int, no_cells()));
    let v = all.take(m);
    assert(v.len() == m);
    assert(v.take(l.len() as int) =~= l);
    assert(l.is_prefix_of(v));
    lemma_origins_longer(l, v, n.held);
}

/// **A state that a record copies has its source**, by the history of the library's store.
proof fn lemma_state_read<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, at: (int, int))
    requires
        serving_at(s, w, k, ck),
        copied_at(s, w, k, at) && state_by_params(
            entry_data(s.path.view().opened.1.raw, w.r, at.0, at.1),
        ),
    ensures
        entry_sourced(s.path.view().opened.1.raw.den(), w.r, at.0, at.1),
{
    let (p, r, z, m) = (s.path.view(), w.r, s.copied(), at.0);
    let (dx, parts) = (p.opened.1.raw, p.opened.1.keys.parts);
    let q = r.invocations[m].plan as int;
    let a = dx.plans@[q].entry@[at.1];
    lemma_copy_kept(s, w, k, ck, at);
    let said = said_of(z.records[m]);
    assert(state_by_params(a));
    let n = choose|n: StateCopyFact| #[trigger] state_copied(z, m, said, at.1, n);
    assert(state_copied(z, m, said, at.1, n)) by {
        reveal(copy_fits);
    }
    assert(copies_state_of(dx, (q, at.1), n.serving_entry_fact, n.f, n.copy_params)) by {
        reveal(state_copied);
    }
    // The store that keeps it, and what the engine shows of the stores.
    assert(!position_by_param_only(a)) by {
        reveal(state_by_params);
        reveal(position_by_param_only);
    }
    lemma_state_own::<L>(dx, parts, (q, at.1), n);
    lemma_ground(s, w, k, ck);
    lemma_session_ground(s, w, k, ck);
    assert(<L::Kinds as StoreList>::all_kept(dx, parts)) by {
        reveal(startup_facts);
        L::lemma_kinds(dx, parts, arbitrary());
    }
    let g = s.handle.steps().schema();
    let shows = own_run(s.own, s.kinds@, s.written().lists.2, g, r.step_graph);
    // Where the stores are told of rounds no plan copies a state, so the stores are shown the run
    // as it is.
    if !carries_chain(g) {
        lemma_rounds_by_rows(s, w, k, ck);
        lemma_plans_there(s, w, k, ck);
        assert(state_by_row::<L::Kinds>(dx, a)) by {
            reveal(states_named_by_rows);
            assert(dx.plans@[q].entry@[at.1] == a);
        }
        // Its key has one term, a parameter, and a row's has none.
        reveal(state_by_params);
        reveal(is_param);
        let t = a->Stores_target.group;
        assert(is_param(t.den()) && t.den().linear.terms.len() == t.linear.terms@.len());
        assert(false);
    }
    lemma_shown_as_is(
        r,
        g,
        s.written().kinds,
        s.own.recorded_actions(),
        |j: int| s.written().kept_at(j),
        k,
    );
    lemma_session_shown::<P, L, R, F, B, K, W>(s, w, k, ck);
    <L::Kinds as ServedList>::lemma_each_store_shown(dx, parts, r, k, shows);
    lemma_stores_len(s);
    let x = StateCopySource {
        record: m,
        at: (q, at.1),
        of: n.serving_entry_fact,
        f: n.f,
        k: n.copy_params,
    };
    let f = <L::Kinds as ServedList>::lemma_state_source_left(dx, parts, r, k, shows, x);
    let g = <L::Kinds as PlacedList>::store_about(a);
    assert(z.histories[g] == shows.histories[g] && z.units[g] == shows.units[g] && (z.store_about)(
        a,
    ) == g);
    assert(held_ok(history_below(z.histories[g], m), n.held) && state_named(
        said.ints,
        said.names,
        n.copy_params,
        z.units[g],
        n.held,
    )) by {
        reveal(state_copied);
    }
    assert(forall|j: int| 0 <= j <= m ==> (#[trigger] r.invocations[j]).plan < dx.plans@.len()) by {
        lemma_plans_there(s, w, k, ck);
    }
    let read = RecurrentStateRead {
        entry_fact: at,
        value_fact: n.serving_entry_fact,
        unit_facts: f,
        copy_params: n.copy_params,
        unit_count: z.units[g],
    };
    let near = lemma_device_read_from_state(dx, r, history_below(z.histories[g], m), n.held, read);
    lemma_device_read_sourced(dx, r, at, near);
}

/// The session holds as many stores as the list has kinds.
pub(in crate::execution_state) proof fn lemma_stores_len<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        s.state_holds(),
    ensures
        s.own.records().len() == <L::Kinds as PlacedList>::fresh().len()
            == s.own.drivers().units().len(),
{
    let p = s.path.view();
    assert(s.own.right() && own_opened::<L::Kinds, K::Unit>(
        p.opened.1.raw,
        p.opened.1.keys.parts,
        s.own.drivers().units(),
        s.own.plans(),
        p.opened.0.spec_plans(),
    )) by {
        s.lemma_own_right();
        s.lemma_own_opened();
    }
    s.own.lemma_found();
    <L::Kinds as PlacedList>::lemma_fresh();
    reveal(own_opened);
    <L::Kinds as PlacedList>::lemma_lens(
        p.opened.1.raw,
        p.opened.1.keys.parts,
        0,
        s.own.drivers().units(),
    );
}

/// A state that a copy reads is of a kind that the library brings: none of the session's own three
/// kinds is about it.
proof fn lemma_state_own<L: SessionLibrary>(
    d: DeploymentData,
    parts: KeyParts,
    at: (int, int),
    n: StateCopyFact,
)
    requires
        <L::Stores as StoreList>::knows(d.plans@[at.0].entry@[at.1]) && state_by_params(
            d.plans@[at.0].entry@[at.1],
        ),
        copies_state_of(d, at, n.serving_entry_fact, n.f, n.copy_params),
    ensures
        <L::Kinds as StoreList>::knows(d.plans@[at.0].entry@[at.1]),
{
    let a = d.plans@[at.0].entry@[at.1];
    L::lemma_kinds(d, parts, a);
    assert(by_param(a) && !page_by_params(a)) by {
        reveal(state_by_params);
        reveal(page_by_params);
    }
    assert(!in_a_part(a)) by {
        reveal(in_a_part);
    }
    assert(!paged(a)) by {
        assert(a.den()->Stores_view.cells.len() == 1
            && a.den()->Stores_view.cells[0].offset.words.len() == 0) by {
            reveal(copies_state_of);
            reveal(device_state_form);
        }
        reveal(AssertData::den);
        reveal(ViewData::den);
        if paged(a) {
            let c = lemma_paged_word(a);
        }
    }
    assert(!StdStores::knows(a)) by {
        reveal(is_param);
        reveal(AssertData::den);
    }
    // Nor an auxiliary input of a request, whose group is one number.
    assert(!KeptValues::is_about(a)) by {
        reveal(is_param);
        reveal(AssertData::den);
    }
}

/// Each finished record ran a plan of the deployment.
pub(super) proof fn lemma_plans_there<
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
        forall|j: int|
            0 <= j <= k ==> (#[trigger] w.r.invocations[j]).plan
                < s.path.view().opened.1.raw.plans@.len(),
{
    let (p, r) = (s.path.view(), w.r);
    lemma_ground(s, w, k, ck);
    lemma_path(p, w.d, r);
    lemma_state(p, w.d);
    lemma_records_are(p.lists.2, r);
    assert forall|j: int| 0 <= j <= k implies (#[trigger] r.invocations[j]).plan
        < p.opened.1.raw.plans@.len() by {
        assert(p.lists.2[j].plan == r.invocations[j].plan);
        reveal(coral_spec::execution::run::written::plans_run);
        reveal(DeploymentData::den);
    }
}

/// **A value that a record brings back has its source**: the copy out that the session names left
/// it, in the slot that this record finds.
proof fn lemma_restored_value_read<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, at: (int, int))
    requires
        serving_at(s, w, k, ck),
        copied_at(s, w, k, at) && position_by_param_only(
            entry_data(s.path.view().opened.1.raw, w.r, at.0, at.1),
        ),
    ensures
        entry_sourced(s.path.view().opened.1.raw.den(), w.r, at.0, at.1),
{
    let (p, r, z, m) = (s.path.view(), w.r, s.copied(), at.0);
    let dx = p.opened.1.raw;
    lemma_copy_kept(s, w, k, ck, at);
    let said = said_of(z.records[m]);
    let n = choose|n: OffloadedValue| #[trigger] finds_offloaded_value(z, m, said, at.1, n);
    assert(finds_offloaded_value(z, m, said, at.1, n)) by {
        reveal(restored_values_were_offloaded);
    }
    lemma_ground(s, w, k, ck);
    lemma_path(p, w.d, r);
    lemma_records_are(p.lists.2, r);
    lemma_plans_there(s, w, k, ck);
    let e = said_of(z.records[n.from]);
    assert(0 <= n.from < m && e.plan == r.invocations[n.from].plan as int && e.ints
        == r.invocations[n.from].args.ints && e.names == r.invocations[n.from].names) by {
        reveal(finds_offloaded_value);
    }
    let x = RestoredValue {
        offload_record: n.from,
        offload_exit_fact: n.left,
        restore_params: n.ka,
        offload_params: n.ke,
        bytes: n.bytes,
    };
    assert(slot_kept(
        r,
        (n.from, m),
        (
            BufferId(buffer_of(dx.plans@[r.invocations[m].plan as int].entry@[at.1]) as nat),
            BufferId(buffer_of(dx.plans@[r.invocations[n.from].plan as int].exit@[n.left]) as nat),
        ),
        n.bytes,
    )) by {
        let ae = (
            BufferId(buffer_of(dx.plans@[r.invocations[m].plan as int].entry@[at.1]) as nat),
            BufferId(buffer_of(dx.plans@[r.invocations[n.from].plan as int].exit@[n.left]) as nat),
        );
        assert(restored_from_slot(p, (n.from, m), ae, n.bytes)) by {
            reveal(finds_offloaded_value);
        }
        lemma_finished_invocations(w.d, r, k);
        assert forall|q: int| n.from < q < m implies invocation_physical(
            w.d,
            #[trigger] r.invocations[q],
        ) by {}
        lemma_restored_from_slot_kept(p, w.d, r, (n.from, m), ae, n.bytes);
        reveal(slot_kept);
    }
    reveal(finds_offloaded_value);
    assert forall|i: int|
        0 <= i
            < dx.plans@[r.invocations[m].plan as int].entry@[at.1].den()->Stores_view.bounds[0].constant implies (
    #[trigger] names_row(r.invocations[m], x.restore_params, i)) is Some && names_row(
        r.invocations[m],
        x.restore_params,
        i,
    ) == names_row(r.invocations[x.offload_record], x.offload_params, i) by {
        assert(row_named(said, n.ka, i) is Some && row_named(said, n.ka, i) == row_named(
            e,
            n.ke,
            i,
        ));
        assert(row_named(said, n.ka, i) == names_row(r.invocations[m], n.ka, i) && row_named(
            e,
            n.ke,
            i,
        ) == names_row(r.invocations[n.from], n.ke, i));
    }
    lemma_restored_fact_sourced(dx, r, at, x);
}

/// **`copied_values_sourced` of the session**: each entry fact of a finished record about what a
/// copy reads, on the GPU or in the host's memory, has its source.
pub(super) proof fn lemma_device_read_lines<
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
        copied_values_sourced(s.path.view().opened.1.raw, w.r, k),
{
    let (dx, r) = (s.path.view().opened.1.raw, w.r);
    reveal(copied_values_sourced);
    assert forall|m: int, x: int|
        0 < m <= k && m < r.invocations.len() && 0 <= x
            < dx.plans@[r.invocations[m].plan as int].entry@.len() && by_param(
            #[trigger] entry_data(dx, r, m, x),
        ) implies entry_sourced(dx.den(), r, m, x) by {
        let at = (m, x);
        assert(copied_at(s, w, k, at));
        lemma_copy_kept(s, w, k, ck, at);
        assert(entry_data(dx, r, m, x) == dx.plans@[r.invocations[m].plan as int].entry@[x]);
        if page_by_params(entry_data(dx, r, m, x)) {
            lemma_page_read(s, w, k, ck, at);
        } else if state_by_params(entry_data(dx, r, m, x)) {
            lemma_state_read(s, w, k, ck, at);
        } else {
            lemma_restored_value_read(s, w, k, ck, at);
        }
    }
}

} // verus!
