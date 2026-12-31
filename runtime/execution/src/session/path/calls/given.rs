//! **What the contracts of the path's calls say outside the path**, in open terms. The session
//! reveals no statement of `calls` and uses these lemmas instead.
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_table_checks::staged_facts::block_table::words_below,
    coral_runtime_table_checks::staged_facts::carried::table_facts::updates_keep,
    coral_runtime_table_checks::staged_facts::device_table::{update_of, TableRun},
    coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys,
    coral_runtime_table_checks::staged_facts::owned_rows::batch_owned,
    coral_runtime_table_checks::staged_facts::rows_most::most_of,
    crate::session::path::build::step_owned,
    coral_runtime_table_checks::staged_facts::record_check::InboxPart,
    coral_runtime_table_checks::staged_facts::record_group::{
        all_vouched, lemma_part_noted, lemma_tables_of, lemma_unsent_vouched, StepTableUpdate,
    },
    coral_runtime_table_checks::staged_facts::table_open::{run_ints, update_opened, UpdatePlan},
    coral_runtime_runner::runner::held::logs_extended,
    coral_runtime_runner::runner::record::{
        captures_of, entry_matches_event, lemma_item_parts, log_of, owner_id, run_of_record, Doing,
        LogOwner,
    },
    coral_runtime_runner::runner::record::between::lemma_grew_facts,
    coral_runtime_runner::runner::record::kept::{
        lemma_logged_entry, lemma_logged_replay, lemma_submission_logged, submissions_logged,
        LoggedHostRead, InvocationSubmission,
    },
    coral_runtime_runner::runner::record::last_use::{lemma_read_place, uses},
    coral_runtime_runner::runner::record::listed::{
        lemma_listed_entries, lemma_listed_logged, lemma_log_of_owners, listed,
    },
    coral_runtime_runner::runner::record::listed::one_owner::lemma_same_item,
    coral_runtime_runner::runner::record::listed::owners::lemma_listed_number,
    coral_runtime_runner::runner::record::replayed::lemma_replay_lists,
    coral_runtime_runner::runner::sides::Sides,
    coral_plan_analysis::args::ints_den,
    coral_plan_ir::data::DeploymentData,
    coral_plan_ir::ids::BufferIx,
    coral_plan_dataflow::kept_covers::paged,
    coral_plan_dataflow::kept_cache_writes::{
        caches_listed, lemma_cache_listed, stores_cached_positions, PagedCacheLayout,
        PagedCacheLayoutData,
    },
    coral_runtime_plugin::plugin::backend::{frame_args, SlotView},
    coral_runtime_plugin::plugin::host_sources::{gave, names_ok},
    coral_runtime_plugin::plugin::step_rule::records_extend,
    coral_spec::execution::plan_verifier::args_ok,
    coral_spec::execution::memory::{Addr, DeviceId},
    coral_spec::execution::run::{entry_has, logged, Run},
    crate::session::block_stays::{block_given, part_given},
    crate::session::control::built::{built, built_item},
    crate::session::control::inbox_given::{part_item, part_taken},
    crate::session::control::planned::{lemma_planned_at, runs_subs},
    crate::session::homes::{allocation_bytes, is_source, AllocationRange},
    crate::session::homes::opened::host_row,
    crate::session::homes::pools::pools_den,
    crate::session::path::outs::steps_in_flight,
    crate::session::host_read::{listed_read, reads_ran, row_grew},
    crate::session::path::groups::{
        args_fit, bytes_taken, host_entry, host_reads_right, hosts_ran, item_named, items_named,
        lemma_path, lemma_run_given, lemma_state, lists_right, names_above, names_right,
        path_holds, is_run_of_path, pools_sized, lemma_state_table, pools_whole, read_back,
        read_lands, record_of_noted_run, run_sent_by_plan, run_sent, runs_given, slots_at_ranges,
        table_kept, tables_chain, tables_shaped, table_updates_sent_whole, unit_ran, units_named,
        update_plans_have_kind, was_read,
    },
    crate::session::path::tables::{update_follows_notes, lemma_joins},
    crate::session::opened_ok::OpenCtx,
    crate::session::opened_plans::OpenedPlans,
    crate::session::path::build::{rows_of, StepInvocationInputs},
    crate::session::path::open::same_devices,
    coral_runtime_plugin::plugin::backend::same_handle,
    crate::session::producer::lemma_steps_shape,
    crate::session::rules::host_homes::names_of_one_record,
    crate::session::session_run::lemma_records_are,
    crate::session::steps_took::listed_of,
};
#[cfg(verus_keep_ghost)]
use crate::session::path::each_table::{lemma_table_later, lemma_tables_count};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

verus! {

/// What `path_later` leaves unchanged, and what it lets grow.
pub proof fn lemma_later_parts<B: Backend, K: HostKernel<B>>(p0: PathView<B, K>, p1: PathView<B, K>)
    requires
        path_later(p0, p1),
    ensures
        p1.opened == p0.opened && p1.load == p0.load && p1.host == p0.host && p1.pools == p0.pools
            && p1.stores == p0.stores,
        p1.shapes() == p0.shapes() && p1.depth == p0.depth && p1.homes.at_open()
            == p0.homes.at_open(),
        p1.update == p0.update && p1.writers == p0.writers && p1.fixed == p0.fixed && tables_later(
            p0.tables,
            p1.tables,
        ),
        p1.tables.len() == p0.tables.len(),
        forall|i: int|
            #![trigger p0.tables[i]]
            #![trigger p1.tables[i]]
            0 <= i < p0.tables.len() ==> p1.tables[i].shape == p0.tables[i].shape
                && p1.tables[i].page_count == p0.tables[i].page_count,
        p0.lists.0.is_prefix_of(p1.lists.0) && p0.lists.1.is_prefix_of(p1.lists.1)
            && p0.lists.2.is_prefix_of(p1.lists.2),
        p0.next <= p1.next && p0.finished_records <= p1.finished_records,
        p1.sides.live() ==> p0.sides.live(),
        grew(p0.sides, p1.sides) && p1.sides.arena() == p0.sides.arena(),
{
    reveal(path_later);
    lemma_tables_count(p0.tables, p1.tables);
    assert forall|i: int|
        #![trigger p0.tables[i]]
        #![trigger p1.tables[i]]
        0 <= i < p0.tables.len() implies p1.tables[i].shape == p0.tables[i].shape
        && p1.tables[i].page_count == p0.tables[i].page_count by {
        lemma_table_later(p0.tables, p1.tables, i);
    }
}

/// **The groups hold for a path between two calls** (`path_state`).
pub(crate) proof fn lemma_inv_state<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(p: PathParts<'a, L, R, F, B, K>)
    requires
        p.inv(),
    ensures
        path_state(p.view(), p.startup().served().d()),
{
}

/// **What a record is checked against**, for the caller of `build`: what the step gives, `s`, and
/// what plan `q` says.
pub proof fn lemma_judged_rows<U>(
    s: StepInvocationInputs,
    opened: (OpenedPlans<U>, OpenCtx),
    q: int,
    g: CheckedStep,
)
    requires
        rows_of(s, opened, q, g),
    ensures
        ({
            let p = opened.0.spec_plans()[q];
            &&& *g.places == p.spec_table_places() && p.spec_params() == Some(*g.params)
                && *g.leaves.opened == p.spec_plan_entry_facts() && g.leaves.wf()
            &&& g.uploads.contracts@ == opened.1.raw.contracts@ && g.uploads.list@
                == p.spec_uploads() && g.uploads.wf()
            &&& *g.keys == *s.keys && g.pages@ == s.pages@ && g.buffer_part == s.buffer_part
            &&& g.leaves.runs@ == s.runs@ && g.leaves.late@ == s.late@ && g.leaves.values@
                == s.values@ && g.leaves.env@ == s.env@ && g.fed@ == s.fed@ && g.links@ == s.links@
                && g.feed == s.feed && *g.words == *s.words && g.aux_inputs@ == s.aux_inputs@
        }),
{
    reveal(rows_of);
}

/// A `g` for which `build` checked the block that it returned.
pub proof fn lemma_rows_built<B: Backend, K: HostKernel<B>>(
    s: StepInvocationInputs,
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    plan: int,
    c: CheckedStepInvocations,
) -> (g: CheckedStep<'static>)
    requires
        exists|g: CheckedStep| #[trigger]
            rows_of(s, p.0.opened, plan, g) && build_asks(p.0, g, plan) && build_gives(
                p,
                tables,
                g,
                Ok(c),
            ),
    ensures
        rows_of(s, p.0.opened, plan, g) && build_asks(p.0, g, plan) && build_gives(
            p,
            tables,
            g,
            Ok(c),
        ),
{
    choose|g: CheckedStep| #[trigger]
        rows_of(s, p.0.opened, plan, g) && build_asks(p.0, g, plan) && build_gives(
            p,
            tables,
            g,
            Ok(c),
        )
}

/// **The owners' promise for a step, and that its totals belong to its batch** (`step_owned`), for
/// the code that makes the step. It says something only for a record of tokens.
pub proof fn lemma_owned_step(s: StepInvocationInputs)
    requires
        *s.keys matches InvocationKeys::Tokens(batch) ==> batch_owned(
            *batch,
            s.pages@,
            s.words.den(),
            s.owned,
        ) && most_of(s.batch_limits, *batch),
    ensures
        step_owned(s),
{
    reveal(step_owned);
}

/// **What `build` requires** (`build_asks`), for its caller: `g` is well formed and has the fed
/// tokens of all its links.
pub proof fn lemma_may_build<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    g: CheckedStep,
    plan: int,
)
    requires
        0 <= plan < p.opened.0.spec_plans().len(),
        g.keys.wf() && g.leaves.wf() && g.uploads.wf() && fed_given(g),
        numbers_match_leaves(p, g, plan),
    ensures
        build_asks(p, g, plan),
{
}

/// **A step that was built was checked for `g`.**
pub proof fn lemma_build_judged<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    g: CheckedStep,
    c: CheckedStepInvocations,
)
    requires
        build_gives(p, tables, g, Ok(c)),
    ensures
        judged_for(c.record(), g),
{
    reveal(build_gives);
}

/// **The block of a step that was built can return to its plan**, also if the step is not submitted
/// (`PathParts::give_back`).
pub proof fn lemma_build_home<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    g: CheckedStep,
    c: CheckedStepInvocations,
)
    requires
        build_gives(p, tables, g, Ok(c)),
    ensures
        block_belongs_to_side(c.record(), p.0.fixed),
{
    reveal(build_gives);
}

/// The list of what was submitted and the list of what it was written from have the same length.
pub proof fn lemma_number_lists<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        p.lists.0.len() == p.lists.2.len(),
{
    lemma_state(p, d);
    lemma_listed_number(p.host, p.sides, p.lists, d);
}

/// **A step that was built may be submitted** if fewer than `depth` submissions that are no copies
/// are in flight: it was checked against the current tables.
pub proof fn lemma_build_sends<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    table: PathTables,
    g: CheckedStep,
    c: CheckedStepInvocations,
)
    requires
        build_gives((p, p), (table, table), g, Ok(c)),
        steps_in_flight(p.in_flight) < p.depth,
    ensures
        submit_asks(p, table, c),
{
    reveal(build_gives);
}

/// **After a submission, the numbers in the table state are vouched for by the issuer `id`**, if
/// those before it and those of the step were.
pub proof fn lemma_submit_vouched<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    c: CheckedStepInvocations,
    at: TokenInvocationTarget,
    r: Result<(), PathFault>,
    id: Loc,
)
    requires
        submit_gives(p, tables, c, at, r),
        tables.0 matches Some(s) ==> s.vouched(id),
        all_vouched(c.record().made().pages, id),
    ensures
        tables.1 matches Some(s) ==> s.vouched(id),
{
    reveal(submit_gives);
}

/// **After startup and the load, every issuer vouches for the table state**: no table was
/// submitted, so it holds no numbers.
pub proof fn lemma_open_vouched<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables, PathTables),
    shape: (Seq<(int, int)>, Seq<int>, nat),
    steps: InvocationSteps,
    id: Loc,
)
    requires
        open_gives(p.0, tables.0, shape.0, shape.1, shape.2),
        load_gives((p.0, p.1), (tables.0, tables.1), steps, Ok(())),
        p.2.tables == p.1.tables && table_kept(tables.2, p.2.sides.live(), p.2.tables),
    ensures
        tables.2 matches Some(t) ==> t.vouched(id),
{
    reveal(open_gives);
    reveal(load_gives);
    reveal(table_kept);
    lemma_tables_new(shape.0, shape.1);
    if let Some(t) = tables.2 {
        lemma_tables_of(t);
        assert forall|i: int|
            0 <= i < t.tables().len() implies #[trigger] t.submitted()[i] is None by {
            assert(p.2.tables[i] == p.0.tables[i]);
        }
        lemma_unsent_vouched(t, id);
    }
}

/// A cache has as many pages as its store has units.
pub proof fn lemma_pool_units<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        p.stores.1.len() == p.pools.len(),
        forall|c: int|
            0 <= c < p.pools.len() ==> 0 <= #[trigger] p.stores.1[c] < p.stores.0.len()
                && p.pools[c].1 == p.stores.0[p.stores.1[c]].units,
{
    lemma_state(p, d);
    reveal(pools_sized);
}

/// **What a submission adds to the list**, record by record: the runs of the block tables, which
/// run no step, then the token record as the caller gave it.
pub proof fn lemma_submit_listed<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    c: CheckedStepInvocations,
    at: TokenInvocationTarget,
    r: Result<(), PathFault>,
    d: Deployment,
)
    requires
        submit_gives(p, tables, c, at, r),
        path_state(p.0, d) && path_state(p.1, d),
    ensures
        path_later(p.0, p.1),
        p.1.lists.1 == p.0.lists.1 && p.1.landed == p.0.landed && p.1.finished_records
            == p.0.finished_records,
        listed_of(p.0.lists.2, p.1.lists.2, all_runs(c.updates()).len(), at.steps@.steps),
        p.0.lists.2.is_prefix_of(p.1.lists.2) && p.1.lists.2.len() <= p.0.lists.2.len() + all_runs(
            c.updates(),
        ).len() + 1,
        p.1.lists.2.len() > p.0.lists.2.len() ==> c.updates()@.len() == p.0.tables.len(),
        updates_given(
            p.0.update,
            p.0.tables,
            c.updates(),
            (p.1.lists.0, p.1.lists.2),
            p.0.lists.2.len() as int,
        ),
        forall|i: int|
            p.0.lists.2.len() <= i < p.1.lists.2.len() && i < p.0.lists.2.len() + all_runs(
                c.updates(),
            ).len() ==> {
                &&& (#[trigger] p.1.lists.2[i]).steps == no_step_record_keys().steps
                    && p.1.lists.2[i].names == no_step_record_keys().names
                &&& p.1.lists.2[i].plan < p.0.opened.0.spec_plans().len()
                    && p.0.opened.0.spec_plans()[p.1.lists.2[i].plan as int].spec_plan_invocation_kind() is Update
            },
        p.1.lists.2.len() == p.0.lists.2.len() + all_runs(c.updates()).len() + 1 ==> {
            let k = p.0.lists.2.len() + all_runs(c.updates()).len() as int;
            let (x, s) = (p.1.lists.0[k], p.1.lists.2[k]);
            &&& k < u64::MAX && x.k == k && s.plan == at.plan && s.steps == at.steps@.steps
                && s.names == at.steps@.names
            &&& s.args == frame_args(x.frame) && s.args.ints == ints_den(c.record().made().params)
            &&& inbox_given(x.frame, x.ws, c.record().made().parts, c.record().block())
        },
        p.1.sides.live() == (r is Ok),
        r is Ok ==> {
            let k = p.0.lists.2.len() + all_runs(c.updates()).len() as int;
            &&& p.0.next == p.0.lists.2.len() && p.1.next == k + 1 && p.1.lists.2.len() == k + 1
                && p.1.in_flight.len() == p.0.in_flight.len() + 1
            &&& c.tables().len() == p.0.tables.len() && p.1.tables == noted_all(
                p.0.tables,
                c.tables(),
                c.updates(),
                p.0.lists.2.len() as int,
            )
        },
        r is Err ==> p.1.tables == p.0.tables && p.1.next <= p.0.lists.2.len() + all_runs(
            c.updates(),
        ).len(),
{
    let (p0, p1) = p;
    lemma_state(p0, d);
    lemma_state(p1, d);
    lemma_listed_number(p0.host, p0.sides, p0.lists, d);
    lemma_listed_number(p1.host, p1.sides, p1.lists, d);
    reveal(submit_gives);
    reveal(records_added);
    reveal(listed_of);
    let (l0, l1, u) = (p0.lists.2, p1.lists.2, all_runs(c.updates()).len());
    assert forall|i: int| l0.len() <= i < l1.len() implies (#[trigger] l1[i]).steps == if i
        < l0.len() + u {
        Seq::empty()
    } else {
        at.steps@.steps
    } by {
        if i >= l0.len() + u {
            assert(l1[i] == l1.last());
        }
    }
    if l1.len() == l0.len() + u + 1 {
        reveal(record_given);
        assert(p1.lists.2[l0.len() + u as int] == l1.last());
    }
    if r is Ok {
        assert(lasts_of(p1.in_flight).len() == p1.in_flight.len() && lasts_of(p0.in_flight).len()
            == p0.in_flight.len());
    }
}

/// **What a successful build says about its records**: the block was checked for `g`, and the
/// updates are the ones that put its pages into the tables. A table that the plan does not read
/// gets no update.
pub proof fn lemma_build_checked<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    g: CheckedStep,
    c: CheckedStepInvocations,
)
    requires
        build_gives(p, tables, g, Ok(c)),
    ensures
        judged_for(c.record(), g) && step_checked(c.record(), c.updates(), c.tables())
            && c.record().made().cells == g.places.cells@,
{
    reveal(build_gives);
    reveal(judged_for);
}

/// **The records of a later path begin with those of the earlier one**, in any run of each.
pub proof fn lemma_runs_later<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    r0: Run,
    r1: Run,
)
    requires
        path_later(p0, p1),
        is_run_of_path(p0, d, r0) && is_run_of_path(p1, d, r1),
    ensures
        records_extend(r0.invocations, r1.invocations),
{
    reveal(path_later);
    reveal(is_run_of_path);
    reveal(records_extend);
    let (l0, l1) = (p0.lists.2, p1.lists.2);
    lemma_records_are(l0, r0);
    lemma_records_are(l1, r1);
    assert forall|k: int|
        #![trigger r0.invocations[k]]
        #![trigger r1.invocations[k]]
        0 <= k < r0.invocations.len() implies r1.invocations[k].plan == r0.invocations[k].plan
        && r1.invocations[k].args == r0.invocations[k].args && r1.invocations[k].names
        == r0.invocations[k].names && r1.invocations[k].steps == r0.invocations[k].steps by {
        assert(l0[k] == l1[k]);
    }
}

/// **Each host of a later path is the same one, with a longer log and more work done.**
pub proof fn lemma_hosts_later<B: Backend, K: HostKernel<B>>(p0: PathView<B, K>, p1: PathView<B, K>)
    requires
        path_later(p0, p1),
    ensures
        p1.sides.hosts().len() == p0.sides.hosts().len(),
        forall|j: int|
            0 <= j < p0.sides.hosts().len() ==> #[trigger] row_grew(p0.sides, p1.sides, j),
{
    reveal(path_later);
    let (s0, s1) = (p0.sides, p1.sides);
    lemma_grew_facts(s0, s1);
    s0.lemma_logs_are_logs(s0.logs());
    s1.lemma_logs_are_logs(s1.logs());
    reveal(Sides::logs_are);
    reveal(logs_extended);
    assert forall|j: int| 0 <= j < s0.hosts().len() implies #[trigger] row_grew(s0, s1, j) by {
        assert(s1.hosts()[j].host() == s0.hosts()[j].host());
        assert(s0.logs()[s0.hosts()[j].host()] == s0.hosts()[j].log()
            && s1.logs()[s1.hosts()[j].host()] == s1.hosts()[j].log());
        assert(s0.hosts()[j].ran().is_prefix_of(s1.hosts()[j].ran()));
    }
}

/// **A listed host read does not change**: its entry, its host, and the bytes that it
/// returned.
pub(crate) proof fn lemma_read_later<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    q: int,
)
    requires
        path_later(p0, p1),
        0 <= q < p0.lists.1.len(),
        listed_read(p0.sides, p0.lists.1[q]),
    ensures
        p1.lists.1[q] == p0.lists.1[q],
        listed_read(p1.sides, p0.lists.1[q]),
        ({
            let x = p0.lists.1[q];
            let (h0, h1) = (p0.sides.hosts()[x.j as int], p1.sides.hosts()[x.j as int]);
            h1.host() == h0.host() && h1.ran()[x.n as int] == h0.ran()[x.n as int]
        }),
{
    reveal(path_later);
    reveal(listed_read);
    let (s0, s1, x) = (p0.sides, p1.sides, p0.lists.1[q]);
    let j = x.j as int;
    lemma_grew_facts(s0, s1);
    s0.lemma_logs_are_logs(s0.logs());
    s1.lemma_logs_are_logs(s1.logs());
    reveal(Sides::logs_are);
    reveal(logs_extended);
    assert(s1.hosts()[j].host() == s0.hosts()[j].host());
    assert(s0.logs()[s0.hosts()[j].host()] == s0.hosts()[j].log() && s1.logs()[s1.hosts()[j].host()]
        == s1.hosts()[j].log());
    assert(s0.hosts()[j].ran().is_prefix_of(s1.hosts()[j].ran()));
}

/// Host item `w` of the load read a part of a weight, at the weight's buffer.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn item_read_weight(
    load: LoadedWeights,
    frame: InvocationFrame,
    w: EventWork,
) -> bool {
    exists|n: int|
        0 <= n < load.facts.len() && part_of(
            frame,
            (#[trigger] load.facts[n]).0.0 as u64,
            load.facts[n].1,
            w.work->Host_from.range(),
            w.work->Host_from@,
        )
}

/// Host item `w` of the load read zeros.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn item_read_zeros(w: EventWork) -> bool {
    forall|n: int| 0 <= n < w.work->Host_from@.len() ==> #[trigger] w.work->Host_from@[n] == 0
}

/// `load_fills` for one item.
proof fn lemma_weight_or_zeros(
    load: LoadedWeights,
    frame: InvocationFrame,
    ws: Seq<EventWork>,
    i: int,
)
    requires
        load_fills(load, frame, ws),
        0 <= i < ws.len() && ws[i].work is Host,
    ensures
        item_read_weight(load, frame, ws[i]) || item_read_zeros(ws[i]),
{
    reveal(load_fills);
    reveal(reads_weight_part);
}

/// **What a host unit of the load read, and the integers with which the load's record ran**: item
/// `i` of record 0, a host unit, was submitted and read a part of a weight at its buffer, or zeros.
pub proof fn lemma_loaded_item<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    steps: InvocationSteps,
    i: int,
)
    requires
        load_gives(p, tables, steps, Ok(())),
        0 <= i < p.1.lists.0[0].ws.len(),
        p.1.lists.0[0].ws[i].work is Host,
    ensures
        p.1.lists.0.len() > 0 && i < p.1.lists.0[0].placed.len(),
        frame_args(p.1.lists.0[0].frame).ints == ints_den(
            top_ints_of(p.1.opened.1.raw.plans@[p.1.opened.1.load_plan].frame),
        ),
        item_read_weight(p.1.load, p.1.lists.0[0].frame, p.1.lists.0[0].ws[i]) || item_read_zeros(
            p.1.lists.0[0].ws[i],
        ),
{
    reveal(load_gives);
    assert(sent_whole(p.1.lists.0, 0));
    lemma_weight_or_zeros(p.1.load, p.1.lists.0[0].frame, p.1.lists.0[0].ws, i);
}

/// **What the error of a failed submission says about the token record**: it is on the list, whole
/// or submitted in part, exactly if the error is the runner's answer to it. Only then was the
/// step's buffer part used.
pub(crate) proof fn lemma_submit_failed<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    c: CheckedStepInvocations,
    at: TokenInvocationTarget,
    e: PathFault,
)
    requires
        submit_gives(p, tables, c, at, Err(e)),
    ensures
        ({
            let k = p.0.lists.0.len() + all_runs(c.updates()).len();
            p.1.lists.0.len() == k + 1 <==> reached(e, k as int)
        }),
{
    reveal(submit_gives);
}

/// **Every weight fits its buffer** (`weights_fit`) in the plan that loads, at the integers with
/// which its record ran.
pub proof fn lemma_loaded_fit<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    steps: InvocationSteps,
    x: int,
    args: Args,
)
    requires
        load_gives(p, tables, steps, Ok(())),
        0 <= x < p.1.load.facts.len(),
        args.ints == ints_den(top_ints_of(p.1.opened.1.raw.plans@[p.1.opened.1.load_plan].frame)),
    ensures
        ({
            let (f, (b, bytes)) = (
                p.1.opened.1.raw.plans@[p.1.opened.1.load_plan].frame,
                p.1.load.facts[x],
            );
            b.0 < f.buffers@.len() && (buffer_span(
                args,
                f.den(),
                f.buffers@[b.0 as int].den(),
            ) matches Some((lo, hi)) && bytes.len() <= hi - lo)
        }),
{
    reveal(load_gives);
    reveal(weights_fit);
}

/// **After the load, no block table has been sent to a GPU.** `open`: the tables' shapes, how many
/// pages the words of each may name, and the depth.
pub proof fn lemma_loaded_tables<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    open: (Seq<(int, int)>, Seq<int>, nat),
    steps: InvocationSteps,
)
    requires
        open_gives(p.0, tables.0, open.0, open.1, open.2),
        load_gives(p, tables, steps, Ok(())),
    ensures
        p.1.tables == initial_table_notes(open.0, open.1),
        p.1.lists.1.len() == 0,
        tables.1 matches Some(t) && t.submitted().len() == p.1.tables.len() && forall|i: int|
            0 <= i < p.1.tables.len() ==> #[trigger] t.submitted()[i] is None,
{
    reveal(open_gives);
    reveal(load_gives);
    reveal(path_later);
}

/// **The slot or outbox that a listed event used is one whole entry `l` of the homes at startup**,
/// on a host, and not a source. So no record gives it another address.
pub proof fn lemma_slot_home(
    raw: DeploymentData,
    recs: Seq<InvocationSubmission>,
    made: Seq<AllocationRange>,
    at: ISet<Addr>,
    u: (int, int),
) -> (l: int)
    requires
        slots_at_ranges(raw, recs, made),
        0 <= u.0 < recs.len() && uses(recs, at, u),
    ensures
        0 <= l < made.len() && host_row(raw, made[l].device) && !is_source(made[l]),
        at == allocation_bytes(made[l]),
{
    reveal(slots_at_ranges);
    choose|l: int| #[trigger] host_entry(raw, made, l) && at == allocation_bytes(made[l])
}

/// **Run `i` of a submission**, if its record is on the list: the update plan `x` that sent it, the
/// integers of its record, and for every GPU's copy of the table a host unit that reads the run's
/// bytes at that copy's inbox.
pub proof fn lemma_run_opened(
    update: Seq<UpdatePlan>,
    width: int,
    runs: Seq<TableRun>,
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    k: int,
    i: int,
) -> (x: int)
    requires
        runs_given(update, width, runs, records, k),
        0 <= i < runs.len() && k + i < records.1.len(),
    ensures
        0 <= x < update.len() && records.1[k + i].plan == update[x].plan && runs[i].spec_row_count()
            == update[x].rows,
        frame_args(records.0[k + i].frame).ints == ints_den(
            run_ints(update[x], width, runs[i].spec_first_row()),
        ),
        forall|c: int|
            0 <= c < update[x].copies@.len() ==> bytes_taken(
                records.0[k + i].frame,
                records.0[k + i].ws,
                (#[trigger] update[x].copies@[c]).inbox,
                runs[i].spec_bytes(),
            ),
{
    reveal(runs_given);
    reveal(run_sent);
    reveal(run_sent_by_plan);
    assert(run_sent(update, width, runs[i], records.0[k + i], records.1[k + i].plan));
    choose|x: int|
        0 <= x < update.len() && run_sent_by_plan(
            #[trigger] update[x],
            width,
            runs[i],
            records.0[k + i],
            records.1[k + i].plan,
        )
}

/// A part of buffer `b` that a host unit of the list was given and that has all of `bytes`, from
/// the first byte of the buffer.
pub proof fn lemma_part_given(
    frame: InvocationFrame,
    ws: Seq<EventWork>,
    b: BufferIx,
    bytes: Seq<u8>,
) -> (p: InboxPart)
    requires
        bytes_taken(frame, ws, b, bytes),
    ensures
        p.buffer == b && p.start == 0 && p.end == bytes.len() && part_taken(frame, ws, p, bytes),
{
    reveal(bytes_taken);
    choose|p: InboxPart|
        p.buffer == b && p.start == 0 && p.end == bytes.len() && #[trigger] part_taken(
            frame,
            ws,
            p,
            bytes,
        )
}

/// **The words that a step's update leaves in table `i` are pages of the table's pool**, and they
/// fill the table. This holds also if the submission fails and the update is not noted. `t0`: the
/// path's table state before the step.
pub proof fn lemma_words_sent<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    t0: PathTables,
    g: CheckedStep,
    c: CheckedStepInvocations,
    i: int,
)
    requires
        build_gives((p, p), (t0, t0), g, Ok(c)),
        table_kept(t0, p.sides.live(), p.tables),
        0 <= i < p.tables.len(),
    ensures
        step_checked(c.record(), c.updates(), c.tables()) && c.tables().len() == p.tables.len()
            && c.updates()@.len() == p.tables.len(),
        c.tables()[i] matches Some(t) ==> {
            &&& p.tables[i].shape == (t.rows, t.update.width) && t.update.after.len()
                == t.update.width * t.rows && 0 < t.update.width
            &&& words_below(t.update.after, p.tables[i].page_count)
        },
{
    reveal(build_gives);
    reveal(table_kept);
    reveal(step_checked);
    let s = t0->Some_0;
    lemma_part_noted(c, s, i);
    assert(p.tables[i].shape == s.shapes()[i]);
}

/// **What startup found about the facts and fills of table `i`'s update plans** (`updates_keep`)
/// still holds.
pub proof fn lemma_updates_kept<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    i: int,
)
    requires
        path_state(p, d),
        0 <= i < p.tables.len(),
    ensures
        updates_keep(p.opened.1.raw, p.update@[i], Some(p.tables[i].shape), p.tables[i].page_count),
{
    lemma_state_table(p, d, i);
}

/// **What the path keeps about the host's reads**: each listed record has as many readbacks as its
/// plan has host reads, and the unit of each listed read is one that startup listed as a read of
/// its record's plan. A host that reads outputs is no GPU's own host.
pub proof fn lemma_host_reads_kept<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        forall|n: int|
            0 <= n < p.lists.0.len() ==> listed_events(
                (#[trigger] p.lists.0[n]).ws,
                true,
                p.lists.0[n].ws.len() as int,
            ).len()
                == p.opened.0.spec_plans()[p.lists.2[n].plan as int].spec_plan_host_reads().len(),
        forall|q: int|
            0 <= q < p.lists.1.len() ==> read_of(
                p.opened.0.spec_plans()[p.lists.2[(
                #[trigger] p.lists.1[q]).at.step as int].plan as int].spec_plan_host_reads(),
                p.lists.1[q].at.unit as int,
            ),
        forall|n: int, x: int, g: int|
            #![trigger p.opened.0.spec_plans()[n].spec_read_hosts()[x], p.sides.devices()[g]]
            0 <= n < p.opened.0.spec_plans().len() && 0 <= x
                < p.opened.0.spec_plans()[n].spec_read_hosts().len() && 0 <= g
                < p.sides.devices().len() ==> DeviceId(
                p.opened.0.spec_hosts()[p.opened.0.spec_plans()[n].spec_read_hosts()[x] as int] as nat,
            ) != p.sides.devices()[g].view().host,
{
    reveal(path_state);
    reveal(lists_right);
    reveal(host_reads_right);
    reveal(read_lands);
}

/// **A record that runs no step** has no step and one name, the load step under the load key.
pub proof fn lemma_no_steps()
    ensures
        no_step_record_keys() == (InvocationSteps {
            steps: Seq::empty(),
            names: frame_names(Seq::empty(), StepId(0)),
        }),
{
}

/// **What `build` was given is well formed**, and the plan is one of the opened plans.
pub proof fn lemma_build_asked<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    g: CheckedStep,
    plan: int,
)
    requires
        build_asks(p, g, plan),
    ensures
        0 <= plan < p.opened.0.spec_plans().len() && g.keys.wf() && g.leaves.wf(),
{
    reveal(build_asks);
}

/// **Every unit that a host ran read a part of a name**, and the homes follow the names.
pub proof fn lemma_units_named<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        names_ok(p.names.names(), p.names.start(), p.names.next()) && p.homes.follows(p.names),
        forall|x: (DeviceId, int)| #[trigger]
            p.sides.ran().contains_key(x) && p.sides.ran()[x] is Unit ==> gave(
                p.names.names(),
                p.sides.ran()[x]->Unit_src,
                p.sides.ran()[x]->Unit_from,
            ),
{
    reveal(path_state);
    reveal(names_right);
    reveal(names_above);
    reveal(units_named);
}

/// **What the host did at a listed read is a read of the listed source.** While the path is
/// live, it returned as many bytes as the source has.
pub proof fn lemma_read_ran<B: Backend>(
    sides: Sides<B>,
    recs: Seq<InvocationSubmission>,
    reads: Seq<LoggedHostRead>,
    q: int,
)
    requires
        hosts_ran(sides, recs, reads),
        0 <= q < reads.len(),
    ensures
        ({
            let x = reads[q];
            let ran = sides.hosts()[x.j as int].ran();
            &&& x.j < sides.hosts().len() && x.n < ran.len() && ran[x.n as int] is Read
                && ran[x.n as int]->Read_src == x.src@
            &&& sides.live() ==> ran[x.n as int]->Read_bytes.len() == x.src.len()
        }),
{
    reveal(hosts_ran);
    assert(was_read(sides, reads[q]));
    reveal(was_read);
    let bytes = choose|bytes: Seq<u8>| #[trigger]
        read_back(sides, reads[q], bytes) && (sides.live() ==> bytes.len() == reads[q].src.len());
    assert(read_back(sides, reads[q], bytes));
}

/// **What a placed host unit did is what its item says**: at its log entry `Sides` keeps the
/// source, the slot, and the bytes that the unit left according to the record, as many as the slot
/// has.
pub proof fn lemma_unit_left<B: Backend>(
    sides: Sides<B>,
    recs: Seq<InvocationSubmission>,
    reads: Seq<LoggedHostRead>,
    q: int,
    i: int,
)
    requires
        hosts_ran(sides, recs, reads),
        0 <= q < recs.len() && 0 <= i < recs[q].placed.len(),
        recs[q].ws[i].work is Host,
    ensures
        ({
            let (x, w) = (recs[q], recs[q].ws[i].work);
            &&& x.placed[i].0 matches LogOwner::Host(j) && j < sides.hosts().len() && x.placed[i].1
                < sides.hosts()[j as int].ran().len()
                && sides.hosts()[j as int].ran()[x.placed[i].1 as int] == (HostWorkEntry::Unit {
                src: w->Host_from.range()@,
                from: w->Host_from@,
                dst: w->Host_dst@,
                after: x.left.get(i),
            })
            &&& x.left.get(i).len() == w->Host_dst.len()
        }),
{
    reveal(hosts_ran);
    assert(unit_ran(sides, recs[q], i));
    reveal(unit_ran);
}

/// **The cache of a paged entry fact is on the path's list** (`pools_whole`). Returns its index
/// there.
pub proof fn lemma_pool_listed(
    raw: DeploymentData,
    pools: Seq<(PagedCacheLayout, int)>,
    q: int,
    x: int,
    c: PagedCacheLayout,
) -> (i: int)
    requires
        pools_whole(raw, pools),
        0 <= q < raw.plans@.len() && 0 <= x < raw.plans@[q].entry@.len(),
        paged(raw.plans@[q].entry@[x]),
        stores_cached_positions(raw.plans@[q].entry@[x].den(), c),
    ensures
        0 <= i < pools.len() && pools[i].0 == c,
{
    reveal(pools_whole);
    let ps = choose|ps: Seq<(PagedCacheLayoutData, u32)>|
        pools == #[trigger] pools_den(ps) && caches_listed(
            raw,
            ps.map_values(|p: (PagedCacheLayoutData, u32)| p.0),
        );
    lemma_cache_listed(raw, ps.map_values(|p: (PagedCacheLayoutData, u32)| p.0), q, x, c)
}

/// A noted update has as many words in a row as the table's shape says.
pub proof fn lemma_table_width(
    tables: Seq<StepTableUpdate>,
    shape: Option<(int, int)>,
    pool: int,
    i: int,
)
    requires
        tables_shaped(tables, shape, pool),
        0 <= i < tables.len(),
    ensures
        shape is Some && tables[i].update.width == (shape->0).1,
{
    reveal(tables_shaped);
    let t = tables[i];
    assert(shape == Some((t.rows, t.update.width)));
}

/// **A record below `next` was submitted whole**: each item of its work list was placed.
pub proof fn lemma_placed_whole<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
)
    requires
        path_state(p, d),
        0 <= q < p.next,
    ensures
        q < p.lists.0.len() && p.lists.0[q].placed.len() == p.lists.0[q].ws.len(),
{
    lemma_state(p, d);
    assert(sent_whole(p.lists.0, q));
}

/// **What the path keeps about the notes of table `i`**: each update is what changed (`update_of`)
/// and has the table's shape. The records of its runs are consecutive and stand before its token
/// record. It starts from the words that the update before it left. Only the first update does not
/// rely on what a GPU holds.
pub proof fn lemma_notes_kept<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    i: int,
)
    requires
        path_state(p, d),
        0 <= i < p.tables.len(),
    ensures
        p.update@.len() == p.tables.len(),
        ({
            let (us, x) = (p.update@[i], p.tables[i]);
            let (a, b, f) = x.notes;
            &&& b.len() == a.len() && f.len() == a.len()
            &&& forall|n: int|
                #![trigger a[n]]
                0 <= n < a.len() ==> {
                    let (t, u) = (a[n], a[n].update);
                    &&& update_of(u) && (u.held <==> n > 0) && 0 < f[n] && f[n] + u.sent.len()
                        <= b[n] < p.next
                    &&& x.shape == (t.rows, u.width) && u.after.len() == u.width * t.rows
                    &&& n > 0 ==> u.before == a[n - 1].update.after && b[n - 1] < f[n]
                }
            &&& forall|n: int, m: int| 0 <= n < m < b.len() ==> #[trigger] b[n] < #[trigger] b[m]
            &&& forall|y: int|
                0 <= y < us.len() ==> p.opened.0.spec_plans()[(
                #[trigger] us[y]).plan as int].spec_plan_invocation_kind() is Update
        }),
{
    lemma_state_table(p, d, i);
    reveal(tables_chain);
    reveal(tables_shaped);
    reveal(table_updates_sent_whole);
    reveal(update_plans_have_kind);
    let (a, b, f) = p.tables[i].notes;
    assert forall|n: int| #![trigger a[n]] 0 < n < a.len() implies a[n].update.before == a[n
        - 1].update.after && b[n - 1] < f[n] by {
        let h = n - 1;
        assert(a[h].update.after == a[h + 1].update.before);
    }
}

/// Some host unit of record `y` was given all of `bytes`, from the first byte of inbox `b`.
// verus-lint: allow(bytes): the bytes of an update's run, as the record took them
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn taken_whole(
    y: InvocationSubmission<'static>,
    b: BufferIx,
    bytes: Seq<u8>,
) -> bool {
    exists|t: InboxPart|
        t.buffer == b && t.start == 0 && t.end == bytes.len() && #[trigger] part_taken(
            y.frame,
            y.ws,
            t,
            bytes,
        )
}

/// **Run `at.1` of note `at.0` of table `t`, as its record sent it**: with the table's own update
/// plan `p.update@[t][x]`, at the integers of the run's own rows, with the run's bytes given to a
/// host unit for every GPU's copy.
pub proof fn lemma_note_run<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    t: int,
    at: (int, int),
) -> (x: int)
    requires
        path_state(p, d),
        0 <= t < p.tables.len() && 0 <= at.0 < p.tables[t].notes.0.len() && 0 <= at.1
            < p.tables[t].notes.0[at.0].update.sent.len(),
    ensures
        0 <= x < p.update@[t].len(),
        ({
            let ((rows, width), notes, u) = (p.tables[t].shape, p.tables[t].notes, p.update@[t][x]);
            let (run, q) = (notes.0[at.0].update.sent[at.1], notes.2[at.0] + at.1);
            &&& update_opened(p.opened.1.raw, u, rows, width) && p.lists.2[q].plan == u.plan
            &&& frame_args(p.lists.0[q].frame).ints == ints_den(
                run_ints(u, width, run.spec_first_row()),
            )
            &&& 0 <= run.spec_first_row() && run.spec_row_count() == u.rows && run.spec_first_row()
                + run.spec_row_count() <= rows && run.spec_bytes().len() == 4 * (width
                * run.spec_row_count())
            &&& forall|c: int|
                0 <= c < u.copies@.len() ==> #[trigger] taken_whole(
                    p.lists.0[q],
                    u.copies@[c].inbox,
                    run.spec_bytes(),
                )
        }),
{
    let (own, notes, recs) = (p.tables[t], p.tables[t].notes, (p.lists.0, p.lists.2));
    let (i, j) = at;
    lemma_state_table(p, d, t);
    let x = lemma_run_given(
        (p.opened.1.raw, p.opened.1.load_plan, Some(own.shape)),
        p.opened.0.spec_plans(),
        (p.update@[t], p.writers, own.page_count),
        (p.homes.allocation_ranges_of_plans(), p.homes.at_open()),
        notes,
        recs,
        (p.next, i, j),
    );
    let q = notes.2[i] + j;
    assert(record_of_noted_run(notes, i, j) == q);
    let (u, run, y, width) = (
        p.update@[t][x],
        notes.0[i].update.sent[j],
        p.lists.0[q],
        own.shape.1,
    );
    assert(run_sent_by_plan(u, width, run, y, p.lists.2[q].plan));
    assert(p.lists.2[q].plan == u.plan && frame_args(y.frame).ints == ints_den(
        run_ints(u, width, run.spec_first_row()),
    )) by {
        reveal(run_sent_by_plan);
    }
    assert forall|c: int| 0 <= c < u.copies@.len() implies #[trigger] taken_whole(
        y,
        u.copies@[c].inbox,
        run.spec_bytes(),
    ) by {
        reveal(run_sent_by_plan);
        assert(bytes_taken(y.frame, y.ws, u.copies@[c].inbox, run.spec_bytes()));
        reveal(bytes_taken);
    }
    x
}

/// A part of a block that the record's list takes was given to a unit that a host logged and
/// ran.
proof fn lemma_part_ran<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    k: int,
    part: InboxPart,
    block: Seq<u8>,
) -> (at: (DeviceId, int, EventRef))
    requires
        path_holds(p, d, r),
        runs_subs(r, p.lists.2),
        0 <= k < p.next,
        part_taken(p.lists.0[k].frame, p.lists.0[k].ws, part, block),
    ensures
        part_given(d, r, p.sides.ran(), k, part, block, at),
{
    let (s, x) = (p.sides, p.lists.0[k]);
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_steps_shape(d, r);
    lemma_listed_number(p.host, s, p.lists, d);
    lemma_planned_at(d, r, s, p.host, p.opened.0, p.lists, k);
    assert(sent_whole(p.lists.0, k));
    assert(k < r.invocations.len()) by {
        reveal(runs_subs);
    }
    reveal(part_taken);
    let i = choose|i: int| #[trigger] part_item(x.frame, x.ws, part, block, i);
    reveal(part_item);
    let (j, n) = (x.placed[i].0->Host_0 as int, x.placed[i].1 as int);
    assert(unit_ran(s, x, i)) by {
        reveal(hosts_ran);
    }
    reveal(unit_ran);
    assert(built_item::<B, K>(d, r, s, p.host, k as nat, x.ws, i)) by {
        reveal(built);
    }
    reveal(built_item);
    lemma_item_parts(s, k as nat, x.ws[i]);
    assert(submissions_logged(s, p.lists.0)) by {
        reveal(listed);
    }
    lemma_submission_logged(s, p.lists.0, k, i);
    lemma_log_of_owners(s);
    s.lemma_ran_at(j, n);
    let (h, e) = (s.hosts()[j].host(), occurrence(k as nat, x.ws[i]));
    assert(logged(r.logs, h, n, e)) by {
        reveal(Sides::logs_are);
    }
    assert(part_given(d, r, s.ran(), k, part, block, (h, n, e))) by {
        reveal(part_given);
    }
    (h, n, e)
}

/// **What a record was given is what its host units read**: each part of the block that the
/// record's list takes (`inbox_given`) is the source of a unit that a host logged and ran
/// for it. So `block_stays` may speak of a listed record, one part at a time.
pub proof fn lemma_inbox_ran<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    k: int,
    parts: Seq<InboxPart>,
    block: Seq<u8>,
)
    requires
        path_holds(p, d, r),
        runs_subs(r, p.lists.2),
        0 <= k < p.next,
        inbox_given(p.lists.0[k].frame, p.lists.0[k].ws, parts, block),
    ensures
        forall|y: int|
            0 <= y < parts.len() ==> block_given(
                d,
                r,
                p.sides.ran(),
                k,
                seq![#[trigger] parts[y]],
                block,
            ),
{
    assert forall|y: int| 0 <= y < parts.len() implies block_given(
        d,
        r,
        p.sides.ran(),
        k,
        seq![#[trigger] parts[y]],
        block,
    ) by {
        assert(part_taken(p.lists.0[k].frame, p.lists.0[k].ws, parts[y], block)) by {
            reveal(inbox_given);
        }
        let one = seq![parts[y]];
        let at = lemma_part_ran(p, d, r, k, parts[y], block);
        reveal(block_given);
        assert(one[0] == parts[y] && part_given(d, r, p.sides.ran(), k, one[0], block, at));
    }
}

/// **The arguments of each listed record fit its plan.**
pub proof fn lemma_args_fit<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, k: int)
    requires
        path_state(p, d),
        0 <= k < p.lists.2.len(),
    ensures
        args_ok(d, p.lists.2[k].plan, p.lists.2[k].args),
{
    lemma_state(p, d);
    reveal(args_fit);
}

/// **Every host read of the list read the slot that it names.**
pub proof fn lemma_reads_all<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        reads_ran(p.sides, p.lists.1),
{
    lemma_state(p, d);
    assert forall|q: int| 0 <= q < p.lists.1.len() implies #[trigger] listed_read(
        p.sides,
        p.lists.1[q],
    ) by {
        lemma_read_place(p.sides, (p.lists.0, p.lists.1), q);
        lemma_read_ran(p.sides, p.lists.0, p.lists.1, q);
        reveal(listed_read);
    }
    assert(reads_ran(p.sides, p.lists.1)) by {
        reveal(reads_ran);
    }
}

/// **A step's update of table `i` starts where the last noted one ended**: it relies on what the
/// GPUs hold exactly if an update was noted, and then it starts from that one's words. Its runs are
/// the ones that the step lists for this table. `t0`: the path's table state before the step.
pub proof fn lemma_update_next<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    t0: PathTables,
    g: CheckedStep,
    c: CheckedStepInvocations,
    i: int,
)
    requires
        build_gives((p, p), (t0, t0), g, Ok(c)),
        table_kept(t0, p.sides.live(), p.tables),
        0 <= i < p.tables.len(),
    ensures
        c.tables().len() == p.tables.len() && c.updates()@.len() == p.tables.len(),
        c.tables()[i] matches Some(t) ==> {
            let (u, notes) = (t.update, p.tables[i].notes.0);
            &&& update_of(u) && u.sent == c.updates()@[i] && (u.held <==> notes.len() > 0)
            &&& notes.len() > 0 ==> u.before == notes.last().update.after
        },
{
    reveal(build_gives);
    lemma_joins(c, t0->Some_0, p.sides.live(), p.tables, i);
    reveal(table_kept);
    reveal(update_follows_notes);
}

/// **The words that each noted update of table `i` left are pages of its pool.**
pub proof fn lemma_notes_below<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    i: int,
)
    requires
        path_state(p, d),
        0 <= i < p.tables.len(),
    ensures
        forall|n: int|
            0 <= n < p.tables[i].notes.0.len() ==> words_below(
                (#[trigger] p.tables[i].notes.0[n]).update.after,
                p.tables[i].page_count,
            ),
{
    lemma_state_table(p, d, i);
    reveal(tables_shaped);
}

/// **The path's caches are those of the plans' entry facts** (`caches_listed`).
pub proof fn lemma_pools_listed<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
) -> (cs: Seq<PagedCacheLayoutData>)
    requires
        path_state(p, d),
    ensures
        cs.len() == p.pools.len() && caches_listed(p.opened.1.raw, cs),
        forall|i: int| 0 <= i < cs.len() ==> (#[trigger] p.pools[i]).0 == cs[i].den(),
{
    lemma_state(p, d);
    let raw = p.opened.1.raw;
    reveal(pools_whole);
    let ps = choose|ps: Seq<(PagedCacheLayoutData, u32)>|
        p.pools == #[trigger] pools_den(ps) && caches_listed(
            raw,
            ps.map_values(|p: (PagedCacheLayoutData, u32)| p.0),
        );
    ps.map_values(|p: (PagedCacheLayoutData, u32)| p.0)
}

/// **Host unit `i` of listed record `q` was given what the session named**, also if it never ran:
/// its source is a part of a name.
pub proof fn lemma_item_named<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
    i: int,
)
    requires
        path_state(p, d),
        0 <= q < p.lists.0.len() && 0 <= i < p.lists.0[q].ws.len()
            && p.lists.0[q].ws[i].work is Host,
    ensures
        gave(
            p.names.names(),
            p.lists.0[q].ws[i].work->Host_from.range()@,
            p.lists.0[q].ws[i].work->Host_from@,
        ),
        names_ok(p.names.names(), p.names.start(), p.names.next()),
{
    lemma_state(p, d);
    reveal(items_named);
    assert(item_named(p.lists.0[q].ws[i], p.names));
    reveal(names_above);
}

/// **What a placed host unit did**: the kernel ran the item's unit, bound to its source and its
/// slot, on the bytes that the item gives it. `sv` is the slot afterwards, with the bytes that the
/// record keeps as left there.
pub proof fn lemma_unit_did<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
    i: int,
) -> (sv: SlotView)
    requires
        path_state(p, d),
        0 <= q < p.lists.0.len() && 0 <= i < p.lists.0[q].placed.len() && i < p.lists.0[q].ws.len(),
        p.lists.0[q].ws[i].work is Host,
    ensures
        ({
            let x = p.lists.0[q];
            let (unit, from, dst) = (
                x.ws[i].work->Host_unit,
                x.ws[i].work->Host_from,
                x.ws[i].work->Host_dst,
            );
            &&& unit < p.host.1.len() && sv.range == dst && sv.bytes == x.left.get(i)
                && sv.bytes.len() == dst.len()
            &&& p.host.0.binds(p.host.1[unit as int], frame_args(x.frame), from.range(), dst)
            &&& p.host.0.runs(p.host.1[unit as int], from@, from.range(), sv)
        }),
{
    let (s, x) = (p.sides, p.lists.0[q]);
    let owner = x.ws[i].owner;
    lemma_unit_logged(p, d, q, i);
    lemma_state(p, d);
    assert(unit_ran(s, x, i)) by {
        reveal(hosts_ran);
    }
    assert(x.left.get(i).len() == x.ws[i].work->Host_dst.len()) by {
        reveal(unit_ran);
    }
    reveal(entry_matches_event);
    let (unit, from, dst) = (
        x.ws[i].work->Host_unit,
        x.ws[i].work->Host_from,
        x.ws[i].work->Host_dst,
    );
    choose|sv: SlotView|
        sv.range == dst && sv.bytes == x.left.get(i) && #[trigger] p.host.0.runs(
            p.host.1[unit as int],
            from@,
            from.range(),
            sv,
        )
}

/// **The log entry of a placed host unit says what the unit did** (`entry_matches_event`). It is an
/// operation, so neither a `Saw` nor a replay.
proof fn lemma_unit_logged<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
    i: int,
)
    requires
        path_state(p, d),
        0 <= q < p.lists.0.len() && 0 <= i < p.lists.0[q].placed.len() && i < p.lists.0[q].ws.len(),
        p.lists.0[q].ws[i].work is Host,
    ensures
        ({
            let (s, x) = (p.sides, p.lists.0[q]);
            let owner = x.ws[i].owner;
            let ent = log_of(s, owner)[x.placed[i].1 as int];
            ent is Op && entry_matches_event(
                p.host,
                (x.k, x.frame, x.ws),
                i,
                (s.sid(), owner_id(s, owner), s.uses_copy_stream()),
                ent,
                x.held[i],
                x.left,
            )
        }),
{
    let (s, l) = (p.sides, p.lists);
    let (x, owner, n) = (l.0[q], l.0[q].ws[i].owner, l.0[q].placed[i].1 as int);
    lemma_state(p, d);
    lemma_listed_number(p.host, s, l, d);
    lemma_listed_entries(p.host, s, l, d);
    lemma_listed_logged(p.host, s, l, d);
    lemma_submission_logged(s, l.0, q, i);
    let ent = log_of(s, owner)[n];
    assert(unit_ran(s, x, i)) by {
        reveal(hosts_ran);
    }
    reveal(unit_ran);
    assert(owner is Host);
    if ent is Replay {
        let (q2, i2) = lemma_logged_replay(p.host, s, l.0, l.1, owner, n);
        let rec = (l.0[q2].k, l.0[q2].frame, l.0[q2].ws);
        let (first, run) = lemma_replay_lists(
            rec,
            i2,
            owner_id(s, owner),
            ent,
            captures_of(s, owner),
            l.0[q2].held,
        );
        reveal(run_of_record);
        assert(run[i2 - first].ix == run[i2 - first].ix);
        assert(false);
    }
    reveal(entry_has);
    lemma_logged_entry(p.host, s, l.0, l.1, owner, n);
    if exists|r: int|
        #![trigger l.1[r]]
        0 <= r < l.1.len() && owner == LogOwner::Host(l.1[r].j) && n == l.1[r].n {
        let r = choose|r: int|
            #![trigger l.1[r]]
            0 <= r < l.1.len() && owner == LogOwner::Host(l.1[r].j) && n == l.1[r].n;
        reveal(hosts_ran);
        assert(was_read(s, l.1[r]));
        reveal(was_read);
        assert(false);
    }
    let (q2, i2) = choose|q2: int, i2: int|
        #![trigger l.0[q2].placed[i2]]
        0 <= q2 < l.0.len() && 0 <= i2 < l.0[q2].placed.len() && i2 < l.0[q2].held.len() && i2
            < l.0[q2].ws.len() && l.0[q2].placed[i2] == (owner, n as nat) && l.0[q2].ws[i2].owner
            == owner && entry_matches_event(
            p.host,
            (l.0[q2].k, l.0[q2].frame, l.0[q2].ws),
            i2,
            (s.sid(), owner_id(s, owner), s.uses_copy_stream()),
            ent,
            l.0[q2].held[i2],
            l.0[q2].left,
        );
    assert(occurrence(l.0[q2].k, l.0[q2].ws[i2]) == occurrence(x.k, x.ws[i])) by {
        reveal(entry_matches_event);
    }
    lemma_item_parts(s, l.0[q2].k, l.0[q2].ws[i2]);
    lemma_item_parts(s, x.k, x.ws[i]);
    assert(q2 == q);
    lemma_same_item(x.k, x.ws, i2, i);
}

/// A later path has the same handles.
pub proof fn lemma_later_devices<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
)
    requires
        path_later(p0, p1),
    ensures
        same_devices(p0.sides.devices(), p1.sides.devices()),
{
    reveal(path_later);
    lemma_grew_facts(p0.sides, p1.sides);
    reveal(same_devices);
    reveal(same_handle);
}

/// The path after the load is later than the path before it, also if the load failed.
pub proof fn lemma_load_later<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    steps: InvocationSteps,
    r: Result<(), PathFault>,
)
    requires
        load_gives(p, tables, steps, r),
    ensures
        path_later(p.0, p.1),
{
    reveal(load_gives);
}

/// **The path's answer says whether the token record is on the list.** After Ok, one more
/// submission is in flight.
pub proof fn lemma_submit_result_matches_list<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables),
    c: CheckedStepInvocations,
    at: TokenInvocationTarget,
    r: Result<(), PathFault>,
)
    requires
        submit_gives(p, tables, c, at, r),
    ensures
        (p.1.lists.0.len() == p.0.lists.0.len() + all_runs(c.updates()).len() + 1) == match r {
            Ok(_) => true,
            Err(e) => reached(e, (p.0.lists.0.len() + all_runs(c.updates()).len()) as int),
        },
        r is Ok ==> p.1.in_flight.len() == p.0.in_flight.len() + 1,
{
    reveal(submit_gives);
    if r is Ok {
        assert(lasts_of(p.1.in_flight).len() == p.0.in_flight.len() + 1);
    }
}

} // verus!
